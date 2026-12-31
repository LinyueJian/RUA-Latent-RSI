"""VISTA Visual Context Harness Capability for pydantic_ai / RPent ApiAgentLoop.

Implements:
1. Lossless Visual Archive + Sliding Active Image Window:
   - Keeps raw PNG images ONLY in the most recent `keep_recent_image_turns` image-bearing
     requests; replaces older raw PNGs with compact lossless archival pointers citing the
     exact step number for `robo.inspect(step=...)`.
2. Structure-Preserving Compaction:
   - When message history exceeds `compact_trigger_messages`, preserves message[0] (original
     task prompt) + clean assistant/tool-return tail of `compact_keep_messages` messages,
     never dropping task constraints or creating orphaned tool_call/tool_return pairs.
3. Ephemeral Pinned [VISTA STATE HEADER] at Prompt Tail (KV-Cache Friendly):
   - Injects immutable hardware sensor ground truth (`sim_time_s`, `ee_pos`, `finger_gap`,
     `EMPTY_GRIPPER_WARNING`, active tracks) + current `WORKING.md` ONLY onto a shallow copy
     of the final ModelRequest in each outgoing request (never mutating past turns).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import re
from typing import Any, Callable

from pydantic_ai import BinaryContent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext

from .config import VistaConfig


_STEP_RE = re.compile(r'"step"\s*:\s*(\d+)')


def _is_image_binary(item: Any) -> bool:
    if isinstance(item, BinaryContent):
        mt = getattr(item, "media_type", "") or ""
        return mt.startswith("image/")
    return False


def _extract_step_hint(seq: list[Any]) -> str:
    for item in seq:
        if isinstance(item, str):
            m = _STEP_RE.search(item)
            if m:
                return f"step={m.group(1)}"
    return "archived step"


def _msg_has_image(msg: ModelMessage) -> bool:
    if not isinstance(msg, ModelRequest):
        return False
    for part in msg.parts:
        if isinstance(part, ToolReturnPart):
            c = part.content
            if _is_image_binary(c):
                return True
            if isinstance(c, (list, tuple)) and any(_is_image_binary(x) for x in c):
                return True
        elif isinstance(part, UserPromptPart):
            c = part.content
            if _is_image_binary(c):
                return True
            if isinstance(c, (list, tuple)) and any(_is_image_binary(x) for x in c):
                return True
    return False


def _prune_images_from_request(msg: ModelRequest) -> tuple[ModelRequest, int, int]:
    """Return a copy of ModelRequest with raw image BinaryContent replaced by archival pointers."""
    new_parts = []
    removed = 0
    bytes_saved = 0
    for part in msg.parts:
        if isinstance(part, ToolReturnPart):
            c = part.content
            if _is_image_binary(c):
                removed += 1
                bytes_saved += len(getattr(c, "data", b""))
                new_parts.append(
                    replace(
                        part,
                        content="[VISTA archived image on disk; call robo.inspect(step=..., camera=...) if needed]",
                    )
                )
            elif isinstance(c, (list, tuple)):
                step_hint = _extract_step_hint(list(c))
                new_seq = []
                img_idx = 0
                for item in c:
                    if _is_image_binary(item):
                        removed += 1
                        bytes_saved += len(getattr(item, "data", b""))
                        new_seq.append(
                            f"[VISTA archived image #{img_idx} ({step_hint}) saved losslessly on disk; "
                            f"use robo.inspect({step_hint}, camera=..., crop=...) to view]"
                        )
                        img_idx += 1
                    else:
                        new_seq.append(item)
                new_parts.append(replace(part, content=new_seq))
            else:
                new_parts.append(part)
        elif isinstance(part, UserPromptPart):
            c = part.content
            if _is_image_binary(c):
                removed += 1
                bytes_saved += len(getattr(c, "data", b""))
                new_parts.append(
                    replace(
                        part,
                        content="[VISTA archived image on disk; call robo.inspect(...) to view]",
                    )
                )
            elif isinstance(c, (list, tuple)):
                new_seq = []
                img_idx = 0
                for item in c:
                    if _is_image_binary(item):
                        removed += 1
                        bytes_saved += len(getattr(item, "data", b""))
                        new_seq.append(
                            f"[VISTA archived image #{img_idx} saved losslessly on disk; "
                            f"use robo.inspect(step=..., camera=...) to view]"
                        )
                        img_idx += 1
                    else:
                        new_seq.append(item)
                new_parts.append(replace(part, content=new_seq))
            else:
                new_parts.append(part)
        else:
            new_parts.append(part)
    return replace(msg, parts=new_parts), removed, bytes_saved


def _count_images_in_messages(messages: list[ModelMessage]) -> int:
    total = 0
    for msg in messages:
        if not isinstance(msg, ModelRequest):
            continue
        for part in msg.parts:
            c = getattr(part, "content", None)
            if _is_image_binary(c):
                total += 1
            elif isinstance(c, (list, tuple)):
                total += sum(1 for x in c if _is_image_binary(x))
    return total


def _estimate_text_chars(messages: list[ModelMessage]) -> int:
    total = 0
    for msg in messages:
        for part in getattr(msg, "parts", ()):
            c = getattr(part, "content", None)
            if isinstance(c, str):
                total += len(c)
            elif isinstance(c, (list, tuple)):
                for item in c:
                    if isinstance(item, str):
                        total += len(item)
            args = getattr(part, "args", None)
            if isinstance(args, str):
                total += len(args)
    return total


def _compact_messages_cleanly(
    messages: list[ModelMessage],
    *,
    trigger: int,
    keep: int,
    emergency_max_text_chars: int = 480_000,
) -> tuple[list[ModelMessage], int]:
    """Keep full text history when trigger <= 0 unless emergency_max_text_chars is exceeded.
    When compaction does fire, preserves initial turn(s) cleanly and starts tail on a ModelResponse.
    """
    need_compact = False
    if trigger > 0 and len(messages) > trigger:
        need_compact = True
    elif emergency_max_text_chars > 0 and _estimate_text_chars(messages) > emergency_max_text_chars:
        need_compact = True
    if not need_compact or len(messages) <= keep + 2:
        return messages, 0

    # Preserve prefix: if emergency fuse fired (trigger<=0), preserve initial task instruction & turn-1/2 helpers
    prefix_end = 1
    if trigger <= 0 and len(messages) > keep + 6:
        # Find clean prefix boundary ending on a ModelRequest (after cell 1-2 tool returns)
        cand = min(5, len(messages) - keep - 1)
        while cand > 1 and not isinstance(messages[cand - 1], ModelRequest):
            cand -= 1
        prefix_end = max(1, cand)

    target_cut = max(prefix_end, len(messages) - keep)
    cut = target_cut
    while cut < len(messages) - 2 and not isinstance(messages[cut], ModelResponse):
        cut += 1
    if not isinstance(messages[cut], ModelResponse):
        return messages, 0
    dropped = cut - prefix_end
    if dropped <= 0:
        return messages, 0
    return [*messages[:prefix_end], *messages[cut:]], dropped


@dataclass
class VistaVisualHarnessCapability(AbstractCapability[Any]):
    """VISTA Visual Context Harness plugged directly into RPent ApiAgentLoop."""

    config: VistaConfig
    state_provider: Callable[[], dict[str, Any]] | None = None
    stats_path: Path | None = None
    max_turns: int | None = None
    _turn: int = field(default=0, init=False)
    _prune_watermark: int = field(default=0, init=False)
    _prev_motion_total: int = field(default=0, init=False)
    _no_motion_turn_streak: int = field(default=0, init=False)
    _turn_motion_hist: list[int] = field(default_factory=list, init=False)

    def _build_header(self, *, dropped_msgs: int, active_images: int, archived_images: int) -> str:
        info = self.state_provider() if self.state_provider is not None else {}
        hw = info.get("hardware") or {}
        working = (info.get("working_md") or "").strip()
        lines = [
            "=== [VISTA STATE HEADER — LIVE SENSOR SNAPSHOT] ===",
        ]
        if hw:
            sim_t = hw.get("sim_time_s")
            step = hw.get("step")
            ee = hw.get("ee_pos")
            fg = hw.get("finger_gap_m")
            g_warn = hw.get("gripper_empty_warning")
            active = hw.get("episode_active", True)
            parts = []
            if step is not None:
                parts.append(f"latest_step={step}")
            if isinstance(sim_t, (int, float)):
                parts.append(f"sim_time_s={sim_t:.2f}s")
            if ee is not None:
                parts.append("hand=[" + ",".join(f"{float(v):.3f}" for v in ee) + "]")
            fmid = hw.get("finger_mid_position")
            if fmid is not None:
                parts.append("finger_mid=[" + ",".join(f"{float(v):.3f}" for v in fmid) + "]")
            if isinstance(fg, (int, float)):
                gap_str = f"gap={fg*1000:.1f}mm"
                feff = hw.get("finger_applied_effort_n")
                if isinstance(feff, (list, tuple)) and len(feff) >= 2:
                    gap_str += f" effort=[{float(feff[0]):.1f},{float(feff[1]):.1f}]N"
                if g_warn:
                    gap_str += " [EMPTY_GRIPPER_WARNING: jaws closed to ~0mm — verify grasp before moving on!]"
                parts.append(gap_str)
            if not active:
                parts.append("EPISODE_ENDED=True (call robo.finish immediately)")
            lines.append(" | ".join(parts))

            jlim = hw.get("near_joint_limits") or []
            if jlim:
                j_strs = [f"{j['joint']}={j['val_rad']}({j['margin_deg']}deg from {j['side']})" for j in jlim]
                lines.append("near_joint_limits: " + ", ".join(j_strs))

            motion_total = hw.get("motion_actions_total")
            if motion_total is not None:
                motion_total_i = int(motion_total)
                did_move = motion_total_i > self._prev_motion_total
                self._prev_motion_total = motion_total_i
                if self._turn > 1:
                    self._turn_motion_hist.append(1 if did_move else 0)
                    self._no_motion_turn_streak = 0 if did_move else (self._no_motion_turn_streak + 1)
                recent8 = self._turn_motion_hist[-8:]
                low_pace = len(recent8) >= 8 and sum(recent8) < 3
                if self._no_motion_turn_streak >= 3 or low_pace:
                    lines.append(
                        f"[ACTION_PACE_NUDGE: no_motion_streak={self._no_motion_turn_streak}, "
                        f"motion_turns_last8={sum(recent8)}/{len(recent8)}. "
                        "Avoid splitting every tiny check into separate turns — batch deterministic "
                        "multi-waypoint sequences (approach -> descend -> grasp/release -> lift with ok checks) "
                        "inside ONE Python cell, or use robo.track() + move_pose(follow=...) for moving targets.]"
                    )
            else:
                ro_streak = int(hw.get("readonly_calls_since_phys", 0) or 0)
                if ro_streak >= 4:
                    lines.append(
                        f"[ACTION_NUDGE: {ro_streak} consecutive observation/inspection calls without physical "
                        "robot motion! Batch deterministic moves in one cell or move closer to inspect.]"
                    )
            tracks = hw.get("active_tracks") or []
            if tracks:
                t_strs = []
                for tr in tracks:
                    pos = tr.get("xyz")
                    vel = tr.get("vel")
                    spd = tr.get("speed_mps", 0.0)
                    occ = tr.get("occluded", False)
                    inl = tr.get("n_inliers", "?")
                    jwarn = " [JUMP_WARN]" if tr.get("jump_warning") else ""
                    t_strs.append(
                        f"{tr.get('track_id')}(xyz={[round(x,3) for x in pos] if pos else None}, "
                        f"v={[round(x,3) for x in vel] if vel else None}, spd={spd:.3f}m/s, "
                        f"inliers={inl}, occ={occ}{jwarn})"
                    )
                lines.append("active_tracks: " + "; ".join(t_strs))

        turn_str = f"{self._turn}/{self.max_turns}" if self.max_turns else str(self._turn)
        lossless_tag = "text_lossless=True" if self.config.compact_trigger_messages <= 0 else f"compacted_msgs={dropped_msgs}"
        lines.append(
            f"vista_memory: turn={turn_str}, active_imgs={active_images}, "
            f"archived_imgs={archived_images}, {lossless_tag} "
            f"(full text preserved; all frames lossless on disk via robo.inspect/compare)"
        )
        if self.max_turns:
            rem = int(self.max_turns) - self._turn
            if 0 < rem <= 25:
                lines.append(
                    f"[TURN_BUDGET_WARNING: only {rem} turns remaining before max_turns={self.max_turns}. "
                    "Batch remaining steps decisively in multi-action Python cells to complete the task in time.]"
                )
        lines.append("=== [WORKING.md — YOUR PERSISTENT PLAN & INVARIANTS] ===")
        if working:
            lines.append(working)
        else:
            lines.append(
                "(empty — on early turns call robo.update_working(...) to pin task stages, "
                "hard order/forbidden invariants, and verified coordinates so they survive long horizons)"
            )
        return "\n".join(lines)

    def transform_messages(self, messages: list[ModelMessage]) -> tuple[list[ModelMessage], dict[str, Any]]:
        """Pure functional message transform (also directly unit-testable)."""
        self._turn += 1
        msgs = list(messages)

        # 1) Lossless text by default (trigger<=0); emergency fuse only if text chars exceed safety ceiling
        msgs, dropped = _compact_messages_cleanly(
            msgs,
            trigger=self.config.compact_trigger_messages,
            keep=self.config.compact_keep_messages,
            emergency_max_text_chars=self.config.emergency_max_text_chars,
        )

        # 2) Epoch-batched active image window (persisted-list safe & KV-cache friendly!).
        # pydantic-ai persists pruned messages across turns, so `img_indices` ONLY contains
        # currently-active (unpruned) image turns. Never index it with a stale cumulative watermark!
        img_indices = [i for i, m in enumerate(msgs) if _msg_has_image(m)]
        keep_k = max(1, int(self.config.keep_recent_image_turns))
        batch_k = max(2, int(getattr(self.config, "image_prune_batch", 5)))
        if dropped > 0 or len(img_indices) > keep_k + batch_k:
            # Batch-prune oldest active images, always keeping the most recent keep_k image turns
            keep_set = set(img_indices[-keep_k:])
        else:
            keep_set = set(img_indices)

        archived_imgs = 0
        bytes_saved = 0
        for idx in img_indices:
            if idx not in keep_set:
                pruned, n_rem, b_sav = _prune_images_from_request(msgs[idx])  # type: ignore[arg-type]
                msgs[idx] = pruned
                archived_imgs += n_rem
                bytes_saved += b_sav

        active_imgs = _count_images_in_messages(msgs)

        # 3) Append ephemeral [VISTA STATE HEADER] to tail ModelRequest ONLY (preserves KV cache!)
        if msgs and isinstance(msgs[-1], ModelRequest) and self._turn >= 1:
            header_txt = self._build_header(
                dropped_msgs=dropped,
                active_images=active_imgs,
                archived_images=archived_imgs,
            )
            tail = msgs[-1]
            msgs[-1] = replace(tail, parts=[*tail.parts, UserPromptPart(header_txt)])

        stats = {
            "turn": self._turn,
            "messages_in": len(messages),
            "messages_out": len(msgs),
            "compacted_msgs": dropped,
            "active_images": active_imgs,
            "archived_images": archived_imgs,
            "bytes_saved": bytes_saved,
        }
        return msgs, stats

    async def before_model_request(
        self, ctx: RunContext, request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self.config.enable_vista_harness:
            return request_context
        new_msgs, stats = self.transform_messages(list(request_context.messages))
        request_context.messages = new_msgs
        if self.stats_path is not None:
            try:
                self.stats_path.parent.mkdir(parents=True, exist_ok=True)
                with self.stats_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(stats, ensure_ascii=False) + "\n")
            except Exception:
                pass
        return request_context
