"""Configuration for RUABench VISTA v3 (cleanly toggleable for A/B ablations)."""

from __future__ import annotations

from dataclasses import dataclass
import os


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass
class VistaConfig:
    # Mechanism 1: VISTA Visual Context Harness (v2: lossless text, epoch-batched image pruning)
    enable_vista_harness: bool = True
    keep_recent_image_turns: int = 3
    image_prune_batch: int = 5
    # 0 = disable routine message compaction (keep 100% of text turns verbatim across full episode)
    compact_trigger_messages: int = 0
    compact_keep_messages: int = 120
    # Emergency OOM safety fuse (~120k-150k tokens) that never fires on normal 180-turn runs
    emergency_max_text_chars: int = 480_000
    max_working_chars: int = 2800
    enable_visual_tools: bool = True

    # Mechanism 2: Zero-Tax Track-On2 Tracking
    enable_tracker: bool = True
    tracker_urls: tuple[str, ...] = (
        "http://127.0.0.1:8795",
        "http://127.0.0.1:8796",
        "http://127.0.0.1:8797",
        "http://127.0.0.1:8798",
        "http://127.0.0.1:8799",
        "http://127.0.0.1:8800",
        "http://127.0.0.1:8801",
        "http://127.0.0.1:8802",
    )
    sam3_url: str = "http://127.0.0.1:8790"
    default_follow_max_sim_s: float = 4.0
    default_follow_replan_steps: int = 4
    max_lead_dist_m: float = 0.25

    # Mechanism 3 (v3): Adaptive PD Lead-Comp, 3D OBB/Triangulation, 20Hz Reflex, & Visual Critic
    adaptive_lead_gain: float = 1.4
    enable_v3_perception: bool = True
    enable_visual_critic: bool = True
    enable_pre_finish_guard: bool = True
    max_pre_finish_guards: int = 2
    critic_reasoning_effort: str = "high"

    # Clean logging
    vista_dir_name: str = "vista_v1"

    @classmethod
    def from_env(cls) -> "VistaConfig":
        urls_env = os.environ.get("VISTA_TRACKER_URLS", "").strip()
        urls = tuple(u.strip() for u in urls_env.split(",") if u.strip()) if urls_env else cls.tracker_urls
        return cls(
            enable_vista_harness=_env_bool("VISTA_ENABLE_HARNESS", True),
            keep_recent_image_turns=int(os.environ.get("VISTA_KEEP_IMAGE_TURNS", "3")),
            image_prune_batch=int(os.environ.get("VISTA_IMAGE_PRUNE_BATCH", "5")),
            compact_trigger_messages=int(os.environ.get("VISTA_COMPACT_TRIGGER", "0")),
            compact_keep_messages=int(os.environ.get("VISTA_COMPACT_KEEP", "120")),
            emergency_max_text_chars=int(os.environ.get("VISTA_EMERGENCY_MAX_CHARS", "480000")),
            enable_visual_tools=_env_bool("VISTA_ENABLE_VISUAL_TOOLS", True),
            enable_tracker=_env_bool("VISTA_ENABLE_TRACKER", True),
            tracker_urls=urls,
            sam3_url=os.environ.get("VISTA_SAM3_URL", "http://127.0.0.1:8790"),
            adaptive_lead_gain=float(os.environ.get("VISTA_ADAPTIVE_LEAD_GAIN", "1.4")),
            enable_v3_perception=_env_bool("VISTA_ENABLE_V3_PERCEPTION", True),
            enable_visual_critic=_env_bool("VISTA_ENABLE_VISUAL_CRITIC", True),
            enable_pre_finish_guard=_env_bool("VISTA_ENABLE_PRE_FINISH_GUARD", True),
            max_pre_finish_guards=int(os.environ.get("VISTA_MAX_PRE_FINISH_GUARDS", "2")),
            critic_reasoning_effort=os.environ.get("VISTA_CRITIC_REASONING", "high"),
        )
