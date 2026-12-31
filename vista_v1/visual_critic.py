"""Fresh-context independent visual critic for VISTA v3 (100% public observations only).

Used both on-demand via `robo.verify_visual(...)` and as an automatic pre-finish guard
when the agent attempts `robo.finish("success", ...)` while `status.active == True` and `success == False`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from typing import Any

import numpy as np
from PIL import Image


def _encode_jpeg_b64(rgb: np.ndarray, *, max_side: int = 640, quality: int = 86) -> str:
    arr = np.asarray(rgb, dtype=np.uint8)[..., :3]
    img = Image.fromarray(arr)
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class IndependentVisualCritic:
    """Stateless, zero-bias VLM visual auditor over public RGB frames + robot state."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "gpt-6.3-astra",
        reasoning_effort: str = "medium",
        timeout_s: float = 90.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://www.llmname.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.calls = 0

    def configure(self, *, base_url: str | None = None, api_key: str | None = None, model: str | None = None) -> None:
        if base_url:
            self.base_url = str(base_url).rstrip("/")
        if api_key:
            self.api_key = str(api_key)
        if model:
            m = str(model)
            if ":" in m:
                m = m.split(":", 1)[1]
            self.model = m

    def audit(
        self,
        *,
        instruction: str,
        claim: str,
        robot_state_summary: dict[str, Any],
        images: list[tuple[str, np.ndarray]],
        mode: str = "verify",
    ) -> dict[str, Any]:
        """Run an independent visual check. Never raises (fails open cleanly on network error)."""
        if not self.api_key:
            return {
                "verdict": "UNCERTAIN",
                "confidence": 0.0,
                "issues": ["critic api_key unavailable"],
                "actionable_fix": "",
            }
        self.calls += 1

        if mode == "pre_finish":
            sys_prompt = (
                "You are an adversarial, skeptical robotics failure-analyst auditing a robot episode BEFORE it terminates. "
                "CRITICAL FACT: The simulator STILL reports status.active=True and status.success=False. "
                "Do NOT trust the agent's optimism — assume there is likely a real physical, geometric, or clearance flaw and hunt for it! "
                "Inspect the camera views and proprioception systematically on these universal physical checks:\n"
                "1) HAND CLEARANCE & RETRACTION: Are the gripper fingers still straddling, hovering next to, or within ~15cm of a manipulated object, valve, handle, switch, or assembly? "
                "Even if finger_gap=0.08m (open), hovering right around a valve/switch/object often FAILS 'released/clear' checks — the arm should be retracted clearly away.\n"
                "2) 3D ORIENTATION & LINE OF ACTION: Is any barrier/shield/board/tool/part turned edge-on instead of broadside, rotated 90deg wrong, tilted, tipped, or failing to physically block/align along the line of action?\n"
                "3) PLACEMENT ZONE & SEATING: Are objects placed in the main intended workspace surface/receptacle (not stuck on a rail, lip, or narrow back edge behind a conveyor), fully seated, stable, and upright?\n"
                "4) COMPLETENESS & CLOSURE: Are all required doors, lids, valves, flaps, or multi-step stages fully completed and closed?\n"
                "Respond ONLY with compact JSON: "
                '{"verdict": "FAIL"|"PASS"|"UNCERTAIN", "confidence": 0.0-1.0, '
                '"issues": ["concrete observed flaws (empty ONLY if truly zero flaws)"], '
                '"actionable_fix": "most impactful concrete physical correction to try next"}.'
            )
        else:
            sys_prompt = (
                "You are an independent robotics visual verifier. Inspect the provided camera views and robot state "
                "strictly and objectively to evaluate the agent's claim/question against the task instruction. "
                "Be skeptical of wishful thinking: check alignment, contact, orientation, liquid/color state, clearances, and prerequisites. "
                "Respond ONLY with compact JSON: "
                '{"verdict": "PASS"|"FAIL"|"UNCERTAIN", "confidence": 0.0-1.0, '
                '"issues": ["short concrete findings"], "actionable_fix": "one concise next step"}.'
            )

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Task instruction: {instruction}\n"
                    f"Agent claim/question: {claim}\n"
                    f"Public robot state: {json.dumps(robot_state_summary, ensure_ascii=False)}"
                ),
            }
        ]
        for label, rgb in images:
            b64 = _encode_jpeg_b64(rgb)
            content.append({"type": "text", "text": f"Image [{label}]:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": 2048,
            "temperature": 0.0,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        try:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = (body.get("choices") or [{}])[0].get("message", {}).get("content", "")
            if isinstance(text, list):
                text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
            raw = str(text).strip()
            start = raw.find("{")
            end = raw.rfind("}")
            if start >= 0 and end > start:
                parsed = json.loads(raw[start : end + 1])
                return {
                    "verdict": str(parsed.get("verdict", "UNCERTAIN")).upper(),
                    "confidence": float(parsed.get("confidence", 0.5)),
                    "issues": list(parsed.get("issues") or []),
                    "actionable_fix": str(parsed.get("actionable_fix", "")),
                }
            return {"verdict": "UNCERTAIN", "confidence": 0.5, "issues": [raw[:240]], "actionable_fix": ""}
        except Exception as exc:
            return {"verdict": "UNCERTAIN", "confidence": 0.0, "issues": [f"critic_error: {type(exc).__name__}: {exc}"], "actionable_fix": ""}
