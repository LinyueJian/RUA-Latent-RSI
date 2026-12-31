"""VISTA-style lossless visual archive inspection & persistent WORKING.md tools.

All tools here are strictly read-only on disk (0 simulation time consumed).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from rpent.tools import ToolResult, tool


DEFAULT_WORKING_TEMPLATE = """# WORKING.md (Task Plan & Hard Invariants)
- Goal: (fill on turn 1 from task instruction)
- Hard Invariants / Forbidden Actions: (list strict order & failure rules)
- Stages:
  - [ ] Stage 1: ...
- Verified Observations / Key Coordinates:
  - (record verified step, camera, pixel, world_xyz)
"""


def _camera_artifact_name(camera: str) -> tuple[str, str]:
    if camera in {"agentview", "main", "external"}:
        return "main", "external"
    if camera == "wrist" or (camera.startswith("wrist_") and camera.isidentifier()):
        return camera, camera
    raise ValueError("camera must be agentview, main, external, wrist, or a configured named wrist")


def _draw_native_grid(
    img: Image.Image,
    *,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
) -> Image.Image:
    """Draw a clean coordinate grid labeled in NATIVE full-image (row, col) pixels."""
    out = img.convert("RGB")
    w_out, h_out = out.size
    crop_h = max(1, r1 - r0)
    crop_w = max(1, c1 - c0)
    sx = w_out / float(crop_w)
    sy = h_out / float(crop_h)

    # Choose clean native pixel step so ~5-8 grid lines appear on each axis.
    def _nice_step(span: int) -> int:
        for s in (10, 20, 25, 40, 50, 80, 100, 120, 160, 200):
            if span / s <= 8:
                return s
        return max(50, span // 6)

    step_c = _nice_step(crop_w)
    step_r = _nice_step(crop_h)

    overlay = out.convert("RGBA")
    draw = ImageDraw.Draw(overlay)

    first_c = ((c0 + step_c - 1) // step_c) * step_c
    for c in range(first_c, c1, step_c):
        x = int(round((c - c0) * sx))
        draw.line([(x, 0), (x, h_out)], fill=(255, 255, 80, 115), width=1)
        draw.rectangle([(x + 1, 1), (x + 34, 13)], fill=(15, 15, 15, 185))
        draw.text((x + 3, 2), f"c{c}", fill=(255, 255, 120, 255))

    first_r = ((r0 + step_r - 1) // step_r) * step_r
    for r in range(first_r, r1, step_r):
        y = int(round((r - r0) * sy))
        draw.line([(0, y), (w_out, y)], fill=(80, 235, 255, 115), width=1)
        draw.rectangle([(1, y + 1), (35, y + 13)], fill=(15, 15, 15, 185))
        draw.text((3, y + 2), f"r{r}", fill=(120, 245, 255, 255))

    return overlay.convert("RGB")


def _encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class VistaVisualTools:
    """Lossless visual archive inspection + persistent WORKING.md scratchpad."""

    def __init__(self, state: Any, vista_dir: Path, *, max_working_chars: int = 2800) -> None:
        self.state = state
        self.vista_dir = Path(vista_dir)
        self.vista_dir.mkdir(parents=True, exist_ok=True)
        self.working_path = self.vista_dir / "WORKING.md"
        self.max_working_chars = max_working_chars
        self._working_updates = 0
        if not self.working_path.exists():
            self.working_path.write_text("", encoding="utf-8")

    def current_working_text(self) -> str:
        if not self.working_path.exists():
            return ""
        text = self.working_path.read_text(encoding="utf-8").strip()
        if len(text) > self.max_working_chars:
            text = text[: self.max_working_chars] + "\n...[truncated; keep WORKING.md concise]"
        return text

    @tool(readonly=True)
    def read_working(self) -> ToolResult:
        """Read your persistent WORKING.md task plan, hard invariants, and verified progress.
        Costs 0 simulation time.
        """
        text = self.current_working_text()
        return ToolResult(
            data={
                "exists": bool(text),
                "chars": len(text),
                "updates": self._working_updates,
                "content": text if text else "(empty - call update_working on turn 1)",
            }
        )

    @tool(readonly=True)
    def update_working(self, content: str) -> ToolResult:
        """Overwrite your persistent WORKING.md scratchpad (pinned across context compaction).
        Keep it concise (<2500 chars): goal, hard invariants/forbidden actions, stage checklist,
        and verified world coordinates. Costs 0 simulation time.
        """
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        cleaned = content.strip()
        if len(cleaned) > self.max_working_chars:
            cleaned = cleaned[: self.max_working_chars]
        self._working_updates += 1
        self.working_path.write_text(cleaned + "\n", encoding="utf-8")
        snap = self.vista_dir / f"WORKING_{self._working_updates:03d}.md"
        snap.write_text(cleaned + "\n", encoding="utf-8")
        return ToolResult(
            data={
                "saved": True,
                "chars": len(cleaned),
                "updates": self._working_updates,
            }
        )

    @tool(readonly=True)
    def inspect(
        self,
        step: int = -1,
        camera: str = "agentview",
        crop: list[int] | None = None,
        zoom: float = 2.0,
        grid: bool = True,
    ) -> ToolResult:
        """Inspect or zoom into any archived RGB frame from lossless disk memory (0 sim time).
        Args:
            step: Recorded step index (0=initial, -1=latest).
            camera: 'agentview' (or 'main') or 'wrist'.
            crop: Optional [r0, c0, r1, c1] in NATIVE image pixels (row=y, col=x).
            zoom: Upscale factor for cropped views (clamped so max side <= 768 px).
            grid: Draw labeled NATIVE full-image (r=row, c=col) pixel coordinates so you can
                  pass exact (row, col) directly to back_project() or track().
        """
        art_name, _ = _camera_artifact_name(camera)
        rec = self.state.get(step)
        fname = f"{art_name}.png"
        if fname not in rec.artifacts:
            raise ValueError(f"artifact {fname} not found at step {rec.step_idx}; available={sorted(rec.artifacts)}")
        raw = self.state.load_bytes(fname, step=rec.step_idx)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        W, H = img.size

        if crop is not None:
            if len(crop) != 4:
                raise ValueError("crop must be [r0, c0, r1, c1]")
            r0, c0, r1, c1 = [int(round(v)) for v in crop]
            r0 = max(0, min(H - 2, r0))
            c0 = max(0, min(W - 2, c0))
            r1 = max(r0 + 2, min(H, r1))
            c1 = max(c0 + 2, min(W, c1))
            view = img.crop((c0, r0, c1, r1))
        else:
            r0, c0, r1, c1 = 0, 0, H, W
            view = img

        z = float(zoom) if zoom is not None else 1.0
        z = max(0.5, min(6.0, z))
        if crop is None and z > 1.0:
            z = 1.0
        vw, vh = view.size
        max_side = max(vw, vh) * z
        if max_side > 768:
            z = 768.0 / max(vw, vh)
        new_w = max(64, int(round(vw * z)))
        new_h = max(64, int(round(vh * z)))
        if (new_w, new_h) != (vw, vh):
            view = view.resize((new_w, new_h), Image.Resampling.LANCZOS)

        if grid:
            view = _draw_native_grid(view, r0=r0, c0=c0, r1=r1, c1=c1)

        return ToolResult(
            data={
                "step": rec.step_idx,
                "camera": camera,
                "captured_sim_time_s": rec.state.get("captured_sim_time_s"),
                "native_hw": [H, W],
                "crop_rc": [r0, c0, r1, c1],
                "output_wh": [new_w, new_h],
                "grid_labels": "native full-image (r=row, c=col)" if grid else "none",
            },
            images=[_encode_png(view)],
        )

    @tool(readonly=True)
    def compare(
        self,
        step_a: int,
        step_b: int = -1,
        camera: str = "agentview",
        crop: list[int] | None = None,
    ) -> ToolResult:
        """Compare two archived RGB frames side-by-side + pixel-diff heatmap (0 sim time).
        Ideal for verifying grasp lift, color/liquid change, or estimating dynamic motion.
        Returns native-coordinate bounding box of changed pixels and a 3-panel visual image.
        """
        art_name, _ = _camera_artifact_name(camera)
        rec_a = self.state.get(step_a)
        rec_b = self.state.get(step_b)
        fname = f"{art_name}.png"
        im_a = np.asarray(Image.open(io.BytesIO(self.state.load_bytes(fname, step=rec_a.step_idx))).convert("RGB"))
        im_b = np.asarray(Image.open(io.BytesIO(self.state.load_bytes(fname, step=rec_b.step_idx))).convert("RGB"))
        H, W = im_a.shape[:2]

        if crop is not None:
            if len(crop) != 4:
                raise ValueError("crop must be [r0, c0, r1, c1]")
            r0, c0, r1, c1 = [int(round(v)) for v in crop]
            r0 = max(0, min(H - 2, r0))
            c0 = max(0, min(W - 2, c0))
            r1 = max(r0 + 2, min(H, r1))
            c1 = max(c0 + 2, min(W, c1))
        else:
            r0, c0, r1, c1 = 0, 0, H, W

        va = im_a[r0:r1, c0:c1]
        vb = im_b[r0:r1, c0:c1]
        diff = np.abs(vb.astype(np.int16) - va.astype(np.int16)).mean(axis=-1)
        mean_abs_diff = float(diff.mean())
        changed_mask = diff > 15.0
        changed_frac = float(changed_mask.mean())

        diff_bbox_rc = None
        ys, xs = np.where(changed_mask)
        if len(xs) >= 10:
            diff_bbox_rc = [int(r0 + ys.min()), int(c0 + xs.min()), int(r0 + ys.max()) + 1, int(c0 + xs.max()) + 1]

        # Build compact 3-panel side-by-side image: [step_a | step_b | diff heat]
        heat_u8 = np.clip(diff * 3.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        panel_h = min(320, va.shape[0])
        scale = panel_h / float(va.shape[0])
        panel_w = max(64, int(round(va.shape[1] * scale)))

        def _rz(arr: np.ndarray) -> Image.Image:
            return Image.fromarray(arr).resize((panel_w, panel_h), Image.Resampling.LANCZOS)

        pa, pb, ph = _rz(va), _rz(vb), _rz(heat_rgb)
        header_h = 20
        canvas = Image.new("RGB", (panel_w * 3 + 8, panel_h + header_h), (20, 20, 20))
        canvas.paste(pa, (0, header_h))
        canvas.paste(pb, (panel_w + 4, header_h))
        canvas.paste(ph, (panel_w * 2 + 8, header_h))
        dr = ImageDraw.Draw(canvas)
        ta = rec_a.state.get("captured_sim_time_s")
        tb = rec_b.state.get("captured_sim_time_s")
        dr.text((4, 3), f"step {rec_a.step_idx} (t={ta:.2f}s)" if isinstance(ta, (int, float)) else f"step {rec_a.step_idx}", fill=(240, 240, 240))
        dr.text((panel_w + 8, 3), f"step {rec_b.step_idx} (t={tb:.2f}s)" if isinstance(tb, (int, float)) else f"step {rec_b.step_idx}", fill=(240, 240, 240))
        dr.text((panel_w * 2 + 12, 3), f"diff (chg={changed_frac*100:.1f}%)", fill=(255, 200, 100))

        sim_dt = (tb - ta) if (isinstance(ta, (int, float)) and isinstance(tb, (int, float))) else None
        return ToolResult(
            data={
                "step_a": rec_a.step_idx,
                "step_b": rec_b.step_idx,
                "camera": camera,
                "crop_rc": [r0, c0, r1, c1],
                "sim_dt_s": round(float(sim_dt), 3) if sim_dt is not None else None,
                "mean_abs_diff": round(mean_abs_diff, 2),
                "changed_frac": round(changed_frac, 4),
                "diff_bbox_rc": diff_bbox_rc,
            },
            images=[_encode_png(canvas)],
        )
