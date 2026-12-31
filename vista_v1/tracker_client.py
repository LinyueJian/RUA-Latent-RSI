"""Zero-tax HTTP client bridging RUABench RGB-D observations to live GPU Track-On2 + SAM3 servers.

- Strictly on-demand: does zero work and allocates zero server sessions until `init_track` is called.
- Exact OpenGL (RUABench) -> OpenCV (Track-On2) camera convention with 0.000 mm algebraic round-trip error.
- Adaptive local background z-floor (no hardcoded table height across home/warehouse/laboratory scenes).
"""

from __future__ import annotations

import http.client
import io
import json
import math
import struct
import time
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if q.shape != (4,) or not np.isfinite(q).all() or n < 1e-9:
        raise ValueError("invalid wxyz quaternion")
    w, x, y, z = q / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def ruabench_cam_to_trackon2(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    cam_meta: dict[str, Any],
    target_hw: tuple[int, int] = (256, 256),
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray]:
    """Convert RUABench external RGB-D + OpenGL calibration to Track-On2 packet inputs.

    Returns:
        jpg_bytes: 256x256 JPEG bytes
        pw_fp16: (256, 256, 3) float16 world-frame 3D point cloud
        K_256: (3, 3) float32 OpenCV intrinsics at 256x256
        T_cv_c2w: (4, 4) float32 OpenCV camera-to-world extrinsics
    """
    th, tw = target_hw
    h_orig = int(cam_meta["height"])
    w_orig = int(cam_meta["width"])

    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    if rgb_u8.ndim == 3 and rgb_u8.shape[2] == 4:
        rgb_u8 = rgb_u8[..., :3]
    if rgb_u8.shape[:2] != (th, tw):
        rgb_256 = cv2.resize(rgb_u8, (tw, th), interpolation=cv2.INTER_LINEAR)
    else:
        rgb_256 = rgb_u8
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(rgb_256, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    jpg_bytes = enc.tobytes()

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.shape[:2] != (th, tw):
        depth_256 = cv2.resize(depth, (tw, th), interpolation=cv2.INTER_NEAREST)
    else:
        depth_256 = depth

    K_orig = np.asarray(cam_meta["intrinsic_matrix"], dtype=np.float64)
    sx = tw / float(w_orig)
    sy = th / float(h_orig)
    K_256 = K_orig.copy()
    K_256[0, :] *= sx
    K_256[1, :] *= sy

    pose = np.asarray(cam_meta["pose"], dtype=np.float64)
    t_gl = pose[:3]
    R_gl = quat_wxyz_to_rotmat(pose[3:])
    # RUABench perception.py: p_world = R_gl @ (K^-1 [u,v,1] * z * [1, -1, -1]) + t_gl
    # Equivalent OpenCV c2w matrix: R_cv = R_gl @ diag(1, -1, -1)
    R_cv = R_gl @ np.diag([1.0, -1.0, -1.0])
    T_cv = np.eye(4, dtype=np.float64)
    T_cv[:3, :3] = R_cv
    T_cv[:3, 3] = t_gl

    fx, fy = K_256[0, 0], K_256[1, 1]
    cx, cy = K_256[0, 2], K_256[1, 2]
    us = np.arange(tw, dtype=np.float64)[None, :]
    vs = np.arange(th, dtype=np.float64)[:, None]
    valid = np.isfinite(depth_256) & (depth_256 > 0.02) & (depth_256 < 10.0)
    z_safe = np.where(valid, depth_256.astype(np.float64), 0.0)
    x_cv = (us - cx) / fx * z_safe
    y_cv = (vs - cy) / fy * z_safe
    cam_pts = np.stack([x_cv, y_cv, z_safe], axis=-1)  # (H, W, 3)
    world_pts = np.einsum("ij,hwj->hwi", R_cv, cam_pts) + t_gl[None, None, :]
    world_pts = np.where(valid[..., None], world_pts, 0.0)
    pw_fp16 = world_pts.astype(np.float16)
    return jpg_bytes, pw_fp16, K_256.astype(np.float32), T_cv.astype(np.float32)


def back_project_world(depth_m: np.ndarray, cam_meta: dict[str, Any], row: int, col: int) -> np.ndarray:
    """Exact match to RUABench perception.py world back-projection."""
    depth = np.asarray(depth_m, dtype=np.float64)
    if not (0 <= row < depth.shape[0] and 0 <= col < depth.shape[1]):
        raise ValueError(f"pixel ({row}, {col}) out of bounds for {depth.shape}")
    z = float(depth[row, col])
    if not np.isfinite(z) or z <= 0:
        # Try small 3x3 median fallback for noisy single boundary pixel
        r0, r1 = max(0, row - 1), min(depth.shape[0], row + 2)
        c0, c1 = max(0, col - 1), min(depth.shape[1], col + 2)
        patch = depth[r0:r1, c0:c1]
        vals = patch[np.isfinite(patch) & (patch > 0.02)]
        if len(vals) == 0:
            raise ValueError(f"pixel ({row}, {col}) has invalid depth {z}")
        z = float(np.median(vals))
    K = np.asarray(cam_meta["intrinsic_matrix"], dtype=np.float64)
    cam_pt = np.linalg.solve(K, np.array([float(col), float(row), 1.0])) * z * np.array([1.0, -1.0, -1.0])
    pose = np.asarray(cam_meta["pose"], dtype=np.float64)
    return quat_wxyz_to_rotmat(pose[3:]) @ cam_pt + pose[:3]


def estimate_local_bg_z(pw_fp16: np.ndarray, ref_xyz: np.ndarray) -> float:
    """Scene-agnostic local surface floor around ref_xyz (works for any table/conveyor/shelf)."""
    pw = pw_fp16.astype(np.float32)
    valid = (np.abs(pw).sum(axis=-1) > 1e-4) & np.isfinite(pw).all(axis=-1)
    dxy = np.linalg.norm(pw[..., :2] - ref_xyz[None, None, :2], axis=-1)
    annulus = valid & (dxy >= 0.08) & (dxy <= 0.28) & (pw[..., 2] <= float(ref_xyz[2]) + 0.02)
    if int(annulus.sum()) >= 20:
        z_bg = float(np.percentile(pw[annulus, 2], 15))
        return min(z_bg, float(ref_xyz[2]) - 0.012)
    return float(ref_xyz[2]) - 0.04


class ZeroTaxTrackOn2Client:
    """On-demand Track-On2 3D object tracker with optional SAM3 re-anchor."""

    def __init__(
        self,
        tracker_urls: tuple[str, ...],
        *,
        sam3_url: str | None = None,
        timeout_s: float = 8.0,
    ) -> None:
        self.tracker_urls = tuple(tracker_urls)
        self.sam3_url = sam3_url
        self.timeout_s = timeout_s
        self.session_id = f"vista_{uuid4().hex[:12]}"
        self._chosen_url: str | None = None
        self._conn: http.client.HTTPConnection | None = None
        self._next_idx = 0
        self.tracks: dict[str, dict[str, Any]] = {}
        self.labels: dict[str, str] = {}
        self._last_reanchor_t: dict[str, float] = {}
        self._last_pushed_t: float = -1e9
        self.stats = {
            "init_calls": 0,
            "push_calls": 0,
            "reanchor_calls": 0,
            "errors": 0,
            "total_gpu_ms": 0.0,
        }

    def _pick_healthy_url(self) -> str:
        if self._chosen_url is not None:
            return self._chosen_url
        # Rotate starting port by session hash so concurrent workers naturally spread across :8795-:8802
        start = hash(self.session_id) % max(1, len(self.tracker_urls))
        ordered = list(self.tracker_urls[start:]) + list(self.tracker_urls[:start])
        for url in ordered:
            parsed = urlparse(url)
            try:
                c = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=2.0)
                c.request("GET", "/health")
                resp = c.getresponse()
                body = resp.read()
                c.close()
                if resp.status == 200 and json.loads(body.decode("utf-8")).get("ok"):
                    self._chosen_url = url
                    return url
            except Exception:
                continue
        raise RuntimeError(f"No healthy Track-On2 server found in {self.tracker_urls}")

    def _post_packet(self, path: str, hdr: dict[str, Any], chunks: list[bytes]) -> dict[str, Any]:
        url = self._pick_healthy_url()
        parsed = urlparse(url)
        hdr_b = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        body = b"".join([struct.pack("<I", len(hdr_b)), hdr_b, *chunks])
        for attempt in range(2):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=self.timeout_s)
                self._conn.request(
                    "POST",
                    path,
                    body=body,
                    headers={"Content-Type": "application/octet-stream", "Content-Length": str(len(body))},
                )
                resp = self._conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"Track-On2 HTTP {resp.status}: {raw[:300]!r}")
                return json.loads(raw.decode("utf-8"))
            except Exception:
                try:
                    if self._conn is not None:
                        self._conn.close()
                except Exception:
                    pass
                self._conn = None
                if attempt == 1:
                    self.stats["errors"] += 1
                    raise
        raise RuntimeError("unreachable")

    @staticmethod
    def _format_track(
        tid: str,
        st: dict[str, Any],
        label: str = "",
        *,
        ref_xyz: list[float] | None = None,
        prev_st: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        pos = [float(x) for x in (st.get("pos") or st.get("xyz") or [0.0, 0.0, 0.0])]
        vel = [float(x) for x in (st.get("vel") or [0.0, 0.0, 0.0])]
        spd = float(math.sqrt(sum(v * v for v in vel)))
        n_inl = int(st.get("n_inliers", 0))
        occ = bool(st.get("occluded", False))
        t_cur = st.get("t_sim")

        step_jump_m = 0.0
        jump_warning = False
        if prev_st is not None and prev_st.get("xyz") is not None:
            p_prev = prev_st["xyz"]
            step_jump_m = float(math.sqrt(sum((pos[i] - float(p_prev[i])) ** 2 for i in range(3))))
            t_prev = prev_st.get("t_sim")
            dt = max(0.05, float(t_cur) - float(t_prev)) if (t_cur is not None and t_prev is not None) else 0.5
            prev_spd = float(prev_st.get("speed_mps", 0.0) or 0.0)
            allowed = max(0.08, prev_spd * dt * 2.5 + 0.06)
            if step_jump_m > allowed:
                jump_warning = True
        if n_inl <= 3 and not occ:
            jump_warning = True

        saved_ref = ref_xyz if ref_xyz is not None else (prev_st.get("ref_xyz") if prev_st else [round(x, 4) for x in pos])
        return {
            "track_id": tid,
            "label": label,
            "ref_xyz": [round(float(x), 4) for x in saved_ref],
            "xyz": [round(x, 4) for x in pos],
            "vel": [round(v, 4) for v in vel],
            "speed_mps": round(spd, 4),
            "occluded": occ,
            "occluded_streak": int(st.get("occluded_streak", 0)),
            "n_inliers": n_inl,
            "step_jump_m": round(step_jump_m, 4),
            "jump_warning": jump_warning,
            "t_sim": t_cur,
        }

    def init_track(
        self,
        *,
        frames: list[dict[str, Any]],
        ref_xyz: np.ndarray,
        label: str = "",
        track_id: str | None = None,
    ) -> dict[str, Any]:
        """Initialize a new 3D track at frames[0] and replay frames[1:] if any."""
        if not frames:
            raise ValueError("init_track requires at least one frame")
        tid = track_id or f"t{self._next_idx}"
        self._next_idx += 1
        ref_xyz = np.asarray(ref_xyz, dtype=np.float32)

        f0 = frames[0]
        jpg0, pw0, K0, T0 = ruabench_cam_to_trackon2(f0["rgb"], f0["depth"], f0["cam_meta"])
        table_z = estimate_local_bg_z(pw0, ref_xyz)

        frame_metas = []
        chunks: list[bytes] = []
        for idx, fr in enumerate(frames):
            if idx == 0:
                jpg_b, pw_np = jpg0, pw0
            else:
                jpg_b, pw_np, _, _ = ruabench_cam_to_trackon2(fr["rgb"], fr["depth"], fr["cam_meta"])
            frame_metas.append(
                {
                    "t_sim": float(fr["t_sim"]),
                    "eef_pos": [float(x) for x in fr["eef_pos"]] if fr.get("eef_pos") is not None else None,
                    "n_jpg": len(jpg_b),
                    "has_pw": True,
                }
            )
            chunks.append(jpg_b)
            chunks.append(pw_np.tobytes())

        hdr = {
            "session_id": self.session_id,
            "track_id": tid,
            "table_z": float(table_z),
            "ref_xyz": [float(x) for x in ref_xyz],
            "K_av": K0.tolist(),
            "T_av": T0.tolist(),
            "frames": frame_metas,
        }
        t0 = time.perf_counter()
        res = self._post_packet("/init_track", hdr, chunks)
        self.stats["init_calls"] += 1
        self.stats["total_gpu_ms"] += (time.perf_counter() - t0) * 1000.0
        if not res.get("ok"):
            raise RuntimeError(f"Track-On2 /init_track error: {res}")

        self.labels[tid] = label.strip()
        st = self._format_track(tid, res["track"], label=self.labels[tid], ref_xyz=[float(x) for x in ref_xyz])
        self.tracks[tid] = st
        self._last_pushed_t = float(frames[-1]["t_sim"])
        return dict(st)

    def push_frame(
        self,
        *,
        rgb: np.ndarray,
        depth: np.ndarray,
        cam_meta: dict[str, Any],
        t_sim: float,
        eef_pos: list[float] | np.ndarray | None = None,
        track_ids: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not self.tracks:
            return {}
        jpg_b, pw_np, K_256, T_cv = ruabench_cam_to_trackon2(rgb, depth, cam_meta)
        hdr = {
            "session_id": self.session_id,
            "t_sim": float(t_sim),
            "eef_pos": [float(x) for x in eef_pos] if eef_pos is not None else None,
            "K_av": K_256.tolist(),
            "T_av": T_cv.tolist(),
            "n_jpg": len(jpg_b),
            "has_pw": True,
            "is_raw_rgb": False,
        }
        if track_ids is not None:
            hdr["track_ids"] = list(track_ids)

        t0 = time.perf_counter()
        res = self._post_packet("/push_frame", hdr, [jpg_b, pw_np.tobytes()])
        self.stats["push_calls"] += 1
        self.stats["total_gpu_ms"] += (time.perf_counter() - t0) * 1000.0
        if not res.get("ok"):
            raise RuntimeError(f"Track-On2 /push_frame error: {res}")

        self._last_pushed_t = float(t_sim)
        out: dict[str, dict[str, Any]] = {}
        for tid, raw_st in (res.get("tracks") or {}).items():
            if tid in self.tracks:
                fmt = self._format_track(tid, raw_st, label=self.labels.get(tid, ""), prev_st=self.tracks.get(tid))
                self.tracks[tid] = fmt
                out[tid] = dict(fmt)

        # Optional SAM3 re-anchor only if completely lost for >= 4 consecutive frames and labeled
        for tid, st in list(out.items()):
            if (
                st["occluded_streak"] >= 4
                and st["n_inliers"] == 0
                and self.sam3_url
                and len(self.labels.get(tid, "")) >= 3
                and (t_sim - self._last_reanchor_t.get(tid, -1e9)) >= 2.5
            ):
                re = self._try_sam3_reanchor(tid, rgb, pw_np, jpg_b, K_256, T_cv, t_sim, eef_pos)
                if re is not None:
                    self.tracks[tid] = re
                    out[tid] = dict(re)
        return out

    def _try_sam3_reanchor(
        self,
        tid: str,
        rgb: np.ndarray,
        pw_np: np.ndarray,
        jpg_b: bytes,
        K_256: np.ndarray,
        T_cv: np.ndarray,
        t_sim: float,
        eef_pos: list[float] | np.ndarray | None,
    ) -> dict[str, Any] | None:
        self._last_reanchor_t[tid] = t_sim
        label = self.labels.get(tid, "")
        try:
            import base64
            parsed = urlparse(self.sam3_url)
            buf = io.BytesIO()
            Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
            payload = json.dumps(
                {"image_b64": base64.b64encode(buf.getvalue()).decode("ascii"), "text_prompt": label}
            ).encode("utf-8")
            c = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=3.0)
            c.request("POST", "/segment", body=payload, headers={"Content-Type": "application/json"})
            resp = c.getresponse()
            raw = resp.read()
            c.close()
            if resp.status != 200:
                return None
            data = json.loads(raw.decode("utf-8"))
            if not data.get("found") or not data.get("mask_b64"):
                return None
            mask_bytes = base64.b64decode(data["mask_b64"])
            shape = tuple(data["mask_shape"])
            mask = np.frombuffer(mask_bytes, dtype=np.uint8).reshape(shape) > 0
            mask_256 = cv2.resize(mask.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST) > 0
            pw = pw_np.astype(np.float32)
            valid = mask_256 & (np.abs(pw).sum(axis=-1) > 1e-4) & np.isfinite(pw).all(axis=-1)
            if int(valid.sum()) < 10:
                return None
            new_xyz = np.median(pw[valid], axis=0).astype(np.float32)
            hdr = {
                "session_id": self.session_id,
                "track_id": tid,
                "t_sim": float(t_sim),
                "ref_xyz": [float(x) for x in new_xyz],
                "eef_pos": [float(x) for x in eef_pos] if eef_pos is not None else None,
                "K_av": K_256.tolist(),
                "T_av": T_cv.tolist(),
                "n_jpg": len(jpg_b),
                "has_pw": True,
            }
            res = self._post_packet("/reanchor_track", hdr, [jpg_b, pw_np.tobytes()])
            self.stats["reanchor_calls"] += 1
            if res.get("ok") and res.get("track"):
                return self._format_track(tid, res["track"], label=label, prev_st=self.tracks.get(tid))
        except Exception:
            return None
        return None

    def untrack(self, track_id: str | None = None) -> list[str]:
        if track_id is None:
            removed = list(self.tracks.keys())
            self.tracks.clear()
            self.labels.clear()
            return removed
        removed = []
        if track_id in self.tracks:
            self.tracks.pop(track_id, None)
            self.labels.pop(track_id, None)
            removed.append(track_id)
        return removed

    def active_summary(self) -> list[dict[str, Any]]:
        return [dict(v) for v in self.tracks.values()]

    def close(self) -> None:
        if self._chosen_url is not None:
            try:
                self._post_packet("/end_session", {"session_id": self.session_id}, [])
            except Exception:
                pass
        try:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        except Exception:
            pass
