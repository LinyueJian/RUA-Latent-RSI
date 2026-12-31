"""General-purpose 3D geometric perception for VISTA v3.

Provides:
1. Exact calibrated camera ray casting & 2-view epipolar triangulation (works even when depth is 100% NaN
   on transparent glassware, flames, or thin specular rods).
2. Live SAM3 (:8790) text/point segmentation lifted to MAD-filtered 3D Oriented Bounding Boxes (OBB)
   with PCA principal/minor axes and recommended top-down Panda grasp quaternions.
"""

from __future__ import annotations

import base64
import json
import math
import urllib.error
import urllib.request
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .tracker_client import quat_wxyz_to_rotmat


def unpack_sam3_mask(packed: dict[str, Any]) -> np.ndarray:
    shape = tuple(int(v) for v in packed["shape"])
    bits = np.frombuffer(base64.b64decode(packed["bits"]), dtype=np.uint8)
    return np.unpackbits(bits)[: shape[0] * shape[1]].reshape(shape).astype(bool)


def pixel_ray_world(cam_meta: dict[str, Any], row: float, col: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin_world, unit_dir_world) for pixel (row, col) using RUABench OpenGL camera convention."""
    K = np.asarray(cam_meta["intrinsic_matrix"], dtype=np.float64)
    d_cam = np.linalg.solve(K, np.array([float(col), float(row), 1.0])) * np.array([1.0, -1.0, -1.0])
    pose = np.asarray(cam_meta["pose"], dtype=np.float64)
    origin = pose[:3].copy()
    d_world = quat_wxyz_to_rotmat(pose[3:]) @ d_cam
    norm = float(np.linalg.norm(d_world))
    if norm < 1e-12:
        raise ValueError("degenerate camera ray")
    return origin, d_world / norm


def project_world_to_pixel(cam_meta: dict[str, Any], p_world: np.ndarray) -> tuple[float, float, float]:
    """Project world XYZ into (row, col, depth_m) in RUABench OpenGL camera convention."""
    pose = np.asarray(cam_meta["pose"], dtype=np.float64)
    R_gl = quat_wxyz_to_rotmat(pose[3:])
    p_cam = R_gl.T @ (np.asarray(p_world, dtype=np.float64) - pose[:3])
    p_cv = p_cam * np.array([1.0, -1.0, -1.0])
    z = float(p_cv[2])
    if z <= 1e-6:
        return float("nan"), float("nan"), z
    K = np.asarray(cam_meta["intrinsic_matrix"], dtype=np.float64)
    uvw = K @ p_cv
    return float(uvw[1] / uvw[2]), float(uvw[0] / uvw[2]), z


def triangulate_two_views(
    cam_a: dict[str, Any],
    pt_a_rc: tuple[float, float],
    cam_b: dict[str, Any],
    pt_b_rc: tuple[float, float],
) -> dict[str, Any]:
    """Closed-form two-ray epipolar triangulation from two calibrated views (zero depth dependency)."""
    o1, d1 = pixel_ray_world(cam_a, pt_a_rc[0], pt_a_rc[1])
    o2, d2 = pixel_ray_world(cam_b, pt_b_rc[0], pt_b_rc[1])
    w0 = o1 - o2
    b = float(np.clip(np.dot(d1, d2), -1.0, 1.0))
    angle_deg = math.degrees(math.acos(abs(b)))
    denom = 1.0 - b * b
    if denom < 1e-6:
        return {
            "reliable": False,
            "reason": "nearly_parallel_rays",
            "baseline_angle_deg": round(angle_deg, 2),
        }
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    t1 = (b * e - d) / denom
    t2 = (e - b * d) / denom
    p1 = o1 + t1 * d1
    p2 = o2 + t2 * d2
    mid = 0.5 * (p1 + p2)
    skew = float(np.linalg.norm(p1 - p2))
    reliable = bool(t1 > 0.03 and t2 > 0.03 and skew <= 0.025 and angle_deg >= 5.0)
    reason = "ok"
    if t1 <= 0.03 or t2 <= 0.03:
        reason = "behind_camera"
    elif angle_deg < 5.0:
        reason = "narrow_baseline_angle"
    elif skew > 0.025:
        reason = "high_ray_skew_possible_mismatch"
    return {
        "xyz": [round(float(x), 5) for x in mid],
        "ray_skew_m": round(skew, 5),
        "baseline_angle_deg": round(angle_deg, 2),
        "depths_m": [round(float(t1), 4), round(float(t2), 4)],
        "reliable": reliable,
        "reason": reason,
    }


def _sam3_post(
    arr: np.ndarray,
    *,
    sam3_url: str,
    text_prompt: str | None,
    point_rc: list[int] | None,
    top_k: int,
    min_score: float,
    timeout_s: float,
) -> list[dict[str, Any]]:
    """Single SAM3 HTTP /segment call; server requires strictly ONE of text_prompt or point=[row, col]."""
    payload = {
        "top_k": max(1, min(10, int(top_k))),
        "shape": list(arr.shape),
        "pixels": base64.b64encode(arr.tobytes()).decode("ascii"),
        "text_prompt": text_prompt,
        "point": point_rc,
        "min_score": max(0.0, min(1.0, float(min_score))),
    }
    req = urllib.request.Request(
        sam3_url.rstrip("/") + "/segment",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:240]
        except Exception:
            pass
        raise RuntimeError(f"SAM3 HTTP {exc.code}: {detail or exc.reason}") from exc

    def _box_from_mask(mask: np.ndarray, raw_box: Any) -> list[float]:
        if raw_box:
            return [round(float(x), 1) for x in raw_box]
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return []
        return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    cands = data.get("candidates") or []
    out: list[dict[str, Any]] = []
    if cands:
        for c in cands[:top_k]:
            if isinstance(c, dict) and c.get("mask") is not None:
                m = unpack_sam3_mask(c["mask"])
                out.append({
                    "score": float(c.get("score", 0.0)),
                    "box_xyxy": _box_from_mask(m, c.get("box")),
                    "mask": m,
                })
    elif data.get("found") and data.get("mask") is not None:
        m = unpack_sam3_mask(data["mask"])
        out.append({
            "score": float(data.get("score", 0.0)),
            "box_xyxy": _box_from_mask(m, data.get("box")),
            "mask": m,
        })
    return out


def _mask_contains_or_near(mask: np.ndarray, row: int, col: int, radius: int = 8) -> tuple[bool, float]:
    """Check whether mask contains (row, col) (or within `radius` px) and return nearest pixel dist."""
    h, w = mask.shape[:2]
    r0 = max(0, row - radius)
    r1 = min(h, row + radius + 1)
    c0 = max(0, col - radius)
    c1 = min(w, col + radius + 1)
    if mask[row, col]:
        return True, 0.0
    patch = mask[r0:r1, c0:c1]
    if patch.any():
        ys, xs = np.nonzero(patch)
        dists = np.hypot((ys + r0) - row, (xs + c0) - col)
        return True, float(dists.min())
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return False, 1e9
    return False, float(np.hypot(ys.mean() - row, xs.mean() - col))


def sam3_segment(
    rgb: np.ndarray,
    *,
    sam3_url: str = "http://127.0.0.1:8790",
    text_prompt: str | None = None,
    point_rc: tuple[float, float] | None = None,
    top_k: int = 3,
    min_score: float = 0.25,
    timeout_s: float = 12.0,
) -> list[dict[str, Any]]:
    """Query live SAM3 HTTP server (:8790/segment) with text prompt, [row, col] point, or BOTH.

    SAM3's /segment endpoint treats text_prompt and point=[row, col] as mutually exclusive.
    When BOTH are supplied, we first run text grounding (top_k>=6) and select candidates covering
    (or within 8 px of) `point_rc`; if no text mask covers the click, we seamlessly fall back to
    SAM3's interactive point prompt (reusing the server's cached image embedding, ~70 ms).
    """
    arr = np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)[..., :3])
    h, w = arr.shape[:2]
    clean_text = text_prompt.strip() if isinstance(text_prompt, str) and text_prompt.strip() else None
    clamped_rc: list[int] | None = None
    if point_rc is not None:
        r = max(0, min(h - 1, int(round(float(point_rc[0])))))
        c = max(0, min(w - 1, int(round(float(point_rc[1])))))
        clamped_rc = [r, c]

    if clean_text is None and clamped_rc is None:
        raise ValueError("provide text_prompt and/or point_rc=[row, col]")

    # Case 1: Point-only
    if clean_text is None:
        return _sam3_post(
            arr, sam3_url=sam3_url, text_prompt=None, point_rc=clamped_rc,
            top_k=1, min_score=min_score, timeout_s=timeout_s,
        )

    # Case 2: Text-only
    if clamped_rc is None:
        return _sam3_post(
            arr, sam3_url=sam3_url, text_prompt=clean_text, point_rc=None,
            top_k=top_k, min_score=min_score, timeout_s=timeout_s,
        )

    # Case 3: BOTH text_prompt AND point_rc — disambiguate text candidates with click, else point fallback
    text_cands = _sam3_post(
        arr, sam3_url=sam3_url, text_prompt=clean_text, point_rc=None,
        top_k=max(int(top_k), 6), min_score=min_score, timeout_s=timeout_s,
    )
    hits: list[tuple[float, float, dict[str, Any]]] = []
    for cand in text_cands:
        near, dist_px = _mask_contains_or_near(cand["mask"], clamped_rc[0], clamped_rc[1], radius=8)
        if near:
            hits.append((dist_px, -cand["score"], cand))
    if hits:
        hits.sort(key=lambda x: (x[0], x[1]))
        return [h[2] for h in hits[: max(1, int(top_k))]]

    # Fallback to interactive point prompt at the exact [row, col] click
    pt_cands = _sam3_post(
        arr, sam3_url=sam3_url, text_prompt=None, point_rc=clamped_rc,
        top_k=1, min_score=min_score, timeout_s=timeout_s,
    )
    if pt_cands:
        return pt_cands
    return text_cands[: max(1, int(top_k))]


def top_down_quat_for_yaw(yaw_rad: float) -> list[float]:
    """Panda top-down [0, 1, 0, 0] rotated by yaw_rad about world +Z (wxyz)."""
    R_base = quat_wxyz_to_rotmat(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64))
    R = Rotation.from_rotvec([0.0, 0.0, float(yaw_rad)]).as_matrix() @ R_base
    q = Rotation.from_matrix(R).as_quat(scalar_first=True)
    return [round(float(x), 5) for x in q]


def mask_to_3d_obb(
    mask: np.ndarray,
    depth_m: np.ndarray,
    cam_meta: dict[str, Any],
    *,
    min_valid_pts: int = 12,
) -> dict[str, Any]:
    """Lift a 2D boolean mask + depth map to a MAD-filtered 3D Oriented Bounding Box (OBB)."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m)
    area = int(len(ys))
    if area == 0:
        return {"valid": False, "mask_area_px": 0, "transparent_or_depth_missing": True}

    r_min, r_max = int(ys.min()), int(ys.max())
    c_min, c_max = int(xs.min()), int(xs.max())
    rc_center = [round(float(ys.mean()), 1), round(float(xs.mean()), 1)]

    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.shape[:2] != m.shape[:2]:
        sy = depth.shape[0] / float(m.shape[0])
        sx = depth.shape[1] / float(m.shape[1])
        ys_d = np.clip(np.round(ys * sy).astype(int), 0, depth.shape[0] - 1)
        xs_d = np.clip(np.round(xs * sx).astype(int), 0, depth.shape[1] - 1)
        zs = depth[ys_d, xs_d]
    else:
        zs = depth[ys, xs]

    fin = np.isfinite(zs) & (zs > 0.04) & (zs < 5.0)
    valid_ratio = float(fin.sum()) / float(max(1, area))
    if int(fin.sum()) < min_valid_pts:
        return {
            "valid": False,
            "mask_area_px": area,
            "pixel_center_rc": rc_center,
            "pixel_bbox_rcrc": [r_min, c_min, r_max, c_max],
            "valid_depth_ratio": round(valid_ratio, 3),
            "transparent_or_depth_missing": True,
            "hint": "Depth missing/sparse on this object (likely transparent/specular). Use robo.triangulate_2view(pt_a, pt_b) across agentview & wrist!",
        }

    idx = np.nonzero(fin)[0]
    if len(idx) > 4000:
        idx = idx[np.linspace(0, len(idx) - 1, 4000).astype(int)]
    us = xs[idx].astype(np.float64)
    vs = ys[idx].astype(np.float64)
    z_v = zs[idx]

    K = np.asarray(cam_meta["intrinsic_matrix"], dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pose = np.asarray(cam_meta["pose"], dtype=np.float64)
    R_cv = quat_wxyz_to_rotmat(pose[3:]) @ np.diag([1.0, -1.0, -1.0])
    cam_pts = np.stack([(us - cx) / fx * z_v, (vs - cy) / fy * z_v, z_v], axis=-1)
    pts = cam_pts @ R_cv.T + pose[:3][None, :]

    med = np.median(pts, axis=0)
    dists = np.linalg.norm(pts - med[None, :], axis=-1)
    mad = float(np.median(dists))
    keep = dists <= max(0.025, 2.8 * mad)
    if int(keep.sum()) >= min_valid_pts:
        pts = pts[keep]

    z_min = float(np.percentile(pts[:, 2], 3))
    z_max = float(np.percentile(pts[:, 2], 97))
    top_sel = pts[:, 2] >= np.percentile(pts[:, 2], 82)
    top_center = np.array([
        float(np.median(pts[top_sel, 0])),
        float(np.median(pts[top_sel, 1])),
        z_max,
    ])
    center = np.array([
        float(np.median(pts[:, 0])),
        float(np.median(pts[:, 1])),
        0.5 * (z_min + z_max),
    ])

    xy = pts[:, :2] - center[:2][None, :]
    cov = (xy.T @ xy) / max(1, len(xy) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major_vec = eigvecs[:, 1]
    minor_vec = eigvecs[:, 0]
    proj_maj = xy @ major_vec
    proj_min = xy @ minor_vec
    length_m = float(np.percentile(proj_maj, 97) - np.percentile(proj_maj, 3))
    width_m = float(np.percentile(proj_min, 97) - np.percentile(proj_min, 3))
    height_m = max(0.0, z_max - z_min)

    principal_yaw = float(math.atan2(major_vec[1], major_vec[0]))
    rec_quats = [top_down_quat_for_yaw(principal_yaw), top_down_quat_for_yaw(principal_yaw + math.pi)]

    return {
        "valid": True,
        "mask_area_px": area,
        "pixel_center_rc": rc_center,
        "pixel_bbox_rcrc": [r_min, c_min, r_max, c_max],
        "valid_depth_ratio": round(valid_ratio, 3),
        "transparent_or_depth_missing": bool(valid_ratio < 0.35),
        "center_xyz": [round(float(x), 4) for x in center],
        "top_center_xyz": [round(float(x), 4) for x in top_center],
        "z_min": round(z_min, 4),
        "z_max": round(z_max, 4),
        "extents_lwh_m": [round(length_m, 4), round(width_m, 4), round(height_m, 4)],
        "principal_yaw_rad": round(principal_yaw, 4),
        "grasp_width_m": round(width_m, 4),
        "recommended_top_quats": rec_quats,
    }
