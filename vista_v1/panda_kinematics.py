"""Pure-NumPy 7-DoF Franka Emika Panda kinematics, Jacobian DLS IK, and path generators.

Built directly from the official RUABench Franka URDF joint chain (zero external dependencies
beyond numpy/scipy) and auto-calibrates world-to-base transform from live robot_state so it is
sub-millimetre exact across all scenes.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


# Official Franka Panda URDF limits (from cuRobo franka_panda.urdf)
PANDA_JOINT_NAMES: tuple[str, ...] = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
)

PANDA_JOINT_LOWER = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
    dtype=np.float64,
)
PANDA_JOINT_UPPER = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    dtype=np.float64,
)
PANDA_JOINT_MID = 0.5 * (PANDA_JOINT_LOWER + PANDA_JOINT_UPPER)
PANDA_JOINT_VEL_LIMIT = np.array(
    [2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100],
    dtype=np.float64,
)

# Default Panda single-arm base in RUABench world frame (panda_single.yaml)
DEFAULT_WORLD_TO_BASE = np.eye(4, dtype=np.float64)
DEFAULT_WORLD_TO_BASE[:3, 3] = np.array([-0.56, 0.0, 0.852], dtype=np.float64)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _tf(xyz: tuple[float, float, float], rx: float = 0.0, rz: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if rx != 0.0 and rz != 0.0:
        T[:3, :3] = _rot_z(rz) @ _rot_x(rx)
    elif rx != 0.0:
        T[:3, :3] = _rot_x(rx)
    elif rz != 0.0:
        T[:3, :3] = _rot_z(rz)
    T[:3, 3] = xyz
    return T


# Precomputed fixed URDF joint-origin transforms (parent_link -> joint_frame before joint rotation)
_HALF_PI = 0.5 * math.pi
_T_ORIGIN: tuple[np.ndarray, ...] = (
    _tf((0.0, 0.0, 0.333), rx=0.0),           # joint1: link0 -> link1
    _tf((0.0, 0.0, 0.0), rx=-_HALF_PI),       # joint2: link1 -> link2
    _tf((0.0, -0.316, 0.0), rx=_HALF_PI),     # joint3: link2 -> link3
    _tf((0.0825, 0.0, 0.0), rx=_HALF_PI),     # joint4: link3 -> link4
    _tf((-0.0825, 0.384, 0.0), rx=-_HALF_PI), # joint5: link4 -> link5
    _tf((0.0, 0.0, 0.0), rx=_HALF_PI),        # joint6: link5 -> link6
    _tf((0.088, 0.0, 0.0), rx=_HALF_PI),      # joint7: link6 -> link7
)
# Fixed link7 -> link8 (0,0,0.107) -> panda_hand (rz = -pi/4)
_T_LINK7_TO_HAND = _tf((0.0, 0.0, 0.107), rz=-0.25 * math.pi)


def quat_wxyz_to_rot(q_wxyz: Iterable[float]) -> np.ndarray:
    q = np.asarray(list(q_wxyz), dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        raise ValueError("zero quaternion")
    q = q / n
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)


def pose_to_mat(pos: Iterable[float], quat_wxyz: Iterable[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_wxyz_to_rot(quat_wxyz)
    T[:3, 3] = np.asarray(list(pos), dtype=np.float64)
    return T


def fk_base_to_hand(q: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return (T_base_hand, [T_base_joint1, ..., T_base_joint7]) after applying joint angles q[0..6]."""
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape[0] < 7:
        raise ValueError(f"expected at least 7 joints, got {q_arr.shape}")
    T = np.eye(4, dtype=np.float64)
    joint_frames: list[np.ndarray] = []
    for i in range(7):
        T = T @ _T_ORIGIN[i]
        # Revolute about local Z axis
        c, s = math.cos(float(q_arr[i])), math.sin(float(q_arr[i]))
        Rz = np.array(
            [[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        T = T @ Rz
        joint_frames.append(T)
    T_hand = T @ _T_LINK7_TO_HAND
    return T_hand, joint_frames


def calibrate_world_to_base(
    q_obs: Iterable[float],
    hand_pos_obs: Iterable[float],
    hand_quat_wxyz_obs: Iterable[float],
) -> np.ndarray:
    """Compute exact T_world_base from a live (q, hand_position, hand_quaternion) observation."""
    T_wh = pose_to_mat(hand_pos_obs, hand_quat_wxyz_obs)
    T_bh, _ = fk_base_to_hand(np.asarray(list(q_obs)[:7], dtype=np.float64))
    T_bh_inv = np.eye(4, dtype=np.float64)
    R_bh = T_bh[:3, :3]
    T_bh_inv[:3, :3] = R_bh.T
    T_bh_inv[:3, 3] = -(R_bh.T @ T_bh[:3, 3])
    T_wb = T_wh @ T_bh_inv
    # Re-orthonormalize rotation matrix against tiny float drift
    U, _, Vt = np.linalg.svd(T_wb[:3, :3])
    R_clean = U @ Vt
    if np.linalg.det(R_clean) < 0:
        U[:, -1] *= -1
        R_clean = U @ Vt
    T_wb[:3, :3] = R_clean
    return T_wb


def fk_panda_hand(
    q: Iterable[float],
    T_world_base: np.ndarray = DEFAULT_WORLD_TO_BASE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (pos_3, R_3x3, quat_wxyz_4, T_world_hand_4x4)."""
    T_bh, _ = fk_base_to_hand(np.asarray(list(q)[:7], dtype=np.float64))
    T_wh = T_world_base @ T_bh
    pos = T_wh[:3, 3].copy()
    R = T_wh[:3, :3].copy()
    return pos, R, rot_to_quat_wxyz(R), T_wh


def jacobian_panda_hand(
    q: Iterable[float],
    T_world_base: np.ndarray = DEFAULT_WORLD_TO_BASE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (J_6x7, pos_3, R_3x3) in world frame."""
    T_bh, j_frames = fk_base_to_hand(np.asarray(list(q)[:7], dtype=np.float64))
    T_wh = T_world_base @ T_bh
    p_ee = T_wh[:3, 3]
    R_ee = T_wh[:3, :3]
    J = np.zeros((6, 7), dtype=np.float64)
    for i in range(7):
        T_wj = T_world_base @ j_frames[i]
        z_i = T_wj[:3, 2]
        p_i = T_wj[:3, 3]
        J[:3, i] = np.cross(z_i, p_ee - p_i)
        J[3:, i] = z_i
    return J, p_ee, R_ee


def orientation_error_rotvec(R_cur: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """World-frame rotation vector e_w such that exp([e_w]x) @ R_cur == R_target."""
    R_err = R_target @ R_cur.T
    return Rotation.from_matrix(R_err).as_rotvec()


def clamp_panda_joints(q: np.ndarray, margin: float = 0.008) -> np.ndarray:
    return np.clip(q, PANDA_JOINT_LOWER + margin, PANDA_JOINT_UPPER - margin)


def joint_limit_diagnostics(q: Iterable[float], warn_margin_rad: float = 0.15) -> list[dict]:
    """List joints within `warn_margin_rad` (~8.6 deg) of URDF hard limits."""
    q_arr = np.asarray(list(q)[:7], dtype=np.float64)
    warnings: list[dict] = []
    for i in range(7):
        d_lo = float(q_arr[i] - PANDA_JOINT_LOWER[i])
        d_hi = float(PANDA_JOINT_UPPER[i] - q_arr[i])
        margin = min(d_lo, d_hi)
        if margin <= warn_margin_rad:
            side = "lower" if d_lo <= d_hi else "upper"
            warnings.append(
                {
                    "joint": PANDA_JOINT_NAMES[i],
                    "val_rad": round(float(q_arr[i]), 3),
                    "limit_rad": round(float(PANDA_JOINT_LOWER[i] if side == "lower" else PANDA_JOINT_UPPER[i]), 3),
                    "side": side,
                    "margin_deg": round(math.degrees(max(0.0, margin)), 1),
                }
            )
    return warnings


def solve_ik_dls(
    target_pos: Iterable[float],
    target_R: np.ndarray,
    q_init: Iterable[float],
    *,
    T_world_base: np.ndarray = DEFAULT_WORLD_TO_BASE,
    max_iter: int = 80,
    pos_tol: float = 2e-4,
    ori_tol: float = 2e-3,
    damping: float = 0.04,
    nullspace_gain: float = 0.12,
    max_dq_per_iter: float = 0.25,
) -> tuple[np.ndarray, float, float, bool]:
    """Damped-least-squares 7-DoF IK with nullspace joint-limit centering.

    Returns (q_sol, pos_err_m, ori_err_rad, converged).
    """
    p_tgt = np.asarray(list(target_pos), dtype=np.float64)
    q = clamp_panda_joints(np.asarray(list(q_init)[:7], dtype=np.float64))
    best_q = q.copy()
    best_cost = float("inf")
    I6 = np.eye(6, dtype=np.float64)
    I7 = np.eye(7, dtype=np.float64)

    for _ in range(max_iter):
        J, p_cur, R_cur = jacobian_panda_hand(q, T_world_base)
        e_p = p_tgt - p_cur
        e_w = orientation_error_rotvec(R_cur, target_R)
        pos_err = float(np.linalg.norm(e_p))
        ori_err = float(np.linalg.norm(e_w))
        cost = pos_err + 0.15 * ori_err
        if cost < best_cost:
            best_cost = cost
            best_q = q.copy()
        if pos_err <= pos_tol and ori_err <= ori_tol:
            return q, pos_err, ori_err, True

        # Cap per-iteration task error for smooth convergence on long targets
        if pos_err > 0.12:
            e_p = e_p * (0.12 / pos_err)
        if ori_err > 0.45:
            e_w = e_w * (0.45 / ori_err)
        err = np.concatenate([e_p, e_w])

        # Adaptive damping & nullspace taper near target for sub-millimetre precision
        lam = damping if pos_err > 0.02 else max(0.005, damping * (pos_err / 0.02))
        JJt = J @ J.T
        J_pinv = J.T @ np.linalg.solve(JJt + (lam * lam) * I6, I6)
        dq_task = J_pinv @ err

        eff_null = nullspace_gain if pos_err > 0.015 else 0.0
        if eff_null > 0.0:
            span = 0.5 * (PANDA_JOINT_UPPER - PANDA_JOINT_LOWER)
            norm_off = (PANDA_JOINT_MID - q) / np.maximum(span, 1e-3)
            dq_null = (I7 - J_pinv @ J) @ (eff_null * norm_off)
        else:
            dq_null = 0.0

        dq = dq_task + dq_null
        max_step = float(np.max(np.abs(dq)))
        if max_step > max_dq_per_iter:
            dq = dq * (max_dq_per_iter / max_step)
        q = clamp_panda_joints(q + dq)

    _, p_fin, R_fin = jacobian_panda_hand(best_q, T_world_base)
    pos_err = float(np.linalg.norm(p_tgt - p_fin))
    ori_err = float(np.linalg.norm(orientation_error_rotvec(R_fin, target_R)))
    return best_q, pos_err, ori_err, (pos_err <= max(pos_tol * 5, 0.005) and ori_err <= max(ori_tol * 5, 0.03))


def _densify_joint_path(
    q_waypoints: list[np.ndarray],
    *,
    max_joint_vel_rad_s: float = 1.6,
    dt: float = 0.05,
) -> list[np.ndarray]:
    """Subdivide any segment whose joint delta exceeds per-step velocity limits."""
    if len(q_waypoints) <= 1:
        return list(q_waypoints)
    vel_lim = np.minimum(PANDA_JOINT_VEL_LIMIT * 0.75, float(max_joint_vel_rad_s))
    max_dq = np.maximum(vel_lim * float(dt), 1e-3)
    out: list[np.ndarray] = []
    prev = q_waypoints[0]
    for nxt in q_waypoints[1:]:
        diff = nxt - prev
        n_sub = max(1, int(math.ceil(float(np.max(np.abs(diff) / max_dq)))))
        for k in range(1, n_sub + 1):
            out.append(clamp_panda_joints(prev + (k / n_sub) * diff))
        prev = nxt
    return out


def _minimum_jerk(u: float) -> float:
    """Quintic minimum-jerk S-curve s(u)=10u^3-15u^4+6u^5 with zero start/end velocity and accel."""
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def generate_linear_joint_path(
    q_start: Iterable[float],
    target_pos: Iterable[float],
    target_R: np.ndarray,
    *,
    T_world_base: np.ndarray = DEFAULT_WORLD_TO_BASE,
    step_m: float = 0.015,
    max_ori_step_rad: float = 0.06,
    max_joint_vel_rad_s: float = 1.5,
    dt: float = 0.05,
) -> tuple[list[np.ndarray], float, float, bool]:
    """Generate a minimum-jerk S-curve 20 Hz continuous Cartesian straight-line + SLERP trajectory."""
    q0 = clamp_panda_joints(np.asarray(list(q_start)[:7], dtype=np.float64))
    p0, R0, _, _ = fk_panda_hand(q0, T_world_base)
    p1 = np.asarray(list(target_pos), dtype=np.float64)

    dist = float(np.linalg.norm(p1 - p0))
    ori_ang = float(np.linalg.norm(orientation_error_rotvec(R0, target_R)))
    nontrivial = dist > 0.004 or ori_ang > 0.02
    scale = 1.45 if nontrivial else 1.0
    n_pos = max(1, int(math.ceil(scale * dist / max(step_m, 0.004))))
    n_ori = max(1, int(math.ceil(scale * ori_ang / max(max_ori_step_rad, 0.02))))
    n_seg = min(150, max(4 if nontrivial else 1, n_pos, n_ori))

    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([R0, target_R], axis=0)))
    raw_qs = [q0]
    q_cur = q0
    for k in range(1, n_seg + 1):
        alpha = _minimum_jerk(k / n_seg)
        p_k = (1.0 - alpha) * p0 + alpha * p1
        R_k = slerp(alpha).as_matrix()
        q_next, _, _, _ = solve_ik_dls(
            p_k,
            R_k,
            q_cur,
            T_world_base=T_world_base,
            max_iter=35 if k < n_seg else 80,
            pos_tol=5e-4 if k < n_seg else 2e-4,
            ori_tol=5e-3 if k < n_seg else 2e-3,
        )
        raw_qs.append(q_next)
        q_cur = q_next

    dense = _densify_joint_path(raw_qs, max_joint_vel_rad_s=max_joint_vel_rad_s, dt=dt)
    p_fin, R_fin, _, _ = fk_panda_hand(dense[-1] if dense else q0, T_world_base)
    pos_err = float(np.linalg.norm(p1 - p_fin))
    ori_err = float(np.linalg.norm(orientation_error_rotvec(R_fin, target_R)))
    ok = pos_err <= 0.015 and ori_err <= 0.08
    return dense, pos_err, ori_err, ok


def generate_arc_joint_path(
    q_start: Iterable[float],
    pivot_xyz: Iterable[float],
    axis: Iterable[float],
    angle_rad: float,
    *,
    T_world_base: np.ndarray = DEFAULT_WORLD_TO_BASE,
    max_angle_step_rad: float = 0.045,
    max_joint_vel_rad_s: float = 1.4,
    dt: float = 0.05,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, float, float, bool]:
    """Generate a smooth 20 Hz circular arc rotating hand around external `pivot_xyz` about `axis`."""
    q0 = clamp_panda_joints(np.asarray(list(q_start)[:7], dtype=np.float64))
    p0, R0, _, _ = fk_panda_hand(q0, T_world_base)
    piv = np.asarray(list(pivot_xyz), dtype=np.float64)
    ax = np.asarray(list(axis), dtype=np.float64)
    ax_n = float(np.linalg.norm(ax))
    if ax_n < 1e-8:
        raise ValueError("axis must be a non-zero 3D vector")
    ax = ax / ax_n
    r0 = p0 - piv

    nontrivial = abs(angle_rad) > 0.02
    scale = 1.45 if nontrivial else 1.0
    n_seg = min(150, max(4 if nontrivial else 2, int(math.ceil(scale * abs(angle_rad) / max(max_angle_step_rad, 0.015)))))
    raw_qs = [q0]
    q_cur = q0
    p_tgt = p0
    R_tgt = R0
    for k in range(1, n_seg + 1):
        theta = angle_rad * _minimum_jerk(k / n_seg)
        R_step = Rotation.from_rotvec(ax * theta).as_matrix()
        p_tgt = piv + R_step @ r0
        R_tgt = R_step @ R0
        q_next, _, _, _ = solve_ik_dls(
            p_tgt,
            R_tgt,
            q_cur,
            T_world_base=T_world_base,
            max_iter=35 if k < n_seg else 80,
            pos_tol=5e-4 if k < n_seg else 2e-4,
            ori_tol=5e-3 if k < n_seg else 2e-3,
        )
        raw_qs.append(q_next)
        q_cur = q_next

    dense = _densify_joint_path(raw_qs, max_joint_vel_rad_s=max_joint_vel_rad_s, dt=dt)
    p_fin, R_fin, _, _ = fk_panda_hand(dense[-1] if dense else q0, T_world_base)
    pos_err = float(np.linalg.norm(p_tgt - p_fin))
    ori_err = float(np.linalg.norm(orientation_error_rotvec(R_fin, R_tgt)))
    ok = pos_err <= 0.015 and ori_err <= 0.08
    return dense, p_tgt, rot_to_quat_wxyz(R_tgt), pos_err, ori_err, ok


def flip_gripper_180(quat_wxyz: Iterable[float]) -> list[float]:
    """Rotate a hand quaternion 180 deg around its local Z axis (symmetric parallel-jaw gripper)."""
    R = quat_wxyz_to_rot(quat_wxyz)
    R_flip = R @ _rot_z(math.pi)
    return rot_to_quat_wxyz(R_flip).tolist()


def orientation_candidates(
    quat_wxyz: Iterable[float],
    *,
    include_flip: bool = True,
    yaw_deg_deltas: tuple[float, ...] = (0.0, 15.0, -15.0, 30.0, -30.0),
) -> list[tuple[str, list[float]]]:
    """Return ordered (label, quat_wxyz) candidates starting with exact, 180-flip, and small local-Z yaws."""
    R0 = quat_wxyz_to_rot(quat_wxyz)
    out: list[tuple[str, list[float]]] = [("exact", rot_to_quat_wxyz(R0).tolist())]
    if include_flip:
        out.append(("flip_180", rot_to_quat_wxyz(R0 @ _rot_z(math.pi)).tolist()))
    for deg in yaw_deg_deltas:
        if abs(deg) < 1e-6:
            continue
        rad = math.radians(deg)
        out.append((f"yaw_{deg:+.0f}deg", rot_to_quat_wxyz(R0 @ _rot_z(rad)).tolist()))
        if include_flip:
            out.append((f"flip_yaw_{deg:+.0f}deg", rot_to_quat_wxyz(R0 @ _rot_z(math.pi + rad)).tolist()))
    return out


def _eval_blended_polyline(
    pts: list[np.ndarray],
    rots: list[Rotation],
    blend_radii: list[float],
    u: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a C1 corner-rounded polyline + piecewise SLERP at arc-length fraction u in [0, 1]."""
    n_seg = len(pts) - 1
    if n_seg <= 0:
        return pts[0].copy(), rots[0].as_matrix()
    seg_lens = [max(1e-6, float(np.linalg.norm(pts[i + 1] - pts[i]))) for i in range(n_seg)]
    cum = [0.0]
    for L in seg_lens:
        cum.append(cum[-1] + L)
    total_len = cum[-1]
    s = float(np.clip(u, 0.0, 1.0)) * total_len

    # Locate segment index
    idx = 0
    for i in range(n_seg):
        if s <= cum[i + 1] or i == n_seg - 1:
            idx = i
            break
    local_s = s - cum[idx]
    seg_L = seg_lens[idx]
    t_seg = float(np.clip(local_s / seg_L, 0.0, 1.0))

    # Orientation via piecewise SLERP
    slerp = Slerp([0.0, 1.0], Rotation.concatenate([rots[idx], rots[idx + 1]]))
    R_u = slerp(t_seg).as_matrix()

    # Quadratic Bezier corner blending around internal vertices pts[1..n_seg-1]
    p_u = (1.0 - t_seg) * pts[idx] + t_seg * pts[idx + 1]
    # Check blend near end vertex (idx + 1) if internal
    if idx + 1 < n_seg:
        r_b = min(blend_radii[idx + 1], 0.35 * seg_lens[idx], 0.35 * seg_lens[idx + 1])
        if r_b > 1e-4 and (seg_L - local_s) < r_b:
            p_in = pts[idx + 1] - (pts[idx + 1] - pts[idx]) * (r_b / seg_lens[idx])
            p_out = pts[idx + 1] + (pts[idx + 2] - pts[idx + 1]) * (r_b / seg_lens[idx + 1])
            tau = (r_b - (seg_L - local_s)) / (2.0 * r_b)  # in [0, 0.5]
            p_u = (1 - tau) ** 2 * p_in + 2 * (1 - tau) * tau * pts[idx + 1] + tau ** 2 * p_out
            return p_u, R_u
    # Check blend near start vertex (idx) if internal
    if idx > 0:
        r_b = min(blend_radii[idx], 0.35 * seg_lens[idx - 1], 0.35 * seg_lens[idx])
        if r_b > 1e-4 and local_s < r_b:
            p_in = pts[idx] - (pts[idx] - pts[idx - 1]) * (r_b / seg_lens[idx - 1])
            p_out = pts[idx] + (pts[idx + 1] - pts[idx]) * (r_b / seg_lens[idx])
            tau = 0.5 + local_s / (2.0 * r_b)  # in [0.5, 1.0]
            p_u = (1 - tau) ** 2 * p_in + 2 * (1 - tau) * tau * pts[idx] + tau ** 2 * p_out
            return p_u, R_u
    return p_u, R_u


def generate_blended_waypoint_path(
    q_start: Iterable[float],
    waypoints_xyz: list[np.ndarray],
    waypoints_R: list[np.ndarray],
    *,
    blend_radii: list[float] | None = None,
    T_world_base: np.ndarray = DEFAULT_WORLD_TO_BASE,
    step_m: float = 0.018,
    max_ori_step_rad: float = 0.07,
    max_joint_vel_rad_s: float = 2.0,
    dt: float = 0.05,
) -> tuple[list[np.ndarray], float, float, bool]:
    """Generate ONE continuous minimum-jerk corner-blended 20 Hz joint trajectory through N waypoints."""
    q0 = clamp_panda_joints(np.asarray(list(q_start)[:7], dtype=np.float64))
    p0, R0, _, _ = fk_panda_hand(q0, T_world_base)
    pts = [p0] + [np.asarray(p, dtype=np.float64) for p in waypoints_xyz]
    rots = [Rotation.from_matrix(R0)] + [Rotation.from_matrix(np.asarray(R, dtype=np.float64)) for R in waypoints_R]
    if blend_radii is None:
        blends = [0.0] + [0.025] * len(waypoints_xyz)
    else:
        blends = [0.0] + [max(0.0, float(b)) for b in blend_radii]
    blends[-1] = 0.0

    total_dist = sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
    total_ori = sum(
        float(np.linalg.norm(orientation_error_rotvec(rots[i].as_matrix(), rots[i + 1].as_matrix())))
        for i in range(len(rots) - 1)
    )
    if total_dist < 1e-4 and total_ori < 1e-3:
        return [], 0.0, 0.0, True

    scale = 1.35 if (total_dist > 0.005 or total_ori > 0.02) else 1.0
    n_pos = max(1, int(math.ceil(scale * total_dist / max(step_m, 0.005))))
    n_ori = max(1, int(math.ceil(scale * total_ori / max(max_ori_step_rad, 0.02))))
    n_seg = min(220, max(4, n_pos, n_ori))

    raw_qs = [q0]
    q_cur = q0
    for k in range(1, n_seg + 1):
        alpha = _minimum_jerk(k / n_seg)
        p_k, R_k = _eval_blended_polyline(pts, rots, blends, alpha)
        q_next, _, _, _ = solve_ik_dls(
            p_k,
            R_k,
            q_cur,
            T_world_base=T_world_base,
            max_iter=35 if k < n_seg else 80,
            pos_tol=5e-4 if k < n_seg else 2e-4,
            ori_tol=5e-3 if k < n_seg else 2e-3,
        )
        raw_qs.append(q_next)
        q_cur = q_next

    dense = _densify_joint_path(raw_qs, max_joint_vel_rad_s=max_joint_vel_rad_s, dt=dt)
    p_fin, R_fin, _, _ = fk_panda_hand(dense[-1] if dense else q0, T_world_base)
    pos_err = float(np.linalg.norm(pts[-1] - p_fin))
    ori_err = float(np.linalg.norm(orientation_error_rotvec(R_fin, rots[-1].as_matrix())))
    ok = pos_err <= 0.015 and ori_err <= 0.08
    return dense, pos_err, ori_err, ok
