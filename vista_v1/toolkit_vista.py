"""SingleArmVistaPyRuaToolkit: Official 17 PyRUA-Lean primitives + VISTA v2 white-box motion & Track-On2.

Design invariants:
- 100% superset of official SingleArmPyRuaToolkit (zero regression on default mode='curobo', follow=None).
- Strictly public observations and official standard actions (plan_path + joint_abs) only.
- Progressive white-box disclosure: default 1-line calls stay simple; failures return exact diagnostics
  and escape hatches (mode='linear', mode='ik_direct', dry_run, allow_yaw_flip, move_joints, rotate_about_point).
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from robots._ruabench_common.tools.primitives_single import (
    SingleArmPrimitives,
    _positive,
    _rotation,
)
from robots._ruabench_common.tools.toolkit_base import (
    BaseRUABenchPyRuaToolkit,
    BaseRUABenchToolkit,
)
from rpent.tools import ToolResult, iter_tools, tool

from .color_monitor import eval_color_monitor
from .config import VistaConfig
from .panda_kinematics import (
    DEFAULT_WORLD_TO_BASE,
    PANDA_JOINT_NAMES,
    calibrate_world_to_base,
    clamp_panda_joints,
    fk_panda_hand,
    generate_arc_joint_path,
    generate_blended_waypoint_path,
    generate_linear_joint_path,
    joint_limit_diagnostics,
    orientation_candidates,
    orientation_error_rotvec,
    quat_wxyz_to_rot,
    rot_to_quat_wxyz,
    solve_ik_dls,
    _densify_joint_path,
    _eval_blended_polyline,
    _minimum_jerk,
)
from .perception_3d import mask_to_3d_obb, sam3_segment, triangulate_two_views
from .tracker_client import ZeroTaxTrackOn2Client, back_project_world
from .visual_critic import IndependentVisualCritic
from .visual_tools import VistaVisualTools


def _extract_robot_state(obs: dict[str, Any]) -> dict[str, Any]:
    """Extract single-arm robot state from either flattened feedback (`robot_state`) or raw env.observe() (`robots[id].state`)."""
    rs = obs.get("robot_state")
    if isinstance(rs, dict) and rs:
        return rs
    robots = obs.get("robots")
    if isinstance(robots, dict) and robots:
        first_arm = next(iter(robots.values()))
        if isinstance(first_arm, dict):
            st = first_arm.get("state")
            if isinstance(st, dict) and st:
                return st
    raise RuntimeError(f"robot_state unavailable in observation keys={list(obs.keys())}")


def _obs_to_tracker_frame(obs: dict[str, Any]) -> dict[str, Any]:
    frames = obs.get("frames") or {}
    depths = obs.get("depth_frames") or {}
    cams = obs.get("cameras") or {}
    if "external" not in frames or "external" not in depths or "external" not in cams:
        raise RuntimeError("external RGB-D frame or camera calibration unavailable; ensure --depth is enabled")
    rgb = np.asarray(frames["external"])
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[..., :3]
    depth = np.asarray(depths["external"])
    rs = obs.get("robot_state")
    if rs is None and isinstance(obs.get("robots"), dict) and obs["robots"]:
        first_arm = next(iter(obs["robots"].values()))
        rs = first_arm.get("state")
    eef = rs.get("hand_position") if isinstance(rs, dict) else None
    t_sim = float(obs.get("captured_sim_time_s", obs.get("sim_time_s", 0.0)))
    return {
        "rgb": rgb,
        "depth": depth,
        "cam_meta": cams["external"],
        "t_sim": t_sim,
        "eef_pos": eef,
    }


def _record_to_tracker_frame(state: Any, step_idx: int) -> dict[str, Any]:
    rec = state.get(step_idx)
    raw_png = state.load_bytes("main.png", step=rec.step_idx)
    rgb = np.asarray(Image.open(io.BytesIO(raw_png)).convert("RGB"))
    depth = np.asarray(state.load("main-depth.npy", step=rec.step_idx))
    cam_meta = rec.state["cameras"]["external"]
    rs = rec.state.get("robot_state") or {}
    return {
        "rgb": rgb,
        "depth": depth,
        "cam_meta": cam_meta,
        "t_sim": float(rec.state.get("captured_sim_time_s", rec.state.get("sim_time_s", 0.0))),
        "eef_pos": rs.get("hand_position"),
    }


def _extract_arm_joint_names(rs: dict[str, Any]) -> list[str]:
    names = list(rs.get("joint_names") or [])
    arm_names = [n for n in names if "finger" not in n.lower()]
    if len(arm_names) >= 7:
        return arm_names[:7]
    return list(PANDA_JOINT_NAMES)


def _enrich_motion_data(
    data: dict[str, Any],
    rs: dict[str, Any],
    *,
    target_pos: np.ndarray | None = None,
    target_rot_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Attach transparent white-box pose errors, fingertip pos, jaw effort, and joint-limit margins."""
    out = dict(data)
    hp = rs.get("hand_position")
    hq = rs.get("hand_quaternion")
    if target_pos is not None and hp is not None:
        dist = float(np.linalg.norm(target_pos - np.asarray(hp, dtype=np.float64)))
        out["pos_err_m"] = round(dist, 4)
        out.setdefault("final_dist_m", round(dist, 4))
    elif "final_dist_m" in out and out["final_dist_m"] is not None:
        out["pos_err_m"] = round(float(out["final_dist_m"]), 4)

    if target_rot_mat is not None and hq is not None:
        ang = float(np.linalg.norm(orientation_error_rotvec(quat_wxyz_to_rot(hq), target_rot_mat)))
        out["ori_err_deg"] = round(math.degrees(ang), 2)
        out.setdefault("final_orientation_error_rad", round(ang, 4))
    elif "final_orientation_error_rad" in out and out["final_orientation_error_rad"] is not None:
        out["ori_err_deg"] = round(math.degrees(float(out["final_orientation_error_rad"])), 2)

    if rs.get("finger_mid_position") is not None:
        out["finger_mid_position"] = [round(float(x), 4) for x in rs["finger_mid_position"]]
    fg = rs.get("finger_gap")
    if isinstance(fg, (int, float)):
        out["finger_gap_mm"] = round(float(fg) * 1000.0, 1)
    feff = rs.get("finger_applied_effort_n")
    if isinstance(feff, (list, tuple)) and len(feff) >= 2:
        out["finger_applied_effort_n"] = [round(float(feff[0]), 2), round(float(feff[1]), 2)]
    q_pos = rs.get("joint_pos")
    if isinstance(q_pos, (list, tuple)) and len(q_pos) >= 7:
        jlim = joint_limit_diagnostics(q_pos[:7])
        if jlim:
            out["near_joint_limits"] = jlim
    return out


class VistaSingleArmPrimitives(SingleArmPrimitives):
    """Single-arm primitives with white-box motion control (curobo/linear/ik_direct/joints/pivot)
    and zero-tax Track-On2 closed-loop tracking."""

    def __init__(self, env, check_cancelled):
        super().__init__(env, check_cancelled)
        self.tracker_client: ZeroTaxTrackOn2Client | None = None
        self.vista_config: VistaConfig = VistaConfig()
        self.last_gripper_cmd: float = -1.0  # -1 open, +1 close
        self._world_to_base: np.ndarray | None = None
        self._pd_alpha_ema: float | None = None  # Self-identified live 1-step PD gain alpha in (0.08, 1.0]

    def _get_world_to_base(self, rs: dict[str, Any]) -> np.ndarray:
        if self._world_to_base is None:
            q = rs.get("joint_pos")
            hp = rs.get("hand_position")
            hq = rs.get("hand_quaternion")
            if q is not None and len(q) >= 7 and hp is not None and hq is not None:
                try:
                    self._world_to_base = calibrate_world_to_base(q[:7], hp, hq)
                except Exception:
                    self._world_to_base = DEFAULT_WORLD_TO_BASE.copy()
            else:
                self._world_to_base = DEFAULT_WORLD_TO_BASE.copy()
        return self._world_to_base

    def _execute_joint_stream(
        self,
        q_stream: list[np.ndarray],
        joint_names: list[str],
        width: float | None,
        *,
        settle_steps: int = 8,
        settle: bool = True,
        target_pos: np.ndarray | None = None,
        target_R: np.ndarray | None = None,
        pos_settle_tol: float = 0.003,
        ori_settle_tol: float = 0.015,
        joint_settle_tol: float = 0.004,
        lead_gain: float | None = None,
        stop_on_effort_n: float | None = None,
    ) -> tuple[dict[str, Any], int, int, bool]:
        feedback = self._state()
        used = 0
        q_last = None
        stopped_by_effort = False
        k_cap = float(
            self.vista_config.adaptive_lead_gain if lead_gain is None else lead_gain
        )
        k_cap = max(0.0, min(2.0, k_cap))

        def _safe_lead_gain() -> float:
            """Guaranteed-overdamped adaptive gain K = clip(0.72/alpha_hat - 1, 0, k_cap).
            Mathematically ensures closed-loop pole 1 - alpha*(1+K) >= 0.28 > 0 (zero oscillation/overshoot
            for every stiffness alpha in (0.08, 1.0]).
            """
            if k_cap <= 1e-4 or self._pd_alpha_ema is None:
                return 0.0
            return float(np.clip(0.72 / max(0.08, self._pd_alpha_ema) - 1.0, 0.0, k_cap))

        for step_k, q in enumerate(q_stream):
            self.check_cancelled()
            if not feedback["status"]["active"]:
                break
            q_safe = clamp_panda_joints(np.asarray(q, dtype=np.float64))
            q_last = q_safe
            q_act_prev_raw = (feedback.get("robot_state") or {}).get("joint_pos")
            q_act_prev = (
                np.asarray(q_act_prev_raw[:7], dtype=np.float64)
                if q_act_prev_raw is not None and len(q_act_prev_raw) >= 7
                else None
            )
            k_eff = _safe_lead_gain()
            q_cmd = q_safe
            if k_eff > 1e-4 and q_act_prev is not None:
                q_cmd = clamp_panda_joints(q_safe + np.clip(k_eff * (q_safe - q_act_prev), -0.22, 0.22))
            action: dict[str, Any] = {
                "robot_id": self.env.metadata["robot_id"],
                "kind": "joint_abs",
                "joint_names": joint_names,
                "values": q_cmd.tolist(),
                "duration_s": self._period(),
            }
            if width is not None:
                action["gripper_width_m"] = width
            feedback = self.env.control("execute", {"actions": [action]})
            used += 1

            # Online 1-step PD stiffness identification (only when command delta is non-trivial & low contact force)
            rs_fb = feedback.get("robot_state") or {}
            q_act_new_raw = rs_fb.get("joint_pos")
            eff_fb = rs_fb.get("finger_applied_effort_n")
            in_heavy_contact = (
                isinstance(eff_fb, (list, tuple))
                and len(eff_fb) >= 2
                and max(abs(float(eff_fb[0])), abs(float(eff_fb[1]))) >= 4.0
            )
            if (not in_heavy_contact) and q_act_prev is not None and q_act_new_raw is not None and len(q_act_new_raw) >= 7:
                q_act_new = np.asarray(q_act_new_raw[:7], dtype=np.float64)
                d_cmd = q_cmd - q_act_prev
                denom = float(np.dot(d_cmd, d_cmd))
                if denom > 1e-4:
                    alpha_obs = float(np.dot(q_act_new - q_act_prev, d_cmd) / denom)
                    if 0.06 <= alpha_obs <= 1.05:
                        alpha_c = float(np.clip(alpha_obs, 0.08, 1.0))
                        self._pd_alpha_ema = alpha_c if self._pd_alpha_ema is None else (0.75 * self._pd_alpha_ema + 0.25 * alpha_c)

            if stop_on_effort_n is not None and step_k >= 2:
                eff = (feedback.get("robot_state") or {}).get("finger_applied_effort_n")
                if isinstance(eff, (list, tuple)) and len(eff) >= 2:
                    if max(abs(float(eff[0])), abs(float(eff[1]))) >= float(stop_on_effort_n):
                        stopped_by_effort = True
                        break

        # Closed-loop Cartesian + joint PD settling with overdamped adaptive boost & stall detection
        settled = 0
        if settle and (not stopped_by_effort) and q_last is not None and settle_steps > 0 and feedback["status"]["active"]:
            prev_p: np.ndarray | None = None
            prev_q: np.ndarray | None = None
            k_settle = min(0.6 * _safe_lead_gain(), 0.85)
            for step_idx in range(int(settle_steps)):
                rs_cur = feedback.get("robot_state") or {}
                q_act_raw = rs_cur.get("joint_pos")
                q_act = (
                    np.asarray(q_act_raw[:7], dtype=np.float64)
                    if q_act_raw is not None and len(q_act_raw) >= 7
                    else None
                )
                p_act_raw = rs_cur.get("hand_position")
                p_act = np.asarray(p_act_raw, dtype=np.float64) if p_act_raw is not None else None
                quat_act_raw = rs_cur.get("hand_quaternion")

                if target_pos is not None and p_act is not None:
                    p_err = float(np.linalg.norm(target_pos - p_act))
                    o_err = 0.0
                    if target_R is not None and quat_act_raw is not None:
                        o_err = float(
                            np.linalg.norm(
                                orientation_error_rotvec(quat_wxyz_to_rot(quat_act_raw), target_R)
                            )
                        )
                    if p_err <= pos_settle_tol and o_err <= ori_settle_tol:
                        break
                elif q_act is not None:
                    if float(np.max(np.abs(q_act - q_last))) <= joint_settle_tol:
                        break

                if step_idx >= 2:
                    p_moved = (
                        float(np.linalg.norm(p_act - prev_p))
                        if (p_act is not None and prev_p is not None)
                        else 1.0
                    )
                    q_moved = (
                        float(np.max(np.abs(q_act - prev_q)))
                        if (q_act is not None and prev_q is not None)
                        else 1.0
                    )
                    if p_moved < 0.0008 and q_moved < 0.002:
                        break

                prev_p = p_act
                prev_q = q_act
                self.check_cancelled()
                if not feedback["status"]["active"]:
                    break
                q_hold = q_last
                if k_settle > 1e-4 and q_act is not None:
                    q_hold = clamp_panda_joints(q_last + np.clip(k_settle * (q_last - q_act), -0.08, 0.08))
                action = {
                    "robot_id": self.env.metadata["robot_id"],
                    "kind": "joint_abs",
                    "joint_names": joint_names,
                    "values": q_hold.tolist(),
                    "duration_s": self._period(),
                }
                if width is not None:
                    action["gripper_width_m"] = width
                feedback = self.env.control("execute", {"actions": [action]})
                settled += 1
        return feedback, used, settled, stopped_by_effort

    def _diagnose_curobo_failure(self, feedback: dict[str, Any]) -> tuple[str, str]:
        """Zero-sim-time check distinguishing start_in_collision deadlock vs end_unreachable_or_collision."""
        rs = feedback["robot_state"]
        cur_p = rs.get("hand_position")
        cur_q = rs.get("hand_quaternion")
        if cur_p is not None and cur_q is not None:
            try:
                probe = self.env.plan_path(list(cur_p), list(cur_q))
                if probe.get("status") != "Success":
                    return (
                        "start_in_collision",
                        "Current arm state is inside cuRobo collision margin (start-state rejection). "
                        "Use move_pose(..., mode='ik_direct') or robo.move_joints() to move 2-4cm clear, then resume.",
                    )
            except Exception:
                pass
        return (
            "end_unreachable_or_collision",
            "Target pose rejected by cuRobo. Retry with allow_yaw_flip=True (tries 180-deg symmetric gripper & nearby yaws), "
            "dry_run=True to probe at 0 sim time, or mode='ik_direct' for close near-contact alignment.",
        )

    def _move_follow(
        self,
        *,
        track_id: str,
        offset: list[float] | None,
        quat: list[float] | None,
        gripper: float | None,
        lead_s: float | str,
        max_sim_s: float,
        replan_steps: int,
        tol: float,
        ori_tol: float,
    ) -> ToolResult:
        if self.tracker_client is None or track_id not in self.tracker_client.tracks:
            raise ValueError(f"unknown track_id {track_id!r}; call robo.track(...) first")
        _positive(tol, "tol")
        _positive(ori_tol, "ori_tol")
        _positive(max_sim_s, "max_sim_s")
        max_sim_s = min(float(max_sim_s), 15.0)
        replan_steps = max(1, min(15, int(replan_steps)))
        off_vec = np.zeros(3, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
        if off_vec.shape != (3,) or not np.isfinite(off_vec).all():
            raise ValueError("offset must be 3 finite metres")

        width = None if gripper is None else self._width(gripper)
        if gripper is not None:
            self.last_gripper_cmd = float(gripper)

        feedback = self._state()
        rotation = _rotation(feedback["robot_state"]["hand_quaternion"]) if quat is None else _rotation(quat)
        target_quat = rotation.as_quat(scalar_first=True).tolist()
        t_start = float(feedback["sim_time_s"])
        total_steps = 0
        replans = 0
        converged = False
        stop_reason = "max_sim_s"
        last_track = dict(self.tracker_client.tracks[track_id])
        last_goal = np.asarray(last_track["xyz"], dtype=np.float64) + off_vec

        while True:
            self.check_cancelled()
            if not feedback["status"]["active"]:
                stop_reason = "episode_end"
                break
            if float(feedback["sim_time_s"]) - t_start >= max_sim_s - 1e-6:
                stop_reason = "max_sim_s"
                break

            obs = self.env.observe()
            if not obs["status"]["active"]:
                feedback = self.env._execution_result(obs)
                stop_reason = "episode_end"
                break
            fr = _obs_to_tracker_frame(obs)
            updated = self.tracker_client.push_frame(
                rgb=fr["rgb"],
                depth=fr["depth"],
                cam_meta=fr["cam_meta"],
                t_sim=fr["t_sim"],
                eef_pos=fr["eef_pos"],
            )
            tr = updated.get(track_id, self.tracker_client.tracks[track_id])
            last_track = dict(tr)
            if tr.get("occluded") and int(tr.get("occluded_streak", 0)) >= 4:
                feedback = self.env._execution_result(obs)
                stop_reason = "track_occluded"
                break

            p_cur = np.asarray(tr["xyz"], dtype=np.float64)
            v_cur = np.asarray(tr["vel"], dtype=np.float64)
            spd = float(np.linalg.norm(v_cur))
            rs_obs = _extract_robot_state(obs)
            cur_eef = np.asarray(rs_obs["hand_position"], dtype=np.float64)
            cur_dist = float(np.linalg.norm((p_cur + off_vec) - cur_eef))
            cur_ori_err = float((rotation * _rotation(rs_obs["hand_quaternion"]).inv()).magnitude())

            if cur_dist < tol and cur_ori_err < ori_tol:
                converged = True
                stop_reason = "converged"
                feedback = self.env._execution_result(obs)
                break

            if isinstance(lead_s, str) and lead_s.lower() == "auto":
                dt_lead = 0.0 if spd < 0.015 else min(0.55, max(0.15, cur_dist / 0.35))
            else:
                dt_lead = max(0.0, min(1.0, float(lead_s)))
            lead_vec = v_cur * dt_lead
            lead_norm = float(np.linalg.norm(lead_vec))
            max_lead = float(self.vista_config.max_lead_dist_m)
            if lead_norm > max_lead and lead_norm > 1e-9:
                lead_vec = lead_vec * (max_lead / lead_norm)
            p_goal = p_cur + lead_vec + off_vec
            last_goal = p_goal

            planned = self.env.plan_path(p_goal.tolist(), target_quat)
            if planned["status"] != "Success" and lead_norm > 1e-4:
                p_goal = p_cur + off_vec
                last_goal = p_goal
                planned = self.env.plan_path(p_goal.tolist(), target_quat)
            self.check_cancelled()
            if planned["status"] != "Success":
                feedback = self._state()
                stop_reason = "plan_failed"
                break

            path = np.asarray(planned["position"], dtype=float)
            names = planned["joint_names"]
            if len(path) > 25:
                path = path[np.linspace(0, len(path) - 1, 25).astype(int)]

            chunk = path[:replan_steps] if len(path) > replan_steps else path
            replans += 1
            for q in chunk:
                self.check_cancelled()
                if not feedback["status"]["active"]:
                    stop_reason = "episode_end"
                    break
                if float(feedback["sim_time_s"]) - t_start >= max_sim_s - 1e-6:
                    stop_reason = "max_sim_s"
                    break
                action = {
                    "robot_id": self.env.metadata["robot_id"],
                    "kind": "joint_abs",
                    "joint_names": names,
                    "values": q.tolist(),
                    "duration_s": self._period(),
                }
                if width is not None:
                    action["gripper_width_m"] = width
                feedback = self.env.control("execute", {"actions": [action]})
                total_steps += 1

        actual = feedback["robot_state"]
        final_dist = float(np.linalg.norm(last_goal - np.asarray(actual["hand_position"], dtype=np.float64)))
        final_ori = float((rotation * _rotation(actual["hand_quaternion"]).inv()).magnitude())
        if not converged and final_dist < tol and final_ori < ori_tol and stop_reason != "episode_end":
            converged = True
            stop_reason = "converged"
        data = _enrich_motion_data(
            {
                "name": "move_pose_follow",
                "follow": track_id,
                "offset_used": [round(float(x), 4) for x in off_vec],
                "success": converged or stop_reason not in {"plan_failed", "track_occluded"},
                "completed": converged,
                "converged": converged,
                "stop_reason": stop_reason,
                "target_xyz": [round(float(x), 4) for x in last_goal],
                "final_eef_pos": actual["hand_position"],
                "final_dist_m": round(final_dist, 4),
                "final_orientation_error_rad": round(final_ori, 4),
                "steps_used": total_steps,
                "replans": replans,
                "sim_elapsed_s": round(float(feedback["sim_time_s"]) - t_start, 3),
                "sim_time_s": feedback["sim_time_s"],
                "track": last_track,
                "terminated": feedback["status"]["success"],
                "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
            },
            actual,
            target_pos=last_goal,
            target_rot_mat=rotation.as_matrix(),
        )
        return ToolResult(data=data)

    @tool
    def move_pose(
        self,
        xyz: list[float] | None = None,
        *,
        target_quaternion: list[float],
        gripper: float | None = None,
        substeps: int = 25,
        tol: float = 0.012,
        ori_tol: float = 0.05,
        mode: str = "curobo",
        dry_run: bool = False,
        allow_yaw_flip: bool = False,
        step_m: float = 0.015,
        settle: bool = True,
        stop_on_effort_n: float | None = None,
        follow: str | None = None,
        offset: list[float] | None = None,
        lead_s: float | str = "auto",
        max_sim_s: float = 4.0,
        replan_steps: int = 4,
    ) -> ToolResult:
        """Plan and execute motion to world XYZ metres and wxyz target_quaternion.

        White-box modes:
        - mode='curobo' (default): official collision-avoiding cuRobo v2 motion planning.
        - mode='linear': continuous Cartesian straight-line + SLERP joint trajectory (no mid-path
          stops/jerks; great for level carrying, straight insertion/extraction, or flat pushing).
        - mode='ik_direct': pure 7-DoF Jacobian DLS IK sent via joint_abs without cuRobo collision
          rejection (recovers from start_in_collision planner rejections and enables tight near-contact motion).
        - dry_run=True: 0-sim-time reachability check & diagnostics without moving the robot.
        - allow_yaw_flip=True: on cuRobo rejection, auto-searches 180-deg symmetric gripper & nearby yaws.
        - follow=<track_id>: closed-loop Track-On2 tracking. Passing xyz without offset auto-computes
          offset = xyz - track['ref_xyz'] (LIBERO-Dynamic semantics).
        """
        if gripper is not None:
            self.last_gripper_cmd = float(gripper)

        if follow is not None:
            eff_offset = offset
            if eff_offset is None and xyz is not None:
                if self.tracker_client is None or follow not in self.tracker_client.tracks:
                    raise ValueError(f"unknown track_id {follow!r}; call robo.track(...) first")
                ref = np.asarray(self.tracker_client.tracks[follow].get("ref_xyz") or self.tracker_client.tracks[follow]["xyz"], dtype=np.float64)
                eff_offset = (np.asarray(xyz, dtype=np.float64) - ref).tolist()
            return self._move_follow(
                track_id=follow,
                offset=eff_offset,
                quat=target_quaternion,
                gripper=gripper,
                lead_s=lead_s,
                max_sim_s=max_sim_s,
                replan_steps=replan_steps,
                tol=tol,
                ori_tol=ori_tol,
            )

        if xyz is None:
            raise ValueError("xyz is required when follow is None")
        mode_norm = str(mode or "curobo").strip().lower()
        if mode_norm not in {"curobo", "linear", "ik_direct"}:
            raise ValueError(f"mode must be 'curobo', 'linear', or 'ik_direct', got {mode!r}")

        target = np.asarray(xyz, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("xyz must contain three finite world-frame metres")
        rotation = _rotation(target_quaternion)
        target_quat = rotation.as_quat(scalar_first=True).tolist()
        target_R = rotation.as_matrix()

        feedback = self._state()
        rs = feedback["robot_state"]

        # --- Branch A: Continuous Cartesian straight-line / Direct 7-DoF DLS IK ---
        if mode_norm in {"linear", "ik_direct"}:
            q_now = rs.get("joint_pos")
            if q_now is None or len(q_now) < 7:
                raise RuntimeError("robot_state.joint_pos unavailable for linear/ik_direct mode")
            T_wb = self._get_world_to_base(rs)
            q_stream, ik_pos_err, ik_ori_err, ik_ok = generate_linear_joint_path(
                q_now[:7],
                target,
                target_R,
                T_world_base=T_wb,
                step_m=max(0.005, float(step_m)),
                max_joint_vel_rad_s=1.4 if mode_norm == "linear" else 1.6,
                dt=self._period(),
            )
            if dry_run:
                return ToolResult(
                    data=_enrich_motion_data(
                        {
                            "name": "move_pose",
                            "mode": mode_norm,
                            "dry_run": True,
                            "feasible": bool(ik_ok),
                            "waypoints": len(q_stream),
                            "est_sim_s": round(len(q_stream) * self._period(), 3),
                            "ik_pos_err_m": round(ik_pos_err, 4),
                            "ik_ori_err_deg": round(math.degrees(ik_ori_err), 2),
                            "sim_time_s": feedback["sim_time_s"],
                        },
                        rs,
                    )
                )
            if not q_stream:
                return ToolResult(
                    data=_enrich_motion_data(
                        {
                            "name": "move_pose",
                            "mode": mode_norm,
                            "success": True,
                            "completed": True,
                            "converged": True,
                            "stop_reason": "already_at_target",
                            "steps_used": 0,
                            "sim_time_s": feedback["sim_time_s"],
                        },
                        rs,
                        target_pos=target,
                        target_rot_mat=target_R,
                    )
                )
            width = None if gripper is None else self._width(gripper)
            names = _extract_arm_joint_names(rs)
            fb_end, used, settled, stopped_effort = self._execute_joint_stream(
                q_stream,
                names,
                width,
                settle=bool(settle),
                target_pos=target,
                target_R=target_R,
                stop_on_effort_n=stop_on_effort_n,
            )
            actual = fb_end["robot_state"]
            dist = float(np.linalg.norm(target - np.asarray(actual["hand_position"], dtype=np.float64)))
            ang = float(np.linalg.norm(orientation_error_rotvec(quat_wxyz_to_rot(actual["hand_quaternion"]), target_R)))
            completed = (used == len(q_stream) or stopped_effort) and fb_end["status"]["active"]
            return ToolResult(
                data=_enrich_motion_data(
                    {
                        "name": "move_pose",
                        "mode": mode_norm,
                        "success": completed,
                        "completed": completed,
                        "converged": dist < tol and ang < ori_tol,
                        "stop_reason": "effort_threshold" if stopped_effort else ("completed" if completed else "episode_end"),
                        "stopped_by_effort": stopped_effort,
                        "target_xyz": target.tolist(),
                        "final_eef_pos": actual["hand_position"],
                        "final_dist_m": round(dist, 4),
                        "final_orientation_error_rad": round(ang, 4),
                        "steps_used": used,
                        "settle_steps_used": settled,
                        "waypoints": len(q_stream),
                        "ik_reachable": bool(ik_ok),
                        "physical_lag_warning": bool(settle and (not stopped_effort) and dist > max(tol * 2.5, 0.03)),
                        "sim_time_s": fb_end["sim_time_s"],
                        "terminated": fb_end["status"]["success"],
                        "truncated": not fb_end["status"]["active"] and not fb_end["status"]["success"],
                    },
                    actual,
                    target_pos=target,
                    target_rot_mat=target_R,
                )
            )

        # --- Branch B: Default cuRobo mode (with dry_run, allow_yaw_flip, and start/end diagnosis) ---
        if dry_run:
            candidates = (
                orientation_candidates(target_quat, include_flip=True)
                if allow_yaw_flip
                else [("exact", target_quat)]
            )
            chosen_label = None
            chosen_quat = None
            n_wp = 0
            last_err = ""
            for lbl, cand_q in candidates:
                planned = self.env.plan_path(target.tolist(), cand_q)
                if planned.get("status") == "Success":
                    chosen_label = lbl
                    chosen_quat = [round(float(x), 5) for x in cand_q]
                    n_wp = len(planned.get("position") or [])
                    break
                last_err = str(planned.get("error", "path planning failed"))
            if chosen_label is not None:
                return ToolResult(
                    data=_enrich_motion_data(
                        {
                            "name": "move_pose",
                            "mode": "curobo",
                            "dry_run": True,
                            "feasible": True,
                            "matched_candidate": chosen_label,
                            "suggested_quaternion": chosen_quat,
                            "waypoints": n_wp,
                            "sim_time_s": feedback["sim_time_s"],
                        },
                        rs,
                    )
                )
            fail_kind, hint = self._diagnose_curobo_failure(feedback)
            return ToolResult(
                data=_enrich_motion_data(
                    {
                        "name": "move_pose",
                        "mode": "curobo",
                        "dry_run": True,
                        "feasible": False,
                        "plan_failure_kind": fail_kind,
                        "error": last_err,
                        "hint": hint,
                        "sim_time_s": feedback["sim_time_s"],
                    },
                    rs,
                )
            )

        # Standard execution (100% identical to official super().move_pose when it succeeds!)
        res = super().move_pose(
            xyz,
            target_quaternion=target_quat,
            gripper=gripper,
            substeps=substeps,
            tol=tol,
            ori_tol=ori_tol,
        )
        if res.data.get("success", False):
            actual = self._state()["robot_state"]
            res.data = _enrich_motion_data(res.data, actual, target_pos=target, target_rot_mat=target_R)
            res.data["mode"] = "curobo"
            return res

        # cuRobo failed -> diagnose start vs end at 0 sim time; if allow_yaw_flip, try symmetric/nearby yaw!
        fb_fail = self._state()
        fail_kind, hint = self._diagnose_curobo_failure(fb_fail)
        if allow_yaw_flip and fail_kind == "end_unreachable_or_collision":
            for lbl, cand_q in orientation_candidates(target_quat, include_flip=True)[1:]:
                probe = self.env.plan_path(target.tolist(), cand_q)
                if probe.get("status") == "Success":
                    res2 = super().move_pose(
                        xyz,
                        target_quaternion=cand_q,
                        gripper=gripper,
                        substeps=substeps,
                        tol=tol,
                        ori_tol=ori_tol,
                    )
                    actual2 = self._state()["robot_state"]
                    res2.data = _enrich_motion_data(
                        res2.data,
                        actual2,
                        target_pos=target,
                        target_rot_mat=quat_wxyz_to_rot(cand_q),
                    )
                    res2.data["mode"] = "curobo"
                    res2.data["used_yaw_candidate"] = lbl
                    res2.data["used_quaternion"] = [round(float(x), 5) for x in cand_q]
                    return res2

        res.data = _enrich_motion_data(res.data, fb_fail["robot_state"], target_pos=target, target_rot_mat=target_R)
        res.data["mode"] = "curobo"
        res.data["plan_failure_kind"] = fail_kind
        res.data["hint"] = hint
        return res

    @tool
    def move_joints(
        self,
        q_path: list[Any],
        *,
        gripper: float | None = None,
        max_joint_vel_rad_s: float = 1.6,
    ) -> ToolResult:
        """Direct 20 Hz 7-DoF joint control via native joint_abs (direct joint-space execution without cuRobo filtering).
        Pass either a single 7-float joint target [q1..q7] (auto-interpolated safely from current
        joints) or a list of 7-float joint waypoints [[q1..q7], ...].
        """
        if gripper is not None:
            self.last_gripper_cmd = float(gripper)
        width = None if gripper is None else self._width(gripper)
        feedback = self._state()
        rs = feedback["robot_state"]
        q_now = rs.get("joint_pos")
        if q_now is None or len(q_now) < 7:
            raise RuntimeError("robot_state.joint_pos unavailable")
        q0 = np.asarray(q_now[:7], dtype=np.float64)

        arr = np.asarray(q_path, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != 7 or not np.isfinite(arr).all():
                raise ValueError("single joint target must have 7 finite radians")
            wps = [q0, clamp_panda_joints(arr)]
        elif arr.ndim == 2 and arr.shape[1] == 7 and len(arr) >= 1 and np.isfinite(arr).all():
            wps = [q0] + [clamp_panda_joints(row) for row in arr]
        else:
            raise ValueError("q_path must be a 7-float target or Nx7 list of finite radians")

        dense = _densify_joint_path(wps, max_joint_vel_rad_s=float(max_joint_vel_rad_s), dt=self._period())
        names = _extract_arm_joint_names(rs)
        fb_end, used, settled, _ = self._execute_joint_stream(dense, names, width)
        actual = fb_end["robot_state"]
        completed = used == len(dense) and fb_end["status"]["active"]
        return ToolResult(
            data=_enrich_motion_data(
                {
                    "name": "move_joints",
                    "success": completed,
                    "completed": completed,
                    "stop_reason": "completed" if completed else "episode_end",
                    "steps_used": used,
                    "settle_steps_used": settled,
                    "waypoints": len(dense),
                    "final_eef_pos": actual["hand_position"],
                    "final_joint_pos": [round(float(x), 4) for x in (actual.get("joint_pos") or [])[:7]],
                    "sim_time_s": fb_end["sim_time_s"],
                    "terminated": fb_end["status"]["success"],
                    "truncated": not fb_end["status"]["active"] and not fb_end["status"]["success"],
                },
                actual,
            )
        )

    @tool
    def rotate_about_point(
        self,
        pivot_xyz: list[float],
        axis: list[float],
        angle_deg: float,
        *,
        gripper: float | None = None,
        mode: str = "ik_direct",
        max_angle_step_deg: float = 2.5,
        dry_run: bool = False,
    ) -> ToolResult:
        """Rotate the hand along a smooth 3D circular arc around external `pivot_xyz` about `axis`
        by `angle_deg` (right-hand rule). Keeps pouring lips, hinged doors, or valve axes pinned to
        the pivot throughout the rotation.
        """
        if gripper is not None:
            self.last_gripper_cmd = float(gripper)
        mode_norm = str(mode or "ik_direct").strip().lower()
        if mode_norm not in {"ik_direct", "curobo"}:
            raise ValueError("rotate_about_point mode must be 'ik_direct' or 'curobo'")

        feedback = self._state()
        rs = feedback["robot_state"]
        q_now = rs.get("joint_pos")
        if q_now is None or len(q_now) < 7:
            raise RuntimeError("robot_state.joint_pos unavailable")
        T_wb = self._get_world_to_base(rs)

        q_stream, p_end, quat_end, ik_pos_err, ik_ori_err, ik_ok = generate_arc_joint_path(
            q_now[:7],
            pivot_xyz,
            axis,
            math.radians(float(angle_deg)),
            T_world_base=T_wb,
            max_angle_step_rad=math.radians(max(0.8, float(max_angle_step_deg))),
            max_joint_vel_rad_s=1.4,
            dt=self._period(),
        )
        if mode_norm == "curobo":
            probe = self.env.plan_path(p_end.tolist(), quat_end.tolist())
            curobo_ok = probe.get("status") == "Success"
        else:
            curobo_ok = True

        if dry_run:
            return ToolResult(
                data=_enrich_motion_data(
                    {
                        "name": "rotate_about_point",
                        "mode": mode_norm,
                        "dry_run": True,
                        "feasible": bool(ik_ok and curobo_ok),
                        "end_xyz": [round(float(x), 4) for x in p_end],
                        "end_quaternion": [round(float(x), 5) for x in quat_end],
                        "waypoints": len(q_stream),
                        "est_sim_s": round(len(q_stream) * self._period(), 3),
                        "ik_pos_err_m": round(ik_pos_err, 4),
                        "ik_ori_err_deg": round(math.degrees(ik_ori_err), 2),
                        "sim_time_s": feedback["sim_time_s"],
                    },
                    rs,
                )
            )

        width = None if gripper is None else self._width(gripper)
        names = _extract_arm_joint_names(rs)
        R_end = quat_wxyz_to_rot(quat_end)
        fb_end, used, settled, _ = self._execute_joint_stream(
            q_stream, names, width, target_pos=p_end, target_R=R_end
        )
        actual = fb_end["robot_state"]
        completed = used == len(q_stream) and fb_end["status"]["active"]
        return ToolResult(
            data=_enrich_motion_data(
                {
                    "name": "rotate_about_point",
                    "mode": mode_norm,
                    "success": completed,
                    "completed": completed,
                    "stop_reason": "completed" if completed else "episode_end",
                    "target_xyz": [round(float(x), 4) for x in p_end],
                    "final_eef_pos": actual["hand_position"],
                    "steps_used": used,
                    "waypoints": len(q_stream),
                    "ik_reachable": bool(ik_ok),
                    "sim_time_s": fb_end["sim_time_s"],
                    "terminated": fb_end["status"]["success"],
                    "truncated": not fb_end["status"]["active"] and not fb_end["status"]["success"],
                },
                actual,
                target_pos=p_end,
                target_rot_mat=R_end,
            )
        )

    def _gripper_co_move(
        self,
        name: str,
        gripper: float,
        steps: int,
        track_id: str,
        offset: list[float] | None = None,
    ) -> ToolResult:
        from robots._ruabench_common.tools.primitives_single import _budget

        _budget(steps)
        if self.tracker_client is None or track_id not in self.tracker_client.tracks:
            raise ValueError(f"unknown track_id {track_id!r}; call robo.track(...) first")
        width = self._width(gripper)
        self.last_gripper_cmd = float(gripper)
        self.check_cancelled()

        obs = self.env.observe()
        if not obs["status"]["active"]:
            fb = self.env._execution_result(obs)
            return ToolResult(
                data=_enrich_motion_data(
                    {
                        "name": name,
                        "gripper": gripper,
                        "follow": track_id,
                        "steps": 0,
                        "co_moved": False,
                        "final_gripper_opening": fb["robot_state"]["finger_gap"],
                        "sim_time_s": fb["sim_time_s"],
                        "terminated": fb["status"]["success"],
                        "truncated": not fb["status"]["active"] and not fb["status"]["success"],
                    },
                    fb["robot_state"],
                )
            )
        fr = _obs_to_tracker_frame(obs)
        updated = self.tracker_client.push_frame(
            rgb=fr["rgb"],
            depth=fr["depth"],
            cam_meta=fr["cam_meta"],
            t_sim=fr["t_sim"],
            eef_pos=fr["eef_pos"],
        )
        tr = updated.get(track_id, self.tracker_client.tracks[track_id])
        v_cur = np.asarray(tr["vel"], dtype=np.float64)
        p_cur = np.asarray(tr["xyz"], dtype=np.float64)
        spd = float(np.linalg.norm(v_cur))
        rs_obs = _extract_robot_state(obs)
        eef_start = np.asarray(rs_obs["hand_position"], dtype=np.float64)
        quat = list(rs_obs["hand_quaternion"])

        dt_total = float(steps) * self._period()
        disp = v_cur * dt_total
        disp_norm = float(np.linalg.norm(disp))
        if disp_norm > 0.12 and disp_norm > 1e-9:
            disp = disp * (0.12 / disp_norm)

        if tr.get("occluded") or spd < 0.008 or disp_norm < 0.002:
            res = super()._gripper(name, gripper, steps)
            res.data["follow"] = track_id
            res.data["co_moved"] = False
            gap = res.data.get("final_gripper_opening")
            empty_warn = bool(float(gripper) >= 0.8 and isinstance(gap, (int, float)) and float(gap) < 0.0025)
            res.data["gripper_empty_warning"] = empty_warn
            res.data = _enrich_motion_data(res.data, self._state()["robot_state"])
            return res

        if offset is not None:
            off_vec = np.asarray(offset, dtype=np.float64)
            if off_vec.shape != (3,) or not np.isfinite(off_vec).all():
                raise ValueError("offset must be 3 finite metres")
            p_end = p_cur + off_vec + disp
        else:
            p_end = eef_start + disp

        planned = self.env.plan_path(p_end.tolist(), quat)
        if planned["status"] != "Success":
            res = super()._gripper(name, gripper, steps)
            res.data["follow"] = track_id
            res.data["co_moved"] = False
            res.data["co_move_fallback"] = planned["status"]
            gap = res.data.get("final_gripper_opening")
            empty_warn = bool(float(gripper) >= 0.8 and isinstance(gap, (int, float)) and float(gap) < 0.0025)
            res.data["gripper_empty_warning"] = empty_warn
            res.data = _enrich_motion_data(res.data, self._state()["robot_state"])
            return res

        path = np.asarray(planned["position"], dtype=float)
        names = planned["joint_names"]
        idxs = np.linspace(0, len(path) - 1, steps).astype(int)
        sampled = path[idxs]

        feedback = self._state()
        used = 0
        for q in sampled:
            self.check_cancelled()
            if not feedback["status"]["active"]:
                break
            action = {
                "robot_id": self.env.metadata["robot_id"],
                "kind": "joint_abs",
                "joint_names": names,
                "values": q.tolist(),
                "duration_s": self._period(),
                "gripper_width_m": width,
            }
            feedback = self.env.control("execute", {"actions": [action]})
            used += 1

        actual = feedback["robot_state"]
        gap = actual["finger_gap"]
        eef_end = np.asarray(actual["hand_position"], dtype=np.float64)
        empty_warn = bool(float(gripper) >= 0.8 and isinstance(gap, (int, float)) and float(gap) < 0.0025)
        data = _enrich_motion_data(
            {
                "name": name,
                "gripper": gripper,
                "follow": track_id,
                "co_moved": True,
                "co_move_delta_m": [round(float(x), 4) for x in (eef_end - eef_start)],
                "steps": used,
                "target_width_m": width,
                "final_gripper_opening": gap,
                "gripper_empty_warning": empty_warn,
                "sim_time_s": feedback["sim_time_s"],
                "terminated": feedback["status"]["success"],
                "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
            },
            actual,
        )
        if empty_warn:
            data["warning"] = "Jaws closed to <2.5mm; object may have been missed or slipped."
        return ToolResult(data=data)

    @tool
    def set_gripper(
        self,
        *,
        gripper: float = -1.0,
        steps: int = 5,
        follow: str | None = None,
        offset: list[float] | None = None,
    ) -> ToolResult:
        """Hold the arm (or co-move with `follow=<track_id>` at target velocity) and set opening
        for steps/control_hz seconds. -1 open, +1 close. Reports factual `gripper_empty_warning`,
        `finger_applied_effort_n`, and `finger_mid_position`.
        """
        self.last_gripper_cmd = float(gripper)
        if follow is not None:
            return self._gripper_co_move("set_gripper", gripper, steps, follow, offset=offset)
        res = super().set_gripper(gripper=gripper, steps=steps)
        gap = res.data.get("final_gripper_opening")
        empty_warn = bool(float(gripper) >= 0.8 and isinstance(gap, (int, float)) and float(gap) < 0.0025)
        res.data["gripper_empty_warning"] = empty_warn
        if empty_warn:
            res.data["warning"] = "Jaws closed to <2.5mm; object may have been missed or slipped."
        res.data = _enrich_motion_data(res.data, self._state()["robot_state"])
        return res

    @tool
    def release(
        self,
        *,
        max_steps: int = 20,
        follow: str | None = None,
        offset: list[float] | None = None,
    ) -> ToolResult:
        """Open the gripper for max_steps/control_hz seconds; optionally co-move with `follow=<track_id>`
        so released items drop cleanly into moving boxes/receptacles.
        """
        self.last_gripper_cmd = -1.0
        if follow is not None:
            return self._gripper_co_move("release", -1.0, max_steps, follow, offset=offset)
        res = super().release(max_steps=max_steps)
        res.data = _enrich_motion_data(res.data, self._state()["robot_state"])
        return res

    def _move_waypoints_in_frame(
        self,
        parsed: list[dict[str, Any]],
        segments: list[list[dict[str, Any]]],
        *,
        track_id: str,
        step_m: float,
        max_joint_vel_rad_s: float,
        lead_s: float | str,
        replan_steps: int,
        max_sim_s: float,
        stop_on_effort_n: float | None,
    ) -> ToolResult:
        """Execute multi-waypoint blended trajectory in a tracked moving object's live local frame."""
        if self.tracker_client is None or track_id not in self.tracker_client.tracks:
            raise ValueError(f"unknown track_id {track_id!r}; call robo.track(...) first")
        replan_steps = max(1, min(15, int(replan_steps)))
        max_sim_s = max(0.5, min(20.0, float(max_sim_s)))
        dt = self._period()
        max_dq = max(0.4, min(2.4, float(max_joint_vel_rad_s))) * dt
        k_cap = max(0.0, min(2.0, float(self.vista_config.adaptive_lead_gain)))

        def _safe_lead_gain() -> float:
            if k_cap <= 1e-4 or self._pd_alpha_ema is None:
                return 0.0
            return float(np.clip(0.72 / max(0.08, self._pd_alpha_ema) - 1.0, 0.0, k_cap))

        def _refresh_track() -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray, float]:
            obs = self.env.observe()
            fr = _obs_to_tracker_frame(obs)
            updated = self.tracker_client.push_frame(
                rgb=fr["rgb"],
                depth=fr["depth"],
                cam_meta=fr["cam_meta"],
                t_sim=fr["t_sim"],
                eef_pos=fr["eef_pos"],
            )
            tr = updated.get(track_id, self.tracker_client.tracks[track_id])
            p_o = np.asarray(tr["xyz"], dtype=np.float64)
            v_o = np.asarray(tr["vel"], dtype=np.float64)
            t_o = float(obs.get("sim_time_s", 0.0))
            return obs, dict(tr), p_o, v_o, t_o

        def _lead_offset(v_o: np.ndarray) -> np.ndarray:
            spd = float(np.linalg.norm(v_o))
            if isinstance(lead_s, str) and lead_s.lower() == "auto":
                dt_l = 0.0 if spd < 0.01 else 0.08
            else:
                dt_l = max(0.0, min(0.6, float(lead_s)))
            lv = v_o * dt_l
            ln = float(np.linalg.norm(lv))
            max_l = float(self.vista_config.max_lead_dist_m)
            if ln > max_l and ln > 1e-9:
                lv = lv * (max_l / ln)
            return lv

        feedback = self._state()
        rs0 = feedback["robot_state"]
        t_start = float(feedback["sim_time_s"])
        T_wb = self._get_world_to_base(rs0)
        names = _extract_arm_joint_names(rs0)
        active_width: float | None = None
        total_steps = 0
        total_settled = 0
        replans = 0
        stopped_effort = False
        stop_reason = "completed"
        seg_reports: list[dict[str, Any]] = []
        last_track = dict(self.tracker_client.tracks[track_id])
        last_p_world = np.asarray(rs0["hand_position"], dtype=np.float64)

        def _exec_one_tick(
            q_target: np.ndarray,
            fb_cur: dict[str, Any],
            width_cur: float | None,
            check_effort: bool = True,
        ) -> tuple[dict[str, Any], bool]:
            q_safe = clamp_panda_joints(np.asarray(q_target, dtype=np.float64))
            rs_prev = fb_cur.get("robot_state") or {}
            q_act_raw = rs_prev.get("joint_pos")
            q_act_prev = (
                np.asarray(q_act_raw[:7], dtype=np.float64)
                if q_act_raw is not None and len(q_act_raw) >= 7
                else None
            )
            k_eff = _safe_lead_gain()
            q_cmd = q_safe
            if k_eff > 1e-4 and q_act_prev is not None:
                q_cmd = clamp_panda_joints(q_safe + np.clip(k_eff * (q_safe - q_act_prev), -0.22, 0.22))
            action: dict[str, Any] = {
                "robot_id": self.env.metadata["robot_id"],
                "kind": "joint_abs",
                "joint_names": names,
                "values": q_cmd.tolist(),
                "duration_s": dt,
            }
            if width_cur is not None:
                action["gripper_width_m"] = width_cur
            fb_new = self.env.control("execute", {"actions": [action]})
            rs_new = fb_new.get("robot_state") or {}
            eff_new = rs_new.get("finger_applied_effort_n")
            heavy_c = (
                isinstance(eff_new, (list, tuple))
                and len(eff_new) >= 2
                and max(abs(float(eff_new[0])), abs(float(eff_new[1]))) >= 4.0
            )
            q_act_new_raw = rs_new.get("joint_pos")
            if (not heavy_c) and q_act_prev is not None and q_act_new_raw is not None and len(q_act_new_raw) >= 7:
                q_act_new = np.asarray(q_act_new_raw[:7], dtype=np.float64)
                d_cmd = q_cmd - q_act_prev
                denom = float(np.dot(d_cmd, d_cmd))
                if denom > 1e-4:
                    a_obs = float(np.dot(q_act_new - q_act_prev, d_cmd) / denom)
                    if 0.06 <= a_obs <= 1.05:
                        a_c = float(np.clip(a_obs, 0.08, 1.0))
                        self._pd_alpha_ema = a_c if self._pd_alpha_ema is None else (0.75 * self._pd_alpha_ema + 0.25 * a_c)
            hit_eff = False
            if check_effort and stop_on_effort_n is not None and isinstance(eff_new, (list, tuple)) and len(eff_new) >= 2:
                if max(abs(float(eff_new[0])), abs(float(eff_new[1]))) >= float(stop_on_effort_n):
                    hit_eff = True
            return fb_new, hit_eff

        for seg_idx, seg in enumerate(segments):
            self.check_cancelled()
            if not feedback["status"]["active"]:
                stop_reason = "episode_end"
                break
            if float(feedback["sim_time_s"]) - t_start >= max_sim_s - 1e-6:
                stop_reason = "max_sim_s"
                break

            obs_s, last_track, p_obj, v_obj, t_obs = _refresh_track()
            replans += 1
            if not obs_s["status"]["active"]:
                feedback = self.env._execution_result(obs_s)
                stop_reason = "episode_end"
                break
            if last_track.get("occluded") and int(last_track.get("occluded_streak", 0)) >= 4:
                feedback = self.env._execution_result(obs_s)
                stop_reason = "track_occluded"
                break

            rs_cur = _extract_robot_state(obs_s)
            q_cur = clamp_panda_joints(np.asarray(rs_cur["joint_pos"][:7], dtype=np.float64))
            p_hand0, R_hand0, _, _ = fk_panda_hand(q_cur, T_wb)
            p_rel0 = p_hand0 - p_obj

            rel_pts = [p_rel0] + [w["xyz"] for w in seg]
            rots = [Rotation.from_matrix(R_hand0)] + [Rotation.from_matrix(w["R"]) for w in seg]
            blends = [0.0] + [w["blend_m"] for w in seg]
            blends[-1] = 0.0

            total_dist = sum(float(np.linalg.norm(rel_pts[i + 1] - rel_pts[i])) for i in range(len(rel_pts) - 1))
            total_ori = sum(
                float(np.linalg.norm(orientation_error_rotvec(rots[i].as_matrix(), rots[i + 1].as_matrix())))
                for i in range(len(rots) - 1)
            )
            scale = 1.35 if (total_dist > 0.005 or total_ori > 0.02) else 1.0
            n_pos = max(1, int(math.ceil(scale * total_dist / max(0.006, float(step_m)))))
            n_ori = max(1, int(math.ceil(scale * total_ori / 0.07)))
            n_ticks = min(200, max(3, n_pos, n_ori))

            seg_ik_ok = True
            for k in range(1, n_ticks + 1):
                self.check_cancelled()
                if not feedback["status"]["active"]:
                    stop_reason = "episode_end"
                    break
                if float(feedback["sim_time_s"]) - t_start >= max_sim_s - 1e-6:
                    stop_reason = "max_sim_s"
                    break

                if k > 1 and ((k - 1) % replan_steps == 0):
                    obs_k, last_track, p_obj, v_obj, t_obs = _refresh_track()
                    replans += 1
                    if not obs_k["status"]["active"]:
                        feedback = self.env._execution_result(obs_k)
                        stop_reason = "episode_end"
                        break
                    if last_track.get("occluded") and int(last_track.get("occluded_streak", 0)) >= 4:
                        feedback = self.env._execution_result(obs_k)
                        stop_reason = "track_occluded"
                        break

                dt_dr = max(0.0, min(0.5, float(feedback["sim_time_s"]) - t_obs))
                dr_vec = v_obj * dt_dr
                dr_n = float(np.linalg.norm(dr_vec))
                max_l = float(self.vista_config.max_lead_dist_m)
                if dr_n > max_l and dr_n > 1e-9:
                    dr_vec = dr_vec * (max_l / dr_n)
                p_obj_now = p_obj + dr_vec
                alpha = _minimum_jerk(k / n_ticks)
                p_rel_k, R_k = _eval_blended_polyline(rel_pts, rots, blends, alpha)
                p_world_k = p_obj_now + _lead_offset(v_obj) + p_rel_k
                last_p_world = p_world_k

                q_sol, _, _, ok_k = solve_ik_dls(
                    p_world_k, R_k, q_cur, T_world_base=T_wb,
                    max_iter=35 if k < n_ticks else 65,
                    pos_tol=5e-4, ori_tol=5e-3,
                )
                seg_ik_ok = seg_ik_ok and bool(ok_k)
                dq = q_sol - q_cur
                max_step = float(np.max(np.abs(dq)))
                if max_step > max_dq and max_step > 1e-9:
                    q_cmd_k = clamp_panda_joints(q_cur + dq * (max_dq / max_step))
                else:
                    q_cmd_k = clamp_panda_joints(q_sol)

                feedback, hit_eff = _exec_one_tick(q_cmd_k, feedback, active_width, check_effort=(k >= 3))
                total_steps += 1
                q_cur = q_cmd_k
                if hit_eff:
                    stopped_effort = True
                    stop_reason = "effort_threshold"
                    break

            if stopped_effort or stop_reason in {"episode_end", "max_sim_s", "track_occluded"}:
                seg_reports.append({
                    "segment": seg_idx,
                    "n_waypoints": len(seg),
                    "stopped_by_effort": stopped_effort,
                    "stop_reason": stop_reason,
                    "ik_ok": bool(seg_ik_ok),
                })
                break

            end_wp = seg[-1]
            # Dynamic settle in moving frame (up to 4 ticks)
            if end_wp["settle"] and feedback["status"]["active"]:
                for _ in range(4):
                    if not feedback["status"]["active"]:
                        break
                    dt_dr = max(0.0, min(0.5, float(feedback["sim_time_s"]) - t_obs))
                    p_obj_now = p_obj + v_obj * dt_dr
                    p_tgt = p_obj_now + _lead_offset(v_obj) + end_wp["xyz"]
                    last_p_world = p_tgt
                    p_act = np.asarray(feedback["robot_state"]["hand_position"], dtype=np.float64)
                    if float(np.linalg.norm(p_tgt - p_act)) <= 0.008:
                        break
                    q_sol, _, _, _ = solve_ik_dls(p_tgt, end_wp["R"], q_cur, T_world_base=T_wb, max_iter=45)
                    feedback, _ = _exec_one_tick(q_sol, feedback, active_width, check_effort=False)
                    q_cur = clamp_panda_joints(q_sol)
                    total_settled += 1

            # Co-moving gripper action in the tracked object's moving frame!
            if end_wp["gripper"] is not None:
                self.last_gripper_cmd = end_wp["gripper"]
                active_width = self._width(end_wp["gripper"])
                if end_wp["gripper_changed"] and feedback["status"]["active"]:
                    self._gripper_co_move(
                        "set_gripper",
                        end_wp["gripper"],
                        end_wp["gripper_steps"],
                        track_id,
                        offset=end_wp["xyz"].tolist(),
                    )
                    total_steps += int(end_wp["gripper_steps"])
                    feedback = self._state()
                    if not feedback["status"]["active"]:
                        stop_reason = "episode_end"
                        break

            # Dynamic hold in moving frame
            if end_wp["hold_s"] > 0.0 and feedback["status"]["active"]:
                hold_ticks = max(1, min(80, int(round(min(end_wp["hold_s"], 4.0) / dt))))
                for h_k in range(hold_ticks):
                    if not feedback["status"]["active"]:
                        stop_reason = "episode_end"
                        break
                    if h_k % replan_steps == 0:
                        obs_h, last_track, p_obj, v_obj, t_obs = _refresh_track()
                        replans += 1
                    dt_dr = max(0.0, min(0.5, float(feedback["sim_time_s"]) - t_obs))
                    p_tgt = p_obj + v_obj * dt_dr + _lead_offset(v_obj) + end_wp["xyz"]
                    last_p_world = p_tgt
                    q_sol, _, _, _ = solve_ik_dls(p_tgt, end_wp["R"], q_cur, T_world_base=T_wb, max_iter=35)
                    feedback, _ = _exec_one_tick(q_sol, feedback, active_width, check_effort=False)
                    q_cur = clamp_panda_joints(q_sol)
                    total_steps += 1

            rs_seg = feedback["robot_state"]
            seg_dist = float(np.linalg.norm(last_p_world - np.asarray(rs_seg["hand_position"], dtype=np.float64)))
            seg_reports.append({
                "segment": seg_idx,
                "n_waypoints": len(seg),
                "end_dist_m": round(seg_dist, 4),
                "gap_mm": round(float(rs_seg.get("finger_gap", 0.0)) * 1000.0, 1),
                "ik_ok": bool(seg_ik_ok),
            })

        actual = feedback["robot_state"]
        last_wp = parsed[-1]
        final_dist = float(np.linalg.norm(last_p_world - np.asarray(actual["hand_position"], dtype=np.float64)))
        final_ori = float(np.linalg.norm(orientation_error_rotvec(quat_wxyz_to_rot(actual["hand_quaternion"]), last_wp["R"])))
        completed = feedback["status"]["active"] and (len(seg_reports) == len(segments) or stopped_effort) and stop_reason not in {"track_occluded", "episode_end"}
        return ToolResult(
            data=_enrich_motion_data(
                {
                    "name": "move_waypoints",
                    "frame": track_id,
                    "success": completed,
                    "completed": completed,
                    "stop_reason": stop_reason,
                    "stopped_by_effort": stopped_effort,
                    "n_waypoints": len(parsed),
                    "n_segments": len(segments),
                    "steps_used": total_steps,
                    "settle_steps_used": total_settled,
                    "tracker_replans": replans,
                    "track": last_track,
                    "sim_elapsed_s": round(float(feedback["sim_time_s"]) - t_start, 3),
                    "final_eef_pos": actual["hand_position"],
                    "final_dist_m": round(final_dist, 4),
                    "final_orientation_error_rad": round(final_ori, 4),
                    "segments": seg_reports,
                    "sim_time_s": feedback["sim_time_s"],
                    "terminated": feedback["status"]["success"],
                    "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
                },
                actual,
                target_pos=last_p_world,
                target_rot_mat=last_wp["R"],
            )
        )

    @tool
    def move_waypoints(
        self,
        waypoints: list[dict[str, Any]],
        *,
        default_quaternion: list[float] | None = None,
        step_m: float = 0.018,
        blend_m: float = 0.025,
        max_joint_vel_rad_s: float = 2.0,
        settle_final: bool = True,
        stop_on_effort_n: float | None = None,
        frame: str | None = None,
        follow: str | None = None,
        lead_s: float | str = "auto",
        replan_steps: int = 4,
        max_sim_s: float = 10.0,
    ) -> ToolResult:
        """Execute a high-throughput continuous corner-blended 20 Hz trajectory through multiple waypoints.

        When `frame=None` (default), runs exact zero-tax world-frame blended trajectory.
        When `frame=<track_id>` (or alias `follow=<track_id>` from robo.track), executes the entire
        multi-waypoint sequence (including co-moving gripper changes and holds) in that moving object's
        live local frame where each waypoint `xyz` is a relative [dx, dy, dz] offset from the tracked object.

        Each waypoint dict accepts:
        - xyz: [x, y, z] in world metres (or relative [dx, dy, dz] when frame is set)
        - quat / target_quaternion: [w, x, y, z] (optional; inherits previous or current hand quat)
        - gripper: -1 open / +1 close (optional; changing gripper triggers a clean stop & gripper step)
        - gripper_steps: int (default 5 when gripper changes)
        - hold_s: float (optional hold duration at this waypoint)
        - settle: bool (default False for intermediate via-points; True forces <3mm settling here)
        - blend_m: float (corner rounding radius at intermediate via-points; default 0.025m)
        """
        if not isinstance(waypoints, list) or not waypoints:
            raise ValueError("waypoints must be a non-empty list of dicts with 'xyz'")

        feedback = self._state()
        rs0 = feedback["robot_state"]
        t_start = float(feedback["sim_time_s"])
        T_wb = self._get_world_to_base(rs0)
        names = _extract_arm_joint_names(rs0)
        cur_R = _rotation(default_quaternion).as_matrix() if default_quaternion is not None else quat_wxyz_to_rot(rs0["hand_quaternion"])
        cur_gripper: float | None = self.last_gripper_cmd

        # Normalize waypoints and partition into continuous non-stop segments
        parsed: list[dict[str, Any]] = []
        for idx_w, wp in enumerate(waypoints):
            if not isinstance(wp, dict) or "xyz" not in wp:
                raise ValueError(f"waypoint[{idx_w}] must be a dict containing 'xyz'")
            p = np.asarray(wp["xyz"], dtype=np.float64)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError(f"waypoint[{idx_w}]['xyz'] must be 3 finite metres")
            q_spec = wp.get("quat", wp.get("target_quaternion"))
            if q_spec is not None:
                cur_R = _rotation(q_spec).as_matrix()
            g_spec = wp.get("gripper")
            g_changed = g_spec is not None and (cur_gripper is None or abs(float(g_spec) - cur_gripper) > 1e-3)
            hold_s = max(0.0, float(wp.get("hold_s") or 0.0))
            is_last = idx_w == len(waypoints) - 1
            must_stop = bool(wp.get("settle", False)) or g_changed or hold_s > 0.0 or is_last
            parsed.append({
                "xyz": p,
                "R": cur_R.copy(),
                "gripper": None if g_spec is None else float(g_spec),
                "gripper_changed": g_changed,
                "gripper_steps": max(1, min(30, int(wp.get("gripper_steps", 5)))),
                "hold_s": hold_s,
                "blend_m": max(0.0, float(wp.get("blend_m", blend_m))),
                "must_stop": must_stop,
                "settle": bool(wp.get("settle", settle_final if is_last else g_changed or hold_s > 0.0)),
            })
            if g_spec is not None:
                cur_gripper = float(g_spec)

        segments: list[list[dict[str, Any]]] = []
        buf: list[dict[str, Any]] = []
        for wp in parsed:
            buf.append(wp)
            if wp["must_stop"]:
                segments.append(buf)
                buf = []
        if buf:
            segments.append(buf)

        eff_frame = frame or follow
        if eff_frame is not None:
            return self._move_waypoints_in_frame(
                parsed,
                segments,
                track_id=str(eff_frame),
                step_m=step_m,
                max_joint_vel_rad_s=max_joint_vel_rad_s,
                lead_s=lead_s,
                replan_steps=replan_steps,
                max_sim_s=max_sim_s,
                stop_on_effort_n=stop_on_effort_n,
            )

        total_steps = 0
        total_settled = 0
        stopped_effort = False
        seg_reports: list[dict[str, Any]] = []
        active_width: float | None = None

        for seg_idx, seg in enumerate(segments):
            self.check_cancelled()
            if not feedback["status"]["active"]:
                break
            rs_cur = feedback["robot_state"]
            q_now = rs_cur.get("joint_pos")
            if q_now is None or len(q_now) < 7:
                raise RuntimeError("robot_state.joint_pos unavailable for move_waypoints")
            pts_xyz = [w["xyz"] for w in seg]
            rots_R = [w["R"] for w in seg]
            blends = [w["blend_m"] for w in seg]
            q_stream, ik_pe, ik_oe, ik_ok = generate_blended_waypoint_path(
                q_now[:7],
                pts_xyz,
                rots_R,
                blend_radii=blends,
                T_world_base=T_wb,
                step_m=max(0.006, float(step_m)),
                max_joint_vel_rad_s=max(0.4, min(2.4, float(max_joint_vel_rad_s))),
                dt=self._period(),
            )
            end_wp = seg[-1]
            # Keep previous gripper command during transit; apply new gripper after arriving at segment end
            if q_stream:
                feedback, used, settled, stopped_effort = self._execute_joint_stream(
                    q_stream,
                    names,
                    active_width,
                    settle=end_wp["settle"],
                    target_pos=end_wp["xyz"],
                    target_R=end_wp["R"],
                    stop_on_effort_n=stop_on_effort_n,
                )
                total_steps += used
                total_settled += settled

            if stopped_effort or not feedback["status"]["active"]:
                seg_reports.append({
                    "segment": seg_idx,
                    "n_waypoints": len(seg),
                    "stopped_by_effort": stopped_effort,
                    "ik_ok": bool(ik_ok),
                })
                break

            if end_wp["gripper"] is not None:
                self.last_gripper_cmd = end_wp["gripper"]
                active_width = self._width(end_wp["gripper"])
                if end_wp["gripper_changed"]:
                    g_res = super().set_gripper(gripper=end_wp["gripper"], steps=end_wp["gripper_steps"])
                    total_steps += int(end_wp["gripper_steps"])
                    feedback = self._state()
                    if not feedback["status"]["active"]:
                        break

            if end_wp["hold_s"] > 0.0 and feedback["status"]["active"]:
                self.env.wait(min(end_wp["hold_s"], 10.0))
                feedback = self._state()

            rs_seg = feedback["robot_state"]
            seg_dist = float(np.linalg.norm(end_wp["xyz"] - np.asarray(rs_seg["hand_position"], dtype=np.float64)))
            seg_reports.append({
                "segment": seg_idx,
                "n_waypoints": len(seg),
                "end_dist_m": round(seg_dist, 4),
                "gap_mm": round(float(rs_seg.get("finger_gap", 0.0)) * 1000.0, 1),
                "ik_ok": bool(ik_ok),
            })

        actual = feedback["robot_state"]
        last_wp = parsed[-1]
        final_dist = float(np.linalg.norm(last_wp["xyz"] - np.asarray(actual["hand_position"], dtype=np.float64)))
        final_ori = float(np.linalg.norm(orientation_error_rotvec(quat_wxyz_to_rot(actual["hand_quaternion"]), last_wp["R"])))
        completed = feedback["status"]["active"] and (len(seg_reports) == len(segments) or stopped_effort)
        return ToolResult(
            data=_enrich_motion_data(
                {
                    "name": "move_waypoints",
                    "success": completed,
                    "completed": completed,
                    "stop_reason": "effort_threshold" if stopped_effort else ("completed" if completed else "episode_end"),
                    "stopped_by_effort": stopped_effort,
                    "n_waypoints": len(parsed),
                    "n_segments": len(segments),
                    "steps_used": total_steps,
                    "settle_steps_used": total_settled,
                    "sim_elapsed_s": round(float(feedback["sim_time_s"]) - t_start, 3),
                    "final_eef_pos": actual["hand_position"],
                    "final_dist_m": round(final_dist, 4),
                    "final_orientation_error_rad": round(final_ori, 4),
                    "segments": seg_reports,
                    "sim_time_s": feedback["sim_time_s"],
                    "terminated": feedback["status"]["success"],
                    "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
                },
                actual,
                target_pos=last_wp["xyz"],
                target_rot_mat=last_wp["R"],
            )
        )

    @tool
    def find_feasible_pose(
        self,
        xyz: list[float],
        *,
        target_quaternion: list[float],
        yaw_search: bool = True,
        tilt_search_deg: float = 0.0,
        z_offsets: list[float] | None = None,
        mode: str = "curobo",
    ) -> ToolResult:
        """0-sim-time batch reachability & collision solver (replaces sequential dry_run loops).

        Tests exact pose, 180-deg symmetric gripper flip, nearby local-Z yaws, and optional
        tilt/Z offsets against fast local 7-DoF IK and (for mode='curobo') cuRobo plan_path.
        """
        target = np.asarray(xyz, dtype=np.float64)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("xyz must be 3 finite metres")
        R0 = _rotation(target_quaternion).as_matrix()
        q0_wxyz = rot_to_quat_wxyz(R0).tolist()
        feedback = self._state()
        rs = feedback["robot_state"]
        q_now = rs.get("joint_pos")
        if q_now is None or len(q_now) < 7:
            raise RuntimeError("robot_state.joint_pos unavailable")
        T_wb = self._get_world_to_base(rs)

        z_list = [0.0] if not z_offsets else [float(dz) for dz in z_offsets[:5]]
        yaw_deltas = (0.0, 15.0, -15.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0) if yaw_search else (0.0,)
        base_cands = orientation_candidates(q0_wxyz, include_flip=True, yaw_deg_deltas=yaw_deltas)

        tilt_deg = max(0.0, min(35.0, float(tilt_search_deg)))
        tilt_rots = [("", np.eye(3))]
        if tilt_deg > 1.0:
            rad = math.radians(tilt_deg)
            for lbl_t, axis in ((f"_tx+{tilt_deg:.0f}", [rad, 0, 0]), (f"_tx-{tilt_deg:.0f}", [-rad, 0, 0]),
                                (f"_ty+{tilt_deg:.0f}", [0, rad, 0]), (f"_ty-{tilt_deg:.0f}", [0, -rad, 0])):
                tilt_rots.append((lbl_t, Rotation.from_rotvec(axis).as_matrix()))

        # Stage 1: Fast local 7-DoF IK filter (<1ms per candidate)
        ik_passed: list[dict[str, Any]] = []
        for dz in z_list:
            p_cand = target + np.array([0.0, 0.0, dz], dtype=np.float64)
            for t_lbl, R_t in tilt_rots:
                for y_lbl, q_c in base_cands:
                    R_c = quat_wxyz_to_rot(q_c) @ R_t
                    q_sol, pe, oe, ok = solve_ik_dls(p_cand, R_c, q_now[:7], T_world_base=T_wb, max_iter=45)
                    if ok:
                        q_wxyz_c = [round(float(x), 5) for x in rot_to_quat_wxyz(R_c)]
                        ik_passed.append({
                            "label": f"{y_lbl}{t_lbl}" + (f"_dz{dz:+.3f}" if abs(dz) > 1e-4 else ""),
                            "xyz": [round(float(x), 5) for x in p_cand],
                            "quaternion": q_wxyz_c,
                            "ik_pos_err_mm": round(pe * 1000.0, 2),
                            "ik_ori_err_deg": round(math.degrees(oe), 2),
                            "joint_dist": float(np.linalg.norm(q_sol - np.asarray(q_now[:7], dtype=np.float64))),
                        })
                    if len(ik_passed) >= 24:
                        break
                if len(ik_passed) >= 24:
                    break

        best_ik = ik_passed[0] if ik_passed else None
        if str(mode or "curobo").strip().lower() != "curobo":
            return ToolResult(
                data=_enrich_motion_data(
                    {
                        "name": "find_feasible_pose",
                        "mode": mode,
                        "dry_run": True,
                        "feasible": best_ik is not None,
                        "best_ik_direct": best_ik,
                        "ik_candidates_found": len(ik_passed),
                        "sim_time_s": feedback["sim_time_s"],
                    },
                    rs,
                )
            )

        # Stage 2: Probe cuRobo plan_path on up to 8 top IK-feasible candidates (prioritizing exact/flip/low joint move)
        best_curobo = None
        last_err = ""
        probe_list = ik_passed[:2] + sorted(ik_passed[2:], key=lambda x: x["joint_dist"])[:6]
        for cand in probe_list:
            planned = self.env.plan_path(cand["xyz"], cand["quaternion"])
            if planned.get("status") == "Success":
                best_curobo = {
                    **cand,
                    "waypoints": len(planned.get("position") or []),
                }
                break
            last_err = str(planned.get("error", "path planning failed"))

        if best_curobo is not None:
            return ToolResult(
                data=_enrich_motion_data(
                    {
                        "name": "find_feasible_pose",
                        "mode": "curobo",
                        "dry_run": True,
                        "feasible": True,
                        "best_curobo": best_curobo,
                        "best_ik_direct": best_ik,
                        "ik_candidates_found": len(ik_passed),
                        "sim_time_s": feedback["sim_time_s"],
                    },
                    rs,
                )
            )

        fail_kind, hint = self._diagnose_curobo_failure(feedback)
        return ToolResult(
            data=_enrich_motion_data(
                {
                    "name": "find_feasible_pose",
                    "mode": "curobo",
                    "dry_run": True,
                    "feasible": False,
                    "best_curobo": None,
                    "best_ik_direct": best_ik,
                    "ik_candidates_found": len(ik_passed),
                    "plan_failure_kind": fail_kind,
                    "error": last_err or ("no IK solution found" if not ik_passed else "curobo rejected all candidates"),
                    "hint": hint,
                    "sim_time_s": feedback["sim_time_s"],
                },
                rs,
            )
        )


class SingleArmVistaPyRuaToolkit(BaseRUABenchPyRuaToolkit, BaseRUABenchToolkit):
    """Single-arm PyRUA-Lean toolkit augmented with VISTA v2 lossless memory, white-box motion, & Track-On2."""

    def __init__(self, *, vista_config: VistaConfig | None = None, **kwargs: Any):
        self.vista_config = vista_config or VistaConfig.from_env()
        self._vista_output_dir = Path(kwargs["output_dir"]) / self.vista_config.vista_dir_name
        self._vista_output_dir.mkdir(parents=True, exist_ok=True)
        self.tracker = ZeroTaxTrackOn2Client(
            self.vista_config.tracker_urls,
            sam3_url=self.vista_config.sam3_url,
        )

        # Preserve rich docs on overridden official tools
        overrides = dict(kwargs.get("tool_overrides") or {})
        extra_docs: dict[str, str] = {
            "move_pose": (
                " White-box options: mode='curobo'|'linear'|'ik_direct', dry_run=True (0 sim time), "
                "allow_yaw_flip=True (auto 180-deg flip & nearby yaw search)."
            ),
        }
        if self.vista_config.enable_tracker:
            extra_docs["move_pose"] += (
                " Closed-loop tracking: follow=<track_id> (auto-computes offset=xyz-ref_xyz if xyz given), "
                "offset=[dx,dy,dz], lead_s='auto'|float, max_sim_s=4.0."
            )
            extra_docs["set_gripper"] = (
                " Optional co-moving grasp: follow=<track_id> (and optional offset). Reports finger_applied_effort_n."
            )
            extra_docs["release"] = (
                " Optional co-moving drop: follow=<track_id> (and optional offset)."
            )
        for tname, suffix in extra_docs.items():
            if tname in overrides:
                base_desc = overrides[tname].get("description", "")
                overrides[tname] = {**overrides[tname], "description": base_desc + suffix}
        kwargs["tool_overrides"] = overrides
        kwargs["primitive_class"] = VistaSingleArmPrimitives

        super().__init__(**kwargs)

        self.primitives.tracker_client = self.tracker
        self.primitives.vista_config = self.vista_config

        self._readonly_calls_since_phys = 0
        self._physical_actions_total = 0
        self._motion_actions_total = 0
        self._pre_finish_guards_used = 0
        self._last_critic_fail_motion_count: int | None = None
        self.visual_critic = IndependentVisualCritic(
            reasoning_effort=self.vista_config.critic_reasoning_effort,
        )
        self.vista_tools = VistaVisualTools(
            self.state,
            self._vista_output_dir,
            max_working_chars=self.vista_config.max_working_chars,
        )
        if self.vista_config.enable_visual_tools:
            for decl in iter_tools(self.vista_tools):
                self.add_tool(decl)

        v3_tk_tools = {"finish"}
        if self.vista_config.enable_tracker:
            v3_tk_tools.update({"track", "track_status", "untrack", "wait_until"})
        if self.vista_config.enable_v3_perception:
            v3_tk_tools.update({"segment_3d", "triangulate_2view"})
        if self.vista_config.enable_visual_critic:
            v3_tk_tools.add("verify_visual")
        for decl in iter_tools(self):
            if decl.name in v3_tk_tools:
                self.add_tool(decl, replace=True)
        for name in ("track", "track_status", "untrack", "wait_until", "segment_3d", "triangulate_2view", "verify_visual"):
            if name not in v3_tk_tools and hasattr(self, "_tools") and name in self._tools:
                del self._tools[name]

    @property
    def vista_dir(self) -> Path:
        return self._vista_output_dir

    def _refresh_active_tracks_from_obs(self, obs: dict[str, Any]) -> None:
        if not self.vista_config.enable_tracker or not self.tracker.tracks:
            return
        try:
            fr = _obs_to_tracker_frame(obs)
            self.tracker.push_frame(
                rgb=fr["rgb"],
                depth=fr["depth"],
                cam_meta=fr["cam_meta"],
                t_sim=fr["t_sim"],
                eef_pos=fr["eef_pos"],
            )
        except Exception:
            pass

    def execute_tool(self, name: str, input_dict: dict[str, Any]):
        motion_tools = {
            "move_pose", "move_delta", "rotate_wrist", "rotate_pitch",
            "move_joints", "rotate_about_point", "move_waypoints",
            "set_gripper", "release",
        }
        is_dry_run = bool((input_dict or {}).get("dry_run", False))
        if name in motion_tools and not is_dry_run:
            self._readonly_calls_since_phys = 0
            self._physical_actions_total += 1
            self._motion_actions_total += 1
        elif name in {"wait", "wait_until"}:
            self._physical_actions_total += 1
        elif name in {
            "inspect", "compare", "view_env_state", "observe", "view_camera_meta",
            "back_project", "find_feasible_pose", "segment_3d", "triangulate_2view", "verify_visual",
        } or is_dry_run:
            self._readonly_calls_since_phys += 1
        return super().execute_tool(name, input_dict)

    def _capture(self, observation, command, result, elapsed_s, *, include_images=True):
        if command.get("action") == "observe" and self.tracker.tracks:
            self._refresh_active_tracks_from_obs(observation)
        return super()._capture(observation, command, result, elapsed_s, include_images=include_images)

    @tool(readonly=True)
    def track(
        self,
        step: int = -1,
        camera: str = "agentview",
        row: int | None = None,
        col: int | None = None,
        xyz: list[float] | None = None,
        label: str = "",
    ) -> ToolResult:
        """Bind a zero-tax GPU Track-On2 3D tracker to an object seen at `step` (0 sim time).
        Provide either (row, col) in native `agentview` pixels OR world `xyz` metres.
        Optional `label` enables SAM3 re-anchor on occlusion. Replays saved frames up to latest step.
        """
        if not self.vista_config.enable_tracker:
            raise RuntimeError("Tracker is disabled in current VistaConfig")
        if camera not in {"agentview", "main", "external"}:
            raise ValueError("track currently requires external/agentview camera")
        rec = self.state.get(step)
        latest = self.state.get(-1)
        f0 = _record_to_tracker_frame(self.state, rec.step_idx)

        if xyz is not None:
            ref_xyz = np.asarray(xyz, dtype=np.float32)
            if ref_xyz.shape != (3,) or not np.isfinite(ref_xyz).all():
                raise ValueError("xyz must be 3 finite metres")
        elif row is not None and col is not None:
            ref_xyz = back_project_world(f0["depth"], f0["cam_meta"], int(row), int(col)).astype(np.float32)
        else:
            raise ValueError("provide either (row, col) or xyz")

        frames = [f0]
        if latest.step_idx > rec.step_idx:
            all_steps = [s for s in range(rec.step_idx + 1, latest.step_idx + 1)]
            if len(all_steps) > 8:
                idxs = np.linspace(0, len(all_steps) - 1, 8).astype(int)
                all_steps = [all_steps[i] for i in idxs]
            for s_idx in all_steps:
                try:
                    frames.append(_record_to_tracker_frame(self.state, s_idx))
                except Exception:
                    continue

        st = self.tracker.init_track(frames=frames, ref_xyz=ref_xyz, label=label)
        return ToolResult(
            data={
                "ok": True,
                "init_step": rec.step_idx,
                "replayed_frames": len(frames),
                **st,
            }
        )

    @tool(readonly=True)
    def track_status(self, track_id: str | None = None, refresh: bool = True) -> ToolResult:
        """Query live 3D xyz, velocity, n_inliers, step_jump_m, and jump_warning (0 sim time)."""
        if not self.vista_config.enable_tracker:
            raise RuntimeError("Tracker is disabled in current VistaConfig")
        if refresh and self.tracker.tracks:
            obs = self.env.observe()
            self._refresh_active_tracks_from_obs(obs)
        if track_id is not None:
            if track_id not in self.tracker.tracks:
                raise ValueError(f"unknown track_id {track_id!r}")
            return ToolResult(data=dict(self.tracker.tracks[track_id]))
        return ToolResult(data={"active_tracks": self.tracker.active_summary()})

    @tool(readonly=True)
    def untrack(self, track_id: str | None = None) -> ToolResult:
        """Release one active track (or all tracks if track_id=None). Costs 0 sim time."""
        removed = self.tracker.untrack(track_id)
        return ToolResult(data={"removed": removed, "remaining": list(self.tracker.tracks.keys())})

    def _cam_key(self, camera: str) -> str:
        c = str(camera or "agentview").strip().lower()
        return "external" if c in {"agentview", "main", "external"} else c

    @tool(readonly=True)
    def segment_3d(
        self,
        prompt: str | None = None,
        *,
        camera: str = "agentview",
        point: list[int] | None = None,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> ToolResult:
        """0-sim-time GPU SAM3 segmentation + MAD-filtered 3D Oriented Bounding Box (OBB) & PCA axis.

        Provide a text `prompt` (e.g. 'red cup', 'handle', 'bowl') and/or `point=[row, col]`.
        Returns ranked 3D OBBs with center_xyz, top_center_xyz, z_min/z_max, extents_lwh_m,
        principal_yaw_rad, grasp_width_m, recommended_top_quats, and transparent_or_depth_missing.
        """
        if prompt is None and point is None:
            raise ValueError("provide text `prompt` or `point=[row, col]`")
        cam_k = self._cam_key(camera)
        obs = self.env.observe() if hasattr(self.env, "observe") else (getattr(self, "_observation", None) or self.env.last_obs)
        frames = obs.get("frames") or {}
        depths = obs.get("depth_frames") or {}
        cams = obs.get("cameras") or {}
        if cam_k not in frames or cam_k not in cams:
            raise ValueError(f"camera {camera!r} unavailable; available={list(frames.keys())}")
        rgb = np.asarray(frames[cam_k], dtype=np.uint8)[..., :3]
        depth_m = depths.get(cam_k)
        pt_rc = None if point is None else (float(point[0]), float(point[1]))

        cands = sam3_segment(
            rgb,
            sam3_url=self.vista_config.sam3_url,
            text_prompt=prompt,
            point_rc=pt_rc,
            top_k=int(top_k),
            min_score=float(min_score),
        )
        objects: list[dict[str, Any]] = []
        for c in cands:
            if depth_m is not None:
                obb = mask_to_3d_obb(c["mask"], depth_m, cams[cam_k])
            else:
                obb = {"valid": False, "transparent_or_depth_missing": True}
            objects.append({
                "score": round(float(c["score"]), 4),
                "box_xyxy": c["box_xyxy"],
                **obb,
            })
        return ToolResult(
            data={
                "camera": camera,
                "prompt": prompt,
                "found": len(objects) > 0,
                "count": len(objects),
                "objects": objects,
            }
        )

    @tool(readonly=True)
    def triangulate_2view(
        self,
        pt_a: list[float],
        pt_b: list[float],
        *,
        cam_a: str = "agentview",
        cam_b: str = "wrist",
        step_a: int = -1,
        step_b: int = -1,
    ) -> ToolResult:
        """0-sim-time calibrated 2-view epipolar triangulation (0 depth required, <3mm accuracy).

        Pass `pt_a=[row, col]` in `cam_a` at `step_a` and `pt_b=[row, col]` in `cam_b` at `step_b`.
        Works on transparent glassware, flames, or NaN-depth surfaces across agentview+wrist
        OR across two distinct wrist poses (cam_a='wrist', cam_b='wrist', step_a=k1, step_b=k2).
        """
        if len(pt_a) != 2 or len(pt_b) != 2:
            raise ValueError("pt_a and pt_b must each be [row, col]")
        ka, kb = self._cam_key(cam_a), self._cam_key(cam_b)

        def _get_cam(step_idx: int, key: str) -> dict[str, Any]:
            if step_idx == -1:
                obs_cur = getattr(self, "_observation", None) or self.env.last_obs
                if obs_cur and key in (obs_cur.get("cameras") or {}):
                    return obs_cur["cameras"][key]
            rec = self.state.get(step_idx)
            cams = rec.state.get("cameras") or {}
            if key not in cams:
                raise ValueError(f"camera {key!r} not stored at step {rec.step_idx}")
            return cams[key]

        meta_a = _get_cam(int(step_a), ka)
        meta_b = _get_cam(int(step_b), kb)
        res = triangulate_two_views(
            meta_a,
            (float(pt_a[0]), float(pt_a[1])),
            meta_b,
            (float(pt_b[0]), float(pt_b[1])),
        )
        res["cam_a"] = cam_a
        res["cam_b"] = cam_b
        res["step_a"] = int(step_a)
        res["step_b"] = int(step_b)
        return ToolResult(data=res)

    def _run_on_trigger(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Execute an immediate zero-LLM-latency reflex action when wait_until triggers."""
        act = str(spec.get("action", "")).strip().lower()
        if act == "lift":
            dz = float(spec.get("dz", 0.12))
            fb = self.primitives._state()
            rs = fb["robot_state"]
            p = list(rs["hand_position"])
            p[2] += dz
            r = self.primitives.move_pose(
                p,
                target_quaternion=list(rs["hand_quaternion"]),
                gripper=spec.get("gripper"),
                mode=str(spec.get("mode", "linear")),
                settle=bool(spec.get("settle", False)),
            )
            return {"executed": "lift", "dz": dz, "result": r.data}
        if act == "move_delta":
            dxyz = [float(x) for x in spec["dxyz"]]
            fb = self.primitives._state()
            rs = fb["robot_state"]
            p = [rs["hand_position"][i] + dxyz[i] for i in range(3)]
            r = self.primitives.move_pose(
                p,
                target_quaternion=list(spec.get("target_quaternion") or rs["hand_quaternion"]),
                gripper=spec.get("gripper"),
                mode=str(spec.get("mode", "linear")),
                settle=bool(spec.get("settle", True)),
            )
            return {"executed": "move_delta", "dxyz": dxyz, "result": r.data}
        if act == "gripper":
            r = self.primitives.set_gripper(
                gripper=float(spec.get("gripper", -1.0)),
                steps=int(spec.get("steps", 5)),
            )
            return {"executed": "gripper", "result": r.data}
        if act == "move_pose":
            fb = self.primitives._state()
            rs = fb["robot_state"]
            r = self.primitives.move_pose(
                spec["xyz"],
                target_quaternion=list(spec.get("target_quaternion") or rs["hand_quaternion"]),
                gripper=spec.get("gripper"),
                mode=str(spec.get("mode", "linear")),
                settle=bool(spec.get("settle", True)),
            )
            return {"executed": "move_pose", "result": r.data}
        if act == "rotate_about_point":
            r = self.primitives.rotate_about_point(
                spec["pivot_xyz"],
                spec["axis"],
                float(spec["angle_deg"]),
                gripper=spec.get("gripper"),
                mode=str(spec.get("mode", "ik_direct")),
            )
            return {"executed": "rotate_about_point", "result": r.data}
        return {"executed": None, "error": f"unknown on_trigger action {act!r}"}

    @tool
    def wait_until(
        self,
        seconds: float = 5.0,
        *,
        track_id: str | None = None,
        x_range: list[float] | None = None,
        y_range: list[float] | None = None,
        z_range: list[float] | None = None,
        dist_to_xyz: list[float] | None = None,
        max_dist_m: float | None = None,
        visual_change_thresh: float | None = None,
        camera: str = "agentview",
        crop: list[int] | None = None,
        color_monitor: dict[str, Any] | None = None,
        effort_thresh_n: float | None = None,
        effort_op: str = "gt",
        gap_range: list[float] | None = None,
        on_trigger: dict[str, Any] | None = None,
        check_dt: float = 0.2,
    ) -> ToolResult:
        """High-frequency (up to 20 Hz) event-driven wait with optional zero-latency `on_trigger` reflex.

        Monitors any combination of:
        - `track_id` entering x_range/y_range/z_range or within max_dist_m of dist_to_xyz;
        - `visual_change_thresh` on `camera` ('agentview'|'wrist') inside `crop=[r0,c0,r1,c1]`;
        - `color_monitor`: RGB/HSV ROI pixel fraction or channel mean/delta threshold;
        - `effort_thresh_n` (`effort_op='gt'|'lt'`) or `gap_range=[lo_m, hi_m]` jaw proprioception.
        When triggered, optional `on_trigger` ('lift'|'move_delta'|'gripper'|'move_pose'|'rotate_about_point')
        executes immediately on that exact simulation tick (0 LLM roundtrip delay).
        """
        _positive(seconds, "seconds")
        seconds = min(float(seconds), 30.0)
        check_dt = max(0.05, min(1.0, float(check_dt)))
        cam_k = self._cam_key(camera)
        if track_id is not None and track_id not in self.tracker.tracks:
            raise ValueError(f"unknown track_id {track_id!r}")

        def _extract_roi(obs_d: dict[str, Any]) -> np.ndarray:
            arr = np.asarray(obs_d["frames"][cam_k][..., :3], dtype=np.uint8)
            if crop is not None and len(crop) == 4:
                r0, c0, r1, c1 = [int(v) for v in crop]
                r0, r1 = max(0, r0), min(arr.shape[0], r1)
                c0, c1 = max(0, c0), min(arr.shape[1], c1)
                arr = arr[r0:r1, c0:c1]
            return arr

        obs0 = self.env.observe()
        t_start = float(obs0.get("sim_time_s", 0.0))
        ref_rgb = _extract_roi(obs0).astype(np.int16) if visual_change_thresh is not None else None
        ref_color_stats = None
        if color_monitor is not None:
            _, ref_color_stats = eval_color_monitor(_extract_roi(obs0), color_monitor, None)

        triggered = False
        reason = "timeout"
        last_track = dict(self.tracker.tracks[track_id]) if track_id else None
        last_diff = 0.0
        last_color_stats: dict[str, float] | None = ref_color_stats
        last_effort: list[float] | None = None
        waited = 0.0

        while waited < seconds - 1e-6:
            self.raise_if_cancelled()
            dt = min(check_dt, seconds - waited)
            self.env.wait(dt)
            waited += dt
            obs = self.env.observe()
            if not obs["status"]["active"]:
                reason = "episode_end"
                break

            if track_id is not None:
                self._refresh_active_tracks_from_obs(obs)
                last_track = dict(self.tracker.tracks[track_id])
                p = last_track["xyz"]
                conds = []
                if x_range is not None:
                    conds.append(float(x_range[0]) <= p[0] <= float(x_range[1]))
                if y_range is not None:
                    conds.append(float(y_range[0]) <= p[1] <= float(y_range[1]))
                if z_range is not None:
                    conds.append(float(z_range[0]) <= p[2] <= float(z_range[1]))
                if dist_to_xyz is not None and max_dist_m is not None:
                    d = float(np.linalg.norm(np.asarray(p) - np.asarray(dist_to_xyz, dtype=float)))
                    conds.append(d <= float(max_dist_m))
                if conds and all(conds):
                    triggered = True
                    reason = "track_condition_met"
                    break

            if color_monitor is not None:
                hit_c, last_color_stats = eval_color_monitor(_extract_roi(obs), color_monitor, ref_color_stats)
                if hit_c:
                    triggered = True
                    reason = "color_monitor_met"
                    break

            if visual_change_thresh is not None and ref_rgb is not None:
                arr = _extract_roi(obs).astype(np.int16)
                last_diff = float(np.abs(arr - ref_rgb).mean())
                if last_diff >= float(visual_change_thresh):
                    triggered = True
                    reason = "visual_change_met"
                    break

            if effort_thresh_n is not None or gap_range is not None:
                rs_now = obs.get("robot_state")
                if rs_now is None and isinstance(obs.get("robots"), dict) and obs["robots"]:
                    rs_now = next(iter(obs["robots"].values())).get("state")
                rs_now = rs_now or {}
                if effort_thresh_n is not None:
                    eff = rs_now.get("finger_applied_effort_n")
                    if isinstance(eff, (list, tuple)) and len(eff) >= 2:
                        last_effort = [round(float(eff[0]), 2), round(float(eff[1]), 2)]
                        mag = max(abs(float(eff[0])), abs(float(eff[1])))
                        hit_e = (mag > float(effort_thresh_n)) if effort_op in ("gt", ">") else (mag < float(effort_thresh_n))
                        if hit_e:
                            triggered = True
                            reason = "effort_condition_met"
                            break
                if gap_range is not None and len(gap_range) == 2:
                    fg = rs_now.get("finger_gap")
                    if isinstance(fg, (int, float)) and float(gap_range[0]) <= float(fg) <= float(gap_range[1]):
                        triggered = True
                        reason = "gap_condition_met"
                        break

        trigger_exec = None
        if triggered and isinstance(on_trigger, dict) and on_trigger:
            try:
                trigger_exec = self._run_on_trigger(on_trigger)
            except Exception as exc:
                trigger_exec = {"executed": None, "error": f"{type(exc).__name__}: {exc}"}

        cur_t = float(self.env.last_obs.get("sim_time_s", t_start + waited)) if self.env.last_obs else t_start + waited
        return ToolResult(
            data={
                "triggered": triggered,
                "reason": reason,
                "waited_sim_s": round(cur_t - t_start, 3),
                "sim_time_s": cur_t,
                "track": last_track,
                "visual_mean_abs_diff": round(last_diff, 2) if visual_change_thresh is not None else None,
                "color_stats": last_color_stats,
                "finger_applied_effort_n": last_effort,
                "on_trigger_result": trigger_exec,
            }
        )

    def _collect_critic_images(self, *, crop: list[int] | None = None, camera: str = "agentview") -> tuple[list[tuple[str, np.ndarray]], dict[str, Any], str]:
        obs = self.env.observe()
        frames = obs.get("frames") or {}
        imgs: list[tuple[str, np.ndarray]] = []
        if "external" in frames:
            imgs.append(("agentview", np.asarray(frames["external"], dtype=np.uint8)[..., :3]))
        if "wrist" in frames:
            imgs.append(("wrist", np.asarray(frames["wrist"], dtype=np.uint8)[..., :3]))
        if crop is not None and len(crop) == 4:
            ck = self._cam_key(camera)
            if ck in frames:
                arr = np.asarray(frames[ck], dtype=np.uint8)[..., :3]
                r0, c0, r1, c1 = [int(v) for v in crop]
                r0, r1 = max(0, r0), min(arr.shape[0], r1)
                c0, c1 = max(0, c0), min(arr.shape[1], c1)
                if r1 > r0 + 4 and c1 > c0 + 4:
                    imgs.append((f"{camera}_crop", arr[r0:r1, c0:c1]))
        instr = str(obs.get("instruction") or self.env.metadata.get("instruction") or "")
        hw = self.vista_hardware_summary()
        return imgs, hw, instr

    @tool(readonly=True)
    def verify_visual(
        self,
        claim: str,
        *,
        crop: list[int] | None = None,
        camera: str = "agentview",
    ) -> ToolResult:
        """0-sim-time independent fresh-context visual audit of `claim` against current public RGB views + robot state."""
        imgs, hw, instr = self._collect_critic_images(crop=crop, camera=camera)
        audit = self.visual_critic.audit(
            instruction=instr,
            claim=str(claim),
            robot_state_summary=hw,
            images=imgs,
            mode="verify",
        )
        return ToolResult(data={"claim": claim, **audit})

    @tool
    def finish(self, status: str, summary: str, *, force: bool = False) -> ToolResult:
        """End the attempt. If status=='success' while environment status.active is still True and success is False,
        runs an automatic 0-sim-time independent visual pre-finish audit first unless force=True.
        """
        st_norm = str(status or "").strip().lower()
        if (
            st_norm == "success"
            and self.vista_config.enable_pre_finish_guard
            and self._pre_finish_guards_used < int(self.vista_config.max_pre_finish_guards)
        ):
            # If the prior audit returned high-confidence FAIL and 0 physical motions were executed since,
            # push back ONCE even if force=True (bounded by max_pre_finish_guards so never deadlocks).
            if (
                force
                and self._last_critic_fail_motion_count is not None
                and self._motion_actions_total == self._last_critic_fail_motion_count
            ):
                obs = self.env.observe()
                env_st = obs.get("status") or {}
                if bool(env_st.get("active", False)) and not bool(env_st.get("success", False)):
                    self._pre_finish_guards_used += 1
                    self._last_critic_fail_motion_count = None
                    return ToolResult(
                        data={
                            "finished": False,
                            "blocked_premature_finish": True,
                            "force_override_blocked_once": True,
                            "guard_count": self._pre_finish_guards_used,
                            "episode_active": True,
                            "native_success": False,
                            "sim_time_s": obs.get("sim_time_s"),
                            "hint": (
                                "FORCE_OVERRIDE_BLOCKED_ONCE: The independent visual critic returned a "
                                "high-confidence FAIL and 0 physical corrections have been executed since that audit. "
                                "Do NOT dismiss a fresh-context FAIL audit using assumptions alone — physically fix "
                                "the flagged placement/orientation/clearance flaw first. Calling finish(..., force=True) "
                                "again will proceed unconditionally."
                            ),
                        }
                    )
            if not force:
                obs = self.env.observe()
                env_st = obs.get("status") or {}
                if bool(env_st.get("active", False)) and not bool(env_st.get("success", False)):
                    self._pre_finish_guards_used += 1
                    imgs, hw, instr = self._collect_critic_images()
                    audit = self.visual_critic.audit(
                        instruction=instr,
                        claim=f"Agent claims task is complete and ready to finish: {summary}",
                        robot_state_summary=hw,
                        images=imgs,
                        mode="pre_finish",
                    )
                    if str(audit.get("verdict", "")).upper() == "FAIL" and float(audit.get("confidence", 0.0) or 0.0) >= 0.75:
                        self._last_critic_fail_motion_count = self._motion_actions_total
                    else:
                        self._last_critic_fail_motion_count = None
                    return ToolResult(
                        data={
                            "finished": False,
                            "blocked_premature_finish": True,
                            "guard_count": self._pre_finish_guards_used,
                            "episode_active": True,
                            "native_success": False,
                            "sim_time_s": obs.get("sim_time_s"),
                            "critic": audit,
                            "hint": (
                                "PRE-FINISH AUDIT: environment status.active is still True (native success=False). "
                                "Inspect critic issues above carefully (especially final hand release/retraction, "
                                "object orientation/alignment, closed doors/lids, or pending steps). Fix any issue "
                                "or wait briefly for settling; call robo.finish('success', summary, force=True) ONLY "
                                "if you are certain the task only evaluates at horizon end."
                            ),
                        }
                    )
        return super().finish(status=status, summary=summary)

    def vista_hardware_summary(self) -> dict[str, Any]:
        """Immutable public sensor facts injected into [VISTA STATE HEADER]."""
        obs = getattr(self, "_observation", None) or self.env.last_obs or {}
        rs = obs.get("robot_state")
        if rs is None and isinstance(obs.get("robots"), dict) and obs["robots"]:
            rs = next(iter(obs["robots"].values())).get("state")
        rs = rs or {}
        status = obs.get("status") or obs.get("environment_status") or {}
        fg = rs.get("finger_gap")
        g_cmd = getattr(self.primitives, "last_gripper_cmd", -1.0)
        empty_warn = bool(g_cmd >= 0.8 and isinstance(fg, (int, float)) and float(fg) < 0.0025)
        try:
            latest_step = self.state.get(-1).step_idx
        except Exception:
            latest_step = None
        q_pos = rs.get("joint_pos")
        jlim = joint_limit_diagnostics(q_pos[:7]) if (isinstance(q_pos, (list, tuple)) and len(q_pos) >= 7) else []
        return {
            "step": latest_step,
            "sim_time_s": obs.get("sim_time_s", obs.get("captured_sim_time_s")),
            "ee_pos": rs.get("hand_position"),
            "finger_mid_position": rs.get("finger_mid_position"),
            "finger_gap_m": fg,
            "finger_applied_effort_n": rs.get("finger_applied_effort_n"),
            "near_joint_limits": jlim,
            "gripper_empty_warning": empty_warn,
            "episode_active": bool(status.get("active", True)),
            "active_tracks": self.tracker.active_summary(),
            "readonly_calls_since_phys": int(self._readonly_calls_since_phys),
            "physical_actions_total": int(self._physical_actions_total),
            "motion_actions_total": int(self._motion_actions_total),
        }

    def vista_state_provider(self) -> dict[str, Any]:
        return {
            "hardware": self.vista_hardware_summary(),
            "working_md": self.vista_tools.current_working_text(),
        }

    def close(self):
        try:
            stats_out = self._vista_output_dir / "tracker_stats.json"
            stats_out.write_text(json.dumps(self.tracker.stats, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass
        try:
            self.tracker.close()
        except Exception:
            pass
        return super().close()
