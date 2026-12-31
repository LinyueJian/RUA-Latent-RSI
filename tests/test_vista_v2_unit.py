"""Comprehensive unit tests for VISTA v2 (lossless text, white-box motion, auto-offset follow, diagnostics)."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUABENCH_RPENT = Path("/data1/xinhai/projects/tianyi/RUABench/policy/agent/rpent")
for p in (str(ROOT), str(RUABENCH_RPENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pydantic_ai.messages import BinaryContent, ModelRequest, ModelResponse, TextPart, ToolReturnPart, UserPromptPart
from rpent.tools import iter_tools

from vista_v1.config import VistaConfig
from vista_v1.panda_kinematics import (
    DEFAULT_WORLD_TO_BASE,
    PANDA_JOINT_NAMES,
    fk_panda_hand,
    flip_gripper_180,
)
from vista_v1.toolkit_vista import VistaSingleArmPrimitives
from vista_v1.tracker_client import ZeroTaxTrackOn2Client
from vista_v1.visual_harness import VistaVisualHarnessCapability
import run_vista_batch as rvb


class _MockEnv:
    def __init__(self, q_init: np.ndarray, *, start_in_collision: bool = False, flip_only: bool = False):
        self.q = np.array(q_init, dtype=np.float64)
        self.start_in_collision = start_in_collision
        self.flip_only = flip_only
        self.t = 1.0
        self.executed_actions = []
        self.plan_calls = []
        self.metadata = {
            "robot_id": "panda",
            "control_hz": 20.0,
            "gripper_max_width_m": 0.08,
        }
        self.last_obs = {"episode_id": "ep0"}

    def _robot_state(self):
        p, R, q_wxyz, _ = fk_panda_hand(self.q, DEFAULT_WORLD_TO_BASE)
        fmid = p + R @ np.array([0.0, 0.0, 0.0584])
        return {
            "robot_id": "panda",
            "joint_names": list(PANDA_JOINT_NAMES) + ["panda_finger_joint1", "panda_finger_joint2"],
            "hand_position": p.tolist(),
            "hand_quaternion": q_wxyz.tolist(),
            "finger_mid_position": fmid.tolist(),
            "joint_pos": self.q.tolist() + [0.025, 0.025],
            "finger_gap": 0.05,
            "finger_applied_effort_n": [-12.5, -12.3],
        }

    def motion_state(self):
        return {
            "episode_id": "ep0",
            "sim_time_s": self.t,
            "status": {"active": True, "success": False},
            "robot_state": self._robot_state(),
        }

    def _execution_result(self, fb):
        return fb

    def plan_path(self, xyz, quat):
        self.plan_calls.append((list(xyz), list(quat)))
        if self.start_in_collision:
            return {"status": "Fail", "error": "collision or motion constraints rejected the plan"}
        p_cur, _, q_cur, _ = fk_panda_hand(self.q, DEFAULT_WORLD_TO_BASE)
        is_cur = np.linalg.norm(np.asarray(xyz) - p_cur) < 1e-3
        if self.flip_only and not is_cur:
            # Reject exact quat (call 1), accept flipped quat (call 3+ after probe)
            if len(self.plan_calls) == 1:
                return {"status": "Fail", "error": "IK failed"}
        return {
            "status": "Success",
            "joint_names": list(PANDA_JOINT_NAMES),
            "position": [self.q.tolist(), self.q.tolist()],
        }

    def control(self, verb, payload):
        assert verb == "execute"
        for a in payload["actions"]:
            assert a["kind"] == "joint_abs"
            self.executed_actions.append(a)
            self.q = np.array(a["values"][:7], dtype=np.float64)
            self.t += float(a["duration_s"])
        return self.motion_state()


def test_lossless_text_and_header():
    cfg = VistaConfig()
    assert cfg.compact_trigger_messages == 0, "v2 default must disable routine text compaction"
    hw_state = {
        "hardware": {
            "step": 12,
            "sim_time_s": 14.5,
            "ee_pos": [0.1, -0.2, 1.0],
            "finger_mid_position": [0.1, -0.2, 0.94],
            "finger_gap_m": 0.031,
            "finger_applied_effort_n": [-24.5, -23.8],
            "near_joint_limits": [{"joint": "panda_joint7", "val_rad": 2.84, "limit_rad": 2.897, "side": "upper", "margin_deg": 3.3}],
            "active_tracks": [{"track_id": "t0", "xyz": [0.1, 0.0, 0.88], "vel": [0.0, 0.1, 0.0], "speed_mps": 0.1, "occluded": False, "n_inliers": 2, "jump_warning": True}],
            "motion_actions_total": 5,
        },
        "working_md": "Stage 1 active",
    }
    cap = VistaVisualHarnessCapability(config=cfg, state_provider=lambda: hw_state, max_turns=180)
    msgs = [ModelRequest(parts=[UserPromptPart("init boilerplate")])]
    fake_png = BinaryContent(data=b"\x89PNG" + b"0" * 500, media_type="image/png")
    for i in range(50):
        msgs.append(ModelResponse(parts=[TextPart(f"cell {i}")]))
        msgs.append(ModelRequest(parts=[ToolReturnPart(tool_name="py", content=[f"out {i}", fake_png], tool_call_id=f"c{i}")]))
        out, st = cap.transform_messages(msgs)
        assert st["compacted_msgs"] == 0, f"unexpected text compaction at turn {i}: {st}"
        assert len(out) == len(msgs), "text turns must never be deleted by default"
        assert st["active_images"] <= cfg.keep_recent_image_turns + cfg.image_prune_batch
        if i >= cfg.keep_recent_image_turns:
            assert st["active_images"] >= cfg.keep_recent_image_turns, (
                f"BLINDING BUG at turn {i}: active_images={st['active_images']} < {cfg.keep_recent_image_turns}"
            )
        # Simulate pydantic-ai persisting pruned messages across turns!
        msgs = out
    tail_txt = out[-1].parts[-1].content
    assert "finger_mid=[" in tail_txt
    assert "effort=[-24.5,-23.8]N" in tail_txt
    assert "near_joint_limits: panda_joint7" in tail_txt
    assert "[JUMP_WARN]" in tail_txt
    assert "text_lossless=True" in tail_txt
    print("[PASS] test_lossless_text_and_header")


def test_tool_schemas():
    obj = object.__new__(VistaSingleArmPrimitives)
    decls = {d.name: list((d.input_schema.get("properties") or {}).keys()) for d in iter_tools(obj)}
    for k in ("mode", "dry_run", "allow_yaw_flip", "step_m", "follow", "offset"):
        assert k in decls["move_pose"], f"missing {k} in move_pose: {decls['move_pose']}"
    assert "move_joints" in decls and "q_path" in decls["move_joints"]
    assert "rotate_about_point" in decls and "pivot_xyz" in decls["rotate_about_point"]
    print("[PASS] test_tool_schemas:", {k: decls[k] for k in ("move_pose", "move_joints", "rotate_about_point")})


def test_whitebox_motion_modes_and_deadlock_escape():
    q0 = np.array([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741])
    p0, R0, q_wxyz0, _ = fk_panda_hand(q0, DEFAULT_WORLD_TO_BASE)

    # 1) Start-in-collision diagnosis + ik_direct escape!
    env1 = _MockEnv(q0, start_in_collision=True)
    prim1 = VistaSingleArmPrimitives(env1, lambda: None)
    tgt = (p0 + np.array([0.08, -0.05, -0.10])).tolist()
    res_fail = prim1.move_pose(tgt, target_quaternion=q_wxyz0.tolist(), mode="curobo")
    assert not res_fail.data["success"]
    assert res_fail.data["plan_failure_kind"] == "start_in_collision", res_fail.data
    assert "ik_direct" in res_fail.data["hint"]

    # Dry run ik_direct must execute 0 actions
    res_dry = prim1.move_pose(tgt, target_quaternion=q_wxyz0.tolist(), mode="ik_direct", dry_run=True)
    assert res_dry.data["feasible"] and len(env1.executed_actions) == 0

    # Real ik_direct executes smooth joint_abs and reaches target within <1mm!
    res_ik = prim1.move_pose(tgt, target_quaternion=q_wxyz0.tolist(), mode="ik_direct")
    assert res_ik.data["success"] and res_ik.data["pos_err_m"] < 0.002, res_ik.data
    assert len(env1.executed_actions) >= 5

    # 2) allow_yaw_flip auto-recovers end collision!
    env2 = _MockEnv(q0, start_in_collision=False, flip_only=True)
    prim2 = VistaSingleArmPrimitives(env2, lambda: None)
    res_flip = prim2.move_pose(tgt, target_quaternion=q_wxyz0.tolist(), mode="curobo", allow_yaw_flip=True)
    assert res_flip.data["success"] and res_flip.data["used_yaw_candidate"] == "flip_180", res_flip.data

    # 3) move_joints & rotate_about_point
    env3 = _MockEnv(q0)
    prim3 = VistaSingleArmPrimitives(env3, lambda: None)
    q_target = (q0 + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2])).tolist()
    res_mj = prim3.move_joints(q_target, gripper=-1.0)
    assert res_mj.data["success"] and np.allclose(env3.q, q_target, atol=1e-3)

    p_before, _, _, _ = fk_panda_hand(env3.q, DEFAULT_WORLD_TO_BASE)
    piv = (p_before + np.array([0.08, 0.0, 0.0])).tolist()
    r_before = float(np.linalg.norm(p_before - np.asarray(piv)))
    res_arc = prim3.rotate_about_point(piv, [0.0, 1.0, 0.0], 35.0, mode="ik_direct")
    p_after, _, _, _ = fk_panda_hand(env3.q, DEFAULT_WORLD_TO_BASE)
    r_after = float(np.linalg.norm(p_after - np.asarray(piv)))
    assert res_arc.data["success"] and abs(r_after - r_before) < 0.002, (r_before, r_after, res_arc.data)
    print(f"[PASS] test_whitebox_motion_modes_and_deadlock_escape (arc radius drift={abs(r_after-r_before)*1000:.3f}mm)")


def test_tracker_jump_warning_and_suites():
    prev = {"xyz": [0.0, 0.0, 0.85], "speed_mps": 0.02, "t_sim": 1.0, "ref_xyz": [0.0, 0.0, 0.85]}
    good = ZeroTaxTrackOn2Client._format_track("t0", {"pos": [0.0, 0.02, 0.85], "vel": [0.0, 0.02, 0.0], "n_inliers": 14, "t_sim": 1.5}, prev_st=prev)
    assert not good["jump_warning"] and good["ref_xyz"] == [0.0, 0.0, 0.85]
    bad = ZeroTaxTrackOn2Client._format_track("t0", {"pos": [0.0, 0.20, 0.85], "vel": [0.0, 0.25, 0.0], "n_inliers": 12, "t_sim": 1.5}, prev_st=prev)
    assert bad["jump_warning"] and bad["step_jump_m"] > 0.15

    assert len(rvb.SUITES["1g42"]) == 42 and len(set(rvb.SUITES["1g42"])) == 42
    assert len(rvb.SUITES["hard8"]) == 8 and set(rvb.SUITES["hard8"]).issubset(set(rvb.SUITES["1g42"]))
    print("[PASS] test_tracker_jump_warning_and_suites (42 unique 1G tasks verified)")



def test_v23_minimum_jerk_and_cartesian_settling():
    import numpy as np
    from vista_v1.panda_kinematics import generate_linear_joint_path, fk_panda_hand, DEFAULT_WORLD_TO_BASE
    q0 = np.array([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741])
    p0, R0, _, _ = fk_panda_hand(q0, DEFAULT_WORLD_TO_BASE)
    p1 = p0 + np.array([0.0, 0.0, -0.14])
    qs, pe, oe, ok = generate_linear_joint_path(q0, p1, R0, T_world_base=DEFAULT_WORLD_TO_BASE, step_m=0.015)
    ps = [p0] + [fk_panda_hand(q, DEFAULT_WORLD_TO_BASE)[0] for q in qs]
    steps_mm = [float(np.linalg.norm(ps[i] - ps[i - 1]) * 1000.0) for i in range(1, len(ps))]
    assert ok and pe < 0.001, f"IK failed: {pe}"
    assert steps_mm[0] < 2.0 and steps_mm[-1] < 2.0, f"Expected smooth start/end decel: {steps_mm[0]}, {steps_mm[-1]}"
    assert max(steps_mm) > 10.0, f"Expected smooth peak velocity: {max(steps_mm)}"
    print(f"[PASS] test_v23_minimum_jerk_and_cartesian_settling (n_wp={len(qs)}, start={steps_mm[0]:.2f}mm, peak={max(steps_mm):.2f}mm, end={steps_mm[-1]:.2f}mm)")


if __name__ == "__main__":
    test_lossless_text_and_header()
    test_tool_schemas()
    test_whitebox_motion_modes_and_deadlock_escape()
    test_tracker_jump_warning_and_suites()
    test_v23_minimum_jerk_and_cartesian_settling()
    print("ALL_VISTA_V2_UNIT_TESTS_PASSED")
