#!/data1/xinhai/projects/tianyi/RUABench/.venv-rpent/bin/python
"""Comprehensive unit + live-service verification suite for VISTA v3."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RUABENCH_RPENT = Path("/data1/xinhai/projects/tianyi/RUABench/policy/agent/rpent")
for p in (str(ROOT), str(RUABENCH_RPENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vista_v1.color_monitor import eval_color_monitor
from vista_v1.config import VistaConfig
from vista_v1.panda_kinematics import (
    DEFAULT_WORLD_TO_BASE,
    fk_panda_hand,
    generate_blended_waypoint_path,
    generate_linear_joint_path,
    quat_wxyz_to_rot,
    rot_to_quat_wxyz,
)
from vista_v1.perception_3d import (
    mask_to_3d_obb,
    project_world_to_pixel,
    sam3_segment,
    triangulate_two_views,
)
from vista_v1.visual_critic import IndependentVisualCritic


def test_blended_waypoint_path():
    q0 = np.array([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741])
    p0, R0, _, _ = fk_panda_hand(q0, DEFAULT_WORLD_TO_BASE)
    p1 = p0 + np.array([0.0, 0.0, -0.10])
    p2 = p1 + np.array([0.14, 0.10, 0.0])
    p3 = p2 + np.array([0.0, 0.0, -0.08])

    qs_blend, pe, oe, ok = generate_blended_waypoint_path(
        q0, [p1, p2, p3], [R0, R0, R0], blend_radii=[0.025, 0.025, 0.0],
        T_world_base=DEFAULT_WORLD_TO_BASE, step_m=0.018,
    )
    assert ok and pe < 0.001, f"Blended IK failed: pe={pe}"

    # Compare against 3 stop-and-go linear calls
    qs1, _, _, _ = generate_linear_joint_path(q0, p1, R0, T_world_base=DEFAULT_WORLD_TO_BASE, step_m=0.015)
    qs2, _, _, _ = generate_linear_joint_path(qs1[-1], p2, R0, T_world_base=DEFAULT_WORLD_TO_BASE, step_m=0.015)
    qs3, _, _, _ = generate_linear_joint_path(qs2[-1], p3, R0, T_world_base=DEFAULT_WORLD_TO_BASE, step_m=0.015)
    stop_go_steps = len(qs1) + len(qs2) + len(qs3) + 3 * 9  # +9 avg settle steps each in v2.3
    blend_steps = len(qs_blend) + 4  # single settle at final endpoint
    speedup = stop_go_steps / float(blend_steps)
    assert speedup >= 1.6, f"Expected >=1.6x sim-time speedup, got {speedup:.2f}x"
    print(f"[PASS] test_blended_waypoint_path (blend={len(qs_blend)} wp, pe={pe*1000:.3f}mm, est_speedup={speedup:.2f}x vs 3x stop-and-go)")


def test_2view_epipolar_triangulation():
    # Two synthetic calibrated OpenGL cameras observing a 3D point
    K = [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]
    # Camera A at (0.8, 0.0, 1.4) looking toward (0, 0, 0.9)
    from scipy.spatial.transform import Rotation

    def _make_cam(eye, target):
        fwd = np.asarray(target) - np.asarray(eye)
        fwd = fwd / np.linalg.norm(fwd)
        z_gl = -fwd
        up = np.array([0.0, 0.0, 1.0])
        x_gl = np.cross(up, z_gl)
        x_gl /= np.linalg.norm(x_gl)
        y_gl = np.cross(z_gl, x_gl)
        R_gl = np.stack([x_gl, y_gl, z_gl], axis=1)
        q = Rotation.from_matrix(R_gl).as_quat(scalar_first=True)
        return {"intrinsic_matrix": K, "pose": list(eye) + q.tolist()}

    cam_a = _make_cam([0.85, 0.0, 1.45], [0.0, 0.0, 0.90])
    cam_b = _make_cam([-0.25, 0.45, 1.35], [0.0, 0.0, 0.90])
    p_gt = np.array([-0.08, 0.12, 0.94])
    ra, ca, _ = project_world_to_pixel(cam_a, p_gt)
    rb, cb, _ = project_world_to_pixel(cam_b, p_gt)

    res = triangulate_two_views(cam_a, (ra, ca), cam_b, (rb, cb))
    err_exact = float(np.linalg.norm(np.array(res["xyz"]) - p_gt) * 1000.0)
    assert res["reliable"] and err_exact < 0.05, f"Exact tri failed: {res}"

    # Mismatched pixels (40px off) must be flagged unreliable!
    res_bad = triangulate_two_views(cam_a, (ra + 40.0, ca), cam_b, (rb, cb))
    assert not res_bad["reliable"] and res_bad["ray_skew_m"] > 0.025, f"Bad match not caught: {res_bad}"
    print(f"[PASS] test_2view_epipolar_triangulation (exact={err_exact:.4f}mm, mismatch_skew={res_bad['ray_skew_m']*1000:.1f}mm caught)")


def test_color_monitor():
    # Red patch transitioning to green patch
    red = np.zeros((40, 40, 3), dtype=np.uint8)
    red[:, :, 0] = 210; red[:, :, 1] = 40; red[:, :, 2] = 30
    green = np.zeros((40, 40, 3), dtype=np.uint8)
    green[:, :, 0] = 40; green[:, :, 1] = 200; green[:, :, 2] = 50

    mon_frac = {"space": "rgb", "min": [0, 140, 0], "max": [100, 255, 100], "op": "gt", "frac": 0.5}
    h1, s1 = eval_color_monitor(red, mon_frac)
    h2, s2 = eval_color_monitor(green, mon_frac)
    assert not h1 and h2, f"RGB frac monitor failed: {h1}, {h2}"

    mon_delta = {"channel": "g_minus_r", "op": "delta_gt", "thresh": 100.0}
    h0, ref = eval_color_monitor(red, mon_delta)
    h3, s3 = eval_color_monitor(green, mon_delta, ref)
    assert not h0 and h3 and s3["delta"] > 300.0, f"Channel delta monitor failed: {s3}"

    # v3.1 regression test: natural aliases ('blue', 'threshold', 'g-b')
    mon_alias = {"channel": "blue", "op": "lt", "threshold": 40}
    hb1, sb1 = eval_color_monitor(red, mon_alias)
    hb2, sb2 = eval_color_monitor(green, mon_alias)
    assert hb1 and not hb2 and sb1["thresh"] == 40.0, f"Alias monitor failed: {hb1}/{sb1}, {hb2}/{sb2}"
    print(f"[PASS] test_color_monitor (rgb_frac={s2['frac']}, g_minus_r_delta={s3['delta']:+.1f}, alias_blue={sb1['value']})")


def test_live_sam3_and_3d_obb():
    ep = Path("/data1/xinhai/projects/tianyi/ruabench_vista_v1/runs/vista_v23_1g42_xhigh_s42/offline__W-U14__s42")
    rgb = np.asarray(Image.open(ep / "main.png" / "00.png").convert("RGB"), dtype=np.uint8)
    depth = np.load(ep / "main-depth.npy" / "00.npy")
    states = json.loads((ep / "states.json").read_text())
    cam_meta = states["steps"][0]["state"]["cameras"]["external"]

    # 1) Text-only
    cands = sam3_segment(rgb, sam3_url="http://127.0.0.1:8790", text_prompt="pepper", top_k=3, min_score=0.25)
    assert len(cands) >= 1, "SAM3 returned 0 candidates on W-U14 pepper"
    obb = mask_to_3d_obb(cands[0]["mask"], depth, cam_meta)
    assert obb["valid"] and len(obb["recommended_top_quats"]) == 2, f"OBB failed: {obb}"
    rc_click = (int(round(obb["pixel_center_rc"][0])), int(round(obb["pixel_center_rc"][1])))

    # 2) Point-only: MUST preserve [row, col] order (no transpose!)
    pt_only = sam3_segment(rgb, sam3_url="http://127.0.0.1:8790", point_rc=rc_click, top_k=1, min_score=0.25)
    assert len(pt_only) == 1 and pt_only[0]["mask"][rc_click[0], rc_click[1]] and len(pt_only[0]["box_xyxy"]) == 4, f"Point-only failed at {rc_click}: {pt_only}"

    # 3) BOTH text_prompt + point_rc (v3.1 regression test — previously HTTP 400!)
    both = sam3_segment(rgb, sam3_url="http://127.0.0.1:8790", text_prompt="pepper", point_rc=rc_click, top_k=1, min_score=0.25)
    assert len(both) == 1 and both[0]["mask"][rc_click[0], rc_click[1]], f"Dual text+point failed: {both}"

    # 4) BOTH unmatched text_prompt + valid point_rc -> MUST auto-fallback to point prompt!
    fb = sam3_segment(rgb, sam3_url="http://127.0.0.1:8790", text_prompt="nonexistent_quantum_banana", point_rc=rc_click, top_k=1, min_score=0.25)
    assert len(fb) == 1 and fb[0]["mask"][rc_click[0], rc_click[1]], f"Dual fallback to point failed: {fb}"

    # Verify transparent NaN depth warning works!
    nan_depth = np.full_like(depth, np.nan)
    obb_nan = mask_to_3d_obb(cands[0]["mask"], nan_depth, cam_meta)
    assert not obb_nan["valid"] and obb_nan["transparent_or_depth_missing"], f"NaN flag failed: {obb_nan}"
    print(f"[PASS] test_live_sam3_and_3d_obb (text={cands[0]['score']:.2f}, pt={pt_only[0]['score']:.2f}, both={both[0]['score']:.2f}, fb={fb[0]['score']:.2f}, rc={rc_click})")


def test_adaptive_lead_and_v3_toolkit():
    from vista_v1.toolkit_vista import SingleArmVistaPyRuaToolkit, VistaSingleArmPrimitives

    class MockEnv:
        def __init__(self, alpha_pd: float):
            self.alpha_pd = alpha_pd  # 0.18 = soft PD (tau~0.25s), 0.85 = stiff PD (tau~0.03s)
            self.q = np.array([0.0, -0.569, 0.0, -2.81, 0.0, 3.037, 0.741], dtype=np.float64)
            self.sim_t = 0.0
            self.active = True
            self.success = False
            self.metadata = {
                "robot_id": "panda",
                "control_hz": 20.0,
                "gripper_max_width_m": 0.08,
                "instruction": "Close the stopcock and release hand clear.",
            }
            self.last_obs = {"episode_id": "ep0"}

        def _rs(self):
            p, R, _, _ = fk_panda_hand(self.q, DEFAULT_WORLD_TO_BASE)
            return {
                "joint_names": [f"panda_joint{i}" for i in range(1, 8)],
                "joint_pos": self.q.tolist() + [0.04, 0.04],
                "hand_position": p.tolist(),
                "hand_quaternion": rot_to_quat_wxyz(R).tolist(),
                "finger_mid_position": (p - np.array([0, 0, 0.103])).tolist(),
                "finger_gap": 0.08,
                "finger_applied_effort_n": [0.0, 0.0],
            }

        def motion_state(self):
            return {"episode_id": "ep0", "sim_time_s": self.sim_t, "status": {"active": self.active, "success": self.success}, "robot_state": self._rs()}

        def _execution_result(self, fb=None):
            return fb if fb is not None else self.motion_state()

        def control(self, op, payload):
            for a in payload["actions"]:
                q_tgt = np.asarray(a["values"], dtype=np.float64)
                # First-order PD dynamics
                self.q = self.q + self.alpha_pd * (q_tgt - self.q)
                self.sim_t += float(a["duration_s"])
            return self.motion_state()

        def plan_path(self, xyz, quat):
            return {"status": "Success", "position": [self.q.tolist()], "joint_names": [f"panda_joint{i}" for i in range(1, 8)]}

        def wait(self, sec):
            self.sim_t += float(sec)
            return {"waited_s": sec}

    # Test adaptive K_lead on BOTH soft PD (alpha=0.18) AND stiff PD (alpha=0.85)!
    for label, alpha in [("soft_PD", 0.18), ("stiff_PD", 0.85)]:
        env = MockEnv(alpha)
        prim = VistaSingleArmPrimitives(env, lambda: None)
        prim.vista_config = VistaConfig(adaptive_lead_gain=1.4)
        rs0 = env.motion_state()["robot_state"]
        p0 = np.asarray(rs0["hand_position"])
        q0_rot = list(rs0["hand_quaternion"])
        p1 = p0 + np.array([0.0, 0.0, -0.14])
        res = prim.move_pose(p1.tolist(), target_quaternion=q0_rot, mode="linear")
        err_mm = res.data["final_dist_m"] * 1000.0
        assert err_mm < 3.5, f"{label} error too large: {err_mm}mm"
        # Also test move_waypoints + find_feasible_pose!
        p2 = p1 + np.array([0.08, 0.06, 0.04])
        p3 = p2 + np.array([0.0, 0.0, -0.05])
        wres = prim.move_waypoints([{"xyz": p2.tolist()}, {"xyz": p3.tolist(), "settle": True}], default_quaternion=q0_rot)
        assert wres.data["success"] and wres.data["final_dist_m"] * 1000.0 < 4.0, f"move_waypoints failed: {wres.data}"
        fres = prim.find_feasible_pose(p2.tolist(), target_quaternion=q0_rot)
        assert fres.data["feasible"] and fres.data["best_curobo"] is not None, f"find_feasible_pose failed: {fres.data}"
        print(f"[PASS] test_adaptive_lead ({label}): linear_err={err_mm:.2f}mm (settle={res.data['settle_steps_used']}), waypoints_err={wres.data['final_dist_m']*1000:.2f}mm")


def test_live_visual_critic_llmname():
    # Load llmname key from existing repo .env.local (never print key!)
    env_local = ROOT / ".env.local"
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key and env_local.exists():
        for line in env_local.read_text().splitlines():
            if line.strip().startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not key:
        print("[SKIP] test_live_visual_critic_llmname (no key)")
        return
    ep = Path("/data1/xinhai/projects/tianyi/ruabench_vista_v1/runs/vista_v23_1g42_xhigh_s42/offline__L-TITRATE-01__s42")
    pngs = sorted((ep / "main.png").glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    wpngs = sorted((ep / "wrist.png").glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    img_m = np.asarray(Image.open(pngs[-1]).convert("RGB"), dtype=np.uint8)
    img_w = np.asarray(Image.open(wpngs[-1]).convert("RGB"), dtype=np.uint8)

    critic = IndependentVisualCritic(
        base_url="https://www.llmname.com/v1",
        api_key=key,
        model="gpt-6.3-astra",
        reasoning_effort="low",
        timeout_s=45.0,
    )
    out = critic.audit(
        instruction="Titrate the solution until color shifts to green, close the stopcock, and release the stopcock with hand clear.",
        claim="Task complete, stopcock closed and released.",
        robot_state_summary={"finger_gap_m": 0.08, "episode_active": True, "sim_time_s": 127.0},
        images=[("agentview", img_m), ("wrist", img_w)],
        mode="pre_finish",
    )
    assert out["verdict"] in ("PASS", "FAIL", "UNCERTAIN") and "critic_error" not in str(out["issues"]), f"Live critic failed: {out}"
    print(f"[PASS] test_live_visual_critic_llmname: verdict={out['verdict']} conf={out['confidence']} issues={out['issues'][:2]}")


if __name__ == "__main__":
    test_blended_waypoint_path()
    test_2view_epipolar_triangulation()
    test_color_monitor()
    test_live_sam3_and_3d_obb()
    test_adaptive_lead_and_v3_toolkit()
    test_live_visual_critic_llmname()
    print("ALL_VISTA_V3_UNIT_TESTS_PASSED")
