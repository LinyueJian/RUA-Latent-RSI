"""Fast offline unit tests verifying VISTA v1 modules + live GPU 6 Track-On2 round-trip."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path("/data1/xinhai/projects/tianyi/ruabench_vista_v1")
RUABENCH_RPENT = Path("/data1/xinhai/projects/tianyi/RUABench/policy/agent/rpent")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUABENCH_RPENT))

from pydantic_ai import BinaryContent
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from vista_v1.config import VistaConfig
from vista_v1.tracker_client import ZeroTaxTrackOn2Client, back_project_world, ruabench_cam_to_trackon2
from vista_v1.visual_harness import VistaVisualHarnessCapability, _count_images_in_messages
from vista_v1.visual_tools import VistaVisualTools


def _dummy_png(w: int = 128, h: int = 96, color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def test_visual_harness_image_pruning_and_compaction():
    cfg = VistaConfig(keep_recent_image_turns=2, compact_trigger_messages=12, compact_keep_messages=6)
    state = {
        "hardware": {
            "step": 9,
            "sim_time_s": 34.5,
            "ee_pos": [0.42, -0.11, 0.95],
            "finger_gap_m": 0.0012,
            "gripper_empty_warning": True,
            "episode_active": True,
            "active_tracks": [{"track_id": "t0", "xyz": [0.5, 0.1, 0.85], "vel": [0.05, 0.0, 0.0], "speed_mps": 0.05, "occluded": False}],
        },
        "working_md": "- Stage 1: done\n- Invariant: never touch table",
    }
    cap = VistaVisualHarnessCapability(config=cfg, state_provider=lambda: state)

    png = _dummy_png()
    msgs = [ModelRequest(parts=[UserPromptPart("Task: move block safely.")])]
    for step in range(1, 9):
        msgs.append(ModelResponse(parts=[ToolCallPart(tool_name="python", args={"code": f"robo.observe() # {step}"}, tool_call_id=f"c{step}")]))
        msgs.append(
            ModelRequest(
                parts=[
                    ToolReturnPart(
                        tool_name="python",
                        tool_call_id=f"c{step}",
                        content=[
                            f'{{"step": {step}, "ok": true}}',
                            BinaryContent(data=png, media_type="image/png"),
                            BinaryContent(data=png, media_type="image/png"),
                        ],
                    )
                ]
            )
        )
    assert _count_images_in_messages(msgs) == 16
    out, stats = cap.transform_messages(msgs)
    # 1) Active image window keeps only last 2 turns -> 4 images!
    assert _count_images_in_messages(out) == 4, f"expected 4 images, got {_count_images_in_messages(out)}"
    # 2) Compaction preserved msg[0] (initial prompt) and clean ModelResponse boundary
    assert out[0] is msgs[0]
    assert isinstance(out[1], ModelResponse), f"expected ModelResponse after msg[0], got {type(out[1])}"
    # 3) Tail carries immutable hardware ground truth + EMPTY_GRIPPER_WARNING + WORKING.md
    tail_text = "\n".join(str(p.content) for p in out[-1].parts if isinstance(p, UserPromptPart))
    assert "EMPTY_GRIPPER_WARNING" in tail_text
    assert "Invariant: never touch table" in tail_text
    assert "t0(" in tail_text
    # 4) Original messages untouched (KV-cache safety!)
    assert _count_images_in_messages(msgs) == 16
    print("[PASS] test_visual_harness_image_pruning_and_compaction:", stats)


def test_visual_tools_inspect_compare_working():
    class _Rec:
        def __init__(self, idx, sim_t, png_b):
            self.step_idx = idx
            self.artifacts = {"main.png"}
            self.state = {"captured_sim_time_s": sim_t}
            self._png = png_b

    class _FakeState:
        def __init__(self):
            im0 = np.full((240, 320, 3), 50, dtype=np.uint8)
            im1 = im0.copy()
            im1[80:140, 120:200] = (230, 80, 40)
            b0, b1 = io.BytesIO(), io.BytesIO()
            Image.fromarray(im0).save(b0, format="PNG")
            Image.fromarray(im1).save(b1, format="PNG")
            self.recs = [_Rec(0, 0.0, b0.getvalue()), _Rec(1, 2.5, b1.getvalue())]

        def get(self, idx):
            return self.recs[idx]

        def load_bytes(self, name, step):
            return self.recs[step]._png

    with tempfile.TemporaryDirectory() as td:
        vt = VistaVisualTools(_FakeState(), Path(td) / "vista_v1")
        r_upd = vt.update_working("- Goal: test\n- Invariant: order A before B")
        assert r_upd.data["saved"] is True
        assert "order A before B" in vt.read_working().data["content"]

        r_ins = vt.inspect(step=1, camera="agentview", crop=[60, 100, 160, 220], zoom=2.0, grid=True)
        assert len(r_ins.images) == 1 and r_ins.data["crop_rc"] == [60, 100, 160, 220]

        r_cmp = vt.compare(step_a=0, step_b=1, camera="agentview")
        assert len(r_cmp.images) == 1
        assert r_cmp.data["diff_bbox_rc"] == [80, 120, 140, 200], f"bad bbox: {r_cmp.data}"
        assert r_cmp.data["sim_dt_s"] == 2.5
    print("[PASS] test_visual_tools_inspect_compare_working")


def test_opengl_to_opencv_roundtrip_and_live_trackon2():
    # Synthetic RUABench OpenGL camera looking down-forward at table
    H, W = 480, 640
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera at (1.0, 0.0, 1.5), identity OpenGL orientation (looking -Z) -> point at z_cam = 1.0 is world (1.0, 0.0, 0.5)
    cam_meta = {
        "height": H,
        "width": W,
        "intrinsic_matrix": K.tolist(),
        "pose": [1.0, 0.0, 1.5, 1.0, 0.0, 0.0, 0.0],
    }
    depth = np.full((H, W), 1.0, dtype=np.float32)
    # Place a small raised 3D object patch at center
    depth[220:260, 300:340] = 0.85
    rgb = np.full((H, W, 3), 100, dtype=np.uint8)
    rgb[220:260, 300:340] = (220, 40, 40)

    p_world = back_project_world(depth, cam_meta, 240, 320)
    assert np.allclose(p_world, [1.0, 0.0, 0.65], atol=1e-4), f"bad back_project: {p_world}"

    jpg, pw_fp16, K_256, T_cv = ruabench_cam_to_trackon2(rgb, depth, cam_meta)
    # Check exact round-trip projection in OpenCV Track-On2 convention!
    T_w2c = np.linalg.inv(T_cv.astype(np.float64))
    pc = T_w2c[:3, :3] @ p_world + T_w2c[:3, 3]
    uv = K_256 @ (pc / pc[2])
    assert abs(uv[0] - 128.0) < 0.6 and abs(uv[1] - 128.0) < 0.6, f"bad projection uv={uv}"
    # Check pw_fp16 at (128, 128) matches p_world
    assert np.linalg.norm(pw_fp16[128, 128].astype(np.float64) - p_world) < 0.01, f"pw mismatch: {pw_fp16[128,128]} vs {p_world}"

    # Live round-trip against GPU 6 Track-On2 server (:8795-:8802)!
    cfg = VistaConfig.from_env()
    client = ZeroTaxTrackOn2Client(cfg.tracker_urls, sam3_url=cfg.sam3_url)
    try:
        st0 = client.init_track(
            frames=[{"rgb": rgb, "depth": depth, "cam_meta": cam_meta, "t_sim": 0.0, "eef_pos": [0.5, 0.0, 1.0]}],
            ref_xyz=p_world,
            label="red block",
        )
        assert np.linalg.norm(np.array(st0["xyz"]) - p_world) < 0.03, f"init track xyz drift: {st0}"
        out1 = client.push_frame(rgb=rgb, depth=depth, cam_meta=cam_meta, t_sim=0.2, eef_pos=[0.5, 0.0, 1.0])
        assert st0["track_id"] in out1
        print("[PASS] test_opengl_to_opencv_roundtrip_and_live_trackon2:", out1[st0["track_id"]], "stats=", client.stats)
    finally:
        client.close()




def test_comoving_gripper_math():
    import tempfile
    from rpent.utils.logging import init_output_dir
    from rpent.dashboard.events import NullDashboardEventSink
    from vista_v1.toolkit_vista import SingleArmVistaPyRuaToolkit

    class _MockEnv:
        metadata = {
            "robot_id": "panda", "control_hz": 20.0, "gripper_max_width_m": 0.08,
            "mode": "offline", "primary_wrist_camera": "wrist",
            "robot_base_pose": {"position_m": [0, 0, 0], "orientation_wxyz": [1, 0, 0, 0]},
        }
        def __init__(self):
            self.planned_targets = []
            self.executed = []
            self.sim_t = 0.0
            self.eef = np.array([0.4, 0.0, 0.9], dtype=float)
            self.last_obs = self._mk_obs()
        def _mk_obs(self):
            return {
                "episode_id": "ep0", "frame_id": 0, "sim_time_s": self.sim_t, "captured_sim_time_s": self.sim_t,
                "instruction": "test",
                "status": {"active": True, "success": False, "valid": True, "outcome": "running"},
                "robot_state": {"hand_position": self.eef.tolist(), "hand_quaternion": [0, 1, 0, 0], "finger_gap": 0.035},
                "frames": {"external": np.zeros((64, 64, 3), dtype=np.uint8)},
                "depth_frames": {"external": np.ones((64, 64), dtype=np.float32)},
                "cameras": {"external": {"height": 64, "width": 64, "intrinsic_matrix": [[50,0,32],[0,50,32],[0,0,1]], "pose": [1,0,1.5,1,0,0,0], "frame_id": 0, "sim_time_s": self.sim_t, "depth_type": "distance_to_image_plane", "depth_units": "m", "pose_convention": "opengl", "pose_frame": "world"}},
            }
        def observe(self):
            self.last_obs = self._mk_obs()
            return self.last_obs
        def motion_state(self): return self.last_obs
        def _execution_result(self, fb=None): return fb or self.last_obs
        def plan_path(self, xyz, quat):
            self.planned_targets.append(xyz)
            return {"status": "Success", "joint_names": ["j0"], "position": [[0.0], [0.5], [1.0]]}
        def control(self, method, values):
            self.executed.append((method, values))
            self.sim_t += 0.05
            self.eef = self.eef + np.array([0.005, 0.0, 0.0])
            self.last_obs = self._mk_obs()
            return self.last_obs
        def close(self): return self.last_obs

    with tempfile.TemporaryDirectory() as td:
        init_output_dir(Path(td))
        env = _MockEnv()
        tk = SingleArmVistaPyRuaToolkit(
            vista_config=VistaConfig(), env=env,
            dashboard_events=NullDashboardEventSink(), memory=None, output_dir=Path(td),
        )
        tk.tracker.tracks["t0"] = {"track_id": "t0", "xyz": [0.4, 0.0, 0.85], "vel": [0.10, 0.0, 0.0], "speed_mps": 0.10, "occluded": False, "occluded_streak": 0, "n_inliers": 16}
        tk.tracker.push_frame = lambda **kw: {"t0": tk.tracker.tracks["t0"]}
        res = tk.primitives.set_gripper(gripper=1.0, steps=10, follow="t0")
        assert res.data["co_moved"] is True
        assert res.data["steps"] == 10
        assert res.data["gripper_empty_warning"] is False
        assert abs(env.planned_targets[0][0] - 0.45) < 1e-4, f"bad co-move target: {env.planned_targets[0]}"
        assert all("gripper_width_m" in a for _, v in env.executed for a in v["actions"])
        tk.close()
    print("[PASS] test_comoving_gripper_math")


if __name__ == "__main__":
    test_visual_harness_image_pruning_and_compaction()
    test_visual_tools_inspect_compare_working()
    test_opengl_to_opencv_roundtrip_and_live_trackon2()
    test_comoving_gripper_math()
    print("ALL_VISTA_UNIT_TESTS_PASSED")
