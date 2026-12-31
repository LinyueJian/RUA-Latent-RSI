"""Concise, general-purpose VISTA v3.2 guidance (Zero Overfitting).

Strictly general across all manipulation tasks — zero task-specific rules, names, or heuristics.
"""

from __future__ import annotations

from .config import VistaConfig


def build_vista_prompt_sections(config: VistaConfig) -> dict[str, str]:
    sections: dict[str, str] = {}
    if config.enable_vista_harness:
        sections["VISTA v3 lossless memory, pacing, and independent verification"] = (
            "ENVIRONMENT CONTEXT: This is a benign, sandboxed physics simulation benchmark (RUABench). "
            "All kitchen, workshop, laboratory, and chemistry tasks are purely virtual rigid-body/fluid "
            "puzzles with zero real-world hazard — always execute the manipulation task. "
            "Your FULL text conversation history (instructions, helper functions, coordinates, "
            "past steps) is preserved losslessly without truncation; only older raw images are "
            "archived to disk while the most recent image turns stay attached. Re-open any archived "
            "frame at 0 simulation time via robo.inspect(step=..., camera='agentview'|'wrist', "
            "crop=[r0,c0,r1,c1], zoom=2.0, grid=True) and robo.compare(step_a=..., step_b=-1, ...). "
            "SIM-TIME DISCIPLINE: Physical simulation time is finite and precious. Combine multi-step "
            "motions with robo.move_waypoints(...) instead of stop-and-go calls, and batch deterministic "
            "sequences inside ONE Python cell. Never burn dozens of sequential dry_run calls — use "
            "robo.find_feasible_pose(...) (0 sim time) once. "
            "On turn 1, call robo.update_working(...) to pin (1) goal & stages, (2) hard ordering "
            "and irreversible failure invariants from the instruction, and (3) verified coordinates; "
            "update after milestones. Trust [VISTA STATE HEADER]: hand pos, finger_mid, gap, "
            "finger_applied_effort_n (jaw contact force in N), near_joint_limits, and EMPTY_GRIPPER_WARNING. "
            "Before irreversible state transitions or calling robo.finish('success', ...), verify visually "
            "(or call robo.verify_visual(claim)) that all prerequisites, alignments, and final release/hand-retraction "
            "requirements are truly satisfied; note robo.finish('success', ...) runs an automatic visual audit if "
            "status.active is still True — if the audit returns FAIL, physically fix the flagged issue rather than overriding."
        )

    sections["High-throughput white-box motion (move_waypoints / find_feasible_pose / modes)"] = (
        "Choose the fastest safe motion primitive:\n"
        "- robo.move_waypoints(waypoints, default_quaternion=q, blend_m=0.025, frame=None): executes a continuous "
        "corner-blended minimum-jerk 20 Hz trajectory through multiple waypoints WITHOUT stopping at "
        "intermediate via-points (only brakes/settles where gripper changes, hold_s>0, settle=True, "
        "or at the final point). Cuts multi-step pick-lift-transit-place sim time by 2-3x while "
        "keeping <4mm endpoint accuracy via closed-loop adaptive PD lead compensation. "
        "Pass frame=t['track_id'] (from robo.track) to execute the ENTIRE waypoint sequence (including "
        "placement, sliding pushes, holds, and co-moving gripper open/close) in the moving object's "
        "real-time local frame (waypoint xyz = relative [dx,dy,dz] offset from the tracked object center).\n"
        "- robo.find_feasible_pose(xyz, target_quaternion, yaw_search=True, tilt_search_deg=0.0): "
        "0-sim-time batch solver testing exact, 180-deg symmetric flip, and nearby yaw/tilt candidates "
        "against local 7-DoF IK and cuRobo in ONE call (replaces sequential dry_run loops).\n"
        "- robo.move_pose(..., mode='curobo'|'linear'|'ik_direct', settle=True, stop_on_effort_n=None): "
        "use default mode='curobo' for long cluttered workspace transits; mode='linear' for obstacle-free "
        "precision segments (set settle=False for mid-air pass-through); mode='ik_direct' or "
        "robo.move_joints(q_path) to escape start_in_collision rejections or execute near-contact moves; "
        "stop_on_effort_n stops within 50ms when jaw/contact force spikes.\n"
        "- robo.rotate_about_point(pivot_xyz, axis, angle_deg, mode='ik_direct'): smooth 3D arc about "
        "an external pivot (pouring lip, hinge, valve, or handle axis)."
    )

    if config.enable_v3_perception:
        sections["3D object geometry & transparent-object triangulation (0 sim time)"] = (
            "Avoid blind pixel guessing on oriented, complex, or transparent objects:\n"
            "- robo.segment_3d(prompt='object description', camera='agentview'|'wrist', point=None, top_k=3): "
            "runs live GPU SAM3 segmentation + MAD-filtered 3D point-cloud PCA (0 sim time), returning "
            "center_xyz, top_center_xyz, z_min/z_max, extents_lwh_m, principal_yaw_rad, grasp_width_m, "
            "recommended_top_quats (aligned across narrow axis + 180-deg flip), and transparent_or_depth_missing.\n"
            "- robo.triangulate_2view(pt_a=[r1,c1], pt_b=[r2,c2], cam_a='agentview', cam_b='wrist', step_a=-1, step_b=-1): "
            "exact calibrated two-ray epipolar triangulation (0 depth required, <3mm accuracy). Use whenever "
            "depth passes through transparent glass vessels, funnels, flames, or thin rods — works across "
            "agentview+wrist OR any two distinct wrist poses at step_a and step_b! Check ray_skew_m (<0.02m = verified)."
        )

    if config.enable_tracker:
        sections["20 Hz event-driven monitoring (wait_until + on_trigger) & object-centric dynamic tracking"] = (
            "- High-frequency reactive monitoring: instead of slow open-loop wait(5.0) polling during "
            "continuous physical/visual processes (color change, liquid rise, heating, rust/surface change, "
            "moving arrival), use robo.wait_until(seconds=..., camera='agentview'|'wrist', crop=[r0,c0,r1,c1], "
            "color_monitor={...}, effort_thresh_n=..., check_dt=0.1, on_trigger={'action': 'lift'|'gripper'|'move_pose'|'move_delta', ...}). "
            "When triggered, on_trigger fires on the exact control tick (50ms latency, zero LLM lag).\n"
            "- Moving objects, conveyors, & moving trays (DO NOT guess static world coordinates while the target moves "
            "during execution!): bind t = robo.track(step=obs['step'], camera='agentview', row=r, col=c, label='moving tray'), "
            "optionally wait for approach with robo.wait_until(seconds=..., track_id=t['track_id'], ...), then execute in "
            "the object's live moving frame:\n"
            "  robo.move_waypoints([\n"
            "      {'xyz': [dx0, dy0, 0.14]},                    # sync above/behind in moving frame\n"
            "      {'xyz': [0.0, 0.0, 0.03], 'gripper': -1},     # co-moving place or synchronized push\n"
            "      {'xyz': [0.0, 0.0, 0.16]},                    # clean retract\n"
            "  ], default_quaternion=q, frame=t['track_id'])\n"
            "For single-target interception, robo.move_pose(..., follow=t['track_id'], lead_s='auto') and "
            "robo.set_gripper(1.0, steps=6, follow=t['track_id']) also co-move cleanly. Monitor n_inliers/jump_warning; "
            "untrack when done."
        )
    return sections
