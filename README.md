# RUABench VISTA v1 (`ruabench_vista_v1`)

Clean, zero-overfitting Offline-first upgrade over official `RLinf/RUABench` (`PyRUA-Lean`), built strictly outside upstream `RUABench` and `RPent` (zero simulator modifications, zero upstream repo edits).

## Two General, Orthogonal Core Mechanisms

1. **VISTA-Style Visual Context Harness (`vista_v1/visual_harness.py` + `vista_v1/visual_tools.py`)**
   - Inspired by *VISTA: A Visual Harness for Reasoning in an Interactive World* (arXiv:2610.02200).
   - **Lossless Visual Archive + Sliding Active Image Window**: All RGB-D steps are preserved losslessly on disk; only the most recent `K` (default 3) image-bearing turns remain as raw PNGs in the active LLM context, replacing older PNGs with lossless archival pointers. Eliminates $O(N^2)$ token explosion (`130k+` avg ctx → `~25–35k` steady state).
   - **Model-Directed Visual Inspection (0 sim time)**: `robo.inspect(step, camera, crop, zoom, grid)` (with native-coordinate grid overlay) and `robo.compare(step_a, step_b, camera, crop)` (side-by-side visual diff + change statistics).
   - **Persistent `WORKING.md` + Immutable Hardware Ground-Truth Header + Clean Compaction**: Agent maintains task stages and hard invariants in `WORKING.md` via `robo.update_working(...)` / `robo.read_working()`, while the harness injects immutable sensor facts (`sim_time_s`, `ee_pos`, `finger_gap` + `EMPTY_GRIPPER_WARNING`, active tracks) at the prompt tail (KV-cache friendly).

2. **LIBERO-Dynamic Zero-Tax Track-On2 Closed-Loop Tracking (`vista_v1/tracker_client.py` + `vista_v1/toolkit_vista.py`)**
   - **Strict Zero Tax**: Unused by default; static `move_pose` / `move_delta` execute the exact official code path verbatim.
   - **Explicit On-Demand Binding**: `t = robo.track(step, camera, row, col, label=...)` → `robo.move_pose(..., follow=t, offset=..., lead_s='auto', max_sim_s=4.0)` + `robo.track_status(t)` + `robo.untrack(t)`.
   - **External GPU Service + Short Deterministic Timeout + 1st-Order Velocity Lead**: Talks over local HTTP to independent GPU 6 Track-On2 servers (`:8795–:8802`) + optional SAM3 (`:8790`) re-anchor; replans receding-horizon cuRobo segments every 4 control ticks (`0.20 s`) with `p(t) + v(t)*dt_lead + offset`, strict `max_sim_s` cap, and occlusion early-exit.
   - **Event-Driven `robo.wait_until(...)`**: Replaces blind fixed `wait(seconds)` with bounded condition polling (track arrival / distance / visual change).

## Ablation Flags
- `--disable-vista`: disable VISTA image pruning / WORKING.md header (pure official PyRUA-Lean baseline)
- `--disable-tracker`: disable Track-On2 tools (`track` / `follow`), testing pure VISTA Visual Harness alone
