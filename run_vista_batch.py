#!/usr/bin/env python3
"""Parallel Offline/Online A/B benchmark runner for RUABench VISTA v1 on pro6000-80."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

ROOT = Path("/data1/xinhai/projects/tianyi/ruabench_vista_v1")
RUABENCH_ROOT = Path("/data1/xinhai/projects/tianyi/RUABench")
ISAAC_PY = RUABENCH_ROOT / ".venv-isaac/bin/python"
PLANNER_PY = RUABENCH_ROOT / ".venv-planner/bin/python"
RPENT_PY = RUABENCH_ROOT / ".venv-rpent/bin/python"
EPISODE_LAUNCHER = ROOT / "run_vista_episode.py"
LLMNAME_ENV_FILE = Path("/data1/xinhai/projects/tianyi/libero_pro1_swap/.env.local")
TOTOKENS_ENV_FILE = ROOT / ".env.totokens"
DEFAULT_WARM_KIT_CACHE = Path("/data1/xinhai/projects/tianyi/.cache/ruabench-kit-w0")

SUITES: dict[str, list[str]] = {
    "smoke1": ["C-TR-01"],
    "smoke2": ["C-TR-01", "BASKET-RECOVER-01"],
    "vista_diag6": [
        "C-TR-01",
        "BASKET-RECOVER-01",
        "C-STEAK-SERVICE",
        "C-PROP-TOOL-SORT-01",
        "TRACK-PACK-01",
        "CARTON-SHIP-01",
    ],
    "dev6": [
        "BASKET-RECOVER-01",
        "C-STEAK-SERVICE",
        "C-TR-01",
        "F-DEV-01",
        "W-U14",
        "W-U17",
    ],
    "long_horizon7": [
        "C-EXTRACT-TITRATE",
        "C-PICKLE-IRON-OXYGEN",
        "C-PROP-TOOL-SORT-01",
        "C-STEAK-SERVICE",
        "CARTON-SHIP-01",
        "R-IRON-OXYGEN-01",
        "TRACK-PACK-01",
    ],
    "motion4": [
        "BALL-REFLECT-01",
        "BASKET-RECOVER-01",
        "CUP-BOUNCE-01",
        "TRACK-CLEAR-01",
    ],
    "1g16": [
        "BASKET-RECOVER-01",
        "BOOK-EXTRACT-01",
        "C-EXTRACT-TITRATE",
        "C-ORDER-CARTON-LAPTOP",
        "C-STEAK-SERVICE",
        "C-TR-01",
        "CUP-SEARCH-01",
        "D-LEAK-02",
        "F-DEV-01",
        "L-TITRATE-01",
        "R-FOAM-01",
        "TRACK-PACK-01",
        "W-U02",
        "W-U07",
        "W-U14",
        "W-U17",
    ],
    "hard8": [
        "C-PICKLE-IRON-OXYGEN",
        "C-PROP-TOOL-SORT-01",
        "TRACK-PACK-01",
        "C-STEAK-SERVICE",
        "C-EXTRACT-TITRATE",
        "R-IRON-OXYGEN-01",
        "CARTON-SHIP-01",
        "BALL-REFLECT-01",
    ],
    "1g42": [
        # Long-Horizon Planning (7)
        "C-PICKLE-IRON-OXYGEN",
        "C-PROP-TOOL-SORT-01",
        "TRACK-PACK-01",
        "C-STEAK-SERVICE",
        "C-EXTRACT-TITRATE",
        "R-IRON-OXYGEN-01",
        "CARTON-SHIP-01",
        # Motion Prediction (6)
        "BALL-REFLECT-01",
        "CUP-BOUNCE-01",
        "BASKET-RECOVER-01",
        "TRACK-CLEAR-01",
        "W-U07",
        "W-U08",
        # Precise Execution (9)
        "WIND-SHIELD-01",
        "LID-PROP-01",
        "W-U17",
        "C-BOWL-SETS",
        "BOOK-EXTRACT-01",
        "W-CUP-RESCUE-01",
        "W-U01",
        "W-U03",
        "W-U02",
        # Reactive Control (11)
        "L-CARBONATE-01",
        "L-DISTILL-01",
        "R-PICKLE-01",
        "R-FOAM-01",
        "COLD-RETRIEVE-01",
        "F-DEV-01",
        "R-ELECTRORECOVERY-01",
        "PANCAKE-FLIP-01",
        "L-EXTRACT-01",
        "D-LEAK-02",
        "L-TITRATE-01",
        # Target Selection (9)
        "W-U15",
        "DRAWER-DISPATCH-01",
        "CUP-SEARCH-01",
        "C-ORDER-CARTON-LAPTOP",
        "C-TR-01",
        "W-U12",
        "W-U14",
        "C-TR-02",
        "WORD-ASSEMBLY-01",
    ],
}


def load_env_secrets(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.is_file():
        return vals
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip("'").strip('"')
    return vals


def build_api_pool(pool_name: str) -> list[tuple[str, str, str]]:
    """Return list of (label, base_url, api_key) endpoints without ever exposing secrets."""
    endpoints: list[tuple[str, str, str]] = []
    if pool_name in ("all", "llmname"):
        sec = load_env_secrets(LLMNAME_ENV_FILE)
        base = sec.get("LLMNAME_BASE_URL", "").rstrip("/")
        if base:
            for idx in (1, 2):
                k = sec.get(f"LLMNAME_KEY_{idx}", "")
                if k:
                    endpoints.append((f"llmname-{idx}", base, k))
    if pool_name in ("all", "totokens"):
        sec = load_env_secrets(TOTOKENS_ENV_FILE)
        base = sec.get("TOTOKENS_BASE_URL", "https://drc.totokens.cc/v1").rstrip("/")
        if base and not base.endswith("/v1"):
            base = base + "/v1"
        k = sec.get("TOTOKENS_API_KEY", "")
        if base and k:
            endpoints.append(("totokens", base, k))
    if not endpoints:
        raise RuntimeError(f"No valid API endpoints found for --api-pool={pool_name}")
    return endpoints


def dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total / (1024.0 * 1024.0)


def ensure_warm_kit_cache(target_dir: Path, seed_dir: Path | None) -> None:
    """Seed an empty/incomplete Kit shader cache from a known warm cache to avoid 300s cold compiles."""
    if seed_dir is None or not seed_dir.is_dir():
        target_dir.mkdir(parents=True, exist_ok=True)
        return
    if target_dir.resolve() == seed_dir.resolve():
        return
    if target_dir.is_dir() and dir_size_mb(target_dir) >= 150.0:
        return
    tmp_dir = target_dir.with_name(target_dir.name + f".seeding-{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    t0 = time.time()
    shutil.copytree(seed_dir, tmp_dir, dirs_exist_ok=True)
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
    tmp_dir.rename(target_dir)
    print(f"[CACHE] Seeded {target_dir.name} from {seed_dir.name} in {time.time() - t0:.1f}s", flush=True)


def reap_by_output_dir(ep_dir: Path) -> None:
    needle = str(ep_dir.resolve())
    my_pid = os.getpid()
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,pgid,args"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return
    victims = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_i, pgid_i, cmdline = int(parts[0]), int(parts[1]), parts[2]
        if pid_i != my_pid and needle in cmdline:
            victims.append((pid_i, pgid_i))
    for pid_i, pgid_i in victims:
        try:
            os.killpg(pgid_i, signal.SIGTERM)
        except OSError:
            pass
    if victims:
        time.sleep(2.0)
        for pid_i, pgid_i in victims:
            try:
                os.killpg(pgid_i, signal.SIGKILL)
            except OSError:
                pass


def parse_episode_result(ep_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"success": False, "score": None, "status": "missing", "valid": False}
    cand = [ep_dir / "ruabench-result.json"] + sorted(ep_dir.glob("**/ruabench-result.json"))
    for p in cand:
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "environment_metrics" in d:
            em = d["environment_metrics"] or {}
            st = em.get("environment_status") or {}
            ne = em.get("native_evaluation") or {}
            ts_d = ne.get("task_score") if isinstance(ne, dict) else {}
            ap_d = ne.get("anytime_progress") if isinstance(ne, dict) else {}
            out["success"] = bool(d.get("environment_success") or st.get("success"))
            out["valid"] = bool(st.get("valid", True))
            ne_st = ne.get("status") if isinstance(ne, dict) else None
            out["status"] = ne_st if ne_st in ("unresolved", "client_aborted") else (st.get("outcome") or ("success" if out["success"] else "failure"))
            out["sim_time_s"] = em.get("sim_time_s")
            out["score"] = st.get("score") if st.get("score") is not None else (ts_d.get("total") if isinstance(ts_d, dict) else None)
            out["at_score"] = ap_d.get("at_score") if isinstance(ap_d, dict) else None
            out["native_task_reason"] = ne.get("native_task_reason") if isinstance(ne, dict) else None
            ps = d.get("stats") or d.get("planner_stats") or {}
            out["total_input_tokens"] = ps.get("total_input_tokens")
            out["total_cached_input_tokens"] = ps.get("total_cached_input_tokens")
            out["total_output_tokens"] = ps.get("total_output_tokens")
            out["turns_used"] = ps.get("turns_used") or ps.get("tool_calls")
            break
    # Attach VISTA harness & tracker stats if present
    hs = ep_dir / "vista_v1" / "harness_stats.jsonl"
    if hs.is_file():
        rows = [json.loads(l) for l in hs.read_text(encoding="utf-8").splitlines() if l.strip()]
        if rows:
            out["vista_turns"] = len(rows)
            out["vista_max_active_images"] = max(r.get("active_images", 0) for r in rows)
            out["vista_total_archived_images"] = sum(r.get("archived_images", 0) for r in rows)
            out["vista_compactions"] = sum(1 for r in rows if r.get("compacted_msgs", 0) > 0)
    ts = ep_dir / "vista_v1" / "tracker_stats.json"
    if ts.is_file():
        out["tracker_stats"] = json.loads(ts.read_text(encoding="utf-8"))
    return out


def run_one(
    task_id: str,
    worker_id: int,
    args: argparse.Namespace,
    endpoints: list[tuple[str, str, str]],
    out_root: Path,
    warmed_workers: set[int],
    cache_lock: threading.Lock,
) -> dict[str, Any]:
    case_id = f"{args.difficulty}__{task_id}__s{args.seed}"
    ep_dir = out_root / case_id
    ep_dir.mkdir(parents=True, exist_ok=True)
    log_path = ep_dir / "run.log"

    ep_label, base_url, api_key = endpoints[worker_id % len(endpoints)]
    kit_cache_dir = Path(f"/data1/xinhai/projects/tianyi/.cache/ruabench-kit-{args.cache_tag}-w{worker_id}")
    seed_dir = Path(args.seed_kit_cache) if args.seed_kit_cache else None

    first_for_worker = False
    with cache_lock:
        if worker_id not in warmed_workers:
            warmed_workers.add(worker_id)
            first_for_worker = True
            ensure_warm_kit_cache(kit_cache_dir, seed_dir)

    if first_for_worker and args.stagger_s > 0 and worker_id > 0:
        time.sleep(worker_id * args.stagger_s)

    print(f"[START] w{worker_id} {task_id:22s} | api={ep_label} ({base_url}) | cache={kit_cache_dir.name}", flush=True)

    env = os.environ.copy()
    env["OPENAI_API_KEY"] = api_key
    env["OPENAI_BASE_URL"] = base_url
    env["PATH"] = "/data1/xinhai/projects/tianyi/bin:" + env.get("PATH", "")
    env["RUABENCH_ROOT"] = str(RUABENCH_ROOT)
    env["RUABENCH_USD_ASSETS"] = str(RUABENCH_ROOT / "assets")
    env["XDG_CACHE_HOME"] = "/data1/xinhai/projects/tianyi/.cache"
    env["XDG_DATA_HOME"] = "/data1/xinhai/projects/tianyi/.cache/xdg-data"
    env["RUABENCH_KIT_CACHE"] = str(kit_cache_dir)
    env["TMPDIR"] = "/data1/xinhai/projects/tianyi/.tmp"
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    env["ACCEPT_EULA"] = "Y"
    env["PRIVACY_CONSENT"] = "Y"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env.pop("CUDA_VISIBLE_DEVICES", None)
    extra_ld = [
        "/data1/xinhai/projects/paper-repro-20261215/priora/os/usr/lib/x86_64-linux-gnu",
        "/data/xinhai/projects/DepthRSI/setup/official/os-libs/usr/lib/x86_64-linux-gnu",
        "/data/xinhai/projects/DepthRSI/setup/runtime/usr/lib/x86_64-linux-gnu",
    ]
    cur_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(extra_ld + ([cur_ld] if cur_ld else []))

    dev_yaml = ROOT / f"devices_gpu{args.gpu}.yaml"
    if not dev_yaml.is_file():
        dev_yaml = Path(f"/data1/xinhai/projects/tianyi/ruabench_eval/devices_gpu{args.gpu}.yaml")

    vista_flags: list[str] = []
    if args.disable_vista:
        vista_flags.append("--disable-vista")
    if args.disable_tracker:
        vista_flags.append("--disable-tracker")
    if args.disable_visual_tools:
        vista_flags.append("--disable-visual-tools")

    cmd = [
        str(RPENT_PY),
        str(EPISODE_LAUNCHER),
        *vista_flags,
        "--keep-image-turns", str(args.keep_image_turns),
        "--robot", "ruabench_panda_gripper",
        "--task", task_id,
        "--seed", str(args.seed),
        "--difficulty", args.difficulty,
        "--env-python", str(ISAAC_PY),
        "--env-args", f"--depth --planner-python {PLANNER_PY} --device-config {dev_yaml} --gpu-id {args.gpu}",
        "--planner", "api",
        "--policy-mode", "code",
        "--no-am",
        "--model", f"openai-chat:{args.model}",
        "--base-url", base_url,
        "--reasoning-effort", args.reasoning,
        "--max-tokens", str(args.max_tokens),
        "--max-turns", str(args.max_turns),
        "--planner-timeout-s", str(args.planner_timeout_s),
        "--output-dir", str(ep_dir),
        "--record-trajectory",
    ]

    t0 = time.time()
    rc = -1
    proc = None
    try:
        with log_path.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(
                cmd, cwd=str(RUABENCH_ROOT), env=env,
                stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
            )
            rc = proc.wait(timeout=args.planner_timeout_s + 960)
    except subprocess.TimeoutExpired:
        rc = 124
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
    finally:
        reap_by_output_dir(ep_dir)

    parsed = parse_episode_result(ep_dir)
    # Auto-retry once on the next API endpoint if a transient API/infra failure aborted the episode
    if (parsed["status"] in ("missing", "unresolved", "client_aborted") or not parsed.get("valid", False)) and getattr(args, "retry_unresolved", True):
        alt_idx = (worker_id + 1) % len(endpoints)
        alt_label, alt_url, alt_key = endpoints[alt_idx]
        print(f"[RETRY] w{worker_id} {task_id:22s} | prev status={parsed['status']} rc={rc} -> retrying on {alt_label}", flush=True)
        time.sleep(5.0)
        # Preserve failed run log for audit, then clean ep_dir for fresh retry
        bak_log = out_root / f"{case_id}.attempt1.log"
        if log_path.is_file():
            shutil.copy2(log_path, bak_log)
        shutil.rmtree(ep_dir, ignore_errors=True)
        ep_dir.mkdir(parents=True, exist_ok=True)
        env["OPENAI_API_KEY"] = alt_key
        env["OPENAI_BASE_URL"] = alt_url
        cmd_retry = list(cmd)
        b_idx = cmd_retry.index("--base-url")
        cmd_retry[b_idx + 1] = alt_url
        ep_label = f"{ep_label}->{alt_label}"
        proc2 = None
        try:
            with log_path.open("w", encoding="utf-8") as lf:
                proc2 = subprocess.Popen(
                    cmd_retry, cwd=str(RUABENCH_ROOT), env=env,
                    stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                )
                rc = proc2.wait(timeout=args.planner_timeout_s + 960)
        except subprocess.TimeoutExpired:
            rc = 124
            if proc2 is not None:
                try:
                    os.killpg(os.getpgid(proc2.pid), signal.SIGKILL)
                except OSError:
                    pass
        finally:
            reap_by_output_dir(ep_dir)
        parsed = parse_episode_result(ep_dir)

    parsed.update({
        "case_id": case_id,
        "task_id": task_id,
        "seed": args.seed,
        "difficulty": args.difficulty,
        "api_endpoint": ep_label,
        "rc": rc,
        "wall_s": round(time.time() - t0, 2),
        "ep_dir": str(ep_dir),
    })
    return parsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="smoke1", choices=sorted(SUITES.keys()))
    ap.add_argument("--tasks", default="", help="Comma-separated custom task IDs (overrides --suite)")
    ap.add_argument("--difficulty", default="offline", choices=["offline", "low", "medium", "realtime"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=6)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--reasoning", default="high")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--planner-timeout-s", type=int, default=3600)
    ap.add_argument("--keep-image-turns", type=int, default=3)
    ap.add_argument("--disable-vista", action="store_true")
    ap.add_argument("--disable-tracker", action="store_true")
    ap.add_argument("--disable-visual-tools", action="store_true")
    ap.add_argument("--api-pool", default="all", choices=["all", "llmname", "totokens"])
    ap.add_argument("--cache-tag", default="vista")
    ap.add_argument("--seed-kit-cache", default=str(DEFAULT_WARM_KIT_CACHE))
    ap.add_argument("--stagger-s", type=float, default=15.0)
    ap.add_argument("--skip-done", action="store_true", help="Reuse existing valid completed episodes in --out-dir")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else SUITES[args.suite]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    endpoints = build_api_pool(args.api_pool)
    print(f"[POOL] --api-pool={args.api_pool} -> {[(lbl, url) for lbl, url, _ in endpoints]}", flush=True)

    worker_ids: queue.Queue[int] = queue.Queue()
    for i in range(args.workers):
        worker_ids.put(i)
    warmed_workers: set[int] = set()
    cache_lock = threading.Lock()

    def _work(tid: str) -> dict[str, Any]:
        wid = worker_ids.get()
        try:
            return run_one(tid, wid, args, endpoints, out_root, warmed_workers, cache_lock)
        finally:
            worker_ids.put(wid)

    results: list[dict[str, Any]] = []
    pending_tasks: list[str] = []
    for t in tasks:
        ep_dir = out_root / f"{args.difficulty}__{t}__s{args.seed}"
        if args.skip_done:
            prev = parse_episode_result(ep_dir)
            if prev["status"] not in ("missing", "unresolved", "client_aborted") and prev.get("valid", False) and prev.get("score") is not None:
                prev.update({
                    "case_id": ep_dir.name,
                    "task_id": t,
                    "seed": args.seed,
                    "difficulty": args.difficulty,
                    "api_endpoint": "cached",
                    "rc": 0,
                    "wall_s": 0.0,
                    "ep_dir": str(ep_dir),
                })
                results.append(prev)
                print(f"[SKIP] {t:22s} | reused succ={prev['success']} score={prev['score']}", flush=True)
                continue
        pending_tasks.append(t)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_work, t): t for t in pending_tasks}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            in_tok = res.get("total_input_tokens") or 0
            c_tok = res.get("total_cached_input_tokens") or 0
            c_pct = (100.0 * c_tok / in_tok) if in_tok else 0.0
            print(
                f"[DONE] {res['task_id']:22s} | api={res.get('api_endpoint')} | succ={res['success']} | score={res['score']} | "
                f"sim={res.get('sim_time_s')}s | wall={res['wall_s']}s | "
                f"vista_imgs={res.get('vista_max_active_images')}/{res.get('vista_total_archived_images')} | "
                f"in_tok={in_tok} (cache={c_pct:.1f}%)",
                flush=True,
            )
            summary = {
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": vars(args),
                "completed": len(results),
                "total": len(tasks),
                "success": sum(1 for r in results if r["success"]),
                "sr": round(sum(1 for r in results if r["success"]) / max(1, len(results)), 4),
                "mean_score": round(
                    sum((r["score"] or 0.0) for r in results) / max(1, len(results)), 2
                ),
                "episodes": sorted(results, key=lambda x: x["task_id"]),
            }
            (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if results:
        summary = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": vars(args),
            "completed": len(results),
            "total": len(tasks),
            "success": sum(1 for r in results if r["success"]),
            "sr": round(sum(1 for r in results if r["success"]) / max(1, len(results)), 4),
            "mean_score": round(
                sum((r["score"] or 0.0) for r in results) / max(1, len(results)), 2
            ),
            "episodes": sorted(results, key=lambda x: x["task_id"]),
        }
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
