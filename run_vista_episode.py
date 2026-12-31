#!/data1/xinhai/projects/tianyi/RUABench/.venv-rpent/bin/python
"""Single-episode CLI launcher for RUABench VISTA v1.

Parses VISTA-specific flags (--disable-vista, --disable-tracker, --keep-image-turns,
--compact-trigger, --compact-keep) and forwards all remaining official flags verbatim
to `rpent.cli.main.main`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUABENCH_RPENT = Path("/data1/xinhai/projects/tianyi/RUABench/policy/agent/rpent")
for p in (str(ROOT), str(RUABENCH_RPENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from vista_v1.config import VistaConfig
from vista_v1.runner_hook import install_vista_hooks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--disable-vista", action="store_true")
    ap.add_argument("--disable-tracker", action="store_true")
    ap.add_argument("--disable-visual-tools", action="store_true")
    ap.add_argument("--keep-image-turns", type=int, default=None)
    ap.add_argument("--compact-trigger", type=int, default=None)
    ap.add_argument("--compact-keep", type=int, default=None)
    known, rest = ap.parse_known_args(argv)

    cfg = VistaConfig.from_env()
    if known.disable_vista:
        cfg.enable_vista_harness = False
    if known.disable_tracker:
        cfg.enable_tracker = False
    if known.disable_visual_tools:
        cfg.enable_visual_tools = False
    if known.keep_image_turns is not None:
        cfg.keep_recent_image_turns = known.keep_image_turns
    if known.compact_trigger is not None:
        cfg.compact_trigger_messages = known.compact_trigger
    if known.compact_keep is not None:
        cfg.compact_keep_messages = known.compact_keep

    install_vista_hooks(cfg)

    from rpent.cli.main import main as rpent_main

    sys.argv = ["rpent", *rest]
    return int(rpent_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
