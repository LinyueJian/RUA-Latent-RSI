"""Pure helper module for 20 Hz visual/force event monitoring (used inside upgraded wait_until)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def eval_color_monitor(
    rgb: np.ndarray,
    monitor: dict[str, Any],
    ref_stats: dict[str, float] | None = None,
) -> tuple[bool, dict[str, float]]:
    """Evaluate a pure general RGB/HSV ROI color/intensity condition on an RGB uint8 crop.

    Supported schemas:
    1) Range fraction mode:
       {"space": "rgb"|"hsv", "min": [a,b,c], "max": [A,B,C], "op": "gt"|"lt", "frac": 0.15}
       (OpenCV HSV convention: H in 0..179, S in 0..255, V in 0..255; RGB in 0..255)
    2) Channel mean / delta mode:
       {"channel": "r"|"g"|"b"|"h"|"s"|"v"|"gray"|"r_minus_g"|"g_minus_r"|"b_minus_r"|"r_minus_b",
        "op": "gt"|"lt"|"delta_gt"|"delta_lt"|"abs_delta_gt", "thresh": float}
    """
    arr = np.asarray(rgb, dtype=np.uint8)[..., :3]
    if arr.size == 0:
        return False, {"value": 0.0}

    if "min" in monitor and "max" in monitor:
        space = str(monitor.get("space", "rgb")).strip().lower()
        work = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV) if space == "hsv" else arr
        lo = np.asarray(monitor["min"], dtype=np.uint8).reshape(1, 1, 3)
        hi = np.asarray(monitor["max"], dtype=np.uint8).reshape(1, 1, 3)
        in_range = np.all((work >= lo) & (work <= hi), axis=-1)
        frac = float(in_range.mean())
        op = str(monitor.get("op", "gt")).strip().lower()
        target = float(monitor.get("frac", monitor.get("thresh", monitor.get("threshold", 0.1))))
        hit = (frac > target) if op in ("gt", "ge", ">", ">=") else (frac < target)
        return hit, {"frac": round(frac, 4), "target": target}

    raw_ch = str(monitor.get("channel", "gray")).strip().lower().replace(" ", "").replace("-", "_minus_")
    _CHANNEL_ALIASES = {
        "r": "r", "red": "r",
        "g": "g", "green": "g",
        "b": "b", "blue": "b",
        "h": "h", "hue": "h",
        "s": "s", "sat": "s", "saturation": "s",
        "v": "v", "val": "v", "value": "v", "brightness": "v",
        "gray": "gray", "grey": "gray", "luma": "gray", "intensity": "gray",
        "r_minus_g": "r_minus_g", "red_minus_green": "r_minus_g",
        "g_minus_r": "g_minus_r", "green_minus_red": "g_minus_r",
        "b_minus_r": "b_minus_r", "blue_minus_red": "b_minus_r",
        "r_minus_b": "r_minus_b", "red_minus_blue": "r_minus_b",
        "b_minus_g": "b_minus_g", "blue_minus_green": "b_minus_g",
        "g_minus_b": "g_minus_b", "green_minus_blue": "g_minus_b",
    }
    ch = _CHANNEL_ALIASES.get(raw_ch, raw_ch)
    r = arr[..., 0].astype(np.float32)
    g = arr[..., 1].astype(np.float32)
    b = arr[..., 2].astype(np.float32)
    if ch == "r":
        val = float(r.mean())
    elif ch == "g":
        val = float(g.mean())
    elif ch == "b":
        val = float(b.mean())
    elif ch == "gray":
        val = float((0.299 * r + 0.587 * g + 0.114 * b).mean())
    elif ch == "r_minus_g":
        val = float((r - g).mean())
    elif ch == "g_minus_r":
        val = float((g - r).mean())
    elif ch == "b_minus_r":
        val = float((b - r).mean())
    elif ch == "r_minus_b":
        val = float((r - b).mean())
    elif ch == "b_minus_g":
        val = float((b - g).mean())
    elif ch == "g_minus_b":
        val = float((g - b).mean())
    elif ch in ("h", "s", "v"):
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
        idx = {"h": 0, "s": 1, "v": 2}[ch]
        val = float(hsv[..., idx].mean())
    else:
        raise ValueError(f"unsupported color_monitor channel {raw_ch!r}")

    op = str(monitor.get("op", "gt")).strip().lower()
    thresh = float(monitor.get("thresh", monitor.get("threshold", monitor.get("target", 0.0))))
    ref_val = float(ref_stats["value"]) if (ref_stats and "value" in ref_stats) else val
    delta = val - ref_val
    if op in ("gt", ">"):
        hit = val > thresh
    elif op in ("ge", ">="):
        hit = val >= thresh
    elif op in ("lt", "<"):
        hit = val < thresh
    elif op in ("le", "<="):
        hit = val <= thresh
    elif op in ("delta_gt", "increase"):
        hit = delta > thresh
    elif op in ("delta_lt", "decrease"):
        hit = delta < thresh
    elif op in ("abs_delta_gt", "change"):
        hit = abs(delta) > thresh
    else:
        raise ValueError(f"unsupported color_monitor op {op!r}")
    return hit, {"value": round(val, 2), "delta": round(delta, 2), "thresh": thresh}
