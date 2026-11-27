"""Strict form parsing and numeric validation helpers for NiceGUI workbench dialogs.

Zero RF physics math: separates blank inputs from numeric zero, preserves full
authored precision, and rejects non-integer priorities or reversed intervals.
"""

from __future__ import annotations

import math
from typing import Any


def parse_optional_float(raw: Any, label: str = "Value") -> tuple[float | None, str | None]:
    """Parse an optional finite float; ``None`` or blank returns ``(None, None)`` while ``0`` returns ``(0.0, None)``."""
    if raw is None or isinstance(raw, bool):
        return None, (f"{label} must be a number." if isinstance(raw, bool) else None)
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None, f"{label} must be finite."
        return val, None
    s = str(raw).strip()
    if s == "":
        return None, None
    try:
        val = float(s)
    except ValueError:
        return None, f"{label} must be a valid number (got '{s}')."
    if not math.isfinite(val):
        return None, f"{label} must be finite."
    return val, None


def parse_required_float(
    raw: Any,
    label: str,
    *,
    gt: float | None = None,
    ge: float | None = None,
) -> tuple[float | None, str | None]:
    """Parse a required finite float without treating ``0`` as blank."""
    val, err = parse_optional_float(raw, label)
    if err is not None:
        return None, err
    if val is None:
        return None, f"{label} is required."
    if gt is not None and not (val > gt):
        return None, f"{label} must be > {gt:g} (got {val:g})."
    if ge is not None and not (val >= ge):
        return None, f"{label} must be >= {ge:g} (got {val:g})."
    return val, None


def parse_required_int(raw: Any, label: str) -> tuple[int | None, str | None]:
    """Parse a required exact integer, rejecting blank inputs and non-integer values like ``1.5``."""
    if raw is None or isinstance(raw, bool):
        return None, f"{label} must be an integer."
    if isinstance(raw, int):
        return raw, None
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            return None, f"{label} must be an integer (got {raw})."
        return int(raw), None
    s = str(raw).strip()
    if s == "":
        return None, f"{label} is required."
    try:
        return int(s), None
    except ValueError:
        try:
            f = float(s)
            if math.isfinite(f) and f.is_integer():
                return int(f), None
        except ValueError:
            pass
        return None, f"{label} must be an integer (got '{s}')."


def validate_freq_interval_mhz(
    f_lo_raw: Any,
    f_hi_raw: Any,
    label: str = "Frequency range",
) -> tuple[tuple[float, float] | None, str | None]:
    """Validate a positive-width MHz interval ``(f_lo_mhz, f_hi_mhz)`` with ``0 < f_lo < f_hi``."""
    lo, err_lo = parse_required_float(f_lo_raw, f"{label} f_min (MHz)", gt=0.0)
    if err_lo is not None or lo is None:
        return None, err_lo
    hi, err_hi = parse_required_float(f_hi_raw, f"{label} f_max (MHz)", gt=0.0)
    if err_hi is not None or hi is None:
        return None, err_hi
    if lo >= hi:
        return None, f"{label}: f_min ({lo:g} MHz) must be strictly less than f_max ({hi:g} MHz)."
    return (lo, hi), None


def parse_temp_corners(raw: Any) -> tuple[list[float] | None, str | None]:
    """Parse a comma-separated list of finite temperature corners in °C (preserving 0 and negative values)."""
    s = str(raw if raw is not None else "").strip()
    if not s:
        return None, "At least one temperature corner (°C) is required."
    out: list[float] = []
    for part in s.split(","):
        tok = part.strip()
        if not tok:
            return None, "Temperature corners contain an empty entry."
        val, err = parse_required_float(tok, "Temperature corner")
        if err is not None or val is None:
            return None, err
        out.append(val)
    return out, None
