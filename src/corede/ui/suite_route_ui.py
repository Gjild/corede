"""Human-readable reporting for the suite routing preview and coverage table."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from corede.engine.suite_routing import RoutingDiffPreview


def frequency_mhz(hz: float) -> str:
    """Use a round-trippable label so narrow gaps do not collapse in the UI."""
    return format(Decimal(repr(hz)).scaleb(-6).normalize(), "f")


def route_span_label(span: dict[str, Any]) -> str:
    lo = frequency_mhz(span["f_lo_hz"])
    hi = frequency_mhz(span["f_hi_hz"])
    if span["f_lo_hz"] == span["f_hi_hz"]:
        return f"Point at {lo} MHz"
    start = "[" if span.get("include_lo", False) else "("
    end = "]" if span.get("include_hi", False) else ")"
    return f"{start}{lo}, {hi}{end} MHz"


def describe_route_preview(preview: RoutingDiffPreview) -> list[str]:
    if preview.blocking_issues:
        return ["Resolve the route conflict before saving.", *(issue.message for issue in preview.blocking_issues)]
    lines = []
    for service in preview.services:
        if service.after_uncovered:
            lines.append("Route edit can be saved · coverage fails.")
        if service.after_unresolved:
            lines.append("Route edit can be saved · coverage is unresolved.")
        if not service.after_uncovered and not service.after_unresolved:
            lines.append("Route edit can be saved · all required centers are allocated.")
        for title, spans in (
            ("Selected", service.after_selected), ("Uncovered", service.after_uncovered),
            ("Unresolved", service.after_unresolved),
        ):
            if spans:
                lines.append(f"{title}: [" + " · ".join(
                    route_span_label(span) + (
                        f" ({span['instance_id']}/{span['interface_id']})"
                        if "instance_id" in span else f" ({span.get('reason') or title.lower()})"
                    )
                    for span in spans
                ) + "]")
        for seam in service.after_seams:
            point = next(
                (span for span in service.after_selected if (
                    span["f_lo_hz"] < seam["seam_freq_hz"] < span["f_hi_hz"]
                    or (span["f_lo_hz"] == seam["seam_freq_hz"] and span["include_lo"])
                    or (span["f_hi_hz"] == seam["seam_freq_hz"] and span["include_hi"])
                )), None,
            )
            owner = f"{point['instance_id']}/{point['interface_id']}" if point else "unresolved"
            lines.append(
                f"Crossover {frequency_mhz(seam['seam_freq_hz'])} MHz · "
                f"{seam['from_instance_id']}/{seam['from_interface_id']} → "
                f"{seam['to_instance_id']}/{seam['to_interface_id']} · exact owner {owner}"
            )
    return lines
