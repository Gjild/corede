"""Shared labels and canonical window coverage for suite views and exports."""

from __future__ import annotations

from decimal import Decimal
import html
from typing import Any

from corede.engine.compliance import ComplianceStatus
from corede.engine.suite_eval import SuiteComplianceRow, SuiteEvaluationRecord, SuitePowerScopeSummary
from corede.engine.suite_models import SuiteBrief

WINDOW_BUCKETS = (
    ("supported", "Supported", "#15803d"),
    ("excluded", "Excluded", "#b91c1c"),
    ("pending", "Pending", "#a16207"),
    ("disputed", "Disputed", "#7e22ce"),
)


def suite_status_label(status: ComplianceStatus) -> str:
    return {
        ComplianceStatus.UNEVALUATED: "Open",
        ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH: "Open · scope mismatch",
        ComplianceStatus.PROVISIONAL_EXTRAPOLATED: "Provisional · extrapolated",
        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE: "Provisional · partial coverage",
        ComplianceStatus.PROVISIONAL_ESTIMATED: "Provisional · estimated",
    }.get(status, status.value.replace("_", " ").capitalize())


def governing_open_count(record: SuiteEvaluationRecord) -> int:
    return sum(row.status in (
        ComplianceStatus.UNEVALUATED, ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH,
    ) for row in record.governing_rows)


def nominal_power_subtotal_label(scope: SuitePowerScopeSummary, labels: dict[str, str]) -> str:
    if scope.nominal_subtotal_w is None:
        return ""
    contributors = [owner["owner_id"] for owner in scope.owner_breakdown if owner.get("nominal_w") is not None]
    labels = {**labels, **{owner["owner_id"]: owner["label"] for owner in scope.owner_breakdown if owner.get("label")}}
    stale = set(scope.stale_nominal_owners)
    parts = [f"Incomplete nominal subtotal · {scope.nominal_subtotal_w:.4g} W"]
    if scope.nominal_subtotal_w > scope.limit_w:
        parts.append(f"above {scope.limit_w:.4g} W limit on nominal inputs")
    for heading, owners in (
        ("includes", contributors),
        ("missing applicable estimate", [owner for owner in scope.missing_nominal_owners if owner not in stale]),
        ("stale estimate", scope.stale_nominal_owners),
    ):
        if owners:
            parts.append(f"{heading} {', '.join(labels.get(owner, owner) for owner in owners)}")
    return " · ".join(parts)


def window_conditions(row: SuiteComplianceRow) -> dict[str, Any]:
    conditions = row.details.get("per_condition") or row.details.get("conditions")
    return conditions if isinstance(conditions, dict) else {}


def frequency_mhz(hz: float) -> str:
    """Format a binary64 Hz coordinate without rounding away a narrow gap."""
    return format(Decimal(repr(hz)).scaleb(-6).normalize(), "f")


def noise_source_diagnostic_lines(item: dict[str, Any]) -> tuple[str, str]:
    rf = frequency_mhz(item["freq_hz"])
    local = frequency_mhz(item["local_freq_hz"])
    scope = f"{rf} MHz RF · {local} MHz at stage · {item['temp_c']:+g} °C"
    if span := item.get("evidence_span_hz"):
        scope += f" · evidence {window_interval_label(*span)} at stage"
    comparison = (
        f"{item['basis']} expects Γ = {item['expected_gamma']:.4g}. "
        f"Presented Γ = {item['presented_gamma_real']:.4g}{item['presented_gamma_imag']:+.4g}j "
        f"at {item['z_ref_ohm']:g} Ω. Difference {item['delta_gamma']:.4g}, allowed {item['tolerance']:g}."
    )
    if preceding := item.get("preceding_stage"):
        comparison += f" Preceding modeled stage · {preceding}."
    return scope, comparison


def window_interval_label(lo_hz: float, hi_hz: float) -> str:
    if lo_hz == hi_hz:
        return f"{frequency_mhz(lo_hz)} MHz point"
    return f"{frequency_mhz(lo_hz)}–{frequency_mhz(hi_hz)} MHz"


def route_span_label(span: dict[str, Any]) -> str:
    lo = frequency_mhz(span["f_lo_hz"])
    hi = frequency_mhz(span["f_hi_hz"])
    if span["f_lo_hz"] == span["f_hi_hz"]:
        return f"Point at {lo} MHz"
    start = "[" if span.get("include_lo", False) else "("
    end = "]" if span.get("include_hi", False) else ")"
    return f"{start}{lo}, {hi}{end} MHz"


def route_reason_label(reason: str | None, labels: dict[str, str]) -> str:
    descriptions = {
        "no_primary_allocation": "No primary allocation covers these centers",
        "all_primaries_inactive_or_unavailable": "All primary paths are inactive or unavailable",
        "missing_case_assignment": "No operating configuration assigned",
        "interface_unavailable": "{name} is unavailable",
        "instance_off": "{name} is off",
        "instance_standby": "{name} is in standby",
        "driver_inactive": "Driver {name} is inactive",
        "unresolved_interface_availability": "Availability is unresolved for {name}",
        "missing_instance_mode": "Operating mode is unresolved for {name}",
        "missing_driver_mode": "Driver mode is unresolved for {name}",
        "unresolved_attachment": "Attachment is unresolved for {name}",
        "unknown_interface": "Interface {name} is missing",
        "interface_instance_mismatch": "{name} does not connect the allocated receiver",
    }
    lines = []
    for item in (reason or "").split("; "):
        kind, _, object_id = item.partition(":")
        description = descriptions.get(kind)
        lines.append(description.format(name=labels.get(object_id, object_id)) if description else item)
    return "; ".join(lines)


def suite_path_label(record: SuiteEvaluationRecord, instance_id: str, interface_id: str) -> str:
    return f"{record.instance_labels.get(instance_id, instance_id)} / {record.interface_labels.get(interface_id, interface_id)}"


def suite_seam_label(record: SuiteEvaluationRecord, seam: dict[str, Any]) -> str:
    low = suite_path_label(record, seam["from_instance_id"], seam["from_interface_id"])
    high = suite_path_label(record, seam["to_instance_id"], seam["to_interface_id"])
    return f"{frequency_mhz(seam['seam_freq_hz'])} MHz · {low} → {high}"


def render_frozen_brief(brief: SuiteBrief | None) -> str:
    if brief is None:
        return "<p>This result predates captured briefs. Open its editable suite for authoring context.</p>"
    cases = {case.case_id: case.label for case in brief.cases}
    planes = {plane.plane_id: plane.label for plane in brief.physical_planes}
    services = []
    for service in brief.services:
        bands = ", ".join(
            window_interval_label(interval.f_min_hz, interval.f_max_hz)
            for interval in service.required_intervals_hz
        )
        window = service.window_spec
        width = (
            f" · {frequency_mhz(window.required_window_hz)} MHz window · {window.acceptance_criterion}"
            if window else ""
        )
        services.append(html.escape(
            f"{service.label} · {cases.get(service.case_id, service.case_id)} · {planes.get(service.required_plane_id, service.required_plane_id)} · {bands}{width}"
        ))
    items = "".join(f"<li>{service}</li>" for service in services)
    raw = html.escape(brief.model_dump_json(indent=2))
    return (
        f"<ul>{items}</ul>"
        '<details><summary>Full captured brief</summary>'
        f'<pre style="white-space:pre-wrap;overflow-wrap:anywhere">{raw}</pre></details>'
    )
