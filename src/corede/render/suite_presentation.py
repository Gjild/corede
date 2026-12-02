"""Shared labels and canonical window coverage for suite views and exports."""

from __future__ import annotations

from decimal import Decimal
import html
from typing import Any

from corede.engine.compliance import ComplianceStatus
from corede.engine.spurs import compute_frequency_plan_summary
from corede.engine.suite_eval import SuiteComplianceRow, SuiteEvaluationRecord, SuitePowerScopeSummary
from corede.engine.suite_models import Service, SuiteBrief, SystemSuite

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


def window_coverage_by_path(row: SuiteComplianceRow | None) -> dict[tuple[str, str, str], tuple[str, ...]]:
    """Render captured intervals using their exact endpoint ownership and scope."""
    scopes = {}
    for condition, coverage in (window_conditions(row) if row is not None else {}).items():
        if paths := coverage.get("paths"):
            for path in paths:
                scopes[condition, path["instance_id"], path["interface_id"]] = tuple(
                    f"{label} · {', '.join(spans)}"
                    for status, label, _ in WINDOW_BUCKETS
                    if (spans := [route_span_label(s) for s in path["segments"] if s["status"] == status])
                )
        else:
            scopes[condition, "", ""] = tuple(
                f"{label} · {', '.join(window_interval_label(lo, hi) for lo, hi in coverage[status])}"
                for status, label, _ in WINDOW_BUCKETS if coverage.get(status)
            )
    return scopes


def evidence_origin_label(record: SuiteEvaluationRecord, references: list[str]) -> str:
    labels = {
        "engineering_judgment": "Engineering declaration", "measured": "Measured", "modeled": "Modeled",
        "unknown": "Unknown origin", "synthetic": "Synthetic",
    }
    reference_ids = set(references)
    origins = {item.get("origin") for item in record.observation_ledger if item.get("id") in reference_ids}
    return ", ".join(labels[origin] for origin in labels if origin in origins)


_METHOD_LABELS: dict[str, str] = {
    "sampled_target": "Sampled Target",
    "static_handoff": "Crossover Handoff",
    "chassis_power": "Chassis Power",
    "allocated_centers": "Route Coverage",
    "instantaneous_window": "Instantaneous Window",
    "joint_acquisition": "Joint Acquisition",
    "external_obligation": "External Check",
}


def suite_method_label(method: str) -> str:
    return _METHOD_LABELS.get(method, method.replace("_", " ").title())


def finding_value_label(record: SuiteEvaluationRecord, row: SuiteComplianceRow, *, compact: bool = False) -> str:
    if row.value is None:
        return "n/a"
    unit = row.unit or ""
    if unit in ("dBm", "dB"):
        value = f"{row.value:.2f} {unit}".strip()
    else:
        value = f"{row.value:.4g} {unit}".strip()
    if row.method != "chassis_power" or compact:
        return value
    value_kind = row.details.get("value_kind")
    references = row.evidence_refs
    if row.limiting_condition_id:
        matching = next((scope for scope in record.power_summaries if (
            scope.requirement_id, scope.case_id, scope.condition_id
        ) == (row.parent_requirement_id, row.case_id, row.limiting_condition_id)), None)
        if matching is not None:
            value_kind = matching.value_kind
            references = matching.evidence_refs
    kind = {
        "complete_upper_bound": "upper bound",
        "declared_upper_bound": "declared upper bound",
        "lower_bound_violation": "lower bound",
        "lower_subtotal_incomplete": "lower subtotal",
        "nominal_estimate": "nominal estimate",
    }.get(value_kind)
    return " · ".join(filter(None, (value, kind, evidence_origin_label(record, references))))


def path_center_plan_issues(
    suite: SystemSuite, service: Service, spans: list[dict[str, Any]],
) -> list[tuple[str, str, float, str]]:
    """Locate existing frequency-plan errors at selected RF centers on base-state paths."""
    assigned = next((a.config_id for a in suite.case_assignments if a.case_id == service.case_id), None)
    config = next((c for c in suite.configurations if c.config_id == assigned), None)
    definitions = {d.definition_id: d.design.chain for d in suite.designs}
    chains = {i.instance_id: definitions[i.definition_id] for i in suite.instances if i.definition_id in definitions}
    issues = {}
    for span in spans:
        instance, interface = span["instance_id"], span["interface_id"]
        chain = chains.get(instance)
        if chain is None or (config and config.instance_rf_states.get(instance)):
            continue
        lo, hi = span["f_lo_hz"], span["f_hi_hz"]
        probes = {lo + (hi - lo) / 2} if lo < hi else {lo}
        probes = {center for center in probes if lo == hi or lo < center < hi}
        if span.get("include_lo"):
            probes.add(lo)
        if span.get("include_hi"):
            probes.add(hi)
        for center in sorted(probes):
            try:
                plan = compute_frequency_plan_summary(chain, [center], occupied_window_hz=0.0)
            except ValueError as exc:
                issues.setdefault((instance, interface, "unavailable", ""), (instance, interface, center, str(exc)))
                continue
            for issue in plan["issues"]:
                if issue["severity"] == "error":
                    key = instance, interface, issue["code"], issue["stage_id"]
                    issues.setdefault(key, (instance, interface, center, issue["message"]))
    return list(issues.values())


def frequency_mhz(hz: float) -> str:
    """Format a binary64 Hz coordinate without rounding away a narrow gap."""
    return format(Decimal(repr(hz)).scaleb(-6).normalize(), "f")


def display_frequency_mhz(hz: float, *, max_decimals: int = 3) -> str:
    """Format MHz concisely for summary tables while keeping exact binary64 values for tooltips."""
    val = round(float(hz) / 1e6, max_decimals)
    txt = f"{val:.{max_decimals}f}".rstrip("0").rstrip(".")
    return "0" if txt == "-0" else txt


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
    inst_lbl = record.instance_labels.get(instance_id, instance_id)
    iface_lbl = record.interface_labels.get(interface_id, interface_id)
    if not iface_lbl or iface_lbl == inst_lbl or iface_lbl == f"{inst_lbl} Input":
        return inst_lbl
    if iface_lbl.startswith(f"{inst_lbl} "):
        suffix = iface_lbl[len(inst_lbl):].strip()
        return f"{inst_lbl} ({suffix})"
    return f"{inst_lbl} / {iface_lbl}"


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
