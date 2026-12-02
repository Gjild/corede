"""Human-readable reporting for the suite routing preview and coverage table."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

from corede.engine.suite_models import SystemSuite
from corede.engine.suite_routing import RoutingDiffPreview
from corede.render.suite_presentation import frequency_mhz, route_reason_label, route_span_label


def route_control_anchor(control: str, object_id: str) -> str:
    return f"suite-{control}-{quote(object_id, safe='')}"


def crossover_control_anchor(service_id: str, seam: dict[str, Any]) -> str:
    coordinate = f"{service_id}/{seam['seam_freq_hz']}/{seam['from_interface_id']}/{seam['to_interface_id']}"
    return route_control_anchor("crossover", coordinate)


def describe_route_preview(preview: RoutingDiffPreview, *, suite: SystemSuite | None = None) -> list[str]:
    if preview.blocking_issues:
        return ["Resolve the route conflict before saving.", *(issue.message for issue in preview.blocking_issues)]
    lines = []
    services = {service.service_id: service.label for service in suite.brief.services} if suite else {}
    cases = {case.case_id: case.label for case in suite.brief.cases} if suite else {}
    instances = {instance.instance_id: instance.label for instance in suite.instances} if suite else {}
    interfaces = {interface.interface_id: interface.label for interface in suite.interfaces} if suite else {}
    for service in preview.services:
        lines.append(services.get(service.service_id, service.service_id))
        if service.after_uncovered:
            lines.append("Route edit can be saved · coverage fails.")
        if service.after_unresolved:
            lines.append("Route edit can be saved · coverage is unresolved.")
        if not service.after_uncovered and not service.after_unresolved:
            lines.append("Route edit can be saved · all required centers are allocated.")
        def _clean_path(inst_id: str, iface_id: str) -> str:
            il = instances.get(inst_id, inst_id)
            fl = interfaces.get(iface_id, iface_id)
            if not fl or fl == il or fl == f"{il} Input":
                return il
            if fl.startswith(f"{il} "):
                return f"{il} ({fl[len(il):].strip()})"
            return f"{il} / {fl}"

        for title, spans in (
            ("Selected", service.after_selected), ("Uncovered", service.after_uncovered),
            ("Unresolved", service.after_unresolved),
        ):
            if spans:
                lines.append(f"{title}: " + " · ".join(
                    route_span_label(span) + (
                        f" ({_clean_path(span['instance_id'], span['interface_id'])})"
                        if "instance_id" in span else f" ({route_reason_label(span.get('reason'), {**instances, **interfaces}) or title.lower()})"
                    )
                    for span in spans
                ))
        for seam in service.after_seams:
            point = next(
                (span for span in service.after_selected if (
                    span["f_lo_hz"] < seam["seam_freq_hz"] < span["f_hi_hz"]
                    or (span["f_lo_hz"] == seam["seam_freq_hz"] and span["include_lo"])
                    or (span["f_hi_hz"] == seam["seam_freq_hz"] and span["include_hi"])
                )), None,
            )
            owner = instances.get(point["instance_id"], point["instance_id"]) if point else "unresolved"
            from_lbl = instances.get(seam["from_instance_id"], seam["from_instance_id"])
            to_lbl = instances.get(seam["to_instance_id"], seam["to_instance_id"])
            lines.append(
                f"Crossover {frequency_mhz(seam['seam_freq_hz'])} MHz · "
                f"{from_lbl} → {to_lbl} · exact owner {owner}"
            )
    for case_id, result in preview.tuner_assignments.items():
        lines.append(f"{cases.get(case_id, case_id)} · Tuner assignment · {result['reason']}")
        if result.get("route_scope_changed"):
            lines.append("Selected paths changed. Check joint declaration coverage for the resulting simultaneous combinations.")
    return lines
