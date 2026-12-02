"""Deterministic pure-Python SVG architecture diagram for SystemSuite.

Zero NiceGUI imports.
"""

from __future__ import annotations

import html

from corede.engine.compliance import ComplianceStatus
from corede.engine.suite_eval import SuiteEvaluationRecord
from corede.render.suite_presentation import suite_status_label


def _status_color(st: ComplianceStatus) -> tuple[str, str]:
    if st == ComplianceStatus.PASS:
        return "#dcfce7", "#16a34a"
    if st in (ComplianceStatus.FAIL, ComplianceStatus.INVALID):
        return "#fee2e2", "#dc2626"
    if st in (
        ComplianceStatus.PROVISIONAL_ESTIMATED,
        ComplianceStatus.PROVISIONAL_EXTRAPOLATED,
        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE,
    ):
        return "#fef3c7", "#d97706"
    return "#f1f5f9", "#64748b"


def render_suite_svg(record: SuiteEvaluationRecord) -> str:
    """Render a deterministic RF signal-flow architecture SVG with proportional spans, seams, and health."""
    services = list(record.routing_by_service.values())
    service_labels = {svc.service_id: svc.label for svc in record.frozen_brief.services} if record.frozen_brief else {}
    case_labels = {case.case_id: case.label for case in record.frozen_brief.cases} if record.frozen_brief else {}
    plane_labels = {p.plane_id: p.label for p in record.frozen_brief.physical_planes} if record.frozen_brief else {}
    svc_planes = {svc.service_id: plane_labels.get(svc.required_plane_id, svc.required_plane_id) for svc in record.frozen_brief.services} if record.frozen_brief else {}

    # Aggregate member diagnostics per instance for health accents on receiver blocks
    inst_crit: dict[str, int] = {}
    inst_warn: dict[str, int] = {}
    for d in record.member_diagnostics:
        if d.severity == "critical":
            inst_crit[d.instance_id] = inst_crit.get(d.instance_id, 0) + 1
        elif d.severity == "warning":
            inst_warn[d.instance_id] = inst_warn.get(d.instance_id, 0) + 1

    width = 1160
    fill_ov, stroke_ov = _status_color(record.overall_status)

    row_h = 104
    total_rows_h = len(services) * row_h if services else 96
    height = 96 + total_rows_h + 38

    status_txt = suite_status_label(record.overall_status)
    badge_w = max(164, len(status_txt) * 7 + 28)
    badge_x = width - 24 - badge_w
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;display:block;font-family:system-ui,sans-serif;background:#ffffff;">',
        f'<rect x="12" y="10" width="{width - 24}" height="52" rx="8" fill="#0f172a"/>',
        f'<text x="28" y="34" fill="#f8fafc" font-size="15" font-weight="700">'
        f'<title>Suite ID: {html.escape(record.suite_id)}</title>'
        f'{html.escape(record.suite_name)}</text>',
        f'<text x="28" y="52" fill="#cbd5e1" font-size="11">'
        f'Run ID: {html.escape(record.suite_run_id[:12])} | Checkpoint: {html.escape(record.authoring_checkpoint[:12])}</text>',
        f'<rect x="{badge_x}" y="20" width="{badge_w}" height="30" rx="6" fill="{fill_ov}" stroke="{stroke_ov}" stroke-width="1.5"/>',
        f'<text x="{badge_x + badge_w / 2:.1f}" y="40" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="700">'
        f'{html.escape(status_txt)}</text>',
    ]

    cur_y = 76
    for rt in services:
        y = cur_y
        cur_y += row_h
        lines.append(
            f'<rect x="16" y="{y}" width="{width - 32}" height="{row_h - 10}" rx="6" '
            f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="30" y="{y + 20}" fill="#0f172a" font-size="13" font-weight="700">'
            f'<title>{html.escape(rt.service_id)} / {html.escape(rt.case_id)}</title>'
            f'{html.escape(service_labels.get(rt.service_id, rt.service_id))} · '
            f'{html.escape(case_labels.get(rt.case_id, rt.case_id))}</text>'
        )

        # Render gaps, unresolved, and seams independently (never elif)
        status_bits: list[tuple[str, str]] = []
        if rt.uncovered_spans:
            status_bits.append((f"Gaps: {len(rt.uncovered_spans)}", "#dc2626"))
        if rt.unresolved_spans:
            status_bits.append((f"Unresolved: {len(rt.unresolved_spans)}", "#d97706"))
        if rt.seams:
            status_bits.append((f"Seams: {len(rt.seams)}", "#0369a1"))
        if status_bits:
            sx = width - 30
            for txt, col in reversed(status_bits):
                approx_w = len(txt) * 7 + 10
                sx -= approx_w
                lines.append(
                    f'<text x="{sx}" y="{y + 20}" fill="{col}" font-size="11" font-weight="600">'
                    f'{html.escape(txt)}</text>'
                )

        # Left Reference Plane block + RF signal arrow into proportional receiver partition
        plane_lbl = svc_planes.get(rt.service_id, "Ref Plane")
        plane_w = 152
        px = 30
        py = y + 32
        lines.append(
            f'<rect x="{px}" y="{py}" width="{plane_w}" height="48" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.2"/>'
        )
        lines.append(
            f'<text x="{px + 8}" y="{py + 18}" fill="#0369a1" font-size="9.5" font-weight="700">REFERENCE PLANE</text>'
        )
        lines.append(
            f'<text x="{px + 8}" y="{py + 35}" fill="#0f172a" font-size="11" font-weight="600">{html.escape(plane_lbl[:22])}</text>'
        )
        arr_x1 = px + plane_w
        arr_x2 = arr_x1 + 26
        lines.append(
            f'<line x1="{arr_x1}" y1="{py + 24}" x2="{arr_x2}" y2="{py + 24}" stroke="#475569" stroke-width="1.8"/>'
        )
        lines.append(
            f'<polygon points="{arr_x2},{py + 24} {arr_x2 - 6},{py + 20} {arr_x2 - 6},{py + 28}" fill="#475569"/>'
        )

        spans = rt.selected_spans
        track_x = arr_x2 + 4
        track_w = width - 30 - track_x
        if spans:
            f_min_all = min(float(sp["f_lo_hz"]) for sp in spans)
            f_max_all = max(float(sp["f_hi_hz"]) for sp in spans)
            total_span = max(f_max_all - f_min_all, 1.0)
            gap = 12 if len(spans) > 1 else 0
            avail_w = max(track_w - gap * (len(spans) - 1), 120)
            raw_weights = [max(0.16, (float(sp["f_hi_hz"]) - float(sp["f_lo_hz"])) / total_span) for sp in spans]
            w_sum = sum(raw_weights)
            cur_bx = float(track_x)
            for s_idx, sp in enumerate(spans):
                bw = avail_w * (raw_weights[s_idx] / w_sum)
                lo_b = "[" if sp.get("include_lo", True) else "("
                hi_b = "]" if sp.get("include_hi", True) else ")"
                iid = sp["instance_id"]
                n_c = inst_crit.get(iid, 0)
                n_w = inst_warn.get(iid, 0)
                if n_c > 0:
                    b_fill, b_stroke, b_txt = "#fef2f2", "#dc2626", "#991b1b"
                elif n_w > 0:
                    b_fill, b_stroke, b_txt = "#fffbeb", "#d97706", "#92400e"
                else:
                    b_fill, b_stroke, b_txt = "#eff6ff", "#3b82f6", "#1e3a8a"
                lines.append(
                    f'<rect x="{cur_bx:.1f}" y="{py}" width="{bw:.1f}" height="48" rx="5" '
                    f'fill="{b_fill}" stroke="{b_stroke}" stroke-width="1.4"/>'
                )
                inst_lbl = record.instance_labels.get(iid, iid)
                max_chars = max(10, int((bw - 16) / 6.5))
                disp_lbl = inst_lbl if len(inst_lbl) <= max_chars else (inst_lbl[: max_chars - 1] + "…")
                lines.append(
                    f'<text x="{cur_bx + 8:.1f}" y="{py + 18}" fill="{b_txt}" font-size="11.5" font-weight="700">'
                    f'<title>{html.escape(inst_lbl)} ({html.escape(iid)} / {html.escape(sp["interface_id"])})</title>'
                    f'{html.escape(disp_lbl)}</text>'
                )
                span_txt = f'{lo_b}{sp["f_lo_hz"]/1e6:g}–{sp["f_hi_hz"]/1e6:g}{hi_b} MHz'
                alert_txt = ""
                if n_c > 0:
                    alert_txt = f" · {n_c} crit" + (f", {n_w} warn" if n_w else "")
                elif n_w > 0:
                    alert_txt = f" · {n_w} warn"
                lines.append(
                    f'<text x="{cur_bx + 8:.1f}" y="{py + 36}" fill="#334155" font-size="10">'
                    f'{html.escape(span_txt + alert_txt)}</text>'
                )
                if s_idx < len(spans) - 1:
                    sx_line = cur_bx + bw + gap / 2.0
                    lines.append(
                        f'<line x1="{sx_line:.1f}" y1="{py - 4}" x2="{sx_line:.1f}" y2="{py + 52}" '
                        f'stroke="#0369a1" stroke-width="1.2" stroke-dasharray="3,2"/>'
                    )
                cur_bx += bw + gap
        else:
            lines.append(
                f'<text x="{track_x}" y="{py + 28}" fill="#dc2626" font-size="11">No owned primary spans</text>'
            )

    fy = cur_y + 4
    n_crit_tot = sum(inst_crit.values())
    n_warn_tot = sum(inst_warn.values())
    health_txt = (
        f"Member RF Health: {n_crit_tot} critical, {n_warn_tot} warning"
        if (n_crit_tot or n_warn_tot)
        else "Member RF Health: Clean"
    )
    p_txt = (
        f"Chassis Power Scopes: {len(record.power_summaries)} | "
        f"Governing Rows: {len(record.governing_rows)} | "
        f"Diagnostic Rows: {len(record.diagnostic_rows)} | "
        f"{health_txt}"
    )
    lines.append(f'<text x="20" y="{fy + 16}" fill="#334155" font-size="11">{html.escape(p_txt)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)
