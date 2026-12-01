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
    """Render a deterministic SVG showing services, selected receiver paths, seams, and verdict."""
    services = list(record.routing_by_service.values())
    service_labels = {svc.service_id: svc.label for svc in record.frozen_brief.services} if record.frozen_brief else {}
    case_labels = {case.case_id: case.label for case in record.frozen_brief.cases} if record.frozen_brief else {}
    width = 920
    per_row = 4
    box_w = 204
    box_gap = 14
    fill_ov, stroke_ov = _status_color(record.overall_status)

    # Pre-compute dynamic height per service row (no 4-span truncation)
    row_heights: list[int] = []
    for rt in services:
        n_spans = len(rt.selected_spans)
        n_sub_rows = max(1, (n_spans + per_row - 1) // per_row)
        row_heights.append(48 + n_sub_rows * 48)
    total_rows_h = sum(row_heights) if row_heights else 96
    height = 100 + total_rows_h + 44

    status_txt = suite_status_label(record.overall_status)
    badge_w = max(150, len(status_txt) * 7 + 28)
    badge_x = width - 24 - badge_w
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;display:block;font-family:system-ui,sans-serif;background:#ffffff;">',
        f'<rect x="12" y="12" width="{width - 24}" height="52" rx="8" fill="#0f172a"/>',
        f'<text x="28" y="36" fill="#f8fafc" font-size="15" font-weight="700">'
        f'<title>Suite ID: {html.escape(record.suite_id)}</title>'
        f'{html.escape(record.suite_name)}</text>',
        f'<text x="28" y="54" fill="#cbd5e1" font-size="11">'
        f'Run ID: {html.escape(record.suite_run_id[:12])} | Checkpoint: {html.escape(record.authoring_checkpoint[:12])}</text>',
        f'<rect x="{badge_x}" y="22" width="{badge_w}" height="30" rx="6" fill="{fill_ov}" stroke="{stroke_ov}" stroke-width="1.5"/>',
        f'<text x="{badge_x + badge_w / 2:.1f}" y="42" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="700">'
        f'{html.escape(status_txt)}</text>',
    ]

    cur_y = 82
    for idx, rt in enumerate(services):
        rh = row_heights[idx]
        y = cur_y
        cur_y += rh
        lines.append(
            f'<rect x="20" y="{y}" width="{width - 40}" height="{rh - 12}" rx="6" '
            f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="34" y="{y + 22}" fill="#0f172a" font-size="13" font-weight="700">'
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
            sx = width - 36
            for txt, col in reversed(status_bits):
                approx_w = len(txt) * 7 + 8
                sx -= approx_w
                lines.append(
                    f'<text x="{sx}" y="{y + 22}" fill="{col}" font-size="11" font-weight="600">'
                    f'{html.escape(txt)}</text>'
                )

        spans = rt.selected_spans
        if spans:
            for s_idx, sp in enumerate(spans):
                sub_r = s_idx // per_row
                sub_c = s_idx % per_row
                bx = 34 + sub_c * (box_w + box_gap)
                by = y + 32 + sub_r * 46
                lo_b = "[" if sp.get("include_lo", True) else "("
                hi_b = "]" if sp.get("include_hi", True) else ")"
                lines.append(
                    f'<rect x="{bx}" y="{by}" width="{box_w}" height="38" rx="5" '
                    f'fill="#eff6ff" stroke="#3b82f6" stroke-width="1.2"/>'
                )
                lines.append(
                    f'<text x="{bx + 8}" y="{by + 16}" fill="#1e3a8a" font-size="11" font-weight="600">'
                    f'<title>{html.escape(sp["instance_id"])} / {html.escape(sp["interface_id"])}</title>'
                    f'{html.escape(record.instance_labels.get(sp["instance_id"], sp["instance_id"]))}</text>'
                )
                lines.append(
                    f'<text x="{bx + 8}" y="{by + 31}" fill="#334155" font-size="10">'
                    f'{lo_b}{sp["f_lo_hz"]/1e6:.2f}–{sp["f_hi_hz"]/1e6:.2f}{hi_b} MHz</text>'
                )
        else:
            lines.append(
                f'<text x="34" y="{y + 52}" fill="#dc2626" font-size="11">No owned primary spans</text>'
            )

    fy = cur_y + 4
    p_txt = (
        f"Chassis Power Scopes: {len(record.power_summaries)} | "
        f"Governing Rows: {len(record.governing_rows)} | "
        f"Diagnostic Rows: {len(record.diagnostic_rows)}"
    )
    lines.append(f'<text x="24" y="{fy + 16}" fill="#334155" font-size="11">{html.escape(p_txt)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)
