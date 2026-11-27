"""Deterministic pure-Python SVG architecture diagram for SystemSuite.

Zero NiceGUI imports.
"""

from __future__ import annotations

import html

from corede.engine.compliance import ComplianceStatus
from corede.engine.suite_eval import SuiteEvaluationRecord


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
    n_rows = max(1, len(services))
    width = 920
    row_h = 96
    height = 110 + n_rows * row_h + 60
    fill_ov, stroke_ov = _status_color(record.overall_status)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family:system-ui,sans-serif;background:#ffffff;">',
        f'<rect x="12" y="12" width="{width - 24}" height="52" rx="8" fill="#0f172a"/>',
        f'<text x="28" y="36" fill="#f8fafc" font-size="15" font-weight="700">'
        f'{html.escape(record.suite_name)} ({html.escape(record.suite_id)})</text>',
        f'<text x="28" y="54" fill="#cbd5e1" font-size="11">'
        f'Run ID: {html.escape(record.suite_run_id[:12])} | Checkpoint: {html.escape(record.authoring_checkpoint[:12])}</text>',
        f'<rect x="{width - 180}" y="22" width="150" height="30" rx="6" fill="{fill_ov}" stroke="{stroke_ov}" stroke-width="1.5"/>',
        f'<text x="{width - 105}" y="42" text-anchor="middle" fill="#0f172a" font-size="12" font-weight="700">'
        f'{html.escape(record.overall_status.value)}</text>',
    ]

    for idx, rt in enumerate(services):
        y = 82 + idx * row_h
        lines.append(
            f'<rect x="20" y="{y}" width="{width - 40}" height="{row_h - 14}" rx="6" '
            f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="34" y="{y + 22}" fill="#0f172a" font-size="13" font-weight="700">'
            f'Service: {html.escape(rt.service_id)} (Case: {html.escape(rt.case_id)})</text>'
        )
        spans = rt.selected_spans
        if spans:
            box_w = min(220, max(120, int((width - 100) / max(1, len(spans)))))
            for s_idx, sp in enumerate(spans[:4]):
                bx = 34 + s_idx * (box_w + 16)
                by = y + 32
                lines.append(
                    f'<rect x="{bx}" y="{by}" width="{box_w}" height="38" rx="5" '
                    f'fill="#eff6ff" stroke="#3b82f6" stroke-width="1.2"/>'
                )
                lines.append(
                    f'<text x="{bx + 8}" y="{by + 16}" fill="#1e3a8a" font-size="11" font-weight="600">'
                    f'{html.escape(sp["instance_id"])} / {html.escape(sp["interface_id"])}</text>'
                )
                lines.append(
                    f'<text x="{bx + 8}" y="{by + 31}" fill="#334155" font-size="10">'
                    f'{sp["f_lo_hz"]/1e6:.2f}–{sp["f_hi_hz"]/1e6:.2f} MHz</text>'
                )
        else:
            lines.append(
                f'<text x="34" y="{y + 52}" fill="#dc2626" font-size="11">No owned primary spans</text>'
            )

        if rt.uncovered_spans:
            lines.append(
                f'<text x="{width - 210}" y="{y + 22}" fill="#dc2626" font-size="11" font-weight="600">'
                f'Uncovered gaps: {len(rt.uncovered_spans)}</text>'
            )
        elif rt.seams:
            lines.append(
                f'<text x="{width - 210}" y="{y + 22}" fill="#0369a1" font-size="11" font-weight="600">'
                f'Physical seams: {len(rt.seams)}</text>'
            )

    # Power summary footer
    fy = 82 + n_rows * row_h + 6
    p_txt = (
        f"Chassis Power Scopes: {len(record.power_summaries)} | "
        f"Governing Rows: {len(record.governing_rows)} | "
        f"Diagnostic Rows: {len(record.diagnostic_rows)}"
    )
    lines.append(f'<text x="24" y="{fy + 22}" fill="#334155" font-size="11">{html.escape(p_txt)}</text>')
    lines.append("</svg>")
    return "\n".join(lines)
