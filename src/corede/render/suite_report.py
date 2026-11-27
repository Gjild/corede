"""Self-contained offline HTML executive review report for SystemSuite.

Zero NiceGUI imports and zero external CDN dependencies.
"""

from __future__ import annotations

import html
from pathlib import Path

from corede.engine.compliance import ComplianceStatus
from corede.engine.suite_eval import SuiteComplianceRow, SuiteEvaluationRecord
from corede.render.suite_diagram import render_suite_svg


def _badge(status: ComplianceStatus) -> str:
    cls = {
        ComplianceStatus.PASS: "badge-pass",
        ComplianceStatus.FAIL: "badge-fail",
        ComplianceStatus.INVALID: "badge-fail",
        ComplianceStatus.PROVISIONAL_ESTIMATED: "badge-warn",
        ComplianceStatus.PROVISIONAL_EXTRAPOLATED: "badge-warn",
        ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE: "badge-warn",
        ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH: "badge-warn",
        ComplianceStatus.UNEVALUATED: "badge-neutral",
        ComplianceStatus.NOT_APPLICABLE: "badge-neutral",
    }.get(status, "badge-neutral")
    return f'<span class="badge {cls}">{html.escape(status.value)}</span>'


def _fmt_row_table(rows: list[SuiteComplianceRow]) -> str:
    if not rows:
        return "<p class='muted'>None.</p>"
    trs: list[str] = []
    for r in rows:
        val_s = f"{r.value:.4g} {r.unit or ''}".strip() if r.value is not None else "n/a"
        lim_s = f"{r.limit:.4g} {r.unit or ''}".strip() if r.limit is not None else "n/a"
        mgn_s = f"{r.signed_margin:+.4g}" if r.signed_margin is not None else "n/a"
        coord_s = (
            f"{r.limiting_freq_hz / 1e6:.6f} MHz"
            if r.limiting_freq_hz is not None
            else (r.limiting_condition_id or "—")
        )
        if r.limiting_temp_c is not None:
            coord_s += f" @ {r.limiting_temp_c:+.1f} C"
        trs.append(
            f"<tr>"
            f"<td><code>{html.escape(r.row_id)}</code></td>"
            f"<td>{html.escape(r.method)}</td>"
            f"<td>{html.escape(r.scope_label)}</td>"
            f"<td>{_badge(r.status)}</td>"
            f"<td>{html.escape(val_s)}</td>"
            f"<td>{html.escape(lim_s)}</td>"
            f"<td>{html.escape(mgn_s)}</td>"
            f"<td>{html.escape(coord_s)}</td>"
            f"<td>{html.escape(r.qualification)}</td>"
            f"<td>{html.escape(r.reason)}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Requirement / Scope ID</th><th>Method</th><th>Label</th><th>Status</th>"
        "<th>Value</th><th>Limit</th><th>Margin</th><th>Limiting Coord</th>"
        "<th>Basis</th><th>Notes / Open Reason</th>"
        "</tr></thead><tbody>"
        + "\n".join(trs)
        + "</tbody></table>"
    )


def generate_suite_report(
    record: SuiteEvaluationRecord,
    *,
    output_path: Path | str | None = None,
    stale_notice: str | None = None,
) -> str:
    """Render a standalone print-ready HTML review package strictly from ``record``."""
    svg_html = render_suite_svg(record)

    seam_rows = ""
    if record.seam_summaries:
        s_trs_full = []
        for s in record.seam_summaries:
            v_str = f"{s.value:.4g}" if s.value is not None else "n/a"
            l_str = f"{s.limit:.4g}" if s.limit is not None else "n/a"
            s_trs_full.append(
                f"<tr><td><code>{html.escape(s.requirement_id)}</code></td>"
                f"<td>{html.escape(s.service_id)}</td>"
                f"<td>{s.seam_freq_hz / 1e6:.6f} MHz</td>"
                f"<td>{html.escape(s.from_instance_id)}/{html.escape(s.from_interface_id)}</td>"
                f"<td>{html.escape(s.to_instance_id)}/{html.escape(s.to_interface_id)}</td>"
                f"<td>{_badge(s.status)}</td>"
                f"<td>{html.escape(v_str)}</td>"
                f"<td>{html.escape(l_str)}</td>"
                f"<td>{html.escape(s.reason)}</td></tr>"
            )
        seam_rows = (
            "<table><thead><tr><th>Requirement</th><th>Service</th><th>Seam</th>"
            "<th>From Route</th><th>To Route</th><th>Status</th><th>Value</th><th>Limit</th><th>Reason</th>"
            "</tr></thead><tbody>" + "\n".join(s_trs_full) + "</tbody></table>"
        )
    else:
        seam_rows = "<p class='muted'>No static handoff seams recorded.</p>"

    power_rows = ""
    if record.power_summaries:
        p_trs = []
        for p in record.power_summaries:
            lo_s = f"{p.lower_bound_w:.3f} W" if p.lower_bound_w is not None else "n/a"
            hi_s = f"{p.upper_bound_w:.3f} W" if p.upper_bound_w is not None else "n/a"
            nom_s = f"{p.nominal_estimate_w:.3f} W" if p.nominal_estimate_w is not None else "n/a"
            p_trs.append(
                f"<tr><td>{html.escape(p.case_id)}</td><td>{html.escape(p.condition_id)}</td>"
                f"<td>{html.escape(p.boundary_id)}</td><td>{_badge(p.status)}</td>"
                f"<td>{html.escape(lo_s)}</td><td>{html.escape(hi_s)}</td><td>{html.escape(nom_s)}</td>"
                f"<td>{p.limit_w:.3f} W</td><td>{html.escape(p.reason)}</td></tr>"
            )
        power_rows = (
            "<table><thead><tr><th>Case</th><th>Condition</th><th>Boundary</th><th>Status</th>"
            "<th>Lower Bound</th><th>Upper Bound</th><th>Nominal Est</th><th>Limit</th><th>Reason</th>"
            "</tr></thead><tbody>" + "\n".join(p_trs) + "</tbody></table>"
        )
    else:
        power_rows = "<p class='muted'>No chassis power scopes evaluated.</p>"

    stale_banner = (
        f'<div class="callout-warn"><strong>Stale Export Notice:</strong> {html.escape(stale_notice)}</div>'
        if stale_notice
        else ""
    )
    q_html = (
        f"<p><strong>Engineering Question:</strong> {html.escape(record.engineering_question)}</p>"
        if record.engineering_question
        else ""
    )

    member_refs = "".join(
        f"<li><code>{html.escape(iid)}</code>: {', '.join(html.escape(e) for e in eids)}</li>"
        for iid, eids in record.member_eval_ids.items()
    )

    cond_trs = []
    for k, vals in sorted(record.effective_member_inputs.items()):
        if k == "__extra_eval_coords__":
            continue
        rbw_s = f"{vals['rbw_hz'] / 1e3:.3g} kHz" if vals.get("rbw_hz") is not None else "unset"
        rtbw_s = f"{vals['rtbw_hz'] / 1e6:.3g} MHz" if vals.get("rtbw_hz") is not None else "unset"
        snr_s = f"{vals['snr_min_db']} dB" if vals.get("snr_min_db") is not None else "unset"
        lin_s = str(vals.get("linearity_mode") or "unset")
        tc_s = ", ".join(str(t) for t in (vals.get("temp_corners_c") or [])) or "none"
        pl_s = f"native={vals.get('native_plane_id', '?')} -> req={vals.get('required_plane_id', '?')}"
        cond_trs.append(
            f"<tr><td><code>{html.escape(k)}</code></td>"
            f"<td>{html.escape(str(vals.get('case_id', '—')))}</td>"
            f"<td>{html.escape(pl_s)}</td>"
            f"<td>{html.escape(rbw_s)} / {html.escape(rtbw_s)} / {html.escape(snr_s)}</td>"
            f"<td>{html.escape(lin_s)}</td>"
            f"<td>{html.escape(tc_s)}</td>"
            f"<td>{html.escape(str(vals.get('rf_state_name') or 'base'))}</td>"
            f"<td>{html.escape(str(vals.get('source_mode', '?')))} / {html.escape(str(vals.get('noise_mode', '?')))}</td></tr>"
        )
    cond_table = (
        "<table><thead><tr><th>Service : Instance</th><th>Case</th><th>Physical Planes</th>"
        "<th>RBW / RTBW / SNR</th><th>Linearity</th><th>Corners (C)</th><th>RF State</th><th>Source / Noise</th>"
        "</tr></thead><tbody>" + "\n".join(cond_trs) + "</tbody></table>"
        if cond_trs
        else "<p class='muted'>No member evaluations recorded.</p>"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Corede SystemSuite Review — {html.escape(record.suite_name)}</title>
<style>
  @page {{ size: letter landscape; margin: 10mm; }}
  @media print {{
    body {{ background: #fff !important; font-size: 8.5pt; padding: 0 !important; }}
    .section {{ box-shadow: none !important; border: 1px solid #cbd5e1 !important; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 20px; line-height: 1.45; }}
  .container {{ max-width: 1360px; margin: 0 auto; }}
  .banner {{ background: #0f172a; color: #f8fafc; padding: 16px 22px; border-radius: 8px; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; }}
  .banner h1 {{ margin: 0; font-size: 20px; }}
  .meta {{ font-size: 12px; color: #cbd5e1; text-align: right; }}
  .section {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; margin-bottom: 14px; }}
  .section h2 {{ margin: 0 0 10px 0; font-size: 15px; border-bottom: 2px solid #e2e8f0; padding-bottom: 5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 5px 8px; text-align: left; overflow-wrap: anywhere; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700; }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  .badge-warn {{ background: #fef3c7; color: #92400e; }}
  .badge-neutral {{ background: #e2e8f0; color: #334155; }}
  .callout-warn {{ background: #fffbeb; border: 1px solid #f59e0b; border-radius: 6px; padding: 8px 12px; margin-bottom: 12px; font-size: 12px; color: #78350f; }}
  .muted {{ color: #64748b; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
  <div class="banner">
    <div>
      <h1>SystemSuite Review — {html.escape(record.suite_name)}</h1>
      <div>Verdict: {_badge(record.overall_status)} &nbsp; Cases: {html.escape(', '.join(record.evaluated_case_ids))}</div>
    </div>
    <div class="meta">
      <div>Suite Run ID: <code>{html.escape(record.suite_run_id)}</code></div>
      <div>Authoring Snapshot: <code>{html.escape(record.authoring_checkpoint)}</code></div>
      <div>Solver: <code>{html.escape(record.solver_code_revision)}</code></div>
    </div>
  </div>
  {stale_banner}
  <div class="section">
    <h2>1. Decision Context &amp; Architecture</h2>
    {q_html}
    {svg_html}
  </div>
  <div class="section">
    <h2>2. Governing Requirements Matrix</h2>
    {_fmt_row_table(record.governing_rows)}
  </div>
  <div class="section">
    <h2>3. Static Handoff Seams</h2>
    {seam_rows}
  </div>
  <div class="section">
    <h2>4. Steady-State Chassis Power</h2>
    {power_rows}
  </div>
  <div class="section">
    <h2>5. Resolved Member Conditions &amp; Physical Planes</h2>
    {cond_table}
  </div>
  <div class="section">
    <h2>6. Diagnostic &amp; Exploratory Rows</h2>
    {_fmt_row_table(record.diagnostic_rows + record.exploratory_rows)}
  </div>
  <div class="section">
    <h2>7. Member Evaluation References</h2>
    <ul>{member_refs or '<li class="muted">None.</li>'}</ul>
  </div>
</div>
</body>
</html>"""

    if output_path is not None:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html_doc, encoding="utf-8")
    return html_doc
