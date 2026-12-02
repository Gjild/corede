"""Self-contained offline HTML executive review report for SystemSuite.

Zero NiceGUI imports and zero external CDN dependencies.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from corede.engine.compliance import ComplianceStatus
from corede.engine.suite_eval import SuiteComplianceRow, SuiteEvaluationRecord
from corede.render.suite_diagram import render_suite_svg
from corede.render.suite_presentation import (
    evidence_origin_label,
    finding_value_label,
    frequency_mhz,
    governing_open_count,
    nominal_power_subtotal_label,
    render_frozen_brief,
    route_span_label,
    suite_path_label,
    suite_status_label,
    window_coverage_by_path,
)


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
    return f'<span class="badge {cls}" title="{status.value}">{html.escape(suite_status_label(status))}</span>'


def _fmt_row_table(record: SuiteEvaluationRecord, rows: list[SuiteComplianceRow]) -> str:
    if not rows:
        return "<p class='muted'>None.</p>"
    trs: list[str] = []
    for r in rows:
        val_s = finding_value_label(record, r)
        lim_s = f"{r.limit:.4g} {r.unit or ''}".strip() if r.limit is not None else "n/a"
        mgn_s = f"{r.signed_margin:+.4g}" if r.signed_margin is not None else "n/a"
        coord_s = (
            f"{frequency_mhz(r.limiting_freq_hz)} MHz"
            if r.limiting_freq_hz is not None
            else (r.limiting_condition_id or "—")
        )
        if r.limiting_temp_c is not None:
            coord_s += f" @ {r.limiting_temp_c:+.1f} C"
        notes = [r.reason]
        notes.extend(
            f"{gap['status'].capitalize()} · {route_span_label(gap)}"
            for gap in r.details.get("routing_gaps", [])
        )
        if routed := r.details.get("routed_spans"):
            notes.append("Allocated portions of required scope · " + ", ".join(route_span_label(span) for span in routed))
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
            f"<td>{'<br>'.join(map(html.escape, notes))}</td>"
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


def _fmt_interval_list(items: list[Any]) -> str:
    if not items:
        return "none"
    parts: list[str] = []
    for it in items:
        if isinstance(it, dict) and "f_lo_hz" in it and "f_hi_hz" in it:
            parts.append(route_span_label(it))
        elif isinstance(it, dict):
            f_lo = it.get("f_lo_hz", it.get("f_min_hz", 0.0))
            f_hi = it.get("f_hi_hz", it.get("f_max_hz", 0.0))
            parts.append(f"[{float(f_lo) / 1e6:g}, {float(f_hi) / 1e6:g}] MHz")
        elif isinstance(it, (tuple, list)) and len(it) >= 2:
            parts.append(f"[{float(it[0]) / 1e6:g}, {float(it[1]) / 1e6:g}] MHz")
        else:
            parts.append(str(it))
    return ", ".join(parts)


def _fmt_coverage_table(record: SuiteEvaluationRecord) -> str:
    if not record.routing_by_service:
        return "<p class='muted'>No service routing recorded.</p>"
    trs: list[str] = []
    for svc_id, rt in sorted(record.routing_by_service.items()):
        spans_s = ", ".join(
            f"{'[' if sp.get('include_lo', True) else '('}{float(sp.get('f_lo_hz', 0.0)) / 1e6:g}, "
            f"{float(sp.get('f_hi_hz', 0.0)) / 1e6:g}{']' if sp.get('include_hi', True) else ')'} MHz → "
            f"{sp.get('instance_id') or 'unowned'}/{sp.get('interface_id') or '-'}"
            for sp in rt.selected_spans
        ) or "none"
        gaps_s = _fmt_interval_list(list(rt.uncovered_spans))
        unres_s = _fmt_interval_list(list(rt.unresolved_spans))
        seams_s = ", ".join(
            f"{float(s.get('seam_freq_hz', 0.0) if isinstance(s, dict) else getattr(s, 'seam_freq_hz', 0.0)) / 1e6:g} MHz"
            for s in rt.seams
        ) or "none"
        trs.append(
            f"<tr>"
            f"<td><code>{html.escape(svc_id)}</code></td>"
            f"<td>{html.escape(spans_s)}</td>"
            f"<td>{html.escape(gaps_s)}</td>"
            f"<td>{html.escape(unres_s)}</td>"
            f"<td>{html.escape(seams_s)}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Service</th><th>Owned Spans (Endpoint Closure)</th><th>Uncovered Gaps</th>"
        "<th>Unresolved Spans</th><th>Physical Seams</th>"
        "</tr></thead><tbody>"
        + "\n".join(trs)
        + "</tbody></table>"
    )


def _fmt_window_support_table(record: SuiteEvaluationRecord) -> str:
    win_rows = [
        r for r in (*record.governing_rows, *record.diagnostic_rows, *record.exploratory_rows)
        if r.method in ("instantaneous_window", "window_support")
    ]
    if not win_rows:
        return "<p class='muted'>No instantaneous window support rows evaluated.</p>"
    trs: list[str] = []
    for r in win_rows:
        case = next((case for case in record.frozen_brief.cases if case.case_id == r.case_id), None) if record.frozen_brief else None
        conditions = {condition.condition_id: condition.label for condition in case.conditions} if case else {}
        lines = []
        if origins := evidence_origin_label(record, r.evidence_refs):
            lines.append(f"Window evidence · {origins}")
        lines.extend(
            " · ".join(filter(None, (conditions.get(cid, cid), suite_path_label(record, iid, ifid) if iid else None, *coverage)))
            for (cid, iid, ifid), coverage in window_coverage_by_path(r).items() if coverage
        )
        trs.append(
            f"<tr>"
            f"<td><code>{html.escape(r.row_id)}</code></td>"
            f"<td>{html.escape(r.service_id or '—')}</td>"
            f"<td>{_badge(r.status)}</td>"
            f"<td>{'<br>'.join(map(html.escape, lines or [r.reason]))}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Requirement</th><th>Service</th><th>Status</th><th>Per-Condition Window Support</th>"
        "</tr></thead><tbody>"
        + "\n".join(trs)
        + "</tbody></table>"
    )


def _fmt_power_owner_breakdown(record: SuiteEvaluationRecord) -> str:
    blocks: list[str] = []
    for p in record.power_summaries:
        flags: list[str] = []
        if subtotal := nominal_power_subtotal_label(p, record.instance_labels):
            flags.append(subtotal)
        if p.missing_upper_owners:
            flags.append(f"Missing upper bound owners: {', '.join(p.missing_upper_owners)}")
        if p.has_conflict:
            flags.append("Conflicting entries detected")
        if p.zero_draw_declared:
            flags.append("Zero-draw explicitly declared")
        if p.owner_breakdown:
            ob_trs = "".join(
                f"<tr><td>{html.escape(str(ob.get('label') or ''))} <code>{html.escape(str(ob.get('owner_id', '—')))}</code></td>"
                f"<td>{html.escape(str(ob.get('mode', '—')))}</td>"
                f"<td>{html.escape(str(ob.get('bound_kind', '—')))}</td>"
                f"<td>{html.escape(str(ob.get('lower_w', 'n/a')))}</td>"
                f"<td>{html.escape(str(ob.get('upper_w', 'n/a')))}</td>"
                f"<td>{html.escape(str(ob.get('nominal_w', 'n/a')))}</td></tr>"
                for ob in p.owner_breakdown
            )
            blocks.append(
                f"<div style='margin-top:8px;'><strong>{html.escape(p.case_id)} / {html.escape(p.condition_id)} / {html.escape(p.boundary_id)}</strong>"
                + (f" — <span class='muted'>{html.escape('; '.join(flags))}</span>" if flags else "")
                + "<table><thead><tr><th>Owner</th><th>Mode</th><th>Bound Kind</th><th>Lower (W)</th><th>Upper (W)</th><th>Nominal (W)</th></tr></thead>"
                + f"<tbody>{ob_trs}</tbody></table></div>"
            )
        elif flags:
            blocks.append(
                f"<p class='muted'><strong>{html.escape(p.case_id)}/{html.escape(p.condition_id)}:</strong> {html.escape('; '.join(flags))}</p>"
            )
    return "\n".join(blocks)


def _fmt_observation_ledger(record: SuiteEvaluationRecord) -> str:
    if not record.observation_ledger:
        return "<p class='muted'>No suite verification observations recorded.</p>"
    trs: list[str] = []
    for obs in record.observation_ledger:
        used = ", ".join(str(x) for x in (obs.get("used_by_rows") or [])) or "none"
        rej = str(obs.get("rejection_reason") or "—")
        reval = obs.get("revalidation_note")
        if reval:
            rej = f"{rej} | Revalidation: {reval}" if rej != "—" else f"Revalidation: {reval}"
        trs.append(
            f"<tr>"
            f"<td><code>{html.escape(str(obs.get('id', '')))}</code></td>"
            f"<td>{html.escape(str(obs.get('kind', '')))}</td>"
            f"<td>{html.escape(str(obs.get('origin', '')))}</td>"
            f"<td>{html.escape(str(obs.get('source_ref', '') or '—'))}</td>"
            f"<td>{html.escape(str(obs.get('scope_summary', '')))}</td>"
            f"<td>{html.escape(str(obs.get('freshness', '')))}</td>"
            f"<td>{html.escape(used)}</td>"
            f"<td>{html.escape(rej)}</td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Observation ID</th><th>Kind</th><th>Origin</th><th>Source Ref</th>"
        "<th>Effective Scope</th><th>Freshness</th><th>Used By Rows</th><th>Exclusion / Note</th>"
        "</tr></thead><tbody>"
        + "\n".join(trs)
        + "</tbody></table>"
    )


def _fmt_unmapped_clauses(record: SuiteEvaluationRecord) -> str:
    if not record.unmapped_brief_clauses:
        return ""
    trs: list[str] = []
    for cl in record.unmapped_brief_clauses:
        trs.append(
            f"<tr>"
            f"<td><code>{html.escape(str(cl.get('clause_id', '')))}</code></td>"
            f"<td>{html.escape(str(cl.get('source_ref') or '—'))}</td>"
            f"<td>{html.escape(str(cl.get('status') or 'unmapped'))}</td>"
            f"<td>{html.escape(str(cl.get('proposed_service_id') or '—'))}</td>"
            f"<td>{html.escape(str(cl.get('raw_text') or ''))}</td>"
            f"<td>{html.escape(str(cl.get('ambiguity_note') or '—'))}</td>"
            f"</tr>"
        )
    return (
        "<div class='callout-warn'>"
        f"<strong>Incomplete Brief Mapping:</strong> {len(record.unmapped_brief_clauses)} unmapped or unconfirmed "
        "specification clause(s) remain outside configured requirement checks."
        "<table><thead><tr>"
        "<th>Clause ID</th><th>Source Ref</th><th>Status</th><th>Service</th><th>Original Clause Text</th><th>Note</th>"
        "</tr></thead><tbody>"
        + "\n".join(trs)
        + "</tbody></table></div>"
    )


def generate_suite_report(
    record: SuiteEvaluationRecord,
    *,
    output_path: Path | str | None = None,
    stale_notice: str | None = None,
    decision_note: Any | None = None,
    comparison_summary: dict[str, Any] | None = None,
) -> str:
    """Render a standalone print-ready HTML review package strictly from ``record``."""
    svg_html = render_suite_svg(record)

    effective_stale = stale_notice
    if effective_stale is None and record.export_context is not None and record.export_context.is_stale:
        effective_stale = record.export_context.stale_reason or "Exported from a stale evaluation record."

    seam_rows = ""
    if record.seam_summaries:
        brief = record.frozen_brief
        planes = {plane.plane_id: plane.label for plane in brief.physical_planes} if brief else {}
        services = {service.service_id: service for service in brief.services} if brief else {}
        s_trs_full = []
        for s in record.seam_summaries:
            v_str = f"{s.value:.4g}" if s.value is not None else "n/a"
            l_str = f"{s.limit:.4g}" if s.limit is not None else "n/a"
            service = services.get(s.service_id)
            plane = planes.get(service.required_plane_id, service.required_plane_id) if service else "—"
            corner = f"{s.limiting_temp_c:+g} °C" if s.limiting_temp_c is not None else "—"
            unit = "dBm" if s.metric == "MDS" else "dB"
            side_cells = []
            for instance, interface, value in (
                (s.from_instance_id, s.from_interface_id, s.from_value),
                (s.to_instance_id, s.to_interface_id, s.to_value),
            ):
                reading = f"<br>{value:.3f} {unit}" if value is not None else ""
                path = html.escape(suite_path_label(record, instance, interface))
                side_cells.append(f'<td title="{html.escape(f"{instance} / {interface}")}">{path}{reading}</td>')
            reasons = [s.reason]
            for issue in s.pair_issues:
                reasons.extend(
                    f"{issue.temp_c:+g} °C · {side}: {reason}"
                    for side, reason in (("From", issue.from_reason), ("To", issue.to_reason)) if reason
                )
            s_trs_full.append(
                f"<tr><td><code>{html.escape(s.requirement_id)}</code></td>"
                f"<td>{html.escape(service.label if service else s.service_id)}</td>"
                f"<td>{frequency_mhz(s.seam_freq_hz)} MHz</td>"
                f"<td>{html.escape(plane)}<br>{corner}</td>"
                + "".join(side_cells) +
                f"<td>{_badge(s.status)}</td>"
                f"<td>{html.escape(v_str)}</td>"
                f"<td>{html.escape(l_str)}</td>"
                "<td>" + "<br>".join(html.escape(reason) for reason in reasons) + "</td></tr>"
            )
        seam_rows = (
            "<table><thead><tr><th>Requirement</th><th>Service</th><th>Seam</th><th>Plane / Corner</th>"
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
        ) + _fmt_power_owner_breakdown(record)
    else:
        power_rows = "<p class='muted'>No chassis power scopes evaluated.</p>"

    stale_banner = (
        f'<div class="callout-warn"><strong>Stale Export Notice:</strong> {html.escape(effective_stale)}</div>'
        if effective_stale
        else ""
    )
    question_label = "Frozen Engineering Question" if comparison_summary else "Engineering Question"
    q_html = (
        f"<p><strong>{question_label}:</strong> {html.escape(record.engineering_question)}</p>"
        if record.engineering_question
        else ""
    )

    decision_html = ""
    if decision_note is not None:
        lims = ", ".join(getattr(decision_note, "coverage_limitations", []) or []) or "none"
        decision_html = (
            '<div class="callout-info">'
            f"<strong>Recorded Trade Decision:</strong> <code>{html.escape(str(decision_note.decision))}</code>"
            + (f" (Decisive: {html.escape(str(decision_note.decisive_requirement))})" if getattr(decision_note, "decisive_requirement", None) else "")
            + f"<br/><strong>Rationale:</strong> {html.escape(str(decision_note.rationale))}"
            + f"<br/><strong>Coverage Limitations:</strong> {html.escape(lims)}"
            + (f"<br/><span class='muted'>Recorded: {html.escape(str(decision_note.recorded_at_iso))}</span>" if getattr(decision_note, "recorded_at_iso", None) else "")
            + "</div>"
        )
    if comparison_summary:
        decision_html += (
            f"<p class='muted'>Comparison Context: Frozen Brief <code>{html.escape(str(comparison_summary.get('frozen_brief_id', '')))}</code> · "
            f"Run A <code>{html.escape(str(comparison_summary.get('run_id_a', '')))}</code> vs "
            f"Run B <code>{html.escape(str(comparison_summary.get('run_id_b', '')))}</code></p>"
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
  .callout-info {{ background: #eff6ff; border: 1px solid #3b82f6; border-radius: 6px; padding: 8px 12px; margin-bottom: 12px; font-size: 12px; color: #1e3a8a; }}
  .muted {{ color: #64748b; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
  <div class="banner">
    <div>
      <h1>SystemSuite Review — {html.escape(record.suite_name)}</h1>
      <div>Verdict: {_badge(record.overall_status)} &nbsp; <strong>{governing_open_count(record)} open governing obligations</strong> &nbsp; Cases: {html.escape(', '.join(record.evaluated_case_ids))}</div>
    </div>
    <div class="meta">
      <div>Suite Run ID: <code>{html.escape(record.suite_run_id)}</code></div>
      <div>Authoring Snapshot: <code>{html.escape(record.authoring_checkpoint)}</code></div>
      <div>Solver: <code>{html.escape(record.solver_code_revision)}</code></div>
    </div>
  </div>
  {stale_banner}
  {_fmt_unmapped_clauses(record)}
  <section>
    <h2>Captured Brief</h2>
    {render_frozen_brief(record.frozen_brief)}
  </section>
  {decision_html}
  <div class="section">
    <h2>1. Decision Context &amp; Architecture</h2>
    {q_html}
    {svg_html}
  </div>
  <div class="section">
    <h2>2. Governing Requirements Matrix</h2>
    {_fmt_row_table(record, record.governing_rows)}
  </div>
  <div class="section">
    <h2>3. Exact Coverage &amp; Endpoint Ownership</h2>
    {_fmt_coverage_table(record)}
  </div>
  <div class="section">
    <h2>4. Per-Condition Window Support Summary</h2>
    {_fmt_window_support_table(record)}
  </div>
  <div class="section">
    <h2>5. Static Handoff Seams</h2>
    {seam_rows}
  </div>
  <div class="section">
    <h2>6. Steady-State Chassis Power &amp; Owner Breakdown</h2>
    {power_rows}
  </div>
  <div class="section">
    <h2>7. Evidence &amp; Observation Provenance Ledger</h2>
    {_fmt_observation_ledger(record)}
  </div>
  <div class="section">
    <h2>8. Resolved Member Conditions &amp; Physical Planes</h2>
    {cond_table}
  </div>
  <div class="section">
    <h2>9. Diagnostic &amp; Exploratory Rows</h2>
    {_fmt_row_table(record, record.diagnostic_rows + record.exploratory_rows)}
  </div>
  <div class="section">
    <h2>10. Member Evaluation References</h2>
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
