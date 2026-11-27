"""Plotly figures for SystemSuite sampled metrics and chassis power (uirevision='constant').

Zero NiceGUI imports.
"""

from __future__ import annotations

from typing import Literal

import plotly.graph_objects as go

from corede.engine.suite_eval import SuiteEvaluationRecord, SuiteRoutingSummary


def _has_routing_break_between(rt: SuiteRoutingSummary | None, f_lo: float, f_hi: float) -> bool:
    """Return True if an uncovered/unresolved span or service gap lies between f_lo and f_hi."""
    if rt is None:
        return False
    lo, hi = (f_lo, f_hi) if f_lo <= f_hi else (f_hi, f_lo)
    for atom in (*rt.uncovered_spans, *rt.unresolved_spans):
        u_lo = float(atom["f_lo_hz"])
        u_hi = float(atom["f_hi_hz"])
        if u_lo == u_hi:
            if lo < u_lo < hi:
                return True
        elif u_lo < hi and u_hi > lo:
            return True
    if rt.normalized_union_hz:
        in_same_union = any(u_lo <= lo and hi <= u_hi for u_lo, u_hi in rt.normalized_union_hz)
        if not in_same_union:
            return True
    return False


def plot_suite_sampled_metric(
    record: SuiteEvaluationRecord,
    service_id: str,
    metric: Literal["MDS", "SFDR3"],
    *,
    temp_c: float | None = None,
    requirement_id: str | None = None,
    include_unmapped_native: bool = False,
    show_limits: bool = True,
) -> go.Figure:
    """Plot native evaluated coordinates for a service metric, breaking at gaps and route changes."""
    fig = go.Figure()
    traces = [
        t
        for t in record.sample_traces
        if t.service_id == service_id
        and t.metric == metric
        and (temp_c is None or t.temp_c == temp_c)
        and (requirement_id is None or t.requirement_id == requirement_id)
    ]
    rt = record.routing_by_service.get(service_id)
    all_rows = [*record.governing_rows, *record.diagnostic_rows, *record.exploratory_rows]
    req_labels = {r.parent_requirement_id: r.scope_label for r in all_rows}
    distinct_reqs = {t.requirement_id for t in traces}
    multi_req = len(distinct_reqs) > 1

    colors = ["#2563eb", "#0f766e", "#7c3aed", "#d97706", "#0284c7"]
    total_admissible = 0
    invalid_x: list[float] = []
    invalid_y: list[float] = []
    invalid_hover: list[str] = []
    unmapped_x: list[float] = []
    unmapped_y: list[float] = []
    unmapped_hover: list[str] = []
    reason_counts: dict[str, int] = {}

    for t_idx, tr in enumerate(traces):
        x_vals: list[float | None] = []
        y_vals: list[float | None] = []
        hover_txt: list[str] = []
        prev_route: tuple[str | None, str | None] | None = None
        prev_freq_hz: float | None = None
        had_break = False

        for pt in tr.points:
            cur_route = (pt.instance_id, pt.interface_id)
            if pt.status == "invalid" and pt.value is not None and pt.plane_mapped:
                invalid_x.append(pt.freq_hz / 1e6)
                invalid_y.append(pt.value)
                invalid_hover.append(
                    f"INVALID: {pt.instance_id}/{pt.interface_id} @ {tr.temp_c:+.0f} C — {pt.reason}"
                )
                reason_counts["invalid"] = reason_counts.get("invalid", 0) + 1
                had_break = True
                continue
            if not pt.plane_mapped:
                reason_counts["unmapped_plane"] = reason_counts.get("unmapped_plane", 0) + 1
                if include_unmapped_native and pt.value is not None:
                    unmapped_x.append(pt.freq_hz / 1e6)
                    unmapped_y.append(pt.value)
                    unmapped_hover.append(
                        f"Native (unmapped): {pt.instance_id}/{pt.interface_id} @ {tr.temp_c:+.0f} C — {pt.reason}"
                    )
                had_break = True
                continue

            usable = pt.value is not None and pt.status == "admissible"
            if usable:
                need_break = had_break or (prev_route is not None and cur_route != prev_route)
                if not need_break and prev_freq_hz is not None:
                    need_break = _has_routing_break_between(rt, prev_freq_hz, pt.freq_hz)
                if need_break and x_vals and x_vals[-1] is not None:
                    x_vals.append(None)
                    y_vals.append(None)
                    hover_txt.append("")
                x_vals.append(pt.freq_hz / 1e6)
                y_vals.append(pt.value)
                hover_txt.append(f"{pt.instance_id}/{pt.interface_id} ({pt.status})")
                prev_route = cur_route
                prev_freq_hz = pt.freq_hz
                had_break = False
                total_admissible += 1
            else:
                key = pt.status or "open"
                reason_counts[key] = reason_counts.get(key, 0) + 1
                had_break = True

        req_prefix = f"{req_labels.get(tr.requirement_id, tr.requirement_id)} · " if multi_req else ""
        if any(x is not None for x in x_vals):
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    name=f"{req_prefix}{metric} @ {tr.temp_c:+.0f} C",
                    line={"color": colors[t_idx % len(colors)], "width": 2},
                    text=hover_txt,
                    connectgaps=False,
                )
            )

    if invalid_x:
        fig.add_trace(
            go.Scatter(
                x=invalid_x,
                y=invalid_y,
                mode="markers",
                name="Physically Invalid",
                marker={"symbol": "x", "size": 10, "color": "#dc2626", "line": {"width": 2}},
                text=invalid_hover,
                hoverinfo="x+y+text",
            )
        )

    if unmapped_x:
        fig.add_trace(
            go.Scatter(
                x=unmapped_x,
                y=unmapped_y,
                mode="markers",
                name="Native Plane (Unmapped — Non-Governing)",
                marker={"symbol": "circle-open", "size": 8, "color": "#64748b", "line": {"width": 1.5}},
                text=unmapped_hover,
                hoverinfo="x+y+text",
            )
        )

    # Plot both sides of checked seams explicitly without adding interpolated samples
    seams = [
        s
        for s in record.seam_summaries
        if s.service_id == service_id
        and s.metric == metric
        and (requirement_id is None or s.requirement_id == requirement_id)
        and (temp_c is None or s.limiting_temp_c == temp_c)
    ]
    from_seams = [s for s in seams if s.from_value is not None]
    to_seams = [s for s in seams if s.to_value is not None]
    if from_seams:
        fig.add_trace(
            go.Scatter(
                x=[s.seam_freq_hz / 1e6 for s in from_seams],
                y=[s.from_value for s in from_seams],
                mode="markers",
                name="Seam (From)",
                marker={"symbol": "triangle-left", "size": 10, "color": "#dc2626"},
                text=[
                    f"{s.from_instance_id}/{s.from_interface_id} ({s.limiting_temp_c} C)"
                    for s in from_seams
                ],
            )
        )
    if to_seams:
        fig.add_trace(
            go.Scatter(
                x=[s.seam_freq_hz / 1e6 for s in to_seams],
                y=[s.to_value for s in to_seams],
                mode="markers",
                name="Seam (To)",
                marker={"symbol": "triangle-right", "size": 10, "color": "#16a34a"},
                text=[
                    f"{s.to_instance_id}/{s.to_interface_id} ({s.limiting_temp_c} C)"
                    for s in to_seams
                ],
            )
        )

    unit = traces[0].unit if traces else ("dBm" if metric == "MDS" else "dB")
    if show_limits and distinct_reqs:
        seen_limits: set[tuple[str, float]] = set()
        for r in all_rows:
            if (
                r.method == "sampled_target"
                and r.service_id == service_id
                and r.parent_requirement_id in distinct_reqs
                and r.limit is not None
            ):
                key = (r.parent_requirement_id, float(r.limit))
                if key in seen_limits:
                    continue
                seen_limits.add(key)
                fig.add_hline(
                    y=float(r.limit),
                    line_dash="dot",
                    line_color="#64748b",
                    annotation_text=f"Limit: {r.scope_label} ({r.limit:g} {unit})",
                    annotation_position="top left",
                )

    if total_admissible == 0 and not invalid_x and not unmapped_x:
        summary_bits = [f"{k}: {v}" for k, v in sorted(reason_counts.items())]
        msg = "No admissible mapped samples" + (f" ({', '.join(summary_bits)})" if summary_bits else "")
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 12, "color": "#64748b"},
        )

    fig.update_layout(
        title=f"{service_id} — {metric} ({unit})",
        xaxis_title="Frequency (MHz)",
        yaxis_title=f"{metric} ({unit})",
        uirevision="constant",
        template="plotly_white",
        margin={"l": 50, "r": 20, "t": 45, "b": 45},
    )
    return fig


def plot_suite_chassis_power(record: SuiteEvaluationRecord) -> go.Figure:
    """Plot chassis power lower/upper bounds, nominal estimates, and limits per condition."""
    fig = go.Figure()
    if record.power_summaries:
        key_counts: dict[tuple[str, str], int] = {}
        for p in record.power_summaries:
            key_counts[(p.case_id, p.condition_id)] = key_counts.get((p.case_id, p.condition_id), 0) + 1
        multi_req = len({p.requirement_id for p in record.power_summaries}) > 1 or any(
            c > 1 for c in key_counts.values()
        )
        labels = [
            f"{p.requirement_id} · {p.case_id}:{p.condition_id}" if multi_req else f"{p.case_id}:{p.condition_id}"
            for p in record.power_summaries
        ]

        lo_hover = [
            (
                f"{p.lower_bound_w:.3f} W ({p.value_kind})"
                if p.lower_bound_w is not None
                else "Lower bound unavailable"
            )
            for p in record.power_summaries
        ]
        hi_hover = [
            (
                f"{p.upper_bound_w:.3f} W ({'declared zero draw' if p.zero_draw_declared else p.value_kind})"
                if p.upper_bound_w is not None
                else (
                    "Upper bound CONFLICT"
                    if p.has_conflict
                    else (
                        f"Upper bound UNKNOWN (missing: {', '.join(p.missing_upper_owners)})"
                        if p.missing_upper_owners
                        else "Upper bound UNKNOWN"
                    )
                )
            )
            for p in record.power_summaries
        ]
        nom_hover = [
            (
                f"{p.nominal_estimate_w:.3f} W (nominal estimate)"
                if p.nominal_estimate_w is not None
                else "Nominal estimate unavailable"
            )
            for p in record.power_summaries
        ]

        fig.add_trace(
            go.Bar(
                name="Lower Bound / Subtotal (W)",
                x=labels,
                y=[p.lower_bound_w for p in record.power_summaries],
                marker_color="#3b82f6",
                text=lo_hover,
                hoverinfo="x+y+text",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Upper Bound (W)",
                x=labels,
                y=[p.upper_bound_w for p in record.power_summaries],
                marker_color="#f59e0b",
                text=hi_hover,
                hoverinfo="x+y+text",
            )
        )
        if any(p.nominal_estimate_w is not None for p in record.power_summaries):
            fig.add_trace(
                go.Scatter(
                    name="Nominal Estimate (W)",
                    x=labels,
                    y=[p.nominal_estimate_w for p in record.power_summaries],
                    mode="markers",
                    marker={"symbol": "diamond", "size": 10, "color": "#7c3aed"},
                    text=nom_hover,
                    hoverinfo="x+y+text",
                )
            )
        fig.add_trace(
            go.Scatter(
                name="Limit (W)",
                x=labels,
                y=[p.limit_w for p in record.power_summaries],
                mode="lines+markers",
                line={"color": "#dc2626", "dash": "dash", "width": 2},
            )
        )

        for idx, p in enumerate(record.power_summaries):
            if p.upper_bound_w is None:
                note = "CONFLICT" if p.has_conflict else "Upper: Unknown"
                y_anchor = p.lower_bound_w if p.lower_bound_w is not None else p.limit_w * 0.5
                fig.add_annotation(
                    x=labels[idx],
                    y=y_anchor,
                    text=note,
                    showarrow=True,
                    arrowhead=1,
                    ay=-24,
                    font={"size": 10, "color": "#b45309"},
                    bgcolor="#fffbeb",
                    bordercolor="#f59e0b",
                )

    fig.update_layout(
        title="Chassis Steady-State Power Bounds vs. Limit",
        xaxis_title="Requirement · Case : Condition" if (record.power_summaries and len({p.requirement_id for p in record.power_summaries}) > 1) else "Case : Condition",
        yaxis_title="Power (W)",
        barmode="group",
        uirevision="constant",
        template="plotly_white",
        margin={"l": 50, "r": 20, "t": 45, "b": 45},
    )
    return fig
