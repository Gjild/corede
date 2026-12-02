"""Plotly figures for SystemSuite sampled metrics and chassis power (uirevision='constant').

Zero NiceGUI imports.
"""

from __future__ import annotations

from typing import Literal

import plotly.graph_objects as go

from corede.engine.suite_eval import SuiteEvaluationRecord, SuiteRoutingSummary
from corede.render.suite_presentation import (
    WINDOW_BUCKETS,
    frequency_mhz,
    nominal_power_subtotal_label,
    suite_path_label,
    window_conditions,
)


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
    metric: Literal["MDS", "SFDR3", "NF_IEEE", "G_T", "IMAGE_REJECTION"],
    *,
    temp_c: float | None = None,
    requirement_id: str | None = None,
    include_unmapped_native: bool = False,
    include_exploratory: bool = False,
    show_limits: bool = True,
    log_freq: bool = False,
) -> go.Figure:
    """Plot native evaluated coordinates for a service metric, breaking at gaps and route changes."""
    fig = go.Figure()
    source_traces = (
        record.diagnostic_traces
        if metric in ("NF_IEEE", "G_T", "IMAGE_REJECTION")
        else record.sample_traces
    )
    traces = [
        t
        for t in source_traces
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
    total_exploratory = 0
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
        exp_x: list[float | None] = []
        exp_y: list[float | None] = []
        exp_hover: list[str] = []
        prev_route: tuple[str | None, str | None] | None = None
        prev_freq_hz: float | None = None
        had_break = False
        prev_exp_route: tuple[str | None, str | None] | None = None
        prev_exp_freq_hz: float | None = None
        had_exp_break = False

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
                had_exp_break = True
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
                had_exp_break = True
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
                had_exp_break = True
                total_admissible += 1
            else:
                key = pt.status or "open"
                reason_counts[key] = reason_counts.get(key, 0) + 1
                had_break = True
                if include_exploratory and pt.value is not None:
                    need_eb = had_exp_break or (prev_exp_route is not None and cur_route != prev_exp_route)
                    if not need_eb and prev_exp_freq_hz is not None:
                        need_eb = _has_routing_break_between(rt, prev_exp_freq_hz, pt.freq_hz)
                    if need_eb and exp_x and exp_x[-1] is not None:
                        exp_x.append(None)
                        exp_y.append(None)
                        exp_hover.append("")
                    exp_x.append(pt.freq_hz / 1e6)
                    exp_y.append(pt.value)
                    exp_hover.append(
                        f"Exploratory (excluded — {key}): {pt.instance_id}/{pt.interface_id} @ {tr.temp_c:+.0f} C"
                        + (f" — {pt.reason}" if pt.reason else "")
                    )
                    prev_exp_route = cur_route
                    prev_exp_freq_hz = pt.freq_hz
                    had_exp_break = False
                    total_exploratory += 1
                else:
                    had_exp_break = True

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
        if any(x is not None for x in exp_x):
            fig.add_trace(
                go.Scatter(
                    x=exp_x,
                    y=exp_y,
                    mode="lines+markers",
                    name=f"Exploratory (excluded) · {req_prefix}{metric} @ {tr.temp_c:+.0f} C",
                    line={"color": colors[t_idx % len(colors)], "width": 1.5, "dash": "dash"},
                    marker={"symbol": "circle-open", "size": 7},
                    opacity=0.65,
                    text=exp_hover,
                    hoverinfo="x+y+text",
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
                    annotation_position="top right" if metric == "MDS" else "bottom right",
                    annotation_bgcolor="rgba(255,255,255,0.90)",
                    annotation_borderpad=2,
                    annotation_font={"size": 10, "color": "#475569"},
                )

    if total_admissible == 0 and total_exploratory == 0 and not invalid_x and not unmapped_x:
        summary_bits = [f"{k}: {v}" for k, v in sorted(reason_counts.items())]
        detail_txt = "<br>".join(
            ", ".join(summary_bits[i : i + 2]) for i in range(0, len(summary_bits), 2)
        )
        msg = "No admissible mapped samples" + (f"<br>({detail_txt})" if detail_txt else "")
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            align="center",
            font={"size": 11, "color": "#64748b"},
        )
        if rt is not None and rt.normalized_union_hz:
            span_lo_mhz = min(lo for lo, _ in rt.normalized_union_hz) / 1e6
            span_hi_mhz = max(hi for _, hi in rt.normalized_union_hz) / 1e6
            if span_hi_mhz > span_lo_mhz:
                fig.update_xaxes(range=[span_lo_mhz, span_hi_mhz])

    svc_label = service_id
    if record.frozen_brief is not None:
        svc_label = next(
            (s.label for s in record.frozen_brief.services if s.service_id == service_id),
            service_id,
        )

    metric_display = {
        "MDS": "MDS",
        "SFDR3": "SFDR3",
        "NF_IEEE": "NF (IEEE)",
        "G_T": "Transducer Gain (G_T)",
    }.get(metric, metric)
    fig.update_layout(
        title={"text": f"{svc_label} — {metric_display} ({unit})", "x": 0.01, "xanchor": "left"},
        xaxis_title="Frequency (MHz)" + (" [log]" if log_freq else ""),
        xaxis_type="log" if log_freq else "linear",
        yaxis_title=f"{metric_display} ({unit})",
        uirevision="constant",
        template="plotly_white",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        margin={"l": 55, "r": 24, "t": 50, "b": 95},
    )
    return fig


def plot_suite_chassis_power(record: SuiteEvaluationRecord) -> go.Figure:
    """Plot chassis power lower/upper bounds, nominal estimates, and limits per condition."""
    fig = go.Figure()
    if record.power_summaries:
        case_labels: dict[str, str] = {}
        cond_labels: dict[tuple[str, str], str] = {}
        req_labels: dict[str, str] = {}
        if record.frozen_brief is not None:
            for c in record.frozen_brief.cases:
                case_labels[c.case_id] = c.label
                for cond in c.conditions:
                    cond_labels[(c.case_id, cond.condition_id)] = cond.label
            for rq in record.frozen_brief.requirements:
                req_labels[rq.requirement_id] = rq.description or rq.requirement_id

        key_counts: dict[tuple[str, str], int] = {}
        for p in record.power_summaries:
            key_counts[(p.case_id, p.condition_id)] = key_counts.get((p.case_id, p.condition_id), 0) + 1
        multi_req = len({p.requirement_id for p in record.power_summaries}) > 1 or any(
            c > 1 for c in key_counts.values()
        )
        labels = []
        for p in record.power_summaries:
            c_lbl = case_labels.get(p.case_id, p.case_id)
            cd_lbl = cond_labels.get((p.case_id, p.condition_id), p.condition_id)
            base_lbl = f"{c_lbl} · {cd_lbl}"
            if multi_req:
                r_lbl = req_labels.get(p.requirement_id, p.requirement_id)
                labels.append(f"{r_lbl} · {base_lbl}")
            else:
                labels.append(base_lbl)

        def _human_vkind(vk: str) -> str:
            return vk.replace("_", " ")

        lo_hover = [
            (
                f"{p.lower_bound_w:.3f} W ({_human_vkind(p.value_kind)})"
                if p.lower_bound_w is not None
                else "Lower bound unavailable"
            )
            for p in record.power_summaries
        ]
        hi_hover = [
            (
                f"{p.upper_bound_w:.3f} W ({'declared zero draw' if p.zero_draw_declared else _human_vkind(p.value_kind)})"
                if p.upper_bound_w is not None
                else (
                    "Upper bound CONFLICT"
                    if p.has_conflict
                    else (
                        f"Upper bound UNKNOWN (missing: {', '.join(record.instance_labels.get(o, o) for o in p.missing_upper_owners)})"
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
                hovertext=lo_hover,
                hoverinfo="x+y+text",
                textposition="none",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Upper Bound (W)",
                x=labels,
                y=[p.upper_bound_w for p in record.power_summaries],
                marker_color="#f59e0b",
                hovertext=hi_hover,
                hoverinfo="x+y+text",
                textposition="none",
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
                    hovertext=nom_hover,
                    hoverinfo="x+y+text",
                )
            )
        if any(p.nominal_subtotal_w is not None for p in record.power_summaries):
            fig.add_trace(go.Scatter(
                name="Incomplete Nominal Subtotal (W)",
                x=labels,
                y=[p.nominal_subtotal_w for p in record.power_summaries],
                mode="markers",
                marker={"symbol": "diamond-open", "size": 11, "color": "#7c3aed"},
                hovertext=[nominal_power_subtotal_label(p, record.instance_labels) for p in record.power_summaries],
                hoverinfo="x+text",
            ))
        distinct_limits = sorted({float(p.limit_w) for p in record.power_summaries})
        if len(distinct_limits) == 1:
            fig.add_hline(
                y=distinct_limits[0],
                line_dash="dash",
                line_color="#dc2626",
                line_width=2,
                annotation_text=f"Limit: {distinct_limits[0]:g} W",
                annotation_position="top left",
                annotation_font={"size": 10, "color": "#dc2626"},
            )
            fig.add_trace(
                go.Scatter(
                    name="Limit (W)",
                    x=labels,
                    y=[p.limit_w for p in record.power_summaries],
                    mode="lines+markers",
                    line={"color": "#dc2626", "dash": "dash", "width": 2},
                    marker={"size": 6, "color": "#dc2626"},
                )
            )
        else:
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
                is_partial_sub = p.nominal_estimate_w is None and p.nominal_subtotal_w is not None
                ref_nom = p.nominal_estimate_w if p.nominal_estimate_w is not None else p.nominal_subtotal_w
                if ref_nom is not None and ref_nom > 0:
                    bar_lbl = (
                        "Incomplete Nominal Subtotal (Ref — Not Upper Bound)"
                        if is_partial_sub
                        else "Nominal DC Estimate (Ref — Not Upper Bound)"
                    )
                    fig.add_trace(
                        go.Bar(
                            name=bar_lbl if idx == 0 else ("Incomplete Nominal Subtotal" if is_partial_sub else "Nominal DC Estimate"),
                            x=[labels[idx]],
                            y=[ref_nom],
                            marker={"color": "rgba(124, 58, 237, 0.25)", "line": {"color": "#7c3aed", "width": 1.5}},
                            showlegend=(idx == 0),
                            hovertext=[
                                (
                                    f"Incomplete nominal subtotal: {ref_nom:.2f} W "
                                    "(missing/stale owner estimates; not an upper bound)"
                                )
                                if is_partial_sub
                                else (
                                    f"Nominal DC reference: {ref_nom:.2f} W "
                                    "(switch Origin in System → Power & Evidence to set Upper Bound)"
                                )
                            ],
                            hoverinfo="x+y+text",
                        )
                    )
                note = "CONFLICT" if p.has_conflict else (
                    (
                        f"Upper: Unknown (Subtotal ~{ref_nom:.1f} W)"
                        if is_partial_sub
                        else f"Upper: Unknown (Nom ~{ref_nom:.1f} W)"
                    )
                    if ref_nom is not None
                    else "Upper: Unknown (set in Power & Evidence)"
                )
                y_anchor = p.lower_bound_w if p.lower_bound_w is not None else (ref_nom if ref_nom is not None else p.limit_w * 0.4)
                fig.add_annotation(
                    x=labels[idx],
                    y=y_anchor,
                    text=note,
                    showarrow=True,
                    arrowhead=1,
                    ay=-26,
                    font={"size": 10, "color": "#92400e"},
                    bgcolor="#fffbeb",
                    bordercolor="#f59e0b",
                )

    fig.update_layout(
        title={"text": "Chassis Power Bounds vs. Limit", "x": 0.01, "xanchor": "left", "y": 0.96, "font": {"size": 14}},
        xaxis={
            "title": {
                "text": "Requirement · Case · Condition" if (record.power_summaries and len({p.requirement_id for p in record.power_summaries}) > 1) else "Case · Condition",
                "standoff": 22,
            },
            "tickfont": {"size": 10},
            "automargin": True,
        },
        yaxis={"title": "Power (W)", "rangemode": "tozero"},
        barmode="group",
        uirevision="constant",
        template="plotly_white",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.48,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        height=340,
        margin={"l": 54, "r": 24, "t": 54, "b": 148},
    )
    return fig


def plot_suite_coverage_layers(record: SuiteEvaluationRecord, service_id: str) -> go.Figure:
    """Render 3 frequency-aligned coverage tracks: Allocated Centers, Instantaneous Window, Sampled Performance."""
    fig = go.Figure()
    rt = record.routing_by_service.get(service_id)
    if rt is None:
        fig.add_annotation(
            text=f"No routing summary recorded for service '{service_id}'.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig.update_layout(template="plotly_white", uirevision="constant")
        return fig

    # Track 3 (top, y=3): Allocated Centers
    path_colors: dict[tuple[str, str], str] = {}
    palette = ("#2563eb", "#0f766e", "#9333ea", "#be123c", "#0369a1")
    for sp in rt.selected_spans:
        iid, ifid = sp["instance_id"], sp["interface_id"]
        path = (iid, ifid)
        first_span = path not in path_colors
        color = path_colors.setdefault(path, palette[len(path_colors) % len(palette)])
        path_label = suite_path_label(record, iid, ifid)
        if list(record.instance_labels.values()).count(record.instance_labels.get(iid, iid)) > 1:
            path_label += f" ({iid})"
        if list(record.interface_labels.values()).count(record.interface_labels.get(ifid, ifid)) > 1:
            path_label += f" · {ifid}"

        lo_m = float(sp["f_lo_hz"]) / 1e6
        hi_m = float(sp["f_hi_hz"]) / 1e6
        lo_b = "[" if sp.get("include_lo", True) else "("
        hi_b = "]" if sp.get("include_hi", True) else ")"
        fig.add_trace(
            go.Scatter(
                x=[lo_m, hi_m],
                y=[3.0, 3.0],
                mode="lines+markers",
                name=f"Allocated: {path_label}",
                showlegend=first_span,
                legendgroup=f"alloc_{iid}/{ifid}",
                line={"color": color, "width": 8},
                marker={
                    "symbol": ["circle" if sp.get(key, True) else "circle-open" for key in ("include_lo", "include_hi")],
                    "size": 7,
                    "color": color,
                },
                text=[
                    f"{path_label} {lo_b}{frequency_mhz(float(sp['f_lo_hz']))}–{frequency_mhz(float(sp['f_hi_hz']))}{hi_b} MHz",
                    f"{path_label} {lo_b}{frequency_mhz(float(sp['f_lo_hz']))}–{frequency_mhz(float(sp['f_hi_hz']))}{hi_b} MHz",
                ],
                hoverinfo="x+text",
            )
        )
    for idx, ua in enumerate(rt.uncovered_spans):
        lo_m = float(ua["f_lo_hz"]) / 1e6
        hi_m = float(ua["f_hi_hz"]) / 1e6
        fig.add_trace(
            go.Scatter(
                x=[lo_m, hi_m] if lo_m < hi_m else [lo_m],
                y=[3.0, 3.0] if lo_m < hi_m else [3.0],
                mode="lines+markers" if lo_m < hi_m else "markers",
                name="Uncovered Gap" if idx == 0 else None,
                showlegend=(idx == 0),
                legendgroup="gap",
                line={"color": "#dc2626", "width": 8},
                marker={"symbol": "x", "size": 9, "color": "#dc2626"},
                text=[f"Gap: {lo_m:.3f}–{hi_m:.3f} MHz ({ua.get('reason', '')})"] * (2 if lo_m < hi_m else 1),
                hoverinfo="x+text",
            )
        )
    for idx, ura in enumerate(rt.unresolved_spans):
        lo_m = float(ura["f_lo_hz"]) / 1e6
        hi_m = float(ura["f_hi_hz"]) / 1e6
        fig.add_trace(
            go.Scatter(
                x=[lo_m, hi_m] if lo_m < hi_m else [lo_m],
                y=[3.0, 3.0] if lo_m < hi_m else [3.0],
                mode="lines+markers" if lo_m < hi_m else "markers",
                name="Unresolved Ownership" if idx == 0 else None,
                showlegend=(idx == 0),
                legendgroup="unres",
                line={"color": "#f59e0b", "width": 8},
                marker={"symbol": "diamond", "size": 8, "color": "#d97706"},
                text=[f"Unresolved: {lo_m:.3f}–{hi_m:.3f} MHz ({ura.get('reason', '')})"] * (2 if lo_m < hi_m else 1),
                hoverinfo="x+text",
            )
        )
    if rt.seams:
        fig.add_trace(
            go.Scatter(
                x=[float(sm["seam_freq_hz"]) / 1e6 for sm in rt.seams],
                y=[3.18 for _ in rt.seams],
                mode="markers",
                name="Physical Seam",
                marker={"symbol": "triangle-down", "size": 10, "color": "#0284c7"},
                text=[
                    f"Seam @ {frequency_mhz(float(sm['seam_freq_hz']))} MHz: "
                    f"{suite_path_label(record, sm['from_instance_id'], sm['from_interface_id'])} -> "
                    f"{suite_path_label(record, sm['to_instance_id'], sm['to_interface_id'])}"
                    for sm in rt.seams
                ],
                hoverinfo="x+text",
            )
        )

    # Track 2 (middle, y=2): Instantaneous Window Support
    all_rows = [*record.governing_rows, *record.diagnostic_rows, *record.exploratory_rows]
    win_row = next(
        (r for r in all_rows if r.method == "instantaneous_window" and r.service_id == service_id),
        None,
    )
    conditions = window_conditions(win_row) if win_row is not None else {}
    case = next((c for c in record.frozen_brief.cases if c.case_id == rt.case_id), None) if record.frozen_brief else None
    condition_labels = {c.condition_id: c.label for c in case.conditions} if case else {}
    shown: set[str] = set()
    for cid, coverage in conditions.items():
        for index, (bucket, label, color) in enumerate(WINDOW_BUCKETS):
            track = 2.0 + (index - 1.5) * 0.09
            path_rows = [
                (segment, path["instance_id"], path["interface_id"])
                for path in coverage.get("paths", []) for segment in path["segments"]
                if segment["status"] == bucket
            ] if "paths" in coverage else [
                ({"f_lo_hz": lo, "f_hi_hz": hi, "include_lo": True, "include_hi": True}, None, None)
                for lo, hi in coverage.get(bucket, [])
            ]
            for segment, instance_id, interface_id in path_rows:
                lo_hz, hi_hz = segment["f_lo_hz"], segment["f_hi_hz"]
                single = lo_hz == hi_hz
                coordinates = [lo_hz / 1e6] if single else [lo_hz / 1e6, hi_hz / 1e6]
                name = f"Window {label}"
                start = "[" if segment["include_lo"] else "("
                end = "]" if segment["include_hi"] else ")"
                scope = f"{frequency_mhz(lo_hz)} MHz point" if single else (
                    f"{start}{frequency_mhz(lo_hz)}, {frequency_mhz(hi_hz)}{end} MHz"
                )
                path_name = (
                    f" · {suite_path_label(record, instance_id, interface_id)}"
                    if instance_id else ""
                )
                fig.add_trace(go.Scatter(
                    x=coordinates,
                    y=[track] * len(coordinates),
                    mode="markers" if single else "lines+markers",
                    name=name,
                    showlegend=bucket not in shown,
                    legendgroup=f"win_{bucket}",
                    line={"color": color, "width": 6},
                    marker={
                        "size": 7, "color": color, "symbol": "diamond" if single else [
                            "circle" if segment[key] else "circle-open" for key in ("include_lo", "include_hi")
                        ],
                    },
                    text=[f"{name} · {condition_labels.get(cid, cid)}{path_name} · {scope}"] * len(coordinates),
                    hoverinfo="text",
                ))
                shown.add(bucket)
    if not shown:
        fig.add_annotation(
            x=sum(x[0] + x[1] for x in rt.normalized_union_hz) / (2e6 * len(rt.normalized_union_hz))
            if rt.normalized_union_hz else 0.0,
            y=2.0,
            text=win_row.reason if win_row is not None else "No centered instantaneous window configured",
            showarrow=False,
            font={"size": 11, "color": "#64748b"},
        )

    # Track 1 (bottom, y=1): Sampled Performance Coordinates
    svc_traces = [t for t in record.sample_traces if t.service_id == service_id]
    pts_by_status: dict[str, tuple[list[float], list[str]]] = {}
    for tr in svc_traces:
        for pt in tr.points:
            key = "admissible" if (pt.status == "admissible" and pt.plane_mapped) else (
                "invalid" if pt.status == "invalid" else ("unmapped_plane" if not pt.plane_mapped else "open")
            )
            xs, txts = pts_by_status.setdefault(key, ([], []))
            xs.append(pt.freq_hz / 1e6)
            txts.append(f"{tr.metric} @ {tr.temp_c:+.0f}C: {pt.status} ({pt.reason or 'ok'})")
    style_map = {
        "admissible": ("Sampled Admissible", "#16a34a", "circle"),
        "invalid": ("Sampled Invalid", "#dc2626", "x"),
        "unmapped_plane": ("Sampled Unmapped Plane", "#f59e0b", "triangle-up"),
        "open": ("Sampled Open/Missing", "#64748b", "circle-open"),
    }
    for key, (xs, txts) in pts_by_status.items():
        lbl, col, sym = style_map[key]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=[1.0 for _ in xs],
                mode="markers",
                name=lbl,
                marker={"symbol": sym, "size": 9, "color": col},
                text=txts,
                hoverinfo="x+text",
            )
        )

    service_label = next((svc.label for svc in record.frozen_brief.services if svc.service_id == service_id), service_id) if record.frozen_brief else service_id
    fig.update_layout(
        title=f"{service_label} — Frequency Coverage",
        xaxis_title="Frequency (MHz)",
        yaxis={
            "tickvals": [1.0, 2.0, 3.0],
            "ticktext": ["Sampled Evidence", "Window Support", "Allocated Centers"],
            "range": [0.5, 3.5],
        },
        uirevision="constant",
        template="plotly_white",
        margin={"l": 130, "r": 20, "t": 45, "b": 45},
        height=320,
    )
    return fig


def plot_suite_comparison_metric(
    record_a: SuiteEvaluationRecord,
    record_b: SuiteEvaluationRecord,
    service_id: str,
    metric: Literal["MDS", "SFDR3"],
    *,
    temp_c: float | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
) -> go.Figure:
    """Overlay Candidate A and Candidate B sampled traces and crossover seams on one frequency axis."""
    fig = go.Figure()
    name_a = label_a or record_a.suite_name or "Candidate A"
    name_b = label_b or record_b.suite_name or "Candidate B"
    unit = "dBm" if metric == "MDS" else "dB"

    def _add_candidate(
        rec: SuiteEvaluationRecord,
        cand_tag: str,
        cand_name: str,
        palette: tuple[str, ...],
        seam_color: str,
        dash: str,
    ) -> int:
        rt = rec.routing_by_service.get(service_id)
        traces = [
            t
            for t in rec.sample_traces
            if t.service_id == service_id and t.metric == metric and (temp_c is None or t.temp_c == temp_c)
        ]
        count = 0
        for t_idx, tr in enumerate(traces):
            tr_color = palette[t_idx % len(palette)]
            xs: list[float | None] = []
            ys: list[float | None] = []
            hover: list[str] = []
            prev_route: tuple[str | None, str | None] | None = None
            prev_f: float | None = None
            had_break = False
            for pt in tr.points:
                cur_route = (pt.instance_id, pt.interface_id)
                if pt.plane_mapped and pt.value is not None and pt.status == "admissible":
                    need_break = had_break or (prev_route is not None and cur_route != prev_route)
                    if not need_break and prev_f is not None:
                        need_break = _has_routing_break_between(rt, prev_f, pt.freq_hz)
                    if need_break and xs and xs[-1] is not None:
                        xs.append(None)
                        ys.append(None)
                        hover.append("")
                    xs.append(pt.freq_hz / 1e6)
                    ys.append(pt.value)
                    hover.append(f"{cand_tag} ({cand_name}) · {pt.instance_id}/{pt.interface_id} @ {tr.temp_c:+.0f} °C")
                    prev_route = cur_route
                    prev_f = pt.freq_hz
                    had_break = False
                    count += 1
                else:
                    had_break = True
            if any(x is not None for x in xs):
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=f"{cand_tag}: {cand_name} @ {tr.temp_c:+.0f} °C",
                        line={"color": tr_color, "width": 2.2 if cand_tag == "B" else 1.8, "dash": dash},
                        marker={"size": 6 if cand_tag == "B" else 5, "symbol": "circle" if cand_tag == "B" else "diamond-open"},
                        text=hover,
                        hoverinfo="x+y+text",
                        connectgaps=False,
                    )
                )
        return count

    cnt_a = _add_candidate(record_a, "A", name_a, ("#94a3b8", "#64748b", "#334155"), "#64748b", "dash")
    cnt_b = _add_candidate(record_b, "B", name_b, ("#0284c7", "#2563eb", "#7c3aed"), "#2563eb", "solid")

    # Add seam vlines with non-crossing label placement (lower freq left, higher freq right)
    seam_entries: list[tuple[float, str, str]] = []
    for cand_tag, rec, seam_color in (("A", record_a, "#64748b"), ("B", record_b, "#2563eb")):
        rt_c = rec.routing_by_service.get(service_id)
        if rt_c is not None:
            for seam in rt_c.seams:
                seam_entries.append((float(seam["seam_freq_hz"]) / 1e6, cand_tag, seam_color))
    seam_entries.sort(key=lambda item: (item[0], item[1]))
    for idx_s, (sf_mhz, cand_tag, seam_color) in enumerate(seam_entries):
        if len(seam_entries) >= 2 and idx_s == 0:
            ann_pos = "top left"
            y_sh = 14
        elif len(seam_entries) >= 2 and idx_s == len(seam_entries) - 1:
            ann_pos = "top right"
            y_sh = 14 if abs(sf_mhz - seam_entries[idx_s - 1][0]) > 1e-6 else 2
        else:
            ann_pos = "top left" if cand_tag == "A" else "top right"
            y_sh = 18 if idx_s % 2 == 0 else 4
        fig.add_vline(
            x=sf_mhz,
            line_dash="dot",
            line_color=seam_color,
            opacity=0.75,
            annotation_text=f"{cand_tag} seam {sf_mhz:g} MHz",
            annotation_position=ann_pos,
            annotation_yshift=y_sh,
            annotation_bgcolor="rgba(255,255,255,0.88)",
            annotation_borderpad=1,
            annotation_font={"size": 10, "color": seam_color},
        )

    # Add frozen brief limit lines (from record_a / record_b governing rows)
    seen_limits: set[float] = set()
    for row in (*record_a.governing_rows, *record_b.governing_rows):
        if row.method == "sampled_target" and row.service_id == service_id and row.limit is not None:
            is_metric = (metric == "MDS" and row.unit == "dBm") or (metric == "SFDR3" and row.unit == "dB")
            if is_metric and float(row.limit) not in seen_limits:
                seen_limits.add(float(row.limit))
                fig.add_hline(
                    y=float(row.limit),
                    line_dash="dot",
                    line_color="#dc2626",
                    annotation_text=f"Limit: {row.limit:g} {unit}",
                    annotation_position="top left",
                )

    if cnt_a == 0 and cnt_b == 0:
        fig.add_annotation(
            text="No admissible mapped samples for A or B at selected scope",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 12, "color": "#64748b"},
        )

    svc_label = service_id
    if record_a.frozen_brief:
        svc_label = next((s.label for s in record_a.frozen_brief.services if s.service_id == service_id), service_id)
    fig.update_layout(
        title={"text": f"A vs B Overlay · {svc_label} — {metric} ({unit})", "x": 0.01, "xanchor": "left"},
        xaxis={"title": {"text": "Frequency (MHz)", "standoff": 10}},
        yaxis_title=f"{metric} ({unit})",
        uirevision="constant",
        template="plotly_white",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.30,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11},
        },
        margin={"l": 55, "r": 24, "t": 62, "b": 132},
        height=430,
    )
    return fig
