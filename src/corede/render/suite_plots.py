"""Plotly figures for SystemSuite sampled metrics and chassis power (uirevision='constant').

Zero NiceGUI imports.
"""

from __future__ import annotations

from typing import Literal

import plotly.graph_objects as go

from corede.engine.suite_eval import SuiteEvaluationRecord


def plot_suite_sampled_metric(
    record: SuiteEvaluationRecord,
    service_id: str,
    metric: Literal["MDS", "SFDR3"],
    *,
    temp_c: float | None = None,
) -> go.Figure:
    """Plot native evaluated coordinates for a service metric, breaking at gaps and route changes."""
    fig = go.Figure()
    traces = [
        t
        for t in record.sample_traces
        if t.service_id == service_id and t.metric == metric and (temp_c is None or t.temp_c == temp_c)
    ]

    colors = ["#2563eb", "#0f766e", "#7c3aed", "#d97706", "#dc2626"]
    for t_idx, tr in enumerate(traces):
        # Group contiguous admissible/mapped segments by physical route (instance_id, interface_id)
        # Insert None gaps whenever route changes, gap occurs, or value is unavailable.
        x_vals: list[float | None] = []
        y_vals: list[float | None] = []
        hover_txt: list[str] = []
        prev_route: tuple[str | None, str | None] | None = None
        for pt in tr.points:
            cur_route = (pt.instance_id, pt.interface_id)
            usable = pt.value is not None and pt.plane_mapped and pt.status in ("admissible", "invalid")
            if prev_route is not None and cur_route != prev_route:
                x_vals.append(None)
                y_vals.append(None)
                hover_txt.append("")
            if usable:
                x_vals.append(pt.freq_hz / 1e6)
                y_vals.append(pt.value)
                hover_txt.append(f"{pt.instance_id}/{pt.interface_id} ({pt.status})")
            else:
                x_vals.append(None)
                y_vals.append(None)
                hover_txt.append(pt.reason)
            prev_route = cur_route

        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=f"{metric} @ {tr.temp_c:+.0f} C",
                line={"color": colors[t_idx % len(colors)], "width": 2},
                text=hover_txt,
                connectgaps=False,
            )
        )

    # Plot both sides of checked seams explicitly without adding interpolated samples
    seams = [s for s in record.seam_summaries if s.service_id == service_id and s.metric == metric]
    if seams:
        fig.add_trace(
            go.Scatter(
                x=[s.seam_freq_hz / 1e6 for s in seams if s.from_value is not None],
                y=[s.from_value for s in seams if s.from_value is not None],
                mode="markers",
                name="Seam (From)",
                marker={"symbol": "triangle-left", "size": 10, "color": "#dc2626"},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[s.seam_freq_hz / 1e6 for s in seams if s.to_value is not None],
                y=[s.to_value for s in seams if s.to_value is not None],
                mode="markers",
                name="Seam (To)",
                marker={"symbol": "triangle-right", "size": 10, "color": "#16a34a"},
            )
        )

    unit = traces[0].unit if traces else ("dBm" if metric == "MDS" else "dB")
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
        labels = [f"{p.case_id}:{p.condition_id}" for p in record.power_summaries]
        fig.add_trace(
            go.Bar(
                name="Lower Bound (W)",
                x=labels,
                y=[p.lower_bound_w if p.lower_bound_w is not None else 0.0 for p in record.power_summaries],
                marker_color="#3b82f6",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Upper Bound (W)",
                x=labels,
                y=[p.upper_bound_w if p.upper_bound_w is not None else 0.0 for p in record.power_summaries],
                marker_color="#f59e0b",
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
    fig.update_layout(
        title="Chassis Steady-State Power Bounds vs. Limit",
        xaxis_title="Case : Condition",
        yaxis_title="Power (W)",
        barmode="group",
        uirevision="constant",
        template="plotly_white",
        margin={"l": 50, "r": 20, "t": 45, "b": 45},
    )
    return fig
