"""Interactive Plotly visualizations for corede (Phase 1).

Implements docs/SPEC.md §10:
- Stage-by-Stage RF Level Ladder (Signal MDS, Thermal Noise Floor RBW/RTBW,
  Max Blocker Envelope, Stage IP1dB, Stage IIP3, ADC NSD/P_FS lines, and
  optional ID-aligned A/B baseline overlay).
- Dynamic Range / SFDR Waterfall (thermal-noise-limited SFDR3/SFDR2 vs spec).
- Frequency Response (G_T, G_A vs Gain Window; NF_IEEE & T_sys).
- 1D Parametric Trade-Sweep plot with shaded feasible region.
- Closed-Sum Bottleneck Attribution bar chart.
- Enforces ``layout.uirevision = "constant"`` on EVERY figure so interactive
  Plotly camera zoom/pan persists across live NiceGUI updates.
- 100% UI-independent (zero nicegui imports).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from corede.engine.budget import BandBudgetResult, resolve_adc_fullscale
from corede.engine.cascade import (
    ADCInterfaceResult,
    AGCSweepResult,
    CascadeResult,
    LPIAuditResult,
    _interp_power_table_w,
    dbm_to_w,
    evaluate_adc_interface,
    lin_to_db,
    w_to_dbm,
)
from corede.engine.coherence import AOASNRSweepResult, CoherenceResult, PLLLoopBWSweepResult, TDOABudgetResult
from corede.engine.compare import ChainDiffResult, Sweep1DResult, Sweep2DResult
from corede.engine.comparison import ComparisonRecord
from corede.engine.cosite import CoSiteResult
from corede.engine.models import ADC, K_BOLTZMANN, LO, Chain, Fidelity, RequirementSpec
from corede.engine.montecarlo import MonteCarloResult, TornadoResult
from corede.engine.spurs import SpurPlanResult
from corede.render.tables import StageTableData


def _apply_standard_layout(
    fig: go.Figure,
    *,
    title: str,
    x_title: str | None = None,
    y_title: str | None = None,
    height: int = 440,
    hovermode: str = "x unified",
    margin_t: int = 84,
    legend_bottom: bool = False,
) -> go.Figure:
    """Apply consistent theme and mandatory uirevision='constant' to every Plotly figure.

    When ``x_title`` / ``y_title`` are omitted (multi-subplot figures), existing per-subplot
    axis titles are preserved untouched.
    """
    layout_kwargs: dict[str, object] = dict(
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            y=0.92,
            yanchor="top",
            yref="container",
            font=dict(size=13),
            pad=dict(b=10),
        ),
        height=height,
        template="plotly_white",
        uirevision="constant",
        hovermode=hovermode,
        margin=dict(l=64, r=42, t=max(margin_t, 92), b=138 if legend_bottom else 56),
        legend=(
            dict(
                orientation="h",
                yref="container",
                yanchor="bottom",
                y=0.01,
                xanchor="left",
                x=0.0,
                font=dict(size=11),
            )
            if legend_bottom
            else dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0.0,
                font=dict(size=11),
            )
        ),
    )
    if x_title is not None:
        layout_kwargs["xaxis"] = dict(title=dict(text=x_title, standoff=14), automargin=True)
    if y_title is not None:
        layout_kwargs["yaxis"] = dict(title=dict(text=y_title, standoff=8), automargin=True)
    fig.update_layout(**layout_kwargs)
    return fig


def plot_empty_state(
    title: str,
    message: str,
    *,
    height: int = 340,
) -> go.Figure:
    """Render a clean, honest empty-state Plotly figure enforcing uirevision='constant'."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#475569"),
        align="center",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_standard_layout(fig, title=title, height=height, hovermode="closest", margin_t=68)


def _pick_single_corner_results(
    result: CascadeResult,
    freq_idx: int,
    corner_temp_c: float | None = None,
) -> tuple[CascadeResult, CascadeResult, float | None, float | None]:
    """Select physically self-consistent single-corner CascadeResults for Level Ladder traces.

    Returns ``(noise_res, blocker_res, noise_corner_c, blocker_corner_c)``.
    """
    if not result.corner_results:
        c_t = float(result.evaluated_temp_corners_c[0]) if result.evaluated_temp_corners_c else None
        return result, result, c_t, c_t

    if corner_temp_c is not None and float(corner_temp_c) in result.corner_results:
        chosen = result.corner_results[float(corner_temp_c)]
        return chosen, chosen, float(corner_temp_c), float(corner_temp_c)

    # Worst operating noise corner (highest T_sys)
    noise_tc: float | None = None
    if "T_sys" in result.worst_corner_temp_c and np.isfinite(result.worst_corner_temp_c["T_sys"][freq_idx]):
        cand = float(result.worst_corner_temp_c["T_sys"][freq_idx])
        if cand in result.corner_results:
            noise_tc = cand
    if noise_tc is None:
        noise_tc = max(
            result.corner_results.keys(),
            key=lambda tc: float(result.corner_results[tc].t_sys_k[freq_idx])
            if np.isfinite(result.corner_results[tc].t_sys_k[freq_idx])
            else -np.inf,
        )

    # Worst compression / max blocker stress corner (lowest min stage P1dB margin, else max G_T)
    def _blocker_severity(tc: float) -> float:
        cr = result.corner_results[tc]  # type: ignore[index]
        if cr.stage_p1db_margin_db is not None and cr.stage_p1db_margin_db.size > 0:
            col = cr.stage_p1db_margin_db[:, freq_idx]
            finite = col[np.isfinite(col)]
            if finite.size > 0:
                return -float(np.min(finite))
        gt = float(cr.g_t_tot_db[freq_idx])
        return gt if math.isfinite(gt) else -np.inf

    blocker_tc = max(result.corner_results.keys(), key=_blocker_severity)
    return result.corner_results[noise_tc], result.corner_results[blocker_tc], noise_tc, blocker_tc


def evaluate_reference_adc(
    chain: Chain, result: CascadeResult, *, freq_idx: int, max_blocker_dbm: float, corner_temp_c: float | None = None,
) -> ADCInterfaceResult | None:
    """Evaluate the ADC with the same blocker scenario and corner as the ladder."""
    if chain.adc is None or (chain.adc.v_fs_pp_v is None and chain.adc.p_fs_dbm is None):
        return None
    _, _, _, blocker_temp = _pick_single_corner_results(result, freq_idx, corner_temp_c=corner_temp_c)
    return evaluate_adc_interface(
        chain, result.freqs_rf_hz,
        cw_blockers=[(float(result.freqs_rf_hz[freq_idx]), max_blocker_dbm)], n_if_grid=64, temp_c=blocker_temp,
    )


def extract_level_ladder_traces(
    chain: Chain,
    result: CascadeResult,
    *,
    freq_idx: int,
    max_blocker_dbm: float,
    corner_temp_c: float | None = None,
) -> dict[str, object]:
    """Extract physically self-consistent per-stage RF Level Ladder traces from engine outputs.

    Shared by interactive Plotly ``plot_level_ladder()`` and static report SVG export.
    """
    n_stages = len(chain.stages)
    x_labels = [st.id for st in chain.stages] + ["ADC / Load"]

    noise_res, blocker_res, noise_tc, blocker_tc = _pick_single_corner_results(
        result, freq_idx, corner_temp_c=corner_temp_c
    )

    # Signal & thermal noise from one physical corner (`noise_res`)
    gt_noise_lin = np.empty((n_stages + 1,), dtype=float)
    if n_stages > 0:
        gt_noise_lin[:n_stages] = noise_res.g_t_cum_to_stage[:, freq_idx]
    gt_noise_lin[n_stages] = noise_res.g_t_tot[freq_idx]
    gt_noise_db = lin_to_db(np.maximum(gt_noise_lin, 1e-30))

    mds_ant_dbm = float(noise_res.mds_rbw_dbm[freq_idx])
    signal_mds_dbm = mds_ant_dbm + gt_noise_db

    signal_mds_elint_dbm: np.ndarray | None = None
    if noise_res.mds_elint_dbm is not None:
        signal_mds_elint_dbm = float(noise_res.mds_elint_dbm[freq_idx]) + gt_noise_db

    # Blocker envelope from one physical corner (`blocker_res`)
    gt_blk_lin = np.empty((n_stages + 1,), dtype=float)
    if n_stages > 0:
        gt_blk_lin[:n_stages] = blocker_res.g_t_cum_to_stage[:, freq_idx]
    gt_blk_lin[n_stages] = blocker_res.g_t_tot[freq_idx]
    gt_blk_db = lin_to_db(np.maximum(gt_blk_lin, 1e-30))
    blocker_env_dbm = max_blocker_dbm + gt_blk_db

    # Use engine-precomputed per-stage delivered noise arrays (avoid physics duplication)
    if noise_res.stage_noise_rbw_dbm is not None and noise_res.stage_noise_rtbw_dbm is not None:
        noise_rbw_dbm = np.asarray(noise_res.stage_noise_rbw_dbm[:, freq_idx], dtype=float)
        noise_rtbw_dbm = np.asarray(noise_res.stage_noise_rtbw_dbm[:, freq_idx], dtype=float)
        noise_elint_dbm = (
            np.asarray(noise_res.stage_noise_elint_dbm[:, freq_idx], dtype=float)
            if noise_res.stage_noise_elint_dbm is not None
            else None
        )
    else:
        # Fallback for hand-constructed CascadeResults in legacy unit tests
        n_floor_rbw = float(noise_res.noise_floor_rbw_dbm[freq_idx])
        n_floor_rtbw = float(noise_res.noise_floor_rtbw_dbm[freq_idx])
        noise_rbw_dbm = n_floor_rbw + gt_noise_db
        noise_rtbw_dbm = n_floor_rtbw + gt_noise_db
        noise_elint_dbm = (
            float(noise_res.noise_floor_elint_dbm[freq_idx]) + gt_noise_db
            if noise_res.noise_floor_elint_dbm is not None
            else None
        )

    # Engine-precomputed delivered IP1dB and IIP3 limits
    ip1db_del_dbm: list[float | None] = []
    iip3_del_dbm: list[float | None] = []
    if blocker_res.stage_ip1db_del_dbm is not None and noise_res.stage_iip3_del_dbm is not None:
        for k in range(n_stages):
            p1_v = float(blocker_res.stage_ip1db_del_dbm[k, freq_idx])
            i3_v = float(noise_res.stage_iip3_del_dbm[k, freq_idx])
            ip1db_del_dbm.append(p1_v if math.isfinite(p1_v) else None)
            iip3_del_dbm.append(i3_v if math.isfinite(i3_v) else None)
    else:
        for k, st in enumerate(chain.stages):
            if st.bypassed:
                ip1db_del_dbm.append(None)
                iip3_del_dbm.append(None)
                continue
            mismatch_50 = 1.0 - abs(blocker_res.s11_stage[k, freq_idx]) ** 2
            if not math.isfinite(mismatch_50) or mismatch_50 <= 0.0:
                ip1db_del_dbm.append(None)
                iip3_del_dbm.append(None)
                continue
            f_stage_hz = (
                float(noise_res.stage_freqs_hz[k][freq_idx])
                if k < len(noise_res.stage_freqs_hz)
                else float(noise_res.freqs_rf_hz[freq_idx])
            )
            p1db_50 = getattr(st, "p1db_dbm", None)
            iip3_tbl = getattr(st, "iip3_vs_freq_hz", None)
            if iip3_tbl:
                iip3_50_w = float(_interp_power_table_w(iip3_tbl, np.array([f_stage_hz]))[0])
                iip3_del_dbm.append(float(w_to_dbm(iip3_50_w * mismatch_50)))
            else:
                iip3_50 = getattr(st, "iip3_dbm", None)
                iip3_del_dbm.append(float(w_to_dbm(dbm_to_w(float(iip3_50)) * mismatch_50)) if iip3_50 is not None else None)
            ip1db_del_dbm.append(float(w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50)) if p1db_50 is not None else None)
    ip1db_del_dbm.append(None)
    iip3_del_dbm.append(None)

    b_det_hz = (1.0 / float(noise_res.elint_params[0])) if (noise_res.elint_params and noise_res.elint_params[0]) else None

    return {
        "x_labels": x_labels,
        "signal_mds_dbm": signal_mds_dbm,
        "signal_mds_elint_dbm": signal_mds_elint_dbm,
        "noise_rbw_dbm": noise_rbw_dbm,
        "noise_rtbw_dbm": noise_rtbw_dbm,
        "noise_elint_dbm": noise_elint_dbm,
        "b_det_hz": b_det_hz,
        "blocker_env_dbm": blocker_env_dbm,
        "ip1db_del_dbm": ip1db_del_dbm,
        "iip3_del_dbm": iip3_del_dbm,
        "noise_corner_c": noise_tc,
        "blocker_corner_c": blocker_tc,
        "multi_corner": bool(result.corner_results),
        "oscillation_hazard": bool(result.oscillation_hazard_mask[freq_idx]),
    }


def _per_stage_level_traces(
    chain: Chain,
    result: CascadeResult,
    *,
    freq_idx: int,
    max_blocker_dbm: float,
    corner_temp_c: float | None = None,
) -> dict[str, object]:
    """Backward-compatible alias for ``extract_level_ladder_traces``."""
    return extract_level_ladder_traces(
        chain,
        result,
        freq_idx=freq_idx,
        max_blocker_dbm=max_blocker_dbm,
        corner_temp_c=corner_temp_c,
    )


# ---------------------------------------------------------------------------
# 1. Stage-by-Stage RF Level Ladder (Phase 1 Centerpiece)
# ---------------------------------------------------------------------------
def plot_level_ladder(
    chain: Chain,
    result: CascadeResult,
    *,
    freq_idx: int = 0,
    max_blocker_dbm: float = -30.0,
    adc: ADC | None = None,
    diff_result: ChainDiffResult | None = None,
    show_rtbw_noise: bool = True,
    show_baseline_overlay: bool = True,
    corner_temp_c: float | None = None,
    adc_interface: ADCInterfaceResult | None = None,
    selected_stage_id: str | None = None,
) -> go.Figure:
    """Plot the Stage-by-Stage RF Level Ladder on a shared dBm axis (docs/SPEC.md §10).

    Enforces ``layout.uirevision = "constant"``.
    """
    n_freq = result.freqs_rf_hz.size
    if not (0 <= freq_idx < n_freq):
        raise IndexError(f"freq_idx={freq_idx} out of range for {n_freq} frequencies.")

    traces = extract_level_ladder_traces(
        chain,
        result,
        freq_idx=freq_idx,
        max_blocker_dbm=max_blocker_dbm,
        corner_temp_c=corner_temp_c,
    )
    x_labels: list[str] = traces["x_labels"]  # type: ignore[assignment]
    multi_corner = bool(traces["multi_corner"])
    noise_tc = traces["noise_corner_c"]
    blk_tc = traces["blocker_corner_c"]
    blk_tag = f" @{blk_tc:+.0f}C" if (multi_corner and isinstance(blk_tc, float)) else ""
    noi_tag = f" @{noise_tc:+.0f}C" if (multi_corner and isinstance(noise_tc, float)) else ""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=traces["iip3_del_dbm"],
            mode="markers",
            name="Stage IIP3 (del)",
            marker=dict(symbol="diamond", size=11, color="#7e22ce"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=traces["ip1db_del_dbm"],
            mode="markers",
            name="Stage IP1dB (del)",
            marker=dict(symbol="triangle-down", size=11, color="#dc2626"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=traces["blocker_env_dbm"],
            mode="lines+markers",
            name=f"Max Blocker ({max_blocker_dbm:.0f} dBm{blk_tag})",
            line=dict(color="#ea580c", width=3),
            marker=dict(size=7),
        )
    )
    if show_rtbw_noise:
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=traces["noise_rtbw_dbm"],
                mode="lines+markers",
                name=f"Thermal Noise (RTBW={chain.rtbw_hz / 1e6:.1f} MHz{noi_tag})",
                line=dict(color="#0284c7", width=2, dash="dot"),
                marker=dict(size=5),
            )
        )
    if traces["noise_elint_dbm"] is not None and traces["b_det_hz"] is not None:
        b_det_mhz = float(traces["b_det_hz"]) / 1e6  # type: ignore[arg-type]
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=traces["noise_elint_dbm"],
                mode="lines+markers",
                name=f"Thermal Noise (B_det={b_det_mhz:.2f} MHz{noi_tag})",
                line=dict(color="#0d9488", width=2, dash="dashdot"),
                marker=dict(size=5),
            )
        )
    if traces["signal_mds_elint_dbm"] is not None:
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=traces["signal_mds_elint_dbm"],
                mode="lines+markers",
                name=f"Signal MDS (Pulsed-ELINT{noi_tag})",
                line=dict(color="#15803d", width=2.5, dash="dot"),
                marker=dict(symbol="square", size=6),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=traces["noise_rbw_dbm"],
            mode="lines+markers",
            name=f"Thermal Noise (RBW={chain.rbw_hz / 1e3:.1f} kHz{noi_tag})",
            line=dict(color="#2563eb", width=2, dash="dash"),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=traces["signal_mds_dbm"],
            mode="lines+markers",
            name=f"Signal MDS (SNR={chain.snr_min_db:.1f} dB{noi_tag})",
            line=dict(color="#16a34a", width=3),
            marker=dict(size=7),
        )
    )

    # ADC full-scale, composite die-pin limit & NSD references scoped strictly to the ADC / Load plane
    adc_eff = adc or chain.adc
    if adc_eff is not None and (adc_eff.v_fs_pp_v is not None or adc_eff.p_fs_dbm is not None):
        p_fs_dbm, _, adc_nsd_dbm_hz, _ = resolve_adc_fullscale(adc_eff)
        adc_noise_rbw = adc_nsd_dbm_hz + 10.0 * math.log10(chain.rbw_hz)
        adc_noise_rtbw = adc_nsd_dbm_hz + 10.0 * math.log10(chain.rtbw_hz)
        load_idx = len(x_labels) - 1
        load_label = x_labels[load_idx]

        # Subtle vertical highlight scoping ADC references to the load plane
        fig.add_shape(
            type="rect",
            xref="x",
            yref="paper",
            x0=load_idx - 0.42,
            x1=load_idx + 0.42,
            y0=0.0,
            y1=1.0,
            fillcolor="rgba(124, 58, 237, 0.06)",
            line=dict(color="rgba(124, 58, 237, 0.28)", width=1, dash="dot"),
            layer="below",
        )

        # Short horizontal brackets anchored strictly at the ADC / Load plane
        def _add_load_bracket(y_val: float, color: str, dash: str, width: float = 2.5) -> None:
            fig.add_shape(
                type="line",
                xref="x",
                yref="y",
                x0=load_idx - 0.36,
                x1=load_idx + 0.36,
                y0=y_val,
                y1=y_val,
                line=dict(color=color, width=width, dash=dash),
            )

        _add_load_bracket(p_fs_dbm, "#991b1b", "dashdot", width=2.8)
        _add_load_bracket(adc_noise_rbw, "#1e40af", "dot", width=2.2)
        if show_rtbw_noise:
            _add_load_bracket(adc_noise_rtbw, "#0369a1", "dot", width=2.2)

        # Explicit load-plane markers so values appear clearly in hover & legend
        adc_ref_x = [load_label]
        if adc_interface is not None and math.isfinite(adc_interface.clipping_margin_hard_db):
            comp_eq_dbm = p_fs_dbm - float(adc_interface.clipping_margin_hard_db)
            mgn_h = float(adc_interface.clipping_margin_hard_db)
            mgn_col = "#dc2626" if mgn_h < 0.0 else ("#d97706" if mgn_h < 3.0 else "#7c3aed")
            dither_note = " + dither" if adc_interface.v_pk_dither_v > 0.0 else ""
            barrage_note = " + barrage" if adc_interface.v_rms_barrage_v > 0.0 else " (no barrage PSD)"
            fig.add_trace(
                go.Scatter(
                    x=adc_ref_x,
                    y=[comp_eq_dbm],
                    mode="markers",
                    name=f"ADC Composite Die-Pin Peak (Mgn {mgn_h:+.1f} dB)",
                    marker=dict(symbol="star", size=13, color=mgn_col, line=dict(color="#ffffff", width=1)),
                    hovertemplate=(
                        f"<b>ADC Die-Pin Composite Peak</b><br>"
                        f"Equiv Level: {comp_eq_dbm:+.1f} dBm (Nominal P_FS: {p_fs_dbm:+.1f} dBm)<br>"
                        f"V_pk_hard={adc_interface.v_pk_hard_v:.3f} V / V_FS_pk={adc_interface.v_fs_die_pk_v:.3f} V<br>"
                        f"Hard Margin: {mgn_h:+.2f} dB | Stat Margin: {adc_interface.clipping_margin_stat_db:+.2f} dB<br>"
                        f"Inputs: 1 CW blocker + WB noise{dither_note}{barrage_note}<extra></extra>"
                    ),
                )
            )
            p_fs_lbl = (
                f"ADC P_FS Nom ({p_fs_dbm:+.1f} dBm) | Die-Pin Mgn {mgn_h:+.1f} dB"
            )
        else:
            p_fs_lbl = f"ADC P_FS Nom ({p_fs_dbm:+.1f} dBm; composite unevaluated)"

        fig.add_trace(
            go.Scatter(
                x=adc_ref_x,
                y=[p_fs_dbm],
                mode="markers",
                name=f"ADC P_FS Nominal ({p_fs_dbm:+.1f} dBm)",
                marker=dict(symbol="line-ew-open", size=14, color="#991b1b", line=dict(width=2.5, color="#991b1b")),
                hovertemplate=f"<b>{p_fs_lbl}</b><extra></extra>",
            )
        )
        fig.add_annotation(
            x=load_idx,
            y=p_fs_dbm,
            xref="x",
            yref="y",
            text=p_fs_lbl,
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            yshift=5,
            font=dict(size=10, color="#991b1b"),
            bgcolor="rgba(255,255,255,0.85)",
        )
        nsd_rbw_lbl = f"ADC NSD@RBW ({adc_noise_rbw:.1f} dBm)"
        if adc_interface is not None and math.isfinite(adc_interface.adc_loading_db):
            nsd_rbw_lbl += f" | Load {adc_interface.adc_loading_db:+.1f} dB"
        mds_load_y = float(traces["signal_mds_dbm"][-1]) if len(traces["signal_mds_dbm"]) > 0 else float("nan")
        nsd_below_mds = (not math.isfinite(mds_load_y)) or (mds_load_y >= adc_noise_rbw - 8.0)
        fig.add_annotation(
            x=load_idx,
            y=adc_noise_rbw,
            xref="x",
            yref="y",
            text=nsd_rbw_lbl,
            showarrow=False,
            xanchor="right",
            yanchor="top" if nsd_below_mds else "bottom",
            yshift=-14 if nsd_below_mds else 10,
            font=dict(size=10, color="#1e40af"),
            bgcolor="rgba(255,255,255,0.92)",
            borderpad=2,
        )
        if show_rtbw_noise:
            fig.add_annotation(
                x=load_idx,
                y=adc_noise_rtbw,
                xref="x",
                yref="y",
                text=f"ADC NSD@RTBW ({adc_noise_rtbw:.1f} dBm)",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                yshift=4,
                font=dict(size=10, color="#0369a1"),
                bgcolor="rgba(255,255,255,0.85)",
            )

    # ID-aligned A/B Baseline Ghost Overlay (optional; discrete markers if stages reordered)
    freq_hz = float(result.freqs_rf_hz[freq_idx])
    if diff_result is not None and show_baseline_overlay and diff_result.can_compare_rf_at(freq_hz):
        tr_a = extract_level_ladder_traces(
            diff_result.chain_a,
            diff_result.result_a,
            freq_idx=freq_idx,
            max_blocker_dbm=max_blocker_dbm,
            corner_temp_c=corner_temp_c,
        )
        a_labels: list[str] = tr_a["x_labels"]  # type: ignore[assignment]
        a_idx_by_id = {lbl: idx for idx, lbl in enumerate(a_labels)}
        reordered = bool(diff_result.reordered_ids)
        ghost_mode = "markers" if reordered else "lines+markers"
        ghost_sfx = " (Baseline A, markers—reordered)" if reordered else " (Baseline A)"

        blk_a = [
            float(tr_a["blocker_env_dbm"][a_idx_by_id[lbl]]) if lbl in a_idx_by_id else None  # type: ignore[index]
            for lbl in x_labels
        ]
        noi_a = [
            float(tr_a["noise_rbw_dbm"][a_idx_by_id[lbl]]) if lbl in a_idx_by_id else None  # type: ignore[index]
            for lbl in x_labels
        ]
        mds_a = [
            float(tr_a["signal_mds_dbm"][a_idx_by_id[lbl]]) if lbl in a_idx_by_id else None  # type: ignore[index]
            for lbl in x_labels
        ]
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=blk_a,
                mode=ghost_mode,
                name=f"Blocker{ghost_sfx}",
                line=dict(color="rgba(234, 88, 12, 0.45)", width=2, dash="dash"),
                marker=dict(symbol="circle-open", size=8 if reordered else 6, color="rgba(234, 88, 12, 0.7)"),
                connectgaps=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=noi_a,
                mode=ghost_mode,
                name=f"Noise RBW{ghost_sfx}",
                line=dict(color="rgba(37, 99, 235, 0.45)", width=2, dash="dash"),
                marker=dict(symbol="circle-open", size=8 if reordered else 6, color="rgba(37, 99, 235, 0.7)"),
                connectgaps=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=mds_a,
                mode=ghost_mode,
                name=f"MDS RBW{ghost_sfx}",
                line=dict(color="rgba(22, 163, 74, 0.45)", width=2, dash="dash"),
                marker=dict(symbol="circle-open", size=8 if reordered else 6, color="rgba(22, 163, 74, 0.7)"),
                connectgaps=False,
            )
        )

    if selected_stage_id in x_labels:
        selected_idx = x_labels.index(selected_stage_id)
        fig.add_vrect(x0=selected_idx - 0.22, x1=selected_idx + 0.22, line_width=0,
                      fillcolor="rgba(37, 99, 235, 0.13)", layer="below")
    freq_mhz = freq_hz / 1e6
    corner_note = ""
    if multi_corner:
        if corner_temp_c is not None:
            corner_note = f" [Single Corner {corner_temp_c:+.0f}°C]"
        elif isinstance(noise_tc, float) and isinstance(blk_tc, float):
            corner_note = f" [Noise@{noise_tc:+.0f}°C, Blk@{blk_tc:+.0f}°C]"
    return _apply_standard_layout(
        fig,
        title=f"Stage-by-Stage RF Level Ladder — {chain.name} @ {freq_mhz:.2f} MHz{corner_note}",
        x_title="Stage Input Reference Plane (ID-Aligned)",
        y_title="Delivered Level / Limit (dBm)",
        height=490,
        margin_t=76,
        legend_bottom=True,
    )


# ---------------------------------------------------------------------------
# 2. Thermal SFDR Dynamic-Range Waterfall
# ---------------------------------------------------------------------------
def plot_sfdr_waterfall(
    result: CascadeResult,
    *,
    spec: RequirementSpec | None = None,
    baseline_result: CascadeResult | None = None,
    baseline_coverage: np.ndarray | None = None,
    spur_result: SpurPlanResult | None = None,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot MDS (COMINT & Pulsed-ELINT), Noise Floor, IIP3/IIP2, and Thermal vs Fixed-Spur SFDR."""
    scale = 1e6 if freq_unit == "MHz" else 1e9
    f_x = result.freqs_rf_hz / scale

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Absolute Sensitivity & Linearity Levels (dBm)", "Thermal vs. Fixed-Spur SFDR (dB)"),
    )
    fig.add_trace(go.Scatter(x=f_x, y=result.iip3_dbm, name="IIP3 (dBm)", line=dict(color="#7e22ce")), row=1, col=1)
    fig.add_trace(go.Scatter(x=f_x, y=result.iip2_dbm, name="IIP2 (dBm)", line=dict(color="#be185d")), row=1, col=1)
    fig.add_trace(go.Scatter(x=f_x, y=result.mds_rbw_dbm, name="MDS RBW (dBm)", line=dict(color="#16a34a")), row=1, col=1)
    if result.mds_elint_dbm is not None:
        fig.add_trace(
            go.Scatter(
                x=f_x,
                y=result.mds_elint_dbm,
                name="MDS Pulsed-ELINT (dBm)",
                line=dict(color="#15803d", dash="dot"),
            ),
            row=1,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=f_x,
            y=result.noise_floor_rbw_dbm,
            name="Noise Floor RBW (dBm)",
            line=dict(color="#2563eb", dash="dash"),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(x=f_x, y=result.sfdr3_thermal_db, name="SFDR3 Thermal (dB)", line=dict(color="#0f766e", width=2.5)),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=f_x, y=result.sfdr2_thermal_db, name="SFDR2 Thermal (dB)", line=dict(color="#d97706", width=2.5)),
        row=2,
        col=1,
    )
    if spur_result is not None:
        sx = spur_result.freqs_rf_hz / scale
        fig.add_trace(
            go.Scatter(
                x=sx,
                y=spur_result.fixed_spur_sfdr_db,
                name="Fixed-Spur SFDR Ceiling (dB)",
                line=dict(color="#dc2626", width=2, dash="dashdot"),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sx,
                y=spur_result.effective_sfdr_db,
                name="Thermal / Fixed-Spur SFDR (dB)",
                line=dict(color="#0f172a", width=2, dash="dot"),
            ),
            row=2,
            col=1,
        )

    if baseline_result is not None:
        fb_x = baseline_result.freqs_rf_hz / scale
        fig.add_trace(
            go.Scatter(
                x=fb_x,
                y=np.where(baseline_coverage, baseline_result.sfdr3_thermal_db, np.nan)
                if baseline_coverage is not None else baseline_result.sfdr3_thermal_db,
                name="SFDR3 (Baseline A)",
                line=dict(color="rgba(15, 118, 110, 0.45)", dash="dash"),
            ),
            row=2,
            col=1,
        )

    if spec is not None:
        if spec.target_mds_dbm is not None:
            fig.add_hline(y=spec.target_mds_dbm, line_dash="dot", line_color="#15803d", row=1, col=1)
        fig.add_hline(
            y=spec.sfdr3_db,
            line_dash="dot",
            line_color="#0f766e",
            annotation_text=f"Target SFDR3 ({spec.sfdr3_db:.0f} dB)",
            row=2,
            col=1,
        )
        fig.add_hline(
            y=spec.sfdr2_db,
            line_dash="dot",
            line_color="#d97706",
            annotation_text=f"Target SFDR2 ({spec.sfdr2_db:.0f} dB)",
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="Level (dBm)", row=1, col=1)
    fig.update_yaxes(title_text="SFDR (dB)", row=2, col=1)
    fig.update_xaxes(title_text=f"RF Frequency ({freq_unit})", row=2, col=1)
    return _apply_standard_layout(
        fig,
        title="Dynamic-Range Waterfall (COMINT / Pulsed-ELINT Sensitivity & SFDR)",
        height=560,
        margin_t=62,
        legend_bottom=True,
    )


# ---------------------------------------------------------------------------
# 3. Frequency Response (Gain Window + NF / T_sys)
# ---------------------------------------------------------------------------
def plot_frequency_response(
    result: CascadeResult,
    *,
    budget_band: BandBudgetResult | None = None,
    baseline_result: CascadeResult | None = None,
    baseline_coverage: np.ndarray | None = None,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot G_T / G_A against Gain Window and IEEE NF / Operating T_sys."""
    scale = 1e6 if freq_unit == "MHz" else 1e9
    f_x = result.freqs_rf_hz / scale

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        specs=[[{}], [{"secondary_y": True}]],
        subplot_titles=("Transducer & Available Gain (dB)", "IEEE Noise Figure (dB) & Operating T_sys (K)"),
    )
    fig.add_trace(go.Scatter(x=f_x, y=result.g_t_tot_db, name="G_T,tot (dB)", line=dict(color="#2563eb")), row=1, col=1)
    fig.add_trace(
        go.Scatter(x=f_x, y=result.g_a_tot_db, name="G_A,tot (dB)", line=dict(color="#64748b", dash="dash")),
        row=1,
        col=1,
    )
    if budget_band is not None and budget_band.g_min_db is not None and budget_band.g_max_db is not None:
        fb_x = budget_band.freqs_hz / scale
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([fb_x, fb_x[::-1]]),
                y=np.concatenate([budget_band.g_max_db, budget_band.g_min_db[::-1]]),
                fill="toself",
                fillcolor="rgba(34, 197, 94, 0.14)",
                line=dict(color="rgba(34, 197, 94, 0.3)"),
                name="Budget Gain Window [G_min, G_max]",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=f_x, y=result.nf_ieee_db, name="NF_IEEE (dB)", line=dict(color="#dc2626")),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=f_x, y=result.t_sys_k, name="T_sys (K)", line=dict(color="#d97706", dash="dot")),
        row=2,
        col=1,
        secondary_y=True,
    )
    if budget_band is not None and np.any(np.isfinite(budget_band.max_nf_db)):
        fb_x = budget_band.freqs_hz / scale
        fig.add_trace(
            go.Scatter(
                x=fb_x,
                y=budget_band.max_nf_db,
                name="Max Allowed NF (dB)",
                line=dict(color="#991b1b", dash="dash"),
            ),
            row=2,
            col=1,
            secondary_y=False,
        )

    if baseline_result is not None:
        f0_x = baseline_result.freqs_rf_hz / scale
        fig.add_trace(
            go.Scatter(
                x=f0_x,
                y=np.where(baseline_coverage, baseline_result.g_t_tot_db, np.nan)
                if baseline_coverage is not None else baseline_result.g_t_tot_db,
                name="G_T (Baseline A)",
                line=dict(color="rgba(37, 99, 235, 0.4)", dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=f0_x,
                y=np.where(baseline_coverage, baseline_result.nf_ieee_db, np.nan)
                if baseline_coverage is not None else baseline_result.nf_ieee_db,
                name="NF (Baseline A)",
                line=dict(color="rgba(220, 38, 38, 0.4)", dash="dash"),
            ),
            row=2,
            col=1,
            secondary_y=False,
        )

    fig.update_yaxes(title_text="Gain (dB)", row=1, col=1)
    fig.update_yaxes(title_text="NF_IEEE (dB)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="T_sys (K)", row=2, col=1, secondary_y=True)
    fig.update_xaxes(title_text=f"RF Frequency ({freq_unit})", row=2, col=1)
    return _apply_standard_layout(
        fig,
        title="Frequency Response & Noise Performance",
        height=560,
        margin_t=62,
        legend_bottom=True,
    )


# ---------------------------------------------------------------------------
# 4. 1D Parametric Trade-Space Sweep
# ---------------------------------------------------------------------------
def plot_sweep_1d(
    sweep_result: Sweep1DResult,
    *,
    ref_freq_idx: int = 0,
    x_label: str | None = None,
    working_value: float | None = None,
) -> go.Figure:
    """Plot 1D trade-space sweep (NF/MDS/IIP3, SFDR3/P1dB, and governing/ADC margins) with feasible shading."""
    x = sweep_result.values
    f = ref_freq_idx
    label = x_label or sweep_result.param_path
    has_margins = (sweep_result.adc_headroom_db is not None) or (
        bool(sweep_result.constraint_margins_db) and sweep_result.closest_infeasible_idx is not None
    )
    n_rows = 3 if has_margins else 2

    specs: list[list[dict[str, bool]]] = [[{"secondary_y": True}], [{"secondary_y": True}]]
    sub_titles = ["NF_IEEE vs. IIP3 Trade-Off (MDS in hover)", "Thermal SFDR3 & Worst-Case P1dB Margin"]
    if has_margins:
        specs.append([{"secondary_y": False}])
        sub_titles.append("Governing Constraint Margins & ADC Headroom (dB, >= 0 Feasible)")

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09 if has_margins else 0.10,
        specs=specs,
        subplot_titles=tuple(sub_titles),
    )

    mds_col = sweep_result.mds_rbw_dbm[:, f]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=sweep_result.nf_ieee_db[:, f],
            name="NF_IEEE (dB)",
            line=dict(color="#dc2626", width=2.5),
            customdata=mds_col,
            hovertemplate=f"{label}=%{{x:g}}<br>NF_IEEE=%{{y:.2f}} dB<br>MDS=%{{customdata:.2f}} dBm<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=x, y=sweep_result.iip3_dbm[:, f], name="IIP3 (dBm)", line=dict(color="#7e22ce", width=2.5)),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=sweep_result.sfdr3_thermal_db[:, f], name="SFDR3 Thermal (dB)", line=dict(color="#0f766e", width=2.5)
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=sweep_result.min_p1db_margin_db[:, f],
            name="Min P1dB Margin (dB)",
            line=dict(color="#ea580c", dash="dash"),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    # Shade contiguous feasible intervals & explicitly mark feasible points.
    # When band-worst-case constraint_margins_db are present (Subplot 3), align the
    # feasibility band strictly with full-band feasibility so green shading never covers
    # a point whose Subplot 3 margin curve is negative.
    feas_note = ""
    if sweep_result.feasible_mask is not None:
        feas_spot = np.asarray(sweep_result.feasible_mask[:, f], dtype=bool)
        if sweep_result.constraint_margins_db:
            band_ok = np.all(np.asarray(sweep_result.feasible_mask, dtype=bool), axis=1)
            for m_arr in sweep_result.constraint_margins_db.values():
                arr = np.asarray(m_arr, dtype=float)
                band_ok &= np.isfinite(arr) & (arr >= 0.0)
            if sweep_result.adc_headroom_db is not None:
                hr_arr = np.asarray(sweep_result.adc_headroom_db, dtype=float)
                band_ok &= np.isfinite(hr_arr) & (hr_arr >= 0.0)
            feas = band_ok
            feas_scope = "Band-Feasible"
        else:
            feas = feas_spot
            if sweep_result.adc_headroom_db is not None:
                hr_arr = np.asarray(sweep_result.adc_headroom_db, dtype=float)
                feas = feas & np.isfinite(hr_arr) & (hr_arr >= 0.0)
            feas_scope = "Feasible"
        n_feas = int(np.sum(feas))
        dx_half = 0.25 * float(np.min(np.diff(np.sort(x)))) if x.size > 1 else 0.5
        if n_feas == 0:
            feas_note = f" — 0/{x.size} {feas_scope} (Check Spec / Budget Constraints)"
        else:
            feas_note = f" — {n_feas}/{x.size} {feas_scope}"
            in_seg = False
            seg_start = 0
            for idx, ok in enumerate(feas):
                if ok and not in_seg:
                    in_seg = True
                    seg_start = idx
                elif not ok and in_seg:
                    in_seg = False
                    seg_end = idx - 1
                    x0 = float(x[seg_start]) - (dx_half if seg_start == seg_end else 0.0)
                    x1 = float(x[seg_end]) + (dx_half if seg_start == seg_end else 0.0)
                    fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(34, 197, 94, 0.16)", line_width=0)
            if in_seg:
                seg_end = int(x.size - 1)
                x0 = float(x[seg_start]) - (dx_half if seg_start == seg_end else 0.0)
                x1 = float(x[seg_end]) + (dx_half if seg_start == seg_end else 0.0)
                fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(34, 197, 94, 0.16)", line_width=0)
            fig.add_trace(
                go.Scatter(
                    x=x[feas],
                    y=sweep_result.nf_ieee_db[feas, f],
                    mode="markers",
                    name="Band-Feasible Points" if sweep_result.constraint_margins_db else "Feasible Points",
                    marker=dict(symbol="circle-open", size=11, color="#16a34a", line=dict(width=2.5)),
                ),
                row=1,
                col=1,
                secondary_y=False,
            )

    fig.update_yaxes(title_text="NF_IEEE (dB)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="IIP3 (dBm)", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="SFDR3 (dB)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Min P1dB Margin (dB)", row=2, col=1, secondary_y=True)
    if has_margins:
        margin_palette = ["#2563eb", "#059669", "#d97706", "#9333ea", "#dc2626"]
        for m_idx, (cname, m_arr) in enumerate(sweep_result.constraint_margins_db.items()):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=m_arr,
                    name=f"{cname} Margin (dB)",
                    line=dict(color=margin_palette[m_idx % len(margin_palette)], width=2.0),
                ),
                row=3,
                col=1,
                secondary_y=False,
            )
        if (
            sweep_result.adc_headroom_db is not None
            and "ADC_CLIPPING_HEADROOM" not in sweep_result.constraint_margins_db
        ):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=sweep_result.adc_headroom_db,
                    name="ADC Headroom (dB)",
                    line=dict(color="#6366f1", width=2.0, dash="dot"),
                ),
                row=3,
                col=1,
                secondary_y=False,
            )
        fig.add_hline(y=0.0, line_dash="dash", line_color="#64748b", row=3, col=1)
        if (
            sweep_result.closest_infeasible_idx is not None
            and 0 <= sweep_result.closest_infeasible_idx < x.size
            and sweep_result.constraint_margins_db
        ):
            k_idx = sweep_result.closest_infeasible_idx
            x_knee = float(x[k_idx])
            y_knee = float(
                np.nanmin([float(arr[k_idx]) for arr in sweep_result.constraint_margins_db.values()])
            )
            fig.add_vline(x=x_knee, line_dash="dashdot", line_color="#b45309", row=3, col=1)
            fig.add_trace(
                go.Scatter(
                    x=[x_knee],
                    y=[y_knee],
                    mode="markers+text",
                    text=["Closest Knee"],
                    textposition="bottom right",
                    name="Closest Infeasible Knee",
                    marker=dict(symbol="diamond", size=11, color="#b45309"),
                ),
                row=3,
                col=1,
                secondary_y=False,
            )
        fig.update_yaxes(title_text="Margin / HR (dB)", row=3, col=1, secondary_y=False)
    fig.update_xaxes(title_text=label, row=n_rows, col=1)
    if working_value is not None and float(np.min(x)) <= working_value <= float(np.max(x)):
        fig.add_vline(x=working_value, line_dash="dot", line_color="#334155", row="all", col=1)
        fig.add_annotation(
            x=working_value,
            y=1.06,
            xref="x",
            yref="paper",
            text="Working design",
            showarrow=False,
            yanchor="bottom",
            font=dict(color="#334155", size=10),
        )
    freq_mhz = float(sweep_result.freqs_hz[f]) / 1e6
    corners = sweep_result.evaluated_temp_corners_c
    if len(corners) > 1:
        temp_tag = " [" + "/".join(f"{t:+.0f}" for t in corners) + " °C worst-case]"
    elif len(corners) == 1:
        temp_tag = f" [{corners[0]:+.0f} °C]"
    else:
        temp_tag = ""
    return _apply_standard_layout(
        fig,
        title=f"1D Parametric Trade Sweep: {label} @ {freq_mhz:.2f} MHz{temp_tag}{feas_note}",
        height=760 if has_margins else 575,
        margin_t=98 if has_margins else 78,
        legend_bottom=True,
    )


# ---------------------------------------------------------------------------
# 5. Closed-Sum Bottleneck Breakdown
# ---------------------------------------------------------------------------
def plot_bottleneck_breakdown(table: StageTableData) -> go.Figure:
    """Plot closed-sum NF %, T_sys %, and IIP3 % attribution strictly for active Chain B stages."""
    rows = [
        r
        for r in table.rows
        if r.row_kind not in ("total", "removed_stage", "adc") and r.diff_status != "REMOVED"
    ]
    labels = [r.label for r in rows]
    nf_vals = [r.nf_contrib_pct for r in rows]
    tsys_vals = [r.t_sys_contrib_pct for r in rows]
    iip3_vals = [r.iip3_contrib_pct for r in rows]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=nf_vals, name="NF Contrib % (T_rx)", marker_color="#dc2626"))
    fig.add_trace(go.Bar(x=labels, y=tsys_vals, name="T_sys Contrib % (incl. T_ant)", marker_color="#d97706"))
    fig.add_trace(go.Bar(x=labels, y=iip3_vals, name="IIP3 Contrib %", marker_color="#7e22ce"))
    fig.update_layout(barmode="group")
    return _apply_standard_layout(
        fig,
        title=f"Closed-Sum Bottleneck Attribution (Active Chain) @ {table.freq_hz / 1e6:.2f} MHz",
        x_title="Stage / Noise Source",
        y_title="Contribution (%)",
        height=410,
    )


# ---------------------------------------------------------------------------
# 6. Phase 2 Plots: 2D Pareto, Tracking/Dwell-Frozen AGC, Spurs, LPI
# ---------------------------------------------------------------------------
def plot_sweep_2d(
    sweep2d: Sweep2DResult,
    *,
    metric: Literal["nf_ieee_db", "iip3_dbm", "sfdr3_thermal_db", "min_p1db_margin_db"] = "nf_ieee_db",
    ref_freq_idx: int = 0,
    show_pareto: bool = True,
    working_values: tuple[float, float] | None = None,
) -> go.Figure:
    """Plot 2D trade-space heatmap + Pareto frontier (NF vs IIP3) with uirevision='constant'."""
    f = ref_freq_idx
    z = getattr(sweep2d, metric)[:, :, f].T  # shape (n_y, n_x) for Plotly Heatmap

    has_feas_mask = sweep2d.feasible_mask is not None
    feas_2d = np.asarray(sweep2d.feasible_mask[:, :, f], dtype=bool) if has_feas_mask else None
    n_feas = int(np.sum(feas_2d)) if feas_2d is not None else -1
    any_feas = (n_feas > 0) if has_feas_mask else True

    pareto_sub = (
        "NF_IEEE vs. IIP3 Pareto Frontier"
        if any_feas
        else "NF_IEEE vs. IIP3 Unconstrained Frontier (0 Feasible)"
    )

    fig = make_subplots(
        rows=1,
        cols=2 if show_pareto else 1,
        horizontal_spacing=0.14,
        subplot_titles=(
            f"{metric} Surface @ {sweep2d.freqs_hz[f] / 1e6:.1f} MHz",
            pareto_sub,
        )
        if show_pareto
        else (f"{metric} Surface @ {sweep2d.freqs_hz[f] / 1e6:.1f} MHz",),
    )
    fig.add_trace(
        go.Heatmap(
            x=sweep2d.values_x,
            y=sweep2d.values_y,
            z=z,
            colorscale="Viridis",
            colorbar=dict(title=metric, x=0.43 if show_pareto else 1.02),
            name=metric,
        ),
        row=1,
        col=1,
    )
    if feas_2d is not None:
        feas_pts = np.argwhere(feas_2d)
        if feas_pts.size > 0:
            fig.add_trace(
                go.Scatter(
                    x=sweep2d.values_x[feas_pts[:, 0]],
                    y=sweep2d.values_y[feas_pts[:, 1]],
                    mode="markers",
                    name="Feasible Spec Region",
                    marker=dict(symbol="circle-open", size=9, color="#22c55e", line=dict(width=2)),
                ),
                row=1,
                col=1,
            )

    if show_pareto:
        nf_all = sweep2d.nf_ieee_db[:, :, f].ravel()
        i3_all = sweep2d.iip3_dbm[:, :, f].ravel()
        settings = np.column_stack([
            np.repeat(sweep2d.values_x, sweep2d.values_y.size),
            np.tile(sweep2d.values_y, sweep2d.values_x.size),
        ])
        hover = (
            "NF %{x:.2f} dB · IIP3 %{y:.2f} dBm<br>"
            f"{sweep2d.param_path_x} = %{{customdata[0]:g}}<br>"
            f"{sweep2d.param_path_y} = %{{customdata[1]:g}}<extra>%{{fullData.name}}</extra>"
        )
        if feas_2d is not None:
            feas_flat = feas_2d.ravel()
            infeas_flat = ~feas_flat
            if np.any(infeas_flat):
                fig.add_trace(
                    go.Scatter(
                        x=nf_all[infeas_flat],
                        y=i3_all[infeas_flat],
                        mode="markers",
                        name="Infeasible Points",
                        customdata=settings[infeas_flat],
                        hovertemplate=hover,
                        marker=dict(size=7, color="#94a3b8", symbol="x"),
                    ),
                    row=1,
                    col=2,
                )
            if np.any(feas_flat):
                fig.add_trace(
                    go.Scatter(
                        x=nf_all[feas_flat],
                        y=i3_all[feas_flat],
                        mode="markers",
                        name="Feasible Points",
                        customdata=settings[feas_flat],
                        hovertemplate=hover,
                        marker=dict(size=7, color="#2563eb"),
                    ),
                    row=1,
                    col=2,
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=nf_all,
                    y=i3_all,
                    mode="markers",
                    name="Grid Points",
                    customdata=settings,
                    hovertemplate=hover,
                    marker=dict(size=7, color="#94a3b8"),
                ),
                row=1,
                col=2,
            )
        par_idx = np.argwhere(sweep2d.pareto_mask[:, :, f])
        if par_idx.size > 0:
            p_nf = sweep2d.nf_ieee_db[par_idx[:, 0], par_idx[:, 1], f]
            p_i3 = sweep2d.iip3_dbm[par_idx[:, 0], par_idx[:, 1], f]
            order = np.argsort(p_nf)
            front_color = "#16a34a" if any_feas else "#d97706"
            front_name = "Feasible Pareto Front" if any_feas else "Unconstrained Frontier (0 Feasible)"
            fig.add_trace(
                go.Scatter(
                    x=p_nf[order],
                    y=p_i3[order],
                    mode="lines+markers",
                    name=front_name,
                    customdata=np.column_stack([
                        sweep2d.values_x[par_idx[:, 0]], sweep2d.values_y[par_idx[:, 1]],
                    ])[order],
                    hovertemplate=hover,
                    line=dict(color=front_color, width=2.5, dash="solid" if any_feas else "dash"),
                    marker=dict(size=10, color=front_color),
                ),
                row=1,
                col=2,
            )
        fig.update_xaxes(title_text="NF_IEEE (dB)", row=1, col=2)
        fig.update_yaxes(title_text="IIP3 (dBm)", row=1, col=2)

    fig.update_xaxes(title_text=sweep2d.param_path_x, row=1, col=1)
    fig.update_yaxes(title_text=sweep2d.param_path_y, row=1, col=1)
    if working_values is not None:
        x, y = working_values
        if (sweep2d.values_x.min() <= x <= sweep2d.values_x.max()
                and sweep2d.values_y.min() <= y <= sweep2d.values_y.max()):
            fig.add_trace(
                go.Scatter(
                    x=[x], y=[y], mode="markers", name="Working design",
                    marker=dict(symbol="diamond", size=12, color="#ffffff", line=dict(color="#1e293b", width=2)),
                ), row=1, col=1,
            )
    feas_tag = f" ({n_feas}/{z.size} feasible)" if has_feas_mask else ""
    return _apply_standard_layout(
        fig,
        title=f"2D Trade Sweep: {sweep2d.param_path_x} vs. {sweep2d.param_path_y}{feas_tag}",
        height=490,
        hovermode="closest",
        margin_t=62,
        legend_bottom=True,
    )


def plot_agc_sweep(
    agc_tracking: AGCSweepResult,
    agc_frozen: AGCSweepResult | None = None,
) -> go.Figure:
    """Plot tracking vs. dwell_frozen AGC P_out, compression (secondary Y), NF, and SFDR3."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        specs=[[{"secondary_y": True}], [{}]],
        subplot_titles=("Output Power & Compression Transfer", "Instantaneous NF_IEEE & SFDR3"),
    )
    x = agc_tracking.p_in_dbm
    fig.add_trace(
        go.Scatter(x=x, y=agc_tracking.p_out_dbm, name="P_out (Tracking)", line=dict(color="#2563eb", width=2.5)),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=agc_tracking.nf_ieee_db, name="NF_IEEE (Tracking)", line=dict(color="#dc2626", width=2.2)
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=agc_tracking.sfdr3_thermal_db, name="SFDR3 (Tracking)", line=dict(color="#0f766e", width=2.2)
        ),
        row=2,
        col=1,
    )
    if agc_frozen is not None:
        xf = agc_frozen.p_in_dbm
        fig.add_trace(
            go.Scatter(
                x=xf,
                y=agc_frozen.p_out_dbm,
                name="P_out (Dwell-Frozen)",
                line=dict(color="#ea580c", width=2.2, dash="dash"),
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=xf,
                y=agc_frozen.compression_db,
                name="Compression dB (Dwell-Frozen)",
                line=dict(color="#991b1b", dash="dot", width=2.2),
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    fig.update_yaxes(title_text="P_out (dBm)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Compression (dB)", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="NF / SFDR3 (dB)", row=2, col=1)
    fig.update_xaxes(title_text="Input Signal / Blocker Power (dBm)", row=2, col=1)
    return _apply_standard_layout(
        fig,
        title=f"AGC Transfer & Compression @ {agc_tracking.freq_hz / 1e6:.2f} MHz",
        height=540,
        margin_t=62,
        legend_bottom=True,
    )


def plot_spur_map(
    spur_result: SpurPlanResult,
    *,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot amplitude-aware spur rejection (dBc) vs folded IF frequency."""
    scale = 1e6 if freq_unit == "MHz" else 1e9
    fig = go.Figure()

    in_band = [s for s in spur_result.spurs if s.in_rtbw]
    oob = [s for s in spur_result.spurs if not s.in_rtbw]

    if oob:
        fig.add_trace(
            go.Scatter(
                x=[s.spur_folded_hz / scale for s in oob],
                y=[-s.rejection_dbc for s in oob],
                mode="markers",
                name="Out-of-RTBW Spurs",
                marker=dict(size=7, color="#94a3b8", symbol="circle-open"),
                text=[f"{s.source_id} ({s.category} {s.m_order}x{s.n_order})" for s in oob],
            )
        )
    if in_band:
        fig.add_trace(
            go.Scatter(
                x=[s.spur_folded_hz / scale for s in in_band],
                y=[-s.rejection_dbc for s in in_band],
                mode="markers",
                name="In-RTBW Spurs",
                marker=dict(
                    size=10,
                    color=["#dc2626" if s.is_fixed_spur else "#7e22ce" for s in in_band],
                    symbol=["diamond" if s.is_fixed_spur else "circle" for s in in_band],
                ),
                text=[
                    f"{s.source_id} ({s.category} {s.m_order}x{s.n_order}, RF={s.rf_freq_hz/1e6:.1f} MHz)"
                    for s in in_band
                ],
            )
        )

    fixed_ceil = -float(np.min(spur_result.fixed_spur_sfdr_db))
    if math.isfinite(fixed_ceil):
        fig.add_hline(
            y=fixed_ceil,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Fixed-Spur Ceiling ({fixed_ceil:+.1f} dBc)",
        )

    return _apply_standard_layout(
        fig,
        title=f"Amplitude-Aware Spur Map (P_RF={spur_result.p_rf_dbm:.1f} dBm)",
        x_title=f"Folded ADC/IF Frequency ({freq_unit})",
        y_title="Relative Spur Level (dBc)",
        height=440,
    )


def plot_lpi_spectrum(lpi_result: LPIAuditResult) -> go.Figure:
    """Plot multi-state reverse-path antenna-port LPI/EMSEC emission audit."""
    fig = go.Figure()
    if lpi_result.emissions:
        labels = [
            f"{e.state_name}<br>{e.emitter_id} ({e.freq_hz / 1e9:.2f} GHz)"
            for e in lpi_result.emissions
        ]
        vals = [e.antenna_emission_dbm for e in lpi_result.emissions]
        colors = [
            "#dc2626" if v > lpi_result.max_lpi_dbm else ("#d97706" if e.oob_s12_clamped else "#16a34a")
            for v, e in zip(vals, lpi_result.emissions)
        ]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=vals,
                name="Antenna-Port Emission (dBm)",
                marker_color=colors,
            )
        )
        fig.add_hline(
            y=lpi_result.max_lpi_dbm,
            line_dash="dash",
            line_color="#991b1b",
            annotation_text=f"LPI Limit ({lpi_result.max_lpi_dbm:.1f} dBm)",
        )
        if lpi_result.unevaluated_emitters:
            fig.add_annotation(
                text=f"Note: unevaluated emitter(s): {'; '.join(lpi_result.unevaluated_emitters)}",
                xref="paper",
                yref="paper",
                x=0.0,
                y=-0.68,
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(size=10, color="#b45309"),
                bgcolor="rgba(255,251,235,0.94)",
                bordercolor="#f59e0b",
                borderpad=3,
            )
        worst_lbl = f"Worst={lpi_result.worst_case_emission_dbm:+.1f} dBm"
    elif lpi_result.audit_status == "unevaluated_missing_inputs":
        missing = "; ".join(lpi_result.unevaluated_emitters) or "ADC clock_kickback_dbm unset"
        fig.add_annotation(
            text=(
                f"<b>LPI Clock Kickback Unevaluated</b><br>{missing}<br>"
                "Supply ADC.clock_kickback_dbm (in ADC drawer or LPI panel) to audit Direct-RF clock radiation."
            ),
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color="#92400e"),
            bgcolor="#fffbeb",
            bordercolor="#f59e0b",
            borderpad=10,
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        worst_lbl = "Unevaluated (Missing ADC Kickback Input)"
    else:
        fig.add_annotation(
            text="No LO or ADC clock emitters present in this topology (LPI N/A).",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color="#475569"),
        )
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        worst_lbl = "No LO / ADC Emitters (N/A)"
    fig = _apply_standard_layout(
        fig,
        title=f"Multi-State LPI Reverse-Isolation Audit ({worst_lbl})",
        x_title="Gain State & Internal Emitter" if lpi_result.emissions else None,
        y_title="Antenna-Port Emission (dBm)" if lpi_result.emissions else None,
        height=580,
    )
    if lpi_result.emissions:
        fig.update_layout(
            title=dict(y=0.96),
            margin=dict(l=72, r=42, t=92, b=225),
            xaxis=dict(
                tickangle=-35,
                automargin=True,
                title=dict(text="Gain State & Internal Emitter", standoff=14),
            ),
        )
    return fig


# ---------------------------------------------------------------------------
# 7. Phase 3 Plots: Co-Site Desense, PLL Phase Noise Mask, AOA/TDOA Breakdown
# ---------------------------------------------------------------------------
def plot_cosite_desense_breakdown(
    cosite_res: CoSiteResult,
    *,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot Co-Site Desense Breakdown cleanly separating TX Noise/Harmonics vs RX Mechanisms.

    Keeps Tuned RF (Row 1) and Folded IF/Spur (Row 2) X-axes independent and preserves
    non-finite/absent contributions as NaN gaps rather than synthetic floor lines.
    Enforces ``layout.uirevision = "constant"``.
    """
    scale = 1e6 if freq_unit == "MHz" else 1e9
    rm = cosite_res.reciprocal_mixing
    fx = rm.freqs_rf_hz / scale

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.22,
        subplot_titles=(
            "Antenna-Referred RBW Noise & Desense Breakdown vs. Tuned RF (dBm)",
            "TX-Emitted Harmonics vs RX-Generated HD2/HD3 & OOB IMD vs. Folded Freq (dBm)",
        ),
    )

    def _finite_or_nan(arr: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(arr), arr, np.nan)

    fig.add_trace(
        go.Scatter(x=fx, y=_finite_or_nan(rm.thermal_noise_rbw_dbm), name="Thermal Floor (RBW)", line=dict(color="#16a34a", width=2.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=_finite_or_nan(rm.p_recip_rbw_dbm),
            name="Reciprocal Mixing (RBW)",
            line=dict(color="#7e22ce", width=2.5),
            connectgaps=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=_finite_or_nan(rm.p_coch_rbw_dbm),
            name="Co-Channel + Nyquist-Aliased",
            line=dict(color="#ea580c", width=2.2, dash="dash"),
            connectgaps=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=_finite_or_nan(rm.p_tx_noise_rbw_dbm),
            name="TX Broadband Noise N_TX",
            line=dict(color="#dc2626", width=2.2, dash="dot"),
            connectgaps=False,
        ),
        row=1,
        col=1,
    )
    if np.any(np.isfinite(rm.adc_intrinsic_jitter_rbw_dbm)):
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=_finite_or_nan(rm.adc_intrinsic_jitter_rbw_dbm),
                name="ADC Intrinsic Jitter Floor",
                line=dict(color="#0284c7", width=1.8, dash="dashdot"),
                connectgaps=False,
            ),
            row=1,
            col=1,
        )

    if cosite_res.tx_harmonic_spurs:
        fig.add_trace(
            go.Scatter(
                x=[s.f_folded_hz / scale for s in cosite_res.tx_harmonic_spurs],
                y=[s.level_at_ant_dbm for s in cosite_res.tx_harmonic_spurs],
                mode="markers",
                name="TX-Emitted PA Harmonics",
                marker=dict(size=11, color="#dc2626", symbol="diamond"),
                text=[f"TX {s.blocker_id} HD{s.harmonic_order}" for s in cosite_res.tx_harmonic_spurs],
            ),
            row=2,
            col=1,
        )
    if cosite_res.rx_harmonic_spurs:
        fig.add_trace(
            go.Scatter(
                x=[s.f_folded_hz / scale for s in cosite_res.rx_harmonic_spurs],
                y=[s.level_at_ant_dbm for s in cosite_res.rx_harmonic_spurs],
                mode="markers",
                name="RX-Generated HD2/HD3",
                marker=dict(size=9, color="#2563eb", symbol="circle"),
                text=[f"RX {s.stage_id} HD{s.harmonic_order}" for s in cosite_res.rx_harmonic_spurs],
            ),
            row=2,
            col=1,
        )
    if cosite_res.oob_imd_products:
        fig.add_trace(
            go.Scatter(
                x=[p.f_folded_hz / scale for p in cosite_res.oob_imd_products],
                y=[p.p_ant_equiv_coh_dbm for p in cosite_res.oob_imd_products],
                mode="markers",
                name="OOB 2-Tone IMD (Coh)",
                marker=dict(size=10, color="#d97706", symbol="triangle-up"),
                text=[f"IM{p.order} {p.pair_id}" for p in cosite_res.oob_imd_products],
            ),
            row=2,
            col=1,
        )

    fig.update_xaxes(title_text=f"Tuned RF Frequency ({freq_unit})", title_standoff=6, row=1, col=1)
    fig.update_yaxes(title_text="RBW Level (dBm)", row=1, col=1)
    fig.update_xaxes(title_text=f"Folded IF / Spur Frequency ({freq_unit})", row=2, col=1)
    fig.update_yaxes(title_text="Ant-Equiv Spur (dBm)", row=2, col=1)
    return _apply_standard_layout(
        fig,
        title=(
            f"Co-Site Desense & Harmonic Breakdown — {cosite_res.profile_name} "
            f"(POI Loss={cosite_res.poi_loss_frac * 100:.1f}%)"
        ),
        height=640,
        margin_t=62,
        legend_bottom=True,
    )


def plot_pll_phase_noise_mask(
    lo: LO,
    *,
    f_loop_sweep: Sequence[float] | None = None,
    mask_offsets_hz: Sequence[float] | None = None,
    mask_dbc_hz: Sequence[float] | None = None,
    multiplier_n: int = 1,
    scan_trade: PLLLoopBWSweepResult | None = None,
) -> go.Figure:
    """Plot LO/PLL SSB Phase-Noise Mask vs ParametricPLL f_loop (and optional Scan Trade).

    Enforces ``layout.uirevision = "constant"``.
    """
    offsets = np.logspace(2, 8, 91)
    has_trade = scan_trade is not None
    fig = make_subplots(
        rows=2 if has_trade else 1,
        cols=1,
        vertical_spacing=0.22,
        specs=[[{}], [{"secondary_y": True}]] if has_trade else [[{}]],
        subplot_titles=(
            "SSB Phase Noise L(df) vs. Co-Site Mask",
            "ParametricPLL f_loop Trade: Scan Rate vs. Reciprocal Mixing",
        )
        if has_trade
        else ("SSB Phase Noise L(df) vs. Co-Site Mask",),
    )

    if lo.parametric_pll is not None and f_loop_sweep:
        palette = ["#2563eb", "#0f766e", "#d97706", "#7e22ce"]
        for i, flp in enumerate(f_loop_sweep):
            pll_i = lo.parametric_pll.model_copy(update={"f_loop_hz": float(flp)})
            lo_i = lo.model_copy(update={"parametric_pll": pll_i})
            pn_dbc = lo_i.eval_ssb_pn_dbc_hz(offsets, multiplier_n=multiplier_n)
            fig.add_trace(
                go.Scatter(
                    x=offsets,
                    y=pn_dbc,
                    name=f"f_loop={flp / 1e3:.0f} kHz (t_lock={pll_i.lock_time_s() * 1e6:.0f} us)",
                    line=dict(color=palette[i % len(palette)], width=2.2),
                ),
                row=1,
                col=1,
            )
    else:
        pn_dbc = lo.eval_ssb_pn_dbc_hz(offsets, multiplier_n=multiplier_n)
        fig.add_trace(
            go.Scatter(x=offsets, y=pn_dbc, name=f"{lo.id} SSB PN", line=dict(color="#2563eb", width=2.5)),
            row=1,
            col=1,
        )

    if mask_offsets_hz is not None and mask_dbc_hz is not None:
        fig.add_trace(
            go.Scatter(
                x=list(mask_offsets_hz),
                y=list(mask_dbc_hz),
                name="Co-Site PN Mask Limit",
                line=dict(color="#dc2626", width=2.5, dash="dash"),
            ),
            row=1,
            col=1,
        )

    fig.update_xaxes(type="log", title_text="Offset Frequency df (Hz)", row=1, col=1)
    fig.update_yaxes(title_text="SSB Phase Noise (dBc/Hz)", row=1, col=1)

    if scan_trade is not None:
        flx = scan_trade.f_loop_hz / 1e3
        fig.add_trace(
            go.Scatter(
                x=flx,
                y=scan_trade.scan_rate_thz_s,
                name="Scan Rate (THz/s)",
                line=dict(color="#0f766e", width=2.5),
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=flx,
                y=scan_trade.nf_deg_recip_db,
                name="Recip Mix NF Deg (dB)",
                line=dict(color="#dc2626", width=2.5, dash="dash"),
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
        fig.update_xaxes(title_text="PLL Loop Bandwidth f_loop (kHz)", row=2, col=1)
        fig.update_yaxes(title_text="Scan Rate (THz/s)", row=2, col=1, secondary_y=False)
        fig.update_yaxes(title_text="NF Deg (dB)", row=2, col=1, secondary_y=True)

    return _apply_standard_layout(
        fig,
        title=f"LO / ParametricPLL Phase-Noise Mask — {lo.id} (x{multiplier_n})",
        height=620 if has_trade else 440,
        margin_t=62,
        legend_bottom=True,
    )


def plot_aoa_tdoa_breakdown(
    coherence_res: CoherenceResult,
    *,
    snr_sweep: AOASNRSweepResult | None = None,
    tdoa_budget: TDOABudgetResult | None = None,
    freq_unit: str = "MHz",
    title_label: str | None = None,
) -> go.Figure:
    """Plot 3-domain AOA bearing error + SNR CRLB (and optional AOA vs Signal Power & TDOA curve).

    Enforces ``layout.uirevision = "constant"``.
    """
    scale = 1e6 if freq_unit == "MHz" else 1e9
    fx = coherence_res.freqs_rf_hz / scale
    has_snr = snr_sweep is not None
    has_tdoa = tdoa_budget is not None
    n_rows = 1 + int(has_snr) + int(has_tdoa)

    titles = ["AOA Error Domain Separation (Calibrated RX vs Antenna Manifold vs Heading vs SNR CRLB)"]
    if has_snr:
        assert snr_sweep is not None
        titles.append(f"AOA Error vs. Terminal Signal Power @ {snr_sweep.freq_hz / 1e6:.1f} MHz")
    if has_tdoa:
        titles.append("Distributed TDOA Range-Difference Error vs. RF Frequency (m)")

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        vertical_spacing=0.15 if n_rows == 2 else 0.16,
        subplot_titles=tuple(titles),
    )

    fig.add_trace(
        go.Scatter(
            x=fx,
            y=coherence_res.aoa_rx_calibrated_deg,
            name="Calibrated RX Residual (deg)",
            line=dict(color="#2563eb", width=2.2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=coherence_res.aoa_antenna_manifold_deg,
            name="Uncalibrated Ant Manifold (deg)",
            line=dict(color="#d97706", width=2.2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=coherence_res.aoa_heading_alignment_deg,
            name="Platform Heading Alignment (deg)",
            line=dict(color="#7e22ce", width=2.0, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=coherence_res.aoa_snr_crlb_deg,
            name="Thermal SNR CRLB Floor (deg)",
            line=dict(color="#0f766e", width=2.2, dash="dashdot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=coherence_res.aoa_total_rms_deg,
            name="Total RMS AOA Error (deg)",
            line=dict(color="#dc2626", width=3.0),
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text=f"RF Frequency ({freq_unit})", row=1, col=1)
    fig.update_yaxes(title_text="RMS AOA Error (deg)", row=1, col=1)

    next_row = 2
    if snr_sweep is not None:
        fig.add_trace(
            go.Scatter(
                x=snr_sweep.signal_power_dbm,
                y=snr_sweep.aoa_snr_crlb_deg,
                name="SNR CRLB Floor",
                line=dict(color="#0f766e", width=2.2, dash="dash"),
            ),
            row=next_row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=snr_sweep.signal_power_dbm,
                y=snr_sweep.aoa_hardware_floor_deg,
                name="Hardware + Manifold Floor",
                line=dict(color="#2563eb", width=2.0, dash="dot"),
            ),
            row=next_row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=snr_sweep.signal_power_dbm,
                y=snr_sweep.aoa_total_rms_deg,
                name="Total AOA vs P_sig",
                line=dict(color="#dc2626", width=2.6),
            ),
            row=next_row,
            col=1,
        )
        fig.update_xaxes(title_text="Terminal Signal Power (dBm)", row=next_row, col=1)
        fig.update_yaxes(title_text="RMS AOA Error (deg)", row=next_row, col=1)
        next_row += 1

    if tdoa_budget is not None:
        ft = tdoa_budget.freqs_rf_hz / scale
        fig.add_trace(
            go.Scatter(
                x=ft,
                y=tdoa_budget.range_diff_error_m,
                name="TDOA Total Range-Diff Error (m)",
                line=dict(color="#4f46e5", width=2.6),
            ),
            row=next_row,
            col=1,
        )
        if hasattr(tdoa_budget, "crlb_timing_s") and tdoa_budget.crlb_timing_s is not None:
            crlb_m = np.asarray(tdoa_budget.crlb_timing_s, dtype=float) * 299792458.0
            fig.add_trace(
                go.Scatter(
                    x=ft,
                    y=crlb_m,
                    name="TDOA Thermal CRLB (m)",
                    line=dict(color="#0d9488", width=2.0, dash="dash"),
                ),
                row=next_row,
                col=1,
            )
        fig.update_xaxes(title_text=f"RF Frequency ({freq_unit})", row=next_row, col=1)
        tdoa_vals = np.asarray(tdoa_budget.range_diff_error_m, dtype=float)
        finite_tdoa = tdoa_vals[np.isfinite(tdoa_vals)]
        if finite_tdoa.size > 0:
            y_med = float(np.median(finite_tdoa))
            y_span = float(np.max(finite_tdoa) - np.min(finite_tdoa))
            if y_span < 0.01 * max(abs(y_med), 1.0):
                pad = max(0.05 * abs(y_med), 0.5)
                fig.update_yaxes(
                    title_text="Range-Diff Error (m)",
                    range=[max(0.0, y_med - pad), y_med + pad],
                    row=next_row,
                    col=1,
                )
            else:
                fig.update_yaxes(title_text="Range-Diff Error (m)", row=next_row, col=1)
        else:
            fig.update_yaxes(title_text="Range-Diff Error (m)", row=next_row, col=1)

    lbl_hdr = title_label or coherence_res.array_id
    return _apply_standard_layout(
        fig,
        title=f"Multi-Channel DF Coherence & AOA/TDOA Breakdown — {lbl_hdr}",
        height=460 if n_rows == 1 else (620 if n_rows == 2 else 780),
        margin_t=82,
        legend_bottom=True,
    )


# ---------------------------------------------------------------------------
# 8. Phase 4 Plots: OAT Tornado Risk Register & Monte Carlo Distributions
# ---------------------------------------------------------------------------
_FIDELITY_COLORS: dict[Fidelity, str] = {
    Fidelity.ESTIMATED: "#dc2626",
    Fidelity.DATASHEET: "#d97706",
    Fidelity.SPARAM: "#2563eb",
    Fidelity.EVB_MEASURED: "#16a34a",
}


def plot_tornado_risk(
    tornado: TornadoResult,
    *,
    top_n: int = 12,
    title: str | None = None,
) -> go.Figure:
    """Plot horizontal diverging OAT sensitivity Tornado bars color-coded by stage fidelity.

    Enforces ``layout.uirevision = "constant"``.
    """
    fig = go.Figure()
    items = list(tornado.entries[: max(1, top_n)])
    items.reverse()  # Highest impact at top of y-axis

    nom = float(tornado.nominal_metric)
    ordered_categories = [f"{e.stage_id}.{e.parameter}" for e in items]
    for fid in (Fidelity.ESTIMATED, Fidelity.DATASHEET, Fidelity.SPARAM, Fidelity.EVB_MEASURED):
        sub = [e for e in items if e.fidelity == fid]
        if not sub:
            continue
        fig.add_trace(
            go.Bar(
                y=[f"{e.stage_id}.{e.parameter}" for e in sub],
                x=[e.high_metric - e.low_metric for e in sub],
                base=[e.low_metric for e in sub],
                orientation="h",
                name=fid.value,
                marker_color=_FIDELITY_COLORS[fid],
                customdata=[
                    (
                        e.delta_label,
                        e.evb_priority_score,
                        ", ".join(e.active_warnings) or "none",
                        e.high_metric,
                        e.swing_abs,
                    )
                    for e in sub
                ],
                hovertemplate=(
                    "<b>%{y}</b> (" + fid.value + ")<br>"
                    f"Range: %{{base:.2f}} .. %{{customdata[3]:.2f}} (Δ %{{customdata[4]:.2f}} {tornado.unit})<br>"
                    "Perturb: %{customdata[0]} | EVB Prio: %{customdata[1]:.2f}<br>"
                    "Warnings: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    if tornado.target_metric != "AOA":
        fig.add_vline(
            x=nom,
            line_dash="solid",
            line_color="#0f172a",
            annotation_text=f"Nominal = {nom:.2f} {tornado.unit}",
            annotation_position="top right",
            annotation_yshift=10,
            annotation_font=dict(size=10, color="#0f172a"),
        )

    fig = _apply_standard_layout(
        fig,
        title=title or f"OAT Tornado Sensitivity ({tornado.target_metric}) — {tornado.chain_name}",
        x_title=f"{tornado.target_metric} ({tornado.unit})",
        y_title="Stage Parameter",
        height=max(390, 150 + 34 * len(items)),
        margin_t=74,
        hovermode="closest",
    )
    fig.update_yaxes(categoryorder="array", categoryarray=ordered_categories)
    fig.update_layout(barmode="overlay")
    return fig


def plot_monte_carlo_distributions(
    mc: MonteCarloResult,
    metric: str = "NF_IEEE",
    *,
    title: str | None = None,
) -> go.Figure:
    """Plot linear-domain-aggregated Monte Carlo histogram + 5%/50%/95% & 3-sigma markers.

    Enforces ``layout.uirevision = "constant"``.
    """
    if metric not in mc.distributions:
        raise KeyError(f"Metric '{metric}' not found in MonteCarloResult distributions.")
    dist = mc.distributions[metric]
    fig = go.Figure()

    if dist.samples is not None and np.any(np.isfinite(dist.samples)):
        vals = dist.samples[np.isfinite(dist.samples)]
        fig.add_trace(
            go.Histogram(
                x=vals,
                nbinsx=min(40, max(10, vals.size // 20)),
                name=f"{metric} ({mc.n_trials} trials)",
                marker_color="#2563eb",
                opacity=0.75,
            )
        )
    else:
        # Render +/-3sigma confidence summary bar when raw sample arrays were omitted
        fig.add_trace(
            go.Bar(
                x=[dist.plus_3sigma - dist.minus_3sigma],
                y=[metric],
                base=[dist.minus_3sigma],
                orientation="h",
                name="Linear +/-3sigma Envelope",
                marker_color="rgba(37,99,235,0.45)",
            )
        )

    if math.isfinite(dist.mean):
        fig.add_vline(
            x=dist.mean,
            line_color="#0f172a",
            line_width=2.5,
            annotation_text=f"Mean={dist.mean:.2f} {dist.unit}",
        )
    if math.isfinite(dist.p05) and math.isfinite(dist.p95):
        fig.add_vrect(
            x0=dist.p05,
            x1=dist.p95,
            fillcolor="rgba(22,163,74,0.12)",
            line_width=0,
            annotation_text="5%-95%",
        )
    if math.isfinite(dist.minus_3sigma) and math.isfinite(dist.plus_3sigma):
        fig.add_vline(
            x=dist.minus_3sigma,
            line_dash="dot",
            line_color="#64748b",
            annotation_text="-3σ",
            annotation_position="top",
            annotation_font=dict(size=10, color="#64748b"),
        )
        fig.add_vline(
            x=dist.plus_3sigma,
            line_dash="dot",
            line_color="#64748b",
            annotation_text="+3σ",
            annotation_position="top",
            annotation_font=dict(size=10, color="#64748b"),
        )
    if dist.spec_limit is not None:
        y_str = f" (Yield={dist.yield_pct:.1f}%)" if dist.yield_pct is not None else ""
        fig.add_vline(
            x=dist.spec_limit,
            line_dash="dash",
            line_color="#dc2626",
            line_width=2.5,
            annotation_text=f"Spec={dist.spec_limit:.2f}{y_str}",
        )

    return _apply_standard_layout(
        fig,
        title=title or f"Monte Carlo Distribution: {metric} (N={mc.n_trials}, seed={mc.seed})",
        x_title=f"{metric} ({dist.unit})",
        y_title="Trial Count" if dist.samples is not None else "Envelope",
        height=410,
    )


def plot_coherence_phase_mechanisms(
    coherence_res: CoherenceResult,
    *,
    rtbw_hz: float,
    rf_delay_limit_deg: float | None = None,
    mapped_adc_freqs_hz: np.ndarray | Sequence[float] | None = None,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot ADC Clock-Skew Phase and RF Path-Delay Phase Excursion (±RTBW/2) as separate mechanisms.

    Enforces ``layout.uirevision = "constant"``.
    """
    scale = 1e6 if freq_unit == "MHz" else 1e9
    fx = np.asarray(coherence_res.freqs_rf_hz, dtype=float) / scale
    fig = go.Figure()

    if coherence_res.clock_skew_available:
        adc_f = (
            np.asarray(mapped_adc_freqs_hz, dtype=float) / scale
            if mapped_adc_freqs_hz is not None
            else fx
        )
        hover_txt = [
            f"RF={f_rf:.2f} {freq_unit} | ADC Input={f_if:.2f} {freq_unit} | Skew={val:.3f} deg"
            for f_rf, f_if, val in zip(fx, adc_f, coherence_res.clock_skew_phase_deg)
        ]
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=coherence_res.clock_skew_phase_deg,
                name="ADC Clock-Skew Phase (deg, at ADC input freq)",
                mode="lines+markers",
                line=dict(color="#2563eb", width=2.5),
                text=hover_txt,
                hoverinfo="text",
            )
        )
    else:
        fig.add_annotation(
            x=0.5,
            y=0.88,
            xref="paper",
            yref="paper",
            text=f"ADC Clock-Skew Phase unavailable: {coherence_res.clock_skew_unavailable_reason or 'No ADC endpoint'}",
            showarrow=False,
            font=dict(size=11, color="#b45309"),
            bgcolor="rgba(254, 243, 199, 0.85)",
            bordercolor="#f59e0b",
            borderwidth=1,
        )

    fig.add_trace(
        go.Scatter(
            x=fx,
            y=coherence_res.rf_coax_slope_phase_deg,
            name=f"RF Delay Excursion ±RTBW/2 (RTBW={rtbw_hz / 1e6:.3g} MHz)",
            mode="lines+markers",
            line=dict(color="#0f766e", width=2.5, dash="dash"),
        )
    )

    if rf_delay_limit_deg is not None and math.isfinite(float(rf_delay_limit_deg)):
        fig.add_hline(
            y=float(rf_delay_limit_deg),
            line_dash="dot",
            line_color="#dc2626",
            line_width=2.0,
            annotation_text=f"RF Delay Limit ({float(rf_delay_limit_deg):.2f} deg)",
        )

    return _apply_standard_layout(
        fig,
        title="Coherence Phase Mechanisms: ADC Clock Skew vs. RF Path Delay (±RTBW/2)",
        x_title=f"RF Frequency ({freq_unit})",
        y_title="Phase Error / Excursion (deg)",
        height=390,
        margin_t=60,
        legend_bottom=True,
    )


def plot_comparison_traces(
    comparison: ComparisonRecord,
    metric: str,
    *,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot Candidate A vs. Candidate B traces and pointwise (B - A) delta over common comparable points.

    Enforces ``layout.uirevision = "constant"``.
    """
    mc = comparison.metrics.get(metric)
    if mc is None:
        return plot_empty_state(f"Comparison: {metric}", f"Metric '{metric}' is not present in this comparison.")
    if not mc.delta_available or not mc.common_freqs_hz:
        a_str = f"{mc.worst_a:.2f} {mc.units_value}" if mc.worst_a is not None else "N/A"
        b_str = f"{mc.worst_b:.2f} {mc.units_value}" if mc.worst_b is not None else "N/A"
        return plot_empty_state(
            f"Comparison: {metric} (Delta Unavailable)",
            f"{mc.delta_unavailable_reason or 'No comparable overlap.'} (A={a_str}, B={b_str})",
        )

    scale = 1e6 if freq_unit == "MHz" else 1e9
    fx = np.asarray(mc.common_freqs_hz, dtype=float) / scale
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            f"{metric} ({mc.units_value}) — {comparison.design_a_name} vs. {comparison.design_b_name}",
            f"Pointwise Delta (B − A, {mc.units_delta})",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=mc.values_a,
            name=f"A: {comparison.design_a_name}",
            mode="lines+markers",
            line=dict(color="#2563eb", width=2.2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=mc.values_b,
            name=f"B: {comparison.design_b_name}",
            mode="lines+markers",
            line=dict(color="#ea580c", width=2.2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=mc.pointwise_deltas,
            name=f"Delta B − A ({mc.units_delta})",
            mode="lines+markers",
            line=dict(color="#0f766e", width=2.2),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#64748b", row=2, col=1)
    fig.update_yaxes(title_text=f"{metric} ({mc.units_value})", row=1, col=1)
    fig.update_yaxes(title_text=f"Δ ({mc.units_delta})", row=2, col=1)
    fig.update_xaxes(title_text=f"RF Frequency ({freq_unit})", row=2, col=1)

    return _apply_standard_layout(
        fig,
        title=f"Candidate Comparison: {metric} ({comparison.mode.replace('_', ' ').title()})",
        height=480,
        margin_t=62,
        legend_bottom=True,
    )


def plot_image_rejection(spur_res: SpurPlanResult, *, target_db: float = 70.0) -> go.Figure:
    """Plot modeled mixer image rejection vs. RF frequency against reference advisory/target limits."""
    freqs = np.asarray(spur_res.freqs_rf_hz, dtype=float)
    im_db = np.asarray(spur_res.image_rejection_db, dtype=float)
    finite = np.isfinite(im_db)
    if freqs.size == 0 or not np.any(finite):
        return plot_empty_state(
            "Image Rejection vs. RF Frequency",
            "No active mixer image rejection trace (Direct-RF or mixerless topology).",
        )
    fx = freqs / 1e6
    f_unit = "MHz"
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=fx[finite],
            y=im_db[finite],
            mode="lines+markers",
            name="Modeled Image Rejection (dB)",
            line=dict(color="#0f766e", width=2.4),
            marker=dict(size=6),
        )
    )
    min_idx = int(np.nanargmin(im_db))
    min_val = float(im_db[min_idx])
    fig.add_trace(
        go.Scatter(
            x=[float(fx[min_idx])],
            y=[min_val],
            mode="markers+text",
            name="Worst Image Rejection",
            text=[f"Min {min_val:.1f} dB"],
            textposition="bottom center" if min_val > 30 else "top center",
            marker=dict(symbol="diamond", size=10, color="#dc2626" if min_val < 40.0 else "#d97706"),
        )
    )
    fig.add_hline(
        y=float(target_db),
        line_dash="dot",
        line_color="#dc2626",
        annotation_text=f"Reference Target ({target_db:g} dB)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=40.0,
        line_dash="dash",
        line_color="#d97706",
        annotation_text="Low-Rejection Warning (40 dB)",
        annotation_position="bottom left",
    )
    fig.update_xaxes(title_text=f"RF Frequency ({f_unit})")
    fig.update_yaxes(title_text="Image Rejection (dB)")
    return _apply_standard_layout(
        fig,
        title=f"Mixer Image Rejection vs. RF Frequency (Min = {min_val:.1f} dB @ {float(fx[min_idx]):.4g} {f_unit})",
        height=320,
        margin_t=56,
        legend_bottom=True,
    )
