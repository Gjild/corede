"""Interactive Plotly visualizations for corede (Phase 1).

Implements SPEC_v10 Section 3.8:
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

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from engine.budget import BandBudgetResult, resolve_adc_fullscale
from engine.cascade import (
    AGCSweepResult,
    CascadeResult,
    LPIAuditResult,
    _interp_power_table_w,
    dbm_to_w,
    lin_to_db,
    w_to_dbm,
)
from engine.coherence import AOASNRSweepResult, CoherenceResult, PLLLoopBWSweepResult
from engine.compare import ChainDiffResult, Sweep1DResult, Sweep2DResult
from engine.cosite import CoSiteResult
from engine.models import ADC, K_BOLTZMANN, LO, Chain, Fidelity, RequirementSpec
from engine.montecarlo import MonteCarloResult, TornadoResult
from engine.spurs import SpurPlanResult
from render.tables import StageTableData


def _apply_standard_layout(
    fig: go.Figure,
    *,
    title: str,
    x_title: str,
    y_title: str,
    height: int = 440,
) -> go.Figure:
    """Apply consistent theme and mandatory uirevision='constant' to every Plotly figure."""
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        template="plotly_white",
        uirevision="constant",
        hovermode="x unified",
        margin=dict(l=60, r=45, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return fig


def _per_stage_level_traces(
    chain: Chain,
    result: CascadeResult,
    *,
    freq_idx: int,
    max_blocker_dbm: float,
) -> dict[str, object]:
    """Compute exact delivered per-stage Signal MDS, Thermal Noise, Blocker, IP1dB, and IIP3."""
    n_stages = len(chain.stages)
    x_labels = [st.id for st in chain.stages] + ["ADC / Load"]

    mds_ant_dbm = float(result.mds_rbw_dbm[freq_idx])

    # Wave-derived delivered signal & max-blocker envelopes at each stage input + final load
    gt_nodes_lin = np.empty((n_stages + 1,), dtype=float)
    if n_stages > 0:
        gt_nodes_lin[:n_stages] = result.g_t_cum_to_stage[:, freq_idx]
    gt_nodes_lin[n_stages] = result.g_t_tot[freq_idx]
    gt_nodes_db = lin_to_db(np.maximum(gt_nodes_lin, 1e-30))

    signal_mds_dbm = mds_ant_dbm + gt_nodes_db
    blocker_env_dbm = max_blocker_dbm + gt_nodes_db

    # Exact delivered thermal noise floor at each stage input + final load:
    # N_del,k(B) = k_B * B * T_avail,k * (G_T^(0..k-1) / prod_{j<k} G_A,j)
    t_avail_nodes = np.empty((n_stages + 1,), dtype=float)
    ga_cum_nodes = np.ones((n_stages + 1,), dtype=float)

    t_curr = float(result.t_ant_sig_k[freq_idx])
    ga_cum = 1.0

    # Support M=0 (Direct-RF), M=1 (Single-Superhet), and M=2 (Dual-Superhet) mixer image folding
    mixer_indices = [
        i for i, st in enumerate(chain.stages) if st.kind == "mixer" and not st.bypassed
    ]

    for k in range(n_stages):
        t_avail_nodes[k] = t_curr
        ga_cum_nodes[k] = ga_cum
        if k in mixer_indices:
            m_pos = mixer_indices.index(k)
            if m_pos == 0:
                img_pct_arr = result.image1_t_sys_contrib_pct if result.image1_t_sys_contrib_pct is not None else result.image_t_sys_contrib_pct
            else:
                img_pct_arr = result.image2_t_sys_contrib_pct if result.image2_t_sys_contrib_pct is not None else np.zeros_like(result.t_sys_k)
            t_im_fold = float(img_pct_arr[freq_idx] / 100.0 * result.t_sys_k[freq_idx])
            t_out_im_over_rirm = t_im_fold * ga_cum
            t_curr = (t_curr + t_out_im_over_rirm + float(result.t_e_stage_k[k, freq_idx])) * float(
                result.g_a_stage[k, freq_idx]
            )
        else:
            t_curr = (t_curr + float(result.t_e_stage_k[k, freq_idx])) * float(
                result.g_a_stage[k, freq_idx]
            )
        ga_cum *= float(result.g_a_stage[k, freq_idx])

    t_avail_nodes[n_stages] = t_curr
    ga_cum_nodes[n_stages] = ga_cum

    mismatch_ratio = gt_nodes_lin / np.maximum(ga_cum_nodes, 1e-300)
    t_del_nodes = t_avail_nodes * mismatch_ratio
    noise_rbw_dbm = w_to_dbm(K_BOLTZMANN * chain.rbw_hz * t_del_nodes)
    noise_rtbw_dbm = w_to_dbm(K_BOLTZMANN * chain.rtbw_hz * t_del_nodes)

    # Delivered IP1dB and IIP3 markers (consistent with Eq #6: *_del = *_50 * (1 - |S11|^2))
    ip1db_del_dbm: list[float | None] = []
    iip3_del_dbm: list[float | None] = []
    for k, st in enumerate(chain.stages):
        if st.bypassed:
            ip1db_del_dbm.append(None)
            iip3_del_dbm.append(None)
            continue
        mismatch_50 = 1.0 - abs(result.s11_stage[k, freq_idx]) ** 2
        if not math.isfinite(mismatch_50) or mismatch_50 <= 0.0:
            ip1db_del_dbm.append(None)
            iip3_del_dbm.append(None)
            continue
        f_stage_hz = (
            float(result.stage_freqs_hz[k][freq_idx])
            if k < len(result.stage_freqs_hz)
            else float(result.freqs_rf_hz[freq_idx])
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

    return {
        "x_labels": x_labels,
        "signal_mds_dbm": signal_mds_dbm,
        "noise_rbw_dbm": noise_rbw_dbm,
        "noise_rtbw_dbm": noise_rtbw_dbm,
        "blocker_env_dbm": blocker_env_dbm,
        "ip1db_del_dbm": ip1db_del_dbm,
        "iip3_del_dbm": iip3_del_dbm,
    }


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
) -> go.Figure:
    """Plot the Stage-by-Stage RF Level Ladder on a shared dBm axis (SPEC_v10 §3.8).

    Enforces ``layout.uirevision = "constant"``.
    """
    n_freq = result.freqs_rf_hz.size
    if not (0 <= freq_idx < n_freq):
        raise IndexError(f"freq_idx={freq_idx} out of range for {n_freq} frequencies.")

    traces = _per_stage_level_traces(chain, result, freq_idx=freq_idx, max_blocker_dbm=max_blocker_dbm)
    x_labels: list[str] = traces["x_labels"]  # type: ignore[assignment]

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
            name=f"Max Blocker ({max_blocker_dbm:.0f} dBm in)",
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
                name=f"Thermal Noise (RTBW={chain.rtbw_hz / 1e6:.1f} MHz)",
                line=dict(color="#0284c7", width=2, dash="dot"),
                marker=dict(size=6),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=traces["noise_rbw_dbm"],
            mode="lines+markers",
            name=f"Thermal Noise (RBW={chain.rbw_hz / 1e3:.1f} kHz)",
            line=dict(color="#2563eb", width=2, dash="dash"),
            marker=dict(size=6),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=traces["signal_mds_dbm"],
            mode="lines+markers",
            name=f"Signal MDS (SNR={chain.snr_min_db:.1f} dB)",
            line=dict(color="#16a34a", width=3),
            marker=dict(size=7),
        )
    )

    # ADC full-scale & NSD horizontal references
    adc_eff = adc or chain.adc
    if adc_eff is not None and (adc_eff.v_fs_pp_v is not None or adc_eff.p_fs_dbm is not None):
        p_fs_dbm, _, adc_nsd_dbm_hz, _ = resolve_adc_fullscale(adc_eff)
        adc_noise_rbw = adc_nsd_dbm_hz + 10.0 * math.log10(chain.rbw_hz)
        adc_noise_rtbw = adc_nsd_dbm_hz + 10.0 * math.log10(chain.rtbw_hz)

        fig.add_hline(
            y=p_fs_dbm,
            line_dash="dashdot",
            line_color="#991b1b",
            annotation_text=f"ADC P_FS ({p_fs_dbm:+.1f} dBm)",
            annotation_position="top right",
        )
        fig.add_hline(
            y=adc_noise_rbw,
            line_dash="dot",
            line_color="#1e40af",
            annotation_text=f"ADC NSD@RBW ({adc_noise_rbw:.1f} dBm)",
            annotation_position="bottom right",
        )
        if show_rtbw_noise:
            fig.add_hline(
                y=adc_noise_rtbw,
                line_dash="dot",
                line_color="#0369a1",
                annotation_text=f"ADC NSD@RTBW ({adc_noise_rtbw:.1f} dBm)",
                annotation_position="top left",
            )

    # ID-aligned A/B Baseline Ghost Overlay
    if diff_result is not None:
        tr_a = _per_stage_level_traces(
            diff_result.chain_a,
            diff_result.result_a,
            freq_idx=freq_idx,
            max_blocker_dbm=max_blocker_dbm,
        )
        a_labels: list[str] = tr_a["x_labels"]  # type: ignore[assignment]
        a_idx_by_id = {lbl: idx for idx, lbl in enumerate(a_labels)}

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
                mode="lines+markers",
                name="Max Blocker (Baseline A)",
                line=dict(color="rgba(234, 88, 12, 0.45)", width=2, dash="dash"),
                marker=dict(symbol="circle-open", size=6),
                connectgaps=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=noi_a,
                mode="lines+markers",
                name="Thermal Noise RBW (Baseline A)",
                line=dict(color="rgba(37, 99, 235, 0.45)", width=2, dash="dash"),
                marker=dict(symbol="circle-open", size=6),
                connectgaps=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels,
                y=mds_a,
                mode="lines+markers",
                name="Signal MDS (Baseline A)",
                line=dict(color="rgba(22, 163, 74, 0.45)", width=2, dash="dash"),
                marker=dict(symbol="circle-open", size=6),
                connectgaps=False,
            )
        )

    freq_mhz = float(result.freqs_rf_hz[freq_idx]) / 1e6
    return _apply_standard_layout(
        fig,
        title=f"Stage-by-Stage RF Level Ladder — {chain.name} @ {freq_mhz:.2f} MHz",
        x_title="Stage Input Reference Plane (ID-Aligned)",
        y_title="Delivered Level / Limit (dBm)",
        height=480,
    )


# ---------------------------------------------------------------------------
# 2. Thermal SFDR Dynamic-Range Waterfall
# ---------------------------------------------------------------------------
def plot_sfdr_waterfall(
    result: CascadeResult,
    *,
    spec: RequirementSpec | None = None,
    baseline_result: CascadeResult | None = None,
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
                name="Effective SFDR Ceiling (dB)",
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
                y=baseline_result.sfdr3_thermal_db,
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
    return _apply_standard_layout(
        fig,
        title="Thermal Dynamic-Range Waterfall (RBW Sensitivity & SFDR)",
        x_title=f"RF Frequency ({freq_unit})",
        y_title="Level (dBm)",
        height=540,
    )


# ---------------------------------------------------------------------------
# 3. Frequency Response (Gain Window + NF / T_sys)
# ---------------------------------------------------------------------------
def plot_frequency_response(
    result: CascadeResult,
    *,
    budget_band: BandBudgetResult | None = None,
    baseline_result: CascadeResult | None = None,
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
                y=baseline_result.g_t_tot_db,
                name="G_T (Baseline A)",
                line=dict(color="rgba(37, 99, 235, 0.4)", dash="dash"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=f0_x,
                y=baseline_result.nf_ieee_db,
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
    return _apply_standard_layout(
        fig,
        title="Frequency Response & Noise Performance",
        x_title=f"RF Frequency ({freq_unit})",
        y_title="Gain (dB)",
        height=540,
    )


# ---------------------------------------------------------------------------
# 4. 1D Parametric Trade-Space Sweep
# ---------------------------------------------------------------------------
def plot_sweep_1d(
    sweep_result: Sweep1DResult,
    *,
    ref_freq_idx: int = 0,
    x_label: str | None = None,
) -> go.Figure:
    """Plot 1D trade-space sweep (NF vs IIP3 and SFDR3 vs P1dB Margin) with feasible shading."""
    x = sweep_result.values
    f = ref_freq_idx
    label = x_label or sweep_result.param_path

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        subplot_titles=("NF_IEEE vs. IIP3 Trade-Off", "Thermal SFDR3 & Worst-Case P1dB Margin"),
    )

    fig.add_trace(
        go.Scatter(x=x, y=sweep_result.nf_ieee_db[:, f], name="NF_IEEE (dB)", line=dict(color="#dc2626", width=2.5)),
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

    # Shade contiguous feasible intervals when feasible_mask is present
    if sweep_result.feasible_mask is not None:
        feas = sweep_result.feasible_mask[:, f]
        in_seg = False
        x0 = float(x[0])
        for idx, ok in enumerate(feas):
            if ok and not in_seg:
                in_seg = True
                x0 = float(x[idx])
            elif not ok and in_seg:
                in_seg = False
                x1 = float(x[idx - 1])
                fig.add_vrect(x0=x0, x1=x1, fillcolor="rgba(34, 197, 94, 0.14)", line_width=0)
        if in_seg:
            fig.add_vrect(x0=x0, x1=float(x[-1]), fillcolor="rgba(34, 197, 94, 0.14)", line_width=0)

    fig.update_yaxes(title_text="NF_IEEE (dB)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="IIP3 (dBm)", row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="SFDR3 (dB)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Min P1dB Margin (dB)", row=2, col=1, secondary_y=True)
    freq_mhz = float(sweep_result.freqs_hz[f]) / 1e6
    return _apply_standard_layout(
        fig,
        title=f"1D Parametric Trade Sweep: {label} @ {freq_mhz:.2f} MHz",
        x_title=label,
        y_title="NF_IEEE (dB)",
        height=540,
    )


# ---------------------------------------------------------------------------
# 5. Closed-Sum Bottleneck Breakdown
# ---------------------------------------------------------------------------
def plot_bottleneck_breakdown(table: StageTableData) -> go.Figure:
    """Plot closed-sum NF %, T_sys %, and IIP3 % attribution per stage."""
    rows = [r for r in table.rows if r.row_kind != "total"]
    labels = [r.label for r in rows]
    nf_vals = [r.nf_contrib_pct or 0.0 for r in rows]
    tsys_vals = [r.t_sys_contrib_pct or 0.0 for r in rows]
    iip3_vals = [r.iip3_contrib_pct or 0.0 for r in rows]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=nf_vals, name="NF Contrib % (T_rx)", marker_color="#dc2626"))
    fig.add_trace(go.Bar(x=labels, y=tsys_vals, name="T_sys Contrib % (incl. T_ant)", marker_color="#d97706"))
    fig.add_trace(go.Bar(x=labels, y=iip3_vals, name="IIP3 Contrib %", marker_color="#7e22ce"))
    fig.update_layout(barmode="group")
    return _apply_standard_layout(
        fig,
        title=f"Closed-Sum Bottleneck Attribution @ {table.freq_hz / 1e6:.2f} MHz",
        x_title="Stage / Noise Source",
        y_title="Contribution (%)",
        height=400,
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
) -> go.Figure:
    """Plot 2D trade-space heatmap + Pareto frontier (NF vs IIP3) with uirevision='constant'."""
    f = ref_freq_idx
    z = getattr(sweep2d, metric)[:, :, f].T  # shape (n_y, n_x) for Plotly Heatmap

    fig = make_subplots(
        rows=1,
        cols=2 if show_pareto else 1,
        horizontal_spacing=0.12,
        subplot_titles=(
            f"{metric} Surface @ {sweep2d.freqs_hz[f] / 1e6:.1f} MHz",
            "NF_IEEE vs. IIP3 Pareto Frontier",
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
            colorbar=dict(title=metric, x=0.44 if show_pareto else 1.02),
            name=metric,
        ),
        row=1,
        col=1,
    )
    if sweep2d.feasible_mask is not None:
        feas_pts = np.argwhere(sweep2d.feasible_mask[:, :, f])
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
        fig.add_trace(
            go.Scatter(
                x=nf_all,
                y=i3_all,
                mode="markers",
                name="Grid Points",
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
            fig.add_trace(
                go.Scatter(
                    x=p_nf[order],
                    y=p_i3[order],
                    mode="lines+markers",
                    name="Pareto Front",
                    line=dict(color="#16a34a", width=2.5),
                    marker=dict(size=10, color="#16a34a"),
                ),
                row=1,
                col=2,
            )
        fig.update_xaxes(title_text="NF_IEEE (dB)", row=1, col=2)
        fig.update_yaxes(title_text="IIP3 (dBm)", row=1, col=2)

    fig.update_xaxes(title_text=sweep2d.param_path_x, row=1, col=1)
    fig.update_yaxes(title_text=sweep2d.param_path_y, row=1, col=1)
    return _apply_standard_layout(
        fig,
        title=f"2D Trade Sweep: {sweep2d.param_path_x} vs. {sweep2d.param_path_y}",
        x_title=sweep2d.param_path_x,
        y_title=sweep2d.param_path_y,
        height=470,
    )


def plot_agc_sweep(
    agc_tracking: AGCSweepResult,
    agc_frozen: AGCSweepResult | None = None,
) -> go.Figure:
    """Plot tracking vs. dwell_frozen AGC P_out, NF, SFDR3, and compression curves."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=("Output Power & Compression Transfer", "Instantaneous NF_IEEE & SFDR3"),
    )
    x = agc_tracking.p_in_dbm
    fig.add_trace(
        go.Scatter(x=x, y=agc_tracking.p_out_dbm, name="P_out (Tracking)", line=dict(color="#2563eb", width=2.5)),
        row=1,
        col=1,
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
        )
        fig.add_trace(
            go.Scatter(
                x=xf,
                y=agc_frozen.compression_db,
                name="Compression dB (Dwell-Frozen)",
                line=dict(color="#991b1b", dash="dot"),
            ),
            row=1,
            col=1,
        )

    fig.update_yaxes(title_text="Level / Comp (dBm / dB)", row=1, col=1)
    fig.update_yaxes(title_text="NF / SFDR3 (dB)", row=2, col=1)
    return _apply_standard_layout(
        fig,
        title=f"AGC Transfer & Compression @ {agc_tracking.freq_hz / 1e6:.2f} MHz",
        x_title="Input Signal / Blocker Power (dBm)",
        y_title="Level (dBm)",
        height=520,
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
            f"{e.state_name}: {e.emitter_id} ({e.freq_hz / 1e9:.2f} GHz)"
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
    return _apply_standard_layout(
        fig,
        title=f"Multi-State LPI Reverse-Isolation Audit (Worst={lpi_result.worst_case_emission_dbm:+.1f} dBm)",
        x_title="Gain State & Internal Emitter",
        y_title="Antenna-Port Emission (dBm)",
        height=430,
    )


# ---------------------------------------------------------------------------
# 7. Phase 3 Plots: Co-Site Desense, PLL Phase Noise Mask, AOA/TDOA Breakdown
# ---------------------------------------------------------------------------
def plot_cosite_desense_breakdown(
    cosite_res: CoSiteResult,
    *,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot Co-Site Desense Breakdown cleanly separating TX Noise/Harmonics vs RX Mechanisms.

    Enforces ``layout.uirevision = "constant"``.
    """
    scale = 1e6 if freq_unit == "MHz" else 1e9
    rm = cosite_res.reciprocal_mixing
    fx = rm.freqs_rf_hz / scale

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Antenna-Referred RBW Noise & Desense Breakdown (dBm)",
            "TX-Emitted Harmonics vs RX-Generated HD2/HD3 & OOB IMD (dBm)",
        ),
    )

    def _clean_inf(arr: np.ndarray, floor: float = -180.0) -> np.ndarray:
        return np.where(np.isfinite(arr), arr, floor)

    fig.add_trace(
        go.Scatter(x=fx, y=rm.thermal_noise_rbw_dbm, name="Thermal Floor (RBW)", line=dict(color="#16a34a", width=2.5)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=_clean_inf(rm.p_recip_rbw_dbm),
            name="Reciprocal Mixing (RBW)",
            line=dict(color="#7e22ce", width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=_clean_inf(rm.p_coch_rbw_dbm),
            name="Co-Channel + Nyquist-Aliased",
            line=dict(color="#ea580c", width=2.2, dash="dash"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=fx,
            y=_clean_inf(rm.p_tx_noise_rbw_dbm),
            name="TX Broadband Noise N_TX",
            line=dict(color="#dc2626", width=2.2, dash="dot"),
        ),
        row=1,
        col=1,
    )
    if np.any(np.isfinite(rm.adc_intrinsic_jitter_rbw_dbm)):
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=_clean_inf(rm.adc_intrinsic_jitter_rbw_dbm),
                name="ADC Intrinsic Jitter Floor",
                line=dict(color="#0284c7", width=1.8, dash="dashdot"),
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

    fig.update_yaxes(title_text="RBW Level (dBm)", row=1, col=1)
    fig.update_yaxes(title_text="Ant-Equiv Spur (dBm)", row=2, col=1)
    return _apply_standard_layout(
        fig,
        title=(
            f"Co-Site Desense & Harmonic Breakdown — {cosite_res.profile_name} "
            f"(POI Loss={cosite_res.poi_loss_frac * 100:.1f}%)"
        ),
        x_title=f"Frequency ({freq_unit})",
        y_title="Level (dBm)",
        height=560,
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
        vertical_spacing=0.14,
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
        x_title="Offset Frequency df (Hz)" if not has_trade else "Frequency / Loop BW",
        y_title="SSB Phase Noise (dBc/Hz)",
        height=560 if has_trade else 430,
    )


def plot_aoa_tdoa_breakdown(
    coherence_res: CoherenceResult,
    *,
    snr_sweep: AOASNRSweepResult | None = None,
    freq_unit: str = "MHz",
) -> go.Figure:
    """Plot 3-domain AOA bearing error + SNR CRLB (and optional AOA vs Signal Power curve).

    Enforces ``layout.uirevision = "constant"``.
    """
    scale = 1e6 if freq_unit == "MHz" else 1e9
    fx = coherence_res.freqs_rf_hz / scale
    has_snr = snr_sweep is not None

    fig = make_subplots(
        rows=2 if has_snr else 1,
        cols=1,
        vertical_spacing=0.14,
        subplot_titles=(
            "AOA Error Domain Separation (Calibrated RX vs Antenna Manifold vs Heading vs SNR CRLB)",
            f"AOA Error vs. Terminal Signal Power @ {snr_sweep.freq_hz / 1e6:.1f} MHz",
        )
        if has_snr
        else ("AOA Error Domain Separation",),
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

    if snr_sweep is not None:
        fig.add_trace(
            go.Scatter(
                x=snr_sweep.signal_power_dbm,
                y=snr_sweep.aoa_snr_crlb_deg,
                name="SNR CRLB Floor",
                line=dict(color="#0f766e", width=2.2, dash="dash"),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=snr_sweep.signal_power_dbm,
                y=snr_sweep.aoa_hardware_floor_deg,
                name="Hardware + Manifold Floor",
                line=dict(color="#2563eb", width=2.0, dash="dot"),
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=snr_sweep.signal_power_dbm,
                y=snr_sweep.aoa_total_rms_deg,
                name="Total AOA vs P_sig",
                line=dict(color="#dc2626", width=2.6),
            ),
            row=2,
            col=1,
        )
        fig.update_xaxes(title_text="Terminal Signal Power (dBm)", row=2, col=1)
        fig.update_yaxes(title_text="RMS AOA Error (deg)", row=2, col=1)

    return _apply_standard_layout(
        fig,
        title=f"Multi-Channel DF Coherence & AOA Error Breakdown — {coherence_res.array_id}",
        x_title=f"RF Frequency ({freq_unit})",
        y_title="RMS AOA Error (deg)",
        height=560 if has_snr else 430,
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
                    (e.delta_label, e.evb_priority_score, ", ".join(e.active_warnings) or "none")
                    for e in sub
                ],
                hovertemplate=(
                    "<b>%{y}</b> (" + fid.value + ")<br>"
                    f"Range: %{{base:.2f}} .. %{{x:.2f}} delta ({tornado.unit})<br>"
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
        )

    fig = _apply_standard_layout(
        fig,
        title=title or f"OAT Tornado Sensitivity ({tornado.target_metric}) — {tornado.chain_name}",
        x_title=f"{tornado.target_metric} ({tornado.unit})",
        y_title="Stage Parameter",
        height=max(380, 140 + 34 * len(items)),
    )
    fig.update_layout(barmode="overlay", hovermode="closest")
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
        fig.add_vline(x=dist.minus_3sigma, line_dash="dot", line_color="#64748b")
        fig.add_vline(x=dist.plus_3sigma, line_dash="dot", line_color="#64748b")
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
