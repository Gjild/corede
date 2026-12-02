"""Multi-channel coherence, LO tree, DF AOA CRLB, scan budget & TDOA engine (Phase 3).

Implements docs/SPEC.md §§5.3 and 8.3:
- LOTree drive budgeting (LO_UNDERDRIVE + optional mixer derating plugin),
  RF -> LO -> RF sneak-path crosstalk, and per-channel Divider 360/N hop phase ambiguity.
- High-side LO complex phase conjugation & analytical filter-skirt phase-matching
  sensitivity (Delta_phi ~ 2*pi*tau_g(f)*Delta_f_c).
- Per-LO signed LO+IF delay decorrelation of common-mode LO phase noise:
    Delta_tau_{LO1+IF,ij} = (tau_LO1,i + tau_IF1,i + tau_IF2,i) - (tau_LO1,j + tau_IF1,j + tau_IF2,j)
    Delta_tau_{LO2+IF2,ij} = (tau_LO2,i + tau_IF2,i) - (tau_LO2,j + tau_IF2,j)
  cleanly separated from pre-mixer RF mast-coax delay slope & target-emitter
  phase-noise decorrelation (tau_geom + Delta_tau_RF + Delta_tau_IF).
- Time-multiplexed DF non-canceling LO phase noise & inter-dwell Doppler skew.
- Direct-RF static & thermal inter-channel clock/aperture skew (Delta_phi = 2*pi*f*Delta_t_clk(T)).
- DSA/bypass state-dependent insertion-phase tracking & ganged-AGC enforcement.
- Unequal-amplitude crosstalk phase error, correlative ambiguity-jump flags, and
  optional inert scalar blocker AM-to-PM plugin (am_pm_deg_at_p1db).
- CalTree uncalibratable coupler-directivity x Gamma_ant standing-wave bias
  (CAL_COUPLER_DIRECTIVITY_BIAS), clean 3-domain error separation (calibrated RX
  residual vs antenna manifold vs platform heading alignment), and thermal-noise
  SNR-limited AOA CRLB floor.
- Full hop-and-dwell scan budget coupled to ParametricPLL f_loop & ping_pong_lo,
  plus distributed TDOA CRLB + clock-sync budget.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.budget import field_strength_to_available_mds_dbm
from corede.engine.cascade import dbm_to_w, evaluate_cascade, map_single_mixer_freqs, split_domain_segments, w_to_dbm
from corede.engine.cosite import evaluate_reciprocal_mixing, integrate_log_offset
from corede.engine.identity import (
    EvaluationIdentity,
    build_coherence_scenario_payload,
    build_evaluation_identity,
)
from corede.engine.models import (
    C_LIGHT,
    DSA,
    K_BOLTZMANN,
    LNA,
    LO,
    T_REF_C,
    AuditWarning,
    Balun,
    BlockerProfile,
    Chain,
    ChannelArray,
    ConservatismConfig,
    Divider,
    Filter,
    LOBuffer,
    LOBranch,
    LOTree,
    Mixer,
    Multiplier,
    RFNode,
    Splitter,
    SwitchedBank,
    TransmissionLine,
    WarningSeverity,
)
from corede.engine.sparam import evaluate_linear_segment


# ---------------------------------------------------------------------------
# Result Schemas
# ---------------------------------------------------------------------------
class LOBranchDrive(BaseModel):
    """Per-channel LO distribution drive & delay summary."""

    channel_id: str
    delivered_power_dbm: float
    margin_db: float | None = None
    underdriven: bool = False
    path_delay_s: float = 0.0
    net_multiplier: int = 1
    net_divider: int = 1
    hop_phase_ambiguity_deg: float = 0.0
    additive_pn_rad_rms: float = 0.0
    iip3_derating_db: float = 0.0
    conv_loss_derating_db: float = 0.0


class LOTreeResult(BaseModel):
    """Complete LO distribution tree drive, isolation, and ambiguity audit."""

    lo_tree_id: str
    lo_id: Literal["lo1", "lo2", "adc_clk"]
    f_source_hz: float
    f_delivered_hz: float
    branches: list[LOBranchDrive]
    min_delivered_power_dbm: float
    rf_lo_rf_isolation_db: float
    max_hop_ambiguity_deg: float
    warnings: list[AuditWarning] = Field(default_factory=list)


class CoherenceResult(BaseModel):
    """Complete multi-channel DF phase/amplitude coherence & AOA error budget."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    array_id: str
    freqs_rf_hz: np.ndarray
    d_over_lambda: np.ndarray
    spectral_inversion_sign: int
    lo1_tree_result: LOTreeResult | None = None
    lo2_tree_result: LOTreeResult | None = None
    # Per-mechanism differential phase errors (degrees RMS/peak across freqs_rf_hz)
    filter_skirt_phase_deg: np.ndarray
    lo1_decorr_phase_deg: np.ndarray
    lo2_decorr_phase_deg: np.ndarray
    emitter_decorr_phase_deg: np.ndarray
    rf_coax_slope_phase_deg: np.ndarray
    time_mux_lo_phase_deg: np.ndarray
    time_mux_doppler_phase_deg: np.ndarray
    clock_skew_phase_deg: np.ndarray
    agc_state_phase_deg: np.ndarray
    crosstalk_phase_deg: np.ndarray
    am_pm_phase_deg: np.ndarray
    cal_residual_rx_phase_deg: np.ndarray
    cal_directivity_bias_deg: np.ndarray
    ant_manifold_phase_deg: np.ndarray
    snr_crlb_phase_deg: np.ndarray
    total_phase_error_deg: np.ndarray
    # Three-way separated AOA bearing domains + SNR CRLB (degrees RMS)
    aoa_rx_calibrated_deg: np.ndarray
    aoa_antenna_manifold_deg: np.ndarray
    aoa_heading_alignment_deg: np.ndarray
    aoa_snr_crlb_deg: np.ndarray
    aoa_total_rms_deg: np.ndarray
    # Effective SNR & isolation
    channel_snr_db: np.ndarray
    effective_xtalk_iso_db: float
    ambiguity_threshold_deg: np.ndarray
    ambiguity_margin_deg: np.ndarray
    warnings: list[AuditWarning] = Field(default_factory=list)
    eval_identity: EvaluationIdentity | None = None
    # Milestone 1: array mode, endpoint availability, and corner coverage
    n_antennas: int = 2
    n_channels: int = 2
    array_mode: Literal["simultaneous", "time_multiplexed"] = "simultaneous"
    clock_skew_available: bool = True
    clock_skew_unavailable_reason: str | None = None
    evaluated_temp_corners_c: tuple[float, ...] = (25.0,)
    worst_corner_temp_c: dict[str, np.ndarray] = Field(default_factory=dict)
    corner_results: dict[float, CoherenceResult] | None = None


class AOASNRSweepResult(BaseModel):
    """AOA bearing error vs. terminal signal power / electric field strength."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freq_hz: float
    signal_power_dbm: np.ndarray
    field_strength_uv_m: np.ndarray
    channel_snr_db: np.ndarray
    aoa_snr_crlb_deg: np.ndarray
    aoa_hardware_floor_deg: np.ndarray
    aoa_total_rms_deg: np.ndarray


class ScanBudgetResult(BaseModel):
    """Hop-and-dwell scan-rate budget coupled to ParametricPLL f_loop & ping_pong_lo."""

    f_loop_hz: float | None = None
    ping_pong_lo: bool = False
    pll_lock_time_s: float
    effective_pll_overhead_s: float
    filter_switch_time_s: float
    dsa_agc_settle_s: float
    ddc_flush_time_s: float
    divider_resync_time_s: float
    fft_dwell_time_s: float
    total_hop_dwell_s: float
    step_hz: float
    scan_rate_hz_s: float
    scan_rate_thz_s: float
    target_scan_rate_thz_s: float | None = None
    compliant: bool = True
    warnings: list[AuditWarning] = Field(default_factory=list)


class PLLLoopBWSweepResult(BaseModel):
    """Coupled ParametricPLL f_loop trade sweep: Scan Rate vs Co-Site Reciprocal Mixing."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    f_loop_hz: np.ndarray
    pll_lock_time_s: np.ndarray
    scan_rate_thz_s: np.ndarray
    nf_deg_recip_db: np.ndarray
    p_recip_rbw_dbm: np.ndarray
    feasible_mask: np.ndarray


class TDOABudgetResult(BaseModel):
    """Distributed multi-node TDOA timing & range-difference geolocation budget."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freqs_rf_hz: np.ndarray
    signal_bw_hz: float
    integration_time_s: float
    snr_db: np.ndarray
    tdoa_crlb_ns: np.ndarray
    group_delay_drift_ns: np.ndarray
    clock_sync_ns: float
    total_tdoa_rms_ns: np.ndarray
    range_diff_error_m: np.ndarray


# ---------------------------------------------------------------------------
# 1. LO Distribution Tree Evaluation
# ---------------------------------------------------------------------------
def _lo_stage_gain_delay(stage: RFNode, freq_hz: float, p_in_dbm: float) -> tuple[float, float, float, int, int, float]:
    """Return (p_out_dbm, delay_s, next_freq_hz, mult, div, rev_iso_db) for an LO stage."""
    if stage.bypassed:
        loss = float(getattr(stage, "bypass_loss_db", 0.0) or 0.0)
        return p_in_dbm - loss, 0.0, freq_hz, 1, 1, loss
    if isinstance(stage, LOBuffer):
        p_lin = p_in_dbm + float(stage.gain_db)
        p_out = min(p_lin, float(stage.p_sat_dbm))
        return p_out, float(stage.group_delay_s), freq_hz, 1, 1, float(stage.reverse_isolation_db)
    if isinstance(stage, Multiplier):
        return (
            p_in_dbm - float(stage.conversion_loss_db),
            0.0,
            freq_hz * float(stage.factor),
            int(stage.factor),
            1,
            float(stage.conversion_loss_db) + 10.0,
        )
    if isinstance(stage, Divider):
        return (
            p_in_dbm + float(stage.gain_db),
            0.0,
            freq_hz / float(stage.factor),
            1,
            int(stage.factor),
            20.0,
        )
    if isinstance(stage, DSA):
        loss = float(stage.min_loss_db) + float(stage.attenuation_db)
        return p_in_dbm - loss, 0.0, freq_hz, 1, 1, loss
    if isinstance(stage, TransmissionLine):
        f_ghz = freq_hz / 1e9
        loss = (
            stage.alpha_skin_db_per_m_sqrt_ghz * math.sqrt(f_ghz) + stage.alpha_diel_db_per_m_ghz * f_ghz
        ) * stage.length_m
        delay = stage.length_m / (C_LIGHT * stage.velocity_factor)
        return p_in_dbm - loss, delay, freq_hz, 1, 1, loss
    loss = float(getattr(stage, "insertion_loss_db", getattr(stage, "thru_loss_db", 0.0)))
    delay = float(getattr(stage, "group_delay_s", 0.0))
    return p_in_dbm - loss, delay, freq_hz, 1, 1, loss


def _eval_mixer_derating(mixer: Mixer, drive_delta_db: float) -> tuple[float, float]:
    """Optional inert mixer LO-drive derating curve plugin (returns (iip3_delta, conv_loss_delta))."""
    curve = mixer.lo_drive_derating_curve
    if curve is None:
        return 0.0, 0.0
    if callable(curve):
        res = curve(drive_delta_db)
        return float(res[0]), float(res[1])
    if isinstance(curve, Sequence) and len(curve) >= 1:
        kd = np.array([float(p[0]) for p in curve], dtype=float)
        ki = np.array([float(p[1]) for p in curve], dtype=float)
        kc = np.array([float(p[2]) if len(p) > 2 else 0.0 for p in curve], dtype=float)
        return float(np.interp(drive_delta_db, kd, ki)), float(np.interp(drive_delta_db, kd, kc))
    return 0.0, 0.0


def evaluate_lo_tree(
    lo_tree: LOTree,
    *,
    mixer: Mixer | None = None,
    n_channels: int | None = None,
    bw_pn_hz: float = 1e6,
) -> LOTreeResult:
    """Budget LO drive, RF -> LO -> RF sneak-path isolation, and per-channel 360/N hop ambiguity.

    docs/SPEC.md §8.3.
    """
    warnings: list[AuditWarning] = []
    p_curr = float(lo_tree.source.power_dbm)
    f_curr = float(lo_tree.source.freq_hz)
    common_delay = 0.0
    common_mult = 1
    common_div = 1

    for st in lo_tree.common_stages:
        p_curr, d_st, f_curr, m_st, dv_st, _ = _lo_stage_gain_delay(st, f_curr, p_curr)
        common_delay += d_st
        common_mult *= m_st
        common_div *= dv_st

    if lo_tree.splitter is not None:
        p_curr -= lo_tree.splitter.total_loss_db
        common_delay += float(lo_tree.splitter.group_delay_s)
        splitter_iso_db = float(lo_tree.splitter.port_isolation_db)
        splitter_pn = lo_tree.splitter.additive_phase_noise_dbc_hz
    else:
        splitter_iso_db = 25.0
        splitter_pn = None

    branches_in = list(lo_tree.branches)
    if not branches_in:
        n_ch = n_channels or (lo_tree.splitter.n_ways if lo_tree.splitter is not None else 2)
        branches_in = [LOBranch(channel_id=f"ch{i+1}") for i in range(n_ch)]

    nom_drive = (
        lo_tree.mixer_lo_drive_nom_dbm
        if lo_tree.mixer_lo_drive_nom_dbm is not None
        else (mixer.lo_drive_nom_dbm if mixer is not None else None)
    )

    branch_results: list[LOBranchDrive] = []
    branch_rev_isos: list[float] = []
    f_delivered = f_curr

    for br in branches_in:
        pb = p_curr
        fb = f_curr
        db = common_delay + float(br.path_delay_s)
        m_br = common_mult
        d_br = common_div
        hop_amb = 0.0
        rev_iso_br = 0.0
        add_pn_var = 0.0

        if splitter_pn is not None:
            add_pn_var += 2.0 * (10.0 ** (float(splitter_pn) / 10.0)) * bw_pn_hz

        for st in br.stages:
            pb, d_st, fb, m_st, dv_st, r_iso = _lo_stage_gain_delay(st, fb, pb)
            db += d_st
            m_br *= m_st
            d_br *= dv_st
            rev_iso_br += r_iso
            # Only post-splitter per-channel Dividers create inter-channel hop phase ambiguity
            if isinstance(st, Divider) and not st.bypassed:
                hop_amb = max(hop_amb, st.hop_phase_ambiguity_deg)
            st_pn = getattr(st, "additive_phase_noise_dbc_hz", None)
            if st_pn is not None and not st.bypassed:
                add_pn_var += 2.0 * (10.0 ** (float(st_pn) / 10.0)) * bw_pn_hz

        f_delivered = fb
        branch_rev_isos.append(rev_iso_br)
        margin = (pb - float(nom_drive)) if nom_drive is not None else None
        under = bool(margin is not None and margin < float(lo_tree.lo_underdrive_margin_db))
        if under:
            warnings.append(
                AuditWarning(
                    code="LO_UNDERDRIVE",
                    severity=WarningSeverity.WARNING,
                    stage_id=lo_tree.id,
                    message=(
                        f"LOTree '{lo_tree.id}' channel '{br.channel_id}' delivers {pb:+.1f} dBm "
                        f"(margin {margin:+.1f} dB vs nominal {nom_drive:+.1f} dBm)."
                    ),
                    details={"channel_id": br.channel_id, "delivered_dbm": pb, "margin_db": margin},
                )
            )
        if hop_amb > 0.0:
            warnings.append(
                AuditWarning(
                    code="LO_DIVIDER_HOP_AMBIGUITY",
                    severity=WarningSeverity.WARNING,
                    stage_id=lo_tree.id,
                    message=(
                        f"LOTree '{lo_tree.id}' channel '{br.channel_id}' has post-splitter Divider "
                        f"introducing {hop_amb:.1f} deg hop/power-cycle phase ambiguity."
                    ),
                    details={"channel_id": br.channel_id, "hop_phase_ambiguity_deg": hop_amb},
                )
            )

        iip3_der, cl_der = (
            _eval_mixer_derating(mixer, margin) if (mixer is not None and margin is not None) else (0.0, 0.0)
        )

        branch_results.append(
            LOBranchDrive(
                channel_id=br.channel_id,
                delivered_power_dbm=pb,
                margin_db=margin,
                underdriven=under,
                path_delay_s=db,
                net_multiplier=m_br,
                net_divider=d_br,
                hop_phase_ambiguity_deg=hop_amb,
                additive_pn_rad_rms=math.sqrt(max(add_pn_var, 0.0)),
                iip3_derating_db=iip3_der,
                conv_loss_derating_db=cl_der,
            )
        )

    mix_iso = float(mixer.lo_to_rf_iso_db) if mixer is not None else 40.0
    sorted_rev = sorted(branch_rev_isos)
    min_two_rev = sum(sorted_rev[:2]) if len(sorted_rev) >= 2 else 2.0 * (sorted_rev[0] if sorted_rev else 0.0)
    rf_lo_rf_iso_db = 2.0 * mix_iso + splitter_iso_db + min_two_rev

    return LOTreeResult(
        lo_tree_id=lo_tree.id,
        lo_id=lo_tree.lo_id,
        f_source_hz=float(lo_tree.source.freq_hz),
        f_delivered_hz=f_delivered,
        branches=branch_results,
        min_delivered_power_dbm=min(b.delivered_power_dbm for b in branch_results),
        rf_lo_rf_isolation_db=rf_lo_rf_iso_db,
        max_hop_ambiguity_deg=max(b.hop_phase_ambiguity_deg for b in branch_results),
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 2. Multi-Channel Coherence & Thermal-Noise SNR-Limited AOA CRLB
# ---------------------------------------------------------------------------
def _filter_skirt_phase_sensitivity_deg(
    chain: Chain,
    freqs_rf: np.ndarray,
    temp_c: float | None,
) -> tuple[np.ndarray, list[AuditWarning]]:
    """Analytical filter-skirt phase-matching sensitivity Delta_phi ~ 2*pi*tau_g(f)*Delta_f_c."""
    segments, mixers, _ = split_domain_segments(chain)
    warnings: list[AuditWarning] = []
    dphi_sq_sum = np.zeros(freqs_rf.size, dtype=float)

    # Map frequencies per segment
    seg_freqs: list[np.ndarray] = [freqs_rf]
    curr_f = freqs_rf
    for mix in mixers:
        curr_f, _ = map_single_mixer_freqs(curr_f, mix, allow_nonpositive_image=True)
        seg_freqs.append(np.maximum(curr_f, 1.0))

    for seg, f_seg in zip(segments, seg_freqs):
        for st in seg.stages:
            if st.bypassed:
                continue
            filters_to_check: list[Filter] = []
            if isinstance(st, Filter):
                filters_to_check.append(st)
            elif isinstance(st, SwitchedBank):
                for br in st.branches:
                    for sub in br.stages:
                        if isinstance(sub, Filter) and not sub.bypassed:
                            filters_to_check.append(sub)
            for flt in filters_to_check:
                tol = flt.fc_tolerance_frac
                if tol is None or tol <= 0.0:
                    continue
                if flt.f_low_hz is not None and flt.f_high_hz is not None:
                    fc = math.sqrt(flt.f_low_hz * flt.f_high_hz)
                elif flt.f_high_hz is not None:
                    fc = float(flt.f_high_hz)
                elif flt.f_low_hz is not None:
                    fc = float(flt.f_low_hz)
                else:
                    continue
                df_c = float(tol) * fc
                # Fine local grid around each evaluation point for exact group delay tau_g = -dphi/dw
                tau_g = np.zeros(f_seg.size, dtype=float)
                for idx, f0 in enumerate(f_seg):
                    df_eps = max(1e3, 1e-4 * float(f0))
                    f_loc = np.array([float(f0) - df_eps, float(f0), float(f0) + df_eps], dtype=float)
                    ev = evaluate_linear_segment([flt], f_loc, temp_c=temp_c)
                    tau_g[idx] = float(ev.group_delay_s[1])
                dphi_single_deg = 360.0 * np.abs(tau_g) * df_c
                # Differential RMS across 2 independent channels = sqrt(2) * single
                dphi_sq_sum += 2.0 * (dphi_single_deg**2)

    dphi_tot_deg = np.sqrt(dphi_sq_sum)
    if np.any(dphi_tot_deg > 5.0):
        wi = int(np.argmax(dphi_tot_deg))
        warnings.append(
            AuditWarning(
                code="FILTER_SKIRT_PHASE_SENSITIVITY_HIGH",
                severity=WarningSeverity.WARNING,
                freq_hz=float(freqs_rf[wi]),
                message=(
                    f"Filter-skirt group-delay mismatch induces {float(dphi_tot_deg[wi]):.2f} deg "
                    "differential phase sensitivity (> 5 deg)."
                ),
            )
        )
    return dphi_tot_deg, warnings


def _lo_decorr_phase_deg(
    lo: LO,
    delta_tau_s: float,
    *,
    multiplier_n: int = 1,
    divider_n: int = 1,
    df_min_hz: float = 10.0,
    df_max_hz: float = 50e6,
) -> float:
    """Compute common-mode LO phase-noise decorrelation sigma_dphi [deg] for signed delta_tau_s.

    docs/SPEC.md §8.3:
        sigma_dphi^2 = 4 * integral L_LO(df) * [1 - cos(2*pi*df*delta_tau)] d(df)
    """
    if abs(delta_tau_s) <= 1e-18:
        return 0.0

    def _integrand(df_arr: np.ndarray) -> np.ndarray:
        pn = lo.eval_ssb_pn_lin(df_arr, multiplier_n=multiplier_n, divider_n=divider_n)
        return 4.0 * pn * (1.0 - np.cos(2.0 * np.pi * df_arr * delta_tau_s))

    bps: list[float] = []
    if lo.parametric_pll is not None:
        bps.append(float(lo.parametric_pll.f_loop_hz))
    if lo.pn_table_dbc_hz is not None:
        bps.extend(float(k[0]) for k in lo.pn_table_dbc_hz)

    var_rad2 = integrate_log_offset(
        _integrand,
        df_min_hz,
        df_max_hz,
        0.0,
        rbw_guard_hz=0.0,
        breakpoints=bps,
    )
    return math.degrees(math.sqrt(max(var_rad2, 0.0)))


def _align_channel_vec(vals: Sequence[float], n_ch: int) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    if arr.size == n_ch:
        return arr
    if arr.size == 1:
        return np.full(n_ch, float(arr[0]), dtype=float)
    if arr.size == 0:
        return np.zeros(n_ch, dtype=float)
    raise ValueError(f"Expected length {n_ch} or 1 for per-channel delay array, got {arr.size}.")


def _combine_worst_case_coherence(
    results: Sequence[CoherenceResult],
    corners_c: Sequence[float],
    eval_identity: EvaluationIdentity,
) -> CoherenceResult:
    """Combine multi-corner CoherenceResults by selecting worst-case (max) error per frequency."""
    base = results[0]
    c_arr = np.asarray(corners_c, dtype=float)

    def _max_arr(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        stacked = np.stack(arrays, axis=0)
        if np.all(np.isnan(stacked)):
            return stacked[0], np.full(stacked.shape[1:], float("nan"))
        safe = np.where(np.isfinite(stacked), stacked, -np.inf)
        idx = np.argmax(safe, axis=0)
        val = np.take_along_axis(stacked, idx[None, ...], axis=0)[0]
        return val, c_arr[idx]

    clk_deg, clk_tc = _max_arr([r.clock_skew_phase_deg for r in results])
    tot_deg, tot_tc = _max_arr([r.total_phase_error_deg for r in results])
    aoa_tot, aoa_tc = _max_arr([r.aoa_total_rms_deg for r in results])
    cal_rx, _ = _max_arr([r.cal_residual_rx_phase_deg for r in results])
    ant_man, _ = _max_arr([r.ant_manifold_phase_deg for r in results])
    snr_crlb, _ = _max_arr([r.snr_crlb_phase_deg for r in results])
    flt_deg, _ = _max_arr([r.filter_skirt_phase_deg for r in results])
    lo1_deg, _ = _max_arr([r.lo1_decorr_phase_deg for r in results])
    lo2_deg, _ = _max_arr([r.lo2_decorr_phase_deg for r in results])
    em_deg, _ = _max_arr([r.emitter_decorr_phase_deg for r in results])
    rf_deg, _ = _max_arr([r.rf_coax_slope_phase_deg for r in results])
    tm_lo, _ = _max_arr([r.time_mux_lo_phase_deg for r in results])
    tm_dop, _ = _max_arr([r.time_mux_doppler_phase_deg for r in results])
    agc_deg, _ = _max_arr([r.agc_state_phase_deg for r in results])
    xtalk_deg, _ = _max_arr([r.crosstalk_phase_deg for r in results])
    ampm_deg, _ = _max_arr([r.am_pm_phase_deg for r in results])
    cal_dir, _ = _max_arr([r.cal_directivity_bias_deg for r in results])
    aoa_rx, _ = _max_arr([r.aoa_rx_calibrated_deg for r in results])
    aoa_ant, _ = _max_arr([r.aoa_antenna_manifold_deg for r in results])
    aoa_snr, _ = _max_arr([r.aoa_snr_crlb_deg for r in results])

    ambig_mgn = np.min(np.stack([r.ambiguity_margin_deg for r in results], axis=0), axis=0)
    ch_snr = np.min(np.stack([r.channel_snr_db for r in results], axis=0), axis=0)

    seen_w: set[tuple[str, str | None, float | None, str]] = set()
    merged_w: list[AuditWarning] = []
    for r in results:
        for w in r.warnings:
            sig = (w.code, w.stage_id, w.freq_hz, w.message)
            if sig not in seen_w:
                seen_w.add(sig)
                merged_w.append(w)

    return base.model_copy(
        update={
            "filter_skirt_phase_deg": flt_deg,
            "lo1_decorr_phase_deg": lo1_deg,
            "lo2_decorr_phase_deg": lo2_deg,
            "emitter_decorr_phase_deg": em_deg,
            "rf_coax_slope_phase_deg": rf_deg,
            "time_mux_lo_phase_deg": tm_lo,
            "time_mux_doppler_phase_deg": tm_dop,
            "clock_skew_phase_deg": clk_deg,
            "agc_state_phase_deg": agc_deg,
            "crosstalk_phase_deg": xtalk_deg,
            "am_pm_phase_deg": ampm_deg,
            "cal_residual_rx_phase_deg": cal_rx,
            "cal_directivity_bias_deg": cal_dir,
            "ant_manifold_phase_deg": ant_man,
            "snr_crlb_phase_deg": snr_crlb,
            "total_phase_error_deg": tot_deg,
            "aoa_rx_calibrated_deg": aoa_rx,
            "aoa_antenna_manifold_deg": aoa_ant,
            "aoa_snr_crlb_deg": aoa_snr,
            "aoa_total_rms_deg": aoa_tot,
            "channel_snr_db": ch_snr,
            "ambiguity_margin_deg": ambig_mgn,
            "warnings": merged_w,
            "eval_identity": eval_identity,
            "evaluated_temp_corners_c": tuple(float(c) for c in corners_c),
            "worst_corner_temp_c": {
                "clock_skew": clk_tc,
                "total_phase": tot_tc,
                "aoa_total_rms": aoa_tc,
            },
            "corner_results": {float(c): r for c, r in zip(corners_c, results)},
        }
    )


def evaluate_coherence(
    channel_array: ChannelArray,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    *,
    signal_power_dbm: float = -100.0,
    field_strength_uv_m: float | None = None,
    blocker_power_dbm: float | None = None,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
) -> CoherenceResult:
    """Evaluate multi-channel DF phase/amplitude coherence and AOA error domains.

    docs/SPEC.md §8.3.
    """
    # Boundary validation: reject separately modeled unequal channel_chains
    if channel_array.channel_chains is not None:
        base_dump = channel_array.base_chain.model_dump(mode="python")
        for idx_ch, ch_item in enumerate(channel_array.channel_chains):
            if ch_item.model_dump(mode="python") != base_dump:
                raise ValueError(
                    f"ChannelArray '{channel_array.id}' declares unequal physical topology in "
                    f"channel_chains[{idx_ch}]; the common-path coherence solver cannot model "
                    "separately diverging per-channel chains."
                )

    for vec_name in (
        "per_channel_rf_delay_s",
        "per_channel_if1_delay_s",
        "per_channel_if2_delay_s",
        "per_channel_clock_skew_ps",
        "per_channel_dsa_step_delta_db",
    ):
        vec = getattr(channel_array, vec_name, None)
        if vec is not None:
            valid_mux_ant = channel_array.is_time_multiplexed and len(vec) == channel_array.n_antennas
            if len(vec) != channel_array.n_channels and not valid_mux_ant:
                raise ValueError(
                    f"ChannelArray.{vec_name} length ({len(vec)}) must equal n_channels ({channel_array.n_channels})."
                )
            if not all(math.isfinite(float(v)) for v in vec):
                raise ValueError(f"ChannelArray.{vec_name} must contain finite values.")

    if conservatism is not None and temp_c is None:
        if conservatism.temp_corner == "min":
            temp_c = conservatism.temp_min_c
        elif conservatism.temp_corner == "max":
            temp_c = conservatism.temp_max_c
        elif conservatism.temp_corner == "worst":
            corners = (
                float(conservatism.temp_min_c),
                float(conservatism.temp_nom_c),
                float(conservatism.temp_max_c),
            )
            corner_res = [
                evaluate_coherence(
                    channel_array,
                    freqs_rf_hz,
                    signal_power_dbm=signal_power_dbm,
                    field_strength_uv_m=field_strength_uv_m,
                    blocker_power_dbm=blocker_power_dbm,
                    temp_c=tc,
                    conservatism=conservatism.model_copy(update={"temp_corner": "nom"}),
                )
                for tc in corners
            ]
            worst_id = build_evaluation_identity(
                kind="coherence",
                chain=channel_array.base_chain,
                freqs_hz=np.asarray(freqs_rf_hz, dtype=float),
                temp_corners=corners,
                conservatism=conservatism,
                scenario_label=f"ChannelArray:{channel_array.id}",
                scenario_payload=build_coherence_scenario_payload(
                    channel_array,
                    signal_power_dbm=float(signal_power_dbm),
                    blocker_power_dbm=None if blocker_power_dbm is None else float(blocker_power_dbm),
                    field_strength_uv_m=field_strength_uv_m,
                ),
            )
            return _combine_worst_case_coherence(corner_res, corners, worst_id)
        else:
            temp_c = conservatism.temp_nom_c
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    n_freq = freqs_rf.size
    chain = channel_array.base_chain
    casc = evaluate_cascade(chain, freqs_rf, temp_c=temp_c, conservatism=conservatism)
    warnings: list[AuditWarning] = list(casc.warnings)

    _, mixers, _ = split_domain_segments(chain)
    n_mix = len(mixers)
    n_inv = sum(1 for m in mixers if m.mixing_mode == "diff" and m.lo_side == "high")
    spec_inv_sign = -1 if (n_inv % 2 == 1) else 1

    # 1. LO Trees (LO1, LO2, ADC clock)
    lo1_res = (
        evaluate_lo_tree(
            channel_array.lo1_tree,
            mixer=mixers[0] if n_mix >= 1 else None,
            n_channels=channel_array.n_channels,
        )
        if channel_array.lo1_tree is not None
        else None
    )
    lo2_res = (
        evaluate_lo_tree(
            channel_array.lo2_tree,
            mixer=mixers[1] if n_mix >= 2 else None,
            n_channels=channel_array.n_channels,
        )
        if channel_array.lo2_tree is not None
        else None
    )
    if lo1_res is not None:
        warnings.extend(lo1_res.warnings)
    if lo2_res is not None:
        warnings.extend(lo2_res.warnings)

    # 2. Filter-skirt phase sensitivity (Delta_phi ~ 2*pi*tau_g*Delta_fc)
    filter_skirt_deg, w_skirt = _filter_skirt_phase_sensitivity_deg(chain, freqs_rf, temp_c)
    warnings.extend(w_skirt)

    # 3. Signed per-LO LO+IF delay decorrelation vs pre-mixer RF coax & emitter decorrelation
    n_ch = channel_array.n_channels
    tau_rf = np.asarray(channel_array.per_channel_rf_delay_s or [0.0] * n_ch, dtype=float)
    tau_if1 = np.asarray(channel_array.per_channel_if1_delay_s or [0.0] * n_ch, dtype=float)
    tau_if2 = np.asarray(channel_array.per_channel_if2_delay_s or [0.0] * n_ch, dtype=float)

    df_min = max(1.0, 0.1 / float(channel_array.dwell_time_s))
    df_max = max(df_min * 10.0, min(0.5 * float(chain.rtbw_hz), 100e6))

    lo1_decorr_val = 0.0
    if channel_array.lo1_tree is not None and lo1_res is not None:
        tau_lo1 = _align_channel_vec([b.path_delay_s for b in lo1_res.branches], n_ch)
        # Signed total path delay seen by LO1: tau_LO1 + tau_IF1 + tau_IF2 (tau_IF2=0 for M<=1)
        tau_lo1_tot = tau_lo1 + tau_if1 + (tau_if2 if n_mix >= 2 else 0.0)
        dt_lo1_max = float(np.max(tau_lo1_tot) - np.min(tau_lo1_tot))
        m1_mult = max((b.net_multiplier for b in lo1_res.branches), default=1)
        m1_div = max((b.net_divider for b in lo1_res.branches), default=1)
        corr_deg = _lo_decorr_phase_deg(
            channel_array.lo1_tree.source,
            dt_lo1_max,
            multiplier_n=m1_mult,
            divider_n=m1_div,
            df_min_hz=df_min,
            df_max_hz=df_max,
        )
        add_deg = math.degrees(math.sqrt(2.0) * max((b.additive_pn_rad_rms for b in lo1_res.branches), default=0.0))
        lo1_decorr_val = math.hypot(corr_deg, add_deg)

    lo2_decorr_val = 0.0
    if channel_array.lo2_tree is not None and lo2_res is not None and n_mix >= 2:
        tau_lo2 = _align_channel_vec([b.path_delay_s for b in lo2_res.branches], n_ch)
        # Signed total path delay seen by LO2: tau_LO2 + tau_IF2
        tau_lo2_tot = tau_lo2 + tau_if2
        dt_lo2_max = float(np.max(tau_lo2_tot) - np.min(tau_lo2_tot))
        m2_mult = max((b.net_multiplier for b in lo2_res.branches), default=1)
        m2_div = max((b.net_divider for b in lo2_res.branches), default=1)
        corr2_deg = _lo_decorr_phase_deg(
            channel_array.lo2_tree.source,
            dt_lo2_max,
            multiplier_n=m2_mult,
            divider_n=m2_div,
            df_min_hz=df_min,
            df_max_hz=df_max,
        )
        add2_deg = math.degrees(math.sqrt(2.0) * max((b.additive_pn_rad_rms for b in lo2_res.branches), default=0.0))
        lo2_decorr_val = math.hypot(corr2_deg, add2_deg)

    lo1_decorr_arr = np.full(n_freq, lo1_decorr_val, dtype=float)
    lo2_decorr_arr = np.full(n_freq, lo2_decorr_val, dtype=float)

    # Pre-mixer RF mast-coax delay mismatch: wideband slope across RTBW/2 (NOT LO decorrelation)
    dt_rf_max = float(np.max(tau_rf) - np.min(tau_rf))
    rf_coax_slope_deg = np.full(n_freq, 360.0 * 0.5 * float(chain.rtbw_hz) * dt_rf_max, dtype=float)

    # Target-emitter phase-noise decorrelation over tau_geom + Delta_tau_RF + Delta_tau_IF
    emitter_decorr_val = 0.0
    if channel_array.emitter_pn_dbc_hz:
        tau_geom = (float(channel_array.baseline_m) / C_LIGHT) * abs(
            math.sin(math.radians(channel_array.aoa_boresight_deg))
        )
        dt_if_tot = float(np.max(tau_if1 + tau_if2) - np.min(tau_if1 + tau_if2))
        tau_emit = tau_geom + dt_rf_max + dt_if_tot
        em_lo = LO(id="target_emitter", freq_hz=float(np.median(freqs_rf)), pn_table_dbc_hz=channel_array.emitter_pn_dbc_hz)
        emitter_decorr_val = _lo_decorr_phase_deg(em_lo, tau_emit, df_min_hz=df_min, df_max_hz=df_max)
    emitter_decorr_arr = np.full(n_freq, emitter_decorr_val, dtype=float)

    # 4. Time-Multiplexed DF non-canceling LO phase noise & inter-dwell Doppler skew
    time_mux_lo_val = 0.0
    time_mux_dop_val = 0.0
    if channel_array.is_time_multiplexed:
        dt_mux = float(channel_array.dwell_time_s) + float(channel_array.mux_switch_time_s)
        warnings.append(
            AuditWarning(
                code="TIME_MUX_DF_ACTIVE",
                severity=WarningSeverity.INFO,
                stage_id=channel_array.id,
                message=(
                    f"Time-multiplexed DF ({channel_array.n_antennas} elements -> {channel_array.n_channels} ch, "
                    f"dt_mux={dt_mux*1e3:.2f} ms) incurs non-canceling LO PN and Doppler skew."
                ),
            )
        )
        if channel_array.lo1_tree is not None and lo1_res is not None:
            m1_mult = max((b.net_multiplier for b in lo1_res.branches), default=1)
            m1_div = max((b.net_divider for b in lo1_res.branches), default=1)
            time_mux_lo_val = _lo_decorr_phase_deg(
                channel_array.lo1_tree.source,
                dt_mux,
                multiplier_n=m1_mult,
                divider_n=m1_div,
                df_min_hz=df_min,
                df_max_hz=df_max,
            )
        time_mux_dop_val = 360.0 * abs(float(channel_array.target_doppler_hz)) * dt_mux

    time_mux_lo_arr = np.full(n_freq, time_mux_lo_val, dtype=float)
    time_mux_dop_arr = np.full(n_freq, time_mux_dop_val, dtype=float)

    # 5. Direct-RF Static & Thermal Inter-Channel ADC Clock / Aperture Skew
    clock_skew_available = chain.adc is not None
    clock_skew_unavailable_reason = None if clock_skew_available else "No ADC endpoint attached to chain."
    if not clock_skew_available:
        clock_skew_deg = np.full(n_freq, np.nan, dtype=float)
        warnings.append(
            AuditWarning(
                code="COHERENCE_ADC_ENDPOINT_MISSING",
                severity=WarningSeverity.INFO,
                stage_id=channel_array.id,
                message="ADC clock-skew phase is unavailable because no ADC endpoint is attached.",
            )
        )
    else:
        dt_clk_s = 0.0
        if channel_array.per_channel_clock_skew_ps is not None:
            sk = np.asarray(channel_array.per_channel_clock_skew_ps, dtype=float)
            dt_clk_s = float(np.max(sk) - np.min(sk)) * 1e-12
        elif chain.adc is not None:
            dt_clk_s = abs(float(chain.adc.clock_skew_ps)) * 1e-12

        if temp_c is not None:
            tempco_ps = float(channel_array.clock_skew_tempco_ps_per_c) + (
                float(chain.adc.clock_skew_tempco_ps_per_c) if chain.adc is not None else 0.0
            )
            dt_clk_s += abs(tempco_ps * (float(temp_c) - T_REF_C)) * 1e-12

        # Clock skew applies at ADC input frequency (RF for Direct-RF, IF for Superhet)
        f_adc_arr = casc.freqs_if_hz if n_mix >= 1 else freqs_rf
        clock_skew_deg = 360.0 * f_adc_arr * dt_clk_s

    # 6. DSA / Bypass State-Dependent Phase Tracking & Ganged-AGC Enforcement
    agc_phase_val = 0.0
    if channel_array.agc_mode == "independent":
        dsa_steps = channel_array.per_channel_dsa_step_delta_db or [6.0]
        max_dsa_delta = max(abs(x) for x in dsa_steps)
        dsa_stages = [s for s in chain.stages if isinstance(s, DSA) and not s.bypassed]
        for dst in dsa_stages:
            if dst.state_phase_deg is not None and len(dst.state_phase_deg) >= 2:
                vals = list(dst.state_phase_deg.values())
                agc_phase_val = math.hypot(agc_phase_val, max(vals) - min(vals))
            else:
                agc_phase_val = math.hypot(agc_phase_val, abs(dst.phase_shift_per_db_deg) * max_dsa_delta)
        lna_bypass_phi = sum(abs(s.bypass_phase_shift_deg) for s in chain.stages if isinstance(s, LNA))
        agc_phase_val = math.hypot(agc_phase_val, lna_bypass_phi)
        warnings.append(
            AuditWarning(
                code="INDEPENDENT_AGC_PHASE_CORRUPTION",
                severity=WarningSeverity.WARNING,
                stage_id=channel_array.id,
                message=(
                    f"ChannelArray '{channel_array.id}' operates with agc_mode='independent'; "
                    f"DSA/bypass phase jumps contribute {agc_phase_val:.2f} deg error (enforce agc_mode='ganged')."
                ),
            )
        )
    agc_state_deg = np.full(n_freq, agc_phase_val, dtype=float)

    # 7. Unequal-Amplitude Crosstalk (RF Switch Matrix + RF -> LO -> RF Sneak Path)
    rf_iso_lin = 10.0 ** (-float(channel_array.rf_switch_matrix_iso_db) / 10.0)
    sneak_iso_lin = 0.0
    if lo1_res is not None:
        sneak_iso_lin += 10.0 ** (-lo1_res.rf_lo_rf_isolation_db / 10.0)
    if lo2_res is not None:
        sneak_iso_lin += 10.0 ** (-lo2_res.rf_lo_rf_isolation_db / 10.0)
    eff_iso_db = -10.0 * math.log10(max(rf_iso_lin + sneak_iso_lin, 1e-18))
    if conservatism is not None:
        eff_iso_db = min(eff_iso_db, abs(float(conservatism.pcb_isolation_floor_db)))
    delta_p = float(channel_array.channel_amplitude_disparity_db)
    xtalk_arg = min(1.0, 10.0 ** (-(eff_iso_db - delta_p) / 20.0))
    xtalk_phase_deg = np.full(n_freq, math.degrees(math.asin(xtalk_arg)), dtype=float)

    # 8. Optional Inert Scalar Blocker AM-to-PM Plugin
    am_pm_val = 0.0
    if blocker_power_dbm is not None:
        phi_1db = channel_array.am_pm_deg_at_p1db
        if phi_1db is None:
            phi_1db = max(
                (float(getattr(s, "am_pm_deg_at_p1db", 0.0) or 0.0) for s in chain.stages if not s.bypassed),
                default=0.0,
            )
        if phi_1db is not None and phi_1db > 0.0:
            worst_ratio = 0.0
            p_blk_w = float(dbm_to_w(blocker_power_dbm))
            for k, st in enumerate(chain.stages):
                if st.bypassed:
                    continue
                p1db_50 = getattr(st, "p1db_dbm", None)
                if p1db_50 is None:
                    continue
                s11_k = float(np.max(np.abs(casc.s11_stage[k])))
                p1db_del = float(dbm_to_w(float(p1db_50))) * max(1.0 - s11_k**2, 1e-30)
                p_del_k = p_blk_w * float(np.max(casc.g_t_cum_to_stage[k]))
                worst_ratio = max(worst_ratio, p_del_k / max(p1db_del, 1e-30))
            disp_lin = 1.0 - 10.0 ** (-delta_p / 10.0) if delta_p > 0.0 else 0.1
            am_pm_val = abs(float(phi_1db)) * min(worst_ratio, 2.0) * disp_lin
    am_pm_deg = np.full(n_freq, am_pm_val, dtype=float)

    # 9. CalTree Coupler-Directivity x Gamma_ant Bias & Three-Domain Error Separation
    gamma_ant = chain.antenna.reflection_coeff(freqs_rf) if chain.antenna is not None else np.zeros(n_freq, dtype=np.complex128)
    cal_dir_bias_deg = np.zeros(n_freq, dtype=float)
    cal_rx_sw_deg = 0.0
    cal_rx_skew_deg = np.zeros(n_freq, dtype=float)
    cal_rx_snr_deg = 0.0
    ant_man_deg = 0.0
    ant_cable_drift_deg = np.zeros(n_freq, dtype=float)
    heading_err_deg = 0.0

    if channel_array.cal_tree is not None:
        ct = channel_array.cal_tree
        d_lin = 10.0 ** (-float(ct.coupler.directivity_db) / 20.0)
        if ct.antenna_isolated_during_cal:
            g_cal = (ct.cal_term_vswr - 1.0) / (ct.cal_term_vswr + 1.0)
            iso_lin = 10.0 ** (-float(ct.antenna_iso_switch_db) / 20.0)
            g_eff = np.maximum(g_cal, np.abs(gamma_ant) * iso_lin)
        else:
            g_eff = np.abs(gamma_ant)
        cal_dir_bias_deg = np.degrees(np.arcsin(np.minimum(1.0, d_lin * g_eff)))
        if np.any(cal_dir_bias_deg > 0.5):
            wi = int(np.argmax(cal_dir_bias_deg))
            warnings.append(
                AuditWarning(
                    code="CAL_COUPLER_DIRECTIVITY_BIAS",
                    severity=WarningSeverity.WARNING,
                    stage_id=ct.id,
                    freq_hz=float(freqs_rf[wi]),
                    message=(
                        f"CalTree '{ct.id}' coupler directivity ({ct.coupler.directivity_db:.1f} dB) x |Gamma_ant| "
                        f"induces +/-{float(cal_dir_bias_deg[wi]):.2f} deg uncalibratable phase bias; "
                        "enable antenna_isolated_during_cal or increase directivity."
                    ),
                    details={"max_cal_directivity_bias_deg": float(np.max(cal_dir_bias_deg))},
                )
            )
        cal_rx_sw_deg = float(ct.switch_repeatability_deg)
        cal_rx_skew_deg = 360.0 * freqs_rf * (float(ct.cal_cable_skew_ps) * 1e-12)
        cal_rx_snr_deg = math.degrees(1.0 / math.sqrt(max(10.0 ** (float(ct.cal_snr_db) / 10.0), 1e-12)))
        ant_man_deg = float(ct.antenna_manifold_error_deg)
        if ct.antenna_to_coupler_cable_m > 0.0 and temp_c is not None:
            dt_ant_c = (
                (ct.antenna_to_coupler_cable_m / (C_LIGHT * 0.82))
                * (ct.antenna_to_coupler_tempco_ppm_per_c * 1e-6)
                * abs(float(temp_c) - T_REF_C)
            )
            ant_cable_drift_deg = 360.0 * freqs_rf * dt_ant_c
        heading_err_deg = float(ct.platform_heading_error_deg)

    # Domain 1: Calibrated RX Residual Phase (deg)
    clk_for_rss = np.where(np.isfinite(clock_skew_deg), clock_skew_deg, 0.0)
    cal_residual_rx_deg = np.sqrt(
        cal_rx_sw_deg**2
        + cal_rx_skew_deg**2
        + cal_rx_snr_deg**2
        + filter_skirt_deg**2
        + lo1_decorr_arr**2
        + lo2_decorr_arr**2
        + time_mux_lo_arr**2
        + time_mux_dop_arr**2
        + clk_for_rss**2
        + agc_state_deg**2
        + xtalk_phase_deg**2
        + am_pm_deg**2
        + (0.15 * rf_coax_slope_deg) ** 2
    )

    # Domain 2: Uncalibrated Antenna Manifold Phase (deg)
    ant_manifold_phase_deg = np.sqrt(
        ant_man_deg**2 + cal_dir_bias_deg**2 + ant_cable_drift_deg**2 + emitter_decorr_arr**2
    )

    # 10. Thermal-Noise SNR-Limited AOA CRLB Floor
    if field_strength_uv_m is not None:
        p_sig_dbm_arr, _ = field_strength_to_available_mds_dbm(field_strength_uv_m, freqs_rf, chain.antenna)
    else:
        p_sig_dbm_arr = np.full(n_freq, float(signal_power_dbm), dtype=float)

    p_sig_w = dbm_to_w(p_sig_dbm_arr)
    b_sig = float(chain.rbw_hz)
    p_noise_rbw_w = K_BOLTZMANN * casc.t_sys_k * b_sig
    snr_lin = np.maximum(p_sig_w / np.maximum(p_noise_rbw_w, 1e-30), 1e-12)
    channel_snr_db = 10.0 * np.log10(snr_lin)

    n_eff = max(1.0, b_sig * float(channel_array.dwell_time_s))
    # 2-channel differential phase CRLB with amplitude disparity delta_p on channel 2
    snr2_lin = snr_lin * (10.0 ** (-delta_p / 10.0))
    sigma_dphi_snr_rad = np.sqrt(
        (1.0 / (2.0 * n_eff)) * (1.0 / snr_lin + 1.0 / snr2_lin + 1.0 / (snr_lin * snr2_lin))
    )
    snr_crlb_phase_deg = np.degrees(sigma_dphi_snr_rad)

    total_phase_err_deg = np.sqrt(
        cal_residual_rx_deg**2 + ant_manifold_phase_deg**2 + snr_crlb_phase_deg**2
    )

    # Map phase domains -> Bearing (AOA) error via array baseline d/lambda & boresight
    if channel_array.baseline_over_lambda is not None:
        d_over_lam = np.full(n_freq, float(channel_array.baseline_over_lambda), dtype=float)
    else:
        d_over_lam = float(channel_array.baseline_m) * freqs_rf / C_LIGHT

    cos_theta = max(math.cos(math.radians(channel_array.aoa_boresight_deg)), 0.1)
    geom_scale = 2.0 * np.pi * d_over_lam * cos_theta

    aoa_rx_deg = cal_residual_rx_deg / geom_scale
    aoa_ant_deg = ant_manifold_phase_deg / geom_scale
    aoa_snr_deg = snr_crlb_phase_deg / geom_scale
    aoa_heading_deg = np.full(n_freq, heading_err_deg, dtype=float)
    aoa_total_rms_deg = np.sqrt(
        aoa_rx_deg**2 + aoa_ant_deg**2 + aoa_snr_deg**2 + aoa_heading_deg**2
    )

    # Correlative interferometry ambiguity-jump threshold check (for d/lambda > 0.5).
    # A 2-element baseline with d/lambda > 0.5 has unresolvable 2*pi spatial aliasing
    # without a shorter baseline; report NaN margin and warn explicitly rather than
    # claiming a positive ambiguity margin.
    is_two_el_ambig = (channel_array.n_antennas == 2) & (d_over_lam > 0.5)
    ambig_thresh = np.where(
        is_two_el_ambig,
        np.nan,
        np.where(
            d_over_lam > 0.5,
            np.clip(180.0 / (2.0 * np.maximum(d_over_lam, 0.5)), 10.0, 50.0),
            180.0,
        ),
    )
    ambig_margin = np.where(
        np.isfinite(ambig_thresh),
        ambig_thresh - 3.0 * total_phase_err_deg,
        np.nan,
    )
    if np.any(is_two_el_ambig):
        wi2 = int(np.argmax(d_over_lam))
        warnings.append(
            AuditWarning(
                code="DF_TWO_ELEMENT_SPATIAL_AMBIGUITY",
                severity=WarningSeverity.WARNING,
                stage_id=channel_array.id,
                freq_hz=float(freqs_rf[wi2]),
                message=(
                    f"ChannelArray '{channel_array.id}' has only 2 antennas with d/lambda={d_over_lam[wi2]:.2f} > 0.5 "
                    f"at {freqs_rf[wi2] / 1e6:.1f} MHz; single-baseline spatial ambiguity is unresolvable without a shorter baseline or >=3 elements."
                ),
            )
        )
    finite_wide = (d_over_lam > 0.5) & np.isfinite(ambig_margin) & (ambig_margin < 0.0)
    if np.any(finite_wide):
        wi = int(np.nanargmin(np.where(finite_wide, ambig_margin, np.inf)))
        warnings.append(
            AuditWarning(
                code="DF_AMBIGUITY_JUMP_RISK",
                severity=WarningSeverity.CRITICAL,
                stage_id=channel_array.id,
                freq_hz=float(freqs_rf[wi]),
                message=(
                    f"ChannelArray '{channel_array.id}' 3-sigma phase error ({3.0*total_phase_err_deg[wi]:.1f} deg) "
                    f"exceeds wide-baseline (d/lambda={d_over_lam[wi]:.2f}) ambiguity threshold ({ambig_thresh[wi]:.1f} deg)."
                ),
            )
        )

    eff_temp_c = float(temp_c) if temp_c is not None else T_REF_C
    coh_id = build_evaluation_identity(
        kind="coherence",
        chain=channel_array.base_chain,
        freqs_hz=freqs_rf,
        temp_c=temp_c,
        conservatism=conservatism,
        scenario_label=f"ChannelArray:{channel_array.id}",
        scenario_payload=build_coherence_scenario_payload(
            channel_array,
            signal_power_dbm=float(signal_power_dbm),
            blocker_power_dbm=None if blocker_power_dbm is None else float(blocker_power_dbm),
            field_strength_uv_m=field_strength_uv_m,
        ),
    )

    return CoherenceResult(
        array_id=channel_array.id,
        freqs_rf_hz=freqs_rf,
        d_over_lambda=d_over_lam,
        spectral_inversion_sign=spec_inv_sign,
        lo1_tree_result=lo1_res,
        lo2_tree_result=lo2_res,
        filter_skirt_phase_deg=filter_skirt_deg,
        lo1_decorr_phase_deg=lo1_decorr_arr,
        lo2_decorr_phase_deg=lo2_decorr_arr,
        emitter_decorr_phase_deg=emitter_decorr_arr,
        rf_coax_slope_phase_deg=rf_coax_slope_deg,
        time_mux_lo_phase_deg=time_mux_lo_arr,
        time_mux_doppler_phase_deg=time_mux_dop_arr,
        clock_skew_phase_deg=clock_skew_deg,
        agc_state_phase_deg=agc_state_deg,
        crosstalk_phase_deg=xtalk_phase_deg,
        am_pm_phase_deg=am_pm_deg,
        cal_residual_rx_phase_deg=cal_residual_rx_deg,
        cal_directivity_bias_deg=cal_dir_bias_deg,
        ant_manifold_phase_deg=ant_manifold_phase_deg,
        snr_crlb_phase_deg=snr_crlb_phase_deg,
        total_phase_error_deg=total_phase_err_deg,
        aoa_rx_calibrated_deg=aoa_rx_deg,
        aoa_antenna_manifold_deg=aoa_ant_deg,
        aoa_heading_alignment_deg=aoa_heading_deg,
        aoa_snr_crlb_deg=aoa_snr_deg,
        aoa_total_rms_deg=aoa_total_rms_deg,
        channel_snr_db=channel_snr_db,
        effective_xtalk_iso_db=eff_iso_db,
        ambiguity_threshold_deg=ambig_thresh,
        ambiguity_margin_deg=ambig_margin,
        warnings=warnings,
        eval_identity=coh_id,
        n_antennas=channel_array.n_antennas,
        n_channels=channel_array.n_channels,
        array_mode="time_multiplexed" if channel_array.is_time_multiplexed else "simultaneous",
        clock_skew_available=clock_skew_available,
        clock_skew_unavailable_reason=clock_skew_unavailable_reason,
        evaluated_temp_corners_c=(eff_temp_c,),
    )


def sweep_aoa_vs_snr(
    channel_array: ChannelArray,
    freq_hz: float,
    *,
    signal_power_dbm_grid: Sequence[float] | np.ndarray | None = None,
    field_uv_m_grid: Sequence[float] | np.ndarray | None = None,
    temp_c: float | None = None,
) -> AOASNRSweepResult:
    """Sweep terminal signal power or electric field strength to curve AOA CRLB vs HW floor."""
    f_arr = np.array([float(freq_hz)], dtype=float)
    ant = channel_array.base_chain.antenna
    if field_uv_m_grid is not None:
        e_grid = np.asarray(field_uv_m_grid, dtype=float)
        p_grid = np.array(
            [float(field_strength_to_available_mds_dbm(float(e), f_arr, ant)[0][0]) for e in e_grid],
            dtype=float,
        )
    else:
        p_grid = (
            np.asarray(signal_power_dbm_grid, dtype=float)
            if signal_power_dbm_grid is not None
            else np.linspace(-130.0, -70.0, 17)
        )
        e_grid = np.zeros_like(p_grid)

    snr_db = np.empty_like(p_grid)
    aoa_snr = np.empty_like(p_grid)
    aoa_hw = np.empty_like(p_grid)
    aoa_tot = np.empty_like(p_grid)

    for i, p_dbm in enumerate(p_grid):
        res = evaluate_coherence(channel_array, f_arr, signal_power_dbm=float(p_dbm), temp_c=temp_c)
        snr_db[i] = float(res.channel_snr_db[0])
        aoa_snr[i] = float(res.aoa_snr_crlb_deg[0])
        aoa_hw[i] = float(
            math.sqrt(
                res.aoa_rx_calibrated_deg[0] ** 2
                + res.aoa_antenna_manifold_deg[0] ** 2
                + res.aoa_heading_alignment_deg[0] ** 2
            )
        )
        aoa_tot[i] = float(res.aoa_total_rms_deg[0])

    return AOASNRSweepResult(
        freq_hz=float(freq_hz),
        signal_power_dbm=p_grid,
        field_strength_uv_m=e_grid,
        channel_snr_db=snr_db,
        aoa_snr_crlb_deg=aoa_snr,
        aoa_hardware_floor_deg=aoa_hw,
        aoa_total_rms_deg=aoa_tot,
    )


# ---------------------------------------------------------------------------
# 3. Hop-and-Dwell Scan Budget & ParametricPLL f_loop Trade
# ---------------------------------------------------------------------------
def evaluate_scan_budget(
    chain: Chain,
    *,
    lo_source: LO | None = None,
    step_hz: float | None = None,
    filter_switch_time_s: float = 2e-6,
    dsa_agc_settle_s: float = 1e-6,
    ddc_flush_time_s: float = 2e-6,
    divider_resync_time_s: float = 0.0,
    fft_window_factor: float = 1.5,
    min_dwell_s: float | None = None,
    target_scan_rate_thz_s: float | None = None,
) -> ScanBudgetResult:
    """Compute hop-and-dwell scan rate coupled to ParametricPLL f_loop & ping_pong_lo.

    docs/SPEC.md §8.3:
    Total per-hop time = effective_pll_overhead + filter_switch + dsa_agc_settle
                       + ddc_flush + divider_resync + fft_dwell (>= fft_window_factor / RBW).
    When ping_pong_lo=True, PLL lock time is amortized across the previous dwell:
        effective_pll_overhead = max(0, tau_lock - fft_dwell) + ping_pong_switch_time_s.
    """
    _, mixers, _ = split_domain_segments(chain)
    lo_eff = lo_source
    if lo_eff is None:
        lo_eff = next((m.lo_source for m in mixers if m.lo_source is not None), None)

    fft_dwell = max(float(fft_window_factor) / float(chain.rbw_hz), float(min_dwell_s or 0.0))
    tau_lock = lo_eff.lock_time_s() if lo_eff is not None else 0.0
    ping_pong = bool(lo_eff.ping_pong_lo) if lo_eff is not None else False
    pp_sw = float(lo_eff.ping_pong_switch_time_s) if lo_eff is not None else 0.0
    f_loop = float(lo_eff.parametric_pll.f_loop_hz) if (lo_eff is not None and lo_eff.parametric_pll is not None) else None

    if ping_pong:
        eff_pll_s = max(0.0, tau_lock - fft_dwell) + pp_sw
    else:
        eff_pll_s = tau_lock

    total_hop_s = (
        eff_pll_s
        + float(filter_switch_time_s)
        + float(dsa_agc_settle_s)
        + float(ddc_flush_time_s)
        + float(divider_resync_time_s)
        + fft_dwell
    )
    eff_step_hz = float(step_hz) if step_hz is not None else float(chain.rtbw_hz)
    scan_rate_hz_s = eff_step_hz / max(total_hop_s, 1e-18)
    scan_rate_thz_s = scan_rate_hz_s / 1e12

    warnings: list[AuditWarning] = []
    compliant = True
    if target_scan_rate_thz_s is not None and scan_rate_thz_s < float(target_scan_rate_thz_s):
        compliant = False
        warnings.append(
            AuditWarning(
                code="SCAN_RATE_BELOW_TARGET",
                severity=WarningSeverity.WARNING,
                message=(
                    f"Scan rate {scan_rate_thz_s:.3f} THz/s falls below target "
                    f"{target_scan_rate_thz_s:.3f} THz/s (hop+dwell={total_hop_s*1e6:.1f} us)."
                ),
            )
        )

    return ScanBudgetResult(
        f_loop_hz=f_loop,
        ping_pong_lo=ping_pong,
        pll_lock_time_s=tau_lock,
        effective_pll_overhead_s=eff_pll_s,
        filter_switch_time_s=float(filter_switch_time_s),
        dsa_agc_settle_s=float(dsa_agc_settle_s),
        ddc_flush_time_s=float(ddc_flush_time_s),
        divider_resync_time_s=float(divider_resync_time_s),
        fft_dwell_time_s=fft_dwell,
        total_hop_dwell_s=total_hop_s,
        step_hz=eff_step_hz,
        scan_rate_hz_s=scan_rate_hz_s,
        scan_rate_thz_s=scan_rate_thz_s,
        target_scan_rate_thz_s=target_scan_rate_thz_s,
        compliant=compliant,
        warnings=warnings,
    )


def sweep_pll_loop_bw(
    chain: Chain,
    profile: BlockerProfile,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    f_loop_grid_hz: Sequence[float] | np.ndarray,
    *,
    lo_template: LO | None = None,
    target_scan_rate_thz_s: float = 1.0,
    max_recip_nf_deg_db: float = 1.0,
    ping_pong_lo: bool | None = None,
    **scan_kwargs: float,
) -> PLLLoopBWSweepResult:
    """Sweep ParametricPLL f_loop_hz across both scan rate and co-site reciprocal-mixing desense."""
    f_grid = np.asarray(f_loop_grid_hz, dtype=float)
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    _, mixers, _ = split_domain_segments(chain)

    tau_lock_arr = np.empty(f_grid.size, dtype=float)
    scan_thz_arr = np.empty(f_grid.size, dtype=float)
    nf_deg_arr = np.empty(f_grid.size, dtype=float)
    p_rec_arr = np.empty(f_grid.size, dtype=float)

    base_lo = lo_template
    if base_lo is None and mixers:
        base_lo = mixers[0].lo_source
    if base_lo is None and chain.adc is not None:
        base_lo = chain.adc.clock_lo
    if base_lo is None or base_lo.parametric_pll is None:
        raise ValueError("sweep_pll_loop_bw requires a ParametricPLL-backed LO.")

    for i, f_lp in enumerate(f_grid):
        pll_i = base_lo.parametric_pll.model_copy(update={"f_loop_hz": float(f_lp)})
        lo_upd: dict[str, object] = {"parametric_pll": pll_i}
        if ping_pong_lo is not None:
            lo_upd["ping_pong_lo"] = ping_pong_lo
        lo_i = base_lo.model_copy(update=lo_upd)

        ch_i = chain
        if mixers:
            m0 = mixers[0].model_copy(update={"lo_source": lo_i})
            new_stages = [m0 if st.id == m0.id else st for st in chain.stages]
            ch_i = chain.model_copy(update={"stages": new_stages})
        elif chain.adc is not None:
            ch_i = chain.model_copy(update={"adc": chain.adc.model_copy(update={"clock_lo": lo_i})})

        sc = evaluate_scan_budget(ch_i, lo_source=lo_i, target_scan_rate_thz_s=target_scan_rate_thz_s, **scan_kwargs)
        rec = evaluate_reciprocal_mixing(ch_i, profile, freqs_rf, max_recip_nf_deg_db=max_recip_nf_deg_db)
        tau_lock_arr[i] = sc.pll_lock_time_s
        scan_thz_arr[i] = sc.scan_rate_thz_s
        nf_deg_arr[i] = float(np.max(rec.nf_deg_recip_db))
        p_rec_arr[i] = float(np.max(rec.p_recip_rbw_dbm))

    feasible = (scan_thz_arr >= target_scan_rate_thz_s) & (nf_deg_arr <= max_recip_nf_deg_db)
    return PLLLoopBWSweepResult(
        f_loop_hz=f_grid,
        pll_lock_time_s=tau_lock_arr,
        scan_rate_thz_s=scan_thz_arr,
        nf_deg_recip_db=nf_deg_arr,
        p_recip_rbw_dbm=p_rec_arr,
        feasible_mask=feasible,
    )


# ---------------------------------------------------------------------------
# 4. Distributed TDOA Geolocation Budget
# ---------------------------------------------------------------------------
def evaluate_tdoa_budget(
    channel_array: ChannelArray,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    *,
    signal_power_dbm: float = -100.0,
    signal_bw_hz: float | None = None,
    integration_time_s: float | None = None,
    group_delay_drift_ns: float = 1.0,
) -> TDOABudgetResult:
    """Compute distributed TDOA CRLB + group-delay drift + clock-sync geolocation budget.

    docs/SPEC.md §8.3:
        sigma_tau,CRLB = 1 / (2 * pi * f_rms * sqrt(2 * B * T * SNR_eff))
        with f_rms = B / sqrt(12) for a flat rectangular signal spectrum of width B.
    """
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    chain = channel_array.base_chain
    casc = evaluate_cascade(chain, freqs_rf)

    b_sig = float(signal_bw_hz or channel_array.tdoa_signal_bw_hz or chain.rtbw_hz)
    t_int = float(integration_time_s or channel_array.dwell_time_s)

    p_sig_w = float(dbm_to_w(signal_power_dbm))
    p_noise_w = K_BOLTZMANN * casc.t_sys_k * b_sig
    snr_lin = np.maximum(p_sig_w / np.maximum(p_noise_w, 1e-30), 1e-12)
    snr_db = 10.0 * np.log10(snr_lin)

    # Effective Stein 2-sensor SNR: 1/SNR_eff = 2/SNR + 1/SNR^2
    snr_eff = snr_lin / (2.0 + 1.0 / snr_lin)
    f_rms = b_sig / math.sqrt(12.0)
    bt = max(b_sig * t_int, 1.0)
    sigma_crlb_s = 1.0 / (2.0 * np.pi * f_rms * np.sqrt(2.0 * bt * snr_eff))
    tdoa_crlb_ns = sigma_crlb_s * 1e9

    gd_ns = np.full(freqs_rf.shape, float(group_delay_drift_ns), dtype=float)
    sync_ns = float(channel_array.tdoa_clock_sync_ns)
    tot_ns = np.sqrt(tdoa_crlb_ns**2 + gd_ns**2 + sync_ns**2)
    range_diff_m = (tot_ns * 1e-9) * C_LIGHT

    return TDOABudgetResult(
        freqs_rf_hz=freqs_rf,
        signal_bw_hz=b_sig,
        integration_time_s=t_int,
        snr_db=snr_db,
        tdoa_crlb_ns=tdoa_crlb_ns,
        group_delay_drift_ns=gd_ns,
        clock_sync_ns=sync_ns,
        total_tdoa_rms_ns=tot_ns,
        range_diff_error_m=range_diff_m,
    )
