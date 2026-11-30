"""Co-site EW survivability, TX-vs-RX harmonics, OOB IMD, POI & reciprocal mixing (Phase 3).

Implements docs/SPEC.md §§5.2, 5.5 and 8.2:
- Co-site coupling S21_cosite(f), SwitchedNotchState, and C2 BlankingState propagation
  through evaluate_linear_segment().
- Aggregate multi-band CW thermal burnout (P_max,CW), wave-derived multi-tone coherent
  peak port voltage (sum |V_port|) vs multi-tone RMS port current (sqrt(0.5 * sum |I_port|^2)),
  peak pulsed power, and optional inert RF switch hot-switching checks (p_max_hot_switch_dbm).
- Clean separation of jammer TX broadband noise & TX-emitted PA harmonics (tx_hd2_dbc,
  tx_hd3_dbc) from receiver-generated single-tone harmonics (HD2, HD3) and stage-by-stage
  output-referred OOB 2-tone IMD (with 2-tone compression & IN_COMPRESSION_LINEARITY_INVALID).
- PIN limiter clamping, sub-clamping IMD, swept-chirp transient crossings, and pulsed-ELINT
  blind-time duty cycle & POI loss.
- Dimensionally exact log-offset Gauss-Legendre quadrature & piecewise power-law integrals
  (explicitly banning naive uniform-grid trapezoidal integration across steep 1/f^3 skirts):
  - Superheterodyne dual-sideband mixer kernel (signal + 1/R_IRM image, |df| < RBW/2 guard,
    Multiplier +20*log10(N) scaling).
  - Direct-RF periodic Poisson-summed ADC kernel over k in [-K_max, K_max] with (f_b/f_clk)^2
    scaling, |H_clk(df)|^2, and intrinsic ADC aperture-jitter floor sigma_t_int.
  - Clean separation of in-RBW / in-RTBW + Nyquist-aliased co-channel interference from
    victim-RBW reciprocal mixing desense and wideband RTBW reciprocal-noise loading.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.cascade import (
    _map_if_to_rf_pair,
    _resolve_ant_gamma,
    _stage_large_signal_output,
    dbm_to_w,
    evaluate_cascade,
    lin_to_db,
    resolve_mixer_lo_freqs_hz,
    split_domain_segments,
    w_to_dbm,
)
from corede.engine.identity import (
    EvaluationIdentity,
    build_cosite_scenario_payload,
    build_evaluation_identity,
)
from corede.engine.models import (
    ADC,
    LNA,
    LO,
    K_BOLTZMANN,
    AuditWarning,
    Balun,
    BlockerProfile,
    Chain,
    ConservatismConfig,
    Limiter,
    Mixer,
    RFNode,
    Switch,
    WarningSeverity,
)
from corede.engine.sparam import aggregate_multitone_port_stress, evaluate_linear_segment


# ---------------------------------------------------------------------------
# Result Schemas
# ---------------------------------------------------------------------------
class StageStressRecord(BaseModel):
    """Per-stage co-site survivability and stress margins."""

    stage_id: str
    stage_kind: str
    p_cw_total_dbm: float
    p_max_cw_dbm: float | None = None
    cw_margin_db: float | None = None
    p_peak_max_dbm: float | None = None
    p_max_peak_dbm: float | None = None
    peak_power_margin_db: float | None = None
    v_peak_multi_v: float
    v_peak_limit_v: float | None = None
    v_peak_margin_db: float | None = None
    i_peak_multi_a: float
    i_rms_multi_a: float
    i_rms_limit_a: float | None = None
    i_rms_margin_db: float | None = None
    compression_db: float = 0.0
    limiter_clamped: bool = False


class HarmonicSpurRecord(BaseModel):
    """Single-tone harmonic spur cleanly tagged by TX-emitted vs RX-generated origin."""

    blocker_id: str
    source_origin: Literal["tx_emitted", "rx_generated"]
    stage_id: str | None = None
    harmonic_order: Literal[2, 3]
    f_blocker_hz: float
    f_harmonic_hz: float
    f_folded_hz: float
    level_at_ant_dbm: float
    in_rtbw: bool


class OOBIMDRecord(BaseModel):
    """Out-of-band two-tone IMD product referred to antenna input and stage output."""

    pair_id: str
    order: Literal[2, 3]
    f1_hz: float
    f2_hz: float
    f_product_hz: float
    f_folded_hz: float
    p_out_coh_dbm: float
    p_out_incoh_dbm: float
    p_ant_equiv_coh_dbm: float
    p_ant_equiv_incoh_dbm: float
    in_rtbw: bool
    stage_contributions_dbm: dict[str, float] = Field(default_factory=dict)


class ChirpCrossingRecord(BaseModel):
    """Swept-chirp jammer transient crossing duty cycle and POI summary."""

    chirp_id: str
    sweep_rate_hz_s: float
    sweep_span_hz: float
    tau_cross_s: float
    sweep_period_s: float
    crossing_rate_hz: float
    p_ant_dbm: float
    duty_cycle: float


class ReciprocalMixingResult(BaseModel):
    """RBW- vs RTBW-separated reciprocal mixing and co-channel interference summary."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freqs_rf_hz: np.ndarray
    freqs_if_hz: np.ndarray
    thermal_noise_rbw_dbm: np.ndarray
    thermal_noise_rtbw_dbm: np.ndarray
    p_recip_rbw_dbm: np.ndarray
    p_recip_rtbw_dbm: np.ndarray
    image_recip_rbw_dbm: np.ndarray
    adc_intrinsic_jitter_rbw_dbm: np.ndarray
    p_coch_rbw_dbm: np.ndarray
    p_coch_rtbw_dbm: np.ndarray
    p_tx_noise_rbw_dbm: np.ndarray
    p_tx_noise_rtbw_dbm: np.ndarray
    total_interference_rbw_dbm: np.ndarray
    total_interference_rtbw_dbm: np.ndarray
    nf_deg_recip_db: np.ndarray
    total_desense_db: np.ndarray
    warnings: list[AuditWarning] = Field(default_factory=list)


class CoSiteResult(BaseModel):
    """Complete Phase 3 co-site EW survivability, harmonics, IMD, POI & reciprocal mixing."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    profile_name: str
    freqs_rf_hz: np.ndarray
    stage_stress: list[StageStressRecord]
    survivable: bool
    any_in_compression: bool
    any_limiter_clamped: bool
    tx_harmonic_spurs: list[HarmonicSpurRecord]
    rx_harmonic_spurs: list[HarmonicSpurRecord]
    oob_imd_products: list[OOBIMDRecord]
    noise_im3_regrowth_rbw_dbm: np.ndarray | None = None
    chirp_crossings: list[ChirpCrossingRecord]
    recovery_time_total_s: float
    blind_duty_cycle: float
    poi_loss_frac: float
    reciprocal_mixing: ReciprocalMixingResult
    warnings: list[AuditWarning] = Field(default_factory=list)
    eval_identity: EvaluationIdentity | None = None


# ---------------------------------------------------------------------------
# Log-Offset Quadrature & Exact Piecewise Power-Law Integrators
# ---------------------------------------------------------------------------
def integrate_piecewise_power_law(
    df_lo: float,
    df_hi: float,
    f_knots: Sequence[float] | np.ndarray,
    l_knots: Sequence[float] | np.ndarray,
) -> float:
    """Analytically integrate a piecewise power-law PSD L(df) over [df_lo, df_hi].

    docs/SPEC.md §8.2:
    Each knot pair (f_i, L_i) -> (f_{i+1}, L_{i+1}) defines L(df) = L_i * (df / f_i)^(-alpha).
    Clamps flat outside [f_knots[0], f_knots[-1]] consistently with log-log interp.
    """
    if df_hi <= df_lo or df_hi <= 0.0:
        return 0.0
    fk = np.asarray(f_knots, dtype=float)
    lk = np.asarray(l_knots, dtype=float)
    if fk.size != lk.size or fk.size < 1:
        raise ValueError("f_knots and l_knots must be non-empty arrays of equal length.")
    if fk.size == 1:
        return float(lk[0]) * (df_hi - df_lo)

    total = 0.0
    a = max(float(df_lo), 1e-12)
    b = float(df_hi)

    # Left flat tail (< f_knots[0])
    if a < fk[0]:
        hi_seg = min(b, float(fk[0]))
        if hi_seg > a:
            total += float(lk[0]) * (hi_seg - a)

    # Interior power-law segments
    for i in range(fk.size - 1):
        seg_lo = max(a, float(fk[i]))
        seg_hi = min(b, float(fk[i + 1]))
        if seg_hi <= seg_lo:
            continue
        f0, f1 = float(fk[i]), float(fk[i + 1])
        l0, l1 = float(lk[i]), float(lk[i + 1])
        if l0 <= 0.0 or l1 <= 0.0:
            total += 0.5 * (l0 + l1) * (seg_hi - seg_lo)
            continue
        alpha = -math.log(l1 / l0) / math.log(f1 / f0)
        one_minus_a = 1.0 - alpha
        if abs(one_minus_a) < 1e-10:
            total += l0 * f0 * math.log(seg_hi / seg_lo)
        else:
            coeff = l0 * (f0**alpha) / one_minus_a
            total += coeff * ((seg_hi**one_minus_a) - (seg_lo**one_minus_a))

    # Right flat tail (> f_knots[-1])
    if b > fk[-1]:
        lo_seg = max(a, float(fk[-1]))
        if b > lo_seg:
            total += float(lk[-1]) * (b - lo_seg)

    return float(total)


def integrate_log_offset(
    fn: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    center: float,
    *,
    rbw_guard_hz: float = 0.0,
    breakpoints: Sequence[float] = (),
    n_gauss: int = 24,
) -> float:
    """Integrate ``fn(f)`` over [a, b] using log-spaced offset Gauss-Legendre quadrature.

    docs/SPEC.md §8.2:
    Explicitly bans naive uniform-grid integration across steep 1/f^3 skirts by
    substituting u = ln|f - center| (df = |f - center| du) on sub-intervals split
    at ``center +/- rbw_guard_hz/2`` and all ``breakpoints``, subdivided into at
    most 1.5-decade intervals.
    """
    if b <= a:
        return 0.0

    half_guard = 0.5 * max(float(rbw_guard_hz), 0.0)
    splits: set[float] = {float(a), float(b)}
    if a < center < b:
        splits.add(float(center))
    if half_guard > 0.0:
        for edge in (center - half_guard, center + half_guard):
            if a < edge < b:
                splits.add(float(edge))
    for bp in breakpoints:
        if a < bp < b:
            splits.add(float(bp))

    pts = sorted(splits)
    xi, wi = np.polynomial.legendre.leggauss(n_gauss)
    total = 0.0
    eps_d = 1e-6 * max(abs(b - a), 1.0)

    for i in range(len(pts) - 1):
        x0, x1 = pts[i], pts[i + 1]
        if x1 <= x0:
            continue
        mid = 0.5 * (x0 + x1)
        if half_guard > 0.0 and abs(mid - center) < half_guard - 1e-12:
            continue

        sign = 1.0 if mid >= center else -1.0
        d0 = max(abs(x0 - center), eps_d if half_guard == 0.0 else half_guard * 0.999999999)
        d1 = max(abs(x1 - center), eps_d if half_guard == 0.0 else half_guard * 0.999999999)
        d_lo = min(d0, d1)
        d_hi = max(d0, d1)
        if d_hi <= d_lo * (1.0 + 1e-14):
            continue

        u_lo = math.log(d_lo)
        u_hi = math.log(d_hi)
        n_sub = max(1, int(math.ceil((u_hi - u_lo) / math.log(10.0**1.5))))
        u_edges = np.linspace(u_lo, u_hi, n_sub + 1)

        for j in range(n_sub):
            ua, ub = float(u_edges[j]), float(u_edges[j + 1])
            half_w = 0.5 * (ub - ua)
            u_nodes = half_w * xi + 0.5 * (ua + ub)
            d_nodes = np.exp(u_nodes)
            f_nodes = center + sign * d_nodes
            vals = np.asarray(fn(f_nodes), dtype=float)
            total += float(np.sum(vals * d_nodes * half_w * wi))

    return float(total)


# ---------------------------------------------------------------------------
# Reciprocal-Mixing Kernels (Superhet Dual-Sideband & Direct-RF Poisson Sum)
# ---------------------------------------------------------------------------
def _effective_mixer_lo(mixer: Mixer) -> LO | None:
    if mixer.lo_source is not None:
        return mixer.lo_source
    return None


def kernel_superhet_mixer(
    f_if_hz: float | np.ndarray,
    f_b_hz: float | np.ndarray,
    mixer: Mixer,
    lo_source: LO,
    *,
    rbw_hz: float = 0.0,
    lo_freqs_hz: float | np.ndarray | None = None,
) -> np.ndarray:
    """Superheterodyne dual-sideband reciprocal-mixing kernel K_mix(f_IF; f_b) [Hz^-1].

    docs/SPEC.md §8.2:
        K_mix(f_IF; f_b) = L_LO,eff(|f_b - f_sig(f_IF)|) + (1/R_IRM) * L_LO,eff(|f_b - f_im(f_IF)|)
    with |df| < RBW/2 carrier-region singularity guard on both signal and image paths
    and Multiplier +20*log10(N) scaling.
    """
    f_if = np.asarray(f_if_hz, dtype=float)
    f_b = np.asarray(f_b_hz, dtype=float)
    f_sig, f_im = _map_if_to_rf_pair(f_if, mixer, lo_freqs_hz=lo_freqs_hz)
    mult_n = mixer.lo_multiplier.factor if mixer.lo_multiplier is not None else 1

    half_rbw = 0.5 * max(float(rbw_hz), 0.0)
    df_sig = np.abs(f_b - f_sig)
    df_im = np.abs(f_b - f_im)

    guard_sig = df_sig >= half_rbw if half_rbw > 0.0 else df_sig > 0.0
    guard_im = df_im >= half_rbw if half_rbw > 0.0 else df_im > 0.0

    pn_sig = np.where(guard_sig, lo_source.eval_ssb_pn_lin(np.maximum(df_sig, 1e-3), multiplier_n=mult_n), 0.0)
    pn_im = np.where(guard_im, lo_source.eval_ssb_pn_lin(np.maximum(df_im, 1e-3), multiplier_n=mult_n), 0.0)
    r_irm = 10.0 ** (float(mixer.r_irm_db) / 10.0)
    return pn_sig + pn_im / r_irm


def _clock_filter_mag_sq(adc: ADC, df_hz: np.ndarray) -> np.ndarray:
    """Evaluate |H_clk(df)|^2 from scalar f_clk_bw_hz, Butterworth order, or h_clk_curve plugin."""
    if adc.h_clk_curve is not None:
        if callable(adc.h_clk_curve):
            return np.asarray(adc.h_clk_curve(df_hz), dtype=float)
        if isinstance(adc.h_clk_curve, Sequence):
            kf = np.array([p[0] for p in adc.h_clk_curve], dtype=float)
            kh = np.array([p[1] for p in adc.h_clk_curve], dtype=float)
            return np.interp(df_hz, kf, kh, left=kh[0], right=0.0)

    f_bw = float(adc.f_clk_bw_hz) if adc.f_clk_bw_hz is not None else 0.5 * float(adc.fs_hz)
    if adc.clk_filter_order is not None:
        return 1.0 / (1.0 + (df_hz / max(f_bw, 1.0)) ** (2 * int(adc.clk_filter_order)))
    return np.where(df_hz <= f_bw, 1.0, 0.0)


def kernel_direct_rf_adc(
    f_v_hz: float | np.ndarray,
    f_b_hz: float | np.ndarray,
    adc: ADC,
    clk_lo: LO | None,
    *,
    rbw_hz: float = 0.0,
) -> np.ndarray:
    """Periodic Poisson-summed Direct-RF ADC reciprocal-mixing kernel K_ADC(f_v; f_b) [Hz^-1].

    docs/SPEC.md §8.2:
        K_ADC(f_v; f_b) = (f_b / f_clk)^2 * sum_{k=-K_max}^{K_max} [
            L_clk,eff(|f_v - f_b,fold + k*f_s|) + L_clk,eff(|f_v + f_b,fold + k*f_s|)
        ] + (2*pi*f_b*sigma_t_int)^2 / (f_s / 2)
    Retains true RF f_b in (f_b / f_clk)^2 and (2*pi*f_b*sigma_t_int)^2 while folding
    into Nyquist-1 f_b,fold in [0, f_s/2].
    """
    f_v = np.asarray(f_v_hz, dtype=float)
    f_b = np.asarray(f_b_hz, dtype=float)
    fs = float(adc.fs_hz)
    f_v_fold = np.abs(f_v - fs * np.round(f_v / fs))
    f_b_fold = np.abs(f_b - fs * np.round(f_b / fs))

    # Intrinsic white ADC aperture-jitter floor (Hz^-1)
    k_int = ((2.0 * np.pi * f_b * float(adc.sigma_t_int_s)) ** 2) / (0.5 * fs)

    if clk_lo is None:
        return np.broadcast_to(k_int, np.broadcast_shapes(f_v.shape, f_b.shape)).copy()

    f_clk = float(clk_lo.freq_hz)
    f_bw = float(adc.f_clk_bw_hz) if adc.f_clk_bw_hz is not None else 0.5 * fs
    if adc.clk_filter_order is not None:
        f_bw_span = max(f_bw * 4.0, fs)
    else:
        f_bw_span = f_bw
    k_max = int(math.ceil(f_bw_span / fs)) + 1

    half_rbw = 0.5 * max(float(rbw_hz), 0.0)
    b_shape = np.broadcast_shapes(f_v_fold.shape, f_b_fold.shape, f_b.shape)
    sum_l = np.zeros(b_shape, dtype=float)
    fv_b = np.broadcast_to(f_v_fold, b_shape)
    fbf_b = np.broadcast_to(f_b_fold, b_shape)

    for k in range(-k_max, k_max + 1):
        for df_raw in (np.abs(fv_b - fbf_b + k * fs), np.abs(fv_b + fbf_b + k * fs)):
            guard = df_raw >= half_rbw if half_rbw > 0.0 else df_raw > 0.0
            h_sq = _clock_filter_mag_sq(adc, df_raw)
            active = guard & (h_sq > 0.0)
            if np.any(active):
                df_safe = np.where(active, np.maximum(df_raw, 1e-3), 1.0)
                l_val = clk_lo.eval_ssb_pn_lin(df_safe) * h_sq
                sum_l += np.where(active, l_val, 0.0)

    k_ext = ((np.broadcast_to(f_b, b_shape) / f_clk) ** 2) * sum_l
    return k_ext + np.broadcast_to(k_int, b_shape)


# ---------------------------------------------------------------------------
# Front-End Co-Site Coupling, Notch & Blanking Helpers
# ---------------------------------------------------------------------------
def _notch_gain_lin(profile: BlockerProfile, freqs_hz: np.ndarray) -> np.ndarray:
    """Apply SwitchedNotchState attenuation (notch_depth_db inside BW, passband_loss_db outside)."""
    ns = profile.notch_state
    if not ns.enabled:
        return np.ones(freqs_hz.shape, dtype=float)
    loss_db = np.full(freqs_hz.shape, float(ns.passband_loss_db), dtype=float)
    half_bw = 0.5 * float(ns.notch_bw_hz)
    for fc in ns.notch_freqs_hz:
        in_notch = np.abs(freqs_hz - float(fc)) <= half_bw
        loss_db = np.where(in_notch, np.maximum(loss_db, float(ns.notch_depth_db)), loss_db)
    return 10.0 ** (-loss_db / 10.0)


def _ant_blocker_cw_power_w(
    profile: BlockerProfile,
    freq_hz: float,
    tx_power_dbm: float,
    *,
    is_pulsed_or_chirp: bool = False,
) -> float:
    """Compute available co-site blocker power at RX antenna terminal (W)."""
    f_arr = np.array([float(freq_hz)])
    coup_db = float(profile.coupling_db_at(f_arr)[0])
    p_ant_w = float(dbm_to_w(tx_power_dbm + coup_db)) * float(_notch_gain_lin(profile, f_arr)[0])
    if profile.blanking_state.enabled and is_pulsed_or_chirp:
        p_ant_w *= 10.0 ** (-float(profile.blanking_state.blanking_isolation_db) / 10.0)
    return p_ant_w


def _ant_barrage_psd_w_hz(profile: BlockerProfile, freqs_hz: np.ndarray) -> np.ndarray:
    """Return total coupled barrage blocker PSD at RX antenna terminal (W/Hz)."""
    f = np.asarray(freqs_hz, dtype=float)
    if not profile.barrage_blockers:
        return np.zeros(f.shape, dtype=float)
    coup_lin = 10.0 ** (profile.coupling_db_at(f) / 10.0)
    notch_lin = _notch_gain_lin(profile, f)
    psd_w_hz = np.zeros(f.shape, dtype=float)
    for bar in profile.barrage_blockers:
        p_dbm_hz = bar.psd_dbm_hz_at(f)
        valid = np.isfinite(p_dbm_hz)
        psd_w_hz[valid] += dbm_to_w(p_dbm_hz[valid])
    return psd_w_hz * coup_lin * notch_lin


def _ant_tx_noise_psd_w_hz(profile: BlockerProfile, freqs_hz: np.ndarray) -> np.ndarray:
    """Return coupled jammer TX broadband noise PSD at RX antenna terminal (W/Hz)."""
    f = np.asarray(freqs_hz, dtype=float)
    n_dbm_hz = profile.tx_noise_psd_dbm_hz_at(f)
    valid = np.isfinite(n_dbm_hz)
    if not np.any(valid):
        return np.zeros(f.shape, dtype=float)
    coup_lin = 10.0 ** (profile.coupling_db_at(f) / 10.0)
    notch_lin = _notch_gain_lin(profile, f)
    out = np.zeros(f.shape, dtype=float)
    out[valid] = dbm_to_w(n_dbm_hz[valid]) * coup_lin[valid] * notch_lin[valid]
    return out


def _eval_plane_gt(
    chain: Chain,
    plane_stages: Sequence[RFNode],
    freqs_hz: np.ndarray,
    *,
    gamma_l_plane: complex | np.ndarray = 0.0,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
) -> np.ndarray:
    """Evaluate wave-derived transducer gain G_T from antenna to target mixer/ADC plane."""
    if freqs_hz.size == 0:
        return np.empty((0,), dtype=float)
    seg = evaluate_linear_segment(
        plane_stages,
        freqs_hz,
        gamma_s=_resolve_ant_gamma(chain, freqs_hz, None),
        gamma_l=gamma_l_plane,
        temp_c=temp_c,
        conservatism=conservatism,
    )
    return seg.g_t_tot


def _fold_to_nyquist1(f_hz: float | np.ndarray, fs_hz: float) -> np.ndarray:
    return np.abs(np.asarray(f_hz, dtype=float) - fs_hz * np.round(np.asarray(f_hz, dtype=float) / fs_hz))


def _adc_bw_mag_sq(adc: ADC, freqs_hz: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + (freqs_hz / float(adc.f_adc_bw_hz)) ** (2 * int(adc.bw_order)))


# ---------------------------------------------------------------------------
# Reciprocal Mixing & Nyquist-Aliased Co-Channel Evaluator
# ---------------------------------------------------------------------------
def evaluate_reciprocal_mixing(
    chain: Chain,
    profile: BlockerProfile,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    *,
    temp_c: float | None = None,
    max_recip_nf_deg_db: float = 1.0,
    conservatism: ConservatismConfig | None = None,
) -> ReciprocalMixingResult:
    """Evaluate RBW- vs RTBW-separated reciprocal mixing and co-channel desense.

    docs/SPEC.md §8.2:
    - Evaluates at actual Mixer 1 / Mixer 2 / Direct-RF ADC reference planes.
    - Integrates continuous barrage PSD with log-offset Gauss-Legendre quadrature.
    - Separates Direct-RF Nyquist-aliased co-channel leakage across all k*fs +/- RTBW
      from RBW victim reciprocal-mixing desense and RTBW reciprocal-noise loading.
    """
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    casc = evaluate_cascade(chain, freqs_rf, temp_c=temp_c, conservatism=conservatism)
    segments, mixers, _ = split_domain_segments(chain)
    n_mix = len(mixers)
    n_freq = freqs_rf.size
    rbw = float(chain.rbw_hz)
    rtbw = float(chain.rtbw_hz)

    therm_rbw_w = K_BOLTZMANN * casc.t_sys_k * rbw
    therm_rtbw_w = K_BOLTZMANN * casc.t_sys_k * rtbw

    p_recip_rbw_w = np.zeros(n_freq, dtype=float)
    p_recip_rtbw_w = np.zeros(n_freq, dtype=float)
    img_recip_rbw_w = np.zeros(n_freq, dtype=float)
    adc_int_rbw_w = np.zeros(n_freq, dtype=float)
    p_coch_rbw_w = np.zeros(n_freq, dtype=float)
    p_coch_rtbw_w = np.zeros(n_freq, dtype=float)
    p_tx_noise_rbw_w = np.zeros(n_freq, dtype=float)
    p_tx_noise_rtbw_w = np.zeros(n_freq, dtype=float)

    # Active continuous CW tones + non-blanked chirps (treated at instant peak if unblanked)
    cw_list: list[tuple[float, float]] = [
        (float(b.freq_hz), _ant_blocker_cw_power_w(profile, b.freq_hz, b.tx_power_dbm, is_pulsed_or_chirp=b.is_pulsed))
        for b in profile.cw_blockers
    ]

    # Integrate the summed PSD over its union, once per disjoint interval.
    bar_bps = sorted({edge for bar in profile.barrage_blockers for edge in
                      (float(bar.f_low_hz), float(bar.f_high_hz))})
    bar_spans = []
    for lo, hi in sorted((float(bar.f_low_hz), float(bar.f_high_hz)) for bar in profile.barrage_blockers):
        if bar_spans and lo <= bar_spans[-1][1]:
            bar_spans[-1] = (bar_spans[-1][0], max(hi, bar_spans[-1][1]))
        else:
            bar_spans.append((lo, hi))

    def _plane_gt(stages: Sequence[RFNode], f_arr: np.ndarray) -> np.ndarray:
        return _eval_plane_gt(chain, stages, f_arr, temp_c=temp_c, conservatism=conservatism)

    if n_mix == 0:
        # Direct-RF ADC plane
        adc = chain.adc
        rf_stages = segments[0].stages
        f_nyq_max = max(float(adc.f_adc_bw_hz) * 2.0 if adc is not None else float(np.max(freqs_rf)) * 2.0, 1.0)
        if cw_list:
            f_cw_arr = np.array([c[0] for c in cw_list], dtype=float)
            p_cw_ant = np.array([c[1] for c in cw_list], dtype=float)
            gt_cw = _plane_gt(rf_stages, f_cw_arr)
            if adc is not None:
                gt_cw = gt_cw * _adc_bw_mag_sq(adc, f_cw_arr)
            p_cw_plane = p_cw_ant * gt_cw
        else:
            f_cw_arr = np.empty((0,), dtype=float)
            p_cw_plane = np.empty((0,), dtype=float)

        gt_sig_plane = _plane_gt(rf_stages, freqs_rf)
        if adc is not None:
            gt_sig_plane = gt_sig_plane * _adc_bw_mag_sq(adc, freqs_rf)

        for idx, f_rf in enumerate(freqs_rf):
            f_v = float(f_rf)
            gt_v = max(float(gt_sig_plane[idx]), 1e-30)

            if adc is not None:
                fs = float(adc.fs_hz)
                fv_fold = float(_fold_to_nyquist1(f_v, fs))
                # 1. CW blocker reciprocal mixing + co-channel across all Nyquist aliases
                if f_cw_arr.size > 0:
                    k_tot_cw = kernel_direct_rf_adc(fv_fold, f_cw_arr, adc, adc.clock_lo, rbw_hz=rbw)
                    k_int_cw = ((2.0 * np.pi * f_cw_arr * float(adc.sigma_t_int_s)) ** 2) / (0.5 * fs)
                    n_rec_cw_plane = float(np.sum(p_cw_plane * k_tot_cw))
                    n_int_cw_plane = float(np.sum(p_cw_plane * k_int_cw))
                    p_recip_rbw_w[idx] += (n_rec_cw_plane * rbw) / gt_v
                    p_recip_rtbw_w[idx] += (n_rec_cw_plane * rtbw) / gt_v
                    adc_int_rbw_w[idx] += (n_int_cw_plane * rbw) / gt_v

                    f_cw_fold = _fold_to_nyquist1(f_cw_arr, fs)
                    in_nyq_coch = f_cw_arr <= f_nyq_max
                    in_rbw_cw = in_nyq_coch & (np.abs(f_cw_fold - fv_fold) <= 0.5 * rbw)
                    in_rtbw_cw = in_nyq_coch & (np.abs(f_cw_fold - fv_fold) <= 0.5 * rtbw)
                    p_coch_rbw_w[idx] += float(np.sum(p_cw_plane[in_rbw_cw])) / gt_v
                    p_coch_rtbw_w[idx] += float(np.sum(p_cw_plane[in_rtbw_cw])) / gt_v

                # 2. Barrage reciprocal mixing via log-offset quadrature around folded CW & victim images
                if profile.barrage_blockers:
                    k_max_nyq = int(math.ceil(f_nyq_max / fs)) + 1
                    # Compute center-mirror breakpoints at k*fs +/- fv_fold
                    nyq_centers: list[float] = []
                    for kn in range(0, k_max_nyq + 1):
                        for fc_nyq in (kn * fs + fv_fold, kn * fs - fv_fold):
                            if fc_nyq > 0.0:
                                nyq_centers.append(fc_nyq)

                    def _bar_integrand(fb_vec: np.ndarray, _fv: float = fv_fold) -> np.ndarray:
                        psd_ant = _ant_barrage_psd_w_hz(profile, fb_vec)
                        if not np.any(psd_ant > 0.0):
                            return np.zeros_like(fb_vec)
                        gt_fb = _eval_plane_gt(chain, rf_stages, fb_vec, temp_c=temp_c) * _adc_bw_mag_sq(
                            adc, fb_vec
                        )
                        k_b = kernel_direct_rf_adc(_fv, fb_vec, adc, adc.clock_lo, rbw_hz=rbw)
                        return psd_ant * gt_fb * k_b

                    def _bar_int_only(fb_vec: np.ndarray) -> np.ndarray:
                        psd_ant = _ant_barrage_psd_w_hz(profile, fb_vec)
                        if not np.any(psd_ant > 0.0):
                            return np.zeros_like(fb_vec)
                        gt_fb = _eval_plane_gt(chain, rf_stages, fb_vec, temp_c=temp_c) * _adc_bw_mag_sq(
                            adc, fb_vec
                        )
                        return psd_ant * gt_fb * ((2.0 * np.pi * fb_vec * float(adc.sigma_t_int_s)) ** 2) / (0.5 * fs)

                    for bar_lo, bar_hi in bar_spans:
                        # Split around nearest Nyquist mirror center inside/near [f_low, f_high]
                        c_near = min(
                            nyq_centers,
                            key=lambda c: 0.0
                            if bar_lo <= c <= bar_hi
                            else min(abs(c - bar_lo), abs(c - bar_hi)),
                        )
                        bps = [bp for bp in [*bar_bps, *nyq_centers] if bar_lo < bp < bar_hi]
                        # Also refine around c_near +/- rbw/2
                        n_rec_bar = integrate_log_offset(
                            _bar_integrand,
                            bar_lo,
                            bar_hi,
                            c_near,
                            rbw_guard_hz=0.0,
                            breakpoints=bps,
                        )
                        n_int_bar = integrate_log_offset(
                            _bar_int_only,
                            bar_lo,
                            bar_hi,
                            c_near,
                            rbw_guard_hz=0.0,
                            breakpoints=bps,
                        )
                        p_recip_rbw_w[idx] += (n_rec_bar * rbw) / gt_v
                        p_recip_rtbw_w[idx] += (n_rec_bar * rtbw) / gt_v
                        adc_int_rbw_w[idx] += (n_int_bar * rbw) / gt_v

                # 3. Direct-RF Nyquist-aliased co-channel barrage & TX broadband noise across ALL k*fs +/- BW
                k_max_nyq = int(math.ceil(f_nyq_max / fs)) + 1
                alias_centers: list[float] = []
                for kn in range(0, k_max_nyq + 1):
                    for fc_nyq in (kn * fs + fv_fold, kn * fs - fv_fold):
                        if 0.0 < fc_nyq <= f_nyq_max:
                            alias_centers.append(fc_nyq)
                for fc_al in sorted(set(alias_centers)):
                    for bw_val, target_coch, target_tx in (
                        (rbw, p_coch_rbw_w, p_tx_noise_rbw_w),
                        (rtbw, p_coch_rtbw_w, p_tx_noise_rtbw_w),
                    ):
                        lo_b = max(1.0, fc_al - 0.5 * bw_val)
                        hi_b = fc_al + 0.5 * bw_val
                        grid_b = np.linspace(lo_b, hi_b, 9)
                        gt_b = _plane_gt(rf_stages, grid_b) * _adc_bw_mag_sq(
                            adc, grid_b
                        )
                        bar_w = float(np.trapezoid(_ant_barrage_psd_w_hz(profile, grid_b) * gt_b, grid_b)) / gt_v
                        txn_w = float(np.trapezoid(_ant_tx_noise_psd_w_hz(profile, grid_b) * gt_b, grid_b)) / gt_v
                        target_coch[idx] += bar_w
                        target_tx[idx] += txn_w
            else:
                # No ADC attached: direct RF co-channel TX noise & barrage only
                for bw_val, target_coch, target_tx in (
                    (rbw, p_coch_rbw_w, p_tx_noise_rbw_w),
                    (rtbw, p_coch_rtbw_w, p_tx_noise_rtbw_w),
                ):
                    grid_b = np.linspace(max(1.0, f_v - 0.5 * bw_val), f_v + 0.5 * bw_val, 9)
                    gt_b = _plane_gt(rf_stages, grid_b)
                    target_coch[idx] += float(np.trapezoid(_ant_barrage_psd_w_hz(profile, grid_b) * gt_b, grid_b)) / gt_v
                    target_tx[idx] += float(np.trapezoid(_ant_tx_noise_psd_w_hz(profile, grid_b) * gt_b, grid_b)) / gt_v

    else:
        # Superheterodyne (M=1 or M=2)
        m1 = mixers[0]
        rf_stages = segments[0].stages
        lo1 = _effective_mixer_lo(m1)
        r_irm1 = 10.0 ** (float(m1.r_irm_db) / 10.0)

        f_cw_arr = np.array([c[0] for c in cw_list], dtype=float) if cw_list else np.empty((0,), dtype=float)
        p_cw_ant = np.array([c[1] for c in cw_list], dtype=float) if cw_list else np.empty((0,), dtype=float)
        gt_cw_m1 = _plane_gt(rf_stages, f_cw_arr) if cw_list else np.empty((0,), dtype=float)
        p_cw_m1 = p_cw_ant * gt_cw_m1
        gt_sig_m1 = _plane_gt(rf_stages, freqs_rf)

        lo1_freqs = resolve_mixer_lo_freqs_hz(freqs_rf, m1)
        f_if1_arr, f_im1_arr = _map_if_to_rf_pair(
            casc.freqs_if1_hz if casc.freqs_if1_hz is not None else casc.freqs_if_hz,
            m1,
            lo_freqs_hz=lo1_freqs,
        )
        del f_if1_arr  # freqs_rf is signal RF

        for idx, f_rf in enumerate(freqs_rf):
            f_sig = float(f_rf)
            f_im = float(f_im1_arr[idx])
            f_if1 = float((casc.freqs_if1_hz if casc.freqs_if1_hz is not None else casc.freqs_if_hz)[idx])
            gt_v = max(float(gt_sig_m1[idx]), 1e-30)

            # 1. Mixer 1 reciprocal mixing (Signal + 1/R_IRM Image paths)
            if lo1 is not None:
                if f_cw_arr.size > 0:
                    mult1 = m1.lo_multiplier.factor if m1.lo_multiplier is not None else 1
                    df_s = np.abs(f_cw_arr - f_sig)
                    df_i = np.abs(f_cw_arr - f_im)
                    k_sig = np.where(
                        df_s >= 0.5 * rbw,
                        lo1.eval_ssb_pn_lin(np.maximum(df_s, 1e-3), multiplier_n=mult1),
                        0.0,
                    )
                    k_im = np.where(
                        df_i >= 0.5 * rbw,
                        lo1.eval_ssb_pn_lin(np.maximum(df_i, 1e-3), multiplier_n=mult1),
                        0.0,
                    ) / r_irm1
                    n_rec_sig = float(np.sum(p_cw_m1 * k_sig))
                    n_rec_im = float(np.sum(p_cw_m1 * k_im))
                    p_recip_rbw_w[idx] += ((n_rec_sig + n_rec_im) * rbw) / gt_v
                    p_recip_rtbw_w[idx] += ((n_rec_sig + n_rec_im) * rtbw) / gt_v
                    img_recip_rbw_w[idx] += (n_rec_im * rbw) / gt_v

                if profile.barrage_blockers:
                    def _super_sig(fb_vec: np.ndarray, _fif: float = f_if1) -> np.ndarray:
                        psd_ant = _ant_barrage_psd_w_hz(profile, fb_vec)
                        if not np.any(psd_ant > 0.0):
                            return np.zeros_like(fb_vec)
                        gt_fb = _plane_gt(rf_stages, fb_vec)
                        mult1 = m1.lo_multiplier.factor if m1.lo_multiplier is not None else 1
                        df = np.abs(fb_vec - f_sig)
                        k_s = np.where(
                            df >= 0.5 * rbw,
                            lo1.eval_ssb_pn_lin(np.maximum(df, 1e-3), multiplier_n=mult1),
                            0.0,
                        )
                        return psd_ant * gt_fb * k_s

                    def _super_im(fb_vec: np.ndarray, _fim: float = f_im) -> np.ndarray:
                        psd_ant = _ant_barrage_psd_w_hz(profile, fb_vec)
                        if not np.any(psd_ant > 0.0):
                            return np.zeros_like(fb_vec)
                        gt_fb = _plane_gt(rf_stages, fb_vec)
                        mult1 = m1.lo_multiplier.factor if m1.lo_multiplier is not None else 1
                        df = np.abs(fb_vec - _fim)
                        k_i = np.where(
                            df >= 0.5 * rbw,
                            lo1.eval_ssb_pn_lin(np.maximum(df, 1e-3), multiplier_n=mult1),
                            0.0,
                        ) / r_irm1
                        return psd_ant * gt_fb * k_i

                    for bar_lo, bar_hi in bar_spans:
                        n_s = integrate_log_offset(
                            _super_sig, bar_lo, bar_hi, f_sig, rbw_guard_hz=rbw, breakpoints=bar_bps
                        )
                        n_i = integrate_log_offset(
                            _super_im, bar_lo, bar_hi, f_im, rbw_guard_hz=rbw, breakpoints=bar_bps
                        )
                        p_recip_rbw_w[idx] += ((n_s + n_i) * rbw) / gt_v
                        p_recip_rtbw_w[idx] += ((n_s + n_i) * rtbw) / gt_v
                        img_recip_rbw_w[idx] += (n_i * rbw) / gt_v

            # 2. Optional Mixer 2 reciprocal mixing (Dual-Superhet) at IF1 plane
            if n_mix == 2 and _effective_mixer_lo(mixers[1]) is not None and f_cw_arr.size > 0:
                m2 = mixers[1]
                lo2 = _effective_mixer_lo(m2)
                assert lo2 is not None
                f_if2 = float(casc.freqs_if_hz[idx])
                mult2 = m2.lo_multiplier.factor if m2.lo_multiplier is not None else 1
                f_cw_if1, _ = _map_single_rf_to_if1(f_cw_arr, m1, lo_freq_hz=float(lo1_freqs[idx]))
                valid_if1 = f_cw_if1 > 0.0
                if np.any(valid_if1):
                    casc_cw = evaluate_cascade(chain, f_cw_arr[valid_if1], temp_c=temp_c, conservatism=conservatism)
                    # Power at Mixer 2 input
                    m2_stage_idx = next(i for i, s in enumerate(chain.stages) if s.id == m2.id)
                    p_cw_m2 = p_cw_ant[valid_if1] * casc_cw.g_t_cum_to_stage[m2_stage_idx]
                    gt_sig_m2 = max(float(casc.g_t_cum_to_stage[m2_stage_idx, idx]), 1e-30)
                    k_m2 = kernel_superhet_mixer(f_if2, f_cw_if1[valid_if1], m2, lo2, rbw_hz=rbw)
                    n_rec_m2 = float(np.sum(p_cw_m2 * k_m2))
                    p_recip_rbw_w[idx] += (n_rec_m2 * rbw) / gt_sig_m2
                    p_recip_rtbw_w[idx] += (n_rec_m2 * rtbw) / gt_sig_m2

            # 3. Direct co-channel & TX noise (Signal band + 1/R_IRM image band)
            if f_cw_arr.size > 0:
                for bw_val, target_coch in ((rbw, p_coch_rbw_w), (rtbw, p_coch_rtbw_w)):
                    in_s = np.abs(f_cw_arr - f_sig) <= 0.5 * bw_val
                    in_i = np.abs(f_cw_arr - f_im) <= 0.5 * bw_val
                    target_coch[idx] += (
                        float(np.sum(p_cw_m1[in_s])) + float(np.sum(p_cw_m1[in_i])) / r_irm1
                    ) / gt_v

            for bw_val, target_coch, target_tx in (
                (rbw, p_coch_rbw_w, p_tx_noise_rbw_w),
                (rtbw, p_coch_rtbw_w, p_tx_noise_rtbw_w),
            ):
                gs = np.linspace(max(1.0, f_sig - 0.5 * bw_val), f_sig + 0.5 * bw_val, 9)
                gts = _plane_gt(rf_stages, gs)
                gi = np.linspace(max(1.0, f_im - 0.5 * bw_val), f_im + 0.5 * bw_val, 9)
                gti = _plane_gt(rf_stages, gi)
                bar_w = (
                    float(np.trapezoid(_ant_barrage_psd_w_hz(profile, gs) * gts, gs))
                    + float(np.trapezoid(_ant_barrage_psd_w_hz(profile, gi) * gti, gi)) / r_irm1
                ) / gt_v
                txn_w = (
                    float(np.trapezoid(_ant_tx_noise_psd_w_hz(profile, gs) * gts, gs))
                    + float(np.trapezoid(_ant_tx_noise_psd_w_hz(profile, gi) * gti, gi)) / r_irm1
                ) / gt_v
                target_coch[idx] += bar_w
                target_tx[idx] += txn_w

            # 4. Post-mixer IF ADC reciprocal mixing (when adc.clock_lo or sigma_t_int > 0)
            if chain.adc is not None and f_cw_arr.size > 0:
                adc = chain.adc
                casc_cw = evaluate_cascade(chain, f_cw_arr, temp_c=temp_c, conservatism=conservatism)
                f_cw_if = casc_cw.freqs_if_hz
                p_cw_adc = p_cw_ant * casc_cw.g_t_tot * _adc_bw_mag_sq(adc, f_cw_if)
                gt_sig_adc = max(float(casc.g_t_tot[idx] * _adc_bw_mag_sq(adc, np.array([casc.freqs_if_hz[idx]]))[0]), 1e-30)
                k_adc_if = kernel_direct_rf_adc(casc.freqs_if_hz[idx], f_cw_if, adc, adc.clock_lo, rbw_hz=rbw)
                k_int_if = ((2.0 * np.pi * f_cw_if * float(adc.sigma_t_int_s)) ** 2) / (0.5 * float(adc.fs_hz))
                n_if_rec = float(np.sum(p_cw_adc * k_adc_if))
                n_if_int = float(np.sum(p_cw_adc * k_int_if))
                p_recip_rbw_w[idx] += (n_if_rec * rbw) / gt_sig_adc
                p_recip_rtbw_w[idx] += (n_if_rec * rtbw) / gt_sig_adc
                adc_int_rbw_w[idx] += (n_if_int * rbw) / gt_sig_adc

    tot_int_rbw_w = p_recip_rbw_w + p_coch_rbw_w + p_tx_noise_rbw_w
    tot_int_rtbw_w = p_recip_rtbw_w + p_coch_rtbw_w + p_tx_noise_rtbw_w
    nf_deg_recip_db = 10.0 * np.log10(1.0 + p_recip_rbw_w / np.maximum(therm_rbw_w, 1e-30))
    total_desense_db = 10.0 * np.log10(1.0 + tot_int_rbw_w / np.maximum(therm_rbw_w, 1e-30))

    warnings: list[AuditWarning] = list(casc.warnings)
    if np.any(nf_deg_recip_db > max_recip_nf_deg_db):
        worst_i = int(np.argmax(nf_deg_recip_db))
        warnings.append(
            AuditWarning(
                code="RECIP_MIX_NF_DEGRADATION",
                severity=WarningSeverity.WARNING,
                freq_hz=float(freqs_rf[worst_i]),
                message=(
                    f"Reciprocal mixing degrades victim-RBW NF by {float(nf_deg_recip_db[worst_i]):.2f} dB "
                    f"(limit {max_recip_nf_deg_db:.2f} dB)."
                ),
                details={"max_nf_deg_recip_db": float(np.max(nf_deg_recip_db))},
            )
        )

    def _safe_w_to_dbm(arr: np.ndarray) -> np.ndarray:
        out = np.full(arr.shape, -np.inf, dtype=float)
        pos = arr > 0.0
        out[pos] = w_to_dbm(arr[pos])
        return out

    return ReciprocalMixingResult(
        freqs_rf_hz=freqs_rf,
        freqs_if_hz=casc.freqs_if_hz,
        thermal_noise_rbw_dbm=w_to_dbm(therm_rbw_w),
        thermal_noise_rtbw_dbm=w_to_dbm(therm_rtbw_w),
        p_recip_rbw_dbm=_safe_w_to_dbm(p_recip_rbw_w),
        p_recip_rtbw_dbm=_safe_w_to_dbm(p_recip_rtbw_w),
        image_recip_rbw_dbm=_safe_w_to_dbm(img_recip_rbw_w),
        adc_intrinsic_jitter_rbw_dbm=_safe_w_to_dbm(adc_int_rbw_w),
        p_coch_rbw_dbm=_safe_w_to_dbm(p_coch_rbw_w),
        p_coch_rtbw_dbm=_safe_w_to_dbm(p_coch_rtbw_w),
        p_tx_noise_rbw_dbm=_safe_w_to_dbm(p_tx_noise_rbw_w),
        p_tx_noise_rtbw_dbm=_safe_w_to_dbm(p_tx_noise_rtbw_w),
        total_interference_rbw_dbm=_safe_w_to_dbm(tot_int_rbw_w),
        total_interference_rtbw_dbm=_safe_w_to_dbm(tot_int_rtbw_w),
        nf_deg_recip_db=nf_deg_recip_db,
        total_desense_db=total_desense_db,
        warnings=warnings,
    )


def _map_single_rf_to_if1(
    freqs_rf: np.ndarray,
    mixer: Mixer,
    *,
    lo_freq_hz: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    f_lo = float(mixer.lo_freq_hz) if lo_freq_hz is None else float(lo_freq_hz)
    if mixer.mixing_mode == "diff":
        f_if = (f_lo - freqs_rf) if mixer.lo_side == "high" else (freqs_rf - f_lo)
    else:
        f_if = freqs_rf + f_lo
    return f_if, np.abs(2.0 * f_lo - freqs_rf)


# ---------------------------------------------------------------------------
# Full Co-Site EW Survivability, Harmonics, IMD, Chirp & POI Audit
# ---------------------------------------------------------------------------
def _stage_delivered_hd(
    stage: RFNode,
    p_del_tone_w: float,
    s11_mag: float,
    order: Literal[2, 3],
) -> tuple[float, float]:
    """Return input-referred harmonic power (W) and stage output gain multiplier is external.

    Uses direct datasheet hd2_dbc_ref/hd3_dbc_ref overrides when provided; otherwise
    falls back to memoryless IIP2/IIP3 (-6.0206 dB for HD2 vs IM2, -9.5424 dB for HD3 vs IM3),
    plus Balun differential imbalance estimated_hd2_dbc() for order=2.
    """
    if stage.bypassed or p_del_tone_w <= 0.0:
        return 0.0, 0.0
    mismatch_50 = max(1.0 - s11_mag**2, 1e-30)
    p_del_dbm = float(w_to_dbm(p_del_tone_w))

    hd_ref = getattr(stage, f"hd{order}_dbc_ref", None)
    pin_ref = getattr(stage, "hd_ref_pin_dbm", None)
    if hd_ref is not None and pin_ref is not None:
        # Extrapolate order-h dBc at (h-1) dB/dB relative to pin_ref
        dbc = abs(float(hd_ref)) - (order - 1) * (p_del_dbm - float(pin_ref))
        p_hd_in_dbm = p_del_dbm - dbc
        return float(dbm_to_w(p_hd_in_dbm)), 0.0

    if order == 2:
        iip2_50 = getattr(stage, "iip2_dbm", None)
        if isinstance(stage, Balun):
            bal_hd2_dbc = stage.estimated_hd2_dbc()
            p_hd2_in_dbm = p_del_dbm - bal_hd2_dbc
            return float(dbm_to_w(p_hd2_in_dbm)), 0.0
        if iip2_50 is None:
            return 0.0, 0.0
        iip2_del_w = float(dbm_to_w(float(iip2_50))) * mismatch_50
        # HD2 is 6.0206 dB below IM2 at equal single-tone power
        p_hd2_in_w = (p_del_tone_w**2) / (4.0 * max(iip2_del_w, 1e-30))
        return p_hd2_in_w, 0.0

    iip3_50 = getattr(stage, "iip3_dbm", None)
    if iip3_50 is None:
        return 0.0, 0.0
    iip3_del_w = float(dbm_to_w(float(iip3_50))) * mismatch_50
    # HD3 is 9.5424 dB (factor 1/9) below IM3 at equal single-tone power
    p_hd3_in_w = (p_del_tone_w**3) / (9.0 * (max(iip3_del_w, 1e-30) ** 2))
    return p_hd3_in_w, 0.0


def _noise_im3_spectral_shape(
    f_v: np.ndarray,
    f_lo: float,
    f_hi: float,
) -> np.ndarray:
    """Normalized 3-fold boxcar self-convolution kernel Lambda_3(f) for bandlimited noise IM3."""
    bw = f_hi - f_lo
    if bw <= 0.0:
        return np.zeros_like(f_v)
    # 3-fold uniform [f_lo, f_hi] convolution of u_1 + u_2 - u_3; centered at [f_lo, f_hi]
    # Exact piecewise quadratic B-spline over [2*f_lo - f_hi, 2*f_hi - f_lo], peak 3/(4*bw) at center.
    fc = 0.5 * (f_lo + f_hi)
    x = np.abs(f_v - fc) / bw
    lam = np.zeros_like(f_v, dtype=float)
    m1 = x < 0.5
    m2 = (x >= 0.5) & (x < 1.5)
    lam[m1] = (0.75 - x[m1] ** 2) / bw
    lam[m2] = (0.5 * ((1.5 - x[m2]) ** 2)) / bw
    return lam


def evaluate_cosite(
    chain: Chain,
    profile: BlockerProfile,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    *,
    temp_c: float | None = None,
    elint_pulse_rate_hz: float = 0.0,
    agc_recovery_time_s: float = 0.0,
    max_recip_nf_deg_db: float = 1.0,
    conservatism: ConservatismConfig | None = None,
) -> CoSiteResult:
    """Run complete Phase 3 co-site EW survivability, harmonic, IMD, POI & reciprocal mixing audit.

    docs/SPEC.md §8.2.
    """
    if conservatism is not None and temp_c is None:
        if conservatism.temp_corner == "min":
            temp_c = conservatism.temp_min_c
        elif conservatism.temp_corner in ("max", "worst"):
            temp_c = conservatism.temp_max_c
        else:
            temp_c = conservatism.temp_nom_c
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    warnings: list[AuditWarning] = []
    segments, mixers, _ = split_domain_segments(chain)
    rf_stages = segments[0].stages
    n_mix = len(mixers)
    rtbw = float(chain.rtbw_hz)
    rbw = float(chain.rbw_hz)

    # 1. Multi-tone port V/I & aggregate CW thermal burnout across RF segment
    tone_freqs_list: list[float] = [float(b.freq_hz) for b in profile.cw_blockers]
    tone_p_ant_list: list[float] = [
        _ant_blocker_cw_power_w(profile, b.freq_hz, b.tx_power_dbm, is_pulsed_or_chirp=b.is_pulsed)
        for b in profile.cw_blockers
    ]
    tone_is_pulsed: list[bool] = [b.is_pulsed for b in profile.cw_blockers]

    if not tone_freqs_list:
        tone_freqs_arr = np.array([float(freqs_rf[0])], dtype=float)
        tone_p_ant_arr = np.array([1e-30], dtype=float)
    else:
        tone_freqs_arr = np.asarray(tone_freqs_list, dtype=float)
        tone_p_ant_arr = np.asarray(tone_p_ant_list, dtype=float)

    seg0_tones = evaluate_linear_segment(
        rf_stages,
        tone_freqs_arr,
        gamma_s=_resolve_ant_gamma(chain, tone_freqs_arr, None),
        p_avail_s_w=tone_p_ant_arr,
        temp_c=temp_c,
        conservatism=conservatism,
    )
    warnings.extend(seg0_tones.warnings)

    if tone_freqs_list:
        mt_stress = aggregate_multitone_port_stress(
            seg0_tones.v_port_stage, seg0_tones.i_port_stage, seg0_tones.p_del_stage, axis=1
        )
    else:
        n_rf_st = len(rf_stages)
        mt_stress = aggregate_multitone_port_stress(
            np.zeros((n_rf_st, 1), dtype=np.complex128),
            np.zeros((n_rf_st, 1), dtype=np.complex128),
            np.zeros((n_rf_st, 1), dtype=float),
            axis=1,
        )

    # Sequential compression & limiter clamping on RF stages under total CW blocker power
    any_in_compression = False
    any_limiter_clamped = False
    survivable = True
    stage_stress: list[StageStressRecord] = []

    p_curr_seq_w = float(np.sum(seg0_tones.p_del_stage[0])) if (tone_freqs_list and len(rf_stages) > 0) else 0.0
    for k, st in enumerate(rf_stages):
        p_cw_k_w = float(mt_stress.p_cw_total_w[k]) if tone_freqs_list else 0.0
        p_cw_k_dbm = float(w_to_dbm(max(p_cw_k_w, 1e-30)))
        v_pk_k = float(mt_stress.v_peak_multi_v[k])
        i_pk_k = float(mt_stress.i_peak_multi_a[k])
        i_rms_k = float(mt_stress.i_rms_multi_a[k])

        p_max_cw = getattr(st, "p_max_cw_dbm", None)
        cw_mgn = (float(p_max_cw) - p_cw_k_dbm) if (p_max_cw is not None and not st.bypassed) else None
        if cw_mgn is not None and cw_mgn < 0.0:
            survivable = False
            warnings.append(
                AuditWarning(
                    code="CW_THERMAL_BURNOUT",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=st.id,
                    message=f"Stage '{st.id}' aggregate CW power {p_cw_k_dbm:+.1f} dBm exceeds P_max,CW={p_max_cw:+.1f} dBm.",
                    details={"p_cw_total_dbm": p_cw_k_dbm, "p_max_cw_dbm": float(p_max_cw)},
                )
            )

        # Peak pulsed power check
        p_peak_max = float(w_to_dbm(max(float(np.max(seg0_tones.p_del_stage[k])), 1e-30))) if tone_freqs_list else -np.inf
        p_max_pk_lim = getattr(st, "p_max_peak_dbm", None)
        pk_mgn = (float(p_max_pk_lim) - p_peak_max) if (p_max_pk_lim is not None and not st.bypassed) else None
        if pk_mgn is not None and pk_mgn < 0.0:
            survivable = False
            warnings.append(
                AuditWarning(
                    code="PEAK_POWER_EXCEEDED",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=st.id,
                    message=f"Stage '{st.id}' peak power {p_peak_max:+.1f} dBm exceeds P_max,peak={p_max_pk_lim:+.1f} dBm.",
                )
            )

        # Coherent multi-tone peak port voltage check
        v_lim = getattr(st, "v_gate_peak_max_v", None) or getattr(st, "v_peak_max_v", None)
        v_mgn = (20.0 * math.log10(float(v_lim) / max(v_pk_k, 1e-18))) if (v_lim is not None and not st.bypassed) else None
        if v_mgn is not None and v_mgn < 0.0:
            survivable = False
            warnings.append(
                AuditWarning(
                    code="PEAK_VOLTAGE_EXCEEDED",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=st.id,
                    message=f"Stage '{st.id}' multi-tone peak voltage {v_pk_k:.2f} Vpk exceeds limit {v_lim:.2f} Vpk.",
                )
            )

        # Multi-tone RMS current check (PIN limiter heating)
        i_rms_lim = getattr(st, "i_rms_max_a", None)
        i_mgn = (20.0 * math.log10(float(i_rms_lim) / max(i_rms_k, 1e-18))) if (i_rms_lim is not None and not st.bypassed) else None
        if i_mgn is not None and i_mgn < 0.0:
            survivable = False
            warnings.append(
                AuditWarning(
                    code="LIMITER_IRMS_EXCEEDED",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=st.id,
                    message=f"Stage '{st.id}' multi-tone I_RMS={i_rms_k:.3f} A exceeds I_RMS,max={i_rms_lim:.3f} A.",
                )
            )

        # Optional inert RF switch hot-switching power limit plugin
        if isinstance(st, Switch) and not st.bypassed and st.p_max_hot_switch_dbm is not None:
            is_switching = profile.blanking_state.enabled or profile.notch_state.enabled
            if is_switching and p_cw_k_dbm > float(st.p_max_hot_switch_dbm):
                survivable = False
                warnings.append(
                    AuditWarning(
                        code="HOT_SWITCH_EXCEEDED",
                        severity=WarningSeverity.CRITICAL,
                        stage_id=st.id,
                        message=(
                            f"Switch '{st.id}' hot-switched power {p_cw_k_dbm:+.1f} dBm exceeds "
                            f"p_max_hot_switch_dbm={st.p_max_hot_switch_dbm:+.1f} dBm."
                        ),
                    )
                )

        # Sequential compression / limiter clamping using mean stage gain across blocker tones
        g_ss_k = (
            float(np.median(seg0_tones.g_t_cum_to_stage[k + 1] / np.maximum(seg0_tones.g_t_cum_to_stage[k], 1e-30)))
            if (k + 1) < len(rf_stages)
            else float(np.median(seg0_tones.g_t_tot / np.maximum(seg0_tones.g_t_cum_to_stage[k], 1e-30)))
        )
        s11_k = float(np.max(np.abs(seg0_tones.s_stages[k, :, 0, 0])))
        if p_curr_seq_w > 0.0:
            p_out_seq_w, comp_k, clamped_k = _stage_large_signal_output(st, p_curr_seq_w, g_ss_k, s11_k)
            p_curr_seq_w = p_out_seq_w
        else:
            comp_k, clamped_k = 0.0, False
        if comp_k > 1.0:
            any_in_compression = True
        if clamped_k:
            any_limiter_clamped = True
            warnings.append(
                AuditWarning(
                    code="LIMITER_CLAMPING_ACTIVE",
                    severity=WarningSeverity.WARNING,
                    stage_id=st.id,
                    message=f"PIN Limiter '{st.id}' is actively clamping co-site blocker drive.",
                )
            )

        stage_stress.append(
            StageStressRecord(
                stage_id=st.id,
                stage_kind=st.kind,
                p_cw_total_dbm=p_cw_k_dbm,
                p_max_cw_dbm=p_max_cw,
                cw_margin_db=cw_mgn,
                p_peak_max_dbm=p_peak_max,
                p_max_peak_dbm=p_max_pk_lim,
                peak_power_margin_db=pk_mgn,
                v_peak_multi_v=v_pk_k,
                v_peak_limit_v=v_lim,
                v_peak_margin_db=v_mgn,
                i_peak_multi_a=i_pk_k,
                i_rms_multi_a=i_rms_k,
                i_rms_limit_a=i_rms_lim,
                i_rms_margin_db=i_mgn,
                compression_db=comp_k,
                limiter_clamped=clamped_k,
            )
        )

    # Also inspect Mixer 1 if present
    if n_mix >= 1 and tone_freqs_list:
        m1 = mixers[0]
        p_m1_w = float(np.sum(seg0_tones.p_del_load))
        p_m1_dbm = float(w_to_dbm(max(p_m1_w, 1e-30)))
        cw_mgn_m1 = (float(m1.p_max_cw_dbm) - p_m1_dbm) if m1.p_max_cw_dbm is not None else None
        if cw_mgn_m1 is not None and cw_mgn_m1 < 0.0:
            survivable = False
            warnings.append(
                AuditWarning(
                    code="CW_THERMAL_BURNOUT",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=m1.id,
                    message=f"Mixer '{m1.id}' incident CW power {p_m1_dbm:+.1f} dBm exceeds P_max,CW={m1.p_max_cw_dbm:+.1f} dBm.",
                )
            )
        _, comp_m1, _ = _stage_large_signal_output(
            m1, p_m1_w, 10.0 ** (m1.conversion_gain_db / 10.0), float(abs(m1.s11_rf_complex or 0.0))
        )
        if comp_m1 > 1.0:
            any_in_compression = True
        stage_stress.append(
            StageStressRecord(
                stage_id=m1.id,
                stage_kind=m1.kind,
                p_cw_total_dbm=p_m1_dbm,
                p_max_cw_dbm=m1.p_max_cw_dbm,
                cw_margin_db=cw_mgn_m1,
                v_peak_multi_v=float(np.sum(np.abs(seg0_tones.v_port_load))),
                i_peak_multi_a=float(np.sum(np.abs(seg0_tones.i_port_load))),
                i_rms_multi_a=float(np.sqrt(0.5 * np.sum(np.abs(seg0_tones.i_port_load) ** 2))),
                compression_db=comp_m1,
            )
        )

    if any_in_compression or any_limiter_clamped:
        warnings.append(
            AuditWarning(
                code="IN_COMPRESSION_LINEARITY_INVALID",
                severity=WarningSeverity.WARNING,
                message="Front-end experiences >1 dB compression or limiter clamping under co-site drive; small-signal IIP3/IMD/HD predictions are invalid.",
            )
        )

    # Helper to test if a given RF frequency lands in tuned RTBW (including Direct-RF Nyquist folding)
    f_rf_min, f_rf_max = float(np.min(freqs_rf)), float(np.max(freqs_rf))
    fs_adc = float(chain.adc.fs_hz) if chain.adc is not None else None

    def _is_in_rtbw(f_cand: float) -> tuple[bool, float]:
        if n_mix == 0 and fs_adc is not None:
            f_fold = float(_fold_to_nyquist1(f_cand, fs_adc))
            fv_folds = _fold_to_nyquist1(freqs_rf, fs_adc)
            hit = bool(np.any(np.abs(fv_folds - f_fold) <= 0.5 * rtbw)) and (
                f_cand <= 2.0 * float(chain.adc.f_adc_bw_hz)  # type: ignore[union-attr]
            )
            return hit, f_fold
        hit = (f_rf_min - 0.5 * rtbw) <= f_cand <= (f_rf_max + 0.5 * rtbw)
        return hit, f_cand

    # 2. TX-Emitted PA Harmonics (tx_hd2_dbc, tx_hd3_dbc) vs RX-Generated Single-Tone HD2/HD3
    tx_harmonics: list[HarmonicSpurRecord] = []
    rx_harmonics: list[HarmonicSpurRecord] = []

    harm_sources: list[tuple[str, float, float, float | None, float | None, bool]] = [
        (b.id, b.freq_hz, b.tx_power_dbm, b.tx_hd2_dbc, b.tx_hd3_dbc, b.is_pulsed)
        for b in profile.cw_blockers
    ] + [
        (c.id, 0.5 * (c.f1_hz if hasattr(c, "f1_hz") else c.f_start_hz + c.f_stop_hz), c.tx_power_dbm, c.tx_hd2_dbc, c.tx_hd3_dbc, True)
        for c in profile.swept_chirps
    ]

    for bid, fj, p_tx_j, tx_hd2, tx_hd3, is_p in harm_sources:
        for order, tx_dbc in ((2, tx_hd2), (3, tx_hd3)):
            f_h = order * fj
            in_band, f_fold = _is_in_rtbw(f_h)
            if tx_dbc is not None:
                p_tx_h_dbm = p_tx_j + float(tx_dbc)
                p_ant_h_w = _ant_blocker_cw_power_w(profile, f_h, p_tx_h_dbm, is_pulsed_or_chirp=is_p)
                p_ant_h_dbm = float(w_to_dbm(max(p_ant_h_w, 1e-30)))
                tx_harmonics.append(
                    HarmonicSpurRecord(
                        blocker_id=bid,
                        source_origin="tx_emitted",
                        harmonic_order=order,  # type: ignore[arg-type]
                        f_blocker_hz=fj,
                        f_harmonic_hz=f_h,
                        f_folded_hz=f_fold,
                        level_at_ant_dbm=p_ant_h_dbm,
                        in_rtbw=in_band,
                    )
                )
                if in_band:
                    warnings.append(
                        AuditWarning(
                            code="TX_EMITTED_HARMONIC_INBAND",
                            severity=WarningSeverity.WARNING,
                            freq_hz=f_h,
                            message=(
                                f"TX-emitted HD{order} from '{bid}' ({f_h/1e6:.2f} MHz, {p_ant_h_dbm:+.1f} dBm at antenna) "
                                "lands in tuned RTBW (cannot be fixed by RX IIP2/IIP3)."
                            ),
                        )
                    )

        # Receiver-generated single-tone HD2 / HD3 across RF front-end stages at [f_J, 2*f_J, 3*f_J]
        if is_p and profile.blanking_state.enabled:
            continue
        p_ant_j_w = _ant_blocker_cw_power_w(profile, fj, p_tx_j, is_pulsed_or_chirp=is_p)
        f_eval = np.array([fj, 2.0 * fj, 3.0 * fj], dtype=float)
        seg_h = evaluate_linear_segment(
            rf_stages,
            f_eval,
            gamma_s=_resolve_ant_gamma(chain, f_eval, None),
            p_avail_s_w=p_ant_j_w,
            temp_c=temp_c,
        )
        for order, f_h_idx in ((2, 1), (3, 2)):
            f_h = float(f_eval[f_h_idx])
            in_band, f_fold = _is_in_rtbw(f_h)
            gt_ant_to_end_at_h = max(float(seg_h.g_t_tot[f_h_idx]), 1e-30)
            for k, st in enumerate(rf_stages):
                if st.bypassed:
                    continue
                p_del_k_j = float(seg_h.p_del_stage[k, 0])
                s11_k_j = float(abs(seg_h.s_stages[k, 0, 0, 0]))
                p_hd_in_k_w, _ = _stage_delivered_hd(st, p_del_k_j, s11_k_j, order)  # type: ignore[arg-type]
                if p_hd_in_k_w <= 0.0:
                    continue
                # Post-stage gain at f_h = G_T,tot(f_h) / G_T^(0..k-1)(f_h)
                g_post_h = gt_ant_to_end_at_h / max(float(seg_h.g_t_cum_to_stage[k, f_h_idx]), 1e-30)
                p_hd_ant_eq_w = (p_hd_in_k_w * g_post_h) / gt_ant_to_end_at_h
                rx_harmonics.append(
                    HarmonicSpurRecord(
                        blocker_id=bid,
                        source_origin="rx_generated",
                        stage_id=st.id,
                        harmonic_order=order,  # type: ignore[arg-type]
                        f_blocker_hz=fj,
                        f_harmonic_hz=f_h,
                        f_folded_hz=f_fold,
                        level_at_ant_dbm=float(w_to_dbm(max(p_hd_ant_eq_w, 1e-30))),
                        in_rtbw=in_band,
                    )
                )

    # 3. Stage-by-Stage Output-Referred OOB Two-Tone IMD
    oob_imd: list[OOBIMDRecord] = []
    for pair in profile.two_tone_pairs:
        p1_ant_w = _ant_blocker_cw_power_w(profile, pair.f1_hz, pair.p1_tx_dbm)
        p2_ant_w = _ant_blocker_cw_power_w(profile, pair.f2_hz, pair.p2_tx_dbm)

        prods: list[tuple[Literal[2, 3], float, str]] = [
            (3, abs(2.0 * pair.f1_hz - pair.f2_hz), "im3_lo"),
            (3, abs(2.0 * pair.f2_hz - pair.f1_hz), "im3_hi"),
            (2, abs(pair.f1_hz - pair.f2_hz), "im2_diff"),
            (2, pair.f1_hz + pair.f2_hz, "im2_sum"),
        ]
        for ord_val, f_prod, _ in prods:
            if f_prod <= 0.0:
                continue
            f_eval = np.array([pair.f1_hz, pair.f2_hz, f_prod], dtype=float)
            seg_p = evaluate_linear_segment(
                rf_stages,
                f_eval,
                gamma_s=_resolve_ant_gamma(chain, f_eval, None),
                p_avail_s_w=np.array([p1_ant_w, p2_ant_w, 1e-3], dtype=float),
                temp_c=temp_c,
            )
            gt_end_p = max(float(seg_p.g_t_tot[2]), 1e-30)
            v_sum_out = 0.0
            p_sum_out = 0.0
            st_contribs: dict[str, float] = {}

            for k, st in enumerate(rf_stages):
                if st.bypassed:
                    continue
                p1_k = float(seg_p.p_del_stage[k, 0])
                p2_k = float(seg_p.p_del_stage[k, 1])
                s11_k = float(abs(seg_p.s_stages[k, 2, 0, 0]))
                mismatch_50 = max(1.0 - s11_k**2, 1e-30)
                g_post = gt_end_p / max(float(seg_p.g_t_cum_to_stage[k, 2]), 1e-30)

                if ord_val == 3:
                    iip3_50 = getattr(st, "iip3_dbm", None)
                    if iip3_50 is None:
                        continue
                    iip3_del = float(dbm_to_w(float(iip3_50))) * mismatch_50
                    # For 2*f1 - f2, p_im3 = p1^2 * p2 / IIP3^2 (f1/f2 symmetric ordering)
                    if abs(f_prod - abs(2.0 * pair.f1_hz - pair.f2_hz)) <= 1.0:
                        p_im_in = (p1_k**2 * p2_k) / (iip3_del**2)
                    else:
                        p_im_in = (p2_k**2 * p1_k) / (iip3_del**2)
                else:
                    iip2_50 = getattr(st, "iip2_dbm", None)
                    if iip2_50 is None:
                        continue
                    iip2_del = float(dbm_to_w(float(iip2_50))) * mismatch_50
                    p_im_in = (p1_k * p2_k) / iip2_del

                p_im_out = p_im_in * g_post
                st_contribs[st.id] = float(w_to_dbm(max(p_im_out, 1e-30)))
                v_sum_out += math.sqrt(max(p_im_out, 0.0))
                p_sum_out += p_im_out

            p_out_coh_w = v_sum_out**2
            p_out_incoh_w = p_sum_out
            in_band, f_fold = _is_in_rtbw(f_prod)
            oob_imd.append(
                OOBIMDRecord(
                    pair_id=pair.id,
                    order=ord_val,
                    f1_hz=pair.f1_hz,
                    f2_hz=pair.f2_hz,
                    f_product_hz=f_prod,
                    f_folded_hz=f_fold,
                    p_out_coh_dbm=float(w_to_dbm(max(p_out_coh_w, 1e-30))),
                    p_out_incoh_dbm=float(w_to_dbm(max(p_out_incoh_w, 1e-30))),
                    p_ant_equiv_coh_dbm=float(w_to_dbm(max(p_out_coh_w / gt_end_p, 1e-30))),
                    p_ant_equiv_incoh_dbm=float(w_to_dbm(max(p_out_incoh_w / gt_end_p, 1e-30))),
                    in_rtbw=in_band,
                    stage_contributions_dbm=st_contribs,
                )
            )

    # Optional inert noise-jammer IM3 spectral regrowth plugin
    noise_im3_rbw_dbm: np.ndarray | None = None
    if profile.enable_noise_im3_regrowth and profile.barrage_blockers:
        n_regrowth_w = np.zeros(freqs_rf.size, dtype=float)
        for bar in profile.barrage_blockers:
            f_grid_bar = np.linspace(bar.f_low_hz, bar.f_high_hz, 21)
            psd_bar = _ant_barrage_psd_w_hz(profile, f_grid_bar)
            seg_bar = evaluate_linear_segment(
                rf_stages, f_grid_bar, gamma_s=_resolve_ant_gamma(chain, f_grid_bar, None), temp_c=temp_c
            )
            seg_vic = evaluate_linear_segment(
                rf_stages, freqs_rf, gamma_s=_resolve_ant_gamma(chain, freqs_rf, None), temp_c=temp_c
            )
            lam3 = _noise_im3_spectral_shape(freqs_rf, bar.f_low_hz, bar.f_high_hz)
            for k, st in enumerate(rf_stages):
                if st.bypassed:
                    continue
                iip3_50 = getattr(st, "iip3_dbm", None)
                if iip3_50 is None:
                    continue
                p_b_k = float(np.trapezoid(psd_bar * seg_bar.g_t_cum_to_stage[k], f_grid_bar))
                s11_k = float(np.mean(np.abs(seg_bar.s_stages[k, :, 0, 0])))
                iip3_del = float(dbm_to_w(float(iip3_50))) * max(1.0 - s11_k**2, 1e-30)
                n_im3_in = 0.5 * (p_b_k**3) / (iip3_del**2) * lam3
                # Refer back to antenna via G_T,tot / G_T^(0..k-1) ratio = 1 / G_T^(0..k-1)
                n_regrowth_w += (n_im3_in * rbw) / np.maximum(seg_vic.g_t_cum_to_stage[k], 1e-30)
        noise_im3_rbw_dbm = np.where(n_regrowth_w > 0.0, w_to_dbm(np.maximum(n_regrowth_w, 1e-30)), -np.inf)

    # 4. Swept-Chirp Transient Crossings & Pulsed-ELINT Blind-Time / POI Loss
    t_rec_lim = max((s.recovery_time_s for s in rf_stages if isinstance(s, Limiter) and not s.bypassed), default=0.0)
    t_rec_lna = max((s.bias_recovery_time_s for s in rf_stages if isinstance(s, LNA) and not s.bypassed), default=0.0)
    t_rec_vid = float(profile.blanking_state.switch_video_settling_s or 0.0)
    t_rec_tot = t_rec_lim + t_rec_lna + float(agc_recovery_time_s) + t_rec_vid

    unblind_prob = 1.0 - (float(profile.blanking_state.blanking_duty_cycle) if profile.blanking_state.enabled else 0.0)
    chirp_crossings: list[ChirpCrossingRecord] = []

    for ch in profile.swept_chirps:
        span = ch.effective_span_hz
        tau_cross = rtbw / float(ch.sweep_rate_hz_s)
        t_period = (span / float(ch.sweep_rate_hz_s)) + float(ch.retrace_time_s)
        c_rate = 1.0 / max(t_period, 1e-18)
        f_mid = 0.5 * (ch.f_start_hz + ch.f_stop_hz)
        p_ant_c = float(w_to_dbm(max(_ant_blocker_cw_power_w(profile, f_mid, ch.tx_power_dbm, is_pulsed_or_chirp=True), 1e-30)))
        dc = min(1.0, (tau_cross + t_rec_tot) / max(t_period, 1e-18))
        if not profile.blanking_state.enabled:
            unblind_prob *= max(0.0, 1.0 - dc)
        chirp_crossings.append(
            ChirpCrossingRecord(
                chirp_id=ch.id,
                sweep_rate_hz_s=float(ch.sweep_rate_hz_s),
                sweep_span_hz=span,
                tau_cross_s=tau_cross,
                sweep_period_s=t_period,
                crossing_rate_hz=c_rate,
                p_ant_dbm=p_ant_c,
                duty_cycle=dc,
            )
        )

    for b in profile.cw_blockers:
        if b.is_pulsed and b.pulse_width_s is not None and b.prf_hz is not None and not profile.blanking_state.enabled:
            dc_p = min(1.0, (b.pulse_width_s + t_rec_tot) * b.prf_hz)
            unblind_prob *= max(0.0, 1.0 - dc_p)

    if elint_pulse_rate_hz > 0.0 and any_limiter_clamped:
        dc_elint = min(1.0, float(elint_pulse_rate_hz) * t_rec_tot)
        unblind_prob *= max(0.0, 1.0 - dc_elint)

    blind_duty_cycle = float(np.clip(1.0 - unblind_prob, 0.0, 1.0))
    poi_loss_frac = blind_duty_cycle

    # 5. Reciprocal Mixing & Nyquist-Aliased Co-Channel Separation
    recip_res = evaluate_reciprocal_mixing(
        chain,
        profile,
        freqs_rf,
        temp_c=temp_c,
        max_recip_nf_deg_db=max_recip_nf_deg_db,
        conservatism=conservatism,
    )
    warnings.extend(recip_res.warnings)

    cosite_id = build_evaluation_identity(
        kind="cosite",
        chain=chain,
        freqs_hz=freqs_rf,
        temp_c=temp_c,
        conservatism=conservatism,
        scenario_label=f"CoSite:{profile.name}",
        scenario_payload=build_cosite_scenario_payload(profile),
    )

    return CoSiteResult(
        profile_name=profile.name,
        freqs_rf_hz=freqs_rf,
        stage_stress=stage_stress,
        survivable=survivable,
        any_in_compression=any_in_compression,
        any_limiter_clamped=any_limiter_clamped,
        tx_harmonic_spurs=tx_harmonics,
        rx_harmonic_spurs=rx_harmonics,
        oob_imd_products=oob_imd,
        noise_im3_regrowth_rbw_dbm=noise_im3_rbw_dbm,
        chirp_crossings=chirp_crossings,
        recovery_time_total_s=t_rec_tot,
        blind_duty_cycle=blind_duty_cycle,
        poi_loss_frac=poi_loss_frac,
        reciprocal_mixing=recip_res,
        warnings=warnings,
        eval_identity=cosite_id,
    )
