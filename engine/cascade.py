"""Multi-domain Direct-RF & Single-Superheterodyne RF cascade engine.

Orchestrates DomainSegments across mixer boundaries with:
- Exact inter-segment mixer RF->IF available-power wave handoff (Eq #2).
- Dual-pass noise evaluation: IEEE F_rx at 290 K vs operating T_sys under T_ant(f) (Eq #3).
- Dual-sideband mixer noise folding with SSB/DSB separation, T_phys/T0 scaling,
  and physical-realizability / reactive-image guards (Eq #4).
- 50-Ohm-exact delivered-power IIP3/IIP2 referral with coherent-default vs
  incoherent exponents (Eq #6).
- Closed-sum 100% bottleneck attribution: NF Contrib %, T_sys Contrib %, IIP3 Contrib %.

Reference: docs/SPEC_v10.md Section 3.3.1 Equations #1-#4, #6 & Section 3.3.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from engine.models import (
    K_BOLTZMANN,
    T0_K,
    T_REF_C,
    AuditWarning,
    Chain,
    DomainSegment,
    Filter,
    LNA,
    Mixer,
    RFNode,
    WarningSeverity,
)
from engine.sparam import SegmentEvalResult, _interp_complex_sparams, evaluate_linear_segment


def dbm_to_w(dbm: float | np.ndarray) -> np.ndarray:
    """Convert power in dBm to Watts."""
    return 1e-3 * (10.0 ** (np.asarray(dbm, dtype=float) / 10.0))


def w_to_dbm(w: float | np.ndarray) -> np.ndarray:
    """Convert power in Watts to dBm (+inf preserved; NaN for non-positive/NaN)."""
    arr = np.asarray(w, dtype=float)
    valid = np.isfinite(arr) & (arr > 0.0)
    out = np.full(arr.shape, np.nan, dtype=float)
    out[valid] = 10.0 * np.log10(arr[valid] / 1e-3)
    out[np.isposinf(arr)] = np.inf
    return out


def lin_to_db(val: float | np.ndarray) -> np.ndarray:
    """Convert linear power ratio to dB (NaN for non-positive or NaN inputs)."""
    arr = np.asarray(val, dtype=float)
    valid = np.isfinite(arr) & (arr > 0.0)
    out = np.full(arr.shape, np.nan, dtype=float)
    out[valid] = 10.0 * np.log10(arr[valid])
    return out


@dataclass
class CascadeResult:
    """Complete multi-domain Direct-RF or Single-Superhet cascade result."""

    freqs_rf_hz: np.ndarray
    freqs_if_hz: np.ndarray
    freqs_im_hz: np.ndarray | None
    stage_ids: list[str]
    segments: list[DomainSegment]
    rf_segment_result: SegmentEvalResult
    rf_image_segment_result: SegmentEvalResult | None
    if_segment_result: SegmentEvalResult | None
    # Per-stage arrays: shape (M_stages, ..., n_freq)
    g_a_stage: np.ndarray
    g_t_cum_to_stage: np.ndarray
    p_del_stage_w: np.ndarray
    p_del_stage_dbm: np.ndarray
    v_port_stage: np.ndarray
    i_port_stage: np.ndarray
    s11_stage: np.ndarray
    gamma_in_stage: np.ndarray
    t_e_stage_k: np.ndarray
    # Cumulative per-stage metrics: shape (M_stages, ..., n_freq)
    cum_gt_db: np.ndarray
    cum_ga_db: np.ndarray
    cum_nf_db: np.ndarray
    cum_iip3_dbm: np.ndarray
    cum_iip2_dbm: np.ndarray
    # Total chain metrics: shape (..., n_freq)
    g_a_tot: np.ndarray
    g_a_tot_db: np.ndarray
    g_t_tot: np.ndarray
    g_t_tot_db: np.ndarray
    p_del_load_w: np.ndarray
    p_del_load_dbm: np.ndarray
    t_rx_ieee_k: np.ndarray
    f_rx_ieee: np.ndarray
    nf_ieee_db: np.ndarray
    t_sys_k: np.ndarray
    t_ant_sig_k: np.ndarray
    iip3_coh_dbm: np.ndarray
    iip3_incoh_dbm: np.ndarray
    iip2_coh_dbm: np.ndarray
    iip2_incoh_dbm: np.ndarray
    iip3_dbm: np.ndarray
    iip2_dbm: np.ndarray
    linearity_mode: Literal["coherent", "incoherent"]
    # Dual closed-sum 100% bottleneck attribution
    nf_contrib_pct: np.ndarray
    image_nf_contrib_pct: np.ndarray
    t_sys_contrib_pct: np.ndarray
    image_t_sys_contrib_pct: np.ndarray
    antenna_t_sys_contrib_pct: np.ndarray
    iip3_contrib_pct: np.ndarray
    # COMINT sensitivity & thermal SFDR
    noise_floor_rbw_dbm: np.ndarray
    noise_floor_rtbw_dbm: np.ndarray
    mds_rbw_dbm: np.ndarray
    sfdr3_thermal_db: np.ndarray
    sfdr2_thermal_db: np.ndarray
    # Stability & warnings
    oscillation_hazard_mask: np.ndarray
    warnings: list[AuditWarning] = field(default_factory=list)


def split_domain_segments(
    chain: Chain,
) -> tuple[list[DomainSegment], Mixer | None, int | None]:
    """Split a Chain at non-bypassed Mixer boundaries into DomainSegments.

    Supports M=0 (Direct-RF) and M=1 (Single-Superhet) in Phase 1.
    M>=2 raises NotImplementedError (Dual-Superhet recursion is Phase 2).
    """
    mixer_indices = [
        i for i, st in enumerate(chain.stages) if isinstance(st, Mixer) and not st.bypassed
    ]
    if len(mixer_indices) > 1:
        raise NotImplementedError(
            "Dual-Superhet (M >= 2 mixers) 4-leaf recursion is scheduled for Phase 2."
        )
    if len(mixer_indices) == 0:
        return [DomainSegment(name="RF", stages=list(chain.stages))], None, None

    m_idx = mixer_indices[0]
    mixer = chain.stages[m_idx]
    assert isinstance(mixer, Mixer)
    rf_seg = DomainSegment(name="RF", stages=list(chain.stages[:m_idx]))
    if_seg = DomainSegment(
        name="IF1",
        stages=list(chain.stages[m_idx + 1 :]),
        upstream_mixer_id=mixer.id,
    )
    return [rf_seg, if_seg], mixer, m_idx


def map_single_mixer_freqs(
    freqs_rf_hz: np.ndarray,
    mixer: Mixer,
) -> tuple[np.ndarray, np.ndarray]:
    """Map RF signal frequencies to IF and Image frequencies across a single Mixer.

    SPEC_v10 Section 3.3.1:
    - diff + low-side LO:  f_IF = f_RF - f_LO, f_im = |2*f_LO - f_RF|
    - diff + high-side LO: f_IF = f_LO - f_RF, f_im = 2*f_LO - f_RF
    - sum up-converter:    f_IF = f_RF + f_LO, f_im = f_RF + 2*f_LO
    """
    f_lo = mixer.lo_freq_hz
    if mixer.mixing_mode == "diff":
        if mixer.lo_side == "low":
            f_if = freqs_rf_hz - f_lo
            f_im = np.abs(2.0 * f_lo - freqs_rf_hz)
        else:
            f_if = f_lo - freqs_rf_hz
            f_im = 2.0 * f_lo - freqs_rf_hz
    else:
        f_if = freqs_rf_hz + f_lo
        f_im = freqs_rf_hz + 2.0 * f_lo

    if np.any(f_if <= 0.0):
        raise ValueError(
            f"Mixer '{mixer.id}' (lo_freq_hz={f_lo:.3e}, lo_side={mixer.lo_side}, "
            f"mode={mixer.mixing_mode}) produced non-positive IF frequency."
        )
    if np.any(f_im <= 0.0):
        raise ValueError(
            f"Mixer '{mixer.id}' produced non-positive image frequency (f_RF == 2*f_LO?)."
        )
    return f_if, f_im


def _resolve_t_phys(stage: RFNode, temp_c: float | None) -> float:
    """Resolve physical temperature (K) for passive or mixer thermal noise."""
    if stage.t_phys_k is not None:
        return float(stage.t_phys_k)
    if temp_c is not None:
        return float(temp_c) + 273.15
    return T0_K


def _stage_noise_temp(
    stage: RFNode,
    freqs_hz: np.ndarray,
    g_a_k: np.ndarray,
    gamma_s_k: np.ndarray,
    z0_k: float,
    temp_c: float | None,
) -> tuple[np.ndarray, list[AuditWarning]]:
    """Compute single-stage input-referred excess noise temperature T_e,k (Kelvin).

    SPEC_v10 Section 3.3.1 Eq #3 & Pozar Eq. 12.23:
    - Passive (or bypassed active): F = 1 + (1/G_A - 1) * (T_phys / T0),
      i.e. T_e = T_phys * (1/G_A - 1).
    - Active with full noise parameters (F_min, Gamma_opt, R_n in SI Ohms):
      F = F_min + 4*(R_n/Z0)*|Gamma_S - Gamma_opt|^2 / ((1 - |Gamma_S|^2)*|1 + Gamma_opt|^2).
    - Active with scalar 50-Ohm NF: emits ACTIVE_MISMATCH_NF_UNCERTAINTY when |Gamma_S| > 0.05.
    """
    warnings: list[AuditWarning] = []

    if stage.is_passive or stage.bypassed:
        t_phys = _resolve_t_phys(stage, temp_c)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_e = np.where(
                np.isnan(g_a_k),
                np.nan,
                np.where(
                    g_a_k == 1.0,
                    0.0,
                    np.where(g_a_k > 0.0, t_phys * (1.0 / g_a_k - 1.0), np.inf),
                ),
            )
        return t_e, warnings

    assert isinstance(stage, LNA)
    delta_nf_db = 0.0 if temp_c is None else stage.nf_tempco_db_per_c * (temp_c - T_REF_C)

    # Check inline Touchstone noise parameters first, then scalar LNA noise fields
    if (
        stage.s_params is not None
        and stage.s_params.f_min_db is not None
        and stage.s_params.gamma_opt is not None
        and stage.s_params.rn_ohm is not None
    ):
        raw_f = stage.s_params.freqs_hz
        fmin_db = np.interp(freqs_hz, raw_f, stage.s_params.f_min_db) + delta_nf_db
        rn_ohm = np.interp(freqs_hz, raw_f, stage.s_params.rn_ohm)
        gopt_re = np.interp(freqs_hz, raw_f, np.real(stage.s_params.gamma_opt))
        gopt_im = np.interp(freqs_hz, raw_f, np.imag(stage.s_params.gamma_opt))
        gamma_opt = gopt_re + 1j * gopt_im
        f_min = 10.0 ** (fmin_db / 10.0)
        denom = (1.0 - np.abs(gamma_s_k) ** 2) * (np.abs(1.0 + gamma_opt) ** 2)
        f_lin = f_min + (4.0 * (rn_ohm / z0_k) * (np.abs(gamma_s_k - gamma_opt) ** 2)) / np.maximum(
            denom, 1e-30
        )
        t_e = np.where(np.isnan(g_a_k), np.nan, T0_K * (f_lin - 1.0))
        return t_e, warnings

    if stage.f_min_db is not None and stage.gamma_opt is not None and stage.rn_ohm is not None:
        f_min = 10.0 ** ((stage.f_min_db + delta_nf_db) / 10.0)
        denom = (1.0 - np.abs(gamma_s_k) ** 2) * (np.abs(1.0 + stage.gamma_opt) ** 2)
        f_lin = f_min + (
            4.0 * (stage.rn_ohm / z0_k) * (np.abs(gamma_s_k - stage.gamma_opt) ** 2)
        ) / np.maximum(denom, 1e-30)
        t_e = np.where(np.isnan(g_a_k), np.nan, T0_K * (f_lin - 1.0))
        return t_e, warnings

    # Scalar 50-Ohm NF fallback
    if np.any(np.abs(gamma_s_k) > 0.05):
        worst_idx = int(np.argmax(np.abs(gamma_s_k))) % freqs_hz.size
        warnings.append(
            AuditWarning(
                code="ACTIVE_MISMATCH_NF_UNCERTAINTY",
                severity=WarningSeverity.WARNING,
                stage_id=stage.id,
                freq_hz=float(freqs_hz[worst_idx]),
                message=(
                    f"Active stage '{stage.id}' uses scalar 50-Ohm NF under mismatched "
                    f"source |Gamma_S|={float(np.max(np.abs(gamma_s_k))):.3f} > 0.05."
                ),
                details={"max_abs_gamma_s": float(np.max(np.abs(gamma_s_k)))},
            )
        )

    nf_eff_db = max(0.0, stage.nf_db + delta_nf_db)
    f_lin = 10.0 ** (nf_eff_db / 10.0)
    t_e = np.where(np.isnan(g_a_k), np.nan, np.full_like(g_a_k, T0_K * (f_lin - 1.0)))
    return t_e, warnings


def _mixer_ports_and_gain(
    mixer: Mixer,
    temp_c: float | None,
) -> tuple[complex, complex, float]:
    """Return mixer RF reflection S11, IF reflection S22, and 50-Ohm |S21|^2."""
    s11_m = (
        mixer.s11_rf_complex
        if mixer.s11_rf_complex is not None
        else 1j * ((mixer.vswr_rf - 1.0) / (mixer.vswr_rf + 1.0))
    )
    s22_m = (
        mixer.s22_if_complex
        if mixer.s22_if_complex is not None
        else 1j * ((mixer.vswr_if - 1.0) / (mixer.vswr_if + 1.0))
    )
    delta_g = 0.0 if (mixer.is_passive or temp_c is None) else mixer.gain_tempco_db_per_c * (temp_c - T_REF_C)
    s21_sq = 10.0 ** ((mixer.conversion_gain_db + delta_g) / 10.0)
    return s11_m, s22_m, s21_sq


def _mixer_equiv_noise_temp(
    mixer: Mixer,
    temp_c: float | None,
) -> tuple[float, list[AuditWarning]]:
    """Compute intrinsic signal-referred excess noise temperature T_mix,equiv (Eq #4).

    SPEC_v10 Section 3.3.1 Eq #4:
        SSB: T_mix,equiv = alpha_temp * T0 * (F_mix,SSB - 1 - 1/R_IRM)
        DSB: T_mix,equiv = alpha_temp * T0 * (1 + 1/R_IRM) * (F_mix,DSB - 1)
    Emits CRITICAL MIXER_NF_SPEC_INCONSISTENT and returns NaN if T_mix,equiv < 0.
    """
    warnings: list[AuditWarning] = []
    r_irm = 10.0 ** (mixer.r_irm_db / 10.0)
    t_phys_m = _resolve_t_phys(mixer, temp_c)
    alpha_temp = (t_phys_m / T0_K) if mixer.is_passive else 1.0

    delta_nf = 0.0 if (mixer.is_passive or temp_c is None) else mixer.nf_tempco_db_per_c * (temp_c - T_REF_C)
    f_mix = 10.0 ** ((mixer.nf_db + delta_nf) / 10.0)

    if mixer.nf_spec_type == "ssb":
        t_mix_raw = alpha_temp * T0_K * (f_mix - 1.0 - 1.0 / r_irm)
    else:
        t_mix_raw = alpha_temp * T0_K * (1.0 + 1.0 / r_irm) * (f_mix - 1.0)

    if t_mix_raw < -1e-9:
        warnings.append(
            AuditWarning(
                code="MIXER_NF_SPEC_INCONSISTENT",
                severity=WarningSeverity.CRITICAL,
                stage_id=mixer.id,
                message=(
                    f"Mixer '{mixer.id}' ({mixer.nf_spec_type.upper()} NF={mixer.nf_db:.2f} dB, "
                    f"R_IRM={mixer.r_irm_db:.2f} dB) implies non-physical negative intrinsic noise "
                    f"T_mix,equiv={t_mix_raw:.2f} K < 0."
                ),
                details={"t_mix_equiv_k": float(t_mix_raw)},
            )
        )
        return float("nan"), warnings

    return max(0.0, float(t_mix_raw)), warnings


def _propagate_segment_noise(
    t_in_k: np.ndarray,
    g_a_stage: np.ndarray,
    t_e_stage: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate input noise temperature forward through a segment's stages.

    Returns (t_out_k, g_a_pre_stage) where g_a_pre_stage[k] = prod_{j<k} G_A,j.
    """
    m = g_a_stage.shape[0]
    batch_shape = t_in_k.shape
    g_a_pre = np.empty((m, *batch_shape), dtype=float)
    t_curr = t_in_k.copy()
    g_pre_curr = np.ones(batch_shape, dtype=float)
    for k in range(m):
        g_a_pre[k] = g_pre_curr
        t_curr = (t_curr + t_e_stage[k]) * g_a_stage[k]
        g_pre_curr = g_pre_curr * g_a_stage[k]
    return t_curr, g_a_pre


def _compute_linearity_cascade(
    stages: list[RFNode],
    s11_stage: np.ndarray,
    gamma_in_stage: np.ndarray,
    g_t_cum_to_stage: np.ndarray,
    freqs_hz: np.ndarray,
    linearity_mode: Literal["coherent", "incoherent"],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[AuditWarning],
]:
    """Compute 50-Ohm-consistent IIP3/IIP2 cascade and mode-consistent IIP3 Contrib %.

    SPEC_v10 Section 3.3.1 Equation #6:
        IIP3_del,k = IIP3_50,k * (1 - |S11,k|^2)
        IIP2_del,k = IIP2_50,k * (1 - |S11,k|^2)
        r3,k = G_T^(0..k-1) / IIP3_del,k,   r2,k = G_T^(0..k-1) / IIP2_del,k
        1/IIP3_coh   = sum(r3,k),            1/IIP3_incoh = sqrt(sum(r3,k^2))
        1/sqrt(IIP2_coh) = sum(sqrt(r2,k)),  1/IIP2_incoh = sum(r2,k)
    """
    m = len(stages)
    batch_shape = s11_stage.shape[1:]
    r3 = np.zeros((m, *batch_shape), dtype=float)
    r2 = np.zeros((m, *batch_shape), dtype=float)
    warnings: list[AuditWarning] = []

    for k, stage in enumerate(stages):
        if stage.bypassed:
            continue
        iip3_dbm = getattr(stage, "iip3_dbm", None)
        iip2_dbm = getattr(stage, "iip2_dbm", None)
        is_nonlinear = (not stage.is_passive) or (iip3_dbm is not None) or (iip2_dbm is not None)
        if is_nonlinear and np.any(np.abs(gamma_in_stage[k]) > 0.5):
            worst_idx = int(np.argmax(np.abs(gamma_in_stage[k]))) % freqs_hz.size
            warnings.append(
                AuditWarning(
                    code="HIGH_VSWR_LINEARITY_UNCERTAINTY",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage.id,
                    freq_hz=float(freqs_hz[worst_idx]),
                    message=(
                        f"Stage '{stage.id}' has reactive input mismatch "
                        f"|Gamma_in|={float(np.max(np.abs(gamma_in_stage[k]))):.3f} > 0.5; "
                        "referred IIP3/IIP2 carries high-VSWR uncertainty."
                    ),
                    details={"max_abs_gamma_in": float(np.max(np.abs(gamma_in_stage[k])))},
                )
            )

        mismatch_50 = np.maximum(1.0 - np.abs(s11_stage[k]) ** 2, 1e-30)
        if iip3_dbm is not None:
            iip3_50_w = dbm_to_w(float(iip3_dbm))
            iip3_del_w = iip3_50_w * mismatch_50
            r3[k] = g_t_cum_to_stage[k] / iip3_del_w
        if iip2_dbm is not None:
            iip2_50_w = dbm_to_w(float(iip2_dbm))
            iip2_del_w = iip2_50_w * mismatch_50
            r2[k] = g_t_cum_to_stage[k] / iip2_del_w

    sum_r3 = np.sum(r3, axis=0)
    rss_r3 = np.sqrt(np.sum(r3**2, axis=0))
    sum_sqrt_r2 = np.sum(np.sqrt(np.maximum(r2, 0.0)), axis=0)
    sum_r2 = np.sum(r2, axis=0)

    iip3_coh_w = np.where(sum_r3 > 0.0, 1.0 / np.maximum(sum_r3, 1e-300), np.inf)
    iip3_incoh_w = np.where(rss_r3 > 0.0, 1.0 / np.maximum(rss_r3, 1e-300), np.inf)
    iip2_coh_w = np.where(sum_sqrt_r2 > 0.0, 1.0 / np.maximum(sum_sqrt_r2**2, 1e-300), np.inf)
    iip2_incoh_w = np.where(sum_r2 > 0.0, 1.0 / np.maximum(sum_r2, 1e-300), np.inf)

    # Mode-consistent closed-sum IIP3 Contrib %
    if linearity_mode == "coherent":
        denom_w = sum_r3
        numer_w = r3
    else:
        denom_w = np.sum(r3**2, axis=0)
        numer_w = r3**2

    safe_denom = np.where(np.isfinite(denom_w) & (denom_w > 0.0), denom_w, 1.0)
    iip3_contrib_pct = np.where(
        np.isfinite(denom_w[None, ...]) & (denom_w[None, ...] > 0.0),
        100.0 * numer_w / safe_denom[None, ...],
        np.where(np.isnan(denom_w[None, ...]), np.nan, 0.0),
    )

    # Cumulative IIP3 & IIP2 up to stage k (inclusive)
    cum_r3 = np.cumsum(r3, axis=0)
    cum_r3_sq = np.cumsum(r3**2, axis=0)
    cum_sqrt_r2 = np.cumsum(np.sqrt(np.maximum(r2, 0.0)), axis=0)
    cum_r2 = np.cumsum(r2, axis=0)

    if linearity_mode == "coherent":
        cum_iip3_w = np.where(cum_r3 > 0.0, 1.0 / np.maximum(cum_r3, 1e-300), np.inf)
        cum_iip2_w = np.where(cum_sqrt_r2 > 0.0, 1.0 / np.maximum(cum_sqrt_r2**2, 1e-300), np.inf)
    else:
        cum_iip3_w = np.where(cum_r3_sq > 0.0, 1.0 / np.sqrt(np.maximum(cum_r3_sq, 1e-300)), np.inf)
        cum_iip2_w = np.where(cum_r2 > 0.0, 1.0 / np.maximum(cum_r2, 1e-300), np.inf)

    return (
        w_to_dbm(iip3_coh_w),
        w_to_dbm(iip3_incoh_w),
        w_to_dbm(iip2_coh_w),
        w_to_dbm(iip2_incoh_w),
        iip3_contrib_pct,
        w_to_dbm(cum_iip3_w),
        w_to_dbm(cum_iip2_w),
        warnings,
    )


def evaluate_cascade(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    p_avail_s_dbm: float | np.ndarray = -100.0,
    t_ant_k: float | np.ndarray | None = None,
    t_ant_im_k: float | np.ndarray | None = None,
    gamma_s: complex | np.ndarray | None = None,
    gamma_l: complex | np.ndarray = 0.0,
    linearity_mode: Literal["coherent", "incoherent"] = "coherent",
    temp_c: float | None = None,
) -> CascadeResult:
    """Evaluate a Direct-RF or Single-Superheterodyne Chain over ``freqs_hz``.

    Implements SPEC_v10 Section 3.3.1 Equations #1-#4 and #6:
    - Splits Chain into DomainSegments at non-bypassed Mixer boundaries.
    - Executes exact mixer RF->IF available-power wave handoff (no scalar G_T product).
    - Runs Dual-Pass noise propagation (Pass 1 IEEE 290 K vs Pass 2 T_ant(f)).
    - Computes 50-Ohm-exact IIP3/IIP2 referral (coherent default vs incoherent).
    - Produces closed-sum 100% NF Contrib %, T_sys Contrib %, and IIP3 Contrib %.
    """
    freqs_rf = np.asarray(freqs_hz, dtype=float)
    if freqs_rf.ndim != 1 or freqs_rf.size < 1:
        raise ValueError("freqs_hz must be a non-empty 1D array.")

    p_avail_s_w = dbm_to_w(p_avail_s_dbm)
    segments, mixer, mixer_idx = split_domain_segments(chain)
    warnings: list[AuditWarning] = []

    if gamma_s is not None:
        gamma_s_sig = np.asarray(gamma_s, dtype=np.complex128)
        gamma_s_im = gamma_s_sig
    elif chain.antenna is not None:
        gamma_s_sig = chain.antenna.reflection_coeff(freqs_rf)
        gamma_s_im = None  # resolved after mapping freqs_im
    else:
        gamma_s_sig = np.zeros(freqs_rf.shape, dtype=np.complex128)
        gamma_s_im = gamma_s_sig

    if t_ant_k is not None:
        t_ant_sig = np.asarray(t_ant_k, dtype=float)
    elif chain.antenna is not None:
        t_ant_sig = chain.antenna.noise_temp_k(freqs_rf)
    else:
        t_ant_sig = np.full(freqs_rf.shape, T0_K, dtype=float)

    # -----------------------------------------------------------------------
    # Case A: Direct-RF (M = 0 mixers)
    # -----------------------------------------------------------------------
    if mixer is None:
        rf_res = evaluate_linear_segment(
            segments[0].stages,
            freqs_rf,
            gamma_s=gamma_s_sig,
            gamma_l=gamma_l,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
        )
        warnings.extend(rf_res.warnings)

        m_stages = len(chain.stages)
        batch_shape = rf_res.g_a_tot.shape
        t_ant_sig_b = np.broadcast_to(t_ant_sig, batch_shape)
        t_ieee_in = np.full(batch_shape, T0_K, dtype=float)

        t_e_stage = np.empty((m_stages, *batch_shape), dtype=float)
        for k, st in enumerate(chain.stages):
            te_k, w_te = _stage_noise_temp(
                st,
                freqs_rf,
                rf_res.g_a_stage[k],
                rf_res.gamma_s_stage[k],
                float(rf_res.z_ref_stage[k]),
                temp_c,
            )
            t_e_stage[k] = te_k
            warnings.extend(w_te)

        t_out_ieee, g_a_pre = _propagate_segment_noise(t_ieee_in, rf_res.g_a_stage, t_e_stage)
        t_out_op, _ = _propagate_segment_noise(t_ant_sig_b, rf_res.g_a_stage, t_e_stage)

        osc_mask = rf_res.oscillation_hazard_mask
        g_a_tot_safe = np.where(~osc_mask & (rf_res.g_a_tot > 0.0), rf_res.g_a_tot, np.nan)

        t_rx_ieee = t_out_ieee / g_a_tot_safe - T0_K
        f_rx_ieee = 1.0 + t_rx_ieee / T0_K
        nf_ieee_db = lin_to_db(f_rx_ieee)
        t_sys_k = t_out_op / g_a_tot_safe

        # Closed-sum bottleneck attribution
        delta_t_stage = np.where(
            g_a_pre > 0.0,
            t_e_stage / np.maximum(g_a_pre, 1e-300),
            np.nan,
        )
        nf_contrib_pct = np.where(
            np.isfinite(t_rx_ieee[None, ...]) & (t_rx_ieee[None, ...] > 0.0),
            100.0 * delta_t_stage / np.maximum(t_rx_ieee[None, ...], 1e-300),
            np.where(osc_mask[None, ...], np.nan, 0.0),
        )
        image_nf_contrib_pct = np.where(osc_mask, np.nan, 0.0)

        t_sys_contrib_pct = np.where(
            np.isfinite(t_sys_k[None, ...]) & (t_sys_k[None, ...] > 0.0),
            100.0 * delta_t_stage / np.maximum(t_sys_k[None, ...], 1e-300),
            np.where(osc_mask[None, ...], np.nan, 0.0),
        )
        image_t_sys_contrib_pct = np.where(osc_mask, np.nan, 0.0)
        antenna_t_sys_contrib_pct = np.where(
            np.isfinite(t_sys_k) & (t_sys_k > 0.0),
            100.0 * t_ant_sig_b / np.maximum(t_sys_k, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )

        # Cumulative Gain & NF
        cum_ga = np.cumprod(rf_res.g_a_stage, axis=0) if m_stages > 0 else np.empty((0, *batch_shape))
        g_t_cum_to_stage = rf_res.g_t_cum_to_stage
        cum_gt = g_t_cum_to_stage
        cum_t_rx = np.cumsum(delta_t_stage, axis=0) if m_stages > 0 else np.empty((0, *batch_shape))
        cum_nf_db = lin_to_db(1.0 + cum_t_rx / T0_K)

        s11_stage = rf_res.s_stages[..., 0, 0] if m_stages > 0 else np.empty((0, *batch_shape), dtype=np.complex128)
        gamma_in_stage = rf_res.gamma_in_stage
        g_a_stage = rf_res.g_a_stage
        p_del_stage_w = rf_res.p_del_stage
        v_port_stage = rf_res.v_port_stage
        i_port_stage = rf_res.i_port_stage
        g_t_tot = rf_res.g_t_tot
        p_del_load_w = rf_res.p_del_load
        freqs_if = freqs_rf
        freqs_im = None
        rf_im_res = None
        if_res = None

    # -----------------------------------------------------------------------
    # Case B: Single-Superheterodyne (M = 1 mixer)
    # -----------------------------------------------------------------------
    else:
        assert mixer_idx is not None
        rf_stages = segments[0].stages
        if_stages = segments[1].stages
        freqs_if, freqs_im = map_single_mixer_freqs(freqs_rf, mixer)

        if gamma_s_im is None:
            assert chain.antenna is not None
            gamma_s_im = chain.antenna.reflection_coeff(freqs_im)

        if t_ant_im_k is not None:
            t_ant_im = np.asarray(t_ant_im_k, dtype=float)
        elif chain.antenna is not None:
            t_ant_im = chain.antenna.noise_temp_k(freqs_im)
        else:
            t_ant_im = np.full(freqs_im.shape, T0_K, dtype=float)

        s11_m, s22_m, s21_m_sq = _mixer_ports_and_gain(mixer, temp_c)

        # 1. Evaluate RF segment at signal and image frequencies
        rf_sig = evaluate_linear_segment(
            rf_stages,
            freqs_rf,
            gamma_s=gamma_s_sig,
            gamma_l=s11_m,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
        )
        rf_im = evaluate_linear_segment(
            rf_stages,
            freqs_im,
            gamma_s=gamma_s_im,
            gamma_l=s11_m,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
        )
        warnings.extend(rf_sig.warnings)

        # 2. Exact Mixer RF->IF Available-Power Wave Handoff (SPEC_v10 Eq #2)
        gamma_s_m_sig = rf_sig.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_sig, rf_sig.g_a_tot.shape)
        gamma_s_m_im = rf_im.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_im, rf_im.g_a_tot.shape)

        # Reactive mixer image-termination guard
        if mixer.is_passive:
            last_active_rf = next((st for st in reversed(rf_stages) if not st.bypassed), None)
            if isinstance(last_active_rf, Filter) or np.any(np.abs(gamma_s_m_im) > 0.7):
                warnings.append(
                    AuditWarning(
                        code="REACTIVE_MIXER_IMAGE_TERMINATION",
                        severity=WarningSeverity.WARNING,
                        stage_id=mixer.id,
                        message=(
                            f"Passive mixer '{mixer.id}' sees reactive image-band termination "
                            f"(max |Gamma_out,im|={float(np.max(np.abs(gamma_s_m_im))):.3f}); "
                            "consider a diplexer or resistive pad."
                        ),
                    )
                )

        g_ca_mix_sig = (
            s21_m_sq
            * (1.0 - np.abs(gamma_s_m_sig) ** 2)
            / np.maximum((np.abs(1.0 - s11_m * gamma_s_m_sig) ** 2) * (1.0 - abs(s22_m) ** 2), 1e-30)
        )
        p_avail_s_b = np.broadcast_to(np.asarray(p_avail_s_w, dtype=float), rf_sig.g_a_tot.shape)
        p_avail_if = p_avail_s_b * rf_sig.g_a_tot * g_ca_mix_sig
        p_avail_if_safe = np.where(np.isfinite(p_avail_if) & (p_avail_if >= 0.0), p_avail_if, 0.0)

        if_res = evaluate_linear_segment(
            if_stages,
            freqs_if,
            gamma_s=s22_m,
            gamma_l=gamma_l,
            p_avail_s_w=p_avail_if_safe,
            z0_ohm=rf_sig.z_ref_load,
            temp_c=temp_c,
        )
        warnings.extend(if_res.warnings)

        # Unified batch shape & oscillation mask across RF-sig, RF-im, IF
        batch_shape = np.broadcast_shapes(rf_sig.g_a_tot.shape, rf_im.g_a_tot.shape, if_res.g_a_tot.shape)
        osc_mask = (
            np.broadcast_to(rf_sig.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(rf_im.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(if_res.oscillation_hazard_mask, batch_shape)
        )

        # 3. Dual-Pass Noise Propagation (Pass 1 IEEE 290 K vs Pass 2 Operating T_ant)
        t_ant_sig_b = np.broadcast_to(t_ant_sig, batch_shape)
        t_ant_im_b = np.broadcast_to(t_ant_im, batch_shape)
        t_ieee_b = np.full(batch_shape, T0_K, dtype=float)

        n_rf = len(rf_stages)
        n_if = len(if_stages)
        m_stages = len(chain.stages)

        # RF noise temps at signal & image frequencies
        t_e_rf_sig = np.empty((n_rf, *batch_shape), dtype=float)
        t_e_rf_im = np.empty((n_rf, *batch_shape), dtype=float)
        for k, st in enumerate(rf_stages):
            te_s, w_s = _stage_noise_temp(
                st,
                freqs_rf,
                np.broadcast_to(rf_sig.g_a_stage[k], batch_shape),
                np.broadcast_to(rf_sig.gamma_s_stage[k], batch_shape),
                float(rf_sig.z_ref_stage[k]),
                temp_c,
            )
            te_i, _ = _stage_noise_temp(
                st,
                freqs_im,
                np.broadcast_to(rf_im.g_a_stage[k], batch_shape),
                np.broadcast_to(rf_im.gamma_s_stage[k], batch_shape),
                float(rf_im.z_ref_stage[k]),
                temp_c,
            )
            t_e_rf_sig[k] = te_s
            t_e_rf_im[k] = te_i
            warnings.extend(w_s)

        g_a_rf_sig_b = (
            np.broadcast_to(rf_sig.g_a_stage, (n_rf, *batch_shape))
            if n_rf > 0
            else np.empty((0, *batch_shape))
        )
        g_a_rf_im_b = (
            np.broadcast_to(rf_im.g_a_stage, (n_rf, *batch_shape))
            if n_rf > 0
            else np.empty((0, *batch_shape))
        )
        t_out_rf_sig_ieee, g_a_pre_rf = _propagate_segment_noise(t_ieee_b, g_a_rf_sig_b, t_e_rf_sig)
        t_out_rf_sig_op, _ = _propagate_segment_noise(t_ant_sig_b, g_a_rf_sig_b, t_e_rf_sig)
        t_out_rf_im_ieee, _ = _propagate_segment_noise(t_ieee_b, g_a_rf_im_b, t_e_rf_im)
        t_out_rf_im_op, _ = _propagate_segment_noise(t_ant_im_b, g_a_rf_im_b, t_e_rf_im)

        # Mixer intrinsic excess noise T_mix,equiv (Eq #4)
        t_mix_scalar, w_mix = _mixer_equiv_noise_temp(mixer, temp_c)
        warnings.extend(w_mix)
        t_mix_equiv = np.full(batch_shape, t_mix_scalar, dtype=float)
        r_irm = 10.0 ** (mixer.r_irm_db / 10.0)
        g_ca_mix_b = np.where(osc_mask, np.nan, np.broadcast_to(g_ca_mix_sig, batch_shape))

        t_out_m_ieee = g_ca_mix_b * (t_out_rf_sig_ieee + t_out_rf_im_ieee / r_irm + t_mix_equiv)
        t_out_m_op = g_ca_mix_b * (t_out_rf_sig_op + t_out_rf_im_op / r_irm + t_mix_equiv)

        # IF noise temps
        t_e_if = np.empty((n_if, *batch_shape), dtype=float)
        for j, st in enumerate(if_stages):
            te_j, w_j = _stage_noise_temp(
                st,
                freqs_if,
                np.broadcast_to(if_res.g_a_stage[j], batch_shape),
                np.broadcast_to(if_res.gamma_s_stage[j], batch_shape),
                float(if_res.z_ref_stage[j]),
                temp_c,
            )
            t_e_if[j] = te_j
            warnings.extend(w_j)

        g_a_if_b = (
            np.broadcast_to(if_res.g_a_stage, (n_if, *batch_shape))
            if n_if > 0
            else np.empty((0, *batch_shape))
        )
        t_out_tot_ieee, g_a_pre_if = _propagate_segment_noise(t_out_m_ieee, g_a_if_b, t_e_if)
        t_out_tot_op, _ = _propagate_segment_noise(t_out_m_op, g_a_if_b, t_e_if)

        g_a_rf_tot = np.broadcast_to(rf_sig.g_a_tot, batch_shape)
        g_a_if_tot = np.broadcast_to(if_res.g_a_tot, batch_shape)
        g_a_tot_chain = np.where(osc_mask, np.nan, g_a_rf_tot * g_ca_mix_b * g_a_if_tot)
        g_a_tot_safe = np.where(~osc_mask & (g_a_tot_chain > 0.0), g_a_tot_chain, np.nan)

        t_rx_ieee = t_out_tot_ieee / g_a_tot_safe - T0_K
        f_rx_ieee = 1.0 + t_rx_ieee / T0_K
        nf_ieee_db = lin_to_db(f_rx_ieee)
        t_sys_k = t_out_tot_op / g_a_tot_safe

        # Assemble per-stage arrays across [RF, Mixer, IF]
        g_a_stage = np.empty((m_stages, *batch_shape), dtype=float)
        t_e_stage = np.empty((m_stages, *batch_shape), dtype=float)
        g_a_pre_tot = np.empty((m_stages, *batch_shape), dtype=float)

        if n_rf > 0:
            g_a_stage[:n_rf] = g_a_rf_sig_b
            t_e_stage[:n_rf] = t_e_rf_sig
            g_a_pre_tot[:n_rf] = g_a_pre_rf
        g_a_stage[mixer_idx] = g_ca_mix_b
        t_e_stage[mixer_idx] = t_mix_equiv
        g_a_pre_tot[mixer_idx] = g_a_rf_tot
        if n_if > 0:
            g_a_stage[mixer_idx + 1 :] = g_a_if_b
            t_e_stage[mixer_idx + 1 :] = t_e_if
            g_a_pre_tot[mixer_idx + 1 :] = (g_a_rf_tot * g_ca_mix_b)[None, ...] * g_a_pre_if

        delta_t_stage = np.where(
            g_a_pre_tot > 0.0,
            t_e_stage / np.maximum(g_a_pre_tot, 1e-300),
            np.nan,
        )
        delta_t_image_ieee = t_out_rf_im_ieee / (r_irm * np.maximum(g_a_rf_tot, 1e-300))
        delta_t_image_op = t_out_rf_im_op / (r_irm * np.maximum(g_a_rf_tot, 1e-300))

        nf_contrib_pct = np.where(
            np.isfinite(t_rx_ieee[None, ...]) & (t_rx_ieee[None, ...] > 0.0),
            100.0 * delta_t_stage / np.maximum(t_rx_ieee[None, ...], 1e-300),
            np.where(osc_mask[None, ...], np.nan, 0.0),
        )
        image_nf_contrib_pct = np.where(
            np.isfinite(t_rx_ieee) & (t_rx_ieee > 0.0),
            100.0 * delta_t_image_ieee / np.maximum(t_rx_ieee, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )

        t_sys_contrib_pct = np.where(
            np.isfinite(t_sys_k[None, ...]) & (t_sys_k[None, ...] > 0.0),
            100.0 * delta_t_stage / np.maximum(t_sys_k[None, ...], 1e-300),
            np.where(osc_mask[None, ...], np.nan, 0.0),
        )
        image_t_sys_contrib_pct = np.where(
            np.isfinite(t_sys_k) & (t_sys_k > 0.0),
            100.0 * delta_t_image_op / np.maximum(t_sys_k, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )
        antenna_t_sys_contrib_pct = np.where(
            np.isfinite(t_sys_k) & (t_sys_k > 0.0),
            100.0 * t_ant_sig_b / np.maximum(t_sys_k, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )

        # Wave-derived delivered power, G_T^(0..k-1), S11, Gamma_in, V/I across RF + Mixer + IF
        p_del_stage_w = np.empty((m_stages, *batch_shape), dtype=float)
        g_t_cum_to_stage = np.empty((m_stages, *batch_shape), dtype=float)
        s11_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
        gamma_in_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
        v_port_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
        i_port_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)

        pa_safe = np.maximum(np.broadcast_to(p_avail_s_w, batch_shape), 1e-30)

        if n_rf > 0:
            p_del_stage_w[:n_rf] = np.broadcast_to(rf_sig.p_del_stage, (n_rf, *batch_shape))
            g_t_cum_to_stage[:n_rf] = np.broadcast_to(rf_sig.g_t_cum_to_stage, (n_rf, *batch_shape))
            s11_stage[:n_rf] = np.broadcast_to(rf_sig.s_stages[..., 0, 0], (n_rf, *batch_shape))
            gamma_in_stage[:n_rf] = np.broadcast_to(rf_sig.gamma_in_stage, (n_rf, *batch_shape))
            v_port_stage[:n_rf] = np.broadcast_to(rf_sig.v_port_stage, (n_rf, *batch_shape))
            i_port_stage[:n_rf] = np.broadcast_to(rf_sig.i_port_stage, (n_rf, *batch_shape))

        a_mix = np.broadcast_to(rf_sig.a_load, batch_shape)
        p_del_mix = (np.abs(a_mix) ** 2) * (1.0 - abs(s11_m) ** 2)
        p_del_stage_w[mixer_idx] = p_del_mix
        g_t_cum_to_stage[mixer_idx] = p_del_mix / pa_safe
        s11_stage[mixer_idx] = s11_m
        gamma_in_stage[mixer_idx] = s11_m
        v_port_stage[mixer_idx] = np.broadcast_to(rf_sig.v_port_load, batch_shape)
        i_port_stage[mixer_idx] = np.broadcast_to(rf_sig.i_port_load, batch_shape)

        if n_if > 0:
            p_del_if = np.broadcast_to(if_res.p_del_stage, (n_if, *batch_shape))
            p_del_stage_w[mixer_idx + 1 :] = p_del_if
            g_t_cum_to_stage[mixer_idx + 1 :] = p_del_if / pa_safe[None, ...]
            s11_stage[mixer_idx + 1 :] = np.broadcast_to(if_res.s_stages[..., 0, 0], (n_if, *batch_shape))
            gamma_in_stage[mixer_idx + 1 :] = np.broadcast_to(if_res.gamma_in_stage, (n_if, *batch_shape))
            v_port_stage[mixer_idx + 1 :] = np.broadcast_to(if_res.v_port_stage, (n_if, *batch_shape))
            i_port_stage[mixer_idx + 1 :] = np.broadcast_to(if_res.i_port_stage, (n_if, *batch_shape))

        p_del_load_w = np.broadcast_to(if_res.p_del_load, batch_shape)
        g_t_tot = p_del_load_w / pa_safe

        cum_ga = np.cumprod(g_a_stage, axis=0)
        cum_gt = g_t_cum_to_stage
        # Cumulative IEEE noise temperature includes image noise once mixer is crossed
        cum_t_rx = np.cumsum(delta_t_stage, axis=0)
        cum_t_rx[mixer_idx:] = cum_t_rx[mixer_idx:] + delta_t_image_ieee[None, ...]
        cum_nf_db = lin_to_db(1.0 + cum_t_rx / T0_K)

        rf_res = rf_sig
        rf_im_res = rf_im

    # -----------------------------------------------------------------------
    # Linearity Cascade (Eq #6) & COMINT Sensitivity / Thermal SFDR
    # -----------------------------------------------------------------------
    g_t_for_lin = np.where(~osc_mask[None, ...], g_t_cum_to_stage, np.nan)
    (
        iip3_coh_dbm,
        iip3_incoh_dbm,
        iip2_coh_dbm,
        iip2_incoh_dbm,
        iip3_contrib_pct,
        cum_iip3_dbm,
        cum_iip2_dbm,
        lin_warnings,
    ) = _compute_linearity_cascade(
        list(chain.stages),
        s11_stage,
        gamma_in_stage,
        g_t_for_lin,
        freqs_rf,
        linearity_mode,
    )
    warnings.extend(lin_warnings)

    iip3_dbm = iip3_coh_dbm if linearity_mode == "coherent" else iip3_incoh_dbm
    iip2_dbm = iip2_coh_dbm if linearity_mode == "coherent" else iip2_incoh_dbm

    n_floor_rbw_w = K_BOLTZMANN * t_sys_k * chain.rbw_hz
    n_floor_rtbw_w = K_BOLTZMANN * t_sys_k * chain.rtbw_hz
    noise_floor_rbw_dbm = w_to_dbm(n_floor_rbw_w)
    noise_floor_rtbw_dbm = w_to_dbm(n_floor_rtbw_w)
    mds_rbw_dbm = noise_floor_rbw_dbm + chain.snr_min_db

    sfdr3_thermal_db = (2.0 / 3.0) * (iip3_dbm - noise_floor_rbw_dbm)
    sfdr2_thermal_db = 0.5 * (iip2_dbm - noise_floor_rbw_dbm)

    g_a_tot_final = rf_res.g_a_tot if mixer is None else g_a_tot_safe

    return CascadeResult(
        freqs_rf_hz=freqs_rf,
        freqs_if_hz=freqs_if,
        freqs_im_hz=freqs_im,
        stage_ids=[st.id for st in chain.stages],
        segments=segments,
        rf_segment_result=rf_res,
        rf_image_segment_result=rf_im_res,
        if_segment_result=if_res,
        g_a_stage=g_a_stage,
        g_t_cum_to_stage=g_t_cum_to_stage,
        p_del_stage_w=p_del_stage_w,
        p_del_stage_dbm=w_to_dbm(p_del_stage_w),
        v_port_stage=v_port_stage,
        i_port_stage=i_port_stage,
        s11_stage=s11_stage,
        gamma_in_stage=gamma_in_stage,
        t_e_stage_k=t_e_stage,
        cum_gt_db=lin_to_db(cum_gt),
        cum_ga_db=lin_to_db(cum_ga),
        cum_nf_db=cum_nf_db,
        cum_iip3_dbm=cum_iip3_dbm,
        cum_iip2_dbm=cum_iip2_dbm,
        g_a_tot=g_a_tot_final,
        g_a_tot_db=lin_to_db(g_a_tot_final),
        g_t_tot=g_t_tot,
        g_t_tot_db=lin_to_db(g_t_tot),
        p_del_load_w=p_del_load_w,
        p_del_load_dbm=w_to_dbm(p_del_load_w),
        t_rx_ieee_k=t_rx_ieee,
        f_rx_ieee=f_rx_ieee,
        nf_ieee_db=nf_ieee_db,
        t_sys_k=t_sys_k,
        t_ant_sig_k=t_ant_sig_b,
        iip3_coh_dbm=iip3_coh_dbm,
        iip3_incoh_dbm=iip3_incoh_dbm,
        iip2_coh_dbm=iip2_coh_dbm,
        iip2_incoh_dbm=iip2_incoh_dbm,
        iip3_dbm=iip3_dbm,
        iip2_dbm=iip2_dbm,
        linearity_mode=linearity_mode,
        nf_contrib_pct=nf_contrib_pct,
        image_nf_contrib_pct=image_nf_contrib_pct,
        t_sys_contrib_pct=t_sys_contrib_pct,
        image_t_sys_contrib_pct=image_t_sys_contrib_pct,
        antenna_t_sys_contrib_pct=antenna_t_sys_contrib_pct,
        iip3_contrib_pct=iip3_contrib_pct,
        noise_floor_rbw_dbm=noise_floor_rbw_dbm,
        noise_floor_rtbw_dbm=noise_floor_rtbw_dbm,
        mds_rbw_dbm=mds_rbw_dbm,
        sfdr3_thermal_db=sfdr3_thermal_db,
        sfdr2_thermal_db=sfdr2_thermal_db,
        oscillation_hazard_mask=osc_mask,
        warnings=warnings,
    )
