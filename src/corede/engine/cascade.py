"""Multi-domain Direct-RF, Single-Superhet & Dual-Superhet RF cascade engine.

Orchestrates DomainSegments across up to M=2 mixer boundaries with:
- Exact inter-segment mixer RF->IF1->IF2 available-power wave handoffs (SPEC Eq #2).
- Dual-pass noise evaluation: IEEE F_rx at 290 K vs operating T_sys under T_ant(f)
  across all 2^M antenna leaves (2 leaves M=1; 4 leaves M=2 + IF1 stopband noise, Eq #3).
- Dual-sideband mixer noise folding with SSB/DSB separation, T_phys/T0 scaling,
  and physical-realizability / reactive-image guards (Eq #4).
- High-side vs. low-side LO complex phase conjugation and additive positive group delay (Eq #5).
- 50-Ohm-exact delivered-power IIP3/IIP2 referral with coherent-default vs
  incoherent exponents (Eq #6).
- Closed-sum 100% bottleneck attribution: NF Contrib %, T_sys Contrib %, IIP3 Contrib %.
- Pulsed-ELINT matched-filter sensitivity (B_det ~ 1/tau_p, Albersheim Pd/Pfa/Np).
- Full ADC co-design: Gamma_L,ADC(f), die-pin voltage clipping (hard & statistical),
  post-mixer IF aliasing grid, Direct-RF Nyquist co-channel leakage, dither & SFDR envelope.
- Sequential large-signal compression, tracking vs. dwell-frozen AGC sweeps, and
  honest multi-state reverse-path LPI bounding at f_LO, f_LO/N, f_clk.

Reference: docs/SPEC.md §§5–6.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.identity import (
    EvaluationIdentity,
    build_evaluation_identity,
    resolve_eval_temp_corners,
)
from corede.engine.models import (
    ADC,
    DSA,
    K_BOLTZMANN,
    LNA,
    T0_K,
    T_REF_C,
    AGCState,
    AuditWarning,
    Balun,
    Chain,
    ConservatismConfig,
    DomainSegment,
    Filter,
    InlineSParams,
    Limiter,
    Mixer,
    RFNode,
    SwitchedBank,
    WarningSeverity,
    replace_stage,
)
from corede.engine.sparam import (
    SegmentEvalResult,
    _load_touchstone,
    _load_touchstone_noise_with_reference,
    _has_active_bank_branch,
    _shunt_capacitance_sparams,
    _scalar_passive_sparams,
    adc_load_reflection_coeff,
    evaluate_linear_segment,
    load_touchstone_noise_si,
)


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
    """Complete multi-domain Direct-RF, Single-Superhet, or Dual-Superhet cascade result."""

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
    # Phase 2 extensions (Dual-Superhet, Eq #5 phase/delay, Pulsed-ELINT)
    segment_results: list[SegmentEvalResult] = field(default_factory=list)
    if2_segment_result: SegmentEvalResult | None = None
    freqs_if1_hz: np.ndarray | None = None
    freqs_if2_hz: np.ndarray | None = None
    noise_leaf_freqs_hz: dict[str, np.ndarray] = field(default_factory=dict)
    s21_casc_complex: np.ndarray | None = None
    group_delay_tot_s: np.ndarray | None = None
    image1_nf_contrib_pct: np.ndarray | None = None
    image2_nf_contrib_pct: np.ndarray | None = None
    image1_t_sys_contrib_pct: np.ndarray | None = None
    image2_t_sys_contrib_pct: np.ndarray | None = None
    noise_floor_elint_dbm: np.ndarray | None = None
    mds_elint_dbm: np.ndarray | None = None
    stage_freqs_hz: list[np.ndarray] = field(default_factory=list)
    worst_corner_temp_c: dict[str, np.ndarray] = field(default_factory=dict)
    # Review 2: coverage, evaluated conditions & canonical evaluation identity
    extrapolated_mask: np.ndarray | None = None
    extrapolated_stages: dict[str, tuple[float, float]] = field(default_factory=dict)
    rbw_hz: float = 1e3
    rtbw_hz: float = 20e6
    snr_min_db: float = 10.0
    evaluated_temp_corners_c: tuple[float, ...] = (25.0,)
    elint_params: tuple[float | None, float, float, int] | None = None
    eval_identity: EvaluationIdentity | None = None
    # Engine-owned per-stage ladder, headroom & stress envelopes (avoid physics duplication in render/ui)
    g_a_stage_db: np.ndarray | None = None
    stage_ip1db_del_dbm: np.ndarray | None = None
    stage_iip3_del_dbm: np.ndarray | None = None
    stage_p_in_blocker_dbm: np.ndarray | None = None
    stage_p_out_blocker_dbm: np.ndarray | None = None
    stage_p1db_margin_db: np.ndarray | None = None
    stage_p_max_cw_margin_db: np.ndarray | None = None
    stage_v_peak_v: np.ndarray | None = None
    stage_i_rms_a: np.ndarray | None = None
    stage_noise_rbw_dbm: np.ndarray | None = None
    stage_noise_rtbw_dbm: np.ndarray | None = None
    stage_noise_elint_dbm: np.ndarray | None = None
    stage_p1db_worst_corner_c: np.ndarray | None = None
    stage_pmax_worst_corner_c: np.ndarray | None = None
    stage_vi_worst_corner_c: np.ndarray | None = None
    corner_results: dict[float, CascadeResult] | None = None
    # Milestone 1 per-metric evidence & applicability tracking
    gain_extrapolated_mask: np.ndarray | None = None
    noise_extrapolated_mask: np.ndarray | None = None
    noise_source_unverified_stages: list[str] = field(default_factory=list)
    iip3_missing_stages: list[str] = field(default_factory=list)
    iip3_extrapolated_stages: dict[str, tuple[float, float]] = field(default_factory=dict)
    nf_source_by_stage: dict[str, str] = field(default_factory=dict)
    final_segment_source_noise_k: np.ndarray | None = None


class TopologyClassification(BaseModel):
    """Architecture classification and applicable check list derived from active conversion stages."""

    kind: Literal["direct_rf", "single_superhet", "dual_superhet", "unclassified", "unsupported"]
    label: str
    active_mixer_count: int
    has_adc: bool
    supported: bool
    applicable_checks: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def classify_chain_topology(chain: Chain) -> TopologyClassification:
    """Classify a Chain from its active (non-bypassed) Mixer stages and ADC endpoint."""
    active_mixers = [st for st in chain.stages if isinstance(st, Mixer) and not st.bypassed]
    m_count = len(active_mixers)
    has_adc = chain.adc is not None
    adc_checks = ["nyquist_digital_folding", "adc_clipping_headroom", "adc_clock_skew_phase"] if has_adc else []

    if m_count > 2:
        return TopologyClassification(
            kind="unsupported",
            label=f"Unsupported ({m_count} active mixers)",
            active_mixer_count=m_count,
            has_adc=has_adc,
            supported=False,
            applicable_checks=[],
            notes=[f"Topology has {m_count} active mixers; solver supports at most 2 (Dual-Superheterodyne)."],
        )
    if m_count == 0:
        if not has_adc:
            return TopologyClassification(
                kind="unclassified",
                label="Unclassified (Analog Path — No ADC)",
                active_mixer_count=0,
                has_adc=False,
                supported=True,
                applicable_checks=["rf_delay_phase"],
                notes=["No ADC endpoint attached; ADC clock-skew phase and clipping headroom are unavailable."],
            )
        return TopologyClassification(
            kind="direct_rf",
            label="Direct-RF Sampling",
            active_mixer_count=0,
            has_adc=True,
            supported=True,
            applicable_checks=[*adc_checks, "rf_delay_phase"],
            notes=["Zero active frequency translations; RF digitizes directly at ADC."],
        )
    if m_count == 1:
        notes = ["Single active frequency translation; mixer image and LO/IF folding checks apply."]
        if not has_adc:
            notes.append("No ADC endpoint attached; ADC clock-skew phase and clipping headroom are unavailable.")
        return TopologyClassification(
            kind="single_superhet",
            label="Single-Superheterodyne",
            active_mixer_count=1,
            has_adc=has_adc,
            supported=True,
            applicable_checks=["mixer_image_rejection", "lo_if_folding", *adc_checks, "rf_delay_phase"],
            notes=notes,
        )
    notes = ["Two active frequency translations (Dual-Superheterodyne); supported legacy/ELINT path."]
    if not has_adc:
        notes.append("No ADC endpoint attached; ADC clock-skew phase and clipping headroom are unavailable.")
    return TopologyClassification(
        kind="dual_superhet",
        label="Dual-Superheterodyne",
        active_mixer_count=2,
        has_adc=has_adc,
        supported=True,
        applicable_checks=["mixer_image_rejection", "dual_if_folding", *adc_checks, "rf_delay_phase"],
        notes=notes,
    )


def validate_chain_topology(chain: Chain) -> list[str]:
    """Return actionable pre-evaluation errors for unsupported or incomplete Chain topologies."""
    errors: list[str] = []
    seen_ids: set[str] = set()

    def _check_id(node_id: str, label: str) -> None:
        if not node_id or not node_id.strip():
            errors.append(f"{label} has an empty stage ID.")
        elif node_id in seen_ids:
            errors.append(f"Duplicate stage ID '{node_id}' found in chain.")
        else:
            seen_ids.add(node_id)

    if chain.antenna is not None:
        _check_id(chain.antenna.id, "Antenna")
    for st in chain.stages:
        _check_id(st.id, f"Stage '{st.id}'")
        if isinstance(st, SwitchedBank):
            for br in st.branches:
                for sub in br.stages:
                    _check_id(sub.id, f"Bank '{st.id}' stage '{sub.id}'")
        if isinstance(st, Filter):
            if st.filter_response == "bandpass" and st.f_low_hz is not None and st.f_high_hz is not None:
                if st.f_low_hz >= st.f_high_hz:
                    errors.append(
                        f"Filter '{st.id}' has invalid passband f_low_hz ({st.f_low_hz:g}) >= f_high_hz ({st.f_high_hz:g})."
                    )
        if isinstance(st, Mixer) and not st.bypassed:
            if st.lo_mode == "fixed_lo" and st.lo_freq_hz <= 0.0:
                errors.append(f"Mixer '{st.id}' must have positive lo_freq_hz.")
            if st.lo_mode == "tuned_if" and (st.if_freq_hz is None or st.if_freq_hz <= 0.0):
                errors.append(f"Mixer '{st.id}' in lo_mode='tuned_if' must have positive if_freq_hz.")
    if chain.adc is not None:
        _check_id(chain.adc.id, "ADC")

    if not chain.stages and chain.antenna is None and chain.adc is None:
        errors.append("Chain has no stages, antenna, or ADC to evaluate.")

    topo = classify_chain_topology(chain)
    if not topo.supported:
        errors.extend(topo.notes)
    return errors


def split_domain_segments(
    chain: Chain,
) -> tuple[list[DomainSegment], list[Mixer], list[int]]:
    """Split a Chain at non-bypassed Mixer boundaries into DomainSegments.

    Supports M=0 (Direct-RF), M=1 (Single-Superhet), and M=2 (Dual-Superhet).
    M >= 3 raises NotImplementedError.
    """
    mixer_indices = [
        i for i, st in enumerate(chain.stages) if isinstance(st, Mixer) and not st.bypassed
    ]
    if len(mixer_indices) > 2:
        raise NotImplementedError(
            f"Chains with M={len(mixer_indices)} mixers exceed Dual-Superhet (M <= 2) scope."
        )
    if len(mixer_indices) == 0:
        return [DomainSegment(name="RF", stages=list(chain.stages))], [], []

    mixers: list[Mixer] = []
    segments: list[DomainSegment] = []
    prev_idx = 0
    seg_names = ["RF", "IF1", "IF2"]
    upstream_id: str | None = None

    for seg_i, m_idx in enumerate(mixer_indices):
        mixer = chain.stages[m_idx]
        assert isinstance(mixer, Mixer)
        mixers.append(mixer)
        segments.append(
            DomainSegment(
                name=seg_names[seg_i],
                stages=list(chain.stages[prev_idx:m_idx]),
                upstream_mixer_id=upstream_id,
            )
        )
        upstream_id = mixer.id
        prev_idx = m_idx + 1

    segments.append(
        DomainSegment(
            name=seg_names[len(mixer_indices)],
            stages=list(chain.stages[prev_idx:]),
            upstream_mixer_id=upstream_id,
        )
    )
    return segments, mixers, mixer_indices


class FrequencyPlanError(ValueError):
    """A configured mixer cannot translate the indicated frequency samples."""

    def __init__(self, message: str, stage_id: str, invalid_mask: np.ndarray):
        super().__init__(message)
        self.stage_id = stage_id
        self.invalid_mask = invalid_mask


def resolve_mixer_lo_freqs_hz(
    freqs_in_hz: np.ndarray,
    mixer: Mixer,
) -> np.ndarray:
    """Resolve per-point LO frequencies (Hz) for ``fixed_lo`` or ``tuned_if`` mixers."""
    f_in = np.asarray(freqs_in_hz, dtype=float)
    if mixer.lo_mode == "fixed_lo":
        return np.full(f_in.shape, float(mixer.lo_freq_hz), dtype=float)
    if mixer.if_freq_hz is None or mixer.if_freq_hz <= 0.0:
        raise ValueError(f"Mixer '{mixer.id}' in lo_mode='tuned_if' requires positive if_freq_hz.")
    f_if = float(mixer.if_freq_hz)
    if mixer.mixing_mode == "diff":
        f_lo = (f_in + f_if) if mixer.lo_side == "high" else (f_in - f_if)
    else:
        f_lo = f_if - f_in
    if np.any(f_lo <= 0.0):
        raise FrequencyPlanError(
            f"Mixer '{mixer.id}' (lo_mode='tuned_if', if_freq_hz={f_if:.3e}, lo_side={mixer.lo_side}, "
            f"mode={mixer.mixing_mode}) produced non-positive LO frequency.",
            mixer.id, f_lo <= 0.0,
        )
    return f_lo


def map_single_mixer_freqs(
    freqs_rf_hz: np.ndarray,
    mixer: Mixer,
    *,
    allow_nonpositive_image: bool = False,
    lo_freqs_hz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map RF signal frequencies to IF and Image frequencies across a single Mixer.

    docs/SPEC.md §5.3:
    - fixed_lo:
      - diff + low-side LO:  f_IF = f_RF - f_LO, f_im = |2*f_LO - f_RF|
      - diff + high-side LO: f_IF = f_LO - f_RF, f_im = 2*f_LO - f_RF
      - sum up-converter:    f_IF = f_RF + f_LO, f_im = f_RF + 2*f_LO
    - tuned_if (swept LO holding constant center IF f_IF,nom):
      - diff + high-side LO: f_LO[i] = f_RF[i] + f_IF,nom, f_im[i] = f_RF[i] + 2*f_IF,nom
      - diff + low-side LO:  f_LO[i] = f_RF[i] - f_IF,nom, f_im[i] = |f_RF[i] - 2*f_IF,nom|
      - sum up-converter:    f_LO[i] = f_IF,nom - f_RF[i], f_im[i] = 2*f_IF,nom - f_RF[i]
    """
    if lo_freqs_hz is not None:
        f_lo: float | np.ndarray = np.asarray(lo_freqs_hz, dtype=float)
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
    elif mixer.lo_mode == "tuned_if":
        _ = resolve_mixer_lo_freqs_hz(freqs_rf_hz, mixer)
        assert mixer.if_freq_hz is not None
        f_if_nom = float(mixer.if_freq_hz)
        f_if = np.full(freqs_rf_hz.shape, f_if_nom, dtype=float)
        if mixer.mixing_mode == "diff":
            if mixer.lo_side == "high":
                f_im = freqs_rf_hz + 2.0 * f_if_nom
            else:
                f_im = np.abs(freqs_rf_hz - 2.0 * f_if_nom)
        else:
            f_im = 2.0 * f_if_nom - freqs_rf_hz
    else:
        f_lo_s = mixer.lo_freq_hz
        if mixer.mixing_mode == "diff":
            if mixer.lo_side == "low":
                f_if = freqs_rf_hz - f_lo_s
                f_im = np.abs(2.0 * f_lo_s - freqs_rf_hz)
            else:
                f_if = f_lo_s - freqs_rf_hz
                f_im = 2.0 * f_lo_s - freqs_rf_hz
        else:
            f_if = freqs_rf_hz + f_lo_s
            f_im = freqs_rf_hz + 2.0 * f_lo_s

    if np.any(f_if <= 0.0):
        raise FrequencyPlanError(
            f"Mixer '{mixer.id}' (lo_mode={mixer.lo_mode}, lo_freq_hz={mixer.lo_freq_hz:.3e}, "
            f"lo_side={mixer.lo_side}, mode={mixer.mixing_mode}) produced non-positive IF frequency.",
            mixer.id, f_if <= 0.0,
        )
    if not allow_nonpositive_image and np.any(f_im <= 0.0):
        raise FrequencyPlanError(
            f"Mixer '{mixer.id}' produced non-positive image frequency (f_RF == 2*f_LO?).",
            mixer.id, f_im <= 0.0,
        )
    return f_if, f_im


def _map_if_to_rf_pair(
    freqs_if_hz: np.ndarray,
    mixer: Mixer,
    *,
    lo_freqs_hz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-map an IF frequency vector backward to (f_RF_sig, f_RF_im) across ``mixer``."""
    f_lo: float | np.ndarray = (
        float(mixer.lo_freq_hz) if lo_freqs_hz is None else np.asarray(lo_freqs_hz, dtype=float)
    )
    if mixer.mixing_mode == "diff":
        if mixer.lo_side == "low":
            # Forward: f_IF = f_RF - f_LO -> f_RF_sig = f_LO + f_IF, f_RF_im = |f_LO - f_IF|
            f_sig = f_lo + freqs_if_hz
            f_im = np.abs(f_lo - freqs_if_hz)
        else:
            # Forward: f_IF = f_LO - f_RF -> f_RF_sig = f_LO - f_IF, f_RF_im = f_LO + f_IF
            f_sig = f_lo - freqs_if_hz
            f_im = f_lo + freqs_if_hz
    else:
        # Forward sum: f_IF = f_RF + f_LO -> f_RF_sig = f_IF - f_LO, f_RF_im = f_IF + f_LO
        f_sig = freqs_if_hz - f_lo
        f_im = freqs_if_hz + f_lo
    return f_sig, f_im


def _resolve_signal_bank_branches(
    stages: Sequence[RFNode],
    freqs_sig_hz: np.ndarray,
) -> dict[str, list[str]]:
    """Lock SwitchedBank branches to the active signal frequency per dwell for image-leaf eval."""
    overrides: dict[str, list[str]] = {}
    for st in stages:
        if isinstance(st, SwitchedBank) and not st.bypassed and st.active_branch_id is None:
            overrides[st.id] = [st.select_branch_for_freq(float(f)).branch_id for f in freqs_sig_hz]
    return overrides


def _eval_local_if_group_delay_s(
    stages: Sequence[RFNode],
    f_nom_hz: float,
    *,
    gamma_s: complex | np.ndarray,
    gamma_l_fn: Callable[[np.ndarray], complex | np.ndarray],
    z0_ohm: float,
    temp_c: float | None,
    conservatism: ConservatismConfig | None,
) -> float:
    """Evaluate local IF-domain group delay tau_g(f_IF,nom) via +/- df perturbation."""
    if not stages:
        return 0.0
    df = min(max(1e3, 1e-4 * float(f_nom_hz)), 0.1 * float(f_nom_hz))
    f_loc = np.array([float(f_nom_hz) - df, float(f_nom_hz), float(f_nom_hz) + df], dtype=float)
    gl_loc = gamma_l_fn(f_loc)
    ev_loc = evaluate_linear_segment(
        stages,
        f_loc,
        gamma_s=gamma_s,
        gamma_l=gl_loc,
        z0_ohm=z0_ohm,
        temp_c=temp_c,
        conservatism=conservatism,
    )
    return float(ev_loc.group_delay_s[1])


def _resolve_t_phys(stage: RFNode, temp_c: float | None) -> float:
    """Resolve physical temperature (K) for passive or mixer thermal noise."""
    if stage.t_phys_k is not None:
        return float(stage.t_phys_k)
    if temp_c is not None:
        return float(temp_c) + 273.15
    return T0_K


def _interp_nf_table_db(pairs: list[tuple[float, float]], freqs_hz: np.ndarray) -> np.ndarray:
    """Interpolate NF(f) strictly in linear noise-factor F = 10**(NF/10), returning dB."""
    sorted_pairs = sorted(pairs, key=lambda x: x[0])
    fp = np.array([p[0] for p in sorted_pairs], dtype=float)
    f_lin_pts = np.array([10.0 ** (float(p[1]) / 10.0) for p in sorted_pairs], dtype=float)
    f_lin = np.interp(freqs_hz, fp, f_lin_pts)
    return 10.0 * np.log10(np.maximum(f_lin, 1.0))


def _interp_power_table_w(pairs: list[tuple[float, float]], freqs_hz: np.ndarray) -> np.ndarray:
    """Interpolate IIP3/P1dB(f) strictly in linear Watts (never dBm)."""
    sorted_pairs = sorted(pairs, key=lambda x: x[0])
    fp = np.array([p[0] for p in sorted_pairs], dtype=float)
    w_pts = np.array([float(dbm_to_w(float(p[1]))) for p in sorted_pairs], dtype=float)
    return np.maximum(np.interp(freqs_hz, fp, w_pts), 1e-30)


def _nf_source_comparison(
    freqs_hz: np.ndarray, gamma_s: np.ndarray, sample_index: int, z_ref_ohm: float,
    expected_gamma: float, basis: str, evidence_span_hz: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Describe the same limiting sample that triggered an existing NF warning."""
    presented = gamma_s.ravel()[sample_index]
    if not np.isfinite(presented):
        return {}
    return {"nf_source_comparison": {
        "sample_index": sample_index % freqs_hz.size,
        "local_freq_hz": float(freqs_hz[sample_index % freqs_hz.size]),
        "presented_gamma_real": float(presented.real),
        "presented_gamma_imag": float(presented.imag),
        "expected_gamma": float(expected_gamma),
        "delta_gamma": float(abs(presented - expected_gamma)),
        "z_ref_ohm": z_ref_ohm,
        "tolerance": 0.05,
        "basis": basis,
        "evidence_span_hz": evidence_span_hz,
    }}


def _reflection_at_reference(gamma: np.ndarray | complex, old_z0: float, new_z0: float) -> np.ndarray:
    """Express a physical impedance with a different real wave reference."""
    g = np.asarray(gamma, dtype=complex)
    delta = (old_z0 - new_z0) / (old_z0 + new_z0)
    return (g + delta) / (1.0 + delta * g)


def _noise_factor(f_min_db, rn_ohm, gamma_opt, gamma_s, evidence_z0, solver_z0):
    gamma_s = _reflection_at_reference(gamma_s, solver_z0, evidence_z0)
    denom = (1.0 - np.abs(gamma_s) ** 2) * np.abs(1.0 + gamma_opt) ** 2
    return 10.0 ** (f_min_db / 10.0) + (
        (4.0 * rn_ohm / evidence_z0) * np.abs(gamma_s - gamma_opt) ** 2
        / np.maximum(denom, 1e-30)
    )


def _stage_noise_temp(
    stage: RFNode,
    freqs_hz: np.ndarray,
    g_a_k: np.ndarray,
    gamma_s_k: np.ndarray,
    z0_k: float,
    temp_c: float | None,
    conservatism: ConservatismConfig | None = None,
    bank_branch_ids: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[AuditWarning]]:
    """Compute single-stage input-referred excess noise temperature T_e,k (Kelvin).

    docs/SPEC.md §5.4 & Pozar Eq. 12.23:
    - Passive (or bypassed active): F = 1 + (1/G_A - 1) * (T_phys / T0),
      i.e. T_e = T_phys * (1/G_A - 1).
    - EVB measured NF(f) CSV table (`nf_vs_freq_hz`) interpolated in linear F domain;
      checks `nf_table_source_condition` ("matched_50ohm", "custom" against
      `Gamma_meas = (Z_meas - Z0) / (Z_meas + Z0)`, or "unknown").
    - Active with full noise parameters (F_min, Gamma_opt, R_n in SI Ohms):
      F = F_min + 4*(R_n/Z0)*|Gamma_S - Gamma_opt|^2 / ((1 - |Gamma_S|^2)*|1 + Gamma_opt|^2).
    - Active with scalar 50-Ohm NF: emits ACTIVE_MISMATCH_NF_UNCERTAINTY when |Gamma_S| > 0.05
      and adds optional ConservatismConfig.active_mismatch_nf_penalty_db.
    """
    warnings: list[AuditWarning] = []

    if isinstance(stage, SwitchedBank) and _has_active_bank_branch(stage):
        return _active_bank_noise_temp(
            stage, freqs_hz, g_a_k, gamma_s_k, z0_k, temp_c, conservatism, bank_branch_ids,
        )

    if stage.is_passive or stage.bypassed:
        t_phys = _resolve_t_phys(stage, temp_c)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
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
    mismatch_penalty_db = (
        float(conservatism.active_mismatch_nf_penalty_db)
        if conservatism is not None
        else 0.0
    )

    # 0. EVB measured NF vs frequency table (takes precedence over synthetic constant NF)
    if stage.nf_vs_freq_hz:
        sorted_nf = sorted(stage.nf_vs_freq_hz, key=lambda x: x[0])
        nf_f_lo, nf_f_hi = float(sorted_nf[0][0]), float(sorted_nf[-1][0])
        if np.any(freqs_hz < nf_f_lo) or np.any(freqs_hz > nf_f_hi):
            warnings.append(
                AuditWarning(
                    code="OOB_TABLE_EXTRAPOLATED",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage.id,
                    message=(
                        f"Stage '{stage.id}' nf_vs_freq_hz table [{nf_f_lo:.3e}, {nf_f_hi:.3e}] Hz "
                        f"extrapolated for [{float(np.min(freqs_hz)):.3e}, {float(np.max(freqs_hz)):.3e}] Hz."
                    ),
                    details={"table": "nf_vs_freq_hz", "data_f_min_hz": nf_f_lo, "data_f_max_hz": nf_f_hi},
                )
            )
        src_cond = getattr(stage, "nf_table_source_condition", None)
        src_z0 = getattr(stage, "nf_table_source_z0_ohm", None)
        if src_cond == "unknown":
            warnings.append(
                AuditWarning(
                    code="BENCH_NF_SOURCE_UNKNOWN",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage.id,
                    message=(
                        f"Active stage '{stage.id}' bench NF table has unknown measurement source impedance "
                        "conditions; dependent noise metrics are provisional."
                    ),
                    details={"source_condition": "unknown"},
                )
            )
        elif src_cond == "custom" and src_z0 is not None:
            gamma_meas = (float(src_z0) - z0_k) / (float(src_z0) + z0_k)
            delta_g = np.abs(gamma_s_k - gamma_meas)
            if np.any(delta_g > 0.05):
                worst = int(np.argmax(delta_g))
                worst_idx = worst % freqs_hz.size
                warnings.append(
                    AuditWarning(
                        code="ACTIVE_MISMATCH_NF_UNCERTAINTY",
                        severity=WarningSeverity.WARNING,
                        stage_id=stage.id,
                        freq_hz=float(freqs_hz[worst_idx]),
                        message=(
                            f"Active stage '{stage.id}' bench NF table ({float(src_z0):.1f}-Ohm source) evaluated under "
                            f"mismatched source |Gamma_S - Gamma_meas|={float(np.max(delta_g)):.3f} > 0.05."
                        ),
                        details={
                            "max_abs_gamma_delta": float(np.max(delta_g)),
                            "source_condition": "custom",
                            "source_impedance_ohm": float(src_z0),
                            **_nf_source_comparison(freqs_hz, gamma_s_k, worst, z0_k, gamma_meas, "NF table", (nf_f_lo, nf_f_hi)),
                        },
                    )
                )
        elif (src_cond is None or src_cond == "matched_50ohm") and np.any(np.abs(gamma_s_k) > 0.05):
            worst = int(np.argmax(np.abs(gamma_s_k)))
            worst_idx = worst % freqs_hz.size
            warnings.append(
                AuditWarning(
                    code="ACTIVE_MISMATCH_NF_UNCERTAINTY",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage.id,
                    freq_hz=float(freqs_hz[worst_idx]),
                    message=(
                        f"Active stage '{stage.id}' bench NF table (50-Ohm matched source) evaluated under "
                        f"mismatched source |Gamma_S|={float(np.max(np.abs(gamma_s_k))):.3f} > 0.05."
                    ),
                    details={"max_abs_gamma_s": float(np.max(np.abs(gamma_s_k))), "source_condition": src_cond or "matched_50ohm",
                             **_nf_source_comparison(freqs_hz, gamma_s_k, worst, z0_k, 0.0, "Matched NF table", (nf_f_lo, nf_f_hi))},
                )
            )
        nf_base_db = _interp_nf_table_db(stage.nf_vs_freq_hz, freqs_hz)
        nf_eff_db = np.maximum(0.0, nf_base_db + delta_nf_db + mismatch_penalty_db)
        f_lin = 10.0 ** (nf_eff_db / 10.0)
        t_e = np.where(np.isnan(g_a_k), np.nan, T0_K * (f_lin - 1.0))
        return t_e, warnings

    # 1. Inline Touchstone noise parameters
    if (
        stage.s_params is not None
        and stage.s_params.f_min_db is not None
        and stage.s_params.gamma_opt is not None
        and stage.s_params.rn_ohm is not None
    ):
        raw_f = stage.s_params.freqs_hz
        if np.any(freqs_hz < raw_f[0]) or np.any(freqs_hz > raw_f[-1]):
            warnings.append(
                AuditWarning(
                    code="OOB_NOISE_PARAM_EXTRAPOLATED",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage.id,
                    message=(
                        f"Stage '{stage.id}' Touchstone noise block [{float(raw_f[0]):.3e}, {float(raw_f[-1]):.3e}] Hz "
                        f"extrapolated for [{float(np.min(freqs_hz)):.3e}, {float(np.max(freqs_hz)):.3e}] Hz."
                    ),
                    details={"domain": "noise", "data_f_min_hz": float(raw_f[0]), "data_f_max_hz": float(raw_f[-1])},
                )
            )
        fmin_db = np.interp(freqs_hz, raw_f, stage.s_params.f_min_db) + delta_nf_db
        rn_ohm = np.interp(freqs_hz, raw_f, stage.s_params.rn_ohm)
        gopt_re = np.interp(freqs_hz, raw_f, np.real(stage.s_params.gamma_opt))
        gopt_im = np.interp(freqs_hz, raw_f, np.imag(stage.s_params.gamma_opt))
        gamma_opt = gopt_re + 1j * gopt_im
        f_lin = _noise_factor(fmin_db, rn_ohm, gamma_opt, gamma_s_k, stage.s_params.z0_ohm, z0_k)
        t_e = np.where(np.isnan(g_a_k), np.nan, T0_K * (f_lin - 1.0))
        return t_e, warnings

    # 2. File-backed Touchstone .s2p noise parameters (audited SI Ohms)
    if stage.s2p_path is not None:
        noise_tuple = _load_touchstone_noise_with_reference(stage.s2p_path)
        if noise_tuple is not None:
            raw_f, raw_fmin_db, raw_gopt, raw_rn_ohm, _, evidence_z0 = noise_tuple
            if np.any(freqs_hz < raw_f[0]) or np.any(freqs_hz > raw_f[-1]):
                warnings.append(
                    AuditWarning(
                        code="OOB_NOISE_PARAM_EXTRAPOLATED",
                        severity=WarningSeverity.WARNING,
                        stage_id=stage.id,
                        message=(
                            f"Stage '{stage.id}' Touchstone noise block [{float(raw_f[0]):.3e}, {float(raw_f[-1]):.3e}] Hz "
                            f"extrapolated for [{float(np.min(freqs_hz)):.3e}, {float(np.max(freqs_hz)):.3e}] Hz."
                        ),
                        details={"domain": "noise", "data_f_min_hz": float(raw_f[0]), "data_f_max_hz": float(raw_f[-1])},
                    )
                )
            is_synthetic = bool(np.all(raw_rn_ohm == 0.0) and np.all(np.abs(raw_gopt) == 0.0))
            extra_db = mismatch_penalty_db if is_synthetic else 0.0
            fmin_db = np.interp(freqs_hz, raw_f, raw_fmin_db) + delta_nf_db + extra_db
            rn_ohm = np.interp(freqs_hz, raw_f, raw_rn_ohm)
            gopt_re = np.interp(freqs_hz, raw_f, np.real(raw_gopt))
            gopt_im = np.interp(freqs_hz, raw_f, np.imag(raw_gopt))
            gamma_opt = gopt_re + 1j * gopt_im
            f_lin = _noise_factor(fmin_db, rn_ohm, gamma_opt, gamma_s_k, evidence_z0, z0_k)
            t_e = np.where(np.isnan(g_a_k), np.nan, T0_K * (f_lin - 1.0))
            if is_synthetic and np.any(np.abs(gamma_s_k) > 0.05):
                worst = int(np.argmax(np.abs(gamma_s_k)))
                worst_idx = worst % freqs_hz.size
                warnings.append(
                    AuditWarning(
                        code="ACTIVE_MISMATCH_NF_UNCERTAINTY",
                        severity=WarningSeverity.WARNING,
                        stage_id=stage.id,
                        freq_hz=float(freqs_hz[worst_idx]),
                        message=(
                            f"Active stage '{stage.id}' uses synthetic constant-NF noise block "
                            f"(Gamma_opt=0, Rn=0) under |Gamma_S|={float(np.max(np.abs(gamma_s_k))):.3f} > 0.05."
                        ),
                        details=_nf_source_comparison(freqs_hz, gamma_s_k, worst, z0_k, 0.0, "Constant-NF Touchstone block", (float(raw_f[0]), float(raw_f[-1]))),
                    )
                )
            return t_e, warnings

    # 3. Scalar LNA full noise fields
    if stage.f_min_db is not None and stage.gamma_opt is not None and stage.rn_ohm is not None:
        f_lin = _noise_factor(
            stage.f_min_db + delta_nf_db, stage.rn_ohm, stage.gamma_opt, gamma_s_k, stage.z0_ohm, z0_k,
        )
        t_e = np.where(np.isnan(g_a_k), np.nan, T0_K * (f_lin - 1.0))
        return t_e, warnings

    # 4. Scalar 50-Ohm NF fallback
    if np.any(np.abs(gamma_s_k) > 0.05):
        worst = int(np.argmax(np.abs(gamma_s_k)))
        worst_idx = worst % freqs_hz.size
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
                details={"max_abs_gamma_s": float(np.max(np.abs(gamma_s_k))),
                         **_nf_source_comparison(freqs_hz, gamma_s_k, worst, z0_k, 0.0, "Matched scalar NF")},
            )
        )

    nf_eff_db = max(0.0, stage.nf_db + delta_nf_db + mismatch_penalty_db)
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
    freqs_in_hz: np.ndarray | None = None,
) -> tuple[float | np.ndarray, list[AuditWarning]]:
    """Compute intrinsic signal-referred excess noise temperature T_mix,equiv (Eq #4).

    docs/SPEC.md §5.4:
        SSB: T_mix,equiv = alpha_temp * T0 * (F_mix,SSB - 1 - 1/R_IRM)
        DSB: T_mix,equiv = alpha_temp * T0 * (1 + 1/R_IRM) * (F_mix,DSB - 1)
    Supports optional EVB measured ``nf_vs_freq_hz`` evaluated on the mixer's physical
    input frequency coordinate ``freqs_in_hz``.
    Emits CRITICAL MIXER_NF_SPEC_INCONSISTENT and returns NaN if T_mix,equiv < 0.
    """
    warnings: list[AuditWarning] = []
    r_irm = 10.0 ** (mixer.r_irm_db / 10.0)
    t_phys_m = _resolve_t_phys(mixer, temp_c)
    alpha_temp = (t_phys_m / T0_K) if mixer.is_passive else 1.0

    delta_nf = 0.0 if (mixer.is_passive or temp_c is None) else mixer.nf_tempco_db_per_c * (temp_c - T_REF_C)

    if mixer.nf_vs_freq_hz and freqs_in_hz is not None:
        sorted_nf = sorted(mixer.nf_vs_freq_hz, key=lambda x: x[0])
        nf_f_lo, nf_f_hi = float(sorted_nf[0][0]), float(sorted_nf[-1][0])
        if np.any(freqs_in_hz < nf_f_lo) or np.any(freqs_in_hz > nf_f_hi):
            warnings.append(
                AuditWarning(
                    code="OOB_TABLE_EXTRAPOLATED",
                    severity=WarningSeverity.WARNING,
                    stage_id=mixer.id,
                    message=(
                        f"Mixer '{mixer.id}' nf_vs_freq_hz table [{nf_f_lo:.3e}, {nf_f_hi:.3e}] Hz "
                        f"extrapolated for [{float(np.min(freqs_in_hz)):.3e}, {float(np.max(freqs_in_hz)):.3e}] Hz."
                    ),
                    details={"table": "nf_vs_freq_hz", "data_f_min_hz": nf_f_lo, "data_f_max_hz": nf_f_hi},
                )
            )
        nf_base_db = _interp_nf_table_db(mixer.nf_vs_freq_hz, freqs_in_hz)
        f_mix = 10.0 ** (np.maximum(0.0, nf_base_db + delta_nf) / 10.0)
        if mixer.nf_spec_type == "ssb":
            t_mix_raw = alpha_temp * T0_K * (f_mix - 1.0 - 1.0 / r_irm)
        else:
            t_mix_raw = alpha_temp * T0_K * (1.0 + 1.0 / r_irm) * (f_mix - 1.0)
        bad = t_mix_raw < -1e-9
        if np.any(bad):
            worst_idx = int(np.argmin(t_mix_raw))
            warnings.append(
                AuditWarning(
                    code="MIXER_NF_SPEC_INCONSISTENT",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=mixer.id,
                    freq_hz=float(freqs_in_hz[worst_idx]),
                    message=(
                        f"Mixer '{mixer.id}' ({mixer.nf_spec_type.upper()} EVB NF={float(nf_base_db[worst_idx]):.2f} dB, "
                        f"R_IRM={mixer.r_irm_db:.2f} dB) implies non-physical negative intrinsic noise "
                        f"T_mix,equiv={float(t_mix_raw[worst_idx]):.2f} K < 0."
                    ),
                    details={"t_mix_equiv_k": float(t_mix_raw[worst_idx])},
                )
            )
            return np.where(bad, np.nan, np.maximum(0.0, t_mix_raw)), warnings
        return np.maximum(0.0, t_mix_raw), warnings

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


def _mixer_noise_on_image(
    mixer: Mixer, temp_c: float | None, freqs: np.ndarray, valid: np.ndarray,
) -> tuple[np.ndarray, list[AuditWarning]]:
    result = np.zeros(freqs.shape)
    if not np.any(valid):
        return result, []
    noise, warnings = _mixer_equiv_noise_temp(mixer, temp_c, freqs_in_hz=freqs[valid])
    result[valid] = noise
    return result, warnings


def _dedup_warnings(warnings: Sequence[AuditWarning]) -> list[AuditWarning]:
    """Deduplicate AuditWarnings while preserving order and local frequency provenance."""
    seen: set[tuple[str, str | None, float | None, str]] = set()
    out: list[AuditWarning] = []
    for w in warnings:
        sig = (w.code, w.stage_id, w.freq_hz, w.message)
        if sig not in seen:
            seen.add(sig)
            out.append(w)
    return out


def _eval_masked_image_segment(
    stages: Sequence[RFNode],
    freqs_leaf: np.ndarray,
    valid_mask: np.ndarray,
    *,
    gamma_s: complex | np.ndarray,
    gamma_l: complex | np.ndarray,
    p_avail_s_w: float | np.ndarray,
    z0_ohm: float = 50.0,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
    leading_batch_shape: tuple[int, ...] = (),
    bank_branch_overrides: Mapping[str, Sequence[str]] | None = None,
) -> SegmentEvalResult:
    """Evaluate an image-branch segment strictly on physically valid (> 0 Hz) frequencies.

    Never evaluates placeholder frequencies for unavailable/non-positive image mappings,
    eliminating spurious oscillation hazards or OOB warnings on unused entries.
    """
    n_freq = freqs_leaf.size
    if np.all(valid_mask):
        return evaluate_linear_segment(
            stages,
            freqs_leaf,
            gamma_s=gamma_s,
            gamma_l=gamma_l,
            p_avail_s_w=p_avail_s_w,
            z0_ohm=z0_ohm,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=bank_branch_overrides,
        )

    m_stages = len(stages)
    z_ref_stage = np.empty((m_stages,), dtype=float)
    z_curr = float(z0_ohm)
    for idx, st in enumerate(stages):
        z_ref_stage[idx] = z_curr
        if isinstance(st, Balun) and not st.bypassed:
            z_curr *= st.impedance_ratio_nz
    z_ref_load = z_curr

    if not np.any(valid_mask):
        batch_shape = (*leading_batch_shape, n_freq)
        return SegmentEvalResult(
            freqs_hz=freqs_leaf,
            stage_ids=[st.id for st in stages],
            s_stages=np.zeros((m_stages, *batch_shape, 2, 2), dtype=np.complex128),
            s_casc=np.zeros((*batch_shape, 2, 2), dtype=np.complex128),
            gamma_s_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            gamma_out_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            gamma_l_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            gamma_in_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            g_a_stage=np.ones((m_stages, *batch_shape), dtype=float),
            g_a_tot=np.ones(batch_shape, dtype=float),
            a_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            b_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            a_load=np.zeros(batch_shape, dtype=np.complex128),
            b_load=np.zeros(batch_shape, dtype=np.complex128),
            p_inc_stage=np.zeros((m_stages, *batch_shape), dtype=float),
            p_del_stage=np.zeros((m_stages, *batch_shape), dtype=float),
            p_del_load=np.zeros(batch_shape, dtype=float),
            g_t_cum_to_stage=np.zeros((m_stages, *batch_shape), dtype=float),
            g_t_tot=np.zeros(batch_shape, dtype=float),
            z_ref_stage=z_ref_stage,
            z_ref_load=z_ref_load,
            v_port_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            i_port_stage=np.zeros((m_stages, *batch_shape), dtype=np.complex128),
            v_port_load=np.zeros(batch_shape, dtype=np.complex128),
            i_port_load=np.zeros(batch_shape, dtype=np.complex128),
            group_delay_s=np.zeros(batch_shape, dtype=float),
            rollett_k_min={},
            mu_min={},
            oscillation_hazard_mask=np.zeros(batch_shape, dtype=bool),
            warnings=[],
            extrapolated_mask=np.zeros((n_freq,), dtype=bool),
            extrapolated_stages={},
        )

    # Partially valid: evaluate strictly on valid_mask entries and scatter back
    freqs_v = freqs_leaf[valid_mask]
    gs_arr = np.asarray(gamma_s, dtype=np.complex128)
    gs_v: complex | np.ndarray = gs_arr[..., valid_mask] if (gs_arr.ndim >= 1 and gs_arr.shape[-1] == n_freq) else gamma_s
    gl_arr = np.asarray(gamma_l, dtype=np.complex128)
    gl_v: complex | np.ndarray = gl_arr[..., valid_mask] if (gl_arr.ndim >= 1 and gl_arr.shape[-1] == n_freq) else gamma_l
    pa_arr = np.asarray(p_avail_s_w, dtype=float)
    pa_v: float | np.ndarray = pa_arr[..., valid_mask] if (pa_arr.ndim >= 1 and pa_arr.shape[-1] == n_freq) else p_avail_s_w
    sliced_overrides: dict[str, list[str]] | None = None
    if bank_branch_overrides is not None:
        sliced_overrides = {
            k: [v[i] for i, ok in enumerate(valid_mask) if ok]
            for k, v in bank_branch_overrides.items()
        }

    seg_v = evaluate_linear_segment(
        stages,
        freqs_v,
        gamma_s=gs_v,
        gamma_l=gl_v,
        p_avail_s_w=pa_v,
        z0_ohm=z0_ohm,
        temp_c=temp_c,
        conservatism=conservatism,
        bank_branch_overrides=sliced_overrides,
    )
    lead_shape = seg_v.g_a_tot.shape[:-1]
    batch_shape = (*lead_shape, n_freq)

    def _scatter(sub: np.ndarray, fill: float | complex | bool, dtype: Any) -> np.ndarray:
        out = np.full((*sub.shape[:-1], n_freq), fill, dtype=dtype)
        out[..., valid_mask] = sub
        return out

    s_stages_full = np.zeros((m_stages, *batch_shape, 2, 2), dtype=np.complex128)
    s_stages_full[..., valid_mask, :, :] = seg_v.s_stages
    s_casc_full = np.zeros((*batch_shape, 2, 2), dtype=np.complex128)
    s_casc_full[..., valid_mask, :, :] = seg_v.s_casc

    return SegmentEvalResult(
        freqs_hz=freqs_leaf,
        stage_ids=seg_v.stage_ids,
        s_stages=s_stages_full,
        s_casc=s_casc_full,
        gamma_s_stage=_scatter(seg_v.gamma_s_stage, 0.0 + 0.0j, np.complex128),
        gamma_out_stage=_scatter(seg_v.gamma_out_stage, 0.0 + 0.0j, np.complex128),
        gamma_l_stage=_scatter(seg_v.gamma_l_stage, 0.0 + 0.0j, np.complex128),
        gamma_in_stage=_scatter(seg_v.gamma_in_stage, 0.0 + 0.0j, np.complex128),
        g_a_stage=_scatter(seg_v.g_a_stage, 1.0, float),
        g_a_tot=_scatter(seg_v.g_a_tot, 1.0, float),
        a_stage=_scatter(seg_v.a_stage, 0.0 + 0.0j, np.complex128),
        b_stage=_scatter(seg_v.b_stage, 0.0 + 0.0j, np.complex128),
        a_load=_scatter(seg_v.a_load, 0.0 + 0.0j, np.complex128),
        b_load=_scatter(seg_v.b_load, 0.0 + 0.0j, np.complex128),
        p_inc_stage=_scatter(seg_v.p_inc_stage, 0.0, float),
        p_del_stage=_scatter(seg_v.p_del_stage, 0.0, float),
        p_del_load=_scatter(seg_v.p_del_load, 0.0, float),
        g_t_cum_to_stage=_scatter(seg_v.g_t_cum_to_stage, 0.0, float),
        g_t_tot=_scatter(seg_v.g_t_tot, 0.0, float),
        z_ref_stage=seg_v.z_ref_stage,
        z_ref_load=seg_v.z_ref_load,
        v_port_stage=_scatter(seg_v.v_port_stage, 0.0 + 0.0j, np.complex128),
        i_port_stage=_scatter(seg_v.i_port_stage, 0.0 + 0.0j, np.complex128),
        v_port_load=_scatter(seg_v.v_port_load, 0.0 + 0.0j, np.complex128),
        i_port_load=_scatter(seg_v.i_port_load, 0.0 + 0.0j, np.complex128),
        group_delay_s=_scatter(seg_v.group_delay_s, 0.0, float),
        rollett_k_min=seg_v.rollett_k_min,
        mu_min=seg_v.mu_min,
        oscillation_hazard_mask=_scatter(seg_v.oscillation_hazard_mask, False, bool),
        warnings=seg_v.warnings,
        raw_rollett_k_min=seg_v.raw_rollett_k_min,
        raw_mu_min=seg_v.raw_mu_min,
        extrapolated_mask=(
            _scatter(seg_v.extrapolated_mask, False, bool)
            if seg_v.extrapolated_mask is not None
            else np.zeros((n_freq,), dtype=bool)
        ),
        extrapolated_stages=dict(seg_v.extrapolated_stages),
        bank_branch_overrides=bank_branch_overrides or {},
    )


def _advance_noise(
    incoming: np.ndarray, gain: np.ndarray, input_noise: np.ndarray, stage: RFNode, temp_c: float | None,
) -> np.ndarray:
    if stage.is_passive or stage.bypassed:
        received = np.multiply(incoming, gain, out=np.zeros_like(gain), where=gain != 0)
        physical = _resolve_t_phys(stage, temp_c)
        if not _has_active_bank_branch(stage):
            return received + (1.0 - gain) * physical
        # A switched bank with active branches has a separately solved intrinsic temperature.
        added = np.multiply(input_noise, gain, out=np.full_like(gain, physical), where=gain != 0)
        return received + added
    return (incoming + input_noise) * gain


def _active_bank_noise_temp(
    bank: SwitchedBank,
    freqs_hz: np.ndarray,
    gain: np.ndarray,
    gamma_s: np.ndarray,
    z0_ohm: float,
    temp_c: float | None,
    conservatism: ConservatismConfig | None,
    branch_ids: Sequence[str] | None,
) -> tuple[np.ndarray, list[AuditWarning]]:
    ids = np.asarray(branch_ids if branch_ids is not None else [
        bank.select_branch_for_freq(float(freq)).branch_id for freq in freqs_hz
    ])
    result = np.full_like(gain, np.nan)
    warnings: list[AuditWarning] = []
    # An externally supplied bank response or simultaneously connected active paths
    # need an associated noise model at their shared boundary.
    unsupported = bool(bank.s_params is not None or bank.s2p_path is not None or bank.state_s2p_paths)
    if branch_ids is None and bank.recombine_adjacent and bank.active_branch_id is None:
        for crossover in bank.crossover_frequencies_hz():
            unsupported = unsupported or bool(np.any(
                np.abs(freqs_hz - crossover) <= bank.crossover_guard_frac * crossover
            ))
    if unsupported:
        return result, [AuditWarning(
            code="ACTIVE_BANK_NOISE_UNAVAILABLE", severity=WarningSeverity.WARNING, stage_id=bank.id,
            message="Active bank noise needs a single selected, modeled branch with known port references.",
        )]

    for branch in bank.branches:
        selected = ids == branch.branch_id
        if not np.any(selected):
            continue
        local_freqs = freqs_hz[selected]
        knots = np.unique(local_freqs)
        switch = DSA(
            id=f"{bank.id}:switch",
            s_params=InlineSParams(
                freqs_hz=knots, s=_scalar_passive_sparams(
                    knots.size, loss_db=bank.switch_loss_db, vswr=bank.switch_vswr,
                ),
                z0_ohm=z0_ohm,
            ),
            t_phys_k=bank.t_phys_k,
        )
        path = [switch, *branch.stages, switch]
        if bank.c_junc_f:
            capacitance = DSA(
                id=f"{bank.id}:junction",
                s_params=InlineSParams(
                    freqs_hz=knots, s=_shunt_capacitance_sparams(knots, bank.c_junc_f, z0_ohm),
                    z0_ohm=z0_ohm,
                ),
                t_phys_k=bank.t_phys_k,
            )
            path = [capacitance, *path, capacitance]
        segment = evaluate_linear_segment(
            path, local_freqs, gamma_s=gamma_s[..., selected], z0_ohm=z0_ohm,
            temp_c=temp_c, conservatism=conservatism, calculate_group_delay=False,
        )
        warnings.extend(segment.warnings)
        noise, local_gain, local_warnings = _eval_segment_noise_temps(
            path, local_freqs, segment, gain[..., selected].shape, temp_c, conservatism=conservatism,
        )
        warnings.extend(local_warnings)
        output, _ = _propagate_segment_noise(np.zeros_like(segment.g_a_tot), local_gain, noise, path, temp_c)
        effective_gain = gain[..., selected]
        consistent = np.isclose(segment.g_a_tot, effective_gain, rtol=1e-6, atol=1e-15)
        with np.errstate(divide="ignore", invalid="ignore"):
            result[..., selected] = np.where(consistent, output / effective_gain, np.nan)
        if np.any(~consistent & np.isfinite(effective_gain)):
            warnings.append(AuditWarning(
                code="ACTIVE_BANK_NOISE_UNAVAILABLE", severity=WarningSeverity.WARNING, stage_id=bank.id,
                message="The modeled active bank path cannot account for the composite response at some samples.",
            ))
    return result, warnings


def _propagate_segment_noise(
    t_in_k: np.ndarray,
    g_a_stage: np.ndarray,
    t_e_stage: np.ndarray,
    stages: Sequence[RFNode],
    temp_c: float | None,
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
        t_curr = _advance_noise(t_curr, g_a_stage[k], t_e_stage[k], stages[k], temp_c)
        g_pre_curr = g_pre_curr * g_a_stage[k]
    return t_curr, g_a_pre


def _eval_segment_noise_temps(
    stages: Sequence[RFNode],
    freqs_hz: np.ndarray,
    seg_res: SegmentEvalResult,
    batch_shape: tuple[int, ...],
    temp_c: float | None,
    *,
    collect_warnings: bool = True,
    conservatism: ConservatismConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, list[AuditWarning]]:
    """Compute per-stage (T_e, G_A) arrays broadcast to ``batch_shape``."""
    n_st = len(stages)
    warnings: list[AuditWarning] = []
    if n_st == 0:
        return np.empty((0, *batch_shape), dtype=float), np.empty((0, *batch_shape), dtype=float), warnings

    t_e_arr = np.empty((n_st, *batch_shape), dtype=float)
    for k, st in enumerate(stages):
        te_k, w_k = _stage_noise_temp(
            st,
            freqs_hz,
            np.broadcast_to(seg_res.g_a_stage[k], batch_shape),
            np.broadcast_to(seg_res.gamma_s_stage[k], batch_shape),
            float(seg_res.z_ref_stage[k]),
            temp_c,
            conservatism=conservatism,
            bank_branch_ids=seg_res.bank_branch_overrides.get(st.id),
        )
        t_e_arr[k] = te_k
        if collect_warnings:
            warnings.extend(w_k)
    g_a_arr = np.broadcast_to(seg_res.g_a_stage, (n_st, *batch_shape))
    return t_e_arr, g_a_arr, warnings


def _stitch_mixer_phase_and_delay(
    h_up: np.ndarray,
    tau_up_s: np.ndarray,
    mixer: Mixer,
    freqs_if_hz: np.ndarray,
    s21_m_sq: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply docs/SPEC.md §5.3 high-side LO complex phase conjugation and positive additive delay."""
    mag_m = math.sqrt(max(s21_m_sq, 0.0))
    tau_m = float(mixer.group_delay_s)
    phi_m_const = -2.0 * np.pi * freqs_if_hz * tau_m

    if mixer.mixing_mode == "diff" and mixer.lo_side == "high":
        # High-side LO spectral inversion: phi_IF = phi_LO - phi_RF(f_LO - f_IF) + phi_mix
        h_out = np.conj(h_up) * mag_m * np.exp(1j * (mixer.lo_phase_rad + phi_m_const))
    elif mixer.mixing_mode == "diff":
        # Low-side non-inverting: phi_IF = phi_RF - phi_LO + phi_mix
        h_out = h_up * mag_m * np.exp(1j * (-mixer.lo_phase_rad + phi_m_const))
    else:
        # Sum up-conversion non-inverting: phi_IF = phi_RF + phi_LO + phi_mix
        h_out = h_up * mag_m * np.exp(1j * (mixer.lo_phase_rad + phi_m_const))

    tau_out = tau_up_s + tau_m
    return h_out, tau_out


def _compute_linearity_cascade(
    stages: list[RFNode],
    s11_stage: np.ndarray,
    gamma_in_stage: np.ndarray,
    g_t_cum_to_stage: np.ndarray,
    stage_freqs_hz: Sequence[np.ndarray] | np.ndarray,
    linearity_mode: Literal["coherent", "incoherent"],
    *,
    invalid_mask: np.ndarray | None = None,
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

    docs/SPEC.md §5.5:
        IIP3_del,k = IIP3_50,k * (1 - |S11,k|^2)
        IIP2_del,k = IIP2_50,k * (1 - |S11,k|^2)
        r3,k = G_T^(0..k-1) / IIP3_del,k,   r2,k = G_T^(0..k-1) / IIP2_del,k
        1/IIP3_coh   = sum(r3,k),            1/IIP3_incoh = sqrt(sum(r3,k^2))
        1/sqrt(IIP2_coh) = sum(sqrt(r2,k)),  1/IIP2_incoh = sum(r2,k)

    Evaluates EVB ``iip3_vs_freq_hz`` tables strictly on each stage's physical
    frequency coordinate (RF vs. IF1 vs. IF2), and returns NaN (never +inf) on
    oscillation-hazard, non-finite, or zero-denominator points.
    """
    m = len(stages)
    batch_shape = s11_stage.shape[1:]
    r3 = np.zeros((m, *batch_shape), dtype=float)
    r2 = np.zeros((m, *batch_shape), dtype=float)
    warnings: list[AuditWarning] = []

    inv_mask = (
        np.broadcast_to(np.asarray(invalid_mask, dtype=bool), batch_shape)
        if invalid_mask is not None
        else np.zeros(batch_shape, dtype=bool)
    )

    if isinstance(stage_freqs_hz, np.ndarray):
        per_stage_freqs = [stage_freqs_hz] * m
    else:
        per_stage_freqs = list(stage_freqs_hz)

    for k, stage in enumerate(stages):
        if stage.bypassed:
            continue
        f_stage = per_stage_freqs[k]
        iip3_dbm = getattr(stage, "iip3_dbm", None)
        iip2_dbm = getattr(stage, "iip2_dbm", None)
        is_nonlinear = (
            (not stage.is_passive)
            or (iip3_dbm is not None)
            or (iip2_dbm is not None)
            or bool(stage.iip3_vs_freq_hz)
        )
        if is_nonlinear and np.any(np.abs(gamma_in_stage[k]) > 0.5):
            worst_idx = int(np.argmax(np.abs(gamma_in_stage[k]))) % f_stage.size
            warnings.append(
                AuditWarning(
                    code="HIGH_VSWR_LINEARITY_UNCERTAINTY",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage.id,
                    freq_hz=float(f_stage[worst_idx]),
                    message=(
                        f"Stage '{stage.id}' has reactive input mismatch "
                        f"|Gamma_in|={float(np.max(np.abs(gamma_in_stage[k]))):.3f} > 0.5; "
                        "referred IIP3/IIP2 carries high-VSWR uncertainty."
                    ),
                    details={"max_abs_gamma_in": float(np.max(np.abs(gamma_in_stage[k])))},
                )
            )

        one_minus_s11_sq = 1.0 - np.abs(s11_stage[k]) ** 2
        mismatch_50 = np.where(one_minus_s11_sq > 0.0, one_minus_s11_sq, np.nan)
        gt_k = np.where(inv_mask, np.nan, g_t_cum_to_stage[k])

        if stage.iip3_vs_freq_hz:
            sorted_i3 = sorted(stage.iip3_vs_freq_hz, key=lambda x: x[0])
            i3_lo, i3_hi = float(sorted_i3[0][0]), float(sorted_i3[-1][0])
            if np.any(f_stage < i3_lo) or np.any(f_stage > i3_hi):
                warnings.append(
                    AuditWarning(
                        code="OOB_TABLE_EXTRAPOLATED",
                        severity=WarningSeverity.WARNING,
                        stage_id=stage.id,
                        message=(
                            f"Stage '{stage.id}' iip3_vs_freq_hz table [{i3_lo:.3e}, {i3_hi:.3e}] Hz "
                            f"extrapolated for [{float(np.min(f_stage)):.3e}, {float(np.max(f_stage)):.3e}] Hz."
                        ),
                        details={"table": "iip3_vs_freq_hz", "data_f_min_hz": i3_lo, "data_f_max_hz": i3_hi},
                    )
                )
            iip3_50_w = _interp_power_table_w(stage.iip3_vs_freq_hz, f_stage)
            iip3_del_w = iip3_50_w * mismatch_50
            r3[k] = gt_k / iip3_del_w
        elif iip3_dbm is not None:
            iip3_50_w = dbm_to_w(float(iip3_dbm))
            iip3_del_w = iip3_50_w * mismatch_50
            r3[k] = gt_k / iip3_del_w
        if iip2_dbm is not None:
            iip2_50_w = dbm_to_w(float(iip2_dbm))
            iip2_del_w = iip2_50_w * mismatch_50
            r2[k] = gt_k / iip2_del_w

    sum_r3 = np.sum(r3, axis=0)
    rss_r3 = np.sqrt(np.sum(r3**2, axis=0))
    sum_sqrt_r2 = np.sum(np.sqrt(np.where(np.isfinite(r2) & (r2 >= 0.0), r2, np.nan)), axis=0)
    sum_r2 = np.sum(r2, axis=0)

    def _safe_inv(den: np.ndarray, bad_mask: np.ndarray, *, power: float = 1.0) -> np.ndarray:
        ok = (~bad_mask) & np.isfinite(den) & (den > 0.0)
        safe = np.where(ok, den, 1.0)
        return np.where(ok, 1.0 / (safe**power), np.nan)

    iip3_coh_w = _safe_inv(sum_r3, inv_mask)
    iip3_incoh_w = _safe_inv(rss_r3, inv_mask)
    iip2_coh_w = _safe_inv(sum_sqrt_r2, inv_mask, power=2.0)
    iip2_incoh_w = _safe_inv(sum_r2, inv_mask)

    if linearity_mode == "coherent":
        denom_w = sum_r3
        numer_w = r3
    else:
        denom_w = np.sum(r3**2, axis=0)
        numer_w = r3**2

    denom_ok = (~inv_mask) & np.isfinite(denom_w) & (denom_w > 0.0)
    safe_denom = np.where(denom_ok, denom_w, 1.0)
    iip3_contrib_pct = np.where(
        denom_ok[None, ...],
        100.0 * numer_w / safe_denom[None, ...],
        np.nan,
    )

    cum_r3 = np.cumsum(r3, axis=0)
    cum_r3_sq = np.cumsum(r3**2, axis=0)
    cum_sqrt_r2 = np.cumsum(np.sqrt(np.where(np.isfinite(r2) & (r2 >= 0.0), r2, np.nan)), axis=0)
    cum_r2 = np.cumsum(r2, axis=0)
    inv_b = inv_mask[None, ...]

    if linearity_mode == "coherent":
        cum_iip3_w = _safe_inv(cum_r3, inv_b)
        cum_iip2_w = _safe_inv(cum_sqrt_r2, inv_b, power=2.0)
    else:
        cum_iip3_w = _safe_inv(cum_r3_sq, inv_b, power=0.5)
        cum_iip2_w = _safe_inv(cum_r2, inv_b)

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


def _check_passive_mixer_reactive_image(
    mixer: Mixer,
    up_stages: list[RFNode],
    gamma_s_m_im: np.ndarray,
) -> list[AuditWarning]:
    """Emit REACTIVE_MIXER_IMAGE_TERMINATION if passive mixer sees reactive image termination."""
    if not mixer.is_passive:
        return []
    last_active = next((st for st in reversed(up_stages) if not st.bypassed), None)
    if isinstance(last_active, (Filter, SwitchedBank)) or np.any(np.abs(gamma_s_m_im) > 0.7):
        return [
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
        ]
    return []


def _resolve_final_load_gamma(
    chain: Chain,
    final_stages: Sequence[RFNode],
    freqs_final: np.ndarray,
    gamma_l: complex | np.ndarray | None,
    z0_seg_in: float,
) -> complex | np.ndarray:
    """Resolve final segment load reflection (explicit override or complex ADC load)."""
    if gamma_l is not None:
        return gamma_l
    if chain.adc is None:
        return 0.0 + 0.0j
    z_load = float(z0_seg_in)
    for st in final_stages:
        if isinstance(st, Balun) and not st.bypassed:
            z_load *= st.impedance_ratio_nz
    return adc_load_reflection_coeff(chain.adc, freqs_final, z_ref_load=z_load)


def _adc_load_scope_warnings(adc: ADC, freqs_hz: np.ndarray) -> list[AuditWarning]:
    if adc.s1p_params is not None:
        data_hz = adc.s1p_params.freqs_hz
    elif adc.s1p_path is not None:
        from corede.engine.sparam import _load_touchstone

        data_hz = _load_touchstone(adc.s1p_path).f
    else:
        return []
    data_min, data_max = float(data_hz[0]), float(data_hz[-1])
    eval_min, eval_max = float(np.min(freqs_hz)), float(np.max(freqs_hz))
    if eval_min >= data_min and eval_max <= data_max:
        return []
    return [AuditWarning(
        code="OOB_SPARAM_EXTRAPOLATED", severity=WarningSeverity.WARNING, stage_id=adc.id,
        message=(f"ADC '{adc.id}' load reflection data [{data_min:.3e}, {data_max:.3e}] Hz "
                 f"extrapolated on [{eval_min:.3e}, {eval_max:.3e}] Hz."),
        details={"data_f_min_hz": data_min, "data_f_max_hz": data_max,
                 "eval_f_min_hz": eval_min, "eval_f_max_hz": eval_max},
    )]


def _resolve_ant_noise(
    chain: Chain,
    freqs: np.ndarray,
    override: float | np.ndarray | None,
) -> np.ndarray:
    if override is not None:
        return np.asarray(override, dtype=float)
    if chain.antenna is not None:
        return chain.antenna.noise_temp_k(freqs)
    return np.full(freqs.shape, T0_K, dtype=float)


def _resolve_ant_gamma(
    chain: Chain,
    freqs: np.ndarray,
    override: complex | np.ndarray | None,
) -> np.ndarray:
    if override is not None:
        return np.asarray(override, dtype=np.complex128)
    if chain.antenna is not None:
        return chain.antenna.reflection_coeff(freqs)
    return np.zeros(freqs.shape, dtype=np.complex128)


def _walk_conversion_paths(
    output_hz: np.ndarray, mixers: Sequence[Mixer], lo_freqs: Sequence[np.ndarray | float],
) -> list[tuple[tuple[bool, ...], list[np.ndarray]]]:
    """Trace the desired and folded image paths backward at the same LO dwell."""
    branches = []
    for images in product((False, True), repeat=len(mixers)):
        freqs = [np.asarray(output_hz, dtype=float)]
        for mixer, lo, image in reversed(list(zip(mixers, lo_freqs, images, strict=True))):
            pair = _map_if_to_rf_pair(freqs[-1], mixer, lo_freqs_hz=np.asarray(lo))
            freqs.append(pair[image])
        branches.append((images, freqs[::-1]))
    return branches


def _conversion_path_transfer(
    chain: Chain,
    domain_freqs: Sequence[np.ndarray],
    images: Sequence[bool],
    *,
    lock_freqs: Sequence[np.ndarray] | None = None,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
    initial_z0: float = 50.0,
    initial_gamma: complex | None = None,
    final_gamma_l: complex | None = None,
) -> tuple[np.ndarray, np.ndarray, list[AuditWarning]]:
    """Return delivered W/W and load peak V per sqrt(W) of available RF input."""
    segments, mixers, _ = split_domain_segments(chain)
    valid = np.logical_and.reduce([f > 0.0 for f in domain_freqs])
    gt = np.zeros(valid.shape)
    voltage = np.zeros(valid.shape)
    warnings: list[AuditWarning] = []
    if not np.any(valid):
        return gt, voltage, warnings

    source = _resolve_ant_gamma(chain, domain_freqs[0][valid], initial_gamma)
    available = np.ones_like(domain_freqs[0][valid])
    z0 = initial_z0
    invalid = np.zeros_like(available, dtype=bool)
    for k, (segment, axis) in enumerate(zip(segments, domain_freqs, strict=True)):
        freqs = axis[valid]
        if k < len(mixers):
            s11, s22, s21_sq = _mixer_ports_and_gain(mixers[k], temp_c)
            load = s11
        else:
            load = _resolve_final_load_gamma(chain, segment.stages, freqs, final_gamma_l, z0)
            if chain.adc is not None and final_gamma_l is None:
                warnings.extend(_adc_load_scope_warnings(chain.adc, freqs))
        locks = None
        if lock_freqs is not None:
            locks = _resolve_signal_bank_branches(segment.stages, np.broadcast_to(lock_freqs[k], valid.shape)[valid])
        resolved = evaluate_linear_segment(
            segment.stages, freqs, gamma_s=source, gamma_l=load, z0_ohm=z0,
            p_avail_s_w=available, temp_c=temp_c, conservatism=conservatism,
            bank_branch_overrides=locks,
            calculate_group_delay=False,
        )
        invalid |= resolved.oscillation_hazard_mask
        warnings.extend(resolved.warnings)
        if k < len(mixers):
            presented = resolved.gamma_out_stage[-1] if segment.stages else source
            gc = s21_sq * (1.0 - np.abs(presented)**2) / (
                np.abs(1.0 - s11 * presented)**2 * (1.0 - abs(s22)**2)
            )
            if images[k]:
                gc *= 10.0 ** (-mixers[k].r_irm_db / 10.0)
            available = available * resolved.g_a_tot * gc
            source = s22
            z0 = mixers[k].if_z0_ohm
    gt[valid] = np.where(invalid, np.nan, resolved.p_del_load)
    voltage[valid] = np.where(invalid, np.nan, np.abs(resolved.v_port_load))
    return gt, voltage, warnings


# ---------------------------------------------------------------------------
# Pulsed-ELINT Matched-Filter Sensitivity (docs/SPEC.md §§5.4 and 7.2)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PulsedElintResult:
    """Pulsed-ELINT matched-filter sensitivity & Albersheim integration summary."""

    pulse_width_s: float
    b_det_hz: float
    pd: float
    pfa: float
    n_pulses: int
    snr_single_pulse_db: float
    snr_required_db: float
    integration_gain_db: float
    noise_floor_elint_dbm: np.ndarray
    mds_elint_dbm: np.ndarray


def _albersheim_snr_db(pd: float, pfa: float, n_pulses: int) -> float:
    """Albersheim closed-form non-coherent radar detection SNR (Skolnik / Richards)."""
    a_val = math.log(0.62 / pfa)
    b_val = math.log(pd / (1.0 - pd))
    return -5.0 * math.log10(n_pulses) + (6.2 + 4.54 / math.sqrt(n_pulses + 0.44)) * math.log10(
        a_val + 0.12 * a_val * b_val + 1.7 * b_val
    )


def compute_pulsed_elint_sensitivity(
    t_sys_k: float | np.ndarray,
    pulse_width_s: float,
    *,
    pd: float = 0.9,
    pfa: float = 1e-6,
    n_pulses: int = 1,
    bt_product: float = 1.0,
) -> PulsedElintResult:
    """Compute Pulsed-ELINT matched-filter sensitivity (B_det ~ 1/tau_p).

    docs/SPEC.md §5.4:
        B_det = bt_product / tau_p
        SNR_req(Pd, Pfa, N_p) via Albersheim's equation
        MDS_ELINT = 10*log10(k_B * T_sys * B_det / 1e-3) + SNR_req
    """
    if not math.isfinite(pulse_width_s) or pulse_width_s <= 0.0:
        raise ValueError("pulse_width_s must be finite and positive.")
    if not math.isfinite(bt_product) or bt_product <= 0.0:
        raise ValueError("bt_product must be finite and positive.")
    if not (0.0 < pfa < pd < 1.0):
        raise ValueError("Detection probabilities must satisfy 0 < pfa < pd < 1.")
    if not isinstance(n_pulses, (int, np.integer)) or n_pulses < 1:
        raise ValueError("n_pulses must be a positive integer.")

    b_det_hz = float(bt_product) / float(pulse_width_s)
    if 0.1 <= pd <= 0.99 and 1e-7 <= pfa <= 1e-3 and n_pulses <= 100:
        snr_single = _albersheim_snr_db(pd, pfa, 1)
        snr_req = _albersheim_snr_db(pd, pfa, n_pulses)
    else:
        from scipy.optimize import brentq
        from scipy.stats import chi2, ncx2

        def exact_snr_db(pulses: int) -> float:
            threshold = chi2.isf(pfa, 2 * pulses)

            def residual(snr: float) -> float:
                return pfa - pd if snr == 0.0 else ncx2.sf(threshold, 2 * pulses, 2 * pulses * snr) - pd

            upper = max(1.0, threshold / pulses)
            while residual(upper) < 0.0:
                upper *= 2.0
            snr = brentq(residual, 0.0, upper, xtol=np.finfo(float).tiny)
            return 10.0 * math.log10(snr)

        snr_single = exact_snr_db(1)
        snr_req = exact_snr_db(n_pulses)
    int_gain = snr_single - snr_req

    t_arr = np.asarray(t_sys_k, dtype=float)
    n_floor_dbm = w_to_dbm(K_BOLTZMANN * t_arr * b_det_hz)
    mds_dbm = n_floor_dbm + snr_req

    return PulsedElintResult(
        pulse_width_s=float(pulse_width_s),
        b_det_hz=b_det_hz,
        pd=float(pd),
        pfa=float(pfa),
        n_pulses=int(n_pulses),
        snr_single_pulse_db=float(snr_single),
        snr_required_db=float(snr_req),
        integration_gain_db=float(int_gain),
        noise_floor_elint_dbm=n_floor_dbm,
        mds_elint_dbm=mds_dbm,
    )


# ---------------------------------------------------------------------------
# Main Multi-Domain Cascade Evaluator (M = 0, 1, 2)
# ---------------------------------------------------------------------------
def _combine_worst_case_cascade(
    results: Sequence[CascadeResult],
    corner_temps_c: Sequence[float] | None = None,
    *,
    eval_identity: EvaluationIdentity | None = None,
) -> CascadeResult:
    """Envelope-merge multiple temperature-corner CascadeResults with aligned stage attributions.

    For each headline metric (NF, T_sys, IIP3, IIP2, G_T, G_A, MDS, SFDR3), selects the
    worst corner per frequency while propagating oscillation hazards/NaN strictly, and
    gathers per-stage attributions and cumulative metrics from the exact corner that
    produced each headline metric.
    """
    osc_mask = np.logical_or.reduce([r.oscillation_hazard_mask for r in results])

    def _select_extrema(arrays: list[np.ndarray], mode: Literal["max", "min"]) -> tuple[np.ndarray, np.ndarray]:
        stacked = np.stack(arrays, axis=0)
        any_bad = osc_mask | np.any(~np.isfinite(stacked), axis=0)
        fill = -np.inf if mode == "max" else np.inf
        safe = np.where(np.isfinite(stacked), stacked, fill)
        idx = np.argmax(safe, axis=0) if mode == "max" else np.argmin(safe, axis=0)
        val = np.take_along_axis(stacked, idx[None, ...], axis=0)[0]
        val = np.where(any_bad, np.nan, val)
        return val, idx

    def _gather_1d(arrays: list[np.ndarray], idx: np.ndarray, *, mask_osc: bool = True) -> np.ndarray:
        stacked = np.stack(arrays, axis=0)
        val = np.take_along_axis(stacked, idx[None, ...], axis=0)[0]
        if mask_osc and np.issubdtype(val.dtype, np.floating):
            val = np.where(osc_mask, np.nan, val)
        return val

    def _gather_stage(arrays: list[np.ndarray], idx: np.ndarray, *, mask_osc: bool = True) -> np.ndarray:
        stacked = np.stack(arrays, axis=0)
        if stacked.shape[1] == 0:
            return stacked[0]
        val = np.take_along_axis(stacked, idx[None, None, ...], axis=0)[0]
        if mask_osc and np.issubdtype(val.dtype, np.floating):
            val = np.where(osc_mask[None, ...], np.nan, val)
        return val

    # 1. Select per-frequency winning corners & aligned headline metrics
    nf_ieee_db, idx_nf = _select_extrema([r.nf_ieee_db for r in results], "max")
    t_rx_ieee_k = _gather_1d([r.t_rx_ieee_k for r in results], idx_nf)
    f_rx_ieee = _gather_1d([r.f_rx_ieee for r in results], idx_nf)

    t_sys_k, idx_tsys = _select_extrema([r.t_sys_k for r in results], "max")
    t_ant_sig_k = _gather_1d([r.t_ant_sig_k for r in results], idx_tsys, mask_osc=False)
    noise_floor_rbw_dbm = _gather_1d([r.noise_floor_rbw_dbm for r in results], idx_tsys)
    noise_floor_rtbw_dbm = _gather_1d([r.noise_floor_rtbw_dbm for r in results], idx_tsys)
    mds_rbw_dbm = _gather_1d([r.mds_rbw_dbm for r in results], idx_tsys)

    g_a_tot_db, idx_ga = _select_extrema([r.g_a_tot_db for r in results], "min")
    g_a_tot = _gather_1d([r.g_a_tot for r in results], idx_ga)

    g_t_tot_db, idx_gt = _select_extrema([r.g_t_tot_db for r in results], "min")
    g_t_tot = _gather_1d([r.g_t_tot for r in results], idx_gt)
    p_del_load_w = _gather_1d([r.p_del_load_w for r in results], idx_gt)
    p_del_load_dbm = _gather_1d([r.p_del_load_dbm for r in results], idx_gt)

    iip3_dbm, idx_iip3 = _select_extrema([r.iip3_dbm for r in results], "min")
    iip3_coh_dbm, _ = _select_extrema([r.iip3_coh_dbm for r in results], "min")
    iip3_incoh_dbm, _ = _select_extrema([r.iip3_incoh_dbm for r in results], "min")

    iip2_dbm, idx_iip2 = _select_extrema([r.iip2_dbm for r in results], "min")
    iip2_coh_dbm, _ = _select_extrema([r.iip2_coh_dbm for r in results], "min")
    iip2_incoh_dbm, _ = _select_extrema([r.iip2_incoh_dbm for r in results], "min")

    sfdr3_thermal_db, idx_sfdr3 = _select_extrema([r.sfdr3_thermal_db for r in results], "min")
    sfdr2_thermal_db, _ = _select_extrema([r.sfdr2_thermal_db for r in results], "min")

    # 2. Gather per-stage arrays & attributions strictly from their corresponding winning corners
    nf_contrib_pct = _gather_stage([r.nf_contrib_pct for r in results], idx_nf)
    image_nf_contrib_pct = _gather_1d([r.image_nf_contrib_pct for r in results], idx_nf)
    cum_nf_db = _gather_stage([r.cum_nf_db for r in results], idx_nf)
    t_e_stage_k = _gather_stage([r.t_e_stage_k for r in results], idx_nf)

    t_sys_contrib_pct = _gather_stage([r.t_sys_contrib_pct for r in results], idx_tsys)
    image_t_sys_contrib_pct = _gather_1d([r.image_t_sys_contrib_pct for r in results], idx_tsys)
    antenna_t_sys_contrib_pct = _gather_1d([r.antenna_t_sys_contrib_pct for r in results], idx_tsys)

    iip3_contrib_pct = _gather_stage([r.iip3_contrib_pct for r in results], idx_iip3)
    cum_iip3_dbm = _gather_stage([r.cum_iip3_dbm for r in results], idx_iip3)
    cum_iip2_dbm = _gather_stage([r.cum_iip2_dbm for r in results], idx_iip2)

    g_a_stage = _gather_stage([r.g_a_stage for r in results], idx_ga)
    cum_ga_db = _gather_stage([r.cum_ga_db for r in results], idx_ga)

    g_t_cum_to_stage = _gather_stage([r.g_t_cum_to_stage for r in results], idx_gt)
    cum_gt_db = _gather_stage([r.cum_gt_db for r in results], idx_gt)
    p_del_stage_w = _gather_stage([r.p_del_stage_w for r in results], idx_gt)
    p_del_stage_dbm = _gather_stage([r.p_del_stage_dbm for r in results], idx_gt)
    v_port_stage = _gather_stage([r.v_port_stage for r in results], idx_gt, mask_osc=False)
    i_port_stage = _gather_stage([r.i_port_stage for r in results], idx_gt, mask_osc=False)
    s11_stage = _gather_stage([r.s11_stage for r in results], idx_gt, mask_osc=False)
    gamma_in_stage = _gather_stage([r.gamma_in_stage for r in results], idx_gt, mask_osc=False)

    rep_idx = int(np.bincount(idx_nf.ravel()).argmax())
    base = results[rep_idx]

    image1_nf = (
        _gather_1d([r.image1_nf_contrib_pct for r in results if r.image1_nf_contrib_pct is not None], idx_nf)
        if base.image1_nf_contrib_pct is not None
        else None
    )
    image2_nf = (
        _gather_1d([r.image2_nf_contrib_pct for r in results if r.image2_nf_contrib_pct is not None], idx_nf)
        if base.image2_nf_contrib_pct is not None
        else None
    )
    image1_tsys = (
        _gather_1d([r.image1_t_sys_contrib_pct for r in results if r.image1_t_sys_contrib_pct is not None], idx_tsys)
        if base.image1_t_sys_contrib_pct is not None
        else None
    )
    image2_tsys = (
        _gather_1d([r.image2_t_sys_contrib_pct for r in results if r.image2_t_sys_contrib_pct is not None], idx_tsys)
        if base.image2_t_sys_contrib_pct is not None
        else None
    )

    nf_elint = (
        _gather_1d([r.noise_floor_elint_dbm for r in results if r.noise_floor_elint_dbm is not None], idx_tsys)
        if base.noise_floor_elint_dbm is not None
        else None
    )
    mds_elint = (
        _gather_1d([r.mds_elint_dbm for r in results if r.mds_elint_dbm is not None], idx_tsys)
        if base.mds_elint_dbm is not None
        else None
    )

    merged_warns = _dedup_warnings([w for r in results for w in r.warnings])
    extrap_mask = np.zeros_like(base.freqs_rf_hz, dtype=bool)
    extrap_stages: dict[str, tuple[float, float]] = {}
    for r in results:
        if r.extrapolated_mask is not None:
            extrap_mask |= np.asarray(r.extrapolated_mask, dtype=bool)
        extrap_stages.update(r.extrapolated_stages)
    eval_temps = (
        tuple(float(t) for t in corner_temps_c)
        if corner_temps_c is not None
        else base.evaluated_temp_corners_c
    )

    worst_corner_map: dict[str, np.ndarray] = {}
    t_arr: np.ndarray | None = None
    if corner_temps_c is not None and len(corner_temps_c) == len(results):
        t_arr = np.asarray(corner_temps_c, dtype=float)
        worst_corner_map = {
            "NF_IEEE": np.where(osc_mask, np.nan, t_arr[idx_nf]),
            "T_sys": np.where(osc_mask, np.nan, t_arr[idx_tsys]),
            "MDS": np.where(osc_mask, np.nan, t_arr[idx_tsys]),
            "IIP3": np.where(osc_mask, np.nan, t_arr[idx_iip3]),
            "IIP2": np.where(osc_mask, np.nan, t_arr[idx_iip2]),
            "G_T": np.where(osc_mask, np.nan, t_arr[idx_gt]),
            "G_A": np.where(osc_mask, np.nan, t_arr[idx_ga]),
            "SFDR3": np.where(osc_mask, np.nan, t_arr[idx_sfdr3]),
        }

    def _select_stage_extrema(
        arrays: list[np.ndarray],
        mode: Literal["max", "min"],
    ) -> tuple[np.ndarray, np.ndarray]:
        stacked = np.stack(arrays, axis=0)
        if stacked.shape[1] == 0:
            return stacked[0], np.zeros(stacked.shape[1:], dtype=int)
        all_nan = np.all(~np.isfinite(stacked), axis=0)
        any_bad = osc_mask[None, ...] | (~all_nan & np.any(~np.isfinite(stacked), axis=0))
        fill = -np.inf if mode == "max" else np.inf
        safe = np.where(np.isfinite(stacked), stacked, fill)
        idx = np.argmax(safe, axis=0) if mode == "max" else np.argmin(safe, axis=0)
        val = np.take_along_axis(stacked, idx[None, ...], axis=0)[0]
        val = np.where(all_nan | any_bad, np.nan, val)
        return val, idx

    def _stage_corner_temps(val: np.ndarray, idx: np.ndarray) -> np.ndarray | None:
        if t_arr is None:
            return None
        if val.shape[0] == 0:
            return np.empty(val.shape, dtype=float)
        return np.where(np.isfinite(val), t_arr[idx], np.nan)

    g_a_stage_db = lin_to_db(g_a_stage) if g_a_stage.shape[0] > 0 else np.empty(g_a_stage.shape, dtype=float)
    stage_p_in_blocker_dbm, _ = (
        _select_stage_extrema([r.stage_p_in_blocker_dbm for r in results if r.stage_p_in_blocker_dbm is not None], "max")
        if base.stage_p_in_blocker_dbm is not None
        else (None, None)
    )
    stage_p_out_blocker_dbm, _ = (
        _select_stage_extrema([r.stage_p_out_blocker_dbm for r in results if r.stage_p_out_blocker_dbm is not None], "max")
        if base.stage_p_out_blocker_dbm is not None
        else (None, None)
    )
    if base.stage_p1db_margin_db is not None:
        stage_p1db_margin_db, idx_p1db = _select_stage_extrema(
            [r.stage_p1db_margin_db for r in results if r.stage_p1db_margin_db is not None], "min"
        )
        stage_p1db_worst_corner_c = _stage_corner_temps(stage_p1db_margin_db, idx_p1db)
    else:
        stage_p1db_margin_db, idx_p1db, stage_p1db_worst_corner_c = None, None, None

    if base.stage_p_max_cw_margin_db is not None:
        stage_p_max_cw_margin_db, idx_pmax = _select_stage_extrema(
            [r.stage_p_max_cw_margin_db for r in results if r.stage_p_max_cw_margin_db is not None], "min"
        )
        stage_pmax_worst_corner_c = _stage_corner_temps(stage_p_max_cw_margin_db, idx_pmax)
    else:
        stage_p_max_cw_margin_db, stage_pmax_worst_corner_c = None, None

    if base.stage_v_peak_v is not None and base.stage_i_rms_a is not None:
        stage_v_peak_v, idx_vi = _select_stage_extrema(
            [r.stage_v_peak_v for r in results if r.stage_v_peak_v is not None], "max"
        )
        stage_i_rms_a, _ = _select_stage_extrema(
            [r.stage_i_rms_a for r in results if r.stage_i_rms_a is not None], "max"
        )
        stage_vi_worst_corner_c = _stage_corner_temps(stage_v_peak_v, idx_vi)
    else:
        stage_v_peak_v, stage_i_rms_a, stage_vi_worst_corner_c = None, None, None

    stage_ip1db_del_dbm = (
        _select_stage_extrema([r.stage_ip1db_del_dbm for r in results if r.stage_ip1db_del_dbm is not None], "min")[0]
        if base.stage_ip1db_del_dbm is not None
        else None
    )
    stage_iip3_del_dbm = (
        _select_stage_extrema([r.stage_iip3_del_dbm for r in results if r.stage_iip3_del_dbm is not None], "min")[0]
        if base.stage_iip3_del_dbm is not None
        else None
    )
    stage_noise_rbw_dbm = (
        _gather_stage([r.stage_noise_rbw_dbm for r in results if r.stage_noise_rbw_dbm is not None], idx_tsys)
        if base.stage_noise_rbw_dbm is not None
        else None
    )
    stage_noise_rtbw_dbm = (
        _gather_stage([r.stage_noise_rtbw_dbm for r in results if r.stage_noise_rtbw_dbm is not None], idx_tsys)
        if base.stage_noise_rtbw_dbm is not None
        else None
    )
    stage_noise_elint_dbm = (
        _gather_stage([r.stage_noise_elint_dbm for r in results if r.stage_noise_elint_dbm is not None], idx_tsys)
        if base.stage_noise_elint_dbm is not None
        else None
    )
    corner_results_map = (
        {float(tc): r for tc, r in zip(corner_temps_c, results)}
        if (corner_temps_c is not None and len(corner_temps_c) == len(results))
        else None
    )

    return CascadeResult(
        freqs_rf_hz=base.freqs_rf_hz,
        freqs_if_hz=base.freqs_if_hz,
        freqs_im_hz=base.freqs_im_hz,
        stage_ids=base.stage_ids,
        segments=base.segments,
        rf_segment_result=base.rf_segment_result,
        rf_image_segment_result=base.rf_image_segment_result,
        if_segment_result=base.if_segment_result,
        g_a_stage=g_a_stage,
        g_t_cum_to_stage=g_t_cum_to_stage,
        p_del_stage_w=p_del_stage_w,
        p_del_stage_dbm=p_del_stage_dbm,
        v_port_stage=v_port_stage,
        i_port_stage=i_port_stage,
        s11_stage=s11_stage,
        gamma_in_stage=gamma_in_stage,
        t_e_stage_k=t_e_stage_k,
        cum_gt_db=cum_gt_db,
        cum_ga_db=cum_ga_db,
        cum_nf_db=cum_nf_db,
        cum_iip3_dbm=cum_iip3_dbm,
        cum_iip2_dbm=cum_iip2_dbm,
        g_a_tot=g_a_tot,
        g_a_tot_db=g_a_tot_db,
        g_t_tot=g_t_tot,
        g_t_tot_db=g_t_tot_db,
        p_del_load_w=p_del_load_w,
        p_del_load_dbm=p_del_load_dbm,
        t_rx_ieee_k=t_rx_ieee_k,
        f_rx_ieee=f_rx_ieee,
        nf_ieee_db=nf_ieee_db,
        t_sys_k=t_sys_k,
        t_ant_sig_k=t_ant_sig_k,
        iip3_coh_dbm=iip3_coh_dbm,
        iip3_incoh_dbm=iip3_incoh_dbm,
        iip2_coh_dbm=iip2_coh_dbm,
        iip2_incoh_dbm=iip2_incoh_dbm,
        iip3_dbm=iip3_dbm,
        iip2_dbm=iip2_dbm,
        linearity_mode=base.linearity_mode,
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
        warnings=merged_warns,
        segment_results=base.segment_results,
        if2_segment_result=base.if2_segment_result,
        freqs_if1_hz=base.freqs_if1_hz,
        freqs_if2_hz=base.freqs_if2_hz,
        noise_leaf_freqs_hz=base.noise_leaf_freqs_hz,
        s21_casc_complex=base.s21_casc_complex,
        group_delay_tot_s=base.group_delay_tot_s,
        image1_nf_contrib_pct=image1_nf,
        image2_nf_contrib_pct=image2_nf,
        image1_t_sys_contrib_pct=image1_tsys,
        image2_t_sys_contrib_pct=image2_tsys,
        noise_floor_elint_dbm=nf_elint,
        mds_elint_dbm=mds_elint,
        stage_freqs_hz=base.stage_freqs_hz,
        worst_corner_temp_c=worst_corner_map,
        extrapolated_mask=extrap_mask,
        extrapolated_stages=extrap_stages,
        rbw_hz=base.rbw_hz,
        rtbw_hz=base.rtbw_hz,
        snr_min_db=base.snr_min_db,
        evaluated_temp_corners_c=eval_temps,
        elint_params=base.elint_params,
        eval_identity=eval_identity,
        g_a_stage_db=g_a_stage_db,
        stage_ip1db_del_dbm=stage_ip1db_del_dbm,
        stage_iip3_del_dbm=stage_iip3_del_dbm,
        stage_p_in_blocker_dbm=stage_p_in_blocker_dbm,
        stage_p_out_blocker_dbm=stage_p_out_blocker_dbm,
        stage_p1db_margin_db=stage_p1db_margin_db,
        stage_p_max_cw_margin_db=stage_p_max_cw_margin_db,
        stage_v_peak_v=stage_v_peak_v,
        stage_i_rms_a=stage_i_rms_a,
        stage_noise_rbw_dbm=stage_noise_rbw_dbm,
        stage_noise_rtbw_dbm=stage_noise_rtbw_dbm,
        stage_noise_elint_dbm=stage_noise_elint_dbm,
        stage_p1db_worst_corner_c=stage_p1db_worst_corner_c,
        stage_pmax_worst_corner_c=stage_pmax_worst_corner_c,
        stage_vi_worst_corner_c=stage_vi_worst_corner_c,
        corner_results=corner_results_map,
        gain_extrapolated_mask=np.logical_or.reduce([r.gain_extrapolated_mask for r in results if r.gain_extrapolated_mask is not None]) if any(r.gain_extrapolated_mask is not None for r in results) else None,
        noise_extrapolated_mask=np.logical_or.reduce([r.noise_extrapolated_mask for r in results if r.noise_extrapolated_mask is not None]) if any(r.noise_extrapolated_mask is not None for r in results) else None,
        noise_source_unverified_stages=sorted({s for r in results for s in r.noise_source_unverified_stages}),
        iip3_missing_stages=sorted({s for r in results for s in r.iip3_missing_stages}),
        iip3_extrapolated_stages={k: v for r in results for k, v in r.iip3_extrapolated_stages.items()},
        nf_source_by_stage=dict(base.nf_source_by_stage),
    )


def evaluate_cascade(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    p_avail_s_dbm: float | np.ndarray = -100.0,
    t_ant_k: float | np.ndarray | None = None,
    t_ant_im_k: float | np.ndarray | None = None,
    t_ant_leaves_k: dict[str, float | np.ndarray] | None = None,
    gamma_s: complex | np.ndarray | None = None,
    gamma_l: complex | np.ndarray | None = None,
    linearity_mode: Literal["coherent", "incoherent"] = "coherent",
    temp_c: float | None = None,
    pulse_width_s: float | None = None,
    pd: float = 0.9,
    pfa: float = 1e-6,
    n_pulses: int = 1,
    conservatism: ConservatismConfig | None = None,
) -> CascadeResult:
    """Evaluate a Direct-RF (M=0), Single-Superhet (M=1), or Dual-Superhet (M=2) Chain.

    Implements docs/SPEC.md §5:
    - Splits Chain into DomainSegments at non-bypassed Mixer boundaries.
    - Executes exact mixer RF->IF1->IF2 available-power wave handoffs (Eq #2).
    - Runs Dual-Pass recursive 2^M-leaf noise propagation (Pass 1 IEEE 290 K vs Pass 2 T_ant(f), Eq #3/#4).
    - Conjugates complex RF transfer phase across high-side LOs with positive additive tau_g (Eq #5).
    - Computes 50-Ohm-exact IIP3/IIP2 referral (coherent default vs incoherent, Eq #6).
    - Produces closed-sum 100% NF Contrib %, T_sys Contrib %, and IIP3 Contrib %.
    - Optionally applies ``ConservatismConfig`` corner & modeling assumptions.
    """
    if conservatism is not None:
        linearity_mode = conservatism.linearity_mode
        if temp_c is None:
            if conservatism.temp_corner == "nom":
                temp_c = conservatism.temp_nom_c
            elif conservatism.temp_corner == "min":
                temp_c = conservatism.temp_min_c
            elif conservatism.temp_corner == "max":
                temp_c = conservatism.temp_max_c
            else:
                corner_temps = (conservatism.temp_min_c, conservatism.temp_nom_c, conservatism.temp_max_c)
                corner_results = [
                    evaluate_cascade(
                        chain,
                        freqs_hz,
                        p_avail_s_dbm=p_avail_s_dbm,
                        t_ant_k=t_ant_k,
                        t_ant_im_k=t_ant_im_k,
                        t_ant_leaves_k=t_ant_leaves_k,
                        gamma_s=gamma_s,
                        gamma_l=gamma_l,
                        linearity_mode=linearity_mode,
                        temp_c=tc,
                        pulse_width_s=pulse_width_s,
                        pd=pd,
                        pfa=pfa,
                        n_pulses=n_pulses,
                        conservatism=conservatism.model_copy(update={"temp_corner": "nom"}),
                    )
                    for tc in corner_temps
                ]
                p_scalar = float(p_avail_s_dbm) if np.ndim(p_avail_s_dbm) == 0 else None
                worst_id = build_evaluation_identity(
                    kind="cascade",
                    chain=chain,
                    freqs_hz=np.asarray(freqs_hz, dtype=float),
                    temp_corners=corner_temps,
                    linearity_mode=linearity_mode,
                    conservatism=conservatism,
                    p_avail_s_dbm=p_scalar,
                    extra={
                        "pulse_width_s": pulse_width_s,
                        "pd": float(pd),
                        "pfa": float(pfa),
                        "n_pulses": int(n_pulses),
                    },
                )
                return _combine_worst_case_cascade(
                    corner_results,
                    corner_temps_c=corner_temps,
                    eval_identity=worst_id,
                )

    freqs_rf = np.asarray(freqs_hz, dtype=float)
    if freqs_rf.ndim != 1 or freqs_rf.size < 1:
        raise ValueError("freqs_hz must be a non-empty 1D array.")

    p_avail_s_w = dbm_to_w(p_avail_s_dbm)
    segments, mixers, mixer_indices = split_domain_segments(chain)
    n_mix = len(mixers)
    warnings: list[AuditWarning] = []

    gamma_s_sig = _resolve_ant_gamma(chain, freqs_rf, gamma_s)
    t_ant_sig = _resolve_ant_noise(chain, freqs_rf, t_ant_k)

    # -----------------------------------------------------------------------
    # Case A: Direct-RF (M = 0 mixers)
    # -----------------------------------------------------------------------
    if n_mix == 0:
        gamma_l_eff = _resolve_final_load_gamma(chain, segments[0].stages, freqs_rf, gamma_l, 50.0)
        rf_res = evaluate_linear_segment(
            segments[0].stages,
            freqs_rf,
            gamma_s=gamma_s_sig,
            gamma_l=gamma_l_eff,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
            conservatism=conservatism,
        )
        warnings.extend(rf_res.warnings)

        m_stages = len(chain.stages)
        batch_shape = rf_res.g_a_tot.shape
        t_ant_sig_b = np.broadcast_to(t_ant_sig, batch_shape)
        t_ieee_in = np.full(batch_shape, T0_K, dtype=float)

        t_e_stage, g_a_stage_b, w_te = _eval_segment_noise_temps(
            chain.stages, freqs_rf, rf_res, batch_shape, temp_c, conservatism=conservatism
        )
        warnings.extend(w_te)

        t_out_ieee, g_a_pre = _propagate_segment_noise(
            t_ieee_in, g_a_stage_b, t_e_stage, segments[0].stages, temp_c,
        )
        t_out_op, _ = _propagate_segment_noise(
            t_ant_sig_b, g_a_stage_b, t_e_stage, segments[0].stages, temp_c,
        )

        osc_mask = rf_res.oscillation_hazard_mask
        g_a_tot_safe = np.where(~osc_mask & (rf_res.g_a_tot > 0.0), rf_res.g_a_tot, np.nan)

        t_rx_ieee = t_out_ieee / g_a_tot_safe - T0_K
        f_rx_ieee = 1.0 + t_rx_ieee / T0_K
        nf_ieee_db = lin_to_db(f_rx_ieee)
        t_sys_k = t_out_op / g_a_tot_safe

        delta_t_stage = np.where(g_a_pre > 0.0, t_e_stage / np.maximum(g_a_pre, 1e-300), np.nan)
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

        cum_ga = np.cumprod(g_a_stage_b, axis=0) if m_stages > 0 else np.empty((0, *batch_shape))
        g_t_cum_to_stage = rf_res.g_t_cum_to_stage
        cum_gt = g_t_cum_to_stage
        cum_t_rx = np.cumsum(delta_t_stage, axis=0) if m_stages > 0 else np.empty((0, *batch_shape))
        cum_nf_db = lin_to_db(1.0 + cum_t_rx / T0_K)

        s11_stage = (
            rf_res.s_stages[..., 0, 0] if m_stages > 0 else np.empty((0, *batch_shape), dtype=np.complex128)
        )
        gamma_in_stage = rf_res.gamma_in_stage
        g_a_stage = g_a_stage_b
        p_del_stage_w = rf_res.p_del_stage
        v_port_stage = rf_res.v_port_stage
        i_port_stage = rf_res.i_port_stage
        g_t_tot = np.where(~osc_mask, rf_res.g_t_tot, np.nan)
        p_del_load_w = np.where(~osc_mask, rf_res.p_del_load, np.nan)

        freqs_if = freqs_rf
        freqs_if1 = None
        freqs_if2 = None
        freqs_im = None
        rf_im_res = None
        if_res = None
        if2_res = None
        segment_results = [rf_res]
        stage_freqs_hz = [freqs_rf] * m_stages
        noise_leaf_freqs = {"sig": freqs_rf}
        s21_casc_complex = np.broadcast_to(rf_res.s_casc[..., 1, 0], batch_shape)
        group_delay_tot_s = np.broadcast_to(rf_res.group_delay_s, batch_shape)
        image1_nf_pct = image_nf_contrib_pct
        image2_nf_pct = np.where(osc_mask, np.nan, 0.0)
        image1_tsys_pct = image_t_sys_contrib_pct
        image2_tsys_pct = np.where(osc_mask, np.nan, 0.0)
        g_a_tot_final = rf_res.g_a_tot

    # -----------------------------------------------------------------------
    # Case B: Single-Superheterodyne (M = 1 mixer)
    # -----------------------------------------------------------------------
    elif n_mix == 1:
        mixer = mixers[0]
        mixer_idx = mixer_indices[0]
        rf_stages = segments[0].stages
        if_stages = segments[1].stages
        freqs_if, freqs_im = map_single_mixer_freqs(freqs_rf, mixer)

        gamma_s_im = _resolve_ant_gamma(chain, freqs_im, gamma_s)
        t_ant_im = _resolve_ant_noise(chain, freqs_im, t_ant_im_k)
        s11_m, s22_m, s21_m_sq = _mixer_ports_and_gain(mixer, temp_c)

        rf_bank_locks = _resolve_signal_bank_branches(rf_stages, freqs_rf) or None
        rf_sig = evaluate_linear_segment(
            rf_stages, freqs_rf, gamma_s=gamma_s_sig, gamma_l=s11_m, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism
        )
        rf_im = evaluate_linear_segment(
            rf_stages,
            freqs_im,
            gamma_s=gamma_s_im,
            gamma_l=s11_m,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=rf_bank_locks or None,
        )
        warnings.extend(rf_sig.warnings)
        warnings.extend(rf_im.warnings)

        gamma_s_m_sig = rf_sig.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_sig, rf_sig.g_a_tot.shape)
        gamma_s_m_im = rf_im.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_im, rf_im.g_a_tot.shape)
        warnings.extend(_check_passive_mixer_reactive_image(mixer, rf_stages, gamma_s_m_im))

        g_ca_mix_sig = (
            s21_m_sq
            * (1.0 - np.abs(gamma_s_m_sig) ** 2)
            / np.maximum((np.abs(1.0 - s11_m * gamma_s_m_sig) ** 2) * (1.0 - abs(s22_m) ** 2), 1e-30)
        )
        p_avail_s_b = np.broadcast_to(np.asarray(p_avail_s_w, dtype=float), rf_sig.g_a_tot.shape)
        p_avail_if = p_avail_s_b * rf_sig.g_a_tot * g_ca_mix_sig
        p_avail_if_safe = np.where(np.isfinite(p_avail_if) & (p_avail_if >= 0.0), p_avail_if, 0.0)

        z0_if = mixer.if_z0_ohm
        gamma_l_eff = _resolve_final_load_gamma(chain, if_stages, freqs_if, gamma_l, z0_if)
        if_res = evaluate_linear_segment(
            if_stages,
            freqs_if,
            gamma_s=s22_m,
            gamma_l=gamma_l_eff,
            p_avail_s_w=p_avail_if_safe,
            z0_ohm=z0_if,
            temp_c=temp_c,
            conservatism=conservatism,
        )
        warnings.extend(if_res.warnings)

        batch_shape = np.broadcast_shapes(rf_sig.g_a_tot.shape, rf_im.g_a_tot.shape, if_res.g_a_tot.shape)
        osc_mask = (
            np.broadcast_to(rf_sig.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(rf_im.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(if_res.oscillation_hazard_mask, batch_shape)
        )

        t_ant_sig_b = np.broadcast_to(t_ant_sig, batch_shape)
        t_ant_im_b = np.broadcast_to(t_ant_im, batch_shape)
        t_ieee_b = np.full(batch_shape, T0_K, dtype=float)

        n_rf, n_if = len(rf_stages), len(if_stages)
        m_stages = len(chain.stages)

        t_e_rf_sig, g_a_rf_sig_b, w_rf = _eval_segment_noise_temps(
            rf_stages, freqs_rf, rf_sig, batch_shape, temp_c, collect_warnings=True, conservatism=conservatism
        )
        t_e_rf_im, g_a_rf_im_b, w_rf_im = _eval_segment_noise_temps(
            rf_stages, freqs_im, rf_im, batch_shape, temp_c, collect_warnings=True, conservatism=conservatism
        )
        warnings.extend(w_rf)
        warnings.extend(w_rf_im)

        t_out_rf_sig_ieee, g_a_pre_rf = _propagate_segment_noise(t_ieee_b, g_a_rf_sig_b, t_e_rf_sig, rf_stages, temp_c)
        t_out_rf_sig_op, _ = _propagate_segment_noise(t_ant_sig_b, g_a_rf_sig_b, t_e_rf_sig, rf_stages, temp_c)
        t_out_rf_im_ieee, _ = _propagate_segment_noise(t_ieee_b, g_a_rf_im_b, t_e_rf_im, rf_stages, temp_c)
        t_out_rf_im_op, _ = _propagate_segment_noise(t_ant_im_b, g_a_rf_im_b, t_e_rf_im, rf_stages, temp_c)

        t_mix_val, w_mix = _mixer_equiv_noise_temp(mixer, temp_c, freqs_in_hz=freqs_rf)
        warnings.extend(w_mix)
        t_mix_equiv = np.broadcast_to(np.asarray(t_mix_val, dtype=float), batch_shape).copy()
        r_irm = 10.0 ** (mixer.r_irm_db / 10.0)
        g_ca_mix_b = np.where(osc_mask, np.nan, np.broadcast_to(g_ca_mix_sig, batch_shape))

        t_out_m_ieee = g_ca_mix_b * (t_out_rf_sig_ieee + t_out_rf_im_ieee / r_irm + t_mix_equiv)
        t_out_m_op = g_ca_mix_b * (t_out_rf_sig_op + t_out_rf_im_op / r_irm + t_mix_equiv)

        t_e_if, g_a_if_b, w_if = _eval_segment_noise_temps(
            if_stages, freqs_if, if_res, batch_shape, temp_c, collect_warnings=True, conservatism=conservatism
        )
        warnings.extend(w_if)
        t_out_tot_ieee, g_a_pre_if = _propagate_segment_noise(t_out_m_ieee, g_a_if_b, t_e_if, if_stages, temp_c)
        t_out_tot_op, _ = _propagate_segment_noise(t_out_m_op, g_a_if_b, t_e_if, if_stages, temp_c)

        g_a_rf_tot = np.broadcast_to(rf_sig.g_a_tot, batch_shape)
        g_a_if_tot = np.broadcast_to(if_res.g_a_tot, batch_shape)
        g_a_tot_chain = np.where(osc_mask, np.nan, g_a_rf_tot * g_ca_mix_b * g_a_if_tot)
        g_a_tot_safe = np.where(~osc_mask & (g_a_tot_chain > 0.0), g_a_tot_chain, np.nan)

        t_rx_ieee = t_out_tot_ieee / g_a_tot_safe - T0_K
        f_rx_ieee = 1.0 + t_rx_ieee / T0_K
        nf_ieee_db = lin_to_db(f_rx_ieee)
        t_sys_k = t_out_tot_op / g_a_tot_safe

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

        delta_t_stage = np.where(g_a_pre_tot > 0.0, t_e_stage / np.maximum(g_a_pre_tot, 1e-300), np.nan)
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

        p_del_load_w = np.where(~osc_mask, np.broadcast_to(if_res.p_del_load, batch_shape), np.nan)
        g_t_tot = np.where(~osc_mask, np.broadcast_to(if_res.p_del_load, batch_shape) / pa_safe, np.nan)

        cum_ga = np.cumprod(g_a_stage, axis=0)
        cum_gt = g_t_cum_to_stage
        cum_t_rx = np.cumsum(delta_t_stage, axis=0)
        cum_t_rx[mixer_idx:] = cum_t_rx[mixer_idx:] + delta_t_image_ieee[None, ...]
        cum_nf_db = lin_to_db(1.0 + cum_t_rx / T0_K)

        h_m, tau_m = _stitch_mixer_phase_and_delay(
            np.broadcast_to(rf_sig.s_casc[..., 1, 0], batch_shape),
            np.broadcast_to(rf_sig.group_delay_s, batch_shape),
            mixer,
            freqs_if,
            s21_m_sq,
        )
        s21_casc_complex = h_m * np.broadcast_to(if_res.s_casc[..., 1, 0], batch_shape)
        if mixer.lo_mode == "tuned_if" and if_stages:
            assert mixer.if_freq_hz is not None
            tau_if_s = _eval_local_if_group_delay_s(
                if_stages,
                float(mixer.if_freq_hz),
                gamma_s=s22_m,
                gamma_l_fn=lambda f_loc: _resolve_final_load_gamma(chain, if_stages, f_loc, gamma_l, z0_if),
                z0_ohm=z0_if,
                temp_c=temp_c,
                conservatism=conservatism,
            )
            group_delay_tot_s = tau_m + tau_if_s
        else:
            group_delay_tot_s = tau_m + np.broadcast_to(if_res.group_delay_s, batch_shape)

        rf_res = rf_sig
        rf_im_res = rf_im
        if2_res = None
        freqs_if1 = freqs_if
        freqs_if2 = None
        segment_results = [rf_sig, if_res]
        stage_freqs_hz = [*([freqs_rf] * n_rf), freqs_rf, *([freqs_if] * n_if)]
        noise_leaf_freqs = {"sig": freqs_rf, "im1": freqs_im}
        image1_nf_pct = image_nf_contrib_pct
        image2_nf_pct = np.where(osc_mask, np.nan, 0.0)
        image1_tsys_pct = image_t_sys_contrib_pct
        image2_tsys_pct = np.where(osc_mask, np.nan, 0.0)
        g_a_tot_final = g_a_tot_safe

    # -----------------------------------------------------------------------
    # Case C: Dual-Superheterodyne (M = 2 mixers, 4-leaf noise recursion)
    # -----------------------------------------------------------------------
    else:
        mix1, mix2 = mixers[0], mixers[1]
        m1_idx, m2_idx = mixer_indices[0], mixer_indices[1]
        rf_stages = segments[0].stages
        if1_stages = segments[1].stages
        if2_stages = segments[2].stages

        # Map signal path RF -> IF1 -> IF2 and Mixer-1 image + Mixer-2 image
        f_lo1 = resolve_mixer_lo_freqs_hz(freqs_rf, mix1)
        freqs_if1, freqs_im1 = map_single_mixer_freqs(freqs_rf, mix1)
        freqs_if2, freqs_if1_im2 = map_single_mixer_freqs(freqs_if1, mix2, allow_nonpositive_image=True)
        freqs_im2_sig, freqs_im2_im1 = _map_if_to_rf_pair(
            np.maximum(freqs_if1_im2, 1.0), mix1, lo_freqs_hz=f_lo1
        )
        rf_bank_locks = _resolve_signal_bank_branches(rf_stages, freqs_rf) or None
        if1_bank_locks = _resolve_signal_bank_branches(if1_stages, freqs_if1) or None

        s11_m1, s22_m1, s21_m1_sq = _mixer_ports_and_gain(mix1, temp_c)
        s11_m2, s22_m2, s21_m2_sq = _mixer_ports_and_gain(mix2, temp_c)

        # 1. Forward Signal Wave Handoffs: RF -> Mix1 -> IF1 -> Mix2 -> IF2
        rf_sig = evaluate_linear_segment(
            rf_stages, freqs_rf, gamma_s=gamma_s_sig, gamma_l=s11_m1, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism
        )
        warnings.extend(rf_sig.warnings)
        gamma_s_m1_sig = rf_sig.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_sig, rf_sig.g_a_tot.shape)
        g_ca_m1_sig = (
            s21_m1_sq
            * (1.0 - np.abs(gamma_s_m1_sig) ** 2)
            / np.maximum((np.abs(1.0 - s11_m1 * gamma_s_m1_sig) ** 2) * (1.0 - abs(s22_m1) ** 2), 1e-30)
        )
        p_avail_s_b = np.broadcast_to(np.asarray(p_avail_s_w, dtype=float), rf_sig.g_a_tot.shape)
        p_avail_if1 = p_avail_s_b * rf_sig.g_a_tot * g_ca_m1_sig
        p_avail_if1_safe = np.where(np.isfinite(p_avail_if1) & (p_avail_if1 >= 0.0), p_avail_if1, 0.0)

        z0_if1 = mix1.if_z0_ohm
        if1_sig = evaluate_linear_segment(
            if1_stages,
            freqs_if1,
            gamma_s=s22_m1,
            gamma_l=s11_m2,
            p_avail_s_w=p_avail_if1_safe,
            z0_ohm=z0_if1,
            temp_c=temp_c,
            conservatism=conservatism,
        )
        warnings.extend(if1_sig.warnings)
        gamma_s_m2_sig = (
            if1_sig.gamma_out_stage[-1] if if1_stages else np.broadcast_to(s22_m1, if1_sig.g_a_tot.shape)
        )
        g_ca_m2_sig = (
            s21_m2_sq
            * (1.0 - np.abs(gamma_s_m2_sig) ** 2)
            / np.maximum((np.abs(1.0 - s11_m2 * gamma_s_m2_sig) ** 2) * (1.0 - abs(s22_m2) ** 2), 1e-30)
        )
        p_avail_if2 = np.broadcast_to(p_avail_if1_safe, if1_sig.g_a_tot.shape) * if1_sig.g_a_tot * g_ca_m2_sig
        p_avail_if2_safe = np.where(np.isfinite(p_avail_if2) & (p_avail_if2 >= 0.0), p_avail_if2, 0.0)

        z0_if2 = mix2.if_z0_ohm
        gamma_l_eff = _resolve_final_load_gamma(chain, if2_stages, freqs_if2, gamma_l, z0_if2)
        if2_res = evaluate_linear_segment(
            if2_stages,
            freqs_if2,
            gamma_s=s22_m2,
            gamma_l=gamma_l_eff,
            p_avail_s_w=p_avail_if2_safe,
            z0_ohm=z0_if2,
            temp_c=temp_c,
            conservatism=conservatism,
        )
        warnings.extend(if2_res.warnings)

        # 2. Evaluate Image Paths across all remaining 2^2 - 1 = 3 RF leaves + IF1 image
        gamma_s_im1 = _resolve_ant_gamma(chain, freqs_im1, gamma_s)
        rf_im1 = evaluate_linear_segment(
            rf_stages,
            freqs_im1,
            gamma_s=gamma_s_im1,
            gamma_l=s11_m1,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=rf_bank_locks,
        )
        warnings.extend(rf_im1.warnings)
        gamma_s_m1_im = rf_im1.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_im1, rf_im1.g_a_tot.shape)
        warnings.extend(_check_passive_mixer_reactive_image(mix1, rf_stages, gamma_s_m1_im))

        # IF1-image path for Mixer 2 (evaluated strictly on physically valid > 0 Hz entries)
        if1_im2_valid = freqs_if1_im2 > 0.0
        f_if1_im2_safe = np.where(if1_im2_valid, freqs_if1_im2, 1.0)
        if1_im2 = _eval_masked_image_segment(
            if1_stages,
            f_if1_im2_safe,
            if1_im2_valid,
            gamma_s=s22_m1,
            gamma_l=s11_m2,
            p_avail_s_w=p_avail_s_w,
            z0_ohm=z0_if1,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=if1_bank_locks,
        )
        warnings.extend(if1_im2.warnings)
        gamma_s_m2_im = (
            if1_im2.gamma_out_stage[-1] if if1_stages else np.broadcast_to(s22_m1, if1_im2.g_a_tot.shape)
        )
        if np.any(if1_im2_valid):
            warnings.extend(_check_passive_mixer_reactive_image(mix2, if1_stages, gamma_s_m2_im[..., if1_im2_valid]))

        # RF leaves #3 (im2_sig) and #4 (im2_im1) evaluated strictly on valid > 0 Hz entries
        im2_sig_valid = if1_im2_valid & (freqs_im2_sig > 0.0)
        im2_im1_valid = if1_im2_valid & (freqs_im2_im1 > 0.0)
        f_im2_sig_safe = np.where(im2_sig_valid, freqs_im2_sig, 1.0)
        f_im2_im1_safe = np.where(im2_im1_valid, freqs_im2_im1, 1.0)

        gs_im2_sig = _resolve_ant_gamma(chain, f_im2_sig_safe, gamma_s)
        gs_im2_im1 = _resolve_ant_gamma(chain, f_im2_im1_safe, gamma_s)
        rf_im2_sig = _eval_masked_image_segment(
            rf_stages,
            f_im2_sig_safe,
            im2_sig_valid,
            gamma_s=gs_im2_sig,
            gamma_l=s11_m1,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=rf_bank_locks,
        )
        rf_im2_im1 = _eval_masked_image_segment(
            rf_stages,
            f_im2_im1_safe,
            im2_im1_valid,
            gamma_s=gs_im2_im1,
            gamma_l=s11_m1,
            p_avail_s_w=p_avail_s_w,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=rf_bank_locks,
        )
        warnings.extend(rf_im2_sig.warnings)
        warnings.extend(rf_im2_im1.warnings)

        # Unified batch shape & oscillation mask across signal AND all physically valid image leaves
        batch_shape = np.broadcast_shapes(
            rf_sig.g_a_tot.shape,
            rf_im1.g_a_tot.shape,
            if1_sig.g_a_tot.shape,
            if1_im2.g_a_tot.shape,
            rf_im2_sig.g_a_tot.shape,
            rf_im2_im1.g_a_tot.shape,
            if2_res.g_a_tot.shape,
        )
        osc_mask = (
            np.broadcast_to(rf_sig.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(rf_im1.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(if1_sig.oscillation_hazard_mask, batch_shape)
            | (np.broadcast_to(if1_im2.oscillation_hazard_mask, batch_shape) & if1_im2_valid)
            | (np.broadcast_to(rf_im2_sig.oscillation_hazard_mask, batch_shape) & im2_sig_valid)
            | (np.broadcast_to(rf_im2_im1.oscillation_hazard_mask, batch_shape) & im2_im1_valid)
            | np.broadcast_to(if2_res.oscillation_hazard_mask, batch_shape)
        )

        # 3. 4-Leaf Dual-Pass Noise Tree (SPEC Eq #3 & #4)
        leaves_ov = t_ant_leaves_k or {}
        t_ant_sig_b = np.broadcast_to(
            _resolve_ant_noise(chain, freqs_rf, leaves_ov.get("sig_sig", t_ant_k)), batch_shape
        )
        t_ant_im1_b = np.broadcast_to(
            _resolve_ant_noise(chain, freqs_im1, leaves_ov.get("sig_im1", t_ant_im_k)), batch_shape
        )
        t_ant_im2_sig_b = np.broadcast_to(
            _resolve_ant_noise(chain, f_im2_sig_safe, leaves_ov.get("im2_sig")), batch_shape
        )
        t_ant_im2_im1_b = np.broadcast_to(
            _resolve_ant_noise(chain, f_im2_im1_safe, leaves_ov.get("im2_im1")), batch_shape
        )
        t_ieee_b = np.full(batch_shape, T0_K, dtype=float)

        # RF stage noise temps across all 4 leaves
        t_e_rf_sig, g_a_rf_sig_b, w_rf = _eval_segment_noise_temps(
            rf_stages, freqs_rf, rf_sig, batch_shape, temp_c, collect_warnings=True, conservatism=conservatism
        )
        t_e_rf_im1, g_a_rf_im1_b, w_rf_im1 = _eval_segment_noise_temps(
            rf_stages, freqs_im1, rf_im1, batch_shape, temp_c, collect_warnings=True, conservatism=conservatism
        )
        t_e_rf_im2_s, g_a_rf_im2_s_b, w_rf_im2s = _eval_segment_noise_temps(
            rf_stages, f_im2_sig_safe, rf_im2_sig, batch_shape, temp_c, collect_warnings=bool(np.any(im2_sig_valid)), conservatism=conservatism
        )
        t_e_rf_im2_i, g_a_rf_im2_i_b, w_rf_im2i = _eval_segment_noise_temps(
            rf_stages, f_im2_im1_safe, rf_im2_im1, batch_shape, temp_c, collect_warnings=bool(np.any(im2_im1_valid)), conservatism=conservatism
        )
        warnings.extend(w_rf)
        warnings.extend(w_rf_im1)
        warnings.extend(w_rf_im2s)
        warnings.extend(w_rf_im2i)

        # Propagate RF segment on all 4 leaves (Pass 1 IEEE & Pass 2 Operating)
        t_out_rf_sig_ieee, g_a_pre_rf = _propagate_segment_noise(t_ieee_b, g_a_rf_sig_b, t_e_rf_sig, rf_stages, temp_c)
        t_out_rf_sig_op, _ = _propagate_segment_noise(t_ant_sig_b, g_a_rf_sig_b, t_e_rf_sig, rf_stages, temp_c)

        t_out_rf_im1_ieee, _ = _propagate_segment_noise(t_ieee_b, g_a_rf_im1_b, t_e_rf_im1, rf_stages, temp_c)
        t_out_rf_im1_op, _ = _propagate_segment_noise(t_ant_im1_b, g_a_rf_im1_b, t_e_rf_im1, rf_stages, temp_c)

        t_out_rf_im2s_ieee, _ = _propagate_segment_noise(t_ieee_b, g_a_rf_im2_s_b, t_e_rf_im2_s, rf_stages, temp_c)
        t_out_rf_im2s_op, _ = _propagate_segment_noise(t_ant_im2_sig_b, g_a_rf_im2_s_b, t_e_rf_im2_s, rf_stages, temp_c)

        t_out_rf_im2i_ieee, _ = _propagate_segment_noise(t_ieee_b, g_a_rf_im2_i_b, t_e_rf_im2_i, rf_stages, temp_c)
        t_out_rf_im2i_op, _ = _propagate_segment_noise(t_ant_im2_im1_b, g_a_rf_im2_i_b, t_e_rf_im2_i, rf_stages, temp_c)

        # Zero out non-physical negative/zero RF leaf mappings cleanly (terminated at T_phys)
        t_term_1 = _resolve_t_phys(mix1, temp_c)
        t_out_rf_im2s_ieee = np.where(im2_sig_valid, t_out_rf_im2s_ieee, t_term_1)
        t_out_rf_im2s_op = np.where(im2_sig_valid, t_out_rf_im2s_op, t_term_1)
        t_out_rf_im2i_ieee = np.where(im2_im1_valid, t_out_rf_im2i_ieee, t_term_1)
        t_out_rf_im2i_op = np.where(im2_im1_valid, t_out_rf_im2i_op, t_term_1)

        # Mixer 1 outputs at signal IF1 and Mixer-2-image IF1
        t_m1_val, w_m1 = _mixer_equiv_noise_temp(mix1, temp_c, freqs_in_hz=freqs_rf)
        t_m2_val, w_m2 = _mixer_equiv_noise_temp(mix2, temp_c, freqs_in_hz=freqs_if1)
        t_m1_image, w_m1_image = _mixer_noise_on_image(mix1, temp_c, freqs_im2_sig, im2_sig_valid)
        warnings.extend(w_m1_image)
        warnings.extend(w_m1)
        warnings.extend(w_m2)

        t_m1_equiv = np.broadcast_to(np.asarray(t_m1_val, dtype=float), batch_shape).copy()
        t_m2_equiv = np.broadcast_to(np.asarray(t_m2_val, dtype=float), batch_shape).copy()
        r_irm1 = 10.0 ** (mix1.r_irm_db / 10.0)
        r_irm2 = 10.0 ** (mix2.r_irm_db / 10.0)

        g_ca_m1_b = np.where(osc_mask, np.nan, np.broadcast_to(g_ca_m1_sig, batch_shape))
        g_ca_m2_b = np.where(osc_mask, np.nan, np.broadcast_to(g_ca_m2_sig, batch_shape))

        # Mixer 1 available conversion gain at im2_sig leaf
        gs_m1_im2s = (
            rf_im2_sig.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gs_im2_sig, rf_im2_sig.g_a_tot.shape)
        )
        g_ca_m1_im2s = np.where(
            im2_sig_valid,
            s21_m1_sq
            * (1.0 - np.abs(gs_m1_im2s) ** 2)
            / np.maximum((np.abs(1.0 - s11_m1 * gs_m1_im2s) ** 2) * (1.0 - abs(s22_m1) ** 2), 1e-30),
            0.0,
        )
        g_ca_m1_im2s_b = np.broadcast_to(g_ca_m1_im2s, batch_shape)

        # Signal branch exiting Mixer 1
        t_out_m1_sig_ieee = g_ca_m1_b * (t_out_rf_sig_ieee + t_out_rf_im1_ieee / r_irm1 + t_m1_equiv)
        t_out_m1_sig_op = g_ca_m1_b * (t_out_rf_sig_op + t_out_rf_im1_op / r_irm1 + t_m1_equiv)

        # Image-2 branch exiting Mixer 1 at f_IF1,im2 (feeds IF1 stopband at f_IF1,im2)
        t_out_m1_im2_ieee = np.where(
            im2_sig_valid,
            g_ca_m1_im2s_b * (t_out_rf_im2s_ieee + t_out_rf_im2i_ieee / r_irm1 + t_m1_image),
            t_term_1,
        )
        t_out_m1_im2_op = np.where(
            im2_sig_valid,
            g_ca_m1_im2s_b * (t_out_rf_im2s_op + t_out_rf_im2i_op / r_irm1 + t_m1_image),
            t_term_1,
        )

        # Propagate IF1 segment on both signal IF1 and Mixer-2 image IF1
        t_e_if1, g_a_if1_b, w_if1 = _eval_segment_noise_temps(
            if1_stages, freqs_if1, if1_sig, batch_shape, temp_c, collect_warnings=True, conservatism=conservatism
        )
        t_e_if1_im2, g_a_if1_im2_b, w_if1_im2 = _eval_segment_noise_temps(
            if1_stages, f_if1_im2_safe, if1_im2, batch_shape, temp_c, collect_warnings=bool(np.any(if1_im2_valid)), conservatism=conservatism
        )
        warnings.extend(w_if1)
        warnings.extend(w_if1_im2)

        t_out_if1_sig_ieee, g_a_pre_if1 = _propagate_segment_noise(t_out_m1_sig_ieee, g_a_if1_b, t_e_if1, if1_stages, temp_c)
        t_out_if1_sig_op, _ = _propagate_segment_noise(t_out_m1_sig_op, g_a_if1_b, t_e_if1, if1_stages, temp_c)

        t_out_if1_im2_ieee, _ = _propagate_segment_noise(t_out_m1_im2_ieee, g_a_if1_im2_b, t_e_if1_im2, if1_stages, temp_c)
        t_out_if1_im2_op, _ = _propagate_segment_noise(t_out_m1_im2_op, g_a_if1_im2_b, t_e_if1_im2, if1_stages, temp_c)

        t_term_if1 = _resolve_t_phys(mix2, temp_c)
        t_out_if1_im2_ieee = np.where(if1_im2_valid, t_out_if1_im2_ieee, t_term_if1)
        t_out_if1_im2_op = np.where(if1_im2_valid, t_out_if1_im2_op, t_term_if1)

        # Mixer 2 output at IF2
        t_out_m2_ieee = g_ca_m2_b * (t_out_if1_sig_ieee + t_out_if1_im2_ieee / r_irm2 + t_m2_equiv)
        t_out_m2_op = g_ca_m2_b * (t_out_if1_sig_op + t_out_if1_im2_op / r_irm2 + t_m2_equiv)

        # Propagate IF2 segment
        t_e_if2, g_a_if2_b, w_if2 = _eval_segment_noise_temps(
            if2_stages, freqs_if2, if2_res, batch_shape, temp_c, collect_warnings=True, conservatism=conservatism
        )
        warnings.extend(w_if2)

        t_out_tot_ieee, g_a_pre_if2 = _propagate_segment_noise(t_out_m2_ieee, g_a_if2_b, t_e_if2, if2_stages, temp_c)
        t_out_tot_op, _ = _propagate_segment_noise(t_out_m2_op, g_a_if2_b, t_e_if2, if2_stages, temp_c)

        g_a_rf_tot = np.broadcast_to(rf_sig.g_a_tot, batch_shape)
        g_a_if1_tot = np.broadcast_to(if1_sig.g_a_tot, batch_shape)
        g_a_if2_tot = np.broadcast_to(if2_res.g_a_tot, batch_shape)
        g_a_tot_chain = np.where(
            osc_mask, np.nan, g_a_rf_tot * g_ca_m1_b * g_a_if1_tot * g_ca_m2_b * g_a_if2_tot
        )
        g_a_tot_safe = np.where(~osc_mask & (g_a_tot_chain > 0.0), g_a_tot_chain, np.nan)

        t_rx_ieee = t_out_tot_ieee / g_a_tot_safe - T0_K
        f_rx_ieee = 1.0 + t_rx_ieee / T0_K
        nf_ieee_db = lin_to_db(f_rx_ieee)
        t_sys_k = t_out_tot_op / g_a_tot_safe

        # Assemble per-stage signal-path arrays across [RF, Mix1, IF1, Mix2, IF2]
        n_rf, n_if1, n_if2 = len(rf_stages), len(if1_stages), len(if2_stages)
        m_stages = len(chain.stages)
        g_a_stage = np.empty((m_stages, *batch_shape), dtype=float)
        t_e_stage = np.empty((m_stages, *batch_shape), dtype=float)
        g_a_pre_tot = np.empty((m_stages, *batch_shape), dtype=float)

        g_a_to_if1 = g_a_rf_tot * g_ca_m1_b
        g_a_to_m2 = g_a_to_if1 * g_a_if1_tot
        g_a_to_if2 = g_a_to_m2 * g_ca_m2_b

        if n_rf > 0:
            g_a_stage[:n_rf] = g_a_rf_sig_b
            t_e_stage[:n_rf] = t_e_rf_sig
            g_a_pre_tot[:n_rf] = g_a_pre_rf
        g_a_stage[m1_idx] = g_ca_m1_b
        t_e_stage[m1_idx] = t_m1_equiv
        g_a_pre_tot[m1_idx] = g_a_rf_tot
        if n_if1 > 0:
            g_a_stage[m1_idx + 1 : m2_idx] = g_a_if1_b
            t_e_stage[m1_idx + 1 : m2_idx] = t_e_if1
            g_a_pre_tot[m1_idx + 1 : m2_idx] = g_a_to_if1[None, ...] * g_a_pre_if1
        g_a_stage[m2_idx] = g_ca_m2_b
        t_e_stage[m2_idx] = t_m2_equiv
        g_a_pre_tot[m2_idx] = g_a_to_m2
        if n_if2 > 0:
            g_a_stage[m2_idx + 1 :] = g_a_if2_b
            t_e_stage[m2_idx + 1 :] = t_e_if2
            g_a_pre_tot[m2_idx + 1 :] = g_a_to_if2[None, ...] * g_a_pre_if2

        delta_t_stage = np.where(g_a_pre_tot > 0.0, t_e_stage / np.maximum(g_a_pre_tot, 1e-300), np.nan)
        delta_t_im1_ieee = t_out_rf_im1_ieee / (r_irm1 * np.maximum(g_a_rf_tot, 1e-300))
        delta_t_im1_op = t_out_rf_im1_op / (r_irm1 * np.maximum(g_a_rf_tot, 1e-300))
        delta_t_im2_ieee = t_out_if1_im2_ieee / (r_irm2 * np.maximum(g_a_to_m2, 1e-300))
        delta_t_im2_op = t_out_if1_im2_op / (r_irm2 * np.maximum(g_a_to_m2, 1e-300))

        delta_t_im_tot_ieee = delta_t_im1_ieee + delta_t_im2_ieee
        delta_t_im_tot_op = delta_t_im1_op + delta_t_im2_op

        nf_contrib_pct = np.where(
            np.isfinite(t_rx_ieee[None, ...]) & (t_rx_ieee[None, ...] > 0.0),
            100.0 * delta_t_stage / np.maximum(t_rx_ieee[None, ...], 1e-300),
            np.where(osc_mask[None, ...], np.nan, 0.0),
        )
        image1_nf_pct = np.where(
            np.isfinite(t_rx_ieee) & (t_rx_ieee > 0.0),
            100.0 * delta_t_im1_ieee / np.maximum(t_rx_ieee, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )
        image2_nf_pct = np.where(
            np.isfinite(t_rx_ieee) & (t_rx_ieee > 0.0),
            100.0 * delta_t_im2_ieee / np.maximum(t_rx_ieee, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )
        image_nf_contrib_pct = image1_nf_pct + image2_nf_pct

        t_sys_contrib_pct = np.where(
            np.isfinite(t_sys_k[None, ...]) & (t_sys_k[None, ...] > 0.0),
            100.0 * delta_t_stage / np.maximum(t_sys_k[None, ...], 1e-300),
            np.where(osc_mask[None, ...], np.nan, 0.0),
        )
        image1_tsys_pct = np.where(
            np.isfinite(t_sys_k) & (t_sys_k > 0.0),
            100.0 * delta_t_im1_op / np.maximum(t_sys_k, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )
        image2_tsys_pct = np.where(
            np.isfinite(t_sys_k) & (t_sys_k > 0.0),
            100.0 * delta_t_im2_op / np.maximum(t_sys_k, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )
        image_t_sys_contrib_pct = image1_tsys_pct + image2_tsys_pct
        antenna_t_sys_contrib_pct = np.where(
            np.isfinite(t_sys_k) & (t_sys_k > 0.0),
            100.0 * t_ant_sig_b / np.maximum(t_sys_k, 1e-300),
            np.where(osc_mask, np.nan, 0.0),
        )

        # Wave-derived delivered powers, G_T^(0..k-1), S11, Gamma_in, V/I across all stages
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

        a_m1 = np.broadcast_to(rf_sig.a_load, batch_shape)
        p_del_m1 = (np.abs(a_m1) ** 2) * (1.0 - abs(s11_m1) ** 2)
        p_del_stage_w[m1_idx] = p_del_m1
        g_t_cum_to_stage[m1_idx] = p_del_m1 / pa_safe
        s11_stage[m1_idx] = s11_m1
        gamma_in_stage[m1_idx] = s11_m1
        v_port_stage[m1_idx] = np.broadcast_to(rf_sig.v_port_load, batch_shape)
        i_port_stage[m1_idx] = np.broadcast_to(rf_sig.i_port_load, batch_shape)

        if n_if1 > 0:
            p_del_if1 = np.broadcast_to(if1_sig.p_del_stage, (n_if1, *batch_shape))
            p_del_stage_w[m1_idx + 1 : m2_idx] = p_del_if1
            g_t_cum_to_stage[m1_idx + 1 : m2_idx] = p_del_if1 / pa_safe[None, ...]
            s11_stage[m1_idx + 1 : m2_idx] = np.broadcast_to(if1_sig.s_stages[..., 0, 0], (n_if1, *batch_shape))
            gamma_in_stage[m1_idx + 1 : m2_idx] = np.broadcast_to(if1_sig.gamma_in_stage, (n_if1, *batch_shape))
            v_port_stage[m1_idx + 1 : m2_idx] = np.broadcast_to(if1_sig.v_port_stage, (n_if1, *batch_shape))
            i_port_stage[m1_idx + 1 : m2_idx] = np.broadcast_to(if1_sig.i_port_stage, (n_if1, *batch_shape))

        a_m2 = np.broadcast_to(if1_sig.a_load, batch_shape)
        p_del_m2 = (np.abs(a_m2) ** 2) * (1.0 - abs(s11_m2) ** 2)
        p_del_stage_w[m2_idx] = p_del_m2
        g_t_cum_to_stage[m2_idx] = p_del_m2 / pa_safe
        s11_stage[m2_idx] = s11_m2
        gamma_in_stage[m2_idx] = s11_m2
        v_port_stage[m2_idx] = np.broadcast_to(if1_sig.v_port_load, batch_shape)
        i_port_stage[m2_idx] = np.broadcast_to(if1_sig.i_port_load, batch_shape)

        if n_if2 > 0:
            p_del_if2 = np.broadcast_to(if2_res.p_del_stage, (n_if2, *batch_shape))
            p_del_stage_w[m2_idx + 1 :] = p_del_if2
            g_t_cum_to_stage[m2_idx + 1 :] = p_del_if2 / pa_safe[None, ...]
            s11_stage[m2_idx + 1 :] = np.broadcast_to(if2_res.s_stages[..., 0, 0], (n_if2, *batch_shape))
            gamma_in_stage[m2_idx + 1 :] = np.broadcast_to(if2_res.gamma_in_stage, (n_if2, *batch_shape))
            v_port_stage[m2_idx + 1 :] = np.broadcast_to(if2_res.v_port_stage, (n_if2, *batch_shape))
            i_port_stage[m2_idx + 1 :] = np.broadcast_to(if2_res.i_port_stage, (n_if2, *batch_shape))

        p_del_load_w = np.where(~osc_mask, np.broadcast_to(if2_res.p_del_load, batch_shape), np.nan)
        g_t_tot = np.where(~osc_mask, np.broadcast_to(if2_res.p_del_load, batch_shape) / pa_safe, np.nan)

        cum_ga = np.cumprod(g_a_stage, axis=0)
        cum_gt = g_t_cum_to_stage
        cum_t_rx = np.cumsum(delta_t_stage, axis=0)
        cum_t_rx[m1_idx:] = cum_t_rx[m1_idx:] + delta_t_im1_ieee[None, ...]
        cum_t_rx[m2_idx:] = cum_t_rx[m2_idx:] + delta_t_im2_ieee[None, ...]
        cum_nf_db = lin_to_db(1.0 + cum_t_rx / T0_K)

        # Eq #5 phase conjugation & positive additive group delay across both mixers
        h_m1, tau_m1 = _stitch_mixer_phase_and_delay(
            np.broadcast_to(rf_sig.s_casc[..., 1, 0], batch_shape),
            np.broadcast_to(rf_sig.group_delay_s, batch_shape),
            mix1,
            freqs_if1,
            s21_m1_sq,
        )
        h_if1 = h_m1 * np.broadcast_to(if1_sig.s_casc[..., 1, 0], batch_shape)
        if mix1.lo_mode == "tuned_if" and if1_stages:
            assert mix1.if_freq_hz is not None
            tau_if1_s = _eval_local_if_group_delay_s(
                if1_stages,
                float(mix1.if_freq_hz),
                gamma_s=s22_m1,
                gamma_l_fn=lambda _f: s11_m2,
                z0_ohm=z0_if1,
                temp_c=temp_c,
                conservatism=conservatism,
            )
            tau_if1 = tau_m1 + tau_if1_s
        else:
            tau_if1 = tau_m1 + np.broadcast_to(if1_sig.group_delay_s, batch_shape)
        h_m2, tau_m2 = _stitch_mixer_phase_and_delay(h_if1, tau_if1, mix2, freqs_if2, s21_m2_sq)
        s21_casc_complex = h_m2 * np.broadcast_to(if2_res.s_casc[..., 1, 0], batch_shape)
        if (mix1.lo_mode == "tuned_if" or mix2.lo_mode == "tuned_if") and if2_stages:
            f_if2_nom = float(freqs_if2[0])
            tau_if2_s = _eval_local_if_group_delay_s(
                if2_stages,
                f_if2_nom,
                gamma_s=s22_m2,
                gamma_l_fn=lambda f_loc: _resolve_final_load_gamma(chain, if2_stages, f_loc, gamma_l, z0_if2),
                z0_ohm=z0_if2,
                temp_c=temp_c,
                conservatism=conservatism,
            )
            group_delay_tot_s = tau_m2 + tau_if2_s
        else:
            group_delay_tot_s = tau_m2 + np.broadcast_to(if2_res.group_delay_s, batch_shape)

        rf_res = rf_sig
        rf_im_res = rf_im1
        if_res = if1_sig
        freqs_if = freqs_if2
        freqs_if1 = freqs_if1
        freqs_if2 = freqs_if2
        freqs_im = freqs_im1
        segment_results = [rf_sig, if1_sig, if2_res]
        stage_freqs_hz = [
            *([freqs_rf] * n_rf),
            freqs_rf,
            *([freqs_if1] * n_if1),
            freqs_if1,
            *([freqs_if2] * n_if2),
        ]
        noise_leaf_freqs = {
            "sig_sig": freqs_rf,
            "sig_im1": freqs_im1,
            "im2_sig": freqs_im2_sig,
            "im2_im1": freqs_im2_im1,
        }
        g_a_tot_final = g_a_tot_safe

    # -----------------------------------------------------------------------
    # Linearity Cascade (Eq #6), COMINT & Optional Pulsed-ELINT Sensitivity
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
        stage_freqs_hz,
        linearity_mode,
        invalid_mask=osc_mask,
    )
    warnings.extend(lin_warnings)
    warnings = _dedup_warnings(warnings)

    iip3_dbm = iip3_coh_dbm if linearity_mode == "coherent" else iip3_incoh_dbm
    iip2_dbm = iip2_coh_dbm if linearity_mode == "coherent" else iip2_incoh_dbm

    n_floor_rbw_w = K_BOLTZMANN * t_sys_k * chain.rbw_hz
    n_floor_rtbw_w = K_BOLTZMANN * t_sys_k * chain.rtbw_hz
    noise_floor_rbw_dbm = w_to_dbm(n_floor_rbw_w)
    noise_floor_rtbw_dbm = w_to_dbm(n_floor_rtbw_w)
    mds_rbw_dbm = noise_floor_rbw_dbm + chain.snr_min_db

    sfdr3_thermal_db = (2.0 / 3.0) * (iip3_dbm - noise_floor_rbw_dbm)
    sfdr2_thermal_db = 0.5 * (iip2_dbm - noise_floor_rbw_dbm)

    noise_floor_elint_dbm: np.ndarray | None = None
    mds_elint_dbm: np.ndarray | None = None
    if pulse_width_s is not None:
        elint_res = compute_pulsed_elint_sensitivity(t_sys_k, pulse_width_s, pd=pd, pfa=pfa, n_pulses=n_pulses)
        noise_floor_elint_dbm = elint_res.noise_floor_elint_dbm
        mds_elint_dbm = elint_res.mds_elint_dbm

    extrap_mask = np.zeros((freqs_rf.size,), dtype=bool)
    gain_extrap_mask = np.zeros((freqs_rf.size,), dtype=bool)
    noise_extrap_mask = np.zeros((freqs_rf.size,), dtype=bool)
    extrap_stages: dict[str, tuple[float, float]] = {}
    iip3_extrap_stages: dict[str, tuple[float, float]] = {}
    for seg_r in segment_results:
        if seg_r.extrapolated_mask is not None and seg_r.extrapolated_mask.shape == (freqs_rf.size,):
            extrap_mask |= seg_r.extrapolated_mask
            gain_extrap_mask |= seg_r.extrapolated_mask
        extrap_stages.update(seg_r.extrapolated_stages)
    if rf_im_res is not None:
        if rf_im_res.extrapolated_mask is not None and rf_im_res.extrapolated_mask.shape == (freqs_rf.size,):
            extrap_mask |= rf_im_res.extrapolated_mask
            noise_extrap_mask |= rf_im_res.extrapolated_mask
        extrap_stages.update(rf_im_res.extrapolated_stages)
    for w in warnings:
        if w.code in ("OOB_SPARAM_EXTRAPOLATED", "OOB_TABLE_EXTRAPOLATED", "OOB_NOISE_PARAM_EXTRAPOLATED") and w.details:
            f_lo = float(w.details.get("data_f_min_hz", 0.0))
            f_hi = float(w.details.get("data_f_max_hz", float("inf")))
            tbl = w.details.get("table")
            dom = w.details.get("domain")
            if w.stage_id:
                extrap_stages.setdefault(w.stage_id, (f_lo, f_hi))
                if tbl == "iip3_vs_freq_hz":
                    iip3_extrap_stages.setdefault(w.stage_id, (f_lo, f_hi))
                st_idx = next((idx for idx, s in enumerate(chain.stages) if s.id == w.stage_id), None)
                if st_idx is not None and st_idx < len(stage_freqs_hz):
                    f_local = stage_freqs_hz[st_idx]
                    if f_local.shape == (freqs_rf.size,):
                        m_loc = (f_local < f_lo) | (f_local > f_hi)
                        extrap_mask |= m_loc
                        if w.code == "OOB_SPARAM_EXTRAPOLATED":
                            gain_extrap_mask |= m_loc
                        if w.code == "OOB_NOISE_PARAM_EXTRAPOLATED" or tbl == "nf_vs_freq_hz" or dom == "noise":
                            noise_extrap_mask |= m_loc
                        if w.code == "OOB_NOISE_PARAM_EXTRAPOLATED" and not np.any(m_loc):
                            # Image leaf extrapolated noise block even though signal RF is in span
                            noise_extrap_mask |= True
            else:
                m_rf = (freqs_rf < f_lo) | (freqs_rf > f_hi)
                extrap_mask |= m_rf
                if w.code == "OOB_SPARAM_EXTRAPOLATED":
                    gain_extrap_mask |= m_rf
                if w.code == "OOB_NOISE_PARAM_EXTRAPOLATED" or tbl == "nf_vs_freq_hz" or dom == "noise":
                    noise_extrap_mask |= m_rf

    def _stage_requires_iip3(node: RFNode) -> bool:
        if node.bypassed:
            return False
        if isinstance(node, (LNA, Mixer)):
            return True
        if isinstance(node, SwitchedBank):
            return any(_stage_requires_iip3(sub) for br in node.branches for sub in br.stages)
        return False

    def _stage_has_iip3(node: RFNode) -> bool:
        if isinstance(node, SwitchedBank):
            req_subs = [sub for br in node.branches for sub in br.stages if _stage_requires_iip3(sub)]
            return all(_stage_has_iip3(sub) for sub in req_subs)
        return getattr(node, "iip3_dbm", None) is not None or bool(getattr(node, "iip3_vs_freq_hz", None))

    def _resolve_nf_source(node: RFNode) -> str:
        if _has_active_bank_branch(node):
            return "switched_bank_branch"
        if node.is_passive or node.bypassed:
            return "passive_thermal"
        if getattr(node, "nf_vs_freq_hz", None):
            return "nf_table"
        if (
            node.s_params is not None
            and node.s_params.f_min_db is not None
            and node.s_params.gamma_opt is not None
            and node.s_params.rn_ohm is not None
        ):
            return "touchstone_noise"
        if node.s2p_path is not None and load_touchstone_noise_si(node.s2p_path) is not None:
            return "touchstone_noise"
        if getattr(node, "f_min_db", None) is not None and getattr(node, "gamma_opt", None) is not None and getattr(node, "rn_ohm", None) is not None:
            return "scalar_noise_params"
        return "scalar_nf"

    iip3_missing_stages = [st.id for st in chain.stages if _stage_requires_iip3(st) and not _stage_has_iip3(st)]
    nf_source_by_stage = {st.id: _resolve_nf_source(st) for st in chain.stages}
    noise_source_unverified_stages = sorted(
        {
            w.stage_id
            for w in warnings
            if w.stage_id and w.code in ("BENCH_NF_SOURCE_UNKNOWN", "ACTIVE_MISMATCH_NF_UNCERTAINTY")
        }
    )

    eff_temp_corners = resolve_eval_temp_corners(temp_c=temp_c, conservatism=conservatism)
    p_scalar_id = float(p_avail_s_dbm) if np.ndim(p_avail_s_dbm) == 0 else None
    eval_id = build_evaluation_identity(
        kind="cascade",
        chain=chain,
        freqs_hz=freqs_rf,
        temp_c=temp_c,
        linearity_mode=linearity_mode,
        conservatism=conservatism,
        p_avail_s_dbm=p_scalar_id,
        extra={
            "pulse_width_s": pulse_width_s,
            "pd": float(pd),
            "pfa": float(pfa),
            "n_pulses": int(n_pulses),
        },
    )

    # Engine-owned per-stage level ladder, headroom & stress envelopes
    m_st = len(chain.stages)
    b_shape = g_t_tot.shape
    g_a_stage_db_arr = lin_to_db(g_a_stage) if m_st > 0 else np.empty((0, *b_shape), dtype=float)
    p_del_stage_dbm_arr = np.where(~osc_mask[None, ...], w_to_dbm(p_del_stage_w), np.nan)
    p_del_load_dbm_arr = np.where(~osc_mask, w_to_dbm(p_del_load_w), np.nan)
    stage_p_out_blk = np.empty((m_st, *b_shape), dtype=float)
    if m_st > 0:
        if m_st > 1:
            stage_p_out_blk[:-1] = p_del_stage_dbm_arr[1:]
        stage_p_out_blk[-1] = p_del_load_dbm_arr

    stage_ip1db_del = np.full((m_st, *b_shape), np.nan, dtype=float)
    stage_iip3_del = np.full((m_st, *b_shape), np.nan, dtype=float)
    stage_p1db_mgn = np.full((m_st, *b_shape), np.nan, dtype=float)
    stage_pmax_mgn = np.full((m_st, *b_shape), np.nan, dtype=float)
    for k_st, st in enumerate(chain.stages):
        if st.bypassed:
            continue
        m_50 = 1.0 - np.abs(s11_stage[k_st]) ** 2
        valid_m = np.isfinite(m_50) & (m_50 > 0.0) & (~osc_mask)
        safe_m = np.where(valid_m, m_50, 1.0)
        p1db_50 = getattr(st, "p1db_dbm", None)
        if p1db_50 is not None:
            ip1_k = np.where(valid_m, w_to_dbm(dbm_to_w(float(p1db_50)) * safe_m), np.nan)
            stage_ip1db_del[k_st] = ip1_k
            stage_p1db_mgn[k_st] = ip1_k - p_del_stage_dbm_arr[k_st]
        p_max_cw = getattr(st, "p_max_cw_dbm", None)
        if p_max_cw is not None:
            stage_pmax_mgn[k_st] = np.where(~osc_mask, float(p_max_cw) - p_del_stage_dbm_arr[k_st], np.nan)
        iip3_tbl = getattr(st, "iip3_vs_freq_hz", None)
        if iip3_tbl:
            f_st = stage_freqs_hz[k_st] if k_st < len(stage_freqs_hz) else freqs_rf
            iip3_w_k = _interp_power_table_w(iip3_tbl, f_st)
            stage_iip3_del[k_st] = np.where(valid_m, w_to_dbm(iip3_w_k * safe_m), np.nan)
        else:
            iip3_50 = getattr(st, "iip3_dbm", None)
            if iip3_50 is not None:
                stage_iip3_del[k_st] = np.where(valid_m, w_to_dbm(dbm_to_w(float(iip3_50)) * safe_m), np.nan)

    stage_v_peak = np.where(~osc_mask[None, ...], np.abs(v_port_stage), np.nan)
    stage_i_rms = np.where(~osc_mask[None, ...], np.abs(i_port_stage) / math.sqrt(2.0), np.nan)

    # Exact delivered thermal noise floor at each stage input + final load
    t_avail_nodes = np.empty((m_st + 1, *b_shape), dtype=float)
    ga_cum_nodes = np.ones((m_st + 1, *b_shape), dtype=float)
    t_curr = np.array(t_ant_sig_b, dtype=float, copy=True)
    ga_cum = np.ones(b_shape, dtype=float)
    for k_st in range(m_st):
        t_avail_nodes[k_st] = t_curr
        ga_cum_nodes[k_st] = ga_cum
        if k_st in mixer_indices:
            m_pos = mixer_indices.index(k_st)
            if m_pos == 0:
                img_pct_arr = image1_tsys_pct if image1_tsys_pct is not None else image_t_sys_contrib_pct
            else:
                img_pct_arr = image2_tsys_pct if image2_tsys_pct is not None else np.zeros_like(t_sys_k)
            t_im_fold = (img_pct_arr / 100.0) * t_sys_k
            t_curr = (t_curr + t_im_fold * ga_cum + t_e_stage[k_st]) * g_a_stage[k_st]
        else:
            t_curr = _advance_noise(t_curr, g_a_stage[k_st], t_e_stage[k_st], chain.stages[k_st], temp_c)
        ga_cum = ga_cum * g_a_stage[k_st]
    t_avail_nodes[m_st] = t_out_op if not mixer_indices else t_out_tot_op
    ga_cum_nodes[m_st] = ga_cum

    gt_nodes_lin = np.empty((m_st + 1, *b_shape), dtype=float)
    if m_st > 0:
        gt_nodes_lin[:m_st] = g_t_cum_to_stage
    gt_nodes_lin[m_st] = g_t_tot
    t_del_nodes = np.where(~osc_mask[None, ...], t_avail_nodes * (gt_nodes_lin / np.maximum(ga_cum_nodes, 1e-300)), np.nan)
    final_source = _mixer_ports_and_gain(mixers[-1], temp_c)[1] if mixers else gamma_s_sig
    final_ref = mixers[-1].if_z0_ohm if mixers else 50.0
    final_load = _resolve_final_load_gamma(chain, segments[-1].stages, freqs_if, gamma_l, final_ref)
    t_del_nodes[-1] = np.where(
        ~osc_mask, t_avail_nodes[-1] * _available_noise_to_load(segment_results[-1], final_source, final_load), np.nan,
    )
    stage_noise_rbw = w_to_dbm(K_BOLTZMANN * chain.rbw_hz * t_del_nodes)
    stage_noise_rtbw = w_to_dbm(K_BOLTZMANN * chain.rtbw_hz * t_del_nodes)
    stage_noise_elint = (
        w_to_dbm(K_BOLTZMANN * (1.0 / float(pulse_width_s)) * t_del_nodes)
        if pulse_width_s is not None
        else None
    )
    t_corner_scalar = float(eff_temp_corners[0])
    stage_p1db_tc = np.where(np.isfinite(stage_p1db_mgn), t_corner_scalar, np.nan)
    stage_pmax_tc = np.where(np.isfinite(stage_pmax_mgn), t_corner_scalar, np.nan)
    stage_vi_tc = np.where(np.isfinite(stage_v_peak), t_corner_scalar, np.nan)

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
        p_del_stage_dbm=p_del_stage_dbm_arr,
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
        p_del_load_dbm=p_del_load_dbm_arr,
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
        segment_results=segment_results,
        if2_segment_result=if2_res,
        freqs_if1_hz=freqs_if1,
        freqs_if2_hz=freqs_if2,
        noise_leaf_freqs_hz=noise_leaf_freqs,
        s21_casc_complex=s21_casc_complex,
        group_delay_tot_s=group_delay_tot_s,
        image1_nf_contrib_pct=image1_nf_pct,
        image2_nf_contrib_pct=image2_nf_pct,
        image1_t_sys_contrib_pct=image1_tsys_pct,
        image2_t_sys_contrib_pct=image2_tsys_pct,
        noise_floor_elint_dbm=noise_floor_elint_dbm,
        mds_elint_dbm=mds_elint_dbm,
        stage_freqs_hz=stage_freqs_hz,
        extrapolated_mask=extrap_mask,
        extrapolated_stages=extrap_stages,
        rbw_hz=float(chain.rbw_hz),
        rtbw_hz=float(chain.rtbw_hz),
        snr_min_db=float(chain.snr_min_db),
        evaluated_temp_corners_c=eff_temp_corners,
        elint_params=(pulse_width_s, float(pd), float(pfa), int(n_pulses)) if pulse_width_s is not None else None,
        eval_identity=eval_id,
        g_a_stage_db=g_a_stage_db_arr,
        stage_ip1db_del_dbm=stage_ip1db_del,
        stage_iip3_del_dbm=stage_iip3_del,
        stage_p_in_blocker_dbm=p_del_stage_dbm_arr,
        stage_p_out_blocker_dbm=stage_p_out_blk,
        stage_p1db_margin_db=stage_p1db_mgn,
        stage_p_max_cw_margin_db=stage_pmax_mgn,
        stage_v_peak_v=stage_v_peak,
        stage_i_rms_a=stage_i_rms,
        stage_noise_rbw_dbm=stage_noise_rbw,
        stage_noise_rtbw_dbm=stage_noise_rtbw,
        stage_noise_elint_dbm=stage_noise_elint,
        stage_p1db_worst_corner_c=stage_p1db_tc,
        stage_pmax_worst_corner_c=stage_pmax_tc,
        stage_vi_worst_corner_c=stage_vi_tc,
        gain_extrapolated_mask=gain_extrap_mask,
        noise_extrapolated_mask=noise_extrap_mask,
        noise_source_unverified_stages=noise_source_unverified_stages,
        iip3_missing_stages=iip3_missing_stages,
        iip3_extrapolated_stages=iip3_extrap_stages,
        nf_source_by_stage=nf_source_by_stage,
        final_segment_source_noise_k=(t_ant_sig_b if not mixer_indices else t_out_m_op if len(mixer_indices) == 1 else t_out_m2_op),
    )


# ---------------------------------------------------------------------------
# Full ADC Co-Design (docs/SPEC.md §6.1)
# ---------------------------------------------------------------------------
class ADCInterfaceResult(BaseModel):
    """Complete RF-to-ADC co-design evaluation (clipping, aliasing, SFDR, jitter)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    adc_id: str
    v_fs_die_pk_v: float
    p_fs_dbm: float
    adc_nsd_dbm_hz: float
    v_pk_hard_v: float
    v_pk_stat_v: float
    v_pk_dither_v: float
    v_rms_noise_v: float
    v_rms_barrage_v: float
    clipping_margin_hard_db: float
    clipping_margin_stat_db: float
    aliased_noise_psd_dbm_hz: float
    aliasing_penalty_db: float
    in_channel_aliasing_penalty_db: np.ndarray | None = None
    adc_loading_db: float
    nyquist_cochannel_leakage_dbm: float
    sfdr_adc_db: np.ndarray
    snr_jitter_db: np.ndarray
    dither_collision: bool
    nyquist_collisions_hz: list[float] = Field(default_factory=list)
    warnings: list[AuditWarning] = Field(default_factory=list)
    # Milestone 1: availability, temperature, grid & evidence provenance
    headroom_available: bool = True
    headroom_unavailable_reason: str | None = None
    evaluated_temp_c: float | None = None
    noise_grid_hz: np.ndarray | None = None
    tuned_freqs_rf_hz: np.ndarray | None = None
    stimulus_evidence_status: str = "IN_COVERAGE"
    wideband_noise_evidence_status: str = "IN_COVERAGE"
    affected_stages: list[str] = Field(default_factory=list)
    eval_identity: EvaluationIdentity | None = None


def _fold_freq_to_nyquist1(f_hz: float | np.ndarray, fs_hz: float) -> np.ndarray:
    """Mirror-fold any frequency f >= 0 into the first Nyquist zone [0, fs/2]."""
    return np.abs(np.asarray(f_hz, dtype=float) - fs_hz * np.round(np.asarray(f_hz, dtype=float) / fs_hz))


def _adc_analog_bw_mag_sq(adc: ADC, freqs_hz: np.ndarray) -> np.ndarray:
    """ADC analog front-end BW roll-off (Butterworth RLC + tiny aperture window, NO DAC sinc)."""
    ratio = freqs_hz / adc.f_adc_bw_hz
    h_bw_sq = 1.0 / (1.0 + ratio ** (2 * adc.bw_order))
    if adc.t_aperture_s > 0.0:
        h_bw_sq = h_bw_sq * (np.sinc(freqs_hz * adc.t_aperture_s) ** 2)
    return h_bw_sq


def _available_noise_to_load(
    segment: SegmentEvalResult, gamma_s: complex | np.ndarray, gamma_l: np.ndarray,
) -> np.ndarray:
    presented = segment.gamma_out_stage[-1] if segment.stage_ids else gamma_s
    return (1.0 - np.abs(presented)**2) * (1.0 - np.abs(gamma_l)**2) / (
        np.abs(1.0 - presented * gamma_l)**2
    )


def _adc_alias_penalty(
    freqs_hz: np.ndarray, psd: np.ndarray, victims_hz: np.ndarray, fs_hz: float,
) -> np.ndarray:
    """Compare folded PSD with the desired analog contributor at each tuned frequency."""
    penalty = np.full(victims_hz.shape, np.nan)
    count = int(freqs_hz[-1] / fs_hz) + 1
    if count > 10_000:
        return penalty
    offsets = np.arange(count + 1) * fs_hz
    for i, victim in enumerate(victims_hz):
        desired = float(np.interp(victim, freqs_hz, psd, left=0.0, right=0.0))
        if desired <= 0.0:
            continue
        folded = float(_fold_freq_to_nyquist1(victim, fs_hz))
        contributors = np.unique(np.concatenate((offsets + folded, offsets - folded)))
        aliased = np.interp(contributors, freqs_hz, psd, left=0.0, right=0.0).sum()
        penalty[i] = 10.0 * math.log10(max(1.0, aliased / desired))
    return penalty


def _cw_conversion_paths(
    input_hz: float, mixers: Sequence[Mixer],
) -> list[tuple[tuple[bool, ...], list[np.ndarray]]]:
    paths = [((), [np.array([input_hz])])]
    for mixer in mixers:
        next_paths = []
        lo = float(mixer.lo_freq_hz)
        for images, axes in paths:
            f = float(axes[-1][0])
            if mixer.mixing_mode == "sum":
                options = [(f + lo, False)]
                if f > 2 * lo:
                    options.append((f - lo, True))
            else:
                image = (f < lo) if mixer.lo_side == "low" else (f > lo)
                options = [(abs(f - lo), image)]
                if mixer.lo_side == "low":
                    options.append((f + lo, True))
            next_paths.extend(
                ((*images, image), [*axes, np.array([output])])
                for output, image in options if output > 0.0
            )
        paths = next_paths
    return paths


def _resolve_adc_sfdr_envelope(
    adc: ADC,
    freqs_in_hz: np.ndarray,
    p_in_dbfs: float | np.ndarray,
) -> np.ndarray:
    """Evaluate frequency- and power-indexed SFDR_ADC(f_in, P_in) envelope."""
    f_arr = np.asarray(freqs_in_hz, dtype=float)
    p_arr = np.broadcast_to(np.asarray(p_in_dbfs, dtype=float), f_arr.shape)
    if adc.sfdr_envelope:
        pts = np.asarray(adc.sfdr_envelope, dtype=float)
        # Nearest-neighbor / inverse-distance weighting on log10(f) and P_in
        lf_pts = np.log10(np.maximum(pts[:, 0], 1.0))
        p_pts = pts[:, 1]
        sfdr_pts = pts[:, 2]
        out = np.empty(f_arr.shape, dtype=float)
        for i, (f_val, p_val) in enumerate(zip(f_arr.flat, p_arr.flat)):
            d = np.hypot((math.log10(max(f_val, 1.0)) - lf_pts) / 0.5, (p_val - p_pts) / 10.0)
            w = 1.0 / np.maximum(d**2, 1e-12)
            out.flat[i] = float(np.sum(w * sfdr_pts) / np.sum(w))
        return out
    if adc.sfdr_vs_freq_hz:
        pairs = sorted(adc.sfdr_vs_freq_hz, key=lambda x: x[0])
        fp = np.array([x[0] for x in pairs], dtype=float)
        sp = np.array([x[1] for x in pairs], dtype=float)
        return np.interp(f_arr, fp, sp)
    return np.full(f_arr.shape, float(adc.sfdr_db), dtype=float)


def _park_tuned_if_mixers(chain: Chain, f_ref_rf_hz: float) -> Chain:
    """Park any tuned_if mixers at f_LO(f_ref) and lock SwitchedBanks to f_ref's branch."""
    f_curr = float(f_ref_rf_hz)
    new_stages: list[RFNode] = []
    changed = False
    for st in chain.stages:
        if isinstance(st, SwitchedBank) and not st.bypassed and st.active_branch_id is None:
            bid = st.select_branch_for_freq(f_curr).branch_id
            new_stages.append(st.model_copy(update={"active_branch_id": bid}))
            changed = True
        elif isinstance(st, Mixer) and not st.bypassed:
            if st.lo_mode == "tuned_if":
                f_lo_parked = float(resolve_mixer_lo_freqs_hz(np.array([f_curr], dtype=float), st)[0])
                new_stages.append(st.model_copy(update={"lo_mode": "fixed_lo", "lo_freq_hz": f_lo_parked}))
                assert st.if_freq_hz is not None
                f_curr = float(st.if_freq_hz)
                changed = True
            else:
                f_if_arr, _ = map_single_mixer_freqs(
                    np.array([f_curr], dtype=float), st, allow_nonpositive_image=True
                )
                f_curr = float(max(f_if_arr[0], 1.0))
                new_stages.append(st)
        else:
            new_stages.append(st)
    return chain.model_copy(update={"stages": new_stages}) if changed else chain


def evaluate_adc_interface(
    chain: Chain,
    freqs_rf_hz: np.ndarray,
    *,
    cw_blockers: Sequence[tuple[float, float]] = (),
    barrage_psd_dbm_hz: float | None = None,
    clock_jitter_s: float = 0.0,
    n_if_grid: int = 128,
    temp_c: float | None = None,
    nyquist_guard_frac: float = 0.05,
    conservatism: ConservatismConfig | None = None,
) -> ADCInterfaceResult:
    """Full RF-to-ADC co-design check across 0 -> f_ADC,BW (docs/SPEC.md §6.1).

    Evaluates:
    - Complex Gamma_L,ADC(f) behind Balun and analog BW roll-off (no DAC sinc null).
    - Dedicated post-mixer IF-domain frequency grid (0 -> f_ADC,BW) for superhet
      multi-Nyquist noise aliasing.
    - Direct-RF Nyquist-aliased out-of-band co-channel leakage (k*f_s +/- RTBW).
    - Die-pin voltage-domain composite clipping (deterministic V_pk,hard & statistical
      V_pk,stat for N_CW >= 4) against V_FS,die,pk = V_FS,pp / 2 using exact load
      voltage conversion Z_ref * |1 + Gamma_L|^2 / (1 - |Gamma_L|^2).
    - DITHER_BAND_COLLISION, NYQUIST_DEAD_ZONE_COLLISION, SFDR_ADC(f_in, P_in), and
      quadrature clock + internal aperture jitter SNR.
    """
    if chain.adc is None:
        raise ValueError(f"Chain '{chain.name}' has no ADC attached.")
    adc = chain.adc
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    warnings: list[AuditWarning] = []
    eff_temp_c = float(temp_c) if temp_c is not None else float(
        conservatism.temp_nom_c if conservatism is not None else T_REF_C
    )

    if adc.v_fs_pp_v is not None:
        v_fs_die_pk = 0.5 * float(adc.v_fs_pp_v)
        p_fs_w = (v_fs_die_pk**2) / (2.0 * float(adc.z_in_diff_ohm))
        p_fs_dbm = float(w_to_dbm(p_fs_w))
    elif adc.p_fs_dbm is not None:
        p_fs_dbm = float(adc.p_fs_dbm)
        v_fs_die_pk = math.sqrt(2.0 * float(adc.z_in_diff_ohm) * float(dbm_to_w(p_fs_dbm)))
    else:
        raise ValueError(f"ADC '{adc.id}' must define v_fs_pp_v or p_fs_dbm.")
    adc_nsd_dbm_hz = p_fs_dbm + float(adc.nsd_dbfs_hz)

    res = evaluate_cascade(
        chain,
        freqs_rf,
        p_avail_s_dbm=-30.0,
        temp_c=eff_temp_c,
        conservatism=conservatism,
    )
    warnings.extend(res.warnings)

    segments, mixers, _ = split_domain_segments(chain)
    n_mix = len(mixers)
    final_seg = segments[-1]
    z_in_final_seg = mixers[-1].if_z0_ohm if n_mix > 0 else 50.0
    z_load_final = res.segment_results[-1].z_ref_load

    has_tuned_if = any(m.lo_mode == "tuned_if" for m in mixers)
    f_ref_dwell = (
        float(cw_blockers[0][0])
        if has_tuned_if and cw_blockers and float(np.min(freqs_rf)) <= float(cw_blockers[0][0]) <= float(np.max(freqs_rf))
        else float(freqs_rf[freqs_rf.size // 2])
    )
    parked_chain = _park_tuned_if_mixers(chain, f_ref_dwell) if has_tuned_if else chain
    parked_mixers = split_domain_segments(parked_chain)[1]
    lo_at_dwell = [m.lo_freq_hz for m in parked_mixers]
    lock_freqs = [np.array([f_ref_dwell])]
    for mixer in parked_mixers:
        mapped, _ = map_single_mixer_freqs(lock_freqs[-1], mixer, allow_nonpositive_image=True)
        lock_freqs.append(mapped)

    # Integrate the receiver spectrum through the roll-off and its residual tail.
    bw = float(adc.f_adc_bw_hz)
    f_grid_lo = min(0.005 * bw, 1e6)
    f_upper = bw * {1: 1000.0, 2: 16.0, 3: 8.0, 4: 6.0}[adc.bw_order]
    f_grid = np.concatenate((
        np.linspace(f_grid_lo, bw, max(n_if_grid, 32)),
        np.geomspace(bw, f_upper, max(n_if_grid, 128))[1:],
    ))
    for stage in final_seg.stages:
        if stage.s_params is not None:
            knots = stage.s_params.freqs_hz
            f_grid = np.concatenate((f_grid, knots[(knots >= f_grid_lo) & (knots <= f_upper)]))
    if n_mix:
        half_rtbw = 0.5 * chain.rtbw_hz
        if_lo = float(np.min(res.freqs_if_hz)) - half_rtbw
        if_hi = float(np.max(res.freqs_if_hz)) + half_rtbw
        # Evaluate both sides of each discontinuity. A coarse grid can miss the entire IF window.
        breaks = np.array([np.nextafter(if_lo, -np.inf), if_lo, if_hi, np.nextafter(if_hi, np.inf)])
        f_grid = np.concatenate((f_grid, breaks[(breaks >= f_grid_lo) & (breaks <= f_upper)]))
    f_grid = np.unique(np.concatenate((f_grid, res.freqs_if_hz[
        (res.freqs_if_hz >= f_grid_lo) & (res.freqs_if_hz <= f_upper)
    ])))
    h_bw_grid = _adc_analog_bw_mag_sq(adc, f_grid)
    gamma_l_grid = adc_load_reflection_coeff(adc, f_grid, z_ref_load=z_load_final)

    wideband_warnings = _adc_load_scope_warnings(adc, f_grid)
    if n_mix == 0:
        grid_source = _resolve_ant_gamma(chain, f_grid, None)
        grid_res = evaluate_linear_segment(
            final_seg.stages,
            f_grid,
            gamma_s=grid_source,
            gamma_l=gamma_l_grid,
            temp_c=eff_temp_c,
            conservatism=conservatism,
        )
        t_ant_grid = _resolve_ant_noise(chain, f_grid, None)
        t_e_grid, g_a_grid, w_grid_noise = _eval_segment_noise_temps(
            final_seg.stages,
            f_grid,
            grid_res,
            (f_grid.size,),
            eff_temp_c,
            collect_warnings=True,
            conservatism=conservatism,
        )
        wideband_warnings.extend(grid_res.warnings)
        wideband_warnings.extend(w_grid_noise)
        t_out_grid, _ = _propagate_segment_noise(t_ant_grid, g_a_grid, t_e_grid, final_seg.stages, eff_temp_c)
        n0_grid_w_hz = K_BOLTZMANN * t_out_grid * _available_noise_to_load(
            grid_res, grid_source, gamma_l_grid,
        ) * h_bw_grid
    else:
        last_mix = mixers[-1]
        _, s22_last, _ = _mixer_ports_and_gain(last_mix, eff_temp_c)
        grid_res = evaluate_linear_segment(
            final_seg.stages,
            f_grid,
            gamma_s=s22_last,
            gamma_l=gamma_l_grid,
            z0_ohm=z_in_final_seg,
            temp_c=eff_temp_c,
            conservatism=conservatism,
        )
        in_if_band = (f_grid >= if_lo) & (f_grid <= if_hi)
        t_up_sig_arr = res.final_segment_source_noise_k
        t_up_sig_med = (
            float(np.median(t_up_sig_arr))
            if t_up_sig_arr is not None and np.all(np.isfinite(t_up_sig_arr)) else float("nan")
        )
        t_in_grid = np.where(in_if_band, t_up_sig_med, _resolve_t_phys(last_mix, eff_temp_c))

        t_e_grid, g_a_grid, w_grid_noise = _eval_segment_noise_temps(
            final_seg.stages,
            f_grid,
            grid_res,
            (f_grid.size,),
            eff_temp_c,
            collect_warnings=True,
            conservatism=conservatism,
        )
        wideband_warnings.extend(grid_res.warnings)
        wideband_warnings.extend(w_grid_noise)
        t_out_grid, _ = _propagate_segment_noise(t_in_grid, g_a_grid, t_e_grid, final_seg.stages, eff_temp_c)
        n0_grid_w_hz = K_BOLTZMANN * t_out_grid * _available_noise_to_load(
            grid_res, s22_last, gamma_l_grid,
        ) * h_bw_grid

    warnings.extend(wideband_warnings)

    # Validate passive die-pin load conversion & wideband noise grid finiteness
    headroom_available = True
    unavailable_reasons: list[str] = []

    if np.any(res.oscillation_hazard_mask) or (
        n_mix and (t_up_sig_arr is None or not np.all(np.isfinite(t_up_sig_arr)))
    ):
        headroom_available = False
        unavailable_reasons.append("Tuned cascade has oscillation hazard or non-finite source noise at its final segment.")

    if np.any(grid_res.oscillation_hazard_mask):
        headroom_available = False
        unavailable_reasons.append("Wideband ADC noise integration grid has oscillation hazard.")

    if not (np.all(np.isfinite(gamma_l_grid)) and np.all(np.abs(gamma_l_grid) < 1.0)):
        headroom_available = False
        unavailable_reasons.append("ADC load reflection Gamma_L(f) is non-finite or |Gamma_L| >= 1 (no passive voltage conversion).")
        k_v2_p = np.full_like(f_grid, np.nan, dtype=float)
    else:
        # Exact power-to-mean-square-voltage conversion: |V_rms|^2 / P_del = Z_ref * |1 + Gamma_L|^2 / (1 - |Gamma_L|^2)
        k_v2_p = z_load_final * (np.abs(1.0 + gamma_l_grid) ** 2) / (1.0 - np.abs(gamma_l_grid) ** 2)

    if not np.all(np.isfinite(n0_grid_w_hz)) or np.any(n0_grid_w_hz < 0.0):
        headroom_available = False
        unavailable_reasons.append("Wideband ADC noise grid produced non-finite or negative noise PSD.")

    alias_penalty_trace = np.full(res.freqs_if_hz.shape, np.nan)
    if headroom_available:
        p_noise_wideband_w = float(np.trapezoid(n0_grid_w_hz, f_grid))
        aliased_noise_w_hz = p_noise_wideband_w / (0.5 * adc.fs_hz)
        aliased_noise_psd_dbm_hz = float(w_to_dbm(aliased_noise_w_hz))
        alias_penalty_trace = _adc_alias_penalty(f_grid, n0_grid_w_hz, res.freqs_if_hz, adc.fs_hz)
        aliasing_penalty_db = float(np.max(alias_penalty_trace)) if np.all(np.isfinite(alias_penalty_trace)) else float("nan")
        if not math.isfinite(aliasing_penalty_db):
            warnings.append(AuditWarning(
                code="ADC_ALIAS_PENALTY_UNAVAILABLE", severity=WarningSeverity.WARNING, stage_id=adc.id,
                message="A tuned channel has unavailable reference noise or exceeds the modeled alias extent.",
            ))
        adc_loading_db = aliased_noise_psd_dbm_hz - adc_nsd_dbm_hz
        v_rms_noise_sq = float(np.trapezoid(k_v2_p * n0_grid_w_hz, f_grid))
        v_rms_noise_v = math.sqrt(v_rms_noise_sq) if (math.isfinite(v_rms_noise_sq) and v_rms_noise_sq >= 0.0) else float("nan")
        if not math.isfinite(v_rms_noise_v):
            headroom_available = False
            unavailable_reasons.append("Integrated die-pin RMS noise voltage is non-finite.")
    else:
        p_noise_wideband_w = float("nan")
        aliased_noise_psd_dbm_hz = float("nan")
        aliasing_penalty_db = float("nan")
        adc_loading_db = float("nan")
        v_rms_noise_v = float("nan")

    v_rms_barrage_v = 0.0
    if barrage_psd_dbm_hz is not None:
        if not headroom_available:
            v_rms_barrage_v = float("nan")
        else:
            barrage_gt = grid_res.g_t_tot
            if n_mix:
                barrage_gt = np.zeros_like(f_grid)
                for images, axes in _walk_conversion_paths(f_grid, parked_mixers, lo_at_dwell):
                    path_gt, _, path_warnings = _conversion_path_transfer(
                        parked_chain, axes, images, lock_freqs=lock_freqs,
                        temp_c=eff_temp_c, conservatism=conservatism,
                    )
                    barrage_gt += path_gt
                    wideband_warnings.extend(path_warnings)
                    warnings.extend(path_warnings)
            p_bar_w_hz = float(dbm_to_w(barrage_psd_dbm_hz)) * barrage_gt * h_bw_grid
            v_rms_bar_sq = float(np.trapezoid(k_v2_p * p_bar_w_hz, f_grid))
            if not (math.isfinite(v_rms_bar_sq) and v_rms_bar_sq >= 0.0):
                headroom_available = False
                unavailable_reasons.append("Integrated barrage voltage is non-finite.")
                v_rms_barrage_v = float("nan")
            else:
                v_rms_barrage_v = math.sqrt(v_rms_bar_sq)

    v_pk_dither_v = 0.0
    if adc.dither_power_dbfs is not None:
        v_rms_dither = math.sqrt(float(adc.z_in_diff_ohm) * float(dbm_to_w(p_fs_dbm + adc.dither_power_dbfs)))
        dither_crest_lin = 10.0 ** ((adc.dither_crest_db or 6.0) / 20.0)
        v_pk_dither_v = v_rms_dither * dither_crest_lin

    cw_v_pk_list: list[float] = []
    stimulus_warnings: list[AuditWarning] = []
    cochannel_leakage_w = 0.0
    f_tuned_fold = _fold_freq_to_nyquist1(res.freqs_if_hz, adc.fs_hz)
    f_fold_lo = float(np.min(f_tuned_fold)) - 0.5 * chain.rtbw_hz
    f_fold_hi = float(np.max(f_tuned_fold)) + 0.5 * chain.rtbw_hz

    for f_b, p_b_dbm in cw_blockers:
        if not (math.isfinite(f_b) and f_b > 0.0 and math.isfinite(p_b_dbm)):
            headroom_available = False
            unavailable_reasons.append(f"Invalid CW stimulus point (f={f_b}, P={p_b_dbm}).")
            continue
        f_b_arr = np.array([float(f_b)])
        p_b_w = float(dbm_to_w(p_b_dbm))
        if n_mix == 0:
            gl_b = adc_load_reflection_coeff(adc, f_b_arr, z_ref_load=z_load_final)
            seg_b = evaluate_linear_segment(
                final_seg.stages,
                f_b_arr,
                gamma_s=_resolve_ant_gamma(chain, f_b_arr, None),
                gamma_l=gl_b,
                p_avail_s_w=p_b_w,
                temp_c=eff_temp_c,
                conservatism=conservatism,
            )
            stimulus_warnings.extend(seg_b.warnings)
            if np.any(seg_b.oscillation_hazard_mask) or not np.all(np.isfinite(seg_b.v_port_load)):
                headroom_available = False
                unavailable_reasons.append(f"CW stimulus at {f_b/1e6:.2f} MHz encountered oscillation or non-finite port voltage.")
                continue
            v_die_pk = float(np.abs(seg_b.v_port_load[0])) * math.sqrt(float(_adc_analog_bw_mag_sq(adc, f_b_arr)[0]))
            p_del_b_w = float(seg_b.p_del_load[0]) * float(_adc_analog_bw_mag_sq(adc, f_b_arr)[0])
            f_b_fold = float(_fold_freq_to_nyquist1(f_b, adc.fs_hz))
            if f_b <= adc.f_adc_bw_hz * 2.0 and (f_fold_lo <= f_b_fold <= f_fold_hi):
                if f_b < float(np.min(freqs_rf)) - 0.5 * chain.rtbw_hz or f_b > float(np.max(freqs_rf)) + 0.5 * chain.rtbw_hz:
                    cochannel_leakage_w += p_del_b_w
        else:
            v_die_pk = 0.0
            tone_paths = _cw_conversion_paths(float(f_b), parked_mixers)
            if not tone_paths:
                stimulus_warnings.append(AuditWarning(
                    code="ADC_CW_CONVERSION_UNAVAILABLE", severity=WarningSeverity.WARNING, stage_id=adc.id,
                    freq_hz=float(f_b), message="CW stimulus has no modeled positive-frequency conversion path.",
                ))
                headroom_available = False
                unavailable_reasons.append(f"CW stimulus at {f_b/1e6:.2f} MHz has no modeled conversion path.")
                continue
            for images, axes in tone_paths:
                _, voltage, path_warnings = _conversion_path_transfer(
                    parked_chain, axes, images, lock_freqs=lock_freqs,
                    temp_c=eff_temp_c, conservatism=conservatism,
                )
                stimulus_warnings.extend(path_warnings)
                peak = float(voltage[0]) * math.sqrt(p_b_w * float(_adc_analog_bw_mag_sq(adc, axes[-1])[0]))
                if not math.isfinite(peak):
                    headroom_available = False
                    unavailable_reasons.append(f"CW stimulus at {f_b/1e6:.2f} MHz encountered invalid conversion.")
                else:
                    cw_v_pk_list.append(peak)
            continue
        if not math.isfinite(v_die_pk):
            headroom_available = False
            unavailable_reasons.append(f"Non-finite CW stimulus die-pin voltage at {f_b/1e6:.2f} MHz.")
            continue
        cw_v_pk_list.append(v_die_pk)

    warnings.extend(stimulus_warnings)

    if cochannel_leakage_w > 0.0:
        warnings.append(
            AuditWarning(
                code="NYQUIST_ALIASED_COCHANNEL_LEAKAGE",
                severity=WarningSeverity.WARNING,
                stage_id=adc.id,
                message=(
                    f"Direct-RF ADC '{adc.id}' receives {float(w_to_dbm(cochannel_leakage_w)):.1f} dBm "
                    "of out-of-band Nyquist-aliased co-channel blocker leakage inside k*fs +/- RTBW."
                ),
            )
        )

    if headroom_available:
        v_cw_sum = float(sum(cw_v_pk_list))
        v_cw_rms_sq = float(sum((v / math.sqrt(2.0)) ** 2 for v in cw_v_pk_list))
        v_pk_hard = v_cw_sum + v_pk_dither_v + adc.noise_crest_sigma * math.hypot(v_rms_noise_v, v_rms_barrage_v)
        v_pk_stat = v_pk_dither_v + adc.noise_crest_sigma * math.sqrt(v_cw_rms_sq + v_rms_noise_v**2 + v_rms_barrage_v**2)
        margin_hard_db = 20.0 * math.log10(v_fs_die_pk / max(v_pk_hard, 1e-30))
        margin_stat_db = 20.0 * math.log10(v_fs_die_pk / max(v_pk_stat, 1e-30))
        if margin_hard_db < 0.0:
            warnings.append(
                AuditWarning(
                    code="ADC_CLIPPING_EXCEEDED",
                    severity=WarningSeverity.CRITICAL if margin_stat_db < 0.0 else WarningSeverity.WARNING,
                    stage_id=adc.id,
                    message=(
                        f"ADC '{adc.id}' die-pin peak envelope ({v_pk_hard:.3f} Vpk) exceeds "
                        f"V_FS,die,pk ({v_fs_die_pk:.3f} Vpk) by {-margin_hard_db:.2f} dB."
                    ),
                    details={"clipping_margin_hard_db": margin_hard_db, "clipping_margin_stat_db": margin_stat_db},
                )
            )
    else:
        v_pk_hard = float("nan")
        v_pk_stat = float("nan")
        margin_hard_db = float("nan")
        margin_stat_db = float("nan")
        reason_str = "; ".join(unavailable_reasons)
        warnings.append(
            AuditWarning(
                code="ADC_HEADROOM_UNAVAILABLE",
                severity=WarningSeverity.WARNING,
                stage_id=adc.id,
                message=f"ADC clipping headroom unavailable: {reason_str}",
                details={"reasons": list(unavailable_reasons)},
            )
        )

    # 3. Dither band collision & Nyquist dead-zone guards
    dither_collision = False
    if adc.dither_band_hz is not None:
        d_pts = np.linspace(adc.dither_band_hz[0], adc.dither_band_hz[1], 17)
        d_fold = _fold_freq_to_nyquist1(d_pts, adc.fs_hz)
        if np.any((d_fold >= f_fold_lo) & (d_fold <= f_fold_hi)):
            dither_collision = True
            warnings.append(
                AuditWarning(
                    code="DITHER_BAND_COLLISION",
                    severity=WarningSeverity.WARNING,
                    stage_id=adc.id,
                    message=(
                        f"ADC '{adc.id}' folded dither band {adc.dither_band_hz} Hz overlaps "
                        "active tuned RTBW."
                    ),
                )
            )

    nyquist_collisions: list[float] = []
    if has_tuned_if:
        f_adc_lo = max(0.0, float(np.min(res.freqs_if_hz)) - 0.5 * chain.rtbw_hz)
        f_adc_hi = float(np.max(res.freqs_if_hz)) + 0.5 * chain.rtbw_hz
    else:
        f_adc_lo, f_adc_hi = float(np.min(res.freqs_if_hz)), float(np.max(res.freqs_if_hz))
    guard_hz = nyquist_guard_frac * 0.5 * adc.fs_hz
    k_nyq = 1
    while True:
        f_nyq = 0.5 * k_nyq * adc.fs_hz
        if f_nyq - guard_hz > f_adc_hi:
            break
        if (f_adc_lo - guard_hz) <= f_nyq <= (f_adc_hi + guard_hz):
            nyquist_collisions.append(float(f_nyq))
            warnings.append(
                AuditWarning(
                    code="NYQUIST_DEAD_ZONE_COLLISION",
                    severity=WarningSeverity.WARNING,
                    stage_id=adc.id,
                    freq_hz=float(f_nyq),
                    message=f"ADC '{adc.id}' tuned band overlaps Nyquist boundary k*fs/2 = {f_nyq/1e6:.2f} MHz.",
                )
            )
        k_nyq += 1

    # 4. SFDR envelope, quadrature jitter SNR & inert optional plugins
    finite_power = res.p_del_load_dbm[np.isfinite(res.p_del_load_dbm)]
    p_sig_dbfs = float(np.median(finite_power)) - p_fs_dbm if finite_power.size else float("-inf")
    sfdr_adc_db = _resolve_adc_sfdr_envelope(adc, res.freqs_if_hz, p_sig_dbfs)
    sigma_t_tot = math.hypot(clock_jitter_s, adc.sigma_t_int_s)
    if sigma_t_tot > 0.0:
        snr_jitter_db = -20.0 * np.log10(np.maximum(2.0 * np.pi * res.freqs_if_hz * sigma_t_tot, 1e-30))
    else:
        snr_jitter_db = np.full(res.freqs_if_hz.shape, np.inf, dtype=float)

    if adc.dnl_spur_floor_dbfs is not None:
        warnings.append(
            AuditWarning(
                code="ADC_DNL_SPUR_FLOOR",
                severity=WarningSeverity.INFO,
                stage_id=adc.id,
                message=f"Optional ADC DNL spur floor populated ({adc.dnl_spur_floor_dbfs:.1f} dBFS).",
            )
        )
    if adc.interleave_cal_poison_risk:
        warnings.append(
            AuditWarning(
                code="ADC_INTERLEAVE_CAL_POISON_RISK",
                severity=WarningSeverity.WARNING,
                stage_id=adc.id,
                message=f"ADC '{adc.id}' flagged for interleaving background-calibration poison risk.",
            )
        )

    warnings = _dedup_warnings(warnings)

    stim_codes = {"OOB_SPARAM_EXTRAPOLATED", "OOB_TABLE_EXTRAPOLATED", "OOB_NOISE_PARAM_EXTRAPOLATED", "BENCH_NF_SOURCE_UNKNOWN", "ACTIVE_MISMATCH_NF_UNCERTAINTY"}
    stim_flags = sorted({w.code for w in stimulus_warnings if w.code in stim_codes})
    wb_flags = sorted({w.code for w in wideband_warnings if w.code in stim_codes})
    if not headroom_available:
        stim_status = "UNAVAILABLE"
        wb_status = "UNAVAILABLE"
    else:
        stim_status = "; ".join(stim_flags) if stim_flags else "IN_COVERAGE"
        wb_status = "; ".join(wb_flags) if wb_flags else "IN_COVERAGE"

    affected_stages = sorted(
        {
            w.stage_id
            for w in [*stimulus_warnings, *wideband_warnings]
            if w.stage_id and w.code in stim_codes
        }
    )

    headroom_id = build_evaluation_identity(
        kind="adc_headroom",
        chain=chain,
        freqs_hz=freqs_rf,
        temp_c=eff_temp_c,
        conservatism=conservatism,
        extra={
            "cw_blockers": [(float(f), float(p)) for f, p in cw_blockers],
            "barrage_psd_dbm_hz": None if barrage_psd_dbm_hz is None else float(barrage_psd_dbm_hz),
            "clock_jitter_s": float(clock_jitter_s),
            "n_if_grid": int(n_if_grid),
            "nyquist_guard_frac": float(nyquist_guard_frac),
        },
    )

    coch_dbm = float(w_to_dbm(cochannel_leakage_w)) if cochannel_leakage_w > 0.0 else -np.inf
    return ADCInterfaceResult(
        adc_id=adc.id,
        v_fs_die_pk_v=v_fs_die_pk,
        p_fs_dbm=p_fs_dbm,
        adc_nsd_dbm_hz=adc_nsd_dbm_hz,
        v_pk_hard_v=v_pk_hard,
        v_pk_stat_v=v_pk_stat,
        v_pk_dither_v=v_pk_dither_v,
        v_rms_noise_v=v_rms_noise_v,
        v_rms_barrage_v=v_rms_barrage_v,
        clipping_margin_hard_db=margin_hard_db,
        clipping_margin_stat_db=margin_stat_db,
        aliased_noise_psd_dbm_hz=aliased_noise_psd_dbm_hz,
        aliasing_penalty_db=aliasing_penalty_db,
        in_channel_aliasing_penalty_db=alias_penalty_trace,
        adc_loading_db=adc_loading_db,
        nyquist_cochannel_leakage_dbm=coch_dbm,
        sfdr_adc_db=sfdr_adc_db,
        snr_jitter_db=snr_jitter_db,
        dither_collision=dither_collision,
        nyquist_collisions_hz=nyquist_collisions,
        warnings=warnings,
        headroom_available=headroom_available,
        headroom_unavailable_reason="; ".join(unavailable_reasons) if unavailable_reasons else None,
        evaluated_temp_c=eff_temp_c,
        noise_grid_hz=f_grid,
        tuned_freqs_rf_hz=freqs_rf,
        stimulus_evidence_status=stim_status,
        wideband_noise_evidence_status=wb_status,
        affected_stages=affected_stages,
        eval_identity=headroom_id,
    )


def evaluate_adc_headroom_corners(
    chain: Chain,
    freqs_rf_hz: np.ndarray,
    *,
    temp_corners_c: Sequence[float],
    cw_blockers: Sequence[tuple[float, float]] = (),
    barrage_psd_dbm_hz: float | None = None,
    clock_jitter_s: float = 0.0,
    n_if_grid: int = 128,
    nyquist_guard_frac: float = 0.05,
    conservatism: ConservatismConfig | None = None,
) -> tuple[dict[float, ADCInterfaceResult], ADCInterfaceResult, float]:
    """Evaluate explicit ADC clipping across temperature corners and return the worst-margin corner."""
    if not temp_corners_c:
        raise ValueError("temp_corners_c must contain at least one temperature.")
    per_corner: dict[float, ADCInterfaceResult] = {}
    for tc in temp_corners_c:
        per_corner[float(tc)] = evaluate_adc_interface(
            chain,
            freqs_rf_hz,
            cw_blockers=cw_blockers,
            barrage_psd_dbm_hz=barrage_psd_dbm_hz,
            clock_jitter_s=clock_jitter_s,
            n_if_grid=n_if_grid,
            temp_c=float(tc),
            nyquist_guard_frac=nyquist_guard_frac,
            conservatism=conservatism,
        )
    unavailable = [tc for tc, r in per_corner.items() if not r.headroom_available or not math.isfinite(r.clipping_margin_hard_db)]
    if unavailable:
        worst_tc = unavailable[0]
        return per_corner, per_corner[worst_tc], worst_tc
    worst_tc = min(per_corner.keys(), key=lambda tc: per_corner[tc].clipping_margin_hard_db)
    return per_corner, per_corner[worst_tc], worst_tc


# ---------------------------------------------------------------------------
# Sequential Large-Signal Compression & Tracking vs Dwell-Frozen AGC Sweeps
# ---------------------------------------------------------------------------
class CompressionSweepResult(BaseModel):
    """Sequential large-signal gain compression sweep across P_in."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freq_hz: float
    p_in_dbm: np.ndarray
    p_out_dbm: np.ndarray
    total_gain_db: np.ndarray
    total_compression_db: np.ndarray
    stage_ids: list[str]
    stage_compression_db: np.ndarray
    in_compression_mask: np.ndarray
    limiter_clamped_mask: np.ndarray
    warnings: list[AuditWarning] = Field(default_factory=list)


def _stage_large_signal_output(
    stage: RFNode,
    p_in_del_w: float,
    g_ss_lin: float,
    s11_mag: float,
) -> tuple[float, float, bool]:
    """Return (p_out_w, compression_db, clamped) for one stage under sequential drive.

    - LNA: 2-tone small-signal blocker suppression (P1dB_eff = P1dB_del - 3 dB).
    - Limiter: piecewise clamping above clamping_threshold_dbm toward flat_leakage_dbm.
    - Passive Mixer: LO-overdrive compression governed by min(P1dB_del, P_LO - 6 dB).
    """
    if stage.bypassed:
        return p_in_del_w * g_ss_lin, 0.0, False

    if isinstance(stage, Limiter):
        p_in_dbm = float(w_to_dbm(max(p_in_del_w, 1e-30)))
        if p_in_dbm <= stage.clamping_threshold_dbm:
            return p_in_del_w * g_ss_lin, 0.0, False
        p_flat_w = float(dbm_to_w(stage.flat_leakage_dbm))
        p_lin_w = p_in_del_w * g_ss_lin
        # Smoothly clamped piecewise ceiling at flat_leakage_dbm
        p_out_w = min(p_lin_w, p_flat_w)
        comp_db = max(0.0, 10.0 * math.log10(max(p_lin_w, 1e-30) / max(p_out_w, 1e-30)))
        return p_out_w, comp_db, True

    p1db_50 = getattr(stage, "p1db_dbm", None)
    if p1db_50 is None:
        return p_in_del_w * g_ss_lin, 0.0, False

    mismatch_50 = max(1.0 - s11_mag**2, 1e-30)
    p1db_del_w = float(dbm_to_w(float(p1db_50))) * mismatch_50

    if isinstance(stage, LNA):
        # 2-tone small-signal blocker suppression (~3 dB worse than 1-tone)
        p1db_eff_w = p1db_del_w * (10.0 ** (-3.0 / 10.0))
    elif isinstance(stage, Mixer) and stage.is_passive:
        lo_overdrive_w = float(dbm_to_w(stage.lo_drive_nom_dbm - 6.0))
        p1db_eff_w = min(p1db_del_w, lo_overdrive_w)
    else:
        p1db_eff_w = p1db_del_w

    # Calibrated smooth saturation curve (exact 1 dB gain drop at p_in_del_w == p1db_eff_w)
    # G_comp = G_ss / sqrt(1 + c * (P_in / P1dB)^2), where sqrt(1 + c) = 10^(1/10) -> c = 10^0.2 - 1
    c_coeff = 10.0**0.2 - 1.0
    g_ratio = 1.0 / math.sqrt(1.0 + c_coeff * ((p_in_del_w / max(p1db_eff_w, 1e-30)) ** 2))
    p_out_w = p_in_del_w * g_ss_lin * g_ratio
    comp_db = max(0.0, -10.0 * math.log10(max(g_ratio, 1e-30)))
    return p_out_w, comp_db, False


def evaluate_compression_sweep(
    chain: Chain,
    freq_hz: float,
    p_in_dbm_grid: Sequence[float] | np.ndarray,
    *,
    temp_c: float | None = None,
) -> CompressionSweepResult:
    """Evaluate sequential stage-by-stage large-signal gain compression (docs/SPEC.md §6.2)."""
    p_grid = np.asarray(p_in_dbm_grid, dtype=float)
    f_arr = np.array([float(freq_hz)])
    res_ss = evaluate_cascade(chain, f_arr, p_avail_s_dbm=-80.0, temp_c=temp_c)

    m_stages = len(chain.stages)
    n_pts = p_grid.size
    g_ss_tot_db = float(res_ss.g_t_tot_db[0])

    # Small-signal per-stage gain ratios from wave-derived G_T^(0..k-1)
    g_ss_stage = np.ones((m_stages,), dtype=float)
    for k in range(m_stages):
        g_in = float(res_ss.g_t_cum_to_stage[k, 0])
        g_out = float(res_ss.g_t_cum_to_stage[k + 1, 0]) if (k + 1) < m_stages else float(res_ss.g_t_tot[0])
        g_ss_stage[k] = g_out / max(g_in, 1e-30)
    g_pre_stage0 = float(res_ss.g_t_cum_to_stage[0, 0]) if m_stages > 0 else float(res_ss.g_t_tot[0])

    p_out_dbm = np.empty((n_pts,), dtype=float)
    tot_gain_db = np.empty((n_pts,), dtype=float)
    tot_comp_db = np.empty((n_pts,), dtype=float)
    stage_comp_db = np.zeros((m_stages, n_pts), dtype=float)
    in_comp_mask = np.zeros((n_pts,), dtype=bool)
    lim_clamp_mask = np.zeros((n_pts,), dtype=bool)

    for idx, p_in_dbm in enumerate(p_grid):
        p_curr_w = float(dbm_to_w(p_in_dbm)) * g_pre_stage0
        any_clamped = False
        for k, st in enumerate(chain.stages):
            p_curr_w, comp_k, clamped_k = _stage_large_signal_output(
                st,
                p_curr_w,
                float(g_ss_stage[k]),
                float(abs(res_ss.s11_stage[k, 0])),
            )
            stage_comp_db[k, idx] = comp_k
            any_clamped = any_clamped or clamped_k
        p_out_dbm[idx] = float(w_to_dbm(p_curr_w))
        tot_gain_db[idx] = p_out_dbm[idx] - float(p_in_dbm)
        tot_comp_db[idx] = max(0.0, g_ss_tot_db - tot_gain_db[idx])
        lim_clamp_mask[idx] = any_clamped
        in_comp_mask[idx] = any_clamped or (tot_comp_db[idx] > 1.0) or bool(np.any(stage_comp_db[:, idx] > 1.0))

    warnings = list(res_ss.warnings)
    if np.any(in_comp_mask):
        first_idx = int(np.argmax(in_comp_mask))
        warnings.append(
            AuditWarning(
                code="IN_COMPRESSION_LINEARITY_INVALID",
                severity=WarningSeverity.WARNING,
                freq_hz=float(freq_hz),
                message=(
                    f"Chain '{chain.name}' enters >1 dB compression or limiter clamping at "
                    f"P_in >= {p_grid[first_idx]:+.1f} dBm; small-signal IIP3/IIP2 is invalid."
                ),
                details={"p_in_onset_dbm": float(p_grid[first_idx])},
            )
        )

    return CompressionSweepResult(
        freq_hz=float(freq_hz),
        p_in_dbm=p_grid,
        p_out_dbm=p_out_dbm,
        total_gain_db=tot_gain_db,
        total_compression_db=tot_comp_db,
        stage_ids=[st.id for st in chain.stages],
        stage_compression_db=stage_comp_db,
        in_compression_mask=in_comp_mask,
        limiter_clamped_mask=lim_clamp_mask,
        warnings=warnings,
    )


class AGCSweepResult(BaseModel):
    """Tracking vs. dwell-frozen AGC power-transfer sweep across P_in."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freq_hz: float
    agc_dynamics: Literal["tracking", "dwell_frozen"]
    state_names: list[str]
    p_in_dbm: np.ndarray
    active_state_idx: np.ndarray
    p_out_dbm: np.ndarray
    gain_db: np.ndarray
    nf_ieee_db: np.ndarray
    mds_rbw_dbm: np.ndarray
    sfdr3_thermal_db: np.ndarray
    compression_db: np.ndarray
    clipping_margin_db: np.ndarray
    warnings: list[AuditWarning] = Field(default_factory=list)


def apply_agc_state(chain: Chain, state: AGCState) -> Chain:
    """Return a copy of ``chain`` with ``state`` DSA attenuations and bypass flags applied."""
    ch = chain
    bypass_set = set(state.bypassed_stage_ids)

    def _apply_to_node(st: RFNode) -> RFNode:
        updates: dict[str, Any] = {}
        if st.id in bypass_set and not st.bypassed:
            updates["bypassed"] = True
        elif st.id not in bypass_set and st.bypassed:
            updates["bypassed"] = False
        if isinstance(st, DSA) and st.id in state.dsa_attenuations_db:
            updates["attenuation_db"] = float(state.dsa_attenuations_db[st.id])
        if isinstance(st, SwitchedBank):
            new_branches = []
            branch_changed = False
            for br in st.branches:
                new_subs = [_apply_to_node(sub) for sub in br.stages]
                if any(ns is not os for ns, os in zip(new_subs, br.stages)):
                    branch_changed = True
                    new_branches.append(br.model_copy(update={"stages": new_subs}))
                else:
                    new_branches.append(br)
            if branch_changed:
                updates["branches"] = new_branches
        return st.model_copy(update=updates) if updates else st

    for st in chain.stages:
        updated = _apply_to_node(st)
        if updated is not st:
            ch = replace_stage(ch, st.id, updated)
    return ch


_apply_agc_state = apply_agc_state


def evaluate_agc_sweep(
    chain: Chain,
    freq_hz: float,
    p_in_dbm_grid: Sequence[float] | np.ndarray,
    agc_states: Sequence[AGCState],
    *,
    agc_dynamics: Literal["tracking", "dwell_frozen"] = "tracking",
    target_adc_backoff_db: float = 6.0,
    hysteresis_db: float = 2.0,
    frozen_state_idx: int = 0,
    temp_c: float | None = None,
) -> AGCSweepResult:
    """Evaluate AGC transfer curves under tracking or dwell_frozen dynamics (docs/SPEC.md §6.2)."""
    if len(agc_states) == 0:
        raise ValueError("evaluate_agc_sweep requires at least one AGCState.")
    p_grid = np.asarray(p_in_dbm_grid, dtype=float)
    f_arr = np.array([float(freq_hz)])

    state_chains = [_apply_agc_state(chain, st) for st in agc_states]
    state_casc = [evaluate_cascade(ch, f_arr, p_avail_s_dbm=-80.0, temp_c=temp_c) for ch in state_chains]
    # Order states from highest gain to lowest gain when tracking
    if agc_dynamics == "tracking":
        order = sorted(range(len(agc_states)), key=lambda i: float(state_casc[i].g_t_tot_db[0]), reverse=True)
        agc_states = [agc_states[i] for i in order]
        state_chains = [state_chains[i] for i in order]
        state_casc = [state_casc[i] for i in order]

    state_comp = [evaluate_compression_sweep(ch, freq_hz, p_grid, temp_c=temp_c) for ch in state_chains]

    p_fs_dbm = 10.0
    if chain.adc is not None:
        if chain.adc.v_fs_pp_v is not None:
            v_pk = 0.5 * float(chain.adc.v_fs_pp_v)
            p_fs_dbm = float(w_to_dbm((v_pk**2) / (2.0 * float(chain.adc.z_in_diff_ohm))))
        elif chain.adc.p_fs_dbm is not None:
            p_fs_dbm = float(chain.adc.p_fs_dbm)
    p_target_out = p_fs_dbm - float(target_adc_backoff_db)

    n_pts = p_grid.size
    active_idx = np.empty((n_pts,), dtype=int)
    p_out_dbm = np.empty((n_pts,), dtype=float)
    gain_db = np.empty((n_pts,), dtype=float)
    nf_db = np.empty((n_pts,), dtype=float)
    mds_dbm = np.empty((n_pts,), dtype=float)
    sfdr3_db = np.empty((n_pts,), dtype=float)
    comp_db = np.empty((n_pts,), dtype=float)
    clip_mgn_db = np.empty((n_pts,), dtype=float)
    warnings: list[AuditWarning] = []

    curr_state = max(0, min(frozen_state_idx, len(agc_states) - 1))
    for i in range(n_pts):
        if agc_dynamics == "tracking":
            # Step down in gain if output exceeds target; step up only after hysteresis margin
            while curr_state + 1 < len(agc_states) and state_comp[curr_state].p_out_dbm[i] > p_target_out:
                curr_state += 1
            while curr_state > 0 and state_comp[curr_state - 1].p_out_dbm[i] <= p_target_out - hysteresis_db:
                curr_state -= 1

        active_idx[i] = curr_state
        p_out_dbm[i] = float(state_comp[curr_state].p_out_dbm[i])
        gain_db[i] = float(state_comp[curr_state].total_gain_db[i])
        comp_db[i] = float(state_comp[curr_state].total_compression_db[i])
        nf_db[i] = float(state_casc[curr_state].nf_ieee_db[0])
        mds_dbm[i] = float(state_casc[curr_state].mds_rbw_dbm[0])
        sfdr3_db[i] = float(state_casc[curr_state].sfdr3_thermal_db[0])
        clip_mgn_db[i] = p_fs_dbm - p_out_dbm[i]

    if np.any(comp_db > 1.0):
        warnings.append(
            AuditWarning(
                code="IN_COMPRESSION_LINEARITY_INVALID",
                severity=WarningSeverity.WARNING,
                freq_hz=float(freq_hz),
                message=f"AGC sweep ({agc_dynamics}) experienced >1 dB compression (max {float(np.max(comp_db)):.2f} dB).",
            )
        )
    if np.any(clip_mgn_db < 0.0):
        warnings.append(
            AuditWarning(
                code="ADC_CLIPPING_EXCEEDED",
                severity=WarningSeverity.CRITICAL,
                freq_hz=float(freq_hz),
                message=f"ADC full-scale exceeded in AGC ({agc_dynamics}) mode (min margin {float(np.min(clip_mgn_db)):+.2f} dB).",
            )
        )

    return AGCSweepResult(
        freq_hz=float(freq_hz),
        agc_dynamics=agc_dynamics,
        state_names=[s.name for s in agc_states],
        p_in_dbm=p_grid,
        active_state_idx=active_idx,
        p_out_dbm=p_out_dbm,
        gain_db=gain_db,
        nf_ieee_db=nf_db,
        mds_rbw_dbm=mds_dbm,
        sfdr3_thermal_db=sfdr3_db,
        compression_db=comp_db,
        clipping_margin_db=clip_mgn_db,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Honest Multi-State Reverse-Path LPI / EMSEC Bounding (docs/SPEC.md §8.1)
# ---------------------------------------------------------------------------
class LPIStateEmission(BaseModel):
    """Single (gain state, emitter) reverse-path antenna emission audit record."""

    state_name: str
    emitter_id: str
    emitter_kind: str
    freq_hz: float
    source_power_dbm: float
    reverse_iso_db: float
    antenna_emission_dbm: float
    margin_db: float
    oob_s12_clamped: bool = False


class LPIAuditResult(BaseModel):
    """Honest multi-state reverse-path LPI/EMSEC bounding summary."""

    max_lpi_dbm: float
    pcb_isolation_floor_db: float
    emissions: list[LPIStateEmission]
    worst_case_emission_dbm: float
    worst_case_state_name: str
    worst_case_emitter_id: str
    worst_case_freq_hz: float
    margin_db: float
    compliant: bool
    audit_status: Literal["evaluated", "unevaluated_missing_inputs", "no_emitters"] = "evaluated"
    evaluated_temp_c: float | None = None
    unevaluated_emitters: list[str] = Field(default_factory=list)
    warnings: list[AuditWarning] = Field(default_factory=list)


def _reverse_path_loss_db(
    stages: Sequence[RFNode],
    freq_hz: float,
    pcb_isolation_floor_db: float,
    temp_c: float | None,
    *,
    bank_branch_overrides: Mapping[str, Sequence[str]] | None = None,
) -> tuple[float, bool, list[AuditWarning]]:
    """Evaluate reverse |S12|^2 attenuation strictly at ``freq_hz`` with OOB_S12_CLAMPED."""
    if len(stages) == 0:
        return 0.0, False, []
    f_arr = np.array([float(freq_hz)])
    seg = evaluate_linear_segment(
        stages,
        f_arr,
        temp_c=temp_c,
        bank_branch_overrides=bank_branch_overrides,
    )
    s12_mag = float(np.abs(seg.s_casc[0, 0, 1]))
    s12_db = 20.0 * math.log10(max(s12_mag, 1e-15))
    extrap = any(w.code == "OOB_SPARAM_EXTRAPOLATED" for w in seg.warnings)
    clamped = False
    warnings: list[AuditWarning] = []
    if s12_db < pcb_isolation_floor_db or extrap:
        s12_db = max(s12_db, pcb_isolation_floor_db)
        clamped = True
        warnings.append(
            AuditWarning(
                code="OOB_S12_CLAMPED",
                severity=WarningSeverity.WARNING,
                freq_hz=float(freq_hz),
                message=(
                    f"Reverse isolation at {freq_hz / 1e6:.2f} MHz bounded by PCB/cavity "
                    f"isolation floor ({pcb_isolation_floor_db:.1f} dB)."
                ),
            )
        )
    return s12_db, clamped, warnings


def evaluate_lpi_audit(
    chain: Chain,
    *,
    agc_states: Sequence[AGCState] | None = None,
    pcb_isolation_floor_db: float = -55.0,
    max_lpi_dbm: float = -90.0,
    include_lna_bypass_worst_case: bool = True,
    default_adc_kickback_dbm: float | None = None,
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
    freqs_rf_hz: Sequence[float] | np.ndarray | None = None,
) -> LPIAuditResult:
    """Audit reverse-path LO, sub-harmonic, and ADC kickback leakage across all states.

    docs/SPEC.md §8.1:
    - Evaluates evaluate_linear_segment strictly at f_LO, f_LO/N, and f_clk (never tuned f_RF).
    - Sweeps ALL AGC, DSA, and LNA-bypass states (capturing LNA-bypass reverse-isolation collapse).
    - Clamps missing/floor-limited reverse isolation to configurable pcb_isolation_floor_db
      and emits OOB_S12_CLAMPED.
    """
    if conservatism is not None:
        pcb_isolation_floor_db = max(pcb_isolation_floor_db, float(conservatism.pcb_isolation_floor_db))
        if temp_c is None:
            if conservatism.temp_corner == "min":
                temp_c = conservatism.temp_min_c
            elif conservatism.temp_corner in ("max", "worst"):
                temp_c = conservatism.temp_max_c
            else:
                temp_c = conservatism.temp_nom_c
    states: list[AGCState] = [AGCState(name="nominal")]
    if agc_states:
        states.extend(agc_states)
    if include_lna_bypass_worst_case:
        bypassable_lna_ids = [
            st.id for st in chain.stages if isinstance(st, LNA) and not st.bypassed
        ]
        if bypassable_lna_ids:
            states.append(AGCState(name="lna_bypass_worst_case", bypassed_stage_ids=bypassable_lna_ids))

    _, mixers, mixer_indices = split_domain_segments(chain)
    emissions: list[LPIStateEmission] = []
    warnings: list[AuditWarning] = []
    unevaluated_emitters: list[str] = []
    seen_clamped_freqs: set[float] = set()
    recorded_missing_adc_kickback = False

    for state in states:
        ch_state = _apply_agc_state(chain, state)
        segs_s, mixes_s, mix_idxs_s = split_domain_segments(ch_state)

        # 1. Mixer LO & Multiplier sub-harmonic emitters
        for m_i, (mix, m_idx) in enumerate(zip(mixes_s, mix_idxs_s)):
            upstream_rf = list(ch_state.stages[: mix_idxs_s[0]])
            # Determine spot or swept LO frequency samples
            if mix.lo_mode == "tuned_if":
                if freqs_rf_hz is not None:
                    f_arr = np.asarray(freqs_rf_hz, dtype=float)
                    f_lo_rf_pts = [float(np.min(f_arr)), float(0.5 * (np.min(f_arr) + np.max(f_arr))), float(np.max(f_arr))]
                else:
                    # Infer span from upstream SwitchedBank branches if available, else fallback to scalar lo_freq_hz
                    banks = [st for st in upstream_rf if isinstance(st, SwitchedBank) and not st.bypassed]
                    if banks:
                        b_lo = min(b.f_low_hz for bk in banks for b in bk.branches)
                        b_hi = max(b.f_high_hz for bk in banks for b in bk.branches)
                        f_lo_rf_pts = [b_lo, 0.5 * (b_lo + b_hi), b_hi]
                    else:
                        f_lo_rf_pts = []
                # Include SwitchedBank branch edges within span
                for st in upstream_rf:
                    if isinstance(st, SwitchedBank) and not st.bypassed and f_lo_rf_pts:
                        f_lo_s, f_hi_s = min(f_lo_rf_pts), max(f_lo_rf_pts)
                        for br in st.branches:
                            for edge in (br.f_low_hz, br.f_high_hz):
                                if f_lo_s <= edge <= f_hi_s:
                                    f_lo_rf_pts.append(float(edge))
                if f_lo_rf_pts:
                    rf_pts_arr = np.unique(np.asarray(f_lo_rf_pts, dtype=float))
                    in_pts_arr = rf_pts_arr.copy()
                    for prev_m in mixes_s[:m_i]:
                        in_pts_arr, _ = map_single_mixer_freqs(in_pts_arr, prev_m, allow_nonpositive_image=True)
                    lo_pts_arr = resolve_mixer_lo_freqs_hz(in_pts_arr, mix)
                    lo_samples: list[tuple[float | None, float]] = [
                        (float(r), float(l)) for r, l in zip(rf_pts_arr, lo_pts_arr)
                    ]
                else:
                    lo_samples = [(None, float(mix.lo_freq_hz))]
            else:
                lo_samples = [(None, float(mix.lo_freq_hz))]

            # Spot frequencies: f_LO and optional LO multiplier sub-harmonics f_LO/N
            emit_list: list[tuple[str, str, float | None, float, float]] = []
            for f_rf_sample, f_lo_sample in lo_samples:
                suffix = f"@{f_lo_sample/1e9:.2f}G" if (mix.lo_mode == "tuned_if" and len(lo_samples) > 1) else ""
                emit_list.append(
                    (
                        f"{mix.id}_LO{suffix}",
                        "lo_fundamental",
                        f_rf_sample,
                        float(f_lo_sample),
                        float(mix.lo_drive_nom_dbm - mix.lo_to_rf_iso_db),
                    )
                )
                if mix.lo_multiplier is not None:
                    n_mult = mix.lo_multiplier.factor
                    emit_list.append(
                        (
                            f"{mix.id}_LO_div{n_mult}{suffix}",
                            "lo_subharmonic",
                            f_rf_sample,
                            float(f_lo_sample) / float(n_mult),
                            float(
                                mix.lo_drive_nom_dbm
                                - mix.lo_multiplier.subharmonic_rejection_dbc
                                - mix.lo_to_rf_iso_db
                            ),
                        )
                    )

            for emit_id, emit_kind, f_rf_sample, f_emit, p_src_dbm in emit_list:
                rf_locks = (
                    _resolve_signal_bank_branches(upstream_rf, np.array([f_rf_sample], dtype=float))
                    if f_rf_sample is not None
                    else None
                )
                if m_i == 0:
                    s12_db, clamped, w_lpi = _reverse_path_loss_db(
                        upstream_rf,
                        f_emit,
                        pcb_isolation_floor_db,
                        temp_c,
                        bank_branch_overrides=rf_locks,
                    )
                else:
                    # LO2 propagates backward through IF1 -> Mixer 1 (rf_to_if_iso_db) -> RF
                    if1_stages = segs_s[1].stages
                    s12_if1_db, c_if1, w_if1 = _reverse_path_loss_db(
                        if1_stages, f_emit, pcb_isolation_floor_db, temp_c
                    )
                    s12_rf_db, c_rf, w_rf = _reverse_path_loss_db(
                        upstream_rf,
                        f_emit,
                        pcb_isolation_floor_db,
                        temp_c,
                        bank_branch_overrides=rf_locks,
                    )
                    s12_db = max(
                        s12_if1_db - mixes_s[0].rf_to_if_iso_db + s12_rf_db,
                        pcb_isolation_floor_db,
                    )
                    clamped = c_if1 or c_rf or (s12_db <= pcb_isolation_floor_db + 1e-9)
                    w_lpi = [*w_if1, *w_rf]

                for w in w_lpi:
                    if f_emit not in seen_clamped_freqs:
                        warnings.append(w)
                        seen_clamped_freqs.add(f_emit)

                p_ant_dbm = p_src_dbm + s12_db
                emissions.append(
                    LPIStateEmission(
                        state_name=state.name,
                        emitter_id=emit_id,
                        emitter_kind=emit_kind,
                        freq_hz=f_emit,
                        source_power_dbm=p_src_dbm,
                        reverse_iso_db=s12_db,
                        antenna_emission_dbm=p_ant_dbm,
                        margin_db=max_lpi_dbm - p_ant_dbm,
                        oob_s12_clamped=clamped,
                    )
                )

        # 2. Direct-RF / IF ADC clock kickback at f_clk = f_s
        if ch_state.adc is not None:
            kickback = (
                ch_state.adc.clock_kickback_dbm
                if ch_state.adc.clock_kickback_dbm is not None
                else default_adc_kickback_dbm
            )
            if kickback is None:
                if not recorded_missing_adc_kickback:
                    recorded_missing_adc_kickback = True
                    unevaluated_emitters.append(
                        f"{ch_state.adc.id} ({ch_state.adc.fs_hz / 1e9:.2f} GHz ADC clock kickback: "
                        "clock_kickback_dbm unset)"
                    )
                    warnings.append(
                        AuditWarning(
                            code="LPI_ADC_KICKBACK_UNEVALUATED",
                            severity=WarningSeverity.WARNING,
                            stage_id=ch_state.adc.id,
                            freq_hz=float(ch_state.adc.fs_hz),
                            message=(
                                f"ADC '{ch_state.adc.id}' (f_clk={ch_state.adc.fs_hz / 1e9:.2f} GHz) clock "
                                "kickback was not evaluated because clock_kickback_dbm is unset. "
                                "Populate ADC.clock_kickback_dbm to audit Direct-RF/IF clock radiation."
                            ),
                        )
                    )
            else:
                f_clk = float(ch_state.adc.fs_hz)
                if len(mixes_s) == 0:
                    s12_db, clamped, w_clk = _reverse_path_loss_db(
                        ch_state.stages, f_clk, pcb_isolation_floor_db, temp_c
                    )
                else:
                    # Propagate backward through all segments + mixer rf_to_if isolation
                    s12_sum = 0.0
                    clamped = False
                    w_clk = []
                    for seg in segs_s:
                        s_seg, c_seg, w_seg = _reverse_path_loss_db(
                            seg.stages, f_clk, pcb_isolation_floor_db, temp_c
                        )
                        s12_sum += s_seg
                        clamped = clamped or c_seg
                        w_clk.extend(w_seg)
                    s12_sum -= sum(m.rf_to_if_iso_db for m in mixes_s)
                    s12_db = max(s12_sum, pcb_isolation_floor_db)
                    if s12_db <= pcb_isolation_floor_db + 1e-9:
                        clamped = True

                for w in w_clk:
                    if f_clk not in seen_clamped_freqs:
                        warnings.append(w)
                        seen_clamped_freqs.add(f_clk)

                p_ant_dbm = float(kickback) + s12_db
                emissions.append(
                    LPIStateEmission(
                        state_name=state.name,
                        emitter_id=f"{ch_state.adc.id}_fclk",
                        emitter_kind="adc_clock_kickback",
                        freq_hz=f_clk,
                        source_power_dbm=float(kickback),
                        reverse_iso_db=s12_db,
                        antenna_emission_dbm=p_ant_dbm,
                        margin_db=max_lpi_dbm - p_ant_dbm,
                        oob_s12_clamped=clamped,
                    )
                )

    if not emissions:
        audit_status: Literal["evaluated", "unevaluated_missing_inputs", "no_emitters"] = (
            "unevaluated_missing_inputs" if unevaluated_emitters else "no_emitters"
        )
        return LPIAuditResult(
            max_lpi_dbm=max_lpi_dbm,
            pcb_isolation_floor_db=pcb_isolation_floor_db,
            emissions=[],
            worst_case_emission_dbm=-np.inf,
            worst_case_state_name="none",
            worst_case_emitter_id="none",
            worst_case_freq_hz=0.0,
            margin_db=np.inf if not unevaluated_emitters else float("nan"),
            compliant=not bool(unevaluated_emitters),
            audit_status=audit_status,
            evaluated_temp_c=float(temp_c if temp_c is not None else T_REF_C),
            unevaluated_emitters=unevaluated_emitters,
            warnings=warnings,
        )

    worst = max(emissions, key=lambda e: e.antenna_emission_dbm)
    compliant = worst.antenna_emission_dbm <= max_lpi_dbm
    if not compliant:
        warnings.append(
            AuditWarning(
                code="LPI_LIMIT_EXCEEDED",
                severity=WarningSeverity.CRITICAL,
                freq_hz=worst.freq_hz,
                message=(
                    f"Worst-case LPI emission {worst.antenna_emission_dbm:+.1f} dBm "
                    f"(state='{worst.state_name}', emitter='{worst.emitter_id}' @ "
                    f"{worst.freq_hz / 1e6:.2f} MHz) exceeds max_lpi_dbm={max_lpi_dbm:.1f} dBm."
                ),
            )
        )

    return LPIAuditResult(
        max_lpi_dbm=max_lpi_dbm,
        pcb_isolation_floor_db=pcb_isolation_floor_db,
        emissions=emissions,
        worst_case_emission_dbm=worst.antenna_emission_dbm,
        worst_case_state_name=worst.state_name,
        worst_case_emitter_id=worst.emitter_id,
        worst_case_freq_hz=worst.freq_hz,
        margin_db=max_lpi_dbm - worst.antenna_emission_dbm,
        compliant=compliant,
        audit_status="evaluated",
        evaluated_temp_c=float(temp_c if temp_c is not None else T_REF_C),
        unevaluated_emitters=unevaluated_emitters,
        warnings=warnings,
    )
