"""Vectorized Monte Carlo Statistical Verification & OAT Tornado Rev A Risk Register.

Implements docs/SPEC.md §§3.3 and 8.4:
- Broadcast-agnostic vectorized `(n_trials, n_freq)` Monte Carlo propagation over
  Direct-RF (M=0), Single-Superhet (M=1), and Dual-Superhet (M=2) chains.
- Strictly aggregates mean, standard deviation, 5th/50th/95th percentiles, +/-3-sigma
  bounds, and spec pass yield in LINEAR units (Watts, Kelvin, linear ratios) before
  converting summary statistics back to dB/dBm (never averaging dB values directly).
- One-at-a-Time (OAT) sensitivity ranking & EVB Characterization Priority Risk Register
  weighted by stage fidelity (`ESTIMATED > DATASHEET > SPARAM > EVB_MEASURED`) and tagged
  with active solver `AuditWarning`s.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from corede.engine.cascade import (
    _check_passive_mixer_reactive_image,
    _combine_worst_case_cascade,
    _dedup_warnings,
    _eval_masked_image_segment,
    _eval_segment_noise_temps,
    _interp_power_table_w,
    _map_if_to_rf_pair,
    _mixer_equiv_noise_temp,
    _mixer_noise_on_image,
    _mixer_ports_and_gain,
    _propagate_segment_noise,
    _resolve_ant_gamma,
    _resolve_ant_noise,
    _resolve_final_load_gamma,
    _resolve_signal_bank_branches,
    _resolve_t_phys,
    dbm_to_w,
    evaluate_cascade,
    lin_to_db,
    map_single_mixer_freqs,
    resolve_mixer_lo_freqs_hz,
    split_domain_segments,
    w_to_dbm,
)
from corede.engine.identity import (
    EvaluationIdentity,
    build_evaluation_identity,
    resolve_eval_linearity_mode,
    resolve_eval_temp_corners,
)
from corede.engine.models import (
    K_BOLTZMANN,
    LNA,
    T0_K,
    AnyRFNode,
    AuditWarning,
    Chain,
    ConservatismConfig,
    Fidelity,
    Filter,
    InlineSParams,
    Mixer,
    RFNode,
    WarningSeverity,
    replace_stage,
)
from corede.engine.sparam import (
    evaluate_linear_segment,
    redheffer_star,
    stage_to_sparams,
)

# ---------------------------------------------------------------------------
# Default Fidelity Tolerances (3-sigma half-widths) & Risk Weights
# ---------------------------------------------------------------------------
DEFAULT_FIDELITY_TOLERANCES: dict[Fidelity, dict[str, float]] = {
    Fidelity.ESTIMATED: {
        "gain_tol_db": 1.5,
        "nf_tol_db": 1.0,
        "iip3_tol_db": 3.0,
        "p1db_tol_db": 2.0,
        "vswr_tol": 0.30,
        "phase_tol_deg": 15.0,
        "delay_tol_ps": 20.0,
    },
    Fidelity.DATASHEET: {
        "gain_tol_db": 0.75,
        "nf_tol_db": 0.50,
        "iip3_tol_db": 1.50,
        "p1db_tol_db": 1.00,
        "vswr_tol": 0.15,
        "phase_tol_deg": 8.0,
        "delay_tol_ps": 10.0,
    },
    Fidelity.SPARAM: {
        "gain_tol_db": 0.35,
        "nf_tol_db": 0.30,
        "iip3_tol_db": 1.00,
        "p1db_tol_db": 0.75,
        "vswr_tol": 0.08,
        "phase_tol_deg": 4.0,
        "delay_tol_ps": 5.0,
    },
    Fidelity.EVB_MEASURED: {
        "gain_tol_db": 0.15,
        "nf_tol_db": 0.15,
        "iip3_tol_db": 0.50,
        "p1db_tol_db": 0.40,
        "vswr_tol": 0.04,
        "phase_tol_deg": 2.0,
        "delay_tol_ps": 2.0,
    },
}

FIDELITY_UNCERTAINTY_WEIGHT: dict[Fidelity, float] = {
    Fidelity.ESTIMATED: 3.0,
    Fidelity.DATASHEET: 2.0,
    Fidelity.SPARAM: 1.2,
    Fidelity.EVB_MEASURED: 0.5,
}

_METRIC_SPEC_DIRECTION: dict[str, Literal["min", "max"]] = {
    # "max" -> upper-bounded spec (trial worst is max across freq; pass requires val <= limit)
    # "min" -> lower-bounded spec (trial worst is min across freq; pass requires val >= limit)
    "G_T": "min",
    "NF_IEEE": "max",
    "T_sys": "max",
    "MDS": "max",
    "IIP3": "min",
    "IIP2": "min",
    "SFDR3": "min",
    "P1dB_margin": "min",
}

_TOL_TO_PROV_GROUP: dict[str, str] = {
    "gain_tol_db": "s_params",
    "nf_tol_db": "nf",
    "iip3_tol_db": "iip3",
    "p1db_tol_db": "p1db",
    "vswr_tol": "s_params",
    "phase_tol_deg": "s_params",
    "delay_tol_ps": "s_params",
}

_PROV_SOURCE_TO_FIDELITY: dict[str, Fidelity] = {
    "unknown": Fidelity.ESTIMATED,
    "estimated": Fidelity.ESTIMATED,
    "synthetic_demo": Fidelity.ESTIMATED,
    "datasheet": Fidelity.DATASHEET,
    "sparam": Fidelity.SPARAM,
    "evb_measured": Fidelity.EVB_MEASURED,
}


# ---------------------------------------------------------------------------
# Output Schemas
# ---------------------------------------------------------------------------
class ToleranceSourceRecord(BaseModel):
    """Explicit audit record documenting the source of each Monte Carlo input tolerance."""

    stage_id: str
    parameter: str
    sigma_3_value: float
    source: Literal["explicit", "fidelity_default", "none"]
    stage_fidelity: Fidelity
    param_provenance_source: str = "estimated"


class MetricDistribution(BaseModel):
    """Linear-domain aggregated statistical summary for one chain KPI."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    metric: str
    unit: str
    mean: float
    std: float
    p05: float
    p50: float
    p95: float
    minus_3sigma: float
    plus_3sigma: float
    nominal: float
    spec_limit: float | None = None
    yield_pct: float | None = None
    empirical_failure_upper_95_pct: float | None = None
    n_valid_trials: int = 0
    n_invalid_trials: int = 0
    samples: np.ndarray | None = None


class MonteCarloResult(BaseModel):
    """Complete vectorized Monte Carlo verification result with yield & provenance transparency."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chain_name: str
    n_trials: int
    seed: int
    freqs_hz: np.ndarray
    temp_corners_c: tuple[float, ...]
    distributions: dict[str, MetricDistribution]
    overall_yield_pct: float | None = None
    empirical_failure_upper_95_pct: float | None = None
    uncertainty_regime: Literal[
        "nominal_only",
        "assumed_fidelity_defaults",
        "mixed_explicit_and_assumed",
        "explicit_tolerances_only",
    ] = "nominal_only"
    nominal_definition: str = "unperturbed_corner_envelope"
    dependence_assumption: str = "independent_gaussian_per_stage_parameter"
    checked_criteria: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tolerance_sources: list[ToleranceSourceRecord] = Field(default_factory=list)
    n_valid_trials: int = 0
    n_invalid_trials: int = 0
    n_oscillation_hazard_trials: int = 0
    warnings: list[AuditWarning] = Field(default_factory=list)
    eval_identity: EvaluationIdentity | None = None


class TornadoEntry(BaseModel):
    """Single OAT sensitivity perturbation driver & EVB Risk Register item."""

    rank: int = 0
    stage_id: str
    stage_name: str
    stage_kind: str
    fidelity: Fidelity
    parameter: str
    delta_label: str
    low_metric: float
    high_metric: float
    swing_abs: float
    evb_priority_score: float
    active_warnings: list[str] = Field(default_factory=list)


class TornadoResult(BaseModel):
    """Ranked OAT sensitivity & Rev A EVB Characterization Priority Risk Register."""

    chain_name: str
    target_metric: str
    unit: str
    nominal_metric: float
    entries: list[TornadoEntry]
    risk_register: list[TornadoEntry]
    eval_identity: EvaluationIdentity | None = None


# ---------------------------------------------------------------------------
# Internal Tolerance & Perturbation Helpers
# ---------------------------------------------------------------------------
def _clopper_pearson_upper_95_pct(n_fail: int, n_total: int) -> float:
    """Exact one-sided 95% upper confidence bound on modeled failure rate (%)."""
    if n_total <= 0:
        return 100.0
    if n_fail >= n_total:
        return 100.0
    if n_fail <= 0:
        return float((1.0 - (0.05 ** (1.0 / float(n_total)))) * 100.0)
    return float(scipy_stats.beta.ppf(0.95, float(n_fail + 1), float(n_total - n_fail)) * 100.0)


def _resolve_tol_3sig_with_source(
    stage: RFNode,
    tol_field: str,
    *,
    use_fidelity_defaults: bool,
    sigma_mult: float,
) -> tuple[float, Literal["explicit", "fidelity_default", "none"], str]:
    prov_group = _TOL_TO_PROV_GROUP.get(tol_field, "s_params")
    prov = stage.get_param_provenance(prov_group)
    val = getattr(stage, tol_field, None)
    if val is not None:
        return float(val) * sigma_mult, "explicit", prov.source
    if use_fidelity_defaults:
        # Use parameter-level provenance tier when recorded (prevents S21-only SPARAM/EVB from
        # silently granting tight EVB_MEASURED linearity/NF tolerances to unmeasured ratings).
        eff_fid = _PROV_SOURCE_TO_FIDELITY.get(prov.source, stage.fidelity) if stage.param_provenance else stage.fidelity
        return float(DEFAULT_FIDELITY_TOLERANCES[eff_fid].get(tol_field, 0.0)) * sigma_mult, "fidelity_default", prov.source
    return 0.0, "none", prov.source


def _resolve_tol_3sig(
    stage: RFNode,
    tol_field: str,
    *,
    use_fidelity_defaults: bool,
    sigma_mult: float,
) -> float:
    w3, _, _ = _resolve_tol_3sig_with_source(
        stage, tol_field, use_fidelity_defaults=use_fidelity_defaults, sigma_mult=sigma_mult
    )
    return w3


def _draw_stage_perturbations(
    chain: Chain,
    n_trials: int,
    rng: np.random.Generator,
    *,
    use_fidelity_defaults: bool,
    sigma_mult: float,
) -> tuple[dict[str, dict[str, np.ndarray]], list[ToleranceSourceRecord]]:
    """Draw independent Gaussian (n_trials,) parameter offsets per stage and record sources."""
    draws: dict[str, dict[str, np.ndarray]] = {}
    tol_records: list[ToleranceSourceRecord] = []
    for st in chain.stages:
        if st.bypassed:
            draws[st.id] = {
                k: np.zeros(n_trials, dtype=float)
                for k in ("gain_db", "nf_db", "iip3_db", "p1db_db", "phase_deg", "vswr", "delay_s")
            }
            continue

        def _draw(tol_name: str, scale: float = 1.0) -> np.ndarray:
            w3, src, p_src = _resolve_tol_3sig_with_source(
                st, tol_name, use_fidelity_defaults=use_fidelity_defaults, sigma_mult=sigma_mult
            )
            if w3 > 0.0:
                tol_records.append(
                    ToleranceSourceRecord(
                        stage_id=st.id,
                        parameter=tol_name,
                        sigma_3_value=w3,
                        source=src,
                        stage_fidelity=st.fidelity,
                        param_provenance_source=p_src,
                    )
                )
                return rng.normal(0.0, (w3 / 3.0) * scale, size=n_trials)
            return np.zeros(n_trials, dtype=float)

        draws[st.id] = {
            "gain_db": _draw("gain_tol_db"),
            "nf_db": _draw("nf_tol_db"),
            "iip3_db": _draw("iip3_tol_db"),
            "p1db_db": _draw("p1db_tol_db"),
            "phase_deg": _draw("phase_tol_deg"),
            "vswr": _draw("vswr_tol"),
            "delay_s": _draw("delay_tol_ps", 1e-12),
        }
    return draws, tol_records


def _build_perturbed_segment_stages(
    stages: list[RFNode],
    freqs: np.ndarray,
    draws: dict[str, dict[str, np.ndarray]],
    n_trials: int,
    *,
    z0_ohm: float = 50.0,
    temp_c: float | None,
    conservatism: ConservatismConfig | None,
    bank_branch_overrides: Mapping[str, Sequence[str]] | None = None,
) -> list[RFNode]:
    """Attach (n_trials, n_freq, 2, 2) perturbed S-matrices to stages without trial loops."""
    if freqs.size == 0:
        return list(stages)
    z_curr = float(z0_ohm)
    out_stages: list[RFNode] = []
    for st in stages:
        if st.bypassed:
            out_stages.append(st)
            continue

        z_stage = z_curr
        s_nom, _, _ = stage_to_sparams(
            st,
            freqs,
            z0_ohm=z_stage,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=bank_branch_overrides,
        )
        if hasattr(st, "impedance_ratio_nz") and not st.bypassed:
            z_curr *= float(getattr(st, "impedance_ratio_nz"))

        d = draws[st.id]
        dg = d["gain_db"][:, None]
        dphi = np.deg2rad(d["phase_deg"][:, None])
        dt = d["delay_s"][:, None]
        dvswr = d["vswr"][:, None]

        has_s_pert = bool(
            np.any(dg != 0.0) or np.any(dphi != 0.0) or np.any(dt != 0.0) or np.any(dvswr != 0.0)
        )
        if has_s_pert:
            s_batch = np.broadcast_to(s_nom, (n_trials, freqs.size, 2, 2)).copy()
            g_scale = 10.0 ** (dg / 20.0)
            ph_factor = np.exp(1j * (dphi - 2.0 * np.pi * freqs[None, :] * dt))
            s_batch[..., 1, 0] = s_batch[..., 1, 0] * g_scale * ph_factor
            if st.is_passive:
                s_batch[..., 0, 1] = s_batch[..., 0, 1] * g_scale * ph_factor
                # Keep passive forward transmission <= 1
                s21_mag = np.abs(s_batch[..., 1, 0])
                over = s21_mag > 1.0 - 1e-12
                if np.any(over):
                    clip_scale = np.where(over, (1.0 - 1e-12) / np.maximum(s21_mag, 1e-30), 1.0)
                    s_batch[..., 1, 0] *= clip_scale
                    s_batch[..., 0, 1] *= clip_scale

            if np.any(dvswr != 0.0):
                for port_idx in (0, 1):
                    s_pp = s_batch[..., port_idx, port_idx]
                    r_nom = np.abs(s_pp)
                    vswr_nom = (1.0 + r_nom) / np.maximum(1.0 - r_nom, 1e-12)
                    vswr_new = np.maximum(1.0, vswr_nom + dvswr)
                    r_new = (vswr_new - 1.0) / (vswr_new + 1.0)
                    phase_pp = np.where(r_nom > 1e-12, s_pp / np.maximum(r_nom, 1e-12), 1.0 + 0.0j)
                    s_batch[..., port_idx, port_idx] = r_new * phase_pp
        else:
            s_batch = np.broadcast_to(s_nom, (n_trials, freqs.size, 2, 2)).copy()

        # Construct clean wrapper preserving noise & non-linear fields without double-applying overrides
        data = st.model_dump()
        data["gain_delta_db"] = None
        data["state_s2p_paths"] = None
        data["evb_deembedded_thru"] = None
        if "gain_tempco_db_per_c" in data:
            data["gain_tempco_db_per_c"] = 0.0
        # InlineSParams requires strictly increasing freqs_hz (image/band-folded grids can descend)
        _, uniq_idx = np.unique(freqs, return_index=True)
        data["s_params"] = InlineSParams(
            freqs_hz=freqs[uniq_idx],
            s=s_batch[:, uniq_idx, :, :],
            z0_ohm=z_stage,
        )
        out_stages.append(type(st).model_validate(data))

    return out_stages


def _apply_nf_tol_to_stage_te(
    stages: list[RFNode],
    t_e_base: np.ndarray,
    draws: dict[str, dict[str, np.ndarray]],
) -> np.ndarray:
    """Apply per-trial Gaussian nf_tol_db offsets to active stage excess noise temperatures."""
    if t_e_base.shape[0] == 0:
        return t_e_base
    t_e_out = t_e_base.copy()
    for k, st in enumerate(stages):
        if st.bypassed:
            continue
        dnf = draws[st.id]["nf_db"][:, None]
        if np.any(dnf != 0.0):
            f_nom = np.maximum(1.0 + t_e_out[k] / T0_K, 1.0)
            f_pert = np.maximum(1.0, f_nom * (10.0 ** (dnf / 10.0)))
            t_e_out[k] = np.where(np.isnan(t_e_out[k]), np.nan, T0_K * (f_pert - 1.0))
    return t_e_out


def _compute_batched_linearity(
    chain: Chain,
    stages: list[RFNode],
    s11_stage: np.ndarray,
    g_t_cum_to_stage: np.ndarray,
    stage_freqs_hz: Sequence[np.ndarray],
    draws: dict[str, dict[str, np.ndarray]],
    linearity_mode: Literal["coherent", "incoherent"],
    *,
    invalid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized (n_trials, n_freq) IIP3 & IIP2 in Watts using stage-local frequencies."""
    del chain
    m = len(stages)
    batch_shape = s11_stage.shape[1:]
    r3 = np.zeros((m, *batch_shape), dtype=float)
    r2 = np.zeros((m, *batch_shape), dtype=float)
    inv_mask = (
        np.broadcast_to(np.asarray(invalid_mask, dtype=bool), batch_shape)
        if invalid_mask is not None
        else np.zeros(batch_shape, dtype=bool)
    )

    for k, st in enumerate(stages):
        if st.bypassed:
            continue
        f_stage = stage_freqs_hz[k]
        diip3 = draws[st.id]["iip3_db"][:, None]
        one_minus_s11_sq = 1.0 - np.abs(s11_stage[k]) ** 2
        mismatch_50 = np.where(one_minus_s11_sq > 0.0, one_minus_s11_sq, np.nan)
        gt_k = np.where(inv_mask, np.nan, g_t_cum_to_stage[k])

        if st.iip3_vs_freq_hz:
            iip3_50_w = _interp_power_table_w(st.iip3_vs_freq_hz, f_stage)[None, :]
        else:
            iip3_val = getattr(st, "iip3_dbm", None)
            iip3_50_w = dbm_to_w(float(iip3_val)) * np.ones((1, f_stage.size), dtype=float) if iip3_val is not None else None

        if iip3_50_w is not None:
            iip3_pert_w = iip3_50_w * (10.0 ** (diip3 / 10.0))
            r3[k] = gt_k / (iip3_pert_w * mismatch_50)

        iip2_val = getattr(st, "iip2_dbm", None)
        if iip2_val is not None:
            iip2_50_w = dbm_to_w(float(iip2_val)) * (10.0 ** (diip3 / 10.0))
            r2[k] = gt_k / (iip2_50_w * mismatch_50)

    def _safe_inv(den: np.ndarray, *, power: float = 1.0) -> np.ndarray:
        ok = (~inv_mask) & np.isfinite(den) & (den > 0.0)
        safe = np.where(ok, den, 1.0)
        return np.where(ok, 1.0 / (safe**power), np.nan)

    if linearity_mode == "coherent":
        sum_r3 = np.sum(r3, axis=0)
        sum_sqrt_r2 = np.sum(np.sqrt(np.where(np.isfinite(r2) & (r2 >= 0.0), r2, np.nan)), axis=0)
        iip3_w = _safe_inv(sum_r3)
        iip2_w = _safe_inv(sum_sqrt_r2, power=2.0)
    else:
        rss_r3 = np.sqrt(np.sum(r3**2, axis=0))
        sum_r2 = np.sum(r2, axis=0)
        iip3_w = _safe_inv(rss_r3)
        iip2_w = _safe_inv(sum_r2)
    return iip3_w, iip2_w


def _eval_mc_single_temp(
    chain: Chain,
    freqs_rf: np.ndarray,
    draws: dict[str, dict[str, np.ndarray]],
    n_trials: int,
    *,
    temp_c: float | None,
    conservatism: ConservatismConfig | None,
    linearity_mode: Literal["coherent", "incoherent"],
    rbw_hz: float,
    max_blocker_dbm: float = -30.0,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[AuditWarning]]:
    """Evaluate vectorized (n_trials, n_freq) linear metrics & hazard mask at one temperature corner."""
    segments, mixers, mixer_indices = split_domain_segments(chain)
    n_mix = len(mixers)
    n_freq = freqs_rf.size
    batch_shape = (n_trials, n_freq)
    p_avail_s_w = dbm_to_w(-100.0)
    gamma_s_sig = _resolve_ant_gamma(chain, freqs_rf, None)
    t_ant_sig = _resolve_ant_noise(chain, freqs_rf, None)
    t_ieee_b = np.full(batch_shape, T0_K, dtype=float)
    t_ant_sig_b = np.broadcast_to(t_ant_sig[None, :], batch_shape)
    warnings: list[AuditWarning] = []

    if n_mix == 0:
        rf_stages = list(segments[0].stages)
        rf_pert = _build_perturbed_segment_stages(
            rf_stages, freqs_rf, draws, n_trials, z0_ohm=50.0, temp_c=temp_c, conservatism=conservatism
        )
        gl = _resolve_final_load_gamma(chain, rf_stages, freqs_rf, None, 50.0)
        rf_res = evaluate_linear_segment(
            rf_pert, freqs_rf, gamma_s=gamma_s_sig, gamma_l=gl, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism
        )
        warnings.extend(rf_res.warnings)
        t_e_base, g_a_stage_b, _ = _eval_segment_noise_temps(
            rf_stages, freqs_rf, rf_res, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism
        )
        t_e_stage = _apply_nf_tol_to_stage_te(rf_stages, t_e_base, draws)
        t_out_ieee, _ = _propagate_segment_noise(t_ieee_b, g_a_stage_b, t_e_stage, rf_stages, temp_c)
        t_out_op, _ = _propagate_segment_noise(t_ant_sig_b, g_a_stage_b, t_e_stage, rf_stages, temp_c)

        osc_mask = np.broadcast_to(rf_res.oscillation_hazard_mask, batch_shape).copy()
        g_a_tot = np.where(~osc_mask & (rf_res.g_a_tot > 0.0), rf_res.g_a_tot, np.nan)
        g_t_tot = np.where(~osc_mask, rf_res.g_t_tot, np.nan)
        t_rx_ieee = t_out_ieee / g_a_tot - T0_K
        f_rx = 1.0 + t_rx_ieee / T0_K
        t_sys_k = t_out_op / g_a_tot
        s11_stage = rf_res.s_stages[..., 0, 0] if rf_stages else np.empty((0, *batch_shape), dtype=np.complex128)
        g_t_cum = rf_res.g_t_cum_to_stage
        stage_freqs_hz = [freqs_rf] * len(chain.stages)

    elif n_mix == 1:
        mix = mixers[0]
        m_idx = mixer_indices[0]
        rf_stages = list(segments[0].stages)
        if_stages = list(segments[1].stages)
        freqs_if, freqs_im = map_single_mixer_freqs(freqs_rf, mix)
        z0_if = mix.if_z0_ohm

        rf_bank_locks = _resolve_signal_bank_branches(rf_stages, freqs_rf) or None
        rf_pert = _build_perturbed_segment_stages(
            rf_stages, freqs_rf, draws, n_trials, z0_ohm=50.0, temp_c=temp_c, conservatism=conservatism
        )
        rf_im_pert = _build_perturbed_segment_stages(
            rf_stages,
            freqs_im,
            draws,
            n_trials,
            z0_ohm=50.0,
            temp_c=temp_c,
            conservatism=conservatism,
            bank_branch_overrides=rf_bank_locks,
        )
        if_pert = _build_perturbed_segment_stages(
            if_stages, freqs_if, draws, n_trials, z0_ohm=z0_if, temp_c=temp_c, conservatism=conservatism
        )

        s11_m, s22_m, s21_m_sq_nom = _mixer_ports_and_gain(mix, temp_c)
        dmix_g = draws[mix.id]["gain_db"][:, None]
        dmix_nf = draws[mix.id]["nf_db"][:, None]
        s21_m_sq = s21_m_sq_nom * (10.0 ** (dmix_g / 10.0))

        gs_im = _resolve_ant_gamma(chain, freqs_im, None)
        t_ant_im_b = np.broadcast_to(_resolve_ant_noise(chain, freqs_im, None)[None, :], batch_shape)

        rf_sig = evaluate_linear_segment(
            rf_pert, freqs_rf, gamma_s=gamma_s_sig, gamma_l=s11_m, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism
        )
        rf_im = evaluate_linear_segment(
            rf_im_pert, freqs_im, gamma_s=gs_im, gamma_l=s11_m, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism
        )
        warnings.extend(rf_sig.warnings)
        warnings.extend(rf_im.warnings)

        gs_m_sig = rf_sig.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_sig[None, :], batch_shape)
        g_ca_mix = (
            s21_m_sq
            * (1.0 - np.abs(gs_m_sig) ** 2)
            / np.maximum((np.abs(1.0 - s11_m * gs_m_sig) ** 2) * (1.0 - abs(s22_m) ** 2), 1e-30)
        )
        p_avail_if = p_avail_s_w * rf_sig.g_a_tot * g_ca_mix
        p_avail_if_safe = np.where(np.isfinite(p_avail_if) & (p_avail_if >= 0.0), p_avail_if, 0.0)
        gl = _resolve_final_load_gamma(chain, if_stages, freqs_if, None, z0_if)
        if_res = evaluate_linear_segment(
            if_pert, freqs_if, gamma_s=s22_m, gamma_l=gl, p_avail_s_w=p_avail_if_safe, z0_ohm=z0_if, temp_c=temp_c, conservatism=conservatism
        )
        warnings.extend(if_res.warnings)

        osc_mask = (
            np.broadcast_to(rf_sig.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(rf_im.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(if_res.oscillation_hazard_mask, batch_shape)
        )
        t_e_rf, ga_rf_b, _ = _eval_segment_noise_temps(
            rf_stages, freqs_rf, rf_sig, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism
        )
        t_e_rf = _apply_nf_tol_to_stage_te(rf_stages, t_e_rf, draws)
        t_e_rf_im, ga_rf_im_b, _ = _eval_segment_noise_temps(
            rf_stages, freqs_im, rf_im, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism
        )
        t_e_rf_im = _apply_nf_tol_to_stage_te(rf_stages, t_e_rf_im, draws)

        t_out_rf_ieee, _ = _propagate_segment_noise(t_ieee_b, ga_rf_b, t_e_rf, rf_stages, temp_c)
        t_out_rf_op, _ = _propagate_segment_noise(t_ant_sig_b, ga_rf_b, t_e_rf, rf_stages, temp_c)
        t_out_im_ieee, _ = _propagate_segment_noise(t_ieee_b, ga_rf_im_b, t_e_rf_im, rf_stages, temp_c)
        t_out_im_op, _ = _propagate_segment_noise(t_ant_im_b, ga_rf_im_b, t_e_rf_im, rf_stages, temp_c)

        t_mix_nom, w_mix = _mixer_equiv_noise_temp(mix, temp_c, freqs_in_hz=freqs_rf)
        warnings.extend(w_mix)
        t_mix_nom_b = np.broadcast_to(np.asarray(t_mix_nom, dtype=float), batch_shape)
        f_mix_nom = 1.0 + t_mix_nom_b / T0_K
        t_mix_eq = np.where(
            np.isfinite(t_mix_nom_b),
            T0_K * (np.maximum(1.0, f_mix_nom * (10.0 ** (dmix_nf / 10.0))) - 1.0),
            np.nan,
        )
        r_irm = 10.0 ** (mix.r_irm_db / 10.0)
        g_ca_b = np.where(osc_mask, np.nan, g_ca_mix)

        t_out_m_ieee = g_ca_b * (t_out_rf_ieee + t_out_im_ieee / r_irm + t_mix_eq)
        t_out_m_op = g_ca_b * (t_out_rf_op + t_out_im_op / r_irm + t_mix_eq)

        t_e_if, ga_if_b, _ = _eval_segment_noise_temps(
            if_stages, freqs_if, if_res, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism
        )
        t_e_if = _apply_nf_tol_to_stage_te(if_stages, t_e_if, draws)
        t_out_tot_ieee, _ = _propagate_segment_noise(t_out_m_ieee, ga_if_b, t_e_if, if_stages, temp_c)
        t_out_tot_op, _ = _propagate_segment_noise(t_out_m_op, ga_if_b, t_e_if, if_stages, temp_c)

        g_a_tot_raw = rf_sig.g_a_tot * g_ca_b * if_res.g_a_tot
        g_a_tot = np.where(~osc_mask & (g_a_tot_raw > 0.0), g_a_tot_raw, np.nan)
        t_rx_ieee = t_out_tot_ieee / g_a_tot - T0_K
        f_rx = 1.0 + t_rx_ieee / T0_K
        t_sys_k = t_out_tot_op / g_a_tot
        g_t_tot = np.where(~osc_mask, if_res.p_del_load / p_avail_s_w, np.nan)

        m_stages = len(chain.stages)
        n_rf, n_if = len(rf_stages), len(if_stages)
        s11_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
        g_t_cum = np.empty((m_stages, *batch_shape), dtype=float)
        if n_rf > 0:
            s11_stage[:n_rf] = rf_sig.s_stages[..., 0, 0]
            g_t_cum[:n_rf] = rf_sig.g_t_cum_to_stage
        s11_stage[m_idx] = s11_m
        g_t_cum[m_idx] = (np.abs(rf_sig.a_load) ** 2) * (1.0 - abs(s11_m) ** 2) / p_avail_s_w
        if n_if > 0:
            s11_stage[m_idx + 1 :] = if_res.s_stages[..., 0, 0]
            g_t_cum[m_idx + 1 :] = if_res.p_del_stage / p_avail_s_w
        stage_freqs_hz = [*([freqs_rf] * n_rf), freqs_rf, *([freqs_if] * n_if)]

    else:
        # Dual-Superheterodyne (M = 2)
        mix1, mix2 = mixers[0], mixers[1]
        m1_idx, m2_idx = mixer_indices[0], mixer_indices[1]
        rf_stages = list(segments[0].stages)
        if1_stages = list(segments[1].stages)
        if2_stages = list(segments[2].stages)
        z0_if1 = mix1.if_z0_ohm
        z0_if2 = mix2.if_z0_ohm

        f_lo1 = resolve_mixer_lo_freqs_hz(freqs_rf, mix1)
        freqs_if1, freqs_im1 = map_single_mixer_freqs(freqs_rf, mix1)
        freqs_if2, freqs_if1_im2 = map_single_mixer_freqs(freqs_if1, mix2, allow_nonpositive_image=True)
        freqs_im2_sig, freqs_im2_im1 = _map_if_to_rf_pair(
            np.maximum(freqs_if1_im2, 1.0), mix1, lo_freqs_hz=f_lo1
        )
        if1_im2_valid = freqs_if1_im2 > 0.0
        f_if1_im2_safe = np.where(if1_im2_valid, freqs_if1_im2, 1.0)
        im2_sig_valid = if1_im2_valid & (freqs_im2_sig > 0.0)
        im2_im1_valid = if1_im2_valid & (freqs_im2_im1 > 0.0)
        f_im2_sig_safe = np.where(im2_sig_valid, freqs_im2_sig, 1.0)
        f_im2_im1_safe = np.where(im2_im1_valid, freqs_im2_im1, 1.0)

        rf_bank_locks = _resolve_signal_bank_branches(rf_stages, freqs_rf) or None
        if1_bank_locks = _resolve_signal_bank_branches(if1_stages, freqs_if1) or None

        def _slice_locks(locks: dict[str, list[str]] | None, m: np.ndarray) -> dict[str, list[str]] | None:
            if locks is None:
                return None
            return {k: [v[i] for i, ok in enumerate(m) if ok] for k, v in locks.items()}

        rf_pert = _build_perturbed_segment_stages(rf_stages, freqs_rf, draws, n_trials, z0_ohm=50.0, temp_c=temp_c, conservatism=conservatism)
        rf_im1_pert = _build_perturbed_segment_stages(
            rf_stages, freqs_im1, draws, n_trials, z0_ohm=50.0, temp_c=temp_c, conservatism=conservatism, bank_branch_overrides=rf_bank_locks
        )
        rf_im2s_pert = _build_perturbed_segment_stages(
            rf_stages, f_im2_sig_safe[im2_sig_valid], draws, n_trials, z0_ohm=50.0, temp_c=temp_c, conservatism=conservatism, bank_branch_overrides=_slice_locks(rf_bank_locks, im2_sig_valid)
        )
        rf_im2i_pert = _build_perturbed_segment_stages(
            rf_stages, f_im2_im1_safe[im2_im1_valid], draws, n_trials, z0_ohm=50.0, temp_c=temp_c, conservatism=conservatism, bank_branch_overrides=_slice_locks(rf_bank_locks, im2_im1_valid)
        )
        if1_pert = _build_perturbed_segment_stages(if1_stages, freqs_if1, draws, n_trials, z0_ohm=z0_if1, temp_c=temp_c, conservatism=conservatism)
        if1_im2_pert = _build_perturbed_segment_stages(
            if1_stages, f_if1_im2_safe[if1_im2_valid], draws, n_trials, z0_ohm=z0_if1, temp_c=temp_c, conservatism=conservatism, bank_branch_overrides=_slice_locks(if1_bank_locks, if1_im2_valid)
        )
        if2_pert = _build_perturbed_segment_stages(if2_stages, freqs_if2, draws, n_trials, z0_ohm=z0_if2, temp_c=temp_c, conservatism=conservatism)

        s11_m1, s22_m1, s21_m1_sq_nom = _mixer_ports_and_gain(mix1, temp_c)
        s11_m2, s22_m2, s21_m2_sq_nom = _mixer_ports_and_gain(mix2, temp_c)
        s21_m1_sq = s21_m1_sq_nom * (10.0 ** (draws[mix1.id]["gain_db"][:, None] / 10.0))
        s21_m2_sq = s21_m2_sq_nom * (10.0 ** (draws[mix2.id]["gain_db"][:, None] / 10.0))

        rf_sig = evaluate_linear_segment(
            rf_pert, freqs_rf, gamma_s=gamma_s_sig, gamma_l=s11_m1, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism
        )
        warnings.extend(rf_sig.warnings)
        gs_m1_sig = rf_sig.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gamma_s_sig[None, :], batch_shape)
        g_ca_m1 = (
            s21_m1_sq
            * (1.0 - np.abs(gs_m1_sig) ** 2)
            / np.maximum((np.abs(1.0 - s11_m1 * gs_m1_sig) ** 2) * (1.0 - abs(s22_m1) ** 2), 1e-30)
        )
        p_avail_if1 = p_avail_s_w * rf_sig.g_a_tot * g_ca_m1
        p_avail_if1_safe = np.where(np.isfinite(p_avail_if1) & (p_avail_if1 >= 0.0), p_avail_if1, 0.0)

        if1_sig = evaluate_linear_segment(
            if1_pert, freqs_if1, gamma_s=s22_m1, gamma_l=s11_m2, p_avail_s_w=p_avail_if1_safe, z0_ohm=z0_if1, temp_c=temp_c, conservatism=conservatism
        )
        warnings.extend(if1_sig.warnings)
        gs_m2_sig = if1_sig.gamma_out_stage[-1] if if1_stages else np.broadcast_to(s22_m1, batch_shape)
        g_ca_m2 = (
            s21_m2_sq
            * (1.0 - np.abs(gs_m2_sig) ** 2)
            / np.maximum((np.abs(1.0 - s11_m2 * gs_m2_sig) ** 2) * (1.0 - abs(s22_m2) ** 2), 1e-30)
        )
        p_avail_if2 = p_avail_if1_safe * if1_sig.g_a_tot * g_ca_m2
        p_avail_if2_safe = np.where(np.isfinite(p_avail_if2) & (p_avail_if2 >= 0.0), p_avail_if2, 0.0)

        gl = _resolve_final_load_gamma(chain, if2_stages, freqs_if2, None, z0_if2)
        if2_res = evaluate_linear_segment(
            if2_pert, freqs_if2, gamma_s=s22_m2, gamma_l=gl, p_avail_s_w=p_avail_if2_safe, z0_ohm=z0_if2, temp_c=temp_c, conservatism=conservatism
        )
        warnings.extend(if2_res.warnings)

        gs_im1 = _resolve_ant_gamma(chain, freqs_im1, None)
        gs_im2s = _resolve_ant_gamma(chain, f_im2_sig_safe, None)
        gs_im2i = _resolve_ant_gamma(chain, f_im2_im1_safe, None)
        rf_im1 = evaluate_linear_segment(rf_im1_pert, freqs_im1, gamma_s=gs_im1, gamma_l=s11_m1, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism)
        if1_im2 = _eval_masked_image_segment(
            if1_im2_pert, f_if1_im2_safe, if1_im2_valid, gamma_s=s22_m1, gamma_l=s11_m2, p_avail_s_w=p_avail_s_w, z0_ohm=z0_if1, temp_c=temp_c, conservatism=conservatism, leading_batch_shape=(n_trials,)
        )
        rf_im2s = _eval_masked_image_segment(
            rf_im2s_pert, f_im2_sig_safe, im2_sig_valid, gamma_s=gs_im2s, gamma_l=s11_m1, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism, leading_batch_shape=(n_trials,)
        )
        rf_im2i = _eval_masked_image_segment(
            rf_im2i_pert, f_im2_im1_safe, im2_im1_valid, gamma_s=gs_im2i, gamma_l=s11_m1, p_avail_s_w=p_avail_s_w, temp_c=temp_c, conservatism=conservatism, leading_batch_shape=(n_trials,)
        )
        warnings.extend(rf_im1.warnings)
        warnings.extend(if1_im2.warnings)
        warnings.extend(rf_im2s.warnings)
        warnings.extend(rf_im2i.warnings)

        osc_mask = (
            np.broadcast_to(rf_sig.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(rf_im1.oscillation_hazard_mask, batch_shape)
            | np.broadcast_to(if1_sig.oscillation_hazard_mask, batch_shape)
            | (np.broadcast_to(if1_im2.oscillation_hazard_mask, batch_shape) & if1_im2_valid[None, :])
            | (np.broadcast_to(rf_im2s.oscillation_hazard_mask, batch_shape) & im2_sig_valid[None, :])
            | (np.broadcast_to(rf_im2i.oscillation_hazard_mask, batch_shape) & im2_im1_valid[None, :])
            | np.broadcast_to(if2_res.oscillation_hazard_mask, batch_shape)
        )

        t_ant_im1_b = np.broadcast_to(_resolve_ant_noise(chain, freqs_im1, None)[None, :], batch_shape)
        t_ant_im2s_b = np.broadcast_to(_resolve_ant_noise(chain, f_im2_sig_safe, None)[None, :], batch_shape)
        t_ant_im2i_b = np.broadcast_to(_resolve_ant_noise(chain, f_im2_im1_safe, None)[None, :], batch_shape)

        te_rf_s, ga_rf_s, _ = _eval_segment_noise_temps(rf_stages, freqs_rf, rf_sig, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism)
        te_rf_i1, ga_rf_i1, _ = _eval_segment_noise_temps(rf_stages, freqs_im1, rf_im1, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism)
        te_rf_2s, ga_rf_2s, _ = _eval_segment_noise_temps(rf_stages, f_im2_sig_safe, rf_im2s, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism)
        te_rf_2i, ga_rf_2i, _ = _eval_segment_noise_temps(rf_stages, f_im2_im1_safe, rf_im2i, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism)

        te_rf_s = _apply_nf_tol_to_stage_te(rf_stages, te_rf_s, draws)
        te_rf_i1 = _apply_nf_tol_to_stage_te(rf_stages, te_rf_i1, draws)
        te_rf_2s = _apply_nf_tol_to_stage_te(rf_stages, te_rf_2s, draws)
        te_rf_2i = _apply_nf_tol_to_stage_te(rf_stages, te_rf_2i, draws)

        t_out_rf_s_ieee, _ = _propagate_segment_noise(t_ieee_b, ga_rf_s, te_rf_s, rf_stages, temp_c)
        t_out_rf_s_op, _ = _propagate_segment_noise(t_ant_sig_b, ga_rf_s, te_rf_s, rf_stages, temp_c)
        t_out_rf_i1_ieee, _ = _propagate_segment_noise(t_ieee_b, ga_rf_i1, te_rf_i1, rf_stages, temp_c)
        t_out_rf_i1_op, _ = _propagate_segment_noise(t_ant_im1_b, ga_rf_i1, te_rf_i1, rf_stages, temp_c)
        t_out_2s_ieee, _ = _propagate_segment_noise(t_ieee_b, ga_rf_2s, te_rf_2s, rf_stages, temp_c)
        t_out_2s_op, _ = _propagate_segment_noise(t_ant_im2s_b, ga_rf_2s, te_rf_2s, rf_stages, temp_c)
        t_out_2i_ieee, _ = _propagate_segment_noise(t_ieee_b, ga_rf_2i, te_rf_2i, rf_stages, temp_c)
        t_out_2i_op, _ = _propagate_segment_noise(t_ant_im2i_b, ga_rf_2i, te_rf_2i, rf_stages, temp_c)

        t_term_1 = _resolve_t_phys(mix1, temp_c)
        t_out_2s_ieee = np.where(im2_sig_valid[None, :], t_out_2s_ieee, t_term_1)
        t_out_2s_op = np.where(im2_sig_valid[None, :], t_out_2s_op, t_term_1)
        t_out_2i_ieee = np.where(im2_im1_valid[None, :], t_out_2i_ieee, t_term_1)
        t_out_2i_op = np.where(im2_im1_valid[None, :], t_out_2i_op, t_term_1)

        tm1_nom, wm1 = _mixer_equiv_noise_temp(mix1, temp_c, freqs_in_hz=freqs_rf)
        tm2_nom, wm2 = _mixer_equiv_noise_temp(mix2, temp_c, freqs_in_hz=freqs_if1)
        tm1_im_nom, wm1_im = _mixer_noise_on_image(mix1, temp_c, freqs_im2_sig, im2_sig_valid)
        warnings.extend(wm1_im)
        warnings.extend(wm1)
        warnings.extend(wm2)
        tm1_nom_b = np.broadcast_to(np.asarray(tm1_nom, dtype=float), batch_shape)
        tm2_nom_b = np.broadcast_to(np.asarray(tm2_nom, dtype=float), batch_shape)
        tm1_eq = np.where(
            np.isfinite(tm1_nom_b),
            T0_K * (np.maximum(1.0, (1.0 + tm1_nom_b / T0_K) * (10.0 ** (draws[mix1.id]["nf_db"][:, None] / 10.0))) - 1.0),
            np.nan,
        )
        tm1_im_eq = T0_K * (np.maximum(
            1.0, (1.0 + tm1_im_nom / T0_K) * (10.0 ** (draws[mix1.id]["nf_db"][:, None] / 10.0)),
        ) - 1.0)
        tm2_eq = np.where(
            np.isfinite(tm2_nom_b),
            T0_K * (np.maximum(1.0, (1.0 + tm2_nom_b / T0_K) * (10.0 ** (draws[mix2.id]["nf_db"][:, None] / 10.0))) - 1.0),
            np.nan,
        )
        r_irm1 = 10.0 ** (mix1.r_irm_db / 10.0)
        r_irm2 = 10.0 ** (mix2.r_irm_db / 10.0)

        gs_m1_im2s = rf_im2s.gamma_out_stage[-1] if rf_stages else np.broadcast_to(gs_im2s[None, :], batch_shape)
        g_ca_m1_im2s = np.where(
            im2_sig_valid[None, :],
            s21_m1_sq
            * (1.0 - np.abs(gs_m1_im2s) ** 2)
            / np.maximum((np.abs(1.0 - s11_m1 * gs_m1_im2s) ** 2) * (1.0 - abs(s22_m1) ** 2), 1e-30),
            0.0,
        )
        g_ca_m1_b = np.where(osc_mask, np.nan, g_ca_m1)
        g_ca_m2_b = np.where(osc_mask, np.nan, g_ca_m2)

        t_m1_sig_ieee = g_ca_m1_b * (t_out_rf_s_ieee + t_out_rf_i1_ieee / r_irm1 + tm1_eq)
        t_m1_sig_op = g_ca_m1_b * (t_out_rf_s_op + t_out_rf_i1_op / r_irm1 + tm1_eq)
        t_m1_im2_ieee = np.where(im2_sig_valid[None, :], g_ca_m1_im2s * (t_out_2s_ieee + t_out_2i_ieee / r_irm1 + tm1_im_eq), t_term_1)
        t_m1_im2_op = np.where(im2_sig_valid[None, :], g_ca_m1_im2s * (t_out_2s_op + t_out_2i_op / r_irm1 + tm1_im_eq), t_term_1)

        te_if1_s, ga_if1_s, _ = _eval_segment_noise_temps(if1_stages, freqs_if1, if1_sig, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism)
        te_if1_i2, ga_if1_i2, _ = _eval_segment_noise_temps(if1_stages, f_if1_im2_safe, if1_im2, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism)
        te_if1_s = _apply_nf_tol_to_stage_te(if1_stages, te_if1_s, draws)
        te_if1_i2 = _apply_nf_tol_to_stage_te(if1_stages, te_if1_i2, draws)

        t_if1_s_ieee, _ = _propagate_segment_noise(t_m1_sig_ieee, ga_if1_s, te_if1_s, if1_stages, temp_c)
        t_if1_s_op, _ = _propagate_segment_noise(t_m1_sig_op, ga_if1_s, te_if1_s, if1_stages, temp_c)
        t_if1_i2_ieee, _ = _propagate_segment_noise(t_m1_im2_ieee, ga_if1_i2, te_if1_i2, if1_stages, temp_c)
        t_if1_i2_op, _ = _propagate_segment_noise(t_m1_im2_op, ga_if1_i2, te_if1_i2, if1_stages, temp_c)

        t_term_if1 = _resolve_t_phys(mix2, temp_c)
        t_if1_i2_ieee = np.where(if1_im2_valid[None, :], t_if1_i2_ieee, t_term_if1)
        t_if1_i2_op = np.where(if1_im2_valid[None, :], t_if1_i2_op, t_term_if1)

        t_m2_ieee = g_ca_m2_b * (t_if1_s_ieee + t_if1_i2_ieee / r_irm2 + tm2_eq)
        t_m2_op = g_ca_m2_b * (t_if1_s_op + t_if1_i2_op / r_irm2 + tm2_eq)

        te_if2, ga_if2, _ = _eval_segment_noise_temps(if2_stages, freqs_if2, if2_res, batch_shape, temp_c, collect_warnings=False, conservatism=conservatism)
        te_if2 = _apply_nf_tol_to_stage_te(if2_stages, te_if2, draws)
        t_out_tot_ieee, _ = _propagate_segment_noise(t_m2_ieee, ga_if2, te_if2, if2_stages, temp_c)
        t_out_tot_op, _ = _propagate_segment_noise(t_m2_op, ga_if2, te_if2, if2_stages, temp_c)

        g_a_tot_raw = rf_sig.g_a_tot * g_ca_m1_b * if1_sig.g_a_tot * g_ca_m2_b * if2_res.g_a_tot
        g_a_tot = np.where(~osc_mask & (g_a_tot_raw > 0.0), g_a_tot_raw, np.nan)
        t_rx_ieee = t_out_tot_ieee / g_a_tot - T0_K
        f_rx = 1.0 + t_rx_ieee / T0_K
        t_sys_k = t_out_tot_op / g_a_tot
        g_t_tot = np.where(~osc_mask, if2_res.p_del_load / p_avail_s_w, np.nan)

        n_rf, n_if1, n_if2 = len(rf_stages), len(if1_stages), len(if2_stages)
        m_stages = len(chain.stages)
        s11_stage = np.empty((m_stages, *batch_shape), dtype=np.complex128)
        g_t_cum = np.empty((m_stages, *batch_shape), dtype=float)
        if n_rf > 0:
            s11_stage[:n_rf] = rf_sig.s_stages[..., 0, 0]
            g_t_cum[:n_rf] = rf_sig.g_t_cum_to_stage
        s11_stage[m1_idx] = s11_m1
        g_t_cum[m1_idx] = (np.abs(rf_sig.a_load) ** 2) * (1.0 - abs(s11_m1) ** 2) / p_avail_s_w
        if n_if1 > 0:
            s11_stage[m1_idx + 1 : m2_idx] = if1_sig.s_stages[..., 0, 0]
            g_t_cum[m1_idx + 1 : m2_idx] = if1_sig.p_del_stage / p_avail_s_w
        s11_stage[m2_idx] = s11_m2
        g_t_cum[m2_idx] = (np.abs(if1_sig.a_load) ** 2) * (1.0 - abs(s11_m2) ** 2) / p_avail_s_w
        if n_if2 > 0:
            s11_stage[m2_idx + 1 :] = if2_res.s_stages[..., 0, 0]
            g_t_cum[m2_idx + 1 :] = if2_res.p_del_stage / p_avail_s_w
        stage_freqs_hz = [
            *([freqs_rf] * n_rf),
            freqs_rf,
            *([freqs_if1] * n_if1),
            freqs_if1,
            *([freqs_if2] * n_if2),
        ]

    iip3_w, iip2_w = _compute_batched_linearity(
        chain,
        list(chain.stages),
        s11_stage,
        np.where(~osc_mask[None, ...], g_t_cum, np.nan),
        stage_freqs_hz,
        draws,
        linearity_mode,
        invalid_mask=osc_mask,
    )
    n_floor_rbw_w = K_BOLTZMANN * t_sys_k * rbw_hz
    mds_w = n_floor_rbw_w * (10.0 ** (chain.snr_min_db / 10.0))
    sfdr3_ok = (~osc_mask) & np.isfinite(iip3_w) & (iip3_w > 0.0) & np.isfinite(n_floor_rbw_w) & (n_floor_rbw_w > 0.0)
    sfdr3_lin = np.where(
        sfdr3_ok,
        (np.where(sfdr3_ok, iip3_w, 1.0) / np.where(sfdr3_ok, n_floor_rbw_w, 1.0)) ** (2.0 / 3.0),
        np.nan,
    )

    # Batched worst-stage P1dB linear headroom ratio (P1dB_del / P_in_blk) consuming p1db_tol_db draws
    p_blk_w = float(dbm_to_w(max_blocker_dbm))
    p1db_ratios: list[np.ndarray] = []
    for k, st in enumerate(chain.stages):
        p1_50 = getattr(st, "p1db_dbm", None)
        if p1_50 is None or st.bypassed:
            continue
        dp1 = draws[st.id]["p1db_db"][:, None]
        one_minus_s11_sq = 1.0 - np.abs(s11_stage[k]) ** 2
        mismatch_50 = np.where(one_minus_s11_sq > 0.0, one_minus_s11_sq, np.nan)
        p1_del_w = float(dbm_to_w(float(p1_50))) * (10.0 ** (dp1 / 10.0)) * mismatch_50
        p_in_k_w = np.where(~osc_mask, g_t_cum[k] * p_blk_w, np.nan)
        ratio_k = np.where(
            (~osc_mask) & np.isfinite(p1_del_w) & np.isfinite(p_in_k_w) & (p_in_k_w > 0.0),
            p1_del_w / np.maximum(p_in_k_w, 1e-300),
            np.nan,
        )
        p1db_ratios.append(ratio_k)

    out_map: dict[str, np.ndarray] = {
        "G_T": g_t_tot,
        "NF_IEEE": f_rx,
        "T_sys": t_sys_k,
        "MDS": mds_w,
        "IIP3": iip3_w,
        "IIP2": iip2_w,
        "SFDR3": sfdr3_lin,
    }
    if p1db_ratios:
        out_map["P1dB_margin"] = np.min(np.stack(p1db_ratios, axis=0), axis=0)

    return (
        out_map,
        osc_mask,
        _dedup_warnings(warnings),
    )


# ---------------------------------------------------------------------------
# Public Monte Carlo Runner
# ---------------------------------------------------------------------------
def run_monte_carlo(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    n_trials: int = 1000,
    conservatism: ConservatismConfig | None = None,
    temp_corners: tuple[float, ...] | None = None,
    seed: int = 42,
    spec_limits: dict[str, float] | None = None,
    rbw_hz: float | None = None,
    use_fidelity_defaults: bool = False,
    include_samples: bool = False,
    max_blocker_dbm: float = -30.0,
) -> MonteCarloResult:
    """Run vectorized `(n_trials, n_freq)` Monte Carlo simulation over a receiver chain.

    Strictly aggregates statistical moments (`mean`, `std`, `+/-3-sigma`) in LINEAR units
    before converting back to dB/dBm (avoiding Jensen's inequality error from averaging dB).
    Labels uncertainty regime (`nominal_only` vs `assumed_fidelity_defaults` vs
    `explicit_tolerances_only`), records per-input tolerance sources, checked criteria,
    empirical 95% failure-rate upper bound, and canonical ``eval_identity``.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")
    freqs = np.asarray(freqs_hz, dtype=float)
    eff_rbw = float(rbw_hz) if rbw_hz is not None else float(chain.rbw_hz)
    eval_chain = chain if eff_rbw == chain.rbw_hz else chain.model_copy(update={"rbw_hz": eff_rbw})

    lin_mode = resolve_eval_linearity_mode(linearity_mode="coherent", conservatism=conservatism)
    sigma_mult = float(conservatism.sigma_multiplier) if conservatism is not None else 1.0
    corners = resolve_eval_temp_corners(temp_c=None, conservatism=conservatism, temp_corners=temp_corners)

    rng = np.random.default_rng(seed)
    draws, tol_records = _draw_stage_perturbations(
        eval_chain,
        n_trials,
        rng,
        use_fidelity_defaults=use_fidelity_defaults,
        sigma_mult=sigma_mult,
    )

    # Classify uncertainty regime honestly from active nonzero tolerance sources
    explicit_count = sum(1 for r in tol_records if r.source == "explicit")
    default_count = sum(1 for r in tol_records if r.source == "fidelity_default")
    if explicit_count == 0 and default_count == 0:
        uncertainty_regime: Literal[
            "nominal_only",
            "assumed_fidelity_defaults",
            "mixed_explicit_and_assumed",
            "explicit_tolerances_only",
        ] = "nominal_only"
    elif explicit_count > 0 and default_count == 0:
        uncertainty_regime = "explicit_tolerances_only"
    elif explicit_count == 0 and default_count > 0:
        uncertainty_regime = "assumed_fidelity_defaults"
    else:
        uncertainty_regime = "mixed_explicit_and_assumed"

    corner_cfg = conservatism.model_copy(update={"temp_corner": "nom"}) if conservatism is not None else None

    # Evaluate deterministic unperturbed reference across the EXACT same temp_corners tuple
    if len(corners) == 1:
        nom_res = evaluate_cascade(
            eval_chain,
            freqs,
            p_avail_s_dbm=max_blocker_dbm,
            linearity_mode=lin_mode,
            temp_c=corners[0],
            conservatism=corner_cfg,
        )
        nom_def = f"unperturbed_single_corner ({corners[0]:+.1f} C)"
    else:
        nom_corner_res = [
            evaluate_cascade(
                eval_chain,
                freqs,
                p_avail_s_dbm=max_blocker_dbm,
                linearity_mode=lin_mode,
                temp_c=tc,
                conservatism=corner_cfg,
            )
            for tc in corners
        ]
        nom_res = _combine_worst_case_cascade(nom_corner_res, corner_temps_c=corners)
        nom_def = "unperturbed_worst_corner_envelope (" + ", ".join(f"{t:+.1f} C" for t in corners) + ")"

    nom_has_osc = bool(np.any(nom_res.oscillation_hazard_mask))

    def _strict_nom(arr: np.ndarray, direction: Literal["min", "max"]) -> float:
        if nom_has_osc or np.any(~np.isfinite(arr)):
            return float("nan")
        return float(np.max(arr)) if direction == "max" else float(np.min(arr))

    nom_vals: dict[str, float] = {
        "G_T": _strict_nom(nom_res.g_t_tot_db, "min"),
        "NF_IEEE": _strict_nom(nom_res.nf_ieee_db, "max"),
        "T_sys": _strict_nom(nom_res.t_sys_k, "max"),
        "MDS": _strict_nom(nom_res.mds_rbw_dbm, "max"),
        "IIP3": _strict_nom(nom_res.iip3_dbm, "min"),
        "IIP2": _strict_nom(nom_res.iip2_dbm, "min"),
        "SFDR3": _strict_nom(nom_res.sfdr3_thermal_db, "min"),
    }
    # Deterministic unperturbed P1dB margin across exact corners
    p1_nom_stages: list[float] = []
    for k, st in enumerate(eval_chain.stages):
        p1_50 = getattr(st, "p1db_dbm", None)
        if p1_50 is None or st.bypassed:
            continue
        if nom_has_osc:
            p1_nom_stages.append(float("nan"))
            continue
        mismatch_50 = np.maximum(1.0 - np.abs(nom_res.s11_stage[k]) ** 2, 1e-30)
        p1_del = w_to_dbm(dbm_to_w(float(p1_50)) * mismatch_50)
        m_arr = p1_del - nom_res.p_del_stage_dbm[k]
        p1_nom_stages.append(float(np.min(m_arr)) if np.all(np.isfinite(m_arr)) else float("nan"))
    if p1_nom_stages:
        nom_vals["P1dB_margin"] = float("nan") if any(not math.isfinite(v) for v in p1_nom_stages) else float(min(p1_nom_stages))

    accum_lin: dict[str, np.ndarray] | None = None
    accum_osc = np.zeros((n_trials, freqs.size), dtype=bool)
    all_warnings: list[AuditWarning] = []
    seen_w: set[tuple[str, str | None, float | None]] = set()

    for tc in corners:
        mc_map, mc_osc, c_warns = _eval_mc_single_temp(
            eval_chain,
            freqs,
            draws,
            n_trials,
            temp_c=tc,
            conservatism=corner_cfg,
            linearity_mode=lin_mode,
            rbw_hz=eff_rbw,
            max_blocker_dbm=max_blocker_dbm,
        )
        accum_osc |= mc_osc
        for w in c_warns:
            sig = (w.code, w.stage_id, w.freq_hz)
            if sig not in seen_w:
                seen_w.add(sig)
                all_warnings.append(w)

        if accum_lin is None:
            accum_lin = mc_map
        else:
            for k, arr in mc_map.items():
                if _METRIC_SPEC_DIRECTION[k] == "max":
                    accum_lin[k] = np.maximum(accum_lin[k], arr)
                else:
                    accum_lin[k] = np.minimum(accum_lin[k], arr)

    assert accum_lin is not None
    spec_map = dict(spec_limits or {})

    if uncertainty_regime == "nominal_only":
        all_warnings.append(
            AuditWarning(
                code="MONTE_CARLO_NOMINAL_ONLY",
                severity=WarningSeverity.WARNING,
                message=(
                    f"Monte Carlo ran {n_trials} unperturbed nominal-only copies with zero active tolerances "
                    f"across corners {corners} C; empirical yield does not substantiate manufacturing variation."
                ),
                details={"n_trials": n_trials, "temp_corners_c": list(corners)},
            )
        )
    elif uncertainty_regime in ("assumed_fidelity_defaults", "mixed_explicit_and_assumed"):
        all_warnings.append(
            AuditWarning(
                code="MONTE_CARLO_ASSUMED_DEFAULTS",
                severity=WarningSeverity.INFO,
                message=(
                    f"Monte Carlo used generic assumed fidelity-default tolerances for {default_count} "
                    f"parameter(s) ({explicit_count} explicit); yield is exploratory and conditional on assumed defaults."
                ),
                details={"explicit_count": explicit_count, "assumed_default_count": default_count},
            )
        )

    def _to_display(metric: str, lin_arr: np.ndarray) -> np.ndarray:
        if metric in ("G_T", "NF_IEEE", "SFDR3", "P1dB_margin"):
            return lin_to_db(lin_arr)
        if metric in ("MDS", "IIP3", "IIP2"):
            return w_to_dbm(lin_arr)
        return lin_arr  # T_sys in K

    units_map = {
        "G_T": "dB",
        "NF_IEEE": "dB",
        "T_sys": "K",
        "MDS": "dBm",
        "IIP3": "dBm",
        "IIP2": "dBm",
        "SFDR3": "dB",
        "P1dB_margin": "dB",
    }

    osc_trial_mask = np.any(accum_osc, axis=1)
    core_invalid_trials = osc_trial_mask.copy()
    distributions: dict[str, MetricDistribution] = {}
    checked_criteria: dict[str, dict[str, Any]] = {}
    joint_pass = ~osc_trial_mask
    has_any_spec = False

    for metric_name, arr_2d in accum_lin.items():
        trial_invalid = osc_trial_mask | np.any(~np.isfinite(arr_2d), axis=1)
        if _METRIC_SPEC_DIRECTION[metric_name] == "max":
            trial_raw = np.max(arr_2d, axis=1)
        else:
            trial_raw = np.min(arr_2d, axis=1)
        trial_lin = np.where(trial_invalid, np.nan, trial_raw)

        if metric_name in ("G_T", "NF_IEEE", "T_sys", "MDS") or metric_name in spec_map:
            core_invalid_trials |= trial_invalid

        n_invalid_m = int(np.sum(trial_invalid))
        n_valid_m = int(n_trials - n_invalid_m)
        finite_lin = trial_lin[~trial_invalid]

        if finite_lin.size == 0:
            mean_v = std_v = p05_v = p50_v = p95_v = m3_v = p3_v = float("nan")
        else:
            mean_lin = float(np.mean(finite_lin))
            std_lin = float(np.std(finite_lin, ddof=1)) if finite_lin.size > 1 else 0.0
            p05_lin, p50_lin, p95_lin = [float(x) for x in np.percentile(finite_lin, [5.0, 50.0, 95.0])]
            floor_lin = 1.0 if metric_name == "NF_IEEE" else 1e-30
            m3_lin = max(mean_lin - 3.0 * std_lin, floor_lin)
            p3_lin = max(mean_lin + 3.0 * std_lin, floor_lin)

            mean_v = float(_to_display(metric_name, np.array([mean_lin]))[0])
            p05_v = float(_to_display(metric_name, np.array([p05_lin]))[0])
            p50_v = float(_to_display(metric_name, np.array([p50_lin]))[0])
            p95_v = float(_to_display(metric_name, np.array([p95_lin]))[0])
            m3_v = float(_to_display(metric_name, np.array([m3_lin]))[0])
            p3_v = float(_to_display(metric_name, np.array([p3_lin]))[0])
            if metric_name == "T_sys":
                std_v = std_lin
            else:
                std_v = abs(float(_to_display(metric_name, np.array([mean_lin + std_lin]))[0]) - mean_v)

        trial_disp = _to_display(metric_name, trial_lin)
        lim = spec_map.get(metric_name)
        yield_pct: float | None = None
        fail_upper_95: float | None = None
        if lim is not None:
            has_any_spec = True
            direction = _METRIC_SPEC_DIRECTION[metric_name]
            checked_criteria[metric_name] = {
                "operator": "<=" if direction == "max" else ">=",
                "limit": float(lim),
                "unit": units_map[metric_name],
            }
            if direction == "max":
                passed = (~trial_invalid) & np.isfinite(trial_disp) & (trial_disp <= float(lim))
            else:
                passed = (~trial_invalid) & np.isfinite(trial_disp) & (trial_disp >= float(lim))
            joint_pass &= passed
            n_fail_m = int(n_trials - np.sum(passed))
            yield_pct = float(100.0 * np.mean(passed))
            fail_upper_95 = _clopper_pearson_upper_95_pct(n_fail_m, n_trials)

        distributions[metric_name] = MetricDistribution(
            metric=metric_name,
            unit=units_map[metric_name],
            mean=mean_v,
            std=std_v,
            p05=p05_v,
            p50=p50_v,
            p95=p95_v,
            minus_3sigma=m3_v,
            plus_3sigma=p3_v,
            nominal=nom_vals[metric_name],
            spec_limit=float(lim) if lim is not None else None,
            yield_pct=yield_pct,
            empirical_failure_upper_95_pct=fail_upper_95,
            n_valid_trials=n_valid_m,
            n_invalid_trials=n_invalid_m,
            samples=trial_disp if include_samples else None,
        )

    n_osc_trials = int(np.sum(osc_trial_mask))
    n_invalid_chain = int(np.sum(core_invalid_trials))
    n_valid_chain = int(n_trials - n_invalid_chain)

    if n_invalid_chain > 0:
        all_warnings.append(
            AuditWarning(
                code="MONTE_CARLO_INVALID_TRIALS",
                severity=WarningSeverity.CRITICAL if n_osc_trials > 0 else WarningSeverity.WARNING,
                message=(
                    f"Monte Carlo excluded {n_invalid_chain}/{n_trials} invalid trial(s) "
                    f"({n_osc_trials} oscillation hazard) from statistical moments and counted them as failed in yield."
                ),
                details={
                    "n_trials": n_trials,
                    "n_valid_trials": n_valid_chain,
                    "n_invalid_trials": n_invalid_chain,
                    "n_oscillation_hazard_trials": n_osc_trials,
                },
            )
        )

    overall_yield_pct = float(100.0 * np.mean(joint_pass)) if has_any_spec else None
    overall_fail_upper = (
        _clopper_pearson_upper_95_pct(int(n_trials - np.sum(joint_pass)), n_trials) if has_any_spec else None
    )

    mc_identity = build_evaluation_identity(
        kind="monte_carlo",
        chain=eval_chain,
        freqs_hz=freqs,
        temp_corners=corners,
        linearity_mode=lin_mode,
        conservatism=conservatism,
        p_avail_s_dbm=max_blocker_dbm,
        extra={
            "n_trials": int(n_trials),
            "seed": int(seed),
            "use_fidelity_defaults": bool(use_fidelity_defaults),
            "spec_limits": {str(k): float(v) for k, v in sorted(spec_map.items())},
        },
    )

    return MonteCarloResult(
        chain_name=eval_chain.name,
        n_trials=n_trials,
        seed=seed,
        freqs_hz=freqs,
        temp_corners_c=corners,
        distributions=distributions,
        overall_yield_pct=overall_yield_pct,
        empirical_failure_upper_95_pct=overall_fail_upper,
        uncertainty_regime=uncertainty_regime,
        nominal_definition=nom_def,
        dependence_assumption="independent_gaussian_per_stage_parameter",
        checked_criteria=checked_criteria,
        tolerance_sources=tol_records,
        n_valid_trials=n_valid_chain,
        n_invalid_trials=n_invalid_chain,
        n_oscillation_hazard_trials=n_osc_trials,
        warnings=all_warnings,
        eval_identity=mc_identity,
    )


# ---------------------------------------------------------------------------
# OAT Tornado Sensitivity & Rev A EVB Risk Register
# ---------------------------------------------------------------------------
def run_oat_tornado(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    target_metric: Literal["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS", "AOA"] = "NF_IEEE",
    conservatism: ConservatismConfig | None = None,
    temp_c: float | None = None,
    rbw_hz: float | None = None,
    use_fidelity_defaults: bool = True,
    baseline_m: float = 0.5,
) -> TornadoResult:
    """Run One-at-a-Time (OAT) sensitivity ranking & Rev A EVB Risk Register.

    Perturbs each stage across its tolerance parameters, ranks drivers by absolute
    metric swing, tags with stage `fidelity` and active `AuditWarning` codes, and
    ranks EVB characterization priorities.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    eff_rbw = float(rbw_hz) if rbw_hz is not None else float(chain.rbw_hz)
    eval_chain = chain if eff_rbw == chain.rbw_hz else chain.model_copy(update={"rbw_hz": eff_rbw})
    lin_mode = resolve_eval_linearity_mode(linearity_mode="coherent", conservatism=conservatism)
    sigma_mult = float(conservatism.sigma_multiplier) if conservatism is not None else 1.0

    nom_res = evaluate_cascade(
        eval_chain, freqs, linearity_mode=lin_mode, temp_c=temp_c, conservatism=conservatism
    )
    warns_by_stage: dict[str, list[str]] = {}
    for w in nom_res.warnings:
        if w.stage_id:
            warns_by_stage.setdefault(w.stage_id, [])
            if w.code not in warns_by_stage[w.stage_id]:
                warns_by_stage[w.stage_id].append(w.code)

    def _extract_target(ch: Chain) -> float:
        res = evaluate_cascade(ch, freqs, linearity_mode=lin_mode, temp_c=temp_c, conservatism=conservatism)
        if np.any(res.oscillation_hazard_mask):
            return float("nan")
        if target_metric == "AOA":
            gd = res.group_delay_tot_s if res.group_delay_tot_s is not None else np.zeros_like(freqs)
            tau_ns = float(np.median(gd)) * 1e9
            return tau_ns
        if target_metric == "NF_IEEE":
            return float(np.max(res.nf_ieee_db))
        if target_metric == "IIP3":
            return float(np.min(res.iip3_dbm))
        if target_metric == "SFDR3":
            return float(np.min(res.sfdr3_thermal_db))
        if target_metric == "G_T":
            return float(np.min(res.g_t_tot_db))
        if target_metric == "MDS":
            return float(np.max(res.mds_rbw_dbm))
        raise ValueError(f"Unsupported Tornado target_metric '{target_metric}'.")

    nom_val = _extract_target(eval_chain)
    unit_map = {
        "NF_IEEE": "dB",
        "IIP3": "dBm",
        "SFDR3": "dB",
        "G_T": "dB",
        "MDS": "dBm",
        "AOA": "deg",
    }

    entries: list[TornadoEntry] = []

    for st in eval_chain.stages:
        if st.bypassed:
            continue
        f_mid = float(np.median(freqs))
        lam_m = 299_792_458.0 / max(f_mid, 1.0)
        fid_weight = float(FIDELITY_UNCERTAINTY_WEIGHT[st.fidelity])
        st_warns = warns_by_stage.get(st.id, [])

        # Determine applicable OAT parameters for this stage
        oat_params: list[tuple[str, str, float]] = []

        g_tol = _resolve_tol_3sig(st, "gain_tol_db", use_fidelity_defaults=use_fidelity_defaults, sigma_mult=sigma_mult)
        if g_tol > 0.0:
            if st.is_sparam_backed:
                oat_params.append(("gain_delta_db", f"+/-{g_tol:.2f} dB", g_tol))
            elif hasattr(st, "gain_db"):
                oat_params.append(("gain_db", f"+/-{g_tol:.2f} dB", g_tol))
            elif hasattr(st, "insertion_loss_db"):
                oat_params.append(("insertion_loss_db", f"+/-{g_tol:.2f} dB", g_tol))
            elif isinstance(st, Mixer):
                oat_params.append(("conversion_gain_db", f"+/-{g_tol:.2f} dB", g_tol))

        nf_tol = _resolve_tol_3sig(st, "nf_tol_db", use_fidelity_defaults=use_fidelity_defaults, sigma_mult=sigma_mult)
        if nf_tol > 0.0 and hasattr(st, "nf_db"):
            oat_params.append(("nf_db", f"+/-{nf_tol:.2f} dB", nf_tol))

        iip3_tol = _resolve_tol_3sig(st, "iip3_tol_db", use_fidelity_defaults=use_fidelity_defaults, sigma_mult=sigma_mult)
        if iip3_tol > 0.0 and getattr(st, "iip3_dbm", None) is not None:
            oat_params.append(("iip3_dbm", f"+/-{iip3_tol:.2f} dB", iip3_tol))

        if target_metric == "AOA":
            ph_tol = _resolve_tol_3sig(st, "phase_tol_deg", use_fidelity_defaults=use_fidelity_defaults, sigma_mult=sigma_mult)
            if ph_tol > 0.0:
                aoa_swing_deg = math.degrees((2.0 * math.radians(ph_tol)) * lam_m / (2.0 * math.pi * max(baseline_m, 1e-3)))
                entries.append(
                    TornadoEntry(
                        stage_id=st.id,
                        stage_name=st.name or st.id,
                        stage_kind=st.kind,
                        fidelity=st.fidelity,
                        parameter="phase_tol_deg",
                        delta_label=f"+/-{ph_tol:.1f} deg",
                        low_metric=-0.5 * aoa_swing_deg,
                        high_metric=0.5 * aoa_swing_deg,
                        swing_abs=aoa_swing_deg,
                        evb_priority_score=aoa_swing_deg * fid_weight,
                        active_warnings=st_warns,
                    )
                )
            continue

        for pname, label, delta in oat_params:
            vals_pair: list[float] = []
            for sign in (-1.0, 1.0):
                if pname == "gain_delta_db":
                    base_gd = float(st.gain_delta_db or 0.0)
                    st_p = st.model_copy(update={"gain_delta_db": base_gd + sign * delta})
                else:
                    curr_val = float(getattr(st, pname))
                    new_val = curr_val + sign * delta
                    if pname in ("nf_db", "insertion_loss_db"):
                        new_val = max(0.0, new_val)
                    st_p = st.model_copy(update={pname: new_val})
                ch_p = replace_stage(eval_chain, st.id, st_p)
                vals_pair.append(_extract_target(ch_p))
            v_lo, v_hi = min(vals_pair), max(vals_pair)
            swing = v_hi - v_lo
            if swing <= 1e-9:
                continue
            entries.append(
                TornadoEntry(
                    stage_id=st.id,
                    stage_name=st.name or st.id,
                    stage_kind=st.kind,
                    fidelity=st.fidelity,
                    parameter=pname,
                    delta_label=label,
                    low_metric=v_lo,
                    high_metric=v_hi,
                    swing_abs=swing,
                    evb_priority_score=swing * fid_weight,
                    active_warnings=st_warns,
                )
            )

    by_swing = sorted(entries, key=lambda e: e.swing_abs, reverse=True)
    ranked_entries = [e.model_copy(update={"rank": idx + 1}) for idx, e in enumerate(by_swing)]

    by_prio = sorted(entries, key=lambda e: e.evb_priority_score, reverse=True)
    risk_reg = [e.model_copy(update={"rank": idx + 1}) for idx, e in enumerate(by_prio)]

    torn_id = build_evaluation_identity(
        kind="tornado",
        chain=eval_chain,
        freqs_hz=freqs,
        temp_c=temp_c,
        linearity_mode=lin_mode,
        conservatism=conservatism,
        extra={
            "target_metric": target_metric,
            "use_fidelity_defaults": bool(use_fidelity_defaults),
            "baseline_m": float(baseline_m),
        },
    )

    return TornadoResult(
        chain_name=eval_chain.name,
        target_metric=target_metric,
        unit=unit_map[target_metric],
        nominal_metric=nom_val,
        entries=ranked_entries,
        risk_register=risk_reg,
        eval_identity=torn_id,
    )
