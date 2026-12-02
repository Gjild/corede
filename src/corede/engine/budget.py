"""Top-down band-indexed RF budgeter and 1-DOF gain leveler (Phase 1).

Implements docs/SPEC.md §§6 and 7.2:
- Band-indexed SystemBudget from RequirementSpec + optional Antenna / ADC / Balun.
- IEEE vs. realized antenna gain (G_IEEE vs. G_real) and Antenna Factor AF(f)
  without double-counting antenna mismatch loss.
- ITU-R P.372 external antenna noise temperature T_ant(f) and external-noise-limited
  band flagging.
- Mast-head vs. shelter LNA feasibility (SurgeArrestor, coax RF loss & DC drop,
  BiasTee resistance/current check).
- Gain window [G_min, G_max] balancing ADC noise loading against die-pin
  voltage-domain clipping, plus Direct-RF Nyquist dead-zone collision checks.
- 1-DOF level_chain_gain() adjusting a designated DSA, LNA, Mixer, or .s2p
  gain_delta_db stage to hit target ADC noise loading while reporting per-stage
  delivered P1dB headroom.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import optimize

from corede.engine.cascade import (
    CascadeResult,
    compute_pulsed_elint_sensitivity,
    dbm_to_w,
    evaluate_adc_interface,
    evaluate_cascade,
    lin_to_db,
    w_to_dbm,
)
from corede.engine.identity import EvaluationIdentity, build_evaluation_identity
from corede.engine.models import (
    ADC,
    C_LIGHT,
    DSA,
    K_BOLTZMANN,
    LNA,
    T0_K,
    Antenna,
    AuditWarning,
    Balun,
    BiasTee,
    ButterworthFilter,
    Chain,
    ConservatismConfig,
    FilterBranch,
    GenericBalun,
    GenericDSA,
    GenericLimiter,
    GenericLNA,
    GenericMixer,
    GenericMultiplier,
    GenericSwitchedBank,
    Mixer,
    RequirementSpec,
    RFNode,
    TransmissionLine,
    WarningSeverity,
    generate_adaptive_freq_grid,
    replace_stage,
)
from corede.engine.sparam import evaluate_linear_segment

ETA0_OHM: float = 120.0 * math.pi  # Free-space characteristic impedance (Ohm)


# ---------------------------------------------------------------------------
# Budget & Leveler Schemas
# ---------------------------------------------------------------------------
class BandSpec(BaseModel):
    """Frequency sub-band specification for top-down system budgeting."""

    band_id: str = Field(min_length=1)
    f_low_hz: float = Field(gt=0.0)
    f_high_hz: float = Field(gt=0.0)
    max_blocker_dbm: float = -30.0
    target_mds_dbm: float | None = None
    target_field_uv_m: float | None = Field(default=None, gt=0.0)
    n_points: int = Field(default=11, ge=2)


class MastheadFeasibility(BaseModel):
    """Mast-head vs. shelter LNA feed-loss and remote DC power-drop audit."""

    feed_loss_max_db: float
    max_nf_budget_db: float
    coax_dc_drop_v: float
    biastee_dc_drop_v: float
    total_dc_drop_v: float
    masthead_lna_required: bool
    warnings: list[AuditWarning] = Field(default_factory=list)


class BandBudgetResult(BaseModel):
    """Top-down feasible design envelope for one frequency band."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    band_id: str
    freqs_hz: np.ndarray
    t_ant_k: np.ndarray
    antenna_factor_db_m: np.ndarray
    req_terminal_mds_dbm: np.ndarray
    max_nf_db: np.ndarray
    external_noise_limited: bool
    ext_noise_fraction: np.ndarray
    eff_noise_floor_rbw_dbm: np.ndarray
    min_iip3_dbm: np.ndarray
    min_iip2_dbm: np.ndarray
    max_blocker_dbm: float
    min_p1db_dbm: float
    adc_p_fs_dbm: float | None = None
    adc_v_fs_die_pk_v: float | None = None
    adc_nsd_dbm_hz: float | None = None
    g_min_db: np.ndarray | None = None
    g_max_db: np.ndarray | None = None
    required_agc_dr_db: float | None = None
    nyquist_collisions_hz: list[float] = Field(default_factory=list)
    masthead_check: MastheadFeasibility | None = None
    # Phase 2 Pulsed-ELINT companion fields (None when spec.pulse_width_s is None)
    elint_b_det_hz: float | None = None
    elint_snr_req_db: float | None = None
    elint_req_mds_dbm: np.ndarray | None = None
    elint_max_nf_db: np.ndarray | None = None
    elint_min_iip3_dbm: np.ndarray | None = None
    warnings: list[AuditWarning] = Field(default_factory=list)


class SystemBudget(BaseModel):
    """Band-indexed top-down system budget (docs/SPEC.md §7.2)."""

    spec_name: str
    bands: dict[str, BandBudgetResult]
    warnings: list[AuditWarning] = Field(default_factory=list)


class LevelResult(BaseModel):
    """Result of 1-DOF chain gain leveling for target ADC noise loading."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    leveled_chain: Chain
    cascade_result: CascadeResult
    stage_id: str
    parameter_name: str
    old_value: float
    new_value: float
    target_adc_loading_db: float
    achieved_loading_db: np.ndarray
    min_achieved_loading_db: float
    adc_clipping_margin_db: np.ndarray
    stage_p1db_margins_db: dict[str, float]
    bottleneck_p1db_stage_id: str | None
    converged: bool
    warnings: list[AuditWarning] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# ADC Full-Scale & Antenna Field-Strength Helpers
# ---------------------------------------------------------------------------
def resolve_adc_fullscale(
    adc: ADC,
    balun: Balun | None = None,
) -> tuple[float, float, float, list[AuditWarning]]:
    """Resolve ADC full-scale power (dBm), die-pin peak voltage (V), and NSD (dBm/Hz).

    docs/SPEC.md §6.1:
        V_FS,die,pk = V_FS,pp / 2
        P_FS        = V_FS,die,pk^2 / (2 * Z_in,diff)
        NSD_ADC     = P_FS_dBm + nsd_dbfs_hz
    """
    del balun  # Die-pin V_FS,pk and P_FS are defined at the ADC differential input pins
    warnings: list[AuditWarning] = []

    if adc.v_fs_pp_v is None and adc.p_fs_dbm is None:
        raise ValueError(
            f"ADC '{adc.id}' must specify either v_fs_pp_v or p_fs_dbm (no hidden default)."
        )

    p_fs_from_pp: float | None = None
    v_pk_from_pp: float | None = None
    if adc.v_fs_pp_v is not None:
        v_pk_from_pp = 0.5 * float(adc.v_fs_pp_v)
        p_fs_w = (v_pk_from_pp**2) / (2.0 * float(adc.z_in_diff_ohm))
        p_fs_from_pp = float(w_to_dbm(p_fs_w))

    p_fs_from_dbm: float | None = None
    v_pk_from_dbm: float | None = None
    if adc.p_fs_dbm is not None:
        p_fs_from_dbm = float(adc.p_fs_dbm)
        p_fs_w = float(dbm_to_w(p_fs_from_dbm))
        v_pk_from_dbm = math.sqrt(2.0 * float(adc.z_in_diff_ohm) * p_fs_w)

    if p_fs_from_pp is not None and p_fs_from_dbm is not None:
        assert v_pk_from_pp is not None
        if abs(p_fs_from_pp - p_fs_from_dbm) > 0.25:
            warnings.append(
                AuditWarning(
                    code="ADC_FULLSCALE_SPEC_MISMATCH",
                    severity=WarningSeverity.WARNING,
                    stage_id=adc.id,
                    message=(
                        f"ADC '{adc.id}' v_fs_pp_v={adc.v_fs_pp_v:.3f} V ({p_fs_from_pp:.2f} dBm "
                        f"at {adc.z_in_diff_ohm:.1f} Ohm) disagrees with p_fs_dbm={p_fs_from_dbm:.2f} dBm; "
                        "using v_fs_pp_v."
                    ),
                    details={"p_fs_from_v_pp_dbm": p_fs_from_pp, "p_fs_dbm": p_fs_from_dbm},
                )
            )
        p_fs_dbm = p_fs_from_pp
        v_fs_die_pk_v = v_pk_from_pp
    elif p_fs_from_pp is not None:
        assert v_pk_from_pp is not None
        p_fs_dbm = p_fs_from_pp
        v_fs_die_pk_v = v_pk_from_pp
    else:
        assert p_fs_from_dbm is not None and v_pk_from_dbm is not None
        p_fs_dbm = p_fs_from_dbm
        v_fs_die_pk_v = v_pk_from_dbm

    adc_nsd_dbm_hz = p_fs_dbm + float(adc.nsd_dbfs_hz)
    return p_fs_dbm, v_fs_die_pk_v, adc_nsd_dbm_hz, warnings


def field_strength_to_available_mds_dbm(
    field_uv_m: float,
    freqs_hz: np.ndarray,
    antenna: Antenna | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert electric field sensitivity (uV/m) to available terminal MDS (dBm) and AF (dB/m).

    docs/SPEC.md §7.2 (IEEE vs. Realized Gain mismatch consistency):
    - If ``gain_type == 'ieee'``: ``G_IEEE = 10**(gain_db/10)``, ``G_real = G_IEEE * (1 - |Gamma_ant|^2)``.
    - If ``gain_type == 'realized'``: ``G_real = 10**(gain_db/10)``, ``G_IEEE = G_real / (1 - |Gamma_ant|^2)``.
    Available terminal power is ``P_avail = (E_rms^2 / eta0) * (lambda^2 / (4*pi)) * G_IEEE``
    so mismatch loss ``(1 - |Gamma_ant|^2)`` is never double-counted by ``sparam.py``.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    e_rms = float(field_uv_m) * 1e-6
    lam = C_LIGHT / freqs

    if antenna is None:
        g_ieee = np.ones_like(freqs)
        g_real = np.ones_like(freqs)
        z0_ohm = 50.0
    else:
        z0_ohm = float(antenna.z0_ohm)
        gamma_ant = antenna.reflection_coeff(freqs)
        mismatch = np.maximum(1.0 - np.abs(gamma_ant) ** 2, 1e-12)
        g_lin = np.full_like(freqs, 10.0 ** (antenna.gain_db / 10.0))
        if antenna.gain_type == "ieee":
            g_ieee = g_lin
            g_real = g_ieee * mismatch
        else:
            g_real = g_lin
            g_ieee = g_real / mismatch

    p_avail_w = (e_rms**2 / ETA0_OHM) * (lam**2 / (4.0 * np.pi)) * g_ieee
    mds_dbm = w_to_dbm(p_avail_w)

    af_lin = (1.0 / lam) * np.sqrt((4.0 * np.pi * ETA0_OHM) / (z0_ohm * np.maximum(g_real, 1e-30)))
    af_db_m = 20.0 * np.log10(af_lin)
    return mds_dbm, af_db_m


def check_masthead_feasibility(
    feed_stages: Sequence[RFNode],
    freqs_hz: np.ndarray,
    max_nf_budget_db: float,
    *,
    lna_min_nf_db: float = 1.5,
    lna_current_a: float = 0.1,
    supply_v: float = 5.0,
    min_lna_v: float = 3.3,
) -> MastheadFeasibility:
    """Audit whether mast-head LNA placement is required and verify coax DC voltage drop.

    docs/SPEC.md §7.2: Evaluates passive feed loss (SurgeArrestor, coax, BiasTee) via
    ``evaluate_linear_segment`` and checks DC drop ``I_LNA * R_DC`` across coax & bias-tee.
    """
    freqs = np.asarray(freqs_hz, dtype=float)
    warnings: list[AuditWarning] = []

    if len(feed_stages) > 0:
        seg_res = evaluate_linear_segment(feed_stages, freqs)
        warnings.extend(seg_res.warnings)
        feed_loss_db = -lin_to_db(np.maximum(seg_res.g_a_tot, 1e-30))
        feed_loss_max_db = float(np.max(feed_loss_db))
    else:
        feed_loss_max_db = 0.0

    coax_r_ohm = sum(
        st.length_m * st.dc_resistance_ohm_per_m
        for st in feed_stages
        if isinstance(st, TransmissionLine) and not st.bypassed
    )
    biastee_r_ohm = sum(
        st.dc_resistance_ohm
        for st in feed_stages
        if isinstance(st, BiasTee) and not st.bypassed
    )
    coax_dc_drop_v = float(lna_current_a * coax_r_ohm)
    biastee_dc_drop_v = float(lna_current_a * biastee_r_ohm)
    total_dc_drop_v = coax_dc_drop_v + biastee_dc_drop_v

    masthead_required = bool(
        np.isfinite(max_nf_budget_db) and (feed_loss_max_db > (max_nf_budget_db - lna_min_nf_db))
    )
    if masthead_required:
        warnings.append(
            AuditWarning(
                code="MASTHEAD_LNA_REQUIRED",
                severity=WarningSeverity.WARNING,
                message=(
                    f"Passive feed loss ({feed_loss_max_db:.2f} dB) exceeds remaining NF budget "
                    f"({max_nf_budget_db:.2f} - {lna_min_nf_db:.2f} dB); mast-head LNA required."
                ),
                details={
                    "feed_loss_max_db": feed_loss_max_db,
                    "max_nf_budget_db": float(max_nf_budget_db),
                },
            )
        )

    if (supply_v - total_dc_drop_v) < min_lna_v:
        warnings.append(
            AuditWarning(
                code="COAX_DC_DROP_EXCESSIVE",
                severity=WarningSeverity.WARNING,
                message=(
                    f"Remote mast-head LNA voltage after coax/bias-tee drop "
                    f"({supply_v - total_dc_drop_v:.2f} V) falls below minimum {min_lna_v:.2f} V."
                ),
                details={"total_dc_drop_v": total_dc_drop_v, "supply_v": supply_v},
            )
        )

    for st in feed_stages:
        if isinstance(st, BiasTee) and not st.bypassed and lna_current_a > st.i_max_a:
            warnings.append(
                AuditWarning(
                    code="BIASTEE_CURRENT_EXCEEDED",
                    severity=WarningSeverity.CRITICAL,
                    stage_id=st.id,
                    message=(
                        f"BiasTee '{st.id}' rated for {st.i_max_a:.3f} A cannot supply "
                        f"{lna_current_a:.3f} A."
                    ),
                )
            )

    return MastheadFeasibility(
        feed_loss_max_db=feed_loss_max_db,
        max_nf_budget_db=float(max_nf_budget_db),
        coax_dc_drop_v=coax_dc_drop_v,
        biastee_dc_drop_v=biastee_dc_drop_v,
        total_dc_drop_v=total_dc_drop_v,
        masthead_lna_required=masthead_required,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Top-Down System Budget Computation
# ---------------------------------------------------------------------------
def compute_budget(
    spec: RequirementSpec,
    *,
    bands: Sequence[BandSpec] | None = None,
    antenna: Antenna | None = None,
    adc: ADC | None = None,
    balun: Balun | None = None,
    max_blocker_dbm: float = -30.0,
    adc_noise_loading_db: float = 8.0,
    blocker_p1db_backoff_db: float = 10.0,
    temp_gain_swing_db: float = 0.0,
    ref_nf_db: float = 6.0,
    feed_stages: Sequence[RFNode] | None = None,
    nyquist_guard_frac: float = 0.05,
    check_rf_nyquist: bool = True,
) -> SystemBudget:
    """Compute top-down band-indexed RF design envelope from RequirementSpec.

    docs/SPEC.md §§6 and 7.2:
    - Derives required terminal MDS (dBm) from target_mds_dbm or target_field_uv_m.
    - Uses ITU-R P.372 / Antenna.noise_temp_k(f) to compute max allowed NF and flag
      external-noise-limited bands (T_ant >= 2*T0).
    - Computes required IIP3 & IIP2 from SFDR3/SFDR2 and operating noise floor.
    - Computes required stage P1dB from max blocker + backoff.
    - Computes [G_min, G_max] gain window and required AGC dynamic range for ADC
      noise loading vs. die-pin voltage-domain composite clipping.
    - Checks Direct-RF Nyquist dead zones around k * f_s / 2.
    """
    band_list = (
        list(bands)
        if bands is not None
        else [
            BandSpec(
                band_id="full_band",
                f_low_hz=spec.f_min_hz,
                f_high_hz=spec.f_max_hz,
                max_blocker_dbm=max_blocker_dbm,
            )
        ]
    )

    adc_p_fs_dbm: float | None = None
    adc_v_fs_pk: float | None = None
    adc_nsd_dbm_hz: float | None = None
    adc_warns: list[AuditWarning] = []
    if adc is not None:
        adc_p_fs_dbm, adc_v_fs_pk, adc_nsd_dbm_hz, adc_warns = resolve_adc_fullscale(adc, balun)

    band_results: dict[str, BandBudgetResult] = {}
    all_warnings: list[AuditWarning] = list(adc_warns)

    for band in band_list:
        freqs = np.linspace(band.f_low_hz, band.f_high_hz, band.n_points)
        b_warns: list[AuditWarning] = []

        t_ant_k = (
            antenna.noise_temp_k(freqs)
            if antenna is not None
            else np.full_like(freqs, T0_K)
        )

        # Determine target terminal MDS and Antenna Factor
        eff_field = band.target_field_uv_m if band.target_field_uv_m is not None else spec.target_field_uv_m
        eff_mds = band.target_mds_dbm if band.target_mds_dbm is not None else spec.target_mds_dbm

        _, af_db_m = field_strength_to_available_mds_dbm(eff_field or 1.0, freqs, antenna)

        if eff_field is not None and eff_mds is not None:
            mds_from_field, _ = field_strength_to_available_mds_dbm(eff_field, freqs, antenna)
            req_mds_dbm = np.minimum(np.full_like(freqs, eff_mds), mds_from_field)
        elif eff_field is not None:
            req_mds_dbm, _ = field_strength_to_available_mds_dbm(eff_field, freqs, antenna)
        elif eff_mds is not None:
            req_mds_dbm = np.full_like(freqs, float(eff_mds))
        else:
            # Anchor MDS cleanly to ref_nf_db + T_ant when neither MDS nor E-field is given
            t_sys_ref = t_ant_k + T0_K * (10.0 ** (ref_nf_db / 10.0) - 1.0)
            req_mds_dbm = w_to_dbm(K_BOLTZMANN * t_sys_ref * spec.rbw_hz) + spec.ref_snr_db

        # Required Max NF & External-Noise-Limited Check
        p_noise_max_w = dbm_to_w(req_mds_dbm - spec.ref_snr_db)
        t_sys_max_k = p_noise_max_w / (K_BOLTZMANN * spec.rbw_hz)
        t_rx_max_k = t_sys_max_k - t_ant_k

        max_nf_db = np.where(
            t_rx_max_k > 0.0,
            lin_to_db(1.0 + np.maximum(t_rx_max_k, 0.0) / T0_K),
            np.nan,
        )
        if np.any(t_rx_max_k <= 0.0):
            worst_idx = int(np.argmin(t_rx_max_k))
            b_warns.append(
                AuditWarning(
                    code="EXTERNAL_NOISE_EXCEEDS_MDS",
                    severity=WarningSeverity.CRITICAL,
                    freq_hz=float(freqs[worst_idx]),
                    message=(
                        f"Band '{band.band_id}': external antenna noise T_ant={t_ant_k[worst_idx]:.0f} K "
                        f"alone exceeds target MDS noise budget ({req_mds_dbm[worst_idx]:.1f} dBm)."
                    ),
                )
            )

        ext_noise_fraction = t_ant_k / np.maximum(t_sys_max_k, t_ant_k)
        external_noise_limited = bool(np.any(t_ant_k >= 2.0 * T0_K))
        if external_noise_limited:
            b_warns.append(
                AuditWarning(
                    code="EXTERNAL_NOISE_LIMITED",
                    severity=WarningSeverity.INFO,
                    freq_hz=float(freqs[int(np.argmax(t_ant_k))]),
                    message=(
                        f"Band '{band.band_id}' is external-noise-limited "
                        f"(peak T_ant={float(np.max(t_ant_k)):.0f} K); prioritize IIP3/IIP2 over sub-dB LNA NF."
                    ),
                    details={"max_t_ant_k": float(np.max(t_ant_k))},
                )
            )

        # Operating noise floor & required IIP3 / IIP2 / P1dB
        eff_noise_floor_rbw_dbm = w_to_dbm(K_BOLTZMANN * np.maximum(t_sys_max_k, t_ant_k) * spec.rbw_hz)
        min_iip3_dbm = eff_noise_floor_rbw_dbm + 1.5 * spec.sfdr3_db
        min_iip2_dbm = eff_noise_floor_rbw_dbm + 2.0 * spec.sfdr2_db
        b_blocker = band.max_blocker_dbm
        min_p1db_dbm = float(b_blocker + blocker_p1db_backoff_db)

        # Gain Window [G_min, G_max] & Direct-RF Nyquist Dead-Zone Guard
        g_min_db: np.ndarray | None = None
        g_max_db: np.ndarray | None = None
        req_agc_dr_db: float | None = None
        nyquist_collisions: list[float] = []

        if adc is not None:
            assert adc_p_fs_dbm is not None and adc_v_fs_pk is not None and adc_nsd_dbm_hz is not None
            t_rx_ref_k = np.where(
                np.isfinite(max_nf_db) & (max_nf_db >= 0.0),
                T0_K * (10.0 ** (np.where(np.isfinite(max_nf_db), max_nf_db, ref_nf_db) / 10.0) - 1.0),
                T0_K * (10.0 ** (ref_nf_db / 10.0) - 1.0),
            )
            t_sys_eff_k = t_ant_k + t_rx_ref_k
            n0_ant_dbm_hz = w_to_dbm(K_BOLTZMANN * t_sys_eff_k)
            half_swing = 0.5 * abs(temp_gain_swing_db)

            g_min_db = (adc_nsd_dbm_hz + adc_noise_loading_db) - n0_ant_dbm_hz + half_swing

            # Die-pin voltage-domain composite peak clipping limit across 0 -> f_ADC,BW
            v_pk_blocker_in = math.sqrt(2.0 * adc.z_in_diff_ohm * float(dbm_to_w(b_blocker)))
            v_rms_noise_in = np.sqrt(adc.z_in_diff_ohm * K_BOLTZMANN * t_sys_eff_k * adc.f_adc_bw_hz)

            v_pk_dither = 0.0
            if adc.dither_power_dbfs is not None:
                v_rms_dither = math.sqrt(
                    adc.z_in_diff_ohm * float(dbm_to_w(adc_p_fs_dbm + adc.dither_power_dbfs))
                )
                dither_crest_lin = 10.0 ** ((adc.dither_crest_db or 6.0) / 20.0)
                v_pk_dither = v_rms_dither * dither_crest_lin

            v_avail_rf_pk = max(adc_v_fs_pk - v_pk_dither, 1e-12)
            v_in_composite = v_pk_blocker_in + adc.noise_crest_sigma * v_rms_noise_in
            g_max_db = 20.0 * np.log10(v_avail_rf_pk / np.maximum(v_in_composite, 1e-30)) - half_swing

            req_agc_dr_db = float(max(0.0, np.max(g_min_db - g_max_db)))
            if req_agc_dr_db > 0.0:
                b_warns.append(
                    AuditWarning(
                        code="GAIN_WINDOW_INVERTED_AGC_REQUIRED",
                        severity=WarningSeverity.INFO,
                        message=(
                            f"Band '{band.band_id}': G_min exceeds G_max by {req_agc_dr_db:.2f} dB; "
                            "AGC/DSA attenuation required between sensitivity and max-blocker states."
                        ),
                        details={"required_agc_dr_db": req_agc_dr_db},
                    )
                )

            # Direct-RF Nyquist zone boundary guard: k * f_s / 2 (only applies when ADC samples RF directly)
            if check_rf_nyquist:
                guard_hz = nyquist_guard_frac * 0.5 * adc.fs_hz
                k_nyq = 1
                while True:
                    f_nyq = 0.5 * k_nyq * adc.fs_hz
                    if f_nyq - guard_hz > band.f_high_hz:
                        break
                    if (band.f_low_hz - guard_hz) <= f_nyq <= (band.f_high_hz + guard_hz):
                        nyquist_collisions.append(float(f_nyq))
                        b_warns.append(
                            AuditWarning(
                                code="NYQUIST_DEAD_ZONE_COLLISION",
                                severity=WarningSeverity.WARNING,
                                stage_id=adc.id,
                                freq_hz=float(f_nyq),
                                message=(
                                    f"Band '{band.band_id}' overlaps ADC Nyquist boundary "
                                    f"k*fs/2 = {f_nyq / 1e6:.2f} MHz (+/- {guard_hz / 1e6:.2f} MHz)."
                                ),
                            )
                        )
                    k_nyq += 1

        masthead_res: MastheadFeasibility | None = None
        if feed_stages is not None:
            finite_nf = max_nf_db[np.isfinite(max_nf_db)]
            nf_budget_min = float(np.min(finite_nf)) if finite_nf.size > 0 else 0.0
            masthead_res = check_masthead_feasibility(feed_stages, freqs, nf_budget_min)
            b_warns.extend(masthead_res.warnings)

        # Companion Pulsed-ELINT matched-filter budget when spec.pulse_width_s is populated
        elint_b_det: float | None = None
        elint_snr_req: float | None = None
        elint_req_mds: np.ndarray | None = None
        elint_max_nf: np.ndarray | None = None
        elint_min_iip3: np.ndarray | None = None
        if spec.pulse_width_s is not None:
            pd_val = spec.pd if spec.pd is not None else 0.9
            pfa_val = spec.pfa if spec.pfa is not None else 1e-6
            np_val = spec.n_pulses if spec.n_pulses is not None else 1
            elint_b_det = 1.0 / float(spec.pulse_width_s)
            ref_elint = compute_pulsed_elint_sensitivity(
                t_ant_k + T0_K * (10.0 ** (ref_nf_db / 10.0) - 1.0),
                spec.pulse_width_s,
                pd=pd_val,
                pfa=pfa_val,
                n_pulses=np_val,
            )
            elint_snr_req = ref_elint.snr_required_db
            if spec.target_elint_mds_dbm is not None:
                elint_req_mds = np.full_like(freqs, float(spec.target_elint_mds_dbm))
            else:
                elint_req_mds = ref_elint.mds_elint_dbm
            p_n_elint_max = dbm_to_w(elint_req_mds - elint_snr_req)
            t_sys_elint_max = p_n_elint_max / (K_BOLTZMANN * elint_b_det)
            t_rx_elint_max = t_sys_elint_max - t_ant_k
            elint_max_nf = np.where(
                t_rx_elint_max > 0.0,
                lin_to_db(1.0 + np.maximum(t_rx_elint_max, 0.0) / T0_K),
                np.nan,
            )
            elint_n_floor = w_to_dbm(K_BOLTZMANN * np.maximum(t_sys_elint_max, t_ant_k) * elint_b_det)
            elint_min_iip3 = elint_n_floor + 1.5 * spec.sfdr3_db

        all_warnings.extend(b_warns)
        band_results[band.band_id] = BandBudgetResult(
            band_id=band.band_id,
            freqs_hz=freqs,
            t_ant_k=t_ant_k,
            antenna_factor_db_m=af_db_m,
            req_terminal_mds_dbm=req_mds_dbm,
            max_nf_db=max_nf_db,
            external_noise_limited=external_noise_limited,
            ext_noise_fraction=ext_noise_fraction,
            eff_noise_floor_rbw_dbm=eff_noise_floor_rbw_dbm,
            min_iip3_dbm=min_iip3_dbm,
            min_iip2_dbm=min_iip2_dbm,
            max_blocker_dbm=b_blocker,
            min_p1db_dbm=min_p1db_dbm,
            adc_p_fs_dbm=adc_p_fs_dbm,
            adc_v_fs_die_pk_v=adc_v_fs_pk,
            adc_nsd_dbm_hz=adc_nsd_dbm_hz,
            g_min_db=g_min_db,
            g_max_db=g_max_db,
            required_agc_dr_db=req_agc_dr_db,
            nyquist_collisions_hz=nyquist_collisions,
            masthead_check=masthead_res,
            elint_b_det_hz=elint_b_det,
            elint_snr_req_db=elint_snr_req,
            elint_req_mds_dbm=elint_req_mds,
            elint_max_nf_db=elint_max_nf,
            elint_min_iip3_dbm=elint_min_iip3,
            warnings=b_warns,
        )

    return SystemBudget(spec_name=spec.name, bands=band_results, warnings=all_warnings)


# ---------------------------------------------------------------------------
# 1-DOF Gain Leveler (docs/SPEC.md §7.2)
# ---------------------------------------------------------------------------
def _resolve_levelable_param(stage: RFNode) -> tuple[str, float, float, float, float]:
    """Return (param_name, current_val, lo, hi, sign) for a 1-DOF tunable stage.

    ``sign == +1.0`` means increasing the parameter increases chain gain;
    ``sign == -1.0`` means increasing the parameter decreases chain gain (DSA attenuation).
    """
    if stage.bypassed:
        raise ValueError(f"Cannot level bypassed stage '{stage.id}'.")
    if stage.is_sparam_backed:
        curr = float(stage.gain_delta_db) if stage.gain_delta_db is not None else 0.0
        return "gain_delta_db", curr, -30.0, 30.0, 1.0
    if isinstance(stage, DSA):
        return "attenuation_db", float(stage.attenuation_db), 0.0, float(stage.max_attenuation_db), -1.0
    if isinstance(stage, LNA):
        return "gain_db", float(stage.gain_db), -20.0, 45.0, 1.0
    if isinstance(stage, Mixer):
        return "conversion_gain_db", float(stage.conversion_gain_db), -25.0, 25.0, 1.0
    raise ValueError(
        f"Stage '{stage.id}' of type '{type(stage).__name__}' has no 1-DOF levelable gain/attenuation field."
    )


def level_chain_gain(
    chain: Chain,
    stage_id: str,
    freqs_hz: np.ndarray,
    *,
    target_adc_loading_db: float = 8.0,
    max_blocker_dbm: float = -30.0,
    adc: ADC | None = None,
    temp_c: float | None = None,
    linearity_mode: Literal["coherent", "incoherent"] = "coherent",
    conservatism: ConservatismConfig | None = None,
    quantize_dsa_step: bool = True,
    gain_bounds_db: tuple[float, float] | None = None,
    tol_db: float = 1e-3,
    max_iter: int = 24,
) -> LevelResult:
    """Adjust a single designated stage/DSA/pad to hit target ADC noise loading.

    docs/SPEC.md §7.2:
    Computes exact delivered thermal noise PSD at the ADC input:
        N0_ADC(f) = k_B * T_sys(f) * G_T,tot(f)
    and solves for the tunable parameter of ``stage_id`` such that
    ``min_f(N0_ADC_dBm_Hz - ADC_NSD_dBm_Hz) == target_adc_loading_db``,
    reporting ADC clipping margin and per-stage delivered P1dB headroom.
    """
    adc_eff = adc or chain.adc
    if adc_eff is None:
        raise ValueError("level_chain_gain requires an ADC on Chain.adc or via the adc argument.")

    freqs = np.asarray(freqs_hz, dtype=float)
    target_stage = next((st for st in chain.stages if st.id == stage_id), None)
    if target_stage is None:
        raise KeyError(f"Stage id '{stage_id}' not found in Chain '{chain.name}'.")

    param_name, old_val, default_lo, default_hi, sign = _resolve_levelable_param(target_stage)
    lo = default_lo if gain_bounds_db is None else float(gain_bounds_db[0])
    hi = default_hi if gain_bounds_db is None else float(gain_bounds_db[1])
    if isinstance(target_stage, DSA) and not target_stage.is_sparam_backed:
        lo = max(0.0, lo)
        hi = min(float(target_stage.max_attenuation_db), hi)

    p_fs_dbm, v_fs_die_pk_v, adc_nsd_dbm_hz, fs_warns = resolve_adc_fullscale(adc_eff)
    warnings: list[AuditWarning] = list(fs_warns)

    def _eval_at(val: float) -> tuple[Chain, CascadeResult, np.ndarray, float]:
        upd_stage = target_stage.model_copy(update={param_name: float(val)})
        ch = replace_stage(chain, stage_id, upd_stage)
        res = evaluate_cascade(
            ch,
            freqs,
            p_avail_s_dbm=max_blocker_dbm,
            temp_c=temp_c,
            linearity_mode=linearity_mode,
            conservatism=conservatism,
        )
        n0_adc_w_hz = K_BOLTZMANN * res.t_sys_k * res.g_t_tot
        loading_db = w_to_dbm(n0_adc_w_hz) - adc_nsd_dbm_hz
        min_load = float(np.nanmin(loading_db)) if np.any(np.isfinite(loading_db)) else float("nan")
        return ch, res, loading_db, min_load

    _, _, _, load_lo = _eval_at(lo)
    _, _, _, load_hi = _eval_at(hi)

    # Monotone bisection (if target lies inside [min(load), max(load)])
    converged = False
    best_val = old_val

    if sign > 0.0:
        f_lo, f_hi = load_lo - target_adc_loading_db, load_hi - target_adc_loading_db
    else:
        # For DSA: larger attenuation -> smaller loading, so swap search interpretation cleanly
        f_lo, f_hi = load_lo - target_adc_loading_db, load_hi - target_adc_loading_db

    if not np.isfinite(f_lo) or not np.isfinite(f_hi):
        best_val = old_val
    elif sign > 0.0 and f_lo >= 0.0:
        best_val = lo
    elif sign > 0.0 and f_hi <= 0.0:
        best_val = hi
    elif sign < 0.0 and f_lo <= 0.0:
        best_val = lo
    elif sign < 0.0 and f_hi >= 0.0:
        best_val = hi
    else:
        a_val, b_val = lo, hi
        fa = f_lo
        for _ in range(max_iter):
            mid = 0.5 * (a_val + b_val)
            _, _, _, load_mid = _eval_at(mid)
            f_mid = load_mid - target_adc_loading_db
            best_val = mid
            if abs(f_mid) <= tol_db:
                converged = True
                break
            if (fa * f_mid) <= 0.0:
                b_val = mid
            else:
                a_val = mid
                fa = f_mid

    if isinstance(target_stage, DSA) and not target_stage.is_sparam_backed and quantize_dsa_step:
        step = float(target_stage.step_db)
        best_val = round(best_val / step) * step
        best_val = float(np.clip(best_val, 0.0, float(target_stage.max_attenuation_db)))

    leveled_chain, final_res, final_loading_db, min_loading_db = _eval_at(best_val)
    if abs(min_loading_db - target_adc_loading_db) <= max(tol_db, 0.5 if quantize_dsa_step else tol_db):
        converged = True

    if not converged:
        warnings.append(
            AuditWarning(
                code="LEVELER_CLAMPED_AT_BOUND",
                severity=WarningSeverity.WARNING,
                stage_id=stage_id,
                message=(
                    f"1-DOF leveler on '{stage_id}.{param_name}' clamped at {best_val:.2f} "
                    f"(achieved min ADC loading {min_loading_db:+.2f} dB vs target {target_adc_loading_db:+.2f} dB)."
                ),
                details={"achieved_loading_db": min_loading_db, "target_adc_loading_db": target_adc_loading_db},
            )
        )

    warnings.extend(final_res.warnings)

    # ADC clipping margin at max_blocker_dbm (CW blocker + Gaussian noise across f_adc_bw)
    p_del_load_dbm = final_res.p_del_load_dbm
    adc_clipping_margin_db = p_fs_dbm - p_del_load_dbm
    # Also verify die-pin peak voltage bound against v_fs_die_pk_v
    v_pk_blocker_adc = np.sqrt(2.0 * adc_eff.z_in_diff_ohm * np.maximum(final_res.p_del_load_w, 0.0))
    v_rms_noise_adc = np.sqrt(
        adc_eff.z_in_diff_ohm * K_BOLTZMANN * final_res.t_sys_k * final_res.g_t_tot * adc_eff.f_adc_bw_hz
    )
    v_composite = v_pk_blocker_adc + adc_eff.noise_crest_sigma * v_rms_noise_adc
    v_margin_db = 20.0 * np.log10(v_fs_die_pk_v / np.maximum(v_composite, 1e-30))
    adc_clipping_margin_db = np.minimum(adc_clipping_margin_db, v_margin_db)

    # Per-stage worst-case delivered P1dB margins (50-Ohm-consistent: P1dB_del = P1dB_50 * (1 - |S11|^2))
    stage_p1db_margins: dict[str, float] = {}
    bottleneck_stage: str | None = None
    worst_margin = float("inf")
    for k, st in enumerate(leveled_chain.stages):
        if st.bypassed:
            continue
        p1db_50 = getattr(st, "p1db_dbm", None)
        if p1db_50 is None:
            continue
        mismatch_50 = np.maximum(1.0 - np.abs(final_res.s11_stage[k]) ** 2, 1e-30)
        p1db_del_dbm = w_to_dbm(dbm_to_w(float(p1db_50)) * mismatch_50)
        margin_arr = p1db_del_dbm - final_res.p_del_stage_dbm[k]
        margin_min = float(np.nanmin(margin_arr))
        stage_p1db_margins[st.id] = margin_min
        if margin_min < worst_margin:
            worst_margin = margin_min
            bottleneck_stage = st.id
        if margin_min < 0.0:
            warnings.append(
                AuditWarning(
                    code="STAGE_P1DB_EXCEEDED",
                    severity=WarningSeverity.WARNING,
                    stage_id=st.id,
                    message=(
                        f"Stage '{st.id}' input blocker exceeds delivered P1dB by "
                        f"{-margin_min:.2f} dB at max_blocker={max_blocker_dbm:.1f} dBm."
                    ),
                )
            )

    return LevelResult(
        leveled_chain=leveled_chain,
        cascade_result=final_res,
        stage_id=stage_id,
        parameter_name=param_name,
        old_value=old_val,
        new_value=best_val,
        target_adc_loading_db=target_adc_loading_db,
        achieved_loading_db=final_loading_db,
        min_achieved_loading_db=min_loading_db,
        adc_clipping_margin_db=adc_clipping_margin_db,
        stage_p1db_margins_db=stage_p1db_margins,
        bottleneck_p1db_stage_id=bottleneck_stage,
        converged=converged,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Phase 2 Starter Architecture Synthesis & Multi-Band Gain Distribution
# ---------------------------------------------------------------------------
class SuggestedArchitecture(BaseModel):
    """Editable starter RF receiver topology synthesized from RequirementSpec."""

    architecture_kind: Literal["direct_rf", "single_superhet", "dual_superhet"]
    title: str
    rationale: str
    chain: Chain
    suboctave_breaks_hz: list[tuple[float, float]]
    candidate_if1_hz: float | None = None
    candidate_if2_hz: float | None = None
    conversion_path: str = ""
    adc_assumption_summary: str = ""
    clock_assumption_summary: str = ""
    nyquist_collisions_hz: list[float] = Field(default_factory=list)
    applicability_notes: list[str] = Field(default_factory=list)
    applicable_checks: list[str] = Field(default_factory=list)


def _check_starter_nyquist_collisions(
    f_adc_min_hz: float,
    f_adc_max_hz: float,
    fs_hz: float,
    *,
    guard_frac: float = 0.02,
) -> list[float]:
    """Return Nyquist boundary frequencies k*fs/2 whose guard zone overlaps [f_adc_min_hz, f_adc_max_hz]."""
    if fs_hz <= 0 or f_adc_max_hz < f_adc_min_hz:
        return []
    guard = guard_frac * fs_hz
    half_fs = 0.5 * fs_hz
    k_max = int(math.ceil((f_adc_max_hz + guard) / half_fs)) + 1
    hits: list[float] = []
    for k in range(1, max(2, k_max)):
        nyq = k * half_fs
        if (nyq + guard) >= f_adc_min_hz and (nyq - guard) <= f_adc_max_hz:
            hits.append(float(nyq))
    return hits


def _format_adc_assumption_summary(adc_node: ADC) -> str:
    pfs_str = f"P_FS={adc_node.p_fs_dbm:g} dBm" if adc_node.p_fs_dbm is not None else f"V_FS={adc_node.v_fs_pp_v:g} Vpp"
    return (
        f"{adc_node.name or adc_node.id}: fs={adc_node.fs_hz / 1e9:.3g} GSPS, "
        f"BW={adc_node.f_adc_bw_hz / 1e9:.3g} GHz, NSD={adc_node.nsd_dbfs_hz:g} dBFS/Hz, "
        f"{pfs_str}, Z_diff={adc_node.z_in_diff_ohm:g} Ω"
    )


def _build_suboctave_bank(
    bank_id: str,
    f_min_hz: float,
    f_max_hz: float,
    *,
    ratio: float = 1.75,
) -> tuple[RFNode, list[tuple[float, float]]]:
    """Generate sub-octave SwitchedBank branches (or single Filter if f_max/f_min <= ratio)."""
    breaks: list[tuple[float, float]] = []
    f_curr = float(f_min_hz)
    while f_curr < f_max_hz * 0.999:
        f_hi = min(f_max_hz, f_curr * ratio)
        breaks.append((f_curr, f_hi))
        f_curr = f_hi

    if len(breaks) == 1:
        f_lo_flt = max(1e3, 0.9 * breaks[0][0])
        f_hi_flt = max(f_lo_flt + 1e3, 1.1 * breaks[0][1])
        flt = ButterworthFilter(
            f"{bank_id}_flt",
            f_low_hz=f_lo_flt,
            f_high_hz=f_hi_flt,
            order=5,
            insertion_loss_db=1.5,
        )
        return flt, breaks

    branches: list[FilterBranch] = []
    for idx, (flo, fhi) in enumerate(breaks):
        f_lo_flt = max(1e3, 0.92 * flo)
        f_hi_flt = max(f_lo_flt + 1e3, 1.08 * fhi)
        flt = ButterworthFilter(
            f"{bank_id}_b{idx + 1}_bpf",
            f_low_hz=f_lo_flt,
            f_high_hz=f_hi_flt,
            order=5,
            insertion_loss_db=1.8,
        )
        branches.append(
            FilterBranch(
                branch_id=f"band_{idx + 1}",
                f_low_hz=flo,
                f_high_hz=fhi,
                stages=[flt],
            )
        )
    bank = GenericSwitchedBank(
        bank_id,
        branches=branches,
        switch_loss_db=0.7,
        switch_isolation_db=50.0,
        c_junc_f=0.05e-12,
    )
    return bank, breaks


def _select_clean_starter_if_hz(
    f_min_hz: float,
    f_max_hz: float,
    rtbw_hz: float,
    fs_hz: float,
    *,
    is_wideband: bool,
) -> float:
    """Pick a starter IF center well inside an ADC Nyquist zone and outside the RF band when possible."""
    nyq = 0.5 * fs_hz
    half_bw = 0.5 * rtbw_hz if is_wideband else 0.5 * max(rtbw_hz, f_max_hz - f_min_hz)
    # Candidate centers near mid-zone of Zones 1, 2, 3 (avoiding DC and k * fs / 2)
    preferred_raw = [
        450e6,
        0.5 * nyq,
        0.6 * nyq,
        1.5 * nyq,
        2.5 * nyq,
        max(150e6, min(0.5 * nyq, 0.25 * f_max_hz + 150e6)),
    ]
    candidates: list[float] = []
    for cand in preferred_raw:
        if cand <= half_bw + 20e6:
            continue
        if cand >= 2.3e9:
            continue
        if not any(abs(cand - c) < 1e6 for c in candidates):
            candidates.append(round(cand / 5e6) * 5e6)

    def _score(if_hz: float) -> tuple[int, int, float]:
        if_lo = max(1e6, if_hz - half_bw)
        if_hi = if_hz + half_bw
        nyq_hits = _check_starter_nyquist_collisions(if_lo, if_hi, fs_hz)
        in_rf_band = 1 if (f_min_hz <= if_hi and if_lo <= f_max_hz) else 0
        # Distance from nearest k*fs/2 boundary (larger is better -> negate)
        k_near = max(1, round(if_hz / nyq))
        margin = abs(if_hz - k_near * nyq)
        return (len(nyq_hits), in_rf_band, -margin)

    if not candidates:
        return max(100e6, 0.5 * nyq)
    return min(candidates, key=_score)


def suggest_architectures(
    spec: RequirementSpec,
    *,
    antenna: Antenna | None = None,
    adc: ADC | None = None,
    max_blocker_dbm: float = -30.0,
    include_dual_sub6: bool = False,
    n_channels: int = 2,
) -> list[SuggestedArchitecture]:
    """Synthesize 2-3 clean, editable starter ReceiverArchitectures from RequirementSpec.

    docs/SPEC.md §7.2:
    - Generates sub-octave preselector band breaks, candidate IFs, Nyquist dead-zone
      avoidance, and initial parametric stage allocations.
    - For f_max <= 6 GHz: Direct-RF Sampling + Single-Superheterodyne.
    - For f_max > 6 GHz: Single-Superheterodyne + Dual-Superheterodyne (up-converting 1st IF).
    """
    del max_blocker_dbm
    n_ch = max(1, int(n_channels))
    ch_prefix = f"Shared {n_ch}-channel" if n_ch > 1 else "Single-channel"
    ant = antenna or Antenna(
        id="ant1",
        name="Wideband RX Antenna",
        vswr=2.0,
        gain_type="ieee",
        gain_db=2.0,
        t_ant_mode="residential" if spec.f_min_hz < 300e6 else "ieee_290k",
    )
    preselector, breaks = _build_suboctave_bank("presel_bank", spec.f_min_hz, spec.f_max_hz)
    suggestions: list[SuggestedArchitecture] = []

    if spec.f_max_hz <= 6.0e9:
        # 1. Direct-RF Sampling
        fs_cand = max(2.5 * spec.f_max_hz, 3.0e9) if spec.f_max_hz <= 2.4e9 else 4.0e9
        adc_drf = adc or ADC(
            id="adc1",
            name=f"{fs_cand / 1e9:.1f} GSPS Direct-RF ADC",
            fs_hz=fs_cand,
            p_fs_dbm=10.0,
            z_in_diff_ohm=100.0,
            nsd_dbfs_hz=-153.0,
            enob=10.5,
            f_adc_bw_hz=max(1.5 * spec.f_max_hz, 6.0e9),
            sfdr_db=76.0,
            dc_power_w=2.8,
        )
        drf_chain = Chain(
            name=f"{spec.name} (Direct-RF)",
            antenna=ant,
            adc=adc_drf,
            rbw_hz=spec.rbw_hz,
            rtbw_hz=spec.rtbw_hz,
            snr_min_db=spec.ref_snr_db,
            stages=[
                GenericLimiter("lim1", insertion_loss_db=0.5, clamping_threshold_dbm=10.0),
                preselector,
                GenericLNA("lna1", gain_db=18.0, nf_db=1.4, iip3_dbm=14.0, p1db_dbm=2.0, dc_power_w=0.45),
                GenericDSA("dsa1", attenuation_db=4.0, min_loss_db=0.8, iip3_dbm=52.0),
                GenericLNA("lna2", gain_db=22.0, nf_db=2.5, iip3_dbm=24.0, p1db_dbm=15.0, dc_power_w=0.75),
                GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8),
            ],
        )
        drf_nyq = _check_starter_nyquist_collisions(spec.f_min_hz, spec.f_max_hz, adc_drf.fs_hz)
        drf_notes = (
            [
                f"Nyquist boundary collision(s) near {', '.join(f'{h / 1e9:.3g} GHz' for h in drf_nyq)} "
                f"for fs={adc_drf.fs_hz / 1e9:.3g} GHz."
            ]
            if drf_nyq
            else [
                f"No Nyquist boundary collisions across {spec.f_min_hz / 1e9:.3g}–{spec.f_max_hz / 1e9:.3g} GHz "
                f"(fs={adc_drf.fs_hz / 1e9:.3g} GHz)."
            ]
        )
        suggestions.append(
            SuggestedArchitecture(
                architecture_kind="direct_rf",
                title="Direct-RF Sampling Architecture",
                rationale=(
                    f"Direct digitization at fs={adc_drf.fs_hz / 1e9:.2f} GHz with sub-octave "
                    f"SwitchedBank ({len(breaks)} band(s)); eliminates LO/mixer spurs below 6 GHz."
                ),
                chain=drf_chain,
                suboctave_breaks_hz=breaks,
                conversion_path="Direct-RF (M=0 mixers; RF -> ADC)",
                adc_assumption_summary=_format_adc_assumption_summary(adc_drf),
                clock_assumption_summary=f"{ch_prefix} ADC sample clock assumed (static/thermal skew editable).",
                nyquist_collisions_hz=drf_nyq,
                applicability_notes=drf_notes,
                applicable_checks=[
                    "nyquist_digital_folding",
                    "adc_clipping_headroom",
                    "adc_clock_skew_phase",
                    "rf_delay_phase",
                ],
            )
        )

    is_wideband = (spec.f_max_hz / spec.f_min_hz > 1.5) and ((spec.f_max_hz - spec.f_min_hz) > 1.5 * spec.rtbw_hz)
    band_hints: list[str] = []
    if spec.f_min_hz < 300e6 < spec.f_max_hz:
        band_hints.append(
            "Band-partitioning hint: brief crosses 300 MHz (ITU-R P.372 external-noise regime); "
            "consider splitting VHF/UHF (<300 MHz) from microwave front-ends if external noise dominates."
        )
    if spec.f_min_hz < 6e9 < spec.f_max_hz:
        band_hints.append(
            "Band-partitioning hint: brief crosses 6 GHz (Direct-RF boundary); "
            "consider splitting Direct-RF (<6 GHz) from superheterodyne microwave (>6 GHz) if SWaP allows."
        )

    # 2. Single-Superheterodyne
    fs_sh_target = float(adc.fs_hz) if adc is not None else 1.5e9
    if_center_sh = _select_clean_starter_if_hz(
        spec.f_min_hz,
        spec.f_max_hz,
        spec.rtbw_hz,
        fs_sh_target,
        is_wideband=is_wideband,
    )
    # Build an image-safe preselector bank for Single-Superhet when branch width can stay < 1.5 * IF
    # within a practical switched-bank size (<= 8 branches); otherwise keep sub-octave bank and warn.
    max_im_safe_bw = 1.5 * if_center_sh
    sh_preselector = preselector
    sh_breaks = breaks
    sh_image_safe = True
    if is_wideband and (spec.f_max_hz - spec.f_min_hz) > max_im_safe_bw:
        needed_branches = int(math.ceil((spec.f_max_hz - spec.f_min_hz) / max_im_safe_bw))
        if needed_branches <= 8:
            im_breaks: list[tuple[float, float]] = []
            f_c = float(spec.f_min_hz)
            step_bw = (spec.f_max_hz - spec.f_min_hz) / needed_branches
            for bi in range(needed_branches):
                flo_b = f_c + bi * step_bw
                fhi_b = spec.f_max_hz if bi == needed_branches - 1 else (f_c + (bi + 1) * step_bw)
                im_breaks.append((flo_b, fhi_b))
            im_branches: list[FilterBranch] = []
            for bi, (flo_b, fhi_b) in enumerate(im_breaks):
                guard_lo = max(1e3, flo_b - 0.04 * (fhi_b - flo_b))
                guard_hi = fhi_b + 0.04 * (fhi_b - flo_b)
                im_branches.append(
                    FilterBranch(
                        branch_id=f"band_{bi + 1}",
                        f_low_hz=flo_b,
                        f_high_hz=fhi_b,
                        stages=[
                            ButterworthFilter(
                                f"presel_bank_b{bi + 1}_bpf",
                                f_low_hz=guard_lo,
                                f_high_hz=guard_hi,
                                order=5,
                                insertion_loss_db=1.8,
                            )
                        ],
                    )
                )
            sh_preselector = GenericSwitchedBank(
                "presel_bank",
                branches=im_branches,
                switch_loss_db=0.7,
                switch_isolation_db=50.0,
                c_junc_f=0.05e-12,
            )
            sh_breaks = im_breaks
        else:
            sh_image_safe = False
    elif any((bhi - blo) >= 1.9 * if_center_sh for blo, bhi in breaks):
        sh_image_safe = False
    lo1_sh = (0.5 * (spec.f_min_hz + spec.f_max_hz) + if_center_sh) if is_wideband else (spec.f_max_hz + if_center_sh)
    adc_sh = adc or ADC(
        id="adc1",
        name="1.5 GSPS IF ADC",
        fs_hz=fs_sh_target,
        p_fs_dbm=10.0,
        z_in_diff_ohm=100.0,
        nsd_dbfs_hz=-155.0,
        enob=11.0,
        f_adc_bw_hz=2.5e9,
        sfdr_db=78.0,
        dc_power_w=2.0,
    )
    if_lo_bpf_sh = max(50e6, if_center_sh - 0.6 * spec.rtbw_hz)
    if_hi_bpf_sh = (if_center_sh + 0.6 * spec.rtbw_hz) if is_wideband else (lo1_sh - spec.f_min_hz + 0.6 * spec.rtbw_hz)
    sh_chain = Chain(
        name=f"{spec.name} (Single-Superhet)",
        antenna=ant,
        adc=adc_sh,
        rbw_hz=spec.rbw_hz,
        rtbw_hz=spec.rtbw_hz,
        snr_min_db=spec.ref_snr_db,
        stages=[
            GenericLimiter("lim1", insertion_loss_db=0.5, clamping_threshold_dbm=10.0),
            GenericLNA("lna1", gain_db=16.0, nf_db=1.5, iip3_dbm=14.0, p1db_dbm=2.0, dc_power_w=0.45),
            sh_preselector,
            GenericMixer(
                "mix1",
                lo_freq_hz=lo1_sh,
                lo_side="high",
                lo_mode="tuned_if" if is_wideband else "fixed_lo",
                if_freq_hz=if_center_sh if is_wideband else None,
                conversion_gain_db=-7.5,
                nf_db=8.0,
                nf_spec_type="ssb",
                r_irm_db=20.0,
                iip3_dbm=22.0,
                p1db_dbm=12.0,
            ),
            ButterworthFilter(
                "if_bpf",
                f_low_hz=if_lo_bpf_sh,
                f_high_hz=if_hi_bpf_sh,
                order=5,
                insertion_loss_db=1.5,
            ),
            GenericDSA("dsa1", attenuation_db=4.0, min_loss_db=0.8, iip3_dbm=52.0),
            GenericLNA("if_amp", gain_db=22.0, nf_db=2.5, iip3_dbm=25.0, p1db_dbm=15.0, dc_power_w=0.7),
            GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8),
        ],
    )
    if is_wideband:
        if_lo_sh = max(1e6, if_center_sh - 0.5 * spec.rtbw_hz)
        if_hi_sh = if_center_sh + 0.5 * spec.rtbw_hz
    else:
        if_lo_sh = min(abs(lo1_sh - spec.f_max_hz), abs(lo1_sh - spec.f_min_hz))
        if_hi_sh = max(abs(lo1_sh - spec.f_max_hz), abs(lo1_sh - spec.f_min_hz))
    sh_nyq = _check_starter_nyquist_collisions(if_lo_sh, if_hi_sh, adc_sh.fs_hz)
    sh_notes = (
        [
            f"Mapped IF ({if_lo_sh / 1e6:.1f}–{if_hi_sh / 1e6:.1f} MHz) hits Nyquist boundary near "
            f"{', '.join(f'{h / 1e6:.1f} MHz' for h in sh_nyq)} for fs={adc_sh.fs_hz / 1e9:.3g} GHz."
        ]
        if sh_nyq
        else [
            f"Mapped IF ({if_lo_sh / 1e6:.1f}–{if_hi_sh / 1e6:.1f} MHz) avoids Nyquist boundaries "
            f"(fs={adc_sh.fs_hz / 1e9:.3g} GHz)."
        ]
    )
    if not sh_image_safe:
        sh_notes.append(
            f"Image-rejection warning: span ({(spec.f_max_hz - spec.f_min_hz) / 1e6:.0f} MHz) exceeds 2×IF "
            f"({2.0 * if_center_sh / 1e6:.0f} MHz) per sub-octave preselector band; consider narrower preselector "
            f"sub-bands or Dual-Superheterodyne for >40 dB image rejection."
        )
    sh_notes.extend(band_hints)
    sh_lo_desc = (
        f"Swept-LO tuned_if (IF={if_center_sh / 1e6:.1f} MHz)"
        if is_wideband
        else f"High-Side LO={lo1_sh / 1e9:.3f} GHz"
    )
    suggestions.append(
        SuggestedArchitecture(
            architecture_kind="single_superhet",
            title="Single-Superheterodyne (Swept-LO Tuned IF)" if is_wideband else "Single-Superheterodyne (High-Side LO)",
            rationale=(
                f"{sh_lo_desc} with {len(sh_breaks)} image-safe preselector branch(es) (<1.5×IF width)."
                if sh_image_safe
                else f"{sh_lo_desc} with {len(sh_breaks)} sub-octave branch(es); wideband span exceeds 2×IF image separation (use Dual-Superhet or tighter preselector for high image rejection)."
            ),
            chain=sh_chain,
            suboctave_breaks_hz=sh_breaks,
            candidate_if1_hz=if_center_sh,
            conversion_path=(
                f"Single-Superheterodyne ({sh_lo_desc} -> "
                f"IF {if_lo_sh / 1e6:.1f}–{if_hi_sh / 1e6:.1f} MHz -> ADC)"
            ),
            adc_assumption_summary=_format_adc_assumption_summary(adc_sh),
            clock_assumption_summary=f"{ch_prefix} LO1 & ADC clock assumed (skew/delay editable).",
            nyquist_collisions_hz=sh_nyq,
            applicability_notes=sh_notes,
            applicable_checks=[
                "mixer_image_rejection",
                "lo_if_folding",
                "nyquist_digital_folding",
                "adc_clipping_headroom",
                "adc_clock_skew_phase",
                "rf_delay_phase",
            ],
        )
    )

    if spec.f_max_hz > 6.0e9 or (include_dual_sub6 and (spec.f_max_hz / max(spec.f_min_hz, 1.0) >= 2.5)):
        # 3. Dual-Superheterodyne (up/high IF1 -> clean IF2)
        if1_nom = 6.0e9 if spec.f_max_hz > 6.0e9 else max(spec.f_max_hz + 0.5e9, 2.5e9)
        if2_nom = 350e6
        lo1_dual = (0.5 * (spec.f_min_hz + spec.f_max_hz) + if1_nom) if is_wideband else (spec.f_max_hz + if1_nom)
        lo2_dual = if1_nom - if2_nom
        adc_dual = adc or ADC(
            id="adc1",
            name="1.2 GSPS IF2 ADC",
            fs_hz=1.2e9,
            p_fs_dbm=10.0,
            z_in_diff_ohm=100.0,
            nsd_dbfs_hz=-155.0,
            enob=11.0,
            f_adc_bw_hz=1.8e9,
            sfdr_db=78.0,
            n_interleave=2,
            offset_spur_dbfs=-82.0,
            timing_skew_rms_s=150e-15,
            dc_power_w=1.8,
        )
        if1_hi_bpf = (if1_nom + 0.5 * spec.rtbw_hz) if is_wideband else (lo1_dual - spec.f_min_hz + 0.5 * spec.rtbw_hz)
        if2_hi_bpf = (if2_nom + 0.8 * spec.rtbw_hz) if is_wideband else ((lo1_dual - spec.f_min_hz - lo2_dual) + 0.8 * spec.rtbw_hz)
        dual_chain = Chain(
            name=f"{spec.name} (Dual-Superhet)",
            antenna=ant,
            adc=adc_dual,
            rbw_hz=spec.rbw_hz,
            rtbw_hz=spec.rtbw_hz,
            snr_min_db=spec.ref_snr_db,
            stages=[
                GenericLimiter("lim1", insertion_loss_db=0.6, clamping_threshold_dbm=10.0),
                GenericLNA("lna1", gain_db=17.0, nf_db=1.6, iip3_dbm=13.0, p1db_dbm=2.0, dc_power_w=0.55),
                preselector,
                GenericMixer(
                    "mix1",
                    lo_freq_hz=lo1_dual,
                    lo_side="high",
                    lo_mode="tuned_if" if is_wideband else "fixed_lo",
                    if_freq_hz=if1_nom if is_wideband else None,
                    conversion_gain_db=-7.5,
                    nf_db=8.0,
                    nf_spec_type="ssb",
                    r_irm_db=22.0,
                    iip3_dbm=22.0,
                    p1db_dbm=12.0,
                ).model_copy(update={"lo_multiplier": GenericMultiplier("lo1_mult", factor=2)}),
                ButterworthFilter(
                    "if1_bpf",
                    f_low_hz=max(1.0e9, if1_nom - 0.5 * spec.rtbw_hz),
                    f_high_hz=if1_hi_bpf,
                    order=5,
                    insertion_loss_db=1.8,
                ),
                GenericLNA("if1_amp", gain_db=14.0, nf_db=2.2, iip3_dbm=22.0, p1db_dbm=12.0, dc_power_w=0.5),
                GenericMixer(
                    "mix2",
                    lo_freq_hz=lo2_dual,
                    lo_side="low",
                    conversion_gain_db=-7.0,
                    nf_db=7.5,
                    nf_spec_type="ssb",
                    r_irm_db=20.0,
                    iip3_dbm=24.0,
                    p1db_dbm=13.0,
                ),
                ButterworthFilter(
                    "if2_bpf",
                    f_low_hz=max(50e6, if2_nom - 0.8 * spec.rtbw_hz),
                    f_high_hz=if2_hi_bpf,
                    order=5,
                    insertion_loss_db=1.4,
                ),
                GenericDSA("dsa1", attenuation_db=4.0, min_loss_db=0.8, iip3_dbm=52.0),
                GenericLNA("if2_amp", gain_db=20.0, nf_db=2.4, iip3_dbm=26.0, p1db_dbm=15.0, dc_power_w=0.7),
                GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8),
            ],
        )
        if is_wideband:
            if2_lo = max(1e6, if2_nom - 0.5 * spec.rtbw_hz)
            if2_hi = if2_nom + 0.5 * spec.rtbw_hz
        else:
            if2_lo = max(1e6, abs(abs(lo1_dual - spec.f_max_hz) - lo2_dual))
            if2_hi = max(if2_lo + 1e6, abs(abs(lo1_dual - spec.f_min_hz) - lo2_dual))
        dual_nyq = _check_starter_nyquist_collisions(if2_lo, if2_hi, adc_dual.fs_hz)
        dual_notes = (
            [f"IF2 hits Nyquist near {', '.join(f'{h / 1e6:.1f} MHz' for h in dual_nyq)}."]
            if dual_nyq
            else [f"IF2 avoids Nyquist boundaries (fs={adc_dual.fs_hz / 1e9:.3g} GHz)."]
        )
        dual_notes.extend(band_hints)
        suggestions.append(
            SuggestedArchitecture(
                architecture_kind="dual_superhet",
                title="Dual-Superheterodyne (Swept-LO IF1 -> Clean IF2)" if is_wideband else "Dual-Superheterodyne (High IF1 -> Clean IF2)",
                rationale=(
                    f"Microwave Dual-Superhet with {'swept-LO1 (tuned_if IF1=' + f'{if1_nom/1e9:.1f} GHz)' if is_wideband else f'LO1={lo1_dual/1e9:.1f} GHz'} (x2 multiplier), "
                    f"IF1 roofing filter, and IF2 digitization at fs={adc_dual.fs_hz / 1e9:.2f} GHz."
                ),
                chain=dual_chain,
                suboctave_breaks_hz=breaks,
                candidate_if1_hz=if1_nom,
                candidate_if2_hz=if2_nom,
                conversion_path=(
                    f"Dual-Superheterodyne ({'Swept LO1 -> IF1=' + f'{if1_nom/1e9:.2f} GHz' if is_wideband else f'LO1={lo1_dual/1e9:.2f} GHz -> IF1'} -> "
                    f"LO2={lo2_dual / 1e9:.2f} GHz -> IF2 -> ADC)"
                ),
                adc_assumption_summary=_format_adc_assumption_summary(adc_dual),
                clock_assumption_summary=f"{ch_prefix} LO1/LO2 & ADC clock assumed.",
                nyquist_collisions_hz=dual_nyq,
                applicability_notes=dual_notes,
                applicable_checks=[
                    "mixer_image_rejection",
                    "dual_if_folding",
                    "nyquist_digital_folding",
                    "adc_clipping_headroom",
                    "adc_clock_skew_phase",
                    "rf_delay_phase",
                ],
            )
        )

    return suggestions


class GainSynthesisResult(BaseModel):
    """Multi-band constrained gain-distribution synthesis result.

    Separates optimizer solver termination (``optimizer_converged``) from actual
    post-quantization constraint feasibility (``feasible``) and validation grid coverage.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    synthesized_chain: Chain
    tunable_stage_ids: list[str]
    parameter_values: dict[str, float]
    band_loading_min_db: dict[str, float]
    band_clipping_margin_min_db: dict[str, float]
    band_p1db_margin_min_db: dict[str, float]
    band_nf_max_db: dict[str, float]
    band_iip3_min_dbm: dict[str, float]
    converged: bool
    optimizer_converged: bool = False
    feasible: bool = False
    any_oscillation_hazard: bool = False
    search_grid_points_per_band: dict[str, int] = Field(default_factory=dict)
    validation_grid_points_per_band: dict[str, int] = Field(default_factory=dict)
    validation_grid_mode: Literal["full_requested", "adaptive", "reduced"] = "adaptive"
    temp_corners_evaluated_c: tuple[float, ...] = ()
    band_adc_interface_clipping_margin_min_db: dict[str, float] = Field(default_factory=dict)
    constraint_violations: list[str] = Field(default_factory=list)
    warnings: list[AuditWarning] = Field(default_factory=list)


def synthesize_gain_distribution(
    chain: Chain,
    tunable_stage_ids: Sequence[str],
    bands: Sequence[BandSpec],
    *,
    adc: ADC | None = None,
    target_adc_loading_db: float = 8.0,
    min_p1db_margin_db: float = 3.0,
    min_clip_margin_db: float = 3.0,
    nf_weight: float = 1.0,
    iip3_weight: float = 1.0,
    temp_corners: Sequence[float] = (-40.0, 25.0, 85.0),
    quantize_dsa_step: bool = True,
    use_adaptive_validation: bool = True,
    conservatism: ConservatismConfig | None = None,
) -> GainSynthesisResult:
    """Multi-band constrained gain/attenuation distribution solver (docs/SPEC.md §§5.4 and 7.2).

    Optimizes multiple tunable stages simultaneously across bands and temperature corners,
    then validates the final quantized candidate on the full requested (and optionally
    adaptive) frequency grid using the authoritative forward die-pin ADC clipping interface.
    ``feasible`` (and ``converged``) is True strictly when every constraint and stability
    check passes across all bands and temperature corners, independently of ``optimizer_converged``.
    """
    adc_eff = adc or chain.adc
    if adc_eff is None:
        raise ValueError("synthesize_gain_distribution requires an ADC on Chain.adc or adc argument.")
    if len(tunable_stage_ids) == 0 or len(bands) == 0:
        raise ValueError("synthesize_gain_distribution requires at least one stage ID and one BandSpec.")

    p_fs_dbm, v_fs_die_pk, adc_nsd_dbm_hz, fs_warns = resolve_adc_fullscale(adc_eff)
    warnings: list[AuditWarning] = list(fs_warns)

    param_specs: list[tuple[str, RFNode, str, float, float, float]] = []
    for sid in tunable_stage_ids:
        st = next((s for s in chain.stages if s.id == sid), None)
        if st is None:
            raise KeyError(f"Stage id '{sid}' not found in Chain '{chain.name}'.")
        pname, curr, lo, hi, _ = _resolve_levelable_param(st)
        param_specs.append((sid, st, pname, curr, lo, hi))

    eff_corners = tuple(float(tc) for tc in temp_corners)
    corner_cfg = conservatism.model_copy(update={"temp_corner": "nom"}) if conservatism is not None else None
    search_grids = [(b, np.linspace(b.f_low_hz, b.f_high_hz, max(3, min(b.n_points, 7)))) for b in bands]
    search_pts_map = {b.band_id: int(g.size) for b, g in search_grids}

    x0 = np.array([item[3] for item in param_specs], dtype=float)
    bounds = [(item[4], item[5]) for item in param_specs]

    def _build_chain(vec: np.ndarray) -> Chain:
        ch = chain
        for val, (sid, st, pname, _, _, _) in zip(vec, param_specs):
            ch = replace_stage(ch, sid, st.model_copy(update={pname: float(val)}))
        return ch

    def _objective(vec: np.ndarray) -> float:
        ch = _build_chain(vec)
        loss = 0.0
        for b, freqs in search_grids:
            for tc in eff_corners:
                res = evaluate_cascade(
                    ch, freqs, p_avail_s_dbm=b.max_blocker_dbm, temp_c=tc, conservatism=corner_cfg
                )
                if np.any(res.oscillation_hazard_mask):
                    return 1e6
                n0_adc_dbm_hz = w_to_dbm(K_BOLTZMANN * res.t_sys_k * res.g_t_tot)
                load_db = n0_adc_dbm_hz - adc_nsd_dbm_hz
                loss += float(np.mean((load_db - target_adc_loading_db) ** 2))

                # Use exact load port voltage (includes balun turns ratio & complex load)
                v_pk_blk = np.abs(res.segment_results[-1].v_port_load)
                v_rms_n = np.sqrt(
                    adc_eff.z_in_diff_ohm * K_BOLTZMANN * res.t_sys_k * res.g_t_tot * adc_eff.f_adc_bw_hz
                )
                v_comp = v_pk_blk + adc_eff.noise_crest_sigma * v_rms_n
                clip_mgn = float(np.nanmin(20.0 * np.log10(v_fs_die_pk / np.maximum(v_comp, 1e-30))))
                if clip_mgn < min_clip_margin_db:
                    loss += 25.0 * ((min_clip_margin_db - clip_mgn) ** 2)

                for k, st in enumerate(ch.stages):
                    p1_50 = getattr(st, "p1db_dbm", None)
                    if p1_50 is None or st.bypassed:
                        continue
                    mismatch_50 = np.maximum(1.0 - np.abs(res.s11_stage[k]) ** 2, 1e-30)
                    p1_del = w_to_dbm(dbm_to_w(float(p1_50)) * mismatch_50)
                    mgn = float(np.nanmin(p1_del - res.p_del_stage_dbm[k]))
                    if mgn < min_p1db_margin_db:
                        loss += 25.0 * ((min_p1db_margin_db - mgn) ** 2)

                if abs(tc - 25.0) < 1e-6 or len(eff_corners) == 1:
                    loss += 0.1 * nf_weight * float(np.nanmax(res.nf_ieee_db))
                    loss -= 0.05 * iip3_weight * float(np.nanmin(res.iip3_dbm))
        return loss

    opt = optimize.minimize(
        _objective,
        x0,
        method="Powell",
        bounds=bounds,
        options={"maxiter": 60, "ftol": 1e-4, "xtol": 1e-2},
    )
    opt_success = bool(opt.success)
    best_vec = np.clip(opt.x, [b[0] for b in bounds], [b[1] for b in bounds])

    # Optional DSA step quantization
    final_vals: dict[str, float] = {}
    for idx, (sid, st, pname, _, lo, hi) in enumerate(param_specs):
        val = float(best_vec[idx])
        if quantize_dsa_step and isinstance(st, DSA) and not st.is_sparam_backed:
            val = float(np.clip(round(val / st.step_db) * st.step_db, lo, hi))
        best_vec[idx] = val
        final_vals[f"{sid}.{pname}"] = val

    synth_chain = _build_chain(best_vec)
    synth_with_adc = synth_chain if synth_chain.adc is not None else synth_chain.model_copy(update={"adc": adc_eff})

    # Build authoritative post-quantization validation grids (full requested + optional adaptive refinement)
    val_grids: list[tuple[BandSpec, np.ndarray]] = []
    val_pts_map: dict[str, int] = {}
    for b in bands:
        base_g = np.linspace(b.f_low_hz, b.f_high_hz, max(2, int(b.n_points)))
        if use_adaptive_validation:
            adapt_g = generate_adaptive_freq_grid(
                synth_with_adc, b.f_low_hz, b.f_high_hz, base_points=max(2, int(b.n_points))
            )
            full_g = np.unique(np.concatenate([base_g, adapt_g]))
        else:
            full_g = base_g
        val_grids.append((b, full_g))
        val_pts_map[b.band_id] = int(full_g.size)

    band_load: dict[str, float] = {}
    band_clip: dict[str, float] = {}
    band_adc_if_clip: dict[str, float] = {}
    band_p1db: dict[str, float] = {}
    band_nf: dict[str, float] = {}
    band_iip3: dict[str, float] = {}
    violations: list[str] = []

    feasible = True
    any_osc = False
    for b, freqs in val_grids:
        worst_load = float("inf")
        worst_clip = float("inf")
        worst_adc_if_clip = float("inf")
        worst_p1 = float("inf")
        max_nf = -float("inf")
        min_iip3 = float("inf")

        for tc in eff_corners:
            res = evaluate_cascade(
                synth_with_adc, freqs, p_avail_s_dbm=b.max_blocker_dbm, temp_c=tc, conservatism=corner_cfg
            )
            warnings.extend(res.warnings)

            if np.any(res.oscillation_hazard_mask):
                any_osc = True
                feasible = False
                violations.append(
                    f"Band '{b.band_id}' @ {tc:+.0f}C: oscillation hazard on validation grid."
                )
                worst_load = float("nan")
                worst_clip = float("nan")
                worst_adc_if_clip = float("nan")
                worst_p1 = float("nan")
                max_nf = float("nan")
                min_iip3 = float("nan")
                continue

            load_db = w_to_dbm(K_BOLTZMANN * res.t_sys_k * res.g_t_tot) - adc_nsd_dbm_hz
            tc_load_min = float(np.min(load_db)) if np.all(np.isfinite(load_db)) else float("nan")
            worst_load = min(worst_load, tc_load_min)

            # Grid-wide die-pin port-voltage clipping envelope (exact v_port_load through balun + Gamma_L,ADC)
            v_pk_blk = np.abs(res.segment_results[-1].v_port_load)
            v_pk_dither = 0.0
            if adc_eff.dither_power_dbfs is not None:
                v_rms_d = math.sqrt(float(adc_eff.z_in_diff_ohm) * float(dbm_to_w(p_fs_dbm + adc_eff.dither_power_dbfs)))
                v_pk_dither = v_rms_d * (10.0 ** ((adc_eff.dither_crest_db or 6.0) / 20.0))
            v_rms_n = np.sqrt(
                adc_eff.z_in_diff_ohm * K_BOLTZMANN * res.t_sys_k * res.g_t_tot * adc_eff.f_adc_bw_hz
            )
            v_comp = v_pk_blk + v_pk_dither + adc_eff.noise_crest_sigma * v_rms_n
            grid_clip_arr = 20.0 * np.log10(v_fs_die_pk / np.maximum(v_comp, 1e-30))
            worst_v_idx = int(np.argmax(v_pk_blk))
            tc_grid_clip = float(np.min(grid_clip_arr)) if np.all(np.isfinite(grid_clip_arr)) else float("nan")

            # Authoritative forward ADC interface check at the peak-voltage frequency on this corner
            adc_if_res = evaluate_adc_interface(
                synth_with_adc,
                freqs,
                cw_blockers=[(float(freqs[worst_v_idx]), float(b.max_blocker_dbm))],
                temp_c=tc,
            )
            tc_adc_if_clip = float(adc_if_res.clipping_margin_hard_db)
            worst_adc_if_clip = min(worst_adc_if_clip, tc_adc_if_clip)
            tc_clip = min(tc_grid_clip, tc_adc_if_clip)
            worst_clip = min(worst_clip, tc_clip)
            if not math.isfinite(tc_clip) or tc_clip < min_clip_margin_db:
                feasible = False
                violations.append(
                    f"Band '{b.band_id}' @ {tc:+.0f}C: ADC die-pin clipping margin {tc_clip:.2f} dB "
                    f"< required {min_clip_margin_db:.2f} dB (grid={tc_grid_clip:.2f} dB, adc_if={tc_adc_if_clip:.2f} dB)."
                )

            tc_p1 = float("inf")
            tc_p1_stage = ""
            for k, st in enumerate(synth_with_adc.stages):
                p1_50 = getattr(st, "p1db_dbm", None)
                if p1_50 is None or st.bypassed:
                    continue
                mismatch_50 = np.maximum(1.0 - np.abs(res.s11_stage[k]) ** 2, 1e-30)
                p1_del = w_to_dbm(dbm_to_w(float(p1_50)) * mismatch_50)
                mgn_arr = p1_del - res.p_del_stage_dbm[k]
                st_mgn = float(np.min(mgn_arr)) if np.all(np.isfinite(mgn_arr)) else float("nan")
                if not math.isfinite(st_mgn) or st_mgn < tc_p1:
                    tc_p1 = st_mgn
                    tc_p1_stage = st.id
            worst_p1 = min(worst_p1, tc_p1)
            if not math.isfinite(tc_p1) or tc_p1 < min_p1db_margin_db:
                feasible = False
                violations.append(
                    f"Band '{b.band_id}' @ {tc:+.0f}C: stage '{tc_p1_stage}' P1dB margin {tc_p1:.2f} dB "
                    f"< required {min_p1db_margin_db:.2f} dB."
                )

            tc_nf = float(np.max(res.nf_ieee_db)) if np.all(np.isfinite(res.nf_ieee_db)) else float("nan")
            tc_iip3 = float(np.min(res.iip3_dbm)) if np.all(np.isfinite(res.iip3_dbm)) else float("nan")
            max_nf = max(max_nf, tc_nf) if (math.isfinite(max_nf) and math.isfinite(tc_nf)) else float("nan")
            min_iip3 = min(min_iip3, tc_iip3) if (math.isfinite(min_iip3) and math.isfinite(tc_iip3)) else float("nan")

        band_load[b.band_id] = worst_load
        band_clip[b.band_id] = worst_clip
        band_adc_if_clip[b.band_id] = worst_adc_if_clip
        band_p1db[b.band_id] = worst_p1
        band_nf[b.band_id] = max_nf
        band_iip3[b.band_id] = min_iip3

    if not feasible:
        warnings.append(
            AuditWarning(
                code="SYNTHESIS_CONSTRAINT_MARGIN_LOW",
                severity=WarningSeverity.CRITICAL if any_osc else WarningSeverity.WARNING,
                message=(
                    f"Multi-band gain synthesis candidate is INFEASIBLE ({len(violations)} constraint "
                    f"violation(s); optimizer_converged={opt_success})."
                ),
                details={
                    "optimizer_converged": opt_success,
                    "feasible": False,
                    "n_violations": len(violations),
                    "violations": violations[:8],
                },
            )
        )

    return GainSynthesisResult(
        synthesized_chain=synth_chain,
        tunable_stage_ids=list(tunable_stage_ids),
        parameter_values=final_vals,
        band_loading_min_db=band_load,
        band_clipping_margin_min_db=band_clip,
        band_adc_interface_clipping_margin_min_db=band_adc_if_clip,
        band_p1db_margin_min_db=band_p1db,
        band_nf_max_db=band_nf,
        band_iip3_min_dbm=band_iip3,
        converged=bool(feasible),
        optimizer_converged=opt_success,
        feasible=bool(feasible),
        any_oscillation_hazard=any_osc,
        search_grid_points_per_band=search_pts_map,
        validation_grid_points_per_band=val_pts_map,
        validation_grid_mode="adaptive" if use_adaptive_validation else "full_requested",
        temp_corners_evaluated_c=eff_corners,
        constraint_violations=violations,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Phase 4 Per-Rail DC Supply & Regulator Loss Rollup (docs/SPEC.md §8.4)
# ---------------------------------------------------------------------------
class SupplyRailSummary(BaseModel):
    """Aggregated current, load power, regulator loss, and margin for one DC supply rail."""

    rail_name: str
    voltage_v: float | None = None
    total_current_ma: float = 0.0
    load_power_w: float = 0.0
    regulator_loss_w: float = 0.0
    input_power_w: float = 0.0
    max_current_ma: float | None = None
    margin_ma: float | None = None
    margin_pct: float | None = None
    overcurrent: bool = False
    stage_ids: list[str] = Field(default_factory=list)


class SupplyRailRollup(BaseModel):
    """Closed chain-level DC supply-rail power-tree rollup."""

    chain_name: str
    channel_multiplier: int = 1
    rails: list[SupplyRailSummary]
    total_load_power_w: float
    total_regulator_loss_w: float
    total_input_power_w: float
    any_overcurrent: bool = False
    warnings: list[AuditWarning] = Field(default_factory=list)
    eval_identity: EvaluationIdentity | None = None


def compute_supply_rail_rollup(
    chain: Chain,
    *,
    rail_limits_ma: dict[str, float] | None = None,
    channel_multiplier: int = 1,
) -> SupplyRailRollup:
    """Aggregate per-rail currents, DC powers, regulator losses, and rail margins across ``chain``.

    Ensures exact conservation: ``total_load_power_w == chain.total_dc_power_w() * channel_multiplier``
    by placing stages without ``power_rails`` (when ``dc_power_w > 0``) into ``UNASSIGNED_SCALAR``.
    """
    if channel_multiplier < 1:
        raise ValueError("channel_multiplier must be >= 1.")

    limits = rail_limits_ma or {}
    buckets: dict[str, dict[str, object]] = {}

    def _bucket(name: str, v_nom: float | None) -> dict[str, object]:
        if name not in buckets:
            buckets[name] = {
                "voltage_v": v_nom,
                "current_ma": 0.0,
                "load_w": 0.0,
                "input_w": 0.0,
                "max_ma": limits.get(name),
                "stages": [],
            }
        return buckets[name]

    nodes_to_visit: list[tuple[str, RFNode]] = [
        (st.id, st) for st in chain.stages if not st.bypassed
    ]
    if chain.antenna is not None:
        nodes_to_visit.append((chain.antenna.id, chain.antenna))
    if chain.adc is not None:
        nodes_to_visit.append((chain.adc.id, chain.adc))

    for nid, node in nodes_to_visit:
        if node.power_rails:
            for rail in node.power_rails:
                b = _bucket(rail.rail_name, float(rail.voltage_v))
                if b["voltage_v"] is None:
                    b["voltage_v"] = float(rail.voltage_v)
                elif abs(float(b["voltage_v"]) - float(rail.voltage_v)) > 1e-6:
                    raise ValueError(
                        f"Conflicting voltages on shared supply rail '{rail.rail_name}': "
                        f"{float(b['voltage_v']):.3f} V vs {float(rail.voltage_v):.3f} V (stage '{nid}')."
                    )
                i_ma = float(rail.current_ma) * channel_multiplier
                p_load = float(rail.voltage_v) * float(rail.current_ma) * 1e-3 * channel_multiplier
                eff = rail.regulator_efficiency
                p_in = p_load / float(eff) if eff is not None else p_load
                b["current_ma"] = float(b["current_ma"]) + i_ma
                b["load_w"] = float(b["load_w"]) + p_load
                b["input_w"] = float(b["input_w"]) + p_in
                if rail.max_current_ma is not None and rail.rail_name not in limits:
                    prev_lim = b["max_ma"]
                    lim_val = float(rail.max_current_ma)
                    b["max_ma"] = lim_val if prev_lim is None else min(float(prev_lim), lim_val)
                stages_list = b["stages"]
                assert isinstance(stages_list, list)
                if nid not in stages_list:
                    stages_list.append(nid)
        elif node.dc_power_w > 0.0:
            b = _bucket("UNASSIGNED_SCALAR", None)
            p_load = float(node.dc_power_w) * channel_multiplier
            b["load_w"] = float(b["load_w"]) + p_load
            b["input_w"] = float(b["input_w"]) + p_load
            stages_list = b["stages"]
            assert isinstance(stages_list, list)
            if nid not in stages_list:
                stages_list.append(nid)

    warnings: list[AuditWarning] = []
    summaries: list[SupplyRailSummary] = []
    tot_load = 0.0
    tot_loss = 0.0
    tot_in = 0.0
    any_oc = False

    ordered_names = sorted(k for k in buckets if k != "UNASSIGNED_SCALAR")
    if "UNASSIGNED_SCALAR" in buckets:
        ordered_names.append("UNASSIGNED_SCALAR")

    for rname in ordered_names:
        b = buckets[rname]
        load_w = float(b["load_w"])
        in_w = float(b["input_w"])
        loss_w = max(0.0, in_w - load_w)
        i_tot_ma = float(b["current_ma"])
        max_ma = float(b["max_ma"]) if b["max_ma"] is not None else None
        margin_ma = (max_ma - i_tot_ma) if max_ma is not None else None
        margin_pct = ((margin_ma / max_ma) * 100.0) if (margin_ma is not None and max_ma and max_ma > 0.0) else None
        oc = bool(margin_ma is not None and margin_ma < 0.0)
        if oc:
            any_oc = True
            warnings.append(
                AuditWarning(
                    code="SUPPLY_RAIL_OVERCURRENT",
                    severity=WarningSeverity.CRITICAL,
                    message=(
                        f"Supply rail '{rname}' draw {i_tot_ma:.1f} mA exceeds "
                        f"limit {max_ma:.1f} mA by {-margin_ma:.1f} mA."
                    ),
                    details={"rail_name": rname, "current_ma": i_tot_ma, "max_current_ma": max_ma},
                )
            )
        tot_load += load_w
        tot_loss += loss_w
        tot_in += in_w
        summaries.append(
            SupplyRailSummary(
                rail_name=rname,
                voltage_v=float(b["voltage_v"]) if b["voltage_v"] is not None else None,
                total_current_ma=i_tot_ma,
                load_power_w=load_w,
                regulator_loss_w=loss_w,
                input_power_w=in_w,
                max_current_ma=max_ma,
                margin_ma=margin_ma,
                margin_pct=margin_pct,
                overcurrent=oc,
                stage_ids=list(b["stages"]),  # type: ignore[arg-type]
            )
        )

    rollup_id = build_evaluation_identity(
        kind="rail_rollup",
        chain=chain,
        freqs_hz=None,
        extra={"channel_multiplier": int(channel_multiplier), "rail_limits_ma": dict(limits)},
    )
    return SupplyRailRollup(
        chain_name=chain.name,
        channel_multiplier=channel_multiplier,
        rails=summaries,
        total_load_power_w=tot_load,
        total_regulator_loss_w=tot_loss,
        total_input_power_w=tot_in,
        any_overcurrent=any_oc,
        warnings=warnings,
        eval_identity=rollup_id,
    )
