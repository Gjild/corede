"""Top-down band-indexed RF budgeter and 1-DOF gain leveler (Phase 1).

Implements SPEC_v10 Section 3.1 & 3.3.2:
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

from engine.cascade import CascadeResult, dbm_to_w, evaluate_cascade, lin_to_db, w_to_dbm
from engine.models import (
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
    Chain,
    Mixer,
    RequirementSpec,
    RFNode,
    TransmissionLine,
    WarningSeverity,
    replace_stage,
)
from engine.sparam import evaluate_linear_segment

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
    warnings: list[AuditWarning] = Field(default_factory=list)


class SystemBudget(BaseModel):
    """Band-indexed top-down system budget (SPEC_v10 Section 3.1)."""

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

    SPEC_v10 Section 3.3.2:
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

    SPEC_v10 Section 3.1 (IEEE vs. Realized Gain mismatch consistency):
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

    SPEC_v10 Section 3.1: Evaluates passive feed loss (SurgeArrestor, coax, BiasTee) via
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
) -> SystemBudget:
    """Compute top-down band-indexed RF design envelope from RequirementSpec.

    SPEC_v10 Section 3.1 & 3.3.2:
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

            # Direct-RF Nyquist zone boundary guard: k * f_s / 2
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
            warnings=b_warns,
        )

    return SystemBudget(spec_name=spec.name, bands=band_results, warnings=all_warnings)


# ---------------------------------------------------------------------------
# 1-DOF Gain Leveler (SPEC_v10 Section 3.1)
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
    quantize_dsa_step: bool = True,
    gain_bounds_db: tuple[float, float] | None = None,
    tol_db: float = 1e-3,
    max_iter: int = 24,
) -> LevelResult:
    """Adjust a single designated stage/DSA/pad to hit target ADC noise loading.

    SPEC_v10 Section 3.1:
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
