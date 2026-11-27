"""Lightweight, honest amplitude-aware spur & frequency-plan solver (Phase 2).

Implements docs/SPEC.md §8.1:
- Single- and Dual-Superheterodyne mixer spurs (|m*f_RF +/- n*f_LO|, m+n <= 9)
  with real RF/IF filter rejection curves via evaluate_linear_segment and
  (m - 1) dB/dB RF backoff scaling.
- Up-converting 1st IFs, I/Q image-reject mixers (R_IRM), image & half-IF rejection.
- LO Multiplier sub-harmonics (k*f_LO/N) and Fractional-N PLL IBS collision flags.
- Dual-Superhet LO1-LO2 cross-products and Mixer 1 -> IF1 -> Mixer 2 re-mixing.
- Direct-RF & IF ADC folded harmonics (2*f_in, 3*f_in), fixed-offset & +20 dB/dec
  timing-skew interleaving spurs feeding fixed_spur_sfdr_db, and dither collisions.
- Small-signal validity guard (MIXER_SPUR_NONLINEAR within 10 dB of P1dB),
  parametric fallback (SPUR_TABLE_ESTIMATED), and mixer IF termination checks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.cascade import (
    _resolve_signal_bank_branches,
    dbm_to_w,
    evaluate_cascade,
    map_single_mixer_freqs,
    resolve_mixer_lo_freqs_hz,
    split_domain_segments,
    w_to_dbm,
)
from corede.engine.models import (
    AuditWarning,
    Balun,
    Chain,
    Mixer,
    SwitchedBank,
    WarningSeverity,
    replace_stage,
)
from corede.engine.sparam import evaluate_linear_segment

# Conservative parametric double-balanced mixer spur suppression (dBc below desired IF
# at reference RF drive -10 dBm) used ONLY as an explicit fallback with SPUR_TABLE_ESTIMATED.
_DEFAULT_MIXER_SPUR_DBC: dict[tuple[int, int], float] = {
    (1, 0): 30.0,  # RF feedthrough
    (0, 1): 40.0,  # LO leakage (referenced to -10 dBm RF)
    (1, 2): 48.0,
    (2, 1): 55.0,
    (2, 2): 65.0,
    (1, 3): 58.0,
    (3, 1): 68.0,
    (2, 3): 72.0,
    (3, 2): 74.0,
    (3, 3): 80.0,
}


def _default_spur_rejection_dbc(m: int, n: int) -> float:
    if (m, n) in _DEFAULT_MIXER_SPUR_DBC:
        return _DEFAULT_MIXER_SPUR_DBC[(m, n)]
    order = m + n
    return min(105.0, 22.0 + 12.0 * max(order - 1, 1))


def _fold_to_nyquist1(f_hz: float, fs_hz: float) -> float:
    return float(abs(f_hz - fs_hz * round(f_hz / fs_hz)))


class SpurProduct(BaseModel):
    """Single predicted spur landing in or near the tuned IF/ADC RTBW."""

    source_id: str
    category: Literal[
        "mixer_mn",
        "mixer_re_mix",
        "lo_cross",
        "lo_subharmonic",
        "pll_ibs",
        "adc_harmonic",
        "adc_interleave_offset",
        "adc_interleave_gain",
        "adc_interleave_skew",
        "adc_dnl",
    ]
    is_fixed_spur: bool
    m_order: int = 0
    n_order: int = 0
    rf_freq_hz: float
    spur_if_freq_hz: float
    spur_folded_hz: float
    level_dbfs: float | None = None
    rejection_dbc: float
    in_rtbw: bool
    unreliable_nonlinear: bool = False
    estimated_table: bool = False


class SpurPlanResult(BaseModel):
    """Complete amplitude-aware spur analysis and fixed-spur SFDR ceiling."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freqs_rf_hz: np.ndarray
    freqs_if_hz: np.ndarray
    p_rf_dbm: float
    spurs: list[SpurProduct]
    in_band_spurs: list[SpurProduct]
    image_rejection_db: np.ndarray
    half_if_rejection_db: np.ndarray
    thermal_sfdr3_db: np.ndarray
    fixed_spur_sfdr_db: np.ndarray
    effective_sfdr_db: np.ndarray
    worst_inband_spur_dbc: float
    evaluated_temp_c: float | None = None
    warnings: list[AuditWarning] = Field(default_factory=list)


class IFPlanCandidate(BaseModel):
    """Candidate IF1 / LO-side frequency plan evaluation summary."""

    if1_center_hz: float
    lo_side: Literal["high", "low"]
    lo1_freq_hz: float
    worst_inband_spur_dbc: float
    min_image_rejection_db: float
    min_half_if_rejection_db: float
    fixed_spur_sfdr_db: float
    n_inband_spurs: int


def analyze_spurs(
    chain: Chain,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    *,
    p_rf_dbm: float = -30.0,
    max_order: int = 9,
    temp_c: float | None = None,
) -> SpurPlanResult:
    """Analyze mixer, LO-cross, multiplier, PLL IBS, and ADC spurs across ``freqs_rf_hz``.

    docs/SPEC.md §8.1:
    - Evaluates real RF preselector and IF filter rejection curves via
      ``evaluate_linear_segment`` (respecting stopband floors).
    - Scales order-m mixer spurs at (m - 1) dB/dB of RF backoff relative to spur_ref_rf_dbm.
    - Emits MIXER_SPUR_NONLINEAR within 10 dB of P1dB, SPUR_TABLE_ESTIMATED on fallback,
      PLL_IBS_COLLISION on fractional-N boundary hits, DITHER_BAND_COLLISION, and
      REACTIVE_MIXER_IF_TERMINATION when passive mixer |Gamma_IF| > 0.7.
    """
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    res = evaluate_cascade(chain, freqs_rf, p_avail_s_dbm=p_rf_dbm, temp_c=temp_c)
    warnings: list[AuditWarning] = list(res.warnings)

    segments, mixers, mixer_indices = split_domain_segments(chain)
    n_mix = len(mixers)
    n_freq = freqs_rf.size
    half_rtbw = 0.5 * chain.rtbw_hz

    spurs: list[SpurProduct] = []
    image_rej_db = np.full((n_freq,), np.inf, dtype=float)
    half_if_rej_db = np.full((n_freq,), np.inf, dtype=float)

    # Helper to evaluate passive filter rejection (dB positive loss difference) at spot frequencies
    def _seg_gain_db(
        seg_idx: int,
        f_spots: np.ndarray,
        z0_seg: float,
        *,
        bank_branch_overrides: Mapping[str, Sequence[str]] | None = None,
    ) -> np.ndarray:
        seg = segments[seg_idx]
        if len(seg.stages) == 0:
            return np.zeros(f_spots.shape, dtype=float)
        ev = evaluate_linear_segment(
            seg.stages,
            f_spots,
            z0_ohm=z0_seg,
            temp_c=temp_c,
            bank_branch_overrides=bank_branch_overrides,
        )
        return 10.0 * np.log10(np.maximum(ev.g_t_tot, 1e-30))

    # -----------------------------------------------------------------------
    # 1. Mixer m*f_RF +/- n*f_LO spurs, image/half-IF, multipliers & PLL IBS
    # -----------------------------------------------------------------------
    if n_mix >= 1:
        m1 = mixers[0]
        m1_idx = mixer_indices[0]
        p_in_m1_dbm = res.p_del_stage_dbm[m1_idx]
        p1db_m1_del = (
            float(w_to_dbm(dbm_to_w(m1.p1db_dbm) * max(1.0 - abs(res.s11_stage[m1_idx, 0]) ** 2, 1e-30)))
            if m1.p1db_dbm is not None
            else None
        )
        m1_nonlinear = bool(p1db_m1_del is not None and np.any(p_in_m1_dbm > p1db_m1_del - 10.0))
        if m1_nonlinear:
            warnings.append(
                AuditWarning(
                    code="MIXER_SPUR_NONLINEAR",
                    severity=WarningSeverity.WARNING,
                    stage_id=m1.id,
                    message=(
                        f"Mixer '{m1.id}' RF drive ({float(np.max(p_in_m1_dbm)):+.1f} dBm) is within 10 dB "
                        f"of P1dB ({p1db_m1_del:+.1f} dBm); (m-1) dB/dB spur scaling is unreliable."
                    ),
                )
            )
        if m1.spur_table_dbc is None:
            warnings.append(
                AuditWarning(
                    code="SPUR_TABLE_ESTIMATED",
                    severity=WarningSeverity.INFO,
                    stage_id=m1.id,
                    message=f"Mixer '{m1.id}' uses parametric fallback spur table (no datasheet spur_table_dbc).",
                )
            )

        # Image and half-IF rejection across freqs_rf (signal-locked SwitchedBank)
        lo1_freqs = resolve_mixer_lo_freqs_hz(freqs_rf, m1)
        f_if1, f_im1 = map_single_mixer_freqs(freqs_rf, m1)
        lo2_freqs = resolve_mixer_lo_freqs_hz(f_if1, mixers[1]) if n_mix == 2 else None
        rf_bank_locks = (
            (_resolve_signal_bank_branches(segments[0].stages, freqs_rf) or None)
            if m1.lo_mode == "tuned_if"
            else None
        )
        rf_gain_sig_db = _seg_gain_db(0, freqs_rf, 50.0)
        rf_gain_im1_db = _seg_gain_db(0, f_im1, 50.0, bank_branch_overrides=rf_bank_locks)
        image_rej_db = np.maximum(0.0, (rf_gain_sig_db - rf_gain_im1_db) + m1.r_irm_db)

        # Half-IF spurious RF frequency (2*f_RF - 2*f_LO = f_IF -> f_half_if = f_LO +/- f_IF/2)
        if m1.mixing_mode == "diff":
            f_half_if = (lo1_freqs - 0.5 * f_if1) if m1.lo_side == "high" else (lo1_freqs + 0.5 * f_if1)
            f_half_if_safe = np.maximum(f_half_if, 1.0)
            rf_gain_hif_db = _seg_gain_db(0, f_half_if_safe, 50.0, bank_branch_overrides=rf_bank_locks)
            table_22 = (m1.spur_table_dbc or {}).get((2, 2), _default_spur_rejection_dbc(2, 2))
            p_m1_hif = p_rf_dbm + rf_gain_hif_db
            backoff_22 = (2 - 1) * (m1.spur_ref_rf_dbm - p_m1_hif)
            half_if_rej_db = table_22 + backoff_22 + (rf_gain_sig_db - rf_gain_hif_db)

        # Passive mixer IF termination check
        for m_i, mix in enumerate(mixers):
            if not mix.is_passive or len(segments[m_i + 1].stages) == 0:
                continue
            f_if_chk = f_if1 if m_i == 0 else res.freqs_if_hz
            lo_chk = lo1_freqs if m_i == 0 else (lo2_freqs if lo2_freqs is not None else np.full_like(f_if1, mix.lo_freq_hz))
            f_sum_chk = (freqs_rf + lo_chk) if m_i == 0 else (f_if1 + lo_chk)
            f_all_chk = np.unique(np.concatenate([f_if_chk, f_sum_chk]))
            ev_if = evaluate_linear_segment(
                segments[m_i + 1].stages,
                f_all_chk,
                z0_ohm=mix.if_z0_ohm,
                temp_c=temp_c,
            )
            max_gamma_if = float(np.max(np.abs(ev_if.gamma_in_stage[0])))
            if max_gamma_if > 0.7:
                warnings.append(
                    AuditWarning(
                        code="REACTIVE_MIXER_IF_TERMINATION",
                        severity=WarningSeverity.WARNING,
                        stage_id=mix.id,
                        message=(
                            f"Passive mixer '{mix.id}' sees reactive IF load |Gamma_IF|={max_gamma_if:.3f} > 0.7 "
                            "(consider an IF diplexer or resistive pad)."
                        ),
                    )
                )

        # Enumerate m*f_RF +/- n*f_LO for Mixer 1 (and propagate through IF1 if Dual-Superhet)
        z0_if1 = m1.if_z0_ohm
        if1_sig_gain_db = _seg_gain_db(1, f_if1, z0_if1)
        f_if_final_arr = res.freqs_if_hz

        for f_idx, f_rf in enumerate(freqs_rf):
            f_if1_des = float(f_if1[f_idx])
            f_if_final_des = float(f_if_final_arr[f_idx])
            p_m1 = float(p_in_m1_dbm[f_idx])
            f_lo1_i = float(lo1_freqs[f_idx])

            for m_ord in range(1, max_order + 1):
                for n_ord in range(0, max_order - m_ord + 1):
                    if m_ord == 1 and n_ord == 1:
                        continue
                    base_dbc = (
                        m1.spur_table_dbc[(m_ord, n_ord)]
                        if (m1.spur_table_dbc is not None and (m_ord, n_ord) in m1.spur_table_dbc)
                        else _default_spur_rejection_dbc(m_ord, n_ord)
                    )
                    backoff_scale = (m_ord - 1) * (m1.spur_ref_rf_dbm - p_m1)
                    for sign in (+1, -1):
                        if n_ord == 0 and sign == -1:
                            continue
                        f_spur_if1 = abs(m_ord * float(f_rf) + sign * n_ord * f_lo1_i)
                        if f_spur_if1 <= 0.0:
                            continue
                        if1_spur_gain_db = float(_seg_gain_db(1, np.array([f_spur_if1]), z0_if1)[0])
                        if1_sel_db = float(if1_sig_gain_db[f_idx]) - if1_spur_gain_db
                        rej_dbc = base_dbc + backoff_scale + if1_sel_db

                        if n_mix == 1:
                            in_band = abs(f_spur_if1 - f_if_final_des) <= half_rtbw
                            f_final = f_spur_if1
                        else:
                            # Mixer 2 re-mixes IF1 spur: check direct translation through Mix2
                            m2 = mixers[1]
                            f_lo2_i = float(lo2_freqs[f_idx]) if lo2_freqs is not None else float(m2.lo_freq_hz)
                            f_spur_if2 = (
                                abs(f_spur_if1 - f_lo2_i)
                                if m2.mixing_mode == "diff"
                                else f_spur_if1 + f_lo2_i
                            )
                            z0_if2 = m2.if_z0_ohm
                            if2_sig_db = float(_seg_gain_db(2, np.array([f_if_final_des]), z0_if2)[0])
                            if2_spur_db = float(_seg_gain_db(2, np.array([max(f_spur_if2, 1.0)]), z0_if2)[0])
                            rej_dbc += if2_sig_db - if2_spur_db
                            f_final = f_spur_if2
                            in_band = abs(f_spur_if2 - f_if_final_des) <= half_rtbw

                        f_fold = (
                            _fold_to_nyquist1(f_final, chain.adc.fs_hz)
                            if chain.adc is not None
                            else f_final
                        )
                        if in_band or abs(f_spur_if1 - f_if1_des) <= 2.0 * half_rtbw:
                            spurs.append(
                                SpurProduct(
                                    source_id=m1.id,
                                    category="mixer_mn" if n_mix == 1 else "mixer_re_mix",
                                    is_fixed_spur=False,
                                    m_order=m_ord,
                                    n_order=n_ord,
                                    rf_freq_hz=float(f_rf),
                                    spur_if_freq_hz=f_final,
                                    spur_folded_hz=f_fold,
                                    rejection_dbc=float(rej_dbc),
                                    in_rtbw=in_band,
                                    unreliable_nonlinear=m1_nonlinear,
                                    estimated_table=(m1.spur_table_dbc is None),
                                )
                            )

        # Dual-Superhet LO1-LO2 cross-products & Mixer 2 spurs
        if n_mix == 2:
            m2 = mixers[1]
            m2_idx = mixer_indices[1]
            p_in_m2_dbm = res.p_del_stage_dbm[m2_idx]
            p1db_m2_del = (
                float(w_to_dbm(dbm_to_w(m2.p1db_dbm) * max(1.0 - abs(res.s11_stage[m2_idx, 0]) ** 2, 1e-30)))
                if m2.p1db_dbm is not None
                else None
            )
            if p1db_m2_del is not None and np.any(p_in_m2_dbm > p1db_m2_del - 10.0):
                warnings.append(
                    AuditWarning(
                        code="MIXER_SPUR_NONLINEAR",
                        severity=WarningSeverity.WARNING,
                        stage_id=m2.id,
                        message=f"Mixer '{m2.id}' IF1 drive is within 10 dB of P1dB; spur scaling unreliable.",
                    )
                )

            assert lo2_freqs is not None
            for f_idx, f_rf in enumerate(freqs_rf):
                f_lo1_i = float(lo1_freqs[f_idx])
                f_lo2_i = float(lo2_freqs[f_idx])
                f_if2_i = float(res.freqs_if_hz[f_idx])
                for k1 in range(1, 5):
                    for k2 in range(1, 7 - k1):
                        for sign in (+1, -1):
                            f_cross = abs(k1 * f_lo1_i + sign * k2 * f_lo2_i)
                            if f_cross <= 0.0:
                                continue
                            if abs(f_cross - f_if2_i) <= half_rtbw:
                                iso_dbc = m1.lo_to_if_iso_db + 18.0 * max(k1 + k2 - 2, 0) + 50.0
                                f_fold = (
                                    _fold_to_nyquist1(f_cross, chain.adc.fs_hz)
                                    if chain.adc is not None
                                    else f_cross
                                )
                                spurs.append(
                                    SpurProduct(
                                        source_id=f"{m1.id}_{m2.id}",
                                        category="lo_cross",
                                        is_fixed_spur=True,
                                        m_order=k1,
                                        n_order=k2,
                                        rf_freq_hz=float(f_rf),
                                        spur_if_freq_hz=f_cross,
                                        spur_folded_hz=f_fold,
                                        rejection_dbc=iso_dbc,
                                        in_rtbw=True,
                                        estimated_table=True,
                                    )
                                )

        # LO Multiplier sub-harmonics and Fractional-N PLL IBS collisions
        for m_i, mix in enumerate(mixers):
            lo_vec = lo1_freqs if m_i == 0 else (lo2_freqs if lo2_freqs is not None else np.full_like(freqs_rf, mix.lo_freq_hz))
            if mix.lo_multiplier is not None:
                n_mult = mix.lo_multiplier.factor
                for k_sub in range(1, n_mult):
                    for f_idx, f_rf in enumerate(freqs_rf):
                        f_sub_lo = float(lo_vec[f_idx]) * (float(k_sub) / float(n_mult))
                        f_in_mix = float(f_rf) if m_i == 0 else float(f_if1[f_idx])
                        f_des_if = float(res.freqs_if_hz[f_idx])
                        f_lo2_i = float(lo2_freqs[f_idx]) if (m_i == 0 and n_mix == 2 and lo2_freqs is not None) else 0.0
                        for sign in (+1, -1):
                            f_sp = abs(f_in_mix + sign * f_sub_lo)
                            if m_i == 0 and n_mix == 2:
                                f_sp = abs(f_sp - f_lo2_i)
                            if abs(f_sp - f_des_if) <= half_rtbw:
                                spurs.append(
                                    SpurProduct(
                                        source_id=mix.lo_multiplier.id,
                                        category="lo_subharmonic",
                                        is_fixed_spur=False,
                                        m_order=1,
                                        n_order=k_sub,
                                        rf_freq_hz=float(f_rf),
                                        spur_if_freq_hz=f_sp,
                                        spur_folded_hz=_fold_to_nyquist1(f_sp, chain.adc.fs_hz)
                                        if chain.adc
                                        else f_sp,
                                        rejection_dbc=mix.lo_multiplier.subharmonic_rejection_dbc + 20.0,
                                        in_rtbw=True,
                                    )
                                )

            if mix.pll_is_fractional and mix.pll_ref_hz is not None:
                seen_ibs: set[float] = set()
                for f_idx, f_rf in enumerate(freqs_rf):
                    f_lo_i = float(lo_vec[f_idx])
                    n_int = round(f_lo_i / mix.pll_ref_hz)
                    df_ibs = abs(f_lo_i - n_int * mix.pll_ref_hz)
                    if df_ibs <= half_rtbw and round(f_lo_i, 3) not in seen_ibs:
                        seen_ibs.add(round(f_lo_i, 3))
                        warnings.append(
                            AuditWarning(
                                code="PLL_IBS_COLLISION",
                                severity=WarningSeverity.WARNING,
                                stage_id=mix.id,
                                freq_hz=f_lo_i,
                                message=(
                                    f"Fractional-N PLL on '{mix.id}' (f_LO={f_lo_i/1e6:.3f} MHz, "
                                    f"f_ref={mix.pll_ref_hz/1e6:.3f} MHz) hits integer boundary "
                                    f"(offset {df_ibs/1e3:.1f} kHz <= RTBW/2)."
                                ),
                            )
                        )
                        spurs.append(
                            SpurProduct(
                                source_id=f"{mix.id}_pll",
                                category="pll_ibs",
                                is_fixed_spur=True,
                                rf_freq_hz=float(f_rf),
                                spur_if_freq_hz=float(res.freqs_if_hz[f_idx]) + df_ibs,
                                spur_folded_hz=_fold_to_nyquist1(float(res.freqs_if_hz[f_idx]) + df_ibs, chain.adc.fs_hz)
                                if chain.adc
                                else float(res.freqs_if_hz[f_idx]) + df_ibs,
                                level_dbfs=-70.0,
                                rejection_dbc=70.0,
                                in_rtbw=True,
                            )
                        )

    # -----------------------------------------------------------------------
    # 2. ADC Folded Harmonics, Interleaving Spurs (Fixed & +20 dB/dec Skew), Dither
    # -----------------------------------------------------------------------
    fixed_spur_sfdr_db = np.full((n_freq,), np.inf, dtype=float)
    if chain.adc is not None:
        adc = chain.adc
        p_fs_dbm = (
            float(w_to_dbm((0.5 * adc.v_fs_pp_v) ** 2 / (2.0 * adc.z_in_diff_ohm)))
            if adc.v_fs_pp_v is not None
            else (float(adc.p_fs_dbm) if adc.p_fs_dbm is not None else 10.0)
        )
        p_adc_dbfs = res.p_del_load_dbm - p_fs_dbm
        balun_nodes = [st for st in chain.stages if isinstance(st, Balun) and not st.bypassed]
        balun_hd2 = min((b.estimated_hd2_dbc() for b in balun_nodes), default=np.inf)

        for f_idx, f_in in enumerate(res.freqs_if_hz):
            f_in_f = float(f_in)
            f_in_fold = _fold_to_nyquist1(f_in_f, adc.fs_hz)
            p_in_dbfs_f = float(p_adc_dbfs[f_idx]) if np.isfinite(p_adc_dbfs[f_idx]) else -40.0

            # Folded ADC harmonics 2*f_in, 3*f_in (RF preselector cannot remove them!)
            hd2_base = abs(adc.hd2_dbfs) if adc.hd2_dbfs is not None else min(adc.sfdr_db, balun_hd2)
            hd3_base = abs(adc.hd3_dbfs) if adc.hd3_dbfs is not None else adc.sfdr_db
            for harm_ord, base_dbc, cat in ((2, hd2_base, "adc_harmonic"), (3, hd3_base, "adc_harmonic")):
                f_h = harm_ord * f_in_f
                f_h_fold = _fold_to_nyquist1(f_h, adc.fs_hz)
                in_band = abs(f_h_fold - f_in_fold) <= half_rtbw
                rej_dbc = base_dbc + (harm_ord - 1) * max(0.0, -p_in_dbfs_f - 1.0)
                spurs.append(
                    SpurProduct(
                        source_id=adc.id,
                        category=cat,
                        is_fixed_spur=False,
                        m_order=harm_ord,
                        rf_freq_hz=float(freqs_rf[f_idx]),
                        spur_if_freq_hz=f_h,
                        spur_folded_hz=f_h_fold,
                        rejection_dbc=float(rej_dbc),
                        in_rtbw=in_band,
                    )
                )

            # Interleaving spurs (M = n_interleave >= 2)
            if adc.n_interleave >= 2:
                m_il = adc.n_interleave
                for k_il in range(1, m_il):
                    # Fixed-offset spur at k * f_s / M -> feeds fixed_spur_sfdr_db
                    f_off = float(k_il) * adc.fs_hz / float(m_il)
                    f_off_fold = _fold_to_nyquist1(f_off, adc.fs_hz)
                    if adc.offset_spur_dbfs is not None:
                        in_band_off = abs(f_off_fold - f_in_fold) <= half_rtbw
                        off_sfdr = abs(float(adc.offset_spur_dbfs))
                        if in_band_off:
                            fixed_spur_sfdr_db[f_idx] = min(fixed_spur_sfdr_db[f_idx], off_sfdr)
                        spurs.append(
                            SpurProduct(
                                source_id=adc.id,
                                category="adc_interleave_offset",
                                is_fixed_spur=True,
                                rf_freq_hz=float(freqs_rf[f_idx]),
                                spur_if_freq_hz=f_off,
                                spur_folded_hz=f_off_fold,
                                level_dbfs=float(adc.offset_spur_dbfs),
                                rejection_dbc=off_sfdr,
                                in_rtbw=in_band_off,
                            )
                        )

                    # Signal-dependent gain & timing-skew interleaving spurs at k*fs/M +/- f_in
                    for sign in (+1, -1):
                        f_sig_il = abs(f_off + sign * f_in_f)
                        f_sig_fold = _fold_to_nyquist1(f_sig_il, adc.fs_hz)
                        in_band_sig = abs(f_sig_fold - f_in_fold) <= half_rtbw
                        if adc.gain_mismatch_db is not None and adc.gain_mismatch_db > 0.0:
                            g_lin = 10.0 ** (adc.gain_mismatch_db / 20.0)
                            rej_g = -20.0 * math.log10(max(abs(g_lin - 1.0) / 2.0, 1e-12))
                            spurs.append(
                                SpurProduct(
                                    source_id=adc.id,
                                    category="adc_interleave_gain",
                                    is_fixed_spur=False,
                                    m_order=1,
                                    rf_freq_hz=float(freqs_rf[f_idx]),
                                    spur_if_freq_hz=f_sig_il,
                                    spur_folded_hz=f_sig_fold,
                                    rejection_dbc=float(rej_g),
                                    in_rtbw=in_band_sig,
                                )
                            )
                        if adc.timing_skew_rms_s is not None and adc.timing_skew_rms_s > 0.0:
                            # Timing-skew interleaving spur scales at +20 dB/dec with f_in
                            skew_amp = math.pi * f_in_f * float(adc.timing_skew_rms_s)
                            rej_skew = -20.0 * math.log10(max(skew_amp, 1e-12))
                            spurs.append(
                                SpurProduct(
                                    source_id=adc.id,
                                    category="adc_interleave_skew",
                                    is_fixed_spur=False,
                                    m_order=1,
                                    rf_freq_hz=float(freqs_rf[f_idx]),
                                    spur_if_freq_hz=f_sig_il,
                                    spur_folded_hz=f_sig_fold,
                                    rejection_dbc=float(rej_skew),
                                    in_rtbw=in_band_sig,
                                )
                            )

        # Optional inert DNL spur floor plugin & dither band collision
        if adc.dnl_spur_floor_dbfs is not None:
            fixed_spur_sfdr_db = np.minimum(fixed_spur_sfdr_db, abs(float(adc.dnl_spur_floor_dbfs)))
        if adc.dither_band_hz is not None:
            d_pts = np.linspace(adc.dither_band_hz[0], adc.dither_band_hz[1], 17)
            d_fold = np.array([_fold_to_nyquist1(float(x), adc.fs_hz) for x in d_pts])
            f_in_folds = np.array([_fold_to_nyquist1(float(x), adc.fs_hz) for x in res.freqs_if_hz])
            if any(np.any(np.abs(d_fold - ff) <= half_rtbw) for ff in f_in_folds):
                warnings.append(
                    AuditWarning(
                        code="DITHER_BAND_COLLISION",
                        severity=WarningSeverity.WARNING,
                        stage_id=adc.id,
                        message=f"ADC '{adc.id}' folded dither band {adc.dither_band_hz} Hz collides with tuned RTBW.",
                    )
                )

    # Fold LO-cross & PLL IBS fixed spurs into fixed_spur_sfdr_db
    for sp in spurs:
        if sp.is_fixed_spur and sp.in_rtbw:
            fixed_spur_sfdr_db = np.minimum(fixed_spur_sfdr_db, sp.rejection_dbc)

    # If no fixed spurs hit in-band, anchor fixed_spur_sfdr_db cleanly to adc.sfdr_db (or +inf)
    if chain.adc is not None:
        fixed_spur_sfdr_db = np.minimum(fixed_spur_sfdr_db, float(chain.adc.sfdr_db) + 10.0)

    in_band_spurs = [s for s in spurs if s.in_rtbw]
    worst_inband_dbc = min((s.rejection_dbc for s in in_band_spurs), default=np.inf)
    effective_sfdr_db = np.minimum(res.sfdr3_thermal_db, fixed_spur_sfdr_db)

    return SpurPlanResult(
        freqs_rf_hz=freqs_rf,
        freqs_if_hz=res.freqs_if_hz,
        p_rf_dbm=p_rf_dbm,
        spurs=spurs,
        in_band_spurs=in_band_spurs,
        image_rejection_db=image_rej_db,
        half_if_rejection_db=half_if_rej_db,
        thermal_sfdr3_db=res.sfdr3_thermal_db,
        fixed_spur_sfdr_db=fixed_spur_sfdr_db,
        effective_sfdr_db=effective_sfdr_db,
        worst_inband_spur_dbc=float(worst_inband_dbc),
        evaluated_temp_c=float(res.evaluated_temp_corners_c[0]),
        warnings=warnings,
    )


def sweep_if_plan(
    chain: Chain,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    candidate_if1_hz: Sequence[float],
    *,
    lo_sides: Sequence[Literal["high", "low"]] = ("high", "low"),
    p_rf_dbm: float = -30.0,
) -> list[IFPlanCandidate]:
    """Sweep candidate IF1 frequencies and LO sides, ranking by worst-case spur margin."""
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    f_mid = float(0.5 * (np.min(freqs_rf) + np.max(freqs_rf)))
    _, mixers, _ = split_domain_segments(chain)
    if not mixers:
        raise ValueError("sweep_if_plan requires a superheterodyne Chain with at least one Mixer.")
    m1 = mixers[0]

    candidates: list[IFPlanCandidate] = []
    for if_hz in candidate_if1_hz:
        for side in lo_sides:
            lo1 = f_mid + if_hz if side == "high" else f_mid - if_hz
            if lo1 <= 0.0:
                continue
            # Ensure f_IF > 0 across all freqs_rf
            if side == "low" and np.any(freqs_rf - lo1 <= 0.0):
                continue
            if side == "high" and np.any(lo1 - freqs_rf <= 0.0):
                continue
            m1_new = m1.model_copy(update={"lo_freq_hz": float(lo1), "lo_side": side})
            ch_cand = replace_stage(chain, m1.id, m1_new)
            try:
                sp_res = analyze_spurs(ch_cand, freqs_rf, p_rf_dbm=p_rf_dbm)
            except ValueError:
                continue
            candidates.append(
                IFPlanCandidate(
                    if1_center_hz=float(if_hz),
                    lo_side=side,
                    lo1_freq_hz=float(lo1),
                    worst_inband_spur_dbc=sp_res.worst_inband_spur_dbc,
                    min_image_rejection_db=float(np.min(sp_res.image_rejection_db)),
                    min_half_if_rejection_db=float(np.min(sp_res.half_if_rejection_db)),
                    fixed_spur_sfdr_db=float(np.min(sp_res.fixed_spur_sfdr_db)),
                    n_inband_spurs=len(sp_res.in_band_spurs),
                )
            )

    candidates.sort(key=lambda c: (c.worst_inband_spur_dbc, c.min_image_rejection_db), reverse=True)
    return candidates


def compute_frequency_plan_summary(
    chain: Chain,
    rf_freqs_hz: Sequence[float] | np.ndarray,
    *,
    rtbw_hz: float = 20e6,
    occupied_window_hz: float | None = None,
) -> dict[str, object]:
    """Compute a read-only local RF/IF/LO/image/Nyquist frequency plan summary for ``chain``."""
    rf_arr = np.asarray(rf_freqs_hz, dtype=float)
    if rf_arr.size == 0:
        raise ValueError("rf_freqs_hz must be non-empty.")

    segments, mixers, _ = split_domain_segments(chain)
    issues: list[dict[str, str]] = []
    mixer_rows: list[dict[str, object]] = []
    bank_rows: list[dict[str, object]] = []

    rf_min = float(np.min(rf_arr))
    rf_max = float(np.max(rf_arr))
    half_win = 0.5 * float(occupied_window_hz if occupied_window_hz is not None else rtbw_hz)

    freqs_cur = rf_arr.copy()
    for m_idx, mixer in enumerate(mixers):
        f_in_arr = freqs_cur.copy()
        lo_arr = resolve_mixer_lo_freqs_hz(f_in_arr, mixer)
        f_if_arr, f_im_arr = map_single_mixer_freqs(f_in_arr, mixer, allow_nonpositive_image=True)
        nonpos_cnt = int(np.sum(f_if_arr <= 0.0))
        if nonpos_cnt > 0:
            issues.append(
                {
                    "severity": "error",
                    "code": "NONPOSITIVE_IF",
                    "stage_id": mixer.id,
                    "message": f"Mixer '{mixer.id}' produces {nonpos_cnt} non-positive IF sample(s).",
                }
            )
        pos_im = f_im_arr[f_im_arr > 0.0]
        im_span = (float(np.min(pos_im)), float(np.max(pos_im))) if pos_im.size > 0 else None
        im_overlaps_rf = bool(im_span is not None and not (im_span[1] < rf_min or im_span[0] > rf_max))
        if im_overlaps_rf:
            issues.append(
                {
                    "severity": "warning",
                    "code": "IMAGE_OVERLAPS_RF",
                    "stage_id": mixer.id,
                    "message": (
                        f"Mixer '{mixer.id}' image band [{im_span[0]/1e6:.1f}, {im_span[1]/1e6:.1f}] MHz "
                        f"overlaps RF band [{rf_min/1e6:.1f}, {rf_max/1e6:.1f}] MHz."
                    ),
                }
            )
        mixer_rows.append(
            {
                "stage_id": mixer.id,
                "stage_name": mixer.name or mixer.id,
                "lo_mode": mixer.lo_mode,
                "lo_side": mixer.lo_side,
                "mixing_mode": mixer.mixing_mode,
                "lo_freq_hz": float(mixer.lo_freq_hz),
                "if_freq_hz": float(mixer.if_freq_hz) if mixer.if_freq_hz is not None else None,
                "input_span_hz": (float(np.min(f_in_arr)), float(np.max(f_in_arr))),
                "lo_span_hz": (float(np.min(lo_arr)), float(np.max(lo_arr))),
                "if_span_hz": (float(np.min(f_if_arr)), float(np.max(f_if_arr))),
                "image_span_hz": im_span,
                "nonpositive_if_count": nonpos_cnt,
                "image_overlaps_rf": im_overlaps_rf,
            }
        )
        freqs_cur = f_if_arr

    # Check SwitchedBank coverage in each segment's local domain
    seg_freqs = rf_arr.copy()
    for seg_idx, seg in enumerate(segments):
        dom_label = "RF" if seg_idx == 0 else f"IF{seg_idx}"
        for st in seg.stages:
            if isinstance(st, SwitchedBank):
                uncovered_sig: list[float] = []
                active_ids: list[str] = []
                for f_val in seg_freqs:
                    fv = float(f_val)
                    covered = any(b.f_low_hz <= fv <= b.f_high_hz for b in st.branches)
                    if not covered:
                        uncovered_sig.append(fv)
                    active_ids.append(st.select_branch_for_freq(fv).branch_id)
                if uncovered_sig:
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "BANK_COVERAGE_GAP",
                            "stage_id": st.id,
                            "message": (
                                f"SwitchedBank '{st.id}' ({dom_label}) has {len(uncovered_sig)} sample(s) "
                                "outside branch passbands."
                            ),
                        }
                    )
                bank_rows.append(
                    {
                        "stage_id": st.id,
                        "domain": dom_label,
                        "active_branches": sorted(set(active_ids)),
                        "uncovered_signal_freqs_hz": uncovered_sig,
                    }
                )
        if seg_idx < len(mixers):
            seg_freqs, _ = map_single_mixer_freqs(seg_freqs, mixers[seg_idx], allow_nonpositive_image=True)

    # ADC Nyquist zone & analog bandwidth summary
    adc_info: dict[str, object] | None = None
    if chain.adc is not None:
        adc = chain.adc
        nyq = 0.5 * float(adc.fs_hz)
        if mixers and any(m.lo_mode == "tuned_if" for m in mixers):
            f_med = float(np.median(freqs_cur))
            if_span = (max(1.0, f_med - half_win), f_med + half_win)
        else:
            if_span = (float(np.min(freqs_cur)), float(np.max(freqs_cur)))

        zones: set[int] = set()
        collisions: list[float] = []
        guard = max(1e6, 0.02 * nyq)
        for f_pt in np.linspace(if_span[0], if_span[1], 17):
            if f_pt <= 0.0:
                continue
            nz = int(math.floor(f_pt / nyq)) + 1
            zones.add(nz)
            # Check proximity to integer multiples of fs/2
            nearest_k = round(f_pt / nyq)
            if nearest_k >= 1 and abs(f_pt - nearest_k * nyq) <= guard:
                collisions.append(float(nearest_k * nyq))
        uniq_collisions = sorted(set(collisions))
        exceeds_bw = bool(if_span[1] > float(adc.f_adc_bw_hz))
        if uniq_collisions:
            issues.append(
                {
                    "severity": "warning",
                    "code": "ADC_NYQUIST_BOUNDARY",
                    "stage_id": adc.id,
                    "message": (
                        f"ADC '{adc.id}' input spans Nyquist boundary near "
                        + ", ".join(f"{c/1e6:.1f} MHz" for c in uniq_collisions)
                        + f" (fs={adc.fs_hz/1e6:.1f} MHz)."
                    ),
                }
            )
        if exceeds_bw:
            issues.append(
                {
                    "severity": "error",
                    "code": "ADC_BW_EXCEEDED",
                    "stage_id": adc.id,
                    "message": (
                        f"ADC '{adc.id}' input {if_span[1]/1e6:.1f} MHz exceeds "
                        f"f_adc_bw_hz={adc.f_adc_bw_hz/1e6:.1f} MHz."
                    ),
                }
            )
        adc_info = {
            "adc_id": adc.id,
            "fs_hz": float(adc.fs_hz),
            "nyquist_hz": nyq,
            "f_adc_bw_hz": float(adc.f_adc_bw_hz),
            "input_span_hz": if_span,
            "nyquist_zones": sorted(zones),
            "nyquist_boundary_collisions_hz": uniq_collisions,
            "exceeds_adc_bw": exceeds_bw,
        }

    return {
        "has_mixers": bool(mixers),
        "rf_span_hz": (rf_min, rf_max),
        "mixers": mixer_rows,
        "switched_banks": bank_rows,
        "adc": adc_info,
        "issues": issues,
    }
