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

import csv
import io
import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.cascade import (
    _adc_analog_bw_mag_sq,
    _conversion_path_transfer,
    _cw_conversion_paths,
    _mixer_ports_and_gain,
    _walk_conversion_paths,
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
    ConservatismConfig,
    Filter,
    Mixer,
    MixerSpurRow,
    MixerSpurTable,
    T_REF_C,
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
    product_sign: Literal["difference", "sum"] | None = None
    local_input_hz: float | None = None
    local_input_power_dbm: float | None = None
    lo_hz: float | None = None
    output_dbm: float | None = None
    evidence_source: str | None = None
    evidence_basis: str | None = None
    evidence_reason: str | None = None
    lower_bound_dbc: float | None = None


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
    mixer_spur_suppression_db: np.ndarray | None = None
    mixer_spur_bound_db: np.ndarray | None = None
    rtbw_hz: float | None = None
    blocker_tone: tuple[float, float] | None = None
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



def parse_mixer_spur_csv(text: str) -> list[MixerSpurRow]:
    """Read order, suppression and optional exact or bounded frequency coordinates."""
    reader = csv.DictReader(io.StringIO(text.strip().lstrip("\ufeff")))
    required = {"rf_order", "lo_order", "suppression_db"}
    axes = ("rf", "lo", "output")
    fields = required | {"sign"} | {
        f"{axis}{suffix}_hz" for axis in axes for suffix in ("", "_min", "_max")
    }
    if reader.fieldnames is None or not required <= set(reader.fieldnames):
        raise ValueError("CSV must include rf_order, lo_order and suppression_db columns.")
    if len(set(reader.fieldnames)) != len(reader.fieldnames) or set(reader.fieldnames) - fields:
        raise ValueError("CSV contains unknown or duplicate column names.")
    rows = []
    for line, record in enumerate(reader, start=2):
        try:
            if None in record or any(value is None for value in record.values()):
                raise ValueError("Wrong number of columns.")
            if not record["suppression_db"].strip():
                continue
            spans = {}
            for axis in axes:
                point = record.get(f"{axis}_hz", "").strip()
                lo = record.get(f"{axis}_min_hz", "").strip()
                hi = record.get(f"{axis}_max_hz", "").strip()
                if (lo or hi) and (not lo or not hi or point):
                    raise ValueError(f"Use one {axis} frequency or a complete pair of bounds.")
                if point or lo:
                    spans[f"{axis}_span_hz"] = (float(point or lo), float(point or hi))
            rows.append(MixerSpurRow(
                rf_order=int(record["rf_order"]), lo_order=int(record["lo_order"]),
                suppression_db=float(record["suppression_db"]),
                sign=record.get("sign", "").strip() or "either", **spans,
            ))
        except ValueError as exc:
            raise ValueError(f"Spur CSV line {line}: {exc}") from exc
    if not rows:
        raise ValueError("No characterized spur rows were supplied.")
    return rows


def _in_spur_scope(value: float, span: tuple[float, float] | None) -> bool:
    return span is None or span[0] - 1e-6 <= value <= span[1] + 1e-6


def _interpolate_spur_rf(
    table: MixerSpurTable, m: int, n: int, sign: str, rf_hz: float, lo_hz: float, output_hz: float,
) -> float | None:
    """Interpolate a measured sweep along its characterized LO and IF trajectory."""
    if table.interpolation != "linear_rf" or table.origin != "evb_measured" or table.basis != "measurement":
        return None
    knots: dict[float, list[tuple[float, float, float]]] = {}
    for row in table.rows:
        if (row.rf_order, row.lo_order, row.sign) != (m, n, sign):
            continue
        f, lo, out = row.rf_span_hz, row.lo_span_hz, row.output_span_hz
        if f and lo and out and f[0] == f[1] and lo[0] == lo[1] and out[0] == out[1]:
            knots.setdefault(f[0], []).append((lo[0], out[0], row.suppression_db))
    if len(knots) < 2:
        return None
    freqs = sorted(knots)
    index = int(np.searchsorted(freqs, rf_hz))
    if index == 0 or index == len(freqs):
        return None
    left, right = freqs[index - 1:index + 1]
    if len(knots[left]) != 1 or len(knots[right]) != 1:
        return None
    weight = (rf_hz - left) / (right - left)
    lo_left, out_left, dbc_left = knots[left][0]
    lo_right, out_right, dbc_right = knots[right][0]
    if not (
        math.isclose(lo_hz, (1 - weight) * lo_left + weight * lo_right, rel_tol=0.0, abs_tol=1.0)
        and math.isclose(output_hz, (1 - weight) * out_left + weight * out_right, rel_tol=0.0, abs_tol=1.0)
    ):
        return None
    # Suppression is minus the log of the power ratio.
    power_ratio = (1 - weight) * 10.0 ** (-dbc_left / 10.0) + weight * 10.0 ** (-dbc_right / 10.0)
    return -10.0 * math.log10(max(1e-300, power_ratio))


def _mixer_spur_level(
    mixer: Mixer, m: int, n: int, sign: str,
    local_hz: float, lo_hz: float, output_hz: float,
    delivered_dbm: float, s11: complex, temp_c: float,
) -> tuple[float, str | None, str, str | None, float | None]:
    available_50 = delivered_dbm - 10.0 * math.log10(max(1.0 - abs(s11)**2, 1e-30))
    candidates = []
    for table in mixer.spur_tables or ():
        drive = delivered_dbm if table.rf_power_basis == "delivered" else available_50
        drive_span = table.rf_power_span_dbm or (table.reference_rf_dbm, table.reference_rf_dbm)
        if (
            table.reference_plane != "mixer_output"
            or not _in_spur_scope(drive, drive_span)
            or not _in_spur_scope(mixer.lo_drive_nom_dbm, table.lo_drive_span_dbm)
            or not _in_spur_scope(temp_c, table.temp_span_c)
        ):
            continue
        applicable = False
        for row in table.rows:
            if (
                (row.rf_order, row.lo_order) != (m, n) or row.sign not in (sign, "either")
                or not _in_spur_scope(local_hz, row.rf_span_hz)
                or not _in_spur_scope(lo_hz, row.lo_span_hz)
                or not _in_spur_scope(output_hz, row.output_span_hz)
            ):
                continue
            applicable = True
            value = row.suppression_db + (m - 1) * (table.reference_rf_dbm - drive)
            bounded = (
                table.origin != "estimated" and row.rf_span_hz is not None
                and table.lo_drive_span_dbm is not None and table.temp_span_c is not None
                and (table.basis == "lower_bound" or (
                    table.basis == "measurement" and table.origin == "evb_measured" and table.uncertainty_db is not None
                ))
            )
            bound = value - (table.uncertainty_db or 0.0) if bounded else None
            basis = "estimated" if table.origin == "estimated" else table.basis
            candidates.append((value, table.source_ref, basis, bound))
        if not applicable:
            interpolated = _interpolate_spur_rf(table, m, n, sign, local_hz, lo_hz, output_hz)
            if interpolated is not None:
                value = interpolated + (m - 1) * (table.reference_rf_dbm - drive)
                candidates.append((value, table.source_ref, "interpolated_measurement", None))
    if candidates:
        value, source, basis, bound = min(candidates, key=lambda item: (item[2] == "estimated", item[0]))
        return value, source, basis, (None if bound is not None else "No applicable suppression bound."), bound
    if mixer.spur_table_dbc and (m, n) in mixer.spur_table_dbc:
        value = mixer.spur_table_dbc[(m, n)] + (m - 1) * (mixer.spur_ref_rf_dbm - available_50)
        return value, None, "legacy_table", "Legacy entry has no verified condition or provenance.", None
    value = _default_spur_rejection_dbc(m, n) + (m - 1) * (-10.0 - available_50)
    return value, None, "estimated", "No applicable characterized product row.", None


def analyze_spurs(
    chain: Chain,
    freqs_rf_hz: Sequence[float] | np.ndarray,
    *,
    p_rf_dbm: float = -30.0,
    max_order: int = 9,
    temp_c: float | None = None,
    blocker_tone: tuple[float, float] | None = None,
    conservatism: ConservatismConfig | None = None,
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
    if blocker_tone is not None and (
        not all(math.isfinite(value) for value in blocker_tone) or blocker_tone[0] <= 0.0
    ):
        raise ValueError("Spur blocker needs a positive frequency and finite input power.")
    freqs_rf = np.asarray(freqs_rf_hz, dtype=float)
    evaluated_temp = float(temp_c) if temp_c is not None else T_REF_C
    if temp_c is None and conservatism is not None:
        evaluated_temp = {
            "min": conservatism.temp_min_c, "max": conservatism.temp_max_c,
        }.get(conservatism.temp_corner, conservatism.temp_nom_c)
    temp_c = evaluated_temp
    res = evaluate_cascade(
        chain, freqs_rf, p_avail_s_dbm=p_rf_dbm, temp_c=temp_c, conservatism=conservatism,
    )
    warnings: list[AuditWarning] = list(res.warnings)

    segments, mixers, mixer_indices = split_domain_segments(chain)
    n_mix = len(mixers)
    n_freq = freqs_rf.size
    half_rtbw = 0.5 * chain.rtbw_hz

    spurs: list[SpurProduct] = []
    image_rej_db = np.full((n_freq,), np.inf, dtype=float)
    half_if_rej_db = np.full((n_freq,), np.inf, dtype=float)
    mixer_spur_rejection = np.full((n_freq,), np.inf, dtype=float)
    mixer_spur_bound = np.full((n_freq,), np.inf, dtype=float)
    coincident_amplitudes: dict[tuple[int, float], float] = {}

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
        if not m1.spur_table_dbc and not m1.spur_tables:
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
        f_if1, _ = map_single_mixer_freqs(freqs_rf, m1)
        lo2_freqs = resolve_mixer_lo_freqs_hz(f_if1, mixers[1]) if n_mix == 2 else None
        lo_vectors = [lo1_freqs] + ([lo2_freqs] if lo2_freqs is not None else [])
        desired_axes = [freqs_rf, f_if1] + ([res.freqs_if_hz] if n_mix == 2 else [])
        strongest_image = np.zeros(freqs_rf.shape)
        image_paths = []
        for image_flags, axes in _walk_conversion_paths(res.freqs_if_hz, mixers, lo_vectors):
            if not any(image_flags):
                continue
            path_gt, _, path_warnings = _conversion_path_transfer(
                chain, axes, image_flags, lock_freqs=desired_axes, temp_c=temp_c, conservatism=conservatism,
            )
            warnings.extend(path_warnings)
            image_paths.append((axes[0], path_gt))
        for rf_image, gain in image_paths:
            amplitudes = sum(
                np.where(np.isclose(rf_image, other_rf, rtol=0.0, atol=1e-6), np.sqrt(other_gain), 0.0)
                for other_rf, other_gain in image_paths
            )
            strongest_image = np.maximum(strongest_image, np.where(rf_image > 0.0, amplitudes**2, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            image_rej_db = 10.0 * np.log10(res.g_t_tot / strongest_image)

        # The conventional half-IF source is on the wanted side of the LO.
        half_if_estimated = False
        if m1.mixing_mode == "diff":
            f_half_if = (lo1_freqs - 0.5 * f_if1) if m1.lo_side == "high" else (lo1_freqs + 0.5 * f_if1)
            front = Chain(stages=chain.stages[:m1_idx], antenna=chain.antenna)
            s11, _, _ = _mixer_ports_and_gain(m1, temp_c)
            gain_hif, _, input_warnings = _conversion_path_transfer(
                front, [f_half_if], (), lock_freqs=[freqs_rf], temp_c=temp_c,
                conservatism=conservatism, final_gamma_l=s11,
            )
            warnings.extend(input_warnings)
            half_if_rej_db[np.isnan(gain_hif)] = np.nan
            for idx in np.flatnonzero((gain_hif > 0.0) & np.isfinite(gain_hif)):
                drive = p_rf_dbm + 10.0 * math.log10(gain_hif[idx])
                value, _, basis, _, _ = _mixer_spur_level(
                    m1, 2, 2, "difference", f_half_if[idx], lo1_freqs[idx], f_if1[idx], drive, s11, evaluated_temp,
                )
                half_if_estimated |= basis == "estimated"
                half_if_rej_db[idx] = value + p_in_m1_dbm[idx] - drive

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
                conservatism=conservatism,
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


        # Generate products at either mixer, then propagate the remaining path.
        for k, (mix, stage_index) in enumerate(zip(mixers, mixer_indices, strict=True)):
            downstream = Chain(stages=chain.stages[stage_index + 1:], adc=chain.adc)
            order_pairs = {(m, n) for m in range(1, max_order + 1) for n in range(max_order + 1 - m)}
            order_pairs.update(
                (row.rf_order, row.lo_order) for table in mix.spur_tables or () for row in table.rows
            )
            order_pairs.update((m, n) for m, n in (mix.spur_table_dbc or {}) if 0 < m + n <= max_order)
            s11_nom, s22, s21_sq = _mixer_ports_and_gain(mix, temp_c)
            upstream = Chain(stages=chain.stages[:stage_index], antenna=chain.antenna)
            # Refer the table's fundamental to available mixer output power.
            g_conversion_del_to_available = s21_sq / ((1.0 - abs(s11_nom)**2) * (1.0 - abs(s22)**2))
            for f_idx, f_rf in enumerate(freqs_rf):
                lo_hz = float(lo_vectors[k][f_idx])
                f_des = float(res.freqs_if_hz[f_idx])
                f_my_if = float(desired_axes[k + 1][f_idx])
                locks = [np.array([float(axis[f_idx])]) for axis in desired_axes[k + 1:]]
                rest = [
                    m.model_copy(update={"lo_mode": "fixed_lo", "lo_freq_hz": float(lo_vectors[j][f_idx])})
                    for j, m in enumerate(mixers) if j > k
                ]
                folded_desired = _fold_to_nyquist1(f_des, chain.adc.fs_hz) if chain.adc is not None else f_des
                cached: dict[tuple[tuple[bool, ...], tuple[float, ...]], tuple[float, bool]] = {}

                def downstream_transfer(images, axes):
                    key = (images, tuple(float(axis[0]) for axis in axes))
                    if key not in cached:
                        gt, _, path_warnings = _conversion_path_transfer(
                            downstream, axes, images, lock_freqs=locks, temp_c=temp_c,
                            initial_gamma=s22, initial_z0=mix.if_z0_ohm, conservatism=conservatism,
                        )
                        warnings.extend(path_warnings)
                        response = float(gt[0])
                        if chain.adc is not None:
                            response *= float(_adc_analog_bw_mag_sq(chain.adc, axes[-1])[0])
                        covered = np.isfinite(response) and not any(
                            w.code in ("OOB_SPARAM_EXTRAPOLATED", "OSCILLATION_HAZARD") for w in path_warnings
                        )
                        cached[key] = (response, covered)
                    return cached[key]

                desired_gain, desired_covered = downstream_transfer((False,) * len(rest), locks)
                desired_drive = float(res.p_del_stage_dbm[stage_index, f_idx])
                wanted_covered = res.gain_extrapolated_mask is None or not res.gain_extrapolated_mask[f_idx]
                stimulus_inputs = [(float(desired_axes[k][f_idx]), desired_drive, wanted_covered)]
                if blocker_tone is not None:
                    stimulus_inputs = []
                    parked_upstream = [
                        m.model_copy(update={"lo_mode": "fixed_lo", "lo_freq_hz": float(lo_vectors[j][f_idx])})
                        for j, m in enumerate(mixers[:k])
                    ]
                    upstream_locks = [np.array([float(axis[f_idx])]) for axis in desired_axes[:k + 1]]
                    for prior_images, prior_axes in _cw_conversion_paths(blocker_tone[0], parked_upstream):
                        gt, _, input_warnings = _conversion_path_transfer(
                            upstream, prior_axes, prior_images, lock_freqs=upstream_locks,
                            temp_c=temp_c, conservatism=conservatism, final_gamma_l=s11_nom,
                        )
                        warnings.extend(input_warnings)
                        if not math.isfinite(float(gt[0])):
                            mixer_spur_bound[f_idx] = np.nan
                            continue
                        if gt[0] <= 0.0:
                            continue
                        coverage = not any(w.code == "OOB_SPARAM_EXTRAPOLATED" for w in input_warnings)
                        stimulus_inputs.append((
                            float(prior_axes[-1][0]), blocker_tone[1] + 10.0 * math.log10(float(gt[0])), coverage,
                        ))
                for local_hz, drive, input_covered in stimulus_inputs:
                    p1db = mix.p1db_dbm
                    available_50 = drive - 10.0 * math.log10(max(1.0 - abs(s11_nom)**2, 1e-30))
                    nonlinear = p1db is None or not math.isfinite(available_50) or available_50 > p1db - 10.0
                    # The transfer ratio is relative to the wanted carrier. A blocker has
                    # an independent input power and therefore a different fundamental reference.
                    carrier_delta_db = 0.0
                    if blocker_tone is not None:
                        wanted = float(res.p_del_load_dbm[f_idx])
                        if chain.adc is not None:
                            wanted += 10.0 * math.log10(max(1e-300, float(_adc_analog_bw_mag_sq(chain.adc, np.array([f_des]))[0])))
                        if not math.isfinite(wanted) or desired_gain <= 0.0:
                            mixer_spur_bound[f_idx] = np.nan
                            continue
                        carrier_delta_db = wanted - drive - 10.0 * math.log10(g_conversion_del_to_available * desired_gain)
                    for m, n in sorted(order_pairs):
                        for sign in (("difference", "sum") if m and n else ("sum",)):
                            generated = abs(m * local_hz + (-1 if sign == "difference" else 1) * n * lo_hz)
                            if generated <= 0.0:
                                continue
                            if blocker_tone is None and (m, n) == (1, 1) and (
                                sign == ("sum" if mix.mixing_mode == "sum" else "difference")
                            ):
                                continue
                            for images, axes in _cw_conversion_paths(generated, rest):
                                f_final = float(axes[-1][0])
                                folded = _fold_to_nyquist1(f_final, chain.adc.fs_hz) if chain.adc is not None else f_final
                                in_band = abs(folded - folded_desired) <= half_rtbw
                                if not in_band and abs(generated - f_my_if) > 2.0 * half_rtbw:
                                    continue
                                fundamental_sign = "sum" if mix.mixing_mode == "sum" else "difference"
                                if blocker_tone is not None and (m, n) == (1, 1) and sign == fundamental_sign:
                                    if k > 0:
                                        continue
                                    is_image = mix.mixing_mode == "diff" and (
                                        (local_hz < lo_hz) if mix.lo_side == "low" else (local_hz > lo_hz)
                                    )
                                    suppression = mix.r_irm_db if is_image else 0.0
                                    source, basis, reason, bound = None, "modeled_conversion", None, None
                                else:
                                    suppression, source, basis, reason, bound = _mixer_spur_level(
                                        mix, m, n, sign, local_hz, lo_hz, generated, drive, s11_nom, evaluated_temp,
                                    )
                                limits_mixer_spur = m > 0 and basis != "modeled_conversion"
                                product_gain, covered = downstream_transfer(images, axes)
                                if not np.isfinite(product_gain) or not np.isfinite(desired_gain) or desired_gain <= 0.0:
                                    if in_band and limits_mixer_spur:
                                        mixer_spur_bound[f_idx] = np.nan
                                    continue
                                downstream_rejection = 10.0 * math.log10(desired_gain / max(product_gain, 1e-300))
                                rejection = suppression + downstream_rejection + carrier_delta_db
                                propagation_covered = covered and desired_covered and input_covered and wanted_covered
                                if not propagation_covered or nonlinear:
                                    reason = "Propagation evidence unavailable." if not propagation_covered else "Small-signal drive applicability unavailable."
                                    bound = None
                                bound_dbc = None if bound is None else bound + downstream_rejection + carrier_delta_db
                                if in_band and limits_mixer_spur:
                                    mixer_spur_rejection[f_idx] = min(mixer_spur_rejection[f_idx], rejection)
                                    if bound_dbc is None:
                                        mixer_spur_bound[f_idx] = np.nan
                                    else:
                                        # Coincident deterministic products can add in phase.
                                        folded_key = (f_idx, round(folded, 6))
                                        amplitude = 10.0 ** (-bound_dbc / 20.0)
                                        coincident_amplitudes[folded_key] = coincident_amplitudes.get(folded_key, 0.0) + amplitude
                                output_dbm = float(res.p_del_load_dbm[f_idx]) - rejection
                                if chain.adc is not None:
                                    output_dbm += 10.0 * math.log10(max(1e-300, float(_adc_analog_bw_mag_sq(
                                        chain.adc, np.array([f_des]),
                                    )[0])))
                                spurs.append(SpurProduct(
                                    source_id=mix.id, category="mixer_re_mix" if rest else "mixer_mn",
                                    is_fixed_spur=m == 0, m_order=m, n_order=n, rf_freq_hz=float(f_rf),
                                    spur_if_freq_hz=f_final, spur_folded_hz=folded, rejection_dbc=rejection,
                                    in_rtbw=in_band, unreliable_nonlinear=nonlinear, estimated_table=basis == "estimated",
                                    product_sign=sign, local_input_hz=local_hz, local_input_power_dbm=drive,
                                    lo_hz=lo_hz, output_dbm=output_dbm if np.isfinite(output_dbm) else None,
                                    evidence_source=source, evidence_basis=basis, evidence_reason=reason,
                                    lower_bound_dbc=bound_dbc,
                                ))

        for (f_idx, _), amplitude in coincident_amplitudes.items():
            if not np.isnan(mixer_spur_bound[f_idx]):
                mixer_spur_bound[f_idx] = min(mixer_spur_bound[f_idx], -20.0 * math.log10(max(amplitude, 1e-300)))

        for mix in mixers:
            missing_data = (mix is m1 and half_if_estimated) or any(
                s.source_id == mix.id and s.estimated_table for s in spurs
            )
            if missing_data and not any(
                w.code == "SPUR_TABLE_ESTIMATED" and w.stage_id == mix.id for w in warnings
            ):
                warnings.append(AuditWarning(
                    code="SPUR_TABLE_ESTIMATED", severity=WarningSeverity.INFO, stage_id=mix.id,
                    message="Some modeled spur products lack applicable characterized rows.",
                ))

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
        mixer_spur_suppression_db=mixer_spur_rejection,
        mixer_spur_bound_db=mixer_spur_bound,
        rtbw_hz=chain.rtbw_hz,
        blocker_tone=blocker_tone,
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
    is_tuned_if = m1.lo_mode == "tuned_if"
    for if_hz in candidate_if1_hz:
        if if_hz <= 0.0:
            continue
        for side in lo_sides:
            if is_tuned_if:
                if side == "low" and np.any(freqs_rf - if_hz <= 0.0):
                    continue
                lo1 = f_mid + if_hz if side == "high" else f_mid - if_hz
                if lo1 <= 0.0:
                    continue
                m1_new = m1.model_copy(
                    update={"if_freq_hz": float(if_hz), "lo_freq_hz": float(lo1), "lo_side": side}
                )
            else:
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

    # Check SwitchedBank and Filter coverage in each segment's local domain
    seg_freqs = rf_arr.copy()
    for seg_idx, seg in enumerate(segments):
        dom_label = "RF" if seg_idx == 0 else f"IF{seg_idx}"
        for st in seg.stages:
            if getattr(st, "bypassed", False):
                continue
            if isinstance(st, Filter) and seg_freqs.size > 0:
                f_lo_flt = st.f_low_hz
                f_hi_flt = st.f_high_hz
                disjoint = False
                if f_lo_flt is not None and f_hi_flt is not None:
                    disjoint = bool(np.all((seg_freqs < f_lo_flt) | (seg_freqs > f_hi_flt)))
                    flt_span = f"[{f_lo_flt / 1e6:.1f}, {f_hi_flt / 1e6:.1f}] MHz"
                elif f_hi_flt is not None:
                    disjoint = bool(np.all(seg_freqs > f_hi_flt))
                    flt_span = f"<= {f_hi_flt / 1e6:.1f} MHz"
                elif f_lo_flt is not None:
                    disjoint = bool(np.all(seg_freqs < f_lo_flt))
                    flt_span = f">= {f_lo_flt / 1e6:.1f} MHz"
                else:
                    flt_span = ""
                if disjoint:
                    s_lo = float(np.min(seg_freqs)) / 1e6
                    s_hi = float(np.max(seg_freqs)) / 1e6
                    sig_txt = f"{s_lo:.1f} MHz" if abs(s_hi - s_lo) < 1e-6 else f"[{s_lo:.1f}, {s_hi:.1f}] MHz"
                    issues.append(
                        {
                            "severity": "warning",
                            "code": "FILTER_PASSBAND_DOMAIN_MISMATCH",
                            "stage_id": st.id,
                            "message": (
                                f"Filter '{st.id}' passband ({flt_span}) does not cover "
                                f"local {dom_label} signal ({sig_txt}); retune filter or mixer IF."
                            ),
                        }
                    )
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
