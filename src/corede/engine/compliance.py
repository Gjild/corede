"""Unified requirement, condition, coverage, and extrapolation compliance evaluator.

Shared across the headless Python API, PDR/CDR HTML proof reports, and NiceGUI workbench.
Guarantees:
- Every requirement is bound explicitly to its evaluated conditions (RBW, SNR, temperature
  corners, frequency coverage, and model data span).
- Condition mismatches (e.g., chain evaluated at 1 kHz / 10 dB SNR vs. spec requiring
  100 kHz / 20 dB SNR) are never silently awarded PASS: they are either re-evaluated at
  spec conditions (when ``enforce_spec_conditions=True``) or marked
  ``UNEVALUATED_CONDITION_MISMATCH``.
- Out-of-coverage S-parameter/table extrapolation and partial frequency/temperature
  coverage propagate directly into each compliance row (never unconditional ``PASS``).
- Every supplied requirement on ``RequirementSpec`` produces an explicit row (including
  ``UNEVALUATED`` when prerequisite analyses were not run), and unknown override metric
  keys (e.g. ``NF_IIEE``) raise ``ValueError`` immediately.

Zero NiceGUI imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.budget import (
    SupplyRailRollup,
    compute_supply_rail_rollup,
    field_strength_to_available_mds_dbm,
)
from corede.engine.cascade import CascadeResult, LPIAuditResult, evaluate_cascade, split_domain_segments
from corede.engine.models import AuditWarning, Chain, ConservatismConfig, RequirementSpec, WarningSeverity
from corede.engine.montecarlo import MonteCarloResult
from corede.engine.spurs import SpurPlanResult


class ComplianceStatus(str, Enum):
    """Explicit compliance verdict carrying condition, coverage, and evidence status."""

    PASS = "PASS"
    FAIL = "FAIL"
    PROVISIONAL_EXTRAPOLATED = "PROVISIONAL_EXTRAPOLATED"
    PROVISIONAL_PARTIAL_COVERAGE = "PROVISIONAL_PARTIAL_COVERAGE"
    UNEVALUATED_CONDITION_MISMATCH = "UNEVALUATED_CONDITION_MISMATCH"
    UNEVALUATED = "UNEVALUATED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INVALID = "INVALID"


@dataclass(frozen=True)
class ComplianceMetricSpec:
    """Canonical definition of a supported compliance metric."""

    metric: str
    direction: Literal["max", "min"]  # "max" => val <= limit; "min" => val >= limit
    unit: str
    margin_unit: str
    mc_metric: str | None = None
    requires_rbw: bool = False
    requires_snr: bool = False
    temperature_sensitive: bool = True


SUPPORTED_COMPLIANCE_METRICS: dict[str, ComplianceMetricSpec] = {
    "NF_IEEE": ComplianceMetricSpec("NF_IEEE", "max", "dB", "dB", mc_metric="NF_IEEE"),
    "T_sys": ComplianceMetricSpec("T_sys", "max", "K", "K", mc_metric="T_sys"),
    "G_T": ComplianceMetricSpec("G_T", "min", "dB", "dB", mc_metric="G_T"),
    "MDS": ComplianceMetricSpec(
        "MDS", "max", "dBm", "dB", mc_metric="MDS", requires_rbw=True, requires_snr=True
    ),
    "FIELD_SENSITIVITY": ComplianceMetricSpec(
        "FIELD_SENSITIVITY", "max", "dBm", "dB", mc_metric="MDS", requires_rbw=True, requires_snr=True
    ),
    "IIP3": ComplianceMetricSpec("IIP3", "min", "dBm", "dB", mc_metric="IIP3"),
    "IIP2": ComplianceMetricSpec("IIP2", "min", "dBm", "dB", mc_metric="IIP2"),
    "SFDR3": ComplianceMetricSpec("SFDR3", "min", "dB", "dB", mc_metric="SFDR3", requires_rbw=True),
    "SFDR2": ComplianceMetricSpec("SFDR2", "min", "dB", "dB", mc_metric=None, requires_rbw=True),
    "P1dB_margin": ComplianceMetricSpec("P1dB_margin", "min", "dB", "dB", mc_metric="P1dB_margin"),
    "FIXED_SPUR_SFDR": ComplianceMetricSpec("FIXED_SPUR_SFDR", "min", "dB", "dB", mc_metric=None),
    "IMAGE_REJECTION": ComplianceMetricSpec("IMAGE_REJECTION", "min", "dB", "dB", mc_metric=None),
    "MAX_LPI": ComplianceMetricSpec("MAX_LPI", "max", "dBm", "dB", mc_metric=None),
    "MAX_DC_POWER": ComplianceMetricSpec(
        "MAX_DC_POWER", "max", "W", "W", mc_metric=None, temperature_sensitive=False
    ),
    "ELINT_MDS": ComplianceMetricSpec("ELINT_MDS", "max", "dBm", "dB", mc_metric=None),
    "GROUP_DELAY_RIPPLE": ComplianceMetricSpec("GROUP_DELAY_RIPPLE", "max", "ns", "ns", mc_metric=None),
}


def validate_spec_limits(spec_limits: dict[str, float] | None) -> dict[str, float]:
    """Validate metric names in ``spec_limits`` strictly against ``SUPPORTED_COMPLIANCE_METRICS``."""
    if not spec_limits:
        return {}
    out: dict[str, float] = {}
    unknown = [str(k) for k in spec_limits if str(k) not in SUPPORTED_COMPLIANCE_METRICS]
    if unknown:
        valid = ", ".join(sorted(SUPPORTED_COMPLIANCE_METRICS.keys()))
        raise ValueError(
            f"Unknown compliance metric name(s) in spec_limits: {unknown}. "
            f"Supported metrics: {valid}."
        )
    for k, v in spec_limits.items():
        val = float(v)
        if not math.isfinite(val):
            raise ValueError(f"Compliance limit for '{k}' must be finite, got {v!r}.")
        out[str(k)] = val
    return out


def resolve_mc_spec_limits(
    spec: RequirementSpec | None,
    spec_limits: dict[str, float] | None = None,
) -> dict[str, float]:
    """Resolve validated MC-trackable numeric limits from ``RequirementSpec`` + overrides."""
    validated_ov = validate_spec_limits(spec_limits)
    eff: dict[str, float] = {}
    if spec is not None:
        if spec.target_mds_dbm is not None:
            eff["MDS"] = float(spec.target_mds_dbm)
        eff["SFDR3"] = float(spec.sfdr3_db)
    for k, v in validated_ov.items():
        if SUPPORTED_COMPLIANCE_METRICS[k].mc_metric is not None:
            eff[k] = v
    return eff


def align_chain_to_spec(chain: Chain, spec: RequirementSpec) -> Chain:
    """Return a copy of ``chain`` whose RBW, RTBW, and SNR match ``RequirementSpec``."""
    return chain.model_copy(
        update={
            "rbw_hz": float(spec.rbw_hz),
            "rtbw_hz": float(spec.rtbw_hz),
            "snr_min_db": float(spec.ref_snr_db),
        }
    )


class ComplianceRow(BaseModel):
    """Single requirement evaluation row carrying conditions, coverage, evidence, and yield."""

    metric: str
    operator: Literal["<=", ">="]
    limit: float | None = None
    unit: str
    margin_unit: str
    nominal_value: float | None = None
    worst_3sigma: float | None = None
    nominal_margin: float | None = None
    yield_pct: float | None = None
    status: ComplianceStatus
    evaluated_conditions: str
    required_conditions: str
    evidence_status: str
    extrapolated: bool = False
    partial_freq_coverage: bool = False
    partial_temp_coverage: bool = False
    condition_mismatch: bool = False
    note: str | None = None


class ComplianceResult(BaseModel):
    """Complete typed compliance audit shared across headless API, reports, and NiceGUI."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    rows: list[ComplianceRow] = Field(default_factory=list)
    overall_status: ComplianceStatus = ComplianceStatus.UNEVALUATED
    extrapolated: bool = False
    extrapolated_stages: dict[str, tuple[float, float]] = Field(default_factory=dict)
    freq_coverage_full: bool = True
    temp_coverage_full: bool = True
    evaluated_freq_span_hz: tuple[float, float]
    required_freq_span_hz: tuple[float, float] | None = None
    evaluated_temp_corners_c: tuple[float, ...]
    required_temp_span_c: tuple[float, float] | None = None
    condition_mismatches: list[str] = Field(default_factory=list)
    warnings: list[AuditWarning] = Field(default_factory=list)

    def row_by_metric(self, metric: str) -> ComplianceRow | None:
        """Return the compliance row for ``metric`` if present."""
        return next((r for r in self.rows if r.metric == metric), None)


def _format_temps(temps: tuple[float, ...]) -> str:
    if len(temps) == 1:
        return f"{temps[0]:+.0f}C"
    return "/".join(f"{t:+.0f}C" for t in temps)


def _compute_mc_yield(
    mc: MonteCarloResult | None,
    mc_metric: str | None,
    limit: float,
    direction: Literal["max", "min"],
) -> tuple[float | None, float | None]:
    """Return (yield_pct, worst_3sigma) from MonteCarloResult if available and matching."""
    if mc is None or mc_metric is None:
        return None, None
    dist = mc.distributions.get(mc_metric)
    if dist is None:
        return None, None
    worst_3sig = float(dist.plus_3sigma if direction == "max" else dist.minus_3sigma)
    if (
        dist.yield_pct is not None
        and dist.spec_limit is not None
        and math.isclose(dist.spec_limit, limit, rel_tol=1e-9, abs_tol=1e-9)
    ):
        return float(dist.yield_pct), worst_3sig
    if dist.samples is not None and dist.samples.size > 0:
        s = np.asarray(dist.samples, dtype=float)
        finite = np.isfinite(s)
        ok = finite & ((s <= limit) if direction == "max" else (s >= limit))
        return float(np.mean(ok) * 100.0), worst_3sig
    return None, worst_3sig


def evaluate_compliance(
    chain: Chain,
    freqs_hz: np.ndarray,
    *,
    spec: RequirementSpec | None = None,
    spec_limits: dict[str, float] | None = None,
    cascade_result: CascadeResult | None = None,
    mc_result: MonteCarloResult | None = None,
    rail_rollup: SupplyRailRollup | None = None,
    spur_result: SpurPlanResult | None = None,
    lpi_result: LPIAuditResult | None = None,
    conservatism: ConservatismConfig | None = None,
    temp_c: float | None = None,
    max_blocker_dbm: float = -30.0,
    enforce_spec_conditions: bool = False,
) -> ComplianceResult:
    """Evaluate unified compliance across all requirements with explicit condition/coverage binding."""
    freqs = np.asarray(freqs_hz, dtype=float)
    validated_overrides = validate_spec_limits(spec_limits)

    eval_chain = align_chain_to_spec(chain, spec) if (enforce_spec_conditions and spec is not None) else chain
    if cascade_result is not None and not enforce_spec_conditions:
        casc = cascade_result
    else:
        cfg = conservatism
        lin_mode = cfg.linearity_mode if cfg is not None else "coherent"
        casc = evaluate_cascade(
            eval_chain,
            freqs,
            p_avail_s_dbm=max_blocker_dbm,
            linearity_mode=lin_mode,
            temp_c=temp_c,
            pulse_width_s=spec.pulse_width_s if (spec is not None and spec.is_pulsed_elint) else None,
            pd=(spec.pd or 0.9) if spec is not None else 0.9,
            pfa=(spec.pfa or 1e-6) if spec is not None else 1e-6,
            n_pulses=(spec.n_pulses or 1) if spec is not None else 1,
            conservatism=cfg,
        )

    rollup = rail_rollup or compute_supply_rail_rollup(eval_chain)
    has_osc = bool(np.any(casc.oscillation_hazard_mask))
    extrap_mask = casc.extrapolated_mask
    extrapolated = bool(
        (extrap_mask is not None and np.any(extrap_mask))
        or bool(casc.extrapolated_stages)
        or any(w.code in ("OOB_SPARAM_EXTRAPOLATED", "OOB_TABLE_EXTRAPOLATED") for w in casc.warnings)
    )
    extrap_stages = dict(casc.extrapolated_stages)

    eval_f_span = (float(np.min(freqs)), float(np.max(freqs)))
    eval_temps = tuple(float(t) for t in casc.evaluated_temp_corners_c)

    req_f_span: tuple[float, float] | None = None
    req_t_span: tuple[float, float] | None = None
    freq_cov_full = True
    temp_cov_full = True
    condition_mismatches: list[str] = []
    warnings: list[AuditWarning] = []

    rbw_mismatch = False
    snr_mismatch = False
    if spec is not None:
        req_f_span = (float(spec.f_min_hz), float(spec.f_max_hz))
        req_t_span = (float(spec.temp_min_c), float(spec.temp_max_c))
        freq_cov_full = bool(
            eval_f_span[0] <= spec.f_min_hz * (1.0 + 1e-6)
            and eval_f_span[1] >= spec.f_max_hz * (1.0 - 1e-6)
        )
        temp_cov_full = bool(
            min(eval_temps) <= spec.temp_min_c + 1e-6 and max(eval_temps) >= spec.temp_max_c - 1e-6
        )
        rbw_mismatch = not math.isclose(casc.rbw_hz, spec.rbw_hz, rel_tol=1e-9, abs_tol=1e-9)
        snr_mismatch = not math.isclose(casc.snr_min_db, spec.ref_snr_db, rel_tol=1e-9, abs_tol=1e-9)
        if rbw_mismatch or snr_mismatch:
            msg = (
                f"Evaluated chain conditions (RBW={casc.rbw_hz/1e3:.3g} kHz, SNR={casc.snr_min_db:.2f} dB) "
                f"disagree with RequirementSpec (RBW={spec.rbw_hz/1e3:.3g} kHz, SNR={spec.ref_snr_db:.2f} dB)."
            )
            condition_mismatches.append(msg)
            warnings.append(
                AuditWarning(
                    code="COMPLIANCE_CONDITION_MISMATCH",
                    severity=WarningSeverity.WARNING,
                    message=msg,
                    details={
                        "evaluated_rbw_hz": casc.rbw_hz,
                        "required_rbw_hz": spec.rbw_hz,
                        "evaluated_snr_db": casc.snr_min_db,
                        "required_snr_db": spec.ref_snr_db,
                    },
                )
            )
        if not freq_cov_full:
            warnings.append(
                AuditWarning(
                    code="COMPLIANCE_PARTIAL_FREQ_COVERAGE",
                    severity=WarningSeverity.WARNING,
                    message=(
                        f"Evaluated grid [{eval_f_span[0]/1e6:.2f}, {eval_f_span[1]/1e6:.2f}] MHz "
                        f"does not cover RequirementSpec [{spec.f_min_hz/1e6:.2f}, {spec.f_max_hz/1e6:.2f}] MHz."
                    ),
                )
            )
        if not temp_cov_full:
            warnings.append(
                AuditWarning(
                    code="COMPLIANCE_PARTIAL_TEMP_COVERAGE",
                    severity=WarningSeverity.INFO,
                    message=(
                        f"Evaluated temperature corner(s) {_format_temps(eval_temps)} do not span "
                        f"RequirementSpec [{spec.temp_min_c:+.0f}C, {spec.temp_max_c:+.0f}C]."
                    ),
                )
            )

    def _strict_extrema(arr: np.ndarray | None, direction: Literal["max", "min"]) -> float | None:
        if arr is None or arr.size == 0:
            return None
        if has_osc or np.any(~np.isfinite(arr)):
            return float("nan")
        return float(np.max(arr)) if direction == "max" else float(np.min(arr))

    def _make_row(
        metric: str,
        limit: float | None,
        nom_val: float | None,
        *,
        force_unevaluated_reason: str | None = None,
        force_not_applicable_reason: str | None = None,
        extra_note: str | None = None,
        row_req_cond: str | None = None,
        row_eval_cond: str | None = None,
    ) -> ComplianceRow:
        mspec = SUPPORTED_COMPLIANCE_METRICS[metric]
        op: Literal["<=", ">="] = "<=" if mspec.direction == "max" else ">="

        # Build condition descriptions
        eval_cond_parts = [f"{eval_f_span[0]/1e6:.1f}-{eval_f_span[1]/1e6:.1f} MHz"]
        if mspec.temperature_sensitive:
            eval_cond_parts.append(f"T={_format_temps(eval_temps)}")
        if mspec.requires_rbw:
            eval_cond_parts.append(f"RBW={casc.rbw_hz/1e3:.3g} kHz")
        if mspec.requires_snr:
            eval_cond_parts.append(f"SNR={casc.snr_min_db:.1f} dB")
        eval_cond_str = row_eval_cond or ", ".join(eval_cond_parts)

        req_cond_parts: list[str] = []
        if spec is not None:
            req_cond_parts.append(f"{spec.f_min_hz/1e6:.1f}-{spec.f_max_hz/1e6:.1f} MHz")
            if mspec.temperature_sensitive:
                req_cond_parts.append(f"T={spec.temp_min_c:+.0f}..{spec.temp_max_c:+.0f}C")
            if mspec.requires_rbw:
                req_cond_parts.append(f"RBW={spec.rbw_hz/1e3:.3g} kHz")
            if mspec.requires_snr:
                req_cond_parts.append(f"SNR={spec.ref_snr_db:.1f} dB")
        req_cond_str = row_req_cond or (", ".join(req_cond_parts) if req_cond_parts else "Caller-defined")

        # Evidence flags
        ev_flags: list[str] = []
        row_extrap = extrapolated and mspec.temperature_sensitive
        if row_extrap:
            st_list = ", ".join(sorted(extrap_stages.keys())) or "stage data"
            ev_flags.append(f"EXTRAPOLATED ({st_list})")
        row_partial_f = (not freq_cov_full) and (spec is not None) and mspec.temperature_sensitive
        row_partial_t = (not temp_cov_full) and (spec is not None) and mspec.temperature_sensitive
        if row_partial_f:
            ev_flags.append("PARTIAL_FREQ_COVERAGE")
        if row_partial_t:
            ev_flags.append("PARTIAL_TEMP_COVERAGE")
        evidence_str = "; ".join(ev_flags) if ev_flags else "IN_COVERAGE"

        if force_not_applicable_reason is not None:
            return ComplianceRow(
                metric=metric,
                operator=op,
                limit=limit,
                unit=mspec.unit,
                margin_unit=mspec.margin_unit,
                status=ComplianceStatus.NOT_APPLICABLE,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="N/A",
                note=force_not_applicable_reason,
            )

        if force_unevaluated_reason is not None:
            return ComplianceRow(
                metric=metric,
                operator=op,
                limit=limit,
                unit=mspec.unit,
                margin_unit=mspec.margin_unit,
                status=ComplianceStatus.UNEVALUATED,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="NOT_RUN",
                note=force_unevaluated_reason,
            )

        # Condition mismatch check (RBW / SNR)
        cond_mismatch = (
            spec is not None
            and (
                (mspec.requires_rbw and rbw_mismatch)
                or (mspec.requires_snr and snr_mismatch)
            )
        )
        if cond_mismatch:
            # Compute condition-adjusted diagnostic note so user sees true impact
            adj_note = extra_note or ""
            if nom_val is not None and math.isfinite(nom_val) and spec is not None and limit is not None:
                bw_shift_db = 10.0 * math.log10(spec.rbw_hz / casc.rbw_hz) if mspec.requires_rbw else 0.0
                snr_shift_db = (spec.ref_snr_db - casc.snr_min_db) if mspec.requires_snr else 0.0
                if metric in ("MDS", "FIELD_SENSITIVITY"):
                    req_est = nom_val + bw_shift_db + snr_shift_db
                    req_mgn = limit - req_est
                    adj_note = (
                        f"Evaluated at wrong RBW/SNR; at spec conditions ~{req_est:.2f} dBm "
                        f"(margin {req_mgn:+.2f} dB)."
                    )
                elif metric == "SFDR3":
                    req_est = nom_val - (2.0 / 3.0) * bw_shift_db
                    req_mgn = req_est - limit
                    adj_note = f"Evaluated at wrong RBW; at spec RBW ~{req_est:.2f} dB (margin {req_mgn:+.2f} dB)."
                elif metric == "SFDR2":
                    req_est = nom_val - 0.5 * bw_shift_db
                    req_mgn = req_est - limit
                    adj_note = f"Evaluated at wrong RBW; at spec RBW ~{req_est:.2f} dB (margin {req_mgn:+.2f} dB)."
            return ComplianceRow(
                metric=metric,
                operator=op,
                limit=limit,
                unit=mspec.unit,
                margin_unit=mspec.margin_unit,
                nominal_value=nom_val if (nom_val is not None and math.isfinite(nom_val)) else None,
                status=ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status=f"CONDITION_MISMATCH; {evidence_str}",
                extrapolated=row_extrap,
                partial_freq_coverage=row_partial_f,
                partial_temp_coverage=row_partial_t,
                condition_mismatch=True,
                note=adj_note or "Evaluated RBW/SNR differs from RequirementSpec.",
            )

        if nom_val is None:
            return ComplianceRow(
                metric=metric,
                operator=op,
                limit=limit,
                unit=mspec.unit,
                margin_unit=mspec.margin_unit,
                status=ComplianceStatus.UNEVALUATED,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="NO_MODEL_DATA",
                note=extra_note or f"Chain has no modeled data for '{metric}'.",
            )

        if not math.isfinite(nom_val) or (has_osc and mspec.temperature_sensitive):
            y_pct, w3 = _compute_mc_yield(mc_result, mspec.mc_metric, limit, mspec.direction) if limit is not None else (None, None)
            return ComplianceRow(
                metric=metric,
                operator=op,
                limit=limit,
                unit=mspec.unit,
                margin_unit=mspec.margin_unit,
                nominal_value=None,
                worst_3sigma=w3 if (w3 is not None and math.isfinite(w3)) else None,
                nominal_margin=None,
                yield_pct=y_pct,
                status=ComplianceStatus.INVALID,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="INVALID_OR_OSCILLATION",
                extrapolated=row_extrap,
                partial_freq_coverage=row_partial_f,
                partial_temp_coverage=row_partial_t,
                note="Oscillation hazard or non-finite solver output.",
            )

        assert limit is not None
        passed_num = (nom_val <= limit) if mspec.direction == "max" else (nom_val >= limit)
        margin = (limit - nom_val) if mspec.direction == "max" else (nom_val - limit)
        y_pct, w3 = _compute_mc_yield(mc_result, mspec.mc_metric, limit, mspec.direction)

        if not passed_num:
            status = ComplianceStatus.FAIL
        elif row_extrap:
            status = ComplianceStatus.PROVISIONAL_EXTRAPOLATED
        elif row_partial_f or row_partial_t:
            status = ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE
        else:
            status = ComplianceStatus.PASS

        return ComplianceRow(
            metric=metric,
            operator=op,
            limit=limit,
            unit=mspec.unit,
            margin_unit=mspec.margin_unit,
            nominal_value=float(nom_val),
            worst_3sigma=w3 if (w3 is not None and math.isfinite(w3)) else None,
            nominal_margin=float(margin),
            yield_pct=y_pct,
            status=status,
            evaluated_conditions=eval_cond_str,
            required_conditions=req_cond_str,
            evidence_status=evidence_str,
            extrapolated=row_extrap,
            partial_freq_coverage=row_partial_f,
            partial_temp_coverage=row_partial_t,
            note=extra_note,
        )

    # Assemble ordered requirements from RequirementSpec + explicit spec_limits overrides
    req_limits: dict[str, float] = {}
    if spec is not None:
        if spec.target_mds_dbm is not None:
            req_limits["MDS"] = float(spec.target_mds_dbm)
        if spec.target_field_uv_m is not None:
            if eval_chain.antenna is not None:
                mds_field_arr, _ = field_strength_to_available_mds_dbm(
                    float(spec.target_field_uv_m), freqs, eval_chain.antenna
                )
                req_limits["FIELD_SENSITIVITY"] = float(np.min(mds_field_arr))
            else:
                req_limits["FIELD_SENSITIVITY"] = float("nan")
        req_limits["SFDR3"] = float(spec.sfdr3_db)
        req_limits["SFDR2"] = float(spec.sfdr2_db)
        req_limits["FIXED_SPUR_SFDR"] = float(spec.fixed_spur_sfdr_db)
        req_limits["IMAGE_REJECTION"] = float(spec.image_rejection_db)
        req_limits["MAX_LPI"] = float(spec.max_lpi_dbm)
        if spec.max_dc_power_w is not None:
            req_limits["MAX_DC_POWER"] = float(spec.max_dc_power_w)
        if spec.target_elint_mds_dbm is not None:
            req_limits["ELINT_MDS"] = float(spec.target_elint_mds_dbm)
        if spec.max_group_delay_ripple_ns is not None:
            req_limits["GROUP_DELAY_RIPPLE"] = float(spec.max_group_delay_ripple_ns)

    for k, v in validated_overrides.items():
        req_limits[k] = v

    _, mixers, _ = split_domain_segments(eval_chain)
    rows: list[ComplianceRow] = []

    for metric, limit in req_limits.items():
        if metric == "NF_IEEE":
            rows.append(_make_row(metric, limit, _strict_extrema(casc.nf_ieee_db, "max")))
        elif metric == "T_sys":
            rows.append(_make_row(metric, limit, _strict_extrema(casc.t_sys_k, "max")))
        elif metric == "G_T":
            rows.append(_make_row(metric, limit, _strict_extrema(casc.g_t_tot_db, "min")))
        elif metric == "MDS":
            rows.append(_make_row(metric, limit, _strict_extrema(casc.mds_rbw_dbm, "max")))
        elif metric == "FIELD_SENSITIVITY":
            if eval_chain.antenna is None or not math.isfinite(limit):
                rows.append(
                    _make_row(
                        metric,
                        None,
                        None,
                        force_unevaluated_reason="Chain.antenna required to map field strength (uV/m) to terminal MDS.",
                    )
                )
            else:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        _strict_extrema(casc.mds_rbw_dbm, "max"),
                        extra_note=f"Derived from {spec.target_field_uv_m:.2f} uV/m via antenna ({eval_chain.antenna.gain_type})."
                        if spec is not None and spec.target_field_uv_m is not None
                        else None,
                    )
                )
        elif metric == "IIP3":
            has_i3 = any(
                (not st.bypassed) and (getattr(st, "iip3_dbm", None) is not None or bool(st.iip3_vs_freq_hz))
                for st in eval_chain.stages
            )
            rows.append(
                _make_row(
                    metric,
                    limit,
                    _strict_extrema(casc.iip3_dbm, "min") if has_i3 else None,
                    extra_note=None if has_i3 else "No stage defines IIP3.",
                )
            )
        elif metric == "IIP2":
            has_i2 = any((not st.bypassed) and getattr(st, "iip2_dbm", None) is not None for st in eval_chain.stages)
            rows.append(
                _make_row(
                    metric,
                    limit,
                    _strict_extrema(casc.iip2_dbm, "min") if has_i2 else None,
                    extra_note=None if has_i2 else "No stage defines IIP2.",
                )
            )
        elif metric == "SFDR3":
            has_i3 = any(
                (not st.bypassed) and (getattr(st, "iip3_dbm", None) is not None or bool(st.iip3_vs_freq_hz))
                for st in eval_chain.stages
            )
            rows.append(
                _make_row(
                    metric,
                    limit,
                    _strict_extrema(casc.sfdr3_thermal_db, "min") if has_i3 else None,
                    extra_note=None if has_i3 else "No stage defines IIP3 for SFDR3.",
                )
            )
        elif metric == "SFDR2":
            has_i2 = any((not st.bypassed) and getattr(st, "iip2_dbm", None) is not None for st in eval_chain.stages)
            rows.append(
                _make_row(
                    metric,
                    limit,
                    _strict_extrema(casc.sfdr2_thermal_db, "min") if has_i2 else None,
                    extra_note=None if has_i2 else "No stage defines IIP2 for SFDR2.",
                )
            )
        elif metric == "P1dB_margin":
            p1_margins: list[float] = []
            for k, st in enumerate(eval_chain.stages):
                p1_50 = getattr(st, "p1db_dbm", None)
                if p1_50 is None or st.bypassed:
                    continue
                mismatch_50 = np.maximum(1.0 - np.abs(casc.s11_stage[k]) ** 2, 1e-30)
                p1_del = 10.0 * np.log10(np.maximum(1e-3 * (10.0 ** (float(p1_50) / 10.0)) * mismatch_50, 1e-30) / 1e-3)
                m_arr = p1_del - casc.p_del_stage_dbm[k]
                p1_margins.append(float(np.min(m_arr)) if np.all(np.isfinite(m_arr)) else float("nan"))
            val_p1 = min(p1_margins) if p1_margins else None
            rows.append(_make_row(metric, limit, val_p1))
        elif metric == "FIXED_SPUR_SFDR":
            if spur_result is None:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason="Spur analysis (analyze_spurs) was not supplied.",
                    )
                )
            else:
                rows.append(_make_row(metric, limit, _strict_extrema(spur_result.fixed_spur_sfdr_db, "min")))
        elif metric == "IMAGE_REJECTION":
            if len(mixers) == 0:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_not_applicable_reason="Direct-RF chain (M=0 mixers): no superheterodyne image band.",
                    )
                )
            elif spur_result is None or spur_result.image_rejection_db is None:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason="Spur/image analysis (analyze_spurs) was not supplied.",
                    )
                )
            else:
                rows.append(_make_row(metric, limit, _strict_extrema(spur_result.image_rejection_db, "min")))
        elif metric == "MAX_LPI":
            if lpi_result is None:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason="Multi-state LPI audit (evaluate_lpi_audit) was not supplied.",
                    )
                )
            elif lpi_result.audit_status == "unevaluated_missing_inputs":
                missing_desc = "; ".join(lpi_result.unevaluated_emitters) or "ADC clock_kickback_dbm unset"
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason=f"LPI input missing: {missing_desc}.",
                    )
                )
            elif lpi_result.audit_status == "no_emitters":
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_not_applicable_reason="Topology has no LO or ADC clock emitters (LPI N/A).",
                    )
                )
            else:
                extra_lpi = (
                    f"Additional emitter(s) unevaluated: {'; '.join(lpi_result.unevaluated_emitters)}."
                    if lpi_result.unevaluated_emitters
                    else None
                )
                rows.append(
                    _make_row(metric, limit, float(lpi_result.worst_case_emission_dbm), extra_note=extra_lpi)
                )
        elif metric == "MAX_DC_POWER":
            rows.append(
                _make_row(
                    metric,
                    limit,
                    float(rollup.total_load_power_w),
                    row_eval_cond=f"DC Load (Input={rollup.total_input_power_w:.2f} W)",
                    row_req_cond=f"<= {limit:.2f} W",
                )
            )
        elif metric == "ELINT_MDS":
            if casc.mds_elint_dbm is None:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason="Cascade was not evaluated in Pulsed-ELINT mode (pulse_width_s unset).",
                    )
                )
            else:
                rows.append(_make_row(metric, limit, _strict_extrema(casc.mds_elint_dbm, "max")))
        elif metric == "GROUP_DELAY_RIPPLE":
            if casc.group_delay_tot_s is None or casc.group_delay_tot_s.size < 2:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason="Need >= 2 frequency points to measure group-delay ripple.",
                    )
                )
            else:
                gd = np.asarray(casc.group_delay_tot_s, dtype=float)
                ripple_ns = (
                    float((np.max(gd) - np.min(gd)) * 1e9) if (not has_osc and np.all(np.isfinite(gd))) else float("nan")
                )
                rows.append(_make_row(metric, limit, ripple_ns))

    # Determine overall compliance status strictly (most severe status wins)
    statuses = [r.status for r in rows if r.status != ComplianceStatus.NOT_APPLICABLE]
    if not statuses:
        overall = ComplianceStatus.UNEVALUATED
    elif ComplianceStatus.INVALID in statuses:
        overall = ComplianceStatus.INVALID
    elif ComplianceStatus.FAIL in statuses:
        overall = ComplianceStatus.FAIL
    elif ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH in statuses:
        overall = ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH
    elif ComplianceStatus.PROVISIONAL_EXTRAPOLATED in statuses:
        overall = ComplianceStatus.PROVISIONAL_EXTRAPOLATED
    elif ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE in statuses:
        overall = ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE
    elif ComplianceStatus.UNEVALUATED in statuses:
        overall = ComplianceStatus.UNEVALUATED
    else:
        overall = ComplianceStatus.PASS

    return ComplianceResult(
        rows=rows,
        overall_status=overall,
        extrapolated=extrapolated,
        extrapolated_stages=extrap_stages,
        freq_coverage_full=freq_cov_full,
        temp_coverage_full=temp_cov_full,
        evaluated_freq_span_hz=eval_f_span,
        required_freq_span_hz=req_f_span,
        evaluated_temp_corners_c=eval_temps,
        required_temp_span_c=req_t_span,
        condition_mismatches=condition_mismatches,
        warnings=warnings,
    )
