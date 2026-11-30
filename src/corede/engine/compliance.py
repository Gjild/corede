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
from corede.engine.models import (
    AuditWarning,
    Chain,
    ConservatismConfig,
    RequirementSpec,
    WarningSeverity,
    collect_required_check_points_hz,
)
from corede.engine.montecarlo import MonteCarloResult
from corede.engine.spurs import SpurPlanResult


class ComplianceStatus(str, Enum):
    """Explicit compliance verdict carrying condition, coverage, and evidence status."""

    PASS = "PASS"
    FAIL = "FAIL"
    PROVISIONAL_ESTIMATED = "PROVISIONAL_ESTIMATED"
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
    requires_rtbw: bool = False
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
    "MIXER_SPUR_SUPPRESSION": ComplianceMetricSpec("MIXER_SPUR_SUPPRESSION", "min", "dB", "dB", mc_metric=None),
    "IMAGE_REJECTION": ComplianceMetricSpec("IMAGE_REJECTION", "min", "dB", "dB", mc_metric=None),
    "MAX_LPI": ComplianceMetricSpec("MAX_LPI", "max", "dBm", "dB", mc_metric=None),
    "MAX_DC_POWER": ComplianceMetricSpec(
        "MAX_DC_POWER", "max", "W", "W", mc_metric=None, temperature_sensitive=False
    ),
    "ELINT_MDS": ComplianceMetricSpec("ELINT_MDS", "max", "dBm", "dB", mc_metric=None),
    "ADC_CLIPPING_HEADROOM": ComplianceMetricSpec(
        "ADC_CLIPPING_HEADROOM", "min", "dB", "dB", mc_metric=None, temperature_sensitive=True
    ),
    "GROUP_DELAY_RIPPLE": ComplianceMetricSpec("GROUP_DELAY_RIPPLE", "max", "ns", "ns", mc_metric=None),
    "RF_DELAY_PHASE": ComplianceMetricSpec(
        "RF_DELAY_PHASE", "max", "deg", "deg", mc_metric=None, requires_rtbw=True, temperature_sensitive=False
    ),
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
    role: Literal["governing", "diagnostic"] = "governing"
    evaluated_conditions: str
    required_conditions: str
    evidence_status: str
    extrapolated: bool = False
    partial_freq_coverage: bool = False
    partial_temp_coverage: bool = False
    condition_mismatch: bool = False
    note: str | None = None
    limiting_freq_hz: float | None = None
    limiting_temp_c: float | None = None
    evidence_qualification: Literal[
        "supported",
        "assumption_qualified",
        "provisional",
        "incomplete",
        "invalid",
        "not_applicable",
    ] = "supported"
    missing_check_points_hz: list[float] = Field(default_factory=list)
    affected_stages: list[str] = Field(default_factory=list)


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

    @property
    def governing_rows(self) -> list[ComplianceRow]:
        """Return rows that govern overall_status."""
        return [r for r in self.rows if r.role == "governing"]

    @property
    def diagnostic_rows(self) -> list[ComplianceRow]:
        """Return advisory diagnostic rows that do not govern overall_status."""
        return [r for r in self.rows if r.role == "diagnostic"]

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
    enabled_targets: set[str] | list[str] | None = None,
    target_temp_scopes_c: dict[str, tuple[float, float]] | None = None,
    coherence_result: Any | None = None,
    rf_delay_phase_limit_deg: float | None = None,
    rf_delay_rtbw_hz: float | None = None,
    adc_interface: Any | None = None,
    min_adc_headroom_db: float | None = None,
    require_evidenced_for_unqualified_pass: bool = False,
    include_diagnostics: bool = False,
) -> ComplianceResult:
    """Evaluate unified compliance across all requirements with explicit condition/coverage binding."""
    freqs = np.asarray(freqs_hz, dtype=float)
    validated_overrides = validate_spec_limits(spec_limits)
    enabled_set = set(enabled_targets) if enabled_targets is not None else None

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
        or any(w.code in ("OOB_SPARAM_EXTRAPOLATED", "OOB_TABLE_EXTRAPOLATED", "OOB_NOISE_PARAM_EXTRAPOLATED") for w in casc.warnings)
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

    in_band_mask = np.ones(freqs.shape, dtype=bool)
    missing_check_pts: list[float] = []
    if spec is not None:
        in_band_mask = (freqs >= spec.f_min_hz * (1.0 - 1e-6)) & (freqs <= spec.f_max_hz * (1.0 + 1e-6))
        req_f_span = (float(spec.f_min_hz), float(spec.f_max_hz))
        req_t_span = (float(spec.temp_min_c), float(spec.temp_max_c))
        freq_cov_full = bool(
            eval_f_span[0] <= spec.f_min_hz * (1.0 + 1e-6)
            and eval_f_span[1] >= spec.f_max_hz * (1.0 - 1e-6)
            and np.any(in_band_mask)
        )
        req_pts = collect_required_check_points_hz(eval_chain, spec.f_min_hz, spec.f_max_hz)
        for rp in req_pts:
            if not np.any(np.isclose(freqs, float(rp), rtol=1e-5, atol=1.0)):
                missing_check_pts.append(float(rp))
        if missing_check_pts:
            freq_cov_full = False
        temp_cov_full = bool(
            min(eval_temps) <= spec.temp_min_c + 1e-6 and max(eval_temps) >= spec.temp_max_c - 1e-6
        )

    rbw_mismatch = False
    snr_mismatch = False
    if spec is not None:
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

    def _in_band_slice(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None or arr.size == 0:
            return None
        if arr.shape[-1] == freqs.size:
            return arr[..., in_band_mask]
        return arr

    def _has_estimated_evidence(metric: str) -> bool:
        if not require_evidenced_for_unqualified_pass:
            return False
        groups: tuple[str, ...]
        if metric in ("NF_IEEE", "T_sys", "MDS", "FIELD_SENSITIVITY", "ELINT_MDS"):
            groups = ("s_params", "nf")
        elif metric in ("IIP3", "SFDR3"):
            groups = ("s_params", "nf", "iip3")
        elif metric in ("IIP2", "SFDR2"):
            groups = ("s_params", "nf", "iip2")
        else:
            groups = ("s_params",)
        for st in eval_chain.stages:
            if st.bypassed:
                continue
            for grp in groups:
                prov = st.get_param_provenance(grp)
                if prov.source in ("estimated", "synthetic_demo") or prov.is_synthetic:
                    return True
        if eval_chain.antenna is not None and metric in ("MDS", "T_sys", "FIELD_SENSITIVITY"):
            ant_p = eval_chain.antenna.get_param_provenance("s_params")
            if ant_p.source == "estimated":
                return True
        return False

    def _scoped_extrema(
        metric: str,
        attr_name: str | None,
        direction: Literal["max", "min"],
        *,
        override_arr: np.ndarray | None = None,
    ) -> tuple[float | None, float | None, float | None, tuple[float, ...], bool]:
        """Reduce ``attr_name`` over target frequency & temperature scope, returning (val, f_lim, t_lim, eval_t, temp_full)."""
        mspec = SUPPORTED_COMPLIANCE_METRICS[metric]
        t_scope = (
            target_temp_scopes_c[metric]
            if (target_temp_scopes_c is not None and metric in target_temp_scopes_c)
            else req_t_span
        )
        # Filter evaluated corners when corner_results are available and target has a temperature scope
        if (
            mspec.temperature_sensitive
            and attr_name is not None
            and casc.corner_results is not None
            and t_scope is not None
        ):
            in_t_corners = {
                tc: cr
                for tc, cr in casc.corner_results.items()
                if (t_scope[0] - 1e-6) <= tc <= (t_scope[1] + 1e-6)
            }
            if not in_t_corners:
                return None, None, None, eval_temps, False
            corner_vals: list[tuple[float, float, float]] = []
            for tc, cr in sorted(in_t_corners.items()):
                sub_arr = _in_band_slice(getattr(cr, attr_name, None))
                if sub_arr is None or sub_arr.size == 0:
                    continue
                if np.any(cr.oscillation_hazard_mask[in_band_mask]) or np.any(~np.isfinite(sub_arr)):
                    return float("nan"), None, tc, tuple(sorted(in_t_corners.keys())), bool(
                        min(in_t_corners) <= t_scope[0] + 1e-6 and max(in_t_corners) >= t_scope[1] - 1e-6
                    )
                idx_f = int(np.argmax(sub_arr) if direction == "max" else np.argmin(sub_arr))
                f_sub = freqs[in_band_mask]
                corner_vals.append((float(sub_arr[idx_f]), float(f_sub[idx_f]), float(tc)))
            if not corner_vals:
                return None, None, None, tuple(sorted(in_t_corners.keys())), False
            win = max(corner_vals, key=lambda x: x[0]) if direction == "max" else min(corner_vals, key=lambda x: x[0])
            t_full = bool(min(in_t_corners) <= t_scope[0] + 1e-6 and max(in_t_corners) >= t_scope[1] - 1e-6)
            return win[0], win[1], win[2], tuple(sorted(in_t_corners.keys())), t_full

        raw_arr = override_arr if override_arr is not None else (getattr(casc, attr_name, None) if attr_name else None)
        arr = _in_band_slice(raw_arr)
        t_full = True
        if mspec.temperature_sensitive and t_scope is not None:
            t_full = bool(min(eval_temps) <= t_scope[0] + 1e-6 and max(eval_temps) >= t_scope[1] - 1e-6)
        if arr is None or arr.size == 0:
            return None, None, None, eval_temps, t_full
        in_osc = bool(np.any(casc.oscillation_hazard_mask[in_band_mask])) if casc.oscillation_hazard_mask.size == freqs.size else has_osc
        if in_osc or np.any(~np.isfinite(arr)):
            return float("nan"), None, eval_temps[0] if len(eval_temps) == 1 else None, eval_temps, t_full
        idx_f = int(np.argmax(arr) if direction == "max" else np.argmin(arr))
        f_sub = freqs[in_band_mask]
        f_lim = float(f_sub[idx_f]) if f_sub.size == arr.size else None
        t_lim = float(eval_temps[0]) if len(eval_temps) == 1 else None
        return float(arr[idx_f]), f_lim, t_lim, eval_temps, t_full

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
        limiting_freq_hz: float | None = None,
        limiting_temp_c: float | None = None,
        row_eval_temps: tuple[float, ...] | None = None,
        row_temp_full: bool | None = None,
        row_extrap: bool | None = None,
        row_partial_f: bool | None = None,
        row_missing_evidence_stages: Sequence[str] = (),
        row_unverified_source_stages: Sequence[str] = (),
        row_cond_mismatch_override: bool | None = None,
        row_eval_rtbw_hz: float | None = None,
        row_req_rtbw_hz: float | None = None,
        row_role: Literal["governing", "diagnostic"] = "governing",
    ) -> ComplianceRow:
        mspec = SUPPORTED_COMPLIANCE_METRICS[metric]
        op: Literal["<=", ">="] = "<=" if mspec.direction == "max" else ">="
        eff_row_temps = row_eval_temps if row_eval_temps is not None else eval_temps
        t_scope = (
            target_temp_scopes_c[metric]
            if (target_temp_scopes_c is not None and metric in target_temp_scopes_c)
            else req_t_span
        )

        # Build condition descriptions
        eval_cond_parts = [f"{eval_f_span[0]/1e6:.1f}-{eval_f_span[1]/1e6:.1f} MHz"]
        if mspec.temperature_sensitive:
            eval_cond_parts.append(f"T={_format_temps(eff_row_temps)}")
        if mspec.requires_rbw:
            eval_cond_parts.append(f"RBW={casc.rbw_hz/1e3:.3g} kHz")
        if metric == "RF_DELAY_PHASE" and row_eval_rtbw_hz is not None:
            eval_cond_parts.append(f"RTBW={row_eval_rtbw_hz/1e6:.3g} MHz")
        if mspec.requires_snr:
            eval_cond_parts.append(f"SNR={casc.snr_min_db:.1f} dB")
        eval_cond_str = row_eval_cond or ", ".join(eval_cond_parts)

        req_cond_parts: list[str] = []
        if spec is not None:
            req_cond_parts.append(f"{spec.f_min_hz/1e6:.1f}-{spec.f_max_hz/1e6:.1f} MHz")
            if mspec.temperature_sensitive and t_scope is not None:
                req_cond_parts.append(f"T={t_scope[0]:+.0f}..{t_scope[1]:+.0f}C")
            if mspec.requires_rbw:
                req_cond_parts.append(f"RBW={spec.rbw_hz/1e3:.3g} kHz")
            if metric == "RF_DELAY_PHASE" and row_req_rtbw_hz is not None:
                req_cond_parts.append(f"RTBW={row_req_rtbw_hz/1e6:.3g} MHz")
            if mspec.requires_snr:
                req_cond_parts.append(f"SNR={spec.ref_snr_db:.1f} dB")
        req_cond_str = row_req_cond or (", ".join(req_cond_parts) if req_cond_parts else "Caller-defined")

        # Evidence flags
        ev_flags: list[str] = []
        eff_extrap = (extrapolated and mspec.temperature_sensitive) if row_extrap is None else row_extrap
        if eff_extrap:
            st_list = ", ".join(sorted(extrap_stages.keys())) or "stage data"
            ev_flags.append(f"EXTRAPOLATED ({st_list})")
        eff_partial_f = ((not freq_cov_full) and (spec is not None) and mspec.temperature_sensitive) if row_partial_f is None else row_partial_f
        eff_partial_t = ((not temp_cov_full) and (spec is not None) and mspec.temperature_sensitive) if row_temp_full is None else (not row_temp_full)
        if eff_partial_f:
            ev_flags.append("PARTIAL_FREQ_COVERAGE")
        if eff_partial_t:
            ev_flags.append("PARTIAL_TEMP_COVERAGE")
        if row_missing_evidence_stages:
            ev_flags.append(f"MISSING_EVIDENCE ({', '.join(row_missing_evidence_stages)})")
        if row_unverified_source_stages:
            ev_flags.append(f"SOURCE_UNVERIFIED ({', '.join(row_unverified_source_stages)})")
        is_estimated = _has_estimated_evidence(metric)
        if is_estimated and not ev_flags:
            ev_flags.append("ASSUMPTION_QUALIFIED (ESTIMATED)")
        evidence_str = "; ".join(ev_flags) if ev_flags else "IN_COVERAGE"

        if force_not_applicable_reason is not None:
            return ComplianceRow(
                metric=metric,
                operator=op,
                limit=limit,
                unit=mspec.unit,
                margin_unit=mspec.margin_unit,
                status=ComplianceStatus.NOT_APPLICABLE,
                role=row_role,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="N/A",
                evidence_qualification="not_applicable",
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
                role=row_role,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="NOT_RUN",
                evidence_qualification="incomplete",
                note=force_unevaluated_reason,
            )

        cond_mismatch = (
            row_cond_mismatch_override
            if row_cond_mismatch_override is not None
            else (
                spec is not None
                and ((mspec.requires_rbw and rbw_mismatch) or (mspec.requires_snr and snr_mismatch))
            )
        )
        if cond_mismatch:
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
                role=row_role,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status=f"CONDITION_MISMATCH; {evidence_str}",
                extrapolated=eff_extrap,
                partial_freq_coverage=eff_partial_f,
                partial_temp_coverage=eff_partial_t,
                condition_mismatch=True,
                note=adj_note or "Evaluated conditions differ from target requirement.",
                limiting_freq_hz=limiting_freq_hz,
                limiting_temp_c=limiting_temp_c,
                evidence_qualification="incomplete",
                missing_check_points_hz=list(missing_check_pts) if eff_partial_f else [],
                affected_stages=sorted({*row_missing_evidence_stages, *row_unverified_source_stages}),
            )

        if nom_val is None:
            return ComplianceRow(
                metric=metric,
                operator=op,
                limit=limit,
                unit=mspec.unit,
                margin_unit=mspec.margin_unit,
                status=ComplianceStatus.UNEVALUATED,
                role=row_role,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="NO_MODEL_DATA",
                note=extra_note or f"Chain has no modeled data for '{metric}'.",
                evidence_qualification="incomplete",
                affected_stages=list(row_missing_evidence_stages),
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
                role=row_role,
                evaluated_conditions=eval_cond_str,
                required_conditions=req_cond_str,
                evidence_status="INVALID_OR_OSCILLATION",
                extrapolated=eff_extrap,
                partial_freq_coverage=eff_partial_f,
                partial_temp_coverage=eff_partial_t,
                note="Oscillation hazard or non-finite solver output.",
                evidence_qualification="invalid",
            )

        assert limit is not None
        passed_num = (nom_val <= limit) if mspec.direction == "max" else (nom_val >= limit)
        margin = (limit - nom_val) if mspec.direction == "max" else (nom_val - limit)
        y_pct, w3 = _compute_mc_yield(mc_result, mspec.mc_metric, limit, mspec.direction)

        if not passed_num:
            status = ComplianceStatus.FAIL
            ev_qual: Literal["supported", "assumption_qualified", "provisional", "incomplete", "invalid", "not_applicable"] = (
                "incomplete" if row_missing_evidence_stages else ("provisional" if (eff_extrap or row_unverified_source_stages) else ("assumption_qualified" if is_estimated else "supported"))
            )
        elif eff_extrap or row_unverified_source_stages:
            status = ComplianceStatus.PROVISIONAL_EXTRAPOLATED
            ev_qual = "provisional"
        elif eff_partial_f or eff_partial_t or row_missing_evidence_stages:
            status = ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE
            ev_qual = "incomplete" if row_missing_evidence_stages else "provisional"
        elif is_estimated:
            status = ComplianceStatus.PROVISIONAL_ESTIMATED
            ev_qual = "assumption_qualified"
        else:
            status = ComplianceStatus.PASS
            ev_qual = "supported"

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
            role=row_role,
            evaluated_conditions=eval_cond_str,
            required_conditions=req_cond_str,
            evidence_status=evidence_str,
            extrapolated=eff_extrap,
            partial_freq_coverage=eff_partial_f,
            partial_temp_coverage=eff_partial_t,
            note=extra_note,
            limiting_freq_hz=limiting_freq_hz,
            limiting_temp_c=limiting_temp_c,
            evidence_qualification=ev_qual,
            missing_check_points_hz=list(missing_check_pts) if eff_partial_f else [],
            affected_stages=sorted({*row_missing_evidence_stages, *row_unverified_source_stages}),
        )

    def _audit_row(
        metric: str,
        limit: float,
        value: float | None,
        temp: float | None,
        *,
        freq: float | None = None,
        note: str | None = None,
        missing_inputs: Sequence[str] = (),
    ) -> ComplianceRow:
        scope = target_temp_scopes_c.get(metric, req_t_span) if target_temp_scopes_c else req_t_span
        in_scope = scope is None or (temp is not None and scope[0] - 1e-6 <= temp <= scope[1] + 1e-6)
        full_scope = scope is None or (temp is not None and max(abs(temp - edge) for edge in scope) <= 1e-6)
        return _make_row(
            metric,
            limit,
            value,
            extra_note=note,
            limiting_freq_hz=freq,
            limiting_temp_c=temp,
            row_eval_temps=(temp,) if temp is not None else (),
            row_temp_full=full_scope,
            row_cond_mismatch_override=not in_scope,
            row_missing_evidence_stages=missing_inputs,
        )

    def _spur_row(metric: str, limit: float, data: np.ndarray) -> ComplianceRow:
        if not np.array_equal(spur_result.freqs_rf_hz, freqs):
            return _make_row(
                metric, limit, None,
                force_unevaluated_reason="Spur analysis frequencies do not match the compliance grid.",
            )
        value, freq, *_ = _scoped_extrema(metric, None, "min", override_arr=data)
        return _audit_row(metric, limit, value, spur_result.evaluated_temp_c, freq=freq)

    # Assemble ordered requirements from RequirementSpec + explicit spec_limits overrides
    req_limits: dict[str, float] = {}
    if spec is not None:
        if spec.target_mds_dbm is not None:
            req_limits["MDS"] = float(spec.target_mds_dbm)
        if spec.target_field_uv_m is not None:
            if eval_chain.antenna is not None:
                mds_field_arr, _ = field_strength_to_available_mds_dbm(
                    float(spec.target_field_uv_m), freqs[in_band_mask] if np.any(in_band_mask) else freqs, eval_chain.antenna
                )
                req_limits["FIELD_SENSITIVITY"] = float(np.min(mds_field_arr))
            else:
                req_limits["FIELD_SENSITIVITY"] = float("nan")
        req_limits["SFDR3"] = float(spec.sfdr3_db)
        req_limits["SFDR2"] = float(spec.sfdr2_db)
        req_limits["FIXED_SPUR_SFDR"] = float(spec.fixed_spur_sfdr_db)
        if spec.min_mixer_spur_suppression_db is not None:
            req_limits["MIXER_SPUR_SUPPRESSION"] = float(spec.min_mixer_spur_suppression_db)
        req_limits["IMAGE_REJECTION"] = float(spec.image_rejection_db)
        req_limits["MAX_LPI"] = float(spec.max_lpi_dbm)
        if spec.max_dc_power_w is not None:
            req_limits["MAX_DC_POWER"] = float(spec.max_dc_power_w)
        if spec.target_elint_mds_dbm is not None:
            req_limits["ELINT_MDS"] = float(spec.target_elint_mds_dbm)
        if spec.max_group_delay_ripple_ns is not None:
            req_limits["GROUP_DELAY_RIPPLE"] = float(spec.max_group_delay_ripple_ns)
    if rf_delay_phase_limit_deg is not None:
        req_limits["RF_DELAY_PHASE"] = float(rf_delay_phase_limit_deg)
    if min_adc_headroom_db is not None:
        req_limits["ADC_CLIPPING_HEADROOM"] = float(min_adc_headroom_db)
    if spur_result is not None and enabled_set is not None and include_diagnostics:
        req_limits.setdefault("MIXER_SPUR_SUPPRESSION", 60.0)

    for k, v in validated_overrides.items():
        req_limits[k] = v

    if enabled_set is not None:
        ordered_items: list[tuple[str, float, Literal["governing", "diagnostic"]]] = [
            (k, v, "governing") for k, v in req_limits.items() if k in enabled_set
        ]
        if include_diagnostics:
            ordered_items.extend(
                (k, v, "diagnostic") for k, v in req_limits.items() if k not in enabled_set
            )
    else:
        ordered_items = [(k, v, "governing") for k, v in req_limits.items()]

    _, mixers, _ = split_domain_segments(eval_chain)
    rows: list[ComplianceRow] = []

    gain_extrap = bool(casc.gain_extrapolated_mask is not None and np.any(casc.gain_extrapolated_mask[in_band_mask])) if (casc.gain_extrapolated_mask is not None and casc.gain_extrapolated_mask.size == freqs.size) else extrapolated
    noise_extrap = gain_extrap or (bool(casc.noise_extrapolated_mask is not None and np.any(casc.noise_extrapolated_mask[in_band_mask])) if (casc.noise_extrapolated_mask is not None and casc.noise_extrapolated_mask.size == freqs.size) else extrapolated)
    noise_unverified = list(casc.noise_source_unverified_stages)
    iip3_missing = list(casc.iip3_missing_stages)
    iip3_extrap = bool(casc.iip3_extrapolated_stages)

    for metric, limit, row_role in ordered_items:
        row_before = len(rows)
        if metric == "NF_IEEE":
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "nf_ieee_db", "max")
            rows.append(_make_row(metric, limit, val, limiting_freq_hz=f_lim, limiting_temp_c=t_lim, row_eval_temps=r_temps, row_temp_full=r_tfull, row_extrap=noise_extrap, row_unverified_source_stages=noise_unverified))
        elif metric == "T_sys":
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "t_sys_k", "max")
            rows.append(_make_row(metric, limit, val, limiting_freq_hz=f_lim, limiting_temp_c=t_lim, row_eval_temps=r_temps, row_temp_full=r_tfull, row_extrap=noise_extrap, row_unverified_source_stages=noise_unverified))
        elif metric == "G_T":
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "g_t_tot_db", "min")
            rows.append(_make_row(metric, limit, val, limiting_freq_hz=f_lim, limiting_temp_c=t_lim, row_eval_temps=r_temps, row_temp_full=r_tfull, row_extrap=gain_extrap))
        elif metric == "MDS":
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "mds_rbw_dbm", "max")
            rows.append(_make_row(metric, limit, val, limiting_freq_hz=f_lim, limiting_temp_c=t_lim, row_eval_temps=r_temps, row_temp_full=r_tfull, row_extrap=noise_extrap, row_unverified_source_stages=noise_unverified))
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
                val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "mds_rbw_dbm", "max")
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        val,
                        extra_note=f"Derived from {spec.target_field_uv_m:.2f} uV/m via antenna ({eval_chain.antenna.gain_type})."
                        if spec is not None and spec.target_field_uv_m is not None
                        else None,
                        limiting_freq_hz=f_lim,
                        limiting_temp_c=t_lim,
                        row_eval_temps=r_temps,
                        row_temp_full=r_tfull,
                        row_extrap=noise_extrap,
                        row_unverified_source_stages=noise_unverified,
                    )
                )
        elif metric == "IIP3":
            has_i3 = any(
                (not st.bypassed) and (getattr(st, "iip3_dbm", None) is not None or bool(st.iip3_vs_freq_hz))
                for st in eval_chain.stages
            )
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "iip3_dbm", "min")
            rows.append(
                _make_row(
                    metric,
                    limit,
                    val if has_i3 else None,
                    extra_note=(f"Missing IIP3 evidence on stage(s): {', '.join(iip3_missing)}." if iip3_missing else (None if has_i3 else "No stage defines IIP3.")),
                    limiting_freq_hz=f_lim,
                    limiting_temp_c=t_lim,
                    row_eval_temps=r_temps,
                    row_temp_full=r_tfull,
                    row_extrap=iip3_extrap,
                    row_missing_evidence_stages=iip3_missing,
                )
            )
        elif metric == "IIP2":
            has_i2 = any((not st.bypassed) and getattr(st, "iip2_dbm", None) is not None for st in eval_chain.stages)
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "iip2_dbm", "min")
            rows.append(
                _make_row(
                    metric,
                    limit,
                    val if has_i2 else None,
                    extra_note=None if has_i2 else "No stage defines IIP2.",
                    limiting_freq_hz=f_lim,
                    limiting_temp_c=t_lim,
                    row_eval_temps=r_temps,
                    row_temp_full=r_tfull,
                )
            )
        elif metric == "SFDR3":
            has_i3 = any(
                (not st.bypassed) and (getattr(st, "iip3_dbm", None) is not None or bool(st.iip3_vs_freq_hz))
                for st in eval_chain.stages
            )
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "sfdr3_thermal_db", "min")
            note_i3 = (
                f"Missing required IIP3 evidence on stage(s): {', '.join(iip3_missing)}; numerical result is partial estimate."
                if iip3_missing
                else (None if has_i3 else "No stage defines IIP3 for SFDR3.")
            )
            rows.append(
                _make_row(
                    metric,
                    limit,
                    val if has_i3 else None,
                    extra_note=note_i3,
                    limiting_freq_hz=f_lim,
                    limiting_temp_c=t_lim,
                    row_eval_temps=r_temps,
                    row_temp_full=r_tfull,
                    row_extrap=(noise_extrap or iip3_extrap),
                    row_missing_evidence_stages=iip3_missing,
                    row_unverified_source_stages=noise_unverified,
                )
            )
        elif metric == "SFDR2":
            has_i2 = any((not st.bypassed) and getattr(st, "iip2_dbm", None) is not None for st in eval_chain.stages)
            val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "sfdr2_thermal_db", "min")
            rows.append(
                _make_row(
                    metric,
                    limit,
                    val if has_i2 else None,
                    extra_note=None if has_i2 else "No stage defines IIP2 for SFDR2.",
                    limiting_freq_hz=f_lim,
                    limiting_temp_c=t_lim,
                    row_eval_temps=r_temps,
                    row_temp_full=r_tfull,
                    row_extrap=noise_extrap,
                    row_unverified_source_stages=noise_unverified,
                )
            )
        elif metric == "P1dB_margin":
            p1_margins: list[float] = []
            for k, st in enumerate(eval_chain.stages):
                p1_50 = getattr(st, "p1db_dbm", None)
                if p1_50 is None or st.bypassed:
                    continue
                mismatch_50 = np.maximum(1.0 - np.abs(casc.s11_stage[k][in_band_mask]) ** 2, 1e-30)
                p1_del = 10.0 * np.log10(np.maximum(1e-3 * (10.0 ** (float(p1_50) / 10.0)) * mismatch_50, 1e-30) / 1e-3)
                m_arr = p1_del - casc.p_del_stage_dbm[k][in_band_mask]
                p1_margins.append(float(np.min(m_arr)) if np.all(np.isfinite(m_arr)) else float("nan"))
            val_p1 = min(p1_margins) if p1_margins else None
            rows.append(_make_row(metric, limit, val_p1))
        elif metric == "MIXER_SPUR_SUPPRESSION":
            bounds = spur_result.mixer_spur_bound_db if spur_result is not None else None
            required_drive = spec.mixer_spur_input_dbm if spec is not None else None
            if required_drive is None and spur_result is not None and row_role == "diagnostic":
                required_drive = spur_result.p_rf_dbm
            if not mixers:
                rows.append(_make_row(metric, limit, None, force_not_applicable_reason="The signal path has no mixers."))
            elif bounds is None or required_drive is None:
                rows.append(_make_row(
                    metric, limit, None,
                    force_unevaluated_reason="Mixer spur audit and a required available RF stimulus level are needed.",
                ))
            elif (
                not math.isclose(spur_result.p_rf_dbm, required_drive, abs_tol=1e-9)
                or (spec is not None and spur_result.rtbw_hz != spec.rtbw_hz)
            ):
                rows.append(_make_row(metric, limit, None, row_cond_mismatch_override=True,
                                      extra_note="The spur audit RF stimulus or channel bandwidth differs from the requirement."))
            elif not np.array_equal(spur_result.freqs_rf_hz, freqs) or not np.any(in_band_mask):
                rows.append(_make_row(metric, limit, None, force_unevaluated_reason="Spur audit grid does not cover the requirement."))
            else:
                scoped = bounds[in_band_mask]
                if np.any(np.isnan(scoped)):
                    rows.append(_make_row(
                        metric, limit, None,
                        force_unevaluated_reason="Some in-channel mixer products lack an applicable suppression bound.",
                    ))
                elif np.all(np.isposinf(scoped)):
                    rows.append(_make_row(
                        metric, limit, None,
                        force_not_applicable_reason="No modeled signal-dependent mixer product falls within the channel.",
                    ))
                else:
                    scoped_freqs = freqs[in_band_mask]
                    limiting_index = int(np.argmin(scoped))
                    value = float(scoped[limiting_index])
                    if value < limit:
                        rows.append(_make_row(
                            metric, limit, None,
                            force_unevaluated_reason=(
                                f"The available {value:.2f} dB lower bound is below the required {limit:.2f} dB. "
                                "A stronger bound or direct verification is needed."
                            ),
                        ))
                    else:
                        rows.append(_audit_row(
                            metric, limit, value, spur_result.evaluated_temp_c, freq=float(scoped_freqs[limiting_index]),
                            note=f"RF stimulus {required_drive:g} dBm, RTBW {spur_result.rtbw_hz:g} Hz.",
                        ))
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
                rows.append(_spur_row(metric, limit, spur_result.fixed_spur_sfdr_db))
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
                rows.append(_spur_row(metric, limit, spur_result.image_rejection_db))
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
                    _audit_row(
                        metric,
                        limit,
                        float(lpi_result.worst_case_emission_dbm),
                        lpi_result.evaluated_temp_c,
                        note=extra_lpi,
                        missing_inputs=lpi_result.unevaluated_emitters,
                    )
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
                val, f_lim, t_lim, r_temps, r_tfull = _scoped_extrema(metric, "mds_elint_dbm", "max")
                rows.append(_make_row(metric, limit, val, limiting_freq_hz=f_lim, limiting_temp_c=t_lim, row_eval_temps=r_temps, row_temp_full=r_tfull, row_extrap=noise_extrap, row_unverified_source_stages=noise_unverified))
        elif metric == "ADC_CLIPPING_HEADROOM":
            if (
                adc_interface is None
                or not getattr(adc_interface, "headroom_available", False)
                or not math.isfinite(float(getattr(adc_interface, "clipping_margin_hard_db", float("nan"))))
            ):
                reason = (
                    getattr(adc_interface, "headroom_unavailable_reason", None)
                    if adc_interface is not None
                    else None
                ) or "ADC interface clipping headroom was not evaluated."
                rows.append(_make_row(metric, limit, None, force_unevaluated_reason=reason))
            else:
                hr_val = float(adc_interface.clipping_margin_hard_db)
                hr_temp = getattr(adc_interface, "evaluated_temp_c", None)
                hr_temps = (float(hr_temp),) if hr_temp is not None else eval_temps
                t_scope_hr = (
                    target_temp_scopes_c[metric]
                    if (target_temp_scopes_c is not None and metric in target_temp_scopes_c)
                    else req_t_span
                )
                hr_t_full = True if t_scope_hr is None else (
                    bool(hr_temps) and min(hr_temps) <= t_scope_hr[0] + 1e-6 and max(hr_temps) >= t_scope_hr[1] - 1e-6
                )
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        hr_val,
                        limiting_temp_c=float(hr_temp) if hr_temp is not None else None,
                        row_eval_temps=hr_temps,
                        row_temp_full=hr_t_full,
                        row_extrap=(
                            getattr(adc_interface, "stimulus_evidence_status", "IN_COVERAGE") != "IN_COVERAGE"
                            or getattr(adc_interface, "wideband_noise_evidence_status", "IN_COVERAGE") != "IN_COVERAGE"
                        ),
                    )
                )
        elif metric == "GROUP_DELAY_RIPPLE":
            gd_slice = _in_band_slice(casc.group_delay_tot_s)
            if any(w.code == "GROUP_DELAY_PHASE_UNDERSAMPLED" for w in casc.warnings):
                rows.append(_make_row(
                    metric, limit, None,
                    force_unevaluated_reason="Frequency spacing is inadequate for the modeled phase advance.",
                ))
            elif gd_slice is None or gd_slice.size < 2:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason="Need >= 2 frequency points to measure group-delay ripple.",
                    )
                )
            else:
                gd = np.asarray(gd_slice, dtype=float)
                ripple_ns = (
                    float((np.max(gd) - np.min(gd)) * 1e9) if (not has_osc and np.all(np.isfinite(gd))) else float("nan")
                )
                rows.append(_make_row(metric, limit, ripple_ns))
        elif metric == "RF_DELAY_PHASE":
            if coherence_result is None:
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        None,
                        force_unevaluated_reason="Coherence evaluation was not supplied.",
                    )
                )
            else:
                req_rtbw = float(rf_delay_rtbw_hz) if rf_delay_rtbw_hz is not None else (float(spec.rtbw_hz) if spec is not None else float(casc.rtbw_hz))
                eval_rtbw = float(casc.rtbw_hz)
                rtbw_mm = not math.isclose(eval_rtbw, req_rtbw, rel_tol=1e-9, abs_tol=1e-9)
                rf_ph = _in_band_slice(np.asarray(coherence_result.rf_coax_slope_phase_deg, dtype=float))
                coh_temps = tuple(float(t) for t in (coherence_result.evaluated_temp_corners_c or ()))
                t_scope_rf = (
                    target_temp_scopes_c[metric]
                    if (target_temp_scopes_c is not None and metric in target_temp_scopes_c)
                    else req_t_span
                )
                coh_t_full = True if t_scope_rf is None else (
                    bool(coh_temps) and min(coh_temps) <= t_scope_rf[0] + 1e-6 and max(coh_temps) >= t_scope_rf[1] - 1e-6
                )
                if rf_ph is not None and rf_ph.size > 0 and np.all(np.isfinite(rf_ph)):
                    idx_rf_max = int(np.argmax(rf_ph))
                    val_rf: float | None = float(rf_ph[idx_rf_max])
                    f_sub_rf = freqs[in_band_mask]
                    f_rf_lim: float | None = float(f_sub_rf[idx_rf_max]) if f_sub_rf.size > idx_rf_max else None
                    t_rf_lim: float | None = float(coh_temps[0]) if len(coh_temps) == 1 else None
                else:
                    val_rf = None
                    f_rf_lim = None
                    t_rf_lim = None
                rows.append(
                    _make_row(
                        metric,
                        limit,
                        val_rf,
                        limiting_freq_hz=f_rf_lim,
                        limiting_temp_c=t_rf_lim,
                        row_eval_temps=coh_temps,
                        row_temp_full=coh_t_full,
                        row_cond_mismatch_override=rtbw_mm,
                        row_eval_rtbw_hz=eval_rtbw,
                        row_req_rtbw_hz=req_rtbw,
                        extra_note=(
                            f"Evaluated at RTBW={eval_rtbw/1e6:.3g} MHz; target requires RTBW={req_rtbw/1e6:.3g} MHz."
                            if rtbw_mm
                            else None
                        ),
                    )
                )
        if row_role == "diagnostic" and len(rows) > row_before:
            rows[-1] = rows[-1].model_copy(update={"role": "diagnostic"})

    # Determine overall compliance status strictly from governing rows (most severe status wins)
    statuses = [
        r.status for r in rows if r.role == "governing" and r.status != ComplianceStatus.NOT_APPLICABLE
    ]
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
    elif ComplianceStatus.PROVISIONAL_ESTIMATED in statuses:
        overall = ComplianceStatus.PROVISIONAL_ESTIMATED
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
