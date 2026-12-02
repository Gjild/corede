"""Canonical SystemSuite evaluation orchestrator and governing compliance reducer.

Zero NiceGUI imports.
"""

from __future__ import annotations

from dataclasses import asdict
import math
from itertools import product
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from corede.engine.compliance import ComplianceStatus
from corede.engine.evidence import ArtifactMaterializer
from corede.engine.identity import canonical_digest, get_solver_version
from corede.engine.suite_adapter import (
    MemberEvalBundle,
    SamplePointEval,
    collect_exact_member_breakpoints_hz,
    evaluate_member_exact_samples,
    resolve_chain_embedded_only,
)
from corede.engine.suite_codec import (
    compute_authoring_checkpoint,
    compute_joint_acquisition_basis_revision,
    compute_power_basis_revision,
    compute_suite_run_id,
    compute_window_basis_revision,
    get_solver_code_revision,
)
from corede.engine.suite_models import (
    ChassisPowerEntry,
    ChassisPowerRequirement,
    ExternalObligationRequirement,
    JointAcquisitionDeclaration,
    OperatingCase,
    OperatingCondition,
    OperatingConfiguration,
    SampledTargetRequirement,
    Service,
    StaticHandoffRequirement,
    SuiteBrief,
    SystemInterface,
    SystemSuite,
    WindowObservation,
)
from corede.engine.suite_routing import (
    DetectedSeam,
    ServiceRoutingResult,
    evaluate_tuner_assignment,
    generate_requirement_sample_plan,
    intersect_intervals,
    lookup_atom_owner,
    normalize_intervals_union,
    resolve_service_routing,
    scoped_routing_gaps,
)

_PRECEDENCE: dict[ComplianceStatus, int] = {
    ComplianceStatus.INVALID: 8,
    ComplianceStatus.FAIL: 7,
    ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH: 6,
    ComplianceStatus.PROVISIONAL_EXTRAPOLATED: 5,
    ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE: 4,
    ComplianceStatus.PROVISIONAL_ESTIMATED: 3,
    ComplianceStatus.UNEVALUATED: 2,
    ComplianceStatus.PASS: 1,
    ComplianceStatus.NOT_APPLICABLE: 0,
}


def _fmt_mhz(freq_hz: float) -> str:
    """Format Hz as concise MHz without unnecessary trailing decimal zeros."""
    val = float(freq_hz) / 1e6
    return f"{val:.6f}".rstrip("0").rstrip(".")


def reduce_suite_statuses(statuses: Sequence[ComplianceStatus]) -> ComplianceStatus:
    """Reduce applicable governing row statuses using Corede ComplianceStatus precedence."""
    applicable = [s for s in statuses if s != ComplianceStatus.NOT_APPLICABLE]
    if not applicable:
        return ComplianceStatus.UNEVALUATED
    return max(applicable, key=lambda s: _PRECEDENCE.get(s, 0))


class SuiteComplianceRow(BaseModel):
    """Single governing, diagnostic, or exploratory requirement row in SuiteEvaluationRecord."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    row_id: str
    parent_requirement_id: str
    method: str
    scope_label: str
    case_id: str | None = None
    config_id: str | None = None
    condition_ids: list[str] = Field(default_factory=list)
    service_id: str | None = None
    instance_id: str | None = None
    interface_id: str | None = None
    plane_id: str | None = None
    role: Literal["governing", "diagnostic", "exploratory"] = "governing"
    status: ComplianceStatus
    reason: str
    qualification: str = "supported"
    value: float | None = None
    limit: float | None = None
    unit: str | None = None
    signed_margin: float | None = None
    limiting_freq_hz: float | None = None
    limiting_temp_c: float | None = None
    limiting_condition_id: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    member_eval_ids: list[str] = Field(default_factory=list)
    exploratory_note: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class SuiteSamplePointRecord(BaseModel):
    """Single evaluated sample coordinate for a service metric."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    freq_hz: float
    temp_c: float
    value: float | None
    status: str
    mandatory: bool
    is_estimated: bool = False
    plane_mapped: bool = True
    instance_id: str | None = None
    interface_id: str | None = None
    reason: str = ""


def chassis_power_next_action(
    status: ComplianceStatus,
    margin_w: float | None,
    *,
    adverse_nominal_subtotal: bool = False,
    value_kind: str | None = None,
) -> str:
    if status == ComplianceStatus.PASS:
        return "Chassis power limit satisfied."
    if status == ComplianceStatus.FAIL:
        return "Reduce chassis power and verify the applicable lower bound."
    if status == ComplianceStatus.PROVISIONAL_ESTIMATED and margin_w is not None and margin_w < 0:
        return "Investigate the estimated exceedance. Reduce draw or establish applicable chassis power bounds."
    if status == ComplianceStatus.PROVISIONAL_ESTIMATED and value_kind == "declared_upper_bound":
        return "Declared upper bound satisfies the limit provisionally; measure hardware DC power to verify."
    if status == ComplianceStatus.UNEVALUATED and adverse_nominal_subtotal:
        return "Investigate the over-budget nominal subtotal and complete the missing load evidence."
    return "Establish an admissible upper bound for the required chassis loads and conditions, and resolve any conflicting entries."


class SuiteSampleTrace(BaseModel):
    """Evaluated coordinates for one (service_id, requirement_id, metric, temp_c)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    service_id: str
    requirement_id: str
    metric: Literal["MDS", "SFDR3", "NF_IEEE", "G_T", "IMAGE_REJECTION"]
    temp_c: float
    unit: str
    required_plane_id: str
    points: list[SuiteSamplePointRecord] = Field(default_factory=list)


class SuiteMemberDiagnostic(BaseModel):
    """Advisory member-level RF physics or frequency-plan diagnostic surfaced at suite altitude."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    definition_id: str
    instance_id: str
    instance_label: str
    service_id: str | None = None
    severity: Literal["info", "warning", "critical"] = "warning"
    code: str
    stage_id: str | None = None
    freq_hz: float | None = None
    message: str
    source: Literal["cascade", "frequency_plan", "diagnostic_audit", "adc", "coherence"] = "cascade"


class SuiteMemberHeadroomSummary(BaseModel):
    """Evaluated worst-case ADC clipping headroom summary for one member instance."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    definition_id: str
    instance_id: str
    instance_label: str
    service_id: str
    clipping_margin_hard_db: float | None = None
    clipping_margin_stat_db: float | None = None
    ref_freq_hz: float | None = None
    limiting_temp_c: float | None = None
    p_avail_dbm: float | None = None
    available: bool = False


class SuiteSeamPairIssue(BaseModel):
    """Admission issue on one or both sides of an exact metric pair."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    temp_c: float
    from_reason: str | None = None
    to_reason: str | None = None


class SuiteSeamSummary(BaseModel):
    """Evaluated static handoff summary at one seam."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    requirement_id: str
    service_id: str
    seam_freq_hz: float
    from_instance_id: str
    from_interface_id: str
    to_instance_id: str
    to_interface_id: str
    check_kind: str
    metric: str | None = None
    status: ComplianceStatus
    value: float | None = None
    limit: float | None = None
    signed_margin: float | None = None
    from_value: float | None = None
    to_value: float | None = None
    limiting_temp_c: float | None = None
    reason: str = ""
    pair_issues: list[SuiteSeamPairIssue] = Field(default_factory=list)


def _seam_sample_issue(sample: SamplePointEval | None, *, admit_estimated: bool) -> str | None:
    if sample is None:
        return "Exact sample unavailable."
    if sample.status != "admissible":
        return sample.reason or f"Sample status: {sample.status}."
    if sample.is_estimated and not admit_estimated:
        return "Estimated seam sample excluded by the requirement."
    return None


class SuitePowerScopeSummary(BaseModel):
    """Evaluated steady-state chassis power summary for one (case_id, condition_id)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    requirement_id: str
    boundary_id: str
    case_id: str
    config_id: str | None = None
    condition_id: str
    limit_w: float
    expected_owners: list[str] = Field(default_factory=list)
    unresolved_owners: list[str] = Field(default_factory=list)
    missing_upper_owners: list[str] = Field(default_factory=list)
    has_conflict: bool = False
    zero_draw_declared: bool = False
    value_kind: Literal[
        "complete_upper_bound",
        "declared_upper_bound",
        "lower_bound_violation",
        "lower_subtotal_incomplete",
        "nominal_estimate",
        "interval_open",
        "conflict",
        "unavailable",
    ] = "unavailable"
    owner_breakdown: list[dict[str, Any]] = Field(default_factory=list)
    lower_bound_w: float | None = None
    upper_bound_w: float | None = None
    nominal_estimate_w: float | None = None
    nominal_subtotal_w: float | None = Field(default=None, exclude_if=lambda value: value is None)
    missing_nominal_owners: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    stale_nominal_owners: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    status: ComplianceStatus
    reason: str = ""
    evidence_refs: list[str] = Field(default_factory=list)


class SuiteExportContext(BaseModel):
    """Export-time freshness and stale context metadata (outside numerical run ID)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    export_state: Literal["fresh", "stale_edited", "stale_eval_pending", "stale_eval_failed"]
    is_stale: bool
    stale_reason: str | None = None
    current_authoring_checkpoint: str | None = None
    last_eval_error: str | None = None


class SuiteRoutingSummary(BaseModel):
    """Serializable routing summary for one service."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    service_id: str
    case_id: str
    normalized_union_hz: list[tuple[float, float]]
    selected_spans: list[dict[str, Any]]
    uncovered_spans: list[dict[str, Any]]
    unresolved_spans: list[dict[str, Any]]
    seams: list[dict[str, Any]]
    is_fully_allocated: bool


class SuiteEvaluationRecord(BaseModel):
    """Canonical SystemSuite evaluation output shared across Python, CLI, browser, and HTML report."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    format: Literal["corede.suite_result"] = "corede.suite_result"
    result_version: Literal[1] = 1
    suite_id: str
    lineage_id: str
    suite_name: str
    engineering_question: str | None = None
    frozen_brief: SuiteBrief | None = None
    instance_labels: dict[str, str] = Field(default_factory=dict)
    interface_labels: dict[str, str] = Field(default_factory=dict)
    authoring_checkpoint: str
    suite_run_id: str
    solver_code_revision: str
    package_version: str = Field(default_factory=get_solver_version)
    evaluated_case_ids: list[str] = Field(default_factory=list)
    omitted_required_case_ids: list[str] = Field(default_factory=list)
    overall_status: ComplianceStatus = ComplianceStatus.UNEVALUATED
    governing_rows: list[SuiteComplianceRow] = Field(default_factory=list)
    diagnostic_rows: list[SuiteComplianceRow] = Field(default_factory=list)
    exploratory_rows: list[SuiteComplianceRow] = Field(default_factory=list)
    routing_by_service: dict[str, SuiteRoutingSummary] = Field(default_factory=dict)
    sample_traces: list[SuiteSampleTrace] = Field(default_factory=list)
    diagnostic_traces: list[SuiteSampleTrace] = Field(default_factory=list, exclude_if=lambda value: not value)
    member_diagnostics: list[SuiteMemberDiagnostic] = Field(default_factory=list, exclude_if=lambda value: not value)
    member_headroom: list[SuiteMemberHeadroomSummary] = Field(default_factory=list, exclude_if=lambda value: not value)
    seam_summaries: list[SuiteSeamSummary] = Field(default_factory=list)
    power_summaries: list[SuitePowerScopeSummary] = Field(default_factory=list)
    effective_member_inputs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    member_eval_ids: dict[str, list[str]] = Field(default_factory=dict)
    observation_digests: list[dict[str, Any]] = Field(default_factory=list)
    observation_ledger: list[dict[str, Any]] = Field(default_factory=list)
    unmapped_brief_clauses: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    export_context: SuiteExportContext | None = None


def _condition_attrs_match(
    cond: OperatingCondition,
    entry_match: Mapping[str, Any],
) -> bool:
    """Verify typed operating attributes in ``entry_match`` against ``cond``."""
    for k, v in entry_match.items():
        if k == "temp_c":
            if cond.temp_c is not None and float(v) != float(cond.temp_c):
                return False
            if cond.temp_span_c is not None and not (cond.temp_span_c[0] <= float(v) <= cond.temp_span_c[1]):
                return False
        elif k in ("supply_v", "dwell_label", "tuning_activity", "load_profile"):
            c_val = getattr(cond, k, None)
            if c_val is not None and v != c_val:
                return False
        elif k in cond.parameters and cond.parameters[k] != v:
            return False
    return True


def _condition_matches_entry(
    cond: OperatingCondition,
    entry_cond_ids: Sequence[str],
    entry_match: Mapping[str, Any],
    case_conditions_by_id: Mapping[str, OperatingCondition],
    *,
    is_power_envelope_entry: bool = False,
) -> bool:
    """Check condition applicability via explicit ID/envelope coverage AND typed attributes."""
    id_ok = cond.condition_id in entry_cond_ids
    if not id_ok:
        for cid in entry_cond_ids:
            c_cov = case_conditions_by_id.get(cid)
            if c_cov is not None and c_cov.kind == "bounded_envelope" and cond.condition_id in c_cov.covers_condition_ids:
                id_ok = True
                break
    if not id_ok:
        return False

    return _condition_attrs_match(cond, entry_match)


def _legacy_evidence_scope_is_ambiguous(
    suite: SystemSuite,
    evidence: WindowObservation | ChassisPowerEntry,
) -> bool:
    """Legacy IDs can identify one case in a configuration, or need explicit scope."""
    if evidence.case_id is not None or not evidence.condition_ids:
        return False
    case_ids = {
        assignment.case_id for assignment in suite.case_assignments
        if assignment.config_id == evidence.config_id
    }
    seen: set[str] = set()
    for case in suite.brief.cases:
        if case.case_id not in case_ids:
            continue
        for condition in case.conditions:
            if condition.condition_id not in evidence.condition_ids or not _condition_attrs_match(condition, evidence.condition_match):
                continue
            if condition.condition_id in seen:
                return True
            seen.add(condition.condition_id)
    return False


def _origin_admitted(origin: str, *, measured_only: bool, allow_modeled: bool = False) -> bool:
    if origin in ("synthetic", "unknown"):
        return False
    if measured_only:
        return origin == "measured"
    if allow_modeled:
        return origin in ("measured", "engineering_judgment", "modeled")
    return origin in ("measured", "engineering_judgment")


def centered_window_support(lo_hz: float, hi_hz: float, width_hz: float) -> tuple[float, float] | None:
    """Return complete-window centers inside one contiguous usable RF interval."""
    half_width = 0.5 * width_hz
    lo_center, hi_center = lo_hz + half_width, hi_hz - half_width
    return (lo_center, hi_center) if lo_center <= hi_center else None


def _compute_window_support_for_path(
    suite: SystemSuite,
    case: OperatingCase,
    svc: Service,
    config_id: str,
    instance_id: str,
    interface_id: str,
    condition_id: str,
    required_centers_spans: Sequence[tuple[float, float]],
    *,
    measured_only: bool = False,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]], list[str], list[str]]:
    """Return (supported_ivs, excluded_ivs, disputed_ivs, obs_refs, reasons) on owned intervals."""
    ws = svc.window_spec
    assert ws is not None
    w_req = ws.required_window_hz
    measured_only = measured_only or ws.evidence_policy == "measured_only"
    conds_by_id = {c.condition_id: c for c in case.conditions}
    cond = conds_by_id.get(condition_id)
    if cond is None:
        return [], [], [], [], [f"Unknown condition_id '{condition_id}'."]

    expected_rev_cache: dict[tuple[str, str, str | None, tuple[str, ...]], str] = {}
    usable_groups: dict[tuple[str, str | None], list[tuple[float, float]]] = {}
    verified_pts: list[float] = []
    excluded_ivs: list[tuple[float, float]] = []
    exhaustive_support_ivs: list[tuple[float, float]] = []
    has_exhaustive_bound = False
    obs_refs: list[str] = []
    reasons: list[str] = []

    for obs in suite.verification_inputs.window_observations:
        if obs.instance_id != instance_id or obs.interface_id != interface_id or obs.config_id != config_id:
            continue
        if obs.case_id is not None and obs.case_id != case.case_id:
            continue
        if not _condition_matches_entry(cond, obs.condition_ids, obs.condition_match, conds_by_id):
            continue
        if _legacy_evidence_scope_is_ambiguous(suite, obs):
            reasons.append(f"Observation '{obs.observation_id}' has ambiguous conditions. Select an explicit case.")
            continue
        if obs.plane_id != svc.required_plane_id:
            reasons.append(f"Observation '{obs.observation_id}' plane '{obs.plane_id}' != '{svc.required_plane_id}'.")
            continue
        if not obs.covers_full_path:
            reasons.append(f"Observation '{obs.observation_id}' does not cover full acquisition path.")
            continue
        if obs.criterion != ws.acceptance_criterion:
            reasons.append(f"Observation '{obs.observation_id}' criterion '{obs.criterion}' != '{ws.acceptance_criterion}'.")
            continue
        if not _origin_admitted(obs.origin, measured_only=measured_only):
            reasons.append(f"Observation '{obs.observation_id}' origin '{obs.origin}' is inadmissible.")
            continue
        if not obs.source_ref.strip():
            reasons.append(
                f"Observation '{obs.observation_id}' lacks a traceable source citation "
                "(unverified provenance — add source_ref to govern)."
            )
            continue
        rev_key = (obs.criterion, obs.acquisition_setting, obs.case_id, tuple(sorted(obs.condition_ids)))
        if rev_key not in expected_rev_cache:
            expected_rev_cache[rev_key] = compute_window_basis_revision(
                suite,
                instance_id=instance_id,
                interface_id=interface_id,
                config_id=config_id,
                plane_id=svc.required_plane_id,
                criterion=obs.criterion,
                acquisition_setting=obs.acquisition_setting,
                condition_ids=obs.condition_ids,
                case_id=obs.case_id,
            )
        if not (obs.basis_revision or "").strip():
            reasons.append(
                f"Observation '{obs.observation_id}' is an incomplete draft "
                "(missing required fields such as observed window width) and cannot govern."
            )
            continue
        if obs.basis_revision != expected_rev_cache[rev_key]:
            reasons.append(f"Observation '{obs.observation_id}' is stale against current hardware/config basis.")
            continue

        if obs.support_mode == "usable_rf_intervals":
            if obs.observed_window_hz is not None and obs.observed_window_hz < w_req:
                reasons.append(
                    f"Observation '{obs.observation_id}' observed_window_hz ({obs.observed_window_hz:.3e}) < required ({w_req:.3e})."
                )
                continue
            grp_key = (
                obs.acquisition_setting,
                obs.jointly_usable_group if obs.jointly_usable_group is not None else f"__solo_{obs.observation_id}",
            )
            for iv in obs.intervals_hz:
                usable_groups.setdefault(grp_key, []).append((iv.f_min_hz, iv.f_max_hz))
        elif obs.support_mode == "verified_centers":
            if obs.observed_window_hz is None or obs.observed_window_hz < w_req:
                reasons.append(
                    f"Observation '{obs.observation_id}' observed_window_hz insufficient for required width {w_req:.3e} Hz."
                )
                continue
            verified_pts.extend(obs.centers_hz)
            for iv in obs.intervals_hz:
                usable_groups.setdefault((f"__direct_{obs.observation_id}", None), []).append((iv.f_min_hz, iv.f_max_hz))
        elif obs.support_mode == "explicit_exclusion":
            if obs.observed_window_hz is not None and obs.observed_window_hz > w_req:
                reasons.append(
                    f"Exclusion '{obs.observation_id}' applies to wider window ({obs.observed_window_hz:.3e} Hz > {w_req:.3e} Hz)."
                )
                continue
            for iv in obs.intervals_hz:
                excluded_ivs.append((iv.f_min_hz, iv.f_max_hz))
            for f in obs.centers_hz:
                excluded_ivs.append((f, f))
        elif obs.support_mode == "exhaustive_support_bound":
            if obs.observed_window_hz is not None and obs.observed_window_hz > w_req:
                reasons.append(
                    f"Exhaustive bound '{obs.observation_id}' applies to wider window ({obs.observed_window_hz:.3e} Hz > {w_req:.3e} Hz)."
                )
                continue
            has_exhaustive_bound = True
            for iv in obs.intervals_hz:
                if centers := centered_window_support(iv.f_min_hz, iv.f_max_hz, w_req):
                    exhaustive_support_ivs.append(centers)
        obs_refs.append(obs.observation_id)

    raw_supported: list[tuple[float, float]] = []
    for grp_key, ivs in usable_groups.items():
        merged = normalize_intervals_union(ivs)
        if grp_key[0].startswith("__direct_"):
            raw_supported.extend(merged)
        else:
            for lo, hi in merged:
                if centers := centered_window_support(lo, hi, w_req):
                    raw_supported.append(centers)
    for f in verified_pts:
        raw_supported.append((f, f))

    supported_union = normalize_intervals_union(raw_supported)
    supported_owned = intersect_intervals(supported_union, list(required_centers_spans))

    if has_exhaustive_bound:
        exh_union = normalize_intervals_union(exhaustive_support_ivs)
        # Anything in required_centers_spans outside exh_union is excluded
        for r_lo, r_hi in required_centers_spans:
            cur = r_lo
            for e_lo, e_hi in exh_union:
                if e_hi < cur:
                    continue
                if e_lo > r_hi:
                    break
                if e_lo > cur:
                    excluded_ivs.append((cur, math.nextafter(e_lo, -math.inf)))
                cur = math.nextafter(e_hi, math.inf)
                if cur > r_hi:
                    break
            if cur <= r_hi:
                excluded_ivs.append((cur, r_hi))

    excluded_union = normalize_intervals_union(excluded_ivs)
    excluded_owned = intersect_intervals(excluded_union, list(required_centers_spans))

    disputed = intersect_intervals(supported_owned, excluded_owned)
    # Remove disputed from pure supported/excluded
    return supported_owned, excluded_owned, disputed, obs_refs, reasons


def _subtract_intervals(base: Sequence[tuple[float, float]], cut: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Subtract closed/point intervals ``cut`` from ``base`` (approximating open boundaries cleanly)."""
    if not cut:
        return list(base)
    out: list[tuple[float, float]] = []
    for b_lo, b_hi in base:
        if b_lo == b_hi:
            if not any(c_lo <= b_lo <= c_hi for c_lo, c_hi in cut):
                out.append((b_lo, b_hi))
            continue
        cur = b_lo
        for c_lo, c_hi in cut:
            if c_hi <= cur:
                continue
            if c_lo >= b_hi:
                break
            if c_lo > cur:
                out.append((cur, min(b_hi, c_lo)))
            cur = max(cur, c_hi)
            if cur >= b_hi:
                break
        if cur < b_hi:
            out.append((cur, b_hi))
    return out


def _evaluate_window_for_service(
    suite: SystemSuite,
    case: OperatingCase,
    svc: Service,
    routing: ServiceRoutingResult,
    config_id: str | None,
) -> tuple[ComplianceStatus, str, list[str], dict[str, Any]]:
    ws = svc.window_spec
    if ws is None:
        return ComplianceStatus.NOT_APPLICABLE, "No window_spec configured.", [], {}
    if not ws.required_condition_ids:
        return ComplianceStatus.UNEVALUATED, "WindowSpec has no required_condition_ids.", [], {}
    if config_id is None:
        return ComplianceStatus.UNEVALUATED, f"Case '{case.case_id}' has no assigned configuration.", [], {}

    all_obs_refs: list[str] = []
    all_reasons: list[str] = []
    per_cond: dict[str, Any] = {}
    has_exclusion = False
    has_pending = False

    # Group owned atoms (point and open_span) by physical path so endpoints never leak across routes
    atoms_by_path: dict[tuple[str, str], list[Any]] = {}
    for atom in routing.atoms:
        if atom.status == "owned" and atom.instance_id is not None and atom.interface_id is not None:
            atoms_by_path.setdefault((atom.instance_id, atom.interface_id), []).append(atom)

    for cid in ws.required_condition_ids:
        if routing.has_uncovered:
            has_pending = True
            all_reasons.append("Service has uncovered allocation gaps.")
        if routing.has_unresolved:
            has_pending = True
            all_reasons.append("Service has unresolved route ownership.")

        buckets: dict[str, list[tuple[float, float]]] = {
            name: [] for name in ("supported", "excluded", "disputed", "pending")
        }
        by_path: list[dict[str, Any]] = []

        for (iid, ifid), path_atoms in sorted(atoms_by_path.items()):
            path_closed_ivs = [(atom.f_lo_hz, atom.f_hi_hz) for atom in path_atoms]
            supported, excluded, _, refs, reasons = _compute_window_support_for_path(
                suite, case, svc, config_id, iid, ifid, cid, path_closed_ivs
            )
            all_obs_refs.extend(refs)
            all_reasons.extend(reasons)
            path_scope: dict[str, Any] = {
                "instance_id": iid, "interface_id": ifid, "observation_ids": refs,
                "notes": sorted(set(reasons)), "segments": [],
            }
            by_path.append(path_scope)

            def add_segment(lo: float, hi: float) -> None:
                has_support = any(left <= lo and hi <= right for left, right in supported)
                has_exclusion = any(left <= lo and hi <= right for left, right in excluded)
                if has_support and has_exclusion:
                    status = "disputed"
                elif has_exclusion:
                    status = "excluded"
                else:
                    status = "supported" if has_support else "pending"
                buckets[status].append((lo, hi))
                path_scope["segments"].append({
                    "status": status, "f_lo_hz": lo, "f_hi_hz": hi,
                    "include_lo": lo == hi, "include_hi": lo == hi,
                })

            for atom in path_atoms:
                lo, hi = atom.f_lo_hz, atom.f_hi_hz
                if lo == hi:
                    add_segment(lo, hi)
                    continue
                interior = sorted({
                    edge for interval in (*supported, *excluded) for edge in interval if lo < edge < hi
                })
                for left, right in zip([lo, *interior], [*interior, hi], strict=True):
                    if math.nextafter(left, right) < right:
                        add_segment(left, right)
                for point in interior:
                    add_segment(point, point)

            merged: list[dict[str, Any]] = []
            for segment in sorted(path_scope["segments"], key=lambda item: (item["f_lo_hz"], item["f_hi_hz"])):
                previous = merged[-1] if merged else None
                if (previous and previous["status"] == segment["status"]
                        and previous["f_hi_hz"] == segment["f_lo_hz"]
                        and (previous["include_hi"] or segment["include_lo"])):
                    previous.update(f_hi_hz=segment["f_hi_hz"], include_hi=segment["include_hi"])
                else:
                    merged.append(segment)
            path_scope["segments"] = merged

        if buckets["excluded"]:
            has_exclusion = True
        if buckets["disputed"]:
            has_pending = True
            all_reasons.append(f"Conflicting window support and exclusion at condition '{cid}'.")
        if buckets["pending"] or not atoms_by_path:
            has_pending = True

        per_cond[cid] = {
            **{name: normalize_intervals_union(intervals) for name, intervals in buckets.items()},
            "paths": by_path,
        }

    if has_exclusion:
        return (
            ComplianceStatus.FAIL,
            "Instantaneous window excluded at required center(s)/condition(s).",
            sorted(set(all_obs_refs)),
            {"per_condition": per_cond, "notes": sorted(set(all_reasons))},
        )
    if has_pending or not routing.is_fully_allocated:
        msg = "; ".join(sorted(set(all_reasons))) or "Instantaneous window support is pending/incomplete."
        return (
            ComplianceStatus.UNEVALUATED,
            msg,
            sorted(set(all_obs_refs)),
            {"per_condition": per_cond, "notes": sorted(set(all_reasons))},
        )
    return (
        ComplianceStatus.PASS,
        f"Full {ws.required_window_hz / 1e6:.3f} MHz window supported across all required centers and conditions.",
        sorted(set(all_obs_refs)),
        {"per_condition": per_cond},
    )


def _evaluate_joint_acquisition_for_case(
    suite: SystemSuite,
    case: OperatingCase,
    services: Sequence[Service],
    routings: Mapping[str, ServiceRoutingResult],
    config_id: str | None,
) -> tuple[ComplianceStatus, str, list[str]]:
    if case.acquisition_mode != "simultaneous_independent":
        return ComplianceStatus.NOT_APPLICABLE, "Case is not simultaneous_independent.", []
    if config_id is None:
        return ComplianceStatus.UNEVALUATED, f"Case '{case.case_id}' has no assigned configuration.", []

    case_svcs = [s for s in services if s.case_id == case.case_id]
    req_cids: set[str] = set()
    measured_only = False
    for s in case_svcs:
        req_cids.update(s.joint_acquisition_condition_ids)
        if s.joint_acquisition_policy == "measured_only":
            measured_only = True
    if not req_cids:
        return ComplianceStatus.UNEVALUATED, "No joint_acquisition_condition_ids declared.", []

    # Required path pairs across services
    svc_paths: list[list[tuple[str, str]]] = [sorted(routings[s.service_id].owned_paths) for s in case_svcs]
    if any(not p for p in svc_paths):
        return ComplianceStatus.UNEVALUATED, "Cannot verify joint acquisition with missing owned paths.", []

    conds_by_id = {c.condition_id: c for c in case.conditions}
    refs: list[str] = []
    notes: list[str] = []

    has_conflict = False
    all_covered = True
    for cid in sorted(req_cids):
        cond = conds_by_id.get(cid)
        if cond is None:
            all_covered = False
            notes.append(f"Unknown condition_id '{cid}'.")
            continue
        for combination in product(*svc_paths):
            # Each service makes its own tuning demand, even when two demands select the same path.
            combo = set(combination)
            distinct_tuners = len({iid for iid, _ in combination}) == len(combination)
            if not distinct_tuners:
                notes.append("Joint support cannot be established for simultaneous demands on the same tuner.")
            combo_supported = False
            for decl in suite.verification_inputs.joint_acquisition_declarations:
                if decl.outcome == "unasserted":
                    notes.append(f"Declaration '{decl.declaration_id}' has unasserted outcome (incomplete draft).")
                    continue
                if decl.case_id != case.case_id or decl.config_id != config_id:
                    continue
                if not _condition_matches_entry(cond, decl.condition_ids, decl.condition_match, conds_by_id):
                    continue
                if not _origin_admitted(decl.origin, measured_only=measured_only):
                    notes.append(f"Declaration '{decl.declaration_id}' origin '{decl.origin}' is inadmissible.")
                    continue
                if not decl.source_ref.strip():
                    notes.append(
                        f"Declaration '{decl.declaration_id}' lacks a traceable source citation "
                        "(unverified provenance — add source_ref to govern)."
                    )
                    continue
                exp_rev = compute_joint_acquisition_basis_revision(
                    suite,
                    case_id=decl.case_id,
                    config_id=decl.config_id,
                    path_pairs=decl.path_pairs,
                    shared_resource_ids=decl.shared_resource_ids,
                    condition_ids=decl.condition_ids,
                )
                if decl.basis_revision != exp_rev:
                    notes.append(f"Declaration '{decl.declaration_id}' is stale.")
                    continue
                decl_set = set(decl.path_pairs)
                if combo.issubset(decl_set):
                    refs.append(decl.declaration_id)
                    if decl.outcome == "conflict":
                        has_conflict = True
                    elif decl.outcome == "supported" and distinct_tuners:
                        combo_supported = True
            if not combo_supported:
                all_covered = False

    if has_conflict:
        return ComplianceStatus.FAIL, "Admissible joint acquisition conflict on required path combination.", sorted(set(refs))
    incomplete_svcs = [s.service_id for s in case_svcs if not routings[s.service_id].is_fully_allocated]
    if incomplete_svcs:
        return (
            ComplianceStatus.UNEVALUATED,
            f"Joint acquisition incomplete because service(s) have uncovered or unresolved centers: {', '.join(incomplete_svcs)}.",
            sorted(set(refs)),
        )
    if not all_covered:
        msg = "; ".join(sorted(set(notes))) or "Joint acquisition declaration missing or incomplete for required combinations."
        return ComplianceStatus.UNEVALUATED, msg, sorted(set(refs))
    return ComplianceStatus.PASS, "All required simultaneous path combinations are jointly supported.", sorted(set(refs))


def power_entry_bounds(e: ChassisPowerEntry) -> tuple[float | None, float | None, float | None]:
    """Return the entry's lower bound, upper bound, and nominal value before scope admission."""
    if e.bound_kind == "interval":
        return e.lower_w, e.upper_w, None
    if e.bound_kind == "exact":
        return e.power_w, e.power_w, None
    if e.bound_kind == "upper":
        if e.uncertainty_plus_minus_w is not None and not e.uncertainty_admissible_as_bound:
            return None, None, e.power_w
        u = e.uncertainty_plus_minus_w or 0.0
        return None, (e.power_w or 0.0) + u, None
    if e.bound_kind == "lower":
        if e.uncertainty_plus_minus_w is not None and not e.uncertainty_admissible_as_bound:
            return None, None, e.power_w
        u = e.uncertainty_plus_minus_w or 0.0
        return max(0.0, (e.power_w or 0.0) - u), None, None
    if e.bound_kind == "nominal":
        if e.uncertainty_plus_minus_w is not None and e.uncertainty_admissible_as_bound:
            u = e.uncertainty_plus_minus_w
            return max(0.0, (e.power_w or 0.0) - u), (e.power_w or 0.0) + u, e.power_w
        return None, None, e.power_w
    return None, None, None


def _evaluate_chassis_power_req(
    suite: SystemSuite,
    req: ChassisPowerRequirement,
    cases_by_id: Mapping[str, OperatingCase],
    assignments_by_case: Mapping[str, str | None],
) -> tuple[ComplianceStatus, str, float | None, float | None, str | None, str | None, list[SuitePowerScopeSummary], list[str]]:
    boundary_id = req.boundary_id
    expected_owners = sorted(
        [i.instance_id for i in suite.instances if i.chassis_membership == "included"]
        + [r.resource_id for r in suite.resources if r.chassis_membership == "included"]
    )
    unresolved_owners = sorted(
        [i.instance_id for i in suite.instances if i.chassis_membership == "unresolved"]
        + [r.resource_id for r in suite.resources if r.chassis_membership == "unresolved"]
    )
    expected_set = set(expected_owners)
    owner_labels = {owner.instance_id: owner.label for owner in suite.instances}
    owner_labels.update({owner.resource_id: owner.label for owner in suite.resources})

    summaries: list[SuitePowerScopeSummary] = []
    all_refs: list[str] = []
    rev_cache: dict[tuple[Any, ...], str] = {}

    worst_val: float | None = None
    worst_margin: float | None = None
    lim_case: str | None = None
    lim_cond: str | None = None

    for case_id in sorted(req.case_condition_scopes):
        cond_ids = req.case_condition_scopes[case_id]
        case = cases_by_id[case_id]
        conds_by_id = {c.condition_id: c for c in case.conditions}
        cfg_id = assignments_by_case.get(case_id)

        if not cond_ids:
            summaries.append(
                SuitePowerScopeSummary(
                    requirement_id=req.requirement_id,
                    boundary_id=boundary_id,
                    case_id=case_id,
                    config_id=cfg_id,
                    condition_id="<none>",
                    limit_w=req.max_power_w,
                    expected_owners=expected_owners,
                    unresolved_owners=unresolved_owners,
                    status=ComplianceStatus.UNEVALUATED,
                    reason="No required power condition_ids specified for case.",
                )
            )
            continue

        for cid in sorted(cond_ids):
            cond = conds_by_id.get(cid)
            if cond is None or cfg_id is None:
                summaries.append(
                    SuitePowerScopeSummary(
                        requirement_id=req.requirement_id,
                        boundary_id=boundary_id,
                        case_id=case_id,
                        config_id=cfg_id,
                        condition_id=cid,
                        limit_w=req.max_power_w,
                        expected_owners=expected_owners,
                        unresolved_owners=unresolved_owners,
                        status=ComplianceStatus.UNEVALUATED,
                        reason=f"Missing case assignment or unknown condition '{cid}'.",
                    )
                )
                continue

            wb_lo: float | None = None
            wb_hi: float | None = None
            wb_hi_declared = False
            wb_complete = False
            wb_nom: float | None = None
            own_lo: dict[str, float] = {}
            own_hi: dict[str, float] = {}
            own_hi_declared: dict[str, bool] = {}
            own_nom: dict[str, float] = {}
            stale_nom: set[str] = set()
            refs: list[str] = []
            conflict = False
            notes: list[str] = []

            for e in suite.verification_inputs.chassis_power_entries:
                if e.bound_kind == "unasserted":
                    notes.append(f"Power entry '{e.entry_id}' has no asserted bound (incomplete draft).")
                    continue
                if e.boundary_id != boundary_id or e.config_id != cfg_id:
                    continue
                if e.case_id is not None and e.case_id != case.case_id:
                    continue
                if cond.kind == "bounded_envelope" and not e.applies_to_envelope:
                    # Point observation inside an envelope cannot contribute to an upper bound across the envelope;
                    # however, a single admissible lower bound at a point inside the envelope CAN establish failure
                    # provided its typed operating attributes match both the envelope and the matched child condition.
                    matched_children = [
                        conds_by_id[c_id]
                        for c_id in e.condition_ids
                        if c_id in cond.covers_condition_ids and c_id in conds_by_id
                    ]
                    if not (matched_children and e.bound_kind in ("lower", "interval", "exact")):
                        continue
                    if not _condition_attrs_match(cond, e.condition_match):
                        continue
                    if not any(
                        _condition_attrs_match(child, e.condition_match)
                        and (child.temp_c is None or cond.temp_span_c is None or (cond.temp_span_c[0] <= child.temp_c <= cond.temp_span_c[1]))
                        and (child.supply_v is None or cond.supply_v is None or child.supply_v == cond.supply_v)
                        for child in matched_children
                    ):
                        continue
                elif not _condition_matches_entry(cond, e.condition_ids, e.condition_match, conds_by_id, is_power_envelope_entry=True):
                    continue

                if _legacy_evidence_scope_is_ambiguous(suite, e):
                    notes.append(f"Power entry '{e.entry_id}' has ambiguous conditions. Select an explicit case.")
                    continue

                is_bound_admissible = _origin_admitted(e.origin, measured_only=req.measured_only, allow_modeled=False)
                is_nom_admissible = _origin_admitted(e.origin, measured_only=req.measured_only, allow_modeled=True)
                if not is_bound_admissible and not is_nom_admissible:
                    notes.append(f"Power entry '{e.entry_id}' origin '{e.origin}' is inadmissible.")
                    continue
                if not e.source_ref.strip():
                    notes.append(
                        f"Power entry '{e.entry_id}' lacks a traceable source citation "
                        "(unverified provenance — add source_ref to govern)."
                    )
                    continue

                rk = (e.boundary_id, e.config_id, e.scope_kind, e.owner_id, tuple(sorted(e.covered_owner_ids)), tuple(sorted(e.condition_ids)), e.case_id)
                if rk not in rev_cache:
                    rev_cache[rk] = compute_power_basis_revision(
                        suite,
                        boundary_id=e.boundary_id,
                        config_id=e.config_id,
                        scope_kind=e.scope_kind,
                        owner_id=e.owner_id,
                        covered_owner_ids=e.covered_owner_ids,
                        condition_ids=e.condition_ids,
                        case_id=e.case_id,
                    )
                lo_v, hi_v, nom_v = power_entry_bounds(e)
                if e.basis_revision != rev_cache[rk]:
                    notes.append(f"Power entry '{e.entry_id}' is stale.")
                    if is_nom_admissible and nom_v is not None and e.owner_id in expected_set:
                        stale_nom.add(e.owner_id)
                    continue

                if not is_bound_admissible and is_nom_admissible and nom_v is None:
                    own_lbl = owner_labels.get(e.owner_id or "", e.owner_id or "whole boundary")
                    notes.append(
                        f"Power entry '{e.entry_id}' ({own_lbl}) uses Modeled origin with '{e.bound_kind}' bound; "
                        "Modeled entries cannot establish hard upper bounds and require a Nominal value for a "
                        "provisional nominal estimate."
                    )
                    continue

                refs.append(e.entry_id)

                if e.scope_kind == "whole_boundary":
                    if is_bound_admissible:
                        if lo_v is not None:
                            wb_lo = lo_v if wb_lo is None else max(wb_lo, lo_v)
                        if hi_v is not None and (cond.kind != "bounded_envelope" or e.applies_to_envelope):
                            if not unresolved_owners and expected_set.issubset(set(e.covered_owner_ids)):
                                is_decl = e.origin != "measured"
                                if wb_hi is None or hi_v < wb_hi or (hi_v == wb_hi and wb_hi_declared and not is_decl):
                                    wb_hi = hi_v
                                    wb_hi_declared = is_decl
                                wb_complete = True
                            else:
                                notes.append(f"Whole-boundary entry '{e.entry_id}' does not cover full expected load set.")
                    if is_nom_admissible and nom_v is not None and not unresolved_owners and expected_set.issubset(set(e.covered_owner_ids)):
                        wb_nom = nom_v
                else:
                    oid = e.owner_id
                    assert oid is not None
                    if oid not in expected_set:
                        continue
                    # For envelope upper bounds, every contributing owner entry must apply to the envelope
                    if is_bound_admissible:
                        if lo_v is not None:
                            # Do not sum lower bounds from different dwells inside an envelope
                            if cond.kind == "bounded_envelope" and not e.applies_to_envelope:
                                # Point lower bound alone can still establish failure if > limit
                                if lo_v > req.max_power_w:
                                    wb_lo = lo_v if wb_lo is None else max(wb_lo, lo_v)
                            else:
                                own_lo[oid] = lo_v if oid not in own_lo else max(own_lo[oid], lo_v)
                        if hi_v is not None and (cond.kind != "bounded_envelope" or e.applies_to_envelope):
                            is_decl = e.origin != "measured"
                            prev_hi = own_hi.get(oid)
                            if prev_hi is None or hi_v < prev_hi or (hi_v == prev_hi and own_hi_declared.get(oid, False) and not is_decl):
                                own_hi[oid] = hi_v
                                own_hi_declared[oid] = is_decl
                    if is_nom_admissible and nom_v is not None and (cond.kind != "bounded_envelope" or e.applies_to_envelope):
                        own_nom[oid] = nom_v

            # Check per-owner conflicts
            for oid in expected_owners:
                if oid in own_lo and oid in own_hi and own_lo[oid] > own_hi[oid]:
                    conflict = True
                    notes.append(f"Conflicting lower ({own_lo[oid]} W) > upper ({own_hi[oid]} W) for owner '{oid}'.")

            led_lo: float | None = sum(own_lo.values()) if own_lo else None
            led_hi: float | None = (
                sum(own_hi[oid] for oid in expected_owners)
                if (not unresolved_owners and all(oid in own_hi for oid in expected_owners))
                else None
            )
            missing_nominal = sorted((expected_set - own_nom.keys()).union(unresolved_owners))
            led_nom = sum(own_nom[oid] for oid in expected_owners) if not missing_nominal else None

            eff_lo: float | None = None
            if wb_lo is not None and led_lo is not None:
                eff_lo = max(wb_lo, led_lo)
            elif wb_lo is not None:
                eff_lo = wb_lo
            elif led_lo is not None:
                eff_lo = led_lo

            eff_hi: float | None = None
            eff_hi_declared = False
            led_hi_declared = bool(led_hi is not None and any(own_hi_declared.get(oid, False) for oid in expected_owners))
            if wb_complete and wb_hi is not None and led_hi is not None:
                if wb_hi < led_hi or (wb_hi == led_hi and not wb_hi_declared):
                    eff_hi = wb_hi
                    eff_hi_declared = wb_hi_declared
                else:
                    eff_hi = led_hi
                    eff_hi_declared = led_hi_declared
            elif wb_complete and wb_hi is not None:
                eff_hi = wb_hi
                eff_hi_declared = wb_hi_declared
            elif led_hi is not None:
                eff_hi = led_hi
                eff_hi_declared = led_hi_declared

            if eff_lo is not None and eff_hi is not None and eff_lo > eff_hi:
                conflict = True
                notes.append(f"Conflicting chassis bounds: lower {eff_lo:.3f} W > upper {eff_hi:.3f} W.")
            if wb_complete and wb_hi is not None and led_lo is not None and led_lo > wb_hi:
                conflict = True
                notes.append(f"Whole-boundary upper ({wb_hi:.3f} W) conflicts with ledger lower ({led_lo:.3f} W).")
            if led_hi is not None and wb_lo is not None and wb_lo > led_hi:
                conflict = True
                notes.append(f"Whole-boundary lower ({wb_lo:.3f} W) conflicts with ledger upper ({led_hi:.3f} W).")

            eff_nom = wb_nom if wb_nom is not None else led_nom
            nominal_subtotal = sum(own_nom[oid] for oid in expected_owners if oid in own_nom) if eff_nom is None and own_nom else None
            missing_owners = [o for o in expected_owners if o not in own_hi] if not wb_complete else []

            if conflict:
                st = ComplianceStatus.UNEVALUATED
                rsn = "; ".join(sorted(set(notes)))
                v_kind: Literal[
                    "complete_upper_bound",
                    "declared_upper_bound",
                    "lower_bound_violation",
                    "lower_subtotal_incomplete",
                    "nominal_estimate",
                    "interval_open",
                    "conflict",
                    "unavailable",
                ] = "conflict"
            elif eff_lo is not None and eff_lo > req.max_power_w:
                st = ComplianceStatus.FAIL
                rsn = f"Chassis lower bound {eff_lo:.3f} W exceeds limit {req.max_power_w:.3f} W."
                v_kind = "lower_bound_violation"
            elif eff_hi is not None and eff_hi <= req.max_power_w:
                if eff_hi_declared:
                    st = ComplianceStatus.PROVISIONAL_ESTIMATED
                    rsn = (
                        f"Complete declared upper bound {eff_hi:.3f} W <= limit {req.max_power_w:.3f} W "
                        "(provisional; engineering judgment — measure to verify)."
                    )
                    v_kind = "declared_upper_bound"
                else:
                    st = ComplianceStatus.PASS
                    rsn = f"Complete chassis upper bound {eff_hi:.3f} W <= limit {req.max_power_w:.3f} W."
                    v_kind = "complete_upper_bound"
            elif eff_hi is not None and eff_hi > req.max_power_w:
                st = ComplianceStatus.UNEVALUATED
                v_kind = "interval_open"
                rsn = (
                    f"Chassis upper bound {eff_hi:.3f} W exceeds limit {req.max_power_w:.3f} W, "
                    "but lower bound does not prove violation."
                )
            elif eff_nom is not None and not unresolved_owners:
                st = ComplianceStatus.PROVISIONAL_ESTIMATED
                v_kind = "nominal_estimate"
                if eff_nom > req.max_power_w:
                    rsn = f"Complete nominal estimate {eff_nom:.3f} W exceeds limit {req.max_power_w:.3f} W (provisional)."
                else:
                    rsn = f"Complete nominal estimate {eff_nom:.3f} W <= limit {req.max_power_w:.3f} W (provisional)."
            else:
                missing_labels = [owner_labels.get(o, o) for o in missing_owners]
                if missing_owners and own_nom:
                    missing_nom_labels = [owner_labels.get(o, o) for o in missing_nominal]
                    detail_miss = (
                        f"Missing hard upper bounds for: {', '.join(missing_labels)} "
                        f"(for a provisional nominal estimate, supply a Nominal value for: {', '.join(missing_nom_labels)})."
                        if missing_nom_labels
                        else f"Missing hard upper bounds for: {', '.join(missing_labels)}."
                    )
                else:
                    detail_miss = f"Missing upper bounds for: {', '.join(missing_labels)}." if missing_labels else ""
                rsn = "; ".join(x for x in [*sorted(set(notes)), detail_miss] if x) or "Incomplete chassis power bounds."
                st = ComplianceStatus.UNEVALUATED
                v_kind = "lower_subtotal_incomplete" if eff_lo is not None else "unavailable"

            zero_draw_declared = (
                any(e.is_zero_draw_declaration for e in suite.verification_inputs.chassis_power_entries if e.entry_id in refs)
                or (eff_hi == 0.0 and st == ComplianceStatus.PASS)
            )

            cfg_obj = next((c for c in suite.configurations if c.config_id == cfg_id), None)
            owner_breakdown: list[dict[str, Any]] = []
            for oid in expected_owners:
                mode_val = (
                    cfg_obj.instance_modes.get(oid)
                    if cfg_obj and oid in cfg_obj.instance_modes
                    else (cfg_obj.resource_modes.get(oid) if cfg_obj and oid in cfg_obj.resource_modes else None)
                )
                owner_breakdown.append(
                    {
                        "owner_id": oid,
                        "label": owner_labels[oid],
                        "membership": "included",
                        "mode": mode_val or "unknown",
                        "lower_w": own_lo.get(oid),
                        "upper_w": own_hi.get(oid),
                        "nominal_w": own_nom.get(oid),
                    }
                )
            for oid in unresolved_owners:
                owner_breakdown.append(
                    {
                        "owner_id": oid,
                        "label": owner_labels[oid],
                        "membership": "unresolved",
                        "mode": "unknown",
                        "lower_w": None,
                        "upper_w": None,
                        "nominal_w": None,
                    }
                )

            summaries.append(
                SuitePowerScopeSummary(
                    requirement_id=req.requirement_id,
                    boundary_id=boundary_id,
                    case_id=case_id,
                    config_id=cfg_id,
                    condition_id=cid,
                    limit_w=req.max_power_w,
                    expected_owners=expected_owners,
                    unresolved_owners=unresolved_owners,
                    missing_upper_owners=missing_owners,
                    has_conflict=conflict,
                    zero_draw_declared=zero_draw_declared,
                    value_kind=v_kind,
                    owner_breakdown=owner_breakdown,
                    lower_bound_w=eff_lo,
                    upper_bound_w=eff_hi,
                    nominal_estimate_w=eff_nom,
                    nominal_subtotal_w=nominal_subtotal,
                    missing_nominal_owners=missing_nominal if nominal_subtotal is not None else [],
                    stale_nominal_owners=sorted(stale_nom.intersection(missing_nominal)) if nominal_subtotal is not None else [],
                    status=st,
                    reason=rsn,
                    evidence_refs=sorted(set(refs)),
                )
            )
            all_refs.extend(refs)

            rep_val = (
                eff_lo
                if st == ComplianceStatus.FAIL and eff_lo is not None
                else (eff_hi if eff_hi is not None else (eff_nom if eff_nom is not None else eff_lo))
            )
            if rep_val is not None:
                mgn = (req.max_power_w - rep_val) if st != ComplianceStatus.UNEVALUATED else None
                if worst_val is None or (mgn is not None and (worst_margin is None or mgn < worst_margin)):
                    worst_margin = mgn
                    worst_val = rep_val
                    lim_case = case_id
                    lim_cond = cid

    overall = reduce_suite_statuses([s.status for s in summaries])
    if overall == ComplianceStatus.FAIL:
        fail_s = next(s for s in summaries if s.status == ComplianceStatus.FAIL)
        reason = fail_s.reason
    elif overall == ComplianceStatus.PASS:
        reason = f"All required chassis power conditions meet <= {req.max_power_w:.3f} W."
    elif overall == ComplianceStatus.PROVISIONAL_ESTIMATED:
        if any(s.value_kind == "declared_upper_bound" for s in summaries):
            reason = (
                f"Provisional declared chassis upper bound <= {req.max_power_w:.3f} W "
                "(engineering judgment — measure to verify)."
            )
        else:
            reason = "Provisional nominal chassis power estimate across required conditions."
    else:
        open_s = next((s for s in summaries if s.status == ComplianceStatus.UNEVALUATED), None)
        reason = open_s.reason if open_s else "Chassis power evaluation incomplete."
        worst_margin = None

    return overall, reason, worst_val, worst_margin, lim_case, lim_cond, summaries, sorted(set(all_refs))


def evaluate_suite(
    suite: SystemSuite,
    *,
    case_ids: Sequence[str] | None = None,
    scratch_root: str | None = None,
    extra_eval_coords_by_service: Mapping[str, Sequence[float]] | None = None,
) -> SuiteEvaluationRecord:
    """Evaluate a captured SystemSuite snapshot and return the canonical SuiteEvaluationRecord."""
    snap = suite.model_copy(deep=True)
    checkpoint = compute_authoring_checkpoint(snap)
    solver_rev = get_solver_code_revision()
    materializer = ArtifactMaterializer(scratch_root=scratch_root)

    cases_by_id = {c.case_id: c for c in snap.brief.cases}
    if case_ids is None:
        eval_cases = list(snap.brief.cases)
        omitted_req_cases: list[str] = []
    else:
        wanted = set(case_ids)
        eval_cases = [c for c in snap.brief.cases if c.case_id in wanted]
        omitted_req_cases = [
            c.case_id for c in snap.brief.cases if c.role == "required" and c.case_id not in wanted
        ]
    eval_case_ids = [c.case_id for c in eval_cases]
    eval_case_set = set(eval_case_ids)

    assignments_by_case: dict[str, str | None] = {ca.case_id: ca.config_id for ca in snap.case_assignments}
    configs_by_id = {c.config_id: c for c in snap.configurations}
    defs_by_id = {d.definition_id: d for d in snap.designs}
    insts_by_id = {i.instance_id: i for i in snap.instances}
    ifaces_by_id = {x.interface_id: x for x in snap.interfaces}
    svcs_by_id = {s.service_id: s for s in snap.brief.services}

    # 1. Resolve routing for all services in evaluated cases
    routings: dict[str, ServiceRoutingResult] = {}
    routing_summaries: dict[str, SuiteRoutingSummary] = {}
    for svc in snap.brief.services:
        if svc.case_id not in eval_case_set:
            continue
        cfg_id = assignments_by_case.get(svc.case_id)
        cfg = configs_by_id.get(cfg_id) if cfg_id is not None else None
        rt = resolve_service_routing(svc, snap.allocations, cfg, ifaces_by_id)
        routings[svc.service_id] = rt
        routing_summaries[svc.service_id] = SuiteRoutingSummary(
            service_id=svc.service_id,
            case_id=svc.case_id,
            normalized_union_hz=rt.normalized_union_hz,
            selected_spans=[
                {
                    "instance_id": sp.instance_id,
                    "interface_id": sp.interface_id,
                    "f_lo_hz": sp.f_lo_hz,
                    "f_hi_hz": sp.f_hi_hz,
                    "include_lo": sp.include_lo,
                    "include_hi": sp.include_hi,
                    "allocation_ids": list(sp.allocation_ids),
                }
                for sp in rt.selected_spans
            ],
            uncovered_spans=[
                {"kind": a.kind, "f_lo_hz": a.f_lo_hz, "f_hi_hz": a.f_hi_hz, "reason": a.reason}
                for a in rt.uncovered_spans
            ],
            unresolved_spans=[
                {"kind": a.kind, "f_lo_hz": a.f_lo_hz, "f_hi_hz": a.f_hi_hz, "reason": a.reason}
                for a in rt.unresolved_spans
            ],
            seams=[
                {
                    "seam_freq_hz": sm.seam_freq_hz,
                    "from_instance_id": sm.from_instance_id,
                    "from_interface_id": sm.from_interface_id,
                    "to_instance_id": sm.to_instance_id,
                    "to_interface_id": sm.to_interface_id,
                }
                for sm in rt.seams
            ],
            is_fully_allocated=rt.is_fully_allocated,
        )

    gov_rows: list[SuiteComplianceRow] = []
    diag_rows: list[SuiteComplianceRow] = []
    exp_rows: list[SuiteComplianceRow] = []
    sample_traces: list[SuiteSampleTrace] = []
    diagnostic_traces: list[SuiteSampleTrace] = []
    diag_trace_seen: set[tuple[str, str]] = set()
    member_diagnostics: list[SuiteMemberDiagnostic] = []
    member_diag_seen: dict[tuple[str, str, str, str | None], int] = {}
    member_warn_seen: set[tuple[str, str, str, str | None]] = set()
    member_headroom_by_key: dict[tuple[str, str, str], SuiteMemberHeadroomSummary] = {}
    seam_summaries: list[SuiteSeamSummary] = []
    power_summaries: list[SuitePowerScopeSummary] = []
    effective_member_inputs: dict[str, Any] = {}
    all_member_eval_ids: dict[str, list[str]] = {}
    warnings: list[str] = []

    def _add_row(row: SuiteComplianceRow, case_role: Literal["required", "exploratory"]) -> None:
        if case_role == "exploratory":
            exp_rows.append(row.model_copy(update={"role": "exploratory"}))
        elif row.role == "diagnostic":
            diag_rows.append(row)
        else:
            gov_rows.append(row)

    # Emit omitted required case obligations if filtered
    for om_cid in omitted_req_cases:
        gov_rows.append(
            SuiteComplianceRow(
                row_id=f"omitted:{om_cid}",
                parent_requirement_id=f"omitted:{om_cid}",
                method="case_scope",
                scope_label=f"Omitted required case '{om_cid}'",
                case_id=om_cid,
                role="governing",
                status=ComplianceStatus.UNEVALUATED,
                reason=f"Required case '{om_cid}' was omitted by evaluation filter.",
                qualification="incomplete",
            )
        )

    # 2. Built-in service & case obligations (Allocated centers, Window, Tuner assignment, Joint acquisition)
    for case in eval_cases:
        cfg_id = assignments_by_case.get(case.case_id)
        if case.acquisition_mode == "simultaneous_independent":
            ta_res = evaluate_tuner_assignment(case, snap.brief.services, routings)
            ta_status = ComplianceStatus(ta_res.status)
            _add_row(
                SuiteComplianceRow(
                    row_id=f"builtin:{case.case_id}:tuner_assignment",
                    parent_requirement_id=f"builtin:{case.case_id}:tuner_assignment",
                    method="tuner_assignment",
                    scope_label=f"{case.label} — Tuner Assignment",
                    case_id=case.case_id,
                    config_id=cfg_id,
                    status=ta_status,
                    reason=ta_res.reason,
                    qualification="supported" if ta_status in (ComplianceStatus.PASS, ComplianceStatus.FAIL) else "incomplete",
                    details={
                        "conflicts": ta_res.conflicts,
                        "uncovered_services": ta_res.uncovered_services,
                        "unresolved_services": ta_res.unresolved_services,
                    },
                ),
                case.role,
            )
            ja_status, ja_reason, ja_refs = _evaluate_joint_acquisition_for_case(
                snap, case, snap.brief.services, routings, cfg_id
            )
            _add_row(
                SuiteComplianceRow(
                    row_id=f"builtin:{case.case_id}:joint_acquisition",
                    parent_requirement_id=f"builtin:{case.case_id}:joint_acquisition",
                    method="joint_acquisition",
                    scope_label=f"{case.label} — Joint Acquisition",
                    case_id=case.case_id,
                    config_id=cfg_id,
                    status=ja_status,
                    reason=ja_reason,
                    qualification="supported" if ja_status in (ComplianceStatus.PASS, ComplianceStatus.FAIL) else "incomplete",
                    evidence_refs=ja_refs,
                ),
                case.role,
            )

    for svc in snap.brief.services:
        if svc.case_id not in eval_case_set:
            continue
        case = cases_by_id[svc.case_id]
        cfg_id = assignments_by_case.get(case.case_id)
        rt = routings[svc.service_id]

        if rt.has_uncovered:
            ac_status = ComplianceStatus.FAIL
            ac_reason = f"Service '{svc.service_id}' has {len(rt.uncovered_spans)} uncovered interval(s)/point(s)."
        elif rt.has_unresolved:
            ac_status = ComplianceStatus.UNEVALUATED
            ac_reason = f"Service '{svc.service_id}' has unresolved primary route ownership."
        else:
            ac_status = ComplianceStatus.PASS
            ac_reason = "All required service centers have an active primary route."

        rt_sum = routing_summaries[svc.service_id]
        has_blocked_primary = any(atom.reason != "no_primary_allocation" for atom in rt.uncovered_spans)
        ac_next = (
            "Resolve blocked primary routes in the assigned configuration or allocate an available path."
            if has_blocked_primary
            else "Add or extend primary allocations to cover the gaps." if rt.has_uncovered
            else "Resolve interface availability, instance mode, or broken attachments." if rt.has_unresolved
            else "All centers allocated."
        )
        _add_row(
            SuiteComplianceRow(
                row_id=f"builtin:{svc.service_id}:allocated_centers",
                parent_requirement_id=f"builtin:{svc.service_id}:allocated_centers",
                method="allocated_centers",
                scope_label=f"{svc.label} — Allocated Centers",
                case_id=case.case_id,
                config_id=cfg_id,
                service_id=svc.service_id,
                plane_id=svc.required_plane_id,
                status=ac_status,
                reason=ac_reason,
                qualification="supported" if ac_status != ComplianceStatus.UNEVALUATED else "incomplete",
                details={
                    "selected_spans": rt_sum.selected_spans,
                    "uncovered_spans": rt_sum.uncovered_spans,
                    "unresolved_spans": rt_sum.unresolved_spans,
                    "seams": rt_sum.seams,
                    "next_action": ac_next,
                },
            ),
            case.role,
        )

        if svc.window_spec is not None:
            w_st, w_rsn, w_refs, w_det = _evaluate_window_for_service(snap, case, svc, rt, cfg_id)
            w_det["next_action"] = (
                "Record or revalidate a full-path WindowObservation covering pending centers and conditions."
                if w_st == ComplianceStatus.UNEVALUATED
                else ("Inspect excluded window intervals." if w_st == ComplianceStatus.FAIL else "Window support established.")
            )
            _add_row(
                SuiteComplianceRow(
                    row_id=f"builtin:{svc.service_id}:instantaneous_window",
                    parent_requirement_id=f"builtin:{svc.service_id}:instantaneous_window",
                    method="instantaneous_window",
                    scope_label=f"{svc.label} — Instantaneous Window",
                    case_id=case.case_id,
                    config_id=cfg_id,
                    condition_ids=list(svc.window_spec.required_condition_ids),
                    service_id=svc.service_id,
                    plane_id=svc.required_plane_id,
                    status=w_st,
                    reason=w_rsn,
                    qualification="supported" if w_st in (ComplianceStatus.PASS, ComplianceStatus.FAIL) else "incomplete",
                    evidence_refs=w_refs,
                    details=w_det,
                ),
                case.role,
            )

    # Cache member evaluations keyed by (instance_id, service_id, freqs_tuple, measured_only)
    member_eval_cache: dict[tuple[str, str, tuple[float, ...], bool], MemberEvalBundle] = {}

    def _run_member(
        instance_id: str,
        svc: Service,
        freqs: Sequence[float],
        *,
        measured_only: bool,
    ) -> MemberEvalBundle:
        f_tup = tuple(sorted(set(float(x) for x in freqs)))
        ck = (instance_id, svc.service_id, f_tup, measured_only)
        if ck in member_eval_cache:
            return member_eval_cache[ck]
        inst = insts_by_id[instance_id]
        def_obj = defs_by_id[inst.definition_id]
        case = cases_by_id[svc.case_id]
        cfg_id = assignments_by_case.get(case.case_id)
        cfg = configs_by_id.get(cfg_id) if cfg_id is not None else None
        rf_state = cfg.instance_rf_states.get(instance_id) if cfg is not None else None

        rbw = svc.rbw_hz
        rtbw = svc.rtbw_hz
        snr = svc.ref_snr_db
        lin_mode = svc.linearity_mode
        try:
            bundle = evaluate_member_exact_samples(
                def_obj,
                unresolved_assets=snap.unresolved_assets,
                freqs_hz=list(f_tup),
                temp_corners_c=list(case.sampled_temp_corners_c),
                rbw_hz=rbw,
                rtbw_hz=rtbw,
                snr_min_db=snr,
                linearity_mode=lin_mode,
                source_noise_basis=svc.source_noise_basis,
                rf_state_name=rf_state,
                materializer=materializer,
                measured_only=measured_only,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Member evaluation failed in case '{case.case_id}', service '{svc.service_id}', "
                f"instance '{instance_id}' (definition '{def_obj.definition_id}'): {exc}"
            ) from exc

        member_eval_cache[ck] = bundle
        eff_entry = dict(bundle.resolved_inputs)
        eff_entry["service_id"] = svc.service_id
        eff_entry["case_id"] = case.case_id
        eff_entry["instance_id"] = instance_id
        eff_entry["required_plane_id"] = svc.required_plane_id
        eff_entry["native_plane_id"] = inst.native_plane_id
        effective_member_inputs[f"{svc.service_id}:{instance_id}"] = eff_entry
        if bundle.member_eval_ids:
            all_member_eval_ids.setdefault(instance_id, []).extend(bundle.member_eval_ids.values())
        _ADVISORY_CODES = frozenset(
            {
                "OSCILLATION_HAZARD",
                "CONDITIONAL_INSTABILITY_OOB",
                "ADC_BW_EXCEEDED",
                "MIXER_NF_SPEC_INCONSISTENT",
                "P1DB_EXCEEDED",
                "HIGH_VSWR_LINEARITY_UNCERTAINTY",
                "REACTIVE_MIXER_TERMINATION",
                "REACTIVE_MIXER_IMAGE_TERMINATION",
                "NYQUIST_DEAD_ZONE_COLLISION",
                "PASSIVE_SPARAM_PASSIVITY_CLAMPED",
                "FILTER_PASSBAND_DOMAIN_MISMATCH",
            }
        )
        if bundle.adc_headroom_ref_freq_hz is not None or bundle.adc_headroom_available:
            mh_key = (def_obj.definition_id, instance_id, svc.service_id)
            new_mh = SuiteMemberHeadroomSummary(
                definition_id=def_obj.definition_id,
                instance_id=instance_id,
                instance_label=inst.label,
                service_id=svc.service_id,
                clipping_margin_hard_db=bundle.adc_headroom_hard_db,
                clipping_margin_stat_db=bundle.adc_headroom_stat_db,
                ref_freq_hz=bundle.adc_headroom_ref_freq_hz,
                limiting_temp_c=bundle.adc_headroom_limiting_temp_c,
                p_avail_dbm=bundle.adc_headroom_p_avail_dbm,
                available=bundle.adc_headroom_available,
            )
            prev_mh = member_headroom_by_key.get(mh_key)
            if prev_mh is None or (
                new_mh.available
                and new_mh.clipping_margin_hard_db is not None
                and (
                    not prev_mh.available
                    or prev_mh.clipping_margin_hard_db is None
                    or new_mh.clipping_margin_hard_db < prev_mh.clipping_margin_hard_db
                )
            ):
                member_headroom_by_key[mh_key] = new_mh
        for diag_src, warn_list in (
            ("cascade", bundle.cascade_warnings),
            ("adc", bundle.adc_warnings),
            ("coherence", bundle.coherence_warnings),
        ):
            for cw in warn_list:
                sev_val = cw.severity.value if hasattr(cw.severity, "value") else str(cw.severity)
                dk = (def_obj.definition_id, instance_id, cw.code, cw.stage_id)
                if (cw.code in _ADVISORY_CODES or sev_val == "critical") and dk not in member_warn_seen:
                    member_warn_seen.add(dk)
                    stage_part = f" · stage '{cw.stage_id}'" if cw.stage_id else ""
                    warnings.append(
                        f"[{cw.code}] {inst.label} ({instance_id}){stage_part}: {cw.message}"
                    )
                if sev_val in ("warning", "critical"):
                    new_sev: Literal["info", "warning", "critical"] = "critical" if sev_val == "critical" else "warning"
                    if dk not in member_diag_seen:
                        member_diag_seen[dk] = len(member_diagnostics)
                        member_diagnostics.append(
                            SuiteMemberDiagnostic(
                                definition_id=def_obj.definition_id,
                                instance_id=instance_id,
                                instance_label=inst.label,
                                service_id=svc.service_id,
                                severity=new_sev,
                                code=cw.code,
                                stage_id=cw.stage_id,
                                freq_hz=cw.freq_hz,
                                message=cw.message,
                                source=diag_src,  # type: ignore[arg-type]
                            )
                        )
                    elif new_sev == "critical":
                        idx_diag = member_diag_seen[dk]
                        if member_diagnostics[idx_diag].severity != "critical":
                            member_diagnostics[idx_diag] = member_diagnostics[idx_diag].model_copy(
                                update={"severity": "critical", "message": cw.message, "freq_hz": cw.freq_hz}
                            )
        for fp_issue in bundle.frequency_plan_issues:
            f_code = str(fp_issue.get("code") or "FREQUENCY_PLAN_ISSUE")
            f_msg = str(fp_issue.get("message") or "")
            f_stage = fp_issue.get("stage_id")
            f_sev_raw = str(fp_issue.get("severity") or "warning").lower()
            f_sev: Literal["info", "warning", "critical"] = (
                "critical" if f_sev_raw in ("error", "critical") else ("info" if f_sev_raw == "info" else "warning")
            )
            f_src: Literal["cascade", "frequency_plan", "diagnostic_audit"] = (
                "diagnostic_audit" if f_code == "LOW_IMAGE_REJECTION" else "frequency_plan"
            )
            dk = (def_obj.definition_id, instance_id, f_code, str(f_stage) if f_stage else None)
            if dk not in member_diag_seen and f_msg:
                member_diag_seen[dk] = len(member_diagnostics)
                member_diagnostics.append(
                    SuiteMemberDiagnostic(
                        definition_id=def_obj.definition_id,
                        instance_id=instance_id,
                        instance_label=inst.label,
                        service_id=svc.service_id,
                        severity=f_sev,
                        code=f_code,
                        stage_id=str(f_stage) if f_stage else None,
                        freq_hz=float(fp_issue["freq_hz"]) if fp_issue.get("freq_hz") is not None else None,
                        message=f_msg,
                        source=f_src,
                    )
                )
        return bundle

    def _plane_maps_to_service(instance_id: str, interface_id: str, svc: Service) -> bool:
        inst = insts_by_id[instance_id]
        iface = ifaces_by_id[interface_id]
        return iface.direct_plane_correspondence.get(inst.native_plane_id) == svc.required_plane_id

    # 3. Authored SuiteRequirements
    for req in snap.brief.requirements:
        if isinstance(req, ExternalObligationRequirement):
            c_role: Literal["required", "exploratory"] = (
                cases_by_id[req.case_id].role if req.case_id is not None else "required"
            )
            if req.case_id is not None and req.case_id not in eval_case_set:
                continue
            _add_row(
                SuiteComplianceRow(
                    row_id=req.requirement_id,
                    parent_requirement_id=req.requirement_id,
                    method="external_obligation",
                    scope_label=req.label,
                    case_id=req.case_id,
                    service_id=req.service_id,
                    role="diagnostic" if req.role == "diagnostic" else "governing",
                    status=ComplianceStatus.UNEVALUATED,
                    reason=req.reason,
                    qualification="incomplete",
                    evidence_refs=[req.source_ref] if req.source_ref else [],
                    details={
                        "scope_description": req.scope_description,
                        "source_ref": req.source_ref,
                        "next_action": req.verification_method_note or req.reason,
                    },
                ),
                c_role,
            )
            continue

        if isinstance(req, ChassisPowerRequirement):
            scoped_cases = sorted(req.case_condition_scopes.keys())
            active_scoped = [c for c in scoped_cases if c in eval_case_set]
            if not active_scoped:
                continue
            for group_role, group_cases in (
                ("required", [c for c in active_scoped if cases_by_id[c].role == "required"]),
                ("exploratory", [c for c in active_scoped if cases_by_id[c].role == "exploratory"]),
            ):
                if not group_cases:
                    continue
                sub_req = req.model_copy(
                    update={"case_condition_scopes": {c: req.case_condition_scopes[c] for c in group_cases}}
                )
                p_st, p_rsn, p_val, p_mgn, p_lcase, p_lcond, p_sums, p_refs = _evaluate_chassis_power_req(
                    snap, sub_req, cases_by_id, assignments_by_case
                )
                power_summaries.extend(p_sums)
                adverse_subtotal = any(s.nominal_subtotal_w is not None and s.nominal_subtotal_w > s.limit_w for s in p_sums)
                _add_row(
                    SuiteComplianceRow(
                        row_id=req.requirement_id if group_role == "required" else f"{req.requirement_id}:exploratory",
                        parent_requirement_id=req.requirement_id,
                        method="chassis_power",
                        scope_label=req.label,
                        case_id=p_lcase or (group_cases[0] if len(group_cases) == 1 else None),
                        condition_ids=sorted({cid for c in group_cases for cid in req.case_condition_scopes[c]}),
                        role="diagnostic" if req.role == "diagnostic" else "governing",
                        status=p_st,
                        reason=p_rsn,
                        qualification="provisional" if p_st == ComplianceStatus.PROVISIONAL_ESTIMATED else (
                            "supported" if p_st in (ComplianceStatus.PASS, ComplianceStatus.FAIL) else "incomplete"
                        ),
                        value=p_val,
                        limit=req.max_power_w,
                        unit="W",
                        signed_margin=(None if p_st == ComplianceStatus.UNEVALUATED else p_mgn),
                        limiting_condition_id=p_lcond,
                        evidence_refs=p_refs,
                        details={
                            "value_kind": (p_sums[0].value_kind if len(p_sums) == 1 else "multi_scope"),
                            "lower_bound_w": (p_sums[0].lower_bound_w if len(p_sums) == 1 else None),
                            "upper_bound_w": (p_sums[0].upper_bound_w if len(p_sums) == 1 else None),
                            "nominal_estimate_w": (p_sums[0].nominal_estimate_w if len(p_sums) == 1 else None),
                            "missing_upper_owners": sorted({o for s in p_sums for o in s.missing_upper_owners}),
                            "unresolved_owners": sorted({o for s in p_sums for o in s.unresolved_owners}),
                            "has_conflict": any(s.has_conflict for s in p_sums),
                            "next_action": chassis_power_next_action(
                                p_st,
                                p_mgn,
                                adverse_nominal_subtotal=adverse_subtotal,
                                value_kind=(
                                    p_sums[0].value_kind
                                    if len(p_sums) == 1
                                    else (
                                        "declared_upper_bound"
                                        if (p_sums and all(s.value_kind == "declared_upper_bound" for s in p_sums))
                                        else "multi_scope"
                                    )
                                ),
                            ),
                        },
                    ),
                    group_role,  # type: ignore[arg-type]
                )
            continue

        if isinstance(req, SampledTargetRequirement):
            svc = svcs_by_id[req.service_id]
            if svc.case_id not in eval_case_set:
                continue
            case = cases_by_id[svc.case_id]
            cfg_id = assignments_by_case.get(case.case_id)
            cfg = configs_by_id.get(cfg_id) if cfg_id is not None else None
            rt = routings[svc.service_id]
            scope_ivs = (
                normalize_intervals_union(req.scope_intervals_hz)
                if req.scope_intervals_hz is not None
                else rt.normalized_union_hz
            )

            # Collect exact breakpoints per owned instance after applying effective RF state
            bps_by_inst: dict[str, list[float]] = {}
            for iid in rt.owned_instances:
                def_obj = defs_by_id[insts_by_id[iid].definition_id]
                rf_state = cfg.instance_rf_states.get(iid) if cfg is not None else None
                try:
                    ch_resolved = resolve_chain_embedded_only(def_obj, snap.unresolved_assets, materializer)
                    if rf_state is not None:
                        st_obj = next((s for s in def_obj.design.agc_states if s.name == rf_state), None)
                        if st_obj is not None:
                            from corede.engine.cascade import apply_agc_state

                            ch_resolved = apply_agc_state(ch_resolved, st_obj)
                    bps_by_inst[iid] = collect_exact_member_breakpoints_hz(
                        ch_resolved, scope_ivs[0][0], scope_ivs[-1][1]
                    )
                except Exception:
                    bps_by_inst[iid] = []

            opt_refs: list[float] = []
            if svc.sample_grid is not None and svc.sample_grid.adaptive_refinements:
                for lo, hi in scope_ivs:
                    if lo < hi:
                        opt_refs.extend([lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)])
            if extra_eval_coords_by_service and svc.service_id in extra_eval_coords_by_service:
                opt_refs.extend(float(f) for f in extra_eval_coords_by_service[svc.service_id])

            plan = generate_requirement_sample_plan(
                svc,
                rt,
                scope_ivs,
                member_breakpoints_by_instance=bps_by_inst,
                optional_refinements_hz=opt_refs,
            )
            routing_gaps = scoped_routing_gaps(rt, scope_ivs)
            routing_gap_reason = (
                "Required scope includes uncovered or unresolved routing. Results apply to admissible samples on allocated paths."
                if routing_gaps else ""
            )

            coords_by_inst: dict[str, list[float]] = {}
            for pc in plan.coordinates:
                if pc.owner_status == "owned" and pc.owner_instance_id is not None:
                    coords_by_inst.setdefault(pc.owner_instance_id, []).append(pc.freq_hz)

            bundles: dict[str, MemberEvalBundle] = {}
            for iid, f_list in coords_by_inst.items():
                bundles[iid] = _run_member(iid, svc, f_list, measured_only=req.measured_only)

            unit = "dBm" if req.metric == "MDS" else "dB"
            is_upper = req.metric == "MDS"

            # Check every mandatory (coord, corner) pair + owned optional refinements
            has_invalid = False
            has_fail = False
            has_plane_mismatch = False
            has_missing_mandatory = bool(plan.unrepresentable_regions) or (not case.sampled_temp_corners_c)
            has_any_admissible = False
            used_estimated = False
            admitted_pairs = 0
            open_reasons: list[str] = []
            inadmissible_pairs: list[dict[str, Any]] = []
            total_inadmissible_count = 0
            plane_unmapped_instances: set[str] = set()

            def _rec_inadm(
                freq_hz: float,
                temp_c: float | None,
                inst_id: str | None,
                iface_id: str | None,
                status_s: str,
                reason_s: str,
                plane_ok_flag: bool,
                stage_ids: tuple[str, ...] = (),
                exploratory_value: float | None = None,
            ) -> None:
                nonlocal total_inadmissible_count
                total_inadmissible_count += 1
                inadmissible_pairs.append({
                    "freq_hz": freq_hz,
                    "temp_c": temp_c,
                    "instance_id": inst_id,
                    "interface_id": iface_id,
                    "status": status_s,
                    "reason": reason_s,
                    "plane_mapped": plane_ok_flag,
                    **({"stage_ids": list(stage_ids)} if stage_ids else {}),
                    **({"exploratory_value": exploratory_value} if exploratory_value is not None else {}),
                })

            worst_val: float | None = None
            worst_margin: float | None = None
            lim_f: float | None = None
            lim_t: float | None = None
            lim_inst: str | None = None
            lim_iface: str | None = None

            # Record traces per corner
            traces_by_temp: dict[float, list[SuiteSamplePointRecord]] = {
                float(tc): [] for tc in case.sampled_temp_corners_c
            }

            for pc in plan.coordinates:
                if pc.owner_status != "owned" or pc.owner_instance_id is None or pc.owner_interface_id is None:
                    if pc.mandatory:
                        has_missing_mandatory = True
                        open_reasons.append(f"Route {pc.owner_status} at {pc.freq_hz:.3f} Hz.")
                        _rec_inadm(
                            pc.freq_hz, None, None, None, f"route_{pc.owner_status}", f"Route {pc.owner_status}", False
                        )
                    for tc in case.sampled_temp_corners_c:
                        traces_by_temp[float(tc)].append(
                            SuiteSamplePointRecord(
                                freq_hz=pc.freq_hz,
                                temp_c=float(tc),
                                value=None,
                                status=f"route_{pc.owner_status}",
                                mandatory=pc.mandatory,
                                reason=f"Route {pc.owner_status}",
                            )
                        )
                    continue

                plane_ok = _plane_maps_to_service(pc.owner_instance_id, pc.owner_interface_id, svc)
                if not plane_ok and pc.mandatory:
                    has_plane_mismatch = True
                    plane_unmapped_instances.add(pc.owner_instance_id)
                    open_reasons.append(
                        f"Instance '{pc.owner_instance_id}' native plane does not map directly to '{svc.required_plane_id}'."
                    )
                    _rec_inadm(
                        pc.freq_hz,
                        None,
                        pc.owner_instance_id,
                        pc.owner_interface_id,
                        "plane_unmapped",
                        f"Native plane does not map directly to '{svc.required_plane_id}'.",
                        False,
                    )

                bundle = bundles[pc.owner_instance_id]
                for tc in case.sampled_temp_corners_c:
                    tc_f = float(tc)
                    sp = bundle.samples.get((pc.freq_hz, tc_f, req.metric))
                    if sp is None:
                        if pc.mandatory:
                            has_missing_mandatory = True
                            _rec_inadm(
                                pc.freq_hz,
                                tc_f,
                                pc.owner_instance_id,
                                pc.owner_interface_id,
                                "missing",
                                "Sample missing.",
                                plane_ok,
                            )
                        traces_by_temp[tc_f].append(
                            SuiteSamplePointRecord(
                                freq_hz=pc.freq_hz,
                                temp_c=tc_f,
                                value=None,
                                status="missing",
                                mandatory=pc.mandatory,
                                plane_mapped=plane_ok,
                                instance_id=pc.owner_instance_id,
                                interface_id=pc.owner_interface_id,
                            )
                        )
                        continue

                    status = sp.status
                    reason = sp.reason
                    if status == "admissible" and sp.is_estimated and not req.admit_estimated:
                        status = "estimated_not_admitted"
                        reason = "Estimated inputs excluded by the requirement."
                    traces_by_temp[tc_f].append(
                        SuiteSamplePointRecord(
                            freq_hz=pc.freq_hz,
                            temp_c=tc_f,
                            value=sp.value,
                            status=status,
                            mandatory=pc.mandatory,
                            is_estimated=sp.is_estimated,
                            plane_mapped=plane_ok,
                            instance_id=pc.owner_instance_id,
                            interface_id=pc.owner_interface_id,
                            reason=reason,
                        )
                    )

                    if not plane_ok:
                        continue

                    if sp.status == "invalid":
                        has_invalid = True
                        open_reasons.append(sp.reason)
                        _rec_inadm(
                            pc.freq_hz, tc_f, pc.owner_instance_id, pc.owner_interface_id, sp.status, sp.reason, True, sp.stage_ids
                        )
                        continue

                    # Check admissibility
                    if status != "admissible":
                        if pc.mandatory:
                            has_missing_mandatory = True
                            open_reasons.append(reason)
                            _rec_inadm(
                                pc.freq_hz, tc_f, pc.owner_instance_id, pc.owner_interface_id,
                                status, reason, True, sp.stage_ids, sp.value,
                            )
                        continue

                    assert sp.value is not None
                    admitted_pairs += 1
                    has_any_admissible = True
                    if sp.is_estimated:
                        used_estimated = True
                    mgn = (req.limit - sp.value) if is_upper else (sp.value - req.limit)
                    if mgn < 0.0:
                        has_fail = True
                    if worst_margin is None or mgn < worst_margin:
                        worst_margin = mgn
                        worst_val = sp.value
                        lim_f = pc.freq_hz
                        lim_t = tc_f
                        lim_inst = pc.owner_instance_id
                        lim_iface = pc.owner_interface_id

            for tc_f, pts in traces_by_temp.items():
                sample_traces.append(
                    SuiteSampleTrace(
                        service_id=svc.service_id,
                        requirement_id=req.requirement_id,
                        metric=req.metric,
                        temp_c=tc_f,
                        unit=unit,
                        required_plane_id=svc.required_plane_id,
                        points=pts,
                    )
                )

            # Populate stitched NF_IEEE, G_T, and IMAGE_REJECTION diagnostic traces once per service (outside replay sample_traces)
            diag_temps = list(traces_by_temp.keys())
            for d_metric in ("NF_IEEE", "G_T", "IMAGE_REJECTION"):
                if (svc.service_id, d_metric) in diag_trace_seen:
                    continue
                diag_trace_seen.add((svc.service_id, d_metric))
                d_traces_by_temp: dict[float, list[SuiteSamplePointRecord]] = {tc: [] for tc in diag_temps}
                for pc in plan.coordinates:
                    if pc.owner_status != "owned" or pc.owner_instance_id is None or pc.owner_interface_id is None:
                        continue
                    bundle = bundles.get(pc.owner_instance_id)
                    if bundle is None:
                        continue
                    mapped = _plane_maps_to_service(pc.owner_instance_id, pc.owner_interface_id, svc)
                    for tc_f in diag_temps:
                        val = bundle.diagnostic_samples.get((pc.freq_hz, tc_f, d_metric))
                        d_traces_by_temp[tc_f].append(
                            SuiteSamplePointRecord(
                                freq_hz=pc.freq_hz,
                                temp_c=tc_f,
                                value=val,
                                status="admissible" if val is not None else "open_unavailable",
                                mandatory=pc.mandatory,
                                is_estimated=False,
                                plane_mapped=mapped,
                                instance_id=pc.owner_instance_id,
                                interface_id=pc.owner_interface_id,
                                reason="Diagnostic cascade trace" if val is not None else "Unavailable",
                            )
                        )
                for tc_f, d_pts in d_traces_by_temp.items():
                    if any(p.value is not None for p in d_pts):
                        diagnostic_traces.append(
                            SuiteSampleTrace(
                                service_id=svc.service_id,
                                requirement_id=f"diag:{svc.service_id}:{d_metric.lower()}",
                                metric=d_metric,
                                temp_c=tc_f,
                                unit="dB",
                                required_plane_id=svc.required_plane_id,
                                points=d_pts,
                            )
                        )

            if has_invalid:
                st = ComplianceStatus.INVALID
                qual = "invalid"
                rsn = "; ".join(sorted(set(open_reasons))) or "Physically invalid model behavior at owned coordinate."
            elif has_fail:
                st = ComplianceStatus.FAIL
                qual = "assumption_qualified" if used_estimated else "supported"
                rsn = (
                    f"{req.metric} violates limit {req.limit:.3g} {unit} "
                    f"(worst {worst_val:.3f} {unit} at {lim_f / 1e6:.6f} MHz, {lim_t} C)."
                )
            elif has_plane_mismatch and not has_any_admissible:
                st = ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH
                qual = "incomplete"
                rsn = "; ".join(sorted(set(open_reasons)))
            elif has_missing_mandatory or has_plane_mismatch or routing_gaps:
                st = ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE if has_any_admissible else ComplianceStatus.UNEVALUATED
                qual = "incomplete"
                rsn = "; ".join(sorted(set(open_reasons))) or (
                    "Missing required (coord, corner) coverage." if not routing_gaps else ""
                )
            elif used_estimated:
                st = ComplianceStatus.PROVISIONAL_ESTIMATED
                qual = "assumption_qualified"
                rsn = f"{req.metric} meets {req.limit:.3g} {unit} on admitted estimated inputs (provisional)."
            else:
                st = ComplianceStatus.PASS
                qual = "supported"
                rsn = f"{req.metric} meets {req.limit:.3g} {unit} across all required coordinates and corners."

            ev_ids = sorted({eid for b in bundles.values() for eid in b.member_eval_ids.values() if eid})
            req_scope_str = ", ".join(f"{lo / 1e6:g}–{hi / 1e6:g} MHz" for lo, hi in scope_ivs)
            corners_str = ", ".join(f"{t:+g} C" for t in case.sampled_temp_corners_c) or "none"
            if routing_gap_reason:
                rsn = " ".join(filter(None, (rsn, routing_gap_reason)))
            if st == ComplianceStatus.FAIL:
                st_next_action = "Open the member at the failing sample to investigate the violation."
            elif routing_gaps:
                st_next_action = "Resolve the uncovered or unresolved routes in the required band and reevaluate."
            elif plane_unmapped_instances:
                st_next_action = (
                    "Confirm direct correspondence only for the same physical location. "
                    "For a distinct required plane, verify performance externally or model the intervening path in the receiver."
                )
            elif total_inadmissible_count > 0 or has_missing_mandatory:
                st_next_action = "Inspect the missing coordinates, applicable block evidence and stage ratings."
            else:
                st_next_action = "Review the result on the evaluated grid and corners."
            _add_row(
                SuiteComplianceRow(
                    row_id=req.requirement_id,
                    parent_requirement_id=req.requirement_id,
                    method="sampled_target",
                    scope_label=req.label,
                    case_id=case.case_id,
                    config_id=cfg_id,
                    service_id=svc.service_id,
                    instance_id=lim_inst,
                    interface_id=lim_iface,
                    plane_id=svc.required_plane_id,
                    role="diagnostic" if req.role == "diagnostic" else "governing",
                    status=st,
                    reason=rsn,
                    qualification=qual,
                    value=worst_val,
                    limit=req.limit,
                    unit=unit,
                    signed_margin=worst_margin,
                    limiting_freq_hz=lim_f,
                    limiting_temp_c=lim_t,
                    member_eval_ids=ev_ids,
                    details={
                        "required_scope_summary": f"{req_scope_str} @ {corners_str} (plane={svc.required_plane_id})",
                        "evaluated_scope_summary": (
                            f"{admitted_pairs} admissible pairs on a plan of {len(plan.coordinates)} coordinates "
                            f"× {len(case.sampled_temp_corners_c)} corners"
                        ),
                        "inadmissible_pairs": inadmissible_pairs,
                        "total_inadmissible_count": total_inadmissible_count,
                        "plane_unmapped_instances": sorted(plane_unmapped_instances),
                        **({
                            "routing_gaps": routing_gaps,
                            "routed_spans": [asdict(span) for span in plan.routed_spans],
                        } if routing_gaps else {}),
                        "noise_source_diagnostics": [
                            {**diagnostic, "instance_id": instance_id}
                            for instance_id, bundle in bundles.items()
                            for diagnostic in bundle.noise_source_diagnostics
                        ],
                        "next_action": st_next_action,
                    },
                ),
                case.role,
            )
            continue

        if isinstance(req, StaticHandoffRequirement):
            svc = svcs_by_id[req.service_id]
            if svc.case_id not in eval_case_set:
                continue
            case = cases_by_id[svc.case_id]
            cfg_id = assignments_by_case.get(case.case_id)
            rt = routings[svc.service_id]

            if req.handoff_scope == "exact_center":
                f_seam = float(req.seam_freq_hz)  # type: ignore[arg-type]
                in_interior = any(lo < f_seam < hi for lo, hi in rt.normalized_union_hz)
                if not in_interior:
                    _add_row(
                        SuiteComplianceRow(
                            row_id=req.requirement_id,
                            parent_requirement_id=req.requirement_id,
                            method="static_handoff",
                            scope_label=req.label,
                            case_id=case.case_id,
                            config_id=cfg_id,
                            service_id=svc.service_id,
                            plane_id=svc.required_plane_id,
                            role="diagnostic" if req.role == "diagnostic" else "governing",
                            status=ComplianceStatus.UNEVALUATED,
                            reason=f"Requested exact_center {f_seam / 1e6:.6f} MHz is not in interior of normalized service interval.",
                            qualification="incomplete",
                            limiting_freq_hz=f_seam,
                        ),
                        case.role,
                    )
                    continue
                matching_seams = [sm for sm in rt.seams if sm.seam_freq_hz == f_seam]
                if not matching_seams:
                    atom = lookup_atom_owner(rt, f_seam)
                    if atom is not None and atom.status == "owned":
                        _add_row(
                            SuiteComplianceRow(
                                row_id=req.requirement_id,
                                parent_requirement_id=req.requirement_id,
                                method="static_handoff",
                                scope_label=req.label,
                                case_id=case.case_id,
                                config_id=cfg_id,
                                service_id=svc.service_id,
                                plane_id=svc.required_plane_id,
                                role="diagnostic" if req.role == "diagnostic" else "governing",
                                status=ComplianceStatus.NOT_APPLICABLE,
                                reason=f"Selected path is continuous at {f_seam / 1e6:.6f} MHz (no physical change).",
                                qualification="supported",
                                limiting_freq_hz=f_seam,
                            ),
                            case.role,
                        )
                    else:
                        _add_row(
                            SuiteComplianceRow(
                                row_id=req.requirement_id,
                                parent_requirement_id=req.requirement_id,
                                method="static_handoff",
                                scope_label=req.label,
                                case_id=case.case_id,
                                config_id=cfg_id,
                                service_id=svc.service_id,
                                plane_id=svc.required_plane_id,
                                role="diagnostic" if req.role == "diagnostic" else "governing",
                                status=ComplianceStatus.UNEVALUATED,
                                reason=f"Route is uncovered or unresolved around {f_seam / 1e6:.6f} MHz.",
                                qualification="incomplete",
                                limiting_freq_hz=f_seam,
                            ),
                            case.role,
                        )
                    continue
                target_seams = matching_seams
            else:
                # every_change
                if not rt.seams:
                    if rt.is_fully_allocated:
                        _add_row(
                            SuiteComplianceRow(
                                row_id=req.requirement_id,
                                parent_requirement_id=req.requirement_id,
                                method="static_handoff",
                                scope_label=req.label,
                                case_id=case.case_id,
                                config_id=cfg_id,
                                service_id=svc.service_id,
                                plane_id=svc.required_plane_id,
                                role="diagnostic" if req.role == "diagnostic" else "governing",
                                status=ComplianceStatus.NOT_APPLICABLE,
                                reason="Service is fully allocated with zero physical route changes.",
                                qualification="supported",
                            ),
                            case.role,
                        )
                    else:
                        _add_row(
                            SuiteComplianceRow(
                                row_id=req.requirement_id,
                                parent_requirement_id=req.requirement_id,
                                method="static_handoff",
                                scope_label=req.label,
                                case_id=case.case_id,
                                config_id=cfg_id,
                                service_id=svc.service_id,
                                plane_id=svc.required_plane_id,
                                role="diagnostic" if req.role == "diagnostic" else "governing",
                                status=ComplianceStatus.UNEVALUATED,
                                reason="Service has uncovered/unresolved spans; physical seams are undetermined.",
                                qualification="incomplete",
                            ),
                            case.role,
                        )
                    continue
                target_seams = list(rt.seams)

            # Evaluate each seam in target_seams
            allocs_by_id = {a.allocation_id: a for a in snap.allocations}
            seam_statuses: list[ComplianceStatus] = []
            supported_seam_failure = False
            seam_reasons: list[str] = []
            worst_step_val: float | None = None
            worst_step_mgn: float | None = None
            worst_seam_f: float | None = None
            worst_seam_t: float | None = None

            for sm in target_seams:
                ho = next(
                    (
                        h
                        for h in snap.handoffs
                        if h.service_id == svc.service_id
                        and h.seam_freq_hz == sm.seam_freq_hz
                        and (allocs_by_id[h.from_allocation_id].instance_id, allocs_by_id[h.from_allocation_id].interface_id)
                        == (sm.from_instance_id, sm.from_interface_id)
                        and (allocs_by_id[h.to_allocation_id].instance_id, allocs_by_id[h.to_allocation_id].interface_id)
                        == (sm.to_instance_id, sm.to_interface_id)
                    ),
                    None,
                )
                if ho is None:
                    seam_statuses.append(ComplianceStatus.UNEVALUATED)
                    r_msg = f"Missing Handoff declaration at seam {sm.seam_freq_hz / 1e6:.6f} MHz."
                    seam_reasons.append(r_msg)
                    seam_summaries.append(
                        SuiteSeamSummary(
                            requirement_id=req.requirement_id,
                            service_id=svc.service_id,
                            seam_freq_hz=sm.seam_freq_hz,
                            from_instance_id=sm.from_instance_id,
                            from_interface_id=sm.from_interface_id,
                            to_instance_id=sm.to_instance_id,
                            to_interface_id=sm.to_interface_id,
                            check_kind=req.check_kind,
                            metric=req.metric,
                            status=ComplianceStatus.UNEVALUATED,
                            limit=req.max_abs_step,
                            reason=r_msg,
                        )
                    )
                    continue

                if req.check_kind == "window":
                    if svc.window_spec is None or not svc.window_spec.required_condition_ids or cfg_id is None:
                        s_st = ComplianceStatus.UNEVALUATED
                        s_rsn = "Window handoff requires service window_spec, required_condition_ids, and case assignment."
                    else:
                        f_pt = [(sm.seam_freq_hz, sm.seam_freq_hz)]
                        both_ok = True
                        any_excl = False
                        notes_w: list[str] = []
                        for cid in svc.window_spec.required_condition_ids:
                            for iid, ifid in ((sm.from_instance_id, sm.from_interface_id), (sm.to_instance_id, sm.to_interface_id)):
                                sup, exc, disp, _, rsn = _compute_window_support_for_path(
                                    snap, case, svc, cfg_id, iid, ifid, cid, f_pt, measured_only=req.measured_only,
                                )
                                pure_exc = _subtract_intervals(exc, disp)
                                if pure_exc:
                                    any_excl = True
                                if not sup or disp:
                                    both_ok = False
                                    notes_w.extend(rsn)
                        if any_excl:
                            supported_seam_failure = True
                            s_st = ComplianceStatus.FAIL
                            s_rsn = f"Window excluded on seam side(s) at {_fmt_mhz(sm.seam_freq_hz)} MHz."
                        elif not both_ok:
                            s_st = ComplianceStatus.UNEVALUATED
                            s_rsn = "; ".join(sorted(set(notes_w))) or f"Two-sided window support missing at {_fmt_mhz(sm.seam_freq_hz)} MHz."
                        else:
                            s_st = ComplianceStatus.PASS
                            s_rsn = f"Two-sided window supported at {_fmt_mhz(sm.seam_freq_hz)} MHz."
                    seam_statuses.append(s_st)
                    seam_reasons.append(s_rsn)
                    seam_summaries.append(
                        SuiteSeamSummary(
                            requirement_id=req.requirement_id,
                            service_id=svc.service_id,
                            seam_freq_hz=sm.seam_freq_hz,
                            from_instance_id=sm.from_instance_id,
                            from_interface_id=sm.from_interface_id,
                            to_instance_id=sm.to_instance_id,
                            to_interface_id=sm.to_interface_id,
                            check_kind="window",
                            status=s_st,
                            reason=s_rsn,
                        )
                    )
                else:
                    # metric_step
                    assert req.metric is not None and req.max_abs_step is not None
                    from_ok = _plane_maps_to_service(sm.from_instance_id, sm.from_interface_id, svc)
                    to_ok = _plane_maps_to_service(sm.to_instance_id, sm.to_interface_id, svc)
                    if not (from_ok and to_ok):
                        s_st = ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH
                        s_rsn = f"Physical plane mismatch on seam side(s) at {_fmt_mhz(sm.seam_freq_hz)} MHz."
                        plane_reason = f"Native plane does not map directly to '{svc.required_plane_id}'."
                        seam_statuses.append(s_st)
                        seam_reasons.append(s_rsn)
                        seam_summaries.append(
                            SuiteSeamSummary(
                                requirement_id=req.requirement_id,
                                service_id=svc.service_id,
                                seam_freq_hz=sm.seam_freq_hz,
                                from_instance_id=sm.from_instance_id,
                                from_interface_id=sm.from_interface_id,
                                to_instance_id=sm.to_instance_id,
                                to_interface_id=sm.to_interface_id,
                                check_kind="metric_step",
                                metric=req.metric,
                                status=s_st,
                                limit=req.max_abs_step,
                                reason=s_rsn,
                                pair_issues=[
                                    SuiteSeamPairIssue(
                                        temp_c=tc,
                                        from_reason=None if from_ok else plane_reason,
                                        to_reason=None if to_ok else plane_reason,
                                    )
                                    for tc in case.sampled_temp_corners_c
                                ],
                            )
                        )
                        continue

                    b_from = _run_member(sm.from_instance_id, svc, [sm.seam_freq_hz], measured_only=req.measured_only)
                    b_to = _run_member(sm.to_instance_id, svc, [sm.seam_freq_hz], measured_only=req.measured_only)

                    s_invalid = False
                    s_fail = False
                    s_missing = not case.sampled_temp_corners_c
                    s_est = False
                    max_abs_diff: float | None = None
                    lim_from_v: float | None = None
                    lim_to_v: float | None = None
                    lim_tc: float | None = None
                    pair_issues: list[SuiteSeamPairIssue] = []

                    for tc in case.sampled_temp_corners_c:
                        tc_f = float(tc)
                        sp_f = b_from.samples.get((sm.seam_freq_hz, tc_f, req.metric))
                        sp_t = b_to.samples.get((sm.seam_freq_hz, tc_f, req.metric))
                        from_reason = _seam_sample_issue(sp_f, admit_estimated=req.admit_estimated)
                        to_reason = _seam_sample_issue(sp_t, admit_estimated=req.admit_estimated)
                        if from_reason or to_reason:
                            s_missing = True
                            s_invalid |= any(sample is not None and sample.status == "invalid" for sample in (sp_f, sp_t))
                            pair_issues.append(SuiteSeamPairIssue(temp_c=tc_f, from_reason=from_reason, to_reason=to_reason))
                            continue
                        assert sp_f is not None and sp_t is not None
                        estimated_pair = sp_f.is_estimated or sp_t.is_estimated
                        s_est |= estimated_pair
                        assert sp_f.value is not None and sp_t.value is not None
                        signed_step = sp_t.value - sp_f.value
                        abs_step = abs(signed_step)
                        if abs_step > req.max_abs_step:
                            s_fail = True
                            supported_seam_failure |= not estimated_pair
                        if max_abs_diff is None or abs_step > max_abs_diff:
                            max_abs_diff = abs_step
                            lim_from_v = sp_f.value
                            lim_to_v = sp_t.value
                            lim_tc = tc_f

                    if s_invalid:
                        s_st = ComplianceStatus.INVALID
                    elif s_fail:
                        s_st = ComplianceStatus.FAIL
                    elif s_missing:
                        s_st = ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE if max_abs_diff is not None else ComplianceStatus.UNEVALUATED
                    elif s_est:
                        s_st = ComplianceStatus.PROVISIONAL_ESTIMATED
                    else:
                        s_st = ComplianceStatus.PASS

                    s_mgn = (req.max_abs_step - max_abs_diff) if max_abs_diff is not None else None
                    notes = []
                    if max_abs_diff is not None:
                        notes.append(f"|to - from| = {max_abs_diff:.3f} vs <= {req.max_abs_step:.3f} at {lim_tc} C.")
                    if s_est:
                        notes.append("Includes admitted estimated inputs.")
                    if pair_issues:
                        notes.append(f"{len(pair_issues)} required corner pair(s) could not be admitted.")
                    s_rsn = " ".join(notes) or "No required temperature corners declared."
                    seam_statuses.append(s_st)
                    seam_reasons.append(s_rsn)
                    seam_summaries.append(
                        SuiteSeamSummary(
                            requirement_id=req.requirement_id,
                            service_id=svc.service_id,
                            seam_freq_hz=sm.seam_freq_hz,
                            from_instance_id=sm.from_instance_id,
                            from_interface_id=sm.from_interface_id,
                            to_instance_id=sm.to_instance_id,
                            to_interface_id=sm.to_interface_id,
                            check_kind="metric_step",
                            metric=req.metric,
                            status=s_st,
                            value=max_abs_diff,
                            limit=req.max_abs_step,
                            signed_margin=s_mgn,
                            from_value=lim_from_v,
                            to_value=lim_to_v,
                            limiting_temp_c=lim_tc,
                            reason=s_rsn,
                            pair_issues=pair_issues,
                        )
                    )
                    if s_mgn is not None and (worst_step_mgn is None or s_mgn < worst_step_mgn):
                        worst_step_mgn = s_mgn
                        worst_step_val = max_abs_diff
                        worst_seam_f = sm.seam_freq_hz
                        worst_seam_t = lim_tc

            overall_ho = reduce_suite_statuses(seam_statuses)
            if req.handoff_scope == "every_change" and rt.has_uncovered:
                # Uncertain seams due to gaps
                if overall_ho == ComplianceStatus.PASS:
                    overall_ho = ComplianceStatus.UNEVALUATED
                    seam_reasons.append("Service has uncovered gaps; additional seams undetermined.")

            _add_row(
                SuiteComplianceRow(
                    row_id=req.requirement_id,
                    parent_requirement_id=req.requirement_id,
                    method="static_handoff",
                    scope_label=req.label,
                    case_id=case.case_id,
                    config_id=cfg_id,
                    service_id=svc.service_id,
                    plane_id=svc.required_plane_id,
                    role="diagnostic" if req.role == "diagnostic" else "governing",
                    status=overall_ho,
                    reason="; ".join(sorted(set(seam_reasons))) or "Static handoff evaluated.",
                    qualification={
                        ComplianceStatus.PASS: "supported",
                        ComplianceStatus.FAIL: "supported" if supported_seam_failure else "assumption_qualified",
                        ComplianceStatus.INVALID: "invalid",
                        ComplianceStatus.PROVISIONAL_ESTIMATED: "assumption_qualified",
                    }.get(overall_ho, "incomplete"),
                    value=worst_step_val,
                    limit=req.max_abs_step,
                    unit=("dB" if req.check_kind == "metric_step" else None),
                    signed_margin=worst_step_mgn,
                    limiting_freq_hz=worst_seam_f,
                    limiting_temp_c=worst_seam_t,
                ),
                case.role,
            )

    overall_status = reduce_suite_statuses([r.status for r in gov_rows])
    obs_digests = [
        {
            "kind": "window",
            "id": o.observation_id,
            "digest": canonical_digest(o.model_dump(mode="python")),
        }
        for o in sorted(snap.verification_inputs.window_observations, key=lambda x: x.observation_id)
    ] + [
        {
            "kind": "power",
            "id": p.entry_id,
            "digest": canonical_digest(p.model_dump(mode="python")),
        }
        for p in sorted(snap.verification_inputs.chassis_power_entries, key=lambda x: x.entry_id)
    ] + [
        {
            "kind": "joint_acq",
            "id": j.declaration_id,
            "digest": canonical_digest(j.model_dump(mode="python")),
        }
        for j in sorted(snap.verification_inputs.joint_acquisition_declarations, key=lambda x: x.declaration_id)
    ]

    if extra_eval_coords_by_service:
        effective_member_inputs["__extra_eval_coords__"] = {
            k: sorted(set(float(f) for f in v)) for k, v in sorted(extra_eval_coords_by_service.items()) if v
        }

    run_id = compute_suite_run_id(
        snap,
        evaluated_case_ids=eval_case_ids,
        effective_member_inputs=effective_member_inputs,
        observation_digests=obs_digests,
        solver_code_revision=solver_rev,
    )

    all_eval_rows = [*gov_rows, *diag_rows, *exp_rows]
    obs_ledger: list[dict[str, Any]] = []
    for o in sorted(snap.verification_inputs.window_observations, key=lambda x: x.observation_id):
        exp_rev = compute_window_basis_revision(
            snap,
            instance_id=o.instance_id,
            interface_id=o.interface_id,
            config_id=o.config_id,
            plane_id=o.plane_id,
            criterion=o.criterion,
            acquisition_setting=o.acquisition_setting,
            condition_ids=o.condition_ids,
            case_id=o.case_id,
        )
        is_incomplete = o.basis_revision is None or not o.criterion.strip() or (
            not o.intervals_hz and not o.centers_hz
        )
        missing_citation = not o.source_ref.strip()
        is_stale = (o.basis_revision is not None) and (o.basis_revision != exp_rev)
        if is_stale and is_incomplete:
            freshness = "stale"
        elif is_incomplete:
            freshness = "incomplete"
        elif is_stale:
            freshness = "stale"
        elif missing_citation:
            freshness = "unverified_provenance"
        else:
            freshness = "fresh"
        used_rows = [r.row_id for r in all_eval_rows if o.observation_id in r.evidence_refs]
        reasons_parts: list[str] = []
        if is_stale:
            reasons_parts.append("Basis revision mismatch (stale — requires revalidation)")
        if is_incomplete:
            reasons_parts.append("Incomplete draft (missing criterion, intervals/centers, or basis confirmation)")
        if missing_citation:
            reasons_parts.append("Missing traceable source citation (legacy/unverified provenance — cannot govern until source_ref is recorded)")
        if o.origin in ("unknown", "synthetic"):
            reasons_parts.append(f"Origin '{o.origin}' is inadmissible for governing use")
        if _legacy_evidence_scope_is_ambiguous(snap, o):
            reasons_parts.append("Ambiguous legacy conditions · select an explicit case")
        if not o.covers_full_path:
            reasons_parts.append("Partial-path observation (covers_full_path=False — cannot establish full acquisition window)")
        if reasons_parts:
            rej_reason: str | None = "; ".join(reasons_parts)
        elif not used_rows:
            rej_reason = "Not referenced by any evaluated requirement scope"
        else:
            rej_reason = None
        path_scope_lbl = "full-path" if o.covers_full_path else "partial-path"
        obs_ledger.append(
            {
                "id": o.observation_id,
                "kind": "window",
                "origin": o.origin,
                "source_ref": o.source_ref,
                "covers_full_path": o.covers_full_path,
                "acquisition_setting": o.acquisition_setting,
                "condition_ids": list(o.condition_ids),
                "case_id": o.case_id,
                "scope_summary": (
                    f"{o.instance_id}/{o.interface_id} @ {o.plane_id} ({o.support_mode}, {path_scope_lbl}, setting={o.acquisition_setting})"
                    f" · case={o.case_id or 'legacy'} · cfg={o.config_id} · conditions={', '.join(o.condition_ids) or 'none'}"
                ),
                "freshness": freshness,
                "basis_revision": o.basis_revision,
                "expected_basis_revision": exp_rev,
                "revalidation_note": o.revalidation_note,
                "used_by_rows": used_rows,
                "rejection_reason": rej_reason,
            }
        )
    for p in sorted(snap.verification_inputs.chassis_power_entries, key=lambda x: x.entry_id):
        exp_rev = compute_power_basis_revision(
            snap,
            boundary_id=p.boundary_id,
            config_id=p.config_id,
            scope_kind=p.scope_kind,
            owner_id=p.owner_id,
            covered_owner_ids=p.covered_owner_ids,
            condition_ids=p.condition_ids,
            case_id=p.case_id,
        )
        is_incomplete = p.bound_kind == "unasserted" or p.basis_revision is None
        missing_citation = not p.source_ref.strip()
        is_stale = (p.basis_revision is not None) and (p.basis_revision != exp_rev)
        if is_stale:
            freshness = "stale"
        elif is_incomplete:
            freshness = "incomplete"
        elif missing_citation:
            freshness = "unverified_provenance"
        else:
            freshness = "fresh"
        used_rows = [r.row_id for r in all_eval_rows if p.entry_id in r.evidence_refs]
        reasons_parts = []
        if is_stale:
            reasons_parts.append("Basis revision mismatch (stale — requires revalidation)")
        if is_incomplete:
            reasons_parts.append("Incomplete draft (unasserted bound or missing scope/provenance)")
        if missing_citation:
            reasons_parts.append("Missing traceable source citation (legacy/unverified provenance — cannot govern until source_ref is recorded)")
        if p.origin in ("unknown", "synthetic"):
            reasons_parts.append(f"Origin '{p.origin}' is inadmissible for governing use")
        if _legacy_evidence_scope_is_ambiguous(snap, p):
            reasons_parts.append("Ambiguous legacy conditions · select an explicit case")
        if reasons_parts:
            rej_reason = "; ".join(reasons_parts)
        elif not used_rows:
            rej_reason = "Not referenced by any evaluated requirement scope"
        else:
            rej_reason = None
        obs_ledger.append(
            {
                "id": p.entry_id,
                "kind": "power",
                "origin": p.origin,
                "source_ref": p.source_ref,
                "case_id": p.case_id,
                "condition_ids": list(p.condition_ids),
                "scope_summary": (
                    f"{p.owner_id or p.scope_kind} ({p.bound_kind}, cfg={p.config_id})"
                    f" · case={p.case_id or 'legacy'} · conditions={', '.join(p.condition_ids) or 'none'}"
                ),
                "freshness": freshness,
                "basis_revision": p.basis_revision,
                "expected_basis_revision": exp_rev,
                "revalidation_note": p.revalidation_note,
                "used_by_rows": used_rows,
                "rejection_reason": rej_reason,
            }
        )
    for j in sorted(snap.verification_inputs.joint_acquisition_declarations, key=lambda x: x.declaration_id):
        exp_rev = compute_joint_acquisition_basis_revision(
            snap,
            case_id=j.case_id,
            config_id=j.config_id,
            path_pairs=j.path_pairs,
            shared_resource_ids=j.shared_resource_ids,
            condition_ids=j.condition_ids,
        )
        is_incomplete = j.outcome == "unasserted" or j.basis_revision is None
        missing_citation = not j.source_ref.strip()
        is_stale = (j.basis_revision is not None) and (j.basis_revision != exp_rev)
        if is_stale:
            freshness = "stale"
        elif is_incomplete:
            freshness = "incomplete"
        elif missing_citation:
            freshness = "unverified_provenance"
        else:
            freshness = "fresh"
        used_rows = [r.row_id for r in all_eval_rows if j.declaration_id in r.evidence_refs]
        reasons_parts = []
        if is_stale:
            reasons_parts.append("Basis revision mismatch (stale — requires revalidation)")
        if is_incomplete:
            reasons_parts.append("Incomplete draft (unasserted outcome or missing paths/conditions/provenance)")
        if missing_citation:
            reasons_parts.append("Missing traceable source citation (legacy/unverified provenance — cannot govern until source_ref is recorded)")
        if j.origin in ("unknown", "synthetic"):
            reasons_parts.append(f"Origin '{j.origin}' is inadmissible for governing use")
        if reasons_parts:
            rej_reason = "; ".join(reasons_parts)
        elif not used_rows:
            rej_reason = "Not referenced by any evaluated requirement scope"
        else:
            rej_reason = None
        obs_ledger.append(
            {
                "id": j.declaration_id,
                "kind": "joint_acq",
                "origin": j.origin,
                "source_ref": j.source_ref,
                "scope_summary": f"{j.case_id} ({j.outcome}, cfg={j.config_id})",
                "freshness": freshness,
                "basis_revision": j.basis_revision,
                "expected_basis_revision": exp_rev,
                "revalidation_note": j.revalidation_note,
                "used_by_rows": used_rows,
                "rejection_reason": rej_reason,
            }
        )

    unmapped_clauses_dump = [
        {
            "clause_id": cl.clause_id,
            "source_ref": cl.source_ref,
            "raw_text": cl.raw_text,
            "proposed_method": cl.proposed_method,
            "proposed_service_id": cl.proposed_service_id,
            "ambiguity_note": cl.ambiguity_note,
            "status": cl.status,
            "raw_fields": dict(cl.raw_fields),
        }
        for cl in snap.brief.unmapped_clauses
    ]
    if unmapped_clauses_dump:
        warnings.append(
            f"Brief intake incomplete: {len(unmapped_clauses_dump)} unmapped specification clause(s) "
            "remain outside configured requirement checks."
        )

    return SuiteEvaluationRecord(
        suite_id=snap.suite_id,
        lineage_id=snap.lineage_id,
        suite_name=snap.name,
        engineering_question=snap.brief.engineering_question,
        frozen_brief=snap.brief.model_copy(deep=True),
        instance_labels={instance.instance_id: instance.label for instance in snap.instances},
        interface_labels={interface.interface_id: interface.label for interface in snap.interfaces},
        authoring_checkpoint=checkpoint,
        suite_run_id=run_id,
        solver_code_revision=solver_rev,
        evaluated_case_ids=eval_case_ids,
        omitted_required_case_ids=omitted_req_cases,
        overall_status=overall_status,
        governing_rows=gov_rows,
        diagnostic_rows=diag_rows,
        exploratory_rows=exp_rows,
        routing_by_service=routing_summaries,
        sample_traces=sample_traces,
        diagnostic_traces=diagnostic_traces,
        member_diagnostics=member_diagnostics,
        member_headroom=list(member_headroom_by_key.values()),
        seam_summaries=seam_summaries,
        power_summaries=power_summaries,
        effective_member_inputs=effective_member_inputs,
        member_eval_ids={k: sorted(set(v)) for k, v in sorted(all_member_eval_ids.items())},
        observation_digests=obs_digests,
        observation_ledger=obs_ledger,
        unmapped_brief_clauses=unmapped_clauses_dump,
        warnings=sorted(set(warnings)),
    )
