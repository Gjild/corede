"""Common-brief SystemSuite comparison, extra-point cross-eval, and strict replay.

Zero NiceGUI imports.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.compliance import ComplianceStatus
from corede.engine.identity import canonical_digest, get_solver_version
from corede.engine.suite_adapter import evaluate_member_exact_samples
from corede.engine.suite_codec import get_solver_code_revision
from corede.engine.suite_eval import (
    SuiteComplianceRow,
    SuiteEvaluationRecord,
    SuiteSamplePointRecord,
    SuiteSampleTrace,
    SuiteSeamSummary,
    evaluate_suite,
)
from corede.engine.suite_models import SuiteBrief, SystemSuite
from corede.engine.suite_routing import lookup_atom_owner, resolve_service_routing


class SuiteDecisionNote(BaseModel):
    """Engineer's recorded trade decision and rationale (outside numerical run IDs)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    decision: Literal["select_a", "select_b", "defer"]
    rationale: str = Field(min_length=1)
    decisive_requirement: str | None = None
    coverage_limitations: list[str] = Field(default_factory=list)
    recorded_at_iso: str | None = None


class SuitePairedPointDelta(BaseModel):
    """Single paired comparison point (B - A) at a common exact coordinate and corner."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    freq_hz: float
    temp_c: float
    value_a: float | None = None
    value_b: float | None = None
    delta_b_minus_a: float | None = None
    available: bool = False
    unavailable_reason: str | None = None


class SuiteSampledComparison(BaseModel):
    """Requirement-aligned sampled comparison showing independent extrema and paired deltas."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    requirement_id: str
    service_id: str
    metric: Literal["MDS", "SFDR3"]
    unit: str
    status_a: ComplianceStatus
    status_b: ComplianceStatus
    extremum_a: float | None = None
    limiting_freq_a_hz: float | None = None
    limiting_temp_a_c: float | None = None
    qual_a: str = "incomplete"
    extremum_b: float | None = None
    limiting_freq_b_hz: float | None = None
    limiting_temp_b_c: float | None = None
    qual_b: str = "incomplete"
    extremum_delta_b_minus_a: float | None = None
    paired_points: list[SuitePairedPointDelta] = Field(default_factory=list)
    extra_cross_evaluated_coords_hz: list[float] = Field(default_factory=list)
    missing_pair_reasons: list[str] = Field(default_factory=list)


class SuiteAlignedRowComparison(BaseModel):
    """Requirement-aligned status, margin, and seam comparison across A and B."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    parent_requirement_id: str
    method: str
    scope_label: str
    row_a: SuiteComplianceRow | None = None
    row_b: SuiteComplianceRow | None = None
    seams_a: list[SuiteSeamSummary] = Field(default_factory=list)
    seams_b: list[SuiteSeamSummary] = Field(default_factory=list)


class SuiteComparisonRecord(BaseModel):
    """Portable common-brief comparison record for two SystemSuite candidates."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    format: Literal["corede.suite_comparison"] = "corede.suite_comparison"
    record_version: Literal[1] = 1
    solver_code_revision: str = Field(default_factory=get_solver_code_revision)
    package_version: str = Field(default_factory=get_solver_version)
    brief_from: Literal["a", "b"] = "a"
    frozen_brief: SuiteBrief
    frozen_brief_id: str
    suite_a_id: str
    suite_a_name: str
    run_id_a: str
    suite_b_id: str
    suite_b_name: str
    run_id_b: str
    record_a: SuiteEvaluationRecord
    record_b: SuiteEvaluationRecord
    aligned_rows: list[SuiteAlignedRowComparison] = Field(default_factory=list)
    sampled_comparisons: list[SuiteSampledComparison] = Field(default_factory=list)
    decision_note: SuiteDecisionNote | None = None


class SuiteReplayBundle(BaseModel):
    """Self-contained strict replay bundle capturing frozen brief, inputs, and expected comparison."""

    model_config = ConfigDict(arbitrary_types_allowed=True, allow_inf_nan=False, extra="forbid")

    format: Literal["corede.suite_replay"] = "corede.suite_replay"
    bundle_version: Literal[1] = 1
    solver_code_revision: str = Field(default_factory=get_solver_code_revision)
    package_version: str = Field(default_factory=get_solver_version)
    frozen_brief: SuiteBrief
    snapshot_a: SystemSuite
    snapshot_b: SystemSuite
    expected_comparison: SuiteComparisonRecord


class SuiteReplayVerificationResult(BaseModel):
    """Strict replay verification outcome for a SuiteReplayBundle."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    reconciled: bool
    solver_version_changed: bool
    expected_solver_revision: str
    actual_solver_revision: str
    discrepancies: list[str] = Field(default_factory=list)
    decision_note: SuiteDecisionNote | None = None


def _prepare_candidate_against_brief(candidate: SystemSuite, frozen_brief: SuiteBrief) -> SystemSuite:
    """Apply frozen brief onto candidate copy while preserving candidate configs, routes, and evidence."""
    valid_case_ids = {c.case_id for c in frozen_brief.cases}
    valid_svc_ids = {s.service_id for s in frozen_brief.services}
    valid_alloc_ids = {a.allocation_id for a in candidate.allocations if a.service_id in valid_svc_ids}
    return candidate.model_copy(
        update={
            "brief": frozen_brief.model_copy(deep=True),
            "case_assignments": [ca for ca in candidate.case_assignments if ca.case_id in valid_case_ids],
            "allocations": [a for a in candidate.allocations if a.allocation_id in valid_alloc_ids],
            "handoffs": [
                h
                for h in candidate.handoffs
                if h.service_id in valid_svc_ids
                and h.from_allocation_id in valid_alloc_ids
                and h.to_allocation_id in valid_alloc_ids
            ],
        },
        deep=True,
    )


def _cross_evaluate_extra_point(
    candidate: SystemSuite,
    record: SuiteEvaluationRecord,
    service_id: str,
    requirement_id: str,
    metric: Literal["MDS", "SFDR3"],
    freq_hz: float,
    temp_c: float,
) -> tuple[SuiteSamplePointRecord, SuiteEvaluationRecord]:
    """Evaluate candidate's selected path at an extra decisive coordinate and update trace in record."""
    svc = next(s for s in candidate.brief.services if s.service_id == service_id)
    ca = next((c for c in candidate.case_assignments if c.case_id == svc.case_id), None)
    cfg = next((c for c in candidate.configurations if ca is not None and c.config_id == ca.config_id), None)
    ifaces = {x.interface_id: x for x in candidate.interfaces}
    rt = resolve_service_routing(svc, candidate.allocations, cfg, ifaces)
    atom = lookup_atom_owner(rt, freq_hz)
    if atom is None or atom.status != "owned" or atom.owner_instance_id if hasattr(atom, "owner_instance_id") else False:
        pass
    if atom is None or atom.status != "owned" or atom.instance_id is None or atom.interface_id is None:
        pt = SuiteSamplePointRecord(
            freq_hz=freq_hz,
            temp_c=temp_c,
            value=None,
            status=f"route_{atom.status if atom else 'uncovered'}",
            mandatory=False,
            plane_mapped=False,
            reason=f"Route {atom.status if atom else 'uncovered'} at {freq_hz:.3f} Hz.",
        )
        return pt, record

    inst = next(i for i in candidate.instances if i.instance_id == atom.instance_id)
    iface = ifaces[atom.interface_id]
    plane_ok = iface.direct_plane_correspondence.get(inst.native_plane_id) == svc.required_plane_id
    def_obj = next(d for d in candidate.designs if d.definition_id == inst.definition_id)
    req_obj = next(r for r in candidate.brief.requirements if r.requirement_id == requirement_id)
    rf_state = cfg.instance_rf_states.get(inst.instance_id) if cfg is not None else None
    rbw = svc.rbw_hz if svc.rbw_hz is not None else def_obj.design.scenario.rbw_hz
    rtbw = svc.rtbw_hz if svc.rtbw_hz is not None else def_obj.design.scenario.rtbw_hz
    snr = svc.ref_snr_db if svc.ref_snr_db is not None else def_obj.design.scenario.snr_min_db
    lin_mode = svc.linearity_mode or def_obj.design.scenario.linearity_mode or def_obj.design.scenario.conservatism.linearity_mode

    bundle = evaluate_member_exact_samples(
        def_obj,
        unresolved_assets=candidate.unresolved_assets,
        freqs_hz=[freq_hz],
        temp_corners_c=[temp_c],
        rbw_hz=rbw,
        rtbw_hz=rtbw,
        snr_min_db=snr,
        linearity_mode=lin_mode,
        source_noise_basis=svc.source_noise_basis,
        rf_state_name=rf_state,
        measured_only=getattr(req_obj, "measured_only", False),
    )
    sp = bundle.samples.get((freq_hz, temp_c, metric))
    pt = SuiteSamplePointRecord(
        freq_hz=freq_hz,
        temp_c=temp_c,
        value=sp.value if sp else None,
        status=sp.status if sp else "missing",
        mandatory=False,
        is_estimated=sp.is_estimated if sp else False,
        plane_mapped=plane_ok,
        instance_id=inst.instance_id,
        interface_id=iface.interface_id,
        reason=sp.reason if sp else "Missing sample",
    )

    new_traces: list[SuiteSampleTrace] = []
    for tr in record.sample_traces:
        if tr.requirement_id == requirement_id and tr.metric == metric and tr.temp_c == temp_c:
            pts = sorted([*tr.points, pt], key=lambda p: p.freq_hz)
            new_traces.append(tr.model_copy(update={"points": pts}))
        else:
            new_traces.append(tr)
    return pt, record.model_copy(update={"sample_traces": new_traces})


def compare_suites(
    suite_a: SystemSuite,
    suite_b: SystemSuite,
    *,
    brief_from: Literal["a", "b"] = "a",
    decision_note: SuiteDecisionNote | None = None,
) -> SuiteComparisonRecord:
    """Compare two SystemSuite candidates against a frozen brief."""
    frozen_brief = (suite_a.brief if brief_from == "a" else suite_b.brief).model_copy(deep=True)
    frozen_brief_id = canonical_digest(frozen_brief.model_dump(mode="python"))

    cand_a = _prepare_candidate_against_brief(suite_a, frozen_brief)
    cand_b = _prepare_candidate_against_brief(suite_b, frozen_brief)

    rec_a = evaluate_suite(cand_a)
    rec_b = evaluate_suite(cand_b)

    rows_a = {r.parent_requirement_id: r for r in rec_a.governing_rows + rec_a.diagnostic_rows}
    rows_b = {r.parent_requirement_id: r for r in rec_b.governing_rows + rec_b.diagnostic_rows}
    all_req_ids = sorted(set(rows_a) | set(rows_b), key=lambda rid: (rid.startswith("builtin:"), rid))

    aligned: list[SuiteAlignedRowComparison] = []
    for rid in all_req_ids:
        ra = rows_a.get(rid)
        rb = rows_b.get(rid)
        ref = ra or rb
        assert ref is not None
        aligned.append(
            SuiteAlignedRowComparison(
                parent_requirement_id=rid,
                method=ref.method,
                scope_label=ref.scope_label,
                row_a=ra,
                row_b=rb,
                seams_a=[s for s in rec_a.seam_summaries if s.requirement_id == rid],
                seams_b=[s for s in rec_b.seam_summaries if s.requirement_id == rid],
            )
        )

    sampled_cmps: list[SuiteSampledComparison] = []
    for req in frozen_brief.requirements:
        if req.method != "sampled_target":
            continue
        rid = req.requirement_id
        ra = rows_a.get(rid)
        rb = rows_b.get(rid)
        unit = "dBm" if req.metric == "MDS" else "dB"

        tr_a = {(t.temp_c): {p.freq_hz: p for p in t.points} for t in rec_a.sample_traces if t.requirement_id == rid}
        tr_b = {(t.temp_c): {p.freq_hz: p for p in t.points} for t in rec_b.sample_traces if t.requirement_id == rid}

        extra_coords: list[float] = []
        # Cross-evaluate decisive limiting coordinate if present on one candidate and absent on the other
        for lim_f, lim_t, target_cand, target_rec, target_tr, is_target_b in (
            (ra.limiting_freq_hz if ra else None, ra.limiting_temp_c if ra else None, cand_b, rec_b, tr_b, True),
            (rb.limiting_freq_hz if rb else None, rb.limiting_temp_c if rb else None, cand_a, rec_a, tr_a, False),
        ):
            if lim_f is not None and lim_t is not None:
                if lim_t in target_tr and lim_f not in target_tr[lim_t]:
                    pt_new, updated_rec = _cross_evaluate_extra_point(
                        target_cand, target_rec, req.service_id, rid, req.metric, lim_f, lim_t
                    )
                    target_tr[lim_t][lim_f] = pt_new
                    extra_coords.append(lim_f)
                    if is_target_b:
                        rec_b = updated_rec
                    else:
                        rec_a = updated_rec

        paired_pts: list[SuitePairedPointDelta] = []
        miss_reasons: set[str] = set()
        common_temps = sorted(set(tr_a) & set(tr_b))
        for tc in common_temps:
            fa_map = tr_a[tc]
            fb_map = tr_b[tc]
            for f_hz in sorted(set(fa_map) | set(fb_map)):
                pa = fa_map.get(f_hz)
                pb = fb_map.get(f_hz)
                if pa is None or pb is None:
                    if f_hz in extra_coords:
                        miss_reasons.add(f"Missing coordinate {f_hz:.3f} Hz on one candidate.")
                    continue
                if not pa.plane_mapped or not pb.plane_mapped:
                    rsn = "Incompatible physical plane mapping."
                    miss_reasons.add(rsn)
                    paired_pts.append(
                        SuitePairedPointDelta(
                            freq_hz=f_hz,
                            temp_c=tc,
                            value_a=pa.value if pa.plane_mapped else None,
                            value_b=pb.value if pb.plane_mapped else None,
                            available=False,
                            unavailable_reason=rsn,
                        )
                    )
                    continue
                if pa.status != "admissible" or pb.status != "admissible" or pa.value is None or pb.value is None:
                    rsn = pa.reason if pa.status != "admissible" else pb.reason
                    miss_reasons.add(rsn)
                    paired_pts.append(
                        SuitePairedPointDelta(
                            freq_hz=f_hz,
                            temp_c=tc,
                            value_a=pa.value,
                            value_b=pb.value,
                            available=False,
                            unavailable_reason=rsn,
                        )
                    )
                    continue
                paired_pts.append(
                    SuitePairedPointDelta(
                        freq_hz=f_hz,
                        temp_c=tc,
                        value_a=pa.value,
                        value_b=pb.value,
                        delta_b_minus_a=pb.value - pa.value,
                        available=True,
                    )
                )

        ext_a = ra.value if ra else None
        ext_b = rb.value if rb else None
        ext_delta = (ext_b - ext_a) if (ext_a is not None and ext_b is not None) else None

        sampled_cmps.append(
            SuiteSampledComparison(
                requirement_id=rid,
                service_id=req.service_id,
                metric=req.metric,
                unit=unit,
                status_a=ra.status if ra else ComplianceStatus.UNEVALUATED,
                status_b=rb.status if rb else ComplianceStatus.UNEVALUATED,
                extremum_a=ext_a,
                limiting_freq_a_hz=ra.limiting_freq_hz if ra else None,
                limiting_temp_a_c=ra.limiting_temp_c if ra else None,
                qual_a=ra.qualification if ra else "incomplete",
                extremum_b=ext_b,
                limiting_freq_b_hz=rb.limiting_freq_hz if rb else None,
                limiting_temp_b_c=rb.limiting_temp_c if rb else None,
                qual_b=rb.qualification if rb else "incomplete",
                extremum_delta_b_minus_a=ext_delta,
                paired_points=paired_pts,
                extra_cross_evaluated_coords_hz=sorted(set(extra_coords)),
                missing_pair_reasons=sorted(miss_reasons),
            )
        )

    return SuiteComparisonRecord(
        brief_from=brief_from,
        frozen_brief=frozen_brief,
        frozen_brief_id=frozen_brief_id,
        suite_a_id=suite_a.suite_id,
        suite_a_name=suite_a.name,
        run_id_a=rec_a.suite_run_id,
        suite_b_id=suite_b.suite_id,
        suite_b_name=suite_b.name,
        run_id_b=rec_b.suite_run_id,
        record_a=rec_a,
        record_b=rec_b,
        aligned_rows=aligned,
        sampled_comparisons=sampled_cmps,
        decision_note=decision_note,
    )


def create_suite_replay_bundle(comparison: SuiteComparisonRecord, suite_a: SystemSuite, suite_b: SystemSuite) -> SuiteReplayBundle:
    """Capture a self-contained replay bundle for a reviewed suite comparison."""
    return SuiteReplayBundle(
        solver_code_revision=comparison.solver_code_revision,
        package_version=comparison.package_version,
        frozen_brief=comparison.frozen_brief.model_copy(deep=True),
        snapshot_a=suite_a.model_copy(deep=True),
        snapshot_b=suite_b.model_copy(deep=True),
        expected_comparison=comparison.model_copy(deep=True),
    )


def replay_suite_bundle(
    bundle: SuiteReplayBundle,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> SuiteReplayVerificationResult:
    """Recompute comparison from captured snapshots and reconcile statuses, coords, and values."""
    actual_rev = get_solver_code_revision()
    solver_changed = actual_rev != bundle.solver_code_revision
    discrepancies: list[str] = []

    if solver_changed:
        discrepancies.append(
            f"Solver revision changed: expected={bundle.solver_code_revision}, actual={actual_rev}."
        )

    recomputed = compare_suites(
        bundle.snapshot_a,
        bundle.snapshot_b,
        brief_from=bundle.expected_comparison.brief_from,
        decision_note=bundle.expected_comparison.decision_note,
    )
    # Force frozen_brief check
    if recomputed.frozen_brief_id != bundle.expected_comparison.frozen_brief_id:
        discrepancies.append("Frozen brief ID mismatch between bundle and snapshots.")

    exp = bundle.expected_comparison
    if not solver_changed:
        if recomputed.run_id_a != exp.run_id_a:
            discrepancies.append(f"Run ID A mismatch: expected={exp.run_id_a}, actual={recomputed.run_id_a}.")
        if recomputed.run_id_b != exp.run_id_b:
            discrepancies.append(f"Run ID B mismatch: expected={exp.run_id_b}, actual={recomputed.run_id_b}.")

    # Reconcile aligned rows
    exp_rows = {r.parent_requirement_id: r for r in exp.aligned_rows}
    act_rows = {r.parent_requirement_id: r for r in recomputed.aligned_rows}
    if set(exp_rows) != set(act_rows):
        discrepancies.append(f"Aligned row keys differ: {sorted(set(exp_rows) ^ set(act_rows))}.")
    else:
        for rid, er in exp_rows.items():
            ar = act_rows[rid]
            for side, r_e, r_a in (("A", er.row_a, ar.row_a), ("B", er.row_b, ar.row_b)):
                if (r_e is None) != (r_a is None):
                    discrepancies.append(f"Row '{rid}' presence mismatch on {side}.")
                    continue
                if r_e is not None and r_a is not None:
                    if r_e.status != r_a.status:
                        discrepancies.append(
                            f"Row '{rid}' ({side}) status mismatch: expected={r_e.status.value}, actual={r_a.status.value}."
                        )
                    if (r_e.value is None) != (r_a.value is None):
                        discrepancies.append(f"Row '{rid}' ({side}) value availability mismatch.")
                    elif r_e.value is not None and r_a.value is not None:
                        if not math.isclose(r_e.value, r_a.value, rel_tol=rtol, abs_tol=atol):
                            discrepancies.append(
                                f"Row '{rid}' ({side}) value mismatch: expected={r_e.value}, actual={r_a.value}."
                            )

    # Reconcile sampled paired coordinates and values
    exp_sc = {s.requirement_id: s for s in exp.sampled_comparisons}
    act_sc = {s.requirement_id: s for s in recomputed.sampled_comparisons}
    for rid, es in exp_sc.items():
        as_ = act_sc.get(rid)
        if as_ is None:
            discrepancies.append(f"Missing sampled comparison '{rid}'.")
            continue
        e_pts = {(p.freq_hz, p.temp_c): p for p in es.paired_points}
        a_pts = {(p.freq_hz, p.temp_c): p for p in as_.paired_points}
        if set(e_pts) != set(a_pts):
            discrepancies.append(f"Sampled grid coordinates differ on '{rid}'.")
            continue
        for k, ep in e_pts.items():
            ap = a_pts[k]
            if ep.available != ap.available:
                discrepancies.append(f"Sampled pair {k} on '{rid}' availability mismatch.")
            elif ep.available and ep.delta_b_minus_a is not None and ap.delta_b_minus_a is not None:
                if not math.isclose(ep.delta_b_minus_a, ap.delta_b_minus_a, rel_tol=rtol, abs_tol=atol):
                    discrepancies.append(f"Sampled pair {k} on '{rid}' delta mismatch.")

    return SuiteReplayVerificationResult(
        reconciled=(len(discrepancies) == 0),
        solver_version_changed=solver_changed,
        expected_solver_revision=bundle.solver_code_revision,
        actual_solver_revision=actual_rev,
        discrepancies=discrepancies,
        decision_note=exp.decision_note,
    )
