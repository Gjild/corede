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


class SuiteMemberHardwareDiff(BaseModel):
    """Per-member receiver hardware, RF health, and ADC headroom comparison between A and B."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    definition_id: str
    label_a: str | None = None
    label_b: str | None = None
    status: Literal["unchanged", "modified", "added_in_b", "removed_in_b"]
    stages_added: list[str] = Field(default_factory=list)
    stages_removed: list[str] = Field(default_factory=list)
    stages_reordered: bool = False
    order_a: list[str] = Field(default_factory=list)
    order_b: list[str] = Field(default_factory=list)
    stage_param_changes: list[str] = Field(default_factory=list)
    rf_health_crit_a: int = 0
    rf_health_crit_b: int = 0
    rf_health_warn_a: int = 0
    rf_health_warn_b: int = 0
    adc_headroom_a_db: float | None = None
    adc_headroom_b_db: float | None = None
    adc_headroom_delta_db: float | None = None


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
    member_hardware_diffs: list[SuiteMemberHardwareDiff] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
    )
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


def _format_diff_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return str(val).lower()
    if isinstance(val, (int, float)):
        return f"{float(val):g}"
    if val is None:
        return "unset"
    return str(val)


def _compute_member_hardware_diffs(
    cand_a: SystemSuite,
    cand_b: SystemSuite,
    rec_a: SuiteEvaluationRecord,
    rec_b: SuiteEvaluationRecord,
) -> list[SuiteMemberHardwareDiff]:
    """Compare embedded receiver definitions, RF health counts, and ADC headroom across A and B."""
    defs_a = {d.definition_id: d for d in cand_a.designs}
    defs_b = {d.definition_id: d for d in cand_b.designs}
    lin_b_map = {d.design.lineage_id: d.definition_id for d in cand_b.designs}

    def _diag_counts(rec: SuiteEvaluationRecord, def_id: str) -> tuple[int, int]:
        crit = sum(1 for d in rec.member_diagnostics if d.definition_id == def_id and d.severity == "critical")
        warn = sum(1 for d in rec.member_diagnostics if d.definition_id == def_id and d.severity == "warning")
        return crit, warn

    def _worst_hr(rec: SuiteEvaluationRecord, def_id: str) -> float | None:
        vals = [
            float(m.clipping_margin_hard_db)
            for m in rec.member_headroom
            if m.definition_id == def_id and m.available and m.clipping_margin_hard_db is not None
        ]
        return min(vals) if vals else None

    pairs: list[tuple[str, Any, Any]] = []
    matched_b: set[str] = set()
    for da in cand_a.designs:
        did = da.definition_id
        if did in defs_b:
            pairs.append((did, da, defs_b[did]))
            matched_b.add(did)
        elif da.design.lineage_id in lin_b_map and lin_b_map[da.design.lineage_id] not in defs_a:
            bid = lin_b_map[da.design.lineage_id]
            pairs.append((did, da, defs_b[bid]))
            matched_b.add(bid)
        else:
            pairs.append((did, da, None))
    for db in cand_b.designs:
        if db.definition_id not in matched_b:
            pairs.append((db.definition_id, None, db))

    _SKIP_STAGE_FIELDS = {"id", "name", "kind", "param_provenance", "data_origin", "fidelity"}
    diffs: list[SuiteMemberHardwareDiff] = []
    for def_id, da, db in pairs:
        if da is None and db is not None:
            cb, wb = _diag_counts(rec_b, db.definition_id)
            hr_b = _worst_hr(rec_b, db.definition_id)
            diffs.append(
                SuiteMemberHardwareDiff(
                    definition_id=def_id,
                    label_b=db.label,
                    status="added_in_b",
                    order_b=[s.id for s in db.design.chain.stages],
                    rf_health_crit_b=cb,
                    rf_health_warn_b=wb,
                    adc_headroom_b_db=hr_b,
                )
            )
            continue
        if db is None and da is not None:
            ca_c, wa = _diag_counts(rec_a, da.definition_id)
            hr_a = _worst_hr(rec_a, da.definition_id)
            diffs.append(
                SuiteMemberHardwareDiff(
                    definition_id=def_id,
                    label_a=da.label,
                    status="removed_in_b",
                    order_a=[s.id for s in da.design.chain.stages],
                    rf_health_crit_a=ca_c,
                    rf_health_warn_a=wa,
                    adc_headroom_a_db=hr_a,
                )
            )
            continue
        assert da is not None and db is not None
        ca_c, wa = _diag_counts(rec_a, da.definition_id)
        cb_c, wb = _diag_counts(rec_b, db.definition_id)
        hr_a = _worst_hr(rec_a, da.definition_id)
        hr_b = _worst_hr(rec_b, db.definition_id)
        hr_delta = (hr_b - hr_a) if (hr_a is not None and hr_b is not None) else None

        ch_a = da.design.chain
        ch_b = db.design.chain
        order_a = [s.id for s in ch_a.stages]
        order_b = [s.id for s in ch_b.stages]
        map_a = {s.id: s for s in ch_a.stages}
        map_b = {s.id: s for s in ch_b.stages}
        added = [sid for sid in order_b if sid not in map_a]
        removed = [sid for sid in order_a if sid not in map_b]
        shared_a = [sid for sid in order_a if sid in map_b]
        shared_b = [sid for sid in order_b if sid in map_a]
        reordered = shared_a != shared_b

        param_changes: list[str] = []
        for sid in shared_b:
            sa = map_a[sid]
            sb = map_b[sid]
            if sa.kind != sb.kind:
                param_changes.append(f"{sid}: type {sa.kind} → {sb.kind}")
                continue
            da_dump = sa.model_dump(mode="python")
            db_dump = sb.model_dump(mode="python")
            for key in sorted(set(da_dump) | set(db_dump)):
                if key in _SKIP_STAGE_FIELDS:
                    continue
                va = da_dump.get(key)
                vb = db_dump.get(key)
                if va != vb:
                    if isinstance(va, (int, float, bool, str, type(None))) and isinstance(
                        vb, (int, float, bool, str, type(None))
                    ):
                        param_changes.append(
                            f"{sid}.{key}: {_format_diff_scalar(va)} → {_format_diff_scalar(vb)}"
                        )
                    else:
                        param_changes.append(f"{sid}.{key} updated")

        for ep_name, ea, eb in (("antenna", ch_a.antenna, ch_b.antenna), ("adc", ch_a.adc, ch_b.adc)):
            if (ea is None) != (eb is None):
                param_changes.append(f"{ep_name}: {'added' if eb is not None else 'removed'}")
            elif ea is not None and eb is not None:
                ea_d = ea.model_dump(mode="python")
                eb_d = eb.model_dump(mode="python")
                for key in sorted(set(ea_d) | set(eb_d)):
                    if key in _SKIP_STAGE_FIELDS:
                        continue
                    if ea_d.get(key) != eb_d.get(key):
                        va, vb = ea_d.get(key), eb_d.get(key)
                        if isinstance(va, (int, float, bool, str, type(None))) and isinstance(
                            vb, (int, float, bool, str, type(None))
                        ):
                            param_changes.append(
                                f"{ep_name}.{key}: {_format_diff_scalar(va)} → {_format_diff_scalar(vb)}"
                            )
                        else:
                            param_changes.append(f"{ep_name}.{key} updated")

        is_modified = bool(added or removed or reordered or param_changes)
        diffs.append(
            SuiteMemberHardwareDiff(
                definition_id=def_id,
                label_a=da.label,
                label_b=db.label,
                status="modified" if is_modified else "unchanged",
                stages_added=added,
                stages_removed=removed,
                stages_reordered=reordered,
                order_a=order_a,
                order_b=order_b,
                stage_param_changes=param_changes,
                rf_health_crit_a=ca_c,
                rf_health_crit_b=cb_c,
                rf_health_warn_a=wa,
                rf_health_warn_b=wb,
                adc_headroom_a_db=hr_a,
                adc_headroom_b_db=hr_b,
                adc_headroom_delta_db=hr_delta,
            )
        )
    return diffs


def compare_suites(
    suite_a: SystemSuite,
    suite_b: SystemSuite,
    *,
    brief_from: Literal["a", "b"] = "a",
    decision_note: SuiteDecisionNote | None = None,
    frozen_brief_override: SuiteBrief | None = None,
) -> SuiteComparisonRecord:
    """Compare two SystemSuite candidates against a frozen brief."""
    frozen_brief = (
        frozen_brief_override.model_copy(deep=True)
        if frozen_brief_override is not None
        else (suite_a.brief if brief_from == "a" else suite_b.brief).model_copy(deep=True)
    )
    frozen_brief_id = canonical_digest(frozen_brief.model_dump(mode="python"))

    cand_a = _prepare_candidate_against_brief(suite_a, frozen_brief)
    cand_b = _prepare_candidate_against_brief(suite_b, frozen_brief)

    rec_a = evaluate_suite(cand_a)
    rec_b = evaluate_suite(cand_b)

    # Identify decisive candidate-specific limiting coordinates and cross-evaluate full records
    extra_for_a: dict[str, list[float]] = {}
    extra_for_b: dict[str, list[float]] = {}
    extra_coords_by_req_sets: dict[str, set[float]] = {}
    init_rows_a = {r.parent_requirement_id: r for r in rec_a.governing_rows + rec_a.diagnostic_rows}
    init_rows_b = {r.parent_requirement_id: r for r in rec_b.governing_rows + rec_b.diagnostic_rows}
    svcs_by_id = {s.service_id: s for s in frozen_brief.services}

    def _in_req_scope(req_obj: Any, freq_hz: float) -> bool:
        svc_obj = svcs_by_id.get(req_obj.service_id)
        intervals = getattr(req_obj, "scope_intervals_hz", None) or (
            svc_obj.required_intervals_hz if svc_obj is not None else []
        )
        return any(float(iv.f_min_hz) <= freq_hz <= float(iv.f_max_hz) for iv in intervals)

    for req in frozen_brief.requirements:
        if req.method != "sampled_target":
            continue
        rid = req.requirement_id
        ra0 = init_rows_a.get(rid)
        rb0 = init_rows_b.get(rid)
        tr_a0 = {t.temp_c: {p.freq_hz for p in t.points} for t in rec_a.sample_traces if t.requirement_id == rid}
        tr_b0 = {t.temp_c: {p.freq_hz for p in t.points} for t in rec_b.sample_traces if t.requirement_id == rid}
        if ra0 and ra0.limiting_freq_hz is not None and ra0.limiting_temp_c is not None:
            if ra0.limiting_temp_c in tr_b0 and ra0.limiting_freq_hz not in tr_b0[ra0.limiting_temp_c]:
                extra_for_b.setdefault(req.service_id, []).append(ra0.limiting_freq_hz)
                extra_coords_by_req_sets.setdefault(rid, set()).add(ra0.limiting_freq_hz)
        if rb0 and rb0.limiting_freq_hz is not None and rb0.limiting_temp_c is not None:
            if rb0.limiting_temp_c in tr_a0 and rb0.limiting_freq_hz not in tr_a0[rb0.limiting_temp_c]:
                extra_for_a.setdefault(req.service_id, []).append(rb0.limiting_freq_hz)
                extra_coords_by_req_sets.setdefault(rid, set()).add(rb0.limiting_freq_hz)

    if extra_for_a:
        rec_a = evaluate_suite(cand_a, extra_eval_coords_by_service=extra_for_a)
    if extra_for_b:
        rec_b = evaluate_suite(cand_b, extra_eval_coords_by_service=extra_for_b)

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
        extra_coords_set = set(extra_coords_by_req_sets.get(rid, set()))

        # If A and B have shifted crossover seams with no shared grid point strictly inside the
        # shifted sub-band, include the midpoint in the paired comparison grid (cross-evaluated
        # without altering rec_a / rec_b run IDs).
        rt_a = rec_a.routing_by_service.get(req.service_id)
        rt_b = rec_b.routing_by_service.get(req.service_id)
        seams_a_hz = sorted({float(s["seam_freq_hz"]) for s in (rt_a.seams if rt_a else [])})
        seams_b_hz = sorted({float(s["seam_freq_hz"]) for s in (rt_b.seams if rt_b else [])})
        seam_midpoints: set[float] = set()
        if seams_a_hz != seams_b_hz and seams_a_hz and seams_b_hz:
            shared_freqs = set().union(*tr_a.values()) & set().union(*tr_b.values()) if (tr_a and tr_b) else set()
            all_seams = sorted(set(seams_a_hz) | set(seams_b_hz))
            for s0, s1 in zip(all_seams, all_seams[1:]):
                if s1 > s0 and not any(s0 < f < s1 for f in shared_freqs):
                    mid = 0.5 * (s0 + s1)
                    if _in_req_scope(req, mid):
                        seam_midpoints.add(mid)

        paired_pts: list[SuitePairedPointDelta] = []
        miss_reasons: set[str] = set()
        common_temps = sorted(set(tr_a) | set(tr_b))
        for tc in common_temps:
            fa_map = tr_a.get(tc, {})
            fb_map = tr_b.get(tc, {})
            union_freqs = sorted(set(fa_map) | set(fb_map) | (seam_midpoints if (tc in tr_a and tc in tr_b) else set()))
            for f_hz in union_freqs:
                pa = fa_map.get(f_hz)
                pb = fb_map.get(f_hz)
                # Cross-evaluate candidate-specific breakpoint/seam coordinates on the missing side
                # so crossover moves produce complete paired deltas without mutating suite_run_id.
                if pa is None and tc in tr_a and _in_req_scope(req, f_hz):
                    pa, _ = _cross_evaluate_extra_point(cand_a, rec_a, req.service_id, rid, req.metric, f_hz, tc)
                    extra_coords_set.add(f_hz)
                if pb is None and tc in tr_b and _in_req_scope(req, f_hz):
                    pb, _ = _cross_evaluate_extra_point(cand_b, rec_b, req.service_id, rid, req.metric, f_hz, tc)
                    extra_coords_set.add(f_hz)
                if pa is None or pb is None:
                    rsn = f"Exact sample unavailable on candidate {'A' if pa is None else 'B'}."
                    miss_reasons.add(rsn)
                    paired_pts.append(SuitePairedPointDelta(
                        freq_hz=f_hz, temp_c=tc,
                        value_a=pa.value if pa else None, value_b=pb.value if pb else None,
                        unavailable_reason=rsn,
                    ))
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
                    rsn = " ".join(
                        f"{side}: {point.reason or 'No admissible value.'}"
                        for side, point in (("A", pa), ("B", pb))
                        if point.status != "admissible" or point.value is None
                    )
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
                extra_cross_evaluated_coords_hz=sorted(extra_coords_set),
                missing_pair_reasons=sorted(miss_reasons),
            )
        )

    member_hardware_diffs = _compute_member_hardware_diffs(cand_a, cand_b, rec_a, rec_b)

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
        member_hardware_diffs=member_hardware_diffs,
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


def _reconcile_fields(
    expected: BaseModel, actual: BaseModel, fields: set[str], label: str,
    discrepancies: list[str], *, rtol: float, atol: float, exclude: set[str] | None = None,
) -> None:
    ignored = fields | (exclude or set())
    if expected.model_dump(mode="json", exclude=ignored) != actual.model_dump(mode="json", exclude=ignored):
        discrepancies.append(f"{label} metadata or scope mismatch.")
    for name in sorted(fields):
        ev, av = getattr(expected, name), getattr(actual, name)
        if (ev is None) != (av is None):
            discrepancies.append(f"{label} {name} availability mismatch.")
        elif ev is not None and av is not None and not math.isclose(ev, av, rel_tol=rtol, abs_tol=atol):
            discrepancies.append(f"{label} {name} mismatch: {ev} vs {av}.")


def _reconcile_suite_record(
    label: str,
    exp: SuiteEvaluationRecord,
    act: SuiteEvaluationRecord,
    *,
    rtol: float,
    atol: float,
    solver_changed: bool,
    discrepancies: list[str],
) -> None:
    if not solver_changed and exp.suite_run_id != act.suite_run_id:
        discrepancies.append(f"{label} suite_run_id mismatch: expected={exp.suite_run_id}, actual={act.suite_run_id}.")
    if exp.overall_status != act.overall_status:
        discrepancies.append(f"{label} overall_status mismatch: expected={exp.overall_status.value}, actual={act.overall_status.value}.")
    if exp.evaluated_case_ids != act.evaluated_case_ids or exp.omitted_required_case_ids != act.omitted_required_case_ids:
        discrepancies.append(f"{label} evaluated/omitted case scope mismatch.")
    if exp.effective_member_inputs != act.effective_member_inputs:
        discrepancies.append(f"{label} effective_member_inputs mismatch.")
    if exp.observation_digests != act.observation_digests:
        discrepancies.append(f"{label} observation_digests mismatch.")
    if exp.member_eval_ids != act.member_eval_ids:
        discrepancies.append(f"{label} member_eval_ids mismatch.")

    # Routing summaries
    if set(exp.routing_by_service) != set(act.routing_by_service):
        discrepancies.append(
            f"{label} routing_by_service keys differ: {sorted(set(exp.routing_by_service) ^ set(act.routing_by_service))}."
        )
    else:
        for sid, er in exp.routing_by_service.items():
            ar = act.routing_by_service[sid]
            if er.model_dump(mode="python") != ar.model_dump(mode="python"):
                discrepancies.append(f"{label} routing summary mismatch for service '{sid}'.")

    # Governing, diagnostic, exploratory rows
    for grp_name, e_list, a_list in (
        ("governing_rows", exp.governing_rows, act.governing_rows),
        ("diagnostic_rows", exp.diagnostic_rows, act.diagnostic_rows),
        ("exploratory_rows", exp.exploratory_rows, act.exploratory_rows),
    ):
        e_map = {r.row_id: r for r in e_list}
        a_map = {r.row_id: r for r in a_list}
        if len(e_map) != len(e_list):
            discrepancies.append(f"{label} {grp_name} contains duplicate row keys.")
        if set(e_map) != set(a_map):
            discrepancies.append(f"{label} {grp_name} keys differ: {sorted(set(e_map) ^ set(a_map))}.")
        for rid in sorted(set(e_map) & set(a_map)):
            _reconcile_fields(
                e_map[rid], a_map[rid], {"value", "limit", "signed_margin"},
                f"{label} {grp_name}['{rid}']", discrepancies, rtol=rtol, atol=atol,
            )

    # Sample traces (exact coordinates, statuses, values)
    e_tr = {(t.service_id, t.requirement_id, t.metric, t.temp_c): t for t in exp.sample_traces}
    a_tr = {(t.service_id, t.requirement_id, t.metric, t.temp_c): t for t in act.sample_traces}
    if set(e_tr) != set(a_tr):
        discrepancies.append(f"{label} sample_traces keys differ.")
    else:
        for k, et in e_tr.items():
            at = a_tr[k]
            if [p.freq_hz for p in et.points] != [p.freq_hz for p in at.points]:
                discrepancies.append(f"{label} sample_trace {k} exact grid coordinates differ.")
                continue
            _reconcile_fields(et, at, set(), f"{label} sample_trace {k}", discrepancies,
                              exclude={"points"}, rtol=rtol, atol=atol)
            for ep, ap in zip(et.points, at.points, strict=True):
                _reconcile_fields(ep, ap, {"value"}, f"{label} sample_trace {k} @ {ep.freq_hz} Hz",
                                  discrepancies, rtol=rtol, atol=atol)

    for group, expected, actual, numeric in (
        ("seam_summaries", exp.seam_summaries, act.seam_summaries,
         {"value", "limit", "signed_margin", "from_value", "to_value"}),
        ("power_summaries", exp.power_summaries, act.power_summaries,
         {"limit_w", "lower_bound_w", "upper_bound_w", "nominal_estimate_w", "nominal_subtotal_w"}),
    ):
        if len(expected) != len(actual):
            discrepancies.append(f"{label} {group} count mismatch.")
        else:
            for i, (before, after) in enumerate(zip(expected, actual, strict=True)):
                _reconcile_fields(before, after, numeric, f"{label} {group}[{i}]", discrepancies, rtol=rtol, atol=atol)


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

    exp = bundle.expected_comparison
    bundle_brief_digest = canonical_digest(bundle.frozen_brief.model_dump(mode="python"))
    exp_brief_digest = canonical_digest(exp.frozen_brief.model_dump(mode="python"))
    src_brief = bundle.snapshot_a.brief if exp.brief_from == "a" else bundle.snapshot_b.brief
    src_brief_digest = canonical_digest(src_brief.model_dump(mode="python"))

    if bundle_brief_digest != exp.frozen_brief_id or bundle_brief_digest != exp_brief_digest:
        discrepancies.append("Bundle frozen_brief differs from expected_comparison frozen_brief / frozen_brief_id.")
    if bundle_brief_digest != src_brief_digest:
        discrepancies.append("Bundle frozen_brief differs from source candidate snapshot brief.")

    recomputed = compare_suites(
        bundle.snapshot_a,
        bundle.snapshot_b,
        brief_from=exp.brief_from,
        decision_note=exp.decision_note,
        frozen_brief_override=bundle.frozen_brief,
    )
    if recomputed.frozen_brief_id != exp.frozen_brief_id:
        discrepancies.append("Frozen brief ID mismatch between bundle and expected comparison.")

    if not solver_changed:
        if recomputed.run_id_a != exp.run_id_a:
            discrepancies.append(f"Run ID A mismatch: expected={exp.run_id_a}, actual={recomputed.run_id_a}.")
        if recomputed.run_id_b != exp.run_id_b:
            discrepancies.append(f"Run ID B mismatch: expected={exp.run_id_b}, actual={recomputed.run_id_b}.")

    _reconcile_suite_record("Record A", exp.record_a, recomputed.record_a, rtol=rtol, atol=atol, solver_changed=solver_changed, discrepancies=discrepancies)
    _reconcile_suite_record("Record B", exp.record_b, recomputed.record_b, rtol=rtol, atol=atol, solver_changed=solver_changed, discrepancies=discrepancies)

    # Reconcile aligned rows
    exp_rows = {r.parent_requirement_id: r for r in exp.aligned_rows}
    act_rows = {r.parent_requirement_id: r for r in recomputed.aligned_rows}
    if len(exp_rows) != len(exp.aligned_rows):
        discrepancies.append("Duplicate aligned row keys in the export.")
    if set(exp_rows) != set(act_rows):
        discrepancies.append(f"Aligned row keys differ: {sorted(set(exp_rows) ^ set(act_rows))}.")
    for rid in sorted(set(exp_rows) & set(act_rows)):
        er, ar = exp_rows[rid], act_rows[rid]
        _reconcile_fields(er, ar, set(), f"Aligned row '{rid}'", discrepancies, rtol=rtol, atol=atol,
                          exclude={"row_a", "row_b", "seams_a", "seams_b"})
        for side, r_e, r_a, s_e, s_a in (
            ("A", er.row_a, ar.row_a, er.seams_a, ar.seams_a),
            ("B", er.row_b, ar.row_b, er.seams_b, ar.seams_b),
        ):
            if (r_e is None) != (r_a is None):
                discrepancies.append(f"Aligned row '{rid}' presence mismatch on {side}.")
            elif r_e is not None and r_a is not None:
                _reconcile_fields(r_e, r_a, {"value", "limit", "signed_margin"}, f"Aligned row '{rid}' ({side})",
                                  discrepancies, rtol=rtol, atol=atol)
            if len(s_e) != len(s_a):
                discrepancies.append(f"Aligned row '{rid}' seam count mismatch on {side}.")
            else:
                for e_seam, a_seam in zip(s_e, s_a, strict=True):
                    _reconcile_fields(e_seam, a_seam, {"value", "limit", "signed_margin", "from_value", "to_value"},
                                      f"Aligned seam '{rid}' @ {e_seam.seam_freq_hz} ({side})",
                                      discrepancies, rtol=rtol, atol=atol)

    # Reconcile sampled paired coordinates and values
    exp_sc = {s.requirement_id: s for s in exp.sampled_comparisons}
    act_sc = {s.requirement_id: s for s in recomputed.sampled_comparisons}
    if len(exp_sc) != len(exp.sampled_comparisons):
        discrepancies.append("Duplicate sampled comparison keys in the export.")
    if set(exp_sc) != set(act_sc):
        discrepancies.append(f"Sampled comparison keys differ: {sorted(set(exp_sc) ^ set(act_sc))}.")

    for rid in sorted(set(exp_sc) & set(act_sc)):
        es, as_ = exp_sc[rid], act_sc[rid]
        _reconcile_fields(es, as_, {"extremum_a", "extremum_b", "extremum_delta_b_minus_a"},
                          f"Sampled comparison '{rid}'", discrepancies, exclude={"paired_points"}, rtol=rtol, atol=atol)
        e_pts = {(p.freq_hz, p.temp_c): p for p in es.paired_points}
        a_pts = {(p.freq_hz, p.temp_c): p for p in as_.paired_points}
        if len(e_pts) != len(es.paired_points):
            discrepancies.append(f"Duplicate sampled pair coordinates on '{rid}'.")
        if set(e_pts) != set(a_pts):
            discrepancies.append(f"Sampled grid coordinates differ on '{rid}'.")
            continue
        for k, ep in e_pts.items():
            ap = a_pts[k]
            _reconcile_fields(ep, ap, {"value_a", "value_b", "delta_b_minus_a"},
                              f"Sampled pair {k} on '{rid}'", discrepancies, rtol=rtol, atol=atol)

    if exp.member_hardware_diffs:
        exp_hw = {d.definition_id: d for d in exp.member_hardware_diffs}
        act_hw = {d.definition_id: d for d in recomputed.member_hardware_diffs}
        if set(exp_hw) != set(act_hw):
            discrepancies.append(f"member_hardware_diffs keys differ: {sorted(set(exp_hw) ^ set(act_hw))}.")
        for did in sorted(set(exp_hw) & set(act_hw)):
            _reconcile_fields(
                exp_hw[did],
                act_hw[did],
                {"adc_headroom_a_db", "adc_headroom_b_db", "adc_headroom_delta_db"},
                f"Member hardware diff '{did}'",
                discrepancies,
                rtol=rtol,
                atol=atol,
            )

    return SuiteReplayVerificationResult(
        reconciled=(len(discrepancies) == 0),
        solver_version_changed=solver_changed,
        expected_solver_revision=bundle.solver_code_revision,
        actual_solver_revision=actual_rev,
        discrepancies=discrepancies,
        decision_note=exp.decision_note,
    )
