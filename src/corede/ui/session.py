"""Pure-Python multi-document workbench session and staleness/concurrency controller.

Zero NiceGUI imports and zero RF physics math: delegates all physics, validation,
document serialization, and comparison strictly to ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass, field
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import uuid

import numpy as np

from corede.engine import (
    ADC,
    DSA,
    LNA,
    LO,
    ADCInterfaceResult,
    ADCS1PPreview,
    AGCState,
    AGCSweepResult,
    Antenna,
    AOASNRSweepResult,
    ArtifactMaterializer,
    AuditSettings,
    AuditWarning,
    BandSpec,
    BenchNFPreview,
    apply_adc_s1p,
    apply_agc_state,
    CalTree,
    CascadeResult,
    Chain,
    ChainDiffResult,
    ChannelArray,
    ChassisPowerEntry,
    CoherenceResult,
    CoherenceSetup,
    ComparisonRecord,
    ComplianceResult,
    ComplianceStatus,
    ConservatismConfig,
    CoSiteResult,
    DecisionNote,
    DesignDocument,
    DesignRequirements,
    EmbeddedArtifact,
    EvaluationScenario,
    EVBDiffResult,
    EvidenceBinding,
    EvidenceOrigin,
    FilterBranch,
    FreqIntervalHz,
    GenericCoupler,
    GenericLO,
    Handoff,
    InternalAttachment,
    JointAcquisitionDeclaration,
    LegacyWorkspaceConversion,
    LOBranch,
    LOTree,
    LPIAuditResult,
    Mixer,
    MonteCarloResult,
    PhysicalRFPlane,
    PLLLoopBWSweepResult,
    ReceiverDefinition,
    ReceiverInstance,
    ReferenceViewSelection,
    ReplayVerificationResult,
    RequirementSpec,
    RFNode,
    RoutingDiffPreview,
    S2PAttachmentPreview,
    ScanBudgetResult,
    SharedEvaluationRecord,
    SpurPlanResult,
    StageGroupMeta,
    SuiteComparisonRecord,
    SuiteDecisionNote,
    SuiteEvaluationRecord,
    SuiteExportContext,
    SuiteReplayBundle,
    SuiteReplayVerificationResult,
    SupplyRailRollup,
    Sweep1DResult,
    Sweep2DResult,
    SweepConstraintFinding,
    SweepConstraintSpec,
    SwitchedBank,
    SystemBudget,
    SystemInterface,
    SystemSuite,
    TDOABudgetResult,
    TornadoResult,
    UnresolvedAttachment,
    WindowObservation,
    allocate_stage_id,
    analyze_spurs,
    apply_bench_nf_update,
    apply_evb_overlays,
    apply_part_replacement,
    apply_s2p_same_part,
    apply_scalar_datasheet_update,
    attach_asset_to_suite_definition,
    bypass_stage,
    compare_as_evaluated,
    compare_common_scenario_with_details,
    compare_suites,
    compute_authoring_checkpoint,
    compute_budget,
    compute_joint_acquisition_basis_revision,
    compute_power_basis_revision,
    compute_supply_rail_rollup,
    compute_window_basis_revision,
    create_generic_adc,
    create_generic_stage,
    create_suite_replay_bundle,
    delete_stage,
    describe_sweep_constraints,
    diff_before_after_evb,
    eligible_sweep_fields,
    embed_chain_artifacts,
    evaluate_agc_sweep,
    evaluate_compliance,
    evaluate_cosite,
    resolve_evaluation_grid,
    evaluate_design_with_details,
    evaluate_lpi_audit,
    evaluate_scan_budget,
    evaluate_suite,
    evaluate_tdoa_budget,
    export_comparison_csv,
    export_comparison_json,
    export_evaluation_csv,
    export_evaluation_json,
    export_suite_comparison_json,
    export_suite_replay_json,
    export_suite_result_json,
    fork_design,
    fork_system_suite,
    import_design_into_suite,
    import_legacy_chain_sidecar,
    import_legacy_workspace,
    insert_stage,
    instantiate_cots_part,
    load_comparison_json,
    load_design_document,
    load_evaluation_json,
    load_suite_comparison_json,
    load_suite_replay_json,
    load_suite_result_json,
    load_system_suite,
    move_stage,
    parse_strict_json,
    preview_bench_nf_update,
    preview_evidence_impact,
    preview_routing_edit,
    preview_s2p_attachment,
    relink_stage_artifact,
    replay_comparison,
    replay_suite_bundle,
    replace_stage_preserving_id,
    resize_coherence_channels as _engine_resize_coherence_channels,
    resolve_mc_spec_limits,
    run_monte_carlo,
    run_oat_tornado,
    serialize_design_document,
    serialize_system_suite,
    sweep,
    sweep_2d,
    sweep_aoa_vs_snr,
    sweep_pll_loop_bw,
    sweep_point_findings,
    validate_chain_topology,
)
from corede.engine.identity import canonical_digest, resolve_eval_temp_corners
from corede.render import StageTableData, build_stage_table, generate_pdr_cdr_report, generate_suite_report
from corede.ui.workspace_io import WorkspaceDirManager, safe_filename, workspace_text_digest

_PKG_ROOT = Path(__file__).resolve().parents[1]
UNDO_HISTORY_LIMIT = 50

EvalOutcome = tuple[
    SharedEvaluationRecord,
    CascadeResult,
    CoherenceResult,
    ADCInterfaceResult | None,
    ComplianceResult,
]


@dataclass(frozen=True)
class RunTicket:
    """Input snapshot used to discard stale or out-of-order run completions."""

    slot_id: str
    run_token: int
    input_key: str


@dataclass
class SlotDomainCaches:
    """Typed, revision-keyed lazy diagnostic caches for a single OpenDesignSlot."""

    budget: SystemBudget | None = None
    spurs: SpurPlanResult | None = None
    agc_tracking: AGCSweepResult | None = None
    agc_frozen: AGCSweepResult | None = None
    lpi: LPIAuditResult | None = None
    cosite: CoSiteResult | None = None
    pll_trade: PLLLoopBWSweepResult | None = None
    active_lo: LO | None = None
    mc: MonteCarloResult | None = None
    tornado: TornadoResult | None = None
    rail_rollup: SupplyRailRollup | None = None
    evb_diff: EVBDiffResult | None = None
    evb_span_notice: str | None = None
    evb_overlay_target_stage_id: str | None = None
    sweep_2d: Sweep2DResult | None = None
    sweep_2d_request_key: str | None = None
    aoa_snr: AOASNRSweepResult | None = None
    scan_budget: ScanBudgetResult | None = None
    tdoa_budget: TDOABudgetResult | None = None
    channel_array: ChannelArray | None = None
    signoff_compliance: ComplianceResult | None = None
    keys: dict[str, str] = field(default_factory=dict)
    revisions: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    def is_fresh(self, domain: str, expected_key: str) -> bool:
        return self.keys.get(domain) == expected_key and domain not in self.errors

    def clear(self) -> None:
        self.budget = None
        self.spurs = None
        self.agc_tracking = None
        self.agc_frozen = None
        self.lpi = None
        self.cosite = None
        self.pll_trade = None
        self.active_lo = None
        self.mc = None
        self.tornado = None
        self.rail_rollup = None
        self.evb_diff = None
        self.evb_span_notice = None
        self.evb_overlay_target_stage_id = None
        self.sweep_2d = None
        self.sweep_2d_request_key = None
        self.aoa_snr = None
        self.scan_budget = None
        self.tdoa_budget = None
        self.channel_array = None
        self.signoff_compliance = None
        self.keys.clear()
        self.revisions.clear()
        self.errors.clear()


def _resize_lo_tree(tree: LOTree | None, n_ch: int, *, source: LO | None = None) -> LOTree | None:
    """Safely adapt an LOTree's splitter and branch list to match ``n_ch`` channels."""
    if tree is None:
        return None
    upd_source = source if source is not None else tree.source
    upd_splitter = tree.splitter.model_copy(update={"n_ways": max(2, n_ch)}) if tree.splitter is not None else None
    src_branches = list(tree.branches)
    new_branches: list[LOBranch] = []
    for i in range(n_ch):
        if i < len(src_branches):
            new_branches.append(src_branches[i])
        elif src_branches:
            tpl = src_branches[-1]
            cloned_stages = [
                st.model_copy(update={"id": f"{st.id}_ch{i + 1}"})
                for st in tpl.stages
            ]
            new_branches.append(
                tpl.model_copy(
                    update={
                        "channel_id": f"ch{i + 1}",
                        "stages": cloned_stages,
                        "path_delay_s": float(tpl.path_delay_s) + (i - len(src_branches) + 1) * 2.0e-12,
                    }
                )
            )
        else:
            new_branches.append(LOBranch(channel_id=f"ch{i + 1}", stages=[], path_delay_s=0.15e-9 + i * 2.0e-12))
    return tree.model_copy(update={"source": upd_source, "splitter": upd_splitter, "branches": new_branches})


@dataclass
class OpenDesignSlot:
    """An open editable DesignDocument tab with independent state, selection, and results."""

    slot_id: str
    doc: DesignDocument
    saved_revision: str | None
    source_filename: str | None = None
    source_origin: Literal["new", "file", "preset", "legacy_sidecar", "legacy_workspace"] = "new"
    source_preset_name: str | None = None
    source_preset_chain: Chain | None = None
    workspace_rel_path: str | None = None
    workspace_file_digest: str | None = None
    selected_stage_id: str | None = None
    last_selected_stage_id: str | None = None
    last_adc: ADC | None = None
    undo_stack: list[DesignDocument] = field(default_factory=list)
    redo_stack: list[DesignDocument] = field(default_factory=list)
    active_run_token: int = 0
    active_evaluation: RunTicket | None = None
    result_stale: bool = False
    last_record: SharedEvaluationRecord | None = None
    last_resolved_chain: Chain | None = None
    last_cascade: CascadeResult | None = None
    last_coherence: CoherenceResult | None = None
    last_adc_res: ADCInterfaceResult | None = None
    last_compliance: ComplianceResult | None = None
    table_data: StageTableData | None = None
    pinned_baseline_chain: Chain | None = None
    pinned_baseline_label: str | None = None
    pinned_baseline_span_hz: tuple[float, float] | None = None
    show_baseline_overlay: bool = False
    last_error: str | None = None
    incomplete_edit_errors: list[str] = field(default_factory=list)
    legacy_missing_fields: list[str] = field(default_factory=list)
    eval_mode: Literal["guided", "legacy"] = "guided"
    pending_preview: dict[str, Any] | None = None
    last_sweep_result: Sweep1DResult | None = None
    last_sweep_constraints: list[SweepConstraintSpec] = field(default_factory=list)
    last_sweep_ticket: RunTicket | None = None
    last_sweep_axis: tuple[str, str] | None = None
    last_sweep_objective: str = "MDS"
    domain_caches: SlotDomainCaches = field(default_factory=SlotDomainCaches)
    parent_suite_slot_id: str | None = None
    parent_definition_id: str | None = None
    suite_drill_context: dict[str, Any] | None = None
    use_suite_context: bool = True

    @property
    def is_evaluating(self) -> bool:
        return self.active_evaluation is not None

    @property
    def is_dirty(self) -> bool:
        return self.saved_revision is None or self.doc.content_revision != self.saved_revision

    @property
    def freq_idx(self) -> int:
        view_idx = (self.suite_drill_context or {}).get("sliced_freq_idx", self.doc.reference_view.freq_idx)
        if self.last_record is not None and self.last_record.evaluated_grid_hz:
            n = len(self.last_record.evaluated_grid_hz)
            return max(0, min(view_idx, n - 1))
        return max(0, view_idx)

    @property
    def inspected_ladder_corner_c(self) -> float | None:
        requested = (self.suite_drill_context or {}).get("target_temp_c")
        if requested is not None and self.last_cascade and requested in (self.last_cascade.corner_results or {}):
            return requested
        return self.doc.reference_view.ladder_corner_c


@dataclass
class ImportedResultEntry:
    """A saved SharedEvaluationRecord loaded for inspection or As-Evaluated comparison."""

    entry_id: str
    label: str
    filename: str | None
    record: SharedEvaluationRecord
    inspection_only: bool = True


@dataclass
class ImportedSuiteResultEntry:
    """A saved SuiteEvaluationRecord (.suite-result.json) loaded for read-only inspection."""

    entry_id: str
    label: str
    filename: str | None
    record: SuiteEvaluationRecord
    inspection_only: bool = True


@dataclass
class ImportedSuiteComparisonEntry:
    """A live or imported SuiteComparisonRecord (.suite-comparison.json) for A/B review."""

    entry_id: str
    label: str
    filename: str | None
    comparison: SuiteComparisonRecord
    source_slot_a_id: str | None = None
    source_slot_b_id: str | None = None
    snapshot_a: SystemSuite | None = None
    snapshot_b: SystemSuite | None = None
    inspection_only: bool = False
    saved_decision_signature: str | None = None

    @staticmethod
    def decision_signature(note: Any) -> str | None:
        if note is None:
            return None
        try:
            return str(note.model_dump_json())
        except Exception:
            return repr(note)

    def mark_decision_saved(self) -> None:
        self.saved_decision_signature = self.decision_signature(self.comparison.decision_note)

    @property
    def has_unsaved_decision(self) -> bool:
        if self.inspection_only or self.comparison.decision_note is None:
            return False
        return self.decision_signature(self.comparison.decision_note) != self.saved_decision_signature


@dataclass
class ImportedSuiteReplayEntry:
    """A saved SuiteReplayBundle (.suite-replay.json) loaded for read-only strict replay."""

    entry_id: str
    label: str
    filename: str | None
    bundle: SuiteReplayBundle
    last_verification: SuiteReplayVerificationResult | None = None
    inspection_only: bool = True


@dataclass
class CompareSessionState:
    """State for the two-mode Compare workbench tab."""

    mode: Literal["as_evaluated", "common_scenario"] = "common_scenario"
    source_a: str | None = None
    source_b: str | None = None
    common_scenario: EvaluationScenario | None = None
    common_scenario_customized: bool = False
    common_scenario_source: Literal["a", "b"] = "a"
    common_scenario_seed_source: str | None = None
    governing_targets: DesignRequirements | None = None
    governing_source: Literal["a", "b", "custom"] = "a"
    last_comparison: ComparisonRecord | None = None
    last_replay: ReplayVerificationResult | None = None
    last_details_a: EvalOutcome | None = None
    last_details_b: EvalOutcome | None = None
    last_chain_diff: ChainDiffResult | None = None
    last_live_inputs: tuple[tuple[str, str], tuple[str, str]] | None = None
    last_error: str | None = None
    selected_metric: str = "MDS"


@dataclass(frozen=True)
class SuiteRunTicket:
    """Input snapshot used to discard stale or out-of-order suite evaluation completions."""

    slot_id: str
    run_token: int
    input_key: str


@dataclass
class OpenSuiteSlot:
    """An open editable SystemSuite tab with independent undo, dirty, and run state."""

    slot_id: str
    suite: SystemSuite
    saved_checkpoint: str | None
    source_filename: str | None = None
    workspace_rel_path: str | None = None
    undo_stack: list[SystemSuite] = field(default_factory=list)
    redo_stack: list[SystemSuite] = field(default_factory=list)
    active_run_token: int = 0
    active_evaluation: SuiteRunTicket | None = None
    result_stale: bool = False
    last_record: SuiteEvaluationRecord | None = None
    last_error: str | None = None
    active_case_id: str | None = None
    active_service_id: str | None = None
    drilled_definition_id: str | None = None
    drilled_member_slot_id: str | None = None
    baseline_member_chains: dict[str, Chain] = field(default_factory=dict)

    @property
    def is_evaluating(self) -> bool:
        return self.active_evaluation is not None

    @property
    def is_dirty(self) -> bool:
        return (
            self.saved_checkpoint is None
            or compute_authoring_checkpoint(self.suite) != self.saved_checkpoint
        )


def _safe_corede_filename(name: str) -> str:
    clean = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name).strip("_")
    return f"{clean or 'design'}.corede.json"


def _safe_suite_filename(name: str) -> str:
    clean = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name).strip("_")
    return f"{clean or 'suite'}.corede-suite.json"


def build_preset_design_document(preset_name: str, *, label: str | None = None) -> DesignDocument:
    """Unpack a bundled preset tuple ``(chain, spec, freqs)`` into a complete ``DesignDocument``."""
    from corede.designs.presets.elint_dual_superhet import get_elint_presets
    from corede.designs.presets.sub6_baseline import get_presets

    all_presets = {**get_presets(), **get_elint_presets()}
    if preset_name not in all_presets:
        raise KeyError(f"Unknown preset '{preset_name}'.")
    ch, spec, freqs = all_presets[preset_name]
    f_list = [float(f) for f in freqs]
    return DesignDocument(
        name=(label or preset_name).strip() or preset_name,
        chain=ch.model_copy(deep=True),
        coherence=CoherenceSetup(n_antennas=2, n_channels=2),
        requirements=DesignRequirements(spec=spec),
        scenario=EvaluationScenario(
            freqs_hz=f_list,
            grid_mode="fixed",
            f_min_hz=float(f_list[0]),
            f_max_hz=float(f_list[-1]),
            rbw_hz=float(ch.rbw_hz),
            rtbw_hz=float(ch.rtbw_hz),
            snr_min_db=float(ch.snr_min_db),
            temp_c=float(spec.temp_nom_c),
            max_blocker_dbm=-30.0,
            assumption_sources={"preset": preset_name},
        ),
    )


class WorkbenchSession:
    """Multi-document session manager for guided coherent trade studies and SystemSuites."""

    def __init__(self) -> None:
        self.slots: dict[str, OpenDesignSlot] = {}
        self.active_slot_id: str | None = None
        self.suite_slots: dict[str, OpenSuiteSlot] = {}
        self.active_suite_slot_id: str | None = None
        self.imported_results: dict[str, ImportedResultEntry] = {}
        self.imported_suite_results: dict[str, ImportedSuiteResultEntry] = {}
        self.active_imported_suite_result_id: str | None = None
        self.suite_comparisons: dict[str, ImportedSuiteComparisonEntry] = {}
        self.active_suite_comparison_id: str | None = None
        self.imported_suite_replays: dict[str, ImportedSuiteReplayEntry] = {}
        self.active_suite_replay_id: str | None = None
        self.compare: CompareSessionState = CompareSessionState()

    @property
    def active_slot(self) -> OpenDesignSlot | None:
        if self.active_slot_id is None:
            return None
        return self.slots.get(self.active_slot_id)

    def current_input_key(self, slot: OpenDesignSlot) -> str:
        base = f"{slot.doc.content_revision}|{slot.eval_mode}"
        if slot.parent_suite_slot_id and slot.use_suite_context:
            s_slot = self.suite_slots.get(slot.parent_suite_slot_id)
            if s_slot is not None:
                t_f = (slot.suite_drill_context or {}).get("target_freq_hz")
                return (
                    f"{base}|suite:{s_slot.active_case_id}:{s_slot.active_service_id}:"
                    f"{s_slot.active_run_token}:{t_f}"
                )
        return base

    def display_name_for_slot(self, slot_id: str) -> str:
        """Return canonical display name for a design slot (suite receiver label when linked)."""
        slot = self.slots.get(slot_id)
        if slot is None:
            return ""
        if slot.parent_suite_slot_id and slot.parent_definition_id:
            s_slot = self.suite_slots.get(slot.parent_suite_slot_id)
            if s_slot is not None:
                d_obj = next(
                    (d for d in s_slot.suite.designs if d.definition_id == slot.parent_definition_id),
                    None,
                )
                if d_obj is not None and d_obj.label.strip():
                    return d_obj.label.strip()
        return slot.doc.name

    def build_suite_member_eval_inputs(
        self,
        slot_id: str,
    ) -> tuple[DesignDocument, EvaluationScenario | None, np.ndarray | None, dict[str, Any] | None]:
        """Return ``(eval_doc, scenario_override, forced_grid_hz, context_summary)`` for a slot.

        When an embedded suite receiver is in ``Suite Context`` mode, constructs a
        non-destructive evaluation overlay matching the active suite case & service
        without mutating ``slot.doc`` or its saved standalone scenario.
        """
        slot = self.slots[slot_id]
        if not slot.parent_suite_slot_id or not slot.use_suite_context:
            return slot.doc, None, None, None
        s_slot = self.suite_slots.get(slot.parent_suite_slot_id)
        if s_slot is None:
            return slot.doc, None, None, None
        suite = s_slot.suite
        brief = suite.brief
        case = next((c for c in brief.cases if c.case_id == s_slot.active_case_id), None) or (
            brief.cases[0] if brief.cases else None
        )
        svc = next(
            (s for s in brief.services if s.service_id == s_slot.active_service_id), None
        ) or next(
            (s for s in brief.services if case is None or s.case_id == case.case_id), None
        )
        if case is None or svc is None:
            return slot.doc, None, None, None

        # Determine allocated RF span for this receiver definition on this service
        inst_ids = {
            inst.instance_id
            for inst in suite.instances
            if inst.definition_id == slot.parent_definition_id
        }
        span_lo: float | None = None
        span_hi: float | None = None
        if s_slot.last_record is not None:
            rt = s_slot.last_record.routing_by_service.get(svc.service_id)
            if rt is not None:
                owned = [sp for sp in rt.selected_spans if sp.get("instance_id") in inst_ids]
                if owned:
                    span_lo = min(float(sp["f_lo_hz"]) for sp in owned)
                    span_hi = max(float(sp["f_hi_hz"]) for sp in owned)
        if span_lo is None or span_hi is None or span_hi <= span_lo:
            allocs = [
                al
                for al in suite.allocations
                if al.service_id == svc.service_id and al.instance_id in inst_ids
            ]
            if allocs:
                span_lo = min(iv.f_min_hz for al in allocs for iv in al.eligible_intervals_hz)
                span_hi = max(iv.f_max_hz for al in allocs for iv in al.eligible_intervals_hz)
            else:
                span_lo = min(iv.f_min_hz for iv in svc.required_intervals_hz)
                span_hi = max(iv.f_max_hz for iv in svc.required_intervals_hz)

        corners = tuple(float(t) for t in case.sampled_temp_corners_c) if case.sampled_temp_corners_c else (25.0,)
        n_pts = max(11, int(slot.doc.scenario.n_points or 21))
        eff_rbw = float(svc.rbw_hz) if svc.rbw_hz is not None else float(slot.doc.scenario.rbw_hz)
        eff_rtbw = float(svc.rtbw_hz) if svc.rtbw_hz is not None else float(slot.doc.scenario.rtbw_hz)
        eff_snr = float(svc.ref_snr_db) if svc.ref_snr_db is not None else float(slot.doc.scenario.snr_min_db)
        eff_lin = svc.linearity_mode or slot.doc.scenario.linearity_mode or slot.doc.scenario.conservatism.linearity_mode
        scen_upd: dict[str, Any] = {
            "freqs_hz": None,
            "f_min_hz": float(span_lo),
            "f_max_hz": float(span_hi),
            "n_points": n_pts,
            "rbw_hz": eff_rbw,
            "rtbw_hz": eff_rtbw,
            "snr_min_db": eff_snr,
            "temp_c": float(corners[0]),
            "temp_corners_c": corners,
            "linearity_mode": eff_lin,
            "conservatism": slot.doc.scenario.conservatism.model_copy(
                update={"linearity_mode": eff_lin}
            ),
        }
        if svc.source_noise_basis.stimulus_mode == "brief_explicit" and svc.source_noise_basis.p_avail_s_dbm is not None:
            blk_val = float(svc.source_noise_basis.p_avail_s_dbm)
            scen_upd["p_avail_s_dbm"] = blk_val
            scen_upd["max_blocker_dbm"] = blk_val
        elif svc.source_noise_basis.p_avail_s_dbm is not None:
            scen_upd["p_avail_s_dbm"] = float(svc.source_noise_basis.p_avail_s_dbm)
        hr_ref_source = "midpoint"
        if s_slot.last_record is not None and getattr(s_slot.last_record, "member_headroom", None):
            matching_hr = [
                mh
                for mh in s_slot.last_record.member_headroom
                if mh.definition_id == slot.parent_definition_id
                and mh.service_id == svc.service_id
                and mh.ref_freq_hz is not None
                and math.isfinite(float(mh.ref_freq_hz))
            ]
            if matching_hr:
                worst_mh = min(
                    matching_hr,
                    key=lambda m: (
                        float(m.clipping_margin_hard_db)
                        if m.clipping_margin_hard_db is not None
                        else float("inf")
                    ),
                )
                scen_upd["headroom_ref_freq_hz"] = float(worst_mh.ref_freq_hz)
                hr_ref_source = "peak_gt"
        scen_ov = slot.doc.scenario.model_copy(update=scen_upd)

        # Include drilled target_freq_hz explicitly on the evaluated grid when present,
        # preserving all required filter/bank breakpoints via resolve_evaluation_grid.
        forced_grid: np.ndarray | None = None
        target_f = (slot.suite_drill_context or {}).get("target_freq_hz")
        if target_f is not None:
            tf = float(target_f)
            try:
                _, base_grid = resolve_evaluation_grid(slot.doc.chain, scen_ov)
            except Exception:
                base_grid = np.linspace(float(span_lo), float(span_hi), n_pts)
            merged = np.unique(np.append(base_grid, tf))
            forced_grid = merged

        # Non-destructive nominal 50 Ohm / 290 K antenna overlay and service BW/SNR sync
        eval_doc = slot.doc
        chain_upd: dict[str, Any] = {
            "rbw_hz": eff_rbw,
            "rtbw_hz": eff_rtbw,
            "snr_min_db": eff_snr,
        }
        sn = svc.source_noise_basis
        if eval_doc.chain.antenna is not None and (
            sn.source_mode == "nominal_50ohm" or sn.noise_mode == "nominal_290k"
        ):
            ant_upd: dict[str, Any] = {}
            if sn.source_mode == "nominal_50ohm":
                ant_upd["vswr"] = 1.0
                ant_upd["s1p_path"] = None
                ant_upd["s1p_inline"] = None
            if sn.noise_mode == "nominal_290k":
                ant_upd["t_ant_mode"] = "ieee_290k"
            chain_upd["antenna"] = eval_doc.chain.antenna.model_copy(update=ant_upd)

        # Project applicable governing Suite sampled targets (MDS, SFDR3) onto the
        # resolved member evaluation document so Member Sign-Off and 1D/2D Sweeps
        # enforce the active SystemSuite brief instead of vacuously passing.
        proj_enabled: list[str] = list(eval_doc.requirements.enabled_targets)
        spec_upd: dict[str, Any] = {
            "f_min_hz": float(span_lo),
            "f_max_hz": float(span_hi),
            "rbw_hz": eff_rbw,
            "rtbw_hz": eff_rtbw,
            "ref_snr_db": eff_snr,
            "temp_min_c": float(min(corners)),
            "temp_max_c": float(max(corners)),
        }
        proj_mds_limits: list[float] = []
        proj_sfdr3_limits: list[float] = []
        for req in brief.requirements:
            if getattr(req, "role", "governing") != "governing":
                continue
            if getattr(req, "method", None) != "sampled_target":
                continue
            if getattr(req, "service_id", None) != svc.service_id:
                continue
            r_ivs = getattr(req, "scope_intervals_hz", None) or svc.required_intervals_hz
            overlaps = any(
                float(iv.f_min_hz) <= float(span_hi) and float(iv.f_max_hz) >= float(span_lo)
                for iv in r_ivs
            )
            if not overlaps:
                continue
            lim_v = getattr(req, "limit", None)
            if getattr(req, "metric", None) == "MDS" and lim_v is not None:
                proj_mds_limits.append(float(lim_v))
            elif getattr(req, "metric", None) == "SFDR3" and lim_v is not None:
                proj_sfdr3_limits.append(float(lim_v))
        projected_targets: list[str] = []
        if proj_mds_limits:
            # Stricter upper bound (lowest dBm) governs the member span
            spec_upd["target_mds_dbm"] = min(proj_mds_limits)
            if "MDS" not in proj_enabled:
                proj_enabled.append("MDS")
            projected_targets.append("MDS")
        if proj_sfdr3_limits:
            # Stricter lower bound (highest dB) governs the member span
            spec_upd["sfdr3_db"] = max(proj_sfdr3_limits)
            if "SFDR3" not in proj_enabled:
                proj_enabled.append("SFDR3")
            projected_targets.append("SFDR3")

        req_plane_id = svc.required_plane_id
        req_plane_obj = next((p for p in brief.physical_planes if p.plane_id == req_plane_id), None)
        req_plane_label = req_plane_obj.label if req_plane_obj is not None else req_plane_id
        inst_by_id = {inst.instance_id: inst for inst in suite.instances if inst.instance_id in inst_ids}
        member_alloc_if_ids = {
            al.interface_id
            for al in suite.allocations
            if al.service_id == svc.service_id and al.instance_id in inst_ids
        }
        member_ifaces = [
            ifc
            for ifc in suite.interfaces
            if (ifc.interface_id in member_alloc_if_ids)
            or (not member_alloc_if_ids and ifc.target_instance_id in inst_ids)
        ]
        plane_mapped = any(
            (inst := inst_by_id.get(ifc.target_instance_id or "")) is not None
            and ifc.direct_plane_correspondence.get(inst.native_plane_id) == req_plane_id
            for ifc in member_ifaces
        )

        suite_temp_scope = (float(min(corners)), float(max(corners)))
        proj_temp_scopes = {
            k: suite_temp_scope
            for k in set(eval_doc.requirements.target_temp_scopes_c.keys()) | set(proj_enabled)
        }
        proj_reqs = eval_doc.requirements.model_copy(
            update={
                "spec": eval_doc.requirements.spec.model_copy(update=spec_upd),
                "enabled_targets": proj_enabled,
                "target_temp_scopes_c": proj_temp_scopes,
            }
        )
        eval_doc = eval_doc.model_copy(
            update={
                "chain": eval_doc.chain.model_copy(update=chain_upd),
                "requirements": proj_reqs,
            }
        )

        summary = {
            "case_label": case.label,
            "service_label": svc.label,
            "f_min_mhz": float(span_lo) / 1e6,
            "f_max_mhz": float(span_hi) / 1e6,
            "rbw_khz": eff_rbw / 1e3,
            "rtbw_mhz": eff_rtbw / 1e6,
            "snr_db": eff_snr,
            "corners_c": corners,
            "linearity_mode": eff_lin,
            "source_mode": sn.source_mode,
            "headroom_ref_source": hr_ref_source,
            "noise_mode": sn.noise_mode,
            "blocker_dbm": float(eff_scen_blk) if (eff_scen_blk := scen_ov.max_blocker_dbm) is not None else None,
            "blocker_from_brief": bool(sn.stimulus_mode == "brief_explicit" and sn.p_avail_s_dbm is not None),
            "projected_targets": projected_targets,
            "plane_mapped": plane_mapped,
            "required_plane_id": req_plane_id,
            "required_plane_label": req_plane_label,
        }
        return eval_doc, scen_ov, forced_grid, summary

    def effective_scenario(self, slot_id: str) -> EvaluationScenario:
        """Return the active effective EvaluationScenario (honoring Suite Context overrides)."""
        eval_doc, scen_ov, _, _ = self.build_suite_member_eval_inputs(slot_id)
        return scen_ov or eval_doc.scenario

    def set_member_context_mode(self, slot_id: str, use_suite_context: bool) -> OpenDesignSlot:
        """Toggle an embedded receiver between Suite Context and Standalone Defaults."""
        slot = self.slots[slot_id]
        slot.use_suite_context = bool(use_suite_context)
        slot.table_data = None
        self.mark_stale(slot_id)
        return slot

    def update_scenario_grid(
        self,
        slot_id: str,
        *,
        f_min_hz: float,
        f_max_hz: float,
        n_points: int,
    ) -> OpenDesignSlot:
        """Update the saved standalone evaluation frequency span and point count."""
        lo = float(f_min_hz)
        hi = float(f_max_hz)
        pts = max(2, min(501, int(n_points)))
        if lo <= 0.0 or hi <= lo:
            raise ValueError("Frequency grid requires 0 < f_min < f_max.")
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(
                update={
                    "scenario": doc.scenario.model_copy(
                        update={
                            "freqs_hz": None,
                            "f_min_hz": lo,
                            "f_max_hz": hi,
                            "n_points": pts,
                        }
                    )
                }
            ),
        )

    def duplicate_design_ids(self) -> set[str]:
        counts: dict[str, int] = {}
        for sl in self.slots.values():
            counts[sl.doc.design_id] = counts.get(sl.doc.design_id, 0) + 1
        return {did for did, cnt in counts.items() if cnt > 1}

    def slot_display_label(self, slot: OpenDesignSlot) -> str:
        dup_ids = self.duplicate_design_ids()
        dirty_dot = " •" if slot.is_dirty else ""
        if slot.doc.design_id in dup_ids:
            return f"{slot.doc.name} ({slot.doc.design_id[:10]}@{slot.doc.content_revision[:6]}){dirty_dot}"
        return f"{slot.doc.name}{dirty_dot}"

    # ------------------------------------------------------------------
    # Evaluation Staleness & Out-of-Order Completion Guards
    # ------------------------------------------------------------------
    def mark_stale(self, slot_id: str) -> None:
        slot = self.slots.get(slot_id)
        if slot is None:
            return
        slot.active_run_token += 1
        slot.active_evaluation = None
        slot.result_stale = True
        slot.pending_preview = None
        slot.domain_caches = SlotDomainCaches()

    def begin_evaluation(self, slot_id: str) -> RunTicket:
        slot = self.slots[slot_id]
        ticket = RunTicket(
            slot_id=slot_id,
            run_token=slot.active_run_token,
            input_key=self.current_input_key(slot),
        )
        slot.active_evaluation = ticket
        slot.last_error = None
        return ticket

    def commit_evaluation(
        self,
        ticket: RunTicket,
        outcome: EvalOutcome | None,
        *,
        error: str | None = None,
    ) -> bool:
        """Commit an evaluation result ONLY if the ticket still matches the slot's current inputs."""
        slot = self.slots.get(ticket.slot_id)
        if slot is None or slot.active_evaluation is not ticket:
            return False

        slot.active_evaluation = None
        if ticket.input_key != self.current_input_key(slot):
            return False
        if error is not None or outcome is None:
            slot.last_error = error or "Evaluation failed."
            slot.result_stale = True
            return True

        rec, casc, coh, adc_res, comp = outcome
        slot.last_record = rec
        eval_doc, scen_ov, _, _ = self.build_suite_member_eval_inputs(ticket.slot_id)
        eff_scen = scen_ov or slot.doc.scenario
        try:
            resolved_base = ArtifactMaterializer().resolve_chain_artifacts(
                eval_doc.chain, eval_doc.artifacts, eval_doc.evidence_bindings
            )
        except Exception:
            resolved_base = eval_doc.chain
        slot.last_resolved_chain = resolved_base.model_copy(
            update={
                "rbw_hz": float(eff_scen.rbw_hz),
                "rtbw_hz": float(eff_scen.rtbw_hz),
                "snr_min_db": float(eff_scen.snr_min_db),
            }
        )
        slot.last_cascade = casc
        slot.last_coherence = coh
        slot.last_adc_res = adc_res
        slot.last_compliance = comp
        slot.last_error = None
        slot.result_stale = False
        # Use the newly evaluated member grid, including when drill-down opens a new slot.
        self._slice_member_to_suite_coordinate(slot)
        if rec.evaluated_grid_hz and (slot.suite_drill_context or {}).get("target_freq_hz") is None:
            max_idx = len(rec.evaluated_grid_hz) - 1
            if slot.doc.reference_view.freq_idx > max_idx:
                slot.doc = slot.doc.model_copy(
                    update={
                        "reference_view": slot.doc.reference_view.model_copy(
                            update={"freq_idx": max_idx // 2}
                        )
                    }
                )
        try:
            slot.table_data = build_stage_table(
                slot.last_resolved_chain,
                casc,
                freq_idx=slot.freq_idx,
                max_blocker_dbm=float(eff_scen.max_blocker_dbm),
            )
        except Exception:
            slot.table_data = None
        return True

    def evaluate_slot_sync(self, slot_id: str) -> bool:
        """Validate topology and run the shared evaluator synchronously for ``slot_id``."""
        slot = self.slots[slot_id]
        topo_errs = validate_chain_topology(slot.doc.chain)
        if topo_errs:
            slot.incomplete_edit_errors = list(topo_errs)
            slot.last_error = " ".join(topo_errs)
            slot.result_stale = True
            return False
        slot.incomplete_edit_errors = []
        ticket = self.begin_evaluation(slot_id)
        try:
            eval_doc, scen_ov, forced_grid, _ = self.build_suite_member_eval_inputs(slot_id)
            outcome = evaluate_design_with_details(
                eval_doc,
                scenario_override=scen_ov,
                forced_eval_grid_hz=forced_grid,
                mode=slot.eval_mode,
            )
            return self.commit_evaluation(ticket, outcome)
        except Exception as exc:
            self.commit_evaluation(ticket, None, error=str(exc))
            return False

    # ------------------------------------------------------------------
    # Document Lifecycle (New, Open, Save, Fork, Switch, Close)
    # ------------------------------------------------------------------
    def open_document(
        self,
        doc: DesignDocument,
        *,
        saved_revision: str | None = None,
        source_filename: str | None = None,
        source_origin: Literal["new", "file", "preset", "legacy_sidecar", "legacy_workspace"] = "file",
        source_preset_name: str | None = None,
        source_preset_chain: Chain | None = None,
        workspace_rel_path: str | None = None,
        workspace_file_digest: str | None = None,
        eval_mode: Literal["guided", "legacy"] = "guided",
        legacy_missing_fields: list[str] | None = None,
        evaluate: bool = True,
    ) -> OpenDesignSlot:
        slot_id = f"slot_{uuid.uuid4().hex[:8]}"
        slot = OpenDesignSlot(
            slot_id=slot_id,
            doc=doc,
            saved_revision=saved_revision,
            source_filename=source_filename,
            source_origin=source_origin,
            source_preset_name=source_preset_name,
            source_preset_chain=source_preset_chain,
            workspace_rel_path=workspace_rel_path,
            workspace_file_digest=workspace_file_digest,
            last_adc=doc.chain.adc,
            eval_mode=eval_mode,
            legacy_missing_fields=list(legacy_missing_fields or []),
        )
        self.slots[slot_id] = slot
        self.active_slot_id = slot_id
        self._auto_seed_compare_sources()
        if evaluate:
            self.evaluate_slot_sync(slot_id)
        return slot

    def open_preset(self, preset_name: str, *, evaluate: bool = True) -> OpenDesignSlot:
        """Convert any built-in preset into a canonical OpenDesignSlot."""
        from corede.designs.presets.elint_dual_superhet import get_elint_presets
        from corede.designs.presets.sub6_baseline import get_presets

        presets = {**get_presets(), **get_elint_presets()}
        if preset_name not in presets:
            raise KeyError(f"Unknown preset: {preset_name!r}")
        ch, spec, freqs = presets[preset_name]
        f_list = [float(f) for f in freqs]
        enabled: list[str] = []
        if spec.target_mds_dbm is not None:
            enabled.append("MDS")
        if spec.target_field_uv_m is not None:
            enabled.append("FIELD_SENSITIVITY")
        enabled.append("SFDR3")
        if spec.is_pulsed_elint and spec.target_elint_mds_dbm is not None:
            enabled.append("ELINT_MDS")
        if spec.max_dc_power_w is not None:
            enabled.append("MAX_DC_POWER")
        t_span = (float(spec.temp_min_c), float(spec.temp_max_c))
        scopes = {m: t_span for m in enabled}

        doc = DesignDocument(
            name=preset_name,
            chain=ch.model_copy(deep=True),
            coherence=CoherenceSetup(n_antennas=2, n_channels=2),
            requirements=DesignRequirements(
                spec=spec,
                enabled_targets=enabled,
                target_temp_scopes_c=scopes,
            ),
            scenario=EvaluationScenario(
                freqs_hz=f_list,
                grid_mode="fixed",
                f_min_hz=float(f_list[0]),
                f_max_hz=float(f_list[-1]),
                rbw_hz=float(ch.rbw_hz),
                rtbw_hz=float(ch.rtbw_hz),
                snr_min_db=float(ch.snr_min_db),
                temp_c=float(spec.temp_nom_c),
                max_blocker_dbm=-30.0,
                assumption_sources={"preset": preset_name},
            ),
            reference_view=ReferenceViewSelection(freq_idx=max(0, len(f_list) // 2)),
        )
        return self.open_document(
            doc,
            saved_revision=doc.content_revision,
            source_origin="preset",
            source_preset_name=preset_name,
            source_preset_chain=ch.model_copy(deep=True),
            eval_mode="guided",
            evaluate=evaluate,
        )

    def open_legacy_workspace_conversion(
        self,
        conv: LegacyWorkspaceConversion,
        *,
        load_baseline: bool = False,
        load_drafts: bool = False,
        filename: str | None = None,
        evaluate: bool = True,
    ) -> list[OpenDesignSlot]:
        """Open a LegacyWorkspaceConversion as canonical OpenDesignSlot(s) with shared lineage."""
        opened: list[OpenDesignSlot] = []
        active_slot = self.open_document(
            conv.active,
            saved_revision=None,
            source_filename=filename,
            source_origin="legacy_workspace",
            eval_mode="guided",
            evaluate=evaluate,
        )
        active_slot.pinned_baseline_chain = conv.baseline.chain.model_copy(deep=True)
        active_slot.pinned_baseline_label = conv.baseline.name
        opened.append(active_slot)
        if load_baseline:
            opened.append(
                self.open_document(
                    conv.baseline,
                    saved_revision=None,
                    source_origin="legacy_workspace",
                    eval_mode="guided",
                    evaluate=evaluate,
                )
            )
        if load_drafts:
            for d_doc in conv.drafts.values():
                opened.append(
                    self.open_document(
                        d_doc,
                        saved_revision=None,
                        source_origin="legacy_workspace",
                        eval_mode="guided",
                        evaluate=evaluate,
                    )
                )
        self.switch_slot(active_slot.slot_id)
        return opened

    def create_from_brief(
        self,
        *,
        name: str,
        f_min_hz: float,
        f_max_hz: float,
        rtbw_hz: float,
        rbw_hz: float,
        chain: Chain,
        temp_nom_c: float = 25.0,
        snr_min_db: float = 10.0,
        max_blocker_dbm: float = -30.0,
        grid_mode: Literal["fixed", "adaptive"] = "adaptive",
        n_points: int = 41,
        linearity_mode: Literal["coherent", "incoherent"] = "incoherent",
        conservatism_preset: Literal["nominal", "pdr_rss", "worst_case_revA"] = "nominal",
        enabled_targets: list[str] | None = None,
        target_mds_dbm: float | None = None,
        target_field_uv_m: float | None = None,
        sfdr3_db: float | None = None,
        max_rf_delay_phase_deg: float | None = None,
        rf_delay_rtbw_hz: float | None = None,
        target_temp_scopes_c: dict[str, tuple[float, float]] | None = None,
        coherence: CoherenceSetup | None = None,
        assumption_sources: dict[str, str] | None = None,
        evaluate: bool = True,
    ) -> OpenDesignSlot:
        """Create a new independent DesignDocument from a guided brief and open it."""
        if not (0.0 < f_min_hz < f_max_hz and math.isfinite(f_min_hz) and math.isfinite(f_max_hz)):
            raise ValueError("Frequency band requires 0 < f_min_hz < f_max_hz.")
        if not (rtbw_hz > 0.0 and rbw_hz > 0.0):
            raise ValueError("RTBW and RBW must be positive.")

        targets = list(enabled_targets or [])
        scopes: dict[str, tuple[float, float]] = {}
        for m in targets:
            if target_temp_scopes_c and m in target_temp_scopes_c:
                scopes[m] = target_temp_scopes_c[m]
            else:
                scopes[m] = (float(temp_nom_c), float(temp_nom_c))

        spec = RequirementSpec(
            name=name,
            f_min_hz=float(f_min_hz),
            f_max_hz=float(f_max_hz),
            rtbw_hz=float(rtbw_hz),
            rbw_hz=float(rbw_hz),
            ref_snr_db=float(snr_min_db),
            target_mds_dbm=target_mds_dbm if "MDS" in targets else None,
            target_field_uv_m=target_field_uv_m if "FIELD_SENSITIVITY" in targets else None,
            sfdr3_db=float(sfdr3_db) if ("SFDR3" in targets and sfdr3_db is not None) else 75.0,
            temp_min_c=float(temp_nom_c),
            temp_nom_c=float(temp_nom_c),
            temp_max_c=float(temp_nom_c),
        )
        cfg = ConservatismConfig.from_preset(conservatism_preset).model_copy(
            update={"linearity_mode": linearity_mode}
        )
        aligned_chain = chain.model_copy(
            update={
                "name": name,
                "rbw_hz": float(rbw_hz),
                "rtbw_hz": float(rtbw_hz),
                "snr_min_db": float(snr_min_db),
            }
        )
        scenario = EvaluationScenario(
            f_min_hz=float(f_min_hz),
            f_max_hz=float(f_max_hz),
            n_points=int(n_points),
            grid_mode=grid_mode,
            rbw_hz=float(rbw_hz),
            rtbw_hz=float(rtbw_hz),
            snr_min_db=float(snr_min_db),
            temp_c=float(temp_nom_c),
            p_avail_s_dbm=float(max_blocker_dbm),
            max_blocker_dbm=float(max_blocker_dbm),
            conservatism=cfg,
            linearity_mode=linearity_mode,
            headroom_temp_c=float(temp_nom_c),
            assumption_sources=dict(
                assumption_sources
                or {
                    "temp_c": "nominal_brief_default",
                    "snr_min_db": "nominal_brief_default",
                    "max_blocker_dbm": "nominal_brief_default",
                }
            ),
        )
        doc = DesignDocument(
            name=name,
            chain=aligned_chain,
            coherence=coherence or CoherenceSetup(n_antennas=2, n_channels=2),
            requirements=DesignRequirements(
                spec=spec,
                enabled_targets=targets,
                target_temp_scopes_c=scopes,
                max_rf_delay_phase_deg=max_rf_delay_phase_deg if "RF_DELAY_PHASE" in targets else None,
                rf_delay_rtbw_hz=(
                    float(rf_delay_rtbw_hz or rtbw_hz) if "RF_DELAY_PHASE" in targets else None
                ),
            ),
            scenario=scenario,
            reference_view=ReferenceViewSelection(freq_idx=max(0, int(n_points) // 2)),
        )
        return self.open_document(doc, saved_revision=None, evaluate=evaluate)

    def _prepare_slot_save(self, slot: OpenDesignSlot) -> tuple[str, str, list[str]]:
        raw_json, unresolved = serialize_design_document(slot.doc, embed_external_artifacts=True)
        fname = slot.source_filename or _safe_corede_filename(slot.doc.name)
        if not fname.endswith(".corede.json"):
            fname = _safe_corede_filename(Path(fname).stem)
        return raw_json, fname, unresolved

    def save_slot_json(self, slot_id: str) -> tuple[str, str, list[str]]:
        slot = self.slots[slot_id]
        raw_json, fname, unresolved = self._prepare_slot_save(slot)
        slot.saved_revision = slot.doc.content_revision
        slot.source_filename = fname
        return raw_json, fname, unresolved

    def fork_slot(self, slot_id: str, *, new_name: str | None = None) -> OpenDesignSlot:
        src = self.slots[slot_id]
        forked = fork_design(src.doc, new_name=new_name)
        return self.open_document(
            forked,
            saved_revision=None,
            eval_mode=src.eval_mode,
            evaluate=True,
        )

    def switch_slot(self, slot_id: str) -> OpenDesignSlot:
        if slot_id not in self.slots:
            raise KeyError(f"Slot '{slot_id}' is not open.")
        self.active_slot_id = slot_id
        return self.slots[slot_id]

    def close_slot(self, slot_id: str) -> None:
        if slot_id not in self.slots:
            return
        del self.slots[slot_id]
        if self.active_slot_id == slot_id:
            self.active_slot_id = next(iter(self.slots), None)
        if self.compare.source_a == f"doc:{slot_id}":
            self.compare.source_a = None
        if self.compare.source_b == f"doc:{slot_id}":
            self.compare.source_b = None
        self._auto_seed_compare_sources()

    def open_json_text(self, raw_text: str, *, filename: str | None = None) -> dict[str, Any]:
        """Load a .corede.json design, legacy workspace, legacy chain sidecar, or saved result JSON."""
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON file: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Uploaded file must contain a JSON object.")

        if parsed.get("format") == "corede.design":
            doc = load_design_document(raw_text)
            slot = self.open_document(
                doc,
                saved_revision=doc.content_revision,
                source_filename=filename,
                evaluate=True,
            )
            return {"kind": "design", "slot": slot}

        if "record_version" in parsed and "replay_capability" in parsed:
            cmp_rec = load_comparison_json(raw_text)
            rep = replay_comparison(cmp_rec) if cmp_rec.replay_capability == "replayable" else None
            self.compare.mode = cmp_rec.mode
            self.compare.last_details_a = None
            self.compare.last_details_b = None
            self.compare.last_chain_diff = None
            self.compare.last_live_inputs = None
            self.compare.last_error = None
            self.compare.last_comparison = cmp_rec
            self.compare.last_replay = rep
            if rep is not None:
                return {"kind": "comparison_replay", "replay": rep}
            return {"kind": "comparison_inspection", "record": cmp_rec}

        if "result_version" in parsed and "full_evaluation_id" in parsed:
            rec = load_evaluation_json(raw_text)
            entry_id = f"res_{uuid.uuid4().hex[:8]}"
            entry = ImportedResultEntry(
                entry_id=entry_id,
                label=f"{rec.design_name} [{rec.full_short_id}]",
                filename=filename,
                record=rec,
                inspection_only=True,
            )
            self.imported_results[entry_id] = entry
            return {"kind": "evaluation_result", "entry": entry}

        ec = parsed.get("eval_conditions")
        if isinstance(ec, dict) and "workspace" in ec:
            conv: LegacyWorkspaceConversion = import_legacy_workspace(raw_text)
            return {"kind": "legacy_workspace", "conversion": conv, "filename": filename}

        if ("stages" in parsed and "name" in parsed) or (
            "chain" in parsed and isinstance(parsed["chain"], dict) and "stages" in parsed["chain"]
        ):
            doc, missing = import_legacy_chain_sidecar(raw_text)
            slot = self.open_document(
                doc,
                saved_revision=None,
                source_filename=filename,
                source_origin="legacy_sidecar",
                eval_mode="legacy",
                legacy_missing_fields=missing,
                evaluate=True,
            )
            return {"kind": "legacy_sidecar", "slot": slot, "missing_fields": missing}

        raise ValueError("Unrecognized JSON format: expected .corede.json design, evaluation result, or legacy sidecar.")

    # ------------------------------------------------------------------
    # Design & Stage Editing (Zero Physics; Delegates to Engine Helpers)
    # ------------------------------------------------------------------
    def update_doc(
        self,
        slot_id: str,
        updater: Callable[[DesignDocument], DesignDocument],
        *,
        remember_undo: bool = True,
    ) -> OpenDesignSlot:
        slot = self.slots[slot_id]
        next_doc = updater(slot.doc)
        topo_errs = validate_chain_topology(next_doc.chain)
        if topo_errs:
            slot.incomplete_edit_errors = list(topo_errs)
            raise ValueError(" ".join(topo_errs))
        slot.incomplete_edit_errors = []
        is_linked_member = bool(
            slot.parent_suite_slot_id
            and slot.parent_definition_id
            and slot.parent_suite_slot_id in self.suite_slots
        )
        if is_linked_member:
            # Single authoritative history in parent OpenSuiteSlot (no divergent member undo stack)
            slot.undo_stack.clear()
            slot.redo_stack.clear()
            self.edit_suite_member_definition(
                slot.parent_suite_slot_id,  # type: ignore[arg-type]
                slot.parent_definition_id,  # type: ignore[arg-type]
                lambda _d: next_doc,
                remember_undo=remember_undo,
            )
            slot.doc = next_doc
            if next_doc.chain.adc is not None:
                slot.last_adc = next_doc.chain.adc
            self.mark_stale(slot_id)
            return slot

        if remember_undo:
            slot.undo_stack.append(slot.doc)
            if len(slot.undo_stack) > UNDO_HISTORY_LIMIT:
                slot.undo_stack = slot.undo_stack[-UNDO_HISTORY_LIMIT:]
            slot.redo_stack.clear()
        slot.doc = next_doc
        if next_doc.chain.adc is not None:
            slot.last_adc = next_doc.chain.adc
        self.mark_stale(slot_id)
        return slot

    def undo(self, slot_id: str) -> bool:
        slot = self.slots[slot_id]
        if not slot.undo_stack:
            return False
        prev = slot.undo_stack.pop()
        slot.redo_stack.append(slot.doc)
        if len(slot.redo_stack) > UNDO_HISTORY_LIMIT:
            slot.redo_stack = slot.redo_stack[-UNDO_HISTORY_LIMIT:]
        slot.doc = prev
        slot.incomplete_edit_errors = []
        self.mark_stale(slot_id)
        return True

    def redo(self, slot_id: str) -> bool:
        slot = self.slots[slot_id]
        if not slot.redo_stack:
            return False
        nxt = slot.redo_stack.pop()
        slot.undo_stack.append(slot.doc)
        if len(slot.undo_stack) > UNDO_HISTORY_LIMIT:
            slot.undo_stack = slot.undo_stack[-UNDO_HISTORY_LIMIT:]
        slot.doc = nxt
        slot.incomplete_edit_errors = []
        self.mark_stale(slot_id)
        return True

    def update_operating_corners(
        self,
        slot_id: str,
        *,
        mode: Literal["nominal", "all_corners", "custom"],
        temp_c: float | None = None,
        temp_corners_c: tuple[float, ...] | None = None,
        clear_domain_overrides: bool = True,
    ) -> OpenDesignSlot:
        """Unified top-level Operating Scenario & Corners update (T_casc -> T_hr -> T_coh)."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            scen = doc.scenario
            if mode == "nominal":
                t_val = float(temp_c if temp_c is not None else (scen.temp_c if scen.temp_c is not None else 25.0))
                new_corners: tuple[float, ...] | None = None
            elif mode == "all_corners":
                t_val = float(temp_c if temp_c is not None else (scen.temp_c if scen.temp_c is not None else 25.0))
                new_corners = (-40.0, 25.0, 85.0)
            else:
                if not temp_corners_c:
                    raise ValueError("Custom corner mode requires at least one temperature corner.")
                new_corners = tuple(float(t) for t in temp_corners_c)
                t_val = float(temp_c if temp_c is not None else (25.0 if 25.0 in new_corners else new_corners[0]))

            upd_scen: dict[str, Any] = {
                "temp_c": t_val,
                "temp_corners_c": new_corners,
            }
            if clear_domain_overrides:
                upd_scen["headroom_temp_c"] = None
                upd_scen["coherence_temp_corners_c"] = None
            return doc.model_copy(
                update={
                    "scenario": scen.model_copy(update=upd_scen),
                    "reference_view": doc.reference_view.model_copy(update={"ladder_corner_c": None}),
                }
            )

        return self.update_doc(slot_id, _upd)

    def update_operating_temp(self, slot_id: str, temp_c: float) -> OpenDesignSlot:
        """Update operating temperature while preserving saved target temperature scopes."""
        return self.update_operating_corners(slot_id, mode="nominal", temp_c=float(temp_c), clear_domain_overrides=True)

    def update_audit_settings(self, slot_id: str, **updates: Any) -> OpenDesignSlot:
        """Persist AuditSettings updates on DesignDocument."""
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(
                update={"audit_settings": type(doc.effective_audit_settings).model_validate(
                    doc.effective_audit_settings.model_dump() | updates
                )}
            ),
        )

    def apply_cosite_profile_defaults(self, slot_id: str, profile_name: str) -> OpenDesignSlot:
        """Apply named Co-Site profile defaults to persisted AuditSettings."""
        from corede.designs.presets.cosite_coherence import get_cosite_profiles

        profs = get_cosite_profiles()
        if profile_name not in profs:
            raise KeyError(f"Unknown Co-Site profile: {profile_name!r}")
        p = profs[profile_name]
        return self.update_audit_settings(
            slot_id,
            cosite_profile_name=profile_name,
            cosite_coupling_db=float(p.cosite_coupling_db),
            cosite_notch_enabled=bool(p.notch_state.enabled),
            cosite_blanking_enabled=bool(p.blanking_state.enabled),
        )

    def promote_diagnostic_target(
        self,
        slot_id: str,
        metric: str,
        *,
        limit: float | None = None,
        temp_scope_c: tuple[float, float] | None = None,
        rtbw_hz: float | None = None,
        spur_input_dbm: float | None = None,
    ) -> OpenDesignSlot:
        """Promote a diagnostic audit metric into Governing Targets with explicit optional limit/scope."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            enabled = list(doc.requirements.enabled_targets)
            if metric not in enabled:
                enabled.append(metric)
            scopes = dict(doc.requirements.target_temp_scopes_c)
            if temp_scope_c is not None:
                scopes[metric] = (float(min(temp_scope_c)), float(max(temp_scope_c)))
            elif metric not in scopes:
                scenario = doc.scenario
                corners = resolve_eval_temp_corners(
                    scenario.temp_c, scenario.conservatism, scenario.temp_corners_c or None,
                )
                scopes[metric] = (float(min(corners)), float(max(corners)))
            spec_upd: dict[str, Any] = {}
            if metric == "MDS":
                if limit is not None:
                    spec_upd["target_mds_dbm"] = float(limit)
                elif doc.requirements.spec.target_mds_dbm is None:
                    spec_upd["target_mds_dbm"] = -120.0
            elif metric == "SFDR3" and limit is not None:
                spec_upd["sfdr3_db"] = float(limit)
            elif metric == "MAX_DC_POWER":
                if limit is not None:
                    spec_upd["max_dc_power_w"] = float(limit)
                elif doc.requirements.spec.max_dc_power_w is None:
                    spec_upd["max_dc_power_w"] = 10.0
            elif metric == "GROUP_DELAY_RIPPLE":
                if limit is not None:
                    spec_upd["max_group_delay_ripple_ns"] = float(limit)
                elif doc.requirements.spec.max_group_delay_ripple_ns is None:
                    spec_upd["max_group_delay_ripple_ns"] = 2.0
            elif metric == "MIXER_SPUR_SUPPRESSION":
                spec_upd["min_mixer_spur_suppression_db"] = float(
                    limit if limit is not None else doc.requirements.spec.min_mixer_spur_suppression_db or 60.0
                )
                spec_upd["mixer_spur_input_dbm"] = float(
                    spur_input_dbm if spur_input_dbm is not None else doc.scenario.max_blocker_dbm
                )
            new_spec = doc.requirements.spec.model_copy(update=spec_upd) if spec_upd else doc.requirements.spec
            req_upd: dict[str, Any] = {
                "spec": new_spec,
                "enabled_targets": enabled,
                "target_temp_scopes_c": scopes,
            }
            if metric == "RF_DELAY_PHASE":
                if limit is not None:
                    req_upd["max_rf_delay_phase_deg"] = float(limit)
                elif doc.requirements.max_rf_delay_phase_deg is None:
                    req_upd["max_rf_delay_phase_deg"] = 3.0
                if rtbw_hz is not None:
                    req_upd["rf_delay_rtbw_hz"] = float(rtbw_hz)
                elif doc.requirements.rf_delay_rtbw_hz is None:
                    req_upd["rf_delay_rtbw_hz"] = float(doc.scenario.rtbw_hz)
            elif metric == "ADC_CLIPPING_HEADROOM" and limit is not None:
                req_upd["min_adc_headroom_db"] = float(limit)
            return doc.model_copy(
                update={"requirements": doc.requirements.model_copy(update=req_upd)}
            )

        return self.update_doc(slot_id, _upd)

    def resize_coherence_channels(
        self,
        slot_id: str,
        new_n_channels: int,
        *,
        remove_indices: Sequence[int] | None = None,
    ) -> OpenDesignSlot:
        """Resize CoherenceSetup channels while preserving all authored per-channel vectors."""
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(
                update={
                    "coherence": _engine_resize_coherence_channels(
                        doc.coherence, new_n_channels, remove_indices=remove_indices
                    )
                }
            ),
        )

    def demote_governing_target(self, slot_id: str, metric: str) -> OpenDesignSlot:
        """Demote a governing target back to Diagnostic Audits."""
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(
                update={
                    "requirements": doc.requirements.model_copy(
                        update={"enabled_targets": [m for m in doc.requirements.enabled_targets if m != metric]}
                    )
                }
            ),
        )

    def reslice_display_view(
        self,
        slot_id: str,
        *,
        freq_idx: int | None = None,
        ladder_corner_c: float | None = None,
        clear_ladder_corner: bool = False,
    ) -> OpenDesignSlot:
        """Fast display-slice update (outside numerical evaluation identity)."""
        slot = self.slots[slot_id]
        upd: dict[str, Any] = {}
        if freq_idx is not None:
            if slot.suite_drill_context and slot.suite_drill_context.get("target_freq_hz") is not None:
                self._slice_member_to_suite_coordinate(slot, freq_idx=max(0, int(freq_idx)))
            else:
                upd["freq_idx"] = max(0, int(freq_idx))
        if clear_ladder_corner:
            upd["ladder_corner_c"] = None
        elif ladder_corner_c is not None:
            upd["ladder_corner_c"] = float(ladder_corner_c)
        if upd:
            slot.doc = slot.doc.model_copy(
                update={"reference_view": slot.doc.reference_view.model_copy(update=upd)}
            )
        if slot.last_resolved_chain is not None and slot.last_cascade is not None:
            eff_scen = self.effective_scenario(slot_id)
            slot.table_data = build_stage_table(
                slot.last_resolved_chain,
                slot.last_cascade,
                freq_idx=slot.freq_idx,
                max_blocker_dbm=float(eff_scen.max_blocker_dbm),
            )
        return slot

    def add_stage(
        self,
        slot_id: str,
        kind: str,
        *,
        before_id: str | None = None,
        after: bool = False,
        filter_topology: Literal["butterworth", "chebyshev", "bessel"] = "butterworth",
    ) -> tuple[OpenDesignSlot, RFNode]:
        slot = self.slots[slot_id]
        used_across_lineage = {
            st.id
            for sl in self.slots.values()
            if sl.doc.lineage_id == slot.doc.lineage_id
            for st in sl.doc.chain.stages
        }
        new_id = allocate_stage_id(slot.doc.chain, kind.lower(), existing_ids=used_across_lineage)
        f_lo = float(slot.doc.scenario.f_min_hz or (slot.doc.scenario.freqs_hz or [2.1e9])[0])
        f_hi = float(slot.doc.scenario.f_max_hz or (slot.doc.scenario.freqs_hz or [2.3e9])[-1])
        new_stage = create_generic_stage(
            kind,
            new_id,
            f_min_hz=f_lo,
            f_max_hz=f_hi,
            filter_topology=filter_topology,
        )

        def _upd(doc: DesignDocument) -> DesignDocument:
            ch = doc.chain
            if before_id is not None and any(s.id == before_id for s in ch.stages):
                next_ch = insert_stage(ch, before_id, new_stage, after=after)
            else:
                next_ch = ch.model_copy(update={"stages": [*ch.stages, new_stage]})
            return doc.model_copy(update={"chain": next_ch})

        self.update_doc(slot_id, _upd)
        slot.selected_stage_id = new_id
        slot.last_selected_stage_id = new_id
        return slot, new_stage

    def replace_stage_kind(
        self,
        slot_id: str,
        stage_id: str,
        new_kind: str,
        *,
        filter_topology: Literal["butterworth", "chebyshev", "bessel"] = "butterworth",
    ) -> OpenDesignSlot:
        slot = self.slots[slot_id]
        f_lo = float(slot.doc.scenario.f_min_hz or (slot.doc.scenario.freqs_hz or [2.1e9])[0])
        f_hi = float(slot.doc.scenario.f_max_hz or (slot.doc.scenario.freqs_hz or [2.3e9])[-1])
        replacement = create_generic_stage(
            new_kind,
            stage_id,
            f_min_hz=f_lo,
            f_max_hz=f_hi,
            filter_topology=filter_topology,
        )
        return self.update_doc(
            slot_id,
            lambda doc: self._change_stage_topology(doc, stage_id, replacement),
        )

    @staticmethod
    def _change_stage_topology(doc: DesignDocument, stage_id: str, replacement: RFNode | None) -> DesignDocument:
        chain = (
            delete_stage(doc.chain, stage_id)
            if replacement is None
            else replace_stage_preserving_id(doc.chain, stage_id, replacement)
        )
        previous = next(stage for stage in doc.chain.stages if stage.id == stage_id)
        removed_ids = set()
        if isinstance(previous, SwitchedBank):
            removed_ids.update(sub.id for branch in previous.branches for sub in branch.stages)
        if replacement is None:
            removed_ids.add(stage_id)
        removed_dsa_ids = removed_ids | ({stage_id} if not isinstance(replacement, DSA) else set())
        replaced_ids = removed_ids | {stage_id}
        states = [
            state.model_copy(update={
                "dsa_attenuations_db": {
                    sid: value for sid, value in state.dsa_attenuations_db.items() if sid not in removed_dsa_ids
                },
                "bypassed_stage_ids": [sid for sid in state.bypassed_stage_ids if sid not in removed_ids],
            })
            for state in doc.agc_states
        ]
        return doc.model_copy(update={
            "chain": chain,
            "agc_states": states,
            "evidence_bindings": [binding for binding in doc.evidence_bindings if binding.stage_id not in replaced_ids],
        })

    def move_stage(self, slot_id: str, stage_id: str, delta: int) -> OpenDesignSlot:
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(update={"chain": move_stage(doc.chain, stage_id, delta)}),
        )

    def bypass_stage(self, slot_id: str, stage_id: str, bypassed: bool) -> OpenDesignSlot:
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(update={"chain": bypass_stage(doc.chain, stage_id, bypassed=bypassed)}),
        )

    def delete_stage(self, slot_id: str, stage_id: str) -> OpenDesignSlot:
        slot = self.slots[slot_id]
        self.update_doc(
            slot_id,
            lambda doc: self._change_stage_topology(doc, stage_id, None),
        )
        if slot.selected_stage_id == stage_id:
            slot.selected_stage_id = None
        return slot

    def delete_adc(self, slot_id: str) -> OpenDesignSlot:
        slot = self.slots[slot_id]
        if slot.doc.chain.adc is not None:
            slot.last_adc = slot.doc.chain.adc
        self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(update={"chain": doc.chain.model_copy(update={"adc": None})}),
        )
        if slot.selected_stage_id == "__adc__":
            slot.selected_stage_id = None
        return slot

    def restore_adc(self, slot_id: str, adc: ADC | None = None) -> OpenDesignSlot:
        slot = self.slots[slot_id]
        target_adc = adc or slot.last_adc
        if target_adc is None:
            from corede.engine import create_generic_adc

            target_adc = create_generic_adc()
        self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(update={"chain": doc.chain.model_copy(update={"adc": target_adc})}),
        )
        return slot

    def update_scenario_bw(
        self,
        slot_id: str,
        *,
        rbw_hz: float,
        rtbw_hz: float,
        snr_min_db: float,
    ) -> OpenDesignSlot:
        """Update scenario and chain bandwidth/SNR settings together."""
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(
                update={
                    "scenario": doc.scenario.model_copy(
                        update={
                            "rbw_hz": float(rbw_hz),
                            "rtbw_hz": float(rtbw_hz),
                            "snr_min_db": float(snr_min_db),
                        }
                    ),
                    "chain": doc.chain.model_copy(
                        update={
                            "rbw_hz": float(rbw_hz),
                            "rtbw_hz": float(rtbw_hz),
                            "snr_min_db": float(snr_min_db),
                        }
                    ),
                }
            ),
        )

    # ------------------------------------------------------------------
    # Candidate Preview Staleness Helper
    # ------------------------------------------------------------------
    def create_preview(self, slot_id: str, title: str, chain: Chain, description: str) -> dict[str, Any]:
        slot = self.slots[slot_id]
        preview = {
            "title": title,
            "chain": chain,
            "description": description,
            "run_token": slot.active_run_token,
            "input_key": self.current_input_key(slot),
        }
        slot.pending_preview = preview
        return preview

    def is_preview_current(self, slot_id: str) -> bool:
        slot = self.slots.get(slot_id)
        if slot is None or slot.pending_preview is None:
            return False
        return (
            slot.pending_preview["run_token"] == slot.active_run_token
            and slot.pending_preview["input_key"] == self.current_input_key(slot)
        )

    def adopt_preview(self, slot_id: str) -> bool:
        if not self.is_preview_current(slot_id):
            return False
        slot = self.slots[slot_id]
        assert slot.pending_preview is not None
        cand_chain: Chain = slot.pending_preview["chain"]
        slot.pending_preview = None
        self.update_doc(slot_id, lambda doc: doc.model_copy(update={"chain": cand_chain}))
        return True

    # ------------------------------------------------------------------
    # Comparison (As Evaluated & Common Scenario)
    # ------------------------------------------------------------------
    def _auto_seed_compare_sources(self) -> None:
        slot_keys = [f"doc:{sid}" for sid in self.slots]
        if self.compare.source_a is None and slot_keys:
            self.compare.source_a = slot_keys[0]
        if self.compare.source_b is None:
            if len(slot_keys) >= 2:
                self.compare.source_b = slot_keys[1]
            elif slot_keys:
                self.compare.source_b = slot_keys[0]

    def resolve_compare_record(self, source_key: str) -> SharedEvaluationRecord:
        if source_key.startswith("doc:"):
            sid = source_key[4:]
            slot = self.slots.get(sid)
            if slot is None:
                raise ValueError(f"Open design '{sid}' is no longer available.")
            if slot.last_record is None or slot.result_stale:
                self.evaluate_slot_sync(sid)
            if slot.last_record is None or slot.result_stale:
                raise ValueError(slot.last_error or f"Design '{slot.doc.name}' has no valid evaluation.")
            return slot.last_record
        if source_key.startswith("res:"):
            eid = source_key[4:]
            entry = self.imported_results.get(eid)
            if entry is None:
                raise ValueError(f"Imported result '{eid}' is no longer available.")
            return entry.record
        raise ValueError(f"Invalid comparison source key: {source_key!r}.")

    def seed_common_scenario_from(self, which: Literal["a", "b"]) -> None:
        src_key = self.compare.source_a if which == "a" else self.compare.source_b
        if not src_key or not src_key.startswith("doc:"):
            raise ValueError("Cannot seed common scenario from a result-only export; select an open design.")
        slot = self.slots[src_key[4:]]
        self.compare.common_scenario = slot.doc.scenario.model_copy(deep=True)
        self.compare.common_scenario_customized = False
        self.compare.common_scenario_source = which
        self.compare.common_scenario_seed_source = src_key

    def prepare_common_comparison(
        self, slot_a: OpenDesignSlot, slot_b: OpenDesignSlot,
    ) -> tuple[EvaluationScenario, DesignRequirements]:
        state = self.compare
        if state.common_scenario is None or (
            not state.common_scenario_customized and state.common_scenario_seed_source is not None
        ):
            slot = slot_a if state.common_scenario_source == "a" else slot_b
            state.common_scenario = slot.doc.scenario.model_copy(deep=True)
            state.common_scenario_seed_source = f"doc:{slot.slot_id}"
        if state.governing_source == "b":
            state.governing_targets = slot_b.doc.requirements.model_copy(deep=True)
        elif state.governing_source == "a" or state.governing_targets is None:
            state.governing_targets = slot_a.doc.requirements.model_copy(deep=True)
        return state.common_scenario, state.governing_targets

    def _compare_source_input(self, source: str) -> tuple[str, str]:
        if source.startswith("doc:"):
            slot = self.slots.get(source[4:])
            return source, self.current_input_key(slot) if slot is not None else ""
        return source, ""

    def comparison_is_stale(self) -> bool:
        state = self.compare
        record = state.last_comparison
        if record is None or state.last_live_inputs is None:
            return False
        source_a, source_b = state.source_a, state.source_b
        if not source_a or not source_b or state.mode != record.mode:
            return True
        if state.last_live_inputs != (self._compare_source_input(source_a), self._compare_source_input(source_b)):
            return True
        if record.mode == "common_scenario":
            scenario, targets = self.prepare_common_comparison(self.slots[source_a[4:]], self.slots[source_b[4:]])
            return scenario != record.common_scenario or targets != record.governing_targets
        return False

    def run_comparison(self) -> ComparisonRecord:
        state = self.compare
        state.last_error = None
        state.last_comparison = None
        state.last_replay = None
        state.last_details_a = None
        state.last_details_b = None
        state.last_chain_diff = None
        state.last_live_inputs = None
        source_a, source_b = state.source_a, state.source_b
        if not source_a or not source_b:
            raise ValueError("Select both Candidate A and Candidate B to compare.")
        inputs = (self._compare_source_input(source_a), self._compare_source_input(source_b))

        if state.mode == "as_evaluated":
            rec_a = self.resolve_compare_record(source_a)
            rec_b = self.resolve_compare_record(source_b)
            cmp_rec = compare_as_evaluated(rec_a, rec_b)
            state.last_comparison = cmp_rec
            state.last_live_inputs = inputs
            return cmp_rec

        # Common scenario requires design revisions for both candidates
        if not source_a.startswith("doc:") or not source_b.startswith("doc:"):
            raise ValueError(
                "Common-scenario rerun requires design documents for both candidates; "
                "a result-only export is inspection-only (switch to 'As evaluated' or open the design file)."
            )
        slot_a = self.slots[source_a[4:]]
        slot_b = self.slots[source_b[4:]]
        scenario, targets = self.prepare_common_comparison(slot_a, slot_b)
        scenario = EvaluationScenario.model_validate(scenario.model_dump(mode="python"))

        try:
            cmp_rec, det_a, det_b, ch_diff = compare_common_scenario_with_details(
                slot_a.doc,
                slot_b.doc,
                common_scenario=scenario,
                governing_targets=targets,
                embed_snapshots=True,
            )
        except FileNotFoundError as exc:
            cmp_rec, det_a, det_b, ch_diff = compare_common_scenario_with_details(
                slot_a.doc,
                slot_b.doc,
                common_scenario=scenario,
                governing_targets=targets,
                embed_snapshots=False,
            )
            state.last_error = f"Snapshot embedding skipped (inspection-only): {exc}"

        state.last_comparison = cmp_rec
        state.last_live_inputs = inputs
        state.last_details_a = det_a
        state.last_details_b = det_b
        state.last_chain_diff = ch_diff
        return cmp_rec

    def set_decision_note(
        self,
        decision: Literal["select_a", "select_b", "defer"],
        rationale: str,
        *,
        decisive_metric: str | None = None,
        coverage_limitations: Sequence[str] = (),
    ) -> ComparisonRecord:
        """Attach or update a DecisionNote on the active comparison without altering eval IDs."""
        if self.compare.last_comparison is None:
            raise ValueError("Run or open a comparison before recording a decision note.")
        if self.comparison_is_stale():
            raise ValueError("Evaluate the current comparison before recording a decision note.")
        clean_rat = rationale.strip()
        if not clean_rat:
            raise ValueError("Decision rationale cannot be empty.")
        note = DecisionNote(
            decision=decision,
            rationale=clean_rat,
            decisive_metric=decisive_metric or None,
            coverage_limitations=[s.strip() for s in coverage_limitations if s.strip()],
            recorded_at_iso=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        updated = self.compare.last_comparison.model_copy(update={"decision_note": note})
        self.compare.last_comparison = updated
        if self.compare.last_replay is not None:
            self.compare.last_replay = self.compare.last_replay.model_copy(
                update={
                    "replayed_record": self.compare.last_replay.replayed_record.model_copy(update={"decision_note": note}),
                    "decision_note": note,
                }
            )
        return updated

    def open_comparison_snapshots(self, cmp_rec: ComparisonRecord | None = None) -> tuple[OpenDesignSlot, OpenDesignSlot]:
        """Open embedded snapshots from a replayable ComparisonRecord as independent editable slots."""
        rec = cmp_rec or self.compare.last_comparison
        if rec is None or rec.snapshot_a is None or rec.snapshot_b is None:
            raise ValueError("Comparison record does not contain portable snapshots.")
        slot_a = self.open_document(
            rec.snapshot_a,
            saved_revision=rec.snapshot_a.content_revision,
            evaluate=True,
        )
        slot_b = self.open_document(
            rec.snapshot_b,
            saved_revision=rec.snapshot_b.content_revision,
            evaluate=True,
        )
        self.compare.source_a = f"doc:{slot_a.slot_id}"
        self.compare.source_b = f"doc:{slot_b.slot_id}"
        if rec.common_scenario is not None:
            self.compare.common_scenario = rec.common_scenario.model_copy(deep=True)
            self.compare.common_scenario_customized = True
        if rec.governing_targets is not None:
            self.compare.governing_targets = rec.governing_targets.model_copy(deep=True)
            self.compare.governing_source = "custom"
        return slot_a, slot_b

    def export_active_evaluation(self, slot_id: str) -> tuple[str, str, str]:
        """Return ``(json_text, csv_text, base_filename)`` for a current guided evaluation."""
        slot = self.slots[slot_id]
        if slot.last_record is None or slot.result_stale:
            raise ValueError("Active design has no current evaluation; wait for evaluation to finish.")
        rec = slot.last_record
        base = "".join(c if (c.isalnum() or c in "._-") else "_" for c in rec.design_name).strip("_") or "design"
        return export_evaluation_json(rec), export_evaluation_csv(rec), f"{base}_{rec.full_short_id}"

    def export_active_comparison(self) -> tuple[str, str, str]:
        """Return ``(json_text, csv_text, base_filename)`` for the active comparison."""
        cmp_rec = self.compare.last_comparison
        if cmp_rec is None:
            raise ValueError("No comparison result available to export.")
        if self.comparison_is_stale():
            raise ValueError("Evaluate the current comparison before exporting.")
        base = (
            f"{cmp_rec.design_a_name}_vs_{cmp_rec.design_b_name}"
            .replace(" ", "_")
        )
        clean = "".join(c if (c.isalnum() or c in "._-") else "_" for c in base).strip("_") or "comparison"
        return export_comparison_json(cmp_rec), export_comparison_csv(cmp_rec), f"{clean}_{cmp_rec.mode}"

    # ------------------------------------------------------------------
    # Stage Evidence Revision & Relinking
    # ------------------------------------------------------------------
    def preview_stage_s2p(self, slot_id: str, stage_id: str, raw_bytes: bytes, filename: str) -> S2PAttachmentPreview:
        return preview_s2p_attachment(self.slots[slot_id].doc, stage_id, raw_bytes, filename)

    def apply_stage_s2p_same_part(
        self,
        slot_id: str,
        stage_id: str,
        raw_bytes: bytes,
        filename: str,
        *,
        gain_delta_db: float | None = None,
        evidence_origin: EvidenceOrigin | None = None,
        note: str | None = None,
    ) -> tuple[OpenDesignSlot, S2PAttachmentPreview]:
        preview_box: list[S2PAttachmentPreview] = []

        def _upd(doc: DesignDocument) -> DesignDocument:
            next_doc, prev = apply_s2p_same_part(
                doc,
                stage_id,
                raw_bytes,
                filename,
                gain_delta_db=gain_delta_db,
                evidence_origin=evidence_origin,
                note=note,
            )
            preview_box.append(prev)
            return next_doc

        slot = self.update_doc(slot_id, _upd)
        return slot, preview_box[0]

    def replace_stage_part(
        self,
        slot_id: str,
        stage_id: str,
        *,
        new_name: str,
        part_number: str | None = None,
        raw_s2p_bytes: bytes | None = None,
        s2p_filename: str | None = None,
        scalar_ratings: Mapping[str, float | None] | None = None,
        carry_forward_estimates: Sequence[str] = (),
        evidence_origin: EvidenceOrigin | None = None,
        note: str | None = None,
    ) -> OpenDesignSlot:
        return self.update_doc(
            slot_id,
            lambda doc: apply_part_replacement(
                doc,
                stage_id,
                new_name=new_name,
                part_number=part_number,
                raw_s2p_bytes=raw_s2p_bytes,
                s2p_filename=s2p_filename,
                scalar_ratings=scalar_ratings,
                carry_forward_estimates=carry_forward_estimates,
                evidence_origin=evidence_origin,
                note=note,
            ),
        )

    def update_stage_scalar_datasheet(
        self,
        slot_id: str,
        stage_id: str,
        updates: Mapping[str, float],
        *,
        clear_fields: Sequence[str] = (),
        source: Literal["datasheet", "estimated", "evb_measured", "unknown"] = "datasheet",
        note: str | None = None,
    ) -> OpenDesignSlot:
        return self.update_doc(
            slot_id,
            lambda doc: apply_scalar_datasheet_update(
                doc,
                stage_id,
                updates,
                clear_fields=clear_fields,
                source=source,
                note=note,
            ),
        )

    def update_stage_fields(
        self,
        slot_id: str,
        stage_id: str,
        updates: Mapping[str, Any],
        *,
        scalar_updates: Mapping[str, float] | None = None,
        clear_fields: Sequence[str] = (),
        source: Literal["datasheet", "estimated", "evb_measured", "unknown"] = "unknown",
        note: str | None = None,
    ) -> OpenDesignSlot:
        """Validate and commit stage fields and optional rating changes in one revision."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            if scalar_updates or clear_fields:
                doc = apply_scalar_datasheet_update(
                    doc, stage_id, scalar_updates or {}, clear_fields=clear_fields, source=source, note=note,
                )
            st = next((s for s in doc.chain.stages if s.id == stage_id), None)
            if st is None:
                raise KeyError(f"Unknown stage_id '{stage_id}'.")
            merged = st.model_dump(mode="python")
            merged.update(updates)
            new_st = type(st).model_validate(merged)
            return doc.model_copy(update={"chain": replace_stage_preserving_id(doc.chain, stage_id, new_st)})

        return self.update_doc(slot_id, _upd)

    def update_antenna(self, slot_id: str, updates: Mapping[str, Any]) -> OpenDesignSlot:
        """Update Chain.antenna fields via Pydantic validation."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            if doc.chain.antenna is None:
                raise ValueError("Design has no antenna configured.")
            merged = doc.chain.antenna.model_dump(mode="python")
            merged.update(updates)
            new_ant = type(doc.chain.antenna).model_validate(merged)
            return doc.model_copy(update={"chain": doc.chain.model_copy(update={"antenna": new_ant})})

        return self.update_doc(slot_id, _upd)

    def attach_adc_s1p(
        self,
        slot_id: str,
        raw_bytes: bytes,
        filename: str,
        *,
        evidence_origin: EvidenceOrigin | None = None,
        note: str | None = None,
    ) -> tuple[OpenDesignSlot, ADCS1PPreview]:
        """Validate and embed a 1-port .s1p load file onto doc.chain.adc."""
        preview_box: list[ADCS1PPreview] = []

        def _upd(doc: DesignDocument) -> DesignDocument:
            new_doc, prev = apply_adc_s1p(
                doc,
                raw_bytes,
                filename,
                evidence_origin=evidence_origin,
                note=note,
            )
            preview_box.append(prev)
            return new_doc

        slot = self.update_doc(slot_id, _upd)
        return slot, preview_box[0]

    def set_agc_states(
        self,
        slot_id: str,
        agc_states: Sequence[AGCState],
        *,
        sensitivity_state_name: str | None = None,
        blocker_state_name: str | None = None,
    ) -> OpenDesignSlot:
        """Persist multi-state AGC definitions and role assignments on DesignDocument."""
        states = list(agc_states)
        names = {s.name for s in states}
        eff_sens = sensitivity_state_name if (sensitivity_state_name in names) else (states[0].name if states else None)
        eff_blk = blocker_state_name if (blocker_state_name in names) else (states[-1].name if states else None)
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(
                update={
                    "agc_states": states,
                    "sensitivity_state_name": eff_sens,
                    "blocker_state_name": eff_blk,
                }
            ),
        )

    def set_blocker_eval_mode(
        self,
        slot_id: str,
        mode: Literal["same_state", "agc_mitigated"],
        *,
        min_adc_headroom_db: float | None = None,
        update_min_adc_headroom: bool = False,
    ) -> OpenDesignSlot:
        """Set EvaluationScenario.blocker_eval_mode and optionally DesignRequirements.min_adc_headroom_db."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            new_scen = doc.scenario.model_copy(update={"blocker_eval_mode": mode})
            if update_min_adc_headroom:
                targets = list(doc.requirements.enabled_targets)
                if min_adc_headroom_db is not None and "ADC_CLIPPING_HEADROOM" not in targets:
                    targets.append("ADC_CLIPPING_HEADROOM")
                elif min_adc_headroom_db is None:
                    targets = [t for t in targets if t != "ADC_CLIPPING_HEADROOM"]
                new_reqs = doc.requirements.model_copy(
                    update={"min_adc_headroom_db": min_adc_headroom_db, "enabled_targets": targets}
                )
            else:
                new_reqs = doc.requirements
            return doc.model_copy(update={"scenario": new_scen, "requirements": new_reqs})

        return self.update_doc(slot_id, _upd)

    def set_pulsed_elint_params(
        self,
        slot_id: str,
        *,
        enabled: bool,
        pulse_width_s: float | None = None,
        pd: float | None = None,
        pfa: float | None = None,
        n_pulses: int | None = None,
        target_elint_mds_dbm: float | None = None,
    ) -> OpenDesignSlot:
        """Enable, update, or clear Pulsed-ELINT spec parameters on DesignRequirements."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            if not enabled:
                new_spec = doc.requirements.spec.model_copy(
                    update={
                        "pulse_width_s": None,
                        "pd": None,
                        "pfa": None,
                        "n_pulses": None,
                        "target_elint_mds_dbm": None,
                    }
                )
                targets = [t for t in doc.requirements.enabled_targets if t != "ELINT_MDS"]
            else:
                new_spec = doc.requirements.spec.model_copy(
                    update={
                        "pulse_width_s": float(pulse_width_s) if pulse_width_s is not None else (doc.requirements.spec.pulse_width_s or 100e-9),
                        "pd": float(pd) if pd is not None else (doc.requirements.spec.pd or 0.9),
                        "pfa": float(pfa) if pfa is not None else (doc.requirements.spec.pfa or 1e-6),
                        "n_pulses": int(n_pulses) if n_pulses is not None else (doc.requirements.spec.n_pulses or 1),
                        "target_elint_mds_dbm": target_elint_mds_dbm,
                    }
                )
                targets = list(doc.requirements.enabled_targets)
                if target_elint_mds_dbm is not None and "ELINT_MDS" not in targets:
                    targets.append("ELINT_MDS")
                elif target_elint_mds_dbm is None:
                    targets = [t for t in targets if t != "ELINT_MDS"]
            return doc.model_copy(
                update={
                    "requirements": doc.requirements.model_copy(
                        update={"spec": new_spec, "enabled_targets": targets}
                    )
                }
            )

        return self.update_doc(slot_id, _upd)

    def preview_stage_bench_nf(
        self,
        slot_id: str,
        stage_id: str,
        rows: Sequence[tuple[float, float]],
        *,
        source_condition: Literal["matched_50ohm", "custom", "unknown"],
        source_impedance_ohm: float | None = None,
        raw_csv_bytes: bytes | None = None,
        csv_filename: str | None = None,
    ) -> BenchNFPreview:
        return preview_bench_nf_update(
            self.slots[slot_id].doc,
            stage_id,
            rows,
            source_condition=source_condition,
            source_impedance_ohm=source_impedance_ohm,
            raw_csv_bytes=raw_csv_bytes,
            csv_filename=csv_filename,
        )

    def apply_stage_bench_nf(
        self,
        slot_id: str,
        stage_id: str,
        rows: Sequence[tuple[float, float]],
        *,
        source_condition: Literal["matched_50ohm", "custom", "unknown"],
        source_impedance_ohm: float | None = None,
        raw_csv_bytes: bytes | None = None,
        csv_filename: str | None = None,
        note: str | None = None,
        evidence_origin: EvidenceOrigin | None = None,
    ) -> tuple[OpenDesignSlot, BenchNFPreview]:
        preview_box: list[BenchNFPreview] = []

        def _upd(doc: DesignDocument) -> DesignDocument:
            next_doc, prev = apply_bench_nf_update(
                doc,
                stage_id,
                rows,
                source_condition=source_condition,
                source_impedance_ohm=source_impedance_ohm,
                raw_csv_bytes=raw_csv_bytes,
                csv_filename=csv_filename,
                note=note,
                evidence_origin=evidence_origin,
            )
            preview_box.append(prev)
            return next_doc

        slot = self.update_doc(slot_id, _upd)
        return slot, preview_box[0]

    def relink_stage_artifact(
        self,
        slot_id: str,
        stage_id: str,
        field_name: str,
        raw_bytes: bytes,
        filename: str,
        *,
        state_key: str | None = None,
    ) -> OpenDesignSlot:
        return self.update_doc(
            slot_id,
            lambda doc: relink_stage_artifact(doc, stage_id, field_name, raw_bytes, filename, state_key=state_key),
        )

    def compare_before_after_revision(
        self,
        before_doc: DesignDocument,
        after_slot_id: str,
        *,
        before_label: str = "Before Evidence",
    ) -> ComparisonRecord:
        """Compare a pre-revision snapshot against ``after_slot_id`` under identical conditions."""
        after_slot = self.slots[after_slot_id]
        b_doc = before_doc.model_copy(update={"name": before_label})
        cmp_rec, det_a, det_b, ch_diff = compare_common_scenario_with_details(
            b_doc,
            after_slot.doc,
            common_scenario=before_doc.scenario,
            governing_targets=before_doc.requirements,
            embed_snapshots=True,
        )
        self.compare.mode = "common_scenario"
        self.compare.common_scenario = before_doc.scenario.model_copy(deep=True)
        self.compare.common_scenario_customized = True
        self.compare.governing_targets = before_doc.requirements.model_copy(deep=True)
        self.compare.governing_source = "custom"
        self.compare.last_comparison = cmp_rec
        self.compare.last_replay = None
        self.compare.last_details_a = det_a
        self.compare.last_details_b = det_b
        self.compare.last_chain_diff = ch_diff
        self.compare.last_live_inputs = None
        return cmp_rec

    # ------------------------------------------------------------------
    # Guided Narrow 1D Sweep
    # ------------------------------------------------------------------
    def run_guided_sweep_1d(
        self,
        slot_id: str,
        stage_id: str,
        field_name: str,
        values: Sequence[float] | np.ndarray,
        *,
        objective_metric: str = "MDS",
    ) -> tuple[Sweep1DResult, list[SweepConstraintSpec]]:
        """Run a narrow 1D sweep under the active slot's fixed resolved scenario and enabled targets."""
        slot = self.slots[slot_id]
        if slot.last_record is None or slot.result_stale:
            self.evaluate_slot_sync(slot_id)
        if slot.last_record is None or slot.result_stale:
            raise ValueError(slot.last_error or "Design evaluation is required before running a guided sweep.")

        eval_doc, scen_ov, _forced_grid, _suite_ctx = self.build_suite_member_eval_inputs(slot_id)
        scen = scen_ov or eval_doc.scenario
        reqs = eval_doc.requirements
        mat_chain = ArtifactMaterializer().resolve_chain_artifacts(
            eval_doc.chain, eval_doc.artifacts, eval_doc.evidence_bindings
        )
        eval_chain = mat_chain.model_copy(
            update={
                "rbw_hz": float(scen.rbw_hz),
                "rtbw_hz": float(scen.rtbw_hz),
                "snr_min_db": float(scen.snr_min_db),
            }
        )
        freqs = np.asarray(slot.last_record.evaluated_grid_hz, dtype=float)
        enabled = set(reqs.enabled_targets)
        eff_lin = scen.linearity_mode or scen.conservatism.linearity_mode
        cfg_eval = scen.conservatism.model_copy(update={"linearity_mode": eff_lin})
        eff_corners: tuple[float, ...] = (
            tuple(float(t) for t in scen.temp_corners_c)
            if (scen.temp_corners_c is not None and len(scen.temp_corners_c) > 0)
            else (float(scen.temp_c),)
        )
        t_span = (float(reqs.spec.f_min_hz), float(reqs.spec.f_max_hz))

        sw = sweep(
            eval_chain,
            (stage_id, field_name),
            values,
            freqs,
            max_blocker_dbm=float(scen.max_blocker_dbm),
            linearity_mode=eff_lin,
            temp_c=eff_corners[0],
            temp_corners_c=eff_corners,
            spec=reqs.spec,
            budget=None,
            conservatism=cfg_eval,
            enabled_targets=enabled,
            target_freq_span_hz=t_span,
            min_adc_headroom_db=reqs.min_adc_headroom_db,
            evaluate_adc_headroom=(eval_chain.adc is not None),
            headroom_ref_freq_hz=scen.headroom_ref_freq_hz,
        )
        assert isinstance(sw, Sweep1DResult)
        c_specs = describe_sweep_constraints(
            reqs.spec,
            None,
            enabled_targets=enabled,
            max_blocker_dbm=float(scen.max_blocker_dbm),
            freqs_hz=freqs,
            target_freq_span_hz=t_span,
        )
        slot.last_sweep_result = sw
        slot.last_sweep_constraints = c_specs
        slot.last_sweep_ticket = RunTicket(
            slot_id=slot_id,
            run_token=slot.active_run_token,
            input_key=self.current_input_key(slot),
        )
        slot.last_sweep_axis = (stage_id, field_name)
        slot.last_sweep_objective = objective_metric
        return sw, c_specs

    def is_guided_sweep_current(self, slot_id: str) -> bool:
        slot = self.slots.get(slot_id)
        if slot is None or slot.last_sweep_result is None or slot.last_sweep_ticket is None:
            return False
        t = slot.last_sweep_ticket
        return t.run_token == slot.active_run_token and t.input_key == self.current_input_key(slot)

    def preview_guided_sweep_point(
        self,
        slot_id: str,
        point_idx: int,
    ) -> tuple[dict[str, Any], list[SweepConstraintFinding], ComparisonRecord]:
        """Preview a guided 1D sweep point using ``create_preview`` and return findings + before/after delta."""
        if not self.is_guided_sweep_current(slot_id):
            raise ValueError("Guided sweep is stale; rerun the sweep for the current design before previewing.")
        slot = self.slots[slot_id]
        assert slot.last_sweep_result is not None and slot.last_sweep_axis is not None
        sw = slot.last_sweep_result
        stage_id, field_name = slot.last_sweep_axis
        if not (0 <= point_idx < sw.values.size):
            raise IndexError(f"Sweep point index {point_idx} out of range.")

        new_val = float(sw.values[point_idx])
        stage = next(st for st in slot.doc.chain.stages if st.id == stage_id)
        updated_stage = stage.model_copy(update={field_name: new_val})
        cand_chain = replace_stage_preserving_id(slot.doc.chain, stage_id, updated_stage)

        eval_doc, scen_ov, _forced_grid, suite_ctx = self.build_suite_member_eval_inputs(slot_id)
        reqs = eval_doc.requirements
        enabled = set(reqs.enabled_targets)
        findings = sweep_point_findings(
            sw,
            (point_idx,),
            spec=reqs.spec,
            budget=None,
            enabled_targets=enabled,
            target_freq_span_hz=(float(reqs.spec.f_min_hz), float(reqs.spec.f_max_hz)),
        )

        ref_hz = float(sw.freqs_hz[slot.freq_idx])
        ref_findings = [f for f in findings if math.isclose(f.freq_hz, ref_hz, rel_tol=1e-9, abs_tol=1.0)]
        ref_ok = all(f.passed for f in ref_findings)
        band_failed = [f for f in findings if not f.passed]
        if not enabled:
            status_summary = (
                f"Operating margins only (no governing targets enabled) | "
                f"Ref ({ref_hz / 1e6:g} MHz): {'OK' if ref_ok else 'MARGIN FAIL'} | "
                f"Band: {'OK' if not band_failed else f'{len(band_failed)} margin check(s) failed'}"
            )
        else:
            proxy_note = (
                " · Native-plane proxy (unmapped)"
                if (suite_ctx is not None and not suite_ctx.get("plane_mapped", True))
                else ""
            )
            status_summary = (
                f"Ref ({ref_hz / 1e6:g} MHz): {'PASS' if ref_ok else 'FAIL'} | "
                f"Evaluated band: {'PASS' if not band_failed else f'FAIL ({len(band_failed)} check(s) failed)'}"
                f"{proxy_note}"
            )
        desc = f"{stage_id}.{field_name} = {new_val:g} | {status_summary}"
        preview = self.create_preview(slot_id, f"Sweep {stage_id}.{field_name}={new_val:g}", cand_chain, desc)
        cand_eval_chain = replace_stage_preserving_id(eval_doc.chain, stage_id, updated_stage)
        cand_doc = eval_doc.model_copy(update={"chain": cand_eval_chain, "name": f"{slot.doc.name} (Sweep)"})
        cmp_rec, *_ = compare_common_scenario_with_details(
            eval_doc,
            cand_doc,
            common_scenario=scen_ov or eval_doc.scenario,
            governing_targets=reqs,
            embed_snapshots=False,
        )
        return preview, findings, cmp_rec

    # ------------------------------------------------------------------
    # Typed Lazy Domain Evaluators, Unified Reports, KPIs & Workspace I/O
    # ------------------------------------------------------------------
    def _build_active_lo(self, chain: Chain, audit: AuditSettings) -> LO:
        f_lo = next(
            (m.lo_freq_hz for m in chain.stages if isinstance(m, Mixer) and not m.bypassed),
            float(chain.adc.fs_hz) if chain.adc is not None else 3.0e9,
        )
        return GenericLO(
            "ui_lo_synth",
            freq_hz=float(f_lo),
            power_dbm=13.0,
            f_loop_hz=float(audit.pll_f_loop_khz) * 1e3,
            ping_pong_lo=bool(audit.ping_pong_lo),
        )

    def _attach_lo_to_chain(self, ch: Chain, lo: LO, clock_skew_ps: float) -> Chain:
        mix_done = False
        new_stages = []
        for st in ch.stages:
            if isinstance(st, Mixer) and not st.bypassed and not mix_done:
                new_stages.append(st.model_copy(update={"lo_source": lo}))
                mix_done = True
            else:
                new_stages.append(st)
        adc_upd = (
            ch.adc.model_copy(
                update={
                    "clock_lo": lo,
                    "clock_skew_ps": float(clock_skew_ps),
                }
            )
            if ch.adc is not None
            else None
        )
        return ch.model_copy(update={"stages": new_stages, "adc": adc_upd})

    def _domain_key(self, slot: OpenDesignSlot, domain: str, params: dict[str, Any] | None = None) -> str:
        assert slot.last_record is not None
        return canonical_digest(
            {
                "domain": domain,
                "content_revision": slot.doc.content_revision,
                "eval_id": slot.last_record.full_evaluation_id,
                "params": params or {},
            }
        )

    def is_domain_fresh(
        self,
        slot_id: str,
        domain: Literal[
            "budget",
            "spurs",
            "agc",
            "lpi",
            "cosite",
            "coherence_extras",
            "mc",
            "tornado",
            "rail_rollup",
            "evb_diff",
            "signoff",
        ],
    ) -> bool:
        """Return True if ``domain`` is already cached and current for ``slot_id`` without computing."""
        slot = self.slots.get(slot_id)
        if slot is None or slot.result_stale or slot.last_record is None or slot.last_cascade is None:
            return False
        caches = slot.domain_caches
        doc = slot.doc
        audit = doc.effective_audit_settings
        freqs = slot.last_record.evaluated_grid_hz
        if not freqs:
            return False

        if domain == "budget":
            return caches.is_fresh("budget", self._domain_key(slot, "budget")) and caches.budget is not None
        if domain == "spurs":
            return caches.is_fresh("spurs", self._domain_key(slot, "spurs")) and caches.spurs is not None
        if domain == "agc":
            f_ref = float(freqs[slot.freq_idx])
            key = self._domain_key(slot, "agc", {"f_ref": f_ref, "n_agc": len(doc.agc_states)})
            return caches.is_fresh("agc", key) and caches.agc_tracking is not None
        if domain == "lpi":
            key = self._domain_key(slot, "lpi", {"f_loop": audit.pll_f_loop_khz, "pp": audit.ping_pong_lo, "n_agc": len(doc.agc_states)})
            return caches.is_fresh("lpi", key) and caches.lpi is not None
        if domain == "cosite":
            key = self._domain_key(
                slot,
                "cosite",
                {
                    "prof": audit.cosite_profile_name,
                    "cpl": audit.cosite_coupling_db,
                    "notch": audit.cosite_notch_enabled,
                    "blank": audit.cosite_blanking_enabled,
                    "f_loop": audit.pll_f_loop_khz,
                    "pp": audit.ping_pong_lo,
                },
            )
            return caches.is_fresh("cosite", key) and caches.cosite is not None
        if domain == "coherence_extras":
            f_ref = float(freqs[slot.freq_idx])
            key = self._domain_key(slot, "coherence_extras", {"f_ref": f_ref})
            return caches.is_fresh("coherence_extras", key) and caches.aoa_snr is not None
        if domain == "rail_rollup":
            n_ch = max(1, int(doc.coherence.n_channels))
            return caches.is_fresh("rail_rollup", self._domain_key(slot, "rail_rollup", {"n_ch": n_ch})) and caches.rail_rollup is not None
        if domain == "tornado":
            return caches.is_fresh("tornado", self._domain_key(slot, "tornado", {"metric": audit.reva_target_metric})) and caches.tornado is not None
        if domain == "mc":
            eff_limits = resolve_mc_spec_limits(doc.requirements.spec, None)
            return caches.is_fresh("mc", self._domain_key(slot, "mc", {"trials": audit.mc_trials, "limits": eff_limits})) and caches.mc is not None
        if domain == "evb_diff":
            return caches.is_fresh("evb_diff", self._domain_key(slot, "evb_diff", {"ov": audit.evb_overlay_enabled, "de": audit.evb_deembed_enabled}))
        if domain == "signoff":
            key = self._domain_key(slot, "signoff", {"trials": audit.mc_trials, "metric": audit.reva_target_metric})
            return (
                caches.is_fresh("signoff", key)
                and caches.signoff_compliance is not None
                and all(
                    self.is_domain_fresh(slot_id, dep)  # type: ignore[arg-type]
                    for dep in ("spurs", "lpi", "rail_rollup", "tornado", "mc", "evb_diff")
                )
            )
        return False

    def ensure_domain(
        self,
        slot_id: str,
        domain: Literal[
            "budget",
            "spurs",
            "agc",
            "lpi",
            "cosite",
            "coherence_extras",
            "mc",
            "tornado",
            "rail_rollup",
            "evb_diff",
            "signoff",
        ],
        *,
        force: bool = False,
        evaluate_if_needed: bool = True,
    ) -> SlotDomainCaches:
        """Lazily compute a diagnostic domain into ``slot.domain_caches`` keyed by revision & scenario."""
        slot = self.slots[slot_id]
        if evaluate_if_needed and (slot.last_record is None or slot.result_stale):
            self.evaluate_slot_sync(slot_id)

        caches = slot.domain_caches
        doc = slot.doc
        eval_doc, scen_ov, _, _ = self.build_suite_member_eval_inputs(slot_id)
        record = slot.last_record
        chain = slot.last_resolved_chain
        casc = slot.last_cascade
        coherence = slot.last_coherence
        adc_res = slot.last_adc_res
        rev = doc.content_revision
        expected_rev = eval_doc.content_revision
        if record is None or casc is None or chain is None or slot.result_stale or record.content_revision != expected_rev:
            raise ValueError(slot.last_error or "A current design evaluation is required.")
        freqs = np.asarray(record.evaluated_grid_hz, dtype=float)
        freq_idx = max(0, min(slot.freq_idx, len(freqs) - 1))
        scen = scen_ov or eval_doc.scenario
        audit = doc.effective_audit_settings
        eff_lin = scen.linearity_mode or scen.conservatism.linearity_mode
        cfg_eval = scen.conservatism.model_copy(update={"linearity_mode": eff_lin})
        eff_corners = tuple(float(t) for t in casc.evaluated_temp_corners_c)
        eff_temp = eff_corners[0] if len(eff_corners) == 1 else None
        max_blk = float(scen.max_blocker_dbm)
        try:
            if domain == "budget":
                key = self._domain_key(slot, "budget")
                if not force and caches.is_fresh("budget", key) and caches.budget is not None:
                    return caches
                band = BandSpec(
                    band_id="active",
                    f_low_hz=float(freqs[0]),
                    f_high_hz=float(freqs[-1]),
                    max_blocker_dbm=max_blk,
                    n_points=int(freqs.size),
                )
                has_active_mixer = any(
                    getattr(st, "kind", None) == "mixer" and not getattr(st, "bypassed", False)
                    for st in chain.stages
                )
                caches.budget = compute_budget(
                    eval_doc.requirements.spec,
                    bands=[band],
                    antenna=chain.antenna,
                    adc=chain.adc,
                    max_blocker_dbm=max_blk,
                    check_rf_nyquist=not has_active_mixer,
                )
                caches.keys["budget"] = key
                caches.revisions["budget"] = rev
                caches.errors.pop("budget", None)

            elif domain == "spurs":
                key = self._domain_key(slot, "spurs")
                if not force and caches.is_fresh("spurs", key) and caches.spurs is not None:
                    return caches
                caches.spurs = analyze_spurs(
                    chain,
                    freqs,
                    p_rf_dbm=(
                        doc.requirements.spec.mixer_spur_input_dbm
                        if doc.requirements.spec.mixer_spur_input_dbm is not None else max_blk
                    ),
                    temp_c=eff_temp,
                    blocker_tone=audit.mixer_spur_blocker,
                    conservatism=cfg_eval,
                )
                caches.keys["spurs"] = key
                caches.revisions["spurs"] = rev
                caches.errors.pop("spurs", None)

            elif domain == "agc":
                f_ref = float(freqs[freq_idx])
                key = self._domain_key(slot, "agc", {"f_ref": f_ref, "n_agc": len(doc.agc_states)})
                if not force and caches.is_fresh("agc", key) and caches.agc_tracking is not None:
                    return caches
                dsa_ids = [s.id for s in chain.stages if isinstance(s, DSA) and not s.bypassed]
                agc_states = list(doc.agc_states) or [
                    AGCState(name="high_gain", dsa_attenuations_db={sid: 0.0 for sid in dsa_ids}),
                    AGCState(name="mid_atten", dsa_attenuations_db={sid: 12.0 for sid in dsa_ids}),
                    AGCState(name="high_atten", dsa_attenuations_db={sid: 24.0 for sid in dsa_ids}),
                ]
                p_grid = np.linspace(-100.0, 10.0, 23)
                caches.agc_tracking = evaluate_agc_sweep(
                    chain, f_ref, p_grid, agc_states, agc_dynamics="tracking", temp_c=eff_temp
                )
                caches.agc_frozen = evaluate_agc_sweep(
                    chain, f_ref, p_grid, agc_states, agc_dynamics="dwell_frozen", temp_c=eff_temp
                )
                caches.keys["agc"] = key
                caches.revisions["agc"] = rev
                caches.errors.pop("agc", None)

            elif domain == "lpi":
                key = self._domain_key(slot, "lpi", {"f_loop": audit.pll_f_loop_khz, "pp": audit.ping_pong_lo, "n_agc": len(doc.agc_states)})
                if not force and caches.is_fresh("lpi", key) and caches.lpi is not None:
                    return caches
                lo_curr = self._build_active_lo(chain, audit)
                caches.active_lo = lo_curr
                skew_ps = float(max(doc.coherence.per_channel_clock_skew_ps) if doc.coherence.per_channel_clock_skew_ps else 0.0)
                chain_with_lo = self._attach_lo_to_chain(chain, lo_curr, skew_ps)
                dsa_ids = [s.id for s in chain.stages if isinstance(s, DSA) and not s.bypassed]
                agc_states = list(doc.agc_states) or [
                    AGCState(name="high_gain", dsa_attenuations_db={sid: 0.0 for sid in dsa_ids}),
                    AGCState(name="mid_atten", dsa_attenuations_db={sid: 12.0 for sid in dsa_ids}),
                    AGCState(name="high_atten", dsa_attenuations_db={sid: 24.0 for sid in dsa_ids}),
                ]
                caches.lpi = evaluate_lpi_audit(
                    chain_with_lo,
                    agc_states=agc_states,
                    pcb_isolation_floor_db=doc.requirements.spec.lpi_pcb_isolation_floor_db,
                    max_lpi_dbm=doc.requirements.spec.max_lpi_dbm,
                    freqs_rf_hz=freqs,
                    temp_c=eff_temp,
                    conservatism=cfg_eval,
                )
                caches.keys["lpi"] = key
                caches.revisions["lpi"] = rev
                caches.errors.pop("lpi", None)

            elif domain == "cosite":
                from corede.designs.presets.cosite_coherence import get_cosite_profiles

                key = self._domain_key(
                    slot,
                    "cosite",
                    {
                        "prof": audit.cosite_profile_name,
                        "cpl": audit.cosite_coupling_db,
                        "notch": audit.cosite_notch_enabled,
                        "blank": audit.cosite_blanking_enabled,
                        "f_loop": audit.pll_f_loop_khz,
                        "pp": audit.ping_pong_lo,
                    },
                )
                if not force and caches.is_fresh("cosite", key) and caches.cosite is not None:
                    return caches
                lo_curr = self._build_active_lo(chain, audit)
                caches.active_lo = lo_curr
                skew_ps = float(max(doc.coherence.per_channel_clock_skew_ps) if doc.coherence.per_channel_clock_skew_ps else 0.0)
                chain_with_lo = self._attach_lo_to_chain(chain, lo_curr, skew_ps)
                profs = get_cosite_profiles()
                base_prof = profs.get(audit.cosite_profile_name) or next(iter(profs.values()))
                prof = base_prof.model_copy(
                    update={
                        "cosite_coupling_db": float(audit.cosite_coupling_db),
                        "notch_state": base_prof.notch_state.model_copy(update={"enabled": bool(audit.cosite_notch_enabled)}),
                        "blanking_state": base_prof.blanking_state.model_copy(update={"enabled": bool(audit.cosite_blanking_enabled)}),
                    }
                )
                caches.cosite = evaluate_cosite(
                    chain_with_lo,
                    prof,
                    freqs,
                    temp_c=eff_temp,
                    conservatism=cfg_eval,
                )
                caches.pll_trade = sweep_pll_loop_bw(
                    chain_with_lo,
                    prof,
                    freqs,
                    np.geomspace(20e3, 1.5e6, 9),
                    lo_template=lo_curr,
                    target_scan_rate_thz_s=1.0,
                    ping_pong_lo=audit.ping_pong_lo,
                )
                caches.keys["cosite"] = key
                caches.revisions["cosite"] = rev
                caches.errors.pop("cosite", None)

            elif domain == "coherence_extras":
                f_ref = float(freqs[freq_idx])
                key = self._domain_key(slot, "coherence_extras", {"f_ref": f_ref})
                if not force and caches.is_fresh("coherence_extras", key) and caches.aoa_snr is not None:
                    return caches
                lo_curr = self._build_active_lo(chain, audit)
                caches.active_lo = lo_curr
                n_ch = int(doc.coherence.n_channels)
                arr = doc.coherence.to_channel_array(chain, array_id=f"{doc.design_id}_array")
                if arr.lo1_tree is not None or arr.lo2_tree is not None or arr.adc_clk_tree is not None:
                    arr = arr.model_copy(
                        update={
                            "lo1_tree": _resize_lo_tree(arr.lo1_tree, n_ch, source=lo_curr),
                            "lo2_tree": _resize_lo_tree(arr.lo2_tree, n_ch),
                            "adc_clk_tree": _resize_lo_tree(arr.adc_clk_tree, n_ch),
                        }
                    )
                caches.channel_array = arr
                coh_corners = (
                    tuple(float(t) for t in coherence.evaluated_temp_corners_c)
                    if coherence is not None
                    else eff_corners
                )
                coh_temp = float(coh_corners[0]) if len(coh_corners) == 1 else float(max(coh_corners))
                caches.aoa_snr = sweep_aoa_vs_snr(arr, f_ref, temp_c=coh_temp)
                caches.scan_budget = evaluate_scan_budget(chain, lo_source=lo_curr, target_scan_rate_thz_s=1.0)
                caches.tdoa_budget = evaluate_tdoa_budget(
                    arr, freqs, signal_power_dbm=float(doc.coherence.signal_power_dbm)
                )
                caches.keys["coherence_extras"] = key
                caches.revisions["coherence_extras"] = rev
                caches.errors.pop("coherence_extras", None)

            elif domain == "rail_rollup":
                n_ch = max(1, int(doc.coherence.n_channels))
                key = self._domain_key(slot, "rail_rollup", {"n_ch": n_ch})
                if not force and caches.is_fresh("rail_rollup", key) and caches.rail_rollup is not None:
                    return caches
                caches.rail_rollup = compute_supply_rail_rollup(chain, channel_multiplier=n_ch)
                caches.keys["rail_rollup"] = key
                caches.revisions["rail_rollup"] = rev
                caches.errors.pop("rail_rollup", None)

            elif domain == "tornado":
                key = self._domain_key(slot, "tornado", {"metric": audit.reva_target_metric})
                if not force and caches.is_fresh("tornado", key) and caches.tornado is not None:
                    return caches
                caches.tornado = run_oat_tornado(
                    chain,
                    freqs,
                    target_metric=audit.reva_target_metric,
                    conservatism=cfg_eval,
                    temp_c=eff_temp,
                )
                caches.keys["tornado"] = key
                caches.revisions["tornado"] = rev
                caches.errors.pop("tornado", None)

            elif domain == "mc":
                eff_limits = resolve_mc_spec_limits(doc.requirements.spec, None)
                key = self._domain_key(slot, "mc", {"trials": audit.mc_trials, "limits": eff_limits})
                if not force and caches.is_fresh("mc", key) and caches.mc is not None:
                    return caches
                caches.mc = run_monte_carlo(
                    chain,
                    freqs,
                    n_trials=int(audit.mc_trials),
                    conservatism=cfg_eval,
                    temp_corners=eff_corners,
                    spec_limits=eff_limits or None,
                    use_fidelity_defaults=True,
                    include_samples=True,
                    max_blocker_dbm=max_blk,
                )
                caches.keys["mc"] = key
                caches.revisions["mc"] = rev
                caches.errors.pop("mc", None)

            elif domain == "evb_diff":
                key = self._domain_key(
                    slot,
                    "evb_diff",
                    {"ov": audit.evb_overlay_enabled, "de": audit.evb_deembed_enabled},
                )
                if not force and caches.is_fresh("evb_diff", key):
                    return caches
                evb_yaml = _PKG_ROOT / "parts/evb/lna_wb_2_18g_evb.yaml"
                thru_s2p = _PKG_ROOT / "parts/evb/evb_2x_thru.s2p"
                caches.evb_span_notice = None
                if audit.evb_overlay_enabled and evb_yaml.exists():
                    first_lna = next((s.id for s in chain.stages if isinstance(s, LNA) and not s.bypassed), None)
                    caches.evb_overlay_target_stage_id = first_lna
                    if first_lna is not None:
                        if float(np.min(freqs)) < 2.0e9 or float(np.max(freqs)) > 18.0e9:
                            caches.evb_span_notice = (
                                "Sample EVB overlay (2–18 GHz demo LNA) extends outside the active band "
                                f"({float(np.min(freqs))/1e6:.1f}–{float(np.max(freqs))/1e6:.1f} MHz); "
                                "out-of-band frequencies are extrapolated (comparison demo only)."
                            )
                        thru_map = {first_lna: thru_s2p} if (audit.evb_deembed_enabled and thru_s2p.exists()) else None
                        ov_chain = apply_evb_overlays(chain, {first_lna: evb_yaml}, deembed_thru_map=thru_map)
                        caches.evb_diff = diff_before_after_evb(
                            chain,
                            ov_chain,
                            freqs,
                            before_label="Active Chain (Unmodified)",
                            after_label=f"Synthetic Demo EVB Overlay on '{first_lna}'",
                            conservatism=cfg_eval,
                            temp_c=eff_temp,
                            max_blocker_dbm=max_blk,
                        )
                    else:
                        caches.evb_diff = None
                else:
                    caches.evb_overlay_target_stage_id = None
                    caches.evb_diff = None
                caches.keys["evb_diff"] = key
                caches.revisions["evb_diff"] = rev
                caches.errors.pop("evb_diff", None)

            elif domain == "signoff":
                for dep in ("spurs", "lpi", "rail_rollup", "tornado", "mc", "evb_diff"):
                    self.ensure_domain(slot_id, dep, force=force, evaluate_if_needed=False)  # type: ignore[arg-type]
                    if not self.is_domain_fresh(slot_id, dep):  # type: ignore[arg-type]
                        raise ValueError(f"{dep}: {caches.errors.get(dep) or 'Audit result is unavailable.'}")
                key = self._domain_key(slot, "signoff", {"trials": audit.mc_trials, "metric": audit.reva_target_metric})
                if not force and caches.is_fresh("signoff", key) and caches.signoff_compliance is not None:
                    return caches
                eval_doc_so, _, _, _ = self.build_suite_member_eval_inputs(slot_id)
                eff_reqs_so = eval_doc_so.requirements
                caches.signoff_compliance = evaluate_compliance(
                    chain,
                    freqs,
                    spec=eff_reqs_so.spec,
                    cascade_result=casc,
                    mc_result=caches.mc,
                    rail_rollup=caches.rail_rollup,
                    spur_result=caches.spurs,
                    lpi_result=caches.lpi,
                    conservatism=cfg_eval,
                    temp_c=eff_temp,
                    max_blocker_dbm=max_blk,
                    enabled_targets=set(eff_reqs_so.enabled_targets),
                    target_temp_scopes_c=eff_reqs_so.target_temp_scopes_c or None,
                    coherence_result=coherence,
                    rf_delay_phase_limit_deg=eff_reqs_so.max_rf_delay_phase_deg,
                    rf_delay_rtbw_hz=eff_reqs_so.rf_delay_rtbw_hz,
                    adc_interface=adc_res,
                    min_adc_headroom_db=eff_reqs_so.min_adc_headroom_db,
                    require_evidenced_for_unqualified_pass=(slot.eval_mode == "guided"),
                    include_diagnostics=True,
                )
                caches.keys["signoff"] = key
                caches.revisions["signoff"] = rev
                caches.errors.pop("signoff", None)

        except Exception as exc:
            caches.errors[domain] = str(exc)
        return caches

    def aggregated_warnings(self, slot_id: str) -> list[tuple[str, AuditWarning]]:
        """Return deduplicated warnings strictly from the current slot revision (zero stale leak)."""
        slot = self.slots[slot_id]
        eval_doc, _, _, _ = self.build_suite_member_eval_inputs(slot_id)
        expected_rev = eval_doc.content_revision
        caches = slot.domain_caches
        tagged: list[tuple[str, AuditWarning]] = []
        if slot.last_record is not None and not slot.result_stale and slot.last_record.content_revision == expected_rev:
            for w in slot.last_record.warnings:
                tagged.append(("Core", w))
            # Include all frequency-plan warnings/errors and low image rejection for parity with Suite Evaluate
            if slot.last_cascade is not None and slot.last_cascade.freqs_rf_hz.size > 0:
                try:
                    fp_sum = compute_frequency_plan_summary(
                        eval_doc.chain,
                        slot.last_cascade.freqs_rf_hz,
                        rtbw_hz=float(eval_doc.chain.rtbw_hz),
                    )
                    for issue in fp_sum.get("issues", []):
                        if not isinstance(issue, dict):
                            continue
                        icode = str(issue.get("code") or "FREQUENCY_PLAN_ISSUE")
                        isev_raw = str(issue.get("severity") or "warning").lower()
                        if isev_raw == "info":
                            continue
                        isev = WarningSeverity.CRITICAL if isev_raw in ("error", "critical") else WarningSeverity.WARNING
                        tagged.append(
                            (
                                "Frequency Plan",
                                AuditWarning(
                                    code=icode,
                                    severity=isev,
                                    stage_id=issue.get("stage_id"),
                                    freq_hz=float(issue["freq_hz"]) if issue.get("freq_hz") is not None else None,
                                    message=str(issue.get("message") or ""),
                                ),
                            )
                        )
                except Exception:
                    pass
                if any(isinstance(st, Mixer) and not st.bypassed for st in eval_doc.chain.stages):
                    try:
                        from corede.engine.spurs import analyze_spurs

                        sr_obj = caches.spurs if (caches.spurs is not None and self.is_domain_fresh(slot_id, "spurs")) else None
                        if sr_obj is None:
                            freqs_arr = slot.last_cascade.freqs_rf_hz
                            p_idx = np.unique(np.linspace(0, freqs_arr.size - 1, min(11, freqs_arr.size), dtype=int))
                            eff_scen_w = self.effective_scenario(slot_id)
                            sr_obj = analyze_spurs(eval_doc.chain, freqs_arr[p_idx], p_rf_dbm=float(eff_scen_w.max_blocker_dbm))
                        finite_im = sr_obj.image_rejection_db[np.isfinite(sr_obj.image_rejection_db)]
                        if finite_im.size > 0:
                            min_im = float(np.min(finite_im))
                            if min_im < 40.0:
                                min_idx = int(np.nanargmin(sr_obj.image_rejection_db))
                                f_w = float(sr_obj.freqs_rf_hz[min_idx])
                                tagged.append(
                                    (
                                        "Spurs & Image",
                                        AuditWarning(
                                            code="LOW_IMAGE_REJECTION",
                                            severity=WarningSeverity.CRITICAL if min_im < 30.0 else WarningSeverity.WARNING,
                                            stage_id=next(
                                                (st.id for st in eval_doc.chain.stages if isinstance(st, Mixer) and not st.bypassed),
                                                None,
                                            ),
                                            freq_hz=f_w,
                                            message=(
                                                f"Low image rejection ({min_im:.1f} dB at {f_w / 1e6:.1f} MHz); "
                                                "image falls inside preselector passband or exceeds mixer IRM."
                                            ),
                                        ),
                                    )
                                )
                    except Exception:
                        pass
        for dom_label, dom_key, obj in (
            ("Budget", "budget", caches.budget),
            ("Spurs", "spurs", caches.spurs),
            ("LPI", "lpi", caches.lpi),
            ("Co-Site", "cosite", caches.cosite),
            ("Monte Carlo", "mc", caches.mc),
            ("Sign-Off", "signoff", caches.signoff_compliance),
        ):
            if obj is not None and self.is_domain_fresh(slot_id, dom_key):  # type: ignore[arg-type]
                for w in getattr(obj, "warnings", ()):
                    tagged.append((dom_label, w))
        seen: set[tuple[str, str | None, str]] = set()
        out: list[tuple[str, AuditWarning]] = []
        for src, w in tagged:
            sig = (w.code, w.stage_id, w.message)
            if sig not in seen:
                seen.add(sig)
                out.append((src, w))
        return out

    def tunable_level_stage_options(self, slot_id: str) -> dict[str, str]:
        """Return tunable stage IDs -> parameter names for Gain Leveler & Synthesis."""
        chain = self.slots[slot_id].doc.chain
        opts: dict[str, str] = {}
        for s in chain.stages:
            if s.bypassed:
                continue
            fields = {f[0] for f in eligible_sweep_fields(s)}
            if isinstance(s, DSA):
                opts[s.id] = "attenuation_db"
            elif isinstance(s, LNA) and "gain_delta_db" in fields:
                opts[s.id] = "gain_delta_db"
            elif isinstance(s, LNA) and "gain_db" in fields:
                opts[s.id] = "gain_db"
        return opts

    def compute_slot_kpi_summary(self, slot: OpenDesignSlot) -> dict[str, Any]:
        """Return Spot (@ f_ref) and Band-Worst (Worst @ f_lim, T_lim) KPIs (zero physics math)."""
        if slot.last_record is None or slot.last_cascade is None:
            return {"available": False}
        rec = slot.last_record
        casc = slot.last_cascade
        freqs = rec.evaluated_grid_hz
        if not freqs:
            return {"available": False}
        idx = max(0, min(slot.freq_idx, len(freqs) - 1))
        f_ref_mhz = freqs[idx] / 1e6
        has_osc = bool(np.any(casc.oscillation_hazard_mask))

        def _spot_and_worst(
            arr: np.ndarray,
            mode: Literal["max", "min"],
            unit: str,
            wc_key: str | None = None,
        ) -> dict[str, Any]:
            if has_osc or not np.all(np.isfinite(arr)):
                return {"spot": "INVALID", "worst": "INVALID", "f_lim_mhz": None, "t_lim_c": None}
            spot_v = float(arr[idx])
            w_idx = int(np.argmax(arr) if mode == "max" else np.argmin(arr))
            w_v = float(arr[w_idx])
            f_lim = float(freqs[w_idx]) / 1e6
            t_lim: float | None = None
            if wc_key and casc.worst_corner_temp_c and wc_key in casc.worst_corner_temp_c:
                t_arr = casc.worst_corner_temp_c[wc_key]
                if len(t_arr) > w_idx:
                    t_lim = float(t_arr[w_idx])
            elif len(casc.evaluated_temp_corners_c) == 1:
                t_lim = float(casc.evaluated_temp_corners_c[0])
            return {
                "spot": f"{spot_v:.2f} {unit}",
                "worst": f"{w_v:.2f} {unit}",
                "f_lim_mhz": f_lim,
                "t_lim_c": t_lim,
            }

        hr_m = rec.metrics.get("ADC_CLIPPING_HEADROOM")
        hr_val = hr_m.values[0] if (hr_m and hr_m.values and hr_m.values[0] is not None) else None
        hr_lim_t = (
            hr_m.metadata.get("limiting_temp_c")
            if (hr_m and isinstance(hr_m.metadata, dict) and hr_m.metadata.get("limiting_temp_c") is not None)
            else (hr_m.evaluated_temps_c[0] if (hr_m and hr_m.evaluated_temps_c) else None)
        )
        dc_w = float((slot.last_resolved_chain or slot.doc.chain).total_dc_power_w())
        n_ch = max(1, int(slot.doc.coherence.n_channels))
        dc_total_w = dc_w * n_ch
        out: dict[str, Any] = {
            "available": True,
            "f_ref_mhz": f_ref_mhz,
            "G_T": _spot_and_worst(casc.g_t_tot_db, "min", "dB", "G_T"),
            "NF_IEEE": _spot_and_worst(casc.nf_ieee_db, "max", "dB", "NF_IEEE"),
            "MDS": _spot_and_worst(casc.mds_rbw_dbm, "max", "dBm", "NF_IEEE"),
            "SFDR3": _spot_and_worst(casc.sfdr3_thermal_db, "min", "dB", "SFDR3"),
            "ADC_HR": {
                "spot": f"{hr_val:+.2f} dB" if hr_val is not None else "N/A",
                "worst": f"{hr_val:+.2f} dB" if hr_val is not None else "N/A",
                "f_lim_mhz": hr_m.freqs_hz[0] / 1e6 if (hr_m and hr_m.freqs_hz) else None,
                "t_lim_c": hr_lim_t,
            },
            "DC_W": {
                "spot": f"{dc_w:.2f} W/ch" if n_ch > 1 else f"{dc_w:.2f} W",
                "worst": f"{dc_total_w:.2f} W",
                "n_channels": n_ch,
                "dc_per_ch_w": dc_w,
                "dc_total_w": dc_total_w,
            },
        }
        if casc.mds_elint_dbm is not None:
            out["ELINT_MDS"] = _spot_and_worst(casc.mds_elint_dbm, "max", "dBm", "NF_IEEE")
        return out

    def build_slot_report_html(
        self,
        slot_id: str,
        *,
        ensure_signoff: bool = False,
    ) -> tuple[str, str]:
        """Single unified PDR/CDR HTML report generator for any OpenDesignSlot."""
        slot = self.slots[slot_id]
        if slot.last_record is None or slot.result_stale:
            self.evaluate_slot_sync(slot_id)
        if slot.last_record is None or slot.last_cascade is None or slot.result_stale:
            raise ValueError(slot.last_error or "Cannot generate PDR/CDR report: active design has no valid evaluation.")
        if ensure_signoff:
            caches = self.ensure_domain(slot_id, "signoff")
            if not self.is_domain_fresh(slot_id, "signoff"):
                raise ValueError(caches.errors.get("signoff") or "Sign-off audits are unavailable.")

        rec = slot.last_record
        base_chain = slot.last_resolved_chain or slot.doc.chain
        rep_chain = base_chain
        is_agc_shifted = False
        if slot.doc.scenario.blocker_eval_mode == "agc_mitigated" and slot.doc.agc_states:
            s_name = slot.doc.sensitivity_state_name or slot.doc.agc_states[0].name
            s_obj = next((st for st in slot.doc.agc_states if st.name == s_name), slot.doc.agc_states[0])
            rep_chain = apply_agc_state(base_chain, s_obj)
            is_agc_shifted = True
        rep_freqs = np.asarray(rec.evaluated_grid_hz, dtype=float)
        caches = slot.domain_caches

        def _fresh(dom: str, val: Any) -> Any:
            return val if (not is_agc_shifted and self.is_domain_fresh(slot_id, dom)) else None  # type: ignore[arg-type]

        eval_doc_rep, scen_ov_rep, _, _ = self.build_suite_member_eval_inputs(slot_id)
        eff_scen_rep = scen_ov_rep or eval_doc_rep.scenario
        eff_lin = eff_scen_rep.linearity_mode or eff_scen_rep.conservatism.linearity_mode
        cfg_eval = eff_scen_rep.conservatism.model_copy(update={"linearity_mode": eff_lin})

        html_doc = generate_pdr_cdr_report(
            rep_chain,
            rep_freqs,
            spec=eval_doc_rep.requirements.spec,
            conservatism=cfg_eval,
            temp_c=eff_scen_rep.temp_c,
            temp_corners_c=eff_scen_rep.temp_corners_c,
            linearity_mode=eff_lin,
            p_avail_s_dbm=eff_scen_rep.effective_p_avail_s_dbm,
            cascade_result=slot.last_cascade,
            budget_result=_fresh("budget", caches.budget),
            mc_result=_fresh("mc", caches.mc),
            tornado_result=_fresh("tornado", caches.tornado),
            rail_rollup=_fresh("rail_rollup", caches.rail_rollup),
            evb_diff=_fresh("evb_diff", caches.evb_diff),
            spur_result=_fresh("spurs", caches.spurs),
            lpi_result=_fresh("lpi", caches.lpi),
            cosite_result=_fresh("cosite", caches.cosite),
            coherence_result=slot.last_coherence,
            channel_array=_fresh("coherence_extras", caches.channel_array),
            adc_interface=slot.last_adc_res,
            ladder_corner_c=slot.doc.reference_view.ladder_corner_c,
            allow_alternate_phase3_scenarios=True,
            max_blocker_dbm=float(eff_scen_rep.max_blocker_dbm),
            ref_freq_idx=slot.freq_idx,
            shared_record=rec,
            enabled_targets=eval_doc_rep.requirements.enabled_targets,
            compliance_result=_fresh("signoff", caches.signoff_compliance),
        )
        fname = safe_filename(slot.doc.name, f"_{rec.full_short_id}_pdr_cdr_report.html")
        return html_doc, fname

    def save_slot_to_workspace(
        self,
        slot_id: str,
        ws_io: WorkspaceDirManager,
        *,
        filename: str | None = None,
    ) -> tuple[Path, list[str]]:
        """Atomically save a slot's DesignDocument inside ``ws_io`` and clear ``is_dirty``."""
        slot = self.slots[slot_id]
        revision = slot.doc.content_revision
        raw_json, fname, unresolved = self._prepare_slot_save(slot)
        rel = filename or slot.workspace_rel_path or fname
        target = ws_io.resolve_safe_path(rel)
        relative_path = target.relative_to(ws_io.root).as_posix()
        other = self.find_open_workspace_design(relative_path)
        if other is not None and other.slot_id != slot_id:
            raise FileExistsError(f"Another receiver editor owns '{relative_path}'.")
        expected = slot.workspace_file_digest if slot.workspace_rel_path == relative_path else None
        written = ws_io.atomic_write_text(
            relative_path, raw_json, replace_existing=expected is not None, expected_digest=expected,
        )
        slot.saved_revision = revision
        slot.workspace_file_digest = workspace_text_digest(raw_json)
        slot.workspace_rel_path = written.relative_to(ws_io.root).as_posix()
        slot.source_filename = written.name
        return written, unresolved

    def save_comparison_to_workspace(
        self,
        ws_io: WorkspaceDirManager,
        *,
        filename: str | None = None,
    ) -> Path:
        """Atomically save the active ComparisonRecord inside ``ws_io``."""
        j_txt, _c_txt, base = self.export_active_comparison()
        rel = filename or f"{base}.comparison.json"
        return ws_io.atomic_write_text(rel, j_txt)

    def run_sweep_2d(
        self,
        slot_id: str,
        axis_x: tuple[str, str],
        vals_x: Sequence[float] | np.ndarray,
        axis_y: tuple[str, str],
        vals_y: Sequence[float] | np.ndarray,
        *,
        request_key: str,
    ) -> Sweep2DResult:
        """Run 2D Pareto sweep on the active slot and cache into ``SlotDomainCaches``."""
        slot = self.slots[slot_id]
        self.ensure_domain(slot_id, "budget")
        assert slot.last_record is not None and slot.last_resolved_chain is not None
        eval_doc, scen_ov, _forced_grid, _suite_ctx = self.build_suite_member_eval_inputs(slot_id)
        scen = scen_ov or eval_doc.scenario
        reqs = eval_doc.requirements
        eff_lin = scen.linearity_mode or scen.conservatism.linearity_mode
        cfg_eval = scen.conservatism.model_copy(update={"linearity_mode": eff_lin})
        t_single = (
            float(scen.temp_corners_c[0])
            if (scen.temp_corners_c is not None and len(scen.temp_corners_c) > 0)
            else scen.temp_c
        )
        sw2 = sweep_2d(
            slot.last_resolved_chain,
            axis_x,
            vals_x,
            axis_y,
            vals_y,
            np.asarray(slot.last_record.evaluated_grid_hz, dtype=float),
            max_blocker_dbm=float(scen.max_blocker_dbm),
            linearity_mode=eff_lin,
            temp_c=t_single,
            spec=reqs.spec,
            budget=slot.domain_caches.budget,
            conservatism=cfg_eval,
            enabled_targets=set(reqs.enabled_targets),
        )
        slot.domain_caches.sweep_2d = sw2
        slot.domain_caches.sweep_2d_request_key = request_key
        slot.domain_caches.revisions["sweep_2d"] = slot.doc.content_revision
        return sw2

    def is_sweep_2d_current(self, slot_id: str, request_key: str) -> bool:
        slot = self.slots.get(slot_id)
        if slot is None or slot.domain_caches.sweep_2d is None:
            return False
        return (
            slot.domain_caches.revisions.get("sweep_2d") == slot.doc.content_revision
            and slot.domain_caches.sweep_2d_request_key == request_key
        )

    # ------------------------------------------------------------------
    # SystemSuite Lifecycle, Off-Loop Preparation, and Combined Member Undo
    # ------------------------------------------------------------------
    @property
    def active_suite_slot(self) -> OpenSuiteSlot | None:
        if self.active_suite_slot_id is None:
            return None
        return self.suite_slots.get(self.active_suite_slot_id)

    def current_suite_input_key(self, slot: OpenSuiteSlot) -> str:
        return compute_authoring_checkpoint(slot.suite)

    def find_open_workspace_suite(self, relative_path: str) -> OpenSuiteSlot | None:
        return next((slot for slot in self.suite_slots.values() if slot.workspace_rel_path == relative_path), None)

    def find_open_workspace_design(self, relative_path: str) -> OpenDesignSlot | None:
        return next((slot for slot in self.slots.values() if slot.workspace_rel_path == relative_path), None)

    def open_suite(
        self,
        suite: SystemSuite,
        *,
        saved_checkpoint: str | None = None,
        source_filename: str | None = None,
        workspace_rel_path: str | None = None,
        evaluate: bool = False,
        precomputed_record: SuiteEvaluationRecord | None = None,
        last_error: str | None = None,
    ) -> OpenSuiteSlot:
        slot_id = f"suite_{uuid.uuid4().hex[:8]}"
        first_case = suite.brief.cases[0].case_id if suite.brief.cases else None
        first_svc = next(
            (s.service_id for s in suite.brief.services if first_case is None or s.case_id == first_case),
            suite.brief.services[0].service_id if suite.brief.services else None,
        )
        slot = OpenSuiteSlot(
            slot_id=slot_id,
            suite=suite,
            saved_checkpoint=saved_checkpoint,
            source_filename=source_filename,
            workspace_rel_path=workspace_rel_path,
            active_case_id=first_case,
            active_service_id=first_svc,
            last_record=precomputed_record,
            last_error=last_error,
            result_stale=(precomputed_record is None),
            baseline_member_chains={
                d.definition_id: d.design.chain.model_copy(deep=True) for d in suite.designs
            },
        )
        self.suite_slots[slot_id] = slot
        self.active_suite_slot_id = slot_id
        if evaluate and precomputed_record is None:
            self.evaluate_suite_slot_sync(slot_id)
        return slot

    def switch_suite_slot(self, slot_id: str) -> OpenSuiteSlot:
        if slot_id not in self.suite_slots:
            raise KeyError(f"Suite slot '{slot_id}' is not open.")
        self.active_suite_slot_id = slot_id
        return self.suite_slots[slot_id]

    def close_suite_slot(self, slot_id: str) -> None:
        sl = self.suite_slots.get(slot_id)
        if sl is None:
            return
        if sl.drilled_member_slot_id and sl.drilled_member_slot_id in self.slots:
            self.close_slot(sl.drilled_member_slot_id)
        del self.suite_slots[slot_id]
        if self.active_suite_slot_id == slot_id:
            self.active_suite_slot_id = next(iter(self.suite_slots), None)

    def mark_suite_stale(self, slot_id: str) -> None:
        sl = self.suite_slots.get(slot_id)
        if sl is None:
            return
        sl.active_run_token += 1
        sl.active_evaluation = None
        sl.result_stale = True

    def begin_suite_evaluation(self, slot_id: str) -> SuiteRunTicket:
        sl = self.suite_slots[slot_id]
        sl.active_run_token += 1
        ticket = SuiteRunTicket(
            slot_id=slot_id,
            run_token=sl.active_run_token,
            input_key=self.current_suite_input_key(sl),
        )
        sl.active_evaluation = ticket
        sl.result_stale = True
        sl.last_error = None
        return ticket

    def commit_suite_evaluation(
        self,
        ticket: SuiteRunTicket,
        record: SuiteEvaluationRecord | None,
        *,
        error: str | None = None,
    ) -> bool:
        sl = self.suite_slots.get(ticket.slot_id)
        if sl is None or sl.active_evaluation is not ticket:
            return False
        if ticket.run_token != sl.active_run_token or ticket.input_key != self.current_suite_input_key(sl):
            return False
        sl.active_evaluation = None
        if error is not None or record is None:
            sl.last_error = error or "Suite evaluation failed."
            sl.result_stale = True
            return True
        sl.last_record = record
        sl.last_error = None
        sl.result_stale = False
        return True

    def evaluate_suite_slot_sync(self, slot_id: str) -> SuiteEvaluationRecord | None:
        ticket = self.begin_suite_evaluation(slot_id)
        try:
            rec = evaluate_suite(self.suite_slots[slot_id].suite)
            self.commit_suite_evaluation(ticket, rec)
            return rec
        except Exception as exc:
            self.commit_suite_evaluation(ticket, None, error=str(exc))
            return None

    def update_suite(
        self,
        slot_id: str,
        updater: Callable[[SystemSuite], SystemSuite],
        *,
        remember_undo: bool = True,
    ) -> OpenSuiteSlot:
        sl = self.suite_slots[slot_id]
        next_suite = updater(sl.suite)
        if remember_undo:
            sl.undo_stack.append(sl.suite)
            if len(sl.undo_stack) > UNDO_HISTORY_LIMIT:
                sl.undo_stack = sl.undo_stack[-UNDO_HISTORY_LIMIT:]
            sl.redo_stack.clear()
        sl.suite = next_suite
        self.mark_suite_stale(slot_id)
        self._sync_drilled_member_from_suite(sl)
        if sl.drilled_member_slot_id and sl.drilled_member_slot_id in self.slots:
            m_slot = self.slots[sl.drilled_member_slot_id]
            if m_slot.use_suite_context:
                self.mark_stale(m_slot.slot_id)
        return sl

    def _sync_drilled_member_from_suite(self, sl: OpenSuiteSlot) -> None:
        if sl.drilled_member_slot_id and sl.drilled_definition_id:
            m_slot = self.slots.get(sl.drilled_member_slot_id)
            d_obj = next((d for d in sl.suite.designs if d.definition_id == sl.drilled_definition_id), None)
            if m_slot is not None and d_obj is not None:
                m_slot.doc = d_obj.design
                m_slot.undo_stack.clear()
                m_slot.redo_stack.clear()
                if m_slot.selected_stage_id is not None:
                    valid_ids = set()
                    if d_obj.design.chain.antenna is not None:
                        valid_ids.add(d_obj.design.chain.antenna.id)
                    for st in d_obj.design.chain.stages:
                        valid_ids.add(st.id)
                    if d_obj.design.chain.adc is not None:
                        valid_ids.add(d_obj.design.chain.adc.id)
                    if m_slot.selected_stage_id not in valid_ids:
                        m_slot.selected_stage_id = None
                previous = m_slot.suite_drill_context or {}
                same_scope = (previous.get("case_id"), previous.get("service_id")) == (sl.active_case_id, sl.active_service_id)
                m_slot.suite_drill_context = self._build_drill_context(
                    sl, sl.drilled_definition_id,
                    instance_id=previous.get("selected_instance_id") if same_scope else None,
                    interface_id=previous.get("selected_interface_id") if same_scope else None,
                    condition_id=previous.get("condition_id") if same_scope else None,
                    target_freq_hz=previous.get("target_freq_hz") if same_scope else None,
                    target_temp_c=previous.get("target_temp_c") if same_scope else None,
                )
                self.mark_stale(m_slot.slot_id)

    def authoritative_suite_for_context(self, active_workspace: str) -> OpenSuiteSlot | None:
        """Return the authoritative OpenSuiteSlot for undo/save when in suite or drilled member context."""
        if active_workspace in ("suite", "suite_brief", "suite_system", "suite_receivers", "suite_evaluate", "suite_review"):
            return self.active_suite_slot
        sl = self.active_slot
        if sl is not None and sl.parent_suite_slot_id and sl.parent_suite_slot_id in self.suite_slots:
            return self.suite_slots[sl.parent_suite_slot_id]
        return None

    def can_undo_context(self, active_workspace: str) -> bool:
        s_slot = self.authoritative_suite_for_context(active_workspace)
        if s_slot is not None:
            return bool(s_slot.undo_stack)
        sl = self.active_slot
        return bool(sl and sl.undo_stack)

    def can_redo_context(self, active_workspace: str) -> bool:
        s_slot = self.authoritative_suite_for_context(active_workspace)
        if s_slot is not None:
            return bool(s_slot.redo_stack)
        sl = self.active_slot
        return bool(sl and sl.redo_stack)

    def undo_context(self, active_workspace: str) -> tuple[bool, str | None, str | None]:
        """Undo in the authoritative suite or standalone slot. Returns (changed, suite_slot_id, design_slot_id)."""
        s_slot = self.authoritative_suite_for_context(active_workspace)
        if s_slot is not None:
            changed = self.undo_suite(s_slot.slot_id)
            return changed, (s_slot.slot_id if changed else None), s_slot.drilled_member_slot_id
        sl = self.active_slot
        if sl is None:
            return False, None, None
        changed = self.undo(sl.slot_id)
        return changed, None, (sl.slot_id if changed else None)

    def redo_context(self, active_workspace: str) -> tuple[bool, str | None, str | None]:
        """Redo in the authoritative suite or standalone slot. Returns (changed, suite_slot_id, design_slot_id)."""
        s_slot = self.authoritative_suite_for_context(active_workspace)
        if s_slot is not None:
            changed = self.redo_suite(s_slot.slot_id)
            return changed, (s_slot.slot_id if changed else None), s_slot.drilled_member_slot_id
        sl = self.active_slot
        if sl is None:
            return False, None, None
        changed = self.redo(sl.slot_id)
        return changed, None, (sl.slot_id if changed else None)

    def undo_suite(self, slot_id: str) -> bool:
        sl = self.suite_slots[slot_id]
        if not sl.undo_stack:
            return False
        sl.redo_stack.append(sl.suite)
        sl.suite = sl.undo_stack.pop()
        self.mark_suite_stale(slot_id)
        self._sync_drilled_member_from_suite(sl)
        return True

    def redo_suite(self, slot_id: str) -> bool:
        sl = self.suite_slots[slot_id]
        if not sl.redo_stack:
            return False
        sl.undo_stack.append(sl.suite)
        sl.suite = sl.redo_stack.pop()
        self.mark_suite_stale(slot_id)
        self._sync_drilled_member_from_suite(sl)
        return True

    def affected_instances_for_definition(self, suite_slot_id: str, definition_id: str) -> list[ReceiverInstance]:
        sl = self.suite_slots[suite_slot_id]
        return [i for i in sl.suite.instances if i.definition_id == definition_id]

    def edit_suite_member_definition(
        self,
        suite_slot_id: str,
        definition_id: str,
        updater: Callable[[DesignDocument], DesignDocument],
        *,
        repair_attachments: Mapping[str, InternalAttachment] | None = None,
        unresolved_reason: str = "Referenced stage was removed in member editor.",
        remember_undo: bool = True,
    ) -> OpenSuiteSlot:
        """Atomically edit an embedded definition and repair/mark affected interface attachments."""
        def _apply(suite: SystemSuite) -> SystemSuite:
            defs = list(suite.designs)
            d_idx = next((i for i, d in enumerate(defs) if d.definition_id == definition_id), None)
            if d_idx is None:
                raise KeyError(f"Definition '{definition_id}' not found in suite.")
            next_doc = updater(defs[d_idx].design)
            topo_errs = validate_chain_topology(next_doc.chain)
            if topo_errs:
                raise ValueError(" ".join(topo_errs))
            defs[d_idx] = defs[d_idx].model_copy(update={"design": next_doc})

            # Collect remaining stage IDs in next_doc
            stage_ids: set[str] = set()
            if next_doc.chain.antenna is not None:
                stage_ids.add(next_doc.chain.antenna.id)
            for st in next_doc.chain.stages:
                stage_ids.add(st.id)
                if isinstance(st, SwitchedBank):
                    for br in st.branches:
                        for sub in br.stages:
                            stage_ids.add(sub.id)
            if next_doc.chain.adc is not None:
                stage_ids.add(next_doc.chain.adc.id)

            affected_inst_ids = {i.instance_id for i in suite.instances if i.definition_id == definition_id}
            new_ifaces: list[SystemInterface] = []
            for iface in suite.interfaces:
                if (
                    iface.internal_attachment is not None
                    and iface.internal_attachment.instance_id in affected_inst_ids
                    and iface.internal_attachment.stage_id not in stage_ids
                ):
                    if repair_attachments and iface.interface_id in repair_attachments:
                        new_ifaces.append(
                            iface.model_copy(
                                update={
                                    "internal_attachment": repair_attachments[iface.interface_id],
                                    "unresolved_attachment": None,
                                }
                            )
                        )
                    else:
                        att = iface.internal_attachment
                        new_ifaces.append(
                            iface.model_copy(
                                update={
                                    "internal_attachment": None,
                                    "unresolved_attachment": UnresolvedAttachment(
                                        instance_id=att.instance_id,
                                        prior_stage_id=att.stage_id,
                                        prior_port=att.port,
                                        reason=unresolved_reason,
                                    ),
                                }
                            )
                        )
                else:
                    new_ifaces.append(iface)

            return suite.model_copy(update={"designs": defs, "interfaces": new_ifaces})

        return self.update_suite(suite_slot_id, _apply, remember_undo=remember_undo)

    def clone_definition_and_reassign_instance(
        self,
        suite_slot_id: str,
        instance_id: str,
        *,
        new_definition_id: str | None = None,
    ) -> OpenSuiteSlot:
        """Create an independent copy of an instance's definition and reassign that instance."""
        def _apply(suite: SystemSuite) -> SystemSuite:
            inst_idx = next((i for i, inst in enumerate(suite.instances) if inst.instance_id == instance_id), None)
            if inst_idx is None:
                raise KeyError(f"Unknown instance_id '{instance_id}'.")
            inst = suite.instances[inst_idx]
            src_def = next(d for d in suite.designs if d.definition_id == inst.definition_id)
            new_id = new_definition_id or f"{src_def.definition_id}_{uuid.uuid4().hex[:6]}"
            cloned_def = ReceiverDefinition(
                definition_id=new_id,
                label=f"{src_def.label} ({inst.label})",
                design=fork_design(src_def.design, new_name=f"{src_def.design.name} ({inst.label})"),
                native_input_plane_label=src_def.native_input_plane_label,
            )
            new_insts = list(suite.instances)
            new_insts[inst_idx] = inst.model_copy(update={"definition_id": new_id})
            return suite.model_copy(update={"designs": [*suite.designs, cloned_def], "instances": new_insts})

        return self.update_suite(suite_slot_id, _apply, remember_undo=True)

    def _build_drill_context(
        self,
        s_slot: OpenSuiteSlot,
        definition_id: str,
        *,
        case_id: str | None = None,
        service_id: str | None = None,
        instance_id: str | None = None,
        interface_id: str | None = None,
        condition_id: str | None = None,
        target_freq_hz: float | None = None,
        target_temp_c: float | None = None,
    ) -> dict[str, Any]:
        suite = s_slot.suite
        def_obj = next((d for d in suite.designs if d.definition_id == definition_id), None)
        insts = [i for i in suite.instances if i.definition_id == definition_id]
        inst_ids = {i.instance_id for i in insts}
        eff_case_id = case_id or s_slot.active_case_id
        active_case = next(
            (c for c in suite.brief.cases if c.case_id == eff_case_id),
            suite.brief.cases[0] if suite.brief.cases else None,
        )
        svcs = [
            s
            for s in suite.brief.services
            if (active_case is None or s.case_id == active_case.case_id)
            and any(a.service_id == s.service_id and a.instance_id in inst_ids for a in suite.allocations)
        ]
        if not svcs and active_case is not None:
            svcs = [s for s in suite.brief.services if s.case_id == active_case.case_id]
        eff_svc_id = service_id or s_slot.active_service_id
        active_svc = next((s for s in svcs if s.service_id == eff_svc_id), svcs[0] if svcs else None)
        sel_inst = next((i for i in insts if i.instance_id == instance_id), insts[0] if insts else None)
        req_plane_id = active_svc.required_plane_id if active_svc is not None else None
        native_plane_id = sel_inst.native_plane_id if sel_inst is not None else None
        plane_labels = {plane.plane_id: plane.label for plane in suite.brief.physical_planes}
        ifaces_by_id = {x.interface_id: x for x in suite.interfaces}
        selected_iface = ifaces_by_id.get(interface_id) if interface_id else None
        plane_mapped = False
        has_allocation = False
        if sel_inst is not None and active_svc is not None:
            allocs_for_inst = [
                allocation
                for allocation in suite.allocations
                if allocation.service_id == active_svc.service_id and allocation.instance_id == sel_inst.instance_id
            ]
            has_allocation = bool(allocs_for_inst)
            if interface_id:
                plane_mapped = bool(
                    selected_iface and selected_iface.direct_plane_correspondence.get(sel_inst.native_plane_id) == req_plane_id
                )
            elif allocs_for_inst:
                plane_mapped = any(
                    iface.direct_plane_correspondence.get(sel_inst.native_plane_id) == req_plane_id
                    for allocation in allocs_for_inst
                    if (iface := ifaces_by_id.get(allocation.interface_id)) is not None
                )
            else:
                # Fallback to instance's direct interfaces when receiver is not yet allocated on the active service
                plane_mapped = any(
                    ifc.direct_plane_correspondence.get(sel_inst.native_plane_id) == req_plane_id
                    for ifc in suite.interfaces
                    if ifc.target_instance_id == sel_inst.instance_id
                )
        planes = sorted({s.required_plane_id for s in svcs}) or sorted({i.native_plane_id for i in insts})
        eff_conds = []
        if s_slot.last_record is not None:
            for k, v in s_slot.last_record.effective_member_inputs.items():
                if any(k.endswith(f":{iid}") for iid in inst_ids):
                    eff_conds.append(v)
        condition = next((item for item in active_case.conditions if item.condition_id == condition_id), None) if active_case else None
        return {
            "suite_name": suite.name,
            "suite_run_id": s_slot.last_record.suite_run_id if s_slot.last_record is not None else None,
            "definition_id": definition_id,
            "definition_label": def_obj.label if def_obj is not None else definition_id,
            "affected_instances": [i.instance_id for i in insts],
            "selected_instance_id": sel_inst.instance_id if sel_inst is not None else None,
            "selected_instance_label": sel_inst.label if sel_inst is not None else None,
            "selected_interface_id": interface_id,
            "selected_interface_label": selected_iface.label if selected_iface else interface_id,
            "case_id": active_case.case_id if active_case else None,
            "case_label": active_case.label if active_case else None,
            "case_role": active_case.role if active_case else None,
            "service_id": active_svc.service_id if active_svc else None,
            "service_label": active_svc.label if active_svc else None,
            "condition_id": condition_id,
            "condition_label": condition.label if condition else condition_id,
            "temp_corners_c": list(active_case.sampled_temp_corners_c) if active_case else [],
            "required_plane_id": req_plane_id,
            "required_plane_label": plane_labels.get(req_plane_id, req_plane_id),
            "native_plane_id": native_plane_id,
            "native_plane_label": plane_labels.get(native_plane_id, native_plane_id),
            "plane_mapped": plane_mapped,
            "has_allocation": has_allocation,
            "planes": planes,
            "target_freq_hz": target_freq_hz,
            "target_temp_c": target_temp_c,
            "services": [
                {
                    "service_id": s.service_id,
                    "label": s.label,
                    "rbw_hz": s.rbw_hz,
                    "rtbw_hz": s.rtbw_hz,
                    "ref_snr_db": s.ref_snr_db,
                    "linearity_mode": s.linearity_mode,
                    "required_plane_id": s.required_plane_id,
                }
                for s in svcs
            ],
            "effective_member_inputs": eff_conds,
        }

    def drill_into_suite_member(
        self,
        suite_slot_id: str,
        definition_id: str,
        *,
        case_id: str | None = None,
        service_id: str | None = None,
        instance_id: str | None = None,
        interface_id: str | None = None,
        stage_id: str | None = None,
        condition_id: str | None = None,
        target_freq_hz: float | None = None,
        target_temp_c: float | None = None,
        evaluate: bool = False,
    ) -> OpenDesignSlot:
        """Open an embedded ReceiverDefinition in the 5-tab member workbench linked to the suite."""
        s_slot = self.suite_slots[suite_slot_id]
        def_obj = next((d for d in s_slot.suite.designs if d.definition_id == definition_id), None)
        if def_obj is None:
            raise KeyError(f"Unknown definition_id '{definition_id}'.")
        if case_id is not None:
            s_slot.active_case_id = case_id
        if service_id is not None:
            s_slot.active_service_id = service_id
        drill_ctx = self._build_drill_context(
            s_slot,
            definition_id,
            case_id=case_id,
            service_id=service_id,
            instance_id=instance_id,
            interface_id=interface_id,
            condition_id=condition_id,
            target_freq_hz=target_freq_hz,
            target_temp_c=target_temp_c,
        )
        valid_stage = None
        if stage_id is not None:
            all_ids = {st.id for st in def_obj.design.chain.stages}
            if def_obj.design.chain.antenna is not None:
                all_ids.add(def_obj.design.chain.antenna.id)
            if def_obj.design.chain.adc is not None:
                all_ids.add(def_obj.design.chain.adc.id)
            if stage_id in all_ids:
                valid_stage = stage_id

        if definition_id not in s_slot.baseline_member_chains:
            s_slot.baseline_member_chains[definition_id] = def_obj.design.chain.model_copy(deep=True)
        member_baseline = s_slot.baseline_member_chains[definition_id]

        reuse_grid = False
        if s_slot.drilled_member_slot_id and s_slot.drilled_member_slot_id in self.slots:
            m_slot = self.slots[s_slot.drilled_member_slot_id]
            reuse_grid = (
                m_slot.parent_definition_id == definition_id and not m_slot.result_stale
                and m_slot.doc.content_revision == def_obj.design.content_revision
            )
            m_slot.doc = def_obj.design
            m_slot.undo_stack.clear()
            m_slot.redo_stack.clear()
            m_slot.selected_stage_id = valid_stage
            m_slot.parent_definition_id = definition_id
            m_slot.parent_suite_slot_id = suite_slot_id
            m_slot.suite_drill_context = drill_ctx
            m_slot.source_preset_chain = None
            m_slot.source_preset_name = None
            m_slot.pinned_baseline_chain = member_baseline
            self.mark_stale(m_slot.slot_id)
            self.active_slot_id = m_slot.slot_id
        else:
            m_slot = self.open_document(
                def_obj.design,
                saved_revision=def_obj.design.content_revision,
                source_origin="file",
                evaluate=False,
            )
            m_slot.selected_stage_id = valid_stage
            m_slot.parent_suite_slot_id = suite_slot_id
            m_slot.parent_definition_id = definition_id
            m_slot.suite_drill_context = drill_ctx
            m_slot.pinned_baseline_chain = member_baseline
            s_slot.drilled_member_slot_id = m_slot.slot_id
        s_slot.drilled_definition_id = definition_id
        if evaluate:
            self.evaluate_slot_sync(m_slot.slot_id)
        if evaluate or reuse_grid:
            self._slice_member_to_suite_coordinate(m_slot)
        return m_slot

    @staticmethod
    def _slice_member_to_suite_coordinate(slot: OpenDesignSlot, *, freq_idx: int | None = None) -> None:
        context = slot.suite_drill_context
        record = slot.last_record
        if not context or context.get("target_freq_hz") is None or not record or not record.evaluated_grid_hz:
            return
        target = float(context["target_freq_hz"])
        grid = record.evaluated_grid_hz
        index = min(range(len(grid)), key=lambda i: abs(grid[i] - target)) if freq_idx is None else min(freq_idx, len(grid) - 1)
        context["sliced_freq_idx"] = index
        context["sliced_freq_hz"] = grid[index]
        context["exact_freq_match"] = grid[index] == target

    def create_new_suite(self, suite: SystemSuite, *, evaluate: bool = True) -> OpenSuiteSlot:
        """Create and open a new SystemSuite draft in the session."""
        return self.open_suite(suite, saved_checkpoint=None, evaluate=evaluate)

    def set_suite_active_context(
        self,
        slot_id: str,
        *,
        case_id: str | None = None,
        service_id: str | None = None,
    ) -> OpenSuiteSlot:
        """Update selected case/service context on an OpenSuiteSlot and refresh linked drill context."""
        sl = self.suite_slots[slot_id]
        if case_id is not None:
            sl.active_case_id = case_id
            if service_id is None:
                sl.active_service_id = next(
                    (s.service_id for s in sl.suite.brief.services if s.case_id == case_id),
                    None,
                )
        if service_id is not None:
            service = next((svc for svc in sl.suite.brief.services if svc.service_id == service_id), None)
            if service is not None:
                sl.active_case_id = service.case_id
                sl.active_service_id = service_id
        self._sync_drilled_member_from_suite(sl)
        if sl.drilled_member_slot_id and sl.drilled_member_slot_id in self.slots:
            m_slot = self.slots[sl.drilled_member_slot_id]
            if m_slot.use_suite_context:
                self.mark_stale(m_slot.slot_id)
        return sl

    def import_design_into_suite_slot(
        self,
        suite_slot_id: str,
        source: Path | str,
        *,
        definition_id: str,
        label: str | None = None,
        workspace_root: Path | str | None = None,
        source_dir: Path | str | None = None,
        create_instance: bool = True,
        instance_id: str | None = None,
        native_plane_id: str | None = None,
        direct_map_to_plane_id: str | None = None,
    ) -> OpenSuiteSlot:
        """Import a .corede.json file/text into a suite slot as an embedded definition (+ optional instance/interface)."""
        def_obj, unres = import_design_into_suite(
            source,
            definition_id=definition_id,
            label=label,
            workspace_root=workspace_root,
            source_dir=source_dir,
        )

        def _apply(suite: SystemSuite) -> SystemSuite:
            new_designs = [*suite.designs, def_obj]
            new_unres = [*suite.unresolved_assets, *unres]
            new_insts = list(suite.instances)
            new_ifaces = list(suite.interfaces)
            if create_instance:
                iid = instance_id or f"inst_{definition_id}"
                n_plane = native_plane_id or (
                    suite.brief.physical_planes[0].plane_id if suite.brief.physical_planes else "p_native"
                )
                new_insts.append(
                    ReceiverInstance(
                        instance_id=iid,
                        definition_id=definition_id,
                        label=label or def_obj.label,
                        native_plane_id=n_plane,
                    )
                )
                ifid = f"if_{iid}"
                corr = {n_plane: direct_map_to_plane_id} if direct_map_to_plane_id else {}
                new_ifaces.append(
                    SystemInterface(
                        interface_id=ifid,
                        label=f"{iid} RF Input",
                        target_instance_id=iid,
                        direct_plane_correspondence=corr,
                    )
                )
            return suite.model_copy(
                update={
                    "designs": new_designs,
                    "unresolved_assets": new_unres,
                    "instances": new_insts,
                    "interfaces": new_ifaces,
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def embed_design_slot_into_suite(
        self,
        suite_slot_id: str,
        design_slot_id: str,
        *,
        definition_id: str,
        label: str | None = None,
        create_instance: bool = True,
        instance_id: str | None = None,
        native_plane_id: str | None = None,
        direct_map_to_plane_id: str | None = None,
    ) -> OpenSuiteSlot:
        """Embed a deep copy of an open DesignDocument slot into an open SystemSuite."""
        d_slot = self.slots[design_slot_id]
        doc_copy = d_slot.doc.model_copy(deep=True)
        def_obj = ReceiverDefinition(
            definition_id=definition_id,
            label=label or doc_copy.name,
            design=doc_copy,
        )

        def _apply(suite: SystemSuite) -> SystemSuite:
            new_insts = list(suite.instances)
            new_ifaces = list(suite.interfaces)
            if create_instance:
                iid = instance_id or f"inst_{definition_id}"
                n_plane = native_plane_id or (
                    suite.brief.physical_planes[0].plane_id if suite.brief.physical_planes else "p_native"
                )
                new_insts.append(
                    ReceiverInstance(
                        instance_id=iid,
                        definition_id=definition_id,
                        label=label or def_obj.label,
                        native_plane_id=n_plane,
                    )
                )
                corr = {n_plane: direct_map_to_plane_id} if direct_map_to_plane_id else {}
                new_ifaces.append(
                    SystemInterface(
                        interface_id=f"if_{iid}",
                        label=f"{iid} RF Input",
                        target_instance_id=iid,
                        direct_plane_correspondence=corr,
                    )
                )
            return suite.model_copy(
                update={
                    "designs": [*suite.designs, def_obj],
                    "instances": new_insts,
                    "interfaces": new_ifaces,
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def apply_joint_crossover_move(
        self,
        suite_slot_id: str,
        *,
        service_id: str,
        from_allocation_id: str,
        to_allocation_id: str,
        new_seam_freq_hz: float,
        new_from_priority: int | None = None,
        new_to_priority: int | None = None,
        handoff_id: str | None = None,
    ) -> OpenSuiteSlot:
        """Atomically move both allocations and the handoff in one undo step."""
        suite = self.suite_slots[suite_slot_id].suite
        candidate = self.build_crossover_candidate(
            suite, service_id=service_id, from_allocation_id=from_allocation_id,
            to_allocation_id=to_allocation_id, new_seam_freq_hz=new_seam_freq_hz,
            new_from_priority=new_from_priority, new_to_priority=new_to_priority, handoff_id=handoff_id,
        )
        preview = preview_routing_edit(suite, candidate, service_ids=[service_id])
        if not preview.valid:
            raise ValueError("; ".join(issue.message for issue in preview.blocking_issues))
        return self.update_suite(suite_slot_id, lambda _: candidate)

    @staticmethod
    def build_crossover_candidate(
        suite: SystemSuite,
        *,
        service_id: str,
        from_allocation_id: str,
        to_allocation_id: str,
        new_seam_freq_hz: float,
        new_from_priority: int | None = None,
        new_to_priority: int | None = None,
        handoff_id: str | None = None,
    ) -> SystemSuite:
        """Prepare the same candidate for preview and commit."""
        service_allocations = {a.allocation_id for a in suite.allocations if a.service_id == service_id}
        if from_allocation_id == to_allocation_id or not {from_allocation_id, to_allocation_id} <= service_allocations:
            raise ValueError("Choose two different allocations for this service.")
        seam_hz = float(new_seam_freq_hz)
        new_allocs = []
        for a in suite.allocations:
            if a.allocation_id == from_allocation_id:
                ivs = list(a.eligible_intervals_hz)
                ivs[-1] = FreqIntervalHz(f_min_hz=ivs[-1].f_min_hz, f_max_hz=seam_hz)
                upd: dict[str, Any] = {"eligible_intervals_hz": ivs}
                if new_from_priority is not None:
                    upd["priority"] = int(new_from_priority)
                new_allocs.append(a.model_copy(update=upd))
            elif a.allocation_id == to_allocation_id:
                ivs = list(a.eligible_intervals_hz)
                ivs[0] = FreqIntervalHz(f_min_hz=seam_hz, f_max_hz=ivs[0].f_max_hz)
                upd = {"eligible_intervals_hz": ivs}
                if new_to_priority is not None:
                    upd["priority"] = int(new_to_priority)
                new_allocs.append(a.model_copy(update=upd))
            else:
                new_allocs.append(a)

        new_handoffs = []
        updated_ho = False
        for h in suite.handoffs:
            if (
                (handoff_id is not None and h.handoff_id == handoff_id)
                or (
                    handoff_id is None
                    and h.service_id == service_id
                    and h.from_allocation_id == from_allocation_id
                    and h.to_allocation_id == to_allocation_id
                )
            ):
                new_handoffs.append(h.model_copy(update={"seam_freq_hz": seam_hz}))
                updated_ho = True
            else:
                new_handoffs.append(h)
        if not updated_ho:
            new_handoffs.append(
                Handoff(
                    handoff_id=handoff_id or f"ho_{uuid.uuid4().hex[:8]}",
                    service_id=service_id,
                    seam_freq_hz=seam_hz,
                    from_allocation_id=from_allocation_id,
                    to_allocation_id=to_allocation_id,
                )
            )
        return suite.model_copy(update={"allocations": new_allocs, "handoffs": new_handoffs})

    def upsert_suite_power_entry(
        self,
        suite_slot_id: str,
        entry: ChassisPowerEntry,
        *,
        auto_compute_basis: bool = True,
    ) -> OpenSuiteSlot:
        """Add or update a ChassisPowerEntry, optionally binding its current basis_revision."""
        def _apply(suite: SystemSuite) -> SystemSuite:
            e_eff = entry
            if auto_compute_basis:
                rev = compute_power_basis_revision(
                    suite,
                    boundary_id=entry.boundary_id,
                    config_id=entry.config_id,
                    scope_kind=entry.scope_kind,
                    owner_id=entry.owner_id,
                    covered_owner_ids=entry.covered_owner_ids,
                    condition_ids=entry.condition_ids,
                    case_id=entry.case_id,
                )
                e_eff = entry.model_copy(update={"basis_revision": rev})
            entries = [x for x in suite.verification_inputs.chassis_power_entries if x.entry_id != e_eff.entry_id]
            entries.append(e_eff)
            return suite.model_copy(
                update={
                    "verification_inputs": suite.verification_inputs.model_copy(
                        update={"chassis_power_entries": entries}
                    )
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def stale_unchanged_power_entries(
        self,
        suite_slot_id: str,
        *,
        owner_ids: Sequence[str] | None = None,
        boundary_id: str | None = None,
        case_id: str | None = None,
        condition_id: str | None = None,
    ) -> list[tuple[ChassisPowerEntry, float]]:
        """Return stale owner ChassisPowerEntry objects whose receiver's modeled DC draw is unchanged."""
        s_slot = self.suite_slots[suite_slot_id]
        suite = s_slot.suite
        defs_by_id = {d.definition_id: d for d in suite.designs}
        insts_by_id = {i.instance_id: i for i in suite.instances}
        allowed = set(owner_ids) if owner_ids is not None else None
        out: list[tuple[ChassisPowerEntry, float]] = []
        for entry in suite.verification_inputs.chassis_power_entries:
            if entry.scope_kind != "owner" or not entry.owner_id:
                continue
            if allowed is not None and entry.owner_id not in allowed:
                continue
            if boundary_id is not None and entry.boundary_id != boundary_id:
                continue
            if case_id is not None and entry.case_id is not None and entry.case_id != case_id:
                continue
            if condition_id is not None and condition_id not in entry.condition_ids:
                continue
            inst = insts_by_id.get(entry.owner_id)
            if inst is None:
                continue
            def_obj = defs_by_id.get(inst.definition_id)
            if def_obj is None:
                continue
            cur_rev = compute_power_basis_revision(
                suite,
                boundary_id=entry.boundary_id,
                config_id=entry.config_id,
                scope_kind=entry.scope_kind,
                owner_id=entry.owner_id,
                covered_owner_ids=entry.covered_owner_ids,
                condition_ids=entry.condition_ids,
                case_id=entry.case_id,
            )
            if entry.basis_revision == cur_rev:
                continue
            ch = def_obj.design.chain
            dc_per_ch = sum(
                float(getattr(st, "dc_power_w", 0.0) or 0.0)
                for st in ch.stages
                if not getattr(st, "bypassed", False)
            ) + (float(getattr(ch.adc, "dc_power_w", 0.0) or 0.0) if ch.adc is not None else 0.0)
            n_ch = max(1, int(getattr(def_obj.design.coherence, "n_channels", 1) or 1))
            modeled_dc = round(dc_per_ch * n_ch, 4)
            stored_nom = entry.power_w if entry.bound_kind == "nominal" else None
            if stored_nom is not None and abs(float(stored_nom) - modeled_dc) <= 0.05:
                out.append((entry, modeled_dc))
        return out

    def reconfirm_unchanged_suite_power_entries(
        self,
        suite_slot_id: str,
        *,
        entry_ids: Sequence[str] | None = None,
        owner_ids: Sequence[str] | None = None,
        boundary_id: str | None = None,
        case_id: str | None = None,
        condition_id: str | None = None,
    ) -> int:
        """Re-bind basis_revision for stale power entries whose owner's modeled DC power is unchanged."""
        candidates = self.stale_unchanged_power_entries(
            suite_slot_id,
            owner_ids=owner_ids,
            boundary_id=boundary_id,
            case_id=case_id,
            condition_id=condition_id,
        )
        allowed_eids = set(entry_ids) if entry_ids is not None else None
        selected = [e for e, _ in candidates if allowed_eids is None or e.entry_id in allowed_eids]
        if not selected:
            return 0
        for entry in selected:
            self.upsert_suite_power_entry(suite_slot_id, entry, auto_compute_basis=True)
        return len(selected)

    def delete_suite_power_entry(self, suite_slot_id: str, entry_id: str) -> OpenSuiteSlot:
        return self.update_suite(
            suite_slot_id,
            lambda s: s.model_copy(
                update={
                    "verification_inputs": s.verification_inputs.model_copy(
                        update={
                            "chassis_power_entries": [
                                x for x in s.verification_inputs.chassis_power_entries if x.entry_id != entry_id
                            ]
                        }
                    )
                }
            ),
        )

    def revalidate_suite_power_entry(self, suite_slot_id: str, entry_id: str, *, note: str) -> OpenSuiteSlot:
        def _apply(suite: SystemSuite) -> SystemSuite:
            out = []
            for x in suite.verification_inputs.chassis_power_entries:
                if x.entry_id == entry_id:
                    rev = compute_power_basis_revision(
                        suite,
                        boundary_id=x.boundary_id,
                        config_id=x.config_id,
                        scope_kind=x.scope_kind,
                        owner_id=x.owner_id,
                        covered_owner_ids=x.covered_owner_ids,
                        condition_ids=x.condition_ids,
                        case_id=x.case_id,
                    )
                    out.append(x.model_copy(update={"basis_revision": rev, "revalidation_note": note}))
                else:
                    out.append(x)
            return suite.model_copy(
                update={
                    "verification_inputs": suite.verification_inputs.model_copy(
                        update={"chassis_power_entries": out}
                    )
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def upsert_suite_window_observation(
        self,
        suite_slot_id: str,
        obs: WindowObservation,
        *,
        auto_compute_basis: bool = True,
    ) -> OpenSuiteSlot:
        def _apply(suite: SystemSuite) -> SystemSuite:
            interface = next((item for item in suite.interfaces if item.interface_id == obs.interface_id), None)
            if interface is None or interface.connected_instances != {obs.instance_id}:
                raise ValueError("Choose a window observation interface connected to the selected receiver.")
            o_eff = obs
            if auto_compute_basis:
                rev = compute_window_basis_revision(
                    suite,
                    instance_id=obs.instance_id,
                    interface_id=obs.interface_id,
                    config_id=obs.config_id,
                    plane_id=obs.plane_id,
                    criterion=obs.criterion,
                    acquisition_setting=obs.acquisition_setting,
                    condition_ids=obs.condition_ids,
                    case_id=obs.case_id,
                )
                o_eff = obs.model_copy(update={"basis_revision": rev})
            items = [x for x in suite.verification_inputs.window_observations if x.observation_id != o_eff.observation_id]
            items.append(o_eff)
            return suite.model_copy(
                update={
                    "verification_inputs": suite.verification_inputs.model_copy(
                        update={"window_observations": items}
                    )
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def delete_suite_window_observation(self, suite_slot_id: str, observation_id: str) -> OpenSuiteSlot:
        return self.update_suite(
            suite_slot_id,
            lambda s: s.model_copy(
                update={
                    "verification_inputs": s.verification_inputs.model_copy(
                        update={
                            "window_observations": [
                                x for x in s.verification_inputs.window_observations if x.observation_id != observation_id
                            ]
                        }
                    )
                }
            ),
        )

    def revalidate_suite_window_observation(self, suite_slot_id: str, observation_id: str, *, note: str) -> OpenSuiteSlot:
        def _apply(suite: SystemSuite) -> SystemSuite:
            out = []
            for x in suite.verification_inputs.window_observations:
                if x.observation_id == observation_id:
                    rev = compute_window_basis_revision(
                        suite,
                        instance_id=x.instance_id,
                        interface_id=x.interface_id,
                        config_id=x.config_id,
                        plane_id=x.plane_id,
                        criterion=x.criterion,
                        acquisition_setting=x.acquisition_setting,
                        condition_ids=x.condition_ids,
                        case_id=x.case_id,
                    )
                    out.append(x.model_copy(update={"basis_revision": rev, "revalidation_note": note}))
                else:
                    out.append(x)
            return suite.model_copy(
                update={
                    "verification_inputs": suite.verification_inputs.model_copy(
                        update={"window_observations": out}
                    )
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def upsert_suite_joint_declaration(
        self,
        suite_slot_id: str,
        decl: JointAcquisitionDeclaration,
        *,
        auto_compute_basis: bool = True,
    ) -> OpenSuiteSlot:
        def _apply(suite: SystemSuite) -> SystemSuite:
            d_eff = decl
            if auto_compute_basis:
                rev = compute_joint_acquisition_basis_revision(
                    suite,
                    case_id=decl.case_id,
                    config_id=decl.config_id,
                    path_pairs=decl.path_pairs,
                    shared_resource_ids=decl.shared_resource_ids,
                    condition_ids=decl.condition_ids,
                )
                d_eff = decl.model_copy(update={"basis_revision": rev})
            items = [
                x for x in suite.verification_inputs.joint_acquisition_declarations if x.declaration_id != d_eff.declaration_id
            ]
            items.append(d_eff)
            return suite.model_copy(
                update={
                    "verification_inputs": suite.verification_inputs.model_copy(
                        update={"joint_acquisition_declarations": items}
                    )
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def delete_suite_joint_declaration(self, suite_slot_id: str, declaration_id: str) -> OpenSuiteSlot:
        return self.update_suite(
            suite_slot_id,
            lambda s: s.model_copy(
                update={
                    "verification_inputs": s.verification_inputs.model_copy(
                        update={
                            "joint_acquisition_declarations": [
                                x
                                for x in s.verification_inputs.joint_acquisition_declarations
                                if x.declaration_id != declaration_id
                            ]
                        }
                    )
                }
            ),
        )

    def revalidate_suite_joint_declaration(self, suite_slot_id: str, declaration_id: str, *, note: str) -> OpenSuiteSlot:
        def _apply(suite: SystemSuite) -> SystemSuite:
            out = []
            for x in suite.verification_inputs.joint_acquisition_declarations:
                if x.declaration_id == declaration_id:
                    rev = compute_joint_acquisition_basis_revision(
                        suite,
                        case_id=x.case_id,
                        config_id=x.config_id,
                        path_pairs=x.path_pairs,
                        shared_resource_ids=x.shared_resource_ids,
                        condition_ids=x.condition_ids,
                    )
                    out.append(x.model_copy(update={"basis_revision": rev, "revalidation_note": note}))
                else:
                    out.append(x)
            return suite.model_copy(
                update={
                    "verification_inputs": suite.verification_inputs.model_copy(
                        update={"joint_acquisition_declarations": out}
                    )
                }
            )

        return self.update_suite(suite_slot_id, _apply)

    def attach_asset_to_suite_slot(
        self,
        suite_slot_id: str,
        definition_id: str,
        stage_id: str,
        field_name: str,
        raw_bytes: bytes,
        filename: str,
        *,
        state_key: str | None = None,
        evidence_origin: str = "unknown",
        source: str | None = None,
        note: str | None = None,
    ) -> OpenSuiteSlot:
        return self.update_suite(
            suite_slot_id,
            lambda s: attach_asset_to_suite_definition(
                s,
                definition_id=definition_id,
                stage_id=stage_id,
                field_name=field_name,
                raw_bytes=raw_bytes,
                filename=filename,
                state_key=state_key,
                evidence_origin=evidence_origin,  # type: ignore[arg-type]
                source=source,
                note=note,
            ),
        )

    def repair_suite_interface_attachment(
        self,
        suite_slot_id: str,
        interface_id: str,
        *,
        instance_id: str,
        stage_id: str,
        port: Literal["in", "out", "lo", "clk", "aux"] = "in",
    ) -> OpenSuiteSlot:
        def _apply(suite: SystemSuite) -> SystemSuite:
            new_ifaces = []
            found = False
            for ifc in suite.interfaces:
                if ifc.interface_id == interface_id:
                    found = True
                    new_ifaces.append(
                        ifc.model_copy(
                            update={
                                "target_instance_id": instance_id,
                                "internal_attachment": InternalAttachment(
                                    instance_id=instance_id,
                                    stage_id=stage_id,
                                    port=port,
                                ),
                                "unresolved_attachment": None,
                            }
                        )
                    )
                else:
                    new_ifaces.append(ifc)
            if not found:
                raise KeyError(f"Unknown interface_id '{interface_id}'.")
            return suite.model_copy(update={"interfaces": new_ifaces})

        return self.update_suite(suite_slot_id, _apply)

    @staticmethod
    def parse_brief_table_rows(raw_text: str) -> list[dict[str, str]]:
        """Parse pasted CSV or TSV specification rows into normalized dicts."""
        txt = raw_text.strip()
        if not txt:
            return []
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        delimiter = "\t" if "\t" in lines[0] else ","
        reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delimiter)
        if not reader.fieldnames:
            return []
        rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {str(k).strip().lower(): (str(v).strip() if v is not None else "") for k, v in row.items() if k}
            if any(cleaned.values()):
                rows.append(cleaned)
        return rows

    def suite_save_filename(self, slot_id: str) -> str:
        slot = self.suite_slots[slot_id]
        fname = slot.source_filename or _safe_suite_filename(slot.suite.name)
        return fname if fname.endswith(".corede-suite.json") else _safe_suite_filename(Path(fname).stem)

    def prepare_suite_save(self, slot_id: str) -> tuple[str, str, str]:
        """Prepare serialized JSON, filename, and exact authoring checkpoint for atomic save."""
        sl = self.suite_slots[slot_id]
        raw_json = serialize_system_suite(sl.suite)
        prepared_checkpoint = compute_authoring_checkpoint(sl.suite)
        return raw_json, self.suite_save_filename(slot_id), prepared_checkpoint

    def mark_suite_saved(
        self,
        slot_id: str,
        prepared_checkpoint: str,
        *,
        filename: str | None = None,
        workspace_rel_path: str | None = None,
    ) -> None:
        sl = self.suite_slots[slot_id]
        sl.saved_checkpoint = prepared_checkpoint
        sl.baseline_member_chains = {
            d.definition_id: d.design.chain.model_copy(deep=True) for d in sl.suite.designs
        }
        if sl.drilled_member_slot_id and sl.drilled_member_slot_id in self.slots and sl.drilled_definition_id in sl.baseline_member_chains:
            self.slots[sl.drilled_member_slot_id].pinned_baseline_chain = sl.baseline_member_chains[sl.drilled_definition_id]
        if filename is not None:
            sl.source_filename = filename
        if workspace_rel_path is not None:
            sl.workspace_rel_path = workspace_rel_path

    def save_suite_to_workspace(
        self,
        slot_id: str,
        ws_io: WorkspaceDirManager,
        *,
        rel_path: str | None = None,
    ) -> Path:
        sl = self.suite_slots[slot_id]
        raw_json, fname, prepared_checkpoint = self.prepare_suite_save(slot_id)
        target_rel = rel_path or sl.workspace_rel_path or fname
        written = ws_io.atomic_write_text(target_rel, raw_json)
        self.mark_suite_saved(
            slot_id,
            prepared_checkpoint,
            filename=written.name,
            workspace_rel_path=str(written.relative_to(ws_io.root).as_posix()),
        )
        return written

    async def save_suite_to_workspace_async(
        self,
        slot_id: str,
        ws_io: WorkspaceDirManager,
        *,
        rel_path: str | None = None,
        writer_fn: Any = None,
        replace_existing: bool = True,
    ) -> Path:
        """Capture prepared snapshot and persist via request-ordered serialized atomic write."""
        sl = self.suite_slots[slot_id]
        raw_json, fname, prepared_checkpoint = self.prepare_suite_save(slot_id)
        target_rel = rel_path or sl.workspace_rel_path or fname
        written = await ws_io.atomic_write_text_serialized(
            target_rel, raw_json, writer_fn=writer_fn, replace_existing=replace_existing,
        )
        if slot_id in self.suite_slots:
            self.mark_suite_saved(
                slot_id,
                prepared_checkpoint,
                filename=written.name,
                workspace_rel_path=str(written.relative_to(ws_io.root).as_posix()),
            )
        return written

    def preview_suite_routing_edit(
        self,
        slot_id: str,
        candidate_suite: SystemSuite,
        *,
        service_ids: Sequence[str] | None = None,
    ) -> RoutingDiffPreview:
        """Preview routing changes and priority ties before committing a suite edit."""
        sl = self.suite_slots[slot_id]
        return preview_routing_edit(sl.suite, candidate_suite, service_ids=service_ids)

    def rename_suite(self, slot_id: str, new_name: str) -> OpenSuiteSlot:
        cleaned = str(new_name).strip()
        if not cleaned:
            raise ValueError("Suite name cannot be empty.")
        return self.update_suite(slot_id, lambda s: s.model_copy(update={"name": cleaned}))

    def suite_save_target_info(
        self,
        slot_id: str,
        ws_io: WorkspaceDirManager,
        *,
        rel_path: str | None = None,
    ) -> tuple[str, bool, bool]:
        """Return the canonical relative path, existence, and whether replacement needs approval."""
        sl = self.suite_slots[slot_id]
        target_rel = rel_path or sl.workspace_rel_path or self.suite_save_filename(slot_id)
        resolved = ws_io.resolve_safe_path(target_rel)
        if resolved.is_dir():
            raise ValueError("Choose a file name, not a directory.")
        relative_path = resolved.relative_to(ws_io.root).as_posix()
        other = self.find_open_workspace_suite(relative_path)
        if other is not None and other.slot_id != slot_id:
            raise ValueError(f"'{relative_path}' is open in another suite editor. Choose a different filename.")
        exists = resolved.exists()
        linked = ws_io.resolve_safe_path(sl.workspace_rel_path) if sl.workspace_rel_path else None
        return relative_path, exists, exists and resolved != linked

    def export_suite_member_copy(self, suite_slot_id: str, definition_id: str) -> tuple[str, str]:
        """Serialize an embedded ReceiverDefinition as a standalone .corede.json copy."""
        sl = self.suite_slots[suite_slot_id]
        def_obj = next((d for d in sl.suite.designs if d.definition_id == definition_id), None)
        if def_obj is None:
            raise KeyError(f"Unknown definition_id '{definition_id}'.")
        raw_json, _ = serialize_design_document(def_obj.design)
        return raw_json, _safe_corede_filename(def_obj.design.name)

    def describe_suite_export_context(self, slot_id: str) -> SuiteExportContext:
        """Compute explicit freshness/stale export context for a suite slot's last_record."""
        sl = self.suite_slots[slot_id]
        cur_cp = compute_authoring_checkpoint(sl.suite)
        if sl.is_evaluating:
            return SuiteExportContext(
                export_state="stale_eval_pending",
                is_stale=True,
                stale_reason="A suite evaluation is currently in flight; this export reflects the previous reviewed snapshot.",
                current_authoring_checkpoint=cur_cp,
                last_eval_error=sl.last_error,
            )
        if sl.last_error and sl.result_stale:
            return SuiteExportContext(
                export_state="stale_eval_failed",
                is_stale=True,
                stale_reason=f"Latest reevaluation failed ({sl.last_error}); this export reflects the previous reviewed snapshot.",
                current_authoring_checkpoint=cur_cp,
                last_eval_error=sl.last_error,
            )
        if sl.last_record is None:
            return SuiteExportContext(
                export_state="stale_edited",
                is_stale=True,
                stale_reason="No evaluated suite record exists.",
                current_authoring_checkpoint=cur_cp,
                last_eval_error=sl.last_error,
            )
        if sl.result_stale or sl.last_record.authoring_checkpoint != cur_cp:
            return SuiteExportContext(
                export_state="stale_edited",
                is_stale=True,
                stale_reason="The suite editor has been modified since this record was evaluated; values and labels reflect the captured snapshot.",
                current_authoring_checkpoint=cur_cp,
                last_eval_error=sl.last_error,
            )
        return SuiteExportContext(
            export_state="fresh",
            is_stale=False,
            stale_reason=None,
            current_authoring_checkpoint=cur_cp,
            last_eval_error=None,
        )

    def build_suite_result_json(self, slot_id: str) -> tuple[str, str]:
        """Serialize the suite slot's last evaluated record with explicit export_context."""
        sl = self.suite_slots[slot_id]
        if sl.last_record is None:
            raise ValueError("No evaluated suite record is available to export.")
        exp_ctx = self.describe_suite_export_context(slot_id)
        json_txt = export_suite_result_json(sl.last_record, export_context=exp_ctx)
        suffix = "_stale.suite-result.json" if exp_ctx.is_stale else ".suite-result.json"
        fname = safe_filename(sl.last_record.suite_name, suffix)
        return json_txt, fname

    def build_suite_report_html(self, slot_id: str) -> tuple[str, str]:
        """Render offline HTML from the suite slot's last evaluated record (with stale notice if dirty/stale)."""
        sl = self.suite_slots[slot_id]
        if sl.last_record is None:
            raise ValueError("No evaluated suite record is available to export.")
        exp_ctx = self.describe_suite_export_context(slot_id)
        stale_msg = exp_ctx.stale_reason if exp_ctx.is_stale else None
        html_doc = generate_suite_report(sl.last_record, stale_notice=stale_msg)
        suffix = "_stale_suite_review.html" if exp_ctx.is_stale else "_suite_review.html"
        fname = safe_filename(sl.last_record.suite_name, suffix)
        return html_doc, fname

    def prepare_open_json_payload(
        self,
        raw_text: str,
        *,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Pure-Python off-loop parser & evaluator for Design, Suite, Comparison, and Legacy files."""
        parsed = parse_strict_json(raw_text)
        if not isinstance(parsed, dict):
            raise ValueError("Uploaded file must contain a JSON object.")

        if parsed.get("format") == "corede.suite_result":
            rec = load_suite_result_json(raw_text)
            return {"kind": "suite_result", "record": rec, "filename": filename}

        if parsed.get("format") == "corede.suite_comparison":
            cmp_rec = load_suite_comparison_json(raw_text)
            return {"kind": "suite_comparison", "comparison": cmp_rec, "filename": filename}

        if parsed.get("format") == "corede.suite_replay":
            bundle = load_suite_replay_json(raw_text)
            return {"kind": "suite_replay", "bundle": bundle, "filename": filename}

        if parsed.get("format") == "corede.suite":
            suite = load_system_suite(raw_text)
            checkpoint = compute_authoring_checkpoint(suite)
            rec: SuiteEvaluationRecord | None = None
            eval_error: str | None = None
            try:
                rec = evaluate_suite(suite)
            except Exception as exc:
                eval_error = str(exc)
            return {
                "kind": "suite",
                "suite": suite,
                "saved_checkpoint": checkpoint,
                "record": rec,
                "eval_error": eval_error,
                "filename": filename,
            }

        if parsed.get("format") == "corede.design":
            doc = load_design_document(raw_text)
            outcome = evaluate_design_with_details(doc, mode="guided")
            return {
                "kind": "design",
                "doc": doc,
                "saved_revision": doc.content_revision,
                "workspace_file_digest": workspace_text_digest(raw_text),
                "outcome": outcome,
                "filename": filename,
            }

        if "record_version" in parsed and "replay_capability" in parsed:
            cmp_rec = load_comparison_json(raw_text)
            rep = replay_comparison(cmp_rec) if cmp_rec.replay_capability == "replayable" else None
            return {"kind": "comparison", "cmp_rec": cmp_rec, "rep": rep, "filename": filename}

        if "result_version" in parsed and "full_evaluation_id" in parsed:
            rec = load_evaluation_json(raw_text)
            return {"kind": "evaluation_result", "record": rec, "filename": filename}

        ec = parsed.get("eval_conditions")
        if isinstance(ec, dict) and "workspace" in ec:
            conv = import_legacy_workspace(raw_text)
            return {"kind": "legacy_workspace", "conversion": conv, "filename": filename}

        if ("stages" in parsed and "name" in parsed) or (
            "chain" in parsed and isinstance(parsed["chain"], dict) and "stages" in parsed["chain"]
        ):
            doc, missing = import_legacy_chain_sidecar(raw_text)
            outcome = evaluate_design_with_details(doc, mode="legacy")
            return {
                "kind": "legacy_sidecar",
                "doc": doc,
                "workspace_file_digest": workspace_text_digest(raw_text),
                "missing_fields": missing,
                "outcome": outcome,
                "filename": filename,
            }

        raise ValueError(
            "Unrecognized JSON format. Supported browser formats: .corede-suite.json, .corede.json, "
            ".suite-result.json, .suite-comparison.json, .suite-replay.json, .comparison.json, .results.json, "
            "or legacy chain/workspace sidecar."
        )

    def commit_prepared_open(
        self,
        prepared: Mapping[str, Any],
        *,
        ws_rel_path: str | None = None,
    ) -> dict[str, Any]:
        """Install a prepared off-loop open payload onto the session state."""
        kind = prepared["kind"]
        filename = prepared.get("filename")

        if kind == "suite_result":
            rec = prepared["record"]
            entry_id = f"sres_{uuid.uuid4().hex[:8]}"
            entry = ImportedSuiteResultEntry(
                entry_id=entry_id,
                label=f"{rec.suite_name} [{rec.suite_run_id[:10]}]",
                filename=filename,
                record=rec,
                inspection_only=True,
            )
            self.imported_suite_results[entry_id] = entry
            self.active_imported_suite_result_id = entry_id
            return {"kind": "suite_result", "entry": entry}

        if kind == "suite_comparison":
            cmp_rec = prepared["comparison"]
            entry_id = f"scmp_{uuid.uuid4().hex[:8]}"
            entry = ImportedSuiteComparisonEntry(
                entry_id=entry_id,
                label=f"{cmp_rec.suite_a_name} vs {cmp_rec.suite_b_name}",
                filename=filename,
                comparison=cmp_rec,
                inspection_only=True,
            )
            self.suite_comparisons[entry_id] = entry
            self.active_suite_comparison_id = entry_id
            return {"kind": "suite_comparison", "entry": entry}

        if kind == "suite_replay":
            bundle = prepared["bundle"]
            entry_id = f"srep_{uuid.uuid4().hex[:8]}"
            entry = ImportedSuiteReplayEntry(
                entry_id=entry_id,
                label=f"Replay: {bundle.expected_comparison.suite_a_name} vs {bundle.expected_comparison.suite_b_name}",
                filename=filename,
                bundle=bundle,
                inspection_only=True,
            )
            self.imported_suite_replays[entry_id] = entry
            self.active_suite_replay_id = entry_id
            return {"kind": "suite_replay", "entry": entry}

        if kind == "suite":
            if ws_rel_path and (existing := self.find_open_workspace_suite(ws_rel_path)) is not None:
                self.switch_suite_slot(existing.slot_id)
                return {"kind": "suite", "slot": existing, "already_open": True}
            sl = self.open_suite(
                prepared["suite"],
                saved_checkpoint=prepared["saved_checkpoint"],
                source_filename=filename,
                workspace_rel_path=ws_rel_path,
                evaluate=False,
                precomputed_record=prepared.get("record"),
                last_error=prepared.get("eval_error"),
            )
            return {"kind": "suite", "slot": sl}

        if kind in ("design", "legacy_sidecar"):
            is_leg = kind == "legacy_sidecar"
            if ws_rel_path and (existing := self.find_open_workspace_design(ws_rel_path)) is not None:
                self.switch_slot(existing.slot_id)
                return {"kind": kind, "slot": existing, "already_open": True}
            slot = self.open_document(
                prepared["doc"],
                saved_revision=None if is_leg else prepared.get("saved_revision"),
                source_filename=filename,
                source_origin="legacy_sidecar" if is_leg else "file",
                workspace_rel_path=ws_rel_path,
                workspace_file_digest=prepared.get("workspace_file_digest") if ws_rel_path else None,
                eval_mode="legacy" if is_leg else "guided",
                legacy_missing_fields=prepared.get("missing_fields", []),
                evaluate=False,
            )
            ticket = self.begin_evaluation(slot.slot_id)
            self.commit_evaluation(ticket, prepared["outcome"])
            return {"kind": kind, "slot": slot, "missing_fields": prepared.get("missing_fields", [])}

        if kind == "comparison":
            cmp_rec = prepared["cmp_rec"]
            rep = prepared["rep"]
            self.compare.mode = cmp_rec.mode
            self.compare.last_details_a = None
            self.compare.last_details_b = None
            self.compare.last_chain_diff = None
            self.compare.last_live_inputs = None
            self.compare.last_error = None
            self.compare.last_comparison = cmp_rec
            self.compare.last_replay = rep
            if rep is not None:
                return {"kind": "comparison_replay", "replay": rep}
            return {"kind": "comparison_inspection", "record": cmp_rec}

        if kind == "evaluation_result":
            rec = prepared["record"]
            entry_id = f"res_{uuid.uuid4().hex[:8]}"
            entry = ImportedResultEntry(
                entry_id=entry_id,
                label=f"{rec.design_name} [{rec.full_short_id}]",
                filename=filename,
                record=rec,
                inspection_only=True,
            )
            self.imported_results[entry_id] = entry
            return {"kind": "evaluation_result", "entry": entry}

        if kind == "legacy_workspace":
            opened = self.open_legacy_workspace_conversion(prepared["conversion"], filename=filename)
            return {"kind": "legacy_workspace", "slots": opened}

        raise ValueError(f"Unsupported prepared open kind '{kind}'.")

    # ------------------------------------------------------------------
    # Phase 3 — In-Suite Receiver Creation, SwitchedBank, Grouping,
    # Coherence Per-Channel/Trees, IF-Plan & Replacement Impact
    # ------------------------------------------------------------------
    def create_receiver_in_suite(
        self,
        suite_slot_id: str,
        *,
        mode: Literal["empty", "starter", "preset", "copy_slot"],
        label: str,
        definition_id: str | None = None,
        preset_name: str | None = None,
        source_slot_id: str | None = None,
        starter_doc: DesignDocument | None = None,
        include_adc: bool = True,
        create_instance: bool = True,
        native_plane_id: str | None = None,
        direct_map_to_plane_id: str | None = None,
        chassis_membership: Literal["included", "excluded", "unresolved"] = "included",
    ) -> tuple[OpenSuiteSlot, str]:
        """Create and embed a new ReceiverDefinition (+ optional instance/interface) inside a SystemSuite."""
        ssl = self.suite_slots[suite_slot_id]
        suite = ssl.suite
        clean_label = label.strip() or "New Receiver"
        existing_def_ids = {d.definition_id for d in suite.designs}
        did = (definition_id or "").strip() or f"def_{uuid.uuid4().hex[:6]}"
        while did in existing_def_ids:
            did = f"def_{uuid.uuid4().hex[:6]}"

        active_svc = next(
            (s for s in suite.brief.services if s.service_id == ssl.active_service_id),
            suite.brief.services[0] if suite.brief.services else None,
        )
        f_lo = min((iv.f_min_hz for iv in active_svc.required_intervals_hz), default=2.0e9) if active_svc else 2.0e9
        f_hi = max((iv.f_max_hz for iv in active_svc.required_intervals_hz), default=4.0e9) if active_svc else 4.0e9
        rtbw_hz = float(active_svc.rtbw_hz or 20e6) if active_svc else 20e6
        rbw_hz = float(active_svc.rbw_hz or 1e3) if active_svc else 1e3
        snr_db = float(active_svc.ref_snr_db if active_svc and active_svc.ref_snr_db is not None else 10.0)

        if mode == "empty":
            adc = create_generic_adc(fs_hz=max(3.0e9, 2.5 * f_hi)) if include_adc else None
            chain = Chain(
                name=clean_label,
                antenna=Antenna(id="ant1", name="RX Input", vswr=1.5),
                stages=[],
                adc=adc,
                rbw_hz=rbw_hz,
                rtbw_hz=rtbw_hz,
                snr_min_db=snr_db,
            )
            doc = DesignDocument(
                name=clean_label,
                chain=chain,
                scenario=EvaluationScenario(
                    f_min_hz=f_lo,
                    f_max_hz=f_hi,
                    rtbw_hz=rtbw_hz,
                    rbw_hz=rbw_hz,
                    snr_min_db=snr_db,
                ),
                requirements=DesignRequirements(
                    spec=RequirementSpec(
                        name=clean_label,
                        f_min_hz=f_lo,
                        f_max_hz=f_hi,
                        rtbw_hz=rtbw_hz,
                        rbw_hz=rbw_hz,
                        ref_snr_db=snr_db,
                    )
                ),
            )
        elif mode == "starter":
            if starter_doc is None:
                raise ValueError("starter_doc is required when mode='starter'.")
            doc = starter_doc.model_copy(update={"name": clean_label})
        elif mode == "preset":
            if not preset_name:
                raise ValueError("preset_name is required when mode='preset'.")
            doc = build_preset_design_document(preset_name, label=clean_label)
        elif mode == "copy_slot":
            if not source_slot_id or source_slot_id not in self.slots:
                raise KeyError("Valid source_slot_id is required when mode='copy_slot'.")
            doc = self.slots[source_slot_id].doc.model_copy(deep=True)
            doc = doc.model_copy(update={"name": clean_label})
        else:
            raise ValueError(f"Unsupported receiver creation mode '{mode}'.")

        artifacts, bindings, unresolved = embed_chain_artifacts(
            doc.chain,
            existing_artifacts=doc.artifacts,
            existing_bindings=doc.evidence_bindings,
        )
        if unresolved:
            raise ValueError(f"Cannot embed unresolved artifacts: {unresolved}")
        embedded_doc = doc.model_copy(update={"artifacts": artifacts, "evidence_bindings": bindings})

        def _upd(s: SystemSuite) -> SystemSuite:
            new_def = ReceiverDefinition(definition_id=did, label=clean_label, design=embedded_doc)
            new_defs = [*s.designs, new_def]
            new_insts = list(s.instances)
            new_ifaces = list(s.interfaces)
            new_planes = list(s.brief.physical_planes)
            new_brief = s.brief
            if create_instance:
                existing_inst_ids = {i.instance_id for i in new_insts}
                iid = f"inst_{did}"
                while iid in existing_inst_ids:
                    iid = f"inst_{uuid.uuid4().hex[:6]}"
                nat_plane = (native_plane_id or "").strip() or f"plane_{did}"
                if not any(p.plane_id == nat_plane for p in new_planes):
                    new_planes.append(PhysicalRFPlane(plane_id=nat_plane, label=f"{clean_label} Native Plane"))
                    new_brief = s.brief.model_copy(update={"physical_planes": new_planes})
                new_insts.append(
                    ReceiverInstance(
                        instance_id=iid,
                        definition_id=did,
                        label=f"{clean_label} Instance",
                        native_plane_id=nat_plane,
                        chassis_membership=chassis_membership,
                    )
                )
                existing_if_ids = {ix.interface_id for ix in new_ifaces}
                ifid = f"if_{did}"
                while ifid in existing_if_ids:
                    ifid = f"if_{uuid.uuid4().hex[:6]}"
                corr = {nat_plane: direct_map_to_plane_id} if direct_map_to_plane_id is not None else {}
                exp_planes = [direct_map_to_plane_id] if direct_map_to_plane_id is not None else [nat_plane]
                new_ifaces.append(
                    SystemInterface(
                        interface_id=ifid,
                        label=f"{clean_label} RF Input",
                        target_instance_id=iid,
                        exposed_plane_ids=exp_planes,
                        direct_plane_correspondence=corr,
                    )
                )
            return s.model_copy(
                update={
                    "brief": new_brief,
                    "designs": new_defs,
                    "instances": new_insts,
                    "interfaces": new_ifaces,
                }
            )

        updated = self.update_suite(suite_slot_id, _upd)
        return updated, did

    def add_custom_stage(
        self,
        slot_id: str,
        new_stage: RFNode,
        *,
        before_id: str | None = None,
        after: bool = False,
        extra_artifacts: Mapping[str, EmbeddedArtifact] | None = None,
        extra_bindings: Sequence[EvidenceBinding] | None = None,
    ) -> tuple[OpenDesignSlot, RFNode]:
        """Insert a custom, COTS, or placeholder RFNode into ``slot_id`` with unique ID allocation."""
        slot = self.slots[slot_id]
        used_across_lineage = {
            st.id
            for sl in self.slots.values()
            if sl.doc.lineage_id == slot.doc.lineage_id
            for st in sl.doc.chain.stages
        }
        if new_stage.id in used_across_lineage or any(s.id == new_stage.id for s in slot.doc.chain.stages):
            new_id = allocate_stage_id(slot.doc.chain, new_stage.kind.lower(), existing_ids=used_across_lineage)
            stage_to_add = new_stage.model_copy(update={"id": new_id})
        else:
            stage_to_add = new_stage

        def _upd(doc: DesignDocument) -> DesignDocument:
            ch = doc.chain
            if before_id is not None and any(s.id == before_id for s in ch.stages):
                next_ch = insert_stage(ch, before_id, stage_to_add, after=after)
            else:
                next_ch = ch.model_copy(update={"stages": [*ch.stages, stage_to_add]})
            arts = dict(doc.artifacts)
            if extra_artifacts:
                arts.update(extra_artifacts)
            bnds = list(doc.evidence_bindings)
            if extra_bindings:
                for b in extra_bindings:
                    bnds.append(b.model_copy(update={"stage_id": stage_to_add.id}))
            arts, bnds, _ = embed_chain_artifacts(next_ch, existing_artifacts=arts, existing_bindings=bnds)
            return doc.model_copy(update={"chain": next_ch, "artifacts": arts, "evidence_bindings": bnds})

        self.update_doc(slot_id, _upd)
        slot.selected_stage_id = stage_to_add.id
        slot.last_selected_stage_id = stage_to_add.id
        return slot, stage_to_add

    def add_cots_catalog_stage(
        self,
        slot_id: str,
        yaml_path: Path | str,
        *,
        before_id: str | None = None,
    ) -> tuple[OpenDesignSlot, RFNode]:
        """Instantiate a packaged COTS YAML part, embed its .s2p artifact, and insert into ``slot_id``."""
        slot = self.slots[slot_id]
        probe = instantiate_cots_part(yaml_path, stage_id="__tmp__")
        new_id = allocate_stage_id(slot.doc.chain, probe.kind.lower())
        node = instantiate_cots_part(yaml_path, stage_id=new_id)
        return self.add_custom_stage(slot_id, node, before_id=before_id)

    def update_receiver_stage_groups(
        self,
        suite_slot_id: str,
        definition_id: str,
        stage_groups: list[StageGroupMeta],
    ) -> OpenSuiteSlot:
        """Update navigational ``stage_groups`` metadata on a suite ReceiverDefinition."""
        def _upd(s: SystemSuite) -> SystemSuite:
            new_defs = [
                d.model_copy(update={"stage_groups": list(stage_groups)})
                if d.definition_id == definition_id
                else d
                for d in s.designs
            ]
            return s.model_copy(update={"designs": new_defs})

        return self.update_suite(suite_slot_id, _upd)

    def duplicate_stage_section(
        self,
        slot_id: str,
        stage_ids: Sequence[str],
        *,
        group_label: str = "Copied Section",
    ) -> tuple[OpenDesignSlot, list[str]]:
        """Duplicate selected stages with fresh unique IDs, preserving flat solver topology."""
        slot = self.slots[slot_id]
        target_set = set(stage_ids)
        src_stages = [st for st in slot.doc.chain.stages if st.id in target_set]
        if not src_stages:
            raise ValueError("No matching stages to duplicate.")

        existing_ids: set[str] = {st.id for st in slot.doc.chain.stages}
        for st in slot.doc.chain.stages:
            if isinstance(st, SwitchedBank):
                existing_ids.update(sub.id for br in st.branches for sub in br.stages)

        cloned_stages: list[RFNode] = []
        new_ids: list[str] = []
        for st in src_stages:
            nid = allocate_stage_id(slot.doc.chain, st.kind.lower(), existing_ids=existing_ids)
            existing_ids.add(nid)
            new_ids.append(nid)
            if isinstance(st, SwitchedBank):
                new_branches = []
                for br in st.branches:
                    new_subs = []
                    for sub in br.stages:
                        sub_id = allocate_stage_id(slot.doc.chain, sub.kind.lower(), existing_ids=existing_ids)
                        existing_ids.add(sub_id)
                        new_subs.append(sub.model_copy(update={"id": sub_id}))
                    new_branches.append(br.model_copy(update={"stages": new_subs}))
                cloned_stages.append(st.model_copy(update={"id": nid, "branches": new_branches}))
            else:
                cloned_stages.append(st.model_copy(update={"id": nid}))

        last_src_id = src_stages[-1].id

        def _upd(doc: DesignDocument) -> DesignDocument:
            out_stages: list[RFNode] = []
            for st in doc.chain.stages:
                out_stages.append(st)
                if st.id == last_src_id:
                    out_stages.extend(cloned_stages)
            return doc.model_copy(update={"chain": doc.chain.model_copy(update={"stages": out_stages})})

        self.update_doc(slot_id, _upd)

        if slot.parent_suite_slot_id and slot.parent_definition_id and slot.parent_suite_slot_id in self.suite_slots:
            ssl = self.suite_slots[slot.parent_suite_slot_id]
            d_obj = next((d for d in ssl.suite.designs if d.definition_id == slot.parent_definition_id), None)
            if d_obj is not None:
                groups = list(d_obj.stage_groups)
                groups.append(
                    StageGroupMeta(
                        group_id=f"grp_{uuid.uuid4().hex[:6]}",
                        label=group_label,
                        stage_ids=new_ids,
                        collapsed_default=False,
                    )
                )
                self.update_receiver_stage_groups(ssl.slot_id, d_obj.definition_id, groups)

        return slot, new_ids

    def update_switched_bank(
        self,
        slot_id: str,
        bank_id: str,
        updater: Callable[[SwitchedBank], SwitchedBank],
    ) -> OpenDesignSlot:
        """Apply a structural/parameter edit to a SwitchedBank in one undoable transaction."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            st = next((s for s in doc.chain.stages if s.id == bank_id), None)
            if not isinstance(st, SwitchedBank):
                raise KeyError(f"SwitchedBank '{bank_id}' not found.")
            new_bank = updater(st)
            return doc.model_copy(update={"chain": replace_stage_preserving_id(doc.chain, bank_id, new_bank)})

        return self.update_doc(slot_id, _upd)

    def add_stage_to_bank_branch(
        self,
        slot_id: str,
        bank_id: str,
        branch_id: str,
        kind: str,
        *,
        filter_topology: Literal["butterworth", "chebyshev", "bessel"] = "butterworth",
    ) -> OpenDesignSlot:
        """Create an allowed linear sub-stage inside SwitchedBank branch ``branch_id``."""
        slot = self.slots[slot_id]
        bank = next((s for s in slot.doc.chain.stages if s.id == bank_id and isinstance(s, SwitchedBank)), None)
        if bank is None:
            raise KeyError(f"SwitchedBank '{bank_id}' not found.")
        branch = next((b for b in bank.branches if b.branch_id == branch_id), None)
        if branch is None:
            raise KeyError(f"Branch '{branch_id}' not found in SwitchedBank '{bank_id}'.")

        existing_ids: set[str] = {s.id for s in slot.doc.chain.stages}
        for s in slot.doc.chain.stages:
            if isinstance(s, SwitchedBank):
                existing_ids.update(sub.id for br in s.branches for sub in br.stages)
        sub_id = allocate_stage_id(slot.doc.chain, f"{bank_id}_{branch_id}_{kind.lower()}", existing_ids=existing_ids)
        sub_node = create_generic_stage(
            kind,
            sub_id,
            f_min_hz=branch.f_low_hz,
            f_max_hz=branch.f_high_hz,
            filter_topology=filter_topology,
        )

        def _upd_bank(sb: SwitchedBank) -> SwitchedBank:
            new_brs = [
                br.model_copy(update={"stages": [*br.stages, sub_node]}) if br.branch_id == branch_id else br
                for br in sb.branches
            ]
            return sb.model_copy(update={"branches": new_brs})

        return self.update_switched_bank(slot_id, bank_id, _upd_bank)

    def update_bank_substage_fields(
        self,
        slot_id: str,
        bank_id: str,
        branch_id: str,
        substage_id: str,
        updates: Mapping[str, Any],
    ) -> OpenDesignSlot:
        """Update fields on a sub-stage inside a SwitchedBank branch."""
        def _upd_bank(sb: SwitchedBank) -> SwitchedBank:
            new_brs = []
            for br in sb.branches:
                if br.branch_id != branch_id:
                    new_brs.append(br)
                    continue
                new_subs = []
                for sub in br.stages:
                    if sub.id == substage_id:
                        merged = sub.model_dump(mode="python")
                        merged.update(updates)
                        new_subs.append(type(sub).model_validate(merged))
                    else:
                        new_subs.append(sub)
                new_brs.append(br.model_copy(update={"stages": new_subs}))
            return sb.model_copy(update={"branches": new_brs})

        return self.update_switched_bank(slot_id, bank_id, _upd_bank)

    def delete_bank_substage(
        self,
        slot_id: str,
        bank_id: str,
        branch_id: str,
        substage_id: str,
    ) -> OpenDesignSlot:
        """Delete a sub-stage from a SwitchedBank branch."""
        def _upd_bank(sb: SwitchedBank) -> SwitchedBank:
            new_brs = [
                br.model_copy(update={"stages": [sub for sub in br.stages if sub.id != substage_id]})
                if br.branch_id == branch_id
                else br
                for br in sb.branches
            ]
            return sb.model_copy(update={"branches": new_brs})

        return self.update_switched_bank(slot_id, bank_id, _upd_bank)

    def preview_suite_member_replacement_impact(
        self,
        slot_id: str,
        stage_id: str,
    ) -> dict[str, Any] | None:
        """Preview which suite instances, interfaces, and observations become stale if ``stage_id`` is replaced."""
        sl = self.slots.get(slot_id)
        if sl is None or not sl.parent_suite_slot_id or not sl.parent_definition_id:
            return None
        ssl = self.suite_slots.get(sl.parent_suite_slot_id)
        if ssl is None:
            return None
        suite = ssl.suite
        did = sl.parent_definition_id
        d_obj = next((d for d in suite.designs if d.definition_id == did), None)
        aff_insts = [i for i in suite.instances if i.definition_id == did]
        aff_inst_ids = {i.instance_id for i in aff_insts}
        aff_ifaces = [
            ix
            for ix in suite.interfaces
            if ix.target_instance_id in aff_inst_ids
            and ix.internal_attachment is not None
            and ix.internal_attachment.stage_id == stage_id
        ]
        stale_power = [
            e.entry_id
            for e in suite.verification_inputs.chassis_power_entries
            if e.owner_id in aff_inst_ids or e.scope_kind == "whole_boundary"
        ]
        stale_windows = [
            w.observation_id
            for w in suite.verification_inputs.window_observations
            if w.instance_id in aff_inst_ids
        ]
        stale_joint = [
            j.declaration_id
            for j in suite.verification_inputs.joint_acquisition_declarations
            if any(pid in aff_inst_ids for pid in j.path_ids)
        ]
        return {
            "definition_id": did,
            "definition_label": d_obj.label if d_obj else did,
            "affected_instance_ids": [i.instance_id for i in aff_insts],
            "affected_interface_ids": [ix.interface_id for ix in aff_ifaces],
            "stale_power_entry_ids": stale_power,
            "stale_window_observation_ids": stale_windows,
            "stale_joint_declaration_ids": stale_joint,
        }

    def update_coherence_vectors(
        self,
        slot_id: str,
        *,
        rf_delay_s: Sequence[float] | None = None,
        if1_delay_s: Sequence[float] | None = None,
        if2_delay_s: Sequence[float] | None = None,
        clock_skew_ps: Sequence[float] | None = None,
        dsa_step_delta_db: Sequence[float] | None = None,
    ) -> OpenDesignSlot:
        """Update per-channel coherence vectors atomically in one undoable step."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            coh = doc.coherence
            updates: dict[str, Any] = {}
            if rf_delay_s is not None:
                updates["per_channel_rf_delay_s"] = [float(v) for v in rf_delay_s]
            if if1_delay_s is not None:
                updates["per_channel_if1_delay_s"] = [float(v) for v in if1_delay_s]
            if if2_delay_s is not None:
                updates["per_channel_if2_delay_s"] = [float(v) for v in if2_delay_s]
            if clock_skew_ps is not None:
                updates["per_channel_clock_skew_ps"] = [float(v) for v in clock_skew_ps]
            if dsa_step_delta_db is not None:
                updates["per_channel_dsa_step_delta_db"] = [float(v) for v in dsa_step_delta_db]
            return doc.model_copy(update={"coherence": coh.model_copy(update=updates)})

        return self.update_doc(slot_id, _upd)

    def preview_coherence_channel_removal(
        self,
        slot_id: str,
        remove_indices: Sequence[int],
    ) -> dict[str, Any]:
        """Summarize which channels and distribution tree branches will be dropped on shrink."""
        coh = self.slots[slot_id].doc.coherence
        n_ch = coh.n_channels
        drop_set = sorted({int(i) for i in remove_indices if 0 <= int(i) < n_ch})
        dropped_trees: dict[str, list[str]] = {}
        for tree_name in ("lo1_tree", "lo2_tree", "adc_clk_tree"):
            tree = getattr(coh, tree_name, None)
            if tree is not None and tree.branches:
                dropped_trees[tree_name] = [
                    tree.branches[i].channel_id for i in drop_set if i < len(tree.branches)
                ]
        return {
            "current_n_channels": n_ch,
            "new_n_channels": max(1, n_ch - len(drop_set)),
            "removed_indices": drop_set,
            "removed_channel_labels": [f"CH{i + 1}" for i in drop_set],
            "dropped_tree_branches": dropped_trees,
        }

    def update_coherence_tree(
        self,
        slot_id: str,
        tree_field: Literal["lo1_tree", "lo2_tree", "adc_clk_tree", "cal_tree"],
        tree_obj: LOTree | CalTree | None,
    ) -> OpenDesignSlot:
        """Attach, update, or remove a distribution/calibration tree in one undoable step."""
        return self.update_doc(
            slot_id,
            lambda doc: doc.model_copy(update={"coherence": doc.coherence.model_copy(update={tree_field: tree_obj})}),
        )

    def adopt_if_plan_candidate(
        self,
        slot_id: str,
        mixer_id: str,
        *,
        lo_freq_hz: float,
        lo_side: Literal["high", "low"],
    ) -> OpenDesignSlot:
        """Adopt a frequency-plan / IF-trade candidate onto ``mixer_id`` in one undoable step."""
        return self.update_stage_fields(
            slot_id,
            mixer_id,
            {
                "lo_mode": "fixed_lo",
                "lo_freq_hz": float(lo_freq_hz),
                "lo_side": lo_side,
            },
        )

    # ------------------------------------------------------------------
    # Phase 4 — Suite Fork, Common-Brief Comparison, Decision, Replay & Adoption Impact
    # ------------------------------------------------------------------
    def fork_suite_slot(
        self,
        suite_slot_id: str,
        *,
        new_name: str | None = None,
        evaluate: bool = True,
    ) -> OpenSuiteSlot:
        """Fork an open SystemSuite into a new OpenSuiteSlot with preserved lineage & IDs."""
        src = self.suite_slots[suite_slot_id]
        forked = fork_system_suite(src.suite, new_name=new_name or f"{src.suite.name} (Fork)")
        return self.open_suite(forked, saved_checkpoint=None, evaluate=evaluate)

    @staticmethod
    def diff_suite_briefs(suite_a: SystemSuite, suite_b: SystemSuite) -> list[str]:
        """Return human-readable differences between two SystemSuite briefs."""
        diffs: list[str] = []
        ba, bb = suite_a.brief, suite_b.brief
        if ba.engineering_question != bb.engineering_question:
            diffs.append("Engineering question changed.")
        ca = {c.case_id: c for c in ba.cases}
        cb = {c.case_id: c for c in bb.cases}
        for cid in sorted(set(ca) - set(cb)):
            diffs.append(f"Case removed in B: {cid}")
        for cid in sorted(set(cb) - set(ca)):
            diffs.append(f"Case added in B: {cid}")
        for cid in sorted(set(ca) & set(cb)):
            if ca[cid] != cb[cid]:
                diffs.append(f"Case modified: {cid}")
        sa = {s.service_id: s for s in ba.services}
        sb = {s.service_id: s for s in bb.services}
        for sid in sorted(set(sa) - set(sb)):
            diffs.append(f"Service removed in B: {sid}")
        for sid in sorted(set(sb) - set(sa)):
            diffs.append(f"Service added in B: {sid}")
        for sid in sorted(set(sa) & set(sb)):
            if sa[sid] != sb[sid]:
                diffs.append(f"Service modified: {sid}")
        ra = {r.requirement_id: r for r in ba.requirements}
        rb = {r.requirement_id: r for r in bb.requirements}
        for rid in sorted(set(ra) - set(rb)):
            diffs.append(f"Requirement removed in B: {rid}")
        for rid in sorted(set(rb) - set(ra)):
            diffs.append(f"Requirement added in B: {rid}")
        for rid in sorted(set(ra) & set(rb)):
            if ra[rid] != rb[rid]:
                diffs.append(f"Requirement modified: {rid}")
        return diffs

    def run_suite_comparison(
        self,
        suite_a: SystemSuite,
        suite_b: SystemSuite,
        *,
        brief_from: Literal["a", "b"] = "a",
        slot_a_id: str | None = None,
        slot_b_id: str | None = None,
        activate: bool = True,
    ) -> ImportedSuiteComparisonEntry:
        """Compare two SystemSuite candidates against a frozen brief and store the captured result."""
        cmp_rec = compare_suites(suite_a, suite_b, brief_from=brief_from)
        entry_id = f"scmp_{uuid.uuid4().hex[:8]}"
        entry = ImportedSuiteComparisonEntry(
            entry_id=entry_id,
            label=f"{suite_a.name} vs {suite_b.name}",
            filename=None,
            comparison=cmp_rec,
            source_slot_a_id=slot_a_id,
            source_slot_b_id=slot_b_id,
            snapshot_a=suite_a.model_copy(deep=True),
            snapshot_b=suite_b.model_copy(deep=True),
            inspection_only=False,
        )
        self.suite_comparisons[entry_id] = entry
        if activate:
            self.active_suite_comparison_id = entry_id
        return entry

    def record_suite_comparison_decision(
        self,
        comparison_id: str,
        *,
        decision: Literal["select_a", "select_b", "defer"],
        rationale: str,
        decisive_requirement: str | None = None,
        coverage_limitations: Sequence[str] = (),
    ) -> ImportedSuiteComparisonEntry:
        """Attach an immutable SuiteDecisionNote to a captured suite comparison."""
        entry = self.suite_comparisons[comparison_id]
        if entry.inspection_only:
            raise ValueError("Cannot modify an imported read-only comparison.")
        if entry.comparison.decision_note is not None:
            raise ValueError("This frozen comparison already has a recorded decision.")
        note = SuiteDecisionNote(
            decision=decision,
            rationale=rationale.strip(),
            decisive_requirement=(decisive_requirement or "").strip() or None,
            coverage_limitations=[str(x).strip() for x in coverage_limitations if str(x).strip()],
            recorded_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        entry.comparison = entry.comparison.model_copy(update={"decision_note": note})
        return entry

    def describe_changes_since_comparison(self, comparison_id: str) -> dict[str, Any]:
        """Check whether live source suite slots have changed since a captured comparison."""
        entry = self.suite_comparisons[comparison_id]
        a_changed = False
        b_changed = False
        summary: list[str] = []
        if entry.source_slot_a_id in self.suite_slots and entry.snapshot_a is not None:
            cur_cp_a = compute_authoring_checkpoint(self.suite_slots[entry.source_slot_a_id].suite)
            captured_a = compute_authoring_checkpoint(entry.snapshot_a)
            if cur_cp_a != captured_a:
                a_changed = True
                summary.append(
                    f"Candidate A modified since capture ({captured_a[:8]} -> {cur_cp_a[:8]})."
                )
        if entry.source_slot_b_id in self.suite_slots and entry.snapshot_b is not None:
            cur_cp_b = compute_authoring_checkpoint(self.suite_slots[entry.source_slot_b_id].suite)
            captured_b = compute_authoring_checkpoint(entry.snapshot_b)
            if cur_cp_b != captured_b:
                b_changed = True
                summary.append(
                    f"Candidate B modified since capture ({captured_b[:8]} -> {cur_cp_b[:8]})."
                )
        return {"a_changed": a_changed, "b_changed": b_changed, "summary": summary}

    def build_suite_comparison_json(self, comparison_id: str) -> tuple[str, str]:
        """Serialize a SuiteComparisonRecord to .suite-comparison.json."""
        entry = self.suite_comparisons[comparison_id]
        txt = export_suite_comparison_json(entry.comparison)
        fname = safe_filename(f"{entry.comparison.suite_a_name}_vs_{entry.comparison.suite_b_name}", ".suite-comparison.json")
        return txt, fname

    def build_suite_replay_bundle_json(self, comparison_id: str) -> tuple[str, str]:
        """Build and serialize a strict SuiteReplayBundle (.suite-replay.json) from captured snapshots."""
        entry = self.suite_comparisons[comparison_id]
        if entry.snapshot_a is None or entry.snapshot_b is None:
            raise ValueError("Source candidate snapshots are unavailable for this comparison.")
        bundle = create_suite_replay_bundle(entry.comparison, entry.snapshot_a, entry.snapshot_b)
        txt = export_suite_replay_json(bundle)
        fname = safe_filename(f"{entry.comparison.suite_a_name}_vs_{entry.comparison.suite_b_name}", ".suite-replay.json")
        return txt, fname

    def build_suite_report_html_from_record(
        self,
        record: SuiteEvaluationRecord,
        *,
        decision_note: SuiteDecisionNote | None = None,
        comparison_summary: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Generate offline HTML strictly from any SuiteEvaluationRecord (live or read-only)."""
        stale_msg = (
            record.export_context.stale_reason
            if record.export_context is not None and record.export_context.is_stale
            else None
        )
        html_doc = generate_suite_report(
            record,
            stale_notice=stale_msg,
            decision_note=decision_note,
            comparison_summary=comparison_summary,
        )
        suffix = "_stale_suite_review.html" if stale_msg else "_suite_review.html"
        fname = safe_filename(record.suite_name, suffix)
        return html_doc, fname

    def run_strict_suite_replay(self, replay_id: str) -> SuiteReplayVerificationResult:
        """Execute strict replay verification on an imported SuiteReplayBundle."""
        entry = self.imported_suite_replays[replay_id]
        ver = replay_suite_bundle(entry.bundle)
        entry.last_verification = ver
        return ver

    def preview_member_adoption_suite_impact(self, slot_id: str) -> dict[str, Any] | None:
        """Summarize suite instances & observations requiring reevaluation/revalidation on preview adoption."""
        sl = self.slots.get(slot_id)
        if sl is None or not sl.parent_suite_slot_id or not sl.parent_definition_id:
            return None
        ssl = self.suite_slots.get(sl.parent_suite_slot_id)
        if ssl is None:
            return None
        suite = ssl.suite
        did = sl.parent_definition_id
        aff_insts = [i.instance_id for i in suite.instances if i.definition_id == did]
        aff_set = set(aff_insts)
        pwr_ids = [
            e.entry_id
            for e in suite.verification_inputs.chassis_power_entries
            if e.owner_id in aff_set or e.scope_kind == "whole_boundary"
        ]
        win_ids = [
            w.observation_id
            for w in suite.verification_inputs.window_observations
            if w.instance_id in aff_set
        ]
        jnt_ids = [
            j.declaration_id
            for j in suite.verification_inputs.joint_acquisition_declarations
            if any(pid in aff_set for pid in j.path_ids)
        ]
        return {
            "definition_id": did,
            "affected_instance_ids": aff_insts,
            "power_entry_ids": pwr_ids,
            "window_observation_ids": win_ids,
            "joint_declaration_ids": jnt_ids,
        }
