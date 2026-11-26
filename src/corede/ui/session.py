"""Pure-Python multi-document workbench session and staleness/concurrency controller.

Zero NiceGUI imports and zero RF physics math: delegates all physics, validation,
document serialization, and comparison strictly to ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import uuid

import numpy as np

from corede.engine import (
    ADC,
    ADCInterfaceResult,
    ArtifactMaterializer,
    BenchNFPreview,
    CascadeResult,
    Chain,
    ChainDiffResult,
    CoherenceResult,
    CoherenceSetup,
    ComparisonRecord,
    ComplianceResult,
    ConservatismConfig,
    DecisionNote,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    LegacyWorkspaceConversion,
    ReferenceViewSelection,
    ReplayVerificationResult,
    RequirementSpec,
    RFNode,
    S2PAttachmentPreview,
    SharedEvaluationRecord,
    Sweep1DResult,
    SweepConstraintFinding,
    SweepConstraintSpec,
    allocate_stage_id,
    apply_bench_nf_update,
    apply_part_replacement,
    apply_s2p_same_part,
    apply_scalar_datasheet_update,
    bypass_stage,
    compare_as_evaluated,
    compare_common_scenario_with_details,
    create_generic_stage,
    delete_stage,
    describe_sweep_constraints,
    evaluate_design_with_details,
    export_comparison_csv,
    export_comparison_json,
    export_evaluation_csv,
    export_evaluation_json,
    fork_design,
    import_legacy_chain_sidecar,
    import_legacy_workspace,
    insert_stage,
    load_comparison_json,
    load_design_document,
    load_evaluation_json,
    move_stage,
    preview_bench_nf_update,
    preview_evidence_impact,
    preview_s2p_attachment,
    relink_stage_artifact,
    replay_comparison,
    replace_stage_preserving_id,
    serialize_design_document,
    sweep,
    sweep_point_findings,
    validate_chain_topology,
)

EvalOutcome = tuple[
    SharedEvaluationRecord,
    CascadeResult,
    CoherenceResult,
    ADCInterfaceResult | None,
    ComplianceResult,
]


@dataclass(frozen=True)
class RunTicket:
    """Monotonic run ticket used to discard stale or out-of-order async completions."""

    slot_id: str
    run_token: int
    input_key: str


@dataclass
class OpenDesignSlot:
    """An open editable DesignDocument tab with independent state, selection, and results."""

    slot_id: str
    doc: DesignDocument
    saved_revision: str | None
    source_filename: str | None = None
    selected_stage_id: str | None = None
    last_selected_stage_id: str | None = None
    last_adc: ADC | None = None
    undo_stack: list[DesignDocument] = field(default_factory=list)
    active_run_token: int = 0
    is_evaluating: bool = False
    result_stale: bool = False
    last_record: SharedEvaluationRecord | None = None
    last_resolved_chain: Chain | None = None
    last_cascade: CascadeResult | None = None
    last_coherence: CoherenceResult | None = None
    last_adc_res: ADCInterfaceResult | None = None
    last_compliance: ComplianceResult | None = None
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
    domain_caches: dict[str, Any] = field(default_factory=dict)

    @property
    def is_dirty(self) -> bool:
        return self.saved_revision is None or self.doc.content_revision != self.saved_revision

    @property
    def freq_idx(self) -> int:
        if self.last_record is not None and self.last_record.evaluated_grid_hz:
            n = len(self.last_record.evaluated_grid_hz)
            return max(0, min(self.doc.reference_view.freq_idx, n - 1))
        return max(0, self.doc.reference_view.freq_idx)


@dataclass
class ImportedResultEntry:
    """A saved SharedEvaluationRecord loaded for inspection or As-Evaluated comparison."""

    entry_id: str
    label: str
    filename: str | None
    record: SharedEvaluationRecord
    inspection_only: bool = True


@dataclass
class CompareSessionState:
    """State for the two-mode Compare workbench tab."""

    mode: Literal["as_evaluated", "common_scenario"] = "common_scenario"
    source_a: str | None = None
    source_b: str | None = None
    common_scenario: EvaluationScenario | None = None
    governing_targets: DesignRequirements | None = None
    governing_source: Literal["a", "b", "custom"] = "a"
    last_comparison: ComparisonRecord | None = None
    last_replay: ReplayVerificationResult | None = None
    last_details_a: EvalOutcome | None = None
    last_details_b: EvalOutcome | None = None
    last_chain_diff: ChainDiffResult | None = None
    last_error: str | None = None
    selected_metric: str = "MDS"


def _safe_corede_filename(name: str) -> str:
    clean = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name).strip("_")
    return f"{clean or 'design'}.corede.json"


class WorkbenchSession:
    """Multi-document session manager for guided coherent trade studies."""

    def __init__(self) -> None:
        self.slots: dict[str, OpenDesignSlot] = {}
        self.active_slot_id: str | None = None
        self.imported_results: dict[str, ImportedResultEntry] = {}
        self.compare: CompareSessionState = CompareSessionState()

    @property
    def active_slot(self) -> OpenDesignSlot | None:
        if self.active_slot_id is None:
            return None
        return self.slots.get(self.active_slot_id)

    def current_input_key(self, slot: OpenDesignSlot) -> str:
        return f"{slot.doc.content_revision}|{slot.eval_mode}"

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
        slot.result_stale = True
        slot.pending_preview = None

    def begin_evaluation(self, slot_id: str) -> RunTicket:
        slot = self.slots[slot_id]
        slot.is_evaluating = True
        slot.last_error = None
        return RunTicket(
            slot_id=slot_id,
            run_token=slot.active_run_token,
            input_key=self.current_input_key(slot),
        )

    def commit_evaluation(
        self,
        ticket: RunTicket,
        outcome: EvalOutcome | None,
        *,
        error: str | None = None,
    ) -> bool:
        """Commit an evaluation result ONLY if the ticket still matches the slot's current inputs."""
        slot = self.slots.get(ticket.slot_id)
        if slot is None:
            return False
        if ticket.run_token != slot.active_run_token or ticket.input_key != self.current_input_key(slot):
            return False

        slot.is_evaluating = False
        if error is not None or outcome is None:
            slot.last_error = error or "Evaluation failed."
            slot.result_stale = True
            return True

        rec, casc, coh, adc_res, comp = outcome
        slot.last_record = rec
        try:
            resolved_base = ArtifactMaterializer().resolve_chain_artifacts(
                slot.doc.chain, slot.doc.artifacts, slot.doc.evidence_bindings
            )
        except Exception:
            resolved_base = slot.doc.chain
        slot.last_resolved_chain = resolved_base.model_copy(
            update={
                "rbw_hz": float(slot.doc.scenario.rbw_hz),
                "rtbw_hz": float(slot.doc.scenario.rtbw_hz),
                "snr_min_db": float(slot.doc.scenario.snr_min_db),
            }
        )
        slot.last_cascade = casc
        slot.last_coherence = coh
        slot.last_adc_res = adc_res
        slot.last_compliance = comp
        slot.last_error = None
        slot.result_stale = False
        # Clamp reference freq_idx safely to evaluated grid
        if rec.evaluated_grid_hz:
            max_idx = len(rec.evaluated_grid_hz) - 1
            if slot.doc.reference_view.freq_idx > max_idx:
                slot.doc = slot.doc.model_copy(
                    update={
                        "reference_view": slot.doc.reference_view.model_copy(
                            update={"freq_idx": max_idx // 2}
                        )
                    }
                )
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
            outcome = evaluate_design_with_details(slot.doc, mode=slot.eval_mode)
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

    def save_slot_json(self, slot_id: str) -> tuple[str, str, list[str]]:
        slot = self.slots[slot_id]
        raw_json, unresolved = serialize_design_document(slot.doc, embed_external_artifacts=True)
        slot.saved_revision = slot.doc.content_revision
        fname = slot.source_filename or _safe_corede_filename(slot.doc.name)
        if not fname.endswith(".corede.json"):
            fname = _safe_corede_filename(Path(fname).stem)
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
            self.compare.mode = cmp_rec.mode
            self.compare.last_details_a = None
            self.compare.last_details_b = None
            self.compare.last_chain_diff = None
            self.compare.last_error = None
            if cmp_rec.replay_capability == "replayable":
                rep = replay_comparison(cmp_rec)
                self.compare.last_comparison = rep.replayed_record
                self.compare.last_replay = rep
                return {"kind": "comparison_replay", "replay": rep}
            self.compare.last_comparison = cmp_rec
            self.compare.last_replay = None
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
        if remember_undo:
            slot.undo_stack.append(slot.doc)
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
        slot.doc = prev
        slot.incomplete_edit_errors = []
        self.mark_stale(slot_id)
        return True

    def update_operating_temp(self, slot_id: str, temp_c: float) -> OpenDesignSlot:
        """Update operating temperature ONLY; preserves saved target temperature scopes."""
        def _upd(doc: DesignDocument) -> DesignDocument:
            scen = doc.scenario.model_copy(
                update={
                    "temp_c": float(temp_c),
                    "headroom_temp_c": float(temp_c),
                }
            )
            return doc.model_copy(update={"scenario": scen})

        return self.update_doc(slot_id, _upd)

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
            lambda doc: doc.model_copy(
                update={"chain": replace_stage_preserving_id(doc.chain, stage_id, replacement)}
            ),
        )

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
            lambda doc: doc.model_copy(update={"chain": delete_stage(doc.chain, stage_id)}),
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
            if slot.last_record is None:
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
        self.compare.governing_targets = slot.doc.requirements.model_copy(deep=True)
        self.compare.governing_source = which

    def run_comparison(self) -> ComparisonRecord:
        self.compare.last_error = None
        if not self.compare.source_a or not self.compare.source_b:
            raise ValueError("Select both Candidate A and Candidate B to compare.")

        if self.compare.mode == "as_evaluated":
            rec_a = self.resolve_compare_record(self.compare.source_a)
            rec_b = self.resolve_compare_record(self.compare.source_b)
            cmp_rec = compare_as_evaluated(rec_a, rec_b)
            self.compare.last_comparison = cmp_rec
            self.compare.last_details_a = None
            self.compare.last_details_b = None
            self.compare.last_chain_diff = None
            return cmp_rec

        # Common scenario requires design revisions for both candidates
        if not self.compare.source_a.startswith("doc:") or not self.compare.source_b.startswith("doc:"):
            raise ValueError(
                "Common-scenario rerun requires design documents for both candidates; "
                "a result-only export is inspection-only (switch to 'As evaluated' or open the design file)."
            )
        slot_a = self.slots[self.compare.source_a[4:]]
        slot_b = self.slots[self.compare.source_b[4:]]
        if self.compare.common_scenario is None:
            self.compare.common_scenario = slot_a.doc.scenario.model_copy(deep=True)
        if self.compare.governing_targets is None:
            if self.compare.governing_source == "b":
                self.compare.governing_targets = slot_b.doc.requirements.model_copy(deep=True)
            else:
                self.compare.governing_targets = slot_a.doc.requirements.model_copy(deep=True)

        try:
            cmp_rec, det_a, det_b, ch_diff = compare_common_scenario_with_details(
                slot_a.doc,
                slot_b.doc,
                common_scenario=self.compare.common_scenario,
                governing_targets=self.compare.governing_targets,
                embed_snapshots=True,
            )
        except FileNotFoundError as exc:
            cmp_rec, det_a, det_b, ch_diff = compare_common_scenario_with_details(
                slot_a.doc,
                slot_b.doc,
                common_scenario=self.compare.common_scenario,
                governing_targets=self.compare.governing_targets,
                embed_snapshots=False,
            )
            self.compare.last_error = f"Snapshot embedding skipped (inspection-only): {exc}"

        self.compare.last_comparison = cmp_rec
        self.compare.last_replay = None
        self.compare.last_details_a = det_a
        self.compare.last_details_b = det_b
        self.compare.last_chain_diff = ch_diff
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
                update={"replayed_record": updated, "decision_note": note}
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
        if rec.governing_targets is not None:
            self.compare.governing_targets = rec.governing_targets.model_copy(deep=True)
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
    ) -> tuple[OpenDesignSlot, S2PAttachmentPreview]:
        preview_box: list[S2PAttachmentPreview] = []

        def _upd(doc: DesignDocument) -> DesignDocument:
            next_doc, prev = apply_s2p_same_part(doc, stage_id, raw_bytes, filename, gain_delta_db=gain_delta_db)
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
            ),
        )

    def update_stage_scalar_datasheet(
        self,
        slot_id: str,
        stage_id: str,
        updates: Mapping[str, float],
        *,
        clear_fields: Sequence[str] = (),
        note: str | None = None,
    ) -> OpenDesignSlot:
        return self.update_doc(
            slot_id,
            lambda doc: apply_scalar_datasheet_update(doc, stage_id, updates, clear_fields=clear_fields, note=note),
        )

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
        self.compare.governing_targets = before_doc.requirements.model_copy(deep=True)
        self.compare.last_comparison = cmp_rec
        self.compare.last_replay = None
        self.compare.last_details_a = det_a
        self.compare.last_details_b = det_b
        self.compare.last_chain_diff = ch_diff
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
        if slot.last_record is None:
            raise ValueError(slot.last_error or "Design evaluation is required before running a guided sweep.")

        scen = slot.doc.scenario
        reqs = slot.doc.requirements
        mat_chain = ArtifactMaterializer().resolve_chain_artifacts(
            slot.doc.chain, slot.doc.artifacts, slot.doc.evidence_bindings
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
        t_single = (
            float(scen.temp_corners_c[0])
            if (scen.temp_corners_c is not None and len(scen.temp_corners_c) > 0)
            else scen.temp_c
        )
        t_span = (float(reqs.spec.f_min_hz), float(reqs.spec.f_max_hz))

        sw = sweep(
            eval_chain,
            (stage_id, field_name),
            values,
            freqs,
            max_blocker_dbm=float(scen.max_blocker_dbm),
            linearity_mode=eff_lin,
            temp_c=t_single,
            spec=reqs.spec,
            budget=None,
            conservatism=cfg_eval,
            enabled_targets=enabled,
            target_freq_span_hz=t_span,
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

        reqs = slot.doc.requirements
        findings = sweep_point_findings(
            sw,
            (point_idx,),
            spec=reqs.spec,
            budget=None,
            enabled_targets=set(reqs.enabled_targets),
            target_freq_span_hz=(float(reqs.spec.f_min_hz), float(reqs.spec.f_max_hz)),
        )

        ref_hz = float(sw.freqs_hz[slot.freq_idx])
        ref_findings = [f for f in findings if math.isclose(f.freq_hz, ref_hz, rel_tol=1e-9, abs_tol=1.0)]
        ref_ok = all(f.passed for f in ref_findings)
        band_failed = [f for f in findings if not f.passed]
        desc = (
            f"{stage_id}.{field_name} = {new_val:g} | "
            f"Ref ({ref_hz / 1e6:g} MHz): {'PASS' if ref_ok else 'FAIL'} | "
            f"Evaluated band: {'PASS' if not band_failed else f'FAIL ({len(band_failed)} check(s) failed)'}"
        )
        preview = self.create_preview(slot_id, f"Sweep {stage_id}.{field_name}={new_val:g}", cand_chain, desc)
        cand_doc = slot.doc.model_copy(update={"chain": cand_chain, "name": f"{slot.doc.name} (Sweep)"})
        cmp_rec, *_ = compare_common_scenario_with_details(
            slot.doc,
            cand_doc,
            common_scenario=slot.doc.scenario,
            governing_targets=slot.doc.requirements,
            embed_snapshots=False,
        )
        return preview, findings, cmp_rec
