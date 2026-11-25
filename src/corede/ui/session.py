"""Pure-Python multi-document workbench session and staleness/concurrency controller.

Zero NiceGUI imports and zero RF physics math: delegates all physics, validation,
document serialization, and comparison strictly to ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal
import uuid

from corede.engine import (
    ADC,
    ADCInterfaceResult,
    CascadeResult,
    Chain,
    ChainDiffResult,
    CoherenceResult,
    CoherenceSetup,
    ComparisonRecord,
    ComplianceResult,
    ConservatismConfig,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    LegacyWorkspaceConversion,
    ReferenceViewSelection,
    RequirementSpec,
    RFNode,
    SharedEvaluationRecord,
    allocate_stage_id,
    bypass_stage,
    compare_as_evaluated,
    compare_common_scenario_with_details,
    create_generic_stage,
    delete_stage,
    evaluate_design_with_details,
    fork_design,
    import_legacy_chain_sidecar,
    import_legacy_workspace,
    insert_stage,
    load_design_document,
    load_evaluation_json,
    move_stage,
    replace_stage_preserving_id,
    serialize_design_document,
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
    last_cascade: CascadeResult | None = None
    last_coherence: CoherenceResult | None = None
    last_adc_res: ADCInterfaceResult | None = None
    last_compliance: ComplianceResult | None = None
    last_error: str | None = None
    incomplete_edit_errors: list[str] = field(default_factory=list)
    legacy_missing_fields: list[str] = field(default_factory=list)
    eval_mode: Literal["guided", "legacy"] = "guided"
    pending_preview: dict[str, Any] | None = None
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

        cmp_rec, det_a, det_b, ch_diff = compare_common_scenario_with_details(
            slot_a.doc,
            slot_b.doc,
            common_scenario=self.compare.common_scenario,
            governing_targets=self.compare.governing_targets,
            embed_snapshots=False,
        )
        self.compare.last_comparison = cmp_rec
        self.compare.last_details_a = det_a
        self.compare.last_details_b = det_b
        self.compare.last_chain_diff = ch_diff
        return cmp_rec
