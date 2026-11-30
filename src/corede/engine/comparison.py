"""Shared As-Evaluated and Common-Scenario comparison engine and snapshot replay.

Zero NiceGUI imports.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.cascade import ADCInterfaceResult, CascadeResult
from corede.engine.coherence import CoherenceResult
from corede.engine.compare import ChainDiffResult, _assemble_chain_diff
from corede.engine.compliance import ComplianceResult, ComplianceRow
from corede.engine.document import (
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    json_safe,
)
from corede.engine.evaluation import (
    MetricSeriesRecord,
    SharedEvaluationRecord,
    _resolve_agc_eval_states,
    _resolve_evaluation_chain,
    evaluate_design_with_details,
    resolve_evaluation_grid,
)
from corede.engine.evidence import embed_chain_artifacts
from corede.engine.identity import get_solver_code_revision

_METRIC_REDUCTION: dict[str, Literal["max", "min", "point"]] = {
    "G_T": "min",
    "NF_IEEE": "max",
    "MDS": "max",
    "ELINT_MDS": "max",
    "SFDR3": "min",
    "ADC_CLIPPING_HEADROOM": "point",
    "CLOCK_SKEW_PHASE": "max",
    "RF_DELAY_PHASE": "max",
}


class DecisionNote(BaseModel):
    """Engineer's recorded trade decision and rationale (outside numerical evaluation identity)."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["select_a", "select_b", "defer"]
    rationale: str = Field(min_length=1)
    decisive_metric: str | None = None
    coverage_limitations: list[str] = Field(default_factory=list)
    recorded_at_iso: str | None = None


class MetricComparison(BaseModel):
    """Comparison summary and pointwise delta (B - A) for a single metric."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    metric: str
    units_value: str
    units_delta: str
    reference_plane: str
    channel_pair: str | None = None
    reduction_kind: Literal["max", "min", "point"]
    delta_available: bool
    delta_unavailable_reason: str | None = None
    common_freqs_hz: list[float] = Field(default_factory=list)
    values_a: list[float | None] = Field(default_factory=list)
    values_b: list[float | None] = Field(default_factory=list)
    pointwise_deltas: list[float | None] = Field(default_factory=list)
    worst_a: float | None = None
    worst_b: float | None = None
    worst_delta: float | None = None
    limiting_freq_a_hz: float | None = None
    limiting_temp_a_c: float | None = None
    limiting_freq_b_hz: float | None = None
    limiting_temp_b_c: float | None = None
    evidence_qual_a: str = "supported"
    evidence_qual_b: str = "supported"
    delta_qualification: str = "supported"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ComparisonRecord(BaseModel):
    """Portable, replayable comparison record for two receiver design revisions."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    record_version: Literal[1] = 1
    solver_version: str = Field(default_factory=get_solver_code_revision)
    mode: Literal["as_evaluated", "common_scenario"]
    replay_capability: Literal["replayable", "inspection_only"]
    design_a_id: str
    design_a_name: str
    content_revision_a: str
    full_evaluation_id_a: str
    design_b_id: str
    design_b_name: str
    content_revision_b: str
    full_evaluation_id_b: str
    effective_conditions_a: dict[str, Any] = Field(default_factory=dict)
    effective_conditions_b: dict[str, Any] = Field(default_factory=dict)
    common_scenario: EvaluationScenario | None = None
    governing_targets: DesignRequirements | None = None
    condition_differences: list[str] = Field(default_factory=list)
    metrics: dict[str, MetricComparison] = Field(default_factory=dict)
    target_rows_a: list[ComplianceRow] = Field(default_factory=list)
    target_rows_b: list[ComplianceRow] = Field(default_factory=list)
    stage_diff_available: bool = False
    stage_diff: dict[str, Any] | None = None
    snapshot_a: DesignDocument | None = None
    snapshot_b: DesignDocument | None = None
    decision_note: DecisionNote | None = None


class ReplayVerificationResult(BaseModel):
    """Result of replaying a ComparisonRecord from its embedded snapshots."""

    reconciled: bool
    decision_basis_reproduced: bool
    solver_version_changed: bool
    original_solver_version: str
    replay_solver_version: str
    discrepancies: list[str] = Field(default_factory=list)
    replayed_record: ComparisonRecord
    decision_note: DecisionNote | None = None


def _delta_unit(value_unit: str) -> str:
    if value_unit == "dBm":
        return "dB"
    return value_unit


def _worst_from_series(
    freqs: list[float],
    vals: list[float | None],
    series: MetricSeriesRecord,
    reduction: Literal["max", "min", "point"],
) -> tuple[float | None, float | None, float | None]:
    valid = [(f, v) for f, v in zip(freqs, vals) if v is not None and math.isfinite(float(v))]
    if not valid:
        return None, None, None
    if reduction == "point":
        f_w, v_w = valid[0]
    elif reduction == "max":
        f_w, v_w = max(valid, key=lambda item: float(item[1]))
    else:
        f_w, v_w = min(valid, key=lambda item: float(item[1]))
    temps = series.evaluated_temps_c
    t_w = temps[0] if len(temps) == 1 else None
    point_temps = series.metadata.get("worst_corner_temp_c")
    if isinstance(point_temps, list) and len(point_temps) == len(series.freqs_hz):
        t_w = point_temps[series.freqs_hz.index(f_w)]
    elif series.metric == "RF_DELAY_PHASE" and temps:
        # The fixed RF delay has the same phase excursion at every evaluated corner.
        t_w = max(temps)
    return float(v_w), float(f_w), t_w


def _combine_qual(qa: str, qb: str) -> str:
    order = {"invalid": 5, "incomplete": 4, "provisional": 3, "assumption_qualified": 2, "not_applicable": 1, "supported": 0}
    return qa if order.get(qa, 0) >= order.get(qb, 0) else qb


def _condition_mismatch_reason(
    metric: str,
    rec_a: SharedEvaluationRecord,
    rec_b: SharedEvaluationRecord,
    ma: MetricSeriesRecord,
    mb: MetricSeriesRecord,
) -> str | None:
    if ma.reference_plane != mb.reference_plane:
        return f"Reference plane mismatch: '{ma.reference_plane}' vs '{mb.reference_plane}'."
    if ma.units != mb.units:
        return f"Units mismatch: '{ma.units}' vs '{mb.units}'."
    if metric != "ADC_CLIPPING_HEADROOM" and set(ma.evaluated_temps_c) != set(mb.evaluated_temps_c):
        return f"Evaluated temperature mismatch: {ma.evaluated_temps_c} vs {mb.evaluated_temps_c} °C."
    ca, cb = rec_a.effective_conditions, rec_b.effective_conditions
    bm_a = ca.get("blocker_eval_mode", "same_state")
    bm_b = cb.get("blocker_eval_mode", "same_state")
    if metric in ("MDS", "SFDR3", "ELINT_MDS", "ADC_CLIPPING_HEADROOM") and bm_a != bm_b:
        return f"Blocker eval mode mismatch: '{bm_a}' vs '{bm_b}'."
    if metric == "MDS":
        if not math.isclose(float(ca.get("rbw_hz", 0.0)), float(cb.get("rbw_hz", 0.0)), rel_tol=1e-9):
            return f"RBW mismatch: {ca.get('rbw_hz')} Hz vs {cb.get('rbw_hz')} Hz."
        if not math.isclose(float(ca.get("snr_min_db", 0.0)), float(cb.get('snr_min_db', 0.0)), rel_tol=1e-9):
            return f"Reference SNR mismatch: {ca.get('snr_min_db')} dB vs {cb.get('snr_min_db')} dB."
    elif metric == "ELINT_MDS":
        for p_key in ("pulse_width_s", "pd", "pfa", "n_pulses"):
            if ma.metadata.get(p_key) != mb.metadata.get(p_key):
                return f"Pulsed-ELINT '{p_key}' mismatch: {ma.metadata.get(p_key)} vs {mb.metadata.get(p_key)}."
    elif metric == "SFDR3":
        if not math.isclose(float(ca.get("rbw_hz", 0.0)), float(cb.get("rbw_hz", 0.0)), rel_tol=1e-9):
            return f"RBW mismatch: {ca.get('rbw_hz')} Hz vs {cb.get('rbw_hz')} Hz."
        if ca.get("linearity_mode") != cb.get("linearity_mode"):
            return f"Linearity mode mismatch: {ca.get('linearity_mode')} vs {cb.get('linearity_mode')}."
    elif metric == "RF_DELAY_PHASE":
        if not math.isclose(float(ca.get("rtbw_hz", 0.0)), float(cb.get("rtbw_hz", 0.0)), rel_tol=1e-9):
            return f"RTBW mismatch: {ca.get('rtbw_hz')} Hz vs {cb.get('rtbw_hz')} Hz."
    elif metric == "ADC_CLIPPING_HEADROOM":
        if json_safe(ca.get("headroom_cw_blockers")) != json_safe(cb.get("headroom_cw_blockers")):
            return "ADC headroom CW stimulus mismatch."
        if ca.get("headroom_barrage_psd_dbm_hz") != cb.get("headroom_barrage_psd_dbm_hz"):
            return "ADC headroom barrage PSD mismatch."
        if ca.get("temp_corners_headroom_c") != cb.get("temp_corners_headroom_c"):
            return f"ADC headroom corner mismatch: {ca.get('temp_corners_headroom_c')} vs {cb.get('temp_corners_headroom_c')}."
    return None


def _compare_metric_pair(
    metric: str,
    rec_a: SharedEvaluationRecord,
    rec_b: SharedEvaluationRecord,
    *,
    strict_conditions: bool,
) -> MetricComparison:
    ma = rec_a.metrics[metric]
    mb = rec_b.metrics[metric]
    red = _METRIC_REDUCTION[metric]

    wa, fa, ta = _worst_from_series(ma.freqs_hz, ma.values, ma, red)
    wb, fb, tb = _worst_from_series(mb.freqs_hz, mb.values, mb, red)

    cond_err = _condition_mismatch_reason(metric, rec_a, rec_b, ma, mb) if strict_conditions else None
    if cond_err is not None:
        return MetricComparison(
            metric=metric,
            units_value=ma.units,
            units_delta=_delta_unit(ma.units),
            reference_plane=ma.reference_plane,
            channel_pair=ma.channel_pair,
            reduction_kind=red,
            delta_available=False,
            delta_unavailable_reason=cond_err,
            worst_a=wa,
            worst_b=wb,
            limiting_freq_a_hz=fa,
            limiting_temp_a_c=ta,
            limiting_freq_b_hz=fb,
            limiting_temp_b_c=tb,
            evidence_qual_a=ma.evidence_qualification,
            evidence_qual_b=mb.evidence_qualification,
            delta_qualification="incomplete",
        )

    if ma.unavailable_reason or mb.unavailable_reason:
        reason = ma.unavailable_reason or mb.unavailable_reason
        return MetricComparison(
            metric=metric,
            units_value=ma.units,
            units_delta=_delta_unit(ma.units),
            reference_plane=ma.reference_plane,
            channel_pair=ma.channel_pair,
            reduction_kind=red,
            delta_available=False,
            delta_unavailable_reason=reason,
            worst_a=wa,
            worst_b=wb,
            limiting_freq_a_hz=fa,
            limiting_temp_a_c=ta,
            limiting_freq_b_hz=fb,
            limiting_temp_b_c=tb,
            evidence_qual_a=ma.evidence_qualification,
            evidence_qual_b=mb.evidence_qualification,
            delta_qualification="incomplete",
        )

    # Match frequencies on common comparable points
    if metric == "ADC_CLIPPING_HEADROOM":
        va_pt = ma.values[0] if ma.values else None
        vb_pt = mb.values[0] if mb.values else None
        if va_pt is None or vb_pt is None:
            return MetricComparison(
                metric=metric,
                units_value=ma.units,
                units_delta=_delta_unit(ma.units),
                reference_plane=ma.reference_plane,
                reduction_kind=red,
                delta_available=False,
                delta_unavailable_reason="ADC headroom is unavailable for one or both designs.",
                worst_a=va_pt,
                worst_b=vb_pt,
                limiting_freq_a_hz=fa,
                limiting_temp_a_c=ta,
                limiting_freq_b_hz=fb,
                limiting_temp_b_c=tb,
                evidence_qual_a=ma.evidence_qualification,
                evidence_qual_b=mb.evidence_qualification,
                delta_qualification="incomplete",
            )
        return MetricComparison(
            metric=metric,
            units_value=ma.units,
            units_delta=_delta_unit(ma.units),
            reference_plane=ma.reference_plane,
            reduction_kind=red,
            delta_available=True,
            common_freqs_hz=list(ma.freqs_hz),
            values_a=[va_pt],
            values_b=[vb_pt],
            pointwise_deltas=[float(vb_pt - va_pt)],
            worst_a=float(va_pt),
            worst_b=float(vb_pt),
            worst_delta=float(vb_pt - va_pt),
            limiting_freq_a_hz=fa,
            limiting_temp_a_c=ta,
            limiting_freq_b_hz=fb,
            limiting_temp_b_c=tb,
            evidence_qual_a=ma.evidence_qualification,
            evidence_qual_b=mb.evidence_qualification,
            delta_qualification=_combine_qual(ma.evidence_qualification, mb.evidence_qualification),
            metadata={"adc_a": ma.metadata, "adc_b": mb.metadata},
        )

    # Frequency-indexed series overlap
    common_f: list[float] = []
    vals_a: list[float | None] = []
    vals_b: list[float | None] = []
    deltas: list[float | None] = []

    values_by_freq_b = dict(zip(mb.freqs_hz, mb.values))
    for f_a, v_a in zip(ma.freqs_hz, ma.values):
        v_b = values_by_freq_b.get(f_a)
        if v_a is None or v_b is None:
            continue
        common_f.append(float(f_a))
        vals_a.append(float(v_a))
        vals_b.append(float(v_b))
        deltas.append(float(v_b - v_a))

    if not common_f:
        return MetricComparison(
            metric=metric,
            units_value=ma.units,
            units_delta=_delta_unit(ma.units),
            reference_plane=ma.reference_plane,
            channel_pair=ma.channel_pair,
            reduction_kind=red,
            delta_available=False,
            delta_unavailable_reason="No common comparable frequency overlap between candidates.",
            worst_a=wa,
            worst_b=wb,
            limiting_freq_a_hz=fa,
            limiting_temp_a_c=ta,
            limiting_freq_b_hz=fb,
            limiting_temp_b_c=tb,
            evidence_qual_a=ma.evidence_qualification,
            evidence_qual_b=mb.evidence_qualification,
            delta_qualification="incomplete",
        )

    c_wa, c_fa, c_ta = _worst_from_series(common_f, vals_a, ma, red)
    c_wb, c_fb, c_tb = _worst_from_series(common_f, vals_b, mb, red)
    w_delta = float(c_wb - c_wa) if (c_wa is not None and c_wb is not None) else None

    return MetricComparison(
        metric=metric,
        units_value=ma.units,
        units_delta=_delta_unit(ma.units),
        reference_plane=ma.reference_plane,
        channel_pair=ma.channel_pair,
        reduction_kind=red,
        delta_available=True,
        common_freqs_hz=common_f,
        values_a=vals_a,
        values_b=vals_b,
        pointwise_deltas=deltas,
        worst_a=c_wa,
        worst_b=c_wb,
        worst_delta=w_delta,
        limiting_freq_a_hz=c_fa,
        limiting_temp_a_c=c_ta,
        limiting_freq_b_hz=c_fb,
        limiting_temp_b_c=c_tb,
        evidence_qual_a=ma.evidence_qualification,
        evidence_qual_b=mb.evidence_qualification,
        delta_qualification=_combine_qual(ma.evidence_qualification, mb.evidence_qualification),
    )


def compare_as_evaluated(
    rec_a: SharedEvaluationRecord,
    rec_b: SharedEvaluationRecord,
    *,
    decision_note: DecisionNote | None = None,
) -> ComparisonRecord:
    """Compare two SharedEvaluationRecords in their original evaluated conditions."""
    diffs: list[str] = []
    ca, cb = rec_a.effective_conditions, rec_b.effective_conditions
    for key, label in (
        ("rbw_hz", "RBW"),
        ("rtbw_hz", "RTBW"),
        ("snr_min_db", "Reference SNR"),
        ("temp_corners_cascade_c", "Cascade temperatures"),
        ("max_blocker_dbm", "Max blocker"),
        ("linearity_mode", "Linearity mode"),
    ):
        if ca.get(key) != cb.get(key):
            diffs.append(f"{label}: {ca.get(key)} vs {cb.get(key)}")
    if ca.get("blocker_eval_mode", "same_state") != cb.get("blocker_eval_mode", "same_state"):
        diffs.append(
            f"Blocker eval mode: {ca.get('blocker_eval_mode', 'same_state')} vs {cb.get('blocker_eval_mode', 'same_state')}"
        )

    metrics = {
        m: _compare_metric_pair(m, rec_a, rec_b, strict_conditions=True)
        for m in rec_a.metrics
        if m in rec_b.metrics
    }
    return ComparisonRecord(
        mode="as_evaluated",
        replay_capability="inspection_only",
        design_a_id=rec_a.design_id,
        design_a_name=rec_a.design_name,
        content_revision_a=rec_a.content_revision,
        full_evaluation_id_a=rec_a.full_evaluation_id,
        design_b_id=rec_b.design_id,
        design_b_name=rec_b.design_name,
        content_revision_b=rec_b.content_revision,
        full_evaluation_id_b=rec_b.full_evaluation_id,
        effective_conditions_a=dict(rec_a.effective_conditions),
        effective_conditions_b=dict(rec_b.effective_conditions),
        condition_differences=diffs,
        metrics=metrics,
        target_rows_a=list(rec_a.target_rows),
        target_rows_b=list(rec_b.target_rows),
        decision_note=decision_note,
    )


def compare_common_scenario_with_details(
    doc_a: DesignDocument,
    doc_b: DesignDocument,
    *,
    common_scenario: EvaluationScenario,
    governing_targets: DesignRequirements,
    decision_note: DecisionNote | None = None,
    embed_snapshots: bool = True,
    mode: Literal["guided", "legacy"] = "guided",
) -> tuple[
    ComparisonRecord,
    tuple[SharedEvaluationRecord, CascadeResult, CoherenceResult, ADCInterfaceResult | None, ComplianceResult],
    tuple[SharedEvaluationRecord, CascadeResult, CoherenceResult, ADCInterfaceResult | None, ComplianceResult],
    ChainDiffResult | None,
]:
    """Evaluate both designs on one shared grid and return (ComparisonRecord, details_a, details_b, chain_diff)."""
    snap_a: DesignDocument | None = None
    snap_b: DesignDocument | None = None
    if embed_snapshots:
        arts_a, binds_a, unres_a = embed_chain_artifacts(
            doc_a.chain, existing_artifacts=doc_a.artifacts, existing_bindings=doc_a.evidence_bindings
        )
        arts_b, binds_b, unres_b = embed_chain_artifacts(
            doc_b.chain, existing_artifacts=doc_b.artifacts, existing_bindings=doc_b.evidence_bindings
        )
        if unres_a or unres_b:
            raise FileNotFoundError(
                f"Cannot create replayable snapshot due to unresolved external assets: {unres_a + unres_b}"
            )
        snap_a = doc_a.model_copy(update={"artifacts": arts_a, "evidence_bindings": binds_a}, deep=True)
        snap_b = doc_b.model_copy(update={"artifacts": arts_b, "evidence_bindings": binds_b}, deep=True)
        doc_a, doc_b = snap_a, snap_b

    _, grid_a = resolve_evaluation_grid(doc_a.chain, common_scenario)
    _, grid_b = resolve_evaluation_grid(doc_b.chain, common_scenario)
    shared_grid = np.union1d(grid_a, grid_b)

    det_a = evaluate_design_with_details(
        doc_a,
        scenario_override=common_scenario,
        targets_override=governing_targets,
        mode=mode,
        forced_eval_grid_hz=shared_grid,
    )
    det_b = evaluate_design_with_details(
        doc_b,
        scenario_override=common_scenario,
        targets_override=governing_targets,
        mode=mode,
        forced_eval_grid_hz=shared_grid,
    )
    rec_a = det_a[0]
    rec_b = det_b[0]

    metrics = {
        m: _compare_metric_pair(m, rec_a, rec_b, strict_conditions=True)
        for m in rec_a.metrics
        if m in rec_b.metrics
    }

    stage_diff_payload: dict[str, Any] | None = None
    chain_diff_obj: ChainDiffResult | None = None
    same_lineage = doc_a.lineage_id == doc_b.lineage_id
    if same_lineage:
        eval_chain_a = _resolve_evaluation_chain(doc_a, common_scenario)
        eval_chain_b = _resolve_evaluation_chain(doc_b, common_scenario)
        sens_chain_a, *_ = _resolve_agc_eval_states(doc_a, eval_chain_a, common_scenario)
        sens_chain_b, *_ = _resolve_agc_eval_states(doc_b, eval_chain_b, common_scenario)
        sd = _assemble_chain_diff(
            sens_chain_a,
            sens_chain_b,
            shared_grid,
            det_a[1],
            det_b[1],
            ref_freq_idx=0,
            max_blocker_dbm=common_scenario.effective_p_avail_s_dbm,
        )
        chain_diff_obj = sd
        stage_diff_payload = {
            "added_ids": sd.added_ids,
            "removed_ids": sd.removed_ids,
            "bypassed_ids": sd.bypassed_ids,
            "reordered_ids": sd.reordered_ids,
            "modified_ids": sd.modified_ids,
        }

    cmp_rec = ComparisonRecord(
        mode="common_scenario",
        replay_capability="replayable" if (snap_a is not None and snap_b is not None) else "inspection_only",
        design_a_id=rec_a.design_id,
        design_a_name=rec_a.design_name,
        content_revision_a=rec_a.content_revision,
        full_evaluation_id_a=rec_a.full_evaluation_id,
        design_b_id=rec_b.design_id,
        design_b_name=rec_b.design_name,
        content_revision_b=rec_b.content_revision,
        full_evaluation_id_b=rec_b.full_evaluation_id,
        effective_conditions_a=dict(rec_a.effective_conditions),
        effective_conditions_b=dict(rec_b.effective_conditions),
        common_scenario=common_scenario,
        governing_targets=governing_targets,
        metrics=metrics,
        target_rows_a=list(rec_a.target_rows),
        target_rows_b=list(rec_b.target_rows),
        stage_diff_available=same_lineage and stage_diff_payload is not None,
        stage_diff=stage_diff_payload,
        snapshot_a=snap_a,
        snapshot_b=snap_b,
        decision_note=decision_note,
    )
    return cmp_rec, det_a, det_b, chain_diff_obj


def compare_common_scenario(
    doc_a: DesignDocument,
    doc_b: DesignDocument,
    *,
    common_scenario: EvaluationScenario,
    governing_targets: DesignRequirements,
    decision_note: DecisionNote | None = None,
    embed_snapshots: bool = True,
    mode: Literal["guided", "legacy"] = "guided",
) -> ComparisonRecord:
    """Evaluate both designs on one shared resolved grid under common_scenario & governing_targets."""
    return compare_common_scenario_with_details(
        doc_a,
        doc_b,
        common_scenario=common_scenario,
        governing_targets=governing_targets,
        decision_note=decision_note,
        embed_snapshots=embed_snapshots,
        mode=mode,
    )[0]


def _float_match(a: float | None, b: float | None, *, tol: float = 1e-9) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def replay_comparison(source: ComparisonRecord | str | Path) -> ReplayVerificationResult:
    """Replay a portable ComparisonRecord from its embedded snapshots and verify its decision basis."""
    if isinstance(source, ComparisonRecord):
        orig = source
    else:
        from corede.engine.exports import load_comparison_json

        orig = load_comparison_json(source)

    if orig.replay_capability != "replayable" or orig.snapshot_a is None or orig.snapshot_b is None:
        raise ValueError(
            "ComparisonRecord is marked 'inspection_only' (missing portable design snapshots); cannot replay."
        )
    if orig.common_scenario is None or orig.governing_targets is None:
        raise ValueError("Replayable ComparisonRecord is missing common_scenario or governing_targets.")

    discrepancies: list[str] = []
    if orig.snapshot_a.content_revision != orig.content_revision_a:
        raise ValueError(
            f"Snapshot A content_revision mismatch: expected {orig.content_revision_a[:12]}, "
            f"got {orig.snapshot_a.content_revision[:12]}."
        )
    if orig.snapshot_b.content_revision != orig.content_revision_b:
        raise ValueError(
            f"Snapshot B content_revision mismatch: expected {orig.content_revision_b[:12]}, "
            f"got {orig.snapshot_b.content_revision[:12]}."
        )

    mode_a = orig.effective_conditions_a.get("evaluation_mode")
    mode_b = orig.effective_conditions_b.get("evaluation_mode")
    if mode_a != mode_b or mode_a not in (None, "guided", "legacy"):
        raise ValueError("Replayable ComparisonRecord has inconsistent or unsupported evaluation modes.")
    def _run(mode: Literal["guided", "legacy"]) -> ComparisonRecord:
        return compare_common_scenario(
            orig.snapshot_a,
            orig.snapshot_b,
            common_scenario=orig.common_scenario,
            governing_targets=orig.governing_targets,
            decision_note=orig.decision_note,
            embed_snapshots=True,
            mode=mode,
        )

    replayed = _run(mode_a or "guided")
    cur_ver = get_solver_code_revision()
    ver_changed = cur_ver != orig.solver_version
    if ver_changed:
        discrepancies.append(f"Solver version changed: recorded={orig.solver_version}, replay={cur_ver}.")
    elif mode_a is None:
        recorded_ids = (orig.full_evaluation_id_a, orig.full_evaluation_id_b)
        if recorded_ids != (replayed.full_evaluation_id_a, replayed.full_evaluation_id_b):
            # Older exports did not record the mode. Their evaluation IDs include it.
            legacy = _run("legacy")
            if recorded_ids == (legacy.full_evaluation_id_a, legacy.full_evaluation_id_b):
                replayed = legacy
    else:
        if orig.full_evaluation_id_a != replayed.full_evaluation_id_a:
            discrepancies.append("Candidate A full evaluation ID mismatch.")
        if orig.full_evaluation_id_b != replayed.full_evaluation_id_b:
            discrepancies.append("Candidate B full evaluation ID mismatch.")

    for m_name in sorted(replayed.metrics.keys() - orig.metrics.keys()):
        discrepancies.append(f"Metric '{m_name}' missing from recorded comparison.")
    for m_name, m_orig in orig.metrics.items():
        m_rep = replayed.metrics.get(m_name)
        if m_rep is None:
            discrepancies.append(f"Metric '{m_name}' missing on replay.")
            continue
        if m_orig.delta_available != m_rep.delta_available:
            discrepancies.append(
                f"Metric '{m_name}' delta_available mismatch: {m_orig.delta_available} vs {m_rep.delta_available}."
            )
        for field in ("metric", "units_value", "units_delta", "reference_plane", "channel_pair", "reduction_kind"):
            if getattr(m_orig, field) != getattr(m_rep, field):
                discrepancies.append(f"Metric '{m_name}' {field} mismatch.")
        if not _float_match(m_orig.worst_a, m_rep.worst_a):
            discrepancies.append(f"Metric '{m_name}' worst_a mismatch: {m_orig.worst_a} vs {m_rep.worst_a}.")
        if not _float_match(m_orig.worst_b, m_rep.worst_b):
            discrepancies.append(f"Metric '{m_name}' worst_b mismatch: {m_orig.worst_b} vs {m_rep.worst_b}.")
        if not _float_match(m_orig.worst_delta, m_rep.worst_delta):
            discrepancies.append(f"Metric '{m_name}' worst_delta mismatch: {m_orig.worst_delta} vs {m_rep.worst_delta}.")
        if not _float_match(m_orig.limiting_freq_a_hz, m_rep.limiting_freq_a_hz):
            discrepancies.append(f"Metric '{m_name}' limiting_freq_a mismatch.")
        if not _float_match(m_orig.limiting_temp_a_c, m_rep.limiting_temp_a_c):
            discrepancies.append(f"Metric '{m_name}' limiting_temp_a mismatch.")
        if not _float_match(m_orig.limiting_freq_b_hz, m_rep.limiting_freq_b_hz):
            discrepancies.append(f"Metric '{m_name}' limiting_freq_b mismatch.")
        if not _float_match(m_orig.limiting_temp_b_c, m_rep.limiting_temp_b_c):
            discrepancies.append(f"Metric '{m_name}' limiting_temp_b mismatch.")
        if len(m_orig.common_freqs_hz) != len(m_rep.common_freqs_hz) or any(
            not _float_match(fa, fb) for fa, fb in zip(m_orig.common_freqs_hz, m_rep.common_freqs_hz)
        ):
            discrepancies.append(f"Metric '{m_name}' common_freqs_hz mismatch.")
        elif (
            len(m_orig.values_a) != len(m_rep.values_a)
            or any(not _float_match(va, vb) for va, vb in zip(m_orig.values_a, m_rep.values_a))
            or len(m_orig.values_b) != len(m_rep.values_b)
            or any(not _float_match(va, vb) for va, vb in zip(m_orig.values_b, m_rep.values_b))
            or len(m_orig.pointwise_deltas) != len(m_rep.pointwise_deltas)
            or any(not _float_match(va, vb) for va, vb in zip(m_orig.pointwise_deltas, m_rep.pointwise_deltas))
        ):
            discrepancies.append(f"Metric '{m_name}' pointwise series mismatch.")
        if (
            m_orig.evidence_qual_a != m_rep.evidence_qual_a
            or m_orig.evidence_qual_b != m_rep.evidence_qual_b
            or m_orig.delta_qualification != m_rep.delta_qualification
        ):
            discrepancies.append(f"Metric '{m_name}' evidence qualification changed.")

    for label, rows_o, rows_r in (
        ("A", orig.target_rows_a, replayed.target_rows_a),
        ("B", orig.target_rows_b, replayed.target_rows_b),
    ):
        map_r = {r.metric: r for r in rows_r}
        recorded_metrics = {r.metric for r in rows_o}
        if len(recorded_metrics) != len(rows_o):
            discrepancies.append(f"Candidate {label} has duplicate recorded target rows.")
        for metric in sorted(map_r.keys() - recorded_metrics):
            discrepancies.append(f"Target row {label}.{metric} missing from recorded comparison.")
        for ro in rows_o:
            rr = map_r.get(ro.metric)
            if rr is None:
                discrepancies.append(f"Target row {label}.{ro.metric} missing on replay.")
                continue
            if ro.status != rr.status:
                discrepancies.append(f"Target {label}.{ro.metric} verdict mismatch: {ro.status.value} vs {rr.status.value}.")
            if not _float_match(ro.nominal_value, rr.nominal_value):
                discrepancies.append(f"Target {label}.{ro.metric} value mismatch: {ro.nominal_value} vs {rr.nominal_value}.")
            if not _float_match(ro.nominal_margin, rr.nominal_margin):
                discrepancies.append(f"Target {label}.{ro.metric} margin mismatch: {ro.nominal_margin} vs {rr.nominal_margin}.")
            if not _float_match(ro.limiting_freq_hz, rr.limiting_freq_hz):
                discrepancies.append(f"Target {label}.{ro.metric} limiting_freq_hz mismatch.")
            if not _float_match(ro.limiting_temp_c, rr.limiting_temp_c):
                discrepancies.append(f"Target {label}.{ro.metric} limiting_temp_c mismatch.")
            if ro.evidence_qualification != rr.evidence_qualification or ro.evidence_status != rr.evidence_status:
                discrepancies.append(f"Target {label}.{ro.metric} evidence qualification/status mismatch.")
            if ro.evaluated_conditions != rr.evaluated_conditions:
                discrepancies.append(f"Target {label}.{ro.metric} evaluated_conditions mismatch.")
            if not _float_match(ro.limit, rr.limit) or ro.operator != rr.operator:
                discrepancies.append(f"Target {label}.{ro.metric} limit mismatch.")
            for field in ("extrapolated", "partial_freq_coverage", "partial_temp_coverage", "condition_mismatch"):
                if getattr(ro, field) != getattr(rr, field):
                    discrepancies.append(f"Target {label}.{ro.metric} {field} mismatch.")

    reconciled = len(discrepancies) == 0
    return ReplayVerificationResult(
        reconciled=reconciled,
        decision_basis_reproduced=reconciled,
        solver_version_changed=ver_changed,
        original_solver_version=orig.solver_version,
        replay_solver_version=cur_ver,
        discrepancies=discrepancies,
        replayed_record=replayed,
        decision_note=orig.decision_note,
    )
