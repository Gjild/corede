"""Shared resolved evaluation orchestrator for browser, CLI, reports, and exports.

Zero NiceGUI imports.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from corede.engine.budget import compute_supply_rail_rollup
from corede.engine.cascade import (
    ADCInterfaceResult,
    CascadeResult,
    _combine_worst_case_cascade,
    apply_agc_state,
    classify_chain_topology,
    evaluate_adc_headroom_corners,
    evaluate_adc_interface,
    evaluate_cascade,
    validate_chain_topology,
)
from corede.engine.coherence import (
    CoherenceResult,
    _combine_worst_case_coherence,
    evaluate_coherence,
)
from corede.engine.compliance import ComplianceResult, ComplianceRow, ComplianceStatus, evaluate_compliance
from corede.engine.document import DesignDocument, DesignRequirements, EvaluationScenario
from corede.engine.evidence import ArtifactMaterializer
from corede.engine.identity import (
    EvaluationIdentity,
    build_chain_digest,
    build_coherence_scenario_payload,
    build_evaluation_identity,
    canonical_digest,
    get_solver_version,
    resolve_eval_temp_corners,
)
from corede.engine.models import (
    T_REF_C,
    AuditWarning,
    Chain,
    ConservatismConfig,
    WarningSeverity,
    generate_adaptive_freq_grid,
)

GUIDED_EVALUATED_TARGETS: frozenset[str] = frozenset(
    {"MDS", "FIELD_SENSITIVITY", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM",
     "MIXER_SPUR_SUPPRESSION"}
)


def _resolve_agc_eval_states(
    doc: DesignDocument,
    base_chain: Chain,
    eff_scenario: EvaluationScenario,
) -> tuple[Chain, str | None, Chain, str | None, list[AuditWarning]]:
    """Resolve sensitivity and blocker chains for ``same_state`` vs ``agc_mitigated`` evaluation."""
    if eff_scenario.blocker_eval_mode == "same_state":
        return base_chain, None, base_chain, None, []
    if not doc.agc_states:
        w = AuditWarning(
            code="AGC_MITIGATED_NO_STATES",
            severity=WarningSeverity.WARNING,
            message=(
                "blocker_eval_mode='agc_mitigated' requested, but DesignDocument.agc_states is empty; "
                "falling back to base chain for both sensitivity and blocker evaluation."
            ),
        )
        return base_chain, None, base_chain, None, [w]
    by_name = {st.name: st for st in doc.agc_states}
    sens_name = doc.sensitivity_state_name or doc.agc_states[0].name
    blk_name = doc.blocker_state_name or doc.agc_states[-1].name
    sens_state = by_name[sens_name]
    blk_state = by_name[blk_name]
    return (
        apply_agc_state(base_chain, sens_state),
        sens_name,
        apply_agc_state(base_chain, blk_state),
        blk_name,
        [],
    )


class MetricSeriesRecord(BaseModel):
    """Machine-readable series or scalar metric with scope, plane, and evidence status."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    metric: str
    units: str
    reference_plane: str
    channel_pair: str | None = None
    freqs_hz: list[float]
    values: list[float | None]
    evaluated_temps_c: list[float]
    evidence_status: str
    evidence_qualification: Literal[
        "supported",
        "assumption_qualified",
        "provisional",
        "incomplete",
        "invalid",
        "not_applicable",
    ]
    sources_used: dict[str, str] = Field(default_factory=dict)
    unavailable_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_sample_count(self) -> MetricSeriesRecord:
        if len(self.freqs_hz) != len(self.values):
            raise ValueError("Metric series must have a value or null for every frequency.")
        return self


class ArrayEvaluationSummary(BaseModel):
    """Resolved array configuration and guided-scope check."""

    model_config = ConfigDict(extra="forbid")

    n_antennas: int
    n_channels: int
    array_mode: Literal["simultaneous", "time_multiplexed"]
    in_guided_scope: bool
    scope_note: str | None = None


class StageEvidenceSummary(BaseModel):
    """Per-stage evidence and NF/IIP3 provenance summary."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    name: str
    kind: str
    fidelity: str
    bypassed: bool
    nf_source_used: str
    iip3_source: str
    s_params_source: str
    is_synthetic: bool = False


class SharedEvaluationRecord(BaseModel):
    """Canonical resolved evaluation record shared across browser, CLI, HTML report, and exports."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    result_version: Literal[1] = 1
    solver_version: str = Field(default_factory=get_solver_version)
    mode: Literal["guided", "legacy"] = "guided"
    design_id: str
    lineage_id: str
    design_name: str
    content_revision: str
    full_evaluation_id: str
    full_short_id: str
    sub_identities: dict[str, EvaluationIdentity] = Field(default_factory=dict)
    effective_conditions: dict[str, Any] = Field(default_factory=dict)
    requested_grid_hz: list[float]
    evaluated_grid_hz: list[float]
    array_summary: ArrayEvaluationSummary
    metrics: dict[str, MetricSeriesRecord] = Field(default_factory=dict)
    target_rows: list[ComplianceRow] = Field(default_factory=list)
    diagnostic_rows: list[ComplianceRow] = Field(default_factory=list)
    overall_status: ComplianceStatus = ComplianceStatus.UNEVALUATED
    warnings: list[AuditWarning] = Field(default_factory=list)
    stage_evidence_summary: list[StageEvidenceSummary] = Field(default_factory=list)


def _sanitized_float_list(arr: np.ndarray | None, length: int | None = None) -> list[float | None]:
    if arr is None:
        return [None] * (length or 0)
    flat = np.asarray(arr, dtype=float).ravel()
    return [float(v) if math.isfinite(float(v)) else None for v in flat]


def resolve_evaluation_grid(
    chain: Chain,
    scenario: EvaluationScenario,
    *,
    extra_check_points_hz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve (requested_grid_hz, evaluated_grid_hz) from scenario + chain."""
    if scenario.freqs_hz is not None:
        req = np.asarray(scenario.freqs_hz, dtype=float)
    else:
        assert scenario.f_min_hz is not None and scenario.f_max_hz is not None
        req = np.linspace(float(scenario.f_min_hz), float(scenario.f_max_hz), int(scenario.n_points))

    f_lo = float(np.min(req))
    f_hi = float(np.max(req))
    if scenario.grid_mode == "adaptive":
        adap = generate_adaptive_freq_grid(
            chain,
            f_lo,
            f_hi,
            base_points=max(req.size, int(scenario.n_points)),
        )
        parts = [req, adap]
        if extra_check_points_hz is not None and extra_check_points_hz.size > 0:
            parts.append(extra_check_points_hz)
        ev = np.unique(np.round(np.concatenate(parts), decimals=3))
        ev = ev[(ev >= f_lo - 1e-3) & (ev <= f_hi + 1e-3)]
    else:
        if extra_check_points_hz is not None and extra_check_points_hz.size > 0:
            ev = np.unique(np.round(np.concatenate([req, extra_check_points_hz]), decimals=3))
        else:
            ev = req
    return req, ev


def _resolve_stage_evidence_summary(chain: Chain, casc: CascadeResult) -> list[StageEvidenceSummary]:
    out: list[StageEvidenceSummary] = []
    for st in chain.stages:
        sp_prov = st.get_param_provenance("s_params")
        i3_prov = st.get_param_provenance("iip3")
        nf_src = casc.nf_source_by_stage.get(st.id, "scalar_nf")
        out.append(
            StageEvidenceSummary(
                stage_id=st.id,
                name=st.name or st.id,
                kind=st.kind,
                fidelity=st.fidelity.value,
                bypassed=st.bypassed,
                nf_source_used=nf_src,
                iip3_source=i3_prov.source,
                s_params_source=sp_prov.source,
                is_synthetic=bool(sp_prov.is_synthetic or i3_prov.is_synthetic or st.data_origin == "synthetic_demo"),
            )
        )
    return out


def _series_qualification(
    *,
    has_invalid: bool,
    extrapolated: bool,
    unverified_source: bool,
    missing_evidence: bool,
    has_estimated: bool,
) -> Literal["supported", "assumption_qualified", "provisional", "incomplete", "invalid", "not_applicable"]:
    if has_invalid:
        return "invalid"
    if missing_evidence:
        return "incomplete"
    if extrapolated or unverified_source:
        return "provisional"
    if has_estimated:
        return "assumption_qualified"
    return "supported"


def _chain_has_estimated_for(chain: Chain, groups: tuple[str, ...]) -> bool:
    for st in chain.stages:
        if st.bypassed:
            continue
        for grp in groups:
            prov = st.get_param_provenance(grp)
            if prov.source in ("estimated", "synthetic_demo") or prov.is_synthetic:
                return True
    if chain.antenna is not None and "nf" in groups:
        if chain.antenna.get_param_provenance("s_params").source == "estimated":
            return True
    return False


def _resolve_evaluation_chain(
    doc: DesignDocument,
    scenario: EvaluationScenario,
    *,
    scratch_root: Path | str | None = None,
) -> Chain:
    materializer = ArtifactMaterializer(scratch_root=scratch_root)
    chain = materializer.resolve_chain_artifacts(doc.chain, doc.artifacts, doc.evidence_bindings)
    return chain.model_copy(update={
        "rbw_hz": float(scenario.rbw_hz),
        "rtbw_hz": float(scenario.rtbw_hz),
        "snr_min_db": float(scenario.snr_min_db),
    })


def evaluate_design_with_details(
    doc: DesignDocument,
    *,
    scenario_override: EvaluationScenario | None = None,
    targets_override: DesignRequirements | None = None,
    mode: Literal["guided", "legacy"] = "guided",
    scratch_root: Path | str | None = None,
    forced_eval_grid_hz: np.ndarray | None = None,
    spur_result: Any | None = None,
    lpi_result: Any | None = None,
    mc_result: Any | None = None,
    rail_rollup: Any | None = None,
    include_diagnostics: bool = True,
) -> tuple[SharedEvaluationRecord, CascadeResult, CoherenceResult, ADCInterfaceResult | None, ComplianceResult]:
    """Run the canonical resolved evaluation and return both the SharedEvaluationRecord and raw solver results."""
    eff_scenario = scenario_override or doc.scenario
    eff_reqs = targets_override or doc.requirements

    eval_chain = _resolve_evaluation_chain(doc, eff_scenario, scratch_root=scratch_root)

    topo_errors = validate_chain_topology(eval_chain)
    if topo_errors:
        raise ValueError(" ".join(topo_errors))
    topo_info = classify_chain_topology(eval_chain)

    req_grid, ev_grid = resolve_evaluation_grid(eval_chain, eff_scenario)
    if forced_eval_grid_hz is not None:
        ev_grid = np.asarray(forced_eval_grid_hz, dtype=float)

    cfg = eff_scenario.conservatism
    eff_lin = eff_scenario.linearity_mode or cfg.linearity_mode
    cfg_eval = cfg.model_copy(update={"linearity_mode": eff_lin})
    eff_p_avail = eff_scenario.effective_p_avail_s_dbm

    sens_chain, sens_state_name, blk_chain, blk_state_name, agc_warnings = _resolve_agc_eval_states(
        doc, eval_chain, eff_scenario
    )

    # Resolve temperature corners
    if eff_scenario.temp_corners_c is not None and len(eff_scenario.temp_corners_c) > 1:
        corners = tuple(float(t) for t in eff_scenario.temp_corners_c)
        c_list = [
            evaluate_cascade(
                sens_chain,
                ev_grid,
                p_avail_s_dbm=eff_p_avail,
                linearity_mode=eff_lin,
                temp_c=tc,
                pulse_width_s=eff_reqs.spec.pulse_width_s if eff_reqs.spec.is_pulsed_elint else None,
                pd=eff_reqs.spec.pd or 0.9,
                pfa=eff_reqs.spec.pfa or 1e-6,
                n_pulses=eff_reqs.spec.n_pulses or 1,
                conservatism=cfg_eval.model_copy(update={"temp_corner": "nom"}),
            )
            for tc in corners
        ]
        elint_extra = (
            {
                "pulse_width_s": float(eff_reqs.spec.pulse_width_s),
                "pd": float(eff_reqs.spec.pd or 0.9),
                "pfa": float(eff_reqs.spec.pfa or 1e-6),
                "n_pulses": int(eff_reqs.spec.n_pulses or 1),
            }
            if eff_reqs.spec.is_pulsed_elint and eff_reqs.spec.pulse_width_s is not None
            else None
        )
        casc_id = build_evaluation_identity(
            kind="cascade",
            chain=sens_chain,
            freqs_hz=ev_grid,
            temp_corners=corners,
            linearity_mode=eff_lin,
            conservatism=cfg_eval,
            p_avail_s_dbm=eff_p_avail,
            extra=elint_extra,
        )
        casc = _combine_worst_case_cascade(c_list, corner_temps_c=corners, eval_identity=casc_id)
    else:
        t_single = (
            float(eff_scenario.temp_corners_c[0])
            if (eff_scenario.temp_corners_c is not None and len(eff_scenario.temp_corners_c) == 1)
            else eff_scenario.temp_c
        )
        casc = evaluate_cascade(
            sens_chain,
            ev_grid,
            p_avail_s_dbm=eff_p_avail,
            linearity_mode=eff_lin,
            temp_c=t_single,
            pulse_width_s=eff_reqs.spec.pulse_width_s if eff_reqs.spec.is_pulsed_elint else None,
            pd=eff_reqs.spec.pd or 0.9,
            pfa=eff_reqs.spec.pfa or 1e-6,
            n_pulses=eff_reqs.spec.n_pulses or 1,
            conservatism=cfg_eval,
        )

    # ADC Clipping Headroom
    adc_res: ADCInterfaceResult | None = None
    adc_corners_used: list[float] = []
    headroom_ref_f = float(
        eff_scenario.headroom_ref_freq_hz
        if eff_scenario.headroom_ref_freq_hz is not None
        else ev_grid[ev_grid.size // 2]
    )
    cw_blockers = (
        list(eff_scenario.headroom_cw_blockers)
        if eff_scenario.headroom_cw_blockers
        else [(headroom_ref_f, float(eff_scenario.max_blocker_dbm))]
    )
    if blk_chain.adc is not None:
        if eff_scenario.headroom_temp_c is not None:
            adc_res = evaluate_adc_interface(
                blk_chain,
                ev_grid,
                cw_blockers=cw_blockers,
                barrage_psd_dbm_hz=eff_scenario.headroom_barrage_psd_dbm_hz,
                n_if_grid=eff_scenario.headroom_n_if_grid,
                temp_c=float(eff_scenario.headroom_temp_c),
                conservatism=cfg_eval,
            )
            adc_corners_used = [float(eff_scenario.headroom_temp_c)]
        elif len(casc.evaluated_temp_corners_c) > 1:
            _, adc_res, _ = evaluate_adc_headroom_corners(
                blk_chain,
                ev_grid,
                temp_corners_c=casc.evaluated_temp_corners_c,
                cw_blockers=cw_blockers,
                barrage_psd_dbm_hz=eff_scenario.headroom_barrage_psd_dbm_hz,
                n_if_grid=eff_scenario.headroom_n_if_grid,
                conservatism=cfg_eval,
            )
            adc_corners_used = [float(t) for t in casc.evaluated_temp_corners_c]
        else:
            t_hr = float(casc.evaluated_temp_corners_c[0])
            adc_res = evaluate_adc_interface(
                blk_chain,
                ev_grid,
                cw_blockers=cw_blockers,
                barrage_psd_dbm_hz=eff_scenario.headroom_barrage_psd_dbm_hz,
                n_if_grid=eff_scenario.headroom_n_if_grid,
                temp_c=t_hr,
                conservatism=cfg_eval,
            )
            adc_corners_used = [t_hr]

    # Coherence evaluation
    arr_mode: Literal["simultaneous", "time_multiplexed"] = (
        "time_multiplexed" if doc.coherence.n_channels < doc.coherence.n_antennas else "simultaneous"
    )
    in_guided_scope = doc.coherence.n_antennas == 2 and doc.coherence.n_channels == 2 and arr_mode == "simultaneous"
    scope_note = (
        None
        if in_guided_scope
        else (
            f"Array {doc.coherence.n_antennas}-element / {doc.coherence.n_channels}-channel ({arr_mode}) "
            "is outside the guided 2-element, 2-channel simultaneous scope."
        )
    )
    array_summary = ArrayEvaluationSummary(
        n_antennas=doc.coherence.n_antennas,
        n_channels=doc.coherence.n_channels,
        array_mode=arr_mode,
        in_guided_scope=in_guided_scope,
        scope_note=scope_note,
    )

    channel_array = doc.coherence.to_channel_array(sens_chain, array_id=f"{doc.design_id}_array")
    if eff_scenario.coherence_temp_corners_c is not None and len(eff_scenario.coherence_temp_corners_c) > 0:
        eff_coh_corners: tuple[float, ...] = tuple(float(t) for t in eff_scenario.coherence_temp_corners_c)
    else:
        eff_coh_corners = tuple(float(t) for t in casc.evaluated_temp_corners_c)

    if len(eff_coh_corners) > 1:
        coh_list = [
            evaluate_coherence(
                channel_array,
                ev_grid,
                signal_power_dbm=doc.coherence.signal_power_dbm,
                field_strength_uv_m=doc.coherence.field_strength_uv_m,
                blocker_power_dbm=doc.coherence.blocker_power_dbm,
                temp_c=tc,
                conservatism=cfg_eval.model_copy(update={"temp_corner": "nom"}),
            )
            for tc in eff_coh_corners
        ]
        coh_id = build_evaluation_identity(
            kind="coherence",
            chain=sens_chain,
            freqs_hz=ev_grid,
            temp_corners=eff_coh_corners,
            conservatism=cfg_eval,
            scenario_label=f"ChannelArray:{channel_array.id}",
            scenario_payload=build_coherence_scenario_payload(
                channel_array,
                signal_power_dbm=doc.coherence.signal_power_dbm,
                blocker_power_dbm=doc.coherence.blocker_power_dbm,
                field_strength_uv_m=doc.coherence.field_strength_uv_m,
            ),
        )
        coh = _combine_worst_case_coherence(coh_list, eff_coh_corners, coh_id)
    else:
        coh = evaluate_coherence(
            channel_array,
            ev_grid,
            signal_power_dbm=doc.coherence.signal_power_dbm,
            field_strength_uv_m=doc.coherence.field_strength_uv_m,
            blocker_power_dbm=doc.coherence.blocker_power_dbm,
            temp_c=eff_coh_corners[0],
            conservatism=cfg_eval,
        )

    # Unified governing vs. diagnostic compliance
    enabled_list = list(eff_reqs.enabled_targets)
    required_spur_drive = eff_reqs.spec.mixer_spur_input_dbm
    if "MIXER_SPUR_SUPPRESSION" in enabled_list and required_spur_drive is not None:
        from corede.engine.spurs import analyze_spurs

        # A cached diagnostic can describe a different gain state or scenario override.
        spur_result = analyze_spurs(
            sens_chain, ev_grid, p_rf_dbm=required_spur_drive,
            temp_c=float(casc.evaluated_temp_corners_c[0]), conservatism=cfg_eval,
            blocker_tone=doc.effective_audit_settings.mixer_spur_blocker,
        )
    comp = evaluate_compliance(
        sens_chain,
        ev_grid,
        spec=eff_reqs.spec,
        cascade_result=casc,
        mc_result=mc_result,
        rail_rollup=rail_rollup or compute_supply_rail_rollup(sens_chain, channel_multiplier=doc.coherence.n_channels),
        spur_result=spur_result,
        lpi_result=lpi_result,
        conservatism=cfg_eval,
        max_blocker_dbm=eff_scenario.max_blocker_dbm,
        enabled_targets=set(enabled_list),
        target_temp_scopes_c=eff_reqs.target_temp_scopes_c or None,
        coherence_result=coh,
        rf_delay_phase_limit_deg=eff_reqs.max_rf_delay_phase_deg,
        rf_delay_rtbw_hz=eff_reqs.rf_delay_rtbw_hz,
        adc_interface=adc_res,
        min_adc_headroom_db=eff_reqs.min_adc_headroom_db,
        require_evidenced_for_unqualified_pass=(mode == "guided"),
        include_diagnostics=include_diagnostics,
    )

    gov_rows: list[ComplianceRow] = []
    for row in comp.governing_rows:
        if (
            mode == "guided"
            and row.status == ComplianceStatus.UNEVALUATED
            and row.metric not in GUIDED_EVALUATED_TARGETS
            and "outside the guided" not in (row.note or "")
        ):
            base_note = (row.note or "").strip()
            suffix = "Target is outside the guided core solver; run the corresponding audit to evaluate."
            row = row.model_copy(
                update={
                    "note": f"{base_note} ({suffix})" if base_note else suffix,
                }
            )
        gov_rows.append(row)

    present_gov = {r.metric for r in gov_rows}
    for out_t in enabled_list:
        if out_t not in present_gov:
            gov_rows.append(
                ComplianceRow(
                    metric=out_t,
                    operator="<=",
                    limit=None,
                    unit="n/a",
                    margin_unit="n/a",
                    status=ComplianceStatus.UNEVALUATED,
                    role="governing",
                    evaluated_conditions="No configured limit on RequirementSpec",
                    required_conditions="Enabled on DesignRequirements",
                    evidence_status="NO_LIMIT_CONFIGURED",
                    evidence_qualification="incomplete",
                    note=f"Target '{out_t}' is outside the guided core evaluation set or has no configured limit.",
                )
            )
    diag_rows = list(comp.diagnostic_rows)
    comp = comp.model_copy(update={"rows": [*gov_rows, *diag_rows]})

    # Metric series records
    freqs_list = [float(f) for f in ev_grid]
    eval_temps_list = [float(t) for t in casc.evaluated_temp_corners_c]
    has_osc = bool(np.any(casc.oscillation_hazard_mask))
    gain_extrap = bool(casc.gain_extrapolated_mask is not None and np.any(casc.gain_extrapolated_mask))
    noise_extrap = bool(casc.noise_extrapolated_mask is not None and np.any(casc.noise_extrapolated_mask))
    noise_unver = bool(casc.noise_source_unverified_stages)
    iip3_missing = bool(casc.iip3_missing_stages)
    iip3_extrap = bool(casc.iip3_extrapolated_stages)

    est_sp = _chain_has_estimated_for(eval_chain, ("s_params",))
    est_nf = _chain_has_estimated_for(eval_chain, ("s_params", "nf"))
    est_sfdr3 = _chain_has_estimated_for(eval_chain, ("s_params", "nf", "iip3"))

    metrics: dict[str, MetricSeriesRecord] = {
        "G_T": MetricSeriesRecord(
            metric="G_T",
            units="dB",
            reference_plane="antenna_to_load",
            freqs_hz=freqs_list,
            values=_sanitized_float_list(casc.g_t_tot_db),
            evaluated_temps_c=eval_temps_list,
            evidence_status="EXTRAPOLATED" if gain_extrap else ("ESTIMATED" if est_sp else "IN_COVERAGE"),
            evidence_qualification=_series_qualification(
                has_invalid=has_osc or not np.all(np.isfinite(casc.g_t_tot_db)),
                extrapolated=gain_extrap,
                unverified_source=False,
                missing_evidence=False,
                has_estimated=est_sp,
            ),
            sources_used={st.id: st.get_param_provenance("s_params").source for st in eval_chain.stages},
        ),
        "NF_IEEE": MetricSeriesRecord(
            metric="NF_IEEE",
            units="dB",
            reference_plane="antenna_to_load_290K",
            freqs_hz=freqs_list,
            values=_sanitized_float_list(casc.nf_ieee_db),
            evaluated_temps_c=eval_temps_list,
            evidence_status=(
                "EXTRAPOLATED" if noise_extrap else ("SOURCE_UNVERIFIED" if noise_unver else ("ESTIMATED" if est_nf else "IN_COVERAGE"))
            ),
            evidence_qualification=_series_qualification(
                has_invalid=has_osc or not np.all(np.isfinite(casc.nf_ieee_db)),
                extrapolated=noise_extrap,
                unverified_source=noise_unver,
                missing_evidence=False,
                has_estimated=est_nf,
            ),
            sources_used=dict(casc.nf_source_by_stage),
        ),
        "MDS": MetricSeriesRecord(
            metric="MDS",
            units="dBm",
            reference_plane="antenna_available_input",
            freqs_hz=freqs_list,
            values=_sanitized_float_list(casc.mds_rbw_dbm),
            evaluated_temps_c=eval_temps_list,
            evidence_status=(
                "EXTRAPOLATED" if noise_extrap else ("SOURCE_UNVERIFIED" if noise_unver else ("ESTIMATED" if est_nf else "IN_COVERAGE"))
            ),
            evidence_qualification=_series_qualification(
                has_invalid=has_osc or not np.all(np.isfinite(casc.mds_rbw_dbm)),
                extrapolated=noise_extrap,
                unverified_source=noise_unver,
                missing_evidence=False,
                has_estimated=est_nf,
            ),
            sources_used=dict(casc.nf_source_by_stage),
            metadata={"rbw_hz": float(casc.rbw_hz), "snr_min_db": float(casc.snr_min_db)},
        ),
        "SFDR3": MetricSeriesRecord(
            metric="SFDR3",
            units="dB",
            reference_plane="antenna_available_input",
            freqs_hz=freqs_list,
            values=_sanitized_float_list(casc.sfdr3_thermal_db) if not (iip3_missing and np.all(~np.isfinite(casc.sfdr3_thermal_db))) else _sanitized_float_list(casc.sfdr3_thermal_db),
            evaluated_temps_c=eval_temps_list,
            evidence_status=(
                f"MISSING_IIP3 ({', '.join(casc.iip3_missing_stages)})"
                if iip3_missing
                else ("EXTRAPOLATED" if (noise_extrap or iip3_extrap) else ("SOURCE_UNVERIFIED" if noise_unver else ("ESTIMATED" if est_sfdr3 else "IN_COVERAGE")))
            ),
            evidence_qualification=_series_qualification(
                has_invalid=has_osc,
                extrapolated=(noise_extrap or iip3_extrap),
                unverified_source=noise_unver,
                missing_evidence=iip3_missing,
                has_estimated=est_sfdr3,
            ),
            sources_used={st.id: st.get_param_provenance("iip3").source for st in eval_chain.stages},
            metadata={"rbw_hz": float(casc.rbw_hz), "linearity_mode": eff_lin, "missing_stages": list(casc.iip3_missing_stages)},
        ),
    }

    if eff_reqs.spec.is_pulsed_elint and casc.mds_elint_dbm is not None:
        metrics["ELINT_MDS"] = MetricSeriesRecord(
            metric="ELINT_MDS",
            units="dBm",
            reference_plane="antenna_port",
            freqs_hz=freqs_list,
            values=_sanitized_float_list(casc.mds_elint_dbm),
            evaluated_temps_c=eval_temps_list,
            evidence_status="EXTRAPOLATED" if noise_extrap else ("SOURCE_UNVERIFIED" if noise_unver else ("ESTIMATED" if est_nf else "IN_COVERAGE")),
            evidence_qualification=_series_qualification(
                has_invalid=has_osc,
                extrapolated=noise_extrap,
                unverified_source=noise_unver,
                missing_evidence=[],
                has_estimated=est_nf,
            ),
            sources_used={st.id: st.get_param_provenance("nf").source for st in sens_chain.stages},
            metadata={
                "pulse_width_s": float(eff_reqs.spec.pulse_width_s or 0.0),
                "pd": float(eff_reqs.spec.pd or 0.9),
                "pfa": float(eff_reqs.spec.pfa or 1e-6),
                "n_pulses": int(eff_reqs.spec.n_pulses or 1),
            },
        )

    # ADC Clipping Headroom metric
    if eval_chain.adc is None or adc_res is None:
        metrics["ADC_CLIPPING_HEADROOM"] = MetricSeriesRecord(
            metric="ADC_CLIPPING_HEADROOM",
            units="dB",
            reference_plane="adc_die_pins",
            freqs_hz=[headroom_ref_f],
            values=[None],
            evaluated_temps_c=[],
            evidence_status="UNAVAILABLE",
            evidence_qualification="incomplete",
            unavailable_reason="No ADC endpoint attached to chain.",
        )
    else:
        hr_avail = adc_res.headroom_available and math.isfinite(adc_res.clipping_margin_hard_db)
        hr_extrap = (adc_res.stimulus_evidence_status != "IN_COVERAGE") or (adc_res.wideband_noise_evidence_status != "IN_COVERAGE")
        metrics["ADC_CLIPPING_HEADROOM"] = MetricSeriesRecord(
            metric="ADC_CLIPPING_HEADROOM",
            units="dB",
            reference_plane="adc_die_pins",
            freqs_hz=[headroom_ref_f],
            values=[float(adc_res.clipping_margin_hard_db) if hr_avail else None],
            evaluated_temps_c=[float(adc_res.evaluated_temp_c)] if adc_res.evaluated_temp_c is not None else adc_corners_used,
            evidence_status=(
                "UNAVAILABLE"
                if not hr_avail
                else (
                    f"stimulus={adc_res.stimulus_evidence_status}; wideband={adc_res.wideband_noise_evidence_status}"
                    if hr_extrap
                    else ("ESTIMATED" if est_nf else "IN_COVERAGE")
                )
            ),
            evidence_qualification=_series_qualification(
                has_invalid=not hr_avail,
                extrapolated=hr_extrap,
                unverified_source=noise_unver,
                missing_evidence=False,
                has_estimated=est_nf,
            ),
            unavailable_reason=adc_res.headroom_unavailable_reason,
            metadata={
                "adc_id": eval_chain.adc.id,
                "adc_fs_hz": float(eval_chain.adc.fs_hz),
                "adc_bw_hz": float(eval_chain.adc.f_adc_bw_hz),
                "cw_blockers": cw_blockers,
                "barrage_psd_dbm_hz": eff_scenario.headroom_barrage_psd_dbm_hz,
                "v_rms_noise_v": float(adc_res.v_rms_noise_v) if math.isfinite(adc_res.v_rms_noise_v) else None,
                "v_pk_hard_v": float(adc_res.v_pk_hard_v) if math.isfinite(adc_res.v_pk_hard_v) else None,
                "v_fs_die_pk_v": float(adc_res.v_fs_die_pk_v),
                "affected_stages": list(adc_res.affected_stages),
                "noise_grid_hz": [float(x) for x in adc_res.noise_grid_hz] if adc_res.noise_grid_hz is not None else [],
                "tuned_freqs_rf_hz": [float(x) for x in ev_grid],
                "limiting_temp_c": (
                    float(adc_res.evaluated_temp_c)
                    if adc_res.evaluated_temp_c is not None
                    else (float(adc_corners_used[0]) if adc_corners_used else None)
                ),
            },
        )

    # Coherence metrics
    ch_pair = f"ch0-ch{doc.coherence.n_channels - 1}" if doc.coherence.n_channels >= 2 else "ch0"
    coh_temps = [float(t) for t in coh.evaluated_temp_corners_c]
    skew_vals = _sanitized_float_list(coh.clock_skew_phase_deg)
    skew_worst_temps = (
        [float(t) for t in coh.worst_corner_temp_c["clock_skew"]]
        if coh.worst_corner_temp_c and "clock_skew" in coh.worst_corner_temp_c
        else None
    )
    skew_lim_temp: float | None = None
    if coh.clock_skew_available and skew_vals:
        valid_skew = [(i, v) for i, v in enumerate(skew_vals) if v is not None]
        if valid_skew:
            max_i = max(valid_skew, key=lambda item: item[1])[0]
            if skew_worst_temps is not None and max_i < len(skew_worst_temps):
                skew_lim_temp = float(skew_worst_temps[max_i])
            elif len(coh_temps) == 1:
                skew_lim_temp = float(coh_temps[0])

    rf_del_vec = doc.coherence.per_channel_rf_delay_s
    rf_delay_spread_s = float(max(rf_del_vec) - min(rf_del_vec)) if rf_del_vec and len(rf_del_vec) >= 2 else 0.0

    metrics["CLOCK_SKEW_PHASE"] = MetricSeriesRecord(
        metric="CLOCK_SKEW_PHASE",
        units="deg",
        reference_plane="adc_input",
        channel_pair=ch_pair,
        freqs_hz=freqs_list,
        values=skew_vals,
        evaluated_temps_c=coh_temps,
        evidence_status="UNAVAILABLE" if not coh.clock_skew_available else "IN_COVERAGE",
        evidence_qualification="incomplete" if not coh.clock_skew_available else "assumption_qualified",
        unavailable_reason=coh.clock_skew_unavailable_reason,
        metadata={
            "adc_input_freqs_hz": [float(f) for f in casc.freqs_if_hz],
            "worst_corner_temp_c": skew_worst_temps,
            "limiting_temp_c": skew_lim_temp,
        },
    )
    metrics["RF_DELAY_PHASE"] = MetricSeriesRecord(
        metric="RF_DELAY_PHASE",
        units="deg",
        reference_plane="rf_coax_rtbw_half",
        channel_pair=ch_pair,
        freqs_hz=freqs_list,
        values=_sanitized_float_list(coh.rf_coax_slope_phase_deg),
        evaluated_temps_c=coh_temps,
        evidence_status="IN_COVERAGE",
        evidence_qualification="assumption_qualified",
        metadata={
            "rtbw_hz": float(casc.rtbw_hz),
            "rf_delay_spread_s": rf_delay_spread_s,
            "formula": "360 * (RTBW / 2) * delta_tau_RF",
        },
    )

    for metric in ("G_T", "NF_IEEE", "MDS", "SFDR3", "ELINT_MDS"):
        corners = casc.worst_corner_temp_c.get("MDS" if metric == "ELINT_MDS" else metric)
        if metric in metrics and corners is not None:
            metrics[metric].metadata["worst_corner_temp_c"] = _sanitized_float_list(corners)

    all_warnings = list(agc_warnings)
    all_warnings.extend(casc.warnings)
    if adc_res is not None:
        all_warnings.extend(adc_res.warnings)
    all_warnings.extend(coh.warnings)
    all_warnings.extend(comp.warnings)
    if spur_result is not None:
        all_warnings.extend(spur_result.warnings)
    if mode == "guided" and not in_guided_scope and scope_note is not None:
        all_warnings.append(
            AuditWarning(
                code="GUIDED_ARRAY_OUT_OF_SCOPE",
                severity=WarningSeverity.WARNING,
                message=scope_note,
            )
        )

    # Deduplicate warnings
    seen_w: set[tuple[str, str | None, float | None, str]] = set()
    dedup_w: list[AuditWarning] = []
    for w in all_warnings:
        sig = (w.code, w.stage_id, w.freq_hz, w.message)
        if sig not in seen_w:
            seen_w.add(sig)
            dedup_w.append(w)

    eff_conds: dict[str, Any] = {
        "evaluation_mode": mode,
        "rbw_hz": float(eff_scenario.rbw_hz),
        "rtbw_hz": float(eff_scenario.rtbw_hz),
        "snr_min_db": float(eff_scenario.snr_min_db),
        "grid_mode": eff_scenario.grid_mode,
        "temp_corners_cascade_c": eval_temps_list,
        "temp_corners_coherence_c": coh_temps,
        "temp_corners_headroom_c": adc_corners_used,
        "p_avail_s_dbm": float(eff_p_avail),
        "max_blocker_dbm": float(eff_scenario.max_blocker_dbm),
        "linearity_mode": eff_lin,
        "conservatism_preset": cfg_eval.preset_name,
        "headroom_ref_freq_hz": headroom_ref_f,
        "headroom_cw_blockers": cw_blockers,
        "headroom_barrage_psd_dbm_hz": eff_scenario.headroom_barrage_psd_dbm_hz,
        "blocker_eval_mode": eff_scenario.blocker_eval_mode,
        "assumption_sources": dict(eff_scenario.assumption_sources),
        "topology": topo_info.model_dump(mode="python"),
    }
    if eff_scenario.blocker_eval_mode == "agc_mitigated":
        eff_conds["sensitivity_state_name"] = sens_state_name
        eff_conds["blocker_state_name"] = blk_state_name
        eff_conds["sensitivity_chain_digest"] = build_chain_digest(sens_chain)[0]
        eff_conds["blocker_chain_digest"] = build_chain_digest(blk_chain)[0]

    sub_ids: dict[str, EvaluationIdentity] = {}
    if casc.eval_identity is not None:
        sub_ids["cascade"] = casc.eval_identity
    if adc_res is not None and adc_res.eval_identity is not None:
        sub_ids["adc_headroom"] = adc_res.eval_identity
    if coh.eval_identity is not None:
        sub_ids["coherence"] = coh.eval_identity

    req_id_payload: dict[str, Any] = {
        "spec": eff_reqs.spec.model_dump(mode="python"),
        "enabled_targets": sorted(eff_reqs.enabled_targets),
        "target_temp_scopes_c": eff_reqs.target_temp_scopes_c,
        "max_rf_delay_phase_deg": eff_reqs.max_rf_delay_phase_deg,
        "rf_delay_rtbw_hz": eff_reqs.rf_delay_rtbw_hz,
    }
    if eff_reqs.min_adc_headroom_db is not None:
        req_id_payload["min_adc_headroom_db"] = float(eff_reqs.min_adc_headroom_db)

    scenario_id_payload: dict[str, Any] = {
        "mode": mode,
        "coherence": build_coherence_scenario_payload(
            channel_array,
            signal_power_dbm=doc.coherence.signal_power_dbm,
            blocker_power_dbm=doc.coherence.blocker_power_dbm,
            field_strength_uv_m=doc.coherence.field_strength_uv_m,
        ),
        "headroom": {
            "ref_freq_hz": headroom_ref_f,
            "cw_blockers": cw_blockers,
            "barrage_psd_dbm_hz": eff_scenario.headroom_barrage_psd_dbm_hz,
            "corners_c": adc_corners_used,
            "n_if_grid": eff_scenario.headroom_n_if_grid,
        },
        "requirements": req_id_payload,
    }
    if eff_scenario.blocker_eval_mode == "agc_mitigated":
        scenario_id_payload["agc_mitigated"] = {
            "sensitivity_state_name": sens_state_name,
            "blocker_state_name": blk_state_name,
            "sensitivity_chain_digest": eff_conds["sensitivity_chain_digest"],
            "blocker_chain_digest": eff_conds["blocker_chain_digest"],
        }

    shared_id = build_evaluation_identity(
        kind="shared_evaluation",
        chain=eval_chain,
        freqs_hz=ev_grid,
        temp_corners=casc.evaluated_temp_corners_c,
        linearity_mode=eff_lin,
        conservatism=cfg_eval,
        p_avail_s_dbm=eff_p_avail,
        scenario_label=doc.name,
        scenario_payload=scenario_id_payload,
        extra={
            "solver_version": get_solver_version(),
            "sub_full_fps": {k: v.full_fingerprint for k, v in sorted(sub_ids.items())},
        },
    )

    record = SharedEvaluationRecord(
        mode=mode,
        design_id=doc.design_id,
        lineage_id=doc.lineage_id,
        design_name=doc.name,
        content_revision=doc.content_revision,
        full_evaluation_id=shared_id.full_fingerprint,
        full_short_id=shared_id.full_short_id,
        sub_identities=sub_ids,
        effective_conditions=eff_conds,
        requested_grid_hz=[float(x) for x in req_grid],
        evaluated_grid_hz=freqs_list,
        array_summary=array_summary,
        metrics=metrics,
        target_rows=gov_rows,
        diagnostic_rows=diag_rows,
        overall_status=comp.overall_status,
        warnings=dedup_w,
        stage_evidence_summary=_resolve_stage_evidence_summary(eval_chain, casc),
    )
    return record, casc, coh, adc_res, comp


def evaluate_design(
    doc: DesignDocument,
    *,
    scenario_override: EvaluationScenario | None = None,
    targets_override: DesignRequirements | None = None,
    mode: Literal["guided", "legacy"] = "guided",
    scratch_root: Path | str | None = None,
) -> SharedEvaluationRecord:
    """Run the canonical resolved evaluation shared by browser, CLI, reports, and exports."""
    record, *_ = evaluate_design_with_details(
        doc,
        scenario_override=scenario_override,
        targets_override=targets_override,
        mode=mode,
        scratch_root=scratch_root,
    )
    return record


def verify_precomputed_record(
    record: SharedEvaluationRecord,
    doc: DesignDocument,
    *,
    scenario_override: EvaluationScenario | None = None,
    targets_override: DesignRequirements | None = None,
    mode: Literal["guided", "legacy"] = "guided",
) -> None:
    """Verify that a precomputed SharedEvaluationRecord matches the current design & scenario."""
    expected = evaluate_design(
        doc,
        scenario_override=scenario_override,
        targets_override=targets_override,
        mode=mode,
    )
    if record.full_evaluation_id != expected.full_evaluation_id:
        raise ValueError(
            f"Precomputed SharedEvaluationRecord is stale: "
            f"actual={record.full_short_id} vs expected={expected.full_short_id}."
        )
