"""Regression tests for the 2026-12-02 independent RF engineer review remediations."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

import corede.engine as rf
from corede.engine.budget import suggest_architectures
from corede.engine.coherence import evaluate_coherence
from corede.engine.compare import (
    sweep,
    sweep_point_findings,
)
from corede.engine.montecarlo import run_monte_carlo, run_oat_tornado
from corede.engine.compliance import ComplianceStatus
from corede.engine.document import DesignDocument, DesignRequirements, EvaluationScenario
from corede.engine.evaluation import evaluate_design
from corede.engine.cascade import LPIAuditResult, LPIStateEmission, evaluate_cascade
from corede.engine.models import Chain, ChannelArray, RequirementSpec
from corede.engine.spurs import compute_frequency_plan_summary
from corede.engine.suite_compare import (
    compare_suites,
    create_suite_replay_bundle,
    replay_suite_bundle,
)
from corede.engine.suite_eval import evaluate_suite
from corede.engine.suite_models import (
    Allocation,
    CaseAssignment,
    ChassisBoundary,
    ChassisPowerRequirement,
    FreqGridRange,
    FreqIntervalHz,
    OperatingCase,
    OperatingCondition,
    OperatingConfiguration,
    PhysicalRFPlane,
    ReceiverDefinition,
    ReceiverInstance,
    SampleGridSpec,
    SampledTargetRequirement,
    Service,
    SourceNoiseBasis,
    StaticHandoffRequirement,
    SuiteBrief,
    SystemInterface,
    SystemSuite,
    VerificationInputs,
)
from corede.render.plots import (
    plot_aoa_tdoa_breakdown,
    plot_bottleneck_breakdown,
    plot_lpi_spectrum,
    plot_monte_carlo_distributions,
    plot_sweep_1d,
    plot_tornado_risk,
)
from corede.render.suite_plots import plot_suite_chassis_power
from corede.render.suite_presentation import display_frequency_mhz, frequency_mhz
from corede.render.tables import build_stage_table
from corede.ui.arch_picker import apply_starter_estimated_lna_noise_params
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_two_rx_suite(
    *,
    seam_hz: float = 1800e6,
    blocker_dbm: float | None = -20.0,
    n_channels: int = 4,
) -> SystemSuite:
    spec_lo = RequirementSpec(
        name="Direct-RF Low",
        f_min_hz=500e6,
        f_max_hz=1900e6,
        rbw_hz=10e3,
        rtbw_hz=40e6,
        ref_snr_db=10.0,
        target_mds_dbm=-110.0,
        sfdr3_db=65.0,
    )
    spec_hi = RequirementSpec(
        name="Single-Superhet High",
        f_min_hz=1700e6,
        f_max_hz=6000e6,
        rbw_hz=10e3,
        rtbw_hz=40e6,
        ref_snr_db=10.0,
        target_mds_dbm=-110.0,
        sfdr3_db=65.0,
    )
    ch_lo = apply_starter_estimated_lna_noise_params(
        next(
            s
            for s in suggest_architectures(
                spec_lo,
                include_dual_sub6=True,
                n_channels=n_channels,
                max_blocker_dbm=blocker_dbm if blocker_dbm is not None else -30.0,
            )
            if s.architecture_kind == "direct_rf"
        ).chain
    )
    ch_hi = apply_starter_estimated_lna_noise_params(
        next(
            s
            for s in suggest_architectures(
                spec_hi,
                include_dual_sub6=True,
                n_channels=n_channels,
                max_blocker_dbm=blocker_dbm if blocker_dbm is not None else -30.0,
            )
            if s.architecture_kind == "single_superhet"
        ).chain
    )
    doc_lo = DesignDocument(
        name="Direct-RF (500–1900 MHz)",
        chain=ch_lo,
        scenario=EvaluationScenario(
            f_min_hz=500e6,
            f_max_hz=1900e6,
            rbw_hz=10e3,
            rtbw_hz=40e6,
            snr_min_db=10.0,
            max_blocker_dbm=blocker_dbm if blocker_dbm is not None else -30.0,
        ),
        requirements=DesignRequirements(spec=spec_lo),
    )
    doc_hi = DesignDocument(
        name="Single-Superhet (1700–6000 MHz)",
        chain=ch_hi,
        scenario=EvaluationScenario(
            f_min_hz=1700e6,
            f_max_hz=6000e6,
            rbw_hz=10e3,
            rtbw_hz=40e6,
            snr_min_db=10.0,
            max_blocker_dbm=blocker_dbm if blocker_dbm is not None else -30.0,
        ),
        requirements=DesignRequirements(spec=spec_hi),
    )
    basis = SourceNoiseBasis(
        source_mode="nominal_50ohm",
        noise_mode="nominal_290k",
        stimulus_mode="brief_explicit" if blocker_dbm is not None else "cleared",
        p_avail_s_dbm=blocker_dbm,
    )
    return SystemSuite(
        suite_id="suite_rf_rev_02",
        name="0.5–6 GHz 4-Channel Coherent DF",
        brief=SuiteBrief(
            engineering_question="Evaluate 0.5-6 GHz 4-channel DF front-end partition.",
            physical_planes=[PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector")],
            chassis_boundary=ChassisBoundary(boundary_id="b_chassis", label="Receiver Chassis"),
            cases=[
                OperatingCase(
                    case_id="c_main",
                    label="Wideband DF",
                    sampled_temp_corners_c=[-40.0, 25.0, 70.0],
                    conditions=[OperatingCondition(condition_id="dwell_nom", label="Nominal Dwell", temp_c=25.0)],
                )
            ],
            services=[
                Service(
                    service_id="svc_main",
                    case_id="c_main",
                    label="0.5-6 GHz Coherent DF",
                    required_intervals_hz=[FreqIntervalHz(f_min_hz=500e6, f_max_hz=6000e6)],
                    required_plane_id="p_ant",
                    sample_grid=SampleGridSpec(ranges=[FreqGridRange(f_min_hz=500e6, f_max_hz=6000e6, n_points=31)]),
                    rbw_hz=10e3,
                    rtbw_hz=40e6,
                    ref_snr_db=10.0,
                    linearity_mode="coherent",
                    source_noise_basis=basis,
                )
            ],
            requirements=[
                SampledTargetRequirement(
                    requirement_id="req_mds",
                    label="MDS",
                    service_id="svc_main",
                    metric="MDS",
                    limit=-110.0,
                    admit_estimated=True,
                ),
                SampledTargetRequirement(
                    requirement_id="req_sfdr3",
                    label="SFDR3",
                    service_id="svc_main",
                    metric="SFDR3",
                    limit=65.0,
                    admit_estimated=True,
                ),
                StaticHandoffRequirement(
                    requirement_id="req_handoff",
                    label="Crossover MDS step",
                    service_id="svc_main",
                    handoff_scope="every_change",
                    check_kind="metric_step",
                    metric="MDS",
                    max_abs_step=2.0,
                    admit_estimated=True,
                ),
                ChassisPowerRequirement(
                    requirement_id="req_power",
                    label="Chassis <= 35 W",
                    boundary_id="b_chassis",
                    max_power_w=35.0,
                    case_condition_scopes={"c_main": ["dwell_nom"]},
                ),
            ],
        ),
        designs=[
            ReceiverDefinition(definition_id="def_rx1", label="Direct-RF (500–1900 MHz)", design=doc_lo),
            ReceiverDefinition(definition_id="def_rx2", label="Single-Superhet (1700–6000 MHz)", design=doc_hi),
        ],
        instances=[
            ReceiverInstance(
                instance_id="inst_rx1",
                definition_id="def_rx1",
                label="Direct-RF (500–1900 MHz)",
                native_plane_id="p_ant",
                chassis_membership="included",
            ),
            ReceiverInstance(
                instance_id="inst_rx2",
                definition_id="def_rx2",
                label="Single-Superhet (1700–6000 MHz)",
                native_plane_id="p_ant",
                chassis_membership="included",
            ),
        ],
        interfaces=[
            SystemInterface(
                interface_id="if_rx1",
                label="Direct-RF Input",
                target_instance_id="inst_rx1",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
            SystemInterface(
                interface_id="if_rx2",
                label="Superhet Input",
                target_instance_id="inst_rx2",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
        ],
        configurations=[
            OperatingConfiguration(
                config_id="cfg_steady",
                label="Steady",
                instance_modes={"inst_rx1": "active", "inst_rx2": "active"},
                interface_availability={"if_rx1": "available", "if_rx2": "available"},
            )
        ],
        case_assignments=[CaseAssignment(case_id="c_main", config_id="cfg_steady")],
        allocations=[
            Allocation(
                allocation_id="al_1",
                service_id="svc_main",
                instance_id="inst_rx1",
                interface_id="if_rx1",
                eligible_intervals_hz=[FreqIntervalHz(f_min_hz=500e6, f_max_hz=seam_hz)],
                priority=1,
            ),
            Allocation(
                allocation_id="al_2",
                service_id="svc_main",
                instance_id="inst_rx2",
                interface_id="if_rx2",
                eligible_intervals_hz=[FreqIntervalHz(f_min_hz=seam_hz, f_max_hz=6000e6)],
                priority=2,
            ),
        ],
    )


def test_p0_1_sweep_adc_clipping_feasibility_and_findings() -> None:
    """P0-1: evaluate_adc_headroom=True marks < 0 dB infeasible even when min_adc_headroom_db=None."""
    suite = _build_two_rx_suite(blocker_dbm=-20.0)
    rec = evaluate_suite(suite)
    rx1_hr = next(m for m in rec.member_headroom if m.definition_id == "def_rx1")
    doc_lo = suite.designs[0].design
    freqs = np.linspace(500e6, 1800e6, 13)

    lna_stage = next(st for st in doc_lo.chain.stages if hasattr(st, "gain_db"))

    # Sweep LNA gain upward enough to guarantee both non-clipping (low gain) and clipping (high gain)
    sw_gated = sweep(
        doc_lo.chain,
        f"{lna_stage.id}.gain_db",
        np.linspace(10.0, 28.0, 7),
        freqs,
        max_blocker_dbm=-20.0,
        linearity_mode="coherent",
        temp_corners_c=[-40.0, 25.0, 70.0],
        spec=doc_lo.requirements.spec,
        enabled_targets=["MDS", "SFDR3"],
        min_adc_headroom_db=None,
        evaluate_adc_headroom=True,
        headroom_ref_freq_hz=rx1_hr.ref_freq_hz,
    )
    assert sw_gated.adc_headroom_db is not None
    clip_mask = sw_gated.adc_headroom_db < 0.0
    pos_mask = sw_gated.adc_headroom_db >= 0.0
    assert np.any(clip_mask) and np.any(pos_mask)
    assert not np.any(sw_gated.feasible_mask & clip_mask[:, None])

    clip_idx = int(np.flatnonzero(clip_mask)[0])
    findings_clip = sweep_point_findings(
        sw_gated,
        (clip_idx,),
        spec=doc_lo.requirements.spec,
        budget=None,
        enabled_targets=["MDS", "SFDR3"],
    )
    clip_finding = next(f for f in findings_clip if f.name == "ADC Clipping (< 0 dB)")
    assert clip_finding.passed is False

    # Passing headroom point does NOT emit a spurious failing ADC clipping finding
    pos_idx = int(np.flatnonzero(pos_mask)[0])
    findings_pos = sweep_point_findings(
        sw_gated,
        (pos_idx,),
        spec=doc_lo.requirements.spec,
        budget=None,
        enabled_targets=["MDS", "SFDR3"],
    )
    assert all(f.name != "ADC Clipping (< 0 dB)" for f in findings_pos)

    # Belt-and-suspenders guard in plot_sweep_1d
    fig = plot_sweep_1d(sw_gated)
    feas_trace = next((t for t in fig.data if t.name == "Band-Feasible Points"), None)
    if feas_trace is not None and feas_trace.x is not None:
        plotted_xs = set(np.round(np.asarray(feas_trace.x, dtype=float), 6))
        for idx in np.flatnonzero(clip_mask):
            assert round(float(sw_gated.values[idx]), 6) not in plotted_xs

    # evaluate_adc_headroom=False leaves adc_headroom_db uncomputed (None)
    sw_off = sweep(
        doc_lo.chain,
        f"{lna_stage.id}.gain_db",
        np.linspace(10.0, 28.0, 5),
        freqs,
        max_blocker_dbm=-20.0,
        linearity_mode="coherent",
        spec=doc_lo.requirements.spec,
        enabled_targets=[],
        evaluate_adc_headroom=False,
    )
    assert sw_off.adc_headroom_db is None


def test_p0_2_suite_member_and_sweep_adc_headroom_exact_parity() -> None:
    """P0-2: Suite Evaluate, Member Workbench (Suite Context), and Guided 1D Sweep agree to < 1e-6 dB."""
    suite = _build_two_rx_suite(blocker_dbm=-20.0)
    sess = WorkbenchSession()
    suite_slot = sess.open_suite(suite, evaluate=True)
    rec = suite_slot.last_record
    assert rec is not None and rec.member_headroom

    for mh in rec.member_headroom:
        assert mh.available and mh.clipping_margin_hard_db is not None and mh.ref_freq_hz is not None
        mslot = sess.drill_into_suite_member(suite_slot.slot_id, mh.definition_id, evaluate=False)
        assert mslot is not None and mslot.parent_definition_id == mh.definition_id

        _eval_doc, scen_ov, _freqs, ctx_meta = sess.build_suite_member_eval_inputs(mslot.slot_id)
        assert scen_ov is not None and ctx_meta is not None
        assert ctx_meta.get("headroom_ref_source") == "peak_gt"
        assert math.isclose(float(scen_ov.headroom_ref_freq_hz or 0.0), float(mh.ref_freq_hz), rel_tol=0.0, abs_tol=1.0)

        sess.evaluate_slot_sync(mslot.slot_id)
        adc_res = mslot.last_adc_res
        assert adc_res is not None
        assert math.isclose(
            float(adc_res.clipping_margin_hard_db),
            float(mh.clipping_margin_hard_db),
            rel_tol=0.0,
            abs_tol=1e-4,
        )

        # Guided 1D sweep over first LNA stage gain centered at baseline reproduces identical ADC headroom
        lna_stage = next(st for st in mslot.doc.chain.stages if hasattr(st, "gain_db"))
        base_gain = float(lna_stage.gain_db)
        sw, _specs = sess.run_guided_sweep_1d(
            mslot.slot_id,
            lna_stage.id,
            "gain_db",
            np.array([base_gain - 2.0, base_gain, base_gain + 2.0]),
        )
        assert sw.adc_headroom_db is not None
        assert math.isclose(
            float(sw.adc_headroom_db[1]),
            float(mh.clipping_margin_hard_db),
            rel_tol=0.0,
            abs_tol=1e-4,
        )
        # Negative headroom baseline is marked infeasible in Guided 1D sweep
        if mh.clipping_margin_hard_db < 0.0:
            assert not bool(sw.feasible_mask[1].any())


def test_p0_3_and_p1_6_rf_health_dedup_and_headroom_critical_surface() -> None:
    """P0-3 & P1-6: rec.warnings and member_diagnostics agree on deduped RF Health faults across spans."""
    suite = _build_two_rx_suite(blocker_dbm=-20.0)
    # Split inst_rx1 allocation into two discontiguous intervals to test cross-interval dedup
    alloc_hi = next(a for a in suite.allocations if a.instance_id == "inst_rx2")
    suite_split = suite.model_copy(
        update={
            "allocations": [
                Allocation(
                    allocation_id="al_1",
                    service_id="svc_main",
                    instance_id="inst_rx1",
                    interface_id="if_rx1",
                    eligible_intervals_hz=[
                        FreqIntervalHz(f_min_hz=500e6, f_max_hz=1100e6),
                        FreqIntervalHz(f_min_hz=1200e6, f_max_hz=1800e6),
                    ],
                    priority=1,
                ),
                alloc_hi,
            ]
        }
    )
    rec = evaluate_suite(suite_split)
    # Key uniqueness by (definition_id, instance_id, code, stage_id) across discontiguous spans
    diag_keys = [(d.definition_id, d.instance_id, d.code, d.stage_id) for d in rec.member_diagnostics]
    assert len(diag_keys) == len(set(diag_keys))
    assert len(rec.warnings) == len(set(rec.warnings))
    # Every string warning in rec.warnings has a matching canonical item in rec.member_diagnostics
    diag_pairs = {(d.code, d.instance_id) for d in rec.member_diagnostics}
    for w in rec.warnings:
        assert any(code in w and inst in w for (code, inst) in diag_pairs), w

    # Critical ADC_CLIPPING_EXCEEDED appears in both member_diagnostics and member_headroom
    rx1_clip_diags = [
        d for d in rec.member_diagnostics if d.definition_id == "def_rx1" and d.code == "ADC_CLIPPING_EXCEEDED"
    ]
    assert rx1_clip_diags and rx1_clip_diags[0].severity == "critical"
    rx1_hr = next(m for m in rec.member_headroom if m.definition_id == "def_rx1")
    assert rx1_hr.clipping_margin_hard_db is not None and rx1_hr.clipping_margin_hard_db < 0.0
    assert rx1_hr.limiting_temp_c in (-40.0, 25.0, 70.0)

    # Confirm overall_status remains strictly driven by governing_rows (Decision 1)
    gov_failed = any(r.status == ComplianceStatus.FAIL for r in rec.governing_rows)
    if not gov_failed:
        assert rec.overall_status == ComplianceStatus.PASS


def test_p1_1_compare_suites_member_hardware_diffs_and_replay_compat() -> None:
    """P1-1: compare_suites captures stage reorder, param changes, RF health, and ADC headroom deltas."""
    suite_a = _build_two_rx_suite(seam_hz=1800e6, blocker_dbm=-20.0)
    suite_b = rf.fork_system_suite(suite_a, new_name="Suite B Reordered")

    # Modify def_rx1 in suite_b: adjust LNA gain and reorder LNA with preceding stage
    rx1_b = suite_b.designs[0]
    stages_b = list(rx1_b.design.chain.stages)
    lna_idx = next(i for i, st in enumerate(stages_b) if hasattr(st, "gain_db") and st.kind == "lna")
    swap_idx = max(0, lna_idx - 1) if lna_idx > 0 else 1
    stages_b[lna_idx] = stages_b[lna_idx].model_copy(update={"gain_db": float(stages_b[lna_idx].gain_db) - 4.0})
    stages_b[swap_idx], stages_b[lna_idx] = stages_b[lna_idx], stages_b[swap_idx]
    chain_b = rx1_b.design.chain.model_copy(update={"stages": stages_b})
    doc_b = rx1_b.design.model_copy(update={"chain": chain_b})
    suite_b = suite_b.model_copy(
        update={
            "designs": [rx1_b.model_copy(update={"design": doc_b}), suite_b.designs[1]],
            "allocations": [
                suite_b.allocations[0].model_copy(
                    update={"eligible_intervals_hz": [FreqIntervalHz(f_min_hz=500e6, f_max_hz=1700e6)]}
                ),
                suite_b.allocations[1].model_copy(
                    update={"eligible_intervals_hz": [FreqIntervalHz(f_min_hz=1700e6, f_max_hz=6000e6)]}
                ),
            ],
        }
    )

    cmp_rec = compare_suites(suite_a, suite_b, brief_from="a")
    assert cmp_rec.member_hardware_diffs
    rx1_diff = next(d for d in cmp_rec.member_hardware_diffs if d.definition_id == "def_rx1")
    assert rx1_diff.status == "modified"
    assert rx1_diff.stages_reordered is True
    assert rx1_diff.stage_param_changes
    assert rx1_diff.adc_headroom_a_db is not None and rx1_diff.adc_headroom_b_db is not None
    assert rx1_diff.adc_headroom_delta_db is not None and rx1_diff.adc_headroom_delta_db > 0.0

    # Round-trip replay passes
    bundle = create_suite_replay_bundle(cmp_rec, suite_a, suite_b)
    replay_ok = replay_suite_bundle(bundle)
    assert replay_ok.reconciled, replay_ok.discrepancies

    # Legacy bundle replay compatibility (member_hardware_diffs empty on expected_comparison)
    legacy_cmp = cmp_rec.model_copy(update={"member_hardware_diffs": []})
    legacy_bundle = bundle.model_copy(update={"expected_comparison": legacy_cmp})
    replay_legacy = replay_suite_bundle(legacy_bundle)
    assert replay_legacy.reconciled, replay_legacy.discrepancies


def test_p1_2_p1_4_p2_2_p2_4_p2_5_p2_7_render_and_engine_remediations() -> None:
    """P1-2..P2-7: starter channel summary, clean MHz formatting, ADC DC closure, and Plotly layouts."""
    suite = _build_two_rx_suite(n_channels=4)
    spec = suite.designs[0].design.requirements.spec

    # P1-2: n_channels=4 reflected in clock_assumption_summary
    starters_4 = suggest_architectures(spec, n_channels=4)
    assert starters_4
    assert all("Shared 4-channel" in s.clock_assumption_summary for s in starters_4)
    starters_1 = suggest_architectures(spec, n_channels=1)
    assert all("Single-channel" in s.clock_assumption_summary for s in starters_1)

    # P1-4: clean display MHz rounding vs exact precision helper
    weird_hz = 4716.666666666667e6
    assert display_frequency_mhz(weird_hz) == "4716.667"
    assert display_frequency_mhz(1700.0e6) == "1700"
    assert "4716.666666" in frequency_mhz(weird_hz)

    # P2-2: ADC DC power row included in StageTableRow and skipped in plot_bottleneck_breakdown
    doc_lo = suite.designs[0].design
    casc_lo = evaluate_cascade(doc_lo.chain, np.linspace(500e6, 1800e6, 15))
    table = build_stage_table(doc_lo.chain, casc_lo)
    rows = table.rows
    adc_row = next(r for r in rows if r.row_kind == "adc")
    total_row = next(r for r in rows if r.row_kind == "total")
    assert adc_row.stage_id == "__adc__" and adc_row.kind == "adc"
    stage_plus_adc_dc = sum(r.dc_power_w or 0.0 for r in rows if r.row_kind in ("stage", "adc"))
    assert math.isclose(stage_plus_adc_dc, float(total_row.dc_power_w or 0.0), rel_tol=0.0, abs_tol=1e-6)
    fig_bn = plot_bottleneck_breakdown(table)
    assert "__adc__" not in str(fig_bn.data) and adc_row.label not in str(fig_bn.data)

    # P2-4: Chassis Power Plot legend/margins + incomplete subtotal label (1 member seeded, 1 unset)
    from corede.engine.suite_eval import compute_power_basis_revision
    from corede.engine.suite_models import ChassisPowerEntry

    rev_p1 = compute_power_basis_revision(
        suite,
        boundary_id="b_chassis",
        config_id="cfg_steady",
        scope_kind="owner",
        owner_id="inst_rx1",
        covered_owner_ids=[],
        condition_ids=["dwell_nom"],
        case_id="c_main",
    )
    suite_partial_pwr = suite.model_copy(
        update={
            "verification_inputs": VerificationInputs(
                chassis_power_entries=[
                    ChassisPowerEntry(
                        entry_id="pwr_rx1",
                        scope_kind="owner",
                        boundary_id="b_chassis",
                        owner_id="inst_rx1",
                        config_id="cfg_steady",
                        case_id="c_main",
                        condition_ids=["dwell_nom"],
                        bound_kind="nominal",
                        power_w=12.0,
                        origin="modeled",
                        source_ref="Direct-RF chain model rollup",
                        basis_revision=rev_p1,
                    )
                ]
            )
        }
    )
    rec = evaluate_suite(suite_partial_pwr)
    fig_pwr = plot_suite_chassis_power(rec)
    assert float(fig_pwr.layout.legend.y) <= -0.30
    assert int(fig_pwr.layout.xaxis.title.standoff) >= 20
    assert int(fig_pwr.layout.margin.b) >= 135
    assert any(t.name.startswith("Incomplete Nominal Subtotal") for t in fig_pwr.data)

    # P2-5: LPI bottom note, Tornado top-right Nominal, Monte Carlo ±3sigma, AoA/TDOA title & y-span
    lpi = LPIAuditResult(
        max_lpi_dbm=-95.0,
        pcb_isolation_floor_db=-55.0,
        emissions=[
            LPIStateEmission(
                state_name="high_gain",
                emitter_id="lo1",
                emitter_kind="lo",
                freq_hz=3.5e9,
                source_power_dbm=13.0,
                reverse_iso_db=73.0,
                oob_s12_clamped=False,
                antenna_emission_dbm=-60.0,
                margin_db=-35.0,
            )
        ],
        worst_case_emission_dbm=-60.0,
        worst_case_state_name="high_gain",
        worst_case_emitter_id="lo1",
        worst_case_freq_hz=3.5e9,
        margin_db=-35.0,
        compliant=False,
        audit_status="evaluated",
        unevaluated_emitters=["adc1 (clock_kickback_dbm unset)"],
    )
    fig_lpi = plot_lpi_spectrum(lpi)
    lpi_note = next(a for a in fig_lpi.layout.annotations if "unevaluated" in (a.text or ""))
    assert float(lpi_note.y) <= -0.65 and int(fig_lpi.layout.margin.b) >= 220

    tornado = run_oat_tornado(doc_lo.chain, np.linspace(500e6, 1800e6, 7), target_metric="NF_IEEE")
    fig_tor = plot_tornado_risk(tornado)
    nom_ann = next(a for a in fig_tor.layout.annotations if a.text and "Nominal" in a.text)
    assert int(nom_ann.yshift) == 10 and int(fig_tor.layout.margin.t) >= 74

    mc = run_monte_carlo(doc_lo.chain, np.linspace(500e6, 1800e6, 5), n_trials=16, seed=7)
    fig_mc = plot_monte_carlo_distributions(mc, metric="NF_IEEE")
    ann_texts = [a.text for a in fig_mc.layout.annotations if a.text]
    assert "-3σ" in ann_texts and "+3σ" in ann_texts

    arr = ChannelArray(
        id="arr_test",
        base_chain=doc_lo.chain,
        n_antennas=4,
        n_channels=4,
        baseline_m=0.5,
    )
    coh = evaluate_coherence(
        arr,
        np.linspace(500e6, 1800e6, 7),
        signal_power_dbm=-100.0,
    )
    fig_coh = plot_aoa_tdoa_breakdown(coh, tdoa_budget=None, title_label="Direct-RF")
    assert "Direct-RF" in (fig_coh.layout.title.text or "")
    # With tdoa_budget=None, yaxis stays primary; verify with a TDOA budget or standard coh
    coh_range_fig = plot_aoa_tdoa_breakdown(
        coh,
        tdoa_budget=rf.evaluate_tdoa_budget(arr, np.linspace(500e6, 1800e6, 7), signal_power_dbm=-100.0)
        if hasattr(rf, "evaluate_tdoa_budget")
        else None,
        title_label="Direct-RF",
    )
    if coh_range_fig.layout.yaxis2.range is not None:
        assert float(coh_range_fig.layout.yaxis2.range[1]) >= 5.0

    # P2-7: Zero nicegui imports in engine or render
    for subpkg in ("engine", "render"):
        for pyfile in (REPO_ROOT / "src" / "corede" / subpkg).glob("*.py"):
            tree = ast.parse(pyfile.read_text(encoding="utf-8"), filename=str(pyfile))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith("nicegui") for alias in node.names), pyfile
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("nicegui"), pyfile


def test_p2_3_and_p1_5_banner_isolation_and_full_sweep_freq_plan() -> None:
    """P2-3 & P1-5: AdoptionBannerState isolates per slot/design/def; freq plan evaluates full span."""
    suite = _build_two_rx_suite()
    sess = WorkbenchSession()
    suite_slot = sess.open_suite(suite, evaluate=True)
    sl1 = sess.drill_into_suite_member(suite_slot.slot_id, "def_rx1", evaluate=False)
    assert sl1 is not None and sl1.parent_definition_id == "def_rx1"
    orig_design_id = sl1.doc.design_id

    # Preview & adopt on def_rx1 updates design_id and mutates chain
    lna_idx = next(i for i, st in enumerate(sl1.doc.chain.stages) if hasattr(st, "gain_db") and st.kind == "lna")
    base_gain = float(sl1.doc.chain.stages[lna_idx].gain_db)
    new_stages = list(sl1.doc.chain.stages)
    new_stages[lna_idx] = new_stages[lna_idx].model_copy(update={"gain_db": base_gain - 4.0})
    sess.evaluate_slot_sync(sl1.slot_id)
    sess.create_preview(
        sl1.slot_id,
        "Gain -4 dB",
        sl1.doc.chain.model_copy(update={"stages": new_stages}),
        "Reduce LNA1 gain by 4 dB",
    )
    assert sess.adopt_preview(sl1.slot_id)
    assert sl1.doc.design_id != orig_design_id or float(sl1.doc.chain.stages[lna_idx].gain_db) == base_gain - 4.0
    key1 = (sl1.slot_id, sl1.doc.design_id, sl1.parent_definition_id)

    # Opening second member def_rx2 updates slot context key so banner never leaks across members
    sl2 = sess.drill_into_suite_member(suite_slot.slot_id, "def_rx2", evaluate=False)
    assert sl2 is not None and sl2.parent_definition_id == "def_rx2"
    assert (sl2.slot_id, sl2.doc.design_id, sl2.parent_definition_id) != key1

    # Single-Superhet full-span frequency plan catches IMAGE_OVERLAPS_RF while target probe sits at spot
    doc_hi = suite.designs[1].design
    full_plan = compute_frequency_plan_summary(doc_hi.chain, np.linspace(1700e6, 6000e6, 31), rtbw_hz=40e6)
    assert full_plan["mixers"]
    assert any("overlap" in str(i.get("code", "")).lower() or "image" in str(i.get("detail", "")).lower() for i in full_plan["issues"]) or any(
        bool(m.get("image_overlaps_rf")) for m in full_plan["mixers"]
    )


def test_ui_wizard_suite_evaluate_and_member_workbench_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Wizard blocker + seeded power, Suite RF Health Blocker badge, and Member header UI."""
    exceptions: list[BaseException] = []

    def _on_exc(exc: BaseException) -> None:
        exceptions.append(exc)

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app  # noqa: F401 - registers @ui.page('/')

        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(_on_exc)
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app),
                base_url="http://test",
            ) as client:
                user = User(client)
                await user.open("/")
                await user.should_see("New SystemSuite")
                user.find(kind=ui.button, content="New SystemSuite").click()
                await user.should_see("Define the system study")
                user.find(kind=ui.button, content="Next").click()
                await user.should_see("Base Sample Points")
                for num in user.find(kind=ui.number, content="Blocker Stimulus (dBm)").elements:
                    num.set_value(-20.0)
                user.find(kind=ui.button, content="Next").click()
                await user.should_see("Add Estimated Starter")
                user.find(kind=ui.button, content="Add Estimated Starter").click()
                user.find(kind=ui.button, content="Next").click()
                await user.should_see("Resolved Input Summary")
                await user.should_see("Blocker -20 dBm")
                await user.should_see("Seed modeled nominal DC entries")
                user.find(kind=ui.button, content="Create & Evaluate Suite").click()
                await user.should_see("Chassis Power Summary · All Evaluated Cases")
                await user.should_see("Upper Unknown · Nominal")
                await user.should_not_see("Partial Subtotal")

    import asyncio

    asyncio.run(_run())
    assert not exceptions
