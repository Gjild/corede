"""Regression tests for all P0, P1, P2, and P3 findings from the 2026-12-01 independent RF engineer review."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

import corede.engine as rf
from corede.engine.budget import BandSpec, compute_budget, suggest_architectures
from corede.engine.cascade import evaluate_cascade
from corede.engine.compliance import ComplianceStatus
from corede.engine.models import (
    ADC,
    ButterworthFilter,
    Chain,
    GenericBalun,
    GenericDSA,
    GenericLimiter,
    GenericLNA,
    GenericMixer,
    RequirementSpec,
)
from corede.engine.spurs import compute_frequency_plan_summary, sweep_if_plan
from corede.engine.suite_eval import evaluate_suite, power_entry_bounds
from corede.render.suite_plots import (
    plot_suite_chassis_power,
    plot_suite_comparison_metric,
    plot_suite_sampled_metric,
)
from corede.render.tables import build_stage_table
from corede.ui.arch_picker import apply_starter_estimated_lna_noise_params
from corede.ui.session import WorkbenchSession


def _make_wb_superhet_chain(*, if_hz: float = 450e6, if_bpf_lo_hz: float = 420e6, if_bpf_hi_hz: float = 480e6) -> Chain:
    spec = RequirementSpec(
        name="WB-SH",
        f_min_hz=1200e6,
        f_max_hz=6000e6,
        rtbw_hz=40e6,
        rbw_hz=10e3,
        ref_snr_db=10.0,
        target_mds_dbm=-115.0,
        sfdr3_db=75.0,
    )
    sh = next(s for s in suggest_architectures(spec) if s.architecture_kind == "single_superhet").chain
    sh = apply_starter_estimated_lna_noise_params(sh)
    updated_stages = []
    for st in sh.stages:
        if st.id == "mix1":
            st = st.model_copy(update={"if_freq_hz": if_hz})
        elif st.id == "if_bpf":
            st = st.model_copy(update={"f_low_hz": if_bpf_lo_hz, "f_high_hz": if_bpf_hi_hz})
        updated_stages.append(st)
    return sh.model_copy(update={"stages": updated_stages})


def _make_two_rx_suite(*, sh_if_hz: float = 450e6, power_origin: str = "engineering_judgment") -> rf.SystemSuite:
    spec_lo = RequirementSpec(
        name="Low", f_min_hz=100e6, f_max_hz=1200e6, rtbw_hz=40e6, rbw_hz=10e3, ref_snr_db=10.0,
    )
    ch_lo = apply_starter_estimated_lna_noise_params(
        next(s for s in suggest_architectures(spec_lo) if s.architecture_kind == "direct_rf").chain
    )
    doc_lo = rf.DesignDocument(
        name="Direct-RF 1",
        chain=ch_lo,
        scenario=rf.EvaluationScenario(f_min_hz=100e6, f_max_hz=1200e6, rbw_hz=10e3, rtbw_hz=40e6, snr_min_db=10.0),
        requirements=rf.DesignRequirements(spec=spec_lo),
    )
    spec_hi = RequirementSpec(
        name="High", f_min_hz=1200e6, f_max_hz=6000e6, rtbw_hz=40e6, rbw_hz=10e3, ref_snr_db=10.0,
    )
    ch_hi = _make_wb_superhet_chain(if_hz=sh_if_hz, if_bpf_lo_hz=sh_if_hz - 30e6, if_bpf_hi_hz=sh_if_hz + 30e6)
    doc_hi = rf.DesignDocument(
        name="Superhet 2",
        chain=ch_hi,
        scenario=rf.EvaluationScenario(f_min_hz=1200e6, f_max_hz=6000e6, rbw_hz=10e3, rtbw_hz=40e6, snr_min_db=10.0),
        requirements=rf.DesignRequirements(spec=spec_hi),
    )

    base = rf.SystemSuite(
        name="WB-ESM-2Ch",
        brief=rf.SuiteBrief(
            engineering_question="100M-6G coherent trade",
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="b_chassis", label="Main Chassis"),
            cases=[
                rf.OperatingCase(
                    case_id="c_main",
                    label="Wideband Search & DF",
                    sampled_temp_corners_c=[0.0, 25.0, 55.0],
                    conditions=[rf.OperatingCondition(condition_id="dwell_nom", label="Nominal Steady Dwell", temp_c=25.0)],
                )
            ],
            services=[
                rf.Service(
                    service_id="svc_main",
                    case_id="c_main",
                    label="100 MHz-6 GHz Coherent Acquisition",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=6000e6)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(ranges=[rf.FreqGridRange(f_min_hz=100e6, f_max_hz=6000e6, n_points=11)]),
                    rbw_hz=10e3,
                    rtbw_hz=40e6,
                    ref_snr_db=10.0,
                    source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(requirement_id="req_mds", label="MDS", service_id="svc_main", metric="MDS", limit=-115.0, admit_estimated=True),
                rf.SampledTargetRequirement(requirement_id="req_sfdr3", label="SFDR3", service_id="svc_main", metric="SFDR3", limit=75.0, admit_estimated=True),
                rf.ChassisPowerRequirement(
                    requirement_id="req_power",
                    label="Chassis <= 45 W",
                    boundary_id="b_chassis",
                    max_power_w=45.0,
                    case_condition_scopes={"c_main": ["dwell_nom"]},
                ),
            ],
        ),
        designs=[
            rf.ReceiverDefinition(definition_id="def_rx1", label="Direct-RF 1", design=doc_lo),
            rf.ReceiverDefinition(definition_id="def_rx2", label="Superhet 2", design=doc_hi),
        ],
        instances=[
            rf.ReceiverInstance(instance_id="inst_rx1", definition_id="def_rx1", label="Direct-RF 1", native_plane_id="p_ant", chassis_membership="included"),
            rf.ReceiverInstance(instance_id="inst_rx2", definition_id="def_rx2", label="Superhet 2", native_plane_id="p_ant", chassis_membership="included"),
        ],
        interfaces=[
            rf.SystemInterface(interface_id="if_rx1", label="Direct-RF 1 Input", target_instance_id="inst_rx1", exposed_plane_ids=["p_ant"], direct_plane_correspondence={"p_ant": "p_ant"}),
            rf.SystemInterface(interface_id="if_rx2", label="Superhet 2 Input", target_instance_id="inst_rx2", exposed_plane_ids=["p_ant"], direct_plane_correspondence={"p_ant": "p_ant"}),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg_steady",
                label="Steady",
                instance_modes={"inst_rx1": "active", "inst_rx2": "active"},
                interface_availability={"if_rx1": "available", "if_rx2": "available"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c_main", config_id="cfg_steady")],
        allocations=[
            rf.Allocation(allocation_id="al_1", service_id="svc_main", instance_id="inst_rx1", interface_id="if_rx1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=1200e6)], priority=1),
            rf.Allocation(allocation_id="al_2", service_id="svc_main", instance_id="inst_rx2", interface_id="if_rx2", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1200e6, f_max_hz=6000e6)], priority=2),
        ],
        handoffs=[
            rf.Handoff(handoff_id="ho_1", service_id="svc_main", seam_freq_hz=1200e6, from_allocation_id="al_1", to_allocation_id="al_2"),
        ],
    )
    p1 = rf.ChassisPowerEntry(
        entry_id="pe_1", boundary_id="b_chassis", scope_kind="owner", owner_id="inst_rx1",
        config_id="cfg_steady", case_id="c_main", condition_ids=["dwell_nom"],
        bound_kind="nominal", power_w=8.0, uncertainty_plus_minus_w=4.0, uncertainty_admissible_as_bound=True,
        origin=power_origin, source_ref="Bench power estimate",
        basis_revision=rf.compute_power_basis_revision(base, boundary_id="b_chassis", config_id="cfg_steady", scope_kind="owner", owner_id="inst_rx1", condition_ids=["dwell_nom"], case_id="c_main"),
    )
    p2 = rf.ChassisPowerEntry(
        entry_id="pe_2", boundary_id="b_chassis", scope_kind="owner", owner_id="inst_rx2",
        config_id="cfg_steady", case_id="c_main", condition_ids=["dwell_nom"],
        bound_kind="nominal", power_w=6.3, uncertainty_plus_minus_w=3.7, uncertainty_admissible_as_bound=True,
        origin=power_origin, source_ref="Bench power estimate",
        basis_revision=rf.compute_power_basis_revision(base, boundary_id="b_chassis", config_id="cfg_steady", scope_kind="owner", owner_id="inst_rx2", condition_ids=["dwell_nom"], case_id="c_main"),
    )
    return base.model_copy(update={"verification_inputs": rf.VerificationInputs(chassis_power_entries=[p1, p2])})


# ---------------------------------------------------------------------------
# P0-1: No false-positive NYQUIST_DEAD_ZONE_COLLISION in budget for superhets
# ---------------------------------------------------------------------------
def test_p0_1_budget_skips_rf_nyquist_on_superheterodyne() -> None:
    spec = RequirementSpec(name="SH", f_min_hz=1200e6, f_max_hz=6000e6, rtbw_hz=40e6, rbw_hz=10e3)
    adc = ADC(id="adc1", fs_hz=1.5e9, f_adc_bw_hz=2.5e9, p_fs_dbm=10.0, z_in_diff_ohm=100.0, nsd_dbfs_hz=-155.0)
    band = BandSpec(band_id="active", f_low_hz=1200e6, f_high_hz=6000e6, max_blocker_dbm=-30.0)

    b_direct = compute_budget(spec, bands=[band], adc=adc, check_rf_nyquist=True)
    assert any(w.code == "NYQUIST_DEAD_ZONE_COLLISION" for w in b_direct.warnings)

    b_superhet = compute_budget(spec, bands=[band], adc=adc, check_rf_nyquist=False)
    assert not any(w.code == "NYQUIST_DEAD_ZONE_COLLISION" for w in b_superhet.warnings)

    # Verify WorkbenchSession passes check_rf_nyquist=False for superheterodyne designs
    ch_sh = _make_wb_superhet_chain(if_hz=450e6)
    sess = WorkbenchSession()
    slot = sess.open_document(
        rf.DesignDocument(
            name="WB-SH",
            chain=ch_sh,
            scenario=rf.EvaluationScenario(f_min_hz=1200e6, f_max_hz=6000e6, rbw_hz=10e3, rtbw_hz=40e6),
            requirements=rf.DesignRequirements(spec=spec),
        )
    )
    sess.evaluate_slot_sync(slot.slot_id)
    sess.ensure_domain(slot.slot_id, "budget")
    warns = sess.aggregated_warnings(slot.slot_id)
    assert not any(w.code == "NYQUIST_DEAD_ZONE_COLLISION" for _, w in warns)


# ---------------------------------------------------------------------------
# P0-2 & P2-5: Single-Superhet starter avoids IF=fs collision; optional Dual-Superhet <= 6 GHz
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("f_min", "f_max"), [(100e6, 6000e6), (1200e6, 6000e6), (2000e6, 8000e6)])
def test_p0_2_single_superhet_starter_avoids_nyquist_collision(f_min: float, f_max: float) -> None:
    spec = RequirementSpec(name="WB", f_min_hz=f_min, f_max_hz=f_max, rtbw_hz=40e6, rbw_hz=10e3)
    sugs = suggest_architectures(spec)
    sh = next(s for s in sugs if s.architecture_kind == "single_superhet")
    assert sh.nyquist_collisions_hz == []
    assert sh.candidate_if1_hz is not None
    assert sh.chain.adc is not None
    # Must not land on k * fs / 2
    nyq = 0.5 * sh.chain.adc.fs_hz
    dist = min(abs(sh.candidate_if1_hz - k * nyq) for k in range(1, 6))
    assert dist > 0.5 * spec.rtbw_hz + 20e6


def test_p2_5_optional_dual_superhet_starter_below_6ghz() -> None:
    spec = RequirementSpec(name="WB-Sub6", f_min_hz=1200e6, f_max_hz=6000e6, rtbw_hz=40e6, rbw_hz=10e3)
    sugs_default = suggest_architectures(spec)
    assert {s.architecture_kind for s in sugs_default} == {"direct_rf", "single_superhet"}
    sugs_with_dual = suggest_architectures(spec, include_dual_sub6=True)
    assert {s.architecture_kind for s in sugs_with_dual} == {"direct_rf", "single_superhet", "dual_superhet"}
    dual = next(s for s in sugs_with_dual if s.architecture_kind == "dual_superhet")
    assert dual.nyquist_collisions_hz == []


# ---------------------------------------------------------------------------
# P0-3 & P2-3: Suite member diagnostics rollup & NF/G_T diagnostic traces
# ---------------------------------------------------------------------------
def test_p0_3_and_p2_3_suite_member_diagnostics_and_nf_gt_traces() -> None:
    # Intentional IF=1500 MHz on fs=1.5 GSPS -> Nyquist collision MUST bubble up to SuiteEvaluationRecord
    suite_bad = _make_two_rx_suite(sh_if_hz=1500e6)
    rec_bad = evaluate_suite(suite_bad)
    codes_bad = {d.code for d in rec_bad.member_diagnostics}
    assert "NYQUIST_DEAD_ZONE_COLLISION" in codes_bad or "ADC_NYQUIST_BOUNDARY" in codes_bad
    assert "REACTIVE_MIXER_IMAGE_TERMINATION" in codes_bad

    # Retuned IF=450 MHz -> Nyquist collision cleared, LOW_IMAGE_REJECTION surfaced, NF_IEEE & G_T traces present
    suite_450 = _make_two_rx_suite(sh_if_hz=450e6)
    rec_450 = evaluate_suite(suite_450)
    codes_450 = {d.code for d in rec_450.member_diagnostics}
    assert "NYQUIST_DEAD_ZONE_COLLISION" not in codes_450
    assert "ADC_NYQUIST_BOUNDARY" not in codes_450
    assert "LOW_IMAGE_REJECTION" in codes_450

    diag_metrics = {t.metric for t in rec_450.diagnostic_traces}
    assert {"NF_IEEE", "G_T"}.issubset(diag_metrics)
    # Sample traces for replay stay strictly MDS / SFDR3
    assert {t.metric for t in rec_450.sample_traces} == {"MDS", "SFDR3"}

    # Plot helpers handle NF_IEEE, G_T, log_freq, and horizontal limit line
    fig_nf = plot_suite_sampled_metric(rec_450, "svc_main", "NF_IEEE", log_freq=True)
    assert fig_nf.layout.xaxis.type == "log"
    assert len(fig_nf.data) > 0
    fig_gt = plot_suite_sampled_metric(rec_450, "svc_main", "G_T")
    assert len(fig_gt.data) > 0
    fig_pwr = plot_suite_chassis_power(rec_450)
    assert len(fig_pwr.layout.shapes) >= 1  # Horizontal dashed Limit (W) line


# ---------------------------------------------------------------------------
# P0-4: Reflective stopband filter delta_gt_db attribution & domain mismatch warning
# ---------------------------------------------------------------------------
def test_p0_4_reflective_stopband_filter_attribution_and_mismatch_warning() -> None:
    ch = _make_wb_superhet_chain(if_hz=450e6, if_bpf_lo_hz=1476e6, if_bpf_hi_hz=1524e6)
    freqs = np.linspace(1200e6, 6000e6, 11)
    res = evaluate_cascade(ch, freqs, temp_c=25.0)
    tbl = build_stage_table(ch, res, freq_idx=0)
    by_id = {r.stage_id: r for r in tbl.rows}
    flt_row = by_id["if_bpf"]
    assert flt_row.delta_gt_db is not None and flt_row.delta_gt_db < -40.0
    assert flt_row.is_reflective_stopband is True

    fp = compute_frequency_plan_summary(ch, freqs, rtbw_hz=40e6)
    assert any(
        iss["code"] == "FILTER_PASSBAND_DOMAIN_MISMATCH" and iss["stage_id"] == "if_bpf"
        for iss in fp["issues"]
    )


# ---------------------------------------------------------------------------
# P1-1: Chassis power preserves nom_v and Option A separates declared vs measured
# ---------------------------------------------------------------------------
def test_p1_1_chassis_power_preserves_nominal_and_option_a_epistemic_status() -> None:
    entry = rf.ChassisPowerEntry(
        entry_id="pe_nom_unc",
        boundary_id="b_chassis",
        scope_kind="owner",
        owner_id="inst_rx1",
        config_id="cfg_steady",
        condition_ids=["dwell_nom"],
        bound_kind="nominal",
        power_w=8.0,
        uncertainty_plus_minus_w=4.0,
        uncertainty_admissible_as_bound=True,
        origin="engineering_judgment",
        source_ref="Estimate",
    )
    lo, hi, nom = power_entry_bounds(entry)
    assert (lo, hi, nom) == (4.0, 12.0, 8.0)

    # Option A: engineering_judgment bounds -> PROVISIONAL_ESTIMATED (declared_upper_bound)
    rec_decl = evaluate_suite(_make_two_rx_suite(power_origin="engineering_judgment"))
    pwr_decl = rec_decl.power_summaries[0]
    assert pwr_decl.status == ComplianceStatus.PROVISIONAL_ESTIMATED
    assert pwr_decl.value_kind == "declared_upper_bound"
    assert pwr_decl.nominal_estimate_w == pytest.approx(14.3)
    assert pwr_decl.upper_bound_w == pytest.approx(22.0)
    from corede.ui.suite_evaluate import _power_decision_value
    assert _power_decision_value(pwr_decl) == pytest.approx(22.0)

    # Measured bounds -> PASS (complete_upper_bound)
    rec_meas = evaluate_suite(_make_two_rx_suite(power_origin="measured"))
    pwr_meas = rec_meas.power_summaries[0]
    assert pwr_meas.status == ComplianceStatus.PASS
    assert pwr_meas.value_kind == "complete_upper_bound"
    assert pwr_meas.nominal_estimate_w == pytest.approx(14.3)


# ---------------------------------------------------------------------------
# P1-2: Suite Context projects suite temperature corners onto member RequirementSpec
# ---------------------------------------------------------------------------
def test_p1_2_suite_context_projects_temperature_corners() -> None:
    suite = _make_two_rx_suite()
    sess = WorkbenchSession()
    s_slot = sess.open_suite(suite)
    sess.evaluate_suite_slot_sync(s_slot.slot_id)
    m_slot = sess.drill_into_suite_member(s_slot.slot_id, "def_rx2")
    eval_doc, scen_ov, _, _ = sess.build_suite_member_eval_inputs(m_slot.slot_id)
    assert eval_doc.requirements.spec.temp_min_c == 0.0
    assert eval_doc.requirements.spec.temp_max_c == 55.0
    assert scen_ov is not None and scen_ov.temp_corners_c == (0.0, 25.0, 55.0)
    sess.evaluate_slot_sync(m_slot.slot_id)
    warns = sess.aggregated_warnings(m_slot.slot_id)
    assert not any(w.code == "COMPLIANCE_PARTIAL_TEMP_COVERAGE" for _, w in warns)


# ---------------------------------------------------------------------------
# P1-3: sweep_if_plan supports tuned_if mixers
# ---------------------------------------------------------------------------
def test_p1_3_sweep_if_plan_supports_tuned_if_mixer() -> None:
    ch = _make_wb_superhet_chain(if_hz=450e6)
    freqs = np.linspace(1200e6, 6000e6, 9)
    cands = sweep_if_plan(ch, freqs, [350e6, 450e6, 550e6], lo_sides=("high", "low"), p_rf_dbm=-30.0)
    assert len(cands) == 6
    assert {c.if1_center_hz for c in cands} == {350e6, 450e6, 550e6}


# ---------------------------------------------------------------------------
# P3: A/B comparison plot assigns distinct per-corner colors
# ---------------------------------------------------------------------------
def test_p3_ab_comparison_plot_distinct_corner_colors() -> None:
    suite_a = _make_two_rx_suite()
    suite_b = suite_a.model_copy(
        update={
            "allocations": [
                suite_a.allocations[0].model_copy(update={"eligible_intervals_hz": [rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=1000e6)]}),
                suite_a.allocations[1].model_copy(update={"eligible_intervals_hz": [rf.FreqIntervalHz(f_min_hz=1000e6, f_max_hz=6000e6)]}),
            ],
            "handoffs": [suite_a.handoffs[0].model_copy(update={"seam_freq_hz": 1000e6})],
        }
    )
    rec_a = evaluate_suite(suite_a)
    rec_b = evaluate_suite(suite_b)
    fig = plot_suite_comparison_metric(rec_a, rec_b, "svc_main", "MDS")
    b_colors = [tr.line.color for tr in fig.data if str(tr.name).startswith("B:")]
    assert len(set(b_colors)) == 3  # Distinct color for +0, +25, +55 C


# ---------------------------------------------------------------------------
# P2-1 & P2-4: Right drawer omits overlay & Coherence hides IF/LO on Direct-RF
# ---------------------------------------------------------------------------
def test_p2_1_and_p2_4_drawer_non_overlay_and_direct_rf_coherence_hides_if_lo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = _make_two_rx_suite()
    suite_path = tmp_path / "wb.corede-suite.json"
    rf.save_system_suite(suite, suite_path)

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as ui_app

        monkeypatch.setattr(ui_app, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    # Verify RightDrawer does NOT set overlay=True
                    drawers = [el for el in user.client.elements.values() if isinstance(el, ui.right_drawer)]
                    assert drawers
                    assert not drawers[0]._props.get("overlay", False)

                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("wb.corede-suite.json", retries=10)
                    with user.scope(ui.dialog):
                        user.find(kind=ui.button, content="Open").click()
                    await user.should_see("Member RF Health Warnings", retries=20)
                    user.find(kind=ui.tab, content="Receivers").click()
                    await user.should_see("Direct-RF 1", retries=15)
                    open_drf = next(
                        b for b in user.find(kind=ui.button).elements
                        if b.props.get("aria-label") == "Open Direct-RF 1 in Member Workbench"
                    )
                    click_ev = next(e for e in open_drf._event_listeners.values() if e.type == "click")
                    with open_drf:
                        click_ev.handler(None)
                    await user.should_see("Suite Member: WB-ESM-2Ch", retries=15)
                    user.find(kind=ui.tab, content="Coherence & Array").click()
                    await user.should_see("Scope 1 — Common-Path Channel Coherence", retries=15)
                    num_labels = {el.props.get("label") for el in user.find(kind=ui.number).elements}
                    assert "RF Delay (ns)" in num_labels
                    assert "IF1 Delay (ns)" not in num_labels
                    assert "IF2 Delay (ns)" not in num_labels
                    await user.should_not_see("LO1 Distribution Tree")
                    await user.should_not_see("LO2 Distribution Tree")
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
