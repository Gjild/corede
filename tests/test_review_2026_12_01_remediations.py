"""Regression tests for the 2026-12-01 independent hands-on RF engineer review remediations.

Covers P0, P1, P2 fixes and SystemSuite UX architecture improvements:
- P0-1: Multi-corner Guided 1D Sweep (worst-case across temp_corners_c, ADC headroom, plot corner label)
- P0-2: Quick Power Budget epistemic guard (no silent erasure of Upper (W) on Modeled origin)
- P0-3: StageTableData.to_dict_rows() emits populated kind, g_a, and nf cells
- P1-1: is_domain_fresh() and ensure_domain() share slot.freq_idx for drilled suite members
- P1-2: Drilled suite-member forced grid preserves filter/SwitchedBank breakpoints
- P1-3: REACTIVE_MIXER_IMAGE_TERMINATION gated on |Gamma_out,im| > 0.7 (no false positive at 0.068)
- P2-1 / P2-2: Non-crossing A/B seam labels, chassis power legend spacing, MDS limit bg, starter s_params provenance
- SystemSuite SYSTEM sub-tabbing and anchor deep-link switching
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

import corede.engine as rf
from corede.render.plots import plot_level_ladder, plot_lpi_spectrum, plot_sweep_1d
from corede.render.suite_plots import (
    plot_suite_chassis_power,
    plot_suite_comparison_metric,
    plot_suite_sampled_metric,
)
from corede.render.tables import build_stage_table
from corede.ui.arch_picker import apply_starter_estimated_lna_noise_params
from corede.ui.session import WorkbenchSession


def _make_dual_band_suite() -> rf.SystemSuite:
    """Build a minimal two-receiver suite matching the 100-6000 MHz review scenario."""
    low_spec = rf.RequirementSpec(name="Low", f_min_hz=100e6, f_max_hz=1500e6, rtbw_hz=40e6, rbw_hz=10e3, ref_snr_db=10.0)
    high_spec = rf.RequirementSpec(name="High", f_min_hz=1200e6, f_max_hz=6000e6, rtbw_hz=40e6, rbw_hz=10e3, ref_snr_db=10.0)
    low_sug = next(s for s in rf.suggest_architectures(low_spec) if s.architecture_kind == "direct_rf")
    high_sug = next(s for s in rf.suggest_architectures(high_spec) if s.architecture_kind == "single_superhet")

    low_doc = rf.DesignDocument(
        name="Low-Band Direct-RF",
        chain=apply_starter_estimated_lna_noise_params(low_sug.chain),
        scenario=rf.EvaluationScenario(f_min_hz=100e6, f_max_hz=1500e6, rbw_hz=10e3, rtbw_hz=40e6, snr_min_db=10.0),
        requirements=rf.DesignRequirements(spec=low_spec),
    )
    high_doc = rf.DesignDocument(
        name="High-Band Superhet",
        chain=apply_starter_estimated_lna_noise_params(high_sug.chain),
        scenario=rf.EvaluationScenario(f_min_hz=1200e6, f_max_hz=6000e6, rbw_hz=10e3, rtbw_hz=40e6, snr_min_db=10.0),
        requirements=rf.DesignRequirements(spec=high_spec),
    )

    return rf.SystemSuite(
        name="Dual-Band Review Suite",
        brief=rf.SuiteBrief(
            engineering_question="Meet -118 dBm MDS across 100-6000 MHz at -20/25/65 C?",
            source_revision="Rev A",
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="b_chassis", label="Main Chassis"),
            cases=[
                rf.OperatingCase(
                    case_id="c_main",
                    label="Steady Acquisition",
                    acquisition_mode="separate_dwells",
                    sampled_temp_corners_c=[-20.0, 25.0, 65.0],
                    conditions=[rf.OperatingCondition(condition_id="dwell_nom", label="Nominal Dwell", temp_c=25.0)],
                )
            ],
            services=[
                rf.Service(
                    service_id="svc_main",
                    case_id="c_main",
                    label="Wideband Surveillance",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=6000e6)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(
                        ranges=[rf.FreqGridRange(f_min_hz=100e6, f_max_hz=6000e6, n_points=21)]
                    ),
                    rbw_hz=10e3,
                    rtbw_hz=40e6,
                    ref_snr_db=10.0,
                    linearity_mode="coherent",
                    source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(
                    requirement_id="req_mds",
                    label="MDS",
                    service_id="svc_main",
                    metric="MDS",
                    limit=-118.0,
                    admit_estimated=True,
                ),
                rf.SampledTargetRequirement(
                    requirement_id="req_sfdr3",
                    label="SFDR3",
                    service_id="svc_main",
                    metric="SFDR3",
                    limit=80.0,
                    admit_estimated=True,
                ),
                rf.StaticHandoffRequirement(
                    requirement_id="req_handoff",
                    label="Crossover MDS step",
                    service_id="svc_main",
                    handoff_scope="every_change",
                    check_kind="metric_step",
                    metric="MDS",
                    max_abs_step=2.5,
                    admit_estimated=True,
                ),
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
            rf.ReceiverDefinition(definition_id="def_low", label="Low-Band Direct-RF", design=low_doc),
            rf.ReceiverDefinition(definition_id="def_high", label="High-Band Superhet", design=high_doc),
        ],
        instances=[
            rf.ReceiverInstance(instance_id="inst_low", definition_id="def_low", label="Low-Band Direct-RF", native_plane_id="p_ant", chassis_membership="included"),
            rf.ReceiverInstance(instance_id="inst_high", definition_id="def_high", label="High-Band Superhet", native_plane_id="p_ant", chassis_membership="included"),
        ],
        interfaces=[
            rf.SystemInterface(interface_id="if_low", label="Low Input", target_instance_id="inst_low", exposed_plane_ids=["p_ant"], direct_plane_correspondence={"p_ant": "p_ant"}),
            rf.SystemInterface(interface_id="if_high", label="High Input", target_instance_id="inst_high", exposed_plane_ids=["p_ant"], direct_plane_correspondence={"p_ant": "p_ant"}),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg_steady",
                label="Steady",
                instance_modes={"inst_low": "active", "inst_high": "active"},
                interface_availability={"if_low": "available", "if_high": "available"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c_main", config_id="cfg_steady")],
        allocations=[
            rf.Allocation(allocation_id="al_low", service_id="svc_main", instance_id="inst_low", interface_id="if_low", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=1350e6)], priority=1),
            rf.Allocation(allocation_id="al_high", service_id="svc_main", instance_id="inst_high", interface_id="if_high", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1350e6, f_max_hz=6000e6)], priority=2),
        ],
        handoffs=[
            rf.Handoff(handoff_id="ho_1", service_id="svc_main", seam_freq_hz=1350e6, from_allocation_id="al_low", to_allocation_id="al_high")
        ],
    )


def test_p0_1_guided_sweep_1d_evaluates_all_temp_corners() -> None:
    """Guided 1D Sweep must evaluate worst-case across all scenario corners, not temp_corners_c[0]."""
    suite = _make_dual_band_suite()
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)
    m_slot = sess.drill_into_suite_member(ssl.slot_id, "def_high")
    sess.evaluate_slot_sync(m_slot.slot_id)

    sw, _ = sess.run_guided_sweep_1d(m_slot.slot_id, "dsa1", "attenuation_db", [0.0, 2.0, 4.0])
    assert sw.evaluated_temp_corners_c == (-20.0, 25.0, 65.0)
    assert sw.adc_headroom_db is not None
    assert np.all(np.isfinite(sw.adc_headroom_db))

    # Compare against cold-only (-20 C) vs hot (+65 C): multi-corner NF must be >= hot corner NF (> cold NF)
    eval_doc, scen_ov, _, _ = sess.build_suite_member_eval_inputs(m_slot.slot_id)
    freqs = np.asarray(m_slot.last_record.evaluated_grid_hz, dtype=float)  # type: ignore[union-attr]
    sw_cold = rf.sweep(
        eval_doc.chain.model_copy(update={"rbw_hz": 10e3, "rtbw_hz": 40e6, "snr_min_db": 10.0}),
        ("dsa1", "attenuation_db"),
        [0.0],
        freqs,
        temp_c=-20.0,
    )
    sw_hot = rf.sweep(
        eval_doc.chain.model_copy(update={"rbw_hz": 10e3, "rtbw_hz": 40e6, "snr_min_db": 10.0}),
        ("dsa1", "attenuation_db"),
        [0.0],
        freqs,
        temp_c=65.0,
    )
    assert isinstance(sw_cold, rf.Sweep1DResult) and isinstance(sw_hot, rf.Sweep1DResult)
    assert float(np.max(sw.nf_ieee_db[0])) > float(np.max(sw_cold.nf_ieee_db[0])) + 0.15
    assert float(np.max(sw.nf_ieee_db[0])) == pytest.approx(float(np.max(sw_hot.nf_ieee_db[0])), abs=1e-6)

    fig = plot_sweep_1d(sw, ref_freq_idx=0)
    assert "-20/+25/+65 °C worst-case" in str(fig.layout.title.text)
    trace_names = {t.name for t in fig.data}
    assert "ADC Headroom (dB)" in trace_names or "ADC_CLIPPING_HEADROOM Margin (dB)" in trace_names


def test_p0_3_stage_table_emits_kind_ga_nf() -> None:
    """StageTableData.to_dict_rows() must populate kind, g_a, and nf matching analytical stage NF."""
    chain = rf.Chain(
        stages=[
            rf.DSA(id="pad1", attenuation_db=3.0, insertion_loss_db=0.0, vswr=1.0),
            rf.LNA(id="lna1", gain_db=20.0, nf_db=2.0, iip3_dbm=15.0, p1db_dbm=5.0, vswr_in=1.0, vswr_out=1.0),
        ]
    )
    res = rf.evaluate_cascade(chain, np.array([1.0e9]), temp_c=16.85)  # 290.0 K exact
    tbl = build_stage_table(chain, res, freq_idx=0)
    rows = {r["stage_id"]: r for r in tbl.to_dict_rows()}

    assert rows["pad1"]["kind"] == "dsa"
    assert rows["pad1"]["g_a"] == "-3.00"
    assert float(rows["pad1"]["nf"]) == pytest.approx(3.0, abs=0.02)

    assert rows["lna1"]["kind"] == "lna"
    assert rows["lna1"]["g_a"] == "+20.00"
    assert float(rows["lna1"]["nf"]) == pytest.approx(2.0, abs=0.02)


def test_p1_1_and_p1_2_drilled_member_cache_and_breakpoints() -> None:
    """Drilled suite member must align is_domain_fresh/ensure_domain on slot.freq_idx and preserve breakpoints."""
    suite = _make_dual_band_suite()
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)

    # Drill into High-Band Superhet at 2460 MHz (a specific suite finding frequency)
    m_slot = sess.drill_into_suite_member(
        ssl.slot_id,
        "def_high",
        case_id="c_main",
        service_id="svc_main",
        instance_id="inst_high",
        interface_id="if_high",
        target_freq_hz=2460e6,
        target_temp_c=65.0,
    )
    sess.evaluate_slot_sync(m_slot.slot_id)
    assert m_slot.last_record is not None

    # Breakpoints from presel_bank must be preserved -> no COMPLIANCE_PARTIAL_FREQ_COVERAGE
    warn_codes = {w.code for w in m_slot.last_record.warnings}
    assert "COMPLIANCE_PARTIAL_FREQ_COVERAGE" not in warn_codes
    assert any(abs(f - 2460e6) < 1.0 for f in m_slot.last_record.evaluated_grid_hz)

    # Even when slot.freq_idx != doc.reference_view.freq_idx, ensure_domain + is_domain_fresh must agree!
    assert m_slot.freq_idx != m_slot.doc.reference_view.freq_idx or len(m_slot.last_record.evaluated_grid_hz) > 1
    sess.ensure_domain(m_slot.slot_id, "agc", evaluate_if_needed=False)
    assert sess.is_domain_fresh(m_slot.slot_id, "agc") is True

    sess.ensure_domain(m_slot.slot_id, "coherence_extras", evaluate_if_needed=False)
    assert sess.is_domain_fresh(m_slot.slot_id, "coherence_extras") is True

    # Starter s_params provenance should be estimated, not unknown
    lna1 = next(s for s in m_slot.doc.chain.stages if s.id == "lna1")
    assert lna1.param_provenance["s_params"].source == "estimated"
    assert sess.display_name_for_slot(m_slot.slot_id) == "High-Band Superhet"


def test_p1_3_reactive_mixer_warning_threshold() -> None:
    """REACTIVE_MIXER_IMAGE_TERMINATION must NOT fire when image sees matched source (|Gamma| <= 0.7)."""
    # Wideband bandpass filter covering both RF (2.4 GHz) and high-side image (3.2 GHz) -> well matched at image
    filt_matched = rf.ButterworthFilter(id="f_wb", f_low_hz=1.5e9, f_high_hz=4.0e9, order=3, insertion_loss_db=1.0)
    mix = rf.GenericMixer(id="mix1", lo_freq_hz=2.8e9, lo_mode="tuned_if", if_freq_hz=400e6, lo_side="high", conversion_gain_db=-7.5, nf_db=8.0, r_irm_db=20.0)
    res_matched = rf.evaluate_cascade(rf.Chain(stages=[filt_matched, mix]), np.array([2.4e9]))
    assert not any(w.code == "REACTIVE_MIXER_IMAGE_TERMINATION" for w in res_matched.warnings)

    # Narrow filter putting image (3.2 GHz) deep in stopband -> |Gamma| ~ 1.0 > 0.7 -> MUST fire
    filt_narrow = rf.ButterworthFilter(id="f_nb", f_low_hz=2.0e9, f_high_hz=2.7e9, order=5, insertion_loss_db=1.0)
    res_reactive = rf.evaluate_cascade(rf.Chain(stages=[filt_narrow, mix]), np.array([2.4e9]))
    assert any(w.code == "REACTIVE_MIXER_IMAGE_TERMINATION" for w in res_reactive.warnings)


def test_p2_plots_non_overlapping_annotations() -> None:
    """Verify non-crossing A/B seam labels, chassis power legend spacing, and limit label backgrounds."""
    suite_a = _make_dual_band_suite()
    suite_b = rf.fork_system_suite(suite_a, new_name="Rev B (1250 MHz)")
    # Move crossover down from 1350 MHz to 1250 MHz so B seam < A seam
    suite_b = suite_b.model_copy(
        update={
            "allocations": [
                a.model_copy(
                    update={
                        "eligible_intervals_hz": [
                            rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=1250e6)
                            if a.allocation_id == "al_low"
                            else rf.FreqIntervalHz(f_min_hz=1250e6, f_max_hz=6000e6)
                        ]
                    }
                )
                for a in suite_b.allocations
            ],
            "handoffs": [h.model_copy(update={"seam_freq_hz": 1250e6}) for h in suite_b.handoffs],
        }
    )
    rec_a = rf.evaluate_suite(suite_a)
    rec_b = rf.evaluate_suite(suite_b)

    fig_cmp = plot_suite_comparison_metric(rec_a, rec_b, "svc_main", "MDS")
    anns = {a.text: a for a in fig_cmp.layout.annotations if a.text and "seam" in a.text}
    assert "B seam 1250 MHz" in anns and "A seam 1350 MHz" in anns
    # Lower frequency seam (B, 1250) placed left (xanchor=right); higher seam (A, 1350) placed right (xanchor=left)
    assert anns["B seam 1250 MHz"].xanchor == "right"
    assert anns["A seam 1350 MHz"].xanchor == "left"

    fig_mds = plot_suite_sampled_metric(rec_a, "svc_main", "MDS")
    limit_anns = [a for a in fig_mds.layout.annotations if a.text and a.text.startswith("Limit:")]
    assert limit_anns and limit_anns[0].bgcolor is not None

    fig_pwr = plot_suite_chassis_power(rec_a)
    assert float(fig_pwr.layout.legend.y) <= -0.30
    assert int(fig_pwr.layout.margin.b) >= 110

    # Verify LPI unevaluated emitter note sits cleanly below x-axis title (y <= -0.65, bottom margin >= 220)
    high_chain = suite_a.designs[1].design.chain
    lpi_res = rf.evaluate_lpi_audit(high_chain, freqs_rf_hz=np.array([2.4e9, 4.0e9]))
    fig_lpi = plot_lpi_spectrum(lpi_res)
    note_anns = [a for a in fig_lpi.layout.annotations if a.text and "unevaluated emitter" in a.text]
    assert note_anns and float(note_anns[0].y) <= -0.65
    assert int(fig_lpi.layout.margin.b) >= 220


def test_system_subtabs_deep_link_and_quick_power_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SYSTEM renders 3 sub-tabs, deep-link activates Power & Evidence, and Quick Power guards Modeled Upper (W)."""
    suite = _make_dual_band_suite()
    suite_path = tmp_path / "review_dual_band.corede-suite.json"
    rf.save_system_suite(suite, suite_path)
    sess = WorkbenchSession()
    exceptions: list[BaseException] = []

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as ui_app

        monkeypatch.setattr(ui_app, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        monkeypatch.setattr(ui_app, "WorkbenchSession", lambda: sess)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions.append(exc))
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("review_dual_band.corede-suite.json", retries=15)
                    open_btn = next(
                        b for b in user.find(kind=ui.button).elements
                        if str(getattr(b, "text", "")).strip() == "Open"
                    )
                    with open_btn:
                        next(e for e in open_btn._event_listeners.values() if e.type == "click").handler(None)
                    await user.should_see("Dual-Band Review Suite", retries=25)
                    user.find(kind=ui.tab, content="System").click()
                    await user.should_see("Architecture & Routing", retries=15)
                    await user.should_see("Planes & Interfaces", retries=15)
                    await user.should_see("Power & Evidence", retries=15)
                    # Default Architecture & Routing tab shows routes & handoff controls immediately
                    await user.should_see("Move Crossover (Joint Edit)", retries=15)
                    # Switch to Evaluate and click Manage Power & Evidence in System -> activates Power & Evidence
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("Manage Power & Evidence in System", retries=15)
                    user.find(kind=ui.button, content="Manage Power & Evidence in System").click()
                    await user.should_see("Quick Power Budget", retries=15)
                    # P0-2: Both Modeled receiver Upper (W) inputs must be disabled, while + Add Subsystem Upper (W) stays enabled
                    upper_nums = [
                        el for el in user.find(kind=ui.number).elements if el.props.get("label") == "Upper (W)"
                    ]
                    assert len(upper_nums) == 3
                    assert sum(1 for el in upper_nums if not el.enabled) == 2
                    assert sum(1 for el in upper_nums if el.enabled) == 1
                finally:
                    if user.client is not None:
                        user.client.delete()
        assert exceptions == []

    asyncio.run(_run())
