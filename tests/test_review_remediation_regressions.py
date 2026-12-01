"""Regression tests covering all P0, P1, and P2 fixes from the 2026-12-01 RF engineer review."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import httpx2
import numpy as np
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User
import pytest

import corede.engine as rf
from corede.designs.presets.sub6_baseline import get_presets
from corede.render import (
    plot_suite_comparison_metric,
    plot_suite_sampled_metric,
    render_suite_svg,
)
from corede.ui.session import WorkbenchSession


def _make_two_rx_suite(*, with_lna_noise_params: bool = False) -> rf.SystemSuite:
    lna = rf.GenericLNA(
        "lna1",
        name="Input LNA",
        gain_db=18.0,
        nf_db=1.5,
        iip3_dbm=16.0,
        p1db_dbm=4.0,
        dc_power_w=0.5,
    )
    if with_lna_noise_params:
        lna = lna.model_copy(
            update={
                "f_min_db": 1.35,
                "gamma_opt": complex(0.08, 0.04),
                "rn_ohm": 10.0,
            }
        )
    bank = rf.GenericSwitchedBank(
        "presel_bank",
        branches=[
            rf.FilterBranch(
                branch_id="b1",
                f_low_hz=50e6,
                f_high_hz=1200e6,
                stages=[rf.ButterworthFilter("b1_flt", f_low_hz=50e6, f_high_hz=1200e6, order=4, insertion_loss_db=1.2)],
            )
        ],
    )
    ch1 = rf.Chain(
        name="Low-Band Direct-RF",
        stages=[rf.GenericLimiter("lim1", insertion_loss_db=0.5, vswr=1.2), bank, lna],
        antenna=rf.Antenna(id="ant1", name="Mast", vswr=2.0, t_ant_mode="residential"),
        adc=rf.ADC(id="adc1", fs_hz=4.0e9, f_adc_bw_hz=4.0e9, p_fs_dbm=10.0, nsd_dbfs_hz=-153.0),
        rbw_hz=1e3,
        rtbw_hz=20e6,
        snr_min_db=10.0,
    )
    doc1 = rf.DesignDocument(
        name="Low-Band Direct-RF",
        chain=ch1,
        scenario=rf.EvaluationScenario(f_min_hz=100e6, f_max_hz=500e6, n_points=5, rbw_hz=1e3, rtbw_hz=20e6, snr_min_db=10.0),
        requirements=rf.DesignRequirements(
            spec=rf.RequirementSpec(f_min_hz=100e6, f_max_hz=500e6, rbw_hz=1e3, rtbw_hz=20e6)
        ),
    )
    ch2 = ch1.model_copy(update={"name": "High-Band Direct-RF"})
    doc2 = rf.DesignDocument(
        name="High-Band Direct-RF",
        chain=ch2,
        scenario=rf.EvaluationScenario(f_min_hz=500e6, f_max_hz=1000e6, n_points=5, rbw_hz=1e3, rtbw_hz=20e6, snr_min_db=10.0),
        requirements=rf.DesignRequirements(
            spec=rf.RequirementSpec(f_min_hz=500e6, f_max_hz=1000e6, rbw_hz=1e3, rtbw_hz=20e6)
        ),
    )
    return rf.SystemSuite(
        name="Remediation Test Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Common Bulkhead")],
            cases=[
                rf.OperatingCase(
                    case_id="c1",
                    label="Wideband Search",
                    sampled_temp_corners_c=[25.0, 65.0],
                    conditions=[rf.OperatingCondition(condition_id="dwell_nom", label="Nominal Dwell", temp_c=25.0)],
                )
            ],
            services=[
                rf.Service(
                    service_id="svc1",
                    case_id="c1",
                    label="50–1000 MHz",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=1000e6)],
                    required_plane_id="p_ant",
                    rbw_hz=10e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                    linearity_mode="coherent",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[100e6, 500e6, 1000e6]),
                    source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
                    window_spec=rf.WindowSpec(
                        occupied_width_hz=20e6,
                        edge_guard_hz=2e6,
                        acceptance_criterion="<= 2 dB flatness",
                        required_condition_ids=["dwell_nom"],
                    ),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(
                    requirement_id="req_sfdr3",
                    label="SFDR3",
                    service_id="svc1",
                    metric="SFDR3",
                    limit=70.0,
                    admit_estimated=True,
                ),
                rf.SampledTargetRequirement(
                    requirement_id="req_mds",
                    label="MDS",
                    service_id="svc1",
                    metric="MDS",
                    limit=-115.0,
                    admit_estimated=True,
                ),
            ],
        ),
        designs=[
            rf.ReceiverDefinition(definition_id="def1", label="RX1", design=doc1),
            rf.ReceiverDefinition(definition_id="def2", label="RX2", design=doc2),
        ],
        instances=[
            rf.ReceiverInstance(instance_id="inst1", definition_id="def1", label="RX1", native_plane_id="p_ant"),
            rf.ReceiverInstance(instance_id="inst2", definition_id="def2", label="RX2", native_plane_id="p_ant"),
        ],
        interfaces=[
            rf.SystemInterface(interface_id="if1", label="RX1 In", target_instance_id="inst1", direct_plane_correspondence={"p_ant": "p_ant"}),
            rf.SystemInterface(interface_id="if2", label="RX2 In", target_instance_id="inst2", direct_plane_correspondence={"p_ant": "p_ant"}),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg1",
                label="Steady",
                instance_modes={"inst1": "active", "inst2": "active"},
                interface_availability={"if1": "available", "if2": "available"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
        allocations=[
            rf.Allocation(allocation_id="al1", service_id="svc1", instance_id="inst1", interface_id="if1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=600e6)], priority=1),
            rf.Allocation(allocation_id="al2", service_id="svc1", instance_id="inst2", interface_id="if2", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=500e6, f_max_hz=1000e6)], priority=2),
        ],
        handoffs=[
            rf.Handoff(handoff_id="ho1", service_id="svc1", seam_freq_hz=500e6, from_allocation_id="al1", to_allocation_id="al2")
        ],
    )


def test_incomplete_window_observation_reports_draft_not_stale() -> None:
    """P1-4: Blank-basis incomplete WindowObservation must report incomplete draft, never stale basis."""
    suite = _make_two_rx_suite(with_lna_noise_params=True)
    draft_obs = rf.WindowObservation(
        observation_id="wo_draft",
        instance_id="inst1",
        interface_id="if1",
        config_id="cfg1",
        plane_id="p_ant",
        case_id="c1",
        condition_ids=["dwell_nom"],
        criterion="<= 2 dB flatness",
        observed_window_hz=None,
        support_mode="usable_rf_intervals",
        intervals_hz=[rf.FreqIntervalHz(f_min_hz=80e6, f_max_hz=620e6)],
        covers_full_path=True,
        origin="engineering_judgment",
        source_ref="Bench Rev 1",
        basis_revision=None,
    )
    suite = suite.model_copy(
        update={
            "verification_inputs": suite.verification_inputs.model_copy(
                update={"window_observations": [draft_obs]}
            )
        }
    )
    rec = rf.evaluate_suite(suite)
    win_row = next(r for r in rec.governing_rows if r.method == "instantaneous_window")
    assert win_row.status == rf.ComplianceStatus.UNEVALUATED
    notes = " ".join(win_row.details.get("notes", []))
    assert "incomplete draft" in notes.lower()
    assert "is stale against current hardware/config basis" not in notes


def test_lna_scalar_noise_params_update_resolves_source_applicability_provisionally() -> None:
    """P1-1: Adding F_min/Gamma_opt/Rn via apply_scalar_datasheet_update unlocks provisional MDS/SFDR3."""
    suite_open = _make_two_rx_suite(with_lna_noise_params=False)
    rec_open = rf.evaluate_suite(suite_open)
    mds_open = next(r for r in rec_open.governing_rows if r.parent_requirement_id == "req_mds")
    assert mds_open.status == rf.ComplianceStatus.UNEVALUATED

    # Plot with include_exploratory=True overlays dashed excluded traces without changing governing verdict
    fig_empty = plot_suite_sampled_metric(rec_open, "svc1", "MDS", include_exploratory=False)
    assert len(fig_empty.data) == 0
    assert fig_empty.layout.xaxis.range == (100.0, 1000.0)
    fig_exp = plot_suite_sampled_metric(rec_open, "svc1", "MDS", include_exploratory=True)
    assert len(fig_exp.data) >= 1
    assert any("Exploratory" in (t.name or "") for t in fig_exp.data)

    # Upgrade both member definitions with estimated scalar noise parameters
    new_designs = []
    for d in suite_open.designs:
        upd_doc = rf.apply_scalar_datasheet_update(
            d.design,
            "lna1",
            {"f_min_db": 1.35, "gamma_opt": complex(0.08, 0.04), "rn_ohm": 10.0},
            source="estimated",
            note="Datasheet estimate",
        )
        new_designs.append(d.model_copy(update={"design": upd_doc}))
    suite_np = suite_open.model_copy(update={"designs": new_designs})
    rec_np = rf.evaluate_suite(suite_np)
    mds_np = next(r for r in rec_np.governing_rows if r.parent_requirement_id == "req_mds")
    assert mds_np.status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED
    assert mds_np.value is not None


def test_suite_context_overlay_non_destructive_and_matches_service_conditions() -> None:
    """P1-2: Suite Context evaluates embedded receiver on active suite span/RBW/290K without mutating doc."""
    suite = _make_two_rx_suite(with_lna_noise_params=True)
    sess = WorkbenchSession()
    ssl = sess.create_new_suite(suite, evaluate=True)
    m_slot = sess.drill_into_suite_member(ssl.slot_id, "def1", evaluate=True)
    orig_rev = m_slot.doc.content_revision

    assert m_slot.use_suite_context is True
    assert m_slot.last_record is not None
    assert m_slot.last_record.effective_conditions["rbw_hz"] == pytest.approx(10e3)
    assert set(m_slot.last_cascade.evaluated_temp_corners_c) == {25.0, 65.0}
    # Must NOT have mutated saved standalone doc or marked it dirty
    assert m_slot.doc.content_revision == orig_rev
    assert not m_slot.is_dirty

    # Switching to Standalone Defaults restores the saved 1 kHz RBW & residential noise
    sess.set_member_context_mode(m_slot.slot_id, False)
    sess.evaluate_slot_sync(m_slot.slot_id)
    assert m_slot.last_record.effective_conditions["rbw_hz"] == pytest.approx(1e3)
    assert m_slot.doc.content_revision == orig_rev


def test_comparison_overlay_plot_and_svg_dynamic_badge_width() -> None:
    """P2-2 & P2-5: A vs B comparison overlay plot and non-clipped SVG verdict badge."""
    suite_a = _make_two_rx_suite(with_lna_noise_params=True)
    suite_b = rf.fork_system_suite(suite_a, new_name="Candidate B")
    cmp_rec = rf.compare_suites(suite_a, suite_b, brief_from="a")
    fig = plot_suite_comparison_metric(cmp_rec.record_a, cmp_rec.record_b, "svc1", "MDS")
    assert len(fig.data) >= 2
    assert "A vs B Overlay" in (fig.layout.title.text or "")

    # SVG badge width must expand cleanly for long status labels like Provisional · partial coverage
    rec_partial = cmp_rec.record_a.model_copy(update={"overall_status": rf.ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE})
    svg = render_suite_svg(rec_partial)
    assert "Provisional · partial coverage" in svg
    assert 'width="150"' not in svg  # dynamically widened beyond legacy 150 px


def test_single_superhet_preset_is_adc_bandwidth_consistent() -> None:
    """P2-4: Single-Superhet (L/S-Band) preset uses tuned 150 MHz IF cleanly inside ADC BW."""
    ch, _, freqs = get_presets()["Single-Superhet (L/S-Band)"]
    mix = next(s for s in ch.stages if isinstance(s, rf.Mixer))
    assert mix.lo_mode == "tuned_if"
    assert mix.if_freq_hz == pytest.approx(150e6)
    summary = rf.compute_frequency_plan_summary(ch, freqs)
    codes = {iss["code"] for iss in summary["issues"]}
    assert "ADC_BW_EXCEEDED" not in codes


def test_browser_switched_bank_drawer_and_modeled_suite_plot_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-1 & P0-2: SwitchedBank drawer renders without AttributeError and plot survives suite switch."""
    suite = _make_two_rx_suite(with_lna_noise_params=True)
    suite_path = tmp_path / "sb_suite.corede-suite.json"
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
                    await user.should_see("sb_suite.corede-suite.json")
                    open_btn = next(
                        b for b in user.find(kind=ui.button).elements
                        if b.props.get("aria-label") == "Open sb_suite.corede-suite.json"
                    )
                    click_ev = next(e for e in open_btn._event_listeners.values() if e.type == "click")
                    with open_btn:
                        res = click_ev.handler(None)
                        if asyncio.iscoroutine(res):
                            await res
                    await user.should_see("Remediation Test Suite", retries=20)

                    # P0-1: Open SwitchedBank stage drawer via Receivers inventory drill-down -> zero AttributeError!
                    user.find(kind=ui.tab, content="Receivers").click()
                    await user.should_see("Open in Member Workbench", retries=20)
                    user.find(kind=ui.button, content="Open in Member Workbench").click()
                    await user.should_see("presel_bank", retries=20)
                    await asyncio.sleep(0.3)
                    m_slot = sess.active_slot
                    assert m_slot is not None
                    # Select presel_bank stage via card click
                    stage_card = next(
                        card for card in user.find(kind=ui.card).elements
                        if card.props.get("data-stage-id") == "presel_bank"
                    )
                    card_click = next(e for e in stage_card._event_listeners.values() if e.type == "click")
                    with stage_card:
                        card_click.handler()
                    await user.should_see("SwitchedBank Branches", retries=15)

                    # P0-2: Switch from open suite to Try a modeled system -> MDS plot must render!
                    user.find(kind=ui.button, content="New SystemSuite").click()
                    await user.should_see("Load modeled MDS example", retries=15)
                    user.find(kind=ui.button, content="Load modeled MDS example").click()
                    await user.should_see("Matched-source MDS example", retries=15)
                    user.find(kind=ui.button, content="Next").click()
                    await user.should_see("Case Label", retries=15)
                    user.find(kind=ui.button, content="Next").click()
                    await user.should_see("Add Estimated Starter", retries=15)
                    user.find(kind=ui.button, content="Next").click()
                    await user.should_see("Create & Evaluate Suite", retries=15)
                    user.find(kind=ui.button, content="Create & Evaluate Suite").click()
                    await user.should_see("Matched-source MDS example", retries=25)
                    await asyncio.sleep(0.5)
                    plot_titles = [
                        (p.figure.layout.title.text or "")
                        for p in user.find(kind=ui.plotly).elements
                        if p.figure and p.figure.layout and p.figure.layout.title
                    ]
                    assert any("MDS (dBm)" in t for t in plot_titles), f"Expected MDS plot after suite switch, got: {plot_titles}"
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled exceptions: {exceptions}"


def test_engine_and_render_have_zero_nicegui_imports() -> None:
    """Layer purity guard: corede.engine and corede.render must never import nicegui."""
    root = Path(__file__).resolve().parent.parent / "src" / "corede"
    for sub in ("engine", "render"):
        for py in (root / sub).rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(a.name.split(".")[0] != "nicegui" for a in node.names), f"nicegui import in {py}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] != "nicegui", f"nicegui import in {py}"
