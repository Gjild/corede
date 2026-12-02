"""Regression tests for the 2026-12-02 independent RF systems engineer review remediations (F1–F10)."""

from __future__ import annotations

import asyncio

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

import corede.engine as rf
from corede.engine.document import resize_coherence_channels
from corede.render.plots import plot_coherence_phase_mechanisms, plot_level_ladder
from corede.render.suite_diagram import render_suite_svg
from corede.render.suite_plots import plot_suite_chassis_power
from corede.render.suite_presentation import suite_path_label
from corede.render.tables import build_stage_table
from corede.ui.arch_picker import apply_starter_estimated_lna_noise_params
from corede.ui.session import ImportedSuiteComparisonEntry, WorkbenchSession
from corede.ui.suite_route_ui import describe_route_preview


def _build_split_band_suite(
    *,
    blocker_dbm: float = -20.0,
    rtbw_hz: float = 40e6,
    n_channels: int = 4,
    direct_rf_dsa_db: float = 4.0,
    superhet_skew_ps: tuple[float, ...] = (0.0, 10.0, 15.0, -5.0),
    direct_map: bool = True,
) -> rf.SystemSuite:
    """Build a realistic 100–6000 MHz split-band Direct-RF + Single-Superhet SystemSuite."""
    spec_lb = rf.RequirementSpec(
        name="Low Band",
        f_min_hz=100e6,
        f_max_hz=1800e6,
        rtbw_hz=rtbw_hz,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=-115.0,
        sfdr3_db=75.0,
    )
    sug_lb = next(s for s in rf.suggest_architectures(spec_lb) if s.architecture_kind == "direct_rf")
    chain_lb = apply_starter_estimated_lna_noise_params(sug_lb.chain)
    # Set DSA attenuation explicitly
    chain_lb = chain_lb.model_copy(
        update={
            "stages": [
                st.model_copy(update={"attenuation_db": direct_rf_dsa_db}) if getattr(st, "kind", None) == "dsa" else st
                for st in chain_lb.stages
            ]
        }
    )
    doc_lb = rf.DesignDocument(
        name="Direct-RF (100–1800 MHz)",
        chain=chain_lb,
        scenario=rf.EvaluationScenario(
            f_min_hz=100e6,
            f_max_hz=1800e6,
            rtbw_hz=20e6,  # deliberately differs from suite 40 MHz
            rbw_hz=1e3,
            max_blocker_dbm=-30.0,  # deliberately differs from suite -20 dBm
        ),
        requirements=rf.DesignRequirements(spec=spec_lb),
    )
    coh_lb = resize_coherence_channels(doc_lb.coherence.model_copy(update={"n_antennas": n_channels}), n_channels)
    doc_lb = doc_lb.model_copy(update={"coherence": coh_lb})

    spec_hb = rf.RequirementSpec(
        name="High Band",
        f_min_hz=1600e6,
        f_max_hz=6000e6,
        rtbw_hz=rtbw_hz,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=-115.0,
        sfdr3_db=75.0,
    )
    sug_hb = next(s for s in rf.suggest_architectures(spec_hb) if s.architecture_kind == "single_superhet")
    chain_hb = apply_starter_estimated_lna_noise_params(sug_hb.chain)
    doc_hb = rf.DesignDocument(
        name="Single-Superhet (1600–6000 MHz)",
        chain=chain_hb,
        scenario=rf.EvaluationScenario(
            f_min_hz=1600e6,
            f_max_hz=6000e6,
            rtbw_hz=20e6,
            rbw_hz=1e3,
            max_blocker_dbm=-30.0,
        ),
        requirements=rf.DesignRequirements(spec=spec_hb),
    )
    coh_hb = resize_coherence_channels(doc_hb.coherence.model_copy(update={"n_antennas": n_channels}), n_channels)
    if len(superhet_skew_ps) == n_channels:
        coh_hb = coh_hb.model_copy(
            update={
                "per_channel_clock_skew_ps": list(superhet_skew_ps),
                "per_channel_rf_delay_ns": [0.0, 0.25, -0.15, 0.30][:n_channels],
                "clock_skew_tempco_ps_per_c": 0.1,
            }
        )
    doc_hb = doc_hb.model_copy(update={"coherence": coh_hb})

    p_ant = rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector")
    p_lb = rf.PhysicalRFPlane(plane_id="p_native_rx1", label="Direct-RF Native")
    p_hb = rf.PhysicalRFPlane(plane_id="p_native_rx2", label="Single-Superhet Native")
    cond = rf.OperatingCondition(condition_id="dwell_nom", label="Nominal Steady Dwell", kind="steady_dwell", temp_c=25.0)
    case = rf.OperatingCase(
        case_id="c_main",
        label="Tactical Wideband ESM/DF",
        role="required",
        acquisition_mode="separate_dwells",
        sampled_temp_corners_c=[-20.0, 25.0, 65.0],
        conditions=[cond],
    )
    svc = rf.Service(
        service_id="svc_main",
        case_id="c_main",
        label="100 MHz - 6 GHz Coherent ESM/DF",
        required_plane_id="p_ant",
        required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=6000e6)],
        rbw_hz=1e3,
        rtbw_hz=rtbw_hz,
        ref_snr_db=10.0,
        linearity_mode="coherent",
        sample_grid=rf.SampleGridSpec(
            ranges=[rf.FreqGridRange(f_min_hz=100e6, f_max_hz=6000e6, n_points=11)]
        ),
        source_noise_basis=rf.SourceNoiseBasis(
            source_mode="nominal_50ohm",
            noise_mode="nominal_290k",
            stimulus_mode="brief_explicit",
            p_avail_s_dbm=blocker_dbm,
        ),
    )
    brief = rf.SuiteBrief(
        engineering_question="Can 4-ch split-band meet wideband ESM/DF targets?",
        source_revision="Rev 1.0",
        physical_planes=[p_ant, p_lb, p_hb],
        chassis_boundary=rf.ChassisBoundary(boundary_id="b_chassis", label="Main Chassis"),
        cases=[case],
        services=[svc],
        requirements=[
            rf.SampledTargetRequirement(
                requirement_id="req_mds",
                label="Band MDS",
                service_id="svc_main",
                metric="MDS",
                limit=-115.0,
                admit_estimated=True,
            ),
            rf.SampledTargetRequirement(
                requirement_id="req_sfdr3",
                label="Band SFDR3",
                service_id="svc_main",
                metric="SFDR3",
                limit=75.0,
                admit_estimated=True,
            ),
            rf.StaticHandoffRequirement(
                requirement_id="req_handoff",
                label="Crossover MDS step",
                service_id="svc_main",
                handoff_scope="every_change",
                check_kind="metric_step",
                metric="MDS",
                max_abs_step=1.5,
                admit_estimated=True,
            ),
            rf.ChassisPowerRequirement(
                requirement_id="req_power",
                label="Chassis <= 35 W",
                boundary_id="b_chassis",
                max_power_w=35.0,
                case_condition_scopes={"c_main": ["dwell_nom"]},
            ),
        ],
    )
    return rf.SystemSuite(
        name="Tactical 4-Ch ESM/DF",
        brief=brief,
        designs=[
            rf.ReceiverDefinition(definition_id="def_lb", label="Direct-RF (100–1800 MHz)", design=doc_lb),
            rf.ReceiverDefinition(definition_id="def_hb", label="Single-Superhet (1600–6000 MHz)", design=doc_hb),
        ],
        instances=[
            rf.ReceiverInstance(
                instance_id="inst_rx1",
                label="Direct-RF (100–1800 MHz)",
                definition_id="def_lb",
                native_plane_id="p_native_rx1",
                chassis_membership="included",
            ),
            rf.ReceiverInstance(
                instance_id="inst_rx2",
                label="Single-Superhet (1600–6000 MHz)",
                definition_id="def_hb",
                native_plane_id="p_native_rx2",
                chassis_membership="included",
            ),
        ],
        interfaces=[
            rf.SystemInterface(
                interface_id="if_rx1",
                label="Direct-RF (100–1800 MHz) Input",
                role="rf_input",
                target_instance_id="inst_rx1",
                exposed_plane_ids=["p_ant", "p_native_rx1"],
                direct_plane_correspondence={"p_native_rx1": "p_ant"} if direct_map else {},
            ),
            rf.SystemInterface(
                interface_id="if_rx2",
                label="Single-Superhet (1600–6000 MHz) Input",
                role="rf_input",
                target_instance_id="inst_rx2",
                exposed_plane_ids=["p_ant", "p_native_rx2"],
                direct_plane_correspondence={"p_native_rx2": "p_ant"} if direct_map else {},
            ),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg_steady",
                label="Steady Configuration",
                instance_modes={"inst_rx1": "active", "inst_rx2": "active"},
                interface_availability={"if_rx1": "available", "if_rx2": "available"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c_main", config_id="cfg_steady")],
        allocations=[
            rf.Allocation(
                allocation_id="al_1",
                service_id="svc_main",
                instance_id="inst_rx1",
                interface_id="if_rx1",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=1700e6)],
                role="primary",
                priority=1,
            ),
            rf.Allocation(
                allocation_id="al_2",
                service_id="svc_main",
                instance_id="inst_rx2",
                interface_id="if_rx2",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1700e6, f_max_hz=6000e6)],
                role="primary",
                priority=2,
            ),
        ],
        handoffs=[
            rf.Handoff(
                handoff_id="ho_1",
                service_id="svc_main",
                from_allocation_id="al_1",
                to_allocation_id="al_2",
                seam_freq_hz=1700e6,
            )
        ],
    )


def test_f1_effective_scenario_propagates_blocker_and_rtbw_to_member_views() -> None:
    """F1: Suite Context blocker (-20 dBm) and RTBW (40 MHz) propagate to ladder, stage table, spurs, and coherence."""
    suite = _build_split_band_suite(blocker_dbm=-20.0, rtbw_hz=40e6)
    session = WorkbenchSession()
    s_slot = session.create_new_suite(suite, evaluate=True)

    m_slot = session.drill_into_suite_member(s_slot.slot_id, "def_lb", evaluate=True)
    eff_scen = session.effective_scenario(m_slot.slot_id)
    assert eff_scen.max_blocker_dbm == pytest.approx(-20.0)
    assert eff_scen.rtbw_hz == pytest.approx(40e6)

    assert m_slot.table_data is not None
    assert m_slot.table_data.max_blocker_dbm == pytest.approx(-20.0)

    assert m_slot.last_resolved_chain is not None and m_slot.last_cascade is not None
    fig_ladder = plot_level_ladder(
        m_slot.last_resolved_chain,
        m_slot.last_cascade,
        freq_idx=m_slot.freq_idx,
        max_blocker_dbm=float(eff_scen.max_blocker_dbm),
        adc_interface=m_slot.last_adc_res,
    )
    trace_names = [str(tr.name) for tr in fig_ladder.data]
    assert any("-20 dBm" in name for name in trace_names), trace_names
    assert not any("-30 dBm" in name for name in trace_names), trace_names

    # Spurs domain must use -20 dBm from Suite Context
    m_hb = session.drill_into_suite_member(s_slot.slot_id, "def_hb", evaluate=True)
    caches_hb = session.ensure_domain(m_hb.slot_id, "spurs")
    assert caches_hb.spurs is not None
    assert caches_hb.spurs.p_rf_dbm == pytest.approx(-20.0)

    # Coherence dispersion plot uses 40 MHz RTBW from Suite Context
    assert m_slot.last_coherence is not None
    fig_coh = plot_coherence_phase_mechanisms(m_slot.last_coherence, rtbw_hz=float(eff_scen.rtbw_hz))
    assert any("40" in str(tr.name) for tr in fig_coh.data)

    # Toggling to Standalone Defaults reverts cleanly to -30 dBm / 20 MHz
    session.set_member_context_mode(m_slot.slot_id, False)
    session.evaluate_slot_sync(m_slot.slot_id)
    standalone_scen = session.effective_scenario(m_slot.slot_id)
    assert standalone_scen.max_blocker_dbm == pytest.approx(-30.0)
    assert standalone_scen.rtbw_hz == pytest.approx(20e6)
    assert m_slot.table_data is not None
    assert m_slot.table_data.max_blocker_dbm == pytest.approx(-30.0)


def test_f2_suite_evaluate_surfaces_critical_adc_and_coherence_diagnostics() -> None:
    """F2: ADC_CLIPPING_EXCEEDED and DF_AMBIGUITY_JUMP_RISK surface in SuiteEvaluationRecord.member_diagnostics and SVG."""
    suite = _build_split_band_suite(blocker_dbm=-20.0, direct_rf_dsa_db=4.0)
    rec = rf.evaluate_suite(suite)

    diag_by_code = {d.code: d for d in rec.member_diagnostics}
    assert "ADC_CLIPPING_EXCEEDED" in diag_by_code, list(diag_by_code)
    assert diag_by_code["ADC_CLIPPING_EXCEEDED"].severity == "critical"
    assert diag_by_code["ADC_CLIPPING_EXCEEDED"].source == "adc"
    assert diag_by_code["ADC_CLIPPING_EXCEEDED"].instance_id == "inst_rx1"

    assert "DF_AMBIGUITY_JUMP_RISK" in diag_by_code, list(diag_by_code)
    assert diag_by_code["DF_AMBIGUITY_JUMP_RISK"].severity == "critical"
    assert diag_by_code["DF_AMBIGUITY_JUMP_RISK"].source == "coherence"
    assert diag_by_code["DF_AMBIGUITY_JUMP_RISK"].instance_id == "inst_rx2"

    # Architecture SVG highlights critical receivers in red (#dc2626)
    svg = render_suite_svg(rec)
    assert "#dc2626" in svg


def test_f6_passive_edit_power_reconfirmation_restores_freshness() -> None:
    """F6: 1-click re-confirmation restores stale power entries when a 0 W passive stage edit leaves DC unchanged."""
    suite = _build_split_band_suite(blocker_dbm=-20.0, direct_rf_dsa_db=12.0)
    session = WorkbenchSession()
    s_slot = session.create_new_suite(suite, evaluate=True)

    # Author power entries for both 4-ch receivers (16.0 W and 12.6 W modeled)
    for oid, nom_w, unc_w in (("inst_rx1", 16.0, 2.0), ("inst_rx2", 12.6, 1.9)):
        session.upsert_suite_power_entry(
            s_slot.slot_id,
            rf.ChassisPowerEntry(
                entry_id=f"pe_{oid}",
                boundary_id="b_chassis",
                scope_kind="owner",
                owner_id=oid,
                config_id="cfg_steady",
                case_id="c_main",
                condition_ids=["dwell_nom"],
                bound_kind="nominal",
                power_w=nom_w,
                uncertainty_plus_minus_w=unc_w,
                uncertainty_admissible_as_bound=True,
                origin="engineering_judgment",
                source_ref="Bench margin estimate",
            ),
            auto_compute_basis=True,
        )
    rec_fresh = rf.evaluate_suite(s_slot.suite)
    pwr_row_fresh = next(r for r in rec_fresh.governing_rows if r.method == "chassis_power")
    assert pwr_row_fresh.status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED

    # Edit 0 W passive DSA inside Single-Superhet -> power entry becomes stale
    m_hb = session.drill_into_suite_member(s_slot.slot_id, "def_hb", evaluate=False)
    dsa_stage = next(st for st in m_hb.doc.chain.stages if getattr(st, "kind", None) == "dsa")
    session.update_doc(
        m_hb.slot_id,
        lambda doc: doc.model_copy(
            update={
                "chain": doc.chain.model_copy(
                    update={
                        "stages": [
                            st.model_copy(update={"attenuation_db": 1.0}) if st.id == dsa_stage.id else st
                            for st in doc.chain.stages
                        ]
                    }
                )
            }
        ),
    )

    stale = session.stale_unchanged_power_entries(s_slot.slot_id)
    assert len(stale) == 1
    assert stale[0][0].owner_id == "inst_rx2"
    assert stale[0][1] == pytest.approx(12.6, abs=0.05)

    # 1-click re-confirm restores PROVISIONAL_ESTIMATED without changing power_w or origin
    count = session.reconfirm_unchanged_suite_power_entries(s_slot.slot_id)
    assert count == 1
    assert session.stale_unchanged_power_entries(s_slot.slot_id) == []
    rec_restored = rf.evaluate_suite(s_slot.suite)
    pwr_row_restored = next(r for r in rec_restored.governing_rows if r.method == "chassis_power")
    assert pwr_row_restored.status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED


def test_f9_f10_path_label_dedup_mhz_formatting_plot_and_decision_saved_state() -> None:
    """F9 & F10: Deduplicated path labels, clean MHz strings, chassis plot standoff, and decision-saved tracking."""
    suite = _build_split_band_suite(direct_map=False)
    rec = rf.evaluate_suite(suite)

    # Deduplicated path label (no "Direct-RF / Direct-RF Input")
    assert suite_path_label(rec, "inst_rx1", "if_rx1") == "Direct-RF (100–1800 MHz)"
    # Clean MHz formatting without 6 trailing zeros
    handoff_row = next(r for r in rec.governing_rows if r.method == "static_handoff")
    assert "1700 MHz" in handoff_row.reason
    assert "1700.000000" not in handoff_row.reason

    # No double brackets in route preview
    preview = rf.preview_routing_edit(suite, suite)
    lines = describe_route_preview(preview, suite=suite)
    selected_line = next(line for line in lines if line.startswith("Selected:"))
    assert "[[" not in selected_line
    assert "Direct-RF (100–1800 MHz) / Direct-RF" not in selected_line

    # Chassis power plot has adequate x-axis standoff and bottom margin
    fig_pwr = plot_suite_chassis_power(rec)
    assert fig_pwr.layout.xaxis.title.standoff >= 20
    assert fig_pwr.layout.margin.b >= 135

    # Decision saved state tracking on ImportedSuiteComparisonEntry
    cmp_rec = rf.compare_suites(suite, suite, brief_from="a", decision_note=None)
    entry = ImportedSuiteComparisonEntry(entry_id="c1", label="A vs B", filename=None, comparison=cmp_rec)
    assert not entry.has_unsaved_decision
    note1 = rf.SuiteDecisionNote(decision="select_b", rationale="Lower seam step")
    entry.comparison = cmp_rec.model_copy(update={"decision_note": note1})
    assert entry.has_unsaved_decision
    entry.mark_decision_saved()
    assert not entry.has_unsaved_decision
    note2 = rf.SuiteDecisionNote(decision="defer", rationale="Updated rationale")
    entry.comparison = cmp_rec.model_copy(update={"decision_note": note2})
    assert entry.has_unsaved_decision


def test_f5_f7_wizard_channel_selector_nyquist_color_and_drawer_close() -> None:
    """F5 & F7: Wizard Step 3 Array Channels creates N-ch starter, Nyquist clean text is emerald, drawer X hides panel."""
    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app  # noqa: F401

        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app),
                base_url="http://test",
            ) as client:
                user = User(client)
                try:
                    await user.open("/")
                    user.find(kind=ui.button, content="New SystemSuite").click()
                    await user.should_see("RF Reference Plane Label")
                    await user.should_see("Include Chassis DC Power Budget")
                    user.find(kind=ui.button, content="Next").click()
                    await user.should_see("Band MDS (Swept)")
                    user.find(kind=ui.button, content="Next").click()
                    await user.should_see("Array Channels")

                    # Set sub-band to 100-1800 MHz -> Direct-RF becomes Nyquist clean in emerald green
                    fmin_el = next(el for el in user.find(kind=ui.number).elements if el.props.get("label") == "Starter f_min (MHz)")
                    fmax_el = next(el for el in user.find(kind=ui.number).elements if el.props.get("label") == "Starter f_max (MHz)")
                    ch_el = next(el for el in user.find(kind=ui.number).elements if el.props.get("label") == "Array Channels")
                    fmin_el.set_value(100)
                    fmax_el.set_value(1800)
                    ch_el.set_value(4)
                    await user.should_see("No Nyquist boundary collisions", retries=10)
                    clean_lbl = next(
                        el for el in user.find(kind=ui.label).elements
                        if "No Nyquist boundary collisions" in (el.text or "")
                    )
                    assert "text-emerald-700" in clean_lbl._classes
                    assert "text-amber-900" not in clean_lbl._classes

                    # Add starter with 4 channels -> badge reports × 4 ch
                    user.find(kind=ui.button, content="Add Estimated Starter").click()
                    await user.should_see("× 4 ch", retries=10)

                    # Close wizard and open a preset to test Stage Drawer X button hides drawer completely
                    user.find(kind=ui.button, content="Cancel").click()
                    from corede.designs.presets.sub6_baseline import get_presets
                    first_preset = next(iter(get_presets().keys()))
                    user.find(kind=ui.button, content=first_preset).click()
                    await user.should_see("Design & Ladder", retries=10)
                    stage_card = next(
                        card for card in user.find(kind=ui.card).elements
                        if card.props.get("data-stage-id") == "lna1"
                    )
                    click_listener = next(e for e in stage_card._event_listeners.values() if e.type == "click")
                    with stage_card:
                        click_listener.handler()
                    await user.should_see("Edit Stage: lna1", retries=10)
                    drawer_el = next(iter(user.find(kind=ui.right_drawer).elements))
                    assert drawer_el.visible is True
                    assert drawer_el.value is True

                    close_btn = next(
                        b for b in user.find(kind=ui.button).elements
                        if b.props.get("icon") == "close" and any(
                            anc is drawer_el for anc in b.ancestors()
                        )
                    )
                    close_cb = next(e for e in close_btn._event_listeners.values() if e.type == "click")
                    with close_btn:
                        close_cb.handler(None)
                    assert drawer_el.visible is False
                    assert drawer_el.value is False
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
