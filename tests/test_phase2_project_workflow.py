"""Phase 2 regression tests: Clean Project Hub, New SystemSuite, Brief, System, Evaluate, Evidence & Coverage."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede import engine as rf
from corede.render import plot_suite_coverage_layers
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def test_ux01_create_two_receiver_suite_from_files_and_incomplete_draft(tmp_path: Path) -> None:
    """UX-01: Create a SystemSuite from empty session + two Aegis .corede.json files, save & reopen draft."""
    sess = WorkbenchSession()
    base_suite = rf.SystemSuite(
        name="2-8 GHz Partition Study",
        brief=rf.SuiteBrief(
            engineering_question="Can 6 GHz partition satisfy 2-8 GHz acquisition?",
            source_revision="Rev A",
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="b_main", label="Main Chassis"),
            cases=[
                rf.OperatingCase(
                    case_id="c_main",
                    label="Wideband Steady",
                    sampled_temp_corners_c=[25.0],
                    conditions=[rf.OperatingCondition(condition_id="dwell_nom", label="Nom", temp_c=25.0)],
                )
            ],
            services=[
                rf.Service(
                    service_id="svc_wb",
                    case_id="c_main",
                    label="Wideband 2-8 GHz",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2e9, f_max_hz=8e9)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[2e9, 6e9, 8e9]),
                    rbw_hz=1e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(
                    requirement_id="req_mds",
                    label="MDS <= -110 dBm",
                    service_id="svc_wb",
                    metric="MDS",
                    limit=-110.0,
                    admit_estimated=True,
                ),
                rf.ExternalObligationRequirement(
                    requirement_id="req_phase",
                    label="Phase Continuity",
                    scope_description="2-8 GHz handoff",
                    case_id="c_main",
                    service_id="svc_wb",
                    reason="Pending phase continuity evidence.",
                ),
            ],
        ),
    )
    ssl = sess.create_new_suite(base_suite, evaluate=False)
    sess.import_design_into_suite_slot(
        ssl.slot_id,
        AEGIS_DIR / "Aegis-LB-DirectRF.corede.json",
        definition_id="def_lb",
        instance_id="inst_lb",
        native_plane_id="p_ant",
        direct_map_to_plane_id="p_ant",
    )
    sess.import_design_into_suite_slot(
        ssl.slot_id,
        AEGIS_DIR / "Aegis-HB-DualSuperhet.corede.json",
        definition_id="def_hb",
        instance_id="inst_hb",
        native_plane_id="p_ant",
        direct_map_to_plane_id="p_ant",
    )
    assert len(ssl.suite.designs) == 2
    assert len(ssl.suite.instances) == 2

    # Save incomplete draft (no allocations yet) and reopen cleanly with open obligations
    draft_path = tmp_path / "draft.corede-suite.json"
    rf.save_system_suite(ssl.suite, draft_path)
    reopened = rf.load_system_suite(draft_path)
    rec = rf.evaluate_suite(reopened)
    assert rec.overall_status == rf.ComplianceStatus.FAIL  # uncovered service centers
    assert any(r.method == "external_obligation" for r in rec.governing_rows)


def test_ux02_joint_crossover_move_and_mode_availability() -> None:
    """UX-02: Joint crossover move updates both allocations + handoff in one undoable step; ties rejected."""
    lb = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    hb = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet.corede.json")
    suite = rf.SystemSuite(
        name="Crossover Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
            cases=[rf.OperatingCase(case_id="c1", label="C1", sampled_temp_corners_c=[25.0])],
            services=[
                rf.Service(
                    service_id="s1",
                    case_id="c1",
                    label="S1",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2e9, f_max_hz=8e9)],
                    required_plane_id="p1",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[2e9, 6e9, 6.2e9, 8e9]),
                )
            ],
        ),
        designs=[
            rf.ReceiverDefinition(definition_id="d_lb", label="LB", design=lb),
            rf.ReceiverDefinition(definition_id="d_hb", label="HB", design=hb),
        ],
        instances=[
            rf.ReceiverInstance(instance_id="i_lb", definition_id="d_lb", label="LB", native_plane_id="p1"),
            rf.ReceiverInstance(instance_id="i_hb", definition_id="d_hb", label="HB", native_plane_id="p1"),
        ],
        interfaces=[
            rf.SystemInterface(interface_id="if_lb", label="IF LB", target_instance_id="i_lb", direct_plane_correspondence={"p1": "p1"}),
            rf.SystemInterface(interface_id="if_hb", label="IF HB", target_instance_id="i_hb", direct_plane_correspondence={"p1": "p1"}),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg1",
                label="Steady",
                instance_modes={"i_lb": "active", "i_hb": "active"},
                interface_availability={"if_lb": "available", "if_hb": "available"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
        allocations=[
            rf.Allocation(
                allocation_id="al_lb",
                service_id="s1",
                instance_id="i_lb",
                interface_id="if_lb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2e9, f_max_hz=6e9)],
                priority=1,
            ),
            rf.Allocation(
                allocation_id="al_hb",
                service_id="s1",
                instance_id="i_hb",
                interface_id="if_hb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6e9, f_max_hz=8e9)],
                priority=2,
            ),
        ],
        handoffs=[
            rf.Handoff(
                handoff_id="ho_1",
                service_id="s1",
                seam_freq_hz=6e9,
                from_allocation_id="al_lb",
                to_allocation_id="al_hb",
            )
        ],
    )
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)

    # Tie at same priority is rejected before commit
    with pytest.raises(ValueError, match="tie"):
        sess.apply_joint_crossover_move(
            ssl.slot_id,
            service_id="s1",
            from_allocation_id="al_lb",
            to_allocation_id="al_hb",
            new_seam_freq_hz=6.2e9,
            new_from_priority=2,
            new_to_priority=2,
        )

    # Valid joint move updates both allocations and handoff in 1 undoable step
    sess.apply_joint_crossover_move(
        ssl.slot_id,
        service_id="s1",
        from_allocation_id="al_lb",
        to_allocation_id="al_hb",
        new_seam_freq_hz=6.2e9,
    )
    assert ssl.suite.allocations[0].eligible_intervals_hz[0].f_max_hz == 6.2e9
    assert ssl.suite.allocations[1].eligible_intervals_hz[0].f_min_hz == 6.2e9
    assert ssl.suite.handoffs[0].seam_freq_hz == 6.2e9

    assert sess.undo_suite(ssl.slot_id) is True
    assert ssl.suite.handoffs[0].seam_freq_hz == 6e9


def test_ux05_ux06_ux08_ux11_case_context_inadmissible_ledger_evidence_and_coverage_layers() -> None:
    """UX-05/06/08/11: Case context, inadmissible_pairs, observation_ledger, power/window CRUD, 3-layer coverage."""
    lb = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    suite = rf.SystemSuite(
        name="Evidence & Context Suite",
        brief=rf.SuiteBrief(
            source_revision="Rev 1",
            unmapped_clauses=[
                rf.BriefClauseDraft(
                    clause_id="cl_1",
                    raw_text="Phase stability across temp",
                    ambiguity_note="Missing threshold",
                )
            ],
            physical_planes=[
                rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna"),
                rf.PhysicalRFPlane(plane_id="p_rx", label="RX Native"),
            ],
            chassis_boundary=rf.ChassisBoundary(boundary_id="b_main", label="Main Chassis"),
            cases=[
                rf.OperatingCase(
                    case_id="c_field",
                    label="Field 40C",
                    sampled_temp_corners_c=[40.0],
                    conditions=[rf.OperatingCondition(condition_id="dwell_field", label="Field", temp_c=40.0)],
                )
            ],
            services=[
                rf.Service(
                    service_id="svc_f",
                    case_id="c_field",
                    label="Field Check",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.5e9, f_max_hz=3.0e9)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[2.5e9, 3.0e9]),
                    rbw_hz=2e3,
                    rtbw_hz=25e6,
                    ref_snr_db=8.0,
                    window_spec=rf.WindowSpec(
                        occupied_width_hz=20e6,
                        acceptance_criterion="centered_flatness",
                        required_condition_ids=["dwell_field"],
                    ),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(
                    requirement_id="req_field_mds",
                    label="Field MDS",
                    service_id="svc_f",
                    metric="MDS",
                    limit=-110.0,
                    role="diagnostic",
                    admit_estimated=True,
                ),
                rf.ChassisPowerRequirement(
                    requirement_id="req_pwr_20",
                    label="Chassis <= 20.3 W",
                    boundary_id="b_main",
                    max_power_w=20.3,
                    case_condition_scopes={"c_field": ["dwell_field"]},
                ),
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="def_lb", label="LB", design=lb)],
        instances=[
            rf.ReceiverInstance(
                instance_id="inst_lb",
                definition_id="def_lb",
                label="LB",
                native_plane_id="p_rx",
                chassis_membership="included",
            )
        ],
        interfaces=[
            rf.SystemInterface(
                interface_id="if_lb",
                label="IF LB",
                target_instance_id="inst_lb",
                direct_plane_correspondence={},  # intentionally unmapped
            )
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg1",
                label="Steady",
                instance_modes={"inst_lb": "active"},
                interface_availability={"if_lb": "available"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c_field", config_id="cfg1")],
        allocations=[
            rf.Allocation(
                allocation_id="al_lb",
                service_id="svc_f",
                instance_id="inst_lb",
                interface_id="if_lb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.5e9, f_max_hz=3.0e9)],
                priority=1,
            )
        ],
    )
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)
    rec0 = ssl.last_record
    assert rec0 is not None
    base_run_id = rec0.suite_run_id

    # UX-06: diagnostic row exposes plane_unmapped_instances, inadmissible_pairs & next_action
    diag_mds = next(r for r in rec0.diagnostic_rows if r.row_id == "req_field_mds")
    assert "inst_lb" in diag_mds.details["plane_unmapped_instances"]
    assert diag_mds.details["total_inadmissible_count"] > 0
    assert diag_mds.details["next_action"]

    # UX-05: drill context reflects 40 C, 2 kHz, 25 MHz, and plane_mapped=False
    mslot = sess.drill_into_suite_member(ssl.slot_id, "def_lb", case_id="c_field", service_id="svc_f")
    assert mslot.suite_drill_context is not None
    assert mslot.suite_drill_context["temp_corners_c"] == [40.0]
    assert mslot.suite_drill_context["plane_mapped"] is False
    assert mslot.suite_drill_context["services"][0]["rbw_hz"] == 2e3
    assert mslot.suite_drill_context["services"][0]["rtbw_hz"] == 25e6

    # UX-08: add 20.0 +/- 0.3 W power entry -> PASS <= 20.3 W; add window observation -> PASS
    sess.upsert_suite_power_entry(
        ssl.slot_id,
        rf.ChassisPowerEntry(
            entry_id="pe_meas",
            scope_kind="owner",
            boundary_id="b_main",
            owner_id="inst_lb",
            config_id="cfg1",
            condition_ids=["dwell_field"],
            bound_kind="upper",
            power_w=20.0,
            uncertainty_plus_minus_w=0.3,
            uncertainty_admissible_as_bound=True,
            origin="measured",
            source_ref="Bench DMM",
        ),
    )
    sess.upsert_suite_window_observation(
        ssl.slot_id,
        rf.WindowObservation(
            observation_id="wo_1",
            instance_id="inst_lb",
            interface_id="if_lb",
            config_id="cfg1",
            plane_id="p_ant",
            condition_ids=["dwell_field"],
            criterion="centered_flatness",
            observed_window_hz=20e6,
            support_mode="usable_rf_intervals",
            intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.4e9, f_max_hz=3.1e9)],
            origin="engineering_judgment",
            source_ref="Window analysis",
        ),
    )
    rec1 = sess.evaluate_suite_slot_sync(ssl.slot_id)
    assert rec1 is not None
    assert len(rec1.observation_ledger) == 2
    pwr_row = next(r for r in rec1.governing_rows if r.row_id == "req_pwr_20")
    assert pwr_row.status == rf.ComplianceStatus.PASS
    win_row = next(r for r in rec1.governing_rows if r.method == "instantaneous_window")
    assert win_row.status == rf.ComplianceStatus.PASS

    # UX-11: 3-layer coverage figure renders cleanly without NiceGUI
    fig_cov = plot_suite_coverage_layers(rec1, "svc_f")
    assert len(fig_cov.data) >= 2

    # Traceability-only edit leaves suite_run_id invariant
    sess.update_suite(
        ssl.slot_id,
        lambda s: s.model_copy(
            update={"brief": s.brief.model_copy(update={"source_revision": "Rev 2"})}
        ),
    )
    rec2 = sess.evaluate_suite_slot_sync(ssl.slot_id)
    assert rec2 is not None
    assert rec2.suite_run_id == rec1.suite_run_id
    assert base_run_id != rec1.suite_run_id

    # Workflow §1 CSV/TSV sniffer
    parsed_rows = WorkbenchSession.parse_brief_table_rows("label\tmetric\tlimit\nTest\tMDS\t-110")
    assert len(parsed_rows) == 1
    assert parsed_rows[0]["metric"] == "MDS"


def test_clean_project_hub_launches_new_suite_wizard_and_hides_standalone_bar(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fresh launch lands on Clean Project Hub, opens New SystemSuite wizard, and hides standalone scenario bar."""
    exceptions: list[BaseException] = []

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as app_mod

        monkeypatch.setattr(app_mod, "_ACTIVE_WORKSPACE_DIR", None)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions.append(exc))
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    await user.should_see("New SystemSuite")
                    await user.should_see("Quick-Start Standalone Receiver Presets")
                    await user.should_not_see("Operating Scenario & Corners:")
                    user.find(kind=ui.button, content="New SystemSuite").click()
                    await user.should_see("New SystemSuite — Project Setup Wizard")
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    captured = capsys.readouterr()
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"
    assert "Traceback" not in captured.err
