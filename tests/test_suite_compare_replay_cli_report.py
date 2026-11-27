"""SystemSuite common-brief comparison, strict replay, CLI, and offline HTML report tests (§6.1-§6.2)."""

from __future__ import annotations

from pathlib import Path

from corede import cli
from corede import engine as rf
from corede.render import generate_suite_report

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def _working_two_receiver_suite() -> rf.SystemSuite:
    doc_lb = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    doc_hb = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    defs = [
        rf.ReceiverDefinition(definition_id="def_lb", label="LB Direct-RF", design=doc_lb),
        rf.ReceiverDefinition(definition_id="def_hb", label="HB Dual-Superhet", design=doc_hb),
    ]
    insts = [
        rf.ReceiverInstance(instance_id="inst_lb", definition_id="def_lb", label="LB Assembly", native_plane_id="p_ant", chassis_membership="included"),
        rf.ReceiverInstance(instance_id="inst_hb", definition_id="def_hb", label="HB Assembly", native_plane_id="p_ant", chassis_membership="included"),
    ]
    ifaces = [
        rf.SystemInterface(interface_id="if_lb", label="LB Input", target_instance_id="inst_lb", direct_plane_correspondence={"p_ant": "p_ant"}),
        rf.SystemInterface(interface_id="if_hb", label="HB Input", target_instance_id="inst_hb", direct_plane_correspondence={"p_ant": "p_ant"}),
    ]
    cfg = rf.OperatingConfiguration(
        config_id="cfg_steady",
        label="Steady",
        instance_modes={"inst_lb": "active", "inst_hb": "active"},
        interface_availability={"if_lb": "available", "if_hb": "available"},
    )
    case = rf.OperatingCase(
        case_id="case_main",
        label="Wideband Steady",
        sampled_temp_corners_c=[25.0],
        conditions=[rf.OperatingCondition(condition_id="dwell_nom", label="25C Dwell", temp_c=25.0)],
    )
    svc = rf.Service(
        service_id="svc_wb",
        case_id="case_main",
        label="Wideband Service",
        required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=8.0e9)],
        required_plane_id="p_ant",
        sample_grid=rf.SampleGridSpec(ranges=[rf.FreqGridRange(f_min_hz=2.0e9, f_max_hz=8.0e9, n_points=5)]),
        rbw_hz=1e3,
        rtbw_hz=20e6,
        ref_snr_db=10.0,
        window_spec=rf.WindowSpec(
            occupied_width_hz=20e6,
            edge_guard_hz=0.0,
            acceptance_criterion="full_path_acq",
            required_condition_ids=["dwell_nom"],
        ),
    )
    reqs: list[rf.SuiteRequirement] = [
        rf.SampledTargetRequirement(requirement_id="req_mds", label="WB MDS", service_id="svc_wb", metric="MDS", limit=-110.0, admit_estimated=True),
        rf.StaticHandoffRequirement(requirement_id="req_seam", label="Crossover Step", service_id="svc_wb", handoff_scope="every_change", check_kind="metric_step", metric="MDS", max_abs_step=25.0, admit_estimated=True),
        rf.ChassisPowerRequirement(requirement_id="req_pwr", label="Chassis W", boundary_id="chassis_main", max_power_w=50.0, case_condition_scopes={"case_main": ["dwell_nom"]}),
    ]
    suite = rf.SystemSuite(
        name="Working Wideband Suite",
        brief=rf.SuiteBrief(
            engineering_question="Does 6.0 GHz crossover close MDS, window, and 50 W chassis power?",
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Common Antenna Port")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="chassis_main", label="Main Chassis"),
            cases=[case],
            services=[svc],
            requirements=reqs,
        ),
        designs=defs,
        instances=insts,
        interfaces=ifaces,
        configurations=[cfg],
        case_assignments=[rf.CaseAssignment(case_id="case_main", config_id="cfg_steady")],
        allocations=[
            rf.Allocation(allocation_id="alloc_lb", service_id="svc_wb", instance_id="inst_lb", interface_id="if_lb", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=6.0e9)], priority=1),
            rf.Allocation(allocation_id="alloc_hb", service_id="svc_wb", instance_id="inst_hb", interface_id="if_hb", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6.0e9, f_max_hz=8.0e9)], priority=2),
        ],
        handoffs=[
            rf.Handoff(handoff_id="ho_6g", service_id="svc_wb", seam_freq_hz=6.0e9, from_allocation_id="alloc_lb", to_allocation_id="alloc_hb")
        ],
    )
    w_rev_lb = rf.compute_window_basis_revision(suite, instance_id="inst_lb", interface_id="if_lb", config_id="cfg_steady", plane_id="p_ant", criterion="full_path_acq", acquisition_setting="default", condition_ids=["dwell_nom"])
    w_rev_hb = rf.compute_window_basis_revision(suite, instance_id="inst_hb", interface_id="if_hb", config_id="cfg_steady", plane_id="p_ant", criterion="full_path_acq", acquisition_setting="default", condition_ids=["dwell_nom"])
    p_rev_lb = rf.compute_power_basis_revision(suite, boundary_id="chassis_main", config_id="cfg_steady", scope_kind="owner", owner_id="inst_lb", condition_ids=["dwell_nom"])
    p_rev_hb = rf.compute_power_basis_revision(suite, boundary_id="chassis_main", config_id="cfg_steady", scope_kind="owner", owner_id="inst_hb", condition_ids=["dwell_nom"])
    return suite.model_copy(
        update={
            "verification_inputs": rf.VerificationInputs(
                window_observations=[
                    rf.WindowObservation(observation_id="wo_lb", instance_id="inst_lb", interface_id="if_lb", config_id="cfg_steady", plane_id="p_ant", condition_ids=["dwell_nom"], criterion="full_path_acq", support_mode="usable_rf_intervals", intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.9e9, f_max_hz=6.1e9)], origin="measured", basis_revision=w_rev_lb),
                    rf.WindowObservation(observation_id="wo_hb", instance_id="inst_hb", interface_id="if_hb", config_id="cfg_steady", plane_id="p_ant", condition_ids=["dwell_nom"], criterion="full_path_acq", support_mode="usable_rf_intervals", intervals_hz=[rf.FreqIntervalHz(f_min_hz=5.9e9, f_max_hz=8.1e9)], origin="measured", basis_revision=w_rev_hb),
                ],
                chassis_power_entries=[
                    rf.ChassisPowerEntry(entry_id="pe_lb", scope_kind="owner", boundary_id="chassis_main", owner_id="inst_lb", config_id="cfg_steady", condition_ids=["dwell_nom"], bound_kind="upper", power_w=18.0, origin="measured", basis_revision=p_rev_lb),
                    rf.ChassisPowerEntry(entry_id="pe_hb", scope_kind="owner", boundary_id="chassis_main", owner_id="inst_hb", config_id="cfg_steady", condition_ids=["dwell_nom"], bound_kind="upper", power_w=24.0, origin="measured", basis_revision=p_rev_hb),
                ],
            )
        }
    )


def test_common_brief_comparison_fork_and_strict_replay(tmp_path: Path) -> None:
    """Compare working suite vs fork with moved seam & omitted band; verify strict replay."""
    sa = _working_two_receiver_suite()
    sb = rf.fork_system_suite(sa, new_name="Moved Crossover Fork")
    # Move crossover from 6.0 GHz to 5.0 GHz in fork B
    sb = sb.model_copy(
        update={
            "allocations": [
                sb.allocations[0].model_copy(update={"eligible_intervals_hz": [rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=5.0e9)]}),
                sb.allocations[1].model_copy(update={"eligible_intervals_hz": [rf.FreqIntervalHz(f_min_hz=5.0e9, f_max_hz=8.0e9)]}),
            ],
            "handoffs": [
                sb.handoffs[0].model_copy(update={"seam_freq_hz": 5.0e9}),
            ],
        }
    )
    note = rf.SuiteDecisionNote(decision="select_a", rationale="6 GHz crossover avoids 5 GHz extra seam penalty.")
    cmp_rec = rf.compare_suites(sa, sb, brief_from="a", decision_note=note)
    assert cmp_rec.frozen_brief_id
    assert len(cmp_rec.sampled_comparisons) == 1
    sc = cmp_rec.sampled_comparisons[0]
    assert len(sc.paired_points) >= 5
    # Verify aligned every_change seam row has 6 GHz on A and 5 GHz on B
    ho_aligned = next(r for r in cmp_rec.aligned_rows if r.parent_requirement_id == "req_seam")
    assert ho_aligned.seams_a[0].seam_freq_hz == 6.0e9
    assert ho_aligned.seams_b[0].seam_freq_hz == 5.0e9

    bundle = rf.create_suite_replay_bundle(cmp_rec, sa, sb)
    b_path = tmp_path / "trade.suite-replay.json"
    rf.export_suite_replay_json(bundle, b_path)
    loaded_bundle = rf.load_suite_replay_json(b_path)
    rep = rf.replay_suite_bundle(loaded_bundle)
    assert rep.reconciled is True, rep.discrepancies
    assert rep.decision_note is not None and rep.decision_note.decision == "select_a"


def test_cli_suite_eval_report_compare_and_replay(tmp_path: Path) -> None:
    """End-to-end CLI eval --suite, report --suite/--suite-result, compare-suite, and replay --strict."""
    suite = _working_two_receiver_suite()
    s_a = tmp_path / "a.corede-suite.json"
    s_b = tmp_path / "b.corede-suite.json"
    res_json = tmp_path / "a.suite-result.json"
    rpt_1 = tmp_path / "rpt1.html"
    rpt_2 = tmp_path / "rpt2.html"
    cmp_json = tmp_path / "cmp.suite-comparison.json"
    rep_json = tmp_path / "cmp.suite-replay.json"

    rf.save_system_suite(suite, s_a)
    rf.save_system_suite(rf.fork_system_suite(suite, new_name="Fork B"), s_b)

    assert cli.main(["eval", "--suite", str(s_a), "--results", str(res_json), "--verbose"]) == 0
    assert res_json.exists()

    assert cli.main(["report", "--suite", str(s_a), "--out", str(rpt_1)]) == 0
    assert cli.main(["report", "--suite-result", str(res_json), "--out", str(rpt_2)]) == 0
    html_2 = rpt_2.read_text(encoding="utf-8")
    assert "Working Wideband Suite" in html_2
    assert '<script src="http' not in html_2

    assert (
        cli.main(
            [
                "compare-suite",
                "--a",
                str(s_a),
                "--b",
                str(s_b),
                "--out",
                str(cmp_json),
                "--replay-bundle",
                str(rep_json),
                "--decision",
                "defer",
                "--rationale",
                "Pending bench check.",
            ]
        )
        == 0
    )
    assert cli.main(["replay", str(rep_json), "--strict"]) == 0

    # Mutually exclusive eval flags return exit code 2
    assert cli.main(["eval", "--suite", str(s_a), "--preset", "Direct-RF Shelter LNA (L/S-Band)"]) == 2


def test_export_record_label_invariance_and_omitted_band_comparison(tmp_path: Path) -> None:
    """Exported JSON/HTML keep captured labels after suite rename; fork omitting band shows gap."""
    sa = _working_two_receiver_suite()
    rec1 = rf.evaluate_suite(sa)
    res_path = tmp_path / "run1.suite-result.json"
    rf.export_suite_result_json(rec1, res_path)
    html1 = generate_suite_report(rec1)

    # Rename suite and render previously recorded JSON -> preserves original name & run_id
    renamed = sa.model_copy(update={"name": "Renamed After Export"})
    rec_ren = rf.evaluate_suite(renamed)
    assert rec_ren.suite_run_id == rec1.suite_run_id
    assert rec_ren.authoring_checkpoint != rec1.authoring_checkpoint
    loaded_rec1 = rf.load_suite_result_json(res_path)
    html_from_saved = generate_suite_report(loaded_rec1)
    assert "Working Wideband Suite" in html_from_saved
    assert "Renamed After Export" not in html_from_saved
    assert rec1.suite_run_id[:16] in html1

    # Fork omitting HB band evaluated against frozen brief shows allocation gap
    sb_omit = rf.fork_system_suite(sa, new_name="Omitted HB")
    sb_omit = sb_omit.model_copy(update={"allocations": [sb_omit.allocations[0]]})
    cmp_omit = rf.compare_suites(sa, sb_omit, brief_from="a")
    row_ac = next(r for r in cmp_omit.aligned_rows if r.method == "allocated_centers")
    assert row_ac.row_a is not None and row_ac.row_a.status == rf.ComplianceStatus.PASS
    assert row_ac.row_b is not None and row_ac.row_b.status == rf.ComplianceStatus.FAIL
