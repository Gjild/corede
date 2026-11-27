"""Phase 5 — Complete 7-Task Worked Acceptance Journey, Browser-vs-CLI Canonical Parity & Latency/ASGI Walkthrough."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede import cli
from corede import engine as rf
from corede.render import plot_suite_chassis_power, plot_suite_sampled_metric, render_suite_svg
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager

AEGIS_DIR = Path(__file__).resolve().parents[1] / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def _build_worked_journey_suite() -> rf.SystemSuite:
    """Build the deterministic 2–8 GHz two-receiver suite with separate dwells + simultaneous case."""
    doc_lb = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    doc_hb = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")

    return rf.SystemSuite(
        name="Worked Acceptance Journey 2-8 GHz",
        brief=rf.SuiteBrief(
            engineering_question="Can LB + translating HB meet 2–8 GHz MDS, SFDR3, seam, and 50 W chassis limits?",
            source_revision="SRD-v1.0",
            physical_planes=[
                rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector"),
                rf.PhysicalRFPlane(plane_id="p_ext_fe", label="External Masthead Feeder"),
            ],
            chassis_boundary=rf.ChassisBoundary(boundary_id="chassis_main", label="Main Chassis"),
            cases=[
                rf.OperatingCase(
                    case_id="case_dwell",
                    label="Wideband Separate Dwells",
                    role="required",
                    acquisition_mode="separate_dwells",
                    sampled_temp_corners_c=[25.0],
                    conditions=[
                        rf.OperatingCondition(condition_id="cond_lb", label="LB Dwell", kind="steady_dwell", temp_c=25.0),
                        rf.OperatingCondition(condition_id="cond_hb", label="HB Dwell", kind="steady_dwell", temp_c=25.0),
                    ],
                ),
                rf.OperatingCase(
                    case_id="case_sim",
                    label="Simultaneous Independent Tuning",
                    role="required",
                    acquisition_mode="simultaneous_independent",
                    sampled_temp_corners_c=[25.0],
                    conditions=[
                        rf.OperatingCondition(condition_id="cond_sim", label="Sim Dwell", kind="steady_dwell", temp_c=25.0),
                    ],
                ),
            ],
            services=[
                rf.Service(
                    service_id="svc_wb",
                    case_id="case_dwell",
                    label="2–8 GHz Wideband",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=8.0e9)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(ranges=[rf.FreqGridRange(f_min_hz=2.0e9, f_max_hz=8.0e9, n_points=7)]),
                    rbw_hz=1e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                    window_spec=rf.WindowSpec(
                        occupied_width_hz=20e6,
                        edge_guard_hz=0.0,
                        acceptance_criterion="full_path_acq",
                        required_condition_ids=["cond_lb", "cond_hb"],
                    ),
                ),
                rf.Service(
                    service_id="svc_sim_a",
                    case_id="case_sim",
                    label="Sim Tuner A (2–5 GHz)",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=5.0e9)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[2.0e9, 5.0e9]),
                    rbw_hz=1e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                ),
                rf.Service(
                    service_id="svc_sim_b",
                    case_id="case_sim",
                    label="Sim Tuner B (6–8 GHz)",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6.0e9, f_max_hz=8.0e9)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[6.0e9, 8.0e9]),
                    rbw_hz=1e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                ),
            ],
            requirements=[
                # Duplicate metric (MDS) with distinct scopes & limits
                rf.SampledTargetRequirement(
                    requirement_id="req_mds_gov",
                    label="Governing MDS <= -100 dBm",
                    role="governing",
                    service_id="svc_wb",
                    metric="MDS",
                    limit=-100.0,
                    admit_estimated=True,
                ),
                rf.SampledTargetRequirement(
                    requirement_id="req_mds_diag",
                    label="Diagnostic Tight MDS <= -125 dBm",
                    role="diagnostic",
                    service_id="svc_wb",
                    metric="MDS",
                    limit=-125.0,
                    admit_estimated=True,
                ),
                rf.SampledTargetRequirement(
                    requirement_id="req_sfdr3",
                    label="SFDR3 >= 55 dB",
                    role="governing",
                    service_id="svc_wb",
                    metric="SFDR3",
                    limit=55.0,
                    admit_estimated=True,
                ),
                rf.StaticHandoffRequirement(
                    requirement_id="req_seam",
                    label="6 GHz Crossover Step",
                    service_id="svc_wb",
                    handoff_scope="every_change",
                    check_kind="metric_step",
                    metric="MDS",
                    max_abs_step=25.0,
                    admit_estimated=True,
                ),
                rf.ChassisPowerRequirement(
                    requirement_id="req_pwr",
                    label="Chassis Power <= 50 W",
                    boundary_id="chassis_main",
                    max_power_w=50.0,
                    case_condition_scopes={"case_dwell": ["cond_lb", "cond_hb"]},
                ),
                rf.ExternalObligationRequirement(
                    requirement_id="req_phase_cont",
                    label="Cross-Assembly Phase Continuity",
                    scope_description="6 GHz handoff phase continuity",
                    case_id="case_dwell",
                    service_id="svc_wb",
                    reason="No suite-level cross-assembly phase continuity solver method.",
                ),
            ],
        ),
        designs=[
            rf.ReceiverDefinition(definition_id="def_lb", label="LB Direct-RF", design=doc_lb),
            rf.ReceiverDefinition(definition_id="def_hb", label="HB Translating", design=doc_hb),
        ],
        instances=[
            rf.ReceiverInstance(
                instance_id="inst_lb",
                definition_id="def_lb",
                label="LB Assembly",
                native_plane_id="p_ant",
                chassis_membership="included",
            ),
            rf.ReceiverInstance(
                instance_id="inst_hb",
                definition_id="def_hb",
                label="HB Assembly",
                native_plane_id="p_ant",
                chassis_membership="included",
            ),
        ],
        interfaces=[
            rf.SystemInterface(
                interface_id="if_lb",
                label="LB Input",
                target_instance_id="inst_lb",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
            rf.SystemInterface(
                interface_id="if_hb",
                label="HB Input",
                target_instance_id="inst_hb",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg_dwell",
                label="Dwell Config",
                instance_modes={"inst_lb": "active", "inst_hb": "active"},
                interface_availability={"if_lb": "available", "if_hb": "available"},
            )
        ],
        case_assignments=[
            rf.CaseAssignment(case_id="case_dwell", config_id="cfg_dwell"),
            rf.CaseAssignment(case_id="case_sim", config_id="cfg_dwell"),
        ],
        allocations=[
            rf.Allocation(
                allocation_id="alloc_lb",
                service_id="svc_wb",
                instance_id="inst_lb",
                interface_id="if_lb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=6.0e9)],
                priority=20,
            ),
            rf.Allocation(
                allocation_id="alloc_hb",
                service_id="svc_wb",
                instance_id="inst_hb",
                interface_id="if_hb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6.0e9, f_max_hz=8.0e9)],
                priority=10,
            ),
            rf.Allocation(
                allocation_id="alloc_sim_a",
                service_id="svc_sim_a",
                instance_id="inst_lb",
                interface_id="if_lb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=5.0e9)],
                priority=10,
            ),
            rf.Allocation(
                allocation_id="alloc_sim_b",
                service_id="svc_sim_b",
                instance_id="inst_hb",
                interface_id="if_hb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6.0e9, f_max_hz=8.0e9)],
                priority=10,
            ),
        ],
        handoffs=[
            rf.Handoff(
                handoff_id="ho_6g",
                service_id="svc_wb",
                from_allocation_id="alloc_lb",
                to_allocation_id="alloc_hb",
                seam_freq_hz=6.0e9,
            )
        ],
    )


def test_worked_acceptance_journey_tasks_1_to_7(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute all 7 worked-acceptance-journey tasks end-to-end with challenges & recovery."""
    sess = WorkbenchSession()
    suite = _build_worked_journey_suite()
    ssl = sess.create_new_suite(suite, evaluate=True)
    assert ssl.last_record is not None

    # --- Task 1: Register brief, ambiguous clause intake & duplicate metric distinct scopes ---
    parsed_clauses = sess.parse_brief_table_rows("metric\tlimit\tstatus\nMDS\t<= -115 dBm\tneeds_confirmation")
    assert len(parsed_clauses) == 1
    assert parsed_clauses[0]["status"] == "needs_confirmation"
    req_ids = {r.row_id for r in ssl.last_record.governing_rows + ssl.last_record.diagnostic_rows}
    assert "req_mds_gov" in req_ids and "req_mds_diag" in req_ids

    # --- Task 2: Partition challenges (equal-priority tie, sub-grid gap, unmapped external feeder) ---
    tie_allocs = [
        a.model_copy(update={"priority": 10}) if a.allocation_id == "alloc_lb" else a
        for a in ssl.suite.allocations
    ]
    tie_prev = rf.preview_routing_edit(ssl.suite, ssl.suite.model_copy(update={"allocations": tie_allocs}))
    assert tie_prev.valid is False
    assert len(tie_prev.blocking_issues) >= 1

    # Sub-grid gap (6.000-6.005 GHz narrower than 1 GHz sample step)
    subgrid_allocs = [
        a.model_copy(update={"eligible_intervals_hz": [rf.FreqIntervalHz(f_min_hz=6.005e9, f_max_hz=8.0e9)]})
        if a.allocation_id == "alloc_hb"
        else a
        for a in ssl.suite.allocations
    ]
    subgrid_prev = rf.preview_routing_edit(ssl.suite, ssl.suite.model_copy(update={"allocations": subgrid_allocs}))
    wb_diff = next(sd for sd in subgrid_prev.services if sd.service_id == "svc_wb")
    assert len(wb_diff.after_uncovered) >= 1

    # Unmapped external feeder keeps governing check UNEVALUATED while native samples remain visible
    unmapped_suite = ssl.suite.model_copy(
        update={
            "interfaces": [
                ix.model_copy(update={"direct_plane_correspondence": {}}) if ix.interface_id == "if_hb" else ix
                for ix in ssl.suite.interfaces
            ]
        }
    )
    unmapped_rec = rf.evaluate_suite(unmapped_suite)
    gov_mds_unmapped = next(r for r in unmapped_rec.governing_rows if r.row_id == "req_mds_gov")
    assert gov_mds_unmapped.status in {
        rf.ComplianceStatus.UNEVALUATED,
        rf.ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH,
    }
    fig_unmapped = plot_suite_sampled_metric(unmapped_rec, "svc_wb", "MDS", include_unmapped_native=True)
    assert any("unmapped" in (tr.name or "").lower() for tr in fig_unmapped.data)

    # --- Task 3: Build & refine translating receiver inside suite + Unknown IIP3 + replacement preview ---
    _, did_built = sess.create_receiver_in_suite(
        ssl.slot_id,
        mode="empty",
        label="Browser Built Superhet",
        include_adc=True,
        direct_map_to_plane_id="p_ant",
    )
    m_built = sess.drill_into_suite_member(ssl.slot_id, did_built, evaluate=False)
    sess.add_stage(m_built.slot_id, "switched_bank")
    _, lna1 = sess.add_stage(m_built.slot_id, "lna")
    _, mx1 = sess.add_stage(m_built.slot_id, "mixer")
    sess.add_stage(m_built.slot_id, "filter")
    fp_sum = rf.compute_frequency_plan_summary(m_built.doc.chain, np.linspace(2e9, 8e9, 7))
    assert fp_sum["has_mixers"] is True
    assert fp_sum["adc"] is not None

    # Unknown IIP3 -> author with provenance
    sess.update_stage_scalar_datasheet(m_built.slot_id, lna1.id, {}, clear_fields=["iip3_dbm"])
    lna1_unk = next(s for s in m_built.doc.chain.stages if s.id == lna1.id)
    assert getattr(lna1_unk, "iip3_dbm") is None
    assert lna1_unk.get_param_provenance("iip3").source == "unknown"
    sess.update_stage_scalar_datasheet(
        m_built.slot_id, lna1.id, {"iip3_dbm": 16.0}, source="evb_measured", note="Bench IIP3"
    )
    assert next(s for s in m_built.doc.chain.stages if s.id == lna1.id).get_param_provenance("iip3").source == "evb_measured"
    rep_imp = sess.preview_suite_member_replacement_impact(m_built.slot_id, mx1.id)
    assert rep_imp is not None and len(rep_imp["affected_instance_ids"]) >= 1

    # --- Task 4: Coherence nonuniform vectors, channel add/undo, simultaneous tuner assignment vs joint acq ---
    m_lb = sess.drill_into_suite_member(ssl.slot_id, "def_lb", evaluate=False)
    sess.update_doc(m_lb.slot_id, lambda d: d.model_copy(update={"coherence": d.coherence.model_copy(update={"n_antennas": 4})}))
    sess.resize_coherence_channels(m_lb.slot_id, 3)
    sess.update_coherence_vectors(
        m_lb.slot_id,
        rf_delay_s=[0.0, -0.1e-9, 0.2e-9],
        if1_delay_s=[0.0, 0.3e-9, -0.15e-9],
        if2_delay_s=[0.0, 0.05e-9, 0.08e-9],
        clock_skew_ps=[0.0, -2.5, 3.0],
        dsa_step_delta_db=[0.0, 0.1, -0.05],
    )
    sess.update_coherence_tree(
        m_lb.slot_id,
        "lo1_tree",
        rf.LOTree(
            id="lo1_t",
            lo_id="lo1",
            source=rf.GenericLO("lo1_s", freq_hz=4e9, power_dbm=13.0),
            branches=[rf.LOBranch(channel_id=f"CH{i+1}") for i in range(3)],
        ),
    )
    sess.resize_coherence_channels(m_lb.slot_id, 4)
    assert m_lb.doc.coherence.n_channels == 4
    changed, _, _ = sess.undo_context("coherence")
    assert changed is True
    assert m_lb.doc.coherence.n_channels == 3
    assert m_lb.doc.coherence.per_channel_rf_delay_s == [0.0, -0.1e-9, 0.2e-9]
    assert next(d for d in ssl.suite.designs if d.definition_id == "def_lb").design.coherence.n_channels == 3

    # Simultaneous case: tuner assignment passes while joint acquisition stays UNEVALUATED
    sess.evaluate_suite_slot_sync(ssl.slot_id)
    assert ssl.last_record is not None
    sim_tuner_rows = [r for r in ssl.last_record.governing_rows if r.method == "tuner_assignment"]
    sim_joint_rows = [r for r in ssl.last_record.governing_rows if r.method == "joint_acquisition"]
    assert sim_tuner_rows and all(r.status == rf.ComplianceStatus.PASS for r in sim_tuner_rows)
    assert sim_joint_rows and all(r.status == rf.ComplianceStatus.UNEVALUATED for r in sim_joint_rows)

    # --- Task 5: Evidence upgrade, missing upper bound (no 0 W), and 20.0 ± 0.3 W bound ---
    # Partial lower subtotal only -> signed_margin is None and plot uses None gap
    sess.upsert_suite_power_entry(
        ssl.slot_id,
        rf.ChassisPowerEntry(
            entry_id="pwr_lb_lower",
            scope_kind="owner",
            boundary_id="chassis_main",
            owner_id="inst_lb",
            config_id="cfg_dwell",
            condition_ids=["cond_lb"],
            bound_kind="lower",
            power_w=20.0,
            origin="measured",
            source_ref="Test Fixture",
        ),
    )
    sess.evaluate_suite_slot_sync(ssl.slot_id)
    assert ssl.last_record is not None
    pwr_row = next(r for r in ssl.last_record.governing_rows if r.method == "chassis_power")
    assert pwr_row.status == rf.ComplianceStatus.UNEVALUATED
    assert pwr_row.signed_margin is None
    fig_pwr = plot_suite_chassis_power(ssl.last_record)
    assert any(tr.name == "Upper Bound (W)" and any(y is None for y in tr.y) for tr in fig_pwr.data)

    # Whole-boundary 20.0 ± 0.3 W -> upper bound 20.3 W passes 20.5 W, straddles 20.2 W (UNEVALUATED), fails 19.6 W
    sess.upsert_suite_power_entry(
        ssl.slot_id,
        rf.ChassisPowerEntry(
            entry_id="pwr_whole",
            scope_kind="whole_boundary",
            boundary_id="chassis_main",
            covered_owner_ids=[
                inst.instance_id for inst in ssl.suite.instances if inst.chassis_membership == "included"
            ],
            config_id="cfg_dwell",
            condition_ids=["cond_lb", "cond_hb"],
            bound_kind="nominal",
            power_w=20.0,
            uncertainty_plus_minus_w=0.3,
            uncertainty_admissible_as_bound=True,
            origin="measured",
            source_ref="Test Fixture",
        ),
    )
    sess.update_suite(
        ssl.slot_id,
        lambda s: s.model_copy(
            update={
                "brief": s.brief.model_copy(
                    update={
                        "requirements": [
                            r.model_copy(update={"max_power_w": 20.5}) if r.requirement_id == "req_pwr" else r
                            for r in s.brief.requirements
                        ]
                    }
                )
            }
        ),
    )
    sess.evaluate_suite_slot_sync(ssl.slot_id)
    assert next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status == rf.ComplianceStatus.PASS
    sess.update_suite(
        ssl.slot_id,
        lambda s: s.model_copy(
            update={
                "brief": s.brief.model_copy(
                    update={
                        "requirements": [
                            r.model_copy(update={"max_power_w": 19.6}) if r.requirement_id == "req_pwr" else r
                            for r in s.brief.requirements
                        ]
                    }
                )
            }
        ),
    )
    sess.evaluate_suite_slot_sync(ssl.slot_id)
    assert next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status == rf.ComplianceStatus.FAIL

    # --- Task 6: Investigate, fork, 6.0-6.2 GHz gap in Fork B, compare on frozen brief A ---
    ssl_b = sess.fork_suite_slot(ssl.slot_id, new_name="Fork B 6.2G Gap", evaluate=False)
    sess.update_suite(
        ssl_b.slot_id,
        lambda s: s.model_copy(
            update={
                "allocations": [
                    a.model_copy(update={"eligible_intervals_hz": [rf.FreqIntervalHz(f_min_hz=6.2e9, f_max_hz=8.0e9)]})
                    if a.allocation_id == "alloc_hb"
                    else a
                    for a in s.allocations
                ]
            }
        ),
    )
    cmp_entry = sess.run_suite_comparison(ssl.suite, ssl_b.suite, brief_from="a", slot_a_id=ssl.slot_id, slot_b_id=ssl_b.slot_id)
    mds_al = next(ar for ar in cmp_entry.comparison.aligned_rows if ar.parent_requirement_id == "req_mds_gov")
    assert mds_al.row_b is not None and mds_al.row_b.status in (rf.ComplianceStatus.FAIL, rf.ComplianceStatus.UNEVALUATED)
    # Static seam remains distinct from external phase-continuity obligation
    ext_al = next(ar for ar in cmp_entry.comparison.aligned_rows if ar.parent_requirement_id == "req_phase_cont")
    assert ext_al.row_a is not None and ext_al.row_a.status == rf.ComplianceStatus.UNEVALUATED

    # --- Task 7: Decision, exports, relocation, replay, stage deletion+undo, superseded run & failed write ---
    sess.record_suite_comparison_decision(
        cmp_entry.entry_id,
        decision="select_a",
        rationale="Candidate A closes 2–8 GHz without a 6.0–6.2 GHz gap.",
        decisive_requirement="req_mds_gov",
    )
    ws = WorkspaceDirManager(tmp_path)
    saved_p = sess.save_suite_to_workspace(ssl.slot_id, ws)
    res_json, _ = sess.build_suite_result_json(ssl.slot_id)
    rep_json, _ = sess.build_suite_replay_bundle_json(cmp_entry.entry_id)

    # Relocate suite file and reopen in fresh session
    reloc_dir = tmp_path / "relocated"
    reloc_dir.mkdir(parents=True, exist_ok=True)
    reloc_p = reloc_dir / saved_p.name
    reloc_p.write_text(saved_p.read_text(encoding="utf-8"), encoding="utf-8")
    fresh = WorkbenchSession()
    reopened = fresh.open_suite(rf.load_system_suite(reloc_p), saved_checkpoint=rf.compute_authoring_checkpoint(ssl.suite), evaluate=True)
    assert reopened.last_record is not None
    assert reopened.last_record.suite_run_id == ssl.last_record.suite_run_id

    # Strict replay in fresh session
    prep_rep = fresh.prepare_open_json_payload(rep_json, filename="trade.suite-replay.json")
    c_rep = fresh.commit_prepared_open(prep_rep)
    ver = fresh.run_strict_suite_replay(c_rep["entry"].entry_id)
    assert ver.reconciled is True and ver.discrepancies == []

    # Delete tapped stage & undo
    tap_sid = ssl.suite.designs[0].design.chain.stages[0].id
    inst_lb_id = "inst_lb"
    sess.update_suite(
        ssl.slot_id,
        lambda s: s.model_copy(
            update={
                "interfaces": [
                    ix.model_copy(
                        update={"internal_attachment": rf.InternalAttachment(instance_id=inst_lb_id, stage_id=tap_sid, port="in")}
                    )
                    if ix.interface_id == "if_lb"
                    else ix
                    for ix in s.interfaces
                ]
            }
        ),
    )
    sess.edit_suite_member_definition(
        ssl.slot_id, "def_lb", lambda d: d.model_copy(update={"chain": rf.delete_stage(d.chain, tap_sid)})
    )
    assert ssl.suite.interfaces[0].unresolved_attachment is not None
    assert sess.undo_suite(ssl.slot_id) is True
    assert ssl.suite.interfaces[0].internal_attachment is not None

    # Superseded in-flight evaluation ticket cannot overwrite newer run
    t1 = sess.begin_suite_evaluation(ssl.slot_id)
    sess.update_suite(ssl.slot_id, lambda s: s.model_copy(update={"name": "Superseded Name"}))
    t2 = sess.begin_suite_evaluation(ssl.slot_id)
    rec2 = rf.evaluate_suite(ssl.suite)
    assert sess.commit_suite_evaluation(t2, rec2) is True
    assert sess.commit_suite_evaluation(t1, rec2) is False

    # Simulated failed write leaves prior disk file & dirty flag intact
    disk_before = saved_p.read_text(encoding="utf-8")
    monkeypatch.setattr("os.replace", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("Simulated disk full")))
    with pytest.raises(OSError):
        sess.save_suite_to_workspace(ssl.slot_id, ws, rel_path=saved_p.name)
    assert saved_p.read_text(encoding="utf-8") == disk_before
    assert ssl.is_dirty is True


def test_browser_vs_cli_canonical_parity(tmp_path: Path) -> None:
    """Browser-authored SystemSuite matches CLI eval, strict replay, and offline report identically."""
    sess = WorkbenchSession()
    suite = _build_worked_journey_suite()
    ssl = sess.create_new_suite(suite, evaluate=True)
    assert ssl.last_record is not None

    ssl_b = sess.fork_suite_slot(ssl.slot_id, new_name="CLI Parity Fork", evaluate=False)
    cmp_entry = sess.run_suite_comparison(ssl.suite, ssl_b.suite, brief_from="a", slot_a_id=ssl.slot_id, slot_b_id=ssl_b.slot_id)

    suite_path = tmp_path / "parity.corede-suite.json"
    rf.save_system_suite(ssl.suite, suite_path)
    replay_path = tmp_path / "parity.suite-replay.json"
    rep_json, _ = sess.build_suite_replay_bundle_json(cmp_entry.entry_id)
    replay_path.write_text(rep_json, encoding="utf-8")

    cli_res_path = tmp_path / "cli_out.suite-result.json"
    cli_html_path = tmp_path / "cli_out.html"

    rc_eval = cli.main(["eval", "--suite", str(suite_path), "--results", str(cli_res_path)])
    assert rc_eval == 0
    rc_rep = cli.main(["replay", str(replay_path), "--strict"])
    assert rc_rep == 0
    rc_rpt = cli.main(["report", "--suite-result", str(cli_res_path), "--out", str(cli_html_path)])
    assert rc_rpt == 0
    assert cli_html_path.exists() and "SystemSuite Review" in cli_html_path.read_text(encoding="utf-8")

    cli_rec = rf.load_suite_result_json(cli_res_path)
    br_rec = ssl.last_record
    assert cli_rec.suite_run_id == br_rec.suite_run_id
    assert cli_rec.authoring_checkpoint == br_rec.authoring_checkpoint
    assert cli_rec.overall_status == br_rec.overall_status
    assert [(r.row_id, r.status, r.value, r.signed_margin) for r in cli_rec.governing_rows] == [
        (r.row_id, r.status, r.value, r.signed_margin) for r in br_rec.governing_rows
    ]
    assert set(cli_rec.routing_by_service.keys()) == set(br_rec.routing_by_service.keys())
    for sid in br_rec.routing_by_service:
        assert cli_rec.routing_by_service[sid].selected_spans == br_rec.routing_by_service[sid].selected_spans
        assert cli_rec.routing_by_service[sid].uncovered_spans == br_rec.routing_by_service[sid].uncovered_spans


def test_aegis_suite_latency_and_asgi_responsive_walkthrough(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Measure open/eval/drill/edit latencies on Aegis suite & walk all 5 suite tabs in ASGI."""
    suite = _build_worked_journey_suite()
    suite_path = tmp_path / "aegis_walkthrough.corede-suite.json"
    rf.save_system_suite(suite, suite_path)

    t0 = time.perf_counter()
    sess = WorkbenchSession()
    loaded = rf.load_system_suite(suite_path)
    t_open = time.perf_counter() - t0

    t1 = time.perf_counter()
    ssl = sess.open_suite(loaded, saved_checkpoint=rf.compute_authoring_checkpoint(loaded), evaluate=True)
    t_eval = time.perf_counter() - t1
    assert ssl.last_record is not None

    t2 = time.perf_counter()
    m_slot = sess.drill_into_suite_member(ssl.slot_id, "def_hb", evaluate=True)
    t_drill = time.perf_counter() - t2
    assert m_slot.last_record is not None

    t3 = time.perf_counter()
    lna = next(s for s in m_slot.doc.chain.stages if isinstance(s, rf.LNA))
    sess.update_stage_scalar_datasheet(m_slot.slot_id, lna.id, {"nf_db": float(lna.nf_db) + 0.1})
    sess.evaluate_suite_slot_sync(ssl.slot_id)
    t_edit = time.perf_counter() - t3

    print(
        f"[Aegis Latency] open={t_open:.3f}s eval={t_eval:.3f}s drill={t_drill:.3f}s edit_reeval={t_edit:.3f}s"
    )
    assert max(t_open, t_eval, t_drill, t_edit) < 15.0

    # Responsive SVG check
    svg = render_suite_svg(ssl.last_record)
    assert 'viewBox="0 0 ' in svg and 'width:100%' in svg

    # ASGI walkthrough across Hub -> Workspace Files -> Open Suite -> Brief -> System -> Receivers -> Evaluate -> Review
    exceptions: list[BaseException] = []

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as ui_app

        monkeypatch.setattr(ui_app, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions.append(exc))
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app),
                base_url="http://test",
            ) as client:
                user = User(client)
                try:
                    await user.open("/")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("aegis_walkthrough.corede-suite.json")
                    open_btn = [b for b in user.find(kind=ui.button).elements if b.text == "Open"][-1]
                    with open_btn:
                        next(e for e in open_btn._event_listeners.values() if e.type == "click").handler(None)
                    await user.should_see("Worked Acceptance Journey 2-8 GHz", retries=25)
                    for tab_lbl in ("Brief", "System", "Receivers", "Evaluate", "Review"):
                        user.find(kind=ui.tab, content=tab_lbl).click()
                        await asyncio.sleep(0.05)
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    captured = capsys.readouterr()
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"
    assert "Traceback" not in captured.err and "Traceback" not in captured.out
