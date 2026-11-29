"""Phase 1 regression tests: trustworthy edit, undo, validation, plotting, and export lifecycle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from corede import engine as rf
from corede.render import plot_suite_chassis_power, plot_suite_sampled_metric, render_suite_svg
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def _two_rx_suite(*, with_power_subtotal: bool = False) -> rf.SystemSuite:
    lb = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    hb = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet.corede.json")

    reqs: list[rf.SuiteRequirement] = [
        rf.SampledTargetRequirement(
            requirement_id="req_mds",
            label="Wideband MDS",
            service_id="svc_wb",
            metric="MDS",
            limit=-110.0,
            admit_estimated=True,
        )
    ]
    power_entries: list[rf.ChassisPowerEntry] = []
    boundary = None
    if with_power_subtotal:
        boundary = rf.ChassisBoundary(boundary_id="b_main", label="Main Chassis")
        reqs.append(
            rf.ChassisPowerRequirement(
                requirement_id="req_pwr",
                label="Chassis <= 50 W",
                boundary_id="b_main",
                max_power_w=50.0,
                case_condition_scopes={"c_main": ["dwell_nom"]},
            )
        )
        suite_tmp = rf.SystemSuite(
            name="Power Tmp",
            brief=rf.SuiteBrief(
                physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna")],
                chassis_boundary=boundary,
                cases=[
                    rf.OperatingCase(
                        case_id="c_main",
                        label="Main",
                        sampled_temp_corners_c=[25.0],
                        conditions=[rf.OperatingCondition(condition_id="dwell_nom", label="Nom", temp_c=25.0)],
                    )
                ],
                services=[
                    rf.Service(
                        service_id="svc_wb",
                        case_id="c_main",
                        label="Wideband",
                        required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2e9, f_max_hz=8e9)],
                        required_plane_id="p_ant",
                        sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[2e9, 6e9, 8e9]),
                    )
                ],
                requirements=reqs,
            ),
            designs=[
                rf.ReceiverDefinition(definition_id="def_lb", label="LB", design=lb),
                rf.ReceiverDefinition(definition_id="def_hb", label="HB", design=hb),
            ],
            instances=[
                rf.ReceiverInstance(
                    instance_id="inst_lb",
                    definition_id="def_lb",
                    label="LB Inst",
                    native_plane_id="p_ant",
                    chassis_membership="included",
                ),
                rf.ReceiverInstance(
                    instance_id="inst_hb",
                    definition_id="def_hb",
                    label="HB Inst",
                    native_plane_id="p_ant",
                    chassis_membership="included",
                ),
            ],
            interfaces=[
                rf.SystemInterface(
                    interface_id="if_lb",
                    label="IF LB",
                    target_instance_id="inst_lb",
                    direct_plane_correspondence={"p_ant": "p_ant"},
                ),
                rf.SystemInterface(
                    interface_id="if_hb",
                    label="IF HB",
                    target_instance_id="inst_hb",
                    direct_plane_correspondence={"p_ant": "p_ant"},
                ),
            ],
            configurations=[
                rf.OperatingConfiguration(
                    config_id="cfg1",
                    label="Steady",
                    instance_modes={"inst_lb": "active", "inst_hb": "active"},
                    interface_availability={"if_lb": "available", "if_hb": "available"},
                )
            ],
            case_assignments=[rf.CaseAssignment(case_id="c_main", config_id="cfg1")],
            allocations=[
                rf.Allocation(
                    allocation_id="al_lb",
                    service_id="svc_wb",
                    instance_id="inst_lb",
                    interface_id="if_lb",
                    eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2e9, f_max_hz=6e9)],
                    priority=1,
                ),
                rf.Allocation(
                    allocation_id="al_hb",
                    service_id="svc_wb",
                    instance_id="inst_hb",
                    interface_id="if_hb",
                    eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6e9, f_max_hz=8e9)],
                    priority=2,
                ),
            ],
        )
        hb_rev = rf.compute_power_basis_revision(
            suite_tmp,
            boundary_id="b_main",
            config_id="cfg1",
            scope_kind="owner",
            owner_id="inst_hb",
            condition_ids=["dwell_nom"],
        )
        lb_rev = rf.compute_power_basis_revision(
            suite_tmp,
            boundary_id="b_main",
            config_id="cfg1",
            scope_kind="owner",
            owner_id="inst_lb",
            condition_ids=["dwell_nom"],
        )
        power_entries = [
            rf.ChassisPowerEntry(
                entry_id="pe_hb",
                scope_kind="owner",
                boundary_id="b_main",
                owner_id="inst_hb",
                config_id="cfg1",
                condition_ids=["dwell_nom"],
                bound_kind="interval",
                lower_w=20.0,
                upper_w=24.0,
                origin="engineering_judgment",
                source_ref="Test Fixture",
                basis_revision=hb_rev,
            ),
            rf.ChassisPowerEntry(
                entry_id="pe_lb",
                scope_kind="owner",
                boundary_id="b_main",
                owner_id="inst_lb",
                config_id="cfg1",
                condition_ids=["dwell_nom"],
                bound_kind="nominal",
                power_w=18.0,
                origin="engineering_judgment",
                source_ref="Test Fixture",
                basis_revision=lb_rev,
            ),
        ]
        return suite_tmp.model_copy(
            update={"verification_inputs": rf.VerificationInputs(chassis_power_entries=power_entries)}
        )

    return rf.SystemSuite(
        name="Two RX Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna")],
            cases=[rf.OperatingCase(case_id="c_main", label="Main", sampled_temp_corners_c=[25.0])],
            services=[
                rf.Service(
                    service_id="svc_wb",
                    case_id="c_main",
                    label="Wideband",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2e9, f_max_hz=8e9)],
                    required_plane_id="p_ant",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[2e9, 6e9, 8e9]),
                )
            ],
            requirements=reqs,
        ),
        designs=[
            rf.ReceiverDefinition(definition_id="def_lb", label="LB", design=lb),
            rf.ReceiverDefinition(definition_id="def_hb", label="HB", design=hb),
        ],
        instances=[
            rf.ReceiverInstance(instance_id="inst_lb", definition_id="def_lb", label="LB Inst", native_plane_id="p_ant"),
            rf.ReceiverInstance(instance_id="inst_hb", definition_id="def_hb", label="HB Inst", native_plane_id="p_ant"),
        ],
        interfaces=[
            rf.SystemInterface(
                interface_id="if_lb",
                label="IF LB",
                target_instance_id="inst_lb",
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
            rf.SystemInterface(
                interface_id="if_hb",
                label="IF HB",
                target_instance_id="inst_hb",
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg1",
                label="Steady",
                instance_modes={"inst_lb": "active", "inst_hb": "active"},
                interface_availability={"if_lb": "available", "if_hb": "available"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c_main", config_id="cfg1")],
        allocations=[
            rf.Allocation(
                allocation_id="al_lb",
                service_id="svc_wb",
                instance_id="inst_lb",
                interface_id="if_lb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2e9, f_max_hz=6e9)],
                priority=1,
            ),
            rf.Allocation(
                allocation_id="al_hb",
                service_id="svc_wb",
                instance_id="inst_hb",
                interface_id="if_hb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6e9, f_max_hz=8e9)],
                priority=2,
            ),
        ],
    )


def test_ux03_unified_suite_member_undo_and_drill_slot_isolation(tmp_path: Path) -> None:
    """UX-03: Bypassing LNA in drilled HB then undoing via context restores both member and saved suite."""
    suite = _two_rx_suite()
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)

    # Edit LB, then drill into HB — Undo in HB must NOT load LB's document
    lb_slot = sess.drill_into_suite_member(ssl.slot_id, "def_lb")
    sess.update_doc(lb_slot.slot_id, lambda d: d.model_copy(update={"name": "LB Edited"}))
    hb_slot = sess.drill_into_suite_member(ssl.slot_id, "def_hb")
    assert hb_slot.doc.design_id == suite.designs[1].design.design_id
    assert hb_slot.undo_stack == []

    # Bypass lna1 in HB, then undo via unified context
    lna_id = next(s.id for s in hb_slot.doc.chain.stages if s.kind == "lna")
    sess.bypass_stage(hb_slot.slot_id, lna_id, True)
    assert next(s for s in ssl.suite.designs[1].design.chain.stages if s.id == lna_id).bypassed is True

    changed, s_sid, d_sid = sess.undo_context("design")
    assert changed is True
    assert s_sid == ssl.slot_id
    assert d_sid == hb_slot.slot_id
    assert next(s for s in hb_slot.doc.chain.stages if s.id == lna_id).bypassed is False
    assert next(s for s in ssl.suite.designs[1].design.chain.stages if s.id == lna_id).bypassed is False

    # Save & reopen confirms persisted state agrees with restored member
    ws = WorkspaceDirManager(tmp_path)
    written = sess.save_suite_to_workspace(ssl.slot_id, ws)
    reopened = rf.load_system_suite(written)
    assert next(s for s in reopened.designs[1].design.chain.stages if s.id == lna_id).bypassed is False


def test_ux09_priority_tie_preview_and_draft_safe_reopen(tmp_path: Path) -> None:
    """UX-09: Pre-commit preview catches exact 6 GHz tie; saved tied draft reopens in repair mode."""
    suite = _two_rx_suite()
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)

    tied_suite = suite.model_copy(
        update={
            "allocations": [
                a.model_copy(update={"priority": 2}) if a.allocation_id == "al_lb" else a
                for a in suite.allocations
            ]
        }
    )
    preview = sess.preview_suite_routing_edit(ssl.slot_id, tied_suite)
    assert preview.valid is False
    assert len(preview.blocking_issues) == 1
    assert preview.blocking_issues[0].kind == "priority_tie"
    assert preview.blocking_issues[0].f_lo_hz == 6e9
    assert set(preview.blocking_issues[0].allocation_ids) == {"al_lb", "al_hb"}

    # Even if a tied draft is saved to disk, prepare_open_json_payload + commit_prepared_open opens it in repair mode
    tied_path = tmp_path / "tied.corede-suite.json"
    rf.save_system_suite(tied_suite, tied_path)
    prepared = sess.prepare_open_json_payload(tied_path.read_text(encoding="utf-8"), filename=tied_path.name)
    assert prepared["kind"] == "suite"
    assert prepared["record"] is None
    assert "tie" in (prepared["eval_error"] or "").lower()
    res = sess.commit_prepared_open(prepared, ws_rel_path=tied_path.name)
    reopened_slot = res["slot"]
    assert reopened_slot.last_error is not None
    assert reopened_slot.result_stale is True


def test_ux04_power_unknown_bounds_never_zero_and_no_unclosed_margin() -> None:
    """UX-04: Missing upper bound leaves signed_margin=None, plots None (never 0.0), and keeps 0 W distinct."""
    suite = _two_rx_suite(with_power_subtotal=True)
    rec = rf.evaluate_suite(suite)
    pwr_row = next(r for r in rec.governing_rows if r.method == "chassis_power")
    assert pwr_row.status == rf.ComplianceStatus.UNEVALUATED
    assert pwr_row.signed_margin is None
    assert pwr_row.details["value_kind"] == "lower_subtotal_incomplete"
    assert rec.power_summaries[0].lower_bound_w == 20.0
    assert rec.power_summaries[0].upper_bound_w is None
    assert "inst_lb" in rec.power_summaries[0].missing_upper_owners

    fig = plot_suite_chassis_power(rec)
    bar_hi = next(tr for tr in fig.data if "Upper Bound" in tr.name)
    assert list(bar_hi.y) == [None]


def test_ux07_sampled_plot_breaks_across_uncovered_gap_and_isolates_invalid() -> None:
    """UX-07: Sampled plot breaks across uncovered gap on same route and isolates invalid points."""
    rec = rf.SuiteEvaluationRecord(
        suite_id="s1",
        lineage_id="l1",
        suite_name="Gap Probe",
        authoring_checkpoint="cp1",
        suite_run_id="run1",
        solver_code_revision="rev1",
        routing_by_service={
            "svc1": rf.SuiteRoutingSummary(
                service_id="svc1",
                case_id="c1",
                normalized_union_hz=[(100e6, 120e6)],
                selected_spans=[
                    {"instance_id": "i1", "interface_id": "if1", "f_lo_hz": 100e6, "f_hi_hz": 105e6},
                    {"instance_id": "i1", "interface_id": "if1", "f_lo_hz": 110e6, "f_hi_hz": 120e6},
                ],
                uncovered_spans=[{"kind": "open_span", "f_lo_hz": 105e6, "f_hi_hz": 110e6, "reason": "gap"}],
                unresolved_spans=[],
                seams=[],
                is_fully_allocated=False,
            )
        },
        sample_traces=[
            rf.SuiteSampleTrace(
                service_id="svc1",
                requirement_id="r1",
                metric="MDS",
                temp_c=25.0,
                unit="dBm",
                required_plane_id="p1",
                points=[
                    rf.SuiteSamplePointRecord(
                        freq_hz=105e6, temp_c=25.0, value=-115.0, status="admissible", mandatory=True,
                        plane_mapped=True, instance_id="i1", interface_id="if1",
                    ),
                    rf.SuiteSamplePointRecord(
                        freq_hz=110e6, temp_c=25.0, value=-114.0, status="admissible", mandatory=True,
                        plane_mapped=True, instance_id="i1", interface_id="if1",
                    ),
                    rf.SuiteSamplePointRecord(
                        freq_hz=115e6, temp_c=25.0, value=-99.0, status="invalid", mandatory=True,
                        plane_mapped=True, instance_id="i1", interface_id="if1", reason="OSCILLATION_HAZARD",
                    ),
                ],
            )
        ],
    )
    fig = plot_suite_sampled_metric(rec, "svc1", "MDS")
    adm_trace = fig.data[0]
    assert list(adm_trace.x) == [105.0, None, 110.0]
    inv_trace = next(tr for tr in fig.data if tr.name == "Physically Invalid")
    assert list(inv_trace.x) == [115.0]
    assert inv_trace.mode == "markers"


def test_ux10_and_ux15_stale_export_context_and_svg_five_spans() -> None:
    """UX-10 & UX-15: JSON/HTML carry fresh/pending/failed stale context; SVG renders 5+ spans + seams + gaps."""
    suite = _two_rx_suite()
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)

    fresh_json, fresh_fn = sess.build_suite_result_json(ssl.slot_id)
    assert "_stale" not in fresh_fn
    assert json.loads(fresh_json)["export_context"]["export_state"] == "fresh"

    # Pending eval immediately marks result_stale=True
    ticket = sess.begin_suite_evaluation(ssl.slot_id)
    assert ssl.result_stale is True
    pend_json, pend_fn = sess.build_suite_result_json(ssl.slot_id)
    assert "_stale" in pend_fn
    assert json.loads(pend_json)["export_context"]["export_state"] == "stale_eval_pending"

    # Failed eval retains last_record with stale_eval_failed
    sess.commit_suite_evaluation(ticket, None, error="Tie at 6 GHz")
    fail_json, _ = sess.build_suite_result_json(ssl.slot_id)
    fail_html, fail_hfn = sess.build_suite_report_html(ssl.slot_id)
    assert "_stale" in fail_hfn
    assert json.loads(fail_json)["export_context"]["export_state"] == "stale_eval_failed"
    assert "Stale Export Notice" in fail_html

    # UX-15 / UX-11: 5 spans + gap + seam all rendered in SVG
    rec = ssl.last_record
    assert rec is not None
    five_rec = rec.model_copy(
        update={
            "routing_by_service": {
                "svc_wb": rf.SuiteRoutingSummary(
                    service_id="svc_wb",
                    case_id="c_main",
                    normalized_union_hz=[(1e9, 6e9)],
                    selected_spans=[
                        {"instance_id": f"i{k}", "interface_id": "if1", "f_lo_hz": k * 1e9, "f_hi_hz": (k + 0.8) * 1e9, "include_lo": True, "include_hi": False}
                        for k in range(1, 6)
                    ],
                    uncovered_spans=[{"kind": "open_span", "f_lo_hz": 1.8e9, "f_hi_hz": 2.0e9, "reason": "gap"}],
                    unresolved_spans=[],
                    seams=[{"seam_freq_hz": 3e9, "from_instance_id": "i2", "from_interface_id": "if1", "to_instance_id": "i3", "to_interface_id": "if1"}],
                    is_fully_allocated=False,
                )
            }
        }
    )
    svg = render_suite_svg(five_rec)
    assert "i5 / if1" in svg
    assert "Gaps: 1" in svg
    assert "Seams: 1" in svg


def test_ux13_and_coherence_preservation_and_guarded_promotion(tmp_path: Path) -> None:
    """UX-13 save/collision scope, Workflow §4 coherence vector preservation, and §1 guarded promotion."""
    suite = _two_rx_suite()
    sess = WorkbenchSession()
    ssl = sess.open_suite(suite, evaluate=True)
    hb_slot = sess.drill_into_suite_member(ssl.slot_id, "def_hb")

    # Authoritative save target while in drilled member is the parent suite
    assert sess.authoritative_suite_for_context("design") is ssl
    ws = WorkspaceDirManager(tmp_path)
    (tmp_path / "Two_RX_Suite.corede-suite.json").write_text("{}", encoding="utf-8")
    _, exists, is_collision = sess.suite_save_target_info(ssl.slot_id, ws)
    assert exists is True
    assert is_collision is True
    sess.mark_suite_saved(ssl.slot_id, sess.current_suite_input_key(ssl), workspace_rel_path="original.corede-suite.json")
    target, exists, is_collision = sess.suite_save_target_info(ssl.slot_id, ws, rel_path="Two_RX_Suite.corede-suite.json")
    assert exists and is_collision
    with pytest.raises(FileExistsError):
        ws.atomic_write_text(target, "other", replace_existing=False)
    assert ws.read_text(target) == "{}"
    assert not list(tmp_path.glob(".*.tmp"))

    # Workflow §4: resize_coherence_channels preserves RF, IF1, IF2, clock skew, and DSA vectors
    sess.update_doc(
        hb_slot.slot_id,
        lambda d: d.model_copy(
            update={
                "coherence": d.coherence.model_copy(
                    update={
                        "n_antennas": 4,
                        "n_channels": 2,
                        "per_channel_rf_delay_s": [0.0, 1.2e-9],
                        "per_channel_if1_delay_s": [0.1e-9, 0.4e-9],
                        "per_channel_if2_delay_s": [0.05e-9, 0.2e-9],
                        "per_channel_clock_skew_ps": [0.0, 15.0],
                        "per_channel_dsa_step_delta_db": [0.0, 0.3],
                    }
                )
            }
        ),
    )
    sess.resize_coherence_channels(hb_slot.slot_id, 3)
    coh = hb_slot.doc.coherence
    assert coh.n_channels == 3
    assert coh.per_channel_rf_delay_s == [0.0, 1.2e-9, 0.0]
    assert coh.per_channel_if1_delay_s == [0.1e-9, 0.4e-9, 0.0]
    assert coh.per_channel_if2_delay_s == [0.05e-9, 0.2e-9, 0.0]
    assert coh.per_channel_clock_skew_ps == [0.0, 15.0, 0.0]
    assert coh.per_channel_dsa_step_delta_db == [0.0, 0.3, 0.0]

    # Undo restores 2-channel vectors cleanly
    changed, _, _ = sess.undo_context("design")
    assert changed is True
    assert hb_slot.doc.coherence.n_channels == 2
    assert hb_slot.doc.coherence.per_channel_if1_delay_s == [0.1e-9, 0.4e-9]

    # Workflow §1: promote_diagnostic_target applies explicitly confirmed limit & scope
    sess.promote_diagnostic_target(
        hb_slot.slot_id,
        "MDS",
        limit=-118.5,
        temp_scope_c=(-20.0, 70.0),
    )
    assert "MDS" in hb_slot.doc.requirements.enabled_targets
    assert hb_slot.doc.requirements.spec.target_mds_dbm == -118.5
    assert hb_slot.doc.requirements.target_temp_scopes_c["MDS"] == (-20.0, 70.0)
