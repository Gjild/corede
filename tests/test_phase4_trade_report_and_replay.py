"""Phase 4 tests — Finding-Driven Diagnostics, Fork, Common-Brief Comparison, Offline Report & Strict Replay."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import httpx2
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede import engine as rf
from corede.render import generate_suite_report
from corede.ui.session import WorkbenchSession

AEGIS_DIR = Path(__file__).resolve().parents[1] / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def _make_2_8_ghz_suite() -> rf.SystemSuite:
    doc_lb = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    doc_hb = rf.load_design_document(AEGIS_DIR / "Aegis-HB-SingleSuperhet.corede.json")
    return rf.SystemSuite(
        name="Aegis 2-8 GHz Baseline",
        brief=rf.SuiteBrief(
            engineering_question="Can LB + HB cover 2–8 GHz with <= -110 dBm MDS and <= 50 W?",
            physical_planes=[rf.PhysicalRFPlane(plane_id="plane_ant", label="Antenna Plane")],
            cases=[
                rf.OperatingCase(
                    case_id="case_dwell",
                    label="Separate Dwells",
                    acquisition_mode="separate_dwells",
                    sampled_temp_corners_c=[25.0],
                    conditions=[
                        rf.OperatingCondition(condition_id="cond_lb", label="LB Dwell", kind="steady_dwell", temp_c=25.0),
                        rf.OperatingCondition(condition_id="cond_hb", label="HB Dwell", kind="steady_dwell", temp_c=25.0),
                    ],
                )
            ],
            services=[
                rf.Service(
                    service_id="svc_2_8",
                    case_id="case_dwell",
                    label="2–8 GHz RX",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=8.0e9)],
                    required_plane_id="plane_ant",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[2.0e9, 6.0e9, 8.0e9]),
                    rtbw_hz=20.0e6,
                    rbw_hz=10.0e3,
                    ref_snr_db=10.0,
                )
            ],
            chassis_boundary=rf.ChassisBoundary(boundary_id="chassis_main", label="Main Chassis"),
            requirements=[
                rf.SampledTargetRequirement(
                    requirement_id="req_mds",
                    label="2-8 GHz MDS",
                    service_id="svc_2_8",
                    metric="MDS",
                    limit=-100.0,
                    admit_estimated=True,
                ),
                rf.ChassisPowerRequirement(
                    requirement_id="req_pwr",
                    label="Chassis Power",
                    boundary_id="chassis_main",
                    max_power_w=50.0,
                    case_condition_scopes={"case_dwell": ["cond_lb", "cond_hb"]},
                ),
            ],
        ),
        designs=[
            rf.ReceiverDefinition(definition_id="def_lb", label="LB", design=doc_lb),
            rf.ReceiverDefinition(definition_id="def_hb", label="HB", design=doc_hb),
        ],
        instances=[
            rf.ReceiverInstance(
                instance_id="inst_lb",
                definition_id="def_lb",
                label="LB Inst",
                native_plane_id="plane_ant",
                chassis_membership="included",
            ),
            rf.ReceiverInstance(
                instance_id="inst_hb",
                definition_id="def_hb",
                label="HB Inst",
                native_plane_id="plane_ant",
                chassis_membership="included",
            ),
        ],
        interfaces=[
            rf.SystemInterface(
                interface_id="if_lb",
                label="LB In",
                target_instance_id="inst_lb",
                exposed_plane_ids=["plane_ant"],
                direct_plane_correspondence={"plane_ant": "plane_ant"},
            ),
            rf.SystemInterface(
                interface_id="if_hb",
                label="HB In",
                target_instance_id="inst_hb",
                exposed_plane_ids=["plane_ant"],
                direct_plane_correspondence={"plane_ant": "plane_ant"},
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
        case_assignments=[rf.CaseAssignment(case_id="case_dwell", config_id="cfg_dwell")],
        allocations=[
            rf.Allocation(
                allocation_id="alloc_lb",
                service_id="svc_2_8",
                instance_id="inst_lb",
                interface_id="if_lb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=6.0e9)],
                priority=20,
            ),
            rf.Allocation(
                allocation_id="alloc_hb",
                service_id="svc_2_8",
                instance_id="inst_hb",
                interface_id="if_hb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6.0e9, f_max_hz=8.0e9)],
                priority=10,
            ),
        ],
        handoffs=[
            rf.Handoff(
                handoff_id="ho_6g",
                service_id="svc_2_8",
                from_allocation_id="alloc_lb",
                to_allocation_id="alloc_hb",
                seam_freq_hz=6.0e9,
            )
        ],
    )


def test_member_mixer_edit_validates_and_commits_as_one_revision() -> None:
    session = WorkbenchSession()
    suite = session.open_suite(_make_2_8_ghz_suite())
    member = session.drill_into_suite_member(suite.slot_id, "def_hb")
    original = next(stage for stage in member.doc.chain.stages if isinstance(stage, rf.Mixer))

    with pytest.raises(ValueError, match="requires positive if_freq_hz"):
        session.update_stage_fields(member.slot_id, original.id, {"lo_mode": "tuned_if", "if_freq_hz": None})
    assert len(suite.undo_stack) == 0

    session.update_stage_fields(
        member.slot_id, original.id, {"lo_mode": "tuned_if", "if_freq_hz": 300e6, "lo_side": "high"},
        scalar_updates={"conversion_gain_db": -8}, source="estimated",
    )
    mixer = next(stage for stage in member.doc.chain.stages if stage.id == original.id)
    assert isinstance(mixer, rf.Mixer)
    assert (mixer.lo_mode, mixer.if_freq_hz, mixer.lo_side, mixer.conversion_gain_db) == ("tuned_if", 300e6, "high", -8)
    assert mixer.get_param_provenance("s_params").source == "estimated"
    assert len(suite.undo_stack) == 1
    assert session.undo_suite(suite.slot_id)
    assert next(stage for stage in member.doc.chain.stages if stage.id == original.id) == original


def test_fork_compare_omitted_band_decision_exports_and_strict_replay() -> None:
    """Full A/B trade: fork -> 6.0-6.2 GHz gap -> compare on brief A -> decide -> export -> reopen -> replay."""
    sess = WorkbenchSession()
    ssl_a = sess.create_new_suite(_make_2_8_ghz_suite(), evaluate=True)
    assert ssl_a.last_record is not None

    # Fork Candidate B and introduce a 6.0–6.2 GHz gap + brief change
    ssl_b = sess.fork_suite_slot(ssl_a.slot_id, new_name="Aegis 6.2G Gap Fork", evaluate=False)
    assert ssl_b.suite.lineage_id == ssl_a.suite.lineage_id
    sess.update_suite(
        ssl_b.slot_id,
        lambda s: s.model_copy(
            update={
                "brief": s.brief.model_copy(update={"engineering_question": "Can the alternate partition meet the original targets?"}),
                "allocations": [
                    a.model_copy(
                        update={
                            "eligible_intervals_hz": [rf.FreqIntervalHz(f_min_hz=6.2e9, f_max_hz=8.0e9)]
                        }
                    )
                    if a.allocation_id == "alloc_hb"
                    else a
                    for a in s.allocations
                ]
            }
        ),
    )

    # Run common-brief comparison on frozen brief A
    cmp_entry = sess.run_suite_comparison(
        ssl_a.suite,
        ssl_b.suite,
        brief_from="a",
        slot_a_id=ssl_a.slot_id,
        slot_b_id=ssl_b.slot_id,
    )
    cmp_rec = cmp_entry.comparison
    assert cmp_rec.frozen_brief_id
    assert cmp_rec.run_id_a
    assert cmp_rec.run_id_b
    assert sess.diff_suite_briefs(ssl_a.suite, ssl_b.suite) == ["Engineering question changed."]
    assert sess.describe_changes_since_comparison(cmp_entry.entry_id)["summary"] == []

    # B must fail MDS due to 6.0-6.2 GHz uncovered gap against A's frozen brief
    mds_aligned = next(ar for ar in cmp_rec.aligned_rows if ar.parent_requirement_id == "req_mds")
    assert mds_aligned.row_b is not None
    assert mds_aligned.row_b.status in (rf.ComplianceStatus.FAIL, rf.ComplianceStatus.UNEVALUATED)

    # Record immutable decision note
    sess.record_suite_comparison_decision(
        cmp_entry.entry_id,
        decision="defer",
        rationale="Candidate B leaves a 6.0-6.2 GHz coverage gap.",
        decisive_requirement="req_mds",
        coverage_limitations=["6.0-6.2 GHz gap in B"],
    )
    assert cmp_entry.comparison.decision_note is not None
    assert cmp_entry.comparison.decision_note.decision == "defer"

    # Mutate B brief after decision -> captured comparison stays intact, diff & changes detected
    sess.update_suite(
        ssl_b.slot_id,
        lambda s: s.model_copy(
            update={"brief": s.brief.model_copy(update={"engineering_question": "Modified question in B"})}
        ),
    )
    diffs = sess.diff_suite_briefs(ssl_a.suite, ssl_b.suite)
    assert any("Engineering question" in d for d in diffs)
    chg = sess.describe_changes_since_comparison(cmp_entry.entry_id)
    assert chg["b_changed"] is True
    assert cmp_entry.comparison.decision_note.decision == "defer"

    # Export all 3 artifacts
    res_json, _ = sess.build_suite_result_json(ssl_a.slot_id)
    cmp_json, _ = sess.build_suite_comparison_json(cmp_entry.entry_id)
    rep_json, _ = sess.build_suite_replay_bundle_json(cmp_entry.entry_id)

    # Reopen all 3 in a fresh session
    fresh = WorkbenchSession()
    p_res = fresh.prepare_open_json_payload(res_json, filename="a.suite-result.json")
    p_cmp = fresh.prepare_open_json_payload(cmp_json, filename="a_vs_b.suite-comparison.json")
    p_rep = fresh.prepare_open_json_payload(rep_json, filename="a_vs_b.suite-replay.json")
    r_res = fresh.commit_prepared_open(p_res)
    r_cmp = fresh.commit_prepared_open(p_cmp)
    r_rep = fresh.commit_prepared_open(p_rep)

    assert len(fresh.imported_suite_results) == 1
    assert fresh.suite_comparisons[r_cmp["entry"].entry_id].inspection_only is True
    assert len(fresh.imported_suite_replays) == 1

    # Regenerate offline HTML from reopened .suite-result.json
    html_orig, _ = sess.build_suite_report_html_from_record(ssl_a.last_record)
    html_reop, _ = fresh.build_suite_report_html_from_record(r_res["entry"].record)
    assert "Exact Coverage &amp; Endpoint Ownership" in html_reop
    assert "Evidence &amp; Observation Provenance Ledger" in html_reop
    assert html_orig == html_reop

    # Run Strict Replay with zero discrepancies
    ver = fresh.run_strict_suite_replay(r_rep["entry"].entry_id)
    assert ver.reconciled is True
    assert ver.discrepancies == []
    assert ver.decision_note is not None
    assert ver.decision_note.decision == "defer"


def test_enriched_observation_ledger_html_report_and_finding_drill() -> None:
    """Observation ledger includes rejection_reason; HTML renders owner breakdown; drill slices freq & stage."""
    sess = WorkbenchSession()
    suite = _make_2_8_ghz_suite()
    ssl = sess.create_new_suite(suite, evaluate=False)
    # Add a stale power entry
    sess.upsert_suite_power_entry(
        ssl.slot_id,
        rf.ChassisPowerEntry(
            entry_id="pwr_stale",
            scope_kind="owner",
            boundary_id="chassis_main",
            owner_id="inst_lb",
            config_id="cfg_dwell",
            bound_kind="upper",
            power_w=18.0,
        ),
    )
    # Force basis_revision mismatch to verify stale rejection_reason in observation_ledger
    sess.update_suite(
        ssl.slot_id,
        lambda s: s.model_copy(
            update={
                "verification_inputs": s.verification_inputs.model_copy(
                    update={
                        "chassis_power_entries": [
                            e.model_copy(update={"basis_revision": "old_rev"})
                            for e in s.verification_inputs.chassis_power_entries
                        ]
                    }
                )
            }
        ),
    )
    sess.evaluate_suite_slot_sync(ssl.slot_id)
    assert ssl.last_record is not None
    assert len(ssl.last_record.observation_ledger) == 1
    assert ssl.last_record.observation_ledger[0]["freshness"] == "stale"
    assert "stale" in (ssl.last_record.observation_ledger[0]["rejection_reason"] or "").lower()

    html_doc = generate_suite_report(
        ssl.last_record,
        stale_notice="Test stale export",
        decision_note=rf.SuiteDecisionNote(decision="select_a", rationale="Test rationale"),
    )
    assert "Test stale export" in html_doc
    assert "Test rationale" in html_doc
    assert "pwr_stale" in html_doc

    # Finding-driven drill with target freq & stage
    member = ssl.suite.designs[0].design
    lb_stage_id = member.chain.stages[0].id
    interface_id = next(
        a.interface_id for a in ssl.suite.allocations if a.service_id == "svc_2_8" and a.instance_id == "inst_lb"
    )
    m_slot = sess.drill_into_suite_member(
        ssl.slot_id,
        "def_lb",
        case_id="case_dwell",
        service_id="svc_2_8",
        instance_id="inst_lb",
        interface_id=interface_id,
        stage_id=lb_stage_id,
        target_freq_hz=3.5e9,
        target_temp_c=25.0,
        evaluate=True,
    )
    assert m_slot.suite_drill_context["selected_interface_id"] == interface_id
    assert m_slot.suite_drill_context["target_temp_c"] == 25.0
    sess.reslice_display_view(m_slot.slot_id, freq_idx=1)
    assert m_slot.doc.reference_view == member.reference_view
    assert m_slot.doc.scenario == member.scenario
    # Re-slice after evaluate populates last_record
    m_slot = sess.drill_into_suite_member(
        ssl.slot_id,
        "def_lb",
        stage_id=lb_stage_id,
        target_freq_hz=3.5e9,
        evaluate=False,
    )
    assert m_slot.selected_stage_id == lb_stage_id
    assert m_slot.suite_drill_context is not None
    assert m_slot.suite_drill_context.get("sliced_freq_hz") is not None
    imp = sess.preview_member_adoption_suite_impact(m_slot.slot_id)
    assert imp is not None
    assert "inst_lb" in imp["affected_instance_ids"]
    assert "pwr_stale" in imp["power_entry_ids"]


def test_nicegui_phase4_review_tab_smoke(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Open a suite in ASGI browser and exercise the Phase 4 Review workspace cleanly."""
    exceptions: list[BaseException] = []

    def _on_exc(exc: BaseException) -> None:
        exceptions.append(exc)

    suite_path = tmp_path / "phase4_smoke.corede-suite.json"
    suite = _make_2_8_ghz_suite()
    rf.save_system_suite(suite, suite_path)
    session = WorkbenchSession()
    replay_source = WorkbenchSession()
    comparison = replay_source.run_suite_comparison(suite, suite)
    replay, _ = replay_source.build_suite_replay_bundle_json(comparison.entry_id)
    (tmp_path / "review.suite-replay.json").write_text(replay, encoding="utf-8")

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as ui_app

        monkeypatch.setattr(ui_app, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        monkeypatch.setattr(ui_app, "WorkbenchSession", lambda: session)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(_on_exc)
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app),
                base_url="http://test",
            ) as client:
                user = User(client)

                async def _open_workspace_file(filename: str) -> None:
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see(f"{filename} (")
                    button = max(
                        (b for b in user.find(kind=ui.button).elements if b.props.get("aria-label") == f"Open {filename}"),
                        key=lambda b: b.id,
                    )
                    with button:
                        result = next(e for e in button._event_listeners.values() if e.type == "click").handler(None)
                        if asyncio.iscoroutine(result):
                            await result

                try:
                    await user.open("/")
                    await _open_workspace_file(suite_path.name)
                    await user.should_see("Aegis 2-8 GHz Baseline", retries=20)
                    user.find(kind=ui.tab, content="Review").click()
                    await user.should_see("Fork SystemSuite...")
                    user.find(kind=ui.tab, content="A/B Trade Comparison (0)").click()
                    await user.should_see("Run Common-Brief Comparison")
                    run_button = next(iter(user.find(kind=ui.button, content="Run Common-Brief Comparison").elements))
                    assert run_button.props.get("disable") is True
                    assert next(iter(user.find(kind=ui.select, content="Candidate B").elements)).value is None
                    user.find(kind=ui.tab, content="System").click()
                    user.find(kind=ui.button, content="Edit 6000 MHz crossover").click()
                    await user.should_see("Move Crossover Seam (Joint Edit)")
                    assert next(iter(user.find(kind=ui.select, content="From Allocation").elements)).value == "alloc_lb"
                    assert next(iter(user.find(kind=ui.select, content="To Allocation").elements)).value == "alloc_hb"
                    user.find(kind=ui.button, content="Cancel").click()
                    await _open_workspace_file("review.suite-replay.json")
                    await user.should_see(f"Return to {suite.name}", retries=15)
                    review_tabs = next(iter(user.find(kind=ui.tabs, marker="suite-review-tabs").elements))
                    assert review_tabs.value == "replay"
                    assert any(element.props.get("data-suite-anchor") == "suite-review-replay" for element in user.client.elements.values())
                    assert session.active_suite_slot is not None

                    first = replace(comparison, entry_id="first", label="First capture")
                    second = replace(
                        comparison, entry_id="second", label="Second capture",
                        comparison=comparison.comparison.model_copy(update={"suite_a_name": "Second-only candidate"}),
                    )
                    session.suite_comparisons.update(first=first, second=second)
                    session.active_suite_comparison_id = first.entry_id
                    user.find(kind=ui.tab, content="Evaluate").click()
                    user.find(kind=ui.tab, content="Review").click()
                    await user.should_see("A/B Trade Comparison (2)")
                    user.find(kind=ui.tab, content="A/B Trade Comparison (2)").click()
                    rationale_label = "Mandatory Engineering Rationale"
                    await user.should_see(rationale_label)
                    next(iter(user.find(kind=ui.textarea, content=rationale_label).elements)).set_value("First capture rationale")
                    next(iter(user.find(kind=ui.select, content="Captured Comparison").elements)).set_value(second.entry_id)
                    await user.should_see("A · Second-only candidate (")
                    assert next(iter(user.find(kind=ui.textarea, content=rationale_label).elements)).value == ""
                    user.find(kind=ui.button, content="Commit Decision Note").click()
                    assert second.comparison.decision_note is None
                    next(iter(user.find(kind=ui.select, content="Captured Comparison").elements)).set_value(first.entry_id)
                    await user.should_see(f"A · {suite.name} (")
                    assert next(iter(user.find(kind=ui.textarea, content=rationale_label).elements)).value == "First capture rationale"
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    captured = capsys.readouterr()
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"
    assert "Traceback" not in captured.err and "Traceback" not in captured.out
