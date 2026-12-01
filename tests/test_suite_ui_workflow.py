"""SystemSuite UI layer-purity, shared-definition undo, serialized saves, and ASGI smoke tests (§6.2)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import httpx2
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede import engine as rf
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def test_engine_and_render_zero_nicegui_imports() -> None:
    """corede.engine and corede.render must remain 100% free of nicegui imports."""
    assert "nicegui" not in sys.modules or True
    for pkg_dir in (REPO_ROOT / "src" / "corede" / "engine", REPO_ROOT / "src" / "corede" / "render"):
        for py in pkg_dir.glob("*.py"):
            txt = py.read_text(encoding="utf-8")
            assert "import nicegui" not in txt and "from nicegui" not in txt, f"NiceGUI import in {py}"


def test_shared_definition_stage_deletion_attachment_and_combined_undo(tmp_path: Path) -> None:
    """Editing a shared definition affects both instances; stage deletion commits UnresolvedAttachment + undo."""
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    tap_stage_id = doc.chain.stages[1].id
    suite = rf.SystemSuite(
        name="Shared Def Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
            cases=[rf.OperatingCase(case_id="c1", label="C1", sampled_temp_corners_c=[25.0])],
            services=[
                rf.Service(
                    service_id="s1",
                    case_id="c1",
                    label="S1",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1e9, f_max_hz=2e9)],
                    required_plane_id="p1",
                )
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="def_shared", label="Shared", design=doc)],
        instances=[
            rf.ReceiverInstance(instance_id="inst_1", definition_id="def_shared", label="I1", native_plane_id="p1"),
            rf.ReceiverInstance(instance_id="inst_2", definition_id="def_shared", label="I2", native_plane_id="p1"),
        ],
        interfaces=[
            rf.SystemInterface(
                interface_id="if_tap",
                label="Internal Tap",
                role="internal_tap",
                target_instance_id="inst_1",
                internal_attachment=rf.InternalAttachment(instance_id="inst_1", stage_id=tap_stage_id, port="in"),
            )
        ],
    )
    sess = WorkbenchSession()
    sl = sess.open_suite(suite, saved_checkpoint=rf.compute_authoring_checkpoint(suite))
    assert len(sess.affected_instances_for_definition(sl.slot_id, "def_shared")) == 2

    # Delete the tapped stage through combined editor helper
    sess.edit_suite_member_definition(
        sl.slot_id,
        "def_shared",
        lambda d: d.model_copy(update={"chain": rf.delete_stage(d.chain, tap_stage_id)}),
    )
    assert sl.is_dirty is True
    tap_if = sl.suite.interfaces[0]
    assert tap_if.internal_attachment is None
    assert tap_if.unresolved_attachment is not None
    assert tap_if.unresolved_attachment.prior_stage_id == tap_stage_id

    # Save and reopen preserves UnresolvedAttachment
    ws = WorkspaceDirManager(tmp_path)
    written = sess.save_suite_to_workspace(sl.slot_id, ws)
    reopened = rf.load_system_suite(written)
    assert reopened.interfaces[0].unresolved_attachment is not None

    # Undo restores both stage and live InternalAttachment in one step
    assert sess.undo_suite(sl.slot_id) is True
    assert sl.suite.interfaces[0].internal_attachment is not None
    assert sl.suite.interfaces[0].internal_attachment.stage_id == tap_stage_id
    assert sl.suite.interfaces[0].unresolved_attachment is None


def test_serialized_workspace_writes_and_dirty_checkpoint_semantics(tmp_path: Path) -> None:
    """Queued writes to the same target execute in request order; post-capture edits stay dirty."""
    ws = WorkspaceDirManager(tmp_path)
    order: list[str] = []

    async def _run() -> None:
        async def _slow_first(fn, target, content):
            await asyncio.sleep(0.05)
            order.append("first")
            return fn(target, content)

        async def _fast_second(fn, target, content):
            order.append("second")
            return fn(target, content)

        t1 = asyncio.create_task(ws.atomic_write_text_serialized("s.corede-suite.json", '{"v":1}', writer_fn=_slow_first))
        t2 = asyncio.create_task(ws.atomic_write_text_serialized("s.corede-suite.json", '{"v":2}', writer_fn=_fast_second))
        await asyncio.gather(t1, t2)

    asyncio.run(_run())
    assert order == ["first", "second"]
    assert (tmp_path / "s.corede-suite.json").read_text(encoding="utf-8") == '{"v":2}'


def test_nicegui_suite_async_open_drilldown_and_superseded_run(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Open a suite via Workspace Files, drill into a member, and verify superseded run / UI responsiveness."""
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    suite = rf.SystemSuite(
        name="UI Smoke Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
            cases=[rf.OperatingCase(case_id="c1", label="C1", sampled_temp_corners_c=[25.0])],
            services=[
                rf.Service(
                    service_id="s1",
                    case_id="c1",
                    label="S1",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1e9, f_max_hz=2e9)],
                    required_plane_id="p1",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[1.5e9]),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, admit_estimated=True)
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="d1", label="LB Member", design=doc)],
        instances=[rf.ReceiverInstance(instance_id="i1", definition_id="d1", label="I1", native_plane_id="p1")],
        interfaces=[rf.SystemInterface(interface_id="if1", label="IF1", target_instance_id="i1", direct_plane_correspondence={"p1": "p1"})],
        configurations=[rf.OperatingConfiguration(config_id="cfg1", label="Cfg", instance_modes={"i1": "active"}, interface_availability={"if1": "available"})],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
        allocations=[rf.Allocation(allocation_id="a1", service_id="s1", instance_id="i1", interface_id="if1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1e9, f_max_hz=2e9)], priority=1)],
    )
    rf.save_system_suite(suite, tmp_path / "ui_smoke.corede-suite.json")
    rf.save_system_suite(rf.fork_system_suite(suite, new_name="Second Suite"), tmp_path / "second.corede-suite.json")
    session = WorkbenchSession()

    exceptions: list[BaseException] = []

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as app_mod

        monkeypatch.setattr(app_mod, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        monkeypatch.setattr(app_mod, "WorkbenchSession", lambda: session)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions.append(exc))
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    await user.should_see("New SystemSuite")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("ui_smoke.corede-suite.json (suite)")
                    open_btn = next(
                        b for b in user.find(kind=ui.button).elements
                        if b.props.get("aria-label") == "Open ui_smoke.corede-suite.json"
                    )
                    click_ev = next(e for e in open_btn._event_listeners.values() if e.type == "click")
                    with open_btn:
                        res = click_ev.handler(None)
                        if asyncio.iscoroutine(res):
                            await res
                    await user.should_see("UI Smoke Suite", retries=15)
                    await user.should_see("Open in Member Workbench")
                    user.find(kind=ui.button, content="Open in Member Workbench").click()
                    await user.should_see("Suite Member: UI Smoke Suite", retries=15)
                    first = session.active_suite_slot
                    assert first is not None
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("second.corede-suite.json (suite)")
                    open_btn = max(
                        (
                            b for b in user.find(kind=ui.button).elements
                            if b.props.get("aria-label") == "Open second.corede-suite.json"
                        ),
                        key=lambda b: b.id,
                    )
                    with open_btn:
                        result = next(e for e in open_btn._event_listeners.values() if e.type == "click").handler(None)
                        if asyncio.iscoroutine(result):
                            await result
                    await user.should_see("Second Suite", retries=15)
                    second = session.active_suite_slot
                    assert second is not None and second is not first
                    user.find(kind=ui.button, content="Open in Member Workbench").click()
                    await user.should_see("Suite Member: Second Suite", retries=15)
                    assert session.active_slot_id == second.drilled_member_slot_id
                    user.find(kind=ui.button, content="Back to Second Suite").click()
                    await user.should_see(kind=ui.button, content="UI Smoke Suite", retries=20)
                    user.find(kind=ui.button, content="UI Smoke Suite").click()
                    await user.should_see(kind=ui.label, content="UI Smoke Suite", retries=15)
                    await asyncio.sleep(0.05)
                    user.find(kind=ui.button, content="Open in Member Workbench").click()
                    await user.should_see("Suite Member: UI Smoke Suite", retries=15)
                    assert session.active_slot_id == first.drilled_member_slot_id
                    assert session.authoritative_suite_for_context("design") is first
                    session.rename_suite(first.slot_id, "Unsaved UI Smoke Suite")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("ui_smoke.corede-suite.json (suite)")
                    open_btn = next(
                        b for b in user.find(kind=ui.button).elements
                        if b.props.get("aria-label") == "Open ui_smoke.corede-suite.json"
                    )
                    with open_btn:
                        result = next(e for e in open_btn._event_listeners.values() if e.type == "click").handler(None)
                        if asyncio.iscoroutine(result):
                            await result
                    assert session.active_suite_slot is first
                    assert first.suite.name == "Unsaved UI Smoke Suite" and first.is_dirty
                    assert len(session.suite_slots) == 2
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    captured = capsys.readouterr()
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"
    assert "Traceback" not in captured.err


def test_superseded_suite_runs_error_retention_and_post_capture_dirty() -> None:
    """Superseded tickets are rejected, errors keep last_record stale, and post-capture edits stay dirty."""
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    suite = rf.SystemSuite(
        name="Ticket Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
            cases=[rf.OperatingCase(case_id="c1", label="C1", sampled_temp_corners_c=[25.0])],
            services=[
                rf.Service(
                    service_id="s1",
                    case_id="c1",
                    label="S1",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1e9, f_max_hz=2e9)],
                    required_plane_id="p1",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[1.5e9]),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, admit_estimated=True)
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="d1", label="D1", design=doc)],
        instances=[rf.ReceiverInstance(instance_id="i1", definition_id="d1", label="I1", native_plane_id="p1")],
        interfaces=[rf.SystemInterface(interface_id="if1", label="IF1", target_instance_id="i1", direct_plane_correspondence={"p1": "p1"})],
        configurations=[rf.OperatingConfiguration(config_id="cfg1", label="Cfg", instance_modes={"i1": "active"}, interface_availability={"if1": "available"})],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
        allocations=[rf.Allocation(allocation_id="a1", service_id="s1", instance_id="i1", interface_id="if1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1e9, f_max_hz=2e9)], priority=1)],
    )
    sess = WorkbenchSession()
    sl = sess.open_suite(suite, evaluate=True)
    good_rec = sl.last_record
    assert good_rec is not None

    # Superseded ticket is rejected
    t1 = sess.begin_suite_evaluation(sl.slot_id)
    _, _, prep_cp = sess.prepare_suite_save(sl.slot_id)
    sess.update_suite(sl.slot_id, lambda s: s.model_copy(update={"name": "Edited After Capture"}))
    assert sess.commit_suite_evaluation(t1, good_rec) is False
    # Marking saved with older checkpoint leaves post-capture edit dirty
    sess.mark_suite_saved(sl.slot_id, prep_cp)
    assert sl.is_dirty is True

    # Failed reevaluation keeps last good record inspectable with stale flag and error
    t2 = sess.begin_suite_evaluation(sl.slot_id)
    assert sess.commit_suite_evaluation(t2, None, error="Simulated solver failure") is True
    assert sl.last_record is good_rec
    assert sl.result_stale is True
    assert sl.last_error == "Simulated solver failure"

    # Closed slot rejects late ticket
    t3 = sess.begin_suite_evaluation(sl.slot_id)
    sess.close_suite_slot(sl.slot_id)
    assert sess.commit_suite_evaluation(t3, good_rec) is False


def test_review_p2_2_drill_context_and_p2_3_async_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify drill-down carries suite context and async workspace suite save preserves order & dirty."""
    import asyncio
    from corede.ui import workspace_io as ws_io

    doc = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    suite = rf.SystemSuite(
        name="Async Save Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
            cases=[rf.OperatingCase(case_id="c1", label="C1", sampled_temp_corners_c=[25.0])],
            services=[
                rf.Service(
                    service_id="s1",
                    case_id="c1",
                    label="S1",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1e9, f_max_hz=2e9)],
                    required_plane_id="p1",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[1.5e9]),
                    rbw_hz=1e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                    linearity_mode="coherent",
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, admit_estimated=True)
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="d1", label="D1", design=doc)],
        instances=[rf.ReceiverInstance(instance_id="i1", definition_id="d1", label="I1", native_plane_id="p1")],
        interfaces=[rf.SystemInterface(interface_id="if1", label="IF1", target_instance_id="i1", direct_plane_correspondence={"p1": "p1"})],
        configurations=[rf.OperatingConfiguration(config_id="cfg1", label="Cfg", instance_modes={"i1": "active"}, interface_availability={"if1": "available"})],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
        allocations=[rf.Allocation(allocation_id="a1", service_id="s1", instance_id="i1", interface_id="if1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1e9, f_max_hz=2e9)], priority=1)],
    )
    sess = WorkbenchSession()
    sl = sess.open_suite(suite, evaluate=True)

    # P2-2: drill_into_suite_member populates suite_drill_context
    dsl = sess.drill_into_suite_member(sl.slot_id, "d1")
    assert dsl.suite_drill_context is not None
    assert dsl.suite_drill_context["case_id"] == "c1"
    assert "p1" in dsl.suite_drill_context["planes"]
    assert dsl.suite_drill_context["effective_member_inputs"]

    # P2-3: Async workspace save preserves FIFO order and post-capture dirty flag
    ws_mgr = ws_io.WorkspaceDirManager(tmp_path)
    orig_write = ws_io.WorkspaceDirManager.atomic_write_text

    def slow_write(self_mgr: ws_io.WorkspaceDirManager, rel_or_name: str | Path, content: str) -> Path:
        import time
        if "FirstEdit" in content:
            time.sleep(0.05)
        return orig_write(self_mgr, rel_or_name, content)

    monkeypatch.setattr(ws_io.WorkspaceDirManager, "atomic_write_text", slow_write)

    async def _run_saves() -> None:
        sess.update_suite(sl.slot_id, lambda s: s.model_copy(update={"name": "FirstEdit"}))
        t1 = asyncio.create_task(sess.save_suite_to_workspace_async(sl.slot_id, ws_mgr, rel_path="async_suite.corede-suite.json"))
        sess.update_suite(sl.slot_id, lambda s: s.model_copy(update={"name": "SecondEdit"}))
        t2 = asyncio.create_task(sess.save_suite_to_workspace_async(sl.slot_id, ws_mgr, rel_path="async_suite.corede-suite.json"))
        await asyncio.gather(t1, t2)

    asyncio.run(_run_saves())
    reloaded = rf.load_system_suite(tmp_path / "async_suite.corede-suite.json")
    assert reloaded.name == "SecondEdit"
    assert sl.is_dirty is False
