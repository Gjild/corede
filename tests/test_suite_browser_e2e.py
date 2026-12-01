"""Browser-callback E2E acceptance tests for BR-01 through BR-07 (NiceGUI User + ASGI).

Exercises real NiceGUI dialogs, form serialization, wizard error recovery,
evidence admission gates, post-wizard System authoring, spec clause import,
and zero-server-exception assertions.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx2
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User
import pytest

import corede.engine as rf
from corede.designs.presets.sub6_baseline import get_presets
from corede.render import generate_suite_report
from corede.ui.form_parsing import (
    parse_optional_float,
    parse_required_float,
    parse_required_int,
    parse_temp_corners,
    validate_freq_interval_mhz,
)
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager


def _make_br_fixture_suite(*, simultaneous: bool = False) -> rf.SystemSuite:
    presets = get_presets()
    ch, spec, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    doc_a = rf.DesignDocument(
        name="Receiver A",
        chain=ch.model_copy(deep=True),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=2.0e9, f_max_hz=4.0e9, rbw_hz=1e3, rtbw_hz=20e6, snr_min_db=10.0),
    )
    doc_b = rf.DesignDocument(
        name="Receiver B",
        chain=ch.model_copy(deep=True),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=4.0e9, f_max_hz=6.0e9, rbw_hz=1e3, rtbw_hz=20e6, snr_min_db=10.0),
    )
    cases = [
        rf.OperatingCase(
            case_id="c_main",
            label="Steady Dwell",
            role="required",
            acquisition_mode="separate_dwells",
            sampled_temp_corners_c=[25.0],
            conditions=[rf.OperatingCondition(condition_id="cond_nom", label="Nominal", temp_c=25.0)],
        )
    ]
    services = [
        rf.Service(
            service_id="svc_main",
            case_id="c_main",
            label="Main 2-4 GHz",
            required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=4.0e9)],
            required_plane_id="p_ant",
            sample_grid=rf.SampleGridSpec(ranges=[rf.FreqGridRange(f_min_hz=2.0e9, f_max_hz=4.0e9, n_points=5)]),
            window_spec=rf.WindowSpec(
                occupied_width_hz=20.0e6,
                acceptance_criterion="centered_flatness",
                required_condition_ids=["cond_nom"],
            ),
            rbw_hz=1e3,
            rtbw_hz=20e6,
            ref_snr_db=10.0,
        )
    ]
    allocs = [
        rf.Allocation(
            allocation_id="al_a",
            service_id="svc_main",
            instance_id="inst_a",
            interface_id="if_a",
            eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=4.0e9)],
            priority=1,
        )
    ]
    assigns = [rf.CaseAssignment(case_id="c_main", config_id="cfg_1")]
    if simultaneous:
        cases.append(
            rf.OperatingCase(
                case_id="c_sim",
                label="Simultaneous",
                role="required",
                acquisition_mode="simultaneous_independent",
                sampled_temp_corners_c=[25.0],
                conditions=[rf.OperatingCondition(condition_id="cond_sim", label="Sim Dwell", temp_c=25.0)],
            )
        )
        services.extend(
            [
                rf.Service(
                    service_id="svc_sim_a",
                    case_id="c_sim",
                    label="Sim A",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=3.0e9)],
                    required_plane_id="p_ant",
                    joint_acquisition_condition_ids=["cond_sim"],
                ),
                rf.Service(
                    service_id="svc_sim_b",
                    case_id="c_sim",
                    label="Sim B",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=4.0e9, f_max_hz=5.0e9)],
                    required_plane_id="p_ant",
                    joint_acquisition_condition_ids=["cond_sim"],
                ),
            ]
        )
        allocs.extend(
            [
                rf.Allocation(
                    allocation_id="al_sim_a",
                    service_id="svc_sim_a",
                    instance_id="inst_a",
                    interface_id="if_a",
                    eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=3.0e9)],
                    priority=1,
                ),
                rf.Allocation(
                    allocation_id="al_sim_b",
                    service_id="svc_sim_b",
                    instance_id="inst_b",
                    interface_id="if_b",
                    eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=4.0e9, f_max_hz=5.0e9)],
                    priority=1,
                ),
            ]
        )
        assigns.append(rf.CaseAssignment(case_id="c_sim", config_id="cfg_1"))

    return rf.SystemSuite(
        name="BR Acceptance Suite",
        brief=rf.SuiteBrief(
            engineering_question="Verify browser authoring and evidence admission.",
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="b_chassis", label="Main Chassis"),
            cases=cases,
            services=services,
            requirements=[
                rf.ChassisPowerRequirement(
                    requirement_id="req_pwr",
                    label="Chassis <= 25 W",
                    boundary_id="b_chassis",
                    max_power_w=25.0,
                    case_condition_scopes={"c_main": ["cond_nom"]},
                )
            ],
        ),
        designs=[
            rf.ReceiverDefinition(definition_id="def_a", label="Rx A", design=doc_a),
            rf.ReceiverDefinition(definition_id="def_b", label="Rx B", design=doc_b),
        ],
        instances=[
            rf.ReceiverInstance(
                instance_id="inst_a",
                definition_id="def_a",
                label="Inst A",
                native_plane_id="p_ant",
                chassis_membership="included",
            ),
            rf.ReceiverInstance(
                instance_id="inst_b",
                definition_id="def_b",
                label="Inst B",
                native_plane_id="p_ant",
                chassis_membership="excluded",
            ),
        ],
        interfaces=[
            rf.SystemInterface(
                interface_id="if_a",
                label="IF A",
                target_instance_id="inst_a",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
            rf.SystemInterface(
                interface_id="if_b",
                label="IF B",
                target_instance_id="inst_b",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg_1",
                label="Steady Config",
                instance_modes={"inst_a": "active", "inst_b": "active"},
                interface_availability={"if_a": "available", "if_b": "available"},
            )
        ],
        case_assignments=assigns,
        allocations=allocs,
    )


def _click_btn(user: User, label: str, *, index: int = -1) -> Any:
    matches = sorted((b for b in user.find(kind=ui.button).elements if b.text == label), key=lambda button: button.id)
    assert matches, f"Button '{label}' not found"
    btn = matches[index]
    with btn:
        next(e for e in btn._event_listeners.values() if e.type == "click").handler(None)
    return btn


def _click_btn_in_row(user: User, row_substring: str, btn_label: str) -> Any:
    def _has_label(el: Any) -> bool:
        if isinstance(el, ui.label) and row_substring in (el.text or ""):
            return True
        return any(_has_label(ch) for ch in getattr(el, "default_slot", None).children) if hasattr(el, "default_slot") else False

    def _find_btn(el: Any) -> Any | None:
        if isinstance(el, ui.button) and el.text == btn_label:
            return el
        if hasattr(el, "default_slot"):
            for ch in el.default_slot.children:
                found = _find_btn(ch)
                if found is not None:
                    return found
        return None

    for row in sorted(user.find(kind=ui.row).elements, key=lambda r: r.id, reverse=True):
        if _has_label(row):
            btn = _find_btn(row)
            if btn is not None:
                with btn:
                    next(e for e in btn._event_listeners.values() if e.type == "click").handler(None)
                return btn
    raise AssertionError(f"Button '{btn_label}' not found in row matching '{row_substring}'")


def test_br05_strict_form_parsing_invariants() -> None:
    """BR-05: 0 is preserved, blank is None, non-integer priority and reversed intervals are rejected."""
    assert parse_optional_float(0, "SNR") == (0.0, None)
    assert parse_optional_float("", "SNR") == (None, None)
    assert parse_required_float(0.0, "SNR") == (0.0, None)
    assert parse_required_int(0, "Priority") == (0, None)
    assert parse_required_int(-3, "Priority") == (-3, None)
    assert parse_required_int(1.5, "Priority")[1] is not None
    assert parse_required_int("1.5", "Priority")[1] is not None
    assert validate_freq_interval_mhz(6000.0, 5000.0, "Band")[1] is not None
    assert validate_freq_interval_mhz(6000.0, 6000.0, "Band")[1] is not None
    assert validate_freq_interval_mhz(6000.0, 6000.5, "Band") == ((6000.0, 6000.5), None)
    assert parse_temp_corners("-40, 0, 85") == ([-40.0, 0.0, 85.0], None)


def test_br01_evidence_defaults_leave_requirements_open_and_require_explicit_revalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BR-01: Untouched Power/Window/Joint dialogs save incomplete drafts and keep checks UNEVALUATED."""
    suite = _make_br_fixture_suite(simultaneous=True)
    suite_path = tmp_path / "br01_control.corede-suite.json"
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
                    await user.should_see("br01_control.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await asyncio.sleep(0.1)

                    ssl = sess.active_suite_slot
                    assert ssl is not None

                    # 1. Power Entry untouched -> must NOT pass!
                    _click_btn(user, "Add Power Entry")
                    await user.should_see("Save Power Entry", retries=10)
                    _click_btn(user, "Save Power Entry")
                    await asyncio.sleep(0.25)
                    assert len(ssl.suite.verification_inputs.chassis_power_entries) == 1
                    pe0 = ssl.suite.verification_inputs.chassis_power_entries[0]
                    assert pe0.bound_kind == "unasserted"
                    assert pe0.basis_revision is None
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert ssl.last_record is not None
                    assert next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status == rf.ComplianceStatus.UNEVALUATED
                    assert any(o["id"] == pe0.entry_id and o["freshness"] == "incomplete" for o in ssl.last_record.observation_ledger)

                    # 2. Window Observation untouched -> must remain UNEVALUATED
                    _click_btn(user, "Add Window Observation")
                    await user.should_see("Save Observation", retries=10)
                    _click_btn(user, "Save Observation")
                    await asyncio.sleep(0.25)
                    assert len(ssl.suite.verification_inputs.window_observations) == 1
                    wo0 = ssl.suite.verification_inputs.window_observations[0]
                    assert wo0.basis_revision is None
                    with pytest.raises(ValueError, match="connected to the selected receiver"):
                        sess.upsert_suite_window_observation(ssl.slot_id, wo0.model_copy(update={"instance_id": "inst_b"}))
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert next(r for r in ssl.last_record.governing_rows if r.method == "instantaneous_window").status == rf.ComplianceStatus.UNEVALUATED

                    # 3. Joint Declaration opens explicit dialog; untouched -> must remain UNEVALUATED
                    _click_btn(user, "Add Joint Declaration")
                    await user.should_see("Save Joint Declaration", retries=10)
                    _click_btn(user, "Save Joint Declaration")
                    await asyncio.sleep(0.25)
                    assert len(ssl.suite.verification_inputs.joint_acquisition_declarations) == 1
                    jd0 = ssl.suite.verification_inputs.joint_acquisition_declarations[0]
                    assert jd0.outcome == "unasserted"
                    assert jd0.basis_revision is None
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert next(r for r in ssl.last_record.governing_rows if r.method == "joint_acquisition").status == rf.ComplianceStatus.UNEVALUATED

                    # 4. Author explicit complete power bound -> PASS, then mutate hardware -> Stale -> explicit Revalidation
                    sess.upsert_suite_power_entry(
                        ssl.slot_id,
                        rf.ChassisPowerEntry(
                            entry_id=pe0.entry_id,
                            scope_kind="owner",
                            boundary_id="b_chassis",
                            owner_id="inst_a",
                            config_id="cfg_1",
                            condition_ids=["cond_nom"],
                            bound_kind="upper",
                            power_w=20.0,
                            origin="measured",
                            source_ref="Lab Log #42",
                        ),
                        auto_compute_basis=True,
                    )
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status == rf.ComplianceStatus.PASS

                    # Mutate def_a hardware -> power entry becomes Stale
                    m_a = sess.drill_into_suite_member(ssl.slot_id, "def_a", evaluate=False)
                    lna = next(s for s in m_a.doc.chain.stages if isinstance(s, rf.LNA))
                    sess.update_stage_scalar_datasheet(m_a.slot_id, lna.id, {"nf_db": float(lna.nf_db) + 0.2})
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status == rf.ComplianceStatus.UNEVALUATED
                    user.find(kind=ui.tab, content="System").click()
                    await asyncio.sleep(0.05)
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("Revalidate", retries=15)
                    _click_btn(user, "Revalidate")
                    await user.should_see("Confirm Revalidation", retries=10)
                    # Empty note must be rejected
                    _click_btn(user, "Confirm Revalidation")
                    await user.should_see("An explicit applicability justification is required", retries=10)
                    # Provide justification
                    ta = next(t for t in user.find(kind=ui.textarea).elements if "Applicability Justification" in (t.props.get("label") or ""))
                    ta.set_value("LNA bias unchanged; measured 20.0 W still applies.")
                    _click_btn(user, "Confirm Revalidation")
                    await asyncio.sleep(0.25)
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status == rf.ComplianceStatus.PASS
                    ledger_pe = next(o for o in ssl.last_record.observation_ledger if o["id"] == pe0.entry_id)
                    assert ledger_pe["revalidation_note"] == "LNA bias unchanged; measured 20.0 W still applies."
                    html_out = generate_suite_report(ssl.last_record)
                    assert "LNA bias unchanged; measured 20.0 W still applies." in html_out
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"


def test_br02_br05_br06_wizard_presets_zero_values_validation_and_missing_asset_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BR-02/05/06: Wizard Add Preset, Ref SNR=0, missing-asset definition_id alignment, and New Receiver starter."""
    # Create a design referencing a missing relative .s2p file
    presets = get_presets()
    ch, spec, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    missing_s2p_ch = ch.model_copy(
        update={
            "stages": [
                s.model_copy(update={"s2p_path": "missing_lna_measurement.s2p"}) if idx == 0 else s
                for idx, s in enumerate(ch.stages)
            ]
        }
    )
    missing_doc = rf.DesignDocument(
        name="Rx Missing Asset",
        chain=missing_s2p_ch,
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=2.0e9, f_max_hz=4.0e9),
    )
    missing_json_p = tmp_path / "rx_missing.corede.json"
    rf.save_design_document(missing_doc, missing_json_p)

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
                    _click_btn(user, "New SystemSuite")
                    await user.should_see("New SystemSuite — Project Setup Wizard", retries=10)
                    _click_btn(user, "Next")
                    await user.should_see("Ref SNR (dB)", retries=10)

                    # Set Ref SNR = 0 and reversed band f_min=6000, f_max=5000
                    nums = user.find(kind=ui.number).elements
                    snr_num = next(n for n in nums if n.props.get("label") == "Ref SNR (dB)")
                    fmin_num = next(n for n in nums if n.props.get("label") == "f_min (MHz)")
                    fmax_num = next(n for n in nums if n.props.get("label") == "f_max (MHz)")
                    snr_num.set_value(0)
                    fmin_num.set_value(6000)
                    fmax_num.set_value(5000)
                    _click_btn(user, "Next")
                    await user.should_see("must be strictly less than", retries=10)

                    # Fix band (re-query elements after _wizard_body.refresh()) and advance to Step 3
                    nums2 = user.find(kind=ui.number).elements
                    next(n for n in nums2 if n.props.get("label") == "f_min (MHz)").set_value(2000)
                    next(n for n in nums2 if n.props.get("label") == "f_max (MHz)").set_value(8000)
                    _click_btn(user, "Next")
                    await user.should_see("Add Preset", retries=10)

                    # BR-02: Add Preset must unpack tuple cleanly
                    _click_btn(user, "Add Preset")
                    await asyncio.sleep(0.1)
                    # BR-06: Add workspace design with missing .s2p -> same definition_id
                    _click_btn(user, "Add from Workspace")
                    await user.should_see("missing asset(s)", retries=10)

                    _click_btn(user, "Next")
                    await user.should_see("Confirm Physical Plane Correspondence", retries=10)
                    # Set priority 0 and -1, fractional seam 6000.5
                    s4_nums = user.find(kind=ui.number).elements
                    pri_nums = [n for n in s4_nums if n.props.get("label") == "Priority"]
                    pri_nums[0].set_value(0)
                    pri_nums[1].set_value(-1)
                    seam_num = next(n for n in s4_nums if n.props.get("label") == "Seam (MHz)")
                    seam_num.set_value(6000.5)

                    _click_btn(user, "Create Draft Now")
                    await asyncio.sleep(0.25)

                    ssl = sess.active_suite_slot
                    assert ssl is not None
                    assert ssl.suite.brief.services[0].ref_snr_db == 0.0
                    required_plane = ssl.suite.brief.services[0].required_plane_id
                    native_planes = {instance.native_plane_id for instance in ssl.suite.instances}
                    assert len(native_planes) == 2 and required_plane not in native_planes
                    assert sorted(a.priority for a in ssl.suite.allocations) == [-1, 0]
                    assert ssl.suite.handoffs[0].seam_freq_hz == 6000.5e6
                    assert len(ssl.suite.unresolved_assets) == 1
                    ua = ssl.suite.unresolved_assets[0]
                    assert ua.definition_id in {d.definition_id for d in ssl.suite.designs}

                    # Save & reopen in fresh session, then attach .s2p to resolve
                    ws = WorkspaceDirManager(tmp_path)
                    saved_p = sess.save_suite_to_workspace(ssl.slot_id, ws)
                    fresh = WorkbenchSession()
                    reopened = fresh.open_suite(rf.load_system_suite(saved_p), evaluate=True)
                    assert len(reopened.suite.unresolved_assets) == 1
                    s2p_bytes = (
                        b"# MHz S MA R 50\n"
                        b"1000 0.1 0 5.0 0 0.01 0 0.1 0\n"
                        b"5000 0.1 0 5.0 0 0.01 0 0.1 0\n"
                    )
                    fresh.attach_asset_to_suite_slot(
                        reopened.slot_id,
                        ua.definition_id,
                        ua.stage_id,
                        ua.field_name,
                        s2p_bytes,
                        "measured_lna.s2p",
                        state_key=ua.state_key,
                        evidence_origin="measured",
                    )
                    assert reopened.suite.unresolved_assets == []

                    # BR-02 & BR-03: Open New Receiver dialog in System -> starter + empty with distinct plane
                    user.find(kind=ui.tab, content="System").click()
                    await user.should_see("New Receiver", retries=10)
                    _click_btn(user, "New Receiver")
                    await user.should_see("Create & Open Receiver", retries=10)
                    # Set distinct native plane & check direct_map
                    np_inp = next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Native Plane ID")
                    np_inp.set_value("p_lna_in")
                    dm_chk = next(c for c in user.find(kind=ui.checkbox).elements if "Confirm direct same-plane correspondence" in (c.text or ""))
                    dm_chk.set_value(True)
                    _click_btn(user, "Create & Open Receiver")
                    await asyncio.sleep(0.5)
                    errs = [l.text for l in user.find(kind=ui.label).elements if "failed" in (l.text or "").lower() or "error" in (l.text or "").lower()]
                    matches_if = [
                        ix
                        for ix in ssl.suite.interfaces
                        if ix.direct_plane_correspondence.get("p_lna_in") == "p_ant"
                    ]
                    assert matches_if, f"errs={errs}, designs={len(ssl.suite.designs)}, Interfaces: {[(x.interface_id, x.direct_plane_correspondence) for x in ssl.suite.interfaces]}"
                    assert matches_if[0].direct_plane_correspondence == {"p_lna_in": "p_ant"}
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"


def test_br03_br04_post_wizard_case_config_route_authoring_and_spec_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BR-03/04: Spec clause preview/verbatim retention, Unassigned case warning, Config/Resource/Route CRUD."""
    suite = _make_br_fixture_suite(simultaneous=False)
    suite_path = tmp_path / "br03_04.corede-suite.json"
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
                    await user.should_see("br03_04.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)

                    ssl = sess.active_suite_slot
                    assert ssl is not None

                    # 1. BR-04: Import spec table -> unconfirmed clauses stay verbatim in unmapped_clauses
                    user.find(kind=ui.tab, content="Brief").click()
                    await user.should_see("Import Spec Table", retries=10)
                    _click_btn(user, "Import Spec Table")
                    await user.should_see("Import Rows", retries=10)
                    _click_btn(user, "Import Rows")
                    await asyncio.sleep(0.2)
                    assert len(ssl.suite.brief.unmapped_clauses) == 2
                    assert any("4 deg max phase continuity at +70 C" in c.raw_text for c in ssl.suite.brief.unmapped_clauses)
                    assert len(ssl.suite.brief.requirements) == 1  # untouched!

                    # Verify Evaluate shows Incomplete Brief Mapping & puts Matrix before Evidence
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("Incomplete Brief Mapping", retries=10)
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert ssl.last_record is not None
                    assert len(ssl.last_record.unmapped_brief_clauses) == 2
                    html_rep = generate_suite_report(ssl.last_record)
                    assert "4 deg max phase continuity at +70 C" in html_rep

                    # Add the second case and service through the post-wizard forms.
                    user.find(kind=ui.tab, content="Brief").click()
                    await user.should_see("Add Case", retries=10)
                    _click_btn(user, "Add Case")
                    await user.should_see("Add Operating Case", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Case ID").set_value("field_case")
                    _click_btn(user, "Add Case")
                    await asyncio.sleep(0.1)
                    assert any(case.case_id == "field_case" for case in ssl.suite.brief.cases)

                    _click_btn(user, "Add Service")
                    await user.should_see("Add Required Service", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Service ID").set_value("field_svc")
                    case_field = max(
                        (field for field in user.find(kind=ui.select).elements
                         if field.props.get("label") == "Case" and "field_case" in field.options),
                        key=lambda field: field.id,
                    )
                    case_field.set_value("field_case")
                    next(i for i in user.find(kind=ui.number).elements if i.props.get("label") == "f_max (MHz)").set_value(3000)
                    _click_btn(user, "Add Service")
                    await asyncio.sleep(0.1)
                    added = next(svc for svc in ssl.suite.brief.services if svc.service_id == "field_svc")
                    assert added.case_id == "field_case"
                    assert added.sample_grid is not None
                    assert added.sample_grid.ranges == [rf.FreqGridRange(f_min_hz=2e9, f_max_hz=3e9, n_points=11)]

                    # Exercise both range input formats through the editor.
                    _click_btn_in_row(user, "New Service (field_svc)", "Edit Service")
                    await user.should_see("Edit Service", retries=10)
                    grid_field = next(
                        field for field in user.find(kind=ui.textarea).elements
                        if str(field.props.get("label", "")).startswith("Grid ranges (MHz")
                    )
                    grid_field.set_value("2000, 2500, 6 points\n2500, 3000, 100000000 Hz")
                    _click_btn(user, "Save Service")
                    await asyncio.sleep(0.1)
                    edited = next(svc for svc in ssl.suite.brief.services if svc.service_id == "field_svc")
                    assert edited.sample_grid is not None
                    assert edited.sample_grid.ranges == [
                        rf.FreqGridRange(f_min_hz=2e9, f_max_hz=2.5e9, n_points=6),
                        rf.FreqGridRange(f_min_hz=2.5e9, f_max_hz=3e9, step_hz=100e6),
                    ]
                    ssl.active_case_id = "field_case"
                    ssl.active_service_id = "field_svc"
                    user.find(kind=ui.tab, content="System").click()
                    await user.should_see("Unassigned", retries=10)
                    await user.should_see("has no assigned configuration", retries=10)

                    # Create new configuration & assign to field_case via System dialog
                    _click_btn(user, "New Config")
                    await user.should_see("Save Configuration", retries=10)
                    _click_btn(user, "Save Configuration")
                    await asyncio.sleep(0.2)
                    assert any(ca.case_id == "field_case" and ca.config_id is not None for ca in ssl.suite.case_assignments)

                    # Add Route / Allocation for field_svc via System dialog
                    _click_btn(user, "Add Route / Allocation")
                    await user.should_see("Save Allocation", retries=10)
                    _click_btn(user, "Preview Routing")
                    await user.should_see("Route edit can be saved", retries=10)
                    _click_btn(user, "Save Allocation")
                    await asyncio.sleep(0.2)
                    assert any(a.service_id == "field_svc" for a in ssl.suite.allocations)
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"


def test_rt01_editing_stale_evidence_preserves_stale_basis_until_explicit_revalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT-01: Editing citation/note on stale Power/Window/Joint entries keeps them Stale until Revalidate."""
    suite = _make_br_fixture_suite(simultaneous=True)
    # Add cited, valid entries, then mutate hardware so all three become Stale
    p_rev = rf.compute_power_basis_revision(
        suite,
        boundary_id="b_chassis",
        config_id="cfg_1",
        scope_kind="owner",
        owner_id="inst_a",
        covered_owner_ids=[],
        condition_ids=["cond_nom"],
    )
    w_rev = rf.compute_window_basis_revision(
        suite,
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        criterion="centered_flatness",
        acquisition_setting="default",
        condition_ids=["cond_nom"],
    )
    j_rev = rf.compute_joint_acquisition_basis_revision(
        suite,
        case_id="c_sim",
        config_id="cfg_1",
        path_pairs=[("inst_a", "if_a"), ("inst_b", "if_b")],
        shared_resource_ids=[],
        condition_ids=["cond_sim"],
    )
    stale_suite = suite.model_copy(
        update={
            "verification_inputs": rf.VerificationInputs(
                chassis_power_entries=[
                    rf.ChassisPowerEntry(
                        entry_id="pe_stale",
                        scope_kind="owner",
                        boundary_id="b_chassis",
                        owner_id="inst_a",
                        config_id="cfg_1",
                        condition_ids=["cond_nom"],
                        bound_kind="upper",
                        power_w=20.0,
                        origin="measured",
                        source_ref="Measured before LNA change",
                        basis_revision="stale_pwr_rev",
                    )
                ],
                window_observations=[
                    rf.WindowObservation(
                        observation_id="wo_stale",
                        instance_id="inst_a",
                        interface_id="if_a",
                        config_id="cfg_1",
                        plane_id="p_ant",
                        condition_ids=["cond_nom"],
                        criterion="centered_flatness",
                        observed_window_hz=20.0e6,
                        support_mode="usable_rf_intervals",
                        intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.9e9, f_max_hz=4.1e9)],
                        origin="measured",
                        source_ref="Bench window log",
                        basis_revision="stale_win_rev",
                    )
                ],
                joint_acquisition_declarations=[
                    rf.JointAcquisitionDeclaration(
                        declaration_id="ja_stale",
                        case_id="c_sim",
                        config_id="cfg_1",
                        path_pairs=[("inst_a", "if_a"), ("inst_b", "if_b")],
                        condition_ids=["cond_sim"],
                        outcome="supported",
                        origin="engineering_judgment",
                        source_ref="Bench joint check",
                        basis_revision="stale_jnt_rev",
                    )
                ],
            )
        }
    )
    assert p_rev != "stale_pwr_rev" and w_rev != "stale_win_rev" and j_rev != "stale_jnt_rev"
    suite_path = tmp_path / "rt01_stale.corede-suite.json"
    rf.save_system_suite(stale_suite, suite_path)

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
                    await user.should_see("rt01_stale.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("pe_stale", retries=15)

                    ssl = sess.active_suite_slot
                    assert ssl is not None

                    # 1. Ordinary Edit on stale Power Entry (edit citation only) -> MUST stay Stale & UNEVALUATED!
                    _click_btn_in_row(user, "pe_stale", "Edit")
                    await user.should_see("Save Power Entry", retries=10)
                    await user.should_see("Ordinary Save preserves the prior basis", retries=10)
                    src_inp = next(
                        i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation / Ref"
                    )
                    src_inp.set_value("Measured before LNA change, page 1")
                    _click_btn(user, "Save Power Entry")
                    await asyncio.sleep(0.25)

                    pe_after = ssl.suite.verification_inputs.chassis_power_entries[0]
                    assert pe_after.source_ref == "Measured before LNA change, page 1"
                    assert pe_after.basis_revision == "stale_pwr_rev"
                    assert pe_after.revalidation_note is None
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert ssl.last_record is not None
                    assert (
                        next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status
                        == rf.ComplianceStatus.UNEVALUATED
                    )
                    pwr_led = next(o for o in ssl.last_record.observation_ledger if o["id"] == "pe_stale")
                    assert pwr_led["freshness"] == "stale"
                    assert pwr_led["revalidation_note"] is None

                    # 2. Ordinary Edit on stale Window & Joint entries -> MUST stay Stale!
                    _click_btn_in_row(user, "wo_stale", "Edit")
                    await user.should_see("Save Observation", retries=10)
                    _click_btn(user, "Save Observation")
                    await asyncio.sleep(0.2)
                    assert ssl.suite.verification_inputs.window_observations[0].basis_revision == "stale_win_rev"

                    _click_btn_in_row(user, "ja_stale", "Edit")
                    await user.should_see("Save Joint Declaration", retries=10)
                    _click_btn(user, "Save Joint Declaration")
                    await asyncio.sleep(0.2)
                    assert ssl.suite.verification_inputs.joint_acquisition_declarations[0].basis_revision == "stale_jnt_rev"

                    # 3. Explicit Revalidate with justification restores PASS and records revalidation_note
                    _click_btn_in_row(user, "pe_stale", "Revalidate")
                    await user.should_see("Confirm Revalidation", retries=10)
                    ta = next(
                        t
                        for t in user.find(kind=ui.textarea).elements
                        if "Applicability Justification" in (t.props.get("label") or "")
                    )
                    ta.set_value("DC bias unchanged; 20 W upper bound still holds.")
                    _click_btn(user, "Confirm Revalidation")
                    await asyncio.sleep(0.25)
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert (
                        next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status
                        == rf.ComplianceStatus.PASS
                    )
                    pwr_led2 = next(o for o in ssl.last_record.observation_ledger if o["id"] == "pe_stale")
                    assert pwr_led2["freshness"] == "fresh"
                    assert pwr_led2["revalidation_note"] == "DC bias unchanged; 20 W upper bound still holds."
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"


def test_rt02_legacy_uncited_evidence_cannot_govern_until_citation_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT-02: Legacy suite with uncited measured 20 W upper bound stays UNEVALUATED until source_ref is authored."""
    suite = _make_br_fixture_suite(simultaneous=False)
    p_rev = rf.compute_power_basis_revision(
        suite,
        boundary_id="b_chassis",
        config_id="cfg_1",
        scope_kind="owner",
        owner_id="inst_a",
        covered_owner_ids=[],
        condition_ids=["cond_nom"],
    )
    legacy_suite = suite.model_copy(
        update={
            "verification_inputs": rf.VerificationInputs(
                chassis_power_entries=[
                    rf.ChassisPowerEntry(
                        entry_id="pe_legacy_uncited",
                        scope_kind="owner",
                        boundary_id="b_chassis",
                        owner_id="inst_a",
                        config_id="cfg_1",
                        condition_ids=["cond_nom"],
                        bound_kind="upper",
                        power_w=20.0,
                        origin="measured",
                        source_ref="",
                        basis_revision=p_rev,
                    )
                ]
            )
        }
    )
    suite_path = tmp_path / "rt02_legacy.corede-suite.json"
    rf.save_system_suite(legacy_suite, suite_path)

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
                    await user.should_see("rt02_legacy.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("Needs Citation", retries=15)
                    await user.should_see("cannot govern without source citation", retries=15)

                    ssl = sess.active_suite_slot
                    assert ssl is not None
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert ssl.last_record is not None
                    assert (
                        next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status
                        == rf.ComplianceStatus.UNEVALUATED
                    )
                    led = next(o for o in ssl.last_record.observation_ledger if o["id"] == "pe_legacy_uncited")
                    assert led["freshness"] == "unverified_provenance"
                    assert "citation" in (led["rejection_reason"] or "").lower()
                    html_out = generate_suite_report(ssl.last_record)
                    assert "unverified_provenance" in html_out

                    # Edit via UI to add a traceable citation -> now governs and PASSES
                    _click_btn_in_row(user, "pe_legacy_uncited", "Edit")
                    await user.should_see("Save Power Entry", retries=10)
                    src_inp = next(
                        i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation / Ref"
                    )
                    src_inp.set_value("Bench Power Meter Log #7")
                    _click_btn(user, "Save Power Entry")
                    await asyncio.sleep(0.25)
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert (
                        next(r for r in ssl.last_record.governing_rows if r.row_id == "req_pwr").status
                        == rf.ComplianceStatus.PASS
                    )
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"


def test_rt03_disjoint_allocation_intervals_preserved_on_priority_edit_with_exact_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT-03: Editing priority on a disjoint multi-interval allocation preserves all intervals and exact coverage."""
    base = _make_br_fixture_suite(simultaneous=False)
    disjoint_suite = base.model_copy(
        update={
            "brief": base.brief.model_copy(
                update={
                    "services": [
                        base.brief.services[0].model_copy(
                            update={
                                "required_intervals_hz": [
                                    rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=3.0e9),
                                    rf.FreqIntervalHz(f_min_hz=4.0e9, f_max_hz=6.2e9),
                                ]
                            }
                        )
                    ]
                }
            ),
            "allocations": [
                rf.Allocation(
                    allocation_id="al_disjoint",
                    service_id="svc_main",
                    instance_id="inst_a",
                    interface_id="if_a",
                    eligible_intervals_hz=[
                        rf.FreqIntervalHz(f_min_hz=2.0e9, f_max_hz=3.0e9),
                        rf.FreqIntervalHz(f_min_hz=4.0e9, f_max_hz=6.2e9),
                    ],
                    priority=1,
                )
            ],
        }
    )
    suite_path = tmp_path / "rt03_disjoint.corede-suite.json"
    rf.save_system_suite(disjoint_suite, suite_path)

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
                    await user.should_see("rt03_disjoint.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="System").click()
                    await user.should_see("Allocation al_disjoint", retries=15)

                    # Open Edit Allocation dialog
                    _click_btn_in_row(user, "Allocation al_disjoint", "Edit")
                    await user.should_see("Edit Allocation: al_disjoint", retries=10)
                    await user.should_see("f_min #2 (MHz)", retries=10)

                    # Change ONLY priority from 1 to 0
                    pri_num = next(
                        n for n in user.find(kind=ui.number).elements if n.props.get("label") == "Priority (int)"
                    )
                    pri_num.set_value(0)
                    _click_btn(user, "Preview Routing")
                    await user.should_see("Route edit can be saved", retries=10)
                    await user.should_see("[4000, 6200] MHz", retries=10)
                    _click_btn(user, "Save Allocation")
                    await asyncio.sleep(0.25)

                    ssl = sess.active_suite_slot
                    assert ssl is not None
                    al = next(a for a in ssl.suite.allocations if a.allocation_id == "al_disjoint")
                    assert al.priority == 0
                    assert [(iv.f_min_hz, iv.f_max_hz) for iv in al.eligible_intervals_hz] == [
                        (2.0e9, 3.0e9),
                        (4.0e9, 6.2e9),
                    ]
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert ssl.last_record is not None
                    assert (
                        next(
                            r
                            for r in ssl.last_record.governing_rows
                            if r.method == "allocated_centers"
                        ).status
                        == rf.ComplianceStatus.PASS
                    )
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"


def test_rt2_01_clear_save_reopen_restore_preserves_stale_basis_across_all_evidence_types(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT2-01: Clear -> save -> reopen -> restore -> save preserves stale basis for Power, Window, and Joint."""
    suite = _make_br_fixture_suite(simultaneous=True)
    stale_suite = suite.model_copy(
        update={
            "verification_inputs": rf.VerificationInputs(
                chassis_power_entries=[
                    rf.ChassisPowerEntry(
                        entry_id="pe_rt2",
                        scope_kind="owner",
                        boundary_id="b_chassis",
                        owner_id="inst_a",
                        config_id="cfg_1",
                        condition_ids=["cond_nom"],
                        bound_kind="upper",
                        power_w=20.0,
                        origin="measured",
                        source_ref="Measured before LNA change",
                        basis_revision="stale_pwr_rt2",
                    )
                ],
                window_observations=[
                    rf.WindowObservation(
                        observation_id="wo_rt2",
                        instance_id="inst_a",
                        interface_id="if_a",
                        config_id="cfg_1",
                        plane_id="p_ant",
                        condition_ids=["cond_nom"],
                        criterion="centered_flatness",
                        observed_window_hz=20.0e6,
                        support_mode="usable_rf_intervals",
                        intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.9e9, f_max_hz=4.1e9)],
                        covers_full_path=True,
                        origin="measured",
                        source_ref="Bench window log",
                        basis_revision="stale_win_rt2",
                    )
                ],
                joint_acquisition_declarations=[
                    rf.JointAcquisitionDeclaration(
                        declaration_id="ja_rt2",
                        case_id="c_sim",
                        config_id="cfg_1",
                        path_pairs=[("inst_a", "if_a"), ("inst_b", "if_b")],
                        condition_ids=["cond_sim"],
                        outcome="supported",
                        origin="engineering_judgment",
                        source_ref="Bench joint check",
                        basis_revision="stale_jnt_rt2",
                    )
                ],
            )
        }
    )
    suite_path = tmp_path / "rt2_01_clear_restore.corede-suite.json"
    rf.save_system_suite(stale_suite, suite_path)

    # Phase A: Open in browser, clear citations on all 3, save, persist to disk
    sess1 = WorkbenchSession()
    exceptions1: list[BaseException] = []

    async def _run_clear() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as ui_app

        monkeypatch.setattr(ui_app, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        monkeypatch.setattr(ui_app, "WorkbenchSession", lambda: sess1)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions1.append(exc))
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("rt2_01_clear_restore.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("pe_rt2", retries=15)

                    ssl = sess1.active_suite_slot
                    assert ssl is not None

                    # 1. Power: clear citation -> save -> prior stale basis MUST remain!
                    _click_btn_in_row(user, "pe_rt2", "Edit")
                    await user.should_see("Save Power Entry", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation / Ref").set_value("")
                    # Also verify Submit as new observation while incomplete is rejected without wiping basis
                    resub_chk = next(
                        c for c in user.find(kind=ui.checkbox).elements if "Submit as new observation" in (c.text or "")
                    )
                    resub_chk.set_value(True)
                    _click_btn(user, "Save Power Entry")
                    await user.should_see("Cannot submit as a new observation while required fields are missing", retries=10)
                    resub_chk.set_value(False)
                    _click_btn(user, "Save Power Entry")
                    await asyncio.sleep(0.2)
                    assert ssl.suite.verification_inputs.chassis_power_entries[0].basis_revision == "stale_pwr_rt2"
                    assert ssl.suite.verification_inputs.chassis_power_entries[0].source_ref == ""

                    # 2. Window: clear citation -> save -> prior stale basis MUST remain!
                    _click_btn_in_row(user, "wo_rt2", "Edit")
                    await user.should_see("Save Observation", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation").set_value("")
                    _click_btn(user, "Save Observation")
                    await asyncio.sleep(0.2)
                    assert ssl.suite.verification_inputs.window_observations[0].basis_revision == "stale_win_rt2"

                    # 3. Joint: clear citation -> save -> prior stale basis MUST remain!
                    _click_btn_in_row(user, "ja_rt2", "Edit")
                    await user.should_see("Save Joint Declaration", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation / Evidence Ref").set_value("")
                    _click_btn(user, "Save Joint Declaration")
                    await asyncio.sleep(0.2)
                    assert ssl.suite.verification_inputs.joint_acquisition_declarations[0].basis_revision == "stale_jnt_rt2"

                    sess1.save_suite_to_workspace(ssl.slot_id, WorkspaceDirManager(tmp_path))
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run_clear())
    assert exceptions1 == []

    # Phase B: Reopen in a fresh UI session, restore citations -> MUST remain Stale & UNEVALUATED!
    sess2 = WorkbenchSession()
    exceptions2: list[BaseException] = []

    async def _run_restore() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app as ui_app

        monkeypatch.setattr(ui_app, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        monkeypatch.setattr(ui_app, "WorkbenchSession", lambda: sess2)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions2.append(exc))
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("rt2_01_clear_restore.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("Stale · Needs Citation", retries=15)

                    ssl2 = sess2.active_suite_slot
                    assert ssl2 is not None

                    _click_btn_in_row(user, "pe_rt2", "Edit")
                    await user.should_see("Save Power Entry", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation / Ref").set_value("Measured before LNA change")
                    _click_btn(user, "Save Power Entry")
                    await asyncio.sleep(0.2)

                    _click_btn_in_row(user, "wo_rt2", "Edit")
                    await user.should_see("Save Observation", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation").set_value("Bench window log")
                    _click_btn(user, "Save Observation")
                    await asyncio.sleep(0.2)

                    _click_btn_in_row(user, "ja_rt2", "Edit")
                    await user.should_see("Save Joint Declaration", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation / Evidence Ref").set_value("Bench joint check")
                    _click_btn(user, "Save Joint Declaration")
                    await asyncio.sleep(0.2)

                    assert ssl2.suite.verification_inputs.chassis_power_entries[0].basis_revision == "stale_pwr_rt2"
                    assert ssl2.suite.verification_inputs.chassis_power_entries[0].revalidation_note is None
                    assert ssl2.suite.verification_inputs.window_observations[0].basis_revision == "stale_win_rt2"
                    assert ssl2.suite.verification_inputs.joint_acquisition_declarations[0].basis_revision == "stale_jnt_rt2"

                    sess2.evaluate_suite_slot_sync(ssl2.slot_id)
                    assert ssl2.last_record is not None
                    assert next(r for r in ssl2.last_record.governing_rows if r.row_id == "req_pwr").status == rf.ComplianceStatus.UNEVALUATED
                    assert next(r for r in ssl2.last_record.governing_rows if r.method == "instantaneous_window").status == rf.ComplianceStatus.UNEVALUATED
                    assert next(r for r in ssl2.last_record.governing_rows if r.method == "joint_acquisition").status == rf.ComplianceStatus.UNEVALUATED
                    assert all(o["freshness"] == "stale" and o["revalidation_note"] is None for o in ssl2.last_record.observation_ledger)
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run_restore())
    assert exceptions2 == []


def test_rt2_02_window_citation_edit_preserves_partial_path_and_scope_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RT2-02: Citation-only edit preserves covers_full_path=False, acquisition_setting, group & condition_match."""
    suite = _make_br_fixture_suite(simultaneous=False)
    w_rev_part = rf.compute_window_basis_revision(
        suite,
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        criterion="centered_flatness",
        acquisition_setting="preselector_only",
        condition_ids=["cond_nom"],
    )
    w_rev_full = rf.compute_window_basis_revision(
        suite,
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        criterion="centered_flatness",
        acquisition_setting="full_rx",
        condition_ids=["cond_nom"],
    )
    win_suite = suite.model_copy(
        update={
            "verification_inputs": rf.VerificationInputs(
                window_observations=[
                    rf.WindowObservation(
                        observation_id="wo_partial",
                        instance_id="inst_a",
                        interface_id="if_a",
                        config_id="cfg_1",
                        plane_id="p_ant",
                        condition_ids=["cond_nom"],
                        condition_match={"temp_c": 25.0},
                        acquisition_setting="preselector_only",
                        criterion="centered_flatness",
                        observed_window_hz=20.0e6,
                        support_mode="usable_rf_intervals",
                        intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.9e9, f_max_hz=4.1e9)],
                        jointly_usable_group="grp_pre",
                        covers_full_path=False,
                        origin="measured",
                        source_ref="Preselector VNA sweep",
                        basis_revision=w_rev_part,
                    ),
                    rf.WindowObservation(
                        observation_id="wo_full",
                        instance_id="inst_a",
                        interface_id="if_a",
                        config_id="cfg_1",
                        plane_id="p_ant",
                        condition_ids=["cond_nom"],
                        acquisition_setting="full_rx",
                        criterion="centered_flatness",
                        observed_window_hz=20.0e6,
                        support_mode="usable_rf_intervals",
                        intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.9e9, f_max_hz=4.1e9)],
                        covers_full_path=True,
                        origin="measured",
                        source_ref="Full-path bench sweep",
                        basis_revision=w_rev_full,
                    ),
                ]
            )
        }
    )
    suite_path = tmp_path / "rt2_02_partial_win.corede-suite.json"
    rf.save_system_suite(win_suite, suite_path)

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
                    await user.should_see("rt2_02_partial_win.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="Evaluate").click()
                    await user.should_see("Partial Path", retries=15)

                    ssl = sess.active_suite_slot
                    assert ssl is not None

                    # 1. Citation-only edit on wo_partial MUST preserve covers_full_path=False & all scope fields
                    _click_btn_in_row(user, "wo_partial", "Edit")
                    await user.should_see("Save Observation", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation").set_value("Preselector VNA sweep, page 1")
                    _click_btn(user, "Save Observation")
                    await asyncio.sleep(0.25)

                    wo_p = next(w for w in ssl.suite.verification_inputs.window_observations if w.observation_id == "wo_partial")
                    assert wo_p.covers_full_path is False
                    assert wo_p.acquisition_setting == "preselector_only"
                    assert wo_p.jointly_usable_group == "grp_pre"
                    assert wo_p.condition_match == {"temp_c": 25.0}
                    assert wo_p.source_ref == "Preselector VNA sweep, page 1"

                    # 2. Attempting to broaden covers_full_path=True without checking Submit as new observation is blocked
                    _click_btn_in_row(user, "wo_partial", "Edit")
                    await user.should_see("Save Observation", retries=10)
                    cov_chk = next(
                        c for c in user.find(kind=ui.checkbox).elements if "Covers full acquisition path" in (c.text or "")
                    )
                    cov_chk.set_value(True)
                    _click_btn(user, "Save Observation")
                    await user.should_see("Broadening a partial-path observation to full-path requires", retries=10)
                    assert next(w for w in ssl.suite.verification_inputs.window_observations if w.observation_id == "wo_partial").covers_full_path is False
                    _click_btn(user, "Cancel", index=-1)
                    await asyncio.sleep(0.1)

                    # 3. Citation-only edit on wo_full preserves covers_full_path=True & PASS
                    _click_btn_in_row(user, "wo_full", "Edit")
                    await user.should_see("Save Observation", retries=10)
                    next(i for i in user.find(kind=ui.input).elements if i.props.get("label") == "Source Citation").set_value("Full-path bench sweep, page 2")
                    _click_btn(user, "Save Observation")
                    await asyncio.sleep(0.25)
                    wo_f = next(w for w in ssl.suite.verification_inputs.window_observations if w.observation_id == "wo_full")
                    assert wo_f.covers_full_path is True
                    assert wo_f.acquisition_setting == "full_rx"

                    # Remove wo_full to confirm wo_partial alone keeps instantaneous_window UNEVALUATED
                    sess.delete_suite_window_observation(ssl.slot_id, "wo_full")
                    sess.evaluate_suite_slot_sync(ssl.slot_id)
                    assert ssl.last_record is not None
                    assert (
                        next(r for r in ssl.last_record.governing_rows if r.method == "instantaneous_window").status
                        == rf.ComplianceStatus.UNEVALUATED
                    )
                    # Also verify saved suite re-evaluated from disk agrees
                    saved_p = sess.save_suite_to_workspace(ssl.slot_id, WorkspaceDirManager(tmp_path))
                    disk_rec = rf.evaluate_suite(rf.load_system_suite(saved_p))
                    assert (
                        next(r for r in disk_rec.governing_rows if r.method == "instantaneous_window").status
                        == rf.ComplianceStatus.UNEVALUATED
                    )
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"


def test_brief_edit_preserves_requirement_scope_and_embedded_coherence_renders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    suite = _make_br_fixture_suite()
    req = rf.SampledTargetRequirement(
        requirement_id="req_narrow", label="Scoped MDS", service_id="svc_main", metric="MDS",
        limit=-110.0, measured_only=True, description="Narrow sub-band requirement",
        verification_method_note="Saved method notes",
        scope_intervals_hz=[rf.FreqIntervalHz(f_min_hz=2.1e9, f_max_hz=2.2e9)],
    )
    handoff = rf.StaticHandoffRequirement(
        requirement_id="req_window", label="Window handoff", service_id="svc_main",
        check_kind="window", handoff_scope="every_change", measured_only=True,
    )
    suite = suite.model_copy(update={"brief": suite.brief.model_copy(update={
        "requirements": [*suite.brief.requirements, req, handoff],
    })})
    rf.save_system_suite(suite, tmp_path / "editable_scope.corede-suite.json")

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        from corede.ui import app as ui_app

        session = WorkbenchSession()
        exceptions: list[BaseException] = []
        monkeypatch.setattr(ui_app, "_ACTIVE_WORKSPACE_DIR", tmp_path)
        monkeypatch.setattr(ui_app, "WorkbenchSession", lambda: session)
        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(lambda exc: exceptions.append(exc))
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app), base_url="http://test",
            ) as client:
                user = User(client)
                try:
                    await user.open("/")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    await user.should_see("editable_scope.corede-suite.json")
                    _click_btn(user, "Open")
                    await user.should_see("BR Acceptance Suite", retries=25)
                    user.find(kind=ui.tab, content="Brief").click()
                    for original in (req, handoff):
                        await user.should_see(f"{original.requirement_id}: {original.label}", retries=15)
                        _click_btn_in_row(user, original.requirement_id, "Edit")
                        edit_name = max(
                            (field for field in user.find(kind=ui.input).elements if field.props.get("label") == "Label"),
                            key=lambda field: field.id,
                        )
                        edit_name.set_value("Updated " + original.label)
                        _click_btn(user, "Save Requirement")
                        await user.should_see("Updated " + original.label, retries=15)
                        edited = next(
                            x for x in session.active_suite_slot.suite.brief.requirements
                            if x.requirement_id == original.requirement_id
                        )
                        assert edited == original.model_copy(update={"label": "Updated " + original.label})

                    user.find(kind=ui.tab, content="Receivers").click()
                    await user.should_see("Open in Member Workbench", retries=20)
                    _click_btn(user, "Open in Member Workbench")
                    await user.should_see("Coherence & Array", retries=20)
                    user.find(kind=ui.tab, content="Coherence & Array").click()
                    await user.should_see("Cross-Receiver / Handoff & External Obligations", retries=20)
                    assert not exceptions
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())


def test_modeled_mds_example_produces_a_paired_trade(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run_example() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        from corede.ui import app as ui_app

        session = WorkbenchSession()
        monkeypatch.setattr(ui_app, "WorkbenchSession", lambda: session)
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    _click_btn(user, "New SystemSuite")
                    _click_btn(user, "Load modeled MDS example")
                    for step in ("Service Label", "Add Preset", "Resolved Input Summary"):
                        _click_btn(user, "Next")
                        await user.should_see(step, retries=15)
                    await user.should_see("1550 MHz", retries=15)
                    _click_btn(user, "Create & Evaluate Suite")
                    await user.should_see("Export Reviewed Run JSON", retries=25)
                    slot = session.active_suite_slot
                    assert slot is not None and slot.last_record is not None
                    assert [seam.seam_freq_hz for seam in slot.last_record.seam_summaries] == [1550e6]
                    rows = {row.method: row for row in slot.last_record.governing_rows}
                    assert rows["instantaneous_window"].status == rf.ComplianceStatus.UNEVALUATED
                    assert rows["sampled_target"].status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED
                    seam = slot.last_record.seam_summaries[0]
                    assert rows["static_handoff"].status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED
                    assert rows["static_handoff"].qualification == "assumption_qualified"
                    assert seam.from_value == pytest.approx(-132.975187)
                    assert seam.to_value == pytest.approx(-131.475187)
                    user.find(kind=ui.tab, content="System").click()
                    await user.should_see("Inspect handoff finding", retries=15)
                    _click_btn(user, "Inspect handoff finding")
                    await user.should_see("Finding Details: Crossover MDS step", retries=15)
                    _click_btn(user, "Inspect to path frequency plan")
                    await user.should_see("Exact suite spot 1550 MHz", retries=25)
                    await user.should_see("RF = 1550.00 MHz", retries=15)
                    _click_btn(user, "Back to suite finding")
                    await user.should_see("Finding Details: Crossover MDS step", retries=15)
                    trade = rf.compare_suites(slot.suite, rf.fork_system_suite(slot.suite))
                    pairs = trade.sampled_comparisons[0].paired_points
                    assert len(pairs) == 11 and all(point.available for point in pairs)
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(run_example())
