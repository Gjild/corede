"""NiceGUI ASGI render and end-to-end guided workflow smoke tests (Milestone M0)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede import engine as rf
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_nicegui_root_tabs_stage_drawer_and_wizard(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Open the live workbench and exercise tab, stage card, and wizard interactions."""
    exceptions: list[BaseException] = []
    agc_attempts: list[str] = []
    ensure_domain = WorkbenchSession.ensure_domain

    def _force_agc_error(session: WorkbenchSession, slot_id: str, domain: str, **kwargs):
        if domain == "agc":
            agc_attempts.append(slot_id)
            raise ValueError("AGC sweep could not complete")
        return ensure_domain(session, slot_id, domain, **kwargs)

    monkeypatch.setattr(WorkbenchSession, "ensure_domain", _force_agc_error)

    def _on_exc(exc: BaseException) -> None:
        exceptions.append(exc)

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app  # noqa: F401 - registers @ui.page('/')

        monkeypatch.setattr(core.app, "_exception_handlers", list(core.app._exception_handlers))
        core.app.on_exception(_on_exc)
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app),
                base_url="http://test",
            ) as client:
                user = User(client)
                try:
                    from corede.designs.presets.sub6_baseline import get_presets
                    first_preset = next(iter(get_presets().keys()))
                    await user.open("/")
                    await user.should_see("New SystemSuite")
                    await user.should_see("New Design")
                    await user.should_see("Open File")
                    await user.should_see(first_preset)
                    user.find(kind=ui.button, content=first_preset).click()
                    await user.should_see("Design & Ladder")
                    await user.should_see("Optimize & Compare")
                    await user.should_see("RF Integrity Audits")
                    await user.should_see("Coherence & Array")
                    await user.should_see("Sign-Off & Export")
                    await user.should_see("Operating Scenario & Corners:")
                    await user.should_see("Undo")
                    await user.should_see("Redo")
                    await user.should_not_see("The restored scenario ID differs from the saved ID")
                    user.find(kind=ui.tab, content="Frequency Response & Budget").click()
                    traces_by_title = {
                        plot.figure.layout.title.text: {trace.name for trace in plot.figure.data}
                        for plot in user.find(kind=ui.plotly).elements
                    }
                    assert {"G_T,tot (dB)", "Max Allowed NF (dB)"} <= traces_by_title[
                        "Frequency Response & Noise Performance"
                    ]
                    assert "SFDR3 Thermal (dB)" in traces_by_title[
                        "Dynamic-Range Waterfall (COMINT / Pulsed-ELINT Sensitivity & SFDR)"
                    ]
                    user.find(kind=ui.tab, content="RF Level Ladder & Stage Table").click()

                    # Exercise workspace tab switching cleanly without NameError
                    user.find(kind=ui.tab, content="Optimize & Compare").click()
                    await user.should_see("1D / 2D Pareto Sweep")
                    user.find(kind=ui.button, content="Evaluate Comparison").click()
                    await user.should_see("Trace Metric")
                    user.find(kind=ui.number, content="RBW (kHz)").type("0")
                    await user.should_see("Comparison inputs changed.")
                    user.find(kind=ui.button, content="Evaluate Comparison").click()
                    await user.should_not_see("Comparison inputs changed.")
                    user.find(kind=ui.tab, content="RF Integrity Audits").click()
                    await user.should_see("Spurs & Image")
                    user.find(kind=ui.tab, content="AGC Sweep").click()
                    await user.should_see("AGC sweep could not complete", retries=20)
                    await user.should_not_see("Computing AGC sweep...")
                    assert len(agc_attempts) == 1
                    user.find(kind=ui.button, content="Add AGC State").click()
                    user.find(kind=ui.tab, content="Frequency Plan").click()
                    await user.should_see("Configured AGC States")
                    await user.should_see("state_1 · Attenuation dsa1=0 dB · Bypassed none")
                    await user.should_not_see("Frequency Plan could not be displayed.")
                    user.find(kind=ui.tab, content="Design & Ladder").click()
                    await user.should_see("RF Level Ladder & Stage Table")

                    await user.should_see("Click any stage card to edit")
                    for stage_id, evidence in (
                        ("lna1", "Attach Bench NF Table"),
                        ("bpf1", "Passive filter NF follows modeled loss & physical temperature."),
                    ):
                        stage_card = next(
                            card for card in user.find(kind=ui.card).elements
                            if card.props.get("data-stage-id") == stage_id
                        )
                        click_listener = next(e for e in stage_card._event_listeners.values() if e.type == "click")
                        with stage_card:
                            click_listener.handler()
                        await user.should_see(f"Edit Stage: {stage_id}")
                        await user.should_see("Parameter Evidence & Active Solver Source")
                        await user.should_see(evidence)

                    user.find(kind=ui.button, content="File & Presets").click()
                    new_des_item = next(
                        m for m in user.find(kind=ui.menu_item).elements
                        if any(getattr(ch, "text", None) == "New Standalone Design" for ch in m.descendants())
                    )
                    new_des_cb = next(e for e in new_des_item._event_listeners.values() if e.type == "click")
                    with new_des_item:
                        new_des_cb.handler(None)
                    await user.should_see("New Design — Guided Coherent Trade Setup")
                    await user.should_see("Antenna Noise Model (T_ant)")
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())
    captured = capsys.readouterr()
    assert exceptions == [], f"Unhandled NiceGUI exceptions: {exceptions}"
    assert "NameError" not in captured.err and "NameError" not in captured.out
    assert "Traceback" not in captured.err and "Traceback" not in captured.out


def test_guided_e2e_s2p_compare_replay_and_html_report(tmp_path: Path) -> None:
    """Exercise guided session creation, .s2p/.csv attachment, Common Scenario replay, and HTML report export."""
    sess = WorkbenchSession()
    spec = rf.RequirementSpec(
        name="Smoke Trade",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=-125.0,
        sfdr3_db=75.0,
    )
    suggestions = rf.suggest_architectures(spec, max_blocker_dbm=-25.0)
    sug_drf = next(s for s in suggestions if s.architecture_kind == "direct_rf")
    sug_sh = next(s for s in suggestions if s.architecture_kind == "single_superhet")

    slot_a = sess.create_from_brief(
        name="Smoke Direct-RF",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        chain=sug_drf.chain,
        max_blocker_dbm=-25.0,
        enabled_targets=["MDS", "SFDR3"],
        target_mds_dbm=-125.0,
        sfdr3_db=75.0,
        grid_mode="fixed",
        n_points=5,
        evaluate=False,
    )
    slot_b = sess.create_from_brief(
        name="Smoke Superhet",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        chain=sug_sh.chain,
        max_blocker_dbm=-25.0,
        enabled_targets=["MDS", "SFDR3"],
        target_mds_dbm=-125.0,
        sfdr3_db=75.0,
        grid_mode="fixed",
        n_points=5,
        evaluate=False,
    )

    s2p_bytes = (REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p").read_bytes()
    nf_csv_bytes = (REPO_ROOT / "src/corede/parts/evb/lna_wb_2_18g_nf.csv").read_bytes()
    sess.apply_stage_s2p_same_part(slot_b.slot_id, "lna1", s2p_bytes, "lna_wb_2_18g.s2p")
    sess.apply_stage_bench_nf(
        slot_b.slot_id,
        "lna1",
        rf.parse_nf_table_csv_bytes(nf_csv_bytes),
        source_condition="matched_50ohm",
        raw_csv_bytes=nf_csv_bytes,
        csv_filename="lna_wb_2_18g_nf.csv",
    )
    assert sess.evaluate_slot_sync(slot_b.slot_id) is True
    assert slot_b.last_record is not None
    assert slot_b.last_resolved_chain is not None

    sess.compare.mode = "common_scenario"
    sess.compare.source_a = f"doc:{slot_a.slot_id}"
    sess.compare.source_b = f"doc:{slot_b.slot_id}"
    sess.compare.common_scenario = slot_a.doc.scenario
    sess.compare.governing_targets = slot_a.doc.requirements
    cmp_rec = sess.run_comparison()
    sess.set_decision_note(
        "select_a",
        "Smoke trade decision.",
        decisive_metric="MDS",
        coverage_limitations=["smoke_test"],
    )
    cmp_path = tmp_path / "smoke.comparison.json"
    rf.export_comparison_json(sess.compare.last_comparison or cmp_rec, cmp_path)
    replay = rf.replay_comparison(cmp_path)
    assert replay.reconciled is True

    html_doc, _ = sess.build_slot_report_html(slot_b.slot_id)
    assert "<!DOCTYPE html>" in html_doc
    assert "Smoke Superhet" in html_doc


def test_workbench_session_elint_agc_and_endpoint_edits() -> None:
    """Apply pulsed-ELINT and AGC settings, export sign-off, and edit the RF and ADC endpoints."""
    sess = WorkbenchSession()
    sug = rf.suggest_architectures(
        rf.RequirementSpec(name="WB", f_min_hz=2.0e9, f_max_hz=8.0e9, rtbw_hz=500e6, rbw_hz=1e3)
    )
    sh = next(s for s in sug if any(isinstance(st, rf.Mixer) and st.lo_mode == "tuned_if" for st in s.chain.stages))
    slot = sess.create_from_brief(
        name="M2 UI Smoke",
        f_min_hz=2.0e9,
        f_max_hz=8.0e9,
        rtbw_hz=500e6,
        rbw_hz=1e3,
        chain=sh.chain,
        max_blocker_dbm=-20.0,
        enabled_targets=["MDS", "SFDR3"],
        target_mds_dbm=-125.0,
        sfdr3_db=75.0,
        grid_mode="fixed",
        n_points=5,
        evaluate=False,
    )
    sess.update_audit_settings(slot.slot_id, mc_trials=4)

    sess.set_pulsed_elint_params(
        slot.slot_id,
        enabled=True,
        pulse_width_s=100e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=1,
        target_elint_mds_dbm=-85.0,
    )
    assert sess.evaluate_slot_sync(slot.slot_id)
    kpi = sess.compute_slot_kpi_summary(sess.slots[slot.slot_id])
    assert "ELINT_MDS" in kpi

    dsa_ids = [s.id for s in sess.slots[slot.slot_id].doc.chain.stages if isinstance(s, rf.DSA)]
    states = [
        rf.AGCState(name="sens", dsa_attenuations_db={sid: 1.0 for sid in dsa_ids}),
        rf.AGCState(name="blk", dsa_attenuations_db={sid: 12.0 for sid in dsa_ids}),
    ]
    sess.set_agc_states(slot.slot_id, states, sensitivity_state_name="sens", blocker_state_name="blk")
    sess.set_blocker_eval_mode(
        slot.slot_id, "agc_mitigated", min_adc_headroom_db=6.0, update_min_adc_headroom=True
    )
    assert "ADC_CLIPPING_HEADROOM" in sess.slots[slot.slot_id].doc.requirements.enabled_targets
    assert sess.evaluate_slot_sync(slot.slot_id)
    caches = sess.ensure_domain(slot.slot_id, "agc")
    assert caches.agc_tracking is not None
    assert caches.agc_tracking.state_names == ["sens", "blk"]

    # Report export under agc_mitigated with non-zero sens DSA attenuation must pass strict identity checks
    html_mit, _ = sess.build_slot_report_html(slot.slot_id, ensure_signoff=True)
    assert "agc_mitigated" in html_mit

    # Edit the mixer, preselector, antenna, and ADC through the session.
    mix = next(s for s in sess.slots[slot.slot_id].doc.chain.stages if isinstance(s, rf.Mixer))
    sess.update_stage_fields(slot.slot_id, mix.id, {"lo_side": "low"})
    updated_mixer = next(s for s in slot.doc.chain.stages if s.id == mix.id)
    assert isinstance(updated_mixer, rf.Mixer) and updated_mixer.lo_side == "low"
    bank = next(s for s in slot.doc.chain.stages if isinstance(s, rf.SwitchedBank))
    sess.update_stage_fields(slot.slot_id, bank.id, {"c_junc_f": 25e-15})
    upd_bank = next(s for s in slot.doc.chain.stages if s.id == bank.id)
    assert isinstance(upd_bank, rf.SwitchedBank) and upd_bank.c_junc_f == pytest.approx(25e-15)
    sess.update_antenna(slot.slot_id, {"t_ant_mode": "quiet_rural"})
    assert slot.doc.chain.antenna is not None and slot.doc.chain.antenna.t_ant_mode == "quiet_rural"
    sess.attach_adc_s1p(slot.slot_id, b"# GHz S MA R 50\n0.1 0.1 0\n2.0 0.12 -10\n", "adc_smoke.s1p")
    assert sess.slots[slot.slot_id].doc.chain.adc is not None
    assert sess.slots[slot.slot_id].doc.chain.adc.s1p_path == Path("adc_smoke.s1p")
