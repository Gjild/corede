"""NiceGUI ASGI render and end-to-end guided workflow smoke tests (Milestone M0)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import numpy as np
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede import engine as rf
from corede.render import generate_pdr_cdr_report
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_nicegui_root_get_200_and_live_render() -> None:
    """Verify GET /, live NiceGUI index render, zero stale auto-restore crash, and New Design wizard open."""

    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app  # noqa: F401 - registers @ui.page('/')

        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app),
                base_url="http://test",
            ) as client:
                resp = await client.get("/")
                assert resp.status_code == 200
                assert resp.headers.get("X-Nicegui-Content") == "page"

                user = User(client)
                try:
                    await user.open("/")
                    await user.should_see("New Design")
                    await user.should_see("Open File")
                    await user.should_see("Design & Ladder")
                    await user.should_see("Optimize & Compare")
                    await user.should_see("RF Integrity Audits")
                    await user.should_see("Coherence & Array")
                    await user.should_see("Sign-Off & Export")
                    await user.should_see("Operating Scenario & Corners:")
                    await user.should_see("Undo")
                    await user.should_see("Redo")
                    await user.should_not_see("The restored scenario ID differs from the saved ID")

                    user.find(kind=ui.button, content="New Design").click()
                    await user.should_see("New Design — Guided Coherent Trade Setup")
                    await user.should_see("Antenna Noise Model (T_ant)")
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(_run())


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

    html_doc = generate_pdr_cdr_report(
        slot_b.last_resolved_chain,
        np.asarray(slot_b.last_record.evaluated_grid_hz, dtype=float),
        spec=slot_b.doc.requirements.spec,
        conservatism=slot_b.doc.scenario.conservatism,
        temp_c=slot_b.doc.scenario.temp_c,
        temp_corners_c=slot_b.doc.scenario.temp_corners_c,
        linearity_mode=slot_b.doc.scenario.linearity_mode or slot_b.doc.scenario.conservatism.linearity_mode,
        p_avail_s_dbm=slot_b.doc.scenario.effective_p_avail_s_dbm,
        cascade_result=slot_b.last_cascade,
        coherence_result=slot_b.last_coherence,
        adc_interface=slot_b.last_adc_res,
        allow_alternate_phase3_scenarios=True,
        max_blocker_dbm=float(slot_b.doc.scenario.max_blocker_dbm),
        ref_freq_idx=slot_b.freq_idx,
        shared_record=slot_b.last_record,
    )
    assert "<!DOCTYPE html>" in html_doc
    assert "Smoke Superhet" in html_doc
