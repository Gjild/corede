"""Acceptance checks for Corede's bundled wideband example."""

import asyncio
from pathlib import Path

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede import engine as rf
from corede.ui.session import WorkbenchSession
from examples.coherent_bench import build
from examples.coherent_bench.receivers import BOARDS

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "coherent_bench" / "bench-a.corede-suite.json"


def test_browser_guide_serves_the_practice_suite() -> None:
    from corede.ui.app import app

    async def check_guide() -> None:
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app), base_url="http://test") as client:
            guide = await client.get("/guide/")
            assert guide.status_code == 200
            assert "Design a coherent receiver system" in guide.text
            practice = await client.get(f"/guide/{EXAMPLE.name}")
            assert practice.status_code == 200
            assert practice.content == EXAMPLE.read_bytes()
            for receiver, expected_nf in (("low", 1.0), ("high", 2.5)):
                lab_path = f"lab/lab-{receiver}.corede.json"
                assert f'href="{lab_path}"' in guide.text
                response = await client.get(f"/guide/{lab_path}")
                assert response.status_code == 200
                design = rf.load_design_document(response.text)
                assert design.chain.stages[0].nf_db == expected_nf
                assert design.scenario.f_min_hz == 1.5e9
                assert design.scenario.f_max_hz == 1.6e9

    asyncio.run(check_guide())


def test_example_frequency_plan_opens_with_named_gain_states(monkeypatch: pytest.MonkeyPatch) -> None:
    from corede.ui import app as app_mod

    monkeypatch.setattr(app_mod, "_ACTIVE_WORKSPACE_DIR", EXAMPLE.parent)

    async def open_frequency_plan() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(transport=httpx2.ASGITransport(core.app), base_url="http://test") as client:
                user = User(client)
                try:
                    await user.open("/")
                    user.find(kind=ui.button, content="Workspace Files").click()
                    with user.scope(ui.dialog):
                        await user.should_see(f"{EXAMPLE.name} (suite)")
                        user.find(kind=ui.button, content="Open").click()
                    await user.should_see("SystemSuite Routing & Architecture", retries=20)
                    user.find(kind=ui.tab, content="Receivers").click()
                    await user.should_see("Installed & Embedded Receivers", retries=20)
                    await user.should_see("Microwave dual conversion", retries=20)
                    open_high = next(
                        b for b in user.find(kind=ui.button).elements
                        if b.props.get("aria-label") == "Open Microwave dual conversion in Member Workbench"
                    )
                    click_ev = next(e for e in open_high._event_listeners.values() if e.type == "click")
                    with open_high:
                        click_ev.handler(None)
                    await user.should_see("Suite Member: Wideband coherent bench A", retries=15)
                    user.find(kind=ui.tab, content="Frequency Plan").click()
                    await user.should_see("ADC Input = 800.00 MHz")
                    await user.should_see("headroom · Attenuation trim=12 dB")
                finally:
                    if user.client is not None:
                        user.client.delete()

    asyncio.run(open_frequency_plan())


def test_example_opens_and_trades_against_the_same_brief(tmp_path: Path) -> None:
    raw = EXAMPLE.read_text(encoding="utf-8")
    assert raw == rf.serialize_system_suite(build.baseline())
    opened = WorkbenchSession().prepare_open_json_payload(raw, filename=EXAMPLE.name)
    assert opened["kind"] == "suite"
    assert opened["eval_error"] is None
    suite_a = opened["suite"]
    suite_b = rf.load_system_suite(rf.save_system_suite(build.alternative(suite_a), tmp_path / EXAMPLE.name))
    assert suite_a.lineage_id == suite_b.lineage_id
    assert suite_a.brief == suite_b.brief
    assert suite_a.designs == suite_b.designs
    assert [definition.design.coherence.n_channels for definition in suite_a.designs] == [2, 2, 4]

    trade = rf.compare_suites(suite_a, suite_b)
    assert trade.record_a.suite_run_id == opened["record"].suite_run_id
    for record, crossovers in [(trade.record_a, (1.0e9, 6.15e9)), (trade.record_b, (1.05e9, 6.25e9))]:
        sweep = record.routing_by_service["survey"]
        assert sweep.is_fully_allocated
        assert sweep.normalized_union_hz == [(5e6, 18e9)]
        assert [seam["seam_freq_hz"] for seam in sweep.seams] == list(crossovers)
        rows = {row.row_id: row for row in record.governing_rows}
        assert rows["builtin:concurrent:tuner_assignment"].status == rf.ComplianceStatus.PASS
        for row in record.governing_rows:
            if row.method in {"joint_acquisition", "instantaneous_window", "external_obligation"}:
                assert row.status == rf.ComplianceStatus.UNEVALUATED
        assert rows["seam_wide"].status == rf.ComplianceStatus.UNEVALUATED
        for row_id in ("mds_direct", "mds_mid", "mds_high", "sfdr3_direct", "sfdr3_mid", "sfdr3_high", "power", "seam_mds"):
            assert rows[row_id].status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED
            assert rows[row_id].signed_margin > 0.0
        power = {summary.case_id: summary.nominal_estimate_w for summary in record.power_summaries}
        assert power == {"survey": 70.0, "concurrent": 74.0}

    mid_sfdr = next(row for row in trade.sampled_comparisons if row.requirement_id == "sfdr3_mid")
    assert mid_sfdr.extremum_delta_b_minus_a > 3.0
    assert all(row.paired_points and not row.missing_pair_reasons for row in trade.sampled_comparisons)
    replay = rf.replay_suite_bundle(rf.create_suite_replay_bundle(trade, suite_a, suite_b))
    assert replay.reconciled
    assert not replay.discrepancies


def test_exact_sample_and_member_coherence_calculations() -> None:
    suite = rf.load_system_suite(EXAMPLE)
    record = rf.evaluate_suite(suite)
    for board, definition, freq_hz, adc_hz in zip(
        BOARDS, suite.designs, (5e6, 1.025e9, 18e9), (5e6, 450e6, 800e6), strict=True,
    ):
        doc = definition.design
        active = rf.apply_agc_state(doc.chain, doc.agc_states[0])
        matching_rbw = active.model_copy(update={"rbw_hz": 10e3, "rtbw_hz": 2e6, "snr_min_db": 10.0})
        direct = rf.evaluate_cascade(
            matching_rbw, np.array([freq_hz]), temp_c=55.0, p_avail_s_dbm=-75.0,
            gamma_s=0j, t_ant_k=290.0, t_ant_im_k=290.0,
        )
        for metric, value in [("mds", direct.mds_rbw_dbm[0]), ("sfdr3", direct.sfdr3_thermal_db[0])]:
            trace = next(
                trace for trace in record.sample_traces
                if trace.requirement_id == f"{metric}_{board.key}" and trace.temp_c == 55.0
            )
            point = next(point for point in trace.points if point.freq_hz == freq_hz)
            assert point.instance_id == board.key
            assert point.value == pytest.approx(value, abs=1e-9)

        member, _, coherence, _, _ = rf.evaluate_design_with_details(
            doc, forced_eval_grid_hz=np.array(sorted([freq_hz, board.reference_hz])),
        )
        assert coherence.array_mode == "simultaneous"
        assert coherence.n_channels == board.channels
        warm = coherence.corner_results[55.0]
        # SPEC §8.3 uses half the member RTBW for RF delay and actual ADC input frequency for clock skew.
        delay_spread_s = np.ptp(board.rf_delay_ps) * 1e-12
        skew_spread_s = (np.ptp(board.clock_skew_ps) + 30 * 0.15) * 1e-12
        np.testing.assert_allclose(warm.rf_coax_slope_phase_deg, 360 * (doc.scenario.rtbw_hz / 2) * delay_spread_s)
        index = list(warm.freqs_rf_hz).index(freq_hz)
        assert warm.clock_skew_phase_deg[index] == pytest.approx(360 * adc_hz * skew_spread_s)
        headroom = member.metrics["ADC_CLIPPING_HEADROOM"]
        assert headroom.freqs_hz == [board.reference_hz]
        assert headroom.evaluated_temps_c == [55.0]
        assert headroom.values[0] > 6.0


def test_guarded_windows_use_a_fixed_lo_and_branch_per_dwell() -> None:
    suite = rf.load_system_suite(EXAMPLE)
    probes = (
        [(5e6, 1.25e6), (100e6, 55e6), (1e9, 55e6), (1.05e9, 55e6)],
        [(center, 55e6) for center in (1e9, 1.05e9, 1.25e9, 6.15e9, 6.25e9)],
        [(center, 55e6) for center in (6.15e9, 6.25e9, 7.75e9, 18e9)],
    )
    for definition, dwells, if_hz in zip(suite.designs, probes, (None, 450e6, 800e6), strict=True):
        for center_hz, half_window_hz in dwells:
            stages = []
            for stage in definition.design.chain.stages:
                if isinstance(stage, rf.SwitchedBank):
                    stage = stage.model_copy(update={"active_branch_id": stage.select_branch_for_freq(center_hz).branch_id})
                if isinstance(stage, rf.Mixer) and stage.lo_mode == "tuned_if":
                    stage = stage.model_copy(update={
                        "lo_mode": "fixed_lo", "lo_freq_hz": center_hz + stage.if_freq_hz, "if_freq_hz": None,
                    })
                stages.append(stage)
            chain = definition.design.chain.model_copy(update={"stages": stages})
            grid = np.linspace(center_hz - half_window_hz, center_hz + half_window_hz, 17)
            placement = rf.compute_frequency_plan_summary(chain, grid, occupied_window_hz=2 * half_window_hz)
            adc_center_hz = center_hz if if_hz is None else if_hz
            assert placement["adc"]["input_span_hz"] == pytest.approx(
                (adc_center_hz - half_window_hz, adc_center_hz + half_window_hz),
            )
            assert placement["adc"]["nyquist_zones"] == [1]
            assert not placement["adc"]["exceeds_adc_bw"]
            cascade = rf.evaluate_cascade(chain, grid, temp_c=25.0, p_avail_s_dbm=-75.0)
            assert np.ptp(cascade.g_t_tot_db) < 2.0
