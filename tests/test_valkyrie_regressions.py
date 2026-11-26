"""Regression tests for bugs uncovered during the Valkyrie-16X stress trial."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx2
import numpy as np
import pytest
from nicegui import core, ui
from nicegui.testing.general import prepare_simulation
from nicegui.testing.user import User

from corede.engine import (
    ADC,
    AGCState,
    Antenna,
    Chain,
    ConservatismConfig,
    DSA,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    Fidelity,
    GenericLO,
    LNA,
    RequirementSpec,
    compare_common_scenario_with_details,
    evaluate_design,
    evaluate_design_with_details,
    replay_comparison,
    save_design_document,
    load_design_document,
)
from corede.render import generate_pdr_cdr_report, plot_pll_phase_noise_mask
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_multicorner_pulsed_elint_report_identity(tmp_path: Path) -> None:
    """Multi-corner Pulsed-ELINT evaluation must populate cascade extra identity for report generation."""
    chain = Chain(
        name="ELINT-MultiCorner",
        antenna=Antenna(id="ant1", t_ant_mode="ieee_290k"),
        stages=[LNA(id="lna1", gain_db=18.0, nf_db=1.5, iip3_dbm=15.0, p1db_dbm=3.0)],
        adc=ADC(id="adc1", fs_hz=2.0e9, p_fs_dbm=10.0, nsd_dbfs_hz=-155.0),
        rbw_hz=2e3,
        rtbw_hz=500e6,
        snr_min_db=10.0,
    )
    spec = RequirementSpec(
        name="ELINT-Spec",
        f_min_hz=2.0e9,
        f_max_hz=4.0e9,
        rtbw_hz=500e6,
        rbw_hz=2e3,
        pulse_width_s=50e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=1,
        target_elint_mds_dbm=-82.0,
    )
    doc = DesignDocument(
        name="ELINT-MultiCorner",
        chain=chain,
        requirements=DesignRequirements(spec=spec, enabled_targets=["ELINT_MDS"]),
        scenario=EvaluationScenario(
            f_min_hz=2.0e9,
            f_max_hz=4.0e9,
            n_points=5,
            rbw_hz=2e3,
            rtbw_hz=500e6,
            temp_corners_c=(-40.0, 25.0, 85.0),
            max_blocker_dbm=-20.0,
        ),
    )
    record, casc, coh, adc_res, comp = evaluate_design_with_details(doc, mode="guided")
    assert casc.eval_identity is not None
    assert casc.eval_identity.extra.get("pulse_width_s") == pytest.approx(50e-9)

    out_html = tmp_path / "elint_report.html"
    html = generate_pdr_cdr_report(
        doc.chain,
        np.asarray(record.evaluated_grid_hz, dtype=float),
        spec=doc.requirements.spec,
        conservatism=doc.scenario.conservatism,
        temp_corners_c=tuple(casc.evaluated_temp_corners_c),
        p_avail_s_dbm=float(doc.scenario.effective_p_avail_s_dbm),
        cascade_result=casc,
        coherence_result=coh,
        adc_interface=adc_res,
        max_blocker_dbm=float(doc.scenario.max_blocker_dbm),
        shared_record=record,
        enabled_targets=set(doc.requirements.enabled_targets),
        compliance_result=comp,
        output_path=out_html,
    )
    assert out_html.exists() and len(html) > 1000


def test_agc_mitigated_eval_id_deterministic_across_scratch_roots(tmp_path: Path) -> None:
    """agc_mitigated evaluation must produce identical Eval IDs across distinct scratch directories."""
    s2p = REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p"
    chain = Chain(
        name="AGC-Det",
        antenna=Antenna(id="ant1"),
        stages=[
            LNA(id="lna1", fidelity=Fidelity.SPARAM, s2p_path=s2p, gain_db=15.0, nf_db=1.5, bypass_loss_db=1.5),
            DSA(id="dsa1", attenuation_db=0.0),
        ],
        adc=ADC(id="adc1", fs_hz=2.0e9, p_fs_dbm=10.0, nsd_dbfs_hz=-155.0),
    )
    doc = DesignDocument(
        name="AGC-Det",
        chain=chain,
        requirements=DesignRequirements(
            spec=RequirementSpec(name="S", f_min_hz=2.0e9, f_max_hz=4.0e9, rtbw_hz=100e6, rbw_hz=1e3),
            enabled_targets=["ADC_CLIPPING_HEADROOM"],
            min_adc_headroom_db=6.0,
        ),
        scenario=EvaluationScenario(
            f_min_hz=2.0e9,
            f_max_hz=4.0e9,
            n_points=5,
            blocker_eval_mode="agc_mitigated",
            max_blocker_dbm=-10.0,
            conservatism=ConservatismConfig.nominal(),
        ),
        agc_states=[
            AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
            AGCState(name="blk", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
        ],
        sensitivity_state_name="high_gain",
        blocker_state_name="blk",
    )
    p, unres = save_design_document(doc, tmp_path / "agc.corede.json", embed_external_artifacts=True)
    assert not unres
    loaded = load_design_document(p)

    rec1 = evaluate_design(loaded, mode="guided", scratch_root=tmp_path / "scratch_1")
    rec2 = evaluate_design(loaded, mode="guided", scratch_root=tmp_path / "scratch_2")
    assert rec1.full_evaluation_id == rec2.full_evaluation_id

    cmp_rec, *_ = compare_common_scenario_with_details(
        loaded,
        loaded,
        common_scenario=loaded.scenario,
        governing_targets=loaded.requirements,
        embed_snapshots=True,
    )
    rep = replay_comparison(cmp_rec)
    assert rep.reconciled and not rep.discrepancies


def test_antenna_custom_t_ant_k_and_domain_freshness() -> None:
    """WorkbenchSession.update_antenna accepts t_ant_k and is_domain_fresh tracks cache validity."""
    session = WorkbenchSession()
    sl = session.open_preset("Direct-RF Shelter LNA (L/S-Band)", evaluate=True)
    assert not session.is_domain_fresh(sl.slot_id, "spurs")
    session.ensure_domain(sl.slot_id, "spurs")
    assert session.is_domain_fresh(sl.slot_id, "spurs")

    session.update_antenna(sl.slot_id, {"t_ant_mode": "custom", "t_ant_k": 550.0})
    assert sl.doc.chain.antenna is not None
    assert sl.doc.chain.antenna.t_ant_mode == "custom"
    assert sl.doc.chain.antenna.t_ant_k == pytest.approx(550.0)
    assert not session.is_domain_fresh(sl.slot_id, "spurs")


def test_pll_plot_vertical_spacing_no_overlap() -> None:
    """plot_pll_phase_noise_mask with scan_trade uses sufficient vertical spacing/height."""
    from corede.engine import PLLLoopBWSweepResult

    lo = GenericLO("lo1", freq_hz=5.0e9, f_loop_hz=100e3)
    trade = PLLLoopBWSweepResult(
        f_loop_hz=np.array([50e3, 100e3, 500e3]),
        pll_lock_time_s=np.array([80e-6, 40e-6, 8e-6]),
        scan_rate_thz_s=np.array([1.0, 2.0, 4.0]),
        nf_deg_recip_db=np.array([0.1, 0.2, 0.5]),
        p_recip_rbw_dbm=np.array([-130.0, -129.0, -125.0]),
        feasible_mask=np.array([True, True, True]),
    )
    fig = plot_pll_phase_noise_mask(lo, f_loop_sweep=[50e3, 100e3, 500e3], scan_trade=trade)
    assert fig.layout.height >= 620


def test_stage_drawer_mounts_controls_on_stage_click() -> None:
    """Clicking a stage card in Design & Ladder must mount populated controls inside the right drawer."""
    async def _run() -> None:
        if not core.app.config.has_run_config:
            prepare_simulation()
        import corede.ui.app  # noqa: F401

        async with core.app.router.lifespan_context(core.app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(core.app),
                base_url="http://test",
            ) as client:
                user = User(client)
                await user.open("/")
                await user.should_see("Design & Ladder")
                await user.should_see("Click any stage card to edit")
                stage_cards = list(user.find(kind=ui.card).elements)
                lna_card = next(
                    c for c in stage_cards if c.props.get("data-stage-id") not in (None, "__ant__", "__adc__")
                )
                sid = lna_card.props["data-stage-id"]
                click_listener = next(
                    el for el in lna_card._event_listeners.values() if el.type == "click"
                )
                with lna_card:
                    click_listener.handler()
                await user.should_see(f"Edit Stage: {sid}")
                await user.should_see("Parameter Evidence & Active Solver Source")

    asyncio.run(_run())
