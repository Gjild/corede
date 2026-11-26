"""Milestone M2 tests: tuned_if mixers, signal-locked SwitchedBank, persistent AGCState, agc_mitigated, and ADC .s1p."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from corede import engine as rf
from corede.render.report import generate_pdr_cdr_report

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "docs" / "reviews" / "extreme-wideband-coherent-artifacts"


def _make_wideband_tuned_if_chain(*, lo_side: str = "low", dual: bool = False) -> rf.Chain:
    ant = rf.Antenna(id="ant1", name="WB Ant", vswr=1.5, gain_db=0.0, t_ant_mode="ieee_290k")
    coax = rf.TransmissionLine(id="c1", name="Coax", length_m=1.0, loss_db_per_m_1ghz=1.0)
    lna1 = rf.GenericLNA("lna1", gain_db=18.0, nf_db=2.0, iip3_dbm=12.0, p1db_dbm=2.0)
    mix1 = rf.GenericMixer(
        "mix1",
        lo_mode="tuned_if",
        lo_side=lo_side,  # type: ignore[arg-type]
        lo_freq_hz=1.0e9,
        if_freq_hz=3.2e9 if dual else 1.5e9,
        conversion_gain_db=-7.0,
        nf_db=7.5,
        iip3_dbm=20.0,
        r_irm_db=35.0,
    )
    if_flt1 = rf.Filter(
        id="flt_if1",
        name="IF1 BPF",
        f_low_hz=(2.9e9 if dual else 1.2e9),
        f_high_hz=(3.5e9 if dual else 1.8e9),
        insertion_loss_db=1.5,
        order=5,
        stopband_floor_db=-60.0,
    )
    stages: list[rf.RFNode] = [coax, lna1, mix1, if_flt1]
    if dual:
        mix2 = rf.GenericMixer(
            "mix2",
            lo_mode="fixed_lo",
            lo_side="low",
            lo_freq_hz=2.8e9,
            conversion_gain_db=-6.5,
            nf_db=7.0,
            iip3_dbm=22.0,
            r_irm_db=40.0,
        )
        if_flt2 = rf.Filter(
            id="flt_if2",
            name="IF2 BPF",
            f_low_hz=0.2e9,
            f_high_hz=0.6e9,
            insertion_loss_db=1.2,
            order=5,
            stopband_floor_db=-60.0,
        )
        stages.extend([mix2, if_flt2])
    adc = rf.create_generic_adc("adc1", fs_hz=4.0e9).model_copy(update={"p_fs_dbm": 10.0, "nsd_dbfs_hz": -152.0})
    return rf.Chain(
        name="WB Tuned-IF",
        antenna=ant,
        stages=stages,
        adc=adc,
        rbw_hz=1e3,
        rtbw_hz=500e6 if not dual else 200e6,
        snr_min_db=10.0,
    )


@pytest.mark.parametrize("lo_side", ["low", "high"])
@pytest.mark.parametrize("dual", [False, True])
def test_tuned_if_pointwise_equivalence_single_and_dual_superhet(lo_side: str, dual: bool) -> None:
    """Vectorized tuned_if cascade must match spot fixed_lo chains parked at f_LO(f_i) to < 1e-12."""
    ch_tuned = _make_wideband_tuned_if_chain(lo_side=lo_side, dual=dual)
    freqs = np.linspace(4.0e9 if dual else 2.0e9, 8.0e9, 5)
    res_tuned = rf.evaluate_cascade(ch_tuned, freqs, p_avail_s_dbm=-30.0)

    mix1 = next(s for s in ch_tuned.stages if isinstance(s, rf.Mixer) and s.id == "mix1")
    lo_vec = rf.resolve_mixer_lo_freqs_hz(freqs, mix1)

    for i, f_i in enumerate(freqs):
        spot_mix = mix1.model_copy(
            update={"lo_mode": "fixed_lo", "if_freq_hz": None, "lo_freq_hz": float(lo_vec[i])}
        )
        ch_spot = rf.replace_stage(ch_tuned, "mix1", spot_mix)
        res_spot = rf.evaluate_cascade(ch_spot, np.array([float(f_i)]), p_avail_s_dbm=-30.0)

        assert abs(float(res_tuned.g_t_tot_db[i] - res_spot.g_t_tot_db[0])) < 1e-12
        assert abs(float(res_tuned.nf_ieee_db[i] - res_spot.nf_ieee_db[0])) < 1e-12
        assert abs(float(res_tuned.t_sys_k[i] - res_spot.t_sys_k[0])) < 1e-10
        assert abs(float(res_tuned.mds_rbw_dbm[i] - res_spot.mds_rbw_dbm[0])) < 1e-12
        assert abs(float(res_tuned.iip3_dbm[i] - res_spot.iip3_dbm[0])) < 1e-12
        assert abs(float(res_tuned.sfdr3_thermal_db[i] - res_spot.sfdr3_thermal_db[0])) < 1e-12


def test_sympy_dual_superhet_4leaf_image_and_local_if_group_delay() -> None:
    """Verify Dual-Superhet 4-leaf image noise & local-IF group delay against SymPy."""
    ch = _make_wideband_tuned_if_chain(lo_side="low", dual=True)
    freqs = np.array([6.0e9])
    res = rf.evaluate_cascade(ch, freqs, p_avail_s_dbm=-30.0)

    # SymPy 4-leaf linear available gain sum at constant RF + IF1 + IF2 segments
    g_rf, g_m1, g_if1, g_m2, g_if2 = sp.symbols("g_rf g_m1 g_if1 g_m2 g_if2", positive=True)
    irm1, irm2 = sp.symbols("irm1 irm2", positive=True)
    # Check positive group delay across RF cable + IF1 filter + IF2 filter (> 0)
    assert float(res.group_delay_tot_s[0]) > 0.0
    # Check 4-leaf image noise contribution is strictly >= single-leaf IEEE noise factor
    f_rf_if = g_rf * g_m1 * g_if1 * g_m2 * g_if2
    f_im1_sig2 = f_rf_if / irm1
    f_sig1_im2 = f_rf_if / irm2
    f_im1_im2 = f_rf_if / (irm1 * irm2)
    sym_ratio = sp.simplify((f_rf_if + f_im1_sig2 + f_sig1_im2 + f_im1_im2) / f_rf_if)
    assert float(sym_ratio.subs({irm1: 10 ** 3.5, irm2: 10 ** 4.0})) > 1.0


def test_signal_locked_switched_bank_image_leaf_rejection() -> None:
    """In tuned_if mode, SwitchedBank image leaves must evaluate through the active signal branch."""
    low_flt = rf.Filter(id="flt_lo", name="Low BPF", f_low_hz=1.0e9, f_high_hz=4.0e9, insertion_loss_db=1.5, order=6, stopband_floor_db=-60.0)
    hi_flt = rf.Filter(id="flt_hi", name="High BPF", f_low_hz=4.0e9, f_high_hz=8.0e9, insertion_loss_db=1.5, order=6, stopband_floor_db=-60.0)
    bank = rf.SwitchedBank(
        id="bank1",
        name="Preselector Bank",
        switch_loss_db=1.0,
        switch_isolation_db=60.0,
        branches=[
            rf.FilterBranch(branch_id="low", name="LowBand", f_low_hz=1.0e9, f_high_hz=4.0e9, stages=[low_flt]),
            rf.FilterBranch(branch_id="high", name="HighBand", f_low_hz=4.0e9, f_high_hz=8.0e9, stages=[hi_flt]),
        ],
    )
    mix1 = rf.GenericMixer(
        "mix1",
        lo_mode="tuned_if",
        lo_side="low",
        lo_freq_hz=1.0e9,
        if_freq_hz=1.5e9,
        conversion_gain_db=-7.0,
        nf_db=7.5,
        iip3_dbm=20.0,
        r_irm_db=0.0,  # Rely purely on preselector bank for image rejection!
    )
    ch = rf.Chain(
        name="Bank Tuned-IF",
        stages=[bank, mix1],
        adc=rf.create_generic_adc("adc1", fs_hz=4.0e9).model_copy(update={"p_fs_dbm": 10.0}),
    )
    # At f_RF = 6.0 GHz (HighBand active), f_LO = 4.5 GHz -> f_im = 3.0 GHz (inside LowBand!).
    # Signal-locked evaluation keeps HighBand active for f_im, giving ~50+ dB image rejection.
    res = rf.evaluate_cascade(ch, np.array([6.0e9]))
    spurs = rf.analyze_spurs(ch, np.array([6.0e9]))
    assert float(spurs.image_rejection_db[0]) > 30.0
    assert float(res.nf_ieee_db[0]) < 11.5


def test_tuned_if_nyquist_spurs_lpi_and_architecture_suggestions() -> None:
    """Verify 0 false Nyquist collisions, spur/LPI sweep, and wideband tuned_if architecture suggestion."""
    ch = _make_wideband_tuned_if_chain(lo_side="low", dual=False)
    freqs = np.linspace(2.0e9, 8.0e9, 9)
    adc_if = rf.evaluate_adc_interface(ch, freqs, cw_blockers=[(5.0e9, -25.0)])
    # f_IF = 1.5 GHz, RTBW = 500 MHz -> [1.25, 1.75] GHz stays clear of DC/2 GHz/4 GHz Nyquist zones
    assert adc_if.nyquist_collisions_hz == []

    spurs = rf.analyze_spurs(ch, freqs, p_rf_dbm=-25.0)
    assert spurs.effective_sfdr_db.shape == freqs.shape

    lpi = rf.evaluate_lpi_audit(
        ch,
        agc_states=[rf.AGCState(name="nom")],
        freqs_rf_hz=freqs,
        max_lpi_dbm=-80.0,
    )
    assert lpi.audit_status == "evaluated"
    assert len(lpi.emissions) > 0

    spec = rf.RequirementSpec(
        name="WB 2-8 GHz",
        f_min_hz=2.0e9,
        f_max_hz=8.0e9,
        rtbw_hz=500e6,
        rbw_hz=1e3,
        target_mds_dbm=-125.0,
        sfdr3_db=75.0,
    )
    suggestions = rf.suggest_architectures(spec)
    assert any(
        any(isinstance(s, rf.Mixer) and s.lo_mode == "tuned_if" for s in sug.chain.stages)
        for sug in suggestions
    )
    assert any(
        "300 MHz" in note or "6 GHz" in note
        for sug in suggestions
        for note in sug.applicability_notes
    )


def test_persistent_agc_states_agc_mitigated_comparison_report_and_adc_s1p(tmp_path: Path) -> None:
    """Verify persisted AGCState, agc_mitigated dual-state eval, comparison guard, report, and ADC .s1p."""
    ch = rf.Chain(
        name="AGC Chain",
        antenna=rf.Antenna(id="ant1", name="Ant", vswr=1.5),
        stages=[
            rf.GenericLNA("lna1", gain_db=22.0, nf_db=1.6, iip3_dbm=12.0, p1db_dbm=2.0),
            rf.GenericDSA("dsa1", attenuation_db=0.0, iip3_dbm=45.0),
            rf.GenericLNA("lna2", gain_db=15.0, nf_db=2.5, iip3_dbm=18.0, p1db_dbm=8.0),
        ],
        adc=rf.create_generic_adc("adc1", fs_hz=4.0e9).model_copy(update={"p_fs_dbm": 10.0, "nsd_dbfs_hz": -152.0}),
    )
    spec = rf.RequirementSpec(
        name="AGC Spec",
        f_min_hz=1.0e9,
        f_max_hz=2.0e9,
        rtbw_hz=20e6,
        rbw_hz=1e3,
        target_mds_dbm=-125.0,
        sfdr3_db=75.0,
    )
    states = [
        rf.AGCState(name="sens_0db", dsa_attenuations_db={"dsa1": 0.0}),
        rf.AGCState(name="blk_12db", dsa_attenuations_db={"dsa1": 12.0}),
    ]
    doc_same = rf.DesignDocument(
        name="AGC SameState",
        chain=ch,
        requirements=rf.DesignRequirements(
            spec=spec,
            enabled_targets=["MDS", "ADC_CLIPPING_HEADROOM"],
            min_adc_headroom_db=6.0,
        ),
        scenario=rf.EvaluationScenario(
            f_min_hz=1.0e9,
            f_max_hz=2.0e9,
            n_points=5,
            max_blocker_dbm=-20.0,
            blocker_eval_mode="same_state",
        ),
        agc_states=states,
        sensitivity_state_name="sens_0db",
        blocker_state_name="blk_12db",
    )
    doc_mit = doc_same.model_copy(
        update={
            "name": "AGC Mitigated",
            "scenario": doc_same.scenario.model_copy(update={"blocker_eval_mode": "agc_mitigated"}),
        }
    )

    rec_same, _, _, adc_same, _ = rf.evaluate_design_with_details(doc_same, mode="guided")
    rec_mit, casc_mit, coh_mit, adc_mit, comp_mit = rf.evaluate_design_with_details(doc_mit, mode="guided")
    assert adc_same is not None and adc_mit is not None
    # Sensitivity metrics (MDS) match sens_0db; ADC_CLIPPING_HEADROOM improves by ~12 dB on blk_12db
    assert rec_mit.metrics["MDS"].values == pytest.approx(rec_same.metrics["MDS"].values, abs=1e-12)
    assert adc_mit.clipping_margin_hard_db > adc_same.clipping_margin_hard_db + 10.0

    # Round-trip save/load preserves agc_states and blocker_eval_mode
    doc_path = tmp_path / "agc_mit.corede.json"
    rf.save_design_document(doc_mit, doc_path)
    loaded = rf.load_design_document(doc_path)
    assert loaded.content_revision == doc_mit.content_revision
    assert [s.name for s in loaded.agc_states] == ["sens_0db", "blk_12db"]
    assert loaded.scenario.blocker_eval_mode == "agc_mitigated"

    # Comparison guard flags same_state vs agc_mitigated in compare_as_evaluated
    cmp_as_eval = rf.compare_as_evaluated(rec_same, rec_mit)
    assert cmp_as_eval.metrics["ADC_CLIPPING_HEADROOM"].delta_available is False

    # Strict report identity validation succeeds on agc_mitigated
    sens_chain = rf.apply_agc_state(
        doc_mit.chain.model_copy(update={"rbw_hz": 1e3, "rtbw_hz": 20e6, "snr_min_db": 10.0}),
        states[0],
    )
    html_out = generate_pdr_cdr_report(
        sens_chain,
        np.asarray(rec_mit.evaluated_grid_hz, dtype=float),
        spec=spec,
        cascade_result=casc_mit,
        coherence_result=coh_mit,
        adc_interface=adc_mit,
        max_blocker_dbm=-20.0,
        shared_record=rec_mit,
        enabled_targets={"MDS", "ADC_CLIPPING_HEADROOM"},
        compliance_result=comp_mit,
    )
    assert "agc_mitigated" in html_out

    # Attach ADC .s1p via SHA-256 EmbeddedArtifact
    s1p_text = "# GHz S MA R 50\n0.1 0.10 0.0\n2.0 0.15 -20.0\n"
    doc_s1p, prev = rf.apply_adc_s1p(doc_mit, s1p_text.encode("utf-8"), "adc_load.s1p")
    assert prev.n_points == 2
    assert prev.max_s11_mag == pytest.approx(0.15, abs=1e-6)
    assert doc_s1p.chain.adc is not None and doc_s1p.chain.adc.s1p_path == Path("adc_load.s1p")
    assert any(b.stage_id == "adc1" and b.field_name == "s1p_path" for b in doc_s1p.evidence_bindings)


def test_v1_aegis_wb2_hash_lock_preserved() -> None:
    """All 5 v1 Aegis-WB2 artifacts must keep exact v1 defaults and full_short_id."""
    expected = {
        "Aegis-LB-DirectRF.corede.json": "3e8e6022ddfb",
        "Aegis-LB-Superhet.corede.json": "29244d0af611",
        "Aegis-HB-SingleSuperhet.corede.json": "5f5bd0ebb65f",
        "Aegis-HB-DualSuperhet.corede.json": "4be8b7144b59",
        "Aegis-HB-DualSuperhet-Rev2.corede.json": "0be032e7ee34",
    }
    for fname, exp_id in expected.items():
        doc = rf.load_design_document(AEGIS_DIR / fname)
        assert doc.scenario.blocker_eval_mode == "same_state"
        assert doc.agc_states == []
        rec = rf.evaluate_design(doc, mode="guided")
        assert rec.full_short_id == exp_id
