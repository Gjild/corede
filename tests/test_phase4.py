"""Phase 4 Verification Suite: Hardware-Readiness Overlays, Monte Carlo, Tornado & PDR/CDR Reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import skrf

from corede.designs.presets.elint_dual_superhet import elint_dual_superhet_chain
from corede.designs.presets.sub6_baseline import direct_rf_shelter_chain
from corede.engine import (
    DSA,
    LNA,
    ButterworthFilter,
    Chain,
    CoaxCable,
    ConservatismConfig,
    Fidelity,
    GenericDSA,
    GenericLNA,
    GenericMixer,
    Mixer,
    SupplyRail,
    apply_evb_overlays,
    apply_tuning_snapshot_yaml,
    compute_supply_rail_rollup,
    deembed_2x_thru,
    diff_before_after_evb,
    evaluate_cascade,
    evaluate_lpi_audit,
    export_tuning_snapshot_yaml,
    load_part,
    run_monte_carlo,
    run_oat_tornado,
)
from corede.render import (
    build_supply_rail_table,
    format_supply_rail_table_html,
    format_supply_rail_table_text,
    generate_pdr_cdr_report,
    plot_monte_carlo_distributions,
    plot_tornado_risk,
)

ROOT = Path(__file__).resolve().parent.parent
PARTS_DIR = ROOT / "src" / "corede" / "parts"


# ---------------------------------------------------------------------------
# 1. EVB Overlay Loader, Monotonic Fidelity, Thru De-embedding & Snapshots
# ---------------------------------------------------------------------------
def test_deembed_2x_thru_recovers_unity_and_intrinsic_dut() -> None:
    """Symmetric 2x-thru de-embedding recovers exact unity thru and embedded COTS DUT."""
    thru_path = PARTS_DIR / "evb" / "evb_2x_thru.s2p"
    fixture_dut_path = PARTS_DIR / "evb" / "lna_wb_2_18g_evb_fixture.s2p"
    intrinsic_dut_path = PARTS_DIR / "cots" / "lna_wb_2_18g.s2p"

    # 1. Self de-embedding: deembed(thru, thru) == ideal unity I
    unity = deembed_2x_thru(thru_path, thru_path)
    s_u = unity.s
    assert np.max(np.abs(s_u[:, 1, 0] - 1.0)) < 1e-11
    assert np.max(np.abs(s_u[:, 0, 1] - 1.0)) < 1e-11
    assert np.max(np.abs(s_u[:, 0, 0])) < 1e-11
    assert np.max(np.abs(s_u[:, 1, 1])) < 1e-11

    # 2. Fixture-embedded DUT recovers intrinsic COTS LNA S2P to < 1e-9 dB
    recovered = deembed_2x_thru(fixture_dut_path, thru_path)
    net_intr = skrf.Network(str(intrinsic_dut_path))
    s21_rec_db = 20.0 * np.log10(np.abs(recovered.s[:, 1, 0]))
    s21_intr_db = 20.0 * np.log10(np.abs(net_intr.s[:, 1, 0]))
    assert np.max(np.abs(s21_rec_db - s21_intr_db)) < 1e-9
    assert np.max(np.abs(recovered.s - net_intr.s)) < 1e-10


def test_load_part_evb_overlay_monotonic_fidelity_and_csvs() -> None:
    """load_part() upgrades fidelity monotonically, parses 1D/2D CSVs, power_rails, and thru."""
    base_yaml = PARTS_DIR / "cots" / "lna_wb_2_18g.yaml"
    evb_yaml = PARTS_DIR / "evb" / "lna_wb_2_18g_evb.yaml"
    thru_s2p = PARTS_DIR / "evb" / "evb_2x_thru.s2p"

    base_part = load_part(base_yaml)
    assert base_part.fidelity == Fidelity.SPARAM
    assert base_part.effective_dc_power_w() == pytest.approx(0.55)

    evb_part = load_part(base_yaml, evb_yaml, deembed_thru_s2p=thru_s2p)
    assert isinstance(evb_part, LNA)
    assert evb_part.fidelity == Fidelity.EVB_MEASURED
    assert evb_part.nf_vs_freq_hz is not None and len(evb_part.nf_vs_freq_hz) == 9
    assert evb_part.iip3_vs_freq_hz is not None and len(evb_part.iip3_vs_freq_hz) == 9
    assert evb_part.sfdr_vs_freq_power is not None and len(evb_part.sfdr_vs_freq_power) == 8
    assert evb_part.power_rails is not None and len(evb_part.power_rails) == 2
    assert evb_part.am_pm_deg_at_p1db == pytest.approx(2.8)
    assert evb_part.evb_deembedded_thru == thru_s2p.resolve()

    # Check EVB_THRU_DEEMBEDDED warning & measured NF/IIP3 CSV curves active in cascade
    ch = Chain(name="evb_test", stages=[evb_part])
    res = evaluate_cascade(ch, np.array([2e9, 10e9, 18e9]))
    assert any(w.code == "EVB_THRU_DEEMBEDDED" and w.stage_id == evb_part.id for w in res.warnings)
    # Linear interpolation NF at 2 GHz is ~1.25 dB vs 18 GHz ~2.05 dB
    assert res.nf_ieee_db[0] == pytest.approx(1.25, abs=0.05)
    assert res.nf_ieee_db[-1] == pytest.approx(2.05, abs=0.05)


def test_state_s2p_paths_selection(tmp_path: Path) -> None:
    """State-mapped .s2p dict on DSA picks the exact attenuation .s2p during evaluation."""
    freqs = np.array([1e9, 2e9])
    for att in (0.0, 10.0):
        s = np.zeros((2, 2, 2), dtype=np.complex128)
        s[:, 1, 0] = 10.0 ** (-(att + 1.0) / 20.0)
        s[:, 0, 1] = s[:, 1, 0]
        net = skrf.Network(frequency=skrf.Frequency.from_f(freqs, unit="Hz"), s=s, z0=50.0)
        net.write_touchstone(str(tmp_path / f"dsa_{int(att)}db"))

    dsa = GenericDSA("dsa_state", attenuation_db=10.0, min_loss_db=0.5).model_copy(
        update={
            "fidelity": Fidelity.EVB_MEASURED,
            "state_s2p_paths": {
                "0": tmp_path / "dsa_0db.s2p",
                "10": tmp_path / "dsa_10db.s2p",
            },
        }
    )
    res10 = evaluate_cascade(Chain(name="state10", stages=[dsa]), freqs)
    assert res10.g_t_tot_db[0] == pytest.approx(-11.0, abs=1e-4)

    dsa0 = dsa.model_copy(update={"attenuation_db": 0.0})
    res0 = evaluate_cascade(Chain(name="state0", stages=[dsa0]), freqs)
    assert res0.g_t_tot_db[0] == pytest.approx(-1.0, abs=1e-4)


def test_tuning_snapshot_yaml_roundtrip_and_orphan_warning(tmp_path: Path) -> None:
    """YAML snapshots preserve .s2p gain_delta_db contract and warn on orphan stage IDs."""
    lna_sp = load_part(PARTS_DIR / "cots" / "lna_wb_2_18g.yaml").model_copy(
        update={"id": "lna1", "gain_delta_db": -1.25}
    )
    dsa = GenericDSA("dsa1", attenuation_db=7.5)
    ch = Chain(name="snap_test", stages=[lna_sp, dsa])

    snap_path = tmp_path / "tuning.yaml"
    yaml_txt = export_tuning_snapshot_yaml(ch, path=snap_path)
    assert "gain_db" not in yaml_txt  # .s2p stage gain_db must not be exported
    assert "gain_delta_db: -1.25" in yaml_txt

    # Reset target chain and verify roundtrip + orphan warning after deleting dsa1
    lna_reset = lna_sp.model_copy(update={"gain_delta_db": 0.0})
    ch_missing_dsa = Chain(name="snap_modified", stages=[lna_reset])
    applied, warns = apply_tuning_snapshot_yaml(ch_missing_dsa, snap_path)
    assert applied.stages[0].gain_delta_db == pytest.approx(-1.25)
    assert any(w.code == "SNAPSHOT_ORPHAN_STAGE_ID" and w.stage_id == "dsa1" for w in warns)


# ---------------------------------------------------------------------------
# 2. ConservatismConfig & Supply-Rail Rollups
# ---------------------------------------------------------------------------
def test_conservatism_presets_and_individual_toggles() -> None:
    """ConservatismConfig presets and individual toggles enforce physical monotonicity."""
    lna = GenericLNA("lna1", gain_db=20.0, nf_db=1.5, iip3_dbm=15.0, vswr_in=1.6, vswr_out=1.5).model_copy(
        update={"gain_tempco_db_per_c": -0.01, "nf_tempco_db_per_c": 0.008}
    )
    flt = ButterworthFilter("f1", f_low_hz=800e6, f_high_hz=1200e6, order=5, stopband_floor_db=-80.0, vswr=1.4)
    lna2 = GenericLNA("lna2", gain_db=14.0, nf_db=3.0, iip3_dbm=20.0, vswr_in=1.4)
    ch = Chain(name="cons_test", stages=[lna, flt, lna2])
    freqs = np.array([900e6, 1000e6, 1100e6])

    c_nom = ConservatismConfig.nominal()
    c_pdr = ConservatismConfig.pdr_rss()
    c_wc = ConservatismConfig.worst_case_revA()

    r_nom = evaluate_cascade(ch, freqs, conservatism=c_nom)
    r_pdr = evaluate_cascade(ch, freqs, conservatism=c_pdr)
    r_wc = evaluate_cascade(ch, freqs, conservatism=c_wc)

    assert np.all(r_pdr.nf_ieee_db > r_nom.nf_ieee_db)
    assert np.all(r_wc.nf_ieee_db >= r_pdr.nf_ieee_db)
    assert float(np.min(r_wc.iip3_dbm)) <= float(np.min(r_nom.iip3_dbm))

    # Toggling linearity_mode='coherent' alone monotonically lowers IIP3 across all frequencies
    r_coh = evaluate_cascade(ch, freqs, conservatism=c_nom.model_copy(update={"linearity_mode": "coherent"}))
    assert np.all(r_coh.iip3_dbm <= r_nom.iip3_dbm)

    # Filter stopband floor cap raises out-of-band leakage cleanly
    f_oob = np.array([5000e6])
    s_uncapped = evaluate_cascade(Chain(name="f_only", stages=[flt]), f_oob, conservatism=c_nom)
    s_capped = evaluate_cascade(Chain(name="f_only", stages=[flt]), f_oob, conservatism=c_wc)
    assert s_capped.g_t_tot_db[0] >= -55.5 and s_uncapped.g_t_tot_db[0] < -75.0


def test_supply_rail_rollup_closure_and_overcurrent_warning() -> None:
    """Supply-rail rollup conserves DC power across mixed rail/scalar stages and flags overcurrent."""
    r1 = SupplyRail(rail_name="VDD_3V3", voltage_v=3.3, current_ma=200.0, regulator_efficiency=0.8, max_current_ma=300.0)
    r2 = SupplyRail(rail_name="VDD_5V0", voltage_v=5.0, current_ma=150.0, regulator_efficiency=0.9, max_current_ma=200.0)
    s1 = GenericLNA("s1").model_copy(update={"power_rails": [r1]})
    s2 = GenericLNA("s2").model_copy(update={"power_rails": [r1.model_copy(update={"current_ma": 150.0}), r2]})  # VDD_3V3 total = 350 mA > 300 mA
    s3 = GenericMixer("m1", lo_freq_hz=1.0e9).model_copy(update={"dc_power_w": 0.4})  # Unassigned scalar fallback
    ch = Chain(name="power_test", stages=[s1, s2, s3])

    rollup = compute_supply_rail_rollup(ch, channel_multiplier=1)
    assert rollup.total_load_power_w == pytest.approx(ch.total_dc_power_w(), rel=1e-12)
    assert rollup.total_input_power_w > rollup.total_load_power_w
    assert rollup.any_overcurrent is True
    assert any(w.code == "SUPPLY_RAIL_OVERCURRENT" for w in rollup.warnings)
    # UNASSIGNED_SCALAR bucket matches s3.dc_power_w == 0.4 W
    unass = next(r for r in rollup.rails if r.rail_name == "UNASSIGNED_SCALAR")
    assert unass.load_power_w == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# 3. Vectorized Monte Carlo, Linear-Domain Stats & OAT Tornado
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "chain_builder,freqs",
    [
        (direct_rf_shelter_chain, np.linspace(450e6, 2000e6, 5)),
        (
            lambda: Chain(
                name="single_superhet",
                stages=[
                    GenericLNA("lna1", gain_db=18.0, nf_db=1.8, iip3_dbm=14.0).model_copy(
                        update={"nf_tempco_db_per_c": 0.02}
                    ),
                    ButterworthFilter("bp1", f_low_hz=800e6, f_high_hz=1200e6),
                    GenericMixer("m1", conversion_gain_db=-7.0, nf_db=7.5, lo_freq_hz=700e6, lo_side="low", r_irm_db=25.0),
                    GenericLNA("if_amp", gain_db=15.0, nf_db=3.5, iip3_dbm=22.0),
                ],
            ),
            np.linspace(900e6, 1100e6, 4),
        ),
        (elint_dual_superhet_chain, np.linspace(17.2e9, 17.95e9, 4)),
    ],
    ids=["direct-rf", "single-superhet", "dual-superhet"],
)
def test_monte_carlo_zero_tolerance_matches_deterministic_corner_envelope(
    chain_builder, freqs: np.ndarray
) -> None:
    ch = chain_builder()
    corners = (70.0, 85.0)
    cfg = ConservatismConfig.nominal().model_copy(update={"linearity_mode": "incoherent"})
    deterministic = [
        evaluate_cascade(ch, freqs, temp_c=temp, p_avail_s_dbm=-30.0, conservatism=cfg)
        for temp in corners
    ]
    n_trials = 4
    mc = run_monte_carlo(
        ch,
        freqs,
        n_trials=n_trials,
        temp_corners=corners,
        conservatism=cfg,
        spec_limits={"NF_IEEE": 30.0},
    )
    assert mc.uncertainty_regime == "nominal_only"
    assert any(w.code == "MONTE_CARLO_NOMINAL_ONLY" for w in mc.warnings)
    assert mc.temp_corners_c == corners
    assert "70.0" in mc.nominal_definition and "85.0" in mc.nominal_definition
    assert "NF_IEEE" in mc.checked_criteria
    assert "P1dB_margin" in mc.distributions
    assert mc.overall_yield_pct == 100.0
    assert mc.empirical_failure_upper_95_pct == pytest.approx(
        (1.0 - 0.05 ** (1.0 / n_trials)) * 100.0, abs=1e-4
    )

    for metric, expected in {
        "NF_IEEE": max(np.max(res.nf_ieee_db) for res in deterministic),
        "G_T": min(np.min(res.g_t_tot_db) for res in deterministic),
        "IIP3": min(np.min(res.iip3_dbm) for res in deterministic),
        "SFDR3": min(np.min(res.sfdr3_thermal_db) for res in deterministic),
    }.items():
        dist = mc.distributions[metric]
        assert (dist.nominal, dist.mean, dist.p50) == pytest.approx((expected,) * 3, abs=1e-10), metric


def test_monte_carlo_linear_domain_aggregation_and_yield_monotonicity() -> None:
    """Verify strict linear-domain NF averaging (Jensen's inequality), seed repeatability, and yield."""
    lna = GenericLNA("lna1", gain_db=18.0, nf_db=2.0, iip3_dbm=12.0).model_copy(
        update={"nf_tol_db": 1.8, "gain_tol_db": 0.9}
    )
    ch = Chain(name="mc_stat", stages=[lna])
    freqs = np.array([1.0e9])

    loose_limit, tight_limit = 2.4, 1.9
    loose = run_monte_carlo(ch, freqs, n_trials=32, seed=42, spec_limits={"NF_IEEE": loose_limit}, include_samples=True)
    tight = run_monte_carlo(ch, freqs, n_trials=32, seed=42, spec_limits={"NF_IEEE": tight_limit}, include_samples=True)
    dist = loose.distributions["NF_IEEE"]
    tight_dist = tight.distributions["NF_IEEE"]
    assert loose.uncertainty_regime == "explicit_tolerances_only"
    assert loose.tolerance_sources
    assert all(r.source == "explicit" for r in loose.tolerance_sources)
    assert dist.samples is not None
    np.testing.assert_array_equal(tight_dist.samples, dist.samples)
    # Linear-domain mean must match 10*log10(mean(10**(NF/10))) and exceed naive dB mean (Jensen's inequality)
    lin_mean_db = float(10.0 * np.log10(np.mean(10.0 ** (dist.samples / 10.0))))
    naive_db_mean = float(np.mean(dist.samples))
    assert dist.mean == pytest.approx(lin_mean_db, abs=1e-12)
    assert dist.mean > naive_db_mean

    loose_yield = np.mean(dist.samples <= loose_limit) * 100.0
    tight_yield = np.mean(dist.samples <= tight_limit) * 100.0
    assert 0.0 < tight_yield < loose_yield < 100.0
    assert dist.yield_pct == loose_yield
    assert tight_dist.yield_pct == tight_yield


def test_oat_tornado_sensitivity_and_risk_register() -> None:
    """OAT Tornado ranks front-end LNA above backend and weights ESTIMATED above EVB_MEASURED."""
    lna_front = GenericLNA("lna_front", gain_db=20.0, nf_db=1.5, iip3_dbm=12.0).model_copy(
        update={"fidelity": Fidelity.ESTIMATED, "nf_tol_db": 0.6}
    )
    lna_back = GenericLNA("lna_back", gain_db=15.0, nf_db=3.0, iip3_dbm=20.0).model_copy(
        update={"fidelity": Fidelity.EVB_MEASURED, "nf_tol_db": 0.6}
    )
    ch = Chain(name="tornado_test", stages=[lna_front, lna_back])
    tor = run_oat_tornado(ch, np.array([1.0e9]), target_metric="NF_IEEE")
    assert tor.entries[0].stage_id == "lna_front"
    assert tor.entries[0].parameter == "nf_db"
    assert tor.risk_register[0].fidelity == Fidelity.ESTIMATED
    assert tor.risk_register[0].evb_priority_score > tor.risk_register[-1].evb_priority_score


# ---------------------------------------------------------------------------
# 4. EVB Diff, Plots (uirevision) & Offline HTML Report
# ---------------------------------------------------------------------------
def test_diff_before_after_evb_and_renderers(tmp_path: Path) -> None:
    """diff_before_after_evb, Phase 4 plots, and offline PDR/CDR report behave cleanly."""
    base_lna = load_part(PARTS_DIR / "cots" / "lna_wb_2_18g.yaml").model_copy(update={"id": "lna1"})
    flt = ButterworthFilter("f1", f_low_hz=2e9, f_high_hz=12e9, order=5)
    ch_before = Chain(name="before_evb", stages=[base_lna, flt])
    ch_after = apply_evb_overlays(
        ch_before,
        {"lna1": PARTS_DIR / "evb" / "lna_wb_2_18g_evb.yaml"},
        deembed_thru_map={"lna1": PARTS_DIR / "evb" / "evb_2x_thru.s2p"},
    )
    freqs = np.linspace(2e9, 10e9, 5)

    evb_diff = diff_before_after_evb(ch_before, ch_after, freqs, spec_limits={"NF_IEEE": 5.0, "IIP3": 5.0})
    assert len(evb_diff.fidelity_upgrades) == 1
    assert evb_diff.fidelity_upgrades[0].before_fidelity == "SPARAM"
    assert evb_diff.fidelity_upgrades[0].after_fidelity == "EVB_MEASURED"
    assert evb_diff.fidelity_upgrades[0].thru_deembedded is True
    assert any(w.code == "EVB_THRU_DEEMBEDDED" for w in evb_diff.new_warnings)

    mc = run_monte_carlo(ch_after, freqs, n_trials=40, use_fidelity_defaults=True, include_samples=True, spec_limits={"NF_IEEE": 5.0})
    tor = run_oat_tornado(ch_after, freqs, target_metric="NF_IEEE")
    rollup = compute_supply_rail_rollup(ch_after)

    fig_tor = plot_tornado_risk(tor)
    fig_mc = plot_monte_carlo_distributions(mc, metric="NF_IEEE")
    assert fig_tor.layout.uirevision == "constant"
    assert fig_mc.layout.uirevision == "constant"

    assert "VDD_3V3" in format_supply_rail_table_text(rollup)
    assert "<table" in format_supply_rail_table_html(rollup)
    assert len(build_supply_rail_table(rollup)) >= 2

    rep_path = tmp_path / "pdr_cdr_report.html"
    html_out = generate_pdr_cdr_report(
        ch_after,
        freqs,
        spec_limits={"NF_IEEE": 5.0, "IIP3": 5.0},
        mc_result=mc,
        tornado_result=tor,
        rail_rollup=rollup,
        evb_diff=evb_diff,
        output_path=rep_path,
    )
    assert rep_path.exists()
    assert "@media print" in html_out
    assert "<svg" in html_out
    assert "OAT Tornado Sensitivity" in html_out
    assert "DC Supply-Rail Power-Tree" in html_out
    assert "Hardware Readiness Delta" in html_out
    assert 'src="http' not in html_out.lower()
    assert 'href="http' not in html_out.lower()
