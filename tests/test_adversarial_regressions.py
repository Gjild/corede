"""Regression tests for adversarial review physics, boundary, and UI/report findings.

Covers all 5 fix areas without touching locked benchmark files or fixtures:
1. Invalid / oscillation propagation in cascade (Single & Dual-Superhet), linearity, and Monte Carlo.
2. Stage-local frequency coordinates, InlineSParams Z0 renormalization, and Mixer IF launch Z0 reset.
3. Post-override active stability audit (retaining raw .s2p provenance) & unified passive passivity threshold.
4. Band-aware feasibility (order-invariant, uncovered -> False, NaN -> False), rail-aware DC power,
   and worst-corner attribution closure.
5. UI WorkbenchState cache invalidation & PDR/CDR report consistency and stale-MC rejection.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import skrf as rf

from corede.designs.presets.sub6_baseline import get_presets, sub6_comint_spec
from corede.engine.budget import BandSpec, compute_budget, compute_supply_rail_rollup
from corede.engine.cascade import evaluate_cascade
from corede.engine.compare import diff_chains, sweep, sweep_2d
from corede.engine.models import (
    DSA,
    LNA,
    Antenna,
    Balun,
    Chain,
    ConservatismConfig,
    Fidelity,
    Filter,
    GenericDSA,
    GenericLNA,
    GenericMixer,
    InlineSParams,
    Mixer,
    RequirementSpec,
    SupplyRail,
)
from corede.engine.montecarlo import run_monte_carlo, run_oat_tornado
from corede.engine.sparam import (
    PASSIVE_PASSIVITY_EPS,
    enforce_passive_passivity,
    evaluate_linear_segment,
    stage_to_sparams,
)
from corede.engine.spurs import analyze_spurs
from corede.render.plots import _per_stage_level_traces
from corede.render.report import generate_pdr_cdr_report, resolve_report_spec_limits
from corede.render.tables import build_stage_table
from corede.ui.session import WorkbenchSession


# ---------------------------------------------------------------------------
# Area 1: Invalid / Oscillation Propagation in Cascade, Linearity & Monte Carlo
# ---------------------------------------------------------------------------
def test_oscillation_hazard_fails_monte_carlo_yield_and_counts_invalid_trials() -> None:
    """Any hazardous frequency point in a trial must fail yield and count as invalid (no nanmin/nanmax pass)."""
    freqs = np.array([1.0e9, 2.0e9])
    s = np.zeros((2, 2, 2), dtype=np.complex128)
    s[0, 0, 0] = 1.1  # |S11| > 1 oscillation hazard at f[0]
    s[1, 0, 0] = 0.1  # healthy at f[1]
    s[:, 1, 0] = 2.0
    lna = LNA(
        id="lna_osc",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=freqs, s=s),
        nf_db=1.5,
        iip3_dbm=20.0,
        gain_tol_db=0.3,
        nf_tol_db=0.2,
    )
    ch = Chain(name="osc_partial", stages=[lna])

    casc = evaluate_cascade(ch, freqs)
    assert list(casc.oscillation_hazard_mask) == [True, False]
    assert math.isnan(float(casc.nf_ieee_db[0]))
    assert math.isfinite(float(casc.nf_ieee_db[1]))
    assert math.isnan(float(casc.iip3_dbm[0]))
    assert math.isfinite(float(casc.iip3_dbm[1]))

    mc = run_monte_carlo(
        ch,
        freqs,
        n_trials=25,
        seed=7,
        spec_limits={"NF_IEEE": 30.0},
        include_samples=True,
    )
    assert mc.n_valid_trials == 0
    assert mc.n_invalid_trials == 25
    assert mc.n_oscillation_hazard_trials == 25
    assert mc.overall_yield_pct == 0.0
    nf_dist = mc.distributions["NF_IEEE"]
    assert nf_dist.yield_pct == 0.0
    assert nf_dist.n_valid_trials == 0
    assert nf_dist.n_invalid_trials == 25
    assert math.isnan(nf_dist.nominal)
    assert any(w.code == "MONTE_CARLO_INVALID_TRIALS" for w in mc.warnings)


def test_invalid_or_linear_chain_never_reports_pos_inf_iip3() -> None:
    """All-oscillating chains and purely passive chains (no IIP3 specs) return NaN, never +inf."""
    freqs = np.array([1.0e9, 2.0e9])
    s = np.zeros((2, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 1.1
    s[:, 1, 0] = 2.0
    lna_osc = LNA(
        id="lna_all_osc",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=freqs, s=s),
        nf_db=1.5,
        iip3_dbm=20.0,
    )
    res_osc = evaluate_cascade(Chain(name="all_osc", stages=[lna_osc]), freqs)
    assert np.all(res_osc.oscillation_hazard_mask)
    assert np.all(np.isnan(res_osc.iip3_dbm))
    assert np.all(np.isnan(res_osc.iip2_dbm))
    assert np.all(np.isnan(res_osc.sfdr3_thermal_db))
    assert np.all(np.isnan(res_osc.cum_iip3_dbm))
    assert not np.any(np.isposinf(res_osc.iip3_dbm))

    ch_passive = Chain(name="pure_passive", stages=[DSA(id="pad", attenuation_db=3.0, insertion_loss_0db=0.0, iip3_dbm=None)])
    res_pas = evaluate_cascade(ch_passive, freqs)
    assert np.all(np.isnan(res_pas.iip3_dbm))
    assert np.all(np.isnan(res_pas.iip2_dbm))
    assert np.all(np.isnan(res_pas.sfdr3_thermal_db))
    assert not np.any(np.isinf(res_pas.iip3_dbm))


def test_dual_superhet_image_branch_oscillation_propagates_and_unmapped_image_is_safe() -> None:
    """Dual-Superhet oscillation occurring ONLY on image leaf #3 must poison NF, mask, warnings, and MC.

    RF=8.5 GHz, LO1=10 GHz (high-side) -> IF1=1.5 GHz.
    LO2=1.0 GHz (low-side) -> IF2=0.5 GHz.
    Image leaf #3: IF1_im2 = LO2 - IF2 = 0.5 GHz -> RF_im2_sig = LO1 - 0.5 = 9.5 GHz.
    Place |S11|=1.1 solely at 9.5 GHz (and also test non-positive image frequency does not fabricate 1 Hz hazard).
    """
    f_grid = np.array([1.0, 8.5e9, 9.5e9, 10.5e9, 11.5e9])
    s = np.zeros((f_grid.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 3.0  # ~9.5 dB gain
    s[2, 0, 0] = 1.1  # oscillation ONLY at 9.5 GHz (leaf #3)

    rf_lna = LNA(
        id="rf_lna",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=f_grid, s=s),
        nf_db=1.5,
        iip3_dbm=15.0,
    )
    mix1 = GenericMixer("mix1", conversion_gain_db=-7.0, nf_db=7.5, lo_freq_hz=10.0e9, lo_side="high", r_irm_db=0.0)
    if1_amp = GenericLNA("if1_amp", gain_db=10.0, nf_db=2.0, iip3_dbm=20.0)
    mix2 = GenericMixer("mix2", conversion_gain_db=-7.0, nf_db=7.5, lo_freq_hz=1.0e9, lo_side="low", r_irm_db=0.0)
    if2_amp = GenericLNA("if2_amp", gain_db=10.0, nf_db=2.0, iip3_dbm=20.0)

    ch = Chain(name="dual_img_osc", stages=[rf_lna, mix1, if1_amp, mix2, if2_amp])
    freqs = np.array([8.5e9])

    res = evaluate_cascade(ch, freqs)
    assert list(res.oscillation_hazard_mask) == [True]
    assert math.isnan(float(res.nf_ieee_db[0]))
    assert any(w.code == "OSCILLATION_HAZARD" and w.severity.value == "critical" for w in res.warnings)

    mc = run_monte_carlo(ch, freqs, n_trials=12, seed=3, spec_limits={"NF_IEEE": 30.0})
    assert mc.n_oscillation_hazard_trials == 12
    assert mc.n_invalid_trials == 12
    assert mc.overall_yield_pct == 0.0

    # Non-positive Dual-Superhet image leaf guard: hazard placed at 1.0 Hz must NOT falsely trigger
    # when an image leaf maps to <= 0 Hz (RF=1.0 GHz + LO1=2.0 GHz sum -> IF1=3.0 GHz;
    # LO2=2.5 GHz low-side diff -> IF2=0.5 GHz; IF1_im2=2.0 GHz -> RF_im2_sig = 2.0 - 2.0 = 0.0 Hz).
    f_grid_sum = np.array([1.0, 1.0e9, 4.0e9, 5.0e9])
    s_1hz = np.zeros((f_grid_sum.size, 2, 2), dtype=np.complex128)
    s_1hz[:, 1, 0] = 3.0
    s_1hz[0, 0, 0] = 1.15  # hazard ONLY at 1.0 Hz placeholder
    rf_lna_1hz = LNA(
        id="rf_lna_1hz",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=f_grid_sum, s=s_1hz),
        nf_db=1.5,
        iip3_dbm=15.0,
    )
    mix1_sum = Mixer(
        id="mix1_sum",
        conversion_gain_db=-6.0,
        nf_db=6.0,
        lo_freq_hz=2.0e9,
        mixing_mode="sum",
        lo_side="low",
        r_irm_db=0.0,
    )
    mix2_diff = Mixer(
        id="mix2_diff",
        conversion_gain_db=-6.0,
        nf_db=6.0,
        lo_freq_hz=2.5e9,
        mixing_mode="diff",
        lo_side="low",
        r_irm_db=0.0,
    )
    ch_zero_im = Chain(name="zero_im_safe", stages=[rf_lna_1hz, mix1_sum, if1_amp, mix2_diff, if2_amp])
    res_zero_im = evaluate_cascade(ch_zero_im, np.array([1.0e9]))
    assert list(res_zero_im.oscillation_hazard_mask) == [False]
    assert math.isfinite(float(res_zero_im.nf_ieee_db[0]))


# ---------------------------------------------------------------------------
# Area 2: Stage-Local Frequency Coordinates & Z0 / Balun Reference-Plane Hygiene
# ---------------------------------------------------------------------------
def test_stage_local_frequency_lookup_in_cascade_montecarlo_and_plots() -> None:
    """IF stage iip3_vs_freq_hz & nf_vs_freq_hz must be evaluated on IF frequency, not RF frequency."""
    freqs = np.array([1.2e9, 1.3e9])  # LO=1.0 GHz low-side -> IF=[200 MHz, 300 MHz]
    mix = GenericMixer(
        "mix1",
        conversion_gain_db=-7.0,
        nf_db=7.0,
        iip3_dbm=None,
        lo_freq_hz=1.0e9,
        lo_side="low",
        r_irm_db=40.0,
    )
    if_lna_tbl = LNA(
        id="if_lna",
        gain_db=15.0,
        nf_db=2.0,
        vswr_in=1.0,
        vswr_out=1.0,
        nf_vs_freq_hz=[(200e6, 4.0), (300e6, 4.0), (1.2e9, 1.0), (1.3e9, 1.0)],
        iip3_dbm=15.0,
        iip3_vs_freq_hz=[(200e6, 0.0), (300e6, 0.0), (1.2e9, 30.0), (1.3e9, 30.0)],
    )
    if_lna_ref = LNA(
        id="if_lna",
        gain_db=15.0,
        nf_db=4.0,
        vswr_in=1.0,
        vswr_out=1.0,
        iip3_dbm=0.0,
    )
    ch_tbl = Chain(name="if_tbl", stages=[mix, if_lna_tbl])
    ch_ref = Chain(name="if_ref", stages=[mix, if_lna_ref])

    res_tbl = evaluate_cascade(ch_tbl, freqs, temp_c=25.0)
    res_ref = evaluate_cascade(ch_ref, freqs, temp_c=25.0)
    assert np.allclose(res_tbl.iip3_dbm, 7.0, atol=1e-10)
    assert np.allclose(res_tbl.iip3_dbm, res_ref.iip3_dbm, atol=1e-10)
    assert np.allclose(res_tbl.nf_ieee_db, res_ref.nf_ieee_db, atol=1e-10)
    assert np.allclose(res_tbl.stage_freqs_hz[0], freqs)
    assert np.allclose(res_tbl.stage_freqs_hz[1], np.array([200e6, 300e6]))

    # Monte Carlo (default temp_nom_c=25.0 C) must agree with cascade on stage-local lookup
    mc_tbl = run_monte_carlo(ch_tbl, freqs, n_trials=10, seed=11)
    assert mc_tbl.distributions["IIP3"].nominal == pytest.approx(7.0, abs=1e-9)
    assert mc_tbl.distributions["NF_IEEE"].nominal == pytest.approx(float(np.max(res_ref.nf_ieee_db)), abs=1e-9)

    # Level Ladder plot markers must also use stage-local IF IIP3 (0.0 dBm, not 30.0 dBm)
    traces = _per_stage_level_traces(ch_tbl, res_tbl, freq_idx=0, max_blocker_dbm=-30.0)
    assert traces["iip3_del_dbm"][1] == pytest.approx(0.0, abs=1e-9)

    # Mixer nf_vs_freq_hz on RF coordinate + Dual-Superhet IF2 lookup
    mix1_nf = Mixer(
        id="mix1_nf",
        conversion_gain_db=-6.0,
        nf_db=6.0,
        vswr_rf=1.0,
        vswr_if=1.0,
        iip3_dbm=None,
        nf_vs_freq_hz=[(5.0e9, 9.0), (500e6, 2.0)],
        lo_freq_hz=4.0e9,
        lo_side="low",
        r_irm_db=60.0,
    )
    mix2 = Mixer(
        id="mix2",
        conversion_gain_db=-6.0,
        nf_db=6.0,
        vswr_rf=1.0,
        vswr_if=1.0,
        iip3_dbm=None,
        lo_freq_hz=800e6,
        lo_side="low",
        r_irm_db=60.0,
    )
    if2_lna = LNA(
        id="if2_lna",
        gain_db=10.0,
        nf_db=1.0,
        vswr_in=1.0,
        vswr_out=1.0,
        nf_vs_freq_hz=[(200e6, 5.0), (1.0e9, 1.0), (5.0e9, 1.0)],
        iip3_dbm=0.0,
        iip3_vs_freq_hz=[(200e6, 3.0), (5.0e9, 30.0)],
    )
    ch_dual = Chain(name="dual_local_f", stages=[mix1_nf, mix2, if2_lna])
    res_dual = evaluate_cascade(ch_dual, np.array([5.0e9]))
    # RF=5 GHz -> IF1=1 GHz -> IF2=200 MHz; cascaded IIP3 = 3 - (-12) = +15 dBm
    assert res_dual.iip3_dbm[0] == pytest.approx(15.0, abs=1e-9)
    assert np.allclose(res_dual.stage_freqs_hz[2], np.array([200e6]))


def test_inline_sparams_z0_renormalization_matches_skrf() -> None:
    """InlineSParams at Z0 != 50 Ohm must renormalize identically to scikit-rf (unilateral, reciprocal, batched)."""
    freqs = np.array([1.0e9, 2.0e9])
    # Unilateral 100-Ohm block: S11=S22=S12=0, S21=0.5 -> analytical 50-Ohm S11=1/3, S21=4/9
    s100_uni = np.zeros((2, 2, 2), dtype=np.complex128)
    s100_uni[:, 1, 0] = 0.5
    net_uni = rf.Network(frequency=rf.Frequency.from_f(freqs, unit="Hz"), s=s100_uni, z0=100.0)
    net_uni_50 = net_uni.copy()
    net_uni_50.renormalize(50.0)

    stage_uni = Filter(
        id="p100_uni",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=freqs, s=s100_uni, z0_ohm=100.0),
    )
    s_out_uni, warns_uni, _ = stage_to_sparams(stage_uni, freqs, z0_ohm=50.0)
    assert np.allclose(s_out_uni, net_uni_50.s, atol=1e-12)
    assert np.allclose(s_out_uni[:, 0, 0], 1.0 / 3.0, atol=1e-12)
    assert np.allclose(s_out_uni[:, 1, 0], 4.0 / 9.0, atol=1e-12)
    assert not any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in warns_uni)

    # Reciprocal 100-Ohm block (S12=S21=0.5) & batched (3, n_freq, 2, 2)
    s100 = np.zeros((2, 2, 2), dtype=np.complex128)
    s100[:, 1, 0] = 0.5
    s100[:, 0, 1] = 0.5
    net = rf.Network(frequency=rf.Frequency.from_f(freqs, unit="Hz"), s=s100, z0=100.0)
    net_50 = net.copy()
    net_50.renormalize(50.0)

    s_batch = np.broadcast_to(s100[None, :, :, :], (3, 2, 2, 2)).copy()
    stage_b = Filter(
        id="p100_b",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=freqs, s=s_batch, z0_ohm=100.0),
    )
    s_out_b, warns_b, _ = stage_to_sparams(stage_b, freqs, z0_ohm=50.0)
    assert s_out_b.shape == (3, 2, 2, 2)
    assert not any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in warns_b)
    for t in range(3):
        assert np.allclose(s_out_b[t], net_50.s, atol=1e-12)


def test_balun_before_mixer_resets_if_launch_impedance() -> None:
    """Upstream 1:2 Balun sets RF Z_ref_load=100 Ohm, but Mixer IF launches cleanly at mixer.if_z0_ohm (50 Ohm)."""
    freqs = np.array([2.0e9, 2.5e9])
    bal = Balun(id="bal1", insertion_loss_db=1.0, vswr=1.0, impedance_ratio=2.0)
    mix_default = Mixer(
        id="mix1",
        conversion_gain_db=-7.0,
        nf_db=7.0,
        lo_freq_hz=1.5e9,
        lo_side="low",
        r_irm_db=40.0,
    )
    if_lna = GenericLNA("if_lna", gain_db=12.0, nf_db=2.0, iip3_dbm=15.0)
    ch = Chain(name="bal_mix", stages=[bal, mix_default, if_lna])

    res = evaluate_cascade(ch, freqs)
    assert res.segment_results[0].z_ref_load == pytest.approx(100.0)
    assert res.segment_results[1].z_ref_stage[0] == pytest.approx(50.0)
    assert res.segment_results[1].z_ref_load == pytest.approx(50.0)

    # Explicit custom z0_if_ohm=75.0 is respected across cascade, MC, and spurs
    mix_75 = mix_default.model_copy(update={"z0_if_ohm": 75.0})
    ch_75 = Chain(name="bal_mix_75", stages=[bal, mix_75, if_lna])
    res_75 = evaluate_cascade(ch_75, freqs)
    assert res_75.segment_results[1].z_ref_stage[0] == pytest.approx(75.0)

    mc_res = run_monte_carlo(ch, freqs, n_trials=10, seed=5)
    assert mc_res.distributions["G_T"].nominal == pytest.approx(float(np.min(res.g_t_tot_db)), abs=1e-9)

    spur_res = analyze_spurs(ch, freqs)
    assert spur_res is not None


# ---------------------------------------------------------------------------
# Area 3: Post-Override Active Stability & Unified Passive Passivity Threshold
# ---------------------------------------------------------------------------
def test_post_override_active_stability_audits_gain_delta_and_retains_raw_provenance() -> None:
    """Increasing gain_delta_db on a conditionally-marginally stable LNA must update K/mu and warn."""
    freqs = np.array([1.0e9, 2.0e9])
    s = np.zeros((2, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = 2.0   # |S21|=2
    s[:, 0, 1] = 0.05  # |S12|=0.05 -> raw mu = 1/(2*0.05) = 10.0, raw K = (1+0.01)/(0.2) = 5.05

    lna_boosted = LNA(
        id="lna_boost",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=freqs, s=s),
        gain_delta_db=22.0,  # scales |S21| by 10**(22/20) = 12.589 -> |S21*S12| = 1.2589 > 1 -> mu ~ 0.79433
        nf_db=1.5,
        iip3_dbm=15.0,
    )
    seg = evaluate_linear_segment(
        [lna_boosted],
        freqs,
        gamma_s=np.zeros(2, dtype=np.complex128),
        gamma_l=np.zeros(2, dtype=np.complex128),
    )
    prod_eff = 2.0 * (10.0 ** (22.0 / 20.0)) * 0.05  # |S21*S12| = |Delta| = 1.2589 > 1
    assert seg.mu_min["lna_boost"] == pytest.approx(1.0 / prod_eff, abs=1e-4)
    assert seg.mu_min["lna_boost"] < 1.0
    # When S11=S22=0, K = (1 + |Delta|^2)/(2|Delta|) > 1 by AM-GM, yet |Delta| > 1 and mu < 1 => conditionally unstable!
    assert seg.rollett_k_min["lna_boost"] == pytest.approx((1.0 + prod_eff**2) / (2.0 * prod_eff), abs=1e-4)
    assert seg.raw_mu_min["lna_boost"] == pytest.approx(10.0, abs=1e-6)
    assert seg.raw_rollett_k_min["lna_boost"] == pytest.approx(5.05, abs=1e-6)
    assert any(w.code == "CONDITIONAL_INSTABILITY_OOB" for w in seg.warnings)

    # OOB crossing outside eval freqs triggered by gain_delta_db (with S11=0.4 so both K < 1 and mu < 1)
    s_oob = np.zeros((3, 2, 2), dtype=np.complex128)
    s_oob[:, 0, 0] = 0.4
    s_oob[:, 1, 0] = np.array([2.0, 2.0, 8.0])
    s_oob[:, 0, 1] = 0.05  # at 5 GHz (OOB): raw stable (mu > 1, K > 1); with +10 dB gain_delta -> unstable!
    lna_oob = LNA(
        id="lna_oob",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=np.array([1.0e9, 2.0e9, 5.0e9]), s=s_oob),
        gain_delta_db=10.0,
        nf_db=1.5,
        iip3_dbm=15.0,
    )
    _, warns_oob, stab_oob = stage_to_sparams(lna_oob, np.array([1.0e9, 2.0e9]))
    assert stab_oob["mu_min"] < 1.0
    assert stab_oob["k_min"] < 1.0
    assert stab_oob["raw_mu_min"] > 1.0
    assert any(w.code == "CONDITIONAL_INSTABILITY_OOB" for w in warns_oob)


def test_passive_passivity_threshold_unified_clamp_and_warning() -> None:
    """Clamping and PASSIVE_SPARAM_PASSIVITY_CLAMPED warning fire strictly 1-to-1 across boundary cases."""
    freqs = np.array([1.0e9])

    # 1. Strictly passive (sigma_max = 1 - 1e-6): neither clamped nor warned
    s_ok = np.array([[[0.0, 1.0 - 1e-6], [1.0 - 1e-6, 0.0]]], dtype=np.complex128)
    s_out, warns = enforce_passive_passivity(s_ok, stage_id="p_ok", freqs_hz=freqs, strict_boundary=True)
    assert np.allclose(s_out, s_ok, atol=0.0)
    assert not warns

    # 2. Exact boundary sigma_max = 1.0 (S-param strict_boundary=True): clamped to 1-1e-12 AND warned
    s_one = np.array([[[0.0, 1.0], [1.0, 0.0]]], dtype=np.complex128)
    s_out_1, warns_1 = enforce_passive_passivity(s_one, stage_id="p_one", freqs_hz=freqs, strict_boundary=True)
    sv_1 = float(np.linalg.svd(s_out_1[0], compute_uv=False)[0])
    assert sv_1 <= 1.0 - PASSIVE_PASSIVITY_EPS + 1e-15
    assert any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in warns_1)

    # 3. Tiny violation sigma_max = 1 + 1e-10 (previously silently repaired without warning!): clamped AND warned
    s_tiny = np.array([[[0.0, 1.0 + 1e-10], [1.0 + 1e-10, 0.0]]], dtype=np.complex128)
    s_out_t, warns_t = enforce_passive_passivity(s_tiny, stage_id="p_tiny", freqs_hz=freqs, strict_boundary=True)
    sv_t = float(np.linalg.svd(s_out_t[0], compute_uv=False)[0])
    assert sv_t <= 1.0 - PASSIVE_PASSIVITY_EPS + 1e-15
    assert any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in warns_t)

    # 4. Large violation sigma_max = 1.005: clamped AND warned
    s_big = np.array([[[0.0, 1.005], [1.005, 0.0]]], dtype=np.complex128)
    s_out_b, warns_b = enforce_passive_passivity(s_big, stage_id="p_big", freqs_hz=freqs, strict_boundary=True)
    sv_b = float(np.linalg.svd(s_out_b[0], compute_uv=False)[0])
    assert sv_b <= 1.0 - PASSIVE_PASSIVITY_EPS + 1e-15
    assert any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in warns_b)

    # 5. Analytical lossless Balun(IL=0, VSWR=1) stays exact (strict_boundary=False)
    bal_lossless = Balun(id="bal_exact", insertion_loss_db=0.0, vswr=1.0, impedance_ratio=1.0)
    res_bal = evaluate_cascade(Chain(name="exact_bal", stages=[bal_lossless]), freqs, p_avail_s_dbm=30.0)
    assert res_bal.g_t_tot[0] == pytest.approx(1.0, rel=1e-12)
    assert res_bal.p_del_load_w[0] == pytest.approx(1.0, rel=1e-12)
    assert not any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in res_bal.warnings)


# ---------------------------------------------------------------------------
# Area 4: Band-Aware Feasibility, Rail-Aware DC Power & Worst-Corner Attribution
# ---------------------------------------------------------------------------
def test_band_aware_feasibility_order_invariant_uncovered_and_nan() -> None:
    """Feasibility masks are order-invariant across bands, False on uncovered gaps, and False on NaN max_nf_db."""
    # Band A (low freq 10-20 MHz, urban external noise -> EXTERNAL_NOISE_EXCEEDS_MDS -> NaN max_nf_db)
    # Band B (1.0-2.0 GHz -> feasible)
    # Uncovered gap at 500 MHz -> False when band_id=None
    spec = RequirementSpec(
        f_min_hz=10e6,
        f_max_hz=2.0e9,
        target_mds_dbm=-115.0,
        rbw_hz=10e3,
        rtbw_hz=20e6,
        snr_min_db=10.0,
        sfdr3_db=70.0,
    )
    ant = Antenna(id="ant_urb", t_ant_mode="urban", vswr=1.0)
    band_low = BandSpec(band_id="hf_noisy", f_low_hz=10e6, f_high_hz=20e6, max_blocker_dbm=-20.0, n_points=5)
    band_hi = BandSpec(band_id="l_clean", f_low_hz=1.0e9, f_high_hz=2.0e9, max_blocker_dbm=-30.0, n_points=5)

    budget_ab = compute_budget(spec, bands=[band_low, band_hi], antenna=ant)
    budget_ba = compute_budget(spec, bands=[band_hi, band_low], antenna=ant)

    assert np.all(np.isnan(budget_ab.bands["hf_noisy"].max_nf_db))
    assert np.all(np.isfinite(budget_ab.bands["l_clean"].max_nf_db))

    lna = GenericLNA("lna1", gain_db=20.0, nf_db=1.5, iip3_dbm=20.0)
    ch = Chain(name="band_test", antenna=ant, stages=[lna], rbw_hz=10e3, snr_min_db=10.0)
    freqs_mix = np.array([15e6, 500e6, 1.5e9])  # [in hf_noisy(NaN), uncovered gap, in l_clean(ok)]
    vals = np.array([15.0, 20.0])

    sw_ab = sweep(ch, ("lna1", "gain_db"), vals, freqs_mix, budget=budget_ab)
    sw_ba = sweep(ch, ("lna1", "gain_db"), vals, freqs_mix, budget=budget_ba)
    assert np.array_equal(sw_ab.feasible_mask, sw_ba.feasible_mask)
    assert list(sw_ab.feasible_mask[0]) == [False, False, True]
    assert list(sw_ab.feasible_mask[1]) == [False, False, True]

    # Explicit band_id restricts check to that band only
    sw_hi_only = sweep(ch, ("lna1", "gain_db"), vals, np.array([1.2e9, 1.8e9]), budget=budget_ab, band_id="l_clean")
    assert np.all(sw_hi_only.feasible_mask)

    # 2D sweep also order-invariant
    pad = DSA(id="pad1", attenuation_db=1.0, insertion_loss_0db=0.0, iip3_dbm=None)
    ch2 = Chain(name="band_test_2d", antenna=ant, stages=[lna, pad], rbw_hz=10e3, snr_min_db=10.0)
    sw2_ab = sweep_2d(
        ch2, ("lna1", "gain_db"), np.array([20.0]), ("pad1", "attenuation_db"), np.array([0.0, 2.0]),
        freqs_mix, budget=budget_ab,
    )
    sw2_ba = sweep_2d(
        ch2, ("lna1", "gain_db"), np.array([20.0]), ("pad1", "attenuation_db"), np.array([0.0, 2.0]),
        freqs_mix, budget=budget_ba,
    )
    assert np.array_equal(sw2_ab.feasible_mask, sw2_ba.feasible_mask)
    assert list(sw2_ab.feasible_mask[0, 0]) == [False, False, True]


def test_rail_aware_dc_power_consistency_and_voltage_conflict_error() -> None:
    """Stages powered via power_rails (dc_power_w=0) report identical W across compare, tables, and rollup."""
    lna_rail = LNA(
        id="lna_rail",
        gain_db=18.0,
        nf_db=1.5,
        iip3_dbm=15.0,
        dc_power_w=0.0,
        power_rails=[SupplyRail(rail_name="+5V_RF", voltage_v=5.0, current_ma=200.0, regulator_efficiency=0.8)],
    )
    lna_rail_hi = lna_rail.model_copy(
        update={
            "power_rails": [SupplyRail(rail_name="+5V_RF", voltage_v=5.0, current_ma=400.0, regulator_efficiency=0.8)]
        }
    )
    ch_a = Chain(name="rail_a", stages=[lna_rail])
    ch_b = Chain(name="rail_b", stages=[lna_rail_hi])
    freqs = np.array([1.0e9, 2.0e9])

    assert ch_a.total_dc_power_w() == pytest.approx(1.0)
    assert ch_a.total_dc_power_w(include_regulator_loss=True) == pytest.approx(1.25)

    rollup = compute_supply_rail_rollup(ch_a)
    assert rollup.total_load_power_w == pytest.approx(1.0)
    assert rollup.total_input_power_w == pytest.approx(1.25)

    diff = diff_chains(ch_a, ch_b, freqs)
    assert diff.summary_deltas["dc_power_w"].value_a == pytest.approx(1.0)
    assert diff.summary_deltas["dc_power_w"].value_b == pytest.approx(2.0)
    assert diff.summary_deltas["dc_power_w"].delta == pytest.approx(1.0)
    assert diff.stage_diffs[0].dc_power_w_a == pytest.approx(1.0)
    assert diff.stage_diffs[0].dc_power_w_b == pytest.approx(2.0)

    sw = sweep(ch_a, ("lna_rail", "gain_db"), np.array([16.0, 20.0]), freqs)
    assert np.allclose(sw.dc_power_w, 1.0)

    sw2 = sweep_2d(
        Chain(name="r2", stages=[lna_rail, DSA(id="pad", attenuation_db=1.0, insertion_loss_0db=0.0, iip3_dbm=None)]),
        ("lna_rail", "gain_db"),
        np.array([18.0]),
        ("pad", "attenuation_db"),
        np.array([1.0, 3.0]),
        freqs,
    )
    assert np.allclose(sw2.dc_power_w, 1.0)

    tbl = build_stage_table(ch_a, evaluate_cascade(ch_a, freqs))
    stage_row = next(r for r in tbl.rows if r.stage_id == "lna_rail")
    tot_row = next(r for r in tbl.rows if r.row_kind == "total")
    assert stage_row.dc_power_w == pytest.approx(1.0)
    assert tot_row.dc_power_w == pytest.approx(1.0)

    # Conflicting voltage_v on the same rail_name must raise ValueError
    lna_conflict = LNA(
        id="lna_bad",
        gain_db=15.0,
        nf_db=1.5,
        power_rails=[SupplyRail(rail_name="+5V_RF", voltage_v=3.3, current_ma=100.0)],
    )
    with pytest.raises(ValueError, match="Conflicting voltages on shared supply rail"):
        compute_supply_rail_rollup(Chain(name="rail_conflict", stages=[lna_rail, lna_conflict]))


def test_worst_case_corner_attribution_closure_matches_winning_corners() -> None:
    """In temp_corner='worst', NF & IIP3 attributions and cumulative arrays must match their winning corners."""
    lna1 = LNA(
        id="lna1",
        gain_db=15.0,
        nf_db=1.5,
        iip3_dbm=20.0,
        gain_tempco_db_per_c=-0.04,  # higher gain at -40C -> worse cascaded IIP3 at -40C!
        nf_tempco_db_per_c=0.02,     # higher NF at +85C -> worse NF at +85C!
    )
    lna2 = LNA(
        id="lna2",
        gain_db=10.0,
        nf_db=4.0,
        iip3_dbm=10.0,
        gain_tempco_db_per_c=0.0,
        nf_tempco_db_per_c=0.0,
    )
    ch = Chain(name="worst_corner_test", stages=[lna1, lna2])
    freqs = np.array([1.0e9, 2.0e9])
    cfg = ConservatismConfig.worst_case_revA()

    res_w = evaluate_cascade(ch, freqs, conservatism=cfg)
    res_cold = evaluate_cascade(ch, freqs, temp_c=cfg.temp_min_c, conservatism=cfg.model_copy(update={"temp_corner": "min"}))
    res_hot = evaluate_cascade(ch, freqs, temp_c=cfg.temp_max_c, conservatism=cfg.model_copy(update={"temp_corner": "max"}))

    # NF headline won by hot corner (+85C); IIP3 headline won by cold corner (-40C)
    assert np.allclose(res_w.worst_corner_temp_c["NF_IEEE"], cfg.temp_max_c)
    assert np.allclose(res_w.worst_corner_temp_c["IIP3"], cfg.temp_min_c)

    # Cumulative terminal values match headline metrics
    assert np.allclose(res_w.cum_nf_db[-1], res_w.nf_ieee_db, atol=1e-10)
    assert np.allclose(res_w.cum_iip3_dbm[-1], res_w.iip3_dbm, atol=1e-10)

    # Per-stage attributions match their respective winning corners and close to 100%
    assert np.allclose(res_w.nf_contrib_pct, res_hot.nf_contrib_pct, atol=1e-10)
    assert np.allclose(res_w.iip3_contrib_pct, res_cold.iip3_contrib_pct, atol=1e-10)
    assert np.allclose(np.sum(res_w.nf_contrib_pct, axis=0), 100.0, atol=1e-6)
    assert np.allclose(np.sum(res_w.iip3_contrib_pct, axis=0), 100.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Area 5: UI Cache Invalidation & PDR/CDR Report Consistency
# ---------------------------------------------------------------------------
def test_workbench_state_invalidates_mc_and_tornado_cache_on_numeric_edits() -> None:
    """Editing numeric chain parameters (same chain.name) or conservatism must invalidate MC/Tornado caches."""
    session = WorkbenchSession()
    slot = session.open_preset("Direct-RF Shelter LNA (L/S-Band)", evaluate=False)
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"scenario": doc.scenario.model_copy(update={"freqs_hz": list(doc.scenario.freqs_hz[:3])})}
        ),
        remember_undo=False,
    )
    session.evaluate_slot_sync(slot.slot_id)
    caches = session.ensure_domain(slot.slot_id, "signoff")
    assert slot.last_cascade is not None and caches.mc is not None and caches.tornado is not None

    mds_casc_1 = float(np.max(slot.last_cascade.mds_rbw_dbm))
    mds_mc_1 = float(caches.mc.distributions["MDS"].nominal)
    assert mds_mc_1 == pytest.approx(mds_casc_1, abs=1e-6)
    # Spec-derived limits (MDS, SFDR3) must yield numeric yield_pct on caches.mc
    assert caches.mc.distributions["MDS"].yield_pct is not None

    # Mutate rbw_hz by 10x while keeping IDENTICAL chain.name
    old_mc_key = caches.keys["mc"]
    session.update_scenario_bw(
        slot.slot_id,
        rbw_hz=float(slot.doc.scenario.rbw_hz) * 10.0,
        rtbw_hz=float(slot.doc.scenario.rtbw_hz),
        snr_min_db=float(slot.doc.scenario.snr_min_db),
    )
    session.evaluate_slot_sync(slot.slot_id)
    caches = session.ensure_domain(slot.slot_id, "signoff")
    assert caches.keys["mc"] != old_mc_key
    assert slot.last_cascade is not None and caches.mc is not None
    mds_casc_2 = float(np.max(slot.last_cascade.mds_rbw_dbm))
    mds_mc_2 = float(caches.mc.distributions["MDS"].nominal)
    assert mds_casc_2 - mds_casc_1 == pytest.approx(10.0, abs=1e-6)
    assert mds_mc_2 - mds_mc_1 == pytest.approx(10.0, abs=1e-6)

    # Toggling conservatism preset also invalidates both caches
    old_torn_key = caches.keys["tornado"]
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"scenario": doc.scenario.model_copy(update={"conservatism": ConservatismConfig.worst_case_revA()})}
        ),
    )
    session.evaluate_slot_sync(slot.slot_id)
    caches = session.ensure_domain(slot.slot_id, "signoff")
    assert caches.keys["tornado"] != old_torn_key
    assert slot.last_cascade is not None and caches.mc is not None
    assert caches.mc.distributions["NF_IEEE"].nominal == pytest.approx(
        float(np.max(slot.last_cascade.nf_ieee_db)), abs=1e-6
    )


def test_pdr_cdr_report_limits_margin_units_yield_and_stale_mc_rejection() -> None:
    """Report resolves spec limits before MC, reports dB margin units, numeric yields, and rejects stale MC."""
    presets = get_presets()
    ch, spec, freqs = presets["Direct-RF Shelter LNA (L/S-Band)"]
    freqs_small = freqs[:4]

    eff = resolve_report_spec_limits(spec, None)
    assert "MDS" in eff and "SFDR3" in eff

    html_doc = generate_pdr_cdr_report(ch, freqs_small, spec=spec)
    # Must show numeric yield % (not "-" or "N/A") and MDS margin in dB (not dBm)
    assert "N/A (no samples)" not in html_doc
    assert "Valid trials:" in html_doc
    # Check MDS row has limit in dBm and margin in dB
    mds_row_start = html_doc.index("<tr><td>MDS</td>")
    mds_row_end = html_doc.index("</tr>", mds_row_start)
    mds_row = html_doc[mds_row_start:mds_row_end]
    assert "dBm</td>" in mds_row
    assert " dB</td>" in mds_row
    assert "%</td>" in mds_row

    # Stale MC result (e.g., from 10x smaller RBW) must raise ValueError
    stale_mc = run_monte_carlo(ch, freqs_small, n_trials=10, seed=1, spec_limits=eff)
    ch_edited = ch.model_copy(update={"rbw_hz": ch.rbw_hz * 10.0})
    with pytest.raises(ValueError, match="Precomputed mc_result is stale"):
        generate_pdr_cdr_report(ch_edited, freqs_small, spec=spec, mc_result=stale_mc)
