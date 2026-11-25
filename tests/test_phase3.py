"""Comprehensive Phase 3 verification tests (Co-Site EW & Multi-Channel Coherence).

Covers:
1. ParametricPLL analytical shaping, lock time (tau = K/f_loop), Multiplier/Divider scaling.
2. Log-offset Gauss-Legendre quadrature & piecewise power-law vs exact sympy integrals (<0.05 dB).
3. Direct-RF periodic Poisson-summed ADC reciprocal-mixing kernel:
   - Exact 0.00 dB agreement between white external clock jitter and ADC intrinsic jitter.
   - Zero sideband dropout when f_v + f_b,fold > f_s/2.
   - Higher-Nyquist-zone (f_b/f_clk)^2 scaling & colored clock noise above f_s/2.
   - Nyquist-aliased OOB co-channel leakage across k*fs +/- RTBW.
4. Superhet dual-sideband reciprocal mixing (signal + 1/R_IRM image) & RBW/RTBW separation.
5. Co-site survivability: Port-1 2.98x V0 standing wave, multi-tone V_peak vs I_RMS,
   TX-emitted PA harmonics vs RX-generated HD2/HD3, OOB 2-tone IMD + compression guard,
   swept-chirp crossing duty cycle, pulsed-ELINT blind-time/POI loss, and inert optional plugins.
6. Multi-channel coherence: LOTree drive (LO_UNDERDRIVE + optional derating plugin),
   RF->LO->RF sneak path, 360/N divider ambiguity, analytical filter-skirt dphi vs finite diff,
   per-LO signed LO+IF delay decorrelation vs pre-mixer RF coax & compensating delays,
   time-mux DF, Direct-RF clock skew, ganged-AGC, CalTree directivity bias, 3-way AOA + SNR CRLB,
   Minerva-class 4 THz/s ping-pong scan budget, and TDOA CRLB + 60 ns sync.
7. Hypothesis property-based physical invariants & render/UI hygiene (uirevision='constant',
   multi-channel SVG, zero nicegui imports in engine/ or render/).
"""

from __future__ import annotations

import ast
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from hypothesis import given, settings
from hypothesis import strategies as st

from corede.designs.presets.cosite_coherence import (
    elint_dual_superhet_array,
    get_cosite_profiles,
    single_superhet_with_lo_chain,
    sub6_df_channel_array,
)
from corede.engine.models import C_LIGHT
from corede.engine import (
    ADC,
    LNA,
    LO,
    Antenna,
    BlankingState,
    BlockerProfile,
    ButterworthFilter,
    CalTree,
    Chain,
    ChannelArray,
    CoaxCable,
    CWBlocker,
    GenericCoupler,
    GenericDivider,
    GenericLimiter,
    GenericLNA,
    GenericLO,
    GenericLOBuffer,
    GenericMixer,
    GenericMultiplier,
    GenericSplitter,
    GenericSwitch,
    LOBranch,
    LOTree,
    Mixer,
    ParametricPLL,
    SweptChirpBlocker,
    SwitchedNotchState,
    TwoToneBlockerPair,
    WidebandBarrageBlocker,
    aggregate_multitone_port_stress,
    evaluate_coherence,
    evaluate_cosite,
    evaluate_linear_segment,
    evaluate_lo_tree,
    evaluate_reciprocal_mixing,
    evaluate_scan_budget,
    evaluate_tdoa_budget,
    integrate_log_offset,
    integrate_piecewise_power_law,
    kernel_direct_rf_adc,
    kernel_superhet_mixer,
    sweep_aoa_vs_snr,
    sweep_pll_loop_bw,
)
from corede.render import (
    plot_aoa_tdoa_breakdown,
    plot_cosite_desense_breakdown,
    plot_pll_phase_noise_mask,
    render_multichannel_system_svg,
    render_system_svg,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. ParametricPLL & Log-Offset Quadrature vs SymPy Ground Truth
# ---------------------------------------------------------------------------
def test_parametric_pll_and_log_quadrature_vs_sympy() -> None:
    """Verify ParametricPLL lock time, Multiplier scaling, and <0.01 dB integral vs sympy."""
    pll = ParametricPLL(
        f_loop_hz=100e3,
        fom_dbc_hz=-228.0,
        f_pfd_hz=100e6,
        ref_floor_dbc_hz=-155.0,
        vco_pn_1mhz_dbc_hz=-120.0,
        vco_flicker_corner_hz=50e3,
        broadband_floor_dbc_hz=-165.0,
        lock_time_k=4.0,
    )
    assert math.isclose(pll.lock_time_s(), 40e-6, rel_tol=1e-12)

    lo = LO(id="lo_test", freq_hz=2.0e9, parametric_pll=pll)
    pn_1x = lo.eval_ssb_pn_dbc_hz(np.array([10e3, 1e6]), multiplier_n=1)
    pn_4x = lo.eval_ssb_pn_dbc_hz(np.array([10e3, 1e6]), multiplier_n=4)
    np.testing.assert_allclose(pn_4x - pn_1x, 20.0 * math.log10(4.0), atol=1e-12)

    # Exact SymPy integral of steep 1/df^3 + 1/df^2 skirt across 500 Hz -> 500 MHz
    x = sp.Symbol("x", positive=True)
    f0 = sp.Float(1e6)
    a_val = sp.Float(1e-12)
    b_val = sp.Float(5e4)
    expr = a_val * (f0 / x) ** 2 * (1 + b_val / x)
    df_lo, df_hi = 500.0, 500e6
    exact_sym = float(sp.integrate(expr, (x, sp.Float(df_lo), sp.Float(df_hi))).evalf())

    center = 1.0e9
    num_quad = integrate_log_offset(
        lambda f: 1e-12 * ((1e6 / np.abs(f - center)) ** 2) * (1.0 + 5e4 / np.abs(f - center)),
        center + df_lo,
        center + df_hi,
        center,
        rbw_guard_hz=0.0,
        breakpoints=[center + 100e3],
    )
    rel_err_db = abs(10.0 * math.log10(num_quad / exact_sym))
    assert rel_err_db < 1e-4

    # Exact piecewise power-law analytic integral check for 1/df^3 segment
    f_knots = np.array([1e3, 1e6])
    l_knots = np.array([1e-6, 1e-15])  # exact -30 dB/dec (-3 power law)
    exact_pw = float(sp.integrate(sp.Float(1e-6) * (sp.Float(1e3) / x) ** 3, (x, sp.Float(1e3), sp.Float(1e6))).evalf())
    got_pw = integrate_piecewise_power_law(1e3, 1e6, f_knots, l_knots)
    assert abs(10.0 * math.log10(got_pw / exact_pw)) < 1e-10


# ---------------------------------------------------------------------------
# 2. Direct-RF Poisson Kernel & Superhet Dual-Sideband Reciprocal Mixing
# ---------------------------------------------------------------------------
def test_direct_rf_kernel_white_jitter_equivalence_and_nyquist_properties() -> None:
    """Verify 0.00 dB agreement between white external clock jitter & intrinsic ADC jitter."""
    fs = 3.0e9
    sigma_t = 50e-15
    f_clk_bw = 1.5e9  # M = 1 Nyquist zone -> exact 2*(2*pi*f_clk*sigma_t)^2/(2*f_clk_bw)
    l_white_lin = ((2.0 * math.pi * fs * sigma_t) ** 2) / (2.0 * f_clk_bw)
    l_white_dbc = 10.0 * math.log10(l_white_lin)

    clk_lo = LO(
        id="clk_white",
        freq_hz=fs,
        pn_table_dbc_hz=[(1e2, l_white_dbc), (f_clk_bw, l_white_dbc)],
    )
    adc_ext_only = ADC(
        id="adc_ext",
        fs_hz=fs,
        p_fs_dbm=10.0,
        sigma_t_int_s=0.0,
        f_clk_bw_hz=f_clk_bw,
        clock_lo=clk_lo,
    )
    adc_int_only = ADC(
        id="adc_int",
        fs_hz=fs,
        p_fs_dbm=10.0,
        sigma_t_int_s=sigma_t,
        clock_lo=None,
    )

    # Test across first and higher Nyquist zones including f_v + f_b,fold > f_s/2
    for f_v, f_b in ((400e6, 1.25e9), (900e6, 1.1e9), (1.1e9, 2.7e9), (300e6, 4.1e9)):
        k_ext = float(kernel_direct_rf_adc(f_v, f_b, adc_ext_only, clk_lo, rbw_hz=1e3))
        k_int = float(kernel_direct_rf_adc(f_v, f_b, adc_int_only, None, rbw_hz=1e3))
        delta_db = abs(10.0 * math.log10(k_ext / k_int))
        assert delta_db < 1e-10

    # Zero sideband dropout when f_v + f_b,fold > f_s/2 with shaped clock noise
    pll_clk = ParametricPLL(f_loop_hz=100e3, vco_pn_1mhz_dbc_hz=-125.0, broadband_floor_dbc_hz=-160.0)
    clk_shaped = LO(id="clk_sh", freq_hz=fs, parametric_pll=pll_clk)
    adc_nz = ADC(id="adc_nz", fs_hz=fs, p_fs_dbm=10.0, sigma_t_int_s=0.0, f_clk_bw_hz=2.0 * fs, clock_lo=clk_shaped)
    # f_v = 1.1 GHz, f_b = 1.2 GHz -> f_v + f_b = 2.3 GHz > f_s/2 (1.5 GHz), wraps to |2.3 - 3.0| = 0.7 GHz
    k_nz = float(kernel_direct_rf_adc(1.1e9, 1.2e9, adc_nz, clk_shaped, rbw_hz=1e3))
    expected_min = (1.2e9 / fs) ** 2 * float(clk_shaped.eval_ssb_pn_lin(0.7e9))
    assert k_nz >= expected_min

    # Higher Nyquist zone (f_b / f_clk)^2 scaling: 1.8 GHz vs 1.2 GHz fold both to 1.2 GHz
    k_1p2 = float(kernel_direct_rf_adc(500e6, 1.2e9, adc_nz, clk_shaped, rbw_hz=1e3))
    k_4p2 = float(kernel_direct_rf_adc(500e6, 4.2e9, adc_nz, clk_shaped, rbw_hz=1e3))
    assert math.isclose(k_4p2 / k_1p2, (4.2 / 1.2) ** 2, rel_tol=1e-9)

    # Colored clock noise above f_s/2 boosts reciprocal mixing when f_clk_bw_hz > f_s/2
    adc_narrow = adc_nz.model_copy(update={"f_clk_bw_hz": 0.5 * fs})
    adc_wide = adc_nz.model_copy(update={"f_clk_bw_hz": 3.0 * fs})
    assert float(kernel_direct_rf_adc(400e6, 1.0e9, adc_wide, clk_shaped, rbw_hz=1e3)) > float(
        kernel_direct_rf_adc(400e6, 1.0e9, adc_narrow, clk_shaped, rbw_hz=1e3)
    )


def test_direct_rf_nyquist_cochannel_leakage_and_superhet_image_recip() -> None:
    """Verify Direct-RF Nyquist-aliased OOB co-channel leakage and superhet image reciprocal mixing."""
    adc = ADC(id="adc1", fs_hz=2.0e9, p_fs_dbm=10.0, f_adc_bw_hz=4.0e9, sigma_t_int_s=40e-15)
    lpf = ButterworthFilter("lpf", f_high_hz=900e6, order=5, insertion_loss_db=1.0, stopband_floor_db=-50.0)
    ch_drf = Chain(
        name="DirectRF_Nyq",
        stages=[lpf, GenericLNA("lna", gain_db=15.0, nf_db=1.5, iip3_dbm=15.0)],
        antenna=Antenna(id="ant", vswr=1.0, t_ant_mode="ieee_290k"),
        adc=adc,
        rbw_hz=1e3,
        rtbw_hz=20e6,
    )
    # Victim at 400 MHz -> Nyquist alias at f_s - 400 MHz = 1.6 GHz
    prof_nyq = BlockerProfile(
        name="nyq_alias",
        cosite_coupling_db=-20.0,
        cw_blockers=[CWBlocker(id="oob_1p6g", freq_hz=1.6e9, tx_power_dbm=40.0)],
    )
    rm_drf = evaluate_reciprocal_mixing(ch_drf, prof_nyq, [400e6])
    # Must capture OOB 1.6 GHz leakage inside p_coch_rbw_dbm & p_coch_rtbw_dbm despite |df| < RBW/2 guard!
    assert np.isfinite(rm_drf.p_coch_rbw_dbm[0]) and rm_drf.p_coch_rbw_dbm[0] > -60.0
    assert np.isclose(rm_drf.p_coch_rtbw_dbm[0], rm_drf.p_coch_rbw_dbm[0], atol=1e-6)

    # Superheterodyne dual-sideband kernel + RBW vs RTBW separation
    ch_sh = single_superhet_with_lo_chain()
    mix1 = next(s for s in ch_sh.stages if isinstance(s, Mixer))
    assert mix1.lo_source is not None
    # High-side LO = 3.1 GHz, RF sig = 1.5 GHz -> f_IF = 1.6 GHz -> f_im = 3.1 + 1.6 = 4.7 GHz
    # At 100 kHz offset, L_LO(100 kHz) >> 100 * broadband_floor so image/signal ratio matches 1/R_IRM cleanly
    r_irm = 10.0 ** (mix1.r_irm_db / 10.0)
    k_sig = float(kernel_superhet_mixer(1.6e9, 1.5e9 + 100e3, mix1, mix1.lo_source, rbw_hz=1e3))
    k_im = float(kernel_superhet_mixer(1.6e9, 4.7e9 + 100e3, mix1, mix1.lo_source, rbw_hz=1e3))
    assert math.isclose(k_im / k_sig, 1.0 / r_irm, rel_tol=5e-3)
    # Singularity guard zeroes out the |df| < RBW/2 signal carrier region (only tiny 1/R_IRM * floor remains)
    k_guarded = float(kernel_superhet_mixer(1.6e9, 1.5e9 + 100.0, mix1, mix1.lo_source, rbw_hz=1e3))
    assert k_guarded < 1e-16

    # RBW vs RTBW scaling
    prof_cw = BlockerProfile(
        name="cw_off",
        cosite_coupling_db=-30.0,
        cw_blockers=[CWBlocker(id="cw1", freq_hz=1.45e9, tx_power_dbm=47.0)],
    )
    rm_sh = evaluate_reciprocal_mixing(ch_sh, prof_cw, [1.5e9])
    assert math.isclose(
        float(rm_sh.p_recip_rtbw_dbm[0] - rm_sh.p_recip_rbw_dbm[0]),
        10.0 * math.log10(ch_sh.rtbw_hz / ch_sh.rbw_hz),
        abs_tol=1e-6,
    )


# ---------------------------------------------------------------------------
# 3. Co-Site Survivability, Port V/I Stress, TX-vs-RX Harmonics, IMD & POI
# ---------------------------------------------------------------------------
def test_cosite_port_stress_tx_vs_rx_harmonics_imd_chirp_and_plugins() -> None:
    """Verify 2.98x V0 wave stress, multi-tone V_peak/I_RMS, TX vs RX HD, OOB IMD, chirp & POI."""
    # Exact 2.98x V0 check: |Gamma_S| = 0.43 (VSWR ~ 2.51), reflective stopband |Gamma_in| = 0.95
    vswr_s = (1.0 + 0.43) / (1.0 - 0.43)
    flt_refl = ButterworthFilter("f_refl", f_low_hz=2.0e9, f_high_hz=2.5e9, order=5, stopband_floor_db=-60.0)
    seg_sw = evaluate_linear_segment(
        [flt_refl], np.array([500e6]), gamma_s=complex(0.43, 0.0), gamma_l=0.0, p_avail_s_w=1.0
    )
    # Use matched-port formula check directly on wave engine at stopband point where |Gamma_in| ~ 0.95
    v0 = math.sqrt(2.0 * 50.0 * 1.0)
    gamma_in_0 = complex(seg_sw.gamma_in_stage[0, 0])
    expected_ratio = math.sqrt(1.0 - 0.43**2) * abs(1.0 + gamma_in_0) / abs(1.0 - 0.43 * gamma_in_0)
    assert math.isclose(abs(seg_sw.v_port_stage[0, 0]) / v0, expected_ratio, rel_tol=1e-12)
    # Specifically with Gamma_S = 0.43, Gamma_in = 0.95 (in-phase): 2.981x V0
    ratio_298 = math.sqrt(1.0 - 0.43**2) * abs(1.0 + 0.95) / abs(1.0 - 0.43 * 0.95)
    assert math.isclose(ratio_298, 2.981, abs_tol=0.005)

    # Multi-tone stress & TX vs RX harmonic separation
    ch = Chain(
        name="Cosite_Test",
        stages=[
            GenericSwitch("sw1", insertion_loss_db=0.5, iip3_dbm=55.0, p_max_cw_dbm=33.0),
            GenericLimiter("lim1", insertion_loss_db=0.5, clamping_threshold_dbm=12.0, flat_leakage_dbm=15.0, p_max_cw_dbm=35.0),
            GenericLNA("lna1", gain_db=15.0, nf_db=1.5, iip3_dbm=12.0, iip2_dbm=35.0, p1db_dbm=0.0, p_max_cw_dbm=20.0),
        ],
        antenna=Antenna(id="ant", vswr=1.5, t_ant_mode="ieee_290k"),
        adc=ADC(id="adc", fs_hz=3.0e9, p_fs_dbm=10.0),
        rbw_hz=1e3,
        rtbw_hz=20e6,
    )
    prof = BlockerProfile(
        name="tx_rx_hd_test",
        cosite_coupling_db=-35.0,
        cw_blockers=[
            CWBlocker(id="j1", freq_hz=450e6, tx_power_dbm=45.0, tx_hd2_dbc=-25.0, tx_hd3_dbc=-35.0),
            CWBlocker(id="j2", freq_hz=600e6, tx_power_dbm=45.0),
        ],
        two_tone_pairs=[TwoToneBlockerPair(id="p1", f1_hz=880e6, f2_hz=890e6, p1_tx_dbm=42.0, p2_tx_dbm=42.0)],
        swept_chirps=[
            SweptChirpBlocker(
                id="ch1", f_start_hz=800e6, f_stop_hz=1.0e9, tx_power_dbm=45.0, sweep_rate_hz_s=1e12, retrace_time_s=0.0
            )
        ],
    )
    cs1 = evaluate_cosite(ch, prof, [900e6])
    assert len(cs1.tx_harmonic_spurs) == 2
    assert any(w.code == "TX_EMITTED_HARMONIC_INBAND" for w in cs1.warnings)
    assert any(w.code == "IN_COMPRESSION_LINEARITY_INVALID" for w in cs1.warnings)
    assert cs1.noise_im3_regrowth_rbw_dbm is None  # inert when enable_noise_im3_regrowth=False

    # Improving RX IIP2 reduces RX HD2 without changing TX-emitted HD2!
    ch_hi_iip2 = ch.model_copy(
        update={
            "stages": [
                s.model_copy(update={"iip2_dbm": 65.0}) if s.id == "lna1" else s for s in ch.stages
            ]
        }
    )
    cs2 = evaluate_cosite(ch_hi_iip2, prof, [900e6])
    tx_hd2_1 = next(s.level_at_ant_dbm for s in cs1.tx_harmonic_spurs if s.harmonic_order == 2)
    tx_hd2_2 = next(s.level_at_ant_dbm for s in cs2.tx_harmonic_spurs if s.harmonic_order == 2)
    rx_hd2_1 = next(s.level_at_ant_dbm for s in cs1.rx_harmonic_spurs if s.stage_id == "lna1" and s.harmonic_order == 2)
    rx_hd2_2 = next(s.level_at_ant_dbm for s in cs2.rx_harmonic_spurs if s.stage_id == "lna1" and s.harmonic_order == 2)
    assert math.isclose(tx_hd2_1, tx_hd2_2, abs_tol=1e-12)
    assert math.isclose(rx_hd2_1 - rx_hd2_2, 30.0, abs_tol=1e-6)

    # Chirp crossing math: tau_cross = RTBW / sweep_rate = 20 MHz / 1e12 Hz/s = 20 us; period = 200 MHz / 1e12 = 200 us
    assert math.isclose(cs1.chirp_crossings[0].tau_cross_s, 20e-6, rel_tol=1e-9)
    assert math.isclose(cs1.chirp_crossings[0].sweep_period_s, 200e-6, rel_tol=1e-9)
    assert cs1.poi_loss_frac > 0.09

    # Optional hot-switch & noise-IM3 plugins activate only when populated
    ch_hot = ch.model_copy(
        update={
            "stages": [
                s.model_copy(update={"p_max_hot_switch_dbm": 5.0}) if s.id == "sw1" else s for s in ch.stages
            ]
        }
    )
    prof_hot = prof.model_copy(
        update={
            "blanking_state": BlankingState(enabled=True, blanking_duty_cycle=0.05),
            "barrage_blockers": [WidebandBarrageBlocker(id="b1", f_low_hz=860e6, f_high_hz=890e6, tx_total_power_dbm=45.0)],
            "enable_noise_im3_regrowth": True,
        }
    )
    cs_hot = evaluate_cosite(ch_hot, prof_hot, [900e6])
    assert any(w.code == "HOT_SWITCH_EXCEEDED" for w in cs_hot.warnings)
    assert cs_hot.noise_im3_regrowth_rbw_dbm is not None and np.isfinite(cs_hot.noise_im3_regrowth_rbw_dbm[0])


# ---------------------------------------------------------------------------
# 4. Coherence: LOTree, Filter Skirt, Per-LO Signed Delays, CalTree, CRLB, Scan & TDOA
# ---------------------------------------------------------------------------
def test_lo_tree_divider_ambiguity_and_filter_skirt_sensitivity() -> None:
    """Verify LO_UNDERDRIVE, RF->LO->RF sneak path, 360/N divider ambiguity & filter-skirt dphi."""
    lo_src = GenericLO("lo1", freq_hz=2.0e9, power_dbm=10.0)
    tree_ambig = LOTree(
        id="lo_tree_t",
        lo_id="lo1",
        source=lo_src,
        splitter=GenericSplitter("sp4", n_ways=4, excess_loss_db=1.0, port_isolation_db=22.0),
        branches=[
            LOBranch(channel_id=f"ch{i+1}", stages=[GenericDivider(f"div_{i+1}", factor=2, gain_db=0.0)])
            for i in range(4)
        ],
        mixer_lo_drive_nom_dbm=13.0,
    )
    mix = GenericMixer("m1", lo_freq_hz=1.0e9).model_copy(
        update={"lo_drive_nom_dbm": 13.0, "lo_to_rf_iso_db": 40.0}
    )
    res_tree = evaluate_lo_tree(tree_ambig, mixer=mix)
    assert any(w.code == "LO_UNDERDRIVE" for w in res_tree.warnings)
    assert any(w.code == "LO_DIVIDER_HOP_AMBIGUITY" for w in res_tree.warnings)
    assert math.isclose(res_tree.max_hop_ambiguity_deg, 180.0, rel_tol=1e-12)
    # RF->LO->RF = 2*40 + 22 + 2*20 = 142 dB
    assert math.isclose(res_tree.rf_lo_rf_isolation_db, 142.0, abs_tol=1e-6)

    # Pre-splitter common divider has 0 deg inter-channel ambiguity
    tree_common_div = LOTree(
        id="lo_tree_common",
        lo_id="lo1",
        source=lo_src,
        common_stages=[GenericDivider("div_comm", factor=2, gain_db=0.0), GenericLOBuffer("buf_c", gain_db=15.0, p_sat_dbm=20.0)],
        splitter=GenericSplitter("sp4", n_ways=4, excess_loss_db=1.0),
        branches=[LOBranch(channel_id=f"ch{i+1}") for i in range(4)],
        mixer_lo_drive_nom_dbm=13.0,
    )
    res_comm = evaluate_lo_tree(tree_common_div, mixer=mix)
    assert res_comm.max_hop_ambiguity_deg == 0.0

    # Analytical filter-skirt sensitivity vs direct finite-difference perturbed Filter phase
    tol = 0.005
    flt = ButterworthFilter("bpf_sk", f_low_hz=900e6, f_high_hz=1100e6, order=5).model_copy(
        update={"fc_tolerance_frac": tol}
    )
    ch_flt = Chain(
        name="FilterSkirt",
        stages=[flt],
        antenna=Antenna(id="ant", vswr=1.0),
        adc=ADC(id="adc", fs_hz=3.0e9, p_fs_dbm=10.0),
    )
    arr_flt = ChannelArray(id="arr_flt", base_chain=ch_flt, n_antennas=2, n_channels=2, baseline_m=0.3)
    f_edge = np.array([910e6, 1000e6])
    coh_flt = evaluate_coherence(arr_flt, f_edge)

    # Central finite-difference constant-BW center-frequency perturbation matches analytical 2*pi*tau_g*Delta_fc
    eps = 1e-4
    fc = math.sqrt(flt.f_low_hz * flt.f_high_hz)
    df_fd = eps * fc
    flt_hi = flt.model_copy(update={"f_low_hz": flt.f_low_hz + df_fd, "f_high_hz": flt.f_high_hz + df_fd})
    flt_lo = flt.model_copy(update={"f_low_hz": flt.f_low_hz - df_fd, "f_high_hz": flt.f_high_hz - df_fd})
    ev_hi = evaluate_linear_segment([flt_hi], f_edge)
    ev_lo = evaluate_linear_segment([flt_lo], f_edge)
    fd_diff_deg = (
        math.sqrt(2.0)
        * (tol / (2.0 * eps))
        * np.abs(np.degrees(np.angle(ev_hi.s_casc[:, 1, 0] / ev_lo.s_casc[:, 1, 0])))
    )
    np.testing.assert_allclose(coh_flt.filter_skirt_phase_deg, fd_diff_deg, atol=0.1)
    assert coh_flt.filter_skirt_phase_deg[0] > coh_flt.filter_skirt_phase_deg[1]


def test_per_lo_signed_delay_cancellation_and_rf_coax_separation() -> None:
    """Verify per-LO signed LO+IF delay cancellation vs pre-mixer RF coax delay."""
    arr_base = elint_dual_superhet_array()
    f_test = np.array([17.5e9])

    # 1. Purely pre-mixer RF coax mismatch (Delta_tau_RF = 500 ps) with matched LO+IF -> 0.000 deg LO decorrelation!
    arr_rf_only = arr_base.model_copy(
        update={
            "per_channel_rf_delay_s": [0.0, 500e-12],
            "per_channel_if1_delay_s": [0.0, 0.0],
            "per_channel_if2_delay_s": [0.0, 0.0],
            "lo1_tree": arr_base.lo1_tree.model_copy(
                update={
                    "branches": [
                        br.model_copy(update={"path_delay_s": 0.30e-9}) for br in arr_base.lo1_tree.branches
                    ]
                }
            ),
            "lo2_tree": arr_base.lo2_tree.model_copy(
                update={
                    "branches": [
                        br.model_copy(update={"path_delay_s": 0.20e-9}) for br in arr_base.lo2_tree.branches
                    ]
                }
            ),
        }
    )
    coh_rf = evaluate_coherence(arr_rf_only, f_test)
    assert coh_rf.lo1_decorr_phase_deg[0] == 0.0
    assert coh_rf.lo2_decorr_phase_deg[0] == 0.0
    assert coh_rf.rf_coax_slope_phase_deg[0] > 10.0

    # 2. Opposite-sign compensating delays: Delta_tau_LO1 = +200 ps, Delta_tau_IF1 = -200 ps -> 0.000 deg LO1 decorr!
    arr_comp = arr_rf_only.model_copy(
        update={
            "per_channel_rf_delay_s": [0.0, 0.0],
            "per_channel_if1_delay_s": [0.0, -200e-12],
            "lo1_tree": arr_base.lo1_tree.model_copy(
                update={
                    "branches": [
                        arr_base.lo1_tree.branches[0].model_copy(update={"path_delay_s": 0.30e-9}),
                        arr_base.lo1_tree.branches[1].model_copy(update={"path_delay_s": 0.50e-9}),
                    ]
                }
            ),
        }
    )
    coh_comp = evaluate_coherence(arr_comp, f_test)
    assert coh_comp.lo1_decorr_phase_deg[0] == 0.0

    # 3. Uncompensated LO1+IF1+IF2 mismatch produces positive decorrelation
    arr_uncomp = arr_comp.model_copy(update={"per_channel_if1_delay_s": [0.0, +200e-12]})
    coh_uncomp = evaluate_coherence(arr_uncomp, f_test)
    assert coh_uncomp.lo1_decorr_phase_deg[0] > 0.0


def test_clock_skew_caltree_bias_aoa_crlb_scan_and_tdoa() -> None:
    """Verify 5 ps @ 6 GHz = 10.80 deg, CalTree 18 dB/VSWR 2.5 = 3.09 deg, SNR CRLB, 4 THz/s & 60 ns TDOA."""
    # Direct-RF 5 ps skew @ 6 GHz -> 10.80 deg
    arr_drf = sub6_df_channel_array()
    arr_5ps = arr_drf.model_copy(
        update={
            "per_channel_clock_skew_ps": [0.0, 5.0, 0.0, 0.0, 0.0],
            "clock_skew_tempco_ps_per_c": 0.0,
            "base_chain": arr_drf.base_chain.model_copy(
                update={"adc": arr_drf.base_chain.adc.model_copy(update={"clock_skew_tempco_ps_per_c": 0.0})}
            ),
        }
    )
    coh_5ps = evaluate_coherence(arr_5ps, [6.0e9], temp_c=25.0)
    assert math.isclose(float(coh_5ps.clock_skew_phase_deg[0]), 10.80, abs_tol=1e-6)

    # CalTree directivity 18 dB into VSWR = 2.5 (|Gamma|=3/7=0.42857) -> +/- 3.09 deg uncalibratable bias
    arr_uniso = arr_drf.model_copy(
        update={
            "base_chain": arr_drf.base_chain.model_copy(
                update={"antenna": Antenna(id="ant", vswr=2.5)}
            ),
            "cal_tree": arr_drf.cal_tree.model_copy(
                update={
                    "coupler": GenericCoupler("cpl18", directivity_db=18.0),
                    "antenna_isolated_during_cal": False,
                }
            ),
        }
    )
    coh_uniso = evaluate_coherence(arr_uniso, [1.5e9])
    expected_bias = math.degrees(math.asin((10.0 ** (-18.0 / 20.0)) * (1.5 / 3.5)))
    assert math.isclose(expected_bias, 3.092, abs_tol=0.01)
    assert math.isclose(float(coh_uniso.cal_directivity_bias_deg[0]), expected_bias, abs_tol=1e-6)
    assert any(w.code == "CAL_COUPLER_DIRECTIVITY_BIAS" for w in coh_uniso.warnings)

    # Enabling antenna isolation switch suppresses directivity bias
    arr_iso = arr_uniso.model_copy(
        update={"cal_tree": arr_uniso.cal_tree.model_copy(update={"antenna_isolated_during_cal": True})}
    )
    coh_iso = evaluate_coherence(arr_iso, [1.5e9])
    assert float(coh_iso.cal_directivity_bias_deg[0]) < 0.6

    # Three-way separation: Platform heading error adds in bearing deg (unaffected by d/lambda)
    arr_hdg = arr_drf.model_copy(
        update={
            "baseline_over_lambda": 2.0,
            "cal_tree": arr_drf.cal_tree.model_copy(update={"platform_heading_error_deg": 0.2}),
        }
    )
    coh_hdg = evaluate_coherence(arr_hdg, [1.5e9])
    assert math.isclose(float(coh_hdg.aoa_heading_alignment_deg[0]), 0.2, abs_tol=1e-12)

    # Thermal-noise SNR-limited AOA CRLB drops monotonically with higher signal power
    aoa_sw = sweep_aoa_vs_snr(arr_drf, 1.5e9, signal_power_dbm_grid=[-125.0, -115.0, -100.0, -80.0])
    assert np.all(np.diff(aoa_sw.aoa_snr_crlb_deg) < 0.0)
    assert aoa_sw.aoa_total_rms_deg[0] > aoa_sw.aoa_total_rms_deg[-1]

    # Time-multiplexed DF & independent AGC flags
    arr_mux = arr_drf.model_copy(update={"n_antennas": 5, "n_channels": 2, "agc_mode": "independent"})
    coh_mux = evaluate_coherence(arr_mux, [1.5e9])
    assert any(w.code == "TIME_MUX_DF_ACTIVE" for w in coh_mux.warnings)
    assert any(w.code == "INDEPENDENT_AGC_PHASE_CORRUPTION" for w in coh_mux.warnings)

    # Minerva-class 4 THz/s scan budget (400 MHz RTBW / 30 kHz RBW / ping_pong_lo=True)
    arr_elint = elint_dual_superhet_array()
    sb = evaluate_scan_budget(
        arr_elint.base_chain,
        filter_switch_time_s=1e-6,
        dsa_agc_settle_s=0.5e-6,
        ddc_flush_time_s=1e-6,
        fft_window_factor=1.5,
        target_scan_rate_thz_s=4.0,
    )
    assert sb.ping_pong_lo is True
    assert sb.scan_rate_thz_s >= 4.0 and sb.compliant

    # Coupled f_loop sweep
    prof = get_cosite_profiles()["Tactical Multi-Band Co-Site EW (Unmitigated)"]
    fl_sw = sweep_pll_loop_bw(
        arr_elint.base_chain,
        prof,
        [17.5e9],
        [50e3, 200e3, 800e3],
        ping_pong_lo=False,
    )
    assert fl_sw.scan_rate_thz_s[-1] > fl_sw.scan_rate_thz_s[0]

    # TDOA CRLB + 60 ns sync (~18 m range-difference floor)
    tb = evaluate_tdoa_budget(arr_drf, [1.5e9], signal_power_dbm=-100.0)
    assert tb.clock_sync_ns == 60.0
    assert tb.range_diff_error_m[0] >= 60e-9 * C_LIGHT - 1e-3


# ---------------------------------------------------------------------------
# 5. Hypothesis Property-Based Physical Invariants
# ---------------------------------------------------------------------------
@settings(max_examples=40, deadline=None)
@given(
    fs_ghz=st.floats(min_value=1.0, max_value=6.0),
    fv_frac=st.floats(min_value=0.05, max_value=0.45),
    fb_ghz=st.floats(min_value=0.1, max_value=8.0),
    sigma_fs=st.floats(min_value=10.0, max_value=100.0),
    n_zones=st.integers(min_value=1, max_value=4),
)
def test_hypothesis_white_clock_vs_intrinsic_adc_jitter_equivalence(
    fs_ghz: float, fv_frac: float, fb_ghz: float, sigma_fs: float, n_zones: int
) -> None:
    """Fuzz invariant: white external clock jitter == intrinsic ADC jitter of equal sigma_t."""
    fs = fs_ghz * 1e9
    f_v = fv_frac * fs
    f_b = fb_ghz * 1e9
    sigma_t = sigma_fs * 1e-15
    f_clk_bw = n_zones * 0.5 * fs

    # Avoid exact carrier collision inside RBW/2
    f_b_fold = abs(f_b - fs * round(f_b / fs))
    if abs(f_b_fold - f_v) < 50e3 or abs(f_b_fold + f_v - fs) < 50e3 or abs(f_b_fold + f_v) < 50e3:
        return

    l_white = ((2.0 * math.pi * fs * sigma_t) ** 2) / (2.0 * f_clk_bw)
    l_dbc = 10.0 * math.log10(l_white)
    clk_lo = LO(id="c_hyp", freq_hz=fs, pn_table_dbc_hz=[(10.0, l_dbc), (f_clk_bw, l_dbc)])
    adc_ext = ADC(id="a_ext", fs_hz=fs, p_fs_dbm=10.0, sigma_t_int_s=0.0, f_clk_bw_hz=f_clk_bw, clock_lo=clk_lo)
    adc_int = ADC(id="a_int", fs_hz=fs, p_fs_dbm=10.0, sigma_t_int_s=sigma_t, clock_lo=None)

    k_ext = float(kernel_direct_rf_adc(f_v, f_b, adc_ext, clk_lo, rbw_hz=1e3))
    k_int = float(kernel_direct_rf_adc(f_v, f_b, adc_int, None, rbw_hz=1e3))
    assert abs(10.0 * math.log10(k_ext / k_int)) < 1e-7


@settings(max_examples=30, deadline=None)
@given(
    dt_rf_ps=st.floats(min_value=-500.0, max_value=500.0),
    dt_comp_ps=st.floats(min_value=-300.0, max_value=300.0),
)
def test_hypothesis_zero_shared_lo_decorrelation_invariants(dt_rf_ps: float, dt_comp_ps: float) -> None:
    """Fuzz invariant: Delta_tau_RF and compensating Delta_tau_LO = -Delta_tau_IF give zero LO decorr."""
    arr = sub6_df_channel_array()
    lo1_src = GenericLO("lo_h", freq_hz=3.1e9, f_loop_hz=100e3)
    ch_mix = Chain(
        name="SuperhetHyp",
        stages=[GenericLNA("lna1"), GenericMixer("mix1", lo_freq_hz=3.1e9, lo_side="high").model_copy(update={"lo_source": lo1_src})],
        antenna=Antenna(id="ant", vswr=1.5),
        adc=ADC(id="adc", fs_hz=500e6, p_fs_dbm=10.0),
    )
    lo_tree = LOTree(
        id="lt_h",
        lo_id="lo1",
        source=lo1_src,
        branches=[
            LOBranch(channel_id="ch1", path_delay_s=0.5e-9),
            LOBranch(channel_id="ch2", path_delay_s=0.5e-9 + dt_comp_ps * 1e-12),
        ],
    )
    arr_h = ChannelArray(
        id="arr_h",
        base_chain=ch_mix,
        n_antennas=2,
        n_channels=2,
        baseline_m=0.4,
        per_channel_rf_delay_s=[0.0, dt_rf_ps * 1e-12],
        per_channel_if1_delay_s=[0.0, -dt_comp_ps * 1e-12],
        lo1_tree=lo_tree,
    )
    coh = evaluate_coherence(arr_h, [1.5e9])
    assert coh.lo1_decorr_phase_deg[0] == 0.0


# ---------------------------------------------------------------------------
# 6. Render, Multi-Channel SVG, uirevision='constant' & Zero NiceGUI Guard
# ---------------------------------------------------------------------------
def test_phase3_renders_uirevision_and_zero_nicegui_imports() -> None:
    """Verify multi-channel SVG, uirevision='constant' on all Phase 3 figures, and zero nicegui."""
    arr = elint_dual_superhet_array()
    prof = get_cosite_profiles()["Tactical Multi-Band Co-Site EW (Unmitigated)"]
    freqs = np.linspace(17.2e9, 17.9e9, 7)

    cs_res = evaluate_cosite(arr.base_chain, prof, freqs)
    coh_res = evaluate_coherence(arr, freqs)
    snr_sw = sweep_aoa_vs_snr(arr, 17.5e9)
    lo1 = arr.lo1_tree.source  # type: ignore[union-attr]
    fl_sw = sweep_pll_loop_bw(arr.base_chain, prof, freqs, [100e3, 300e3, 700e3])

    svg1 = render_system_svg(arr.base_chain, channel_array=arr)
    svg2 = render_multichannel_system_svg(arr)
    assert svg1 == svg2
    ET.fromstring(svg1)
    assert "CalTree:" in svg1 and "LO1:" in svg1 and "PING-PONG" in svg1

    fig_cs = plot_cosite_desense_breakdown(cs_res)
    fig_pn = plot_pll_phase_noise_mask(lo1, f_loop_sweep=[100e3, 300e3], scan_trade=fl_sw)
    fig_aoa = plot_aoa_tdoa_breakdown(coh_res, snr_sweep=snr_sw)
    for fig in (fig_cs, fig_pn, fig_aoa):
        assert fig.layout.uirevision == "constant"

    # AST hygiene check: zero nicegui imports in engine/ or render/
    for folder in ("engine", "render"):
        for py_file in (REPO_ROOT / "src" / "corede" / folder).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(not a.name.startswith("nicegui") for a in node.names), py_file
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("nicegui"), py_file
