"""Automated dual-implementation cross-validation tests (Phase 1 Part A).

Cross-validates engine/sparam.py, engine/cascade.py, and engine/models.py against:
1. scikit-rf (skrf.network.cascade_list) for S-parameters, G_A, wave G_T^(0..k-1),
   P_del,k, group delay, full-span Rollett K/mu, and passive passivity clamping.
2. Bosma's exact scalar identity for uniform-T_phys mismatched passive cascades.
3. Exact sympy analytical derivations for mixed-T_phys passive cascades,
   Single-Superhet RF->IF wave handoffs, dual-pass IEEE NF vs operating T_sys,
   50-Ohm-to-delivered IIP3/IIP2 referral, full noise parameters (Pozar Eq 12.23),
   and closed-sum 100% bottleneck attribution.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import skrf
import sympy as sp
from skrf.network import cascade_list

from engine import (
    LNA,
    T0_K,
    Antenna,
    Balun,
    BiasTee,
    ButterworthFilter,
    Chain,
    CoaxCable,
    Fidelity,
    GenericBalun,
    GenericDSA,
    GenericLNA,
    GenericMixer,
    GenericSurgeArrestor,
    InlineSParams,
    Mixer,
    WarningSeverity,
    aggregate_multitone_port_stress,
    bypass_stage,
    compute_rollett_k_mu,
    evaluate_cascade,
    evaluate_linear_segment,
    insert_stage,
    replace_stage,
)


def _skrf_available_gain(s: np.ndarray, gamma_s: np.ndarray) -> np.ndarray:
    """Independent scalar available gain G_A from 2-port S-matrix."""
    s11, s12, s21, s22 = s[..., 0, 0], s[..., 0, 1], s[..., 1, 0], s[..., 1, 1]
    gamma_out = s22 + (s12 * s21 * gamma_s) / (1.0 - s11 * gamma_s)
    return (np.abs(s21) ** 2 * (1.0 - np.abs(gamma_s) ** 2)) / (
        np.abs(1.0 - s11 * gamma_s) ** 2 * (1.0 - np.abs(gamma_out) ** 2)
    )


def _skrf_transducer_gain(s: np.ndarray, gamma_s: np.ndarray, gamma_l: np.ndarray) -> np.ndarray:
    """Independent scalar transducer gain G_T from 2-port S-matrix."""
    s11, s12, s21, s22 = s[..., 0, 0], s[..., 0, 1], s[..., 1, 0], s[..., 1, 1]
    gamma_in = s11 + (s12 * s21 * gamma_l) / (1.0 - s22 * gamma_l)
    return (
        np.abs(s21) ** 2
        * (1.0 - np.abs(gamma_s) ** 2)
        * (1.0 - np.abs(gamma_l) ** 2)
        / (np.abs(1.0 - s22 * gamma_l) ** 2 * np.abs(1.0 - gamma_s * gamma_in) ** 2)
    )


# ---------------------------------------------------------------------------
# 1. scikit-rf Cross-Validation (S-params, Waves, G_A, G_T^(0..k-1), tau_g)
# ---------------------------------------------------------------------------
def test_evaluate_linear_segment_matches_skrf_cascade_list() -> None:
    """Cross-validate S_casc, G_A, wave G_T^(0..k-1), P_del, and tau_g vs scikit-rf."""
    freqs = np.linspace(400e6, 900e6, 21)
    rng = np.random.default_rng(42)

    # Arbitrary complex passive inline 2-port
    s_rand = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_rand[:, 0, 0] = 0.25 * np.exp(1j * rng.uniform(-np.pi, np.pi, freqs.size))
    s_rand[:, 1, 1] = 0.20 * np.exp(1j * rng.uniform(-np.pi, np.pi, freqs.size))
    s_rand[:, 0, 1] = 0.65 * np.exp(-1j * 2 * np.pi * freqs * 1e-9)
    s_rand[:, 1, 0] = s_rand[:, 0, 1]

    stages = [
        GenericSurgeArrestor("sa1", insertion_loss_db=0.25, vswr=1.25),
        CoaxCable("coax1", length_m=8.0, z0_line_ohm=50.0, alpha_skin_db_per_m_sqrt_ghz=0.22),
        BiasTee(id="bt1", insertion_loss_db=0.45, vswr=1.3),
        ButterworthFilter("bpf1", f_low_hz=450e6, f_high_hz=850e6, order=5, insertion_loss_db=1.8),
        GenericDSA("pad_custom", attenuation_db=0.0, min_loss_db=0.0, vswr=1.0).model_copy(
            update={
                "fidelity": Fidelity.SPARAM,
                "s_params": InlineSParams(freqs_hz=freqs, s=s_rand),
            }
        ),
        GenericLNA("lna1", gain_db=16.5, nf_db=1.4, vswr_in=1.6, vswr_out=1.4, s12_db=-35.0),
        GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.9, vswr=1.25),
    ]

    gamma_s = 0.35 * np.exp(1j * 0.7)
    gamma_l = 0.28 * np.exp(-1j * 1.1)
    p_avail_s_w = 2.5e-3

    res = evaluate_linear_segment(
        stages,
        freqs,
        gamma_s=gamma_s,
        gamma_l=gamma_l,
        p_avail_s_w=p_avail_s_w,
        z0_ohm=50.0,
    )

    # Build skrf Networks for each stage (note: Balun in power-wave domain has Z0=50 -> 100
    # port normalization preserved identically in generalized S-matrix cascade)
    nets = [
        skrf.Network(frequency=skrf.Frequency.from_f(freqs, unit="Hz"), s=res.s_stages[k], z0=50.0)
        for k in range(len(stages))
    ]
    net_casc = cascade_list(nets)

    np.testing.assert_allclose(res.s_casc, net_casc.s, rtol=1e-11, atol=1e-11)

    ga_ref = _skrf_available_gain(net_casc.s, np.full(freqs.shape, gamma_s))
    gt_ref = _skrf_transducer_gain(net_casc.s, np.full(freqs.shape, gamma_s), np.full(freqs.shape, gamma_l))
    np.testing.assert_allclose(res.g_a_tot, ga_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res.g_t_tot, gt_ref, rtol=1e-11, atol=1e-11)

    # Verify intermediate wave-derived G_T^(0..k-1) against split cascade_list() networks
    for k in range(1, len(stages)):
        s_up = cascade_list(nets[:k]).s
        s_down = cascade_list(nets[k:]).s
        # Input reflection of downstream sub-chain terminated in gamma_l
        g_in_k = s_down[:, 0, 0] + (s_down[:, 0, 1] * s_down[:, 1, 0] * gamma_l) / (
            1.0 - s_down[:, 1, 1] * gamma_l
        )
        gt_up_ref = _skrf_transducer_gain(s_up, np.full(freqs.shape, gamma_s), g_in_k)
        np.testing.assert_allclose(res.g_t_cum_to_stage[k], gt_up_ref, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(res.p_del_stage[k], p_avail_s_w * gt_up_ref, rtol=1e-11, atol=1e-11)

    # Explicitly confirm cumprod(G_T_stage) is WRONG under mismatch!
    gt_stage_50 = np.array(
        [_skrf_transducer_gain(res.s_stages[k], np.zeros(freqs.shape), np.zeros(freqs.shape)) for k in range(len(stages))]
    )
    naive_cumprod = np.prod(gt_stage_50, axis=0)
    assert np.max(np.abs(10 * np.log10(res.g_t_tot) - 10 * np.log10(naive_cumprod))) > 0.1

    # Verify group delay tau_g against skrf S21 numerical derivative
    phase_skrf = np.unwrap(np.angle(net_casc.s[:, 1, 0]))
    tau_ref = -np.gradient(phase_skrf, freqs) / (2.0 * np.pi)
    np.testing.assert_allclose(res.group_delay_s, tau_ref, rtol=1e-10, atol=1e-15)


def test_standing_wave_port1_voltage_and_balun_scaling() -> None:
    """Verify exact 2.98x V0 standing-wave stress and Balun sqrt(N_Z) V/I scaling."""
    freqs = np.array([1e9])
    # |Gamma_S|=0.43 (VSWR=2.5), reflective stopband |Gamma_in|=0.95 -> 2.9794x V0
    gamma_s = 0.43 + 0.0j
    s_ref = np.zeros((1, 2, 2), dtype=np.complex128)
    s_ref[0, 0, 0] = 0.95 + 0.0j
    s_ref[0, 1, 1] = 0.95 + 0.0j
    s_ref[0, 0, 1] = 0.01
    s_ref[0, 1, 0] = 0.01

    stop_filter = ButterworthFilter("f_stop", f_low_hz=100e6, f_high_hz=200e6).model_copy(
        update={"fidelity": Fidelity.SPARAM, "s_params": InlineSParams(freqs_hz=freqs, s=s_ref)}
    )
    p_avail = 10.0  # 10 W
    z0 = 50.0
    v0 = np.sqrt(2.0 * z0 * p_avail)

    res = evaluate_linear_segment([stop_filter], freqs, gamma_s=gamma_s, gamma_l=0.0, p_avail_s_w=p_avail, z0_ohm=z0)
    gamma_in = res.gamma_in_stage[0, 0]
    expected_ratio = np.sqrt(1.0 - 0.43**2) * abs(1.0 + gamma_in) / abs(1.0 - 0.43 * gamma_in)
    assert np.isclose(abs(res.v_port_stage[0, 0]) / v0, expected_ratio, rtol=1e-12)
    assert np.isclose(abs(res.v_port_stage[0, 0]) / v0, 2.98, atol=5e-3)

    # Balun 1:2 (N_Z = 2.0 -> 100 Ohm differential output) scaling check
    balun = Balun(id="bal", impedance_ratio_nz=2.0, insertion_loss_db=0.0, vswr=1.0)
    res_bal = evaluate_linear_segment([balun], freqs, p_avail_s_w=1.0, z0_ohm=50.0)
    assert res_bal.z_ref_stage[0] == 50.0
    assert res_bal.z_ref_load == 100.0
    assert np.isclose(abs(res_bal.v_port_load[0]), np.sqrt(2.0) * abs(res_bal.v_port_stage[0, 0]), rtol=1e-12)
    assert np.isclose(abs(res_bal.i_port_load[0]), abs(res_bal.i_port_stage[0, 0]) / np.sqrt(2.0), rtol=1e-12)
    assert np.isclose(res_bal.p_del_load[0], 1.0, rtol=1e-12)


def test_multitone_stress_helper_and_batch_broadcasting() -> None:
    """Verify 14-tone Choven-2-style V_peak vs I_RMS stress and batched (B, n_freq) eval."""
    v_tones = np.array([10.0 + 0j] * 14)
    i_tones = np.array([0.2 + 0j] * 14)
    p_tones = np.array([1.0] * 14)
    stress = aggregate_multitone_port_stress(v_tones, i_tones, p_tones)
    assert np.isclose(stress.v_peak_multi_v, 140.0)
    assert np.isclose(stress.i_peak_multi_a, 2.8)
    assert np.isclose(stress.i_rms_multi_a, np.sqrt(0.5 * 14 * 0.2**2))
    assert np.isclose(stress.p_cw_total_w, 14.0)

    # Batch broadcast (B, n_freq) matches individual 1D slices identically
    freqs = np.linspace(500e6, 1500e6, 11)
    lna = GenericLNA("lna1", gain_db=18.0, vswr_in=1.5, vswr_out=1.3)
    cable = CoaxCable("c1", length_m=5.0)
    gs_batch = np.array([[0.1], [0.3], [0.45]])  # shape (3, 1) -> broadcasts to (3, 11)
    res_b = evaluate_linear_segment([cable, lna], freqs, gamma_s=gs_batch)
    assert res_b.g_a_tot.shape == (3, 11)
    for b in range(3):
        res_single = evaluate_linear_segment([cable, lna], freqs, gamma_s=gs_batch[b, 0])
        np.testing.assert_allclose(res_b.g_a_tot[b], res_single.g_a_tot, rtol=1e-13)
        np.testing.assert_allclose(res_b.g_t_tot[b], res_single.g_t_tot, rtol=1e-13)


# ---------------------------------------------------------------------------
# 2. Passive Passivity Clamping vs Full-Span K/mu & Active Oscillation Halt
# ---------------------------------------------------------------------------
def test_passive_passivity_clamping_non_fatal_and_touchstone_file(tmp_path: Path) -> None:
    """VNA |S11|=1.005 passive filter clamps cleanly with warning without halting Friis."""
    freqs = np.linspace(1e9, 2e9, 5)
    s_nonpassive = np.zeros((5, 2, 2), dtype=np.complex128)
    s_nonpassive[:, 0, 0] = 1.005 + 0j
    s_nonpassive[:, 1, 1] = 1.005 + 0j
    s_nonpassive[:, 0, 1] = 0.01
    s_nonpassive[:, 1, 0] = 0.01

    s2p_file = tmp_path / "measured_filter.s2p"
    net = skrf.Network(frequency=skrf.Frequency.from_f(freqs, unit="Hz"), s=s_nonpassive, z0=50.0)
    net.write_touchstone(str(s2p_file.with_suffix("")))

    filt = ButterworthFilter("f_vna", f_low_hz=1.2e9, f_high_hz=1.8e9).model_copy(
        update={"fidelity": Fidelity.SPARAM, "s2p_path": s2p_file}
    )
    res = evaluate_linear_segment([filt], freqs)
    assert not np.any(res.oscillation_hazard_mask)
    assert np.all(np.isfinite(res.g_a_tot))
    assert any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in res.warnings)
    sv = np.linalg.svd(res.s_stages[0], compute_uv=False)
    assert np.all(sv <= 1.0 + 1e-12)

    # Verify typed gain_delta_db contract on .s2p-backed node
    with pytest.raises(ValueError, match="gain_delta_db"):
        filt.model_copy(update={"insertion_loss_db": 2.0})
    filt_scaled = filt.model_copy(update={"gain_delta_db": -1.5})
    res_scaled = evaluate_linear_segment([filt_scaled], freqs)
    assert any(w.code == "SPARAM_OVERRIDE_APPLIED" for w in res_scaled.warnings)
    filt_param = filt.to_parametric(insertion_loss_db=2.0)
    assert not filt_param.is_sparam_backed
    assert filt_param.insertion_loss_db == 2.0


def test_full_span_rollett_k_mu_and_bidirectional_oscillation_halts() -> None:
    """Verify full-span K/mu vs skrf and both source- and load-induced OSCILLATION_HAZARD halts."""
    raw_freqs = np.array([100e6, 500e6, 1e9, 2e9])
    # Unstable at 100 MHz (|S11|=0.8, |S22|=0.8, |S12|=0.1, |S21|=8.0 -> K < 1),
    # unconditionally stable in-band at 1-2 GHz.
    s_lna = np.zeros((4, 2, 2), dtype=np.complex128)
    s_lna[:, 1, 0] = [8.0, 5.0, 5.0, 5.0]
    s_lna[:, 0, 1] = [0.1, 0.01, 0.01, 0.01]
    s_lna[:, 0, 0] = [0.8, 0.1, 0.1, 0.1]
    s_lna[:, 1, 1] = [0.8, 0.1, 0.1, 0.1]

    net_lna = skrf.Network(frequency=skrf.Frequency.from_f(raw_freqs, unit="Hz"), s=s_lna, z0=50.0)
    k_ours, _, _ = compute_rollett_k_mu(s_lna)
    np.testing.assert_allclose(k_ours, net_lna.stability, rtol=1e-12)

    lna = LNA(
        id="lna_oob",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=raw_freqs, s=s_lna),
    )

    # Evaluate ONLY in-band [1e9, 2e9] where LNA is stable -> must still emit CONDITIONAL_INSTABILITY_OOB
    res_inband = evaluate_linear_segment([lna], np.array([1e9, 2e9]))
    assert any(w.code == "CONDITIONAL_INSTABILITY_OOB" for w in res_inband.warnings)
    assert not np.any(res_inband.oscillation_hazard_mask)

    # 1. Source-induced oscillation: |Gamma_out| >= 1 (Gamma_S = 0.85 into 100 MHz LNA)
    res_src_osc = evaluate_linear_segment([lna], np.array([100e6]), gamma_s=0.85 + 0j, gamma_l=0.0)
    assert np.all(res_src_osc.oscillation_hazard_mask)
    assert np.all(np.isnan(res_src_osc.g_a_tot))
    assert any(
        w.code == "OSCILLATION_HAZARD" and w.severity == WarningSeverity.CRITICAL
        for w in res_src_osc.warnings
    )

    # 2. Load-induced oscillation: |Gamma_in| >= 1 behind a reflective downstream filter
    res_load_osc = evaluate_linear_segment([lna], np.array([100e6]), gamma_s=0.0, gamma_l=0.95 + 0j)
    assert np.all(res_load_osc.oscillation_hazard_mask)
    assert np.all(np.isnan(res_load_osc.g_a_tot))

    # Verify CascadeResult propagates NaN Friis NF and OSCILLATION_HAZARD
    chain = Chain(name="osc_chain", stages=[lna])
    casc_osc = evaluate_cascade(chain, np.array([100e6]), gamma_s=0.0, gamma_l=0.95 + 0j)
    assert np.all(casc_osc.oscillation_hazard_mask)
    assert np.all(np.isnan(casc_osc.nf_ieee_db))
    assert any(w.code == "OSCILLATION_HAZARD" for w in casc_osc.warnings)


# ---------------------------------------------------------------------------
# 3. Bosma Scalar Identity & sympy Mixed-T_phys Passive Cascades
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("t_phys_k", [233.15, 290.0, 358.15])
def test_bosma_uniform_tphys_passive_mismatched_identity(t_phys_k: float) -> None:
    """Validate mismatched uniform-T_phys passive chain vs Bosma scalar identity."""
    freqs = np.linspace(500e6, 1.5e9, 7)
    chain = Chain(
        name="passive_bosma",
        stages=[
            CoaxCable("c1", length_m=6.0, z0_line_ohm=75.0, t_phys_k=t_phys_k),
            BiasTee(id="bt1", insertion_loss_db=0.6, vswr=1.4, t_phys_k=t_phys_k),
            ButterworthFilter("f1", f_low_hz=600e6, f_high_hz=1400e6, order=3, t_phys_k=t_phys_k),
        ],
        antenna=Antenna(id="ant", vswr=2.2, t_ant_mode="ieee_290k"),
    )
    res = evaluate_cascade(chain, freqs)

    # Independent skrf G_A,tot
    nets = [
        skrf.Network(
            frequency=skrf.Frequency.from_f(freqs, unit="Hz"),
            s=res.rf_segment_result.s_stages[k],
            z0=50.0,
        )
        for k in range(3)
    ]
    ga_skrf = _skrf_available_gain(cascade_list(nets).s, chain.antenna.reflection_coeff(freqs))
    f_bosma = 1.0 + (1.0 / ga_skrf - 1.0) * (t_phys_k / T0_K)
    np.testing.assert_allclose(res.f_rx_ieee, f_bosma, rtol=1e-11, atol=1e-12)


def test_sympy_mixed_tphys_passive_cascade() -> None:
    """Validate mixed-T_phys 3-stage mast-to-shelter passive cascade vs exact sympy."""
    freqs = np.array([1e9])
    t1, t2, t3 = 233.15, 253.15, 328.15  # -40 C coax, -20 C bias-tee, +55 C indoor filter
    chain = Chain(
        name="mixed_t",
        stages=[
            CoaxCable("coax_out", length_m=10.0, z0_line_ohm=60.0, t_phys_k=t1),
            BiasTee(id="bt", insertion_loss_db=0.7, vswr=1.5, t_phys_k=t2),
            ButterworthFilter("flt_in", f_low_hz=800e6, f_high_hz=1200e6, order=3, t_phys_k=t3),
        ],
        antenna=Antenna(id="ant", vswr=2.5, t_ant_mode="ieee_290k"),
    )
    res = evaluate_cascade(chain, freqs)

    ga1, ga2, ga3, tp1, tp2, tp3, t0 = sp.symbols("ga1 ga2 ga3 tp1 tp2 tp3 t0", positive=True)
    f1 = 1 + (1 / ga1 - 1) * (tp1 / t0)
    f2 = 1 + (1 / ga2 - 1) * (tp2 / t0)
    f3 = 1 + (1 / ga3 - 1) * (tp3 / t0)
    f_tot_sym = f1 + (f2 - 1) / ga1 + (f3 - 1) / (ga1 * ga2)

    subs = {
        ga1: float(res.g_a_stage[0, 0]),
        ga2: float(res.g_a_stage[1, 0]),
        ga3: float(res.g_a_stage[2, 0]),
        tp1: t1,
        tp2: t2,
        tp3: t3,
        t0: T0_K,
    }
    f_expected = float(f_tot_sym.evalf(subs=subs))
    assert np.isclose(res.f_rx_ieee[0], f_expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Single-Superhet Wave Handoff, Dual-Pass Noise, 50-Ohm IIP3/IIP2 & Attribution
# ---------------------------------------------------------------------------
def test_single_superhet_handoff_dual_pass_noise_and_sympy() -> None:
    """Validate Single-Superhet RF->IF handoff, dual-pass T_sys, SSB/DSB mixer & attribution."""
    freqs_rf = np.array([1.8e9])
    # Low-side LO at 1.5 GHz -> f_IF = 300 MHz, f_im = 1.2 GHz
    # Distinct T_ant(f_sig) = 150 K, T_ant(f_im) = 1200 K
    ant = Antenna(id="ant", vswr=2.0, t_ant_mode="custom", t_ant_k=150.0)
    lna_rf = LNA(
        id="lna_rf",
        gain_db=14.0,
        nf_db=1.8,
        iip3_dbm=12.0,
        iip2_dbm=42.0,
        vswr_in=1.8,
        vswr_out=1.5,
        s12_db=-35.0,
    )
    mix = GenericMixer(
        "mix1",
        lo_freq_hz=1.5e9,
        conversion_gain_db=-7.5,
        nf_db=8.0,
        nf_spec_type="ssb",
        lo_side="low",
        r_irm_db=12.0,
        iip3_dbm=22.0,
        iip2_dbm=55.0,
        vswr_rf=1.6,
        vswr_if=1.5,
        is_passive=True,
    ).model_copy(update={"t_phys_k": 340.0})
    lna_if = GenericLNA("if_amp", gain_db=20.0, nf_db=3.0, iip3_dbm=25.0, iip2_dbm=60.0, vswr_in=1.4)

    chain = Chain(name="superhet", stages=[lna_rf, mix, lna_if], antenna=ant)
    t_ant_sig = 150.0
    t_ant_im = 1200.0
    res = evaluate_cascade(chain, freqs_rf, t_ant_k=t_ant_sig, t_ant_im_k=t_ant_im, linearity_mode="coherent")

    # Verify exact RF->IF available-power wave handoff vs independent sympy check
    ga_rf_s, ga_rf_i, gca_m, ga_if = sp.symbols("ga_rfs ga_rfi gca_m ga_if", positive=True)
    te_rf_s, te_rf_i, te_m, te_if = sp.symbols("te_rfs te_rfi te_m te_if", nonnegative=True)
    r_irm_s, t0_s, ta_s, ta_i = sp.symbols("r_irm t0 ta_s ta_i", positive=True)

    # Pass 1: IEEE (both RF signal & image leaves at T0)
    tout_rfs_1 = (t0_s + te_rf_s) * ga_rf_s
    tout_rfi_1 = (t0_s + te_rf_i) * ga_rf_i
    tout_m_1 = gca_m * (tout_rfs_1 + tout_rfi_1 / r_irm_s + te_m)
    tout_if_1 = (tout_m_1 + te_if) * ga_if
    t_rx_sym = tout_if_1 / (ga_rf_s * gca_m * ga_if) - t0_s

    # Pass 2: Operating T_sys (distinct T_ant at sig and image leaves)
    tout_rfs_2 = (ta_s + te_rf_s) * ga_rf_s
    tout_rfi_2 = (ta_i + te_rf_i) * ga_rf_i
    tout_m_2 = gca_m * (tout_rfs_2 + tout_rfi_2 / r_irm_s + te_m)
    tout_if_2 = (tout_m_2 + te_if) * ga_if
    t_sys_sym = tout_if_2 / (ga_rf_s * gca_m * ga_if)

    subs = {
        ga_rf_s: float(res.g_a_stage[0, 0]),
        ga_rf_i: float(res.rf_image_segment_result.g_a_tot[0]),
        gca_m: float(res.g_a_stage[1, 0]),
        ga_if: float(res.g_a_stage[2, 0]),
        te_rf_s: float(res.t_e_stage_k[0, 0]),
        te_rf_i: float(T0_K * (10 ** (1.8 / 10) - 1)),
        te_m: float(res.t_e_stage_k[1, 0]),
        te_if: float(res.t_e_stage_k[2, 0]),
        r_irm_s: 10.0 ** (12.0 / 10.0),
        t0_s: T0_K,
        ta_s: t_ant_sig,
        ta_i: t_ant_im,
    }
    assert np.isclose(res.t_rx_ieee_k[0], float(t_rx_sym.evalf(subs=subs)), rtol=1e-12)
    assert np.isclose(res.t_sys_k[0], float(t_sys_sym.evalf(subs=subs)), rtol=1e-12)

    # Confirm naive additive identity fails when T_ant(f_im) != 290 K and R_IRM is finite
    naive_t_sys = t_ant_sig + res.t_rx_ieee_k[0]
    assert abs(res.t_sys_k[0] - naive_t_sys) > 1.0

    # Confirm exact 100% closed-sum attribution for NF, T_sys, and IIP3 (coherent & incoherent)
    assert np.isclose(np.sum(res.nf_contrib_pct[:, 0]) + res.image_nf_contrib_pct[0], 100.0, rtol=1e-12)
    assert np.isclose(
        np.sum(res.t_sys_contrib_pct[:, 0])
        + res.image_t_sys_contrib_pct[0]
        + res.antenna_t_sys_contrib_pct[0],
        100.0,
        rtol=1e-12,
    )
    assert np.isclose(np.sum(res.iip3_contrib_pct[:, 0]), 100.0, rtol=1e-12)

    res_incoh = evaluate_cascade(chain, freqs_rf, t_ant_k=t_ant_sig, t_ant_im_k=t_ant_im, linearity_mode="incoherent")
    assert np.isclose(np.sum(res_incoh.iip3_contrib_pct[:, 0]), 100.0, rtol=1e-12)

    # Confirm ACTIVE_MISMATCH_NF_UNCERTAINTY warning was emitted for mismatched scalar LNA
    assert any(w.code == "ACTIVE_MISMATCH_NF_UNCERTAINTY" and w.stage_id == "lna_rf" for w in res.warnings)


def test_mixer_limits_dsb_ssb_guards_and_dual_superhet_error() -> None:
    """Verify standalone SSB, +3.0103 dB DSB penalty, negative T_mix_equiv NaN, and M>=2 error."""
    freqs = np.array([1.8e9])

    # 1. Standalone SSB mixer (R_IRM = inf -> 60 dB) matches datasheet NF with zero 3 dB error
    m_ssb = GenericMixer("m_ssb", lo_freq_hz=1.5e9, nf_db=7.5, nf_spec_type="ssb", r_irm_db=60.0, vswr_rf=1.0, vswr_if=1.0)
    res_ssb = evaluate_cascade(Chain(stages=[m_ssb]), freqs)
    assert np.isclose(res_ssb.nf_ieee_db[0], 7.5, atol=1e-5)

    # 2. Wideband high-gain LNA + ideal DSB mixer (R_IRM = 0 dB, NF_DSB = 0.001 dB) -> +3.0103 dB penalty
    lna_wb = GenericLNA("lna_wb", gain_db=40.0, nf_db=2.0, vswr_in=1.0, vswr_out=1.0)
    m_dsb_ideal = GenericMixer("m_dsb", lo_freq_hz=1.5e9, nf_db=1e-4, nf_spec_type="dsb", r_irm_db=0.0, vswr_rf=1.0, vswr_if=1.0)
    res_dsb = evaluate_cascade(Chain(stages=[lna_wb, m_dsb_ideal]), freqs)
    expected_nf = 10 * np.log10(2.0 * 10 ** (2.0 / 10.0) - 1.0)  # F_tot = F_LNA + (F_LNA - 1) from image! Wait:
    # At T_in=T0, LNA output is T0*F_LNA*G at sig & im -> mixer sums both -> T_rx = T_LNA + T0*F_LNA -> F_tot = 2*F_LNA!
    expected_nf = 10.0 * np.log10(2.0 * 10.0 ** (2.0 / 10.0))
    assert np.isclose(res_dsb.nf_ieee_db[0], expected_nf, atol=1e-3)

    # 3. Physically inconsistent SSB NF (< 1 + 1/R_IRM) -> NaN + CRITICAL MIXER_NF_SPEC_INCONSISTENT
    m_bad = GenericMixer("m_bad", lo_freq_hz=1.5e9, nf_db=2.0, nf_spec_type="ssb", r_irm_db=0.0)
    res_bad = evaluate_cascade(Chain(stages=[m_bad]), freqs)
    assert np.isnan(res_bad.nf_ieee_db[0])
    assert any(
        w.code == "MIXER_NF_SPEC_INCONSISTENT" and w.severity == WarningSeverity.CRITICAL
        for w in res_bad.warnings
    )

    # 4. Invalid Mixer input parameters raise ValueError
    with pytest.raises(ValueError):
        Mixer(id="m_neg_r", r_irm_db=-1.0)
    with pytest.raises(ValueError):
        Mixer(id="m_zero_nf", nf_db=0.0)

    # 5. Reactive mixer image termination warning when Filter precedes passive Mixer
    filt = ButterworthFilter("f_pre", f_low_hz=1.6e9, f_high_hz=2.0e9, order=5)
    m_ok = GenericMixer("m_ok", lo_freq_hz=1.5e9, nf_db=7.5, nf_spec_type="ssb", r_irm_db=0.0)
    res_react = evaluate_cascade(Chain(stages=[filt, m_ok]), freqs)
    assert any(w.code == "REACTIVE_MIXER_IMAGE_TERMINATION" for w in res_react.warnings)

    # 6. Dual-Superhet (M >= 2) explicitly raises NotImplementedError in Phase 1
    m2 = GenericMixer("m2", lo_freq_hz=200e6)
    with pytest.raises(NotImplementedError, match="Phase 2"):
        evaluate_cascade(Chain(stages=[m_ok, m2]), freqs)


def test_50ohm_iip3_iip2_referral_standalone_and_full_noise_params() -> None:
    """Verify exact 50-Ohm standalone LNA IIP3/IIP2 identity, Pozar Eq 12.23, temp drift & helpers."""
    freqs = np.array([1e9])
    # Standalone mismatched LNA in 50 Ohm: |S11|=0.45 must recover EXACT datasheet IIP3_50 & IIP2_50!
    lna = LNA(
        id="lna_mis",
        gain_db=17.0,
        nf_db=1.5,
        iip3_dbm=11.3,
        iip2_dbm=43.7,
        s11_complex=0.45 * np.exp(1j * 0.8),
        s22_complex=0.25 * np.exp(-1j * 0.4),
        s12_db=-40.0,
        f_min_db=1.1,
        gamma_opt=0.3 * np.exp(1j * 0.5),
        rn_ohm=18.0,
        gain_tempco_db_per_c=-0.02,
        nf_tempco_db_per_c=0.01,
    )
    res = evaluate_cascade(Chain(stages=[lna]), freqs, gamma_s=0.0, gamma_l=0.0)
    assert np.isclose(res.iip3_coh_dbm[0], 11.3, atol=1e-12)
    assert np.isclose(res.iip3_incoh_dbm[0], 11.3, atol=1e-12)
    assert np.isclose(res.iip2_coh_dbm[0], 43.7, atol=1e-12)
    assert np.isclose(res.iip2_incoh_dbm[0], 43.7, atol=1e-12)

    # Full noise parameters (Pozar Eq 12.23) vs sympy under mismatched gamma_s = 0.4*exp(-0.3j)
    gs = 0.4 * np.exp(-1j * 0.3)
    res_nf = evaluate_cascade(Chain(stages=[lna]), freqs, gamma_s=gs)
    f_min = 10 ** (1.1 / 10)
    f_pozar = f_min + 4.0 * (18.0 / 50.0) * abs(gs - lna.gamma_opt) ** 2 / (
        (1.0 - abs(gs) ** 2) * abs(1.0 + lna.gamma_opt) ** 2
    )
    assert np.isclose(res_nf.f_rx_ieee[0], f_pozar, rtol=1e-12)
    # Full noise params provided -> must NOT emit ACTIVE_MISMATCH_NF_UNCERTAINTY
    assert not any(w.code == "ACTIVE_MISMATCH_NF_UNCERTAINTY" for w in res_nf.warnings)

    # HIGH_VSWR_LINEARITY_UNCERTAINTY triggers when |Gamma_in| > 0.5
    lna_high_vswr = lna.model_copy(update={"s11_complex": 0.65 + 0j})
    res_hv = evaluate_cascade(Chain(stages=[lna_high_vswr]), freqs)
    assert any(w.code == "HIGH_VSWR_LINEARITY_UNCERTAINTY" for w in res_hv.warnings)

    # Thermal gain/NF drift across -40 C to +85 C
    res_hot = evaluate_cascade(Chain(stages=[lna]), freqs, temp_c=85.0)
    assert np.isclose(res_hot.g_a_tot_db[0] - res.g_a_tot_db[0], -0.02 * (85.0 - 25.0), atol=1e-12)

    # Native Python list helpers & unique ID enforcement
    pad = GenericDSA("pad1", attenuation_db=3.0)
    c1 = Chain(stages=[lna])
    c2 = insert_stage(c1, "lna_mis", pad)
    assert [s.id for s in c2.stages] == ["pad1", "lna_mis"]
    c3 = replace_stage(c2, "pad1", GenericDSA("pad2", attenuation_db=6.0))
    assert [s.id for s in c3.stages] == ["pad2", "lna_mis"]
    c4 = bypass_stage(c3, "lna_mis")
    assert c4.stages[1].bypassed is True
    with pytest.raises(ValueError, match="Duplicate node.id"):
        Chain(stages=[pad, pad])
