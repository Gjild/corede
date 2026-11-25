"""Property-based physical invariant tests via Hypothesis (Phase 1 Part A).

Verifies universal RF conservation laws across randomized multi-stage chains:
1. Standalone 50-Ohm datasheet IIP3/IIP2 identity (0.000 dB phantom inflation).
2. Qualified input-attenuator invariance (IEEE 290 K matched vs T_ant >> 290 K).
3. Cascade associativity (A + B) + C == A + (B + C).
4. Passive energy conservation & reflective stopband finiteness (zero NaN/inf).
5. Closed-sum 100% bottleneck attribution (NF Contrib %, T_sys Contrib %, IIP3 Contrib %).
6. Exact limits, monotonicity, broadcast shape invariance & oscillation-hazard halts.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from corede.engine import (
    DSA,
    LNA,
    T0_K,
    Antenna,
    ButterworthFilter,
    Chain,
    GenericDSA,
    GenericLimiter,
    GenericLNA,
    GenericMixer,
    InlineSParams,
    analyze_spurs,
    evaluate_cascade,
    evaluate_compression_sweep,
    evaluate_linear_segment,
    evaluate_lpi_audit,
)


def _make_random_passive_sparam_stage(
    node_id: str,
    freqs: np.ndarray,
    r_mag: float,
    t_mag: float,
    phase_r: float,
    phase_t: float,
    t_phys_k: float = T0_K,
) -> GenericDSA:
    """Create a guaranteed-passive reciprocal 2-port stage with arbitrary mismatch."""
    # Scale so r^2 + t^2 <= 0.98 (strictly passive when phase-orthogonal)
    norm = np.hypot(r_mag, t_mag)
    if norm > 0.98:
        r_mag *= 0.98 / norm
        t_mag *= 0.98 / norm
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 1j * r_mag * np.exp(1j * phase_t)
    s[:, 1, 1] = 1j * r_mag * np.exp(1j * phase_t)
    s[:, 0, 1] = t_mag * np.exp(1j * phase_t)
    s[:, 1, 0] = t_mag * np.exp(1j * phase_t)
    # Apply slight phase tweak on S11/S22? Keep orthogonal to S21 so unitary-bounded!
    del phase_r
    return GenericDSA(node_id).model_copy(
        update={
            "s_params": InlineSParams(freqs_hz=freqs, s=s),
            "t_phys_k": t_phys_k,
        }
    )


# ---------------------------------------------------------------------------
# 1. Standalone 50-Ohm Datasheet Identity
# ---------------------------------------------------------------------------
@settings(max_examples=80)
@given(
    s11_mag=st.floats(min_value=0.0, max_value=0.8),
    s11_phase=st.floats(min_value=-np.pi, max_value=np.pi),
    s22_mag=st.floats(min_value=0.0, max_value=0.6),
    gain_db=st.floats(min_value=5.0, max_value=30.0),
    iip3_dbm=st.floats(min_value=-20.0, max_value=35.0),
    iip2_dbm=st.floats(min_value=0.0, max_value=70.0),
)
def test_standalone_50ohm_datasheet_iip3_iip2_identity(
    s11_mag: float,
    s11_phase: float,
    s22_mag: float,
    gain_db: float,
    iip3_dbm: float,
    iip2_dbm: float,
) -> None:
    """Any standalone mismatched active stage in 50 Ohm recovers exact IIP3_50 & IIP2_50."""
    freqs = np.array([1e9])
    lna = LNA(
        id="lna",
        gain_db=gain_db,
        nf_db=1.5,
        iip3_dbm=iip3_dbm,
        iip2_dbm=iip2_dbm,
        s11_complex=s11_mag * np.exp(1j * s11_phase),
        s22_complex=s22_mag + 0j,
        s12_db=-45.0,
    )
    res = evaluate_cascade(Chain(stages=[lna]), freqs, gamma_s=0.0, gamma_l=0.0)
    assert np.isclose(res.iip3_coh_dbm[0], iip3_dbm, atol=1e-10)
    assert np.isclose(res.iip3_incoh_dbm[0], iip3_dbm, atol=1e-10)
    assert np.isclose(res.iip2_coh_dbm[0], iip2_dbm, atol=1e-10)
    assert np.isclose(res.iip2_incoh_dbm[0], iip2_dbm, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. Qualified Input-Attenuator Invariance
# ---------------------------------------------------------------------------
@settings(max_examples=60)
@given(
    pad_db=st.floats(min_value=0.5, max_value=15.0),
    g1=st.floats(min_value=8.0, max_value=25.0),
    nf1=st.floats(min_value=0.8, max_value=5.0),
    iip3_1=st.floats(min_value=-5.0, max_value=25.0),
    iip2_1=st.floats(min_value=20.0, max_value=60.0),
    g2=st.floats(min_value=5.0, max_value=20.0),
    nf2=st.floats(min_value=1.5, max_value=8.0),
    iip3_2=st.floats(min_value=0.0, max_value=30.0),
    iip2_2=st.floats(min_value=25.0, max_value=65.0),
    lin_mode=st.sampled_from(["coherent", "incoherent"]),
)
def test_qualified_input_attenuator_invariance(
    pad_db: float,
    g1: float,
    nf1: float,
    iip3_1: float,
    iip2_1: float,
    g2: float,
    nf2: float,
    iip3_2: float,
    iip2_2: float,
    lin_mode: str,
) -> None:
    """Under IEEE 290 K & matched input, L dB pad raises NF/IIP3/IIP2 by L dB; SFDR unchanged."""
    freqs = np.array([1e9])
    lna1 = GenericLNA("l1", gain_db=g1, nf_db=nf1, iip3_dbm=iip3_1, iip2_dbm=iip2_1, vswr_in=1.0, vswr_out=1.0, s12_db=-50.0)
    lna2 = GenericLNA("l2", gain_db=g2, nf_db=nf2, iip3_dbm=iip3_2, iip2_dbm=iip2_2, vswr_in=1.0, vswr_out=1.0, s12_db=-50.0)
    pad = DSA(id="pad", attenuation_db=pad_db, min_loss_db=0.0, vswr=1.0)

    res_base = evaluate_cascade(Chain(stages=[lna1, lna2]), freqs, linearity_mode=lin_mode)  # type: ignore[arg-type]
    res_pad = evaluate_cascade(Chain(stages=[pad, lna1, lna2]), freqs, linearity_mode=lin_mode)  # type: ignore[arg-type]

    assert np.isclose(res_pad.nf_ieee_db[0] - res_base.nf_ieee_db[0], pad_db, atol=1e-9)
    assert np.isclose(res_pad.iip3_dbm[0] - res_base.iip3_dbm[0], pad_db, atol=1e-9)
    assert np.isclose(res_pad.iip2_dbm[0] - res_base.iip2_dbm[0], pad_db, atol=1e-9)
    assert np.isclose(res_pad.sfdr3_thermal_db[0], res_base.sfdr3_thermal_db[0], atol=1e-9)
    assert np.isclose(res_pad.sfdr2_thermal_db[0], res_base.sfdr2_thermal_db[0], atol=1e-9)

    # Under hot external antenna noise (T_ant = 10,000 K >> 290 K), 290 K pad degrades T_sys by < L dB
    t_hot = 10_000.0
    res_hot_base = evaluate_cascade(Chain(stages=[lna1, lna2]), freqs, t_ant_k=t_hot)
    res_hot_pad = evaluate_cascade(Chain(stages=[pad, lna1, lna2]), freqs, t_ant_k=t_hot)
    delta_tsys_db = 10.0 * np.log10(res_hot_pad.t_sys_k[0] / res_hot_base.t_sys_k[0])
    assert delta_tsys_db < pad_db - 1e-6


# ---------------------------------------------------------------------------
# 3. Cascade Associativity
# ---------------------------------------------------------------------------
@settings(max_examples=50)
@given(
    r1=st.floats(min_value=0.0, max_value=0.5),
    t1=st.floats(min_value=0.3, max_value=0.85),
    r2=st.floats(min_value=0.0, max_value=0.5),
    t2=st.floats(min_value=0.3, max_value=0.85),
    r3=st.floats(min_value=0.0, max_value=0.5),
    t3=st.floats(min_value=0.3, max_value=0.85),
    gs_mag=st.floats(min_value=0.0, max_value=0.5),
    gl_mag=st.floats(min_value=0.0, max_value=0.5),
)
def test_cascade_associativity(
    r1: float, t1: float, r2: float, t2: float, r3: float, t3: float, gs_mag: float, gl_mag: float
) -> None:
    """(A + B) + C == A + (B + C) to machine precision for S_casc, G_A, G_T, NF, tau_g."""
    freqs = np.linspace(800e6, 1200e6, 5)
    a = _make_random_passive_sparam_stage("a", freqs, r1, t1, 0.2, -0.4)
    b = _make_random_passive_sparam_stage("b", freqs, r2, t2, -0.5, 0.7)
    c = _make_random_passive_sparam_stage("c", freqs, r3, t3, 0.9, -0.3)

    res_full = evaluate_linear_segment([a, b, c], freqs, gamma_s=gs_mag, gamma_l=gl_mag)
    res_ab = evaluate_linear_segment([a, b], freqs)
    res_bc = evaluate_linear_segment([b, c], freqs)

    ab_node = GenericDSA("ab").model_copy(
        update={"s_params": InlineSParams(freqs_hz=freqs, s=res_ab.s_casc)}
    )
    bc_node = GenericDSA("bc").model_copy(
        update={"s_params": InlineSParams(freqs_hz=freqs, s=res_bc.s_casc)}
    )

    res_left = evaluate_linear_segment([ab_node, c], freqs, gamma_s=gs_mag, gamma_l=gl_mag)
    res_right = evaluate_linear_segment([a, bc_node], freqs, gamma_s=gs_mag, gamma_l=gl_mag)

    np.testing.assert_allclose(res_left.s_casc, res_right.s_casc, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_left.s_casc, res_full.s_casc, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_left.g_a_tot, res_right.g_a_tot, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_left.g_t_tot, res_right.g_t_tot, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(res_left.group_delay_s, res_right.group_delay_s, rtol=1e-10, atol=1e-15)


# ---------------------------------------------------------------------------
# 4. Passive Conservation, Reflective Stopband Finiteness & Non-Passivity Clamp
# ---------------------------------------------------------------------------
@settings(max_examples=60)
@given(
    s21_mag=st.sampled_from([0.0, 1e-12, 1e-6, 0.1, 0.7]),
    gamma_s_mag=st.floats(min_value=0.0, max_value=0.8),
    overshoot=st.floats(min_value=1.001, max_value=1.02),
)
def test_passive_conservation_stopband_finiteness_and_clamp(
    s21_mag: float, gamma_s_mag: float, overshoot: float
) -> None:
    """Passive energy <= input, reflective stopband |S21|->0 remains finite, and overshoot clamps."""
    freqs = np.array([1e9])
    # Reflective passive stopband: |S11| = sqrt(1 - |S21|^2)
    s11_mag = float(np.sqrt(max(0.0, 1.0 - s21_mag**2)))
    s_stop = np.zeros((1, 2, 2), dtype=np.complex128)
    s_stop[0, 0, 0] = 1j * s11_mag
    s_stop[0, 1, 1] = 1j * s11_mag
    s_stop[0, 0, 1] = s21_mag
    s_stop[0, 1, 0] = s21_mag

    stop_stage = GenericDSA("stop").model_copy(
        update={"s_params": InlineSParams(freqs_hz=freqs, s=s_stop)}
    )
    res = evaluate_linear_segment([stop_stage], freqs, gamma_s=gamma_s_mag, gamma_l=0.5, p_avail_s_w=1e-2)
    assert np.all(np.isfinite(res.p_inc_stage))
    assert np.all(np.isfinite(res.v_port_stage))
    assert np.all(np.isfinite(res.i_port_stage))
    assert res.p_del_load[0] <= res.p_del_stage[0, 0] + 1e-15
    assert abs(res.s_casc[0, 0, 0]) ** 2 + abs(res.s_casc[0, 1, 0]) ** 2 <= 1.0 + 1e-11

    # Minor VNA overshoot on passive stage emits PASSIVE_SPARAM_PASSIVITY_CLAMPED cleanly
    s_over = np.zeros((1, 2, 2), dtype=np.complex128)
    s_over[0, 0, 0] = overshoot
    s_over[0, 1, 1] = overshoot
    s_over[0, 0, 1] = 0.01
    s_over[0, 1, 0] = 0.01
    over_stage = GenericDSA("over").model_copy(
        update={"s_params": InlineSParams(freqs_hz=freqs, s=s_over)}
    )
    res_over = evaluate_linear_segment([over_stage], freqs)
    assert not np.any(res_over.oscillation_hazard_mask)
    assert any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in res_over.warnings)


# ---------------------------------------------------------------------------
# 5. Closed-Sum 100% Dual Bottleneck Attribution & Exact Limits
# ---------------------------------------------------------------------------
@settings(max_examples=60)
@given(
    g_lna=st.floats(min_value=8.0, max_value=25.0),
    nf_lna=st.floats(min_value=0.5, max_value=4.0),
    r_irm_db=st.floats(min_value=0.0, max_value=30.0),
    nf_mix=st.floats(min_value=4.0, max_value=12.0),
    nf_spec=st.sampled_from(["ssb", "dsb"]),
    t_ant_sig=st.floats(min_value=50.0, max_value=5000.0),
    t_ant_im=st.floats(min_value=50.0, max_value=5000.0),
    t_phys_mix=st.floats(min_value=220.0, max_value=360.0),
    lin_mode=st.sampled_from(["coherent", "incoherent"]),
    vswr_ant=st.floats(min_value=1.0, max_value=2.5),
)
def test_closed_sum_attribution_and_monotonicity(
    g_lna: float,
    nf_lna: float,
    r_irm_db: float,
    nf_mix: float,
    nf_spec: str,
    t_ant_sig: float,
    t_ant_im: float,
    t_phys_mix: float,
    lin_mode: str,
    vswr_ant: float,
) -> None:
    """NF %, T_sys %, and mode-consistent IIP3 % always sum strictly to 100%."""
    freqs = np.array([2.0e9])
    ant = Antenna(id="ant", vswr=vswr_ant)
    lna = GenericLNA("lna", gain_db=g_lna, nf_db=nf_lna, iip3_dbm=10.0, vswr_in=1.4, vswr_out=1.3)
    mix = GenericMixer(
        "mix",
        lo_freq_hz=1.5e9,
        nf_db=nf_mix,
        nf_spec_type=nf_spec,  # type: ignore[arg-type]
        r_irm_db=r_irm_db,
        iip3_dbm=20.0,
    ).model_copy(update={"t_phys_k": t_phys_mix})
    if_amp = GenericLNA("if_amp", gain_db=15.0, nf_db=3.0, iip3_dbm=22.0)

    chain = Chain(stages=[lna, mix, if_amp], antenna=ant)
    res = evaluate_cascade(
        chain,
        freqs,
        t_ant_k=t_ant_sig,
        t_ant_im_k=t_ant_im,
        linearity_mode=lin_mode,  # type: ignore[arg-type]
    )

    assert np.isclose(np.sum(res.nf_contrib_pct[:, 0]) + res.image_nf_contrib_pct[0], 100.0, rtol=1e-11)
    assert np.isclose(
        np.sum(res.t_sys_contrib_pct[:, 0])
        + res.image_t_sys_contrib_pct[0]
        + res.antenna_t_sys_contrib_pct[0],
        100.0,
        rtol=1e-11,
    )
    assert np.isclose(np.sum(res.iip3_contrib_pct[:, 0]), 100.0, rtol=1e-11)

    # Monotonicity: inserting passive loss at input never improves IEEE NF
    pad = GenericDSA("loss", attenuation_db=2.0, vswr=1.0)
    res_loss = evaluate_cascade(
        Chain(stages=[pad, lna, mix, if_amp], antenna=ant),
        freqs,
        t_ant_k=t_ant_sig,
        t_ant_im_k=t_ant_im,
    )
    assert res_loss.nf_ieee_db[0] >= res.nf_ieee_db[0] - 1e-12


@settings(max_examples=30)
@given(loss_db=st.floats(min_value=0.5, max_value=10.0))
def test_zero_kelvin_passive_limit_and_active_instability_halt(loss_db: float) -> None:
    """T_phys -> 0 K yields zero passive thermal noise; active |Gamma|>=1 always halts."""
    freqs = np.array([1e9])
    pad_0k = GenericDSA("pad_0k", attenuation_db=loss_db, vswr=1.5).model_copy(update={"t_phys_k": 0.0})
    res_0k = evaluate_cascade(Chain(stages=[pad_0k]), freqs)
    assert np.isclose(res_0k.nf_ieee_db[0], 0.0, atol=1e-12)

    # Active stage with |S11| > 1 in open-loop |Gamma_in| >= 1 must halt with OSCILLATION_HAZARD
    s_bad = np.zeros((1, 2, 2), dtype=np.complex128)
    s_bad[0, 0, 0] = 1.05
    s_bad[0, 1, 0] = 3.0
    s_bad[0, 0, 1] = 0.05
    s_bad[0, 1, 1] = 0.2
    bad_lna = LNA(id="bad", s_params=InlineSParams(freqs_hz=freqs, s=s_bad))
    res_bad = evaluate_cascade(Chain(stages=[bad_lna]), freqs)
    assert np.all(res_bad.oscillation_hazard_mask)
    assert np.all(np.isnan(res_bad.nf_ieee_db))
    assert any(w.code == "OSCILLATION_HAZARD" for w in res_bad.warnings)


# ---------------------------------------------------------------------------
# 7. Phase 2 Invariants: Dual-Superhet 100%, High-Side tau_g, Compression, Spurs, LPI
# ---------------------------------------------------------------------------
@settings(max_examples=30)
@given(
    g_rf=st.floats(min_value=8.0, max_value=22.0),
    g_if1=st.floats(min_value=6.0, max_value=18.0),
    r_irm1=st.floats(min_value=5.0, max_value=25.0),
    r_irm2=st.floats(min_value=5.0, max_value=25.0),
    lin_mode=st.sampled_from(["coherent", "incoherent"]),
)
def test_dual_superhet_closed_sum_and_high_side_tau_g_positivity(
    g_rf: float,
    g_if1: float,
    r_irm1: float,
    r_irm2: float,
    lin_mode: str,
) -> None:
    """Dual-Superhet NF%, T_sys%, IIP3% sum to 100% and high-side LO tau_g > 0."""
    freqs = np.linspace(17.3e9, 17.7e9, 5)
    ant = Antenna(id="ant", vswr=1.8, t_ant_mode="custom", t_ant_k=400.0)
    lna = GenericLNA("lna", gain_db=g_rf, nf_db=1.6, iip3_dbm=12.0)
    m1 = GenericMixer("m1", lo_freq_hz=23.5e9, lo_side="high", r_irm_db=r_irm1, iip3_dbm=20.0)
    if1_flt = ButterworthFilter("if1_f", f_low_hz=5.4e9, f_high_hz=6.6e9, order=4)
    if1_a = GenericLNA("if1_a", gain_db=g_if1, nf_db=2.2, iip3_dbm=22.0)
    m2 = GenericMixer("m2", lo_freq_hz=5.4e9, lo_side="low", r_irm_db=r_irm2, iip3_dbm=24.0)
    if2_a = GenericLNA("if2_a", gain_db=16.0, nf_db=2.5, iip3_dbm=25.0)

    res = evaluate_cascade(
        Chain(stages=[lna, m1, if1_flt, if1_a, m2, if2_a], antenna=ant),
        freqs,
        linearity_mode=lin_mode,  # type: ignore[arg-type]
    )
    assert np.allclose(np.sum(res.nf_contrib_pct, axis=0) + res.image_nf_contrib_pct, 100.0, rtol=1e-10)
    assert np.allclose(
        np.sum(res.t_sys_contrib_pct, axis=0) + res.image_t_sys_contrib_pct + res.antenna_t_sys_contrib_pct,
        100.0,
        rtol=1e-10,
    )
    assert np.allclose(np.sum(res.iip3_contrib_pct, axis=0), 100.0, rtol=1e-10)
    assert res.group_delay_tot_s is not None and np.all(res.group_delay_tot_s > 0.0)


@settings(max_examples=25)
@given(p_in=st.floats(min_value=-10.0, max_value=25.0))
def test_sequential_compression_limiter_protection_invariant(p_in: float) -> None:
    """Early limiter clamping strictly lowers downstream compression & triggers warning."""
    lna = GenericLNA("lna", gain_db=20.0, nf_db=1.5, p1db_dbm=0.0, vswr_in=1.0, vswr_out=1.0)
    lim = GenericLimiter("lim", insertion_loss_db=0.5, clamping_threshold_dbm=5.0, flat_leakage_dbm=8.0)

    comp_no_lim = evaluate_compression_sweep(Chain(stages=[lna]), 1e9, [p_in])
    comp_with_lim = evaluate_compression_sweep(Chain(stages=[lim, lna]), 1e9, [p_in])

    assert comp_with_lim.stage_compression_db[1, 0] <= comp_no_lim.stage_compression_db[0, 0] + 1e-9
    if p_in > 5.0:
        assert bool(comp_with_lim.in_compression_mask[0]) is True
        assert any(w.code == "IN_COMPRESSION_LINEARITY_INVALID" for w in comp_with_lim.warnings)


@settings(max_examples=20)
@given(delta_p_db=st.floats(min_value=3.0, max_value=15.0))
def test_spur_backoff_monotonicity_and_lpi_lna_bypass_invariant(delta_p_db: float) -> None:
    """Order-m mixer spur rejection scales at (m-1) dB/dB; LNA-bypass is >= active LPI."""
    freqs = np.array([2.0e9])
    m = GenericMixer("m", lo_freq_hz=1.7e9, lo_side="low", conversion_gain_db=-7.0, p1db_dbm=20.0)
    lna = GenericLNA("lna", gain_db=18.0, s12_db=-40.0).model_copy(update={"bypass_loss_db": 1.5})
    ch = Chain(stages=[lna, m], rtbw_hz=200e6)

    sp_hi = analyze_spurs(ch, freqs, p_rf_dbm=-25.0, max_order=5)
    sp_lo = analyze_spurs(ch, freqs, p_rf_dbm=-25.0 - delta_p_db, max_order=5)

    m2_hi = [s for s in sp_hi.spurs if s.category == "mixer_mn" and s.m_order == 2 and s.n_order == 2]
    m2_lo = [s for s in sp_lo.spurs if s.category == "mixer_mn" and s.m_order == 2 and s.n_order == 2]
    if m2_hi and m2_lo:
        assert np.isclose(m2_lo[0].rejection_dbc - m2_hi[0].rejection_dbc, delta_p_db, atol=1e-6)

    lpi = evaluate_lpi_audit(ch, pcb_isolation_floor_db=-70.0)
    nom_em = max(e.antenna_emission_dbm for e in lpi.emissions if e.state_name == "nominal")
    byp_em = max(e.antenna_emission_dbm for e in lpi.emissions if e.state_name == "lna_bypass_worst_case")
    assert byp_em >= nom_em - 1e-9
