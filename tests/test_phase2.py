"""Comprehensive Phase 2 unit and end-to-end integration tests.

Covers:
1. tools/import_s2p.py (Touchstone v1.0/v2.0 SI-Ohm Rn verification, sanity bounds,
   full-span K/mu, passivity margin, validated COTS YAML round-trip in parts/cots/).
2. SwitchedBank (off-path leakage caveat, C_junc, 2-path recombination, adaptive grid).
3. engine/budget.py (Pulsed-ELINT budgets, suggest_architectures, synthesize_gain_distribution).
4. engine/compare.py (sweep_2d + Pareto frontier + .s2p gain_delta_db enforcement).
5. engine/spurs.py (mixer m*n, LO1-LO2 cross, multiplier sub-harmonics, PLL IBS,
   Direct-RF ADC harmonics, +20 dB/dec timing-skew interleaving spurs, fixed-spur SFDR,
   DITHER_BAND_COLLISION, MIXER_SPUR_NONLINEAR, SPUR_TABLE_ESTIMATED, REACTIVE_MIXER_IF_TERMINATION).
6. AGC tracking vs dwell-frozen sweeps & multi-state LPI bounding (OOB_S12_CLAMPED).
7. Archetype B 2-18 GHz Dual-Superhet preset, render/system_diagram.py, Phase 2 Plotly
   figures (uirevision == 'constant'), and zero nicegui AST guard.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import numpy as np
import pytest

from corede.designs.presets.elint_dual_superhet import (
    elint_default_bands,
    elint_dual_superhet_chain,
    elint_dual_superhet_spec,
)
from corede.engine import (
    ADC,
    LNA,
    AGCState,
    Antenna,
    Balun,
    BandSpec,
    ButterworthFilter,
    Chain,
    FilterBranch,
    GenericBalun,
    GenericDSA,
    GenericLNA,
    GenericMixer,
    GenericMultiplier,
    GenericSwitchedBank,
    InlineSParams,
    RequirementSpec,
    analyze_spurs,
    compute_budget,
    evaluate_adc_interface,
    evaluate_agc_sweep,
    evaluate_cascade,
    evaluate_lpi_audit,
    generate_adaptive_freq_grid,
    load_cots_yaml,
    suggest_architectures,
    sweep,
    sweep_2d,
    sweep_if_plan,
    synthesize_gain_distribution,
)
from corede.render import (
    build_stage_table,
    plot_agc_sweep,
    plot_level_ladder,
    plot_lpi_spectrum,
    plot_sfdr_waterfall,
    plot_spur_map,
    plot_sweep_2d,
    render_chain_svg,
    render_system_svg,
)
from corede.tools.import_s2p import (
    build_cots_node_from_s2p,
    extract_touchstone_noise_si,
    inspect_s2p,
    main as import_s2p_main,
    write_cots_yaml,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
COTS_DIR = REPO_ROOT / "src" / "corede" / "parts" / "cots"


def test_import_s2p_cli_rn_units_sanity_and_cots_roundtrip(tmp_path: Path) -> None:
    """Verify Touchstone v1.0/v2.0 SI-Ohm Rn extraction, sanity bounds, and COTS YAML load."""
    v1_info = extract_touchstone_noise_si(FIXTURES_DIR / "lna_v1_full_noise.s2p")
    v2_info = extract_touchstone_noise_si(FIXTURES_DIR / "lna_v2_full_noise.s2p")
    assert v1_info is not None and v2_info is not None
    assert v1_info.touchstone_version == "1.0"
    assert v2_info.touchstone_version == "2.0"
    np.testing.assert_allclose(v1_info.rn_ohm, np.array([18.0, 18.5, 19.0, 20.0, 22.0, 25.0]), rtol=1e-5)
    np.testing.assert_allclose(v1_info.rn_ohm, v2_info.rn_ohm, rtol=1e-6)
    assert not v1_info.warnings

    # Mis-normalized Touchstone file (too tiny Rn < 0.5 Ohm) triggers TOUCHSTONE_RN_SANITY_BOUNDS
    bad_s2p = tmp_path / "bad_rn.s2p"
    bad_s2p.write_text(
        "# GHz S MA R 50\n"
        "1.0 0.2 0 5.0 -20 0.01 40 0.2 0\n"
        "2.0 0.2 0 5.0 -40 0.01 40 0.2 0\n"
        "1.0 1.2 0.2 10 0.005\n"
        "2.0 1.3 0.2 10 0.006\n",
        encoding="utf-8",
    )
    bad_info = extract_touchstone_noise_si(bad_s2p)
    assert bad_info is not None
    assert any(w.code == "TOUCHSTONE_RN_SANITY_BOUNDS" for w in bad_info.warnings)

    # Full CLI round-trip into temp YAML + loading existing parts/cots/*.yaml
    out_yaml = tmp_path / "lna_test.yaml"
    rc = import_s2p_main(
        [
            str(FIXTURES_DIR / "lna_v1_full_noise.s2p"),
            "--kind",
            "lna",
            "--id",
            "lna_cli",
            "--nf-db",
            "1.4",
            "--iip3-dbm",
            "12.0",
            "--p1db-dbm",
            "1.0",
            "--p-max-cw-dbm",
            "18.0",
            "--dc-power-w",
            "0.5",
            "--non-interactive",
            "-o",
            str(out_yaml),
        ]
    )
    assert rc == 0
    loaded_cli = load_cots_yaml(out_yaml)
    assert isinstance(loaded_cli, LNA) and loaded_cli.id == "lna_cli"
    assert loaded_cli.s2p_path is not None and loaded_cli.s2p_path.exists()

    for name in ("lna_wb_2_18g.yaml", "bpf_if1_6g.yaml", "lna_if_driver.yaml"):
        node = load_cots_yaml(COTS_DIR / name)
        assert node.s2p_path is not None and node.s2p_path.exists()


def test_switched_bank_leakage_and_adaptive_freq_grid() -> None:
    """Verify SwitchedBank off-path leakage floor caveat and adaptive crossover grid."""
    bank = GenericSwitchedBank(
        "sb",
        branches=[
            FilterBranch(
                branch_id="b1",
                f_low_hz=1.0e9,
                f_high_hz=2.0e9,
                stages=[ButterworthFilter("f1", f_low_hz=1.1e9, f_high_hz=1.9e9, order=6, stopband_floor_db=-80.0)],
            ),
            FilterBranch(
                branch_id="b2",
                f_low_hz=2.0e9,
                f_high_hz=4.0e9,
                stages=[ButterworthFilter("f2", f_low_hz=2.1e9, f_high_hz=3.9e9, order=6, stopband_floor_db=-80.0)],
            ),
        ],
        switch_isolation_db=30.0,
    ).model_copy(update={"active_branch_id": "b1", "off_path_leakage_floor_db": -55.0})
    ch = Chain(stages=[bank])
    # Evaluate deep in stopband (3.8 GHz) of b1 -> hits off-path leakage floor (-55 dB)
    res = evaluate_cascade(ch, np.array([1.5e9, 3.8e9]))
    assert any(w.code == "SWITCHED_BANK_OFF_PATH_LEAKAGE" for w in res.warnings)
    assert res.g_t_tot_db[1] >= -56.0

    grid = generate_adaptive_freq_grid(ch, 1.0e9, 4.0e9, base_points=11)
    assert np.any(np.isclose(grid, 2.0e9, atol=1e6))


def test_budget_elint_suggest_architectures_and_multiband_synthesis() -> None:
    """Verify Pulsed-ELINT budget, suggest_architectures, and synthesize_gain_distribution."""
    spec_sub6 = RequirementSpec(
        name="Sub6",
        f_min_hz=100e6,
        f_max_hz=3.0e9,
        rtbw_hz=20e6,
        rbw_hz=1e3,
        sfdr3_db=72.0,
    )
    sugs_sub6 = suggest_architectures(spec_sub6)
    assert {s.architecture_kind for s in sugs_sub6} == {"direct_rf", "single_superhet"}

    spec_elint = elint_dual_superhet_spec()
    sugs_elint = suggest_architectures(spec_elint)
    assert {s.architecture_kind for s in sugs_elint} == {"single_superhet", "dual_superhet"}

    # Pulsed-ELINT budgeter populates companion matched-filter fields
    bands = elint_default_bands()
    chain = elint_dual_superhet_chain()
    budget = compute_budget(spec_elint, bands=bands, antenna=chain.antenna, adc=chain.adc)
    b0 = budget.bands["band_17_18g"]
    assert b0.elint_b_det_hz == pytest.approx(10e6)
    assert b0.elint_req_mds_dbm is not None
    assert b0.elint_max_nf_db is not None

    # Multi-band constrained synthesis adjusts tunable stages cleanly
    synth = synthesize_gain_distribution(
        chain,
        ["dsa1", "if1_amp"],
        [BandSpec(band_id="ku", f_low_hz=17.2e9, f_high_hz=17.9e9, max_blocker_dbm=-25.0, n_points=5)],
        target_adc_loading_db=8.0,
        temp_corners=(25.0, 85.0),
    )
    assert "dsa1.attenuation_db" in synth.parameter_values
    assert synth.band_loading_min_db["ku"] > 3.0


def test_sweep_2d_pareto_and_sparam_override_safety() -> None:
    """Verify sweep_2d Pareto front and typed .s2p gain_delta_db enforcement."""
    chain = elint_dual_superhet_chain()
    freqs = np.linspace(17.2e9, 17.8e9, 3)

    # Attempting to sweep scalar gain_db on .s2p-backed lna_wb_2_18g must fail
    with pytest.raises(ValueError, match="gain_delta_db"):
        sweep(
            chain,
            "lna_wb_2_18g.gain_db",
            [14.0, 18.0],
            freqs,
            param_path_2="dsa1.attenuation_db",
            values_2=[0.0, 6.0],
        )

    sw2 = sweep(
        chain,
        "lna_wb_2_18g.gain_delta_db",
        np.linspace(-4.0, 4.0, 3),
        freqs,
        param_path_2="dsa1.attenuation_db",
        values_2=np.linspace(0.0, 12.0, 4),
    )
    assert sw2.nf_ieee_db.shape == (3, 4, 3)
    assert sw2.pareto_mask.shape == (3, 4, 3)
    assert np.any(sw2.pareto_mask[:, :, 1])


def test_spurs_solver_all_mechanisms_and_warning_codes() -> None:
    """Verify mixer, LO-cross, multiplier, PLL IBS, ADC harmonics, +20 dB/dec skew & warnings."""
    # 1. Direct-RF with interleaved ADC, timing skew, dither collision & folded harmonics
    adc_drf = ADC(
        id="adc_il",
        fs_hz=1.0e9,
        v_fs_pp_v=2.0,
        z_in_diff_ohm=100.0,
        f_adc_bw_hz=2.0e9,
        sfdr_db=75.0,
        n_interleave=2,
        offset_spur_dbfs=-76.0,
        timing_skew_rms_s=200e-15,
        dither_band_hz=(180e6, 220e6),
        dnl_spur_floor_dbfs=-82.0,
    )
    ch_drf = Chain(
        stages=[GenericLNA("lna", gain_db=15.0), GenericBalun("bal", impedance_ratio_nz=2.0)],
        adc=adc_drf,
        rtbw_hz=100e6,
    )
    sp_lo = analyze_spurs(ch_drf, np.array([100e6]), p_rf_dbm=-40.0)
    sp_hi = analyze_spurs(ch_drf, np.array([1000e6]), p_rf_dbm=-40.0)
    skew_lo = next(s for s in sp_lo.spurs if s.category == "adc_interleave_skew")
    skew_hi = next(s for s in sp_hi.spurs if s.category == "adc_interleave_skew")
    # +20 dB/decade timing-skew spur growth across 10x frequency
    assert np.isclose(skew_lo.rejection_dbc - skew_hi.rejection_dbc, 20.0, atol=1e-6)
    assert np.all(sp_lo.fixed_spur_sfdr_db <= 82.0)

    # Check dither collision at 200 MHz
    sp_dith = analyze_spurs(ch_drf, np.array([200e6]), p_rf_dbm=-40.0)
    assert any(w.code == "DITHER_BAND_COLLISION" for w in sp_dith.warnings)

    # 2. Superhet spur warnings: MIXER_SPUR_NONLINEAR, SPUR_TABLE_ESTIMATED, PLL_IBS_COLLISION, REACTIVE_MIXER_IF_TERMINATION
    mix = GenericMixer(
        "mix1",
        lo_freq_hz=1.005e9,
        lo_side="low",
        p1db_dbm=0.0,
        is_passive=True,
    ).model_copy(
        update={
            "pll_is_fractional": True,
            "pll_ref_hz": 100e6,
            "lo_multiplier": GenericMultiplier("mult", factor=2, subharmonic_rejection_dbc=25.0),
        }
    )
    if_flt = ButterworthFilter("if_flt", f_low_hz=180e6, f_high_hz=220e6, order=5)
    ch_sh = Chain(stages=[mix, if_flt], adc=ADC(id="a", fs_hz=500e6, p_fs_dbm=10.0), rtbw_hz=40e6)
    sp_sh = analyze_spurs(ch_sh, np.array([1.2e9, 1.8e9]), p_rf_dbm=-5.0)
    codes = {w.code for w in sp_sh.warnings}
    assert {"MIXER_SPUR_NONLINEAR", "SPUR_TABLE_ESTIMATED", "PLL_IBS_COLLISION", "REACTIVE_MIXER_IF_TERMINATION"} <= codes

    # IF plan sweep
    cands = sweep_if_plan(ch_sh, np.array([1.2e9, 1.3e9]), [200e6, 350e6])
    assert len(cands) >= 2


def test_agc_tracking_vs_dwell_frozen_and_lpi_audit() -> None:
    """Verify tracking vs dwell-frozen AGC sweeps and multi-state LPI with OOB_S12_CLAMPED."""
    chain = elint_dual_superhet_chain()
    p_grid = np.linspace(-80.0, 10.0, 19)
    states = [
        AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
        AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 15.0}),
        AGCState(name="low_gain", dsa_attenuations_db={"dsa1": 30.0}),
    ]
    agc_trk = evaluate_agc_sweep(chain, 17.5e9, p_grid, states, agc_dynamics="tracking")
    agc_frz = evaluate_agc_sweep(chain, 17.5e9, p_grid, states, agc_dynamics="dwell_frozen", frozen_state_idx=0)
    assert agc_trk.active_state_idx[-1] > agc_trk.active_state_idx[0]
    assert np.all(agc_frz.active_state_idx == 0)
    assert agc_frz.compression_db[-1] >= agc_trk.compression_db[-1]

    lpi = evaluate_lpi_audit(chain, agc_states=states, pcb_isolation_floor_db=-55.0, max_lpi_dbm=-90.0)
    assert any(e.state_name == "lna_bypass_worst_case" for e in lpi.emissions)
    assert any(w.code == "OOB_S12_CLAMPED" for w in lpi.warnings)


def test_archetype_b_end_to_end_system_svg_plots_and_zero_nicegui() -> None:
    """Validate Archetype B Dual-Superhet preset, system SVG, Level Ladder, and uirevision."""
    chain = elint_dual_superhet_chain()
    spec = elint_dual_superhet_spec()
    freqs = np.linspace(17.2e9, 17.9e9, 7)

    res = evaluate_cascade(
        chain,
        freqs,
        p_avail_s_dbm=-25.0,
        pulse_width_s=spec.pulse_width_s,
        pd=spec.pd or 0.9,
        pfa=spec.pfa or 1e-6,
        n_pulses=spec.n_pulses or 10,
    )
    assert res.mds_elint_dbm is not None
    assert np.all(res.mds_elint_dbm > res.mds_rbw_dbm + 15.0)
    assert np.allclose(np.sum(res.nf_contrib_pct, axis=0) + res.image_nf_contrib_pct, 100.0, rtol=1e-10)

    table = build_stage_table(chain, res, freq_idx=3, max_blocker_dbm=-25.0)
    assert np.isclose(table.total_nf_contrib_pct, 100.0, atol=1e-6)
    assert np.isclose(table.total_t_sys_contrib_pct, 100.0, atol=1e-6)

    sys_svg1 = render_system_svg(chain, res, freq_idx=3)
    sys_svg2 = render_system_svg(chain, res, freq_idx=3)
    assert sys_svg1 == sys_svg2
    assert sys_svg1.startswith("<svg ") and "presel_bank" in sys_svg1 and "lo1_x2" in sys_svg1.lower() or "x2" in sys_svg1

    chain_svg = render_chain_svg(chain, res, freq_idx=3, max_blocker_dbm=-25.0)
    assert chain_svg.startswith("<svg ")

    # Check all Phase 2 Plotly figures enforce uirevision == "constant" & Level Ladder exactness
    fig_ladder = plot_level_ladder(chain, res, freq_idx=3, max_blocker_dbm=-25.0)
    tr_by_name = {tr.name: tr for tr in fig_ladder.data}
    mds_tr = next(tr for n, tr in tr_by_name.items() if n.startswith("Signal MDS (SNR"))
    noi_tr = next(tr for n, tr in tr_by_name.items() if n.startswith("Thermal Noise (RBW"))
    assert np.isclose(mds_tr.y[-1] - noi_tr.y[-1], chain.snr_min_db, atol=1e-9)

    sp_res = analyze_spurs(chain, freqs, p_rf_dbm=-25.0)
    sw2 = sweep_2d(
        chain,
        "dsa1.attenuation_db",
        [0.0, 6.0, 12.0],
        "if1_amp.gain_db",
        [10.0, 14.0, 18.0],
        freqs[:3],
    )
    agc_trk = evaluate_agc_sweep(chain, 17.5e9, np.linspace(-80, 0, 9), [AGCState(name="nom")])
    lpi_res = evaluate_lpi_audit(chain)

    figs = [
        fig_ladder,
        plot_sfdr_waterfall(res, spec=spec, spur_result=sp_res),
        plot_sweep_2d(sw2),
        plot_agc_sweep(agc_trk),
        plot_spur_map(sp_res),
        plot_lpi_spectrum(lpi_res),
    ]
    for fig in figs:
        assert fig.layout.uirevision == "constant"

    # Zero nicegui imports in engine/ and render/, and side-effect-free ui.app import
    for pkg in ("engine", "render"):
        for py_file in (REPO_ROOT / "src" / "corede" / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("nicegui")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("nicegui")

    app_mod = importlib.import_module("corede.ui.app")
    assert hasattr(app_mod, "index") and hasattr(app_mod, "main")
