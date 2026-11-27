"""End-to-end integration tests for Phase 1 Part B.

Covers:
1. Native Python/Pydantic structural & parametric mutations + override/sidecar export.
2. Typed .s2p gain_delta_db enforcement & passive passivity preservation.
3. ID-aligned A/B architecture diffing across structural edits & mast-head vs. shelter LNA.
4. Top-down budget.py (IEEE/realized AF, ITU-R P.372 external noise, IIP3/IIP2,
   [G_min, G_max], Nyquist dead-zone, mast-head DC drop) & level_chain_gain.
5. 1D sweep() shapes, monotonicity, and feasible_mask against spec/budget.
6. render/tables.py (100% closed-sum NF/T_sys/IIP3, Image-Band & T_ant rows, deltas),
   render/plots.py (uirevision=='constant', exact Level Ladder MDS-Noise==SNR_min),
   render/diagram.py (deterministic SVG), and AST zero-nicegui guard on engine/ & render/.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from corede.designs.presets.sub6_baseline import (
    direct_rf_masthead_chain,
    direct_rf_shelter_chain,
    single_superhet_chain,
    sub6_comint_spec,
    sub6_default_bands,
)
from corede.engine import (
    ADC,
    LNA,
    T0_K,
    Antenna,
    BandSpec,
    BiasTee,
    Chain,
    CoaxCable,
    Fidelity,
    GenericDSA,
    GenericLNA,
    InlineSParams,
    RequirementSpec,
    bypass_stage,
    check_masthead_feasibility,
    compute_budget,
    diff_chains,
    evaluate_cascade,
    export_chain_sidecar_json,
    field_strength_to_available_mds_dbm,
    generate_override_snippet,
    insert_stage,
    level_chain_gain,
    replace_stage,
    resolve_adc_fullscale,
    sweep,
)
from corede.render import (
    build_stage_table,
    format_stage_table_html,
    format_stage_table_text,
    plot_bottleneck_breakdown,
    plot_frequency_response,
    plot_level_ladder,
    plot_sfdr_waterfall,
    plot_sweep_1d,
    render_chain_svg,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sparam_lna(node_id: str, freqs: np.ndarray, gain_db: float = 18.0) -> LNA:
    s21 = 10.0 ** (gain_db / 20.0)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.15
    s[:, 1, 1] = 0.12
    s[:, 0, 1] = 0.01
    s[:, 1, 0] = s21
    return LNA(
        id=node_id,
        name=node_id,
        fidelity=Fidelity.SPARAM,
        gain_db=gain_db,
        nf_db=1.4,
        iip3_dbm=14.0,
        iip2_dbm=42.0,
        p1db_dbm=2.0,
        s_params=InlineSParams(freqs_hz=freqs, s=s),
    )


def _make_sparam_pad(node_id: str, freqs: np.ndarray, loss_db: float = 2.0) -> GenericDSA:
    s21 = 10.0 ** (-loss_db / 20.0)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = 0.05j
    s[:, 1, 1] = 0.05j
    s[:, 0, 1] = s21
    s[:, 1, 0] = s21
    return GenericDSA(node_id, attenuation_db=0.0, min_loss_db=loss_db).model_copy(
        update={
            "fidelity": Fidelity.SPARAM,
            "s_params": InlineSParams(freqs_hz=freqs, s=s),
        }
    )


# ---------------------------------------------------------------------------
# 1. Native List & Pydantic Mutations + Export Helpers
# ---------------------------------------------------------------------------
def test_native_chain_mutations_and_override_exports() -> None:
    base = direct_rf_shelter_chain()
    orig_ids = [s.id for s in base.stages]

    pad_before = GenericDSA("pad_pre", attenuation_db=3.0, min_loss_db=0.5)
    c1 = insert_stage(base, "lna1", pad_before)
    assert [s.id for s in base.stages] == orig_ids  # immutable
    assert c1.stages[orig_ids.index("lna1")].id == "pad_pre"

    pad_after = GenericDSA("pad_post", attenuation_db=2.0, min_loss_db=0.5)
    c2 = insert_stage(c1, "lna1", pad_after, after=True)
    assert c2.stages[c2.stages.index(next(s for s in c2.stages if s.id == "lna1")) + 1].id == "pad_post"

    new_lna = next(s for s in c2.stages if s.id == "lna1").model_copy(update={"gain_db": 24.0})
    c3 = replace_stage(c2, "lna1", new_lna)
    c4 = bypass_stage(c3, "dsa1", bypassed=True)

    assert next(s for s in c4.stages if s.id == "lna1").gain_db == 24.0
    assert next(s for s in c4.stages if s.id == "dsa1").bypassed is True

    # Duplicate ID rejected
    with pytest.raises(ValueError, match="Duplicate node.id"):
        insert_stage(base, "lna1", GenericDSA("lna1"))

    snippet = generate_override_snippet(base, c4)
    assert "insert_stage" in snippet
    assert "replace_stage" in snippet
    assert "bypass_stage" in snippet

    freqs = np.linspace(1.0e9, 2.0e9, 5)
    diff = diff_chains(base, c4, freqs, ref_freq_idx=2)
    sidecar = json.loads(export_chain_sidecar_json(c4, diff=diff))
    assert sidecar["schema_version"] == "1.0"
    assert "diff_summary" in sidecar
    assert set(sidecar["diff_summary"]["added_ids"]) == {"pad_pre", "pad_post"}
    assert "dsa1" in sidecar["diff_summary"]["bypassed_ids"]


# ---------------------------------------------------------------------------
# 2. Typed .s2p gain_delta_db Enforcement
# ---------------------------------------------------------------------------
def test_sparam_gain_delta_db_contract_and_passivity() -> None:
    freqs = np.linspace(1.0e9, 2.0e9, 5)
    s_lna = _make_sparam_lna("lna_s2p", freqs, gain_db=18.0)
    s_pad = _make_sparam_pad("pad_s2p", freqs, loss_db=1.0)
    chain = Chain(name="s2p-test", stages=[s_pad, s_lna], adc=direct_rf_shelter_chain().adc)

    # Silent scalar gain_db overwrite must raise ValueError
    with pytest.raises(ValueError, match="s2p-backed"):
        s_lna.model_copy(update={"gain_db": 12.0})
    with pytest.raises(ValueError, match="s2p-backed"):
        sweep(chain, "lna_s2p.gain_db", [14.0, 18.0], freqs)

    # Typed gain_delta_db scales S21 cleanly and emits SPARAM_OVERRIDE_APPLIED
    s_lna_scaled = s_lna.model_copy(update={"gain_delta_db": -3.0})
    res_base = evaluate_cascade(chain, freqs)
    res_scaled = evaluate_cascade(replace_stage(chain, "lna_s2p", s_lna_scaled), freqs)
    assert np.allclose(res_scaled.g_t_tot_db - res_base.g_t_tot_db, -3.0, atol=1e-6)
    assert any(w.code == "SPARAM_OVERRIDE_APPLIED" for w in res_scaled.warnings)

    # Positive gain_delta_db on passive .s2p clamps passivity rather than creating passive gain
    s_pad_over = s_pad.model_copy(update={"gain_delta_db": +6.0})
    res_pad_over = evaluate_cascade(replace_stage(chain, "pad_s2p", s_pad_over), freqs)
    assert any(w.code == "PASSIVE_SPARAM_PASSIVITY_CLAMPED" for w in res_pad_over.warnings)
    assert np.all(res_pad_over.g_a_stage[0] <= 1.0 + 1e-9)

    # Leveler & sweep work via gain_delta_db on .s2p LNA
    lvl = level_chain_gain(chain, "lna_s2p", freqs, target_adc_loading_db=8.0)
    assert lvl.parameter_name == "gain_delta_db"
    assert lvl.converged
    assert np.isclose(lvl.min_achieved_loading_db, 8.0, atol=0.05)


# ---------------------------------------------------------------------------
# 3. ID-Aligned A/B Diffing Across Structural Edits & Mast-Head vs Shelter
# ---------------------------------------------------------------------------
def test_id_aligned_ab_diff_masthead_vs_shelter() -> None:
    shelter = direct_rf_shelter_chain()
    masthead = direct_rf_masthead_chain()

    # Check both VHF (70-100 MHz external-noise-limited) and L/S-band (1-2.5 GHz)
    for freqs in (np.linspace(70e6, 100e6, 5), np.linspace(1.0e9, 2.5e9, 7)):
        diff = diff_chains(shelter, masthead, freqs, ref_freq_idx=len(freqs) // 2, max_blocker_dbm=-30.0)
        assert "coax15" in diff.reordered_ids or "lna1" in diff.reordered_ids
        assert diff.added_ids == []
        assert diff.removed_ids == []
        # Mast-head LNA reduces IEEE NF substantially at L/S-band
        if freqs[0] >= 1e9:
            assert diff.summary_deltas["nf_ieee_db"].delta < -2.0
            assert diff.summary_deltas["nf_ieee_db"].improved is True

    # Structural insert + bypass + remove
    mutated = insert_stage(masthead, "lna2", GenericDSA("extra_pad", attenuation_db=6.0))
    mutated = bypass_stage(mutated, "dsa1", bypassed=True)
    mutated = mutated.model_copy(update={"stages": [s for s in mutated.stages if s.id != "bt1"]})
    diff2 = diff_chains(masthead, mutated, np.linspace(1.0e9, 2.0e9, 5), ref_freq_idx=2)
    assert diff2.added_ids == ["extra_pad"]
    assert diff2.removed_ids == ["bt1"]
    assert diff2.bypassed_ids == ["dsa1"]
    by_id = {sd.stage_id: sd for sd in diff2.stage_diffs}
    assert by_id["lna1"].index_a == by_id["lna1"].index_b == 2
    assert by_id["extra_pad"].status == "added"
    assert by_id["bt1"].status == "removed"
    assert by_id["dsa1"].status == "bypassed"


# ---------------------------------------------------------------------------
# 4. Top-Down Budgeter & 1-DOF Gain Leveler
# ---------------------------------------------------------------------------
def test_budget_ieee_vs_realized_antenna_and_external_noise_flags() -> None:
    freqs = np.linspace(70e6, 100e6, 5)
    ant_ieee = Antenna(id="a1", vswr=2.5, gain_type="ieee", gain_db=0.0, t_ant_mode="residential")
    mismatch = 1.0 - ((2.5 - 1.0) / (2.5 + 1.0)) ** 2
    g_real_db = float(10.0 * np.log10(mismatch))
    ant_real = Antenna(id="a2", vswr=2.5, gain_type="realized", gain_db=g_real_db, t_ant_mode="residential")

    mds_ieee, af_ieee = field_strength_to_available_mds_dbm(30.0, freqs, ant_ieee)
    mds_real, af_real = field_strength_to_available_mds_dbm(30.0, freqs, ant_real)
    # Same physical antenna expressed via IEEE gain vs realized gain gives identical available MDS & AF
    assert np.allclose(mds_ieee, mds_real, atol=1e-9)
    assert np.allclose(af_ieee, af_real, atol=1e-9)

    spec = sub6_comint_spec()
    shelter = direct_rf_shelter_chain()
    bands = [
        BandSpec(band_id="vhf", f_low_hz=70e6, f_high_hz=100e6, max_blocker_dbm=-25.0),
        BandSpec(band_id="ls", f_low_hz=1.0e9, f_high_hz=2.6e9, max_blocker_dbm=-30.0),
        BandSpec(band_id="nyq_hit", f_low_hz=1.45e9, f_high_hz=1.55e9, max_blocker_dbm=-30.0),
    ]
    budget = compute_budget(
        spec,
        bands=bands,
        antenna=ant_ieee,
        adc=shelter.adc,
        feed_stages=shelter.stages[:3],  # sa1, coax15, bt1
    )
    assert budget.bands["vhf"].external_noise_limited is True
    assert budget.bands["ls"].external_noise_limited is False
    # Check exact SFDR3 / IIP3 algebra
    ls_b = budget.bands["ls"]
    assert np.allclose(ls_b.min_iip3_dbm, ls_b.eff_noise_floor_rbw_dbm + 1.5 * spec.sfdr3_db, atol=1e-10)
    assert np.allclose(ls_b.min_iip2_dbm, ls_b.eff_noise_floor_rbw_dbm + 2.0 * spec.sfdr2_db, atol=1e-10)
    assert ls_b.min_p1db_dbm == pytest.approx(-30.0 + 10.0)
    assert ls_b.g_min_db is not None and ls_b.g_max_db is not None
    # Direct-RF fs=3.0 GHz -> k*fs/2 = 1.5 GHz hits nyq_hit band
    assert any(abs(f - 1.5e9) < 1e3 for f in budget.bands["nyq_hit"].nyquist_collisions_hz)
    assert any(w.code == "NYQUIST_DEAD_ZONE_COLLISION" for w in budget.bands["nyq_hit"].warnings)

    # Mast-head coax DC drop check
    high_drop_feed = [
        CoaxCable("long_coax", length_m=80.0, dc_resistance_ohm_per_m=0.2),
        BiasTee(id="bt", dc_resistance_ohm=2.0, i_max_a=0.15),
    ]
    mh = check_masthead_feasibility(
        high_drop_feed, np.linspace(1e9, 2.5e9, 5), max_nf_budget_db=3.0, lna_current_a=0.2, supply_v=5.0
    )
    assert mh.masthead_lna_required is True
    codes = {w.code for w in mh.warnings}
    assert {"MASTHEAD_LNA_REQUIRED", "COAX_DC_DROP_EXCESSIVE", "BIASTEE_CURRENT_EXCEEDED"} <= codes

    # ADC full-scale requires v_fs_pp_v or p_fs_dbm
    with pytest.raises(ValueError):
        resolve_adc_fullscale(ADC(id="bad_adc"))


def test_level_chain_gain_dsa_and_lna() -> None:
    chain = direct_rf_masthead_chain()
    freqs = np.linspace(1.0e9, 2.5e9, 7)

    # Continuous DSA leveling
    lvl_cont = level_chain_gain(
        chain, "dsa1", freqs, target_adc_loading_db=8.0, max_blocker_dbm=-30.0, quantize_dsa_step=False
    )
    assert lvl_cont.parameter_name == "attenuation_db"
    assert lvl_cont.converged is True
    assert abs(lvl_cont.min_achieved_loading_db - 8.0) < 0.01
    assert lvl_cont.bottleneck_p1db_stage_id in {s.id for s in chain.stages}

    # Quantized 0.5 dB step DSA leveling
    lvl_q = level_chain_gain(
        chain, "dsa1", freqs, target_adc_loading_db=8.0, max_blocker_dbm=-30.0, quantize_dsa_step=True
    )
    assert abs(lvl_q.new_value * 2.0 - round(lvl_q.new_value * 2.0)) < 1e-12
    assert abs(lvl_q.min_achieved_loading_db - 8.0) <= 0.6

    # Parametric LNA leveling
    lvl_lna = level_chain_gain(chain, "lna2", freqs, target_adc_loading_db=10.0, max_blocker_dbm=-30.0)
    assert lvl_lna.parameter_name == "gain_db"
    assert lvl_lna.converged is True
    assert abs(lvl_lna.min_achieved_loading_db - 10.0) < 0.01


# ---------------------------------------------------------------------------
# 5. 1D Parametric Trade Sweep
# ---------------------------------------------------------------------------
def test_sweep_1d_shapes_monotonicity_and_feasibility() -> None:
    chain = direct_rf_masthead_chain()
    spec = sub6_comint_spec()
    freqs = np.linspace(1.0e9, 2.5e9, 5)
    budget = compute_budget(spec, bands=[BandSpec(band_id="ls", f_low_hz=1e9, f_high_hz=2.5e9)], antenna=chain.antenna, adc=chain.adc)

    attens = np.linspace(0.0, 20.0, 6)
    sw = sweep(chain, "dsa1.attenuation_db", attens, freqs, spec=spec, budget=budget)
    assert sw.g_t_tot_db.shape == (6, 5)
    assert sw.nf_ieee_db.shape == (6, 5)
    assert sw.iip3_dbm.shape == (6, 5)
    assert sw.feasible_mask is not None and sw.feasible_mask.shape == (6, 5)
    # Increasing post-LNA1 DSA attenuation strictly lowers chain gain G_T
    assert np.all(np.diff(sw.g_t_tot_db[:, 2]) < 0.0)
    # Increasing post-LNA1 DSA attenuation improves downstream linearity (raises or keeps IIP3 >= base)
    assert sw.iip3_dbm[-1, 2] >= sw.iip3_dbm[0, 2]


# ---------------------------------------------------------------------------
# 6. Render Outputs (tables, plots, svg) & Architectural Guards
# ---------------------------------------------------------------------------
def test_render_tables_plots_and_svg_direct_rf_and_superhet() -> None:
    freqs = np.linspace(1.0e9, 2.5e9, 5)
    masthead = direct_rf_masthead_chain()
    shelter = direct_rf_shelter_chain()
    superhet = single_superhet_chain()
    spec = sub6_comint_spec()

    # 1. Tables: closed-sum 100% attribution for Direct-RF + Single-Superhet + A/B diff
    diff = diff_chains(shelter, masthead, freqs, ref_freq_idx=2, max_blocker_dbm=-30.0)
    t_drf = build_stage_table(masthead, diff.result_b, freq_idx=2, max_blocker_dbm=-30.0, diff_result=diff)
    assert np.isclose(t_drf.total_nf_contrib_pct, 100.0, atol=1e-6)
    assert np.isclose(t_drf.total_t_sys_contrib_pct, 100.0, atol=1e-6)
    assert np.isclose(t_drf.total_iip3_contrib_pct, 100.0, atol=1e-6)
    assert any(r.row_kind == "antenna_noise" for r in t_drf.rows)
    assert "External Antenna T_ant" in format_stage_table_text(t_drf)
    assert "<table" in format_stage_table_html(t_drf)

    res_sh = evaluate_cascade(superhet, freqs, p_avail_s_dbm=-30.0)
    t_sh = build_stage_table(superhet, res_sh, freq_idx=2, max_blocker_dbm=-30.0)
    assert np.isclose(t_sh.total_nf_contrib_pct, 100.0, atol=1e-6)
    assert np.isclose(t_sh.total_t_sys_contrib_pct, 100.0, atol=1e-6)
    assert np.isclose(t_sh.total_iip3_contrib_pct, 100.0, atol=1e-6)
    assert any(r.row_kind == "image_noise" for r in t_sh.rows)

    # 2. Plots: uirevision == "constant" on EVERY figure + exact Level Ladder MDS - Noise == snr_min_db
    fig_ladder_drf = plot_level_ladder(masthead, diff.result_b, freq_idx=2, max_blocker_dbm=-30.0, diff_result=diff)
    fig_ladder_sh = plot_level_ladder(superhet, res_sh, freq_idx=2, max_blocker_dbm=-30.0)
    fig_sfdr = plot_sfdr_waterfall(diff.result_b, spec=spec, baseline_result=diff.result_a)
    budget = compute_budget(spec, bands=sub6_default_bands(), antenna=masthead.antenna, adc=masthead.adc)
    fig_freq = plot_frequency_response(diff.result_b, budget_band=budget.bands["ls_1000_2600"])
    sw = sweep(masthead, "lna1.gain_db", np.linspace(15.0, 25.0, 5), freqs)
    fig_sw = plot_sweep_1d(sw, ref_freq_idx=2)
    fig_bn = plot_bottleneck_breakdown(t_drf)

    for fig in (fig_ladder_drf, fig_ladder_sh, fig_sfdr, fig_freq, fig_sw, fig_bn):
        assert fig.layout.uirevision == "constant"

    for ch, fig_l in ((masthead, fig_ladder_drf), (superhet, fig_ladder_sh)):
        tr_by_name = {tr.name: tr for tr in fig_l.data}
        mds_trace = next(tr for name, tr in tr_by_name.items() if name.startswith("Signal MDS (SNR"))
        noise_trace = next(tr for name, tr in tr_by_name.items() if name.startswith("Thermal Noise (RBW"))
        assert mds_trace.x[-1] == "ADC / Load"
        assert np.isclose(mds_trace.y[-1] - noise_trace.y[-1], ch.snr_min_db, atol=1e-9)

    # 3. Deterministic pure-Python SVG
    svg1 = render_chain_svg(masthead, diff.result_b, freq_idx=2, max_blocker_dbm=-30.0, diff_result=diff)
    svg2 = render_chain_svg(masthead, diff.result_b, freq_idx=2, max_blocker_dbm=-30.0, diff_result=diff)
    assert svg1 == svg2
    assert svg1.startswith("<svg ")
    assert "lna1" in svg1
    assert "REORDERED" in svg1


def test_engine_and_render_zero_nicegui_imports() -> None:
    """Check every module, including imports on paths the suite does not execute."""
    for pkg in ("engine", "render"):
        for py_file in (REPO_ROOT / "src" / "corede" / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    assert module.split(".")[0] != "nicegui", f"{py_file}:{node.lineno}: {module}"


def test_headless_imports_in_fresh_interpreter() -> None:
    """Catch transitive GUI dependencies with a clean module cache."""
    code = """
import sys
import corede.engine
import corede.render

assert 'nicegui' not in sys.modules
assert 'corede.ui' not in sys.modules

import corede.ui.session

assert 'nicegui' not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
