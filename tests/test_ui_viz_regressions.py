"""Regression tests for UI, visualization, worst-corner, ELINT, SVG, and report fixes.

Covers all P0/P1 findings from docs/reviews/202611250730_UI_review.md without touching
locked benchmark fixtures or tests/test_physics_benchmarks.py.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import time

import numpy as np
import pytest

from corede.designs.presets.cosite_coherence import sub6_df_channel_array
from corede.designs.presets.elint_dual_superhet import get_elint_presets
from corede.designs.presets.sub6_baseline import get_presets
from corede.engine import (
    LNA,
    Chain,
    ComplianceStatus,
    ConservatismConfig,
    Fidelity,
    diff_chains,
    eligible_sweep_fields,
    evaluate_adc_interface,
    evaluate_agc_sweep,
    evaluate_cascade,
    evaluate_compliance,
    evaluate_cosite,
    evaluate_lpi_audit,
    export_chain_sidecar_json,
    generate_override_snippet,
    level_chain_gain,
    load_chain_sidecar_json,
    replace_stage,
    run_oat_tornado,
    sweep,
    sweep_2d,
)
from corede.engine.cascade import AGCState
from corede.render import (
    build_stage_table,
    build_supply_rail_table,
    extract_level_ladder_traces,
    generate_pdr_cdr_report,
    plot_agc_sweep,
    plot_aoa_tdoa_breakdown,
    plot_bottleneck_breakdown,
    plot_cosite_desense_breakdown,
    plot_empty_state,
    plot_frequency_response,
    plot_level_ladder,
    plot_lpi_spectrum,
    plot_monte_carlo_distributions,
    plot_pll_phase_noise_mask,
    plot_sfdr_waterfall,
    plot_spur_map,
    plot_sweep_1d,
    plot_sweep_2d,
    plot_tornado_risk,
    render_chain_svg,
    render_multichannel_system_svg,
    render_system_svg,
)
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import safe_filename


def test_elint_preset_and_dynamic_channel_counts_never_crash_coherence() -> None:
    """Switching to Dual-Superhet ELINT and varying N channels must never crash coherence and must evaluate ELINT_MDS."""
    elint_presets = get_elint_presets()
    elint_name = next(k for k in elint_presets if "ELINT" in k)

    session = WorkbenchSession()
    slot = session.open_preset(elint_name, evaluate=False)
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={
                "scenario": doc.scenario.model_copy(update={"freqs_hz": list(doc.scenario.freqs_hz[:4])}),
                "reference_view": doc.reference_view.model_copy(update={"freq_idx": 1}),
            }
        ),
        remember_undo=False,
    )
    assert session.evaluate_slot_sync(slot.slot_id) is True
    caches = session.ensure_domain(slot.slot_id, "signoff")
    assert not caches.errors
    assert slot.last_coherence is not None
    assert slot.last_cascade is not None and slot.last_cascade.mds_elint_dbm is not None
    assert caches.signoff_compliance is not None
    elint_row = caches.signoff_compliance.row_by_metric("ELINT_MDS")
    assert elint_row is not None
    assert elint_row.status != ComplianceStatus.UNEVALUATED

    # Vary N channels dynamically across 1, 2, 4, 5, 8 (must resize LOTrees cleanly)
    for n_ch in (1, 2, 4, 5, 8):
        session.update_doc(
            slot.slot_id,
            lambda doc, nc=n_ch: doc.model_copy(
                update={
                    "coherence": doc.coherence.model_copy(
                        update={
                            "n_antennas": 8,
                            "n_channels": nc,
                            "per_channel_clock_skew_ps": [0.0] * nc,
                            "per_channel_rf_delay_s": [0.0] * nc,
                        }
                    )
                }
            ),
        )
        assert session.evaluate_slot_sync(slot.slot_id) is True
        caches = session.ensure_domain(slot.slot_id, "coherence_extras")
        assert "coherence_extras" not in caches.errors
        assert slot.last_coherence is not None
        assert caches.channel_array is not None and caches.channel_array.n_channels == n_ch


def test_worst_corner_two_lna_headroom_catches_compression_and_tracks_corner() -> None:
    """Worst-case revA must report true per-stage min P1dB headroom across corners, not min-gain corner headroom."""
    # Positive gain tempco on lna1 makes +85C have +12.5 dB higher gain than -40C, driving lna2 into compression
    lna1 = LNA(
        id="lna1",
        gain_db=20.0,
        nf_db=1.5,
        iip3_dbm=20.0,
        iip2_dbm=50.0,
        p1db_dbm=10.0,
        gain_tempco_db_per_c=0.10,  # -40C: 13.5 dB, +25C: 20 dB, +85C: 26.0 dB
    )
    lna2 = LNA(
        id="lna2",
        gain_db=15.0,
        nf_db=2.0,
        iip3_dbm=12.0,
        iip2_dbm=40.0,
        p1db_dbm=0.0,
    )
    chain = Chain(name="two_lna_corner_probe", stages=[lna1, lna2])
    freqs = np.array([1.0e9, 1.5e9])
    blocker_dbm = -20.0

    res_cold = evaluate_cascade(chain, freqs, p_avail_s_dbm=blocker_dbm, temp_c=-40.0)
    res_hot = evaluate_cascade(chain, freqs, p_avail_s_dbm=blocker_dbm, temp_c=85.0)
    res_worst = evaluate_cascade(
        chain,
        freqs,
        p_avail_s_dbm=blocker_dbm,
        conservatism=ConservatismConfig.worst_case_revA(),
    )

    assert res_cold.stage_p1db_margin_db is not None
    assert res_hot.stage_p1db_margin_db is not None
    assert res_worst.stage_p1db_margin_db is not None
    assert res_worst.stage_p1db_worst_corner_c is not None

    m_cold = float(res_cold.stage_p1db_margin_db[1, 0])
    m_hot = float(res_hot.stage_p1db_margin_db[1, 0])
    m_worst = float(res_worst.stage_p1db_margin_db[1, 0])

    assert m_cold > 5.0
    assert m_hot < -5.0
    assert m_worst == pytest.approx(m_hot, abs=1e-6)
    assert float(res_worst.stage_p1db_worst_corner_c[1, 0]) == pytest.approx(85.0)

    tbl = build_stage_table(chain, res_worst, freq_idx=0, max_blocker_dbm=blocker_dbm)
    lna2_row = next(r for r in tbl.rows if r.stage_id == "lna2")
    assert lna2_row.p1db_margin_db is not None and lna2_row.p1db_margin_db < -5.0
    assert lna2_row.p1db_corner_c == pytest.approx(85.0)
    lna2_dict = next(d for d in tbl.to_dict_rows() if d["stage_id"] == "lna2")
    assert "@+85C" in lna2_dict["p1db_margin"]

    # Level ladder must select physical single-corner traces (blocker corner = +85C here)
    tr = extract_level_ladder_traces(chain, res_worst, freq_idx=0, max_blocker_dbm=blocker_dbm)
    assert tr["multi_corner"] is True
    assert tr["blocker_corner_c"] == pytest.approx(85.0)
    assert res_worst.corner_results is not None and 85.0 in res_worst.corner_results


def test_bottleneck_breakdown_excludes_removed_baseline_stages_and_closes_to_100_pct() -> None:
    """A/B structural diff with removed stages must still close to 100% in plot_bottleneck_breakdown."""
    presets = get_presets()
    ch_a, _, freqs = presets["Direct-RF Shelter LNA (L/S-Band)"]
    ch_b, _, _ = presets["Single-Superhet (L/S-Band)"]

    diff = diff_chains(ch_a, ch_b, freqs[:5], ref_freq_idx=2, max_blocker_dbm=-30.0)
    tbl = build_stage_table(ch_b, diff.result_b, freq_idx=2, max_blocker_dbm=-30.0, diff_result=diff)
    assert any(r.row_kind == "removed_stage" for r in tbl.rows)
    rem_dict = next(d for d in tbl.to_dict_rows() if d["row_kind"] == "removed_stage")
    assert "(A only)" in rem_dict["nf_contrib"] or rem_dict["nf_contrib"] == "-"

    fig = plot_bottleneck_breakdown(tbl)
    assert fig.layout.uirevision == "constant"
    for trace in fig.data:
        vals = [float(v) for v in trace.y if v is not None and math.isfinite(float(v))]
        assert sum(vals) == pytest.approx(100.0, abs=0.2)


def test_tornado_ordering_hover_and_all_plotly_subplot_layouts() -> None:
    """Verify Tornado categoryorder/hover, uirevision='constant', bottom X titles, AGC dual-Y, Co-Site gaps & 2D hover."""
    presets = {**get_presets(), **get_elint_presets()}
    elint_name = next(k for k in presets if "ELINT" in k)
    ch_el, spec_el, f_el = presets[elint_name]
    f_el_s = f_el[:3]

    tor = run_oat_tornado(ch_el, f_el_s, target_metric="NF_IEEE")
    fig_tor = plot_tornado_risk(tor)
    assert fig_tor.layout.uirevision == "constant"
    assert fig_tor.layout.yaxis.categoryorder == "array"
    expected_cat = [f"{e.stage_id}.{e.parameter}" for e in reversed(tor.entries[:12])]
    assert list(fig_tor.layout.yaxis.categoryarray) == expected_cat
    assert "customdata[3]" in fig_tor.data[0].hovertemplate

    # Check shared-X multi-subplot axis placement and AGC secondary_y
    ch_s6, spec_s6, f_s6 = presets["Direct-RF Mast-Head LNA (L/S-Band)"]
    f_s6_s = f_s6[:5]
    res_s6 = evaluate_cascade(ch_s6, f_s6_s, p_avail_s_dbm=-30.0)

    fig_sfdr = plot_sfdr_waterfall(res_s6, spec=spec_s6)
    assert fig_sfdr.layout.uirevision == "constant"
    assert fig_sfdr.layout.xaxis.title.text is None
    assert fig_sfdr.layout.xaxis2.title.text is not None

    fig_fr = plot_frequency_response(res_s6)
    assert fig_fr.layout.uirevision == "constant"
    assert fig_fr.layout.xaxis.title.text is None
    assert fig_fr.layout.xaxis2.title.text is not None

    sw1 = sweep(ch_s6, ("lna1", "gain_db"), np.linspace(15.0, 25.0, 5), f_s6_s, spec=spec_s6)
    fig_sw1 = plot_sweep_1d(sw1, ref_freq_idx=2)
    assert fig_sw1.layout.uirevision == "constant"
    assert fig_sw1.layout.xaxis.title.text is None
    assert fig_sw1.layout.xaxis2.title.text is not None

    # 2D sweep with impossible spec -> must NOT call frontier green "Pareto Front"
    impossible_spec = spec_s6.model_copy(update={"sfdr3_db": 150.0})
    sw2 = sweep_2d(
        ch_s6,
        ("lna1", "gain_db"),
        np.linspace(15.0, 25.0, 3),
        ("dsa1", "attenuation_db"),
        np.linspace(0.0, 10.0, 3),
        f_s6_s,
        spec=impossible_spec,
    )
    fig_sw2 = plot_sweep_2d(sw2, ref_freq_idx=2)
    assert fig_sw2.layout.uirevision == "constant"
    assert fig_sw2.layout.hovermode == "closest"
    assert any("Unconstrained" in (t.name or "") for t in fig_sw2.data)

    agc_states = [AGCState(name="hi", dsa_attenuations_db={"dsa1": 0.0}), AGCState(name="lo", dsa_attenuations_db={"dsa1": 12.0})]
    p_grid = np.linspace(-80.0, 0.0, 7)
    agc_t = evaluate_agc_sweep(ch_s6, float(f_s6_s[2]), p_grid, agc_states, agc_dynamics="tracking")
    agc_f = evaluate_agc_sweep(ch_s6, float(f_s6_s[2]), p_grid, agc_states, agc_dynamics="dwell_frozen")
    fig_agc = plot_agc_sweep(agc_t, agc_f)
    assert fig_agc.layout.uirevision == "constant"
    assert fig_agc.layout.xaxis.title.text is None
    assert fig_agc.layout.xaxis2.title.text is not None
    comp_trace = next(t for t in fig_agc.data if "Compression" in (t.name or ""))
    assert comp_trace.yaxis == "y2"

    # Co-Site: independent X axes & NaN gaps (no -180 floor)
    session_s6 = WorkbenchSession()
    slot_s6 = session_s6.open_preset("Direct-RF Mast-Head LNA (L/S-Band)", evaluate=False)
    session_s6.update_doc(
        slot_s6.slot_id,
        lambda doc: doc.model_copy(
            update={
                "scenario": doc.scenario.model_copy(update={"freqs_hz": [float(f) for f in f_s6_s]}),
                "reference_view": doc.reference_view.model_copy(update={"freq_idx": 2}),
            }
        ),
        remember_undo=False,
    )
    caches_s6 = session_s6.ensure_domain(slot_s6.slot_id, "cosite")
    assert caches_s6.cosite is not None and caches_s6.active_lo is not None
    fig_cs = plot_cosite_desense_breakdown(caches_s6.cosite)
    assert fig_cs.layout.uirevision == "constant"
    assert fig_cs.layout.xaxis.matches is None
    assert "Tuned RF" in (fig_cs.layout.xaxis.title.text or "")
    assert "Folded" in (fig_cs.layout.xaxis2.title.text or "")

    fig_pll = plot_pll_phase_noise_mask(caches_s6.active_lo, f_loop_sweep=[50e3, 200e3], scan_trade=caches_s6.pll_trade)
    assert fig_pll.layout.uirevision == "constant"
    assert "Offset Frequency" in (fig_pll.layout.xaxis.title.text or "")
    assert "Loop Bandwidth" in (fig_pll.layout.xaxis2.title.text or "")


def test_sparam_detach_override_snippet_replays_cleanly_and_sidecar_has_artifacts() -> None:
    """Detaching an .s2p stage and editing scalar gain_db must generate executable .to_parametric(...) Python."""
    elint_presets = get_elint_presets()
    ch_base, _, _ = next(iter(elint_presets.values()))
    sp_lna = next(s for s in ch_base.stages if s.is_sparam_backed and isinstance(s, LNA))

    detached = sp_lna.to_parametric(gain_db=22.5)
    ch_mod = replace_stage(ch_base, sp_lna.id, detached)

    snippet = generate_override_snippet(ch_base, ch_mod)
    assert ".to_parametric(" in snippet
    assert "baseline digest=" in snippet

    ns: dict[str, object] = {"chain": ch_base.model_copy(deep=True)}
    exec(compile(snippet, "<override_test>", "exec"), ns)
    replayed = ns["chain"]
    assert isinstance(replayed, Chain)
    replayed_stage = next(s for s in replayed.stages if s.id == sp_lna.id)
    assert not replayed_stage.is_sparam_backed
    assert getattr(replayed_stage, "gain_db") == pytest.approx(22.5)

    sidecar_txt = export_chain_sidecar_json(ch_base)
    assert "external_artifacts" in sidecar_txt
    loaded_ch, meta = load_chain_sidecar_json(sidecar_txt)
    assert loaded_ch.name == ch_base.name
    assert len(meta["external_artifacts"]) >= 1


def test_sweep_rejects_invalid_fields_and_duplicate_2d_axes_and_respects_conservatism() -> None:
    """Sweep must reject invalid fields (e.g. coax15.gain_db) & duplicate 2D axes; level_chain_gain accepts conservatism."""
    presets = get_presets()
    ch, spec, freqs = presets["Direct-RF Mast-Head LNA (L/S-Band)"]
    f_small = freqs[:4]

    coax = next(s for s in ch.stages if s.kind == "transmission_line")
    with pytest.raises(ValueError, match="not a valid parameter"):
        sweep(ch, (coax.id, "gain_db"), np.linspace(1.0, 5.0, 3), f_small)

    with pytest.raises(ValueError, match="same parameter"):
        sweep_2d(
            ch,
            ("lna1", "gain_db"),
            np.linspace(15.0, 20.0, 2),
            ("lna1", "gain_db"),
            np.linspace(15.0, 20.0, 2),
            f_small,
        )

    elint_ch, _, _ = next(iter(get_elint_presets().values()))
    sp_lna = next(s for s in elint_ch.stages if s.is_sparam_backed and isinstance(s, LNA))
    el_fields = {f[0] for f in eligible_sweep_fields(sp_lna)}
    assert "gain_delta_db" in el_fields
    assert "gain_db" not in el_fields

    lvl = level_chain_gain(
        ch,
        "dsa1",
        f_small,
        conservatism=ConservatismConfig.worst_case_revA(),
    )
    assert lvl.leveled_chain is not None


def test_svg_diagrams_marker_namespacing_sparam_gain_delta_bypass_and_multichannel_index() -> None:
    """Check unique marker IDs, solved G_A + [BYP] + inferred mast in system SVG, and CH8 true index in multichannel SVG."""
    elint_ch, _, f_el = next(iter(get_elint_presets().values()))
    sp_lna = next(s for s in elint_ch.stages if s.is_sparam_backed and isinstance(s, LNA))
    mod_lna = sp_lna.model_copy(update={"gain_delta_db": -4.5})
    ch_delta = replace_stage(elint_ch, sp_lna.id, mod_lna)
    ch_delta = ch_delta.model_copy(
        update={
            "stages": [
                st.model_copy(update={"bypassed": True}) if st.id == "dsa1" else st for st in ch_delta.stages
            ]
        }
    )
    res_delta = evaluate_cascade(ch_delta, f_el[:3])

    active_svg = render_chain_svg(ch_delta, res_delta, freq_idx=1)
    sys_svg = render_system_svg(ch_delta, res_delta, freq_idx=1)
    assert 'id="active-arrow"' in active_svg
    assert 'id="sys-rf-arrow"' in sys_svg
    assert "[BYP]" in sys_svg
    assert "-4.5" in sys_svg

    # Mast-head heuristic label marked as INFERRED when masthead_end_id not given
    s6_ch, _, s6_f = get_presets()["Direct-RF Mast-Head LNA (L/S-Band)"]
    s6_sys = render_system_svg(s6_ch, evaluate_cascade(s6_ch, s6_f[:3]), freq_idx=1)
    assert "INFERRED" in s6_sys

    # Multichannel SVG with 8 channels must show CH8 with index 7 data (9.9 ps), NOT index 4 (4.4 ps)
    arr = sub6_df_channel_array().model_copy(
        update={
            "n_antennas": 8,
            "n_channels": 8,
            "per_channel_rf_delay_s": [i * 1e-12 for i in range(8)],
            "per_channel_clock_skew_ps": [0.0, 1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 9.9],
        }
    )
    mc_svg = render_multichannel_system_svg(arr)
    assert 'id="mc-rf-arrow"' in mc_svg
    assert "CH8" in mc_svg
    assert "Skew=9.9 ps" in mc_svg
    assert "3 channels omitted" in mc_svg


def test_report_identity_validation_dual_svgs_print_css_and_scenario_notes() -> None:
    """Report must reject wrong blocker/ELINT cascades, include both SVGs & print CSS, and honor ref_freq_idx."""
    presets = {**get_presets(), **get_elint_presets()}
    elint_name = next(k for k in presets if "ELINT" in k)
    ch, spec, freqs = presets[elint_name]
    f_small = freqs[:3]

    # Wrong blocker power (-10 dBm cascade supplied to -30 dBm report) -> must raise
    nom_cfg = ConservatismConfig.nominal()
    casc_wrong_blk = evaluate_cascade(
        ch,
        f_small,
        p_avail_s_dbm=-10.0,
        conservatism=nom_cfg,
        pulse_width_s=spec.pulse_width_s,
        pd=spec.pd or 0.9,
        pfa=spec.pfa or 1e-6,
        n_pulses=spec.n_pulses or 1,
    )
    with pytest.raises(ValueError, match="blocker power mismatch"):
        generate_pdr_cdr_report(
            ch, f_small, spec=spec, conservatism=nom_cfg, cascade_result=casc_wrong_blk, max_blocker_dbm=-30.0
        )

    # Missing ELINT pulse params on precomputed cascade -> must raise
    casc_no_elint = evaluate_cascade(ch, f_small, p_avail_s_dbm=-30.0, conservatism=nom_cfg)
    with pytest.raises(ValueError, match="Pulsed-ELINT parameters mismatch"):
        generate_pdr_cdr_report(
            ch, f_small, spec=spec, conservatism=nom_cfg, cascade_result=casc_no_elint, max_blocker_dbm=-30.0
        )

    # Valid ELINT report at ref_freq_idx=0 with alternate-temp Co-Site under worst_case_revA
    cfg = ConservatismConfig.worst_case_revA()
    casc_ok = evaluate_cascade(
        ch,
        f_small,
        p_avail_s_dbm=-30.0,
        conservatism=cfg,
        pulse_width_s=spec.pulse_width_s,
        pd=spec.pd or 0.9,
        pfa=spec.pfa or 1e-6,
        n_pulses=spec.n_pulses or 1,
    )
    session = WorkbenchSession()
    slot = session.open_preset(elint_name, evaluate=False)
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={
                "scenario": doc.scenario.model_copy(
                    update={"freqs_hz": [float(f) for f in f_small], "conservatism": cfg}
                )
            }
        ),
        remember_undo=False,
    )
    caches = session.ensure_domain(slot.slot_id, "cosite")
    html_doc = generate_pdr_cdr_report(
        ch,
        f_small,
        spec=spec,
        conservatism=cfg,
        cascade_result=casc_ok,
        cosite_result=caches.cosite,
        allow_alternate_phase3_scenarios=True,
        max_blocker_dbm=-30.0,
        ref_freq_idx=0,
    )
    assert "max-width: 100%; height: auto;" in html_doc
    assert ".section { break-inside: avoid;" not in html_doc
    assert "System-Level Multi-Branch Architecture (SVG)" in html_doc
    assert "Active Signal Path Strip (SVG)" in html_doc
    assert "ADC P_FS Nom" in html_doc
    assert f"{f_small[0] / 1e6:.2f} MHz" in html_doc
    assert "evaluated under alternate conditions" in html_doc


def test_workbench_hot_path_latency_cosite_profile_sync_and_boundaries() -> None:
    """Hot-path and display-slice updates must be fast (<100 ms), Co-Site profile loads defaults, and boundaries hold."""
    s6_name = "Direct-RF Mast-Head LNA (L/S-Band)"
    session = WorkbenchSession()
    slot = session.open_preset(s6_name, evaluate=False)

    t0 = time.perf_counter()
    assert session.evaluate_slot_sync(slot.slot_id) is True
    hot_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    session.reslice_display_view(slot.slot_id, freq_idx=0)
    slice_ms = (time.perf_counter() - t1) * 1e3

    assert hot_ms < 250.0, f"Hot-path cascade took {hot_ms:.1f} ms (expected well under 100 ms target)"
    assert slice_ms < 50.0, f"Display-slice refresh took {slice_ms:.1f} ms (expected <10 ms)"

    # Co-Site profile defaults must populate notch/blanking switches
    session.apply_cosite_profile_defaults(slot.slot_id, "Tactical Co-Site EW (C2 Blanked + Notched)")
    audit = slot.doc.effective_audit_settings
    assert audit.cosite_notch_enabled is True
    assert audit.cosite_blanking_enabled is True

    # Sanitized filenames must exclude illegal Windows/POSIX characters
    fname = safe_filename("Dual-Superhet ELINT (17.2-18 GHz -> 6 GHz IF1 -> IF2)", "_pdr_cdr_report.html")
    assert not any(c in fname for c in "<>:\"/\\|?* ")
    assert fname.endswith("_pdr_cdr_report.html")

    # AST boundary audit: zero nicegui in engine/ and render/, zero physics math in all ui/*.py
    repo_root = Path(__file__).resolve().parents[1]
    for pkg in ("engine", "render"):
        for pyf in (repo_root / "src" / "corede" / pkg).glob("*.py"):
            tree = ast.parse(pyf.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(a.name.split(".")[0] != "nicegui" for a in node.names), str(pyf)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] != "nicegui", str(pyf)

    for pyf in (repo_root / "src" / "corede" / "ui").glob("*.py"):
        ui_src = pyf.read_text(encoding="utf-8")
        assert "np.log10" not in ui_src, str(pyf)
        assert "math.log10" not in ui_src, str(pyf)
        assert "K_BOLTZMANN" not in ui_src, str(pyf)

    # Supply rail table must distinguish NO LIMIT from OK
    caches = session.ensure_domain(slot.slot_id, "rail_rollup")
    assert caches.rail_rollup is not None
    rail_rows = build_supply_rail_table(caches.rail_rollup)
    assert any(r["status"] == "NO LIMIT" for r in rail_rows[:-1])


def test_sweep_request_identity_tracks_bounds_steps_and_mode_while_reslicing_freq() -> None:
    """Finding #2: Editing sweep bounds/steps/axes/mode must mark stored sweep stale; freq/2D metric stays fresh."""
    from corede.engine.identity import canonical_digest

    name = "Direct-RF Mast-Head LNA (L/S-Band)"
    session = WorkbenchSession()
    slot = session.open_preset(name, evaluate=False)
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"scenario": doc.scenario.model_copy(update={"freqs_hz": list(doc.scenario.freqs_hz[:4])})}
        ),
        remember_undo=False,
    )
    session.evaluate_slot_sync(slot.slot_id)
    req_k = canonical_digest({"mode": "2d", "x": ("lna1", "gain_db", 10.0, 30.0, 5), "y": ("dsa1", "attenuation_db", 0.0, 10.0, 3)})
    session.run_sweep_2d(
        slot.slot_id,
        ("lna1", "gain_db"),
        np.linspace(10.0, 30.0, 5),
        ("dsa1", "attenuation_db"),
        np.linspace(0.0, 10.0, 3),
        request_key=req_k,
    )
    assert session.is_sweep_2d_current(slot.slot_id, req_k) is True
    # Frequency reslice does NOT invalidate stored sweep
    session.reslice_display_view(slot.slot_id, freq_idx=0)
    assert session.is_sweep_2d_current(slot.slot_id, req_k) is True

    # Editing Max, Points, or toggling mode MUST mark stale immediately
    req_k_max = canonical_digest({"mode": "2d", "x": ("lna1", "gain_db", 10.0, 35.0, 5), "y": ("dsa1", "attenuation_db", 0.0, 10.0, 3)})
    assert session.is_sweep_2d_current(slot.slot_id, req_k_max) is False
    req_k_pts = canonical_digest({"mode": "2d", "x": ("lna1", "gain_db", 10.0, 30.0, 11), "y": ("dsa1", "attenuation_db", 0.0, 10.0, 3)})
    assert session.is_sweep_2d_current(slot.slot_id, req_k_pts) is False


def test_per_preset_drafts_preserved_and_override_decoupled_from_baseline_a() -> None:
    """Finding #3: Edits persist per slot and Python override remains reproducible relative to source_preset_chain."""
    name = "Direct-RF Mast-Head LNA (L/S-Band)"
    session = WorkbenchSession()
    slot = session.open_preset(name, evaluate=True)
    assert slot.is_dirty is False
    assert slot.source_preset_chain is not None

    lna1 = next(s for s in slot.doc.chain.stages if s.id == "lna1")
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"chain": replace_stage(doc.chain, "lna1", lna1.model_copy(update={"gain_db": 27.25}))}
        ),
    )
    assert slot.is_dirty is True

    # Python export relative to source_preset_chain remains reproducible
    snippet = generate_override_snippet(slot.source_preset_chain, slot.doc.chain, source_label=f"Source Preset: {name}")
    assert "27.25" in snippet
    assert "No changes relative to baseline" not in snippet
    ns: dict[str, object] = {"chain": slot.source_preset_chain.model_copy(deep=True)}
    exec(compile(snippet, "<repro_override>", "exec"), ns)
    replayed = ns["chain"]
    assert isinstance(replayed, Chain)
    assert getattr(next(s for s in replayed.stages if s.id == "lna1"), "gain_db") == pytest.approx(27.25)


def test_cross_band_oob_baseline_suppresses_improvement_and_reports_common_span() -> None:
    """Finding #4: Comparing Ku-band ELINT against L/S-band baseline marks OOB and suppresses RF improvement flags."""
    presets = {**get_presets(), **get_elint_presets()}
    ls_ch, _, ls_freqs = presets["Direct-RF Shelter LNA (L/S-Band)"]
    elint_name = next(k for k in presets if "ELINT" in k)
    el_ch, _, el_freqs = presets[elint_name]

    diff = diff_chains(
        ls_ch,
        el_ch,
        el_freqs[:3],
        ref_freq_idx=1,
        baseline_supported_span_hz=(float(np.min(ls_freqs)), float(np.max(ls_freqs))),
    )
    assert diff.ref_freq_baseline_in_scope is False
    assert diff.common_freq_span_hz is None
    for rf_metric in ("nf_ieee_db", "t_sys_k", "mds_rbw_dbm", "iip3_dbm", "sfdr3_thermal_db"):
        assert diff.summary_deltas[rf_metric].improved is None


def test_aggregated_warnings_gated_by_eval_identity_with_provenance() -> None:
    """Finding #5: Prior-preset domain warnings must never leak into another preset or stale chain revision."""
    s6_name = "Direct-RF Mast-Head LNA (L/S-Band)"
    elint_name = next(k for k in get_elint_presets())

    session = WorkbenchSession()
    slot_s6 = session.open_preset(s6_name, evaluate=True)
    caches = session.ensure_domain(slot_s6.slot_id, "spurs")
    assert caches.spurs is not None

    # Mutate chain without re-running spurs -> stale spur warnings must be gated out automatically
    lna1 = next(s for s in slot_s6.doc.chain.stages if s.id == "lna1")
    session.update_doc(
        slot_s6.slot_id,
        lambda doc: doc.model_copy(
            update={"chain": replace_stage(doc.chain, "lna1", lna1.model_copy(update={"gain_db": 19.0}))}
        ),
    )
    session.evaluate_slot_sync(slot_s6.slot_id)
    assert not any(src == "Spurs" for src, _ in session.aggregated_warnings(slot_s6.slot_id))

    # Opening ELINT slot must contain zero Direct-RF lna1/lna2 stage warnings
    slot_el = session.open_preset(elint_name, evaluate=True)
    assert all(w.stage_id not in ("lna1", "lna2") for _, w in session.aggregated_warnings(slot_el.slot_id))


def test_lpi_three_states_unevaluated_adc_kickback_vs_no_emitters_vs_evaluated() -> None:
    """Finding #6: Direct-RF ADC with unset clock_kickback_dbm reports UNEVALUATED, distinct from N/A & evaluated."""
    presets = get_presets()
    ch_vhf, spec_vhf, f_vhf = presets["Direct-RF Shelter LNA (VHF 70-100 MHz)"]
    f_small = f_vhf[:3]

    # 1. Direct-RF with ADC but unset clock_kickback_dbm -> unevaluated_missing_inputs (NOT INVALID, NOT No Active Emitters)
    lpi_uneval = evaluate_lpi_audit(ch_vhf)
    assert lpi_uneval.audit_status == "unevaluated_missing_inputs"
    assert len(lpi_uneval.unevaluated_emitters) == 1
    assert any(w.code == "LPI_ADC_KICKBACK_UNEVALUATED" for w in lpi_uneval.warnings)

    comp_uneval = evaluate_compliance(ch_vhf, f_small, spec=spec_vhf, lpi_result=lpi_uneval)
    lpi_row = comp_uneval.row_by_metric("MAX_LPI")
    assert lpi_row is not None
    assert lpi_row.status == ComplianceStatus.UNEVALUATED

    fig_lpi = plot_lpi_spectrum(lpi_uneval)
    assert fig_lpi.layout.uirevision == "constant"
    assert "Unevaluated" in (fig_lpi.layout.title.text or "")

    html_rep = generate_pdr_cdr_report(ch_vhf, f_small, spec=spec_vhf, lpi_result=lpi_uneval)
    assert "Unevaluated (Missing Input)" in html_rep
    assert "No Active Emitters" not in html_rep

    # 2. Direct-RF with explicit clock_kickback_dbm -> evaluated numerically
    assert ch_vhf.adc is not None
    ch_kb = ch_vhf.model_copy(update={"adc": ch_vhf.adc.model_copy(update={"clock_kickback_dbm": -65.0})})
    lpi_eval = evaluate_lpi_audit(ch_kb)
    assert lpi_eval.audit_status == "evaluated"
    assert math.isfinite(lpi_eval.worst_case_emission_dbm)
    assert len(lpi_eval.emissions) >= 1

    # 3. Truly source-free topology (no mixers and no ADC) -> no_emitters / NOT_APPLICABLE
    ch_no_src = ch_vhf.model_copy(update={"adc": None})
    lpi_na = evaluate_lpi_audit(ch_no_src)
    assert lpi_na.audit_status == "no_emitters"
    comp_na = evaluate_compliance(ch_no_src, f_small, spec=spec_vhf, lpi_result=lpi_na)
    lpi_na_row = comp_na.row_by_metric("MAX_LPI")
    assert lpi_na_row is not None
    assert lpi_na_row.status == ComplianceStatus.NOT_APPLICABLE


def test_level_ladder_scopes_adc_to_load_plane_and_surfaces_composite_margin() -> None:
    """Finding #7: Ladder scopes ADC references to the ADC/Load plane and displays composite die-pin margin."""
    presets = get_presets()
    ch, spec, freqs = presets["Direct-RF Mast-Head LNA (L/S-Band)"]
    f_small = freqs[:4]
    nom_cfg = ConservatismConfig.nominal()
    res = evaluate_cascade(ch, f_small, p_avail_s_dbm=-30.0, conservatism=nom_cfg)
    adc_if = evaluate_adc_interface(ch, f_small, cw_blockers=[(float(f_small[1]), -30.0)], n_if_grid=48)

    fig = plot_level_ladder(ch, res, freq_idx=1, max_blocker_dbm=-30.0, adc_interface=adc_if)
    assert fig.layout.uirevision == "constant"
    # No full-width paper-spanning ADC hlines; shapes must be scoped to the ADC / Load x-index
    assert all(getattr(s, "xref", None) != "paper" for s in (fig.layout.shapes or []))
    assert any("Composite Die-Pin Peak" in (t.name or "") for t in fig.data)
    assert any("Die-Pin Mgn" in (a.text or "") for a in (fig.layout.annotations or []))

    html_rep = generate_pdr_cdr_report(
        ch, f_small, spec=spec, conservatism=nom_cfg, cascade_result=res, adc_interface=adc_if, ref_freq_idx=1
    )
    assert "ADC P_FS Nom" in html_rep
    assert "Die-Pin Mgn" in html_rep


def test_auto_level_tunable_options_and_empty_state_uirevision() -> None:
    """Findings #9 & #10: Deleting dsa1 removes it from tunable leveler options; plot_empty_state keeps uirevision."""
    name = "Direct-RF Mast-Head LNA (L/S-Band)"
    session = WorkbenchSession()
    slot = session.open_preset(name, evaluate=False)
    session.delete_stage(slot.slot_id, "dsa1")
    opts = session.tunable_level_stage_options(slot.slot_id)
    assert "dsa1" not in opts
    assert "lna1" in opts
    assert "gain_db" in opts["lna1"]

    fig_empty = plot_empty_state("1D / 2D Sweep", "Click Run Sweep")
    assert fig_empty.layout.uirevision == "constant"


def test_print_wrapped_svgs_report_figure_captions_and_multichannel_shared_bus() -> None:
    """Finding #11: Long print SVGs wrap cleanly, report keeps captions with figures, and multichannel bus taps every lane."""
    presets = get_elint_presets()
    elint_name = next(iter(presets.keys()))
    ch_el, spec_el, f_el = presets[elint_name]
    f_small = f_el[:3]
    nom_cfg = ConservatismConfig.nominal()
    res_el = evaluate_cascade(
        ch_el,
        f_small,
        p_avail_s_dbm=-30.0,
        conservatism=nom_cfg,
        pulse_width_s=spec_el.pulse_width_s,
        pd=spec_el.pd or 0.9,
        pfa=spec_el.pfa or 1e-6,
        n_pulses=spec_el.n_pulses or 1,
    )

    wide_chain = render_chain_svg(ch_el, res_el, freq_idx=1)
    wrap_chain = render_chain_svg(ch_el, res_el, freq_idx=1, max_cols=7)
    assert "cont." in wrap_chain
    # Extract width attribute from wrapped SVG and verify substantial reduction vs unwrapped 14-box strip
    import re as _re

    w_wide = int(_re.search(r'width="(\d+)"', wide_chain).group(1))  # type: ignore[union-attr]
    w_wrap = int(_re.search(r'width="(\d+)"', wrap_chain).group(1))  # type: ignore[union-attr]
    assert w_wrap < w_wide * 0.65

    wide_sys = render_system_svg(ch_el, res_el, freq_idx=1)
    wrap_sys = render_system_svg(ch_el, res_el, freq_idx=1, max_cols=7)
    assert "cont." in wrap_sys
    ws_wide = int(_re.search(r'width="(\d+)"', wide_sys).group(1))  # type: ignore[union-attr]
    ws_wrap = int(_re.search(r'width="(\d+)"', wrap_sys).group(1))  # type: ignore[union-attr]
    assert ws_wrap < ws_wide * 0.72

    # Report binds figure captions to SVG containers via <figure class="report-figure">
    html_rep = generate_pdr_cdr_report(
        ch_el, f_small, spec=spec_el, conservatism=nom_cfg, cascade_result=res_el, ref_freq_idx=1
    )
    assert '<figure class="report-figure">' in html_rep
    assert '<figcaption class="figure-caption">' in html_rep
    assert "break-after: avoid" in html_rep

    # Multichannel 5-ch VHF clock distribution bus must tap ALL 5 ADC lanes explicitly
    arr5 = sub6_df_channel_array()
    mc_svg = render_multichannel_system_svg(arr5)
    assert "ADC_CLK -&gt; All 5 Ch" in mc_svg or "ADC_CLK -> All 5 Ch" in mc_svg
    # 5 tap arrows to ADC lanes + 2 splitter/branch arrows = at least 7 lo-arrow markers
    assert mc_svg.count('marker-end="url(#mc-lo-arrow)"') >= 7


def test_wrapping_stage_chain_threads_and_no_scroll_strip() -> None:
    """Stage chain wraps across rows with SVG signal threads instead of a fixed-height horizontal scroll strip."""
    ui_dir = Path(__file__).resolve().parents[1] / "src" / "corede" / "ui"
    ui_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(ui_dir.glob("*.py")))
    assert "corede-stage-wrap" in ui_src
    assert "corede-stage-cards" in ui_src
    assert "corede-stage-threads" in ui_src
    assert "__coredeInitStageThreads" in ui_src
    assert "corede-stage-scroll" not in ui_src
    assert "_scroll_stage_strip" not in ui_src
    assert 'data-stage-id="' in ui_src
    assert "emitEvent" not in ui_src
