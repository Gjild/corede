"""Focused regression tests for defects uncovered during AETHER-40X user review."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from corede.engine import (
    ADC,
    Antenna,
    BlockerProfile,
    CalTree,
    Chain,
    ChannelArray,
    Filter,
    GenericCoupler,
    GenericLNA,
    RequirementSpec,
    SwitchedBank,
    evaluate_cascade,
    evaluate_cosite,
    evaluate_lpi_audit,
    suggest_architectures,
)
from corede.render import plot_cosite_desense_breakdown, plot_lpi_spectrum, render_multichannel_system_svg


def test_suggest_architectures_sub_mhz_single_and_wideband() -> None:
    """suggest_architectures must not crash with f_low_hz > f_high_hz when f_min < 1 MHz."""
    # Single-filter sub-octave HF case (0.5 - 0.8 MHz)
    spec_hf = RequirementSpec(
        name="HF Sub-1MHz",
        f_min_hz=0.5e6,
        f_max_hz=0.8e6,
        rtbw_hz=0.2e6,
        rbw_hz=200.0,
        ref_snr_db=10.0,
    )
    sugs_hf = suggest_architectures(spec_hf)
    assert len(sugs_hf) >= 2
    for sug in sugs_hf:
        for st in sug.chain.stages:
            if isinstance(st, Filter):
                assert st.f_low_hz < st.f_high_hz

    # Multi-branch SwitchedBank full-span case (0.5 MHz - 40.0 GHz)
    spec_full = RequirementSpec(
        name="AETHER-40X Full",
        f_min_hz=0.5e6,
        f_max_hz=40.0e9,
        rtbw_hz=2.0e9,
        rbw_hz=200.0,
        ref_snr_db=10.0,
    )
    sugs_full = suggest_architectures(spec_full)
    assert len(sugs_full) >= 2
    for sug in sugs_full:
        for st in sug.chain.stages:
            if isinstance(st, SwitchedBank):
                for br in st.branches:
                    for bst in br.stages:
                        if isinstance(bst, Filter):
                            assert bst.f_low_hz < bst.f_high_hz
    # Ensure the first suggestion evaluates cleanly at 0.5 MHz
    res = evaluate_cascade(sugs_full[0].chain, np.array([0.5e6, 100e6, 10e9, 40e9]))
    assert np.all(np.isfinite(res.g_t_tot_db))


def test_lpi_and_cosite_plots_avoid_label_overlap() -> None:
    """LPI plot places unevaluated note at container bottom; Co-Site plot gives subplot spacing >= 0.20."""
    ch = Chain(
        name="LPI Plot Test",
        antenna=Antenna(id="ant1", vswr=1.5),
        stages=[GenericLNA("lna1", gain_db=18.0, nf_db=1.5, iip3_dbm=15.0, p1db_dbm=3.0)],
        adc=ADC(id="adc1", fs_hz=2.0e9, p_fs_dbm=10.0, nsd_dbfs_hz=-152.0, f_adc_bw_hz=2.5e9),
    )
    lpi = evaluate_lpi_audit(ch, freqs_rf_hz=np.array([500e6, 1.0e9]))
    fig_lpi = plot_lpi_spectrum(lpi)
    if lpi.emissions:
        assert "<br>" in fig_lpi.data[0].x[0]
        assert fig_lpi.layout.margin.b >= 150 or not lpi.unevaluated_emitters
    for ann in fig_lpi.layout.annotations:
        if "unevaluated emitter" in (ann.text or ""):
            assert ann.yref == "paper"
            assert ann.y <= -0.30

    cs = evaluate_cosite(ch, BlockerProfile(name="Empty"), np.array([500e6, 1.0e9]))
    fig_cs = plot_cosite_desense_breakdown(cs)
    assert fig_cs.layout.height >= 640
    # Gap between row 1 bottom (yaxis.domain[0]) and row 2 top (yaxis2.domain[1]) >= 0.20
    gap = float(fig_cs.layout.yaxis.domain[0]) - float(fig_cs.layout.yaxis2.domain[1])
    assert gap >= 0.20


def test_multichannel_svg_caltree_title_truncation() -> None:
    """Long CalTree IDs are truncated cleanly in multichannel SVG so text stays inside box."""
    ch = Chain(
        name="SVG Test",
        antenna=Antenna(id="ant1", vswr=1.5),
        stages=[GenericLNA("lna1", gain_db=18.0, nf_db=1.5, iip3_dbm=15.0, p1db_dbm=3.0)],
        adc=ADC(id="adc1", fs_hz=2.0e9, p_fs_dbm=10.0, nsd_dbfs_hz=-152.0, f_adc_bw_hz=2.5e9),
    )
    arr = ChannelArray(
        id="arr1",
        base_chain=ch,
        n_antennas=4,
        n_channels=4,
        cal_tree=CalTree(
            id="cal_aether_very_long_id_16ch",
            coupler=GenericCoupler("cpl1", coupling_db=20.0, directivity_db=20.0),
        ),
    )
    svg = render_multichannel_system_svg(arr)
    assert "CalTree: cal_aethe..." in svg
    assert "CalTree: cal_aether_very_long_id_16ch" not in svg


def test_ui_css_rail_table_and_non_animated_tab_panels() -> None:
    """UI shell defines .corede-rail-table CSS and sub-tab panels disable slide animation."""
    root = Path(__file__).resolve().parents[1] / "src" / "corede" / "ui"
    app_src = (root / "app.py").read_text(encoding="utf-8")
    opt_src = (root / "tabs_optimize.py").read_text(encoding="utf-8")
    aud_src = (root / "tabs_audits.py").read_text(encoding="utf-8")
    wiz_src = (root / "wizard.py").read_text(encoding="utf-8")

    assert "table.corede-rail-table" in app_src
    assert "padding: 6px 10px" in app_src
    assert '.props("animated=false")' in opt_src
    assert '.props("animated=false")' in aud_src
    assert "Could not generate starter architectures:" in wiz_src
