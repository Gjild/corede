"""Milestone 2 engine & renderer readiness tests.

Covers starter applicability/Nyquist collisions, topology classification & pre-validation,
coherence phase controls (clock skew, RF delay, thermal skew corners, distinct LO/ADC clocks),
array mode scope, and Plotly uirevision invariants.
"""

from __future__ import annotations

import numpy as np
import pytest

from corede import engine as rf
from corede.render import plot_coherence_phase_mechanisms, plot_comparison_traces


def test_starter_applicability_and_nyquist_exposure() -> None:
    """2.1-2.3 GHz starters avoid Nyquist boundaries; 1-2.5 GHz exposes affected Nyquist frequencies."""
    spec_ref = rf.RequirementSpec(
        name="Ref 2.1-2.3 GHz",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
    )
    sugs_ref = rf.suggest_architectures(spec_ref)
    kinds = {s.architecture_kind for s in sugs_ref}
    assert {"direct_rf", "single_superhet"} <= kinds
    for sug in sugs_ref:
        assert sug.nyquist_collisions_hz == []
        assert sug.conversion_path
        assert sug.adc_assumption_summary
        assert sug.clock_assumption_summary
        assert sug.applicable_checks

    # Architecture-specific ADCs by default vs. pinned common ADC
    drf = next(s for s in sugs_ref if s.architecture_kind == "direct_rf")
    sh = next(s for s in sugs_ref if s.architecture_kind == "single_superhet")
    assert drf.chain.adc is not None and sh.chain.adc is not None
    assert drf.chain.adc.fs_hz != sh.chain.adc.fs_hz

    pinned = rf.create_generic_adc("adc_pinned", fs_hz=3.5e9)
    sugs_pinned = rf.suggest_architectures(spec_ref, adc=pinned)
    for s in sugs_pinned:
        assert s.chain.adc is not None and s.chain.adc.id == "adc_pinned"

    # Wider 1-2.5 GHz band exposes Nyquist collision(s) for Direct-RF (fs=4 GHz -> fs/2=2.0 GHz)
    spec_wide = spec_ref.model_copy(update={"f_min_hz": 1.0e9, "f_max_hz": 2.5e9})
    sugs_wide = rf.suggest_architectures(spec_wide)
    drf_wide = next(s for s in sugs_wide if s.architecture_kind == "direct_rf")
    assert any(np.isclose(f, 2.0e9, rtol=1e-6) for f in drf_wide.nyquist_collisions_hz)


def test_topology_classification_bypass_reclassification_and_prevalidation() -> None:
    """Classify Direct-RF, Single/Dual-Superhet, unclassified, and reject M>=3 active mixers."""
    spec = rf.RequirementSpec(name="Topo", f_min_hz=2.1e9, f_max_hz=2.3e9, rtbw_hz=10e6, rbw_hz=1e3)
    sh = next(s for s in rf.suggest_architectures(spec) if s.architecture_kind == "single_superhet").chain

    t_sh = rf.classify_chain_topology(sh)
    assert t_sh.kind == "single_superhet"
    assert t_sh.supported is True

    # Bypassing the mixer reclassifies to direct_rf
    mix = next(s for s in sh.stages if isinstance(s, rf.Mixer))
    sh_byp = rf.bypass_stage(sh, mix.id, bypassed=True)
    assert rf.classify_chain_topology(sh_byp).kind == "direct_rf"

    # Deleting ADC leaves custom analog chain unclassified but supported
    no_adc = sh_byp.model_copy(update={"adc": None})
    t_un = rf.classify_chain_topology(no_adc)
    assert t_un.kind == "unclassified"
    assert t_un.supported is True

    # 3 active mixers rejected before solving
    ch_3mix = rf.Chain(
        name="Three Mixers",
        stages=[
            rf.GenericMixer("m1", lo_freq_hz=3.0e9),
            rf.GenericMixer("m2", lo_freq_hz=1.5e9),
            rf.GenericMixer("m3", lo_freq_hz=0.5e9),
        ],
    )
    errs = rf.validate_chain_topology(ch_3mix)
    assert errs and "active mixers" in errs[0]
    doc_3mix = rf.DesignDocument(
        name="Bad3Mix",
        chain=ch_3mix,
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=2.1e9, f_max_hz=2.3e9, rtbw_hz=10e6, rbw_hz=1e3),
    )
    with pytest.raises(ValueError, match="active mixers"):
        rf.evaluate_design_with_details(doc_3mix)


def test_coherence_controls_clock_skew_rf_delay_and_thermal_corners() -> None:
    """Verify exact numerical coherence controls, superhet ADC input freq, RF delay limit, and cold corner."""
    spec_wide = rf.RequirementSpec(name="Wide", f_min_hz=1.0e9, f_max_hz=2.5e9, rtbw_hz=10e6, rbw_hz=1e3)
    drf_chain = next(s for s in rf.suggest_architectures(spec_wide) if s.architecture_kind == "direct_rf").chain
    scen_wide = rf.EvaluationScenario(
        freqs_hz=[1.0e9, 1.75e9, 2.5e9],
        grid_mode="fixed",
        f_min_hz=1.0e9,
        f_max_hz=2.5e9,
        rbw_hz=1e3,
        rtbw_hz=10e6,
        temp_c=25.0,
    )
    doc_0 = rf.DesignDocument(
        name="DRF-0ps",
        chain=drf_chain,
        coherence=rf.CoherenceSetup(n_antennas=2, n_channels=2, per_channel_clock_skew_ps=[0.0, 0.0]),
        requirements=rf.DesignRequirements(spec=spec_wide),
        scenario=scen_wide,
    )
    doc_20 = doc_0.model_copy(
        update={"coherence": doc_0.coherence.model_copy(update={"per_channel_clock_skew_ps": [0.0, 20.0]})}
    )
    rec_0 = rf.evaluate_design(doc_0)
    rec_20 = rf.evaluate_design(doc_20)
    assert rec_0.full_evaluation_id != rec_20.full_evaluation_id
    assert rec_0.metrics["CLOCK_SKEW_PHASE"].values == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert rec_20.metrics["CLOCK_SKEW_PHASE"].values == pytest.approx([7.2, 12.6, 18.0], abs=1e-6)

    # Single-Superhet with high-side 3 GHz LO over 2.1-2.3 GHz -> 0.9-0.7 GHz ADC input -> 6.48 deg / 5.04 deg
    sh_chain = rf.Chain(
        name="SH-3G",
        stages=[
            rf.GenericLNA("lna1"),
            rf.GenericMixer("mix1", lo_freq_hz=3.0e9, lo_side="high"),
        ],
        adc=rf.create_generic_adc("adc1", fs_hz=2.5e9),
    )
    doc_sh = rf.DesignDocument(
        name="SH-20ps",
        chain=sh_chain,
        coherence=rf.CoherenceSetup(n_antennas=2, n_channels=2, per_channel_clock_skew_ps=[0.0, 20.0]),
        requirements=rf.DesignRequirements(
            spec=spec_wide.model_copy(update={"f_min_hz": 2.1e9, "f_max_hz": 2.3e9}),
            enabled_targets=["RF_DELAY_PHASE"],
            target_temp_scopes_c={"RF_DELAY_PHASE": (25.0, 25.0)},
            max_rf_delay_phase_deg=3.0,
            rf_delay_rtbw_hz=10e6,
        ),
        scenario=scen_wide.model_copy(
            update={"freqs_hz": [2.1e9, 2.2e9, 2.3e9], "f_min_hz": 2.1e9, "f_max_hz": 2.3e9}
        ),
    )
    rec_sh = rf.evaluate_design(doc_sh)
    assert rec_sh.metrics["CLOCK_SKEW_PHASE"].values == pytest.approx([6.48, 5.76, 5.04], abs=1e-6)

    # RF delay 2 ns at 10 MHz RTBW -> 3.6 deg FAIL vs 3.0 deg; clock skew does not change RF_DELAY_PHASE
    doc_rf2 = doc_sh.model_copy(
        update={
            "coherence": doc_sh.coherence.model_copy(
                update={"per_channel_rf_delay_s": [0.0, 2.0e-9], "per_channel_clock_skew_ps": [0.0, 50.0]}
            )
        }
    )
    rec_rf2 = rf.evaluate_design(doc_rf2)
    assert rec_rf2.metrics["RF_DELAY_PHASE"].values == pytest.approx([3.6, 3.6, 3.6], abs=1e-6)
    rf_row = next(r for r in rec_rf2.target_rows if r.metric == "RF_DELAY_PHASE")
    assert rf_row.status == rf.ComplianceStatus.FAIL

    # Thermal skew 0 static + 1 ps/C at 2.3 GHz across -40, 25, +85 C -> 53.82, 0, 49.68 deg
    doc_therm = doc_0.model_copy(
        update={
            "coherence": rf.CoherenceSetup(
                n_antennas=2,
                n_channels=2,
                per_channel_clock_skew_ps=[0.0, 0.0],
                clock_skew_tempco_ps_per_c=1.0,
            ),
            "requirements": rf.DesignRequirements(
                spec=spec_wide.model_copy(update={"f_min_hz": 2.1e9, "f_max_hz": 2.3e9}),
                enabled_targets=["RF_DELAY_PHASE"],
                target_temp_scopes_c={"RF_DELAY_PHASE": (-40.0, 85.0)},
                max_rf_delay_phase_deg=3.0,
                rf_delay_rtbw_hz=10e6,
            ),
            "scenario": scen_wide.model_copy(
                update={
                    "freqs_hz": [2.1e9, 2.3e9],
                    "f_min_hz": 2.1e9,
                    "f_max_hz": 2.3e9,
                    "coherence_temp_corners_c": (-40.0, 25.0, 85.0),
                }
            ),
        }
    )
    rec_therm = rf.evaluate_design(doc_therm)
    assert rec_therm.metrics["CLOCK_SKEW_PHASE"].values[1] == pytest.approx(53.82, abs=1e-3)
    assert rec_therm.metrics["CLOCK_SKEW_PHASE"].metadata["limiting_temp_c"] == pytest.approx(-40.0)

    # Nominal-only coherence flags incomplete coverage against (-40, 85) scope
    doc_nom_only = doc_therm.model_copy(
        update={"scenario": doc_therm.scenario.model_copy(update={"coherence_temp_corners_c": None})}
    )
    rec_nom = rf.evaluate_design(doc_nom_only)
    rf_row_nom = next(r for r in rec_nom.target_rows if r.metric == "RF_DELAY_PHASE")
    assert rf_row_nom.partial_temp_coverage is True

    # Guided vs legacy array mode (5 elements / 2 channels)
    doc_5a = doc_0.model_copy(update={"coherence": rf.CoherenceSetup(n_antennas=5, n_channels=2)})
    rec_g = rf.evaluate_design(doc_5a, mode="guided")
    rec_l = rf.evaluate_design(doc_5a, mode="legacy")
    assert rec_g.array_summary.in_guided_scope is False
    assert rec_l.array_summary.array_mode == "time_multiplexed"

    # Distinct mixer LO and ADC clock LO remain separate (never conflated)
    lo_mix = rf.GenericLO("lo_mix", freq_hz=3.0e9, f_loop_hz=150e3)
    lo_clk = rf.GenericLO("lo_clk", freq_hz=2.5e9, f_loop_hz=50e3)
    sh_distinct = rf.Chain(
        name="SH-Distinct-LO",
        stages=[
            rf.GenericLNA("lna1"),
            rf.GenericMixer("mix1", lo_freq_hz=3.0e9, lo_side="high").model_copy(update={"lo_source": lo_mix}),
        ],
        adc=rf.create_generic_adc("adc1", fs_hz=2.5e9).model_copy(update={"clock_lo": lo_clk}),
    )
    doc_distinct = doc_sh.model_copy(update={"chain": sh_distinct})
    rec_d, _, _, _, _ = rf.evaluate_design_with_details(doc_distinct)
    assert rec_d.metrics["CLOCK_SKEW_PHASE"].values == pytest.approx([6.48, 5.76, 5.04], abs=1e-6)
    assert doc_distinct.chain.stages[1].lo_source is not None
    assert doc_distinct.chain.stages[1].lo_source.id == "lo_mix"
    assert doc_distinct.chain.adc is not None and doc_distinct.chain.adc.clock_lo is not None
    assert doc_distinct.chain.adc.clock_lo.id == "lo_clk"

    # Unequal channel_chains rejected at coherence boundary
    bad_arr = rf.ChannelArray(
        id="bad_arr",
        base_chain=sh_distinct,
        channel_chains=[sh_distinct, rf.insert_stage(sh_distinct, "lna1", rf.GenericDSA("pad_extra", attenuation_db=10.0))],
        n_antennas=2,
        n_channels=2,
    )
    with pytest.raises(ValueError, match="unequal physical topology"):
        rf.evaluate_coherence(bad_arr, [2.1e9, 2.3e9])


def test_new_plotly_figures_enforce_uirevision_constant() -> None:
    """All new Milestone 2 Plotly figures must enforce layout.uirevision == 'constant'."""
    spec = rf.RequirementSpec(name="PlotTest", f_min_hz=2.1e9, f_max_hz=2.3e9, rtbw_hz=10e6, rbw_hz=1e3)
    drf = next(s for s in rf.suggest_architectures(spec) if s.architecture_kind == "direct_rf").chain
    doc = rf.DesignDocument(
        name="PlotDoc",
        chain=drf,
        coherence=rf.CoherenceSetup(n_antennas=2, n_channels=2, per_channel_clock_skew_ps=[0.0, 10.0]),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=2.1e9, f_max_hz=2.3e9, rtbw_hz=10e6, rbw_hz=1e3),
    )
    rec, casc, coh, _, _ = rf.evaluate_design_with_details(doc)
    fig_coh = plot_coherence_phase_mechanisms(coh, rtbw_hz=10e6, rf_delay_limit_deg=3.0, mapped_adc_freqs_hz=casc.freqs_if_hz)
    assert fig_coh.layout.uirevision == "constant"

    cmp_rec = rf.compare_as_evaluated(rec, rec)
    fig_cmp = plot_comparison_traces(cmp_rec, "MDS")
    assert fig_cmp.layout.uirevision == "constant"
