"""Milestone 1 tests: physics, evidence qualification, target scoping, coherence, and ADC headroom."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from corede import engine as rf
from corede.designs.presets.sub6_baseline import get_presets
from corede.engine.compare import sweep_point_findings
from corede.render.report import generate_pdr_cdr_report
from corede.tools.import_s2p import build_cots_node_from_s2p, inspect_s2p


def _base_doc(preset_name: str = "Direct-RF Mast-Head LNA (L/S-Band)") -> rf.DesignDocument:
    chain, spec, _ = get_presets()[preset_name]
    grid = np.linspace(2.1e9, 2.3e9, 9)
    return rf.DesignDocument(
        name=preset_name,
        chain=chain,
        coherence=rf.CoherenceSetup(n_antennas=2, n_channels=2),
        requirements=rf.DesignRequirements(
            spec=spec.model_copy(
                update={
                    "f_min_hz": 2.1e9,
                    "f_max_hz": 2.3e9,
                    "rbw_hz": 1e3,
                    "rtbw_hz": 10e6,
                    "target_mds_dbm": -125.0,
                    "sfdr3_db": 103.0,
                    "temp_min_c": 25.0,
                    "temp_nom_c": 25.0,
                    "temp_max_c": 25.0,
                }
            ),
            enabled_targets=["MDS", "SFDR3"],
            target_temp_scopes_c={"MDS": (25.0, 25.0), "SFDR3": (25.0, 25.0)},
        ),
        scenario=rf.EvaluationScenario(
            freqs_hz=grid.tolist(),
            grid_mode="fixed",
            f_min_hz=2.1e9,
            f_max_hz=2.3e9,
            rbw_hz=1e3,
            rtbw_hz=10e6,
            snr_min_db=10.0,
            temp_c=25.0,
            max_blocker_dbm=-30.0,
        ),
    )


def test_resolved_identity_perturbation_and_view_cache() -> None:
    """Every physics/scenario/coherence perturbation alters full_evaluation_id; view-only edits do not."""
    doc = _base_doc()
    rec0 = rf.evaluate_design(doc)

    # View-only edit preserves full_evaluation_id
    doc_view = doc.model_copy(
        update={"reference_view": rf.ReferenceViewSelection(freq_idx=3, active_tab="budget")}
    )
    rec_view = rf.evaluate_design(doc_view)
    assert rec_view.full_evaluation_id == rec0.full_evaluation_id

    # Scenario/coherence perturbations alter full_evaluation_id
    for label, mod_doc in (
        ("rbw", doc.model_copy(update={"scenario": doc.scenario.model_copy(update={"rbw_hz": 2e3})})),
        ("rtbw", doc.model_copy(update={"scenario": doc.scenario.model_copy(update={"rtbw_hz": 20e6})})),
        ("temp", doc.model_copy(update={"scenario": doc.scenario.model_copy(update={"temp_c": 85.0})})),
        ("skew", doc.model_copy(update={"coherence": doc.coherence.model_copy(update={"per_channel_clock_skew_ps": [0.0, 20.0]})})),
        ("delay", doc.model_copy(update={"coherence": doc.coherence.model_copy(update={"per_channel_rf_delay_s": [0.0, 2e-9]})})),
    ):
        rec_m = rf.evaluate_design(mod_doc)
        assert rec_m.full_evaluation_id != rec0.full_evaluation_id, f"{label} did not change identity"

    # Stale precomputed record rejected
    with pytest.raises(ValueError, match="stale"):
        rf.verify_precomputed_record(
            rec0,
            doc.model_copy(update={"scenario": doc.scenario.model_copy(update={"rbw_hz": 2e3})}),
        )


def test_requirement_scope_sampled_coverage_and_corners() -> None:
    """Out-of-band failing point doesn't alter verdict; missing NF knot flags partial; corner filtering works."""
    doc = _base_doc()
    lna_knot = rf.LNA(
        id="lna1",
        fidelity=rf.Fidelity.EVB_MEASURED,
        gain_db=18.0,
        nf_vs_freq_hz=[(2.1e9, 1.5), (2.2e9, 20.0), (2.3e9, 1.5)],
        nf_table_source_condition="custom",
        vswr_in=1.0,
        vswr_out=1.0,
        iip3_dbm=15.0,
    )
    chain_knot = rf.Chain(
        name="knot_chain",
        antenna=rf.Antenna(id="ant", vswr=1.0),
        stages=[lna_knot],
        adc=doc.chain.adc,
    )

    # 1. Endpoints-only fixed grid omits 2.2 GHz knot -> incomplete sampled-band coverage
    endpoints_doc = doc.model_copy(
        update={
            "chain": chain_knot,
            "scenario": doc.scenario.model_copy(update={"freqs_hz": [2.1e9, 2.3e9], "grid_mode": "fixed"}),
        }
    )
    rec_ep = rf.evaluate_design(endpoints_doc)
    mds_ep = next(r for r in rec_ep.target_rows if r.metric == "MDS")
    assert mds_ep.status == rf.ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE
    assert 2.2e9 in mds_ep.missing_check_points_hz

    # 2. Adaptive/resolved grid includes 2.2 GHz knot -> FAIL at 2.2 GHz against -130 dBm
    tight_reqs = doc.requirements.model_copy(
        update={"spec": doc.requirements.spec.model_copy(update={"target_mds_dbm": -130.0})}
    )
    resolved_doc = doc.model_copy(
        update={
            "chain": chain_knot,
            "requirements": tight_reqs,
            "scenario": doc.scenario.model_copy(update={"freqs_hz": [2.1e9, 2.3e9], "grid_mode": "adaptive"}),
        }
    )
    rec_res = rf.evaluate_design(resolved_doc)
    mds_res = next(r for r in rec_res.target_rows if r.metric == "MDS")
    assert mds_res.status == rf.ComplianceStatus.FAIL
    assert mds_res.limiting_freq_hz == pytest.approx(2.2e9)

    # 3. Out-of-band 2.0 GHz failing point does not change 2.1-2.3 GHz sensitivity verdict
    lna = next(s for s in doc.chain.stages if s.id == "lna1")
    lna_oob = lna.model_copy(
        update={
            "fidelity": rf.Fidelity.EVB_MEASURED,
            "nf_vs_freq_hz": [(2.0e9, 25.0), (2.1e9, 1.5), (2.3e9, 1.5)],
        }
    )
    chain_oob = rf.replace_stage(doc.chain, "lna1", lna_oob)
    grid_with_oob = np.array([2.0e9, 2.1e9, 2.2e9, 2.3e9])
    comp_with_oob = rf.evaluate_compliance(
        chain_oob,
        grid_with_oob,
        spec=doc.requirements.spec,
        enabled_targets={"MDS"},
        enforce_spec_conditions=True,
    )
    comp_inband = rf.evaluate_compliance(
        chain_oob,
        grid_with_oob[1:],
        spec=doc.requirements.spec,
        enabled_targets={"MDS"},
        enforce_spec_conditions=True,
    )
    assert comp_with_oob.row_by_metric("MDS").nominal_value == pytest.approx(
        comp_inband.row_by_metric("MDS").nominal_value
    )
    assert comp_with_oob.row_by_metric("MDS").status == comp_inband.row_by_metric("MDS").status

    # 4. Multi-corner run with 25 C nominal target uses 25 C slice (not +85 C)
    lna_hot = lna.model_copy(update={"nf_db": 1.5, "nf_tempco_db_per_c": 6.5 / 60.0})
    chain_hot = rf.replace_stage(doc.chain, "lna1", lna_hot)
    multi_doc = doc.model_copy(
        update={
            "chain": chain_hot,
            "scenario": doc.scenario.model_copy(update={"temp_corners_c": (-40.0, 25.0, 85.0)}),
        }
    )
    rec_multi = rf.evaluate_design(multi_doc)
    mds_nom = next(r for r in rec_multi.target_rows if r.metric == "MDS")
    assert mds_nom.limiting_temp_c == pytest.approx(25.0)

    # 5. 2 ns RF delay vs 3 deg limit at 5 MHz (condition mismatch) and 10 MHz (FAIL)
    coh_delay = rf.CoherenceSetup(n_antennas=2, n_channels=2, per_channel_rf_delay_s=[0.0, 2e-9])
    delay_5m = doc.model_copy(
        update={
            "coherence": coh_delay,
            "requirements": doc.requirements.model_copy(
                update={"enabled_targets": ["RF_DELAY_PHASE"], "max_rf_delay_phase_deg": 3.0, "rf_delay_rtbw_hz": 10e6}
            ),
            "scenario": doc.scenario.model_copy(update={"rtbw_hz": 5e6}),
        }
    )
    rec_5m = rf.evaluate_design(delay_5m)
    rf_5m = next(r for r in rec_5m.target_rows if r.metric == "RF_DELAY_PHASE")
    assert rf_5m.nominal_value == pytest.approx(1.8)
    assert rf_5m.status == rf.ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH

    delay_10m = delay_5m.model_copy(update={"scenario": delay_5m.scenario.model_copy(update={"rtbw_hz": 10e6})})
    rec_10m = rf.evaluate_design(delay_10m)
    rf_10m = next(r for r in rec_10m.target_rows if r.metric == "RF_DELAY_PHASE")
    assert rf_10m.nominal_value == pytest.approx(3.6)
    assert rf_10m.status == rf.ComplianceStatus.FAIL


def test_missing_iip3_evidence_blocks_sfdr3_pass_while_keeping_gain_nf() -> None:
    """Omitting LNA or passive mixer IIP3 prevents SFDR3 PASS while preserving G_T and NF."""
    doc = _base_doc()
    insp = inspect_s2p(Path("src/corede/parts/cots/lna_wb_2_18g.s2p"), is_passive=False)
    lna_no_i3 = build_cots_node_from_s2p(insp, node_id="lna1", nf_db=1.4, iip3_dbm=None)
    doc_no_i3 = doc.model_copy(
        update={
            "chain": rf.replace_stage(doc.chain, "lna1", lna_no_i3),
            "requirements": doc.requirements.model_copy(update={"enabled_targets": ["G_T", "MDS", "SFDR3"]}),
        }
    )
    rec = rf.evaluate_design(doc_no_i3)
    sfdr_row = next(r for r in rec.target_rows if r.metric == "SFDR3")
    assert sfdr_row.status != rf.ComplianceStatus.PASS
    assert "lna1" in sfdr_row.affected_stages
    assert rec.metrics["G_T"].evidence_qualification == "supported"

    # Passive mixer IIP3 omission on single-superhet starter
    chain_sh, _, _ = get_presets()["Single-Superhet (L/S-Band)"]
    mix = next(s for s in chain_sh.stages if isinstance(s, rf.Mixer))
    chain_sh_no_i3 = rf.replace_stage(chain_sh, mix.id, mix.model_copy(update={"iip3_dbm": None}))
    casc_sh = rf.evaluate_cascade(chain_sh_no_i3, np.linspace(2.1e9, 2.3e9, 5))
    assert mix.id in casc_sh.iip3_missing_stages

    # Guided sweep with 0 vs 1 enabled target
    sw = rf.sweep(
        doc_no_i3.chain,
        ("dsa1", "attenuation_db"),
        [0.0, 5.0],
        np.linspace(2.1e9, 2.3e9, 3),
        spec=doc_no_i3.requirements.spec,
    )
    f_zero = sweep_point_findings(sw, (0,), spec=doc_no_i3.requirements.spec, budget=None, enabled_targets=set())
    assert not any("SFDR" in f.name for f in f_zero)
    f_sfdr = sweep_point_findings(
        sw,
        (0,),
        spec=doc_no_i3.requirements.spec,
        budget=None,
        enabled_targets={"SFDR3"},
        iip3_missing_stages=[lna_no_i3.id],
    )
    assert any("missing IIP3" in f.name and not f.passed for f in f_sfdr)


def test_noise_parameter_truncation_and_bench_nf_applicability(tmp_path: Path) -> None:
    """Truncated noise block qualifies NF/MDS (including superhet image); bench NF tracks source condition."""
    # Truncate noise block at 4 GHz on scratch copy of lna_v2_full_noise.s2p
    orig_lines = Path("tests/fixtures/lna_v2_full_noise.s2p").read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    in_noise = False
    for line in orig_lines:
        if line.strip().lower().startswith("[noise data]"):
            in_noise = True
            out_lines.append(line)
            continue
        if in_noise and line.strip() and not line.strip().startswith(("!", "#", "[")):
            f_val = float(line.split()[0])
            if f_val > 4.0:
                continue
        out_lines.append(line)
    trunc_s2p = tmp_path / "trunc_noise.s2p"
    trunc_s2p.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    lna_trunc = rf.LNA(id="lna_t", fidelity=rf.Fidelity.SPARAM, s2p_path=trunc_s2p, iip3_dbm=15.0)
    # Direct-RF at 5-6 GHz: network data covers, noise block stops at 4 GHz
    ch_drf = rf.Chain(name="drf_trunc", stages=[lna_trunc])
    casc_drf = rf.evaluate_cascade(ch_drf, np.array([5.0e9, 6.0e9]), temp_c=25.0)
    assert any(w.code == "OOB_NOISE_PARAM_EXTRAPOLATED" for w in casc_drf.warnings)
    assert np.all(casc_drf.noise_extrapolated_mask)
    assert not np.any(casc_drf.gain_extrapolated_mask)

    # Superhet with high-side 3.4 GHz LO and 2.1-2.3 GHz signal -> image RF 4.5-4.7 GHz > 4 GHz
    mix = rf.GenericMixer("m1", lo_freq_hz=3.4e9, lo_side="high", r_irm_db=20.0)
    ch_sh = rf.Chain(name="sh_trunc", stages=[lna_trunc, mix])
    casc_sh = rf.evaluate_cascade(ch_sh, np.array([2.1e9, 2.3e9]), temp_c=25.0)
    assert any(w.code == "OOB_NOISE_PARAM_EXTRAPOLATED" for w in casc_sh.warnings)
    assert np.all(casc_sh.noise_extrapolated_mask)

    # Bench NF table with matched 50-Ohm source under VSWR=2 antenna vs unknown condition
    lna_bench = rf.LNA(
        id="lna_b",
        fidelity=rf.Fidelity.EVB_MEASURED,
        gain_db=15.0,
        nf_vs_freq_hz=[(1e9, 2.0), (3e9, 2.0)],
        nf_table_source_condition="matched_50ohm",
    )
    ch_matched = rf.Chain(name="m", antenna=rf.Antenna(id="ant", vswr=1.0), stages=[lna_bench])
    ch_vswr2 = rf.Chain(name="mm", antenna=rf.Antenna(id="ant", vswr=2.0), stages=[lna_bench])
    casc_m = rf.evaluate_cascade(ch_matched, np.array([2.0e9]), temp_c=25.0)
    casc_mm = rf.evaluate_cascade(ch_vswr2, np.array([2.0e9]), temp_c=25.0)
    assert not casc_m.noise_source_unverified_stages
    assert "lna_b" in casc_mm.noise_source_unverified_stages

    lna_unk = lna_bench.model_copy(update={"nf_table_source_condition": "unknown"})
    casc_unk = rf.evaluate_cascade(rf.Chain(name="unk", stages=[lna_unk]), np.array([2.0e9]), temp_c=25.0)
    assert "lna_b" in casc_unk.noise_source_unverified_stages


def test_coherence_controls_adc_endpoint_and_corners() -> None:
    """Clock skew 0 vs 20 ps, thermal cold-corner win, missing ADC endpoint, and unequal channel_chains."""
    doc = _base_doc()
    f_wide = np.linspace(1.0e9, 2.5e9, 7)
    arr0 = doc.coherence.model_copy(update={"per_channel_clock_skew_ps": [0.0, 0.0]}).to_channel_array(doc.chain)
    arr20 = doc.coherence.model_copy(update={"per_channel_clock_skew_ps": [0.0, 20.0]}).to_channel_array(doc.chain)
    coh0 = rf.evaluate_coherence(arr0, f_wide, temp_c=25.0)
    coh20 = rf.evaluate_coherence(arr20, f_wide, temp_c=25.0)
    np.testing.assert_allclose(coh0.clock_skew_phase_deg, 0.0)
    np.testing.assert_allclose(coh20.clock_skew_phase_deg, [7.2, 9.0, 10.8, 12.6, 14.4, 16.2, 18.0])
    assert coh0.eval_identity.full_fingerprint != coh20.eval_identity.full_fingerprint

    # Thermal skew 1 ps/C across -40, 25, 85 C -> cold corner -40 C gives largest skew (53.82 deg @ 2.3 GHz)
    arr_tc = doc.coherence.model_copy(update={"clock_skew_tempco_ps_per_c": 1.0}).to_channel_array(doc.chain)
    coh_worst = rf.evaluate_coherence(
        arr_tc,
        [2.3e9],
        conservatism=rf.ConservatismConfig.worst_case_revA(),
    )
    assert coh_worst.evaluated_temp_corners_c == (-40.0, 25.0, 85.0)
    assert float(coh_worst.worst_corner_temp_c["clock_skew"][0]) == pytest.approx(-40.0)
    assert float(coh_worst.clock_skew_phase_deg[0]) == pytest.approx(360.0 * 2.3e9 * 65e-12)

    # Missing ADC endpoint keeps analog coherence available and marks clock skew & headroom unavailable
    doc_no_adc = doc.model_copy(update={"chain": doc.chain.model_copy(update={"adc": None})})
    rec_no_adc = rf.evaluate_design(doc_no_adc)
    assert rec_no_adc.metrics["CLOCK_SKEW_PHASE"].unavailable_reason is not None
    assert rec_no_adc.metrics["ADC_CLIPPING_HEADROOM"].unavailable_reason is not None
    assert rec_no_adc.metrics["RF_DELAY_PHASE"].values[0] is not None

    # Unequal channel_chains rejected
    lossy = rf.insert_stage(doc.chain, doc.chain.stages[0].id, rf.GenericDSA("pad_unequal", attenuation_db=10.0))
    bad_arr = arr0.model_copy(update={"channel_chains": [doc.chain, lossy]})
    with pytest.raises(ValueError, match="unequal physical topology"):
        rf.evaluate_coherence(bad_arr, [2.1e9])


def test_adc_headroom_200ohm_physics_and_invalid_grid() -> None:
    """Verify exact 200-Ohm load voltage conversion vs 50-Ohm reference and invalid-point propagation."""
    pad = rf.GenericDSA("pad3", attenuation_db=3.0, min_loss_db=0.0, vswr=1.0)
    v_pk_50 = 4.0 * math.sqrt(50.0 * 1.380649e-23 * 290.0 * 5.0e9 * (math.pi / 2.0) * 0.5)  # approx scale
    # Use 200 Ohm load on 50 Ohm wave reference: Gamma_L = (200-50)/(200+50) = 0.6 -> delivered factor 0.64, K_V2/P = 200
    adc_200 = rf.ADC(
        id="adc200",
        fs_hz=1e9,
        v_fs_pp_v=2.0 * 1.5 * 50.0 * 1e-4,  # small enough to separate 50 vs 200 Ohm sign
        z_in_diff_ohm=50.0,
        r_in_diff_ohm=200.0,
        c_in_diff_f=0.0,
        f_adc_bw_hz=5e9,
        bw_order=2,
        noise_crest_sigma=4.0,
        sigma_t_int_s=0.0,
    )
    ch_200 = rf.Chain(name="pad200", stages=[pad], adc=adc_200)
    res_200 = rf.evaluate_adc_interface(ch_200, np.array([1.0e9]), temp_c=16.85, n_if_grid=512)
    assert res_200.headroom_available is True

    # Independent analytical noise voltage check on the exact grid
    f_g = res_200.noise_grid_hz
    h_bw = 1.0 / (1.0 + (f_g / 5e9) ** 4)
    # 50->200 Ohm delivery factor 1 - |0.6|^2 = 0.64, K_V2/P = 200 Ohm
    v_rms_expected = math.sqrt(float(np.trapezoid(200.0 * (1.380649e-23 * 290.0 * 0.64 * h_bw), f_g)))
    assert res_200.v_rms_noise_v == pytest.approx(v_rms_expected, rel=1e-4)

    # Set v_fs_pp_v = 2 * 1.5 * (4 * v_rms_wrong_50) -> 50-Ohm ref would give +3.52 dB, 200-Ohm gives negative!
    v_rms_wrong_50 = math.sqrt(float(np.trapezoid(50.0 * (1.380649e-23 * 290.0 * 0.64 * h_bw), f_g)))
    adc_sign = adc_200.model_copy(update={"v_fs_pp_v": 2.0 * 1.5 * 4.0 * v_rms_wrong_50})
    res_sign = rf.evaluate_adc_interface(rf.Chain(name="sign", stages=[pad], adc=adc_sign), np.array([1.0e9]), temp_c=16.85, n_if_grid=512)
    assert res_sign.clipping_margin_hard_db < 0.0

    # Oscillating point on wideband noise grid (valid tuned grid) makes headroom unavailable
    f_osc = np.array([1.0e9, 2.0e9, 3.0e9, 4.0e9, 5.0e9])
    s_osc = np.zeros((5, 2, 2), dtype=np.complex128)
    s_osc[:, 1, 0] = 2.0
    s_osc[:, 0, 1] = 0.01
    s_osc[3:, 1, 1] = 1.2  # |S22| >= 1 above 3.5 GHz -> oscillation on wideband grid, valid at 1-2 GHz
    lna_osc = rf.LNA(id="lna_osc", fidelity=rf.Fidelity.SPARAM, s_params=rf.InlineSParams(freqs_hz=f_osc, s=s_osc))
    ch_osc = rf.Chain(name="osc_wb", stages=[lna_osc], adc=adc_200)
    res_osc = rf.evaluate_adc_interface(ch_osc, np.array([1.5e9]), temp_c=25.0)
    assert res_osc.headroom_available is False
    assert math.isnan(res_osc.clipping_margin_hard_db)
    assert res_osc.headroom_unavailable_reason is not None


def test_analytical_unqualified_pass_vs_estimated_qualification() -> None:
    """Analytical 3 dB pad at 290 K achieves unqualified PASS; estimated starters are assumption-qualified."""
    pad = rf.GenericDSA("pad3", attenuation_db=3.0, min_loss_db=0.0, vswr=1.0).model_copy(
        update={
            "fidelity": rf.Fidelity.DATASHEET,
            "param_provenance": {
                "s_params": rf.ParameterProvenance(source="analytical"),
                "nf": rf.ParameterProvenance(source="analytical"),
            },
        }
    )
    ch_pad = rf.Chain(name="analytical_pad", stages=[pad], rbw_hz=1e3, rtbw_hz=10e6, snr_min_db=10.0)
    spec_pad = rf.RequirementSpec(
        name="pad_spec",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        target_mds_dbm=-130.0,
        ref_snr_db=10.0,
        temp_min_c=16.85,
        temp_nom_c=16.85,
        temp_max_c=16.85,
    )
    doc_pad = rf.DesignDocument(
        name="Analytical 3dB Pad",
        chain=ch_pad,
        requirements=rf.DesignRequirements(
            spec=spec_pad,
            enabled_targets=["MDS"],
            target_temp_scopes_c={"MDS": (16.85, 16.85)},
        ),
        scenario=rf.EvaluationScenario(
            freqs_hz=np.linspace(2.1e9, 2.3e9, 5).tolist(),
            grid_mode="fixed",
            f_min_hz=2.1e9,
            f_max_hz=2.3e9,
            rbw_hz=1e3,
            rtbw_hz=10e6,
            snr_min_db=10.0,
            temp_c=16.85,
        ),
    )
    rec_pad = rf.evaluate_design(doc_pad)
    mds_row = next(r for r in rec_pad.target_rows if r.metric == "MDS")
    assert mds_row.nominal_value == pytest.approx(-130.98, abs=0.02)
    assert mds_row.status == rf.ComplianceStatus.PASS
    assert mds_row.evidence_qualification == "supported"

    # Estimated starter (matched path) must carry assumption qualification
    est_lna = rf.GenericLNA("lna_est", gain_db=20.0, nf_db=2.0, iip3_dbm=12.0, vswr_in=1.0, vswr_out=1.0)
    doc_est = doc_pad.model_copy(
        update={
            "name": "Estimated LNA",
            "chain": rf.Chain(name="est", stages=[est_lna], rbw_hz=1e3, rtbw_hz=10e6, snr_min_db=10.0),
            "requirements": doc_pad.requirements.model_copy(
                update={"target_temp_scopes_c": {"MDS": (25.0, 25.0)}}
            ),
            "scenario": doc_pad.scenario.model_copy(update={"temp_c": 25.0}),
        }
    )
    rec_est = rf.evaluate_design(doc_est)
    mds_est = next(r for r in rec_est.target_rows if r.metric == "MDS")
    assert mds_est.evidence_qualification == "assumption_qualified"
    assert mds_est.status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED


def test_adc_headroom_evidence_corners_superhet_and_invalid_stimulus() -> None:
    """Narrow NF table qualifies headroom, multi-corner picks +85C over -40C, superhet grid changes ID, invalid CW fails."""
    doc = _base_doc()
    lna_narrow = rf.LNA(
        id="lna1",
        fidelity=rf.Fidelity.EVB_MEASURED,
        gain_db=18.0,
        nf_vs_freq_hz=[(2.1e9, 2.0), (2.3e9, 2.0)],
        nf_table_source_condition="custom",
        vswr_in=1.0,
        vswr_out=1.0,
        iip3_dbm=15.0,
    )
    lna_wide = lna_narrow.model_copy(update={"nf_vs_freq_hz": [(1e6, 2.0), (5.0e9, 2.0)]})
    adc = doc.chain.adc.model_copy(update={"f_adc_bw_hz": 4.0e9})
    ch_n = rf.Chain(name="n", antenna=rf.Antenna(id="ant", vswr=1.0), stages=[lna_narrow], adc=adc)
    ch_w = rf.Chain(name="w", antenna=rf.Antenna(id="ant", vswr=1.0), stages=[lna_wide], adc=adc)

    hr_n = rf.evaluate_adc_interface(ch_n, np.array([2.2e9]), cw_blockers=[(2.2e9, -30.0)], temp_c=25.0)
    hr_w = rf.evaluate_adc_interface(ch_w, np.array([2.2e9]), cw_blockers=[(2.2e9, -30.0)], temp_c=25.0)
    assert hr_n.wideband_noise_evidence_status != "IN_COVERAGE"
    assert "lna1" in hr_n.affected_stages
    assert hr_w.wideband_noise_evidence_status == "IN_COVERAGE"

    # Multi-corner headroom: negative gain_tempco & positive nf_tempco -> +85 C has higher noise / worse margin than -40 C
    lna_drift = lna_wide.model_copy(update={"gain_tempco_db_per_c": -0.02, "nf_tempco_db_per_c": 0.08})
    ch_drift = rf.Chain(name="drift", antenna=rf.Antenna(id="ant", vswr=1.0), stages=[lna_drift], adc=adc)
    per_c, worst_hr, worst_tc = rf.evaluate_adc_headroom_corners(
        ch_drift,
        np.array([2.2e9]),
        temp_corners_c=(-40.0, 25.0, 85.0),
        cw_blockers=[],
    )
    assert worst_tc == pytest.approx(85.0)
    assert worst_hr.clipping_margin_hard_db <= per_c[-40.0].clipping_margin_hard_db

    # Superhet RF tuning-grid change alters headroom identity and matches explicit call
    ch_sh, _, _ = get_presets()["Single-Superhet (L/S-Band)"]
    g1 = np.linspace(2.1e9, 2.3e9, 3)
    g2 = np.linspace(2.1e9, 2.3e9, 5)
    hr_sh1 = rf.evaluate_adc_interface(ch_sh, g1, cw_blockers=[(2.2e9, -30.0)], temp_c=25.0)
    hr_sh2 = rf.evaluate_adc_interface(ch_sh, g2, cw_blockers=[(2.2e9, -30.0)], temp_c=25.0)
    assert hr_sh1.eval_identity.full_fingerprint != hr_sh2.eval_identity.full_fingerprint

    # Invalid CW stimulus point makes headroom unavailable while cascade remains valid
    hr_bad_cw = rf.evaluate_adc_interface(ch_w, np.array([2.2e9]), cw_blockers=[(-100.0, -30.0)], temp_c=25.0)
    assert hr_bad_cw.headroom_available is False
    assert math.isnan(hr_bad_cw.clipping_margin_hard_db)


def test_role_based_iip3_and_guided_array_scope() -> None:
    """Passive filter keeps passive_thermal NF; bypassed LNA & linear pad need no IIP3; 5-el/2-ch is out of guided scope."""
    flt = rf.ButterworthFilter("flt1", f_low_hz=2.0e9, f_high_hz=2.4e9, insertion_loss_db=1.5).model_copy(
        update={"nf_vs_freq_hz": [(2.0e9, 9.0), (2.4e9, 9.0)]}
    )
    pad = rf.GenericDSA("pad1", attenuation_db=3.0)
    lna_byp = rf.GenericLNA("lna_byp", gain_db=15.0, iip3_dbm=None).model_copy(update={"bypassed": True})
    bank = rf.GenericSwitchedBank(
        "bank1",
        branches=[rf.FilterBranch(branch_id="b1", f_low_hz=2.0e9, f_high_hz=2.4e9, stages=[rf.GenericLNA("lna_in_bank", iip3_dbm=None)])],
    )
    ch = rf.Chain(name="roles", stages=[flt, pad, lna_byp, bank])
    casc = rf.evaluate_cascade(ch, np.array([2.2e9]), temp_c=25.0)
    assert casc.nf_source_by_stage["flt1"] == "passive_thermal"
    assert "pad1" not in casc.iip3_missing_stages
    assert "lna_byp" not in casc.iip3_missing_stages
    assert "bank1" in casc.iip3_missing_stages

    # 5-element / 2-channel array: guided flags out of scope; legacy reports time_multiplexed
    doc = _base_doc()
    doc_mux = doc.model_copy(update={"coherence": doc.coherence.model_copy(update={"n_antennas": 5, "n_channels": 2})})
    rec_guided = rf.evaluate_design(doc_mux, mode="guided")
    rec_legacy = rf.evaluate_design(doc_mux, mode="legacy")
    assert rec_guided.array_summary.in_guided_scope is False
    assert any(w.code == "GUIDED_ARRAY_OUT_OF_SCOPE" for w in rec_guided.warnings)
    assert rec_legacy.array_summary.array_mode == "time_multiplexed"
