"""HYPERION-32 Principal RF Engineer High-Stress Test Suite & Artifact Builder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import corede.engine  # noqa: F401
from corede.engine import (
    ADC,
    AGCState,
    Antenna,
    AuditSettings,
    BandSpec,
    BlankingState,
    BlockerProfile,
    ButterworthFilter,
    CalTree,
    Chain,
    ChannelArray,
    CoaxCable,
    CoherenceSetup,
    ConservatismConfig,
    CWBlocker,
    DecisionNote,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    Fidelity,
    FilterBranch,
    GenericBalun,
    GenericBiasTee,
    GenericCoupler,
    GenericDivider,
    GenericDSA,
    GenericLimiter,
    GenericLNA,
    GenericLO,
    GenericLOBuffer,
    GenericMixer,
    GenericMultiplier,
    GenericSplitter,
    GenericSurgeArrestor,
    GenericSwitch,
    GenericSwitchedBank,
    LOBranch,
    LOTree,
    ParameterProvenance,
    RequirementSpec,
    SupplyRail,
    SweptChirpBlocker,
    SwitchedNotchState,
    TwoToneBlockerPair,
    WidebandBarrageBlocker,
    analyze_spurs,
    apply_evb_overlays,
    check_masthead_feasibility,
    compare_as_evaluated,
    compare_common_scenario_with_details,
    compute_budget,
    compute_supply_rail_rollup,
    deembed_2x_thru_audited,
    diff_before_after_evb,
    evaluate_agc_sweep,
    evaluate_coherence,
    evaluate_cosite,
    evaluate_design_with_details,
    evaluate_lo_tree,
    evaluate_lpi_audit,
    evaluate_scan_budget,
    evaluate_tdoa_budget,
    export_comparison_csv,
    export_comparison_json,
    level_chain_gain,
    load_cots_yaml,
    replace_stage,
    resolve_mc_spec_limits,
    run_monte_carlo,
    run_oat_tornado,
    save_design_document,
    suggest_architectures,
    sweep,
    sweep_2d,
    sweep_aoa_vs_snr,
    sweep_if_plan,
    sweep_pll_loop_bw,
    synthesize_gain_distribution,
)
from corede.engine.stage_evidence import apply_bench_nf_update, apply_s2p_same_part, parse_nf_table_csv_bytes

ARTIFACTS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = ARTIFACTS_DIR / "fixtures"
WORKSPACE_DIR = ARTIFACTS_DIR / "workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

REPO_ROOT = ARTIFACTS_DIR.parents[2]
COTS_DIR = REPO_ROOT / "src" / "corede" / "parts" / "cots"
EVB_DIR = REPO_ROOT / "src" / "corede" / "parts" / "evb"
TEST_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"

SUMMARY: dict[str, Any] = {}


def _rails_lna(v: float = 5.0, ma: float = 110.0, max_ma: float = 200.0) -> list[SupplyRail]:
    return [SupplyRail(rail_name="VDD_5V_RF", voltage_v=v, current_ma=ma, regulator_efficiency=0.88, max_current_ma=max_ma)]


def _rails_adc(ma_1v8: float = 950.0, ma_1v0: float = 1200.0) -> list[SupplyRail]:
    return [
        SupplyRail(rail_name="AVDD_1V8", voltage_v=1.8, current_ma=ma_1v8, regulator_efficiency=0.85, max_current_ma=1400.0),
        SupplyRail(rail_name="DVDD_1V0", voltage_v=1.0, current_ma=ma_1v0, regulator_efficiency=0.85, max_current_ma=1800.0),
    ]


def _make_fullspan_spec() -> RequirementSpec:
    return RequirementSpec(
        name="HYPERION-32 Full-Span",
        f_min_hz=2.0e6,
        f_max_hz=26.5e9,
        rtbw_hz=2.0e9,
        rbw_hz=200.0,
        target_mds_dbm=-135.0,
        target_field_uv_m=2.0,
        ref_snr_db=10.0,
        sfdr3_db=82.0,
        sfdr2_db=70.0,
        fixed_spur_sfdr_db=75.0,
        image_rejection_db=75.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        max_dc_power_w=7.5,
        pulse_width_s=20e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=1,
        target_elint_mds_dbm=-78.0,
    )


def run_phase1_probe() -> None:
    """1B. Full-Span Probe (2 MHz - 26.5 GHz), top-down budget, masthead feasibility."""
    spec = _make_fullspan_spec()
    ant = Antenna(id="ant_wb", name="Shipboard Ultra-WB", vswr=2.3, gain_type="ieee", gain_db=2.0, t_ant_mode="urban")
    adc = ADC(
        id="adc_wb",
        name="10.24 GSPS 12b ADC",
        fs_hz=10.24e9,
        v_fs_pp_v=1.8,
        z_in_diff_ohm=100.0,
        nsd_dbfs_hz=-153.0,
        enob=10.2,
        f_adc_bw_hz=9.0e9,
        sfdr_db=75.0,
        dc_power_w=3.2,
    )
    bands = [
        BandSpec(band_id="band_a_hf_vhf_uhf", f_low_hz=2e6, f_high_hz=500e6, max_blocker_dbm=-5.0, target_field_uv_m=2.0, n_points=11),
        BandSpec(band_id="band_b_lsc", f_low_hz=500e6, f_high_hz=6.0e9, max_blocker_dbm=-5.0, target_mds_dbm=-135.0, n_points=11),
        BandSpec(band_id="band_c_cxkuk", f_low_hz=6.0e9, f_high_hz=26.5e9, max_blocker_dbm=-5.0, target_mds_dbm=-135.0, n_points=11),
    ]
    budget = compute_budget(spec, bands=bands, antenna=ant, adc=adc, max_blocker_dbm=-5.0)
    arch_sugs = suggest_architectures(spec, antenna=ant, adc=adc, max_blocker_dbm=-5.0)

    feed_stages = [
        GenericSurgeArrestor("sa_mast", insertion_loss_db=0.25, vswr=1.18, f_low_cutoff_hz=1e6),
        CoaxCable(
            "coax25",
            length_m=25.0,
            alpha_skin_db_per_m_sqrt_ghz=0.22,
            alpha_diel_db_per_m_ghz=0.045,
            dc_resistance_ohm_per_m=0.025,
        ),
        GenericBiasTee("bt_mast", insertion_loss_db=0.5, vswr=1.22, f_low_cutoff_hz=5e6, dc_resistance_ohm=0.6),
    ]
    mh_freqs = np.array([2e6, 30e6, 300e6, 500e6, 2e9, 6e9, 18e9, 26.5e9])
    mh_check = check_masthead_feasibility(feed_stages, mh_freqs, max_nf_budget_db=4.5, lna_min_nf_db=1.4, lna_current_a=0.18, supply_v=5.0, min_lna_v=3.3)

    SUMMARY["phase1_probe"] = {
        "bands": {
            bid: {
                "external_noise_limited": b.external_noise_limited,
                "t_ant_min_k": float(np.min(b.t_ant_k)),
                "t_ant_max_k": float(np.max(b.t_ant_k)),
                "max_nf_min_db": float(np.nanmin(b.max_nf_db)) if np.any(np.isfinite(b.max_nf_db)) else None,
                "min_iip3_max_dbm": float(np.nanmax(b.min_iip3_dbm)),
                "g_min_db": [float(np.nanmin(b.g_min_db)), float(np.nanmax(b.g_min_db))] if b.g_min_db is not None else None,
                "g_max_db": [float(np.nanmin(b.g_max_db)), float(np.nanmax(b.g_max_db))] if b.g_max_db is not None else None,
                "required_agc_dr_db": b.required_agc_dr_db,
                "nyquist_collisions_hz": b.nyquist_collisions_hz,
                "elint_b_det_hz": b.elint_b_det_hz,
                "elint_snr_req_db": b.elint_snr_req_db,
                "warnings": [w.code for w in b.warnings],
            }
            for bid, b in budget.bands.items()
        },
        "suggested_architectures": [
            {
                "kind": s.architecture_kind,
                "title": s.title,
                "nyquist_collisions_hz": s.nyquist_collisions_hz,
                "notes": s.applicability_notes,
            }
            for s in arch_sugs
        ],
        "masthead_check": {
            "feed_loss_max_db": mh_check.feed_loss_max_db,
            "coax_dc_drop_v": mh_check.coax_dc_drop_v,
            "biastee_dc_drop_v": mh_check.biastee_dc_drop_v,
            "total_dc_drop_v": mh_check.total_dc_drop_v,
            "masthead_lna_required": mh_check.masthead_lna_required,
            "warnings": [w.code for w in mh_check.warnings],
        },
    }


def _make_16ch_coherence(
    *,
    n_ant: int = 16,
    n_ch: int = 16,
    baseline_m: float = 0.25,
    rf_delay_spread_s: float = 5.0e-12,
    clock_skew_ps: float = 1.5,
    clock_skew_tempco: float = 0.02,
    signal_power_dbm: float = -95.0,
    lo1_tree: LOTree | None = None,
    cal_tree: CalTree | None = None,
) -> CoherenceSetup:
    rf_vec = [0.0] * (n_ch - 1) + [rf_delay_spread_s] if n_ch >= 2 else [rf_delay_spread_s]
    clk_vec = [0.0] * (n_ch - 1) + [clock_skew_ps] if n_ch >= 2 else [clock_skew_ps]
    return CoherenceSetup(
        n_antennas=n_ant,
        n_channels=n_ch,
        baseline_m=baseline_m,
        array_geometry="uca",
        agc_mode="ganged",
        rf_switch_matrix_iso_db=72.0,
        channel_amplitude_disparity_db=0.5,
        per_channel_rf_delay_s=rf_vec,
        per_channel_clock_skew_ps=clk_vec,
        clock_skew_tempco_ps_per_c=clock_skew_tempco,
        lo1_tree=lo1_tree,
        cal_tree=cal_tree,
        dwell_time_s=1e-3,
        mux_switch_time_s=10e-6,
        target_doppler_hz=1500.0,
        tdoa_clock_sync_ns=10.0,
        signal_power_dbm=signal_power_dbm,
        blocker_power_dbm=-5.0,
    )


def build_band_a_docs() -> tuple[DesignDocument, DesignDocument]:
    """Band A (2 - 500 MHz, 100 MHz RTBW): Shelter vs Mast-Head Direct-RF."""
    ant = Antenna(id="ant_a", name="HF/VHF/UHF Active/Discone", vswr=2.2, gain_type="ieee", gain_db=0.0, t_ant_mode="urban")
    adc = ADC(
        id="adc_a",
        name="1.6 GSPS 14-bit Direct-RF ADC",
        fs_hz=1.6e9,
        v_fs_pp_v=2.0,
        z_in_diff_ohm=100.0,
        nsd_dbfs_hz=-156.0,
        enob=11.5,
        sigma_t_int_s=45e-15,
        f_adc_bw_hz=2.0e9,
        sfdr_db=84.0,
        dc_power_w=1.8,
        power_rails=_rails_adc(650.0, 630.0),
    )
    sa = GenericSurgeArrestor("sa1", name="EMP Arrestor", insertion_loss_db=0.2, vswr=1.15, f_low_cutoff_hz=0.5e6)
    coax = CoaxCable("coax25", name="25 m Shipboard Mast Coax", length_m=25.0, alpha_skin_db_per_m_sqrt_ghz=0.22, alpha_diel_db_per_m_ghz=0.045, dc_resistance_ohm_per_m=0.025)
    bt = GenericBiasTee("bt1", name="HF/UHF Bias-Tee", insertion_loss_db=0.4, vswr=1.2, f_low_cutoff_hz=1.0e6, dc_resistance_ohm=0.5)
    lim = GenericLimiter("lim1", name="PIN Limiter", insertion_loss_db=0.5, vswr=1.2, clamping_threshold_dbm=10.0, p_max_cw_dbm=40.0)
    lpf = ButterworthFilter("lpf_a", name="550 MHz Anti-Alias LPF", f_high_hz=550e6, order=7, insertion_loss_db=1.2, vswr=1.25)
    lna1 = GenericLNA("lna1", name="LNA-1 (HF-UHF)", gain_db=16.0, nf_db=1.6, iip3_dbm=22.0, iip2_dbm=52.0, p1db_dbm=8.0, p_max_cw_dbm=22.0, dc_power_w=0.45).model_copy(update={"gain_tempco_db_per_c": -0.012, "nf_tempco_db_per_c": 0.004, "power_rails": _rails_lna(5.0, 90.0)})
    dsa1 = GenericDSA("dsa1", name="AGC DSA-1", attenuation_db=4.0, min_loss_db=0.8, step_db=0.5, max_attenuation_db=31.5, iip3_dbm=52.0)
    lna2 = GenericLNA("lna2", name="ADC Driver Amp", gain_db=16.0, nf_db=2.5, iip3_dbm=28.0, iip2_dbm=55.0, p1db_dbm=18.0, p_max_cw_dbm=25.0, dc_power_w=0.65).model_copy(update={"gain_tempco_db_per_c": -0.01, "nf_tempco_db_per_c": 0.004, "power_rails": _rails_lna(5.0, 130.0)})
    bal = GenericBalun("bal1", name="1:2 ADC Balun", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2)

    shelter_chain = Chain(
        name="Hyperion Band-A Shelter Direct-RF",
        antenna=ant,
        adc=adc,
        stages=[sa, coax, bt, lim, lpf, lna1, dsa1, lna2, bal],
        rbw_hz=200.0,
        rtbw_hz=100e6,
        snr_min_db=10.0,
    )
    masthead_chain = Chain(
        name="Hyperion Band-A MastHead Direct-RF",
        antenna=ant,
        adc=adc,
        stages=[sa, lim, lna1, coax, bt, lpf, dsa1, lna2, bal],
        rbw_hz=200.0,
        rtbw_hz=100e6,
        snr_min_db=10.0,
    )

    spec_a = RequirementSpec(
        name="HYPERION Band-A (2-500 MHz)",
        f_min_hz=2.0e6,
        f_max_hz=500.0e6,
        rtbw_hz=100.0e6,
        rbw_hz=200.0,
        target_mds_dbm=-132.0,
        target_field_uv_m=2.0,
        ref_snr_db=10.0,
        sfdr3_db=82.0,
        sfdr2_db=70.0,
        fixed_spur_sfdr_db=75.0,
        image_rejection_db=75.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        max_dc_power_w=5.0,
    )
    reqs_a = DesignRequirements(
        spec=spec_a,
        enabled_targets=["MDS", "FIELD_SENSITIVITY", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
        target_temp_scopes_c={m: (-40.0, 85.0) for m in ["MDS", "FIELD_SENSITIVITY", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"]},
        max_rf_delay_phase_deg=2.0,
        rf_delay_rtbw_hz=100.0e6,
        min_adc_headroom_db=6.0,
    )
    scen_a = EvaluationScenario(
        f_min_hz=2.0e6,
        f_max_hz=500.0e6,
        grid_mode="adaptive",
        n_points=41,
        rbw_hz=200.0,
        rtbw_hz=100.0e6,
        snr_min_db=10.0,
        temp_c=25.0,
        temp_corners_c=(-40.0, 25.0, 85.0),
        max_blocker_dbm=-5.0,
        conservatism=ConservatismConfig.nominal(),
        blocker_eval_mode="agc_mitigated",
    )
    agc_a = [
        AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
        AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
        AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}),
        AGCState(name="lna_bypass", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
    ]
    coh_a = _make_16ch_coherence(n_ant=16, n_ch=16, baseline_m=1.5, rf_delay_spread_s=20e-12)

    doc_sh = DesignDocument(
        name="Hyperion-BandA-HF-UHF-DirectRF",
        chain=shelter_chain,
        coherence=coh_a,
        requirements=reqs_a,
        scenario=scen_a,
        agc_states=agc_a,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )
    doc_mh = DesignDocument(
        name="Hyperion-BandA-MastHead",
        chain=masthead_chain,
        coherence=coh_a,
        requirements=reqs_a,
        scenario=scen_a,
        agc_states=agc_a,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )
    save_design_document(doc_sh, WORKSPACE_DIR / "Hyperion-BandA-HF-UHF-DirectRF.corede.json")
    save_design_document(doc_mh, WORKSPACE_DIR / "Hyperion-BandA-MastHead.corede.json")
    return doc_sh, doc_mh


def build_band_b_docs() -> tuple[DesignDocument, DesignDocument]:
    """Band B (500 MHz - 6.0 GHz, 1.2 GHz RTBW): Direct-RF 10.24 GSPS vs Tuned-IF Superhet."""
    ant = Antenna(id="ant_b", name="0.5-6 GHz UCA Element", vswr=2.0, gain_type="ieee", gain_db=2.0, t_ant_mode="ieee_290k")
    adc_s1p = TEST_FIXTURES_DIR / "adc_load_rc.s1p"

    adc_drf = ADC(
        id="adc_b_drf",
        name="10.24 GSPS Interleaved Direct-RF ADC",
        fs_hz=10.24e9,
        v_fs_pp_v=1.8,
        z_in_diff_ohm=100.0,
        r_in_diff_ohm=100.0,
        c_in_diff_f=0.18e-12,
        s1p_path=adc_s1p,
        nsd_dbfs_hz=-153.0,
        enob=10.2,
        sigma_t_int_s=40e-15,
        f_adc_bw_hz=8.0e9,
        sfdr_db=76.0,
        n_interleave=4,
        offset_spur_dbfs=-76.0,
        gain_mismatch_db=0.06,
        timing_skew_rms_s=90e-15,
        dither_power_dbfs=-20.0,
        dither_crest_db=6.0,
        dither_band_hz=(2.5e9, 2.6e9),
        dc_power_w=3.3,
        power_rails=_rails_adc(950.0, 1200.0),
    )

    bank_b = GenericSwitchedBank(
        "presel_b",
        name="0.5-6 GHz Sub-Octave Bank",
        branches=[
            FilterBranch(branch_id="b1_0p5_1p1", f_low_hz=0.5e9, f_high_hz=1.1e9, stages=[ButterworthFilter("bpf_b1", f_low_hz=0.48e9, f_high_hz=1.15e9, order=5, insertion_loss_db=1.3)]),
            FilterBranch(branch_id="b2_1p1_2p2", f_low_hz=1.1e9, f_high_hz=2.2e9, stages=[ButterworthFilter("bpf_b2", f_low_hz=1.05e9, f_high_hz=2.3e9, order=5, insertion_loss_db=1.4)]),
            FilterBranch(branch_id="b3_2p2_4p0", f_low_hz=2.2e9, f_high_hz=4.0e9, stages=[ButterworthFilter("bpf_b3", f_low_hz=2.1e9, f_high_hz=4.15e9, order=5, insertion_loss_db=1.5)]),
            FilterBranch(branch_id="b4_4p0_6p0", f_low_hz=4.0e9, f_high_hz=6.0e9, stages=[ButterworthFilter("bpf_b4", f_low_hz=3.9e9, f_high_hz=6.15e9, order=5, insertion_loss_db=1.6)]),
        ],
        switch_loss_db=0.7,
        switch_isolation_db=52.0,
        c_junc_f=0.04e-12,
    )

    lna1_b = GenericLNA("lna1", name="LNA-1 (0.5-6 GHz)", gain_db=18.0, nf_db=1.3, iip3_dbm=18.0, iip2_dbm=46.0, p1db_dbm=5.0, p_max_cw_dbm=20.0, dc_power_w=0.48).model_copy(update={"gain_tempco_db_per_c": -0.014, "nf_tempco_db_per_c": 0.004, "power_rails": _rails_lna(5.0, 96.0)})
    dsa1_b = GenericDSA("dsa1", name="AGC DSA-1", attenuation_db=4.0, min_loss_db=0.8, step_db=0.5, max_attenuation_db=31.5, iip3_dbm=52.0)
    lna2_b = GenericLNA("lna2", name="RF/ADC Driver", gain_db=20.0, nf_db=2.2, iip3_dbm=28.0, iip2_dbm=56.0, p1db_dbm=17.0, p_max_cw_dbm=24.0, dc_power_w=0.80).model_copy(update={"gain_tempco_db_per_c": -0.012, "nf_tempco_db_per_c": 0.004, "power_rails": _rails_lna(5.0, 160.0)})
    bal_b = GenericBalun("bal1", name="1:2 ADC Balun", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2)

    drf_chain = Chain(
        name="Hyperion Band-B Direct-RF",
        antenna=ant,
        adc=adc_drf,
        stages=[
            GenericSurgeArrestor("sa1", insertion_loss_db=0.25, vswr=1.15),
            GenericLimiter("lim1", insertion_loss_db=0.6, clamping_threshold_dbm=10.0, p_max_cw_dbm=40.0),
            bank_b,
            lna1_b,
            dsa1_b,
            lna2_b,
            bal_b,
        ],
        rbw_hz=200.0,
        rtbw_hz=1.2e9,
        snr_min_db=10.0,
    )

    adc_sh = adc_drf.model_copy(
        update={
            "id": "adc_b_if",
            "name": "6.4 GSPS Interleaved IF ADC",
            "fs_hz": 6.4e9,
            "f_adc_bw_hz": 5.0e9,
            "dither_band_hz": (1.5e9, 1.6e9),
            "dc_power_w": 2.6,
        }
    )
    mix_b = GenericMixer(
        "mix1",
        name="RF->IF Mixer (Tuned-IF 3.2 GHz)",
        lo_freq_hz=8.0e9,
        lo_mode="tuned_if",
        if_freq_hz=3.2e9,
        lo_side="high",
        conversion_gain_db=-7.5,
        nf_db=8.0,
        nf_spec_type="ssb",
        r_irm_db=24.0,
        iip3_dbm=24.0,
        iip2_dbm=55.0,
        p1db_dbm=14.0,
        vswr_rf=1.35,
        vswr_if=1.35,
    )
    if_bpf = ButterworthFilter("bpf_if", name="3.2 GHz IF BPF", f_low_hz=2.4e9, f_high_hz=4.0e9, order=5, insertion_loss_db=1.6, vswr=1.25)
    sh_chain = Chain(
        name="Hyperion Band-B Tuned-IF Superhet",
        antenna=ant,
        adc=adc_sh,
        stages=[
            GenericSurgeArrestor("sa1", insertion_loss_db=0.25, vswr=1.15),
            GenericLimiter("lim1", insertion_loss_db=0.6, clamping_threshold_dbm=10.0, p_max_cw_dbm=40.0),
            bank_b,
            lna1_b,
            dsa1_b,
            mix_b,
            if_bpf,
            lna2_b.model_copy(update={"gain_db": 26.0}),
            bal_b,
        ],
        rbw_hz=200.0,
        rtbw_hz=1.2e9,
        snr_min_db=10.0,
    )

    spec_b = RequirementSpec(
        name="HYPERION Band-B (0.5-6.0 GHz)",
        f_min_hz=0.5e9,
        f_max_hz=6.0e9,
        rtbw_hz=1.2e9,
        rbw_hz=200.0,
        target_mds_dbm=-135.0,
        ref_snr_db=10.0,
        sfdr3_db=82.0,
        sfdr2_db=70.0,
        fixed_spur_sfdr_db=75.0,
        image_rejection_db=75.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        max_dc_power_w=7.5,
        pulse_width_s=20e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=1,
        target_elint_mds_dbm=-78.0,
    )
    reqs_b = DesignRequirements(
        spec=spec_b,
        enabled_targets=["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
        target_temp_scopes_c={m: (-40.0, 85.0) for m in ["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"]},
        max_rf_delay_phase_deg=2.0,
        rf_delay_rtbw_hz=1.2e9,
        min_adc_headroom_db=6.0,
    )
    scen_b = EvaluationScenario(
        f_min_hz=0.5e9,
        f_max_hz=6.0e9,
        grid_mode="adaptive",
        n_points=41,
        rbw_hz=200.0,
        rtbw_hz=1.2e9,
        snr_min_db=10.0,
        temp_c=25.0,
        temp_corners_c=(-40.0, 25.0, 85.0),
        max_blocker_dbm=-5.0,
        conservatism=ConservatismConfig.nominal(),
        blocker_eval_mode="agc_mitigated",
        headroom_ref_freq_hz=2.4e9,
    )
    agc_b = [
        AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
        AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
        AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}),
        AGCState(name="lna_bypass", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
    ]
    coh_b = _make_16ch_coherence(n_ant=16, n_ch=16, baseline_m=0.25, rf_delay_spread_s=5.0e-12)

    doc_drf = DesignDocument(
        name="Hyperion-BandB-LSC-DirectRF",
        chain=drf_chain,
        coherence=coh_b,
        requirements=reqs_b,
        scenario=scen_b,
        agc_states=agc_b,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )
    doc_sh = DesignDocument(
        name="Hyperion-BandB-LSC-Superhet",
        chain=sh_chain,
        coherence=coh_b,
        requirements=reqs_b,
        scenario=scen_b,
        agc_states=agc_b,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )
    save_design_document(doc_drf, WORKSPACE_DIR / "Hyperion-BandB-LSC-DirectRF.corede.json")
    save_design_document(doc_sh, WORKSPACE_DIR / "Hyperion-BandB-LSC-Superhet.corede.json")
    return doc_drf, doc_sh


def _make_16way_lo_tree(*, post_divider: bool = False, underdriven: bool = False) -> LOTree:
    lo_src = GenericLO(
        "lo1_src",
        name="Agile Ku/K LO1 PLL",
        freq_hz=12.0e9,
        power_dbm=10.0 if not underdriven else 2.0,
        f_loop_hz=350e3,
        fom_dbc_hz=-230.0,
        vco_pn_1mhz_dbc_hz=-130.0,
        ping_pong_lo=True,
    )
    common = []
    if not post_divider:
        common.append(GenericDivider("lo1_pre_div2", factor=2, gain_db=0.0))
    common.append(GenericMultiplier("lo1_mult3", factor=3, conversion_loss_db=10.0, subharmonic_rejection_dbc=28.0))
    common.append(GenericLOBuffer("lo1_com_buf", gain_db=14.0, p_sat_dbm=20.0))

    branches = []
    for i in range(16):
        br_stages = []
        if not underdriven:
            br_stages.append(GenericLOBuffer(f"lo1_buf_{i+1}", gain_db=14.0, p_sat_dbm=18.0))
        if post_divider:
            br_stages.append(GenericDivider(f"lo1_post_div2_{i+1}", factor=2, gain_db=0.0))
        branches.append(LOBranch(channel_id=f"ch{i+1}", stages=br_stages, path_delay_s=0.1e-9 + i * 1.5e-12))

    return LOTree(
        id="lo1_tree_16ch",
        name="16-Way LO1 Distribution Tree",
        lo_id="lo1",
        source=lo_src,
        common_stages=common,
        splitter=GenericSplitter("lo1_split_16", n_ways=16, excess_loss_db=1.5, port_isolation_db=24.0),
        branches=branches,
        mixer_lo_drive_nom_dbm=13.0,
        lo_underdrive_margin_db=-2.0,
    )


def build_band_c_docs() -> tuple[DesignDocument, DesignDocument, DesignDocument, DesignDocument]:
    """Band C (6.0 - 26.5 GHz, 2.0 GHz RTBW): Single, Dual, Rev2-HW, and 32Ant-16Ch."""
    ant = Antenna(id="ant_c", name="6-26.5 GHz Vivaldi/Spiral", vswr=2.1, gain_type="ieee", gain_db=3.0, t_ant_mode="ieee_290k")
    adc_s1p = TEST_FIXTURES_DIR / "adc_load_rc.s1p"

    adc_single = ADC(
        id="adc_c_single",
        name="10.24 GSPS IF ADC",
        fs_hz=10.24e9,
        v_fs_pp_v=1.8,
        z_in_diff_ohm=100.0,
        r_in_diff_ohm=100.0,
        c_in_diff_f=0.18e-12,
        s1p_path=adc_s1p,
        nsd_dbfs_hz=-153.0,
        enob=10.2,
        sigma_t_int_s=40e-15,
        f_adc_bw_hz=8.0e9,
        sfdr_db=76.0,
        n_interleave=4,
        offset_spur_dbfs=-76.0,
        gain_mismatch_db=0.06,
        timing_skew_rms_s=90e-15,
        dc_power_w=3.2,
        power_rails=_rails_adc(950.0, 1150.0),
    )
    adc_dual = adc_single.model_copy(
        update={
            "id": "adc_c_dual",
            "name": "6.4 GSPS IF2 ADC",
            "fs_hz": 6.4e9,
            "f_adc_bw_hz": 5.0e9,
            "dc_power_w": 2.6,
            "power_rails": _rails_adc(750.0, 950.0),
        }
    )

    bank_c = GenericSwitchedBank(
        "presel_c",
        name="6-26.5 GHz Sub-Octave Bank",
        branches=[
            FilterBranch(branch_id="c1_6_9p5", f_low_hz=6.0e9, f_high_hz=9.5e9, stages=[ButterworthFilter("bpf_c1", f_low_hz=5.8e9, f_high_hz=9.7e9, order=5, insertion_loss_db=1.6)]),
            FilterBranch(branch_id="c2_9p5_14p5", f_low_hz=9.5e9, f_high_hz=14.5e9, stages=[ButterworthFilter("bpf_c2", f_low_hz=9.2e9, f_high_hz=14.8e9, order=5, insertion_loss_db=1.8)]),
            FilterBranch(branch_id="c3_14p5_20", f_low_hz=14.5e9, f_high_hz=20.0e9, stages=[ButterworthFilter("bpf_c3", f_low_hz=14.1e9, f_high_hz=20.4e9, order=5, insertion_loss_db=2.0)]),
            FilterBranch(branch_id="c4_20_26p5", f_low_hz=20.0e9, f_high_hz=26.5e9, stages=[ButterworthFilter("bpf_c4", f_low_hz=19.6e9, f_high_hz=26.9e9, order=5, insertion_loss_db=2.2)]),
        ],
        switch_loss_db=0.9,
        switch_isolation_db=46.0,
        c_junc_f=0.035e-12,
    )

    lna1_c = GenericLNA("lna1", name="Ku/K Front-End LNA", gain_db=20.0, nf_db=1.6, iip3_dbm=15.0, iip2_dbm=45.0, p1db_dbm=4.0, p_max_cw_dbm=18.0, dc_power_w=0.55).model_copy(update={"gain_tempco_db_per_c": -0.015, "nf_tempco_db_per_c": 0.005, "power_rails": _rails_lna(5.0, 110.0)})
    dsa1_c = GenericDSA("dsa1", name="AGC DSA-1", attenuation_db=4.0, min_loss_db=1.0, step_db=0.5, max_attenuation_db=31.5, iip3_dbm=50.0)
    lim_c = GenericLimiter("lim1", name="K-Band PIN Limiter", insertion_loss_db=0.8, clamping_threshold_dbm=10.0, p_max_cw_dbm=38.0).model_copy(update={"recovery_time_s": 200e-9})
    sa_c = GenericSurgeArrestor("sa1", name="Coax Arrestor", insertion_loss_db=0.35, vswr=1.2)
    bal_c = GenericBalun("bal1", name="1:2 IF ADC Balun", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2)
    if2_drv = GenericLNA("lna_if_driver", name="IF Driver Amp", gain_db=22.0, nf_db=2.4, iip3_dbm=27.0, iip2_dbm=52.0, p1db_dbm=16.0, p_max_cw_dbm=24.0, dc_power_w=0.80).model_copy(update={"gain_tempco_db_per_c": -0.012, "nf_tempco_db_per_c": 0.004, "power_rails": _rails_lna(5.0, 160.0)})

    # Single-Superhet (IF = 4.0 GHz)
    mix_single = GenericMixer(
        "mix1",
        name="Ku/K->4GHz IF Mixer",
        lo_freq_hz=20.0e9,
        lo_mode="tuned_if",
        if_freq_hz=4.0e9,
        lo_side="high",
        conversion_gain_db=-8.0,
        nf_db=8.5,
        nf_spec_type="ssb",
        r_irm_db=22.0,
        iip3_dbm=22.0,
        iip2_dbm=52.0,
        p1db_dbm=12.0,
    ).model_copy(update={"lo_multiplier": GenericMultiplier("lo1_x3", factor=3, subharmonic_rejection_dbc=28.0), "pll_ref_hz": 100e6, "pll_is_fractional": True, "group_delay_s": 0.2e-9})
    bpf_if_s = ButterworthFilter("bpf_if", name="4 GHz IF BPF", f_low_hz=2.8e9, f_high_hz=5.2e9, order=5, insertion_loss_db=1.8, vswr=1.25)

    single_chain = Chain(
        name="Hyperion Band-C Single-Superhet",
        antenna=ant,
        adc=adc_single,
        stages=[sa_c, lim_c, bank_c, lna1_c, dsa1_c, mix_single, bpf_if_s, if2_drv, bal_c],
        rbw_hz=200.0,
        rtbw_hz=2.0e9,
        snr_min_db=10.0,
    )

    # Dual-Superhet (IF1 = 6.0 GHz to align with COTS bpf_if1_6g, IF2 = 2.2 GHz)
    mix1_d = GenericMixer(
        "mix1",
        name="RF->IF1 Mixer (High-Side LO1)",
        lo_freq_hz=24.0e9,
        lo_mode="tuned_if",
        if_freq_hz=6.0e9,
        lo_side="high",
        conversion_gain_db=-7.5,
        nf_db=8.0,
        nf_spec_type="ssb",
        r_irm_db=24.0,
        iip3_dbm=23.0,
        iip2_dbm=54.0,
        p1db_dbm=13.0,
    ).model_copy(update={"lo_multiplier": GenericMultiplier("lo1_x3", factor=3, subharmonic_rejection_dbc=28.0), "pll_ref_hz": 100e6, "pll_is_fractional": True, "group_delay_s": 0.2e-9})
    bpf_if1_d = ButterworthFilter("bpf_if1_6g", name="6 GHz IF1 BPF", f_low_hz=4.9e9, f_high_hz=7.1e9, order=5, insertion_loss_db=1.8, vswr=1.25)
    lna_if1_d = GenericLNA("lna_if1", name="IF1 Buffer Amp", gain_db=12.0, nf_db=2.2, iip3_dbm=24.0, p1db_dbm=14.0, dc_power_w=0.4).model_copy(update={"power_rails": _rails_lna(5.0, 80.0)})
    mix2_d = GenericMixer(
        "mix2",
        name="IF1->IF2 Mixer (Low-Side LO2)",
        lo_freq_hz=3.8e9,
        lo_mode="fixed_lo",
        lo_side="low",
        conversion_gain_db=-7.0,
        nf_db=7.5,
        nf_spec_type="ssb",
        r_irm_db=22.0,
        iip3_dbm=24.0,
        iip2_dbm=55.0,
        p1db_dbm=13.0,
    ).model_copy(update={"group_delay_s": 0.2e-9})
    bpf_if2_d = ButterworthFilter("bpf_if2", name="2.2 GHz IF2 BPF", f_low_hz=1.1e9, f_high_hz=3.3e9, order=5, insertion_loss_db=1.5, vswr=1.25)

    dual_chain = Chain(
        name="Hyperion Band-C Dual-Superhet",
        antenna=ant,
        adc=adc_dual,
        stages=[sa_c, lim_c, bank_c, lna1_c, dsa1_c, mix1_d, bpf_if1_d, lna_if1_d, mix2_d, bpf_if2_d, if2_drv, bal_c],
        rbw_hz=200.0,
        rtbw_hz=2.0e9,
        snr_min_db=10.0,
    )

    spec_c = RequirementSpec(
        name="HYPERION Band-C (6.0-26.5 GHz)",
        f_min_hz=6.0e9,
        f_max_hz=26.5e9,
        rtbw_hz=2.0e9,
        rbw_hz=200.0,
        target_mds_dbm=-135.0,
        ref_snr_db=10.0,
        sfdr3_db=82.0,
        sfdr2_db=70.0,
        fixed_spur_sfdr_db=75.0,
        image_rejection_db=75.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        max_dc_power_w=7.5,
        pulse_width_s=20e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=1,
        target_elint_mds_dbm=-78.0,
    )
    reqs_c = DesignRequirements(
        spec=spec_c,
        enabled_targets=["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
        target_temp_scopes_c={m: (-40.0, 85.0) for m in ["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"]},
        max_rf_delay_phase_deg=2.0,
        rf_delay_rtbw_hz=2.0e9,
        min_adc_headroom_db=6.0,
    )
    scen_c = EvaluationScenario(
        f_min_hz=6.0e9,
        f_max_hz=26.5e9,
        grid_mode="adaptive",
        n_points=41,
        rbw_hz=200.0,
        rtbw_hz=2.0e9,
        snr_min_db=10.0,
        temp_c=25.0,
        temp_corners_c=(-40.0, 25.0, 85.0),
        max_blocker_dbm=-5.0,
        conservatism=ConservatismConfig.nominal(),
        blocker_eval_mode="agc_mitigated",
        headroom_ref_freq_hz=14.0e9,
    )
    agc_c = [
        AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
        AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
        AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}),
        AGCState(name="lna_bypass", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
    ]

    cal_c = CalTree(
        id="cal_16ch",
        name="16-Ch Internal Cal Injection",
        coupler=GenericCoupler("cal_cpl", coupling_db=20.0, directivity_db=18.0, thru_loss_db=0.5),
        antenna_isolated_during_cal=True,
        cal_term_vswr=1.18,
        antenna_iso_switch_db=45.0,
        switch_repeatability_deg=0.25,
        cal_cable_skew_ps=2.0,
        cal_snr_db=42.0,
        antenna_manifold_error_deg=1.2,
        antenna_to_coupler_cable_m=2.0,
        antenna_to_coupler_tempco_ppm_per_c=35.0,
        platform_heading_error_deg=0.2,
    )
    coh_c = _make_16ch_coherence(
        n_ant=16,
        n_ch=16,
        baseline_m=0.12,
        rf_delay_spread_s=4.5e-12,
        lo1_tree=_make_16way_lo_tree(post_divider=False, underdriven=False),
        cal_tree=cal_c,
    )

    doc_single = DesignDocument(
        name="Hyperion-BandC-KuK-SingleSuperhet",
        chain=single_chain,
        coherence=coh_c,
        requirements=reqs_c,
        scenario=scen_c,
        agc_states=agc_c,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )
    doc_dual = DesignDocument(
        name="Hyperion-BandC-KuK-DualSuperhet",
        chain=dual_chain,
        coherence=coh_c,
        requirements=reqs_c,
        scenario=scen_c,
        agc_states=agc_c,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )

    # Rev2-HW: upgrade lna1 with custom partial-noise .s2p (6-18 GHz noise, 6-26.5 GHz S-params)
    # and if2_drv with COTS lna_if_driver.s2p
    lna_kband_cots = load_cots_yaml(FIXTURES_DIR / "lna_kband_partial_noise.yaml").model_copy(
        update={"id": "lna1", "gain_tempco_db_per_c": -0.015, "nf_tempco_db_per_c": 0.005, "power_rails": _rails_lna(5.0, 110.0)}
    )
    if2_cots = load_cots_yaml(COTS_DIR / "lna_if_driver.yaml").model_copy(
        update={"id": "lna_if_driver", "gain_tempco_db_per_c": -0.012, "nf_tempco_db_per_c": 0.004, "power_rails": _rails_lna(5.0, 160.0)}
    )
    rev2_chain = replace_stage(dual_chain, "lna1", lna_kband_cots)
    rev2_chain = replace_stage(rev2_chain, "lna_if_driver", if2_cots)
    rev2_chain = rev2_chain.model_copy(update={"name": "Hyperion Band-C Dual-Superhet Rev2-HW"})

    doc_rev2 = DesignDocument(
        name="Hyperion-BandC-KuK-DualSuperhet-Rev2-HW",
        chain=rev2_chain,
        coherence=coh_c,
        requirements=reqs_c,
        scenario=scen_c,
        agc_states=agc_c,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )

    doc_32ant = DesignDocument(
        name="Hyperion-BandC-32Ant-16Ch",
        chain=dual_chain,
        coherence=_make_16ch_coherence(
            n_ant=32,
            n_ch=16,
            baseline_m=0.12,
            rf_delay_spread_s=4.5e-12,
            lo1_tree=_make_16way_lo_tree(post_divider=False, underdriven=False),
            cal_tree=cal_c,
        ),
        requirements=reqs_c,
        scenario=scen_c,
        agc_states=agc_c,
        sensitivity_state_name="high_gain",
        blocker_state_name="blocker_survival",
    )

    save_design_document(doc_single, WORKSPACE_DIR / "Hyperion-BandC-KuK-SingleSuperhet.corede.json")
    save_design_document(doc_dual, WORKSPACE_DIR / "Hyperion-BandC-KuK-DualSuperhet.corede.json")
    save_design_document(doc_rev2, WORKSPACE_DIR / "Hyperion-BandC-KuK-DualSuperhet-Rev2-HW.corede.json")
    save_design_document(doc_32ant, WORKSPACE_DIR / "Hyperion-BandC-32Ant-16Ch.corede.json")
    return doc_single, doc_dual, doc_rev2, doc_32ant


def _summarize_record(rec) -> dict[str, Any]:
    def _ext(m: str, fn):
        ms = rec.metrics.get(m)
        if not ms:
            return None
        vals = [v for v in ms.values if v is not None]
        return float(fn(vals)) if vals else None

    return {
        "eval_id": rec.full_short_id,
        "overall_status": rec.overall_status.value,
        "gt_min_db": _ext("G_T", min),
        "nf_max_db": _ext("NF_IEEE", max),
        "mds_max_dbm": _ext("MDS", max),
        "elint_mds_max_dbm": _ext("ELINT_MDS", max),
        "sfdr3_min_db": _ext("SFDR3", min),
        "adc_headroom_db": _ext("ADC_CLIPPING_HEADROOM", min),
        "clock_skew_max_deg": _ext("CLOCK_SKEW_PHASE", max),
        "rf_delay_max_deg": _ext("RF_DELAY_PHASE", max),
        "warnings": [w.code for w in rec.warnings],
    }


def run_trades_and_opt(
    doc_a_sh: DesignDocument,
    doc_a_mh: DesignDocument,
    doc_b_drf: DesignDocument,
    doc_b_sh: DesignDocument,
    doc_c_single: DesignDocument,
    doc_c_dual: DesignDocument,
    doc_c_rev2: DesignDocument,
) -> None:
    """Run evaluations, comparisons, leveler, gain synthesis, and 1D/2D sweeps."""
    # Band A comparison
    cmp_a, (rec_a_sh, *_), (rec_a_mh, *_), _ = compare_common_scenario_with_details(
        doc_a_sh,
        doc_a_mh,
        common_scenario=doc_a_sh.scenario,
        governing_targets=doc_a_sh.requirements,
        decision_note=DecisionNote(
            decision="select_b",
            rationale="Mast-head LNA recovers 25 m coax loss at UHF while urban T_ant masks HF/VHF.",
            decisive_metric="MDS",
        ),
        embed_snapshots=True,
    )
    export_comparison_json(cmp_a, WORKSPACE_DIR / "BandA-Trade.comparison.json")
    export_comparison_csv(cmp_a, WORKSPACE_DIR / "BandA-Trade.comparison.csv")

    # Band B comparison
    cmp_b, (rec_b_drf, *_), (rec_b_sh, *_), _ = compare_common_scenario_with_details(
        doc_b_drf,
        doc_b_sh,
        common_scenario=doc_b_drf.scenario,
        governing_targets=doc_b_drf.requirements,
        decision_note=DecisionNote(
            decision="select_a",
            rationale="Direct-RF 10.24 GSPS avoids LO/image spurs and mixer NF penalty across 0.5-6 GHz.",
            decisive_metric="MDS",
        ),
        embed_snapshots=True,
    )
    export_comparison_json(cmp_b, WORKSPACE_DIR / "BandB-Trade.comparison.json")
    export_comparison_csv(cmp_b, WORKSPACE_DIR / "BandB-Trade.comparison.csv")

    # Band C comparison (Single vs Dual)
    cmp_c, (rec_c_s, *_), (rec_c_d, *_), _ = compare_common_scenario_with_details(
        doc_c_single,
        doc_c_dual,
        common_scenario=doc_c_dual.scenario,
        governing_targets=doc_c_dual.requirements,
        decision_note=DecisionNote(
            decision="select_b",
            rationale="Dual-Superhet lowers ADC input freq to 2.2 GHz (reducing clock skew phase) and provides superior IF filtering.",
            decisive_metric="CLOCK_SKEW_PHASE",
        ),
        embed_snapshots=True,
    )
    export_comparison_json(cmp_c, WORKSPACE_DIR / "BandC-Trade.comparison.json")
    export_comparison_csv(cmp_c, WORKSPACE_DIR / "BandC-Trade.comparison.csv")

    rec_c_rev2, *_ = evaluate_design_with_details(doc_c_rev2, mode="guided")

    # Deliberately mismatched As-Evaluated comparison (Band A 100 MHz RTBW vs Band B 1.2 GHz RTBW)
    cmp_mismatch = compare_as_evaluated(rec_a_sh, rec_b_drf)

    # 1-DOF leveler & gain synthesis on Band B Direct-RF
    freqs_b = np.linspace(0.5e9, 6.0e9, 23)
    lvl_b = level_chain_gain(doc_b_drf.chain, "dsa1", freqs_b, target_adc_loading_db=8.0, max_blocker_dbm=-5.0)
    synth_b = synthesize_gain_distribution(
        doc_b_drf.chain,
        ["dsa1"],
        [BandSpec(band_id="b", f_low_hz=0.5e9, f_high_hz=6.0e9, max_blocker_dbm=-5.0)],
        target_adc_loading_db=8.0,
        min_p1db_margin_db=3.0,
        min_clip_margin_db=3.0,
        temp_corners=(-40.0, 25.0, 85.0),
    )

    # 1D & 2D sweeps on Band C Dual-Superhet
    freqs_c = np.linspace(6.0e9, 26.5e9, 15)
    sw1 = sweep(
        doc_c_dual.chain,
        ("dsa1", "attenuation_db"),
        np.linspace(0.0, 24.0, 9),
        freqs_c,
        max_blocker_dbm=-5.0,
        spec=doc_c_dual.requirements.spec,
        enabled_targets={"MDS", "SFDR3"},
        evaluate_adc_headroom=True,
        min_adc_headroom_db=6.0,
    )
    sw2 = sweep_2d(
        doc_c_dual.chain,
        ("lna1", "gain_db"),
        np.linspace(14.0, 26.0, 5),
        ("dsa1", "attenuation_db"),
        np.linspace(0.0, 20.0, 6),
        freqs_c,
        max_blocker_dbm=-5.0,
        spec=doc_c_dual.requirements.spec,
        enabled_targets={"MDS", "SFDR3"},
    )

    SUMMARY["designs"] = {
        "band_a_shelter": _summarize_record(rec_a_sh),
        "band_a_masthead": _summarize_record(rec_a_mh),
        "band_b_direct_rf": _summarize_record(rec_b_drf),
        "band_b_superhet": _summarize_record(rec_b_sh),
        "band_c_single": _summarize_record(rec_c_s),
        "band_c_dual": _summarize_record(rec_c_d),
        "band_c_rev2_hw": _summarize_record(rec_c_rev2),
    }
    SUMMARY["comparisons"] = {
        "band_a_delta_mds": cmp_a.metrics["MDS"].worst_delta,
        "band_b_delta_mds": cmp_b.metrics["MDS"].worst_delta,
        "band_c_delta_skew": cmp_c.metrics["CLOCK_SKEW_PHASE"].worst_delta,
        "mismatch_rf_delay_delta_avail": cmp_mismatch.metrics["RF_DELAY_PHASE"].delta_available,
        "mismatch_rf_delay_reason": cmp_mismatch.metrics["RF_DELAY_PHASE"].delta_unavailable_reason,
    }
    SUMMARY["optimization"] = {
        "leveler_dsa1_new_db": lvl_b.new_value,
        "leveler_converged": lvl_b.converged,
        "leveler_min_loading_db": lvl_b.min_achieved_loading_db,
        "synth_converged": synth_b.converged,
        "synth_feasible": synth_b.feasible,
        "synth_best_values": synth_b.parameter_values,
        "sweep1d_feasible_count": int(np.sum(sw1.feasible_mask)),
        "sweep2d_feasible_count": int(np.sum(sw2.feasible_mask)),
    }


def run_evidence_negative_controls(doc_c_dual: DesignDocument, doc_c_rev2: DesignDocument) -> None:
    """Test EVB 2x-thru de-embedding, missing IIP3, partial noise block, bench NF."""
    # 1. Missing IIP3 on LNA1 and passive Mixer1
    chain_no_lna_iip3 = replace_stage(doc_c_dual.chain, "lna1", doc_c_dual.chain.stages[3].model_copy(update={"iip3_dbm": None}))
    doc_no_lna_iip3 = doc_c_dual.model_copy(update={"chain": chain_no_lna_iip3})
    rec_no_lna, *_ = evaluate_design_with_details(doc_no_lna_iip3, mode="guided")

    mix1 = next(s for s in doc_c_dual.chain.stages if s.id == "mix1")
    chain_no_mix_iip3 = replace_stage(doc_c_dual.chain, "mix1", mix1.model_copy(update={"iip3_dbm": None}))
    doc_no_mix_iip3 = doc_c_dual.model_copy(update={"chain": chain_no_mix_iip3})
    rec_no_mix, *_ = evaluate_design_with_details(doc_no_mix_iip3, mode="guided")

    # 2. Partial noise-block .s2p qualification (G_T supported, NF_IEEE provisional)
    rec_rev2, *_ = evaluate_design_with_details(doc_c_rev2, mode="guided")

    # 3. Bench NF CSV (matched_50ohm vs unknown) on lna1
    nf_csv_bytes = (FIXTURES_DIR / "lna_bench_nf_50ohm.csv").read_bytes()
    nf_rows = parse_nf_table_csv_bytes(nf_csv_bytes)
    doc_matched, _ = apply_bench_nf_update(
        doc_c_dual,
        "lna1",
        nf_rows,
        source_condition="matched_50ohm",
        raw_csv_bytes=nf_csv_bytes,
        csv_filename="lna_bench_nf_50ohm.csv",
    )
    doc_unknown, _ = apply_bench_nf_update(
        doc_c_dual,
        "lna1",
        nf_rows,
        source_condition="unknown",
        raw_csv_bytes=nf_csv_bytes,
        csv_filename="lna_bench_nf_50ohm.csv",
    )
    rec_nf_matched, *_ = evaluate_design_with_details(doc_matched, mode="guided")
    rec_nf_unknown, *_ = evaluate_design_with_details(doc_unknown, mode="guided")

    # 4. EVB 2x-thru de-embedding & diff_before_after_evb
    audit_thru = deembed_2x_thru_audited(
        EVB_DIR / "lna_wb_2_18g_evb_fixture.s2p",
        EVB_DIR / "evb_2x_thru.s2p",
        stage_id="lna1",
    )
    evb_chain = apply_evb_overlays(
        doc_c_dual.chain,
        {"lna1": EVB_DIR / "lna_wb_2_18g_evb.yaml"},
        deembed_thru_map={"lna1": EVB_DIR / "evb_2x_thru.s2p"},
        strict_ids=False,
    )
    evb_diff = diff_before_after_evb(
        doc_c_dual.chain,
        evb_chain,
        np.linspace(6.0e9, 18.0e9, 13),
        before_label="Parametric",
        after_label="EVB-Deembedded",
    )

    SUMMARY["evidence_controls"] = {
        "missing_lna_iip3_sfdr3_qual": rec_no_lna.metrics["SFDR3"].evidence_qualification,
        "missing_lna_iip3_sfdr3_status": rec_no_lna.metrics["SFDR3"].evidence_status,
        "missing_mix_iip3_sfdr3_qual": rec_no_mix.metrics["SFDR3"].evidence_qualification,
        "missing_mix_iip3_sfdr3_status": rec_no_mix.metrics["SFDR3"].evidence_status,
        "partial_noise_s2p_gt_qual": rec_rev2.metrics["G_T"].evidence_qualification,
        "partial_noise_s2p_nf_qual": rec_rev2.metrics["NF_IEEE"].evidence_qualification,
        "partial_noise_s2p_nf_status": rec_rev2.metrics["NF_IEEE"].evidence_status,
        "bench_nf_matched_qual": rec_nf_matched.metrics["NF_IEEE"].evidence_qualification,
        "bench_nf_unknown_qual": rec_nf_unknown.metrics["NF_IEEE"].evidence_qualification,
        "evb_deembed_thru_covers_dut": audit_thru.thru_covers_dut,
        "evb_deembed_max_asym": audit_thru.max_asymmetry_s11_s22,
        "evb_diff_max_nf_delta_db": float(np.nanmax(np.abs(evb_diff.after_result.nf_ieee_db - evb_diff.before_result.nf_ieee_db))),
    }


def run_audits_cosite_pll(doc_b_drf: DesignDocument, doc_c_dual: DesignDocument) -> None:
    """Run IF plan sweep, spurs, AGC sweep, LPI, 200 W Co-Site EW, and PLL scan-rate trade."""
    freqs_c = np.linspace(6.0e9, 26.5e9, 21)
    if_cands = sweep_if_plan(doc_c_dual.chain, freqs_c, [4.0e9, 6.0e9, 8.0e9, 10.0e9, 12.0e9], p_rf_dbm=-20.0)
    spurs_c = analyze_spurs(doc_c_dual.chain, freqs_c, p_rf_dbm=-20.0)
    spurs_b = analyze_spurs(doc_b_drf.chain, np.linspace(0.5e9, 6.0e9, 21), p_rf_dbm=-20.0)

    agc_track = evaluate_agc_sweep(doc_c_dual.chain, 14.0e9, np.linspace(-90.0, 10.0, 21), doc_c_dual.agc_states, agc_dynamics="tracking")
    agc_frozen = evaluate_agc_sweep(doc_c_dual.chain, 14.0e9, np.linspace(-90.0, 10.0, 21), doc_c_dual.agc_states, agc_dynamics="dwell_frozen")
    lpi_c = evaluate_lpi_audit(doc_c_dual.chain, agc_states=doc_c_dual.agc_states, max_lpi_dbm=-95.0, freqs_rf_hz=freqs_c)

    # 200 W (+53 dBm) Co-Site EW Torture Profile (-30 dB coupling -> +23 dBm at antenna!)
    cosite_unmit = BlockerProfile(
        name="HYPERION 200W Shipboard Co-Site (Unmitigated)",
        cosite_coupling_db=-30.0,
        cw_blockers=[
            CWBlocker(id="tx_uhf_200w", freq_hz=420e6, tx_power_dbm=53.0, tx_hd2_dbc=-25.0, tx_hd3_dbc=-30.0),
            CWBlocker(id="tx_sband_200w", freq_hz=2.9e9, tx_power_dbm=53.0, tx_hd2_dbc=-26.0, tx_hd3_dbc=-32.0),
            CWBlocker(id="tx_xband_200w", freq_hz=9.4e9, tx_power_dbm=53.0, tx_hd2_dbc=-28.0, tx_hd3_dbc=-34.0),
        ],
        two_tone_pairs=[TwoToneBlockerPair(id="oob_s_pair", f1_hz=2.9e9, f2_hz=3.1e9, p1_tx_dbm=53.0, p2_tx_dbm=53.0)],
        swept_chirps=[SweptChirpBlocker(id="chirp_10thz", f_start_hz=2.0e9, f_stop_hz=4.0e9, tx_power_dbm=50.0, sweep_rate_hz_s=10.0e12, retrace_time_s=2e-6)],
        barrage_blockers=[WidebandBarrageBlocker(id="barrage_2_3g", f_low_hz=2.2e9, f_high_hz=2.5e9, tx_total_power_dbm=53.0)],
        tx_noise_floor_dbm_hz=-110.0,
    )
    cosite_mit = cosite_unmit.model_copy(
        update={
            "name": "HYPERION 200W Co-Site (Notch + C2 Blanking)",
            "notch_state": SwitchedNotchState(enabled=True, notch_freqs_hz=[2.9e9, 9.4e9], notch_bw_hz=40e6, notch_depth_db=38.0, passband_loss_db=0.8),
            "blanking_state": BlankingState(enabled=True, blanking_duty_cycle=0.06, blanking_isolation_db=48.0, blanking_rate_hz=2e4),
        }
    )

    # Add a hot-switch check stage in front of Band B Direct-RF for co-site stress
    sw_hot = GenericSwitch("sw_cosite", insertion_loss_db=0.6, isolation_db=50.0, p_max_cw_dbm=30.0).model_copy(update={"p_max_hot_switch_dbm": 20.0})
    chain_b_hot = doc_b_drf.chain.model_copy(update={"stages": [sw_hot, *doc_b_drf.chain.stages]})
    freqs_b = np.linspace(0.5e9, 6.0e9, 13)
    cs_b_unmit = evaluate_cosite(chain_b_hot, cosite_unmit, freqs_b)
    cs_b_mit = evaluate_cosite(chain_b_hot, cosite_mit, freqs_b)
    cs_c_unmit = evaluate_cosite(doc_c_dual.chain, cosite_unmit, np.linspace(6.0e9, 26.5e9, 13))

    # Coupled PLL Loop-BW Sweep vs 1.0 THz/s Scan Rate
    f_loop_grid = np.geomspace(10e3, 5e6, 15)
    lo_tmpl = GenericLO("lo_scan", freq_hz=16.0e9, f_loop_hz=350e3, fom_dbc_hz=-230.0, vco_pn_1mhz_dbc_hz=-130.0)
    pll_single = sweep_pll_loop_bw(doc_c_dual.chain, cosite_mit, np.array([10.0e9, 16.0e9, 24.0e9]), f_loop_grid, lo_template=lo_tmpl, target_scan_rate_thz_s=1.0, ping_pong_lo=False)
    pll_pp = sweep_pll_loop_bw(doc_c_dual.chain, cosite_mit, np.array([10.0e9, 16.0e9, 24.0e9]), f_loop_grid, lo_template=lo_tmpl, target_scan_rate_thz_s=1.0, ping_pong_lo=True)
    scan_single = evaluate_scan_budget(doc_c_dual.chain, lo_source=lo_tmpl.model_copy(update={"ping_pong_lo": False}), target_scan_rate_thz_s=1.0)
    scan_pp = evaluate_scan_budget(doc_c_dual.chain, lo_source=lo_tmpl.model_copy(update={"ping_pong_lo": True}), target_scan_rate_thz_s=1.0)

    SUMMARY["audits_cosite_pll"] = {
        "if_plan_top3": [
            {"if1_ghz": c.if1_center_hz / 1e9, "lo_side": c.lo_side, "worst_spur_dbc": c.worst_inband_spur_dbc, "n_inband": c.n_inband_spurs}
            for c in if_cands[:3]
        ],
        "spurs_b_inband": len(spurs_b.in_band_spurs),
        "spurs_b_fixed_sfdr_min": float(np.nanmin(spurs_b.fixed_spur_sfdr_db)),
        "spurs_c_inband": len(spurs_c.in_band_spurs),
        "spurs_c_fixed_sfdr_min": float(np.nanmin(spurs_c.fixed_spur_sfdr_db)),
        "spurs_c_warnings": sorted({w.code for w in spurs_c.warnings}),
        "agc_track_switch_pts": len(agc_track.warnings),
        "agc_frozen_clipped": bool(np.any(agc_frozen.clipping_margin_db < 0.0)),
        "agc_frozen_min_clip_margin_db": float(np.nanmin(agc_frozen.clipping_margin_db)),
        "lpi_c_worst_dbm": float(lpi_c.worst_case_emission_dbm),
        "lpi_c_worst_state": lpi_c.worst_case_state_name,
        "lpi_c_worst_emitter": lpi_c.worst_case_emitter_id,
        "lpi_c_compliant": bool(lpi_c.compliant),
        "cosite_b_unmit_survivable": cs_b_unmit.survivable,
        "cosite_b_unmit_clamped": cs_b_unmit.any_limiter_clamped,
        "cosite_b_unmit_poi_loss": cs_b_unmit.poi_loss_frac,
        "cosite_b_unmit_max_desense_db": float(np.nanmax(cs_b_unmit.reciprocal_mixing.total_desense_db)),
        "cosite_b_unmit_warnings": sorted({w.code for w in cs_b_unmit.warnings}),
        "cosite_b_mit_survivable": cs_b_mit.survivable,
        "cosite_b_mit_max_desense_db": float(np.nanmax(cs_b_mit.reciprocal_mixing.total_desense_db)),
        "cosite_c_unmit_survivable": cs_c_unmit.survivable,
        "pll_single_feasible_pts": int(np.sum(pll_single.feasible_mask)),
        "pll_pp_feasible_pts": int(np.sum(pll_pp.feasible_mask)),
        "scan_single_thz_s": scan_single.scan_rate_thz_s,
        "scan_pp_thz_s": scan_pp.scan_rate_thz_s,
    }


def run_coherence_and_signoff(doc_c_dual: DesignDocument, doc_c_rev2: DesignDocument, doc_32ant: DesignDocument) -> None:
    """Test 16-way LO trees, CalTree directivity, 16/32-ant coherence, TDOA, MC, Tornado, Rails."""
    mix1 = next(s for s in doc_c_dual.chain.stages if s.id == "mix1")
    lo_under = evaluate_lo_tree(_make_16way_lo_tree(post_divider=False, underdriven=True), mixer=mix1, n_channels=16)
    lo_postdiv = evaluate_lo_tree(_make_16way_lo_tree(post_divider=True, underdriven=False), mixer=mix1, n_channels=16)
    lo_clean = evaluate_lo_tree(_make_16way_lo_tree(post_divider=False, underdriven=False), mixer=mix1, n_channels=16)

    freqs_c = np.linspace(6.0e9, 26.5e9, 15)
    arr_16_16 = doc_c_dual.coherence.to_channel_array(doc_c_dual.chain, array_id="arr_16_16")
    arr_16_4_mux = _make_16ch_coherence(n_ant=16, n_ch=4, baseline_m=0.12, rf_delay_spread_s=4.5e-12).to_channel_array(doc_c_dual.chain, array_id="arr_16_4_mux")
    arr_32_16_mux = doc_32ant.coherence.to_channel_array(doc_32ant.chain, array_id="arr_32_16_mux")
    arr_cal_uniso = arr_16_16.model_copy(update={"cal_tree": arr_16_16.cal_tree.model_copy(update={"antenna_isolated_during_cal": False})})

    coh_16_16 = evaluate_coherence(arr_16_16, freqs_c, signal_power_dbm=-95.0, temp_c=-40.0)
    coh_16_4 = evaluate_coherence(arr_16_4_mux, freqs_c, signal_power_dbm=-95.0, temp_c=25.0)
    coh_32_16 = evaluate_coherence(arr_32_16_mux, freqs_c, signal_power_dbm=-95.0, temp_c=25.0)
    coh_cal_uniso = evaluate_coherence(arr_cal_uniso, freqs_c, signal_power_dbm=-95.0, temp_c=25.0)
    aoa_sw = sweep_aoa_vs_snr(arr_16_16, 16.0e9, signal_power_dbm_grid=np.linspace(-120.0, -60.0, 13))
    tdoa_c = evaluate_tdoa_budget(arr_16_16, freqs_c, signal_power_dbm=-95.0, signal_bw_hz=2.0e9)

    # Monte Carlo N=1000 & OAT Tornado
    mc_res = run_monte_carlo(
        doc_c_rev2.chain,
        freqs_c,
        n_trials=1000,
        conservatism=ConservatismConfig.worst_case_revA(),
        temp_corners=(-40.0, 25.0, 85.0),
        spec_limits=resolve_mc_spec_limits(doc_c_rev2.requirements.spec),
        use_fidelity_defaults=True,
    )
    torn_nf = run_oat_tornado(doc_c_rev2.chain, freqs_c, target_metric="NF_IEEE", use_fidelity_defaults=True)

    # 16-Channel Supply Rail Rollup (normal vs overcurrent)
    rail_ok = compute_supply_rail_rollup(doc_c_rev2.chain, channel_multiplier=16)
    rail_over = compute_supply_rail_rollup(doc_c_rev2.chain, rail_limits_ma={"VDD_5V_RF": 6000.0}, channel_multiplier=16)

    SUMMARY["coherence_and_signoff"] = {
        "lo_underdriven_warnings": [w.code for w in lo_under.warnings],
        "lo_underdriven_min_dbm": lo_under.min_delivered_power_dbm,
        "lo_postdiv_ambiguity_deg": lo_postdiv.max_hop_ambiguity_deg,
        "lo_clean_min_dbm": lo_clean.min_delivered_power_dbm,
        "lo_clean_rf_lo_rf_iso_db": lo_clean.rf_lo_rf_isolation_db,
        "coh_16_16_aoa_max_deg": float(np.nanmax(coh_16_16.aoa_total_rms_deg)),
        "coh_16_16_skew_max_deg": float(np.nanmax(coh_16_16.clock_skew_phase_deg)),
        "coh_16_4_aoa_max_deg": float(np.nanmax(coh_16_4.aoa_total_rms_deg)),
        "coh_16_4_time_mux_doppler_deg": float(np.nanmax(coh_16_4.time_mux_doppler_phase_deg)),
        "coh_32_16_aoa_max_deg": float(np.nanmax(coh_32_16.aoa_total_rms_deg)),
        "coh_cal_uniso_bias_deg": float(np.nanmax(coh_cal_uniso.cal_directivity_bias_deg)),
        "coh_cal_iso_bias_deg": float(np.nanmax(coh_16_16.cal_directivity_bias_deg)),
        "aoa_snr_floor_deg": float(np.nanmin(aoa_sw.aoa_hardware_floor_deg)),
        "tdoa_rms_ns": float(np.nanmax(tdoa_c.total_tdoa_rms_ns)),
        "tdoa_range_err_m": float(np.nanmax(tdoa_c.range_diff_error_m)),
        "mc_nf_p95_db": mc_res.distributions["NF_IEEE"].p95,
        "mc_nf_yield_pct": mc_res.distributions["NF_IEEE"].yield_pct,
        "mc_mds_p95_dbm": mc_res.distributions["MDS"].p95,
        "mc_sfdr3_p05_db": mc_res.distributions["SFDR3"].p05,
        "mc_sfdr3_yield_pct": mc_res.distributions["SFDR3"].yield_pct,
        "mc_overall_yield_pct": mc_res.overall_yield_pct,
        "tornado_top1": torn_nf.entries[0].stage_id if torn_nf.entries else None,
        "rail_16ch_total_input_w": rail_ok.total_input_power_w,
        "rail_16ch_any_overcurrent_ok": rail_ok.any_overcurrent,
        "rail_16ch_overcurrent_ok": [r.rail_name for r in rail_ok.rails if r.overcurrent],
        "rail_16ch_any_overcurrent_tripped": rail_over.any_overcurrent,
        "rail_16ch_overcurrent_tripped": [r.rail_name for r in rail_over.rails if r.overcurrent],
    }


def main() -> None:
    run_phase1_probe()
    doc_a_sh, doc_a_mh = build_band_a_docs()
    doc_b_drf, doc_b_sh = build_band_b_docs()
    doc_c_single, doc_c_dual, doc_c_rev2, doc_32ant = build_band_c_docs()
    run_trades_and_opt(doc_a_sh, doc_a_mh, doc_b_drf, doc_b_sh, doc_c_single, doc_c_dual, doc_c_rev2)
    run_evidence_negative_controls(doc_c_dual, doc_c_rev2)
    run_audits_cosite_pll(doc_b_drf, doc_c_dual)
    run_coherence_and_signoff(doc_c_dual, doc_c_rev2, doc_32ant)

    out_json = ARTIFACTS_DIR / "hyperion_32_summary.json"
    out_json.write_text(json.dumps(SUMMARY, indent=2), encoding="utf-8")
    print(json.dumps(SUMMARY, indent=2))


if __name__ == "__main__":
    main()
