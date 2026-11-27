"""AETHER-40X Extreme Coherent Receiver Design & Engine Stress Suite (0.5 MHz - 40.0 GHz).

Principal RF Engineer user test script exercising corede's top-down budgeter,
architecture synthesis, gain leveling/distribution, 4-band design & trade studies,
1.5 kW co-site EW, 16-32 element/channel coherence, LPI, spurs, AGC, EVB 2x-thru,
Monte Carlo (N=1000), Tornado, and 16-channel SupplyRail rollups.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from corede.designs.presets.cosite_coherence import tactical_cosite_c2_blanked_profile
from corede.engine import (
    ADC,
    AGCState,
    Antenna,
    AuditSettings,
    BandSpec,
    BlankingState,
    BlockerProfile,
    ButterworthFilter,
    CWBlocker,
    CalTree,
    Chain,
    CoaxCable,
    CoherenceSetup,
    ConservatismConfig,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    Fidelity,
    FilterBranch,
    GenericBalun,
    GenericBiasTee,
    GenericCoupler,
    GenericDSA,
    GenericDivider,
    GenericLNA,
    GenericLO,
    GenericLOBuffer,
    GenericLimiter,
    GenericMixer,
    GenericMultiplier,
    GenericSplitter,
    GenericSurgeArrestor,
    GenericSwitch,
    GenericSwitchedBank,
    LOBranch,
    LOTree,
    ParametricPLL,
    RequirementSpec,
    SupplyRail,
    SweptChirpBlocker,
    SwitchedNotchState,
    TwoToneBlockerPair,
    WidebandBarrageBlocker,
    analyze_spurs,
    apply_evb_overlays,
    check_masthead_feasibility,
    compute_budget,
    compute_supply_rail_rollup,
    deembed_2x_thru_audited,
    embed_chain_artifacts,
    evaluate_agc_sweep,
    evaluate_coherence,
    evaluate_cosite,
    evaluate_design_with_details,
    evaluate_lpi_audit,
    evaluate_scan_budget,
    evaluate_tdoa_budget,
    fork_design,
    level_chain_gain,
    load_cots_yaml,
    load_part,
    run_monte_carlo,
    run_oat_tornado,
    save_design_document,
    suggest_architectures,
    sweep_pll_loop_bw,
    synthesize_gain_distribution,
)
from corede.engine.stage_evidence import apply_bench_nf_update, apply_s2p_same_part, parse_nf_table_csv_bytes

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
WS_DIR = OUT_DIR / "workspace"
PARTS_DIR = OUT_DIR / "parts"
COTS_DIR = REPO_ROOT / "src" / "corede" / "parts" / "cots"
EVB_DIR = REPO_ROOT / "src" / "corede" / "parts" / "evb"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


def _make_adc_s1p_load() -> Path:
    return FIXTURES_DIR / "adc_load_rc.s1p"


def _std_rails_rf() -> list[SupplyRail]:
    return [SupplyRail(rail_name="VDD_5V_RF", voltage_v=5.0, current_ma=140.0, regulator_efficiency=0.88)]


def _std_rails_if() -> list[SupplyRail]:
    return [SupplyRail(rail_name="VDD_5V_RF", voltage_v=5.0, current_ma=160.0, regulator_efficiency=0.88)]


def _std_rails_adc() -> list[SupplyRail]:
    return [
        SupplyRail(rail_name="AVDD_1V8", voltage_v=1.8, current_ma=900.0, regulator_efficiency=0.85),
        SupplyRail(rail_name="DVDD_1V0", voltage_v=1.0, current_ma=1100.0, regulator_efficiency=0.82),
    ]


def _make_16ch_lo_tree(
    lo_id: str,
    f_source_hz: float,
    *,
    mult_factor: int = 1,
    buffered: bool = True,
    div_factor: int = 1,
    div_post_split: bool = False,
) -> LOTree:
    pll = ParametricPLL(
        ref_floor_dbc_hz=-152.0,
        fom_dbc_hz=-230.0,
        f_loop_hz=350e3,
        vco_pn_1mhz_dbc_hz=-130.0,
        broadband_floor_dbc_hz=-162.0,
        k_lock=3.5,
    )
    lo_src = GenericLO(
        f"{lo_id}_src",
        name=f"{lo_id.upper()} PLL",
        freq_hz=f_source_hz,
        power_dbm=10.0,
    ).model_copy(
        update={
            "parametric_pll": pll,
            "ping_pong_lo": True,
            "ping_pong_switch_time_s": 1.5e-6,
        }
    )
    pre_stages = []
    if div_factor > 1 and not div_post_split:
        pre_stages.append(GenericDivider(f"{lo_id}_pre_div", factor=div_factor, gain_db=0.0))
    if mult_factor > 1:
        pre_stages.append(
            GenericMultiplier(
                f"{lo_id}_pre_mult",
                factor=mult_factor,
                conversion_loss_db=10.0,
                subharmonic_rejection_dbc=26.0,
            )
        )
    if buffered:
        pre_stages.append(GenericLOBuffer(f"{lo_id}_drv", gain_db=16.0, p_sat_dbm=24.0, reverse_isolation_db=45.0))

    branches = []
    for i in range(16):
        br_stages = []
        if buffered:
            br_stages.append(GenericLOBuffer(f"{lo_id}_buf_{i+1}", gain_db=14.0, p_sat_dbm=18.0, reverse_isolation_db=42.0))
        if div_factor > 1 and div_post_split:
            br_stages.append(GenericDivider(f"{lo_id}_div_{i+1}", factor=div_factor, gain_db=0.0))
        branches.append(
            LOBranch(
                channel_id=f"ch{i+1}",
                stages=br_stages,
                path_delay_s=0.12e-9 + (i % 4) * 1.5e-12,
            )
        )

    return LOTree(
        id=f"{lo_id}_tree_16ch",
        name=f"16-Way {lo_id.upper()} Distribution",
        lo_id=lo_id,
        source=lo_src,
        pre_splitter_stages=pre_stages,
        splitter=GenericSplitter(f"{lo_id}_split16", n_ways=16, excess_loss_db=1.5, port_isolation_db=24.0),
        branches=branches,
    )


def _make_cal_tree(*, isolated: bool = True) -> CalTree:
    return CalTree(
        id="cal_aether_16ch",
        name="16-Ch Internal Cal Injection",
        coupler=GenericCoupler("cal_cpl", coupling_db=20.0, directivity_db=20.0, thru_loss_db=0.45),
        antenna_isolated_during_cal=isolated,
        cal_term_vswr=1.15,
        antenna_iso_switch_db=50.0,
        switch_repeatability_deg=0.22,
        cal_cable_skew_ps=2.0,
        cal_snr_db=44.0,
        antenna_manifold_error_deg=1.1,
        antenna_to_coupler_cable_m=0.5,
        antenna_to_coupler_tempco_ppm_per_c=25.0,
        platform_heading_error_deg=0.2,
    )


def _save_doc(doc: DesignDocument, filename: str) -> DesignDocument:
    save_design_document(doc, WS_DIR / filename, embed_external_artifacts=True)
    return doc


def main() -> None:
    WS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # 1. Top-Down Budget, Masthead Feasibility & Architecture Synthesis
    # -----------------------------------------------------------------------
    full_spec = RequirementSpec(
        name="AETHER-40X Full-Span (0.5 MHz - 40 GHz)",
        f_min_hz=0.5e6,
        f_max_hz=40.0e9,
        rtbw_hz=2.0e9,
        rbw_hz=200.0,
        target_mds_dbm=-134.0,
        target_field_uv_m=3.0,
        ref_snr_db=10.0,
        sfdr3_db=80.0,
        sfdr2_db=72.0,
        fixed_spur_sfdr_db=76.0,
        image_rejection_db=70.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        pulse_width_s=15e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=16,
        target_elint_mds_dbm=-74.0,
    )
    bands = [
        BandSpec(band_id="b1_hf_vhf", f_low_hz=0.5e6, f_high_hz=120e6, max_blocker_dbm=0.0, target_field_uv_m=3.0, n_points=11),
        BandSpec(band_id="b2_lsc", f_low_hz=120e6, f_high_hz=6.0e9, max_blocker_dbm=-5.0, target_mds_dbm=-134.0, n_points=15),
        BandSpec(band_id="b3_xku", f_low_hz=6.0e9, f_high_hz=18.0e9, max_blocker_dbm=-5.0, target_mds_dbm=-134.0, n_points=15),
        BandSpec(band_id="b4_kka", f_low_hz=18.0e9, f_high_hz=40.0e9, max_blocker_dbm=-5.0, target_mds_dbm=-134.0, n_points=15),
    ]
    ant_urban = Antenna(id="ant1", name="Wideband Array Element", vswr=2.5, gain_type="ieee", gain_db=2.0, t_ant_mode="urban")
    adc_6g4 = ADC(
        id="adc_6g4",
        name="6.4 GSPS Direct-RF ADC",
        fs_hz=6.4e9,
        v_fs_pp_v=1.6,
        z_in_diff_ohm=100.0,
        r_in_diff_ohm=100.0,
        c_in_diff_f=0.2e-12,
        nsd_dbfs_hz=-152.0,
        enob=10.0,
        sigma_t_int_s=35e-15,
        f_adc_bw_hz=8.0e9,
        sfdr_db=78.0,
        n_interleave=4,
        offset_spur_dbfs=-76.0,
        gain_mismatch_db=0.05,
        timing_skew_rms_s=90e-15,
        dither_power_dbfs=-22.0,
        dither_crest_db=6.0,
        dither_band_hz=(3.05e9, 3.15e9),
        dc_power_w=3.7,
        power_rails=_std_rails_adc(),
    )
    feed_20m = [
        GenericSurgeArrestor("sa1", insertion_loss_db=0.35, vswr=1.2),
        CoaxCable("coax20", length_m=20.0, alpha_skin_db_per_m_sqrt_ghz=0.25, alpha_diel_db_per_m_ghz=0.06, dc_resistance_ohm_per_m=0.03),
        GenericBiasTee("bt1", insertion_loss_db=0.5, vswr=1.2, dc_resistance_ohm=0.5).model_copy(update={"i_max_a": 0.5}),
    ]
    budget = compute_budget(
        full_spec,
        bands=bands,
        antenna=ant_urban,
        adc=adc_6g4,
        feed_stages=feed_20m,
        temp_gain_swing_db=5.0,
    )
    mast_40g = check_masthead_feasibility(
        feed_20m,
        np.linspace(18e9, 40e9, 9),
        max_nf_budget_db=6.0,
        lna_min_nf_db=2.0,
        lna_current_a=0.25,
        supply_v=5.0,
        min_lna_v=3.8,
    )
    try:
        suggestions_full = suggest_architectures(full_spec, max_blocker_dbm=-5.0)
        summary["suggest_full_span"] = [
            {"kind": s.architecture_kind, "title": s.title, "nyquist_collisions": len(s.nyquist_collisions_hz), "notes": s.notes}
            for s in suggestions_full
        ]
    except Exception as exc:
        summary["suggest_full_span_error"] = f"{type(exc).__name__}: {exc}"
    summary["budget"] = {
        bid: {
            "external_noise_limited": b.external_noise_limited,
            "t_ant_k_range": [float(np.min(b.t_ant_k)), float(np.max(b.t_ant_k))],
            "max_nf_db_range": [float(np.min(b.max_nf_db)), float(np.max(b.max_nf_db))],
            "g_min_db": [float(np.min(b.g_min_db)), float(np.max(b.g_min_db))] if b.g_min_db is not None else None,
            "g_max_db": [float(np.min(b.g_max_db)), float(np.max(b.g_max_db))] if b.g_max_db is not None else None,
            "required_agc_dr_db": b.required_agc_dr_db,
            "nyquist_collisions_hz": b.nyquist_collisions_hz,
            "elint_b_det_hz": b.elint_b_det_hz,
            "warnings": [w.code for w in b.warnings],
        }
        for bid, b in budget.bands.items()
    }
    summary["masthead_40g"] = {
        "feed_loss_max_db": mast_40g.feed_loss_max_db,
        "total_dc_drop_v": mast_40g.total_dc_drop_v,
        "masthead_lna_required": mast_40g.masthead_lna_required,
        "warnings": [w.code for w in mast_40g.warnings],
    }

    # Common scenario defaults
    all_corners = (-40.0, 25.0, 85.0)
    conserv_coh = ConservatismConfig(
        linearity_mode="coherent",
        temp_corner="worst",
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
    )

    # -----------------------------------------------------------------------
    # 2. Band 1: HF / Low-VHF (0.5 - 120 MHz, 80 MHz RTBW, 16 Ant / 16 Ch)
    # -----------------------------------------------------------------------
    b1_spec = RequirementSpec(
        name="AETHER Band 1 HF/VHF (0.5-120 MHz)",
        f_min_hz=0.5e6,
        f_max_hz=120e6,
        rtbw_hz=80e6,
        rbw_hz=200.0,
        target_mds_dbm=-110.0,
        target_field_uv_m=3.0,
        ref_snr_db=10.0,
        sfdr3_db=80.0,
        sfdr2_db=75.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
    )
    adc_hf = ADC(
        id="adc_hf",
        name="500 MSPS 16-bit HF ADC",
        fs_hz=500e6,
        v_fs_pp_v=2.0,
        z_in_diff_ohm=100.0,
        r_in_diff_ohm=100.0,
        c_in_diff_f=0.5e-12,
        nsd_dbfs_hz=-158.0,
        enob=11.5,
        sigma_t_int_s=40e-15,
        f_adc_bw_hz=500e6,
        sfdr_db=85.0,
        dc_power_w=1.8,
        power_rails=_std_rails_adc(),
    )
    ant_hf_ieee = Antenna(id="ant1", name="HF/VHF Whip/Loop", vswr=2.5, gain_type="ieee", gain_db=0.0, t_ant_mode="urban")
    lna_hf = GenericLNA(
        "lna1",
        name="HF/VHF High-IP3 LNA",
        gain_db=16.0,
        nf_db=1.8,
        iip3_dbm=32.0,
        iip2_dbm=65.0,
        p1db_dbm=18.0,
        p_max_cw_dbm=28.0,
        dc_power_w=0.7,
    ).model_copy(update={"gain_tempco_db_per_c": -0.012, "nf_tempco_db_per_c": 0.004, "power_rails": _std_rails_rf()})
    b1_shelter_stages = [
        GenericSurgeArrestor("sa1", name="EMP Arrestor", insertion_loss_db=0.2, vswr=1.15),
        CoaxCable("coax20", name="20 m Mast Coax", length_m=20.0, alpha_skin_db_per_m_sqrt_ghz=0.25, dc_resistance_ohm_per_m=0.03),
        GenericBiasTee("bt1", name="Bias-Tee", insertion_loss_db=0.35, vswr=1.15, f_low_cutoff_hz=0.2e6),
        ButterworthFilter("lpf_hf", name="130 MHz Roofing LPF", f_low_hz=0.4e6, f_high_hz=130e6, order=5, insertion_loss_db=1.0),
        GenericLimiter("lim1", name="HF PIN Limiter", insertion_loss_db=0.35, clamping_threshold_dbm=16.0, p_max_cw_dbm=43.0),
        lna_hf,
        GenericDSA("dsa1", name="HF AGC DSA", attenuation_db=4.0, min_loss_db=0.6, step_db=0.5, iip3_dbm=55.0),
        GenericBalun("bal1", name="1:2 ADC Balun", impedance_ratio_nz=2.0, insertion_loss_db=0.6, vswr=1.15),
    ]
    b1_shelter_chain = Chain(name="Aether-Band1-HF-Shelter", stages=b1_shelter_stages, antenna=ant_hf_ieee, adc=adc_hf, rbw_hz=200.0, rtwb_hz=80e6 if False else 80e6, snr_min_db=10.0)
    by_id_b1 = {s.id: s for s in b1_shelter_stages}
    b1_masthead_chain = b1_shelter_chain.model_copy(
        update={
            "name": "Aether-Band1-HF-MastHead",
            "stages": [by_id_b1[k] for k in ["sa1", "lim1", "lna1", "coax20", "bt1", "lpf_hf", "dsa1", "bal1"]],
        }
    )

    b1_agc = [
        AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
        AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
        AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
    ]
    b1_coh = CoherenceSetup(
        n_antennas=16,
        n_channels=16,
        baseline_m=2.5,
        array_geometry="uca",
        agc_mode="ganged",
        per_channel_rf_delay_s=[0.0] * 15 + [50e-12],
        per_channel_clock_skew_ps=[0.0] * 15 + [1.2],
        clock_skew_tempco_ps_per_c=0.02,
        adc_clk_tree=_make_16ch_lo_tree("adc_clk", 500e6),
        cal_tree=_make_cal_tree(isolated=True),
        tdoa_clock_sync_ns=10.0,
        tdoa_signal_bw_hz=80e6,
    )
    b1_reqs = DesignRequirements(
        spec=b1_spec,
        enabled_targets=["MDS", "FIELD_SENSITIVITY", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
        max_rf_delay_phase_deg=2.0,
        rf_delay_rtbw_hz=80e6,
        min_adc_headroom_db=6.0,
        target_temp_scopes_c={
            "MDS": [-40.0, 85.0],
            "FIELD_SENSITIVITY": [-40.0, 85.0],
            "SFDR3": [-40.0, 85.0],
            "RF_DELAY_PHASE": [-40.0, 85.0],
            "ADC_CLIPPING_HEADROOM": [-40.0, 85.0],
        },
    )
    b1_scen = EvaluationScenario(
        f_min_hz=0.5e6,
        f_max_hz=120e6,
        n_points=25,
        grid_mode="adaptive",
        rbw_hz=200.0,
        rtbw_hz=80e6,
        snr_min_db=10.0,
        temp_c=25.0,
        temp_corners_c=list(all_corners),
        coherence_temp_corners_c=list(all_corners),
        max_blocker_dbm=0.0,
        blocker_eval_mode="agc_mitigated",
        linearity_mode="coherent",
        conservatism=conserv_coh,
    )
    doc_b1_sh = _save_doc(
        DesignDocument(
            name="Aether-Band1-HF-Shelter",
            chain=b1_shelter_chain,
            requirements=b1_reqs,
            scenario=b1_scen,
            coherence=b1_coh,
            agc_states=b1_agc,
            sensitivity_state_name="high_gain",
            blocker_state_name="blocker_survival",
            audit_settings=AuditSettings(mc_trials=1000, reva_target_metric="MDS"),
        ),
        "Aether-Band1-HF-Shelter.corede.json",
    )
    doc_b1_mh = _save_doc(
        fork_design(doc_b1_sh, new_name="Aether-Band1-HF-MastHead").model_copy(update={"chain": b1_masthead_chain}),
        "Aether-Band1-HF-MastHead.corede.json",
    )

    # -----------------------------------------------------------------------
    # 3. Band 2: VHF/UHF/L/S/C (120 MHz - 6.0 GHz, 1.0 GHz RTBW, 16/16 & 32/16)
    # -----------------------------------------------------------------------
    b2_spec = RequirementSpec(
        name="AETHER Band 2 L/S/C (0.12-6.0 GHz)",
        f_min_hz=120e6,
        f_max_hz=6.0e9,
        rtbw_hz=1.0e9,
        rbw_hz=200.0,
        target_mds_dbm=-134.0,
        ref_snr_db=10.0,
        sfdr3_db=80.0,
        sfdr2_db=72.0,
        fixed_spur_sfdr_db=76.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
    )
    adc_b2 = adc_6g4.model_copy(update={"s1p_path": _make_adc_s1p_load()})
    presel_b2 = GenericSwitchedBank(
        "presel_b2",
        name="0.12-6 GHz Sub-Octave Bank",
        branches=[
            FilterBranch(branch_id="b2_1", f_low_hz=120e6, f_high_hz=500e6, stages=[ButterworthFilter("bpf_b2_1", f_low_hz=110e6, f_high_hz=520e6, order=5, insertion_loss_db=1.2)]),
            FilterBranch(branch_id="b2_2", f_low_hz=500e6, f_high_hz=1.5e9, stages=[ButterworthFilter("bpf_b2_2", f_low_hz=480e6, f_high_hz=1.55e9, order=5, insertion_loss_db=1.4)]),
            FilterBranch(branch_id="b2_3", f_low_hz=1.5e9, f_high_hz=3.1e9, stages=[ButterworthFilter("bpf_b2_3", f_low_hz=1.45e9, f_high_hz=3.15e9, order=5, insertion_loss_db=1.6)]),
            FilterBranch(branch_id="b2_4", f_low_hz=3.1e9, f_high_hz=6.0e9, stages=[ButterworthFilter("bpf_b2_4", f_low_hz=3.05e9, f_high_hz=6.1e9, order=5, insertion_loss_db=1.8)]),
        ],
        switch_loss_db=0.7,
        switch_isolation_db=52.0,
        c_junc_f=0.05e-12,
    )
    lna_b2_1 = GenericLNA(
        "lna1",
        name="Mast-Head LNA (0.1-6G)",
        gain_db=20.0,
        nf_db=1.2,
        iip3_dbm=16.0,
        iip2_dbm=45.0,
        p1db_dbm=4.0,
        p_max_cw_dbm=20.0,
        dc_power_w=0.65,
    ).model_copy(update={"gain_tempco_db_per_c": -0.014, "nf_tempco_db_per_c": 0.005, "am_pm_deg_at_p1db": 2.5, "power_rails": _std_rails_rf()})
    lna_b2_2 = GenericLNA(
        "lna2",
        name="ADC Driver Amp",
        gain_db=18.0,
        nf_db=2.2,
        iip3_dbm=28.0,
        iip2_dbm=56.0,
        p1db_dbm=17.0,
        p_max_cw_dbm=25.0,
        dc_power_w=0.85,
    ).model_copy(update={"gain_tempco_db_per_c": -0.01, "nf_tempco_db_per_c": 0.004, "power_rails": _std_rails_rf()})
    b2_drf_chain = Chain(
        name="Aether-Band2-LSC-DirectRF",
        antenna=ant_urban,
        adc=adc_b2,
        rbw_hz=200.0,
        rtbw_hz=1.0e9,
        snr_min_db=10.0,
        stages=[
            GenericSurgeArrestor("sa1", insertion_loss_db=0.25, vswr=1.15),
            GenericLimiter("lim1", insertion_loss_db=0.5, clamping_threshold_dbm=12.0, p_max_cw_dbm=40.0),
            lna_b2_1,
            CoaxCable("coax10", length_m=10.0, alpha_skin_db_per_m_sqrt_ghz=0.22, dc_resistance_ohm_per_m=0.025),
            presel_b2,
            GenericDSA("dsa1", attenuation_db=2.0, min_loss_db=0.8, step_db=0.5, iip3_dbm=52.0),
            lna_b2_2,
            GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
        ],
    )

    # Tuned-IF Single-Superhet Band 2
    adc_b2_if = ADC(
        id="adc_b2_if",
        name="3.0 GSPS IF ADC",
        fs_hz=3.0e9,
        v_fs_pp_v=1.8,
        z_in_diff_ohm=100.0,
        r_in_diff_ohm=100.0,
        c_in_diff_f=0.2e-12,
        s1p_path=_make_adc_s1p_load(),
        nsd_dbfs_hz=-154.0,
        enob=10.5,
        sigma_t_int_s=40e-15,
        f_adc_bw_hz=4.0e9,
        sfdr_db=80.0,
        n_interleave=2,
        dc_power_w=2.4,
        power_rails=_std_rails_adc(),
    )
    mix_b2 = GenericMixer(
        "mix1",
        name="Band2 Tuned-IF Mixer",
        lo_mode="tuned_if",
        if_freq_hz=1.8e9,
        lo_freq_hz=4.2e9,
        lo_side="high",
        conversion_gain_db=-7.0,
        nf_db=7.5,
        nf_spec_type="ssb",
        r_irm_db=22.0,
        iip3_dbm=23.0,
        iip2_dbm=55.0,
        p1db_dbm=13.0,
    ).model_copy(update={"lo_source": GenericLO("lo1_b2", freq_hz=4.2e9, power_dbm=13.0).model_copy(update={"parametric_pll": ParametricPLL(f_loop_hz=350e3), "ping_pong_lo": True})})
    b2_sh_chain = Chain(
        name="Aether-Band2-LSC-Superhet",
        antenna=ant_urban,
        adc=adc_b2_if,
        rbw_hz=200.0,
        rtbw_hz=1.0e9,
        snr_min_db=10.0,
        stages=[
            GenericSurgeArrestor("sa1", insertion_loss_db=0.25, vswr=1.15),
            GenericLimiter("lim1", insertion_loss_db=0.5, clamping_threshold_dbm=12.0, p_max_cw_dbm=40.0),
            lna_b2_1,
            CoaxCable("coax10", length_m=10.0, alpha_skin_db_per_m_sqrt_ghz=0.22, dc_resistance_ohm_per_m=0.025),
            presel_b2,
            mix_b2,
            ButterworthFilter("if_bpf", name="1.8 GHz IF Filter", f_low_hz=1.25e9, f_high_hz=2.35e9, order=5, insertion_loss_db=1.4),
            GenericDSA("dsa1", attenuation_db=2.0, min_loss_db=0.8, step_db=0.5, iip3_dbm=52.0),
            lna_b2_2,
            GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
        ],
    )
    b2_agc = [
        AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
        AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
        AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
    ]
    b2_coh_16 = CoherenceSetup(
        n_antennas=16,
        n_channels=16,
        baseline_m=0.5,
        array_geometry="uca",
        agc_mode="ganged",
        per_channel_rf_delay_s=[0.0] * 15 + [4.5e-12],
        per_channel_clock_skew_ps=[0.0] * 15 + [1.2],
        clock_skew_tempco_ps_per_c=0.02,
        lo1_tree=_make_16ch_lo_tree("lo1", 4.2e9),
        adc_clk_tree=_make_16ch_lo_tree("adc_clk", 3.0e9),
        cal_tree=_make_cal_tree(isolated=True),
        tdoa_clock_sync_ns=10.0,
        tdoa_signal_bw_hz=1.0e9,
    )
    b2_coh_32 = b2_coh_16.model_copy(update={"n_antennas": 32, "n_channels": 16, "target_doppler_hz": 2500.0, "dwell_time_s": 1e-3, "mux_switch_time_s": 10e-6})
    b2_reqs = DesignRequirements(
        spec=b2_spec,
        enabled_targets=["MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
        max_rf_delay_phase_deg=2.0,
        rf_delay_rtbw_hz=1.0e9,
        min_adc_headroom_db=6.0,
        target_temp_scopes_c={k: [-40.0, 85.0] for k in ["MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"]},
    )
    b2_scen = EvaluationScenario(
        f_min_hz=120e6,
        f_max_hz=6.0e9,
        n_points=31,
        grid_mode="adaptive",
        rbw_hz=200.0,
        rtbw_hz=1.0e9,
        snr_min_db=10.0,
        temp_c=25.0,
        temp_corners_c=list(all_corners),
        coherence_temp_corners_c=list(all_corners),
        max_blocker_dbm=-5.0,
        blocker_eval_mode="agc_mitigated",
        linearity_mode="coherent",
        conservatism=conserv_coh,
    )
    doc_b2_drf = _save_doc(
        DesignDocument(
            name="Aether-Band2-LSC-DirectRF",
            chain=b2_drf_chain,
            requirements=b2_reqs,
            scenario=b2_scen,
            coherence=b2_coh_16.model_copy(update={"lo1_tree": None, "adc_clk_tree": _make_16ch_lo_tree("adc_clk", 6.4e9)}),
            agc_states=b2_agc,
            sensitivity_state_name="high_gain",
            blocker_state_name="blocker_survival",
            audit_settings=AuditSettings(mc_trials=1000, reva_target_metric="NF_IEEE"),
        ),
        "Aether-Band2-LSC-DirectRF.corede.json",
    )
    doc_b2_sh = _save_doc(
        DesignDocument(
            name="Aether-Band2-LSC-Superhet",
            chain=b2_sh_chain,
            requirements=b2_reqs,
            scenario=b2_scen,
            coherence=b2_coh_16,
            agc_states=b2_agc,
            sensitivity_state_name="high_gain",
            blocker_state_name="blocker_survival",
            audit_settings=AuditSettings(mc_trials=1000, reva_target_metric="NF_IEEE"),
        ),
        "Aether-Band2-LSC-Superhet.corede.json",
    )
    doc_b2_32 = _save_doc(
        fork_design(doc_b2_sh, new_name="Aether-Band2-32Ant16Ch").model_copy(update={"coherence": b2_coh_32}),
        "Aether-Band2-32Ant16Ch.corede.json",
    )

    # -----------------------------------------------------------------------
    # 4. Band 3: X/Ku-Band (6.0 - 18.0 GHz, 1.5 GHz RTBW, 15 ns Pulsed-ELINT)
    # -----------------------------------------------------------------------
    b3_spec = RequirementSpec(
        name="AETHER Band 3 X/Ku (6-18 GHz)",
        f_min_hz=6.0e9,
        f_max_hz=18.0e9,
        rtbw_hz=1.5e9,
        rbw_hz=200.0,
        target_mds_dbm=-134.0,
        target_elint_mds_dbm=-74.0,
        ref_snr_db=10.0,
        sfdr3_db=80.0,
        sfdr2_db=72.0,
        fixed_spur_sfdr_db=76.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        pulse_width_s=15e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=16,
    )
    ant_mw = Antenna(id="ant1", name="6-18 GHz Array Element", vswr=2.2, gain_type="ieee", gain_db=3.0, t_ant_mode="ieee_290k")
    adc_b3 = ADC(
        id="adc_b3",
        name="4.0 GSPS IF ADC",
        fs_hz=4.0e9,
        v_fs_pp_v=1.8,
        z_in_diff_ohm=100.0,
        r_in_diff_ohm=100.0,
        c_in_diff_f=0.2e-12,
        s1p_path=_make_adc_s1p_load(),
        nsd_dbfs_hz=-154.0,
        enob=10.5,
        sigma_t_int_s=40e-15,
        f_adc_bw_hz=5.0e9,
        sfdr_db=78.0,
        n_interleave=4,
        offset_spur_dbfs=-78.0,
        gain_mismatch_db=0.05,
        timing_skew_rms_s=100e-15,
        dither_power_dbfs=-22.0,
        dither_crest_db=6.0,
        dither_band_hz=(1.92e9, 1.98e9),
        dc_power_w=2.8,
        power_rails=_std_rails_adc(),
    )
    presel_b3 = GenericSwitchedBank(
        "presel_b3",
        name="6-18 GHz Sub-Octave Bank",
        branches=[
            FilterBranch(branch_id="b3_1", f_low_hz=6.0e9, f_high_hz=10.5e9, stages=[ButterworthFilter("bpf_b3_1", f_low_hz=5.8e9, f_high_hz=10.7e9, order=5, insertion_loss_db=1.6)]),
            FilterBranch(branch_id="b3_2", f_low_hz=10.5e9, f_high_hz=18.0e9, stages=[ButterworthFilter("bpf_b3_2", f_low_hz=10.3e9, f_high_hz=18.2e9, order=5, insertion_loss_db=1.9)]),
        ],
        switch_loss_db=0.8,
        switch_isolation_db=50.0,
        c_junc_f=0.04e-12,
    )
    lna_b3_param = GenericLNA(
        "lna1",
        name="Ku-Band Parametric LNA",
        gain_db=22.0,
        nf_db=1.5,
        iip3_dbm=14.0,
        iip2_dbm=42.0,
        p1db_dbm=3.0,
        p_max_cw_dbm=18.0,
        dc_power_w=0.55,
    ).model_copy(update={"gain_tempco_db_per_c": -0.015, "nf_tempco_db_per_c": 0.006, "power_rails": _std_rails_rf()})
    if2_amp_param = GenericLNA(
        "if2_amp",
        name="IF2 Driver Amp",
        gain_db=18.0,
        nf_db=2.2,
        iip3_dbm=26.0,
        iip2_dbm=54.0,
        p1db_dbm=15.0,
        dc_power_w=0.8,
    )

    mix1_b3 = GenericMixer(
        "mix1",
        name="RF->6G IF1 Mixer",
        lo_mode="tuned_if",
        if_freq_hz=6.0e9,
        lo_freq_hz=18.0e9,
        lo_side="high",
        conversion_gain_db=-7.5,
        nf_db=8.0,
        nf_spec_type="ssb",
        r_irm_db=22.0,
        iip3_dbm=22.0,
        iip2_dbm=52.0,
        p1db_dbm=12.0,
    ).model_copy(update={"lo_source": GenericLO("lo1_b3", freq_hz=18.0e9, power_dbm=13.0).model_copy(update={"parametric_pll": ParametricPLL(f_loop_hz=350e3), "ping_pong_lo": True})})
    mix2_b3 = GenericMixer(
        "mix2",
        name="6G IF1->1.5G IF2 Mixer",
        lo_mode="fixed_lo",
        lo_freq_hz=4.5e9,
        lo_side="low",
        conversion_gain_db=-7.0,
        nf_db=7.5,
        nf_spec_type="ssb",
        r_irm_db=22.0,
        iip3_dbm=24.0,
        iip2_dbm=55.0,
        p1db_dbm=13.0,
    )
    b3_sh_chain = Chain(
        name="Aether-Band3-XKu-SingleSuperhet",
        antenna=ant_mw,
        adc=adc_b3,
        rbw_hz=200.0,
        rtbw_hz=1.5e9,
        snr_min_db=10.0,
        stages=[
            GenericSurgeArrestor("sa1", insertion_loss_db=0.3, vswr=1.2),
            GenericLimiter("lim1", insertion_loss_db=0.6, clamping_threshold_dbm=12.0, p_max_cw_dbm=38.0),
            lna_b3_param,
            presel_b3,
            GenericMixer(
                "mix1",
                name="RF->2.5G IF1 Mixer",
                lo_mode="tuned_if",
                if_freq_hz=2.5e9,
                lo_freq_hz=14.5e9,
                lo_side="high",
                conversion_gain_db=-7.5,
                nf_db=8.0,
                nf_spec_type="ssb",
                r_irm_db=22.0,
                iip3_dbm=22.0,
                iip2_dbm=52.0,
                p1db_dbm=12.0,
            ),
            ButterworthFilter("if_bpf", name="2.5 GHz IF Filter", f_low_hz=1.7e9, f_high_hz=3.3e9, order=5, insertion_loss_db=1.5),
            GenericDSA("dsa1", attenuation_db=2.0, min_loss_db=0.8, step_db=0.5, iip3_dbm=52.0),
            if2_amp_param,
            GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
        ],
    )
    b3_dual_rev1_chain = Chain(
        name="Aether-Band3-XKu-DualSuperhet-Rev1",
        antenna=ant_mw,
        adc=adc_b3,
        rbw_hz=200.0,
        rtbw_hz=1.5e9,
        snr_min_db=10.0,
        stages=[
            GenericSurgeArrestor("sa1", insertion_loss_db=0.3, vswr=1.2),
            GenericLimiter("lim1", insertion_loss_db=0.6, clamping_threshold_dbm=12.0, p_max_cw_dbm=38.0),
            lna_b3_param,
            presel_b3,
            mix1_b3,
            ButterworthFilter("if1_bpf", name="6 GHz IF1 BPF", f_low_hz=5.1e9, f_high_hz=6.9e9, order=5, insertion_loss_db=1.6),
            mix2_b3,
            ButterworthFilter("if2_bpf", name="1.5 GHz IF2 BPF", f_low_hz=0.7e9, f_high_hz=2.3e9, order=5, insertion_loss_db=1.3),
            GenericDSA("dsa1", attenuation_db=2.0, min_loss_db=0.8, step_db=0.5, iip3_dbm=52.0),
            if2_amp_param,
            GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
        ],
    )

    b3_agc = [
        AGCState(name="high_gain", dsa_attenuations_db={"dsa1": 0.0}),
        AGCState(name="mid_atten", dsa_attenuations_db={"dsa1": 12.0}),
        AGCState(name="blocker_survival", dsa_attenuations_db={"dsa1": 24.0}, bypassed_stage_ids=["lna1"]),
    ]
    b3_coh = CoherenceSetup(
        n_antennas=16,
        n_channels=16,
        baseline_m=0.35,
        array_geometry="uca",
        agc_mode="ganged",
        per_channel_rf_delay_s=[0.0] * 15 + [3.2e-12],
        per_channel_clock_skew_ps=[0.0] * 15 + [1.2],
        clock_skew_tempco_ps_per_c=0.02,
        lo1_tree=_make_16ch_lo_tree("lo1", 18.0e9),
        lo2_tree=_make_16ch_lo_tree("lo2", 4.5e9),
        adc_clk_tree=_make_16ch_lo_tree("adc_clk", 4.0e9),
        cal_tree=_make_cal_tree(isolated=True),
        tdoa_clock_sync_ns=10.0,
        tdoa_signal_bw_hz=1.5e9,
    )
    b3_reqs = DesignRequirements(
        spec=b3_spec,
        enabled_targets=["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
        max_rf_delay_phase_deg=2.0,
        rf_delay_rtbw_hz=1.5e9,
        min_adc_headroom_db=6.0,
        target_temp_scopes_c={k: [-40.0, 85.0] for k in ["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"]},
    )
    b3_scen_same = EvaluationScenario(
        f_min_hz=6.0e9,
        f_max_hz=18.0e9,
        n_points=25,
        grid_mode="adaptive",
        rbw_hz=200.0,
        rtbw_hz=1.5e9,
        snr_min_db=10.0,
        temp_c=25.0,
        temp_corners_c=list(all_corners),
        coherence_temp_corners_c=list(all_corners),
        max_blocker_dbm=-5.0,
        blocker_eval_mode="same_state",
        linearity_mode="coherent",
        conservatism=conserv_coh,
    )
    b3_scen_agc = b3_scen_same.model_copy(update={"blocker_eval_mode": "agc_mitigated"})

    doc_b3_sh = _save_doc(
        DesignDocument(
            name="Aether-Band3-XKu-SingleSuperhet",
            chain=b3_sh_chain,
            requirements=b3_reqs,
            scenario=b3_scen_agc,
            coherence=b3_coh.model_copy(update={"lo2_tree": None}),
            agc_states=b3_agc,
            sensitivity_state_name="high_gain",
            blocker_state_name="blocker_survival",
            audit_settings=AuditSettings(mc_trials=1000, reva_target_metric="NF_IEEE"),
        ),
        "Aether-Band3-XKu-SingleSuperhet.corede.json",
    )
    doc_b3_rev1 = _save_doc(
        DesignDocument(
            name="Aether-Band3-XKu-DualSuperhet-Rev1",
            chain=b3_dual_rev1_chain,
            requirements=b3_reqs,
            scenario=b3_scen_same,
            coherence=b3_coh,
            agc_states=b3_agc,
            sensitivity_state_name="high_gain",
            blocker_state_name="blocker_survival",
            audit_settings=AuditSettings(mc_trials=1000, reva_target_metric="NF_IEEE"),
        ),
        "Aether-Band3-XKu-DualSuperhet-Rev1.corede.json",
    )

    # Fork Rev1 -> Rev2-HW and upgrade with bundled .s2p + bench NF CSV
    rev2_fork = fork_design(doc_b3_rev1, new_name="Aether-Band3-XKu-DualSuperhet-Rev2-HW")
    cots_lna = load_cots_yaml(COTS_DIR / "lna_wb_2_18g.yaml").model_copy(
        update={
            "id": "lna1",
            "power_rails": _std_rails_rf(),
            "gain_tempco_db_per_c": -0.015,
            "nf_tempco_db_per_c": 0.006,
        }
    )
    nf_bytes = (EVB_DIR / "lna_wb_2_18g_nf.csv").read_bytes()
    nf_rows = parse_nf_table_csv_bytes(nf_bytes)
    cots_if1_bpf = load_cots_yaml(COTS_DIR / "bpf_if1_6g.yaml").model_copy(update={"id": "if1_bpf"})
    cots_if2_amp = load_cots_yaml(COTS_DIR / "lna_if_driver.yaml").model_copy(update={"id": "if2_amp", "power_rails": _std_rails_if()})
    rev2_stages = []
    for st in rev2_fork.chain.stages:
        if st.id == "lna1":
            rev2_stages.append(cots_lna)
        elif st.id == "if1_bpf":
            rev2_stages.append(cots_if1_bpf)
        elif st.id == "if2_amp":
            rev2_stages.append(cots_if2_amp)
        else:
            rev2_stages.append(st)
    doc_b3_rev2_pre = rev2_fork.model_copy(
        update={
            "chain": rev2_fork.chain.model_copy(update={"name": "Aether-Band3-XKu-DualSuperhet-Rev2-HW", "stages": rev2_stages}),
            "scenario": b3_scen_agc,
        }
    )
    doc_b3_rev2_nf, _ = apply_bench_nf_update(
        doc_b3_rev2_pre,
        "lna1",
        nf_rows,
        source_condition="matched_50ohm",
        raw_csv_bytes=nf_bytes,
        csv_filename="lna_wb_2_18g_nf.csv",
    )
    doc_b3_rev2 = _save_doc(doc_b3_rev2_nf, "Aether-Band3-XKu-DualSuperhet-Rev2-HW.corede.json")

    # -----------------------------------------------------------------------
    # 5. Band 4: K/Ka-Band (18.0 - 40.0 GHz, 2.0 GHz RTBW, 15 ns Pulsed-ELINT)
    # -----------------------------------------------------------------------
    b4_spec = RequirementSpec(
        name="AETHER Band 4 K/Ka (18-40 GHz)",
        f_min_hz=18.0e9,
        f_max_hz=40.0e9,
        rtbw_hz=2.0e9,
        rbw_hz=200.0,
        target_mds_dbm=-134.0,
        target_elint_mds_dbm=-74.0,
        ref_snr_db=10.0,
        sfdr3_db=80.0,
        sfdr2_db=72.0,
        fixed_spur_sfdr_db=76.0,
        max_lpi_dbm=-95.0,
        temp_min_c=-40.0,
        temp_nom_c=25.0,
        temp_max_c=85.0,
        pulse_width_s=15e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=16,
    )
    adc_b4 = adc_b3.model_copy(
        update={
            "id": "adc_b4",
            "name": "5.0 GSPS IF2 ADC",
            "fs_hz": 5.0e9,
            "f_adc_bw_hz": 6.0e9,
            "dither_band_hz": (2.38e9, 2.46e9),
        }
    )
    lna_ka = load_cots_yaml(PARTS_DIR / "lna_ka_partial.yaml").model_copy(
        update={
            "id": "lna1",
            "power_rails": _std_rails_rf(),
            "gain_tempco_db_per_c": -0.016,
            "nf_tempco_db_per_c": 0.007,
        }
    )
    presel_b4 = GenericSwitchedBank(
        "presel_b4",
        name="18-40 GHz Sub-Octave Bank",
        branches=[
            FilterBranch(branch_id="b4_1", f_low_hz=18.0e9, f_high_hz=26.5e9, stages=[ButterworthFilter("bpf_b4_1", f_low_hz=17.5e9, f_high_hz=27.0e9, order=5, insertion_loss_db=1.8)]),
            FilterBranch(branch_id="b4_2", f_low_hz=26.5e9, f_high_hz=40.0e9, stages=[ButterworthFilter("bpf_b4_2", f_low_hz=26.0e9, f_high_hz=40.5e9, order=5, insertion_loss_db=2.2)]),
        ],
        switch_loss_db=1.0,
        switch_isolation_db=46.0,
        c_junc_f=0.03e-12,
    )
    mix1_b4 = GenericMixer(
        "mix1",
        name="Ka->6G IF1 Mixer (High-Side LO1 x4)",
        lo_mode="tuned_if",
        if_freq_hz=6.0e9,
        lo_freq_hz=36.0e9,
        lo_side="high",
        conversion_gain_db=-8.0,
        nf_db=8.5,
        nf_spec_type="ssb",
        r_irm_db=20.0,
        iip3_dbm=20.0,
        iip2_dbm=50.0,
        p1db_dbm=11.0,
    ).model_copy(
        update={
            "lo_multiplier": GenericMultiplier("lo1_x4", factor=4, subharmonic_rejection_dbc=25.0),
            "lo_source": GenericLO("lo1_b4", freq_hz=9.0e9, power_dbm=12.0).model_copy(update={"parametric_pll": ParametricPLL(f_loop_hz=450e3), "ping_pong_lo": True}),
        }
    )
    mix2_b4 = GenericMixer(
        "mix2",
        name="6G IF1->2.0G IF2 Mixer",
        lo_mode="fixed_lo",
        lo_freq_hz=4.0e9,
        lo_side="low",
        conversion_gain_db=-7.0,
        nf_db=7.5,
        nf_spec_type="ssb",
        r_irm_db=22.0,
        iip3_dbm=24.0,
        iip2_dbm=55.0,
        p1db_dbm=13.0,
    )
    b4_chain = Chain(
        name="Aether-Band4-KKa-DualSuperhet",
        antenna=Antenna(id="ant1", name="18-40 GHz Horn/Patch", vswr=2.3, gain_type="ieee", gain_db=4.0, t_ant_mode="ieee_290k"),
        adc=adc_b4,
        rbw_hz=200.0,
        rtbw_hz=2.0e9,
        snr_min_db=10.0,
        stages=[
            GenericSurgeArrestor("sa1", insertion_loss_db=0.4, vswr=1.25),
            GenericLimiter("lim1", insertion_loss_db=0.8, clamping_threshold_dbm=12.0, p_max_cw_dbm=36.0),
            lna_ka,
            presel_b4,
            mix1_b4,
            cots_if1_bpf,
            mix2_b4,
            ButterworthFilter("if2_bpf", name="2.0 GHz IF2 BPF", f_low_hz=0.9e9, f_high_hz=3.1e9, order=5, insertion_loss_db=1.4),
            GenericDSA("dsa1", attenuation_db=2.0, min_loss_db=0.8, step_db=0.5, iip3_dbm=52.0),
            cots_if2_amp,
            GenericBalun("bal1", impedance_ratio_nz=2.0, insertion_loss_db=0.8, vswr=1.2),
        ],
    )
    b4_coh_16 = CoherenceSetup(
        n_antennas=16,
        n_channels=16,
        baseline_m=0.25,
        array_geometry="uca",
        agc_mode="ganged",
        per_channel_rf_delay_s=[0.0] * 15 + [2.5e-12],
        per_channel_clock_skew_ps=[0.0] * 15 + [1.2],
        clock_skew_tempco_ps_per_c=0.02,
        lo1_tree=_make_16ch_lo_tree("lo1", 9.0e9, mult_factor=4),
        lo2_tree=_make_16ch_lo_tree("lo2", 4.0e9),
        adc_clk_tree=_make_16ch_lo_tree("adc_clk", 5.0e9),
        cal_tree=_make_cal_tree(isolated=True),
        tdoa_clock_sync_ns=10.0,
        tdoa_signal_bw_hz=2.0e9,
    )
    b4_coh_24_8 = CoherenceSetup(
        n_antennas=24,
        n_channels=8,
        baseline_m=0.25,
        array_geometry="uca",
        agc_mode="ganged",
        per_channel_rf_delay_s=[0.0] * 7 + [2.5e-12],
        per_channel_clock_skew_ps=[0.0] * 7 + [1.2],
        clock_skew_tempco_ps_per_c=0.02,
        target_doppler_hz=2500.0,
        dwell_time_s=1e-3,
        mux_switch_time_s=10e-6,
        tdoa_clock_sync_ns=10.0,
        tdoa_signal_bw_hz=2.0e9,
    )
    b4_reqs = DesignRequirements(
        spec=b4_spec,
        enabled_targets=["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"],
        max_rf_delay_phase_deg=2.0,
        rf_delay_rtbw_hz=2.0e9,
        min_adc_headroom_db=6.0,
        target_temp_scopes_c={k: [-40.0, 85.0] for k in ["MDS", "ELINT_MDS", "SFDR3", "RF_DELAY_PHASE", "ADC_CLIPPING_HEADROOM"]},
    )
    b4_scen = EvaluationScenario(
        f_min_hz=18.0e9,
        f_max_hz=40.0e9,
        n_points=25,
        grid_mode="adaptive",
        rbw_hz=200.0,
        rtbw_hz=2.0e9,
        snr_min_db=10.0,
        temp_c=25.0,
        temp_corners_c=list(all_corners),
        coherence_temp_corners_c=list(all_corners),
        max_blocker_dbm=-5.0,
        blocker_eval_mode="agc_mitigated",
        linearity_mode="coherent",
        conservatism=conserv_coh,
    )
    doc_b4 = _save_doc(
        DesignDocument(
            name="Aether-Band4-KKa-DualSuperhet",
            chain=b4_chain,
            requirements=b4_reqs,
            scenario=b4_scen,
            coherence=b4_coh_16,
            agc_states=b3_agc,
            sensitivity_state_name="high_gain",
            blocker_state_name="blocker_survival",
            audit_settings=AuditSettings(mc_trials=1000, reva_target_metric="NF_IEEE"),
        ),
        "Aether-Band4-KKa-DualSuperhet.corede.json",
    )
    doc_b4_24_8 = _save_doc(
        fork_design(doc_b4, new_name="Aether-Band4-24Ant8Ch-TimeMux").model_copy(update={"coherence": b4_coh_24_8}),
        "Aether-Band4-24Ant8Ch-TimeMux.corede.json",
    )

    # Evaluate all 9 designs
    docs = [doc_b1_sh, doc_b1_mh, doc_b2_drf, doc_b2_sh, doc_b2_32, doc_b3_sh, doc_b3_rev1, doc_b3_rev2, doc_b4, doc_b4_24_8]
    design_evals: dict[str, Any] = {}
    for d in docs:
        rec, casc, coh, adc_res, comp = evaluate_design_with_details(d, mode="guided")
        design_evals[d.name] = {
            "eval_id": rec.full_short_id,
            "overall_status": rec.overall_status.value,
            "n_points": len(rec.evaluated_grid_hz),
            "g_t_min_db": float(np.nanmin(casc.g_t_tot_db)),
            "nf_ieee_max_db": float(np.nanmax(casc.nf_ieee_db)),
            "mds_max_dbm": float(np.nanmax(casc.mds_rbw_dbm)),
            "elint_mds_max_dbm": float(np.nanmax(casc.mds_elint_dbm)) if casc.mds_elint_dbm is not None else None,
            "sfdr3_min_db": float(np.nanmin(casc.sfdr3_thermal_db)),
            "adc_headroom_db": rec.metrics["ADC_CLIPPING_HEADROOM"].values[0] if "ADC_CLIPPING_HEADROOM" in rec.metrics and rec.metrics["ADC_CLIPPING_HEADROOM"].values else None,
            "aoa_total_max_deg": float(np.nanmax(coh.aoa_total_rms_deg)) if coh else None,
            "warnings": sorted({w.code for w in rec.warnings}),
        }
    summary["designs"] = design_evals

    # -----------------------------------------------------------------------
    # 6. Leveler & Multi-Band Gain Synthesis
    # -----------------------------------------------------------------------
    lvl_b2 = level_chain_gain(b2_drf_chain, "dsa1", np.linspace(120e6, 6.0e9, 15), target_adc_loading_db=8.0, max_blocker_dbm=-5.0)
    synth_b2 = synthesize_gain_distribution(
        b2_drf_chain,
        ["dsa1", "lna2"],
        [BandSpec(band_id="b2_lo", f_low_hz=120e6, f_high_hz=2.0e9, max_blocker_dbm=-15.0), BandSpec(band_id="b2_hi", f_low_hz=2.0e9, f_high_hz=6.0e9, max_blocker_dbm=-15.0)],
        target_adc_loading_db=8.0,
        min_clip_margin_db=3.0,
        temp_corners=(-40.0, 25.0, 85.0),
    )
    summary["leveler_b2"] = {"old_db": lvl_b2.old_value, "new_db": lvl_b2.new_value, "converged": lvl_b2.converged, "min_loading_db": lvl_b2.min_achieved_loading_db}
    summary["synth_b2"] = {"feasible": synth_b2.feasible, "converged": synth_b2.converged, "params": synth_b2.parameter_values}

    # -----------------------------------------------------------------------
    # 7. Extreme 1.5 kW Co-Site EW & Coupled ParametricPLL Trade
    # -----------------------------------------------------------------------
    cosite_1p5kw = BlockerProfile(
        name="AETHER 1.5 kW Multi-Band Co-Site EW (Unmitigated)",
        cosite_coupling_db=-35.0,
        cw_blockers=[
            CWBlocker(id="tx_500w_vhf", freq_hz=350e6, tx_power_dbm=57.0, tx_hd2_dbc=-24.0, tx_hd3_dbc=-30.0),
            CWBlocker(id="tx_500w_uhf", freq_hz=920e6, tx_power_dbm=57.0, tx_hd2_dbc=-24.0, tx_hd3_dbc=-30.0),
            CWBlocker(id="tx_500w_lband", freq_hz=1.4e9, tx_power_dbm=57.0, tx_hd2_dbc=-26.0, tx_hd3_dbc=-32.0),
        ],
        two_tone_pairs=[TwoToneBlockerPair(id="oob_pair", f1_hz=920e6, f2_hz=1.4e9, p1_tx_dbm=57.0, p2_tx_dbm=57.0)],
        swept_chirps=[SweptChirpBlocker(id="chirp_5thz", f_start_hz=2.2e9, f_stop_hz=2.8e9, tx_power_dbm=54.0, sweep_rate_hz_s=5.0e12, retrace_time_s=4e-6)],
        barrage_blockers=[WidebandBarrageBlocker(id="barrage_2_2p5", f_low_hz=2.0e9, f_high_hz=2.5e9, tx_total_power_dbm=55.0)],
        tx_noise_floor_dbm_hz=-108.0,
        notch_state=SwitchedNotchState(enabled=False),
        blanking_state=BlankingState(enabled=False),
    )
    cosite_mit = cosite_1p5kw.model_copy(
        update={
            "name": "AETHER 1.5 kW C2 Blanked + Notched",
            "notch_state": SwitchedNotchState(enabled=True, notch_freqs_hz=[920e6, 1.4e9], notch_bw_hz=30e6, notch_depth_db=38.0, passband_loss_db=0.8),
            "blanking_state": BlankingState(enabled=True, blanking_duty_cycle=0.08, blanking_isolation_db=45.0, blanking_rate_hz=1e4),
        }
    )
    f_b2_grid = np.linspace(500e6, 6.0e9, 13)
    cs_b2_unmit = evaluate_cosite(b2_drf_chain, cosite_1p5kw, f_b2_grid)
    cs_b2_mit = evaluate_cosite(b2_drf_chain, cosite_mit, f_b2_grid)

    # Also test Switch hot-switching limit
    sw_hot_chain = Chain(
        name="HotSwitchTest",
        antenna=ant_mw,
        adc=adc_b3,
        stages=[GenericSwitch("sw_ant", insertion_loss_db=0.5, isolation_db=50.0, p_max_cw_dbm=30.0).model_copy(update={"p_max_hot_switch_dbm": 20.0}), lna_b3_param],
    )
    cs_hot = evaluate_cosite(sw_hot_chain, cosite_1p5kw, np.linspace(6e9, 12e9, 5))

    # Coupled PLL sweep (2.5 THz/s target, ping-pong True vs False)
    f_loop_grid = np.geomspace(50e3, 2.0e6, 15)
    pll_no_pp = sweep_pll_loop_bw(doc_b4.chain, tactical_cosite_c2_blanked_profile(), np.linspace(18e9, 40e9, 7), f_loop_grid, target_scan_rate_thz_s=2.5, ping_pong_lo=False)
    pll_pp = sweep_pll_loop_bw(doc_b4.chain, tactical_cosite_c2_blanked_profile(), np.linspace(18e9, 40e9, 7), f_loop_grid, target_scan_rate_thz_s=2.5, ping_pong_lo=True)
    scan_b4 = evaluate_scan_budget(doc_b4.chain, target_scan_rate_thz_s=2.5, min_dwell_s=200e-6)

    summary["cosite_1p5kw"] = {
        "b2_unmit_survivable": cs_b2_unmit.survivable,
        "b2_unmit_max_desense_db": float(np.max(cs_b2_unmit.reciprocal_mixing.total_desense_db)),
        "b2_unmit_poi_loss": cs_b2_unmit.poi_loss_frac,
        "b2_unmit_warnings": sorted({w.code for w in cs_b2_unmit.warnings}),
        "b2_mit_survivable": cs_b2_mit.survivable,
        "b2_mit_max_desense_db": float(np.max(cs_b2_mit.reciprocal_mixing.total_desense_db)),
        "b2_mit_poi_loss": cs_b2_mit.poi_loss_frac,
        "hot_switch_warnings": sorted({w.code for w in cs_hot.warnings}),
    }
    summary["pll_scan_2p5thz"] = {
        "no_pp_feasible": int(np.sum(pll_no_pp.feasible_mask)),
        "pp_feasible": int(np.sum(pll_pp.feasible_mask)),
        "pp_max_scan_thz_s": float(np.max(pll_pp.scan_rate_thz_s)),
        "b4_scan_thz_s": scan_b4.scan_rate_thz_s,
        "b4_compliant": scan_b4.compliant,
    }

    # -----------------------------------------------------------------------
    # 8. 16-Way LOTree, Divider Ambiguity, CalTree, Independent AGC & TDOA
    # -----------------------------------------------------------------------
    arr_b4_unbuf = doc_b4.coherence.model_copy(update={"lo1_tree": _make_16ch_lo_tree("lo1", 9.0e9, mult_factor=4, buffered=False)}).to_channel_array(doc_b4.chain)
    arr_b4_postdiv = doc_b4.coherence.model_copy(update={"lo1_tree": _make_16ch_lo_tree("lo1", 18.0e9, mult_factor=1, buffered=True, div_factor=2, div_post_split=True)}).to_channel_array(doc_b4.chain)
    arr_b4_uniso_cal = doc_b4.coherence.model_copy(update={"cal_tree": _make_cal_tree(isolated=False)}).to_channel_array(doc_b4.chain)
    arr_b2_indep_agc = doc_b2_drf.coherence.model_copy(update={"agc_mode": "independent", "per_channel_dsa_step_delta_db": [0.0] * 15 + [6.0]}).to_channel_array(doc_b2_drf.chain)

    coh_unbuf = evaluate_coherence(arr_b4_unbuf, np.linspace(18e9, 40e9, 5))
    coh_postdiv = evaluate_coherence(arr_b4_postdiv, np.linspace(18e9, 40e9, 5))
    coh_uniso = evaluate_coherence(arr_b4_uniso_cal, np.linspace(18e9, 40e9, 5))
    coh_indep = evaluate_coherence(arr_b2_indep_agc, np.linspace(120e6, 6e9, 5))
    tdoa_b4 = evaluate_tdoa_budget(doc_b4.coherence.to_channel_array(doc_b4.chain), np.linspace(18e9, 40e9, 5))

    summary["coherence_stress"] = {
        "unbuffered_16way_warnings": sorted({w.code for w in coh_unbuf.warnings}),
        "post_split_div2_hop_ambig_deg": coh_postdiv.lo1_tree_result.max_hop_ambiguity_deg if coh_postdiv.lo1_tree_result else None,
        "unisolated_cal_bias_deg": float(np.max(coh_uniso.cal_directivity_bias_deg)),
        "indep_agc_phase_deg": float(np.max(coh_indep.agc_state_phase_deg)),
        "b4_tdoa_rms_ns": float(np.max(tdoa_b4.total_tdoa_rms_ns)),
        "b4_tdoa_range_err_m": float(np.max(tdoa_b4.range_diff_error_m)),
    }

    # -----------------------------------------------------------------------
    # 9. Spurs, AGC Sweep, LPI, EVB 2x-Thru, MC (N=1000), Tornado & 16-Ch Rails
    # -----------------------------------------------------------------------
    f_b3 = np.linspace(6.0e9, 18.0e9, 13)
    spurs_b3 = analyze_spurs(doc_b3_rev2.chain, f_b3, p_rf_dbm=-5.0)
    p_grid = np.linspace(-80.0, 0.0, 17)
    agc_trk = evaluate_agc_sweep(doc_b3_rev2.chain, 12.0e9, p_grid, doc_b3_rev2.agc_states, agc_dynamics="tracking")
    agc_frz = evaluate_agc_sweep(doc_b3_rev2.chain, 12.0e9, p_grid, doc_b3_rev2.agc_states, agc_dynamics="dwell_frozen")
    lpi_b3 = evaluate_lpi_audit(doc_b3_rev2.chain, agc_states=doc_b3_rev2.agc_states, freqs_rf_hz=f_b3, max_lpi_dbm=-95.0)
    deemb = deembed_2x_thru_audited(EVB_DIR / "lna_wb_2_18g_evb_fixture.s2p", EVB_DIR / "evb_2x_thru.s2p")
    evb_chain = apply_evb_overlays(doc_b3_rev2.chain, {"lna1": EVB_DIR / "lna_wb_2_18g_evb.yaml"})
    mc_b3 = run_monte_carlo(doc_b3_rev2.chain, f_b3, n_trials=1000, conservatism=ConservatismConfig(temp_corner="worst"), temp_corners=all_corners, max_blocker_dbm=-5.0)
    torn_b3 = run_oat_tornado(doc_b3_rev2.chain, f_b3, target_metric="NF_IEEE")
    rails_b3 = compute_supply_rail_rollup(doc_b3_rev2.chain, channel_multiplier=16, rail_limits_ma={"VDD_5V_RF": 4000.0, "AVDD_1V8": 15000.0, "DVDD_1V0": 18000.0})

    summary["audits_b3_rev2"] = {
        "n_spurs": len(spurs_b3.spurs),
        "n_inband_spurs": len(spurs_b3.in_band_spurs),
        "worst_fixed_sfdr_db": float(np.nanmin(spurs_b3.fixed_spur_sfdr_db)),
        "agc_dwell_frozen_min_clip_db": float(np.nanmin(agc_frz.clipping_margin_db)),
        "agc_tracking_min_clip_db": float(np.nanmin(agc_trk.clipping_margin_db)),
        "lpi_worst_dbm": lpi_b3.worst_case_emission_dbm,
        "lpi_worst_state": lpi_b3.worst_case_state_name,
        "lpi_compliant": lpi_b3.compliant,
        "deembed_asymmetry": deemb.max_asymmetry_s11_s22,
        "evb_lna_fidelity": next(s.fidelity.value for s in evb_chain.stages if s.id == "lna1"),
        "mc_nf_p95_db": mc_b3.distributions["NF_IEEE"].p95,
        "mc_mds_p95_dbm": mc_b3.distributions["MDS"].p95,
        "tornado_top3": [{"param": f"{e.stage_id}.{e.parameter}", "swing": e.swing_abs} for e in torn_b3.entries[:3]],
        "rails_16ch_total_input_w": rails_b3.total_input_power_w,
        "rails_16ch_warnings": [w.code for w in rails_b3.warnings],
    }

    (OUT_DIR / "aether_40x_engine_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", OUT_DIR / "aether_40x_engine_summary.json")
    print(json.dumps(summary["designs"], indent=2))


if __name__ == "__main__":
    main()