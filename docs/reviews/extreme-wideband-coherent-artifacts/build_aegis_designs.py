"""Build and export the Aegis-WB2 Low-Band and High-Band .corede.json and .comparison.json/.csv artifacts
matching the exact parameters tuned in the NiceGUI browser session.
"""

from __future__ import annotations

from pathlib import Path

from corede.engine import (
    CoherenceSetup,
    DecisionNote,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    RequirementSpec,
    apply_s2p_same_part,
    compare_common_scenario_with_details,
    evaluate_design,
    export_comparison_csv,
    export_comparison_json,
    fork_design,
    parse_nf_table_csv_bytes,
    replace_stage,
    save_design_document,
    suggest_architectures,
)
from corede.engine.stage_evidence import apply_bench_nf_update

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]


def _make_lb_doc(name: str, arch_key: str) -> DesignDocument:
    spec = RequirementSpec(
        name=name,
        f_min_hz=50e6,
        f_max_hz=2200e6,
        rtbw_hz=250e6,
        rbw_hz=2e3,
        ref_snr_db=10.0,
        target_mds_dbm=-122.0,
        sfdr3_db=80.0,
        temp_min_c=25.0,
        temp_nom_c=25.0,
        temp_max_c=25.0,
    )
    sug = next(s for s in suggest_architectures(spec, max_blocker_dbm=-15.0) if s.architecture_kind == arch_key)
    chain = sug.chain.model_copy(update={"name": name, "rbw_hz": 2e3, "rtbw_hz": 250e6, "snr_min_db": 10.0})
    reqs = DesignRequirements(
        spec=spec,
        enabled_targets=["MDS", "SFDR3", "RF_DELAY_PHASE"],
        target_temp_scopes_c={
            "MDS": (-40.0, 85.0),
            "SFDR3": (-40.0, 85.0),
            "RF_DELAY_PHASE": (-40.0, 85.0),
        },
        max_rf_delay_phase_deg=3.0,
        rf_delay_rtbw_hz=250e6,
    )
    scenario = EvaluationScenario(
        f_min_hz=50e6,
        f_max_hz=2200e6,
        grid_mode="adaptive",
        n_points=41,
        rbw_hz=2e3,
        rtbw_hz=250e6,
        snr_min_db=10.0,
        temp_c=25.0,
        coherence_temp_corners_c=[-40.0, 25.0, 85.0],
        max_blocker_dbm=-15.0,
        linearity_mode="incoherent",
    )
    coherence = CoherenceSetup(
        n_antennas=2,
        n_channels=2,
        baseline_m=0.25,
        agc_mode="ganged",
        per_channel_clock_skew_ps=[0.0, 5.0],
        clock_skew_tempco_ps_per_c=0.03,
        per_channel_rf_delay_s=[0.0, 0.06e-9],
    )
    return DesignDocument(name=name, chain=chain, requirements=reqs, scenario=scenario, coherence=coherence)


def _make_hb_doc(name: str, arch_key: str) -> DesignDocument:
    spec = RequirementSpec(
        name=name,
        f_min_hz=7400e6,
        f_max_hz=7800e6,
        rtbw_hz=400e6,
        rbw_hz=2e3,
        ref_snr_db=10.0,
        target_mds_dbm=-125.0,
        sfdr3_db=80.0,
        temp_min_c=25.0,
        temp_nom_c=25.0,
        temp_max_c=25.0,
    )
    sug = next(s for s in suggest_architectures(spec, max_blocker_dbm=-15.0) if s.architecture_kind == arch_key)
    chain = sug.chain.model_copy(update={"name": name, "rbw_hz": 2e3, "rtbw_hz": 400e6, "snr_min_db": 10.0})
    reqs = DesignRequirements(
        spec=spec,
        enabled_targets=["MDS", "SFDR3", "RF_DELAY_PHASE"],
        target_temp_scopes_c={
            "MDS": (-40.0, 85.0),
            "SFDR3": (-40.0, 85.0),
            "RF_DELAY_PHASE": (-40.0, 85.0),
        },
        max_rf_delay_phase_deg=3.0,
        rf_delay_rtbw_hz=400e6,
    )
    scenario = EvaluationScenario(
        f_min_hz=7400e6,
        f_max_hz=7800e6,
        grid_mode="adaptive",
        n_points=41,
        rbw_hz=2e3,
        rtbw_hz=400e6,
        snr_min_db=10.0,
        temp_c=25.0,
        coherence_temp_corners_c=[-40.0, 25.0, 85.0],
        max_blocker_dbm=-15.0,
        linearity_mode="incoherent",
    )
    coherence = CoherenceSetup(
        n_antennas=2,
        n_channels=2,
        baseline_m=0.25,
        agc_mode="ganged",
        per_channel_clock_skew_ps=[0.0, 5.0],
        clock_skew_tempco_ps_per_c=0.03,
        per_channel_rf_delay_s=[0.0, 0.035e-9],
    )
    return DesignDocument(name=name, chain=chain, requirements=reqs, scenario=scenario, coherence=coherence)


def main() -> None:
    # --- Low-Band (50-2200 MHz, 250 MHz RTBW) ---
    lb_drf = _make_lb_doc("Aegis-LB-DirectRF", "direct_rf")
    adc_lb = lb_drf.chain.adc.model_copy(update={"fs_hz": 6.0e9})
    dsa_lb = next(s for s in lb_drf.chain.stages if s.id == "dsa1").model_copy(update={"attenuation_db": 16.0})
    lb_drf = lb_drf.model_copy(
        update={"chain": replace_stage(lb_drf.chain.model_copy(update={"adc": adc_lb}), "dsa1", dsa_lb)}
    )
    save_design_document(lb_drf, OUT_DIR / "Aegis-LB-DirectRF.corede.json")
    rec_lb_a = evaluate_design(lb_drf, mode="guided")
    print("LB Direct-RF Eval ID:", rec_lb_a.full_short_id, "Status:", rec_lb_a.overall_status.value)

    lb_sh = _make_lb_doc("Aegis-LB-Superhet", "single_superhet")
    save_design_document(lb_sh, OUT_DIR / "Aegis-LB-Superhet.corede.json")
    rec_lb_b = evaluate_design(lb_sh, mode="guided")
    print("LB Superhet Eval ID:", rec_lb_b.full_short_id, "Status:", rec_lb_b.overall_status.value)

    lb_note = DecisionNote(
        decision="select_a",
        rationale=(
            "Carry forward Aegis-LB-DirectRF: +5.63 dB SFDR3 advantage (88.93 vs 83.30 dB), "
            "lower worst-case ADC clock-skew phase (5.50 vs 7.63 deg at -40 C), 0 Nyquist collisions vs 3, "
            "and avoids Superhet IF=RF feedthrough (282 in-RTBW spurs) and image rejection failure (68.95 dB). "
            "VHF MDS (-105.22 dBm at 50 MHz) is physically limited by ITU-R P.372 T_ant; above VHF, MDS <= -123.05 dBm."
        ),
        decisive_metric="SFDR3",
        coverage_limitation="ESTI estimated stage models; VHF ITU-R P.372 T_ant sky/man-made noise (<250 MHz); Common Scenario T_casc=25C",
    )
    cmp_lb, _, _, _ = compare_common_scenario_with_details(
        lb_drf,
        lb_sh,
        common_scenario=lb_drf.scenario,
        governing_targets=lb_drf.requirements,
        decision_note=lb_note,
        embed_snapshots=True,
        mode="guided",
    )
    export_comparison_json(cmp_lb, OUT_DIR / "Aegis-LB-Trade.comparison.json")
    export_comparison_csv(cmp_lb, OUT_DIR / "Aegis-LB-Trade.comparison.csv")

    # --- High-Band (7400-7800 MHz, 400 MHz RTBW) ---
    hb_sh = _make_hb_doc("Aegis-HB-SingleSuperhet", "single_superhet")
    adc_hb_sh = hb_sh.chain.adc.model_copy(update={"fs_hz": 4.2e9})
    dsa_hb_sh = next(s for s in hb_sh.chain.stages if s.id == "dsa1").model_copy(update={"attenuation_db": 4.5})
    hb_sh = hb_sh.model_copy(
        update={"chain": replace_stage(hb_sh.chain.model_copy(update={"adc": adc_hb_sh}), "dsa1", dsa_hb_sh)}
    )
    save_design_document(hb_sh, OUT_DIR / "Aegis-HB-SingleSuperhet.corede.json")
    rec_hb_a = evaluate_design(hb_sh, mode="guided")
    print("HB Single-Superhet Eval ID:", rec_hb_a.full_short_id, "Status:", rec_hb_a.overall_status.value)

    hb_dual = _make_hb_doc("Aegis-HB-DualSuperhet", "dual_superhet")
    adc_hb_dual = hb_dual.chain.adc.model_copy(update={"fs_hz": 1.6e9})
    dsa_hb_dual = next(s for s in hb_dual.chain.stages if s.id == "dsa1").model_copy(update={"attenuation_db": 9.9})
    hb_dual = hb_dual.model_copy(
        update={"chain": replace_stage(hb_dual.chain.model_copy(update={"adc": adc_hb_dual}), "dsa1", dsa_hb_dual)}
    )
    save_design_document(hb_dual, OUT_DIR / "Aegis-HB-DualSuperhet.corede.json")
    rec_hb_b0 = evaluate_design(hb_dual, mode="guided")
    print("HB Dual-Superhet Eval ID:", rec_hb_b0.full_short_id, "Status:", rec_hb_b0.overall_status.value)

    # Fork -> Rev2 with COTS/EVB attachments
    hb_rev2 = fork_design(hb_dual, new_name="Aegis-HB-DualSuperhet-Rev2")
    s2p_lna = (REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p").read_bytes()
    hb_rev2, _ = apply_s2p_same_part(hb_rev2, "lna1", s2p_lna, "lna_wb_2_18g.s2p")
    nf_csv = (REPO_ROOT / "src/corede/parts/evb/lna_wb_2_18g_nf.csv").read_bytes()
    nf_rows = parse_nf_table_csv_bytes(nf_csv)
    hb_rev2, _ = apply_bench_nf_update(
        hb_rev2,
        "lna1",
        nf_rows,
        source_condition="matched_50ohm",
        raw_csv_bytes=nf_csv,
        csv_filename="lna_wb_2_18g_nf.csv",
    )
    s2p_bpf = (REPO_ROOT / "src/corede/parts/cots/bpf_if1_6g.s2p").read_bytes()
    hb_rev2, _ = apply_s2p_same_part(hb_rev2, "if1_bpf", s2p_bpf, "bpf_if1_6g.s2p")
    s2p_if2 = (REPO_ROOT / "src/corede/parts/cots/lna_if_driver.s2p").read_bytes()
    hb_rev2, _ = apply_s2p_same_part(hb_rev2, "if2_amp", s2p_if2, "lna_if_driver.s2p")

    save_design_document(hb_rev2, OUT_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    rec_hb_b2 = evaluate_design(hb_rev2, mode="guided")
    print("HB Dual-Superhet Rev2 Eval ID:", rec_hb_b2.full_short_id, "Status:", rec_hb_b2.overall_status.value)

    hb_note = DecisionNote(
        decision="select_b",
        rationale=(
            "Carry forward Aegis-HB-DualSuperhet-Rev2: -2.88 deg better ADC clock-skew phase "
            "(1.88 vs 4.75 deg at -40 C), +5.19 dB higher ADC headroom (11.45 vs 6.26 dB), "
            "and passes image rejection (73.4 vs Single-Superhet 65.5 dB FAIL). "
            "The -2.71 dB MDS shortfall is solely from keeping dsa1=9.9 dB after swapping to measured "
            "lna_wb_2_18g.s2p (13.0 dB gain vs 17 dB parametric), recoverable by retuning dsa1 to ~5.5 dB."
        ),
        decisive_metric="MDS",
        coverage_limitation="lna1_s2p_oob_extrapolated_gt18GHz; if1_amp_if2_amp_source_unverified; dsa1_not_retuned_after_s2p",
    )
    cmp_hb, _, _, _ = compare_common_scenario_with_details(
        hb_sh,
        hb_rev2,
        common_scenario=hb_sh.scenario,
        governing_targets=hb_sh.requirements,
        decision_note=hb_note,
        embed_snapshots=True,
        mode="guided",
    )
    export_comparison_json(cmp_hb, OUT_DIR / "Aegis-HB-Trade.comparison.json")
    export_comparison_csv(cmp_hb, OUT_DIR / "Aegis-HB-Trade.comparison.csv")
    print("Exported Aegis-LB-Trade and Aegis-HB-Trade comparisons.")


if __name__ == "__main__":
    main()
