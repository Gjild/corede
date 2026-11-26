"""Reproduce and export the Receiver 1 & Receiver 2 .corede.json and .comparison.json files
for fresh-session portability replay, CLI parity, and independent physics verification.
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


def _make_r1_doc(name: str, arch_key: str) -> DesignDocument:
    spec = RequirementSpec(
        name=name,
        f_min_hz=2150e6,
        f_max_hz=2450e6,
        rtbw_hz=20e6,
        rbw_hz=2e3,
        ref_snr_db=10.0,
        target_mds_dbm=-125.0,
        sfdr3_db=82.0,
        temp_min_c=25.0,
        temp_nom_c=25.0,
        temp_max_c=25.0,
    )
    suggestions = suggest_architectures(spec, max_blocker_dbm=-25.0)
    sug = next(s for s in suggestions if s.architecture_kind == arch_key)
    chain = sug.chain.model_copy(update={"name": name, "rbw_hz": 2e3, "rtbw_hz": 20e6, "snr_min_db": 10.0})
    reqs = DesignRequirements(
        spec=spec,
        enabled_targets=["MDS", "SFDR3", "RF_DELAY_PHASE"],
        target_temp_scopes_c={
            "MDS": (25.0, 25.0),
            "SFDR3": (25.0, 25.0),
            "RF_DELAY_PHASE": (25.0, 25.0),
        },
        max_rf_delay_phase_deg=3.0,
        rf_delay_rtbw_hz=20e6,
    )
    scenario = EvaluationScenario(
        f_min_hz=2150e6,
        f_max_hz=2450e6,
        grid_mode="adaptive",
        n_points=41,
        rbw_hz=2e3,
        rtbw_hz=20e6,
        snr_min_db=10.0,
        temp_c=25.0,
        max_blocker_dbm=-25.0,
        linearity_mode="incoherent",
    )
    coherence = CoherenceSetup(
        n_antennas=2,
        n_channels=2,
        baseline_m=0.5,
        agc_mode="ganged",
        per_channel_clock_skew_ps=[0.0, 12.0],
        clock_skew_tempco_ps_per_c=0.05,
        per_channel_rf_delay_s=[0.0, 0.6e-9],
    )
    return DesignDocument(
        name=name,
        chain=chain,
        requirements=reqs,
        scenario=scenario,
        coherence=coherence,
    )


def main() -> None:
    # 1. Receiver 1: Direct-RF
    doc_a = _make_r1_doc("SBand-Coherent-DirectRF", "direct_rf")
    save_design_document(doc_a, OUT_DIR / "SBand-Coherent-DirectRF.corede.json")
    rec_a = evaluate_design(doc_a, mode="guided")
    print("Direct-RF Eval ID:", rec_a.full_short_id, "Status:", rec_a.overall_status.value)

    # 2. Receiver 1: Single-Superhet (balanced dsa1=1 dB)
    doc_b0 = _make_r1_doc("SBand-Coherent-Superhet", "single_superhet")
    dsa1 = next(s for s in doc_b0.chain.stages if s.id == "dsa1")
    doc_b0 = doc_b0.model_copy(
        update={
            "chain": replace_stage(
                doc_b0.chain,
                "dsa1",
                dsa1.model_copy(update={"attenuation_db": 1.0}),
            )
        }
    )
    save_design_document(doc_b0, OUT_DIR / "SBand-Coherent-Superhet.corede.json")
    rec_b0 = evaluate_design(doc_b0, mode="guided")
    print("Superhet Balanced Eval ID:", rec_b0.full_short_id, "Status:", rec_b0.overall_status.value)

    # 3. Receiver 1: Fork Rev2 + .s2p + Bench NF
    doc_b2 = fork_design(doc_b0, new_name="SBand-Coherent-Superhet-Rev2")
    s2p_bytes = (REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p").read_bytes()
    doc_b2, _ = apply_s2p_same_part(doc_b2, "lna1", s2p_bytes, "lna_wb_2_18g.s2p")
    nf_csv_bytes = (REPO_ROOT / "src/corede/parts/evb/lna_wb_2_18g_nf.csv").read_bytes()
    nf_rows = parse_nf_table_csv_bytes(nf_csv_bytes)
    doc_b2, _ = apply_bench_nf_update(
        doc_b2,
        "lna1",
        nf_rows,
        source_condition="matched_50ohm",
        raw_csv_bytes=nf_csv_bytes,
        csv_filename="lna_wb_2_18g_nf.csv",
    )
    save_design_document(doc_b2, OUT_DIR / "SBand-Coherent-Superhet-Rev2.corede.json")
    rec_b2 = evaluate_design(doc_b2, mode="guided")
    print("Superhet Rev2 Eval ID:", rec_b2.full_short_id, "Status:", rec_b2.overall_status.value)

    # 4. Comparison + Decision Note + Exports
    note = DecisionNote(
        decision="select_b",
        rationale=(
            "Carry forward Single-Superheterodyne Rev2: +10.94 dB ADC clipping headroom "
            "(+7.51 dB over Direct-RF) and 5.45 deg ADC clock-skew phase (vs 10.58 deg worst-case Direct-RF); "
            "-126.88 dBm MDS (+1.88 dB margin after 1D dsa1 sweep & lna_wb_2_18g .s2p/.csv refinement); "
            "96.17 dB SFDR3 (+14.17 dB); 2.16 deg RF-delay excursion. Remaining limitations: downstream stages "
            "estimated, lna1 nonlinear ratings estimated, 50-Ohm bench NF under |Gamma_S|=0.313 mismatch, nominal 25 C."
        ),
        decisive_metric="ADC_CLIPPING_HEADROOM",
        coverage_limitation="remaining stages estimated; lna1 nonlinear ratings estimated; 50-Ohm bench NF under mismatch; nominal 25 C only",
    )
    cmp_rec, _, _, _ = compare_common_scenario_with_details(
        doc_a,
        doc_b2,
        common_scenario=doc_a.scenario,
        governing_targets=doc_a.requirements,
        decision_note=note,
        embed_snapshots=True,
        mode="guided",
    )
    export_comparison_json(cmp_rec, OUT_DIR / "SBand-Trade.comparison.json")
    export_comparison_csv(cmp_rec, OUT_DIR / "SBand-Trade.comparison.csv")
    print("Exported SBand-Trade.comparison.json & .csv")

    # 5. Receiver 2: Wideband 1.0-2.6 GHz Superhet (all coherence corners)
    spec2 = RequirementSpec(
        name="WB-Coherent-Superhet",
        f_min_hz=1000e6,
        f_max_hz=2600e6,
        rtbw_hz=40e6,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=-128.0,
        sfdr3_db=80.0,
        temp_min_c=25.0,
        temp_nom_c=25.0,
        temp_max_c=25.0,
    )
    sug2 = next(s for s in suggest_architectures(spec2, max_blocker_dbm=-20.0) if s.architecture_kind == "single_superhet")
    doc_wb = DesignDocument(
        name="WB-Coherent-Superhet",
        chain=sug2.chain.model_copy(update={"name": "WB-Coherent-Superhet", "rbw_hz": 1e3, "rtbw_hz": 40e6, "snr_min_db": 10.0}),
        requirements=DesignRequirements(
            spec=spec2,
            enabled_targets=["MDS", "RF_DELAY_PHASE"],
            target_temp_scopes_c={
                "MDS": (25.0, 25.0),
                "RF_DELAY_PHASE": (-40.0, 85.0),
            },
            max_rf_delay_phase_deg=3.0,
            rf_delay_rtbw_hz=40e6,
        ),
        scenario=EvaluationScenario(
            f_min_hz=1000e6,
            f_max_hz=2600e6,
            grid_mode="adaptive",
            n_points=41,
            rbw_hz=1e3,
            rtbw_hz=40e6,
            snr_min_db=10.0,
            temp_c=25.0,
            coherence_temp_corners_c=[-40.0, 25.0, 85.0],
            max_blocker_dbm=-20.0,
            linearity_mode="incoherent",
        ),
        coherence=CoherenceSetup(
            n_antennas=2,
            n_channels=2,
            baseline_m=0.5,
            agc_mode="ganged",
            per_channel_clock_skew_ps=[0.0, 15.0],
            clock_skew_tempco_ps_per_c=0.08,
            per_channel_rf_delay_s=[0.0, 0.4e-9],
        ),
    )
    save_design_document(doc_wb, OUT_DIR / "WB-Coherent-Superhet.corede.json")
    rec_wb = evaluate_design(doc_wb, mode="guided")
    print("WB-Superhet Eval ID:", rec_wb.full_short_id, "Status:", rec_wb.overall_status.value)


if __name__ == "__main__":
    main()
