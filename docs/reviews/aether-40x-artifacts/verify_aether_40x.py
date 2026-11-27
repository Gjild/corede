"""Independent First-Principles & Adversarial Verification for AETHER-40X."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from corede.engine import (
    Antenna,
    K_BOLTZMANN,
    T0_K,
    GenericLNA,
    Mixer,
    compute_pulsed_elint_sensitivity,
    evaluate_adc_interface,
    evaluate_cascade,
    evaluate_coherence,
    evaluate_design_with_details,
    field_strength_to_available_mds_dbm,
    load_cots_yaml,
    load_design_document,
    replace_stage,
)
from corede.engine.cascade import dbm_to_w, w_to_dbm
from corede.engine.stage_evidence import apply_bench_nf_update, parse_nf_table_csv_bytes

OUT_DIR = Path(__file__).resolve().parent
WS_DIR = OUT_DIR / "workspace"
PARTS_DIR = OUT_DIR / "parts"
FIXTURES_DIR = Path(__file__).resolve().parents[3] / "tests" / "fixtures"
EVB_DIR = Path(__file__).resolve().parents[3] / "src" / "corede" / "parts" / "evb"


def main() -> None:
    results: dict[str, Any] = {}

    # 1. HF 0.5 MHz ITU-R P.372 urban T_ant MDS & gain_type="ieee" vs "realized"
    doc_b1 = load_design_document(WS_DIR / "Aether-Band1-HF-MastHead.corede.json")
    f_hf = np.array([0.5e6, 10.0e6, 100.0e6])
    casc_b1 = evaluate_cascade(doc_b1.chain, f_hf, temp_c=25.0)
    t_ant_05 = float(casc_b1.t_ant_sig_k[0])
    t_sys_05 = float(casc_b1.t_sys_k[0])
    mds_fp = float(w_to_dbm(K_BOLTZMANN * t_sys_05 * doc_b1.chain.rbw_hz)) + float(doc_b1.chain.snr_min_db)
    mds_corede = float(casc_b1.mds_rbw_dbm[0])

    # Field strength MDS non-double-counting at VSWR=2.5 (|Gamma|^2 = ((2.5-1)/3.5)^2)
    vswr = 2.5
    gamma_sq = ((vswr - 1.0) / (vswr + 1.0)) ** 2
    g_ieee_db = 0.0
    g_real_db = g_ieee_db + 10.0 * math.log10(1.0 - gamma_sq)
    ant_ieee = Antenna(id="a_ieee", vswr=vswr, gain_type="ieee", gain_db=g_ieee_db)
    ant_real = Antenna(id="a_real", vswr=vswr, gain_type="realized", gain_db=g_real_db)
    mds_field_ieee = float(field_strength_to_available_mds_dbm(3.0, np.array([10e6]), ant_ieee)[0][0])
    mds_field_real = float(field_strength_to_available_mds_dbm(3.0, np.array([10e6]), ant_real)[0][0])
    results["hf_tant_and_field"] = {
        "t_ant_0p5mhz_k": t_ant_05,
        "t_sys_0p5mhz_k": t_sys_05,
        "mds_corede_dbm": mds_corede,
        "mds_fp_dbm": mds_fp,
        "mds_abs_err_db": abs(mds_corede - mds_fp),
        "field_ieee_vs_realized_diff_db": abs(mds_field_ieee - mds_field_real),
    }

    # 2. 18-40 GHz tuned_if vs spot-parked fixed_lo parity across SwitchedBank branches
    doc_b4 = load_design_document(WS_DIR / "Aether-Band4-KKa-DualSuperhet.corede.json")
    spot_freqs = [19.0e9, 25.0e9, 30.0e9, 38.0e9]
    max_tuned_err = {"g_t": 0.0, "nf_ieee": 0.0, "mds": 0.0, "elint_mds": 0.0, "sfdr3": 0.0}
    casc_tuned = evaluate_cascade(
        doc_b4.chain,
        np.array(spot_freqs),
        temp_c=25.0,
        pulse_width_s=15e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=16,
    )
    for idx, f_rf in enumerate(spot_freqs):
        m1 = next(s for s in doc_b4.chain.stages if isinstance(s, Mixer) and s.id == "mix1")
        lo_spot = float(f_rf + m1.if_freq_hz)  # high-side LO
        m1_fixed = m1.model_copy(update={"lo_mode": "fixed_lo", "lo_freq_hz": lo_spot})
        ch_fixed = replace_stage(doc_b4.chain, "mix1", m1_fixed)
        c_fx = evaluate_cascade(
            ch_fixed,
            np.array([f_rf]),
            temp_c=25.0,
            pulse_width_s=15e-9,
            pd=0.9,
            pfa=1e-6,
            n_pulses=16,
        )
        max_tuned_err["g_t"] = max(max_tuned_err["g_t"], abs(float(casc_tuned.g_t_tot_db[idx] - c_fx.g_t_tot_db[0])))
        max_tuned_err["nf_ieee"] = max(max_tuned_err["nf_ieee"], abs(float(casc_tuned.nf_ieee_db[idx] - c_fx.nf_ieee_db[0])))
        max_tuned_err["mds"] = max(max_tuned_err["mds"], abs(float(casc_tuned.mds_rbw_dbm[idx] - c_fx.mds_rbw_dbm[0])))
        max_tuned_err["elint_mds"] = max(max_tuned_err["elint_mds"], abs(float(casc_tuned.mds_elint_dbm[idx] - c_fx.mds_elint_dbm[0])))
        max_tuned_err["sfdr3"] = max(max_tuned_err["sfdr3"], abs(float(casc_tuned.sfdr3_thermal_db[idx] - c_fx.sfdr3_thermal_db[0])))
    results["tuned_if_vs_fixed_lo_max_err"] = max_tuned_err

    # 3. Complex .s1p + 1:2 Balun + dither die-pin ADC clipping headroom
    doc_b2 = load_design_document(WS_DIR / "Aether-Band2-LSC-DirectRF.corede.json")
    f_b2_ref = np.array([1.5e9])
    casc_b2 = evaluate_cascade(doc_b2.chain, f_b2_ref, p_avail_s_dbm=-5.0, temp_c=25.0)
    adc_res_b2 = evaluate_adc_interface(doc_b2.chain, f_b2_ref, cw_blockers=[(1.5e9, -5.0)], temp_c=25.0)
    v_fs_pk = float(adc_res_b2.v_fs_die_pk_v)
    v_pk_hard = float(adc_res_b2.v_pk_hard_v)
    hr_fp_db = 20.0 * math.log10(v_fs_pk / v_pk_hard)
    hr_corede_db = float(adc_res_b2.clipping_margin_hard_db)
    results["adc_die_pin_headroom"] = {
        "v_fs_die_pk_v": v_fs_pk,
        "v_pk_hard_v": v_pk_hard,
        "corede_db": hr_corede_db,
        "fp_db": hr_fp_db,
        "abs_err_db": abs(hr_corede_db - hr_fp_db),
    }

    # 4. 15 ns Pulsed-ELINT MDS (single-pulse vs Np=16 Albersheim)
    b_det = 1.0 / 15e-9
    A = math.log(0.62 / 1e-6)
    Z = math.log(0.9 / (1.0 - 0.9))
    B_alb = math.log(0.9 / (1.0 - 0.9))
    snr_1_alb = A + 0.12 * A * B_alb + 1.7 * B_alb
    snr_16_alb = snr_1_alb - 5.0 * math.log10(16.0) - (6.2 + 4.54 / math.sqrt(16.0 + 0.44)) * math.log10(A + 0.12 * A * B_alb + 1.7 * B_alb)
    elint_1 = compute_pulsed_elint_sensitivity(
        casc_tuned.t_sys_k,
        pulse_width_s=15e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=1,
    )
    elint_16 = compute_pulsed_elint_sensitivity(
        casc_tuned.t_sys_k,
        pulse_width_s=15e-9,
        pd=0.9,
        pfa=1e-6,
        n_pulses=16,
    )
    results["pulsed_elint_15ns"] = {
        "b_det_mhz": elint_1.b_det_hz / 1e6,
        "np1_snr_corede_db": elint_1.snr_required_db,
        "np16_snr_corede_db": elint_16.snr_required_db,
        "np16_integration_gain_db": elint_16.integration_gain_db,
        "elint_16_vs_comint_offset_db": float(casc_tuned.mds_elint_dbm[0] - casc_tuned.mds_rbw_dbm[0]),
    }

    # 5. Dual-Superhet 4-leaf noise folding & lo_side="high" phase conjugation
    n_leaves = len(casc_tuned.noise_leaf_freqs_hz)
    # Check image1_nf_contrib_pct + image2_nf_contrib_pct + stage nf_contrib_pct sums to 100%
    nf_sum_pct = float(
        np.sum(casc_tuned.nf_contrib_pct[:, 0])
        + float(casc_tuned.image1_nf_contrib_pct[0])
        + float(casc_tuned.image2_nf_contrib_pct[0])
    )
    results["dual_superhet_4leaf"] = {
        "leaf_keys": sorted(casc_tuned.noise_leaf_freqs_hz.keys()),
        "n_leaves": n_leaves,
        "nf_contrib_sum_pct": nf_sum_pct,
    }

    # 6. 2.0 GHz RTBW RF_DELAY_PHASE & Multi-corner CLOCK_SKEW_PHASE
    coh_b4 = evaluate_coherence(doc_b4.coherence.to_channel_array(doc_b4.chain), np.array([18e9, 40e9]), temp_c=-40.0)
    rf_delay_fp = 360.0 * (2.0e9 / 2.0) * 2.5e-12
    rf_delay_corede = float(np.max(coh_b4.rf_coax_slope_phase_deg))
    # ADC input frequency in Band 4 is IF2 = 2.0 GHz; max skew = 1.2 + 0.02 * 65 = 2.50 ps
    clk_skew_fp = 360.0 * 2.0e9 * (1.2e-12 + 0.02e-12 * 65.0)
    clk_skew_corede = float(np.max(coh_b4.clock_skew_phase_deg))
    results["coherence_fp"] = {
        "rf_delay_corede_deg": rf_delay_corede,
        "rf_delay_fp_deg": rf_delay_fp,
        "rf_delay_err_deg": abs(rf_delay_corede - rf_delay_fp),
        "clk_skew_corede_deg": clk_skew_corede,
        "clk_skew_fp_deg": clk_skew_fp,
        "clk_skew_err_deg": abs(clk_skew_corede - clk_skew_fp),
    }

    # 7. Adversarial / Negative Integrity Traps
    # 7a. Missing IIP3 on LNA -> SFDR3 must be incomplete
    lna1_b3 = next(s for s in doc_b4.chain.stages if s.id == "lna1")
    doc_no_iip3 = doc_b4.model_copy(
        update={"chain": replace_stage(doc_b4.chain, "lna1", lna1_b3.model_copy(update={"iip3_dbm": None}))}
    )
    rec_no_iip3, *_ = evaluate_design_with_details(doc_no_iip3, mode="guided")
    sfdr3_row_no_iip3 = next(r for r in rec_no_iip3.target_rows if r.metric == "SFDR3")

    # 7b. Partial-noise .s2p (18-30 GHz noise on 18-40 GHz sweep) -> G_T non-provisional vs NF_IEEE provisional
    rec_b4, *_ = evaluate_design_with_details(doc_b4, mode="guided")

    # 7c. Mismatched-source 50-Ohm bench NF table behind VSWR=2.5 antenna
    doc_b3_rev2 = load_design_document(WS_DIR / "Aether-Band3-XKu-DualSuperhet-Rev2-HW.corede.json")
    rec_b3_rev2, *_ = evaluate_design_with_details(doc_b3_rev2, mode="guided")

    # 7d. Conditionally unstable OOB .s2p (lna_ka_unstable_oob.s2p)
    lna_unst = load_cots_yaml(PARTS_DIR / "lna_ka_unstable.yaml").model_copy(update={"id": "lna1"})
    casc_unst = evaluate_cascade(replace_stage(doc_b4.chain, "lna1", lna_unst), np.linspace(18e9, 40e9, 5))

    # 7e. Touchstone v1.0 vs v2.0 import-s2p Rn SI-Ohm parity
    y_v1 = load_cots_yaml(PARTS_DIR / "lna_v1_imported.yaml")
    y_v2 = load_cots_yaml(PARTS_DIR / "lna_v2_imported.yaml")
    from corede.engine import load_touchstone_noise_si
    n_v1 = load_touchstone_noise_si(Path(y_v1.s2p_path))
    n_v2 = load_touchstone_noise_si(Path(y_v2.s2p_path))
    rn_diff = float(np.max(np.abs(np.asarray(n_v1[3]) - np.asarray(n_v2[3]))))

    results["adversarial_traps"] = {
        "missing_iip3_sfdr3_status": sfdr3_row_no_iip3.status.value,
        "missing_iip3_sfdr3_qual": rec_no_iip3.metrics["SFDR3"].evidence_qualification,
        "partial_noise_gt_qual": rec_b4.metrics["G_T"].evidence_qualification,
        "partial_noise_nf_qual": rec_b4.metrics["NF_IEEE"].evidence_qualification,
        "mismatched_source_warnings": sorted({w.code for w in rec_b3_rev2.warnings if "MISMATCH" in w.code or "EXTRAPOLATED" in w.code}),
        "unstable_oob_warnings": sorted({w.code for w in casc_unst.warnings if "INSTAB" in w.code or "OSCILL" in w.code}),
        "v1_vs_v2_rn_max_diff_ohm": rn_diff,
    }

    (OUT_DIR / "verify_aether_40x_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
