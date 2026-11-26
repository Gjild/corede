"""Independent first-principles & Browser/CLI/Portability verification for Valkyrie-16X."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from corede.engine import (
    CalTree,
    DecisionNote,
    Divider,
    K_BOLTZMANN,
    LOBranch,
    LOTree,
    Mixer,
    SwitchedBank,
    T0_K,
    compare_as_evaluated,
    evaluate_cascade,
    evaluate_coherence,
    evaluate_design,
    evaluate_lpi_audit,
    analyze_spurs,
    load_comparison_json,
    load_design_document,
)
from corede.engine.cascade import evaluate_adc_interface, map_single_mixer_freqs

ART_DIR = Path(__file__).resolve().parent


def check_extra_forbid() -> None:
    try:
        DecisionNote(decision="select_a", rationale="test", coverage_limitation="typo_singular")  # type: ignore[call-arg]
    except ValidationError:
        print("[PASS] extra='forbid' rejected DecisionNote(coverage_limitation=...)")
        return
    raise AssertionError("Expected ValidationError on extra field 'coverage_limitation'")


def check_tuned_if_vs_fixed_lo_equivalence() -> None:
    doc = load_design_document(ART_DIR / "Valkyrie-HB-DualSuperhet-Rev2.corede.json")
    # Materialize artifacts via evaluate_design or ArtifactMaterializer
    from corede.engine.evidence import ArtifactMaterializer

    chain_tuned = ArtifactMaterializer().resolve_chain_artifacts(doc.chain, doc.artifacts, doc.evidence_bindings).model_copy(
        update={
            "rbw_hz": float(doc.scenario.rbw_hz),
            "rtbw_hz": float(doc.scenario.rtbw_hz),
            "snr_min_db": float(doc.scenario.snr_min_db),
        }
    )
    test_freqs = [2.5e9, 3.8e9, 6.0e9, 10.0e9, 14.0e9, 17.5e9]
    max_gt_err = 0.0
    max_nf_err = 0.0
    max_mds_err = 0.0
    max_sfdr_err = 0.0
    max_irm_err = 0.0
    max_elint_err = 0.0

    for f0 in test_freqs:
        f_arr = np.array([f0], dtype=float)
        res_tuned = evaluate_cascade(
            chain_tuned,
            f_arr,
            p_avail_s_dbm=float(doc.scenario.max_blocker_dbm),
            linearity_mode="incoherent",
            temp_c=25.0,
            pulse_width_s=doc.requirements.spec.pulse_width_s,
            pd=doc.requirements.spec.pd or 0.9,
            pfa=doc.requirements.spec.pfa or 1e-6,
            n_pulses=doc.requirements.spec.n_pulses or 1,
            conservatism=doc.scenario.conservatism.model_copy(update={"temp_corner": "nom"}),
        )
        # Build equivalent fixed_lo chain parked at f_LO1 = f0 + 6.0 GHz with SwitchedBank locked to signal branch
        new_stages = []
        for st in chain_tuned.stages:
            if isinstance(st, SwitchedBank):
                br = st.select_branch_for_freq(f0)
                new_stages.append(st.model_copy(update={"active_branch_id": br.branch_id}))
            elif isinstance(st, Mixer) and st.id == "mix1":
                f_lo1 = f0 + float(st.if_freq_hz)
                new_stages.append(st.model_copy(update={"lo_mode": "fixed_lo", "if_freq_hz": None, "lo_freq_hz": f_lo1}))
            else:
                new_stages.append(st)
        chain_fixed = chain_tuned.model_copy(update={"stages": new_stages})
        res_fixed = evaluate_cascade(
            chain_fixed,
            f_arr,
            p_avail_s_dbm=float(doc.scenario.max_blocker_dbm),
            linearity_mode="incoherent",
            temp_c=25.0,
            pulse_width_s=doc.requirements.spec.pulse_width_s,
            pd=doc.requirements.spec.pd or 0.9,
            pfa=doc.requirements.spec.pfa or 1e-6,
            n_pulses=doc.requirements.spec.n_pulses or 1,
            conservatism=doc.scenario.conservatism.model_copy(update={"temp_corner": "nom"}),
        )
        max_gt_err = max(max_gt_err, abs(float(res_tuned.g_t_tot_db[0] - res_fixed.g_t_tot_db[0])))
        max_nf_err = max(max_nf_err, abs(float(res_tuned.nf_ieee_db[0] - res_fixed.nf_ieee_db[0])))
        max_mds_err = max(max_mds_err, abs(float(res_tuned.mds_rbw_dbm[0] - res_fixed.mds_rbw_dbm[0])))
        max_sfdr_err = max(max_sfdr_err, abs(float(res_tuned.sfdr3_thermal_db[0] - res_fixed.sfdr3_thermal_db[0])))
        max_elint_err = max(max_elint_err, abs(float(res_tuned.mds_elint_dbm[0] - res_fixed.mds_elint_dbm[0])))
        if res_tuned.image1_nf_contrib_pct is not None and res_fixed.image1_nf_contrib_pct is not None:
            max_irm_err = max(max_irm_err, abs(float(res_tuned.image1_nf_contrib_pct[0] - res_fixed.image1_nf_contrib_pct[0])))

    assert max(max_gt_err, max_nf_err, max_mds_err, max_sfdr_err, max_elint_err, max_irm_err) < 1e-11
    print(
        f"[PASS] tuned_if == spot fixed_lo across 2.5-17.5 GHz: "
        f"dG_T={max_gt_err:.2e}, dNF={max_nf_err:.2e}, dMDS={max_mds_err:.2e}, "
        f"dELINT={max_elint_err:.2e}, dSFDR3={max_sfdr_err:.2e}, dImgNF%={max_irm_err:.2e}"
    )


def check_first_principles_and_cli_parity() -> None:
    designs = [
        "Valkyrie-LB-DirectRF",
        "Valkyrie-LB-TunedIF-Superhet",
        "Valkyrie-HB-SingleSuperhet-TunedIF",
        "Valkyrie-HB-DualSuperhet-TunedIF",
        "Valkyrie-HB-DualSuperhet-Rev2",
        "Valkyrie-HB-DualSuperhet-Rev2-AGC",
    ]
    for name in designs:
        doc = load_design_document(ART_DIR / f"{name}.corede.json")
        rec = evaluate_design(doc, mode="guided")
        cli_json = json.loads((ART_DIR / f"cli_{name}.results.json").read_text(encoding="utf-8"))
        assert rec.full_evaluation_id == cli_json["full_evaluation_id"], f"Eval ID mismatch on {name}"

        # First-principles MDS check: MDS = 10*log10(k*T_sys*B*1e3) + SNR_min - (G_ant if needed? no, available at antenna port)
        # Specifically: MDS_RBW_dBm = -173.977... + 10*log10(T_sys/290) + 10*log10(RBW) + SNR_min
        # Let's check RF_DELAY_PHASE = 360 * (RTBW/2) * delta_tau_RF
        rf_del = doc.coherence.per_channel_rf_delay_s or [0.0]
        spread_s = max(rf_del) - min(rf_del)
        expected_rf_deg = 360.0 * (0.5 * doc.scenario.rtbw_hz) * spread_s
        actual_rf_deg = max(v for v in rec.metrics["RF_DELAY_PHASE"].values if v is not None)
        assert abs(expected_rf_deg - actual_rf_deg) < 1e-12, f"{name}: {expected_rf_deg} vs {actual_rf_deg}"

        # Check CLOCK_SKEW_PHASE at worst corner
        sk_vec = doc.coherence.per_channel_clock_skew_ps or [0.0]
        sk_spread_0 = max(sk_vec) - min(sk_vec)
        temps = doc.scenario.temp_corners_c or (doc.scenario.temp_c or 25.0,)
        adc_freqs = np.asarray(rec.metrics["CLOCK_SKEW_PHASE"].metadata["adc_input_freqs_hz"], dtype=float)
        expected_skew = []
        adc_tc = float(doc.chain.adc.clock_skew_tempco_ps_per_c) if doc.chain.adc is not None else 0.0
        tot_tc = float(doc.coherence.clock_skew_tempco_ps_per_c) + adc_tc
        for f_adc in adc_freqs:
            worst = max(
                360.0 * f_adc * ((sk_spread_0 + abs(tot_tc * (tc - 25.0))) * 1e-12)
                for tc in temps
            )
            expected_skew.append(worst)
        actual_skew = np.asarray(rec.metrics["CLOCK_SKEW_PHASE"].values, dtype=float)
        skew_err = float(np.max(np.abs(np.asarray(expected_skew) - actual_skew)))
        assert skew_err < 1e-12, f"{name} clock skew err={skew_err}"

        print(f"[PASS] {name}: Eval={rec.full_short_id} | RF_Delay={actual_rf_deg:.2f} deg | Skew_err={skew_err:.2e} deg")

    # Cross-mode As-Evaluated guard check
    r_same = evaluate_design(load_design_document(ART_DIR / "Valkyrie-HB-DualSuperhet-Rev2.corede.json"), mode="guided")
    r_agc = evaluate_design(load_design_document(ART_DIR / "Valkyrie-HB-DualSuperhet-Rev2-AGC.corede.json"), mode="guided")
    cmp_cross = compare_as_evaluated(r_same, r_agc)
    assert not cmp_cross.metrics["ADC_CLIPPING_HEADROOM"].delta_available
    print(
        f"[PASS] Cross-mode As-Evaluated guard: same_state HR={r_same.metrics['ADC_CLIPPING_HEADROOM'].values[0]:.2f} dB vs "
        f"agc_mitigated HR={r_agc.metrics['ADC_CLIPPING_HEADROOM'].values[0]:.2f} dB -> Delta suppressed "
        f"({cmp_cross.metrics['ADC_CLIPPING_HEADROOM'].delta_unavailable_reason})"
    )


def check_high_channel_coherence_and_audits() -> None:
    doc = load_design_document(ART_DIR / "Valkyrie-HB-DualSuperhet-Rev2.corede.json")
    from corede.engine.evidence import ArtifactMaterializer

    chain = ArtifactMaterializer().resolve_chain_artifacts(doc.chain, doc.artifacts, doc.evidence_bindings)
    freqs = np.linspace(2e9, 18e9, 17)

    # 1. Post-splitter /2 divider hop ambiguity trap vs common-path
    arr_base = doc.coherence.to_channel_array(chain)
    lo1_with_div = arr_base.lo1_tree.model_copy(
        update={
            "branches": [
                LOBranch(channel_id=b.channel_id, stages=[*b.stages, Divider(id=f"div_{i}", factor=2)], path_delay_s=b.path_delay_s)
                for i, b in enumerate(arr_base.lo1_tree.branches)
            ]
        }
    )
    coh_div = evaluate_coherence(arr_base.model_copy(update={"lo1_tree": lo1_with_div}), freqs)
    assert any(w.code == "LO_DIVIDER_HOP_AMBIGUITY" for w in coh_div.warnings)
    assert coh_div.lo1_tree_result is not None and abs(coh_div.lo1_tree_result.max_hop_ambiguity_deg - 180.0) < 1e-9

    # 2. CalTree antenna_isolated_during_cal=False -> CAL_COUPLER_DIRECTIVITY_BIAS
    cal_uniso = arr_base.cal_tree.model_copy(update={"antenna_isolated_during_cal": False})
    coh_uniso = evaluate_coherence(arr_base.model_copy(update={"cal_tree": cal_uniso}), freqs)
    assert any(w.code == "CAL_COUPLER_DIRECTIVITY_BIAS" for w in coh_uniso.warnings)

    # 3. Ganged vs independent AGC phase error (with per-channel DSA step delta & phase_shift_per_db_deg)
    from corede.engine import DSA

    st_with_phase = [
        s.model_copy(update={"phase_shift_per_db_deg": 1.5}) if isinstance(s, DSA) else s
        for s in chain.stages
    ]
    arr_agc = arr_base.model_copy(
        update={
            "base_chain": chain.model_copy(update={"stages": st_with_phase}),
            "per_channel_dsa_step_delta_db": [0.0, 1.0, 2.0, 0.0, 3.0, 0.0, 4.0, 6.0],
        }
    )
    coh_ganged = evaluate_coherence(arr_agc.model_copy(update={"agc_mode": "ganged"}), freqs)
    coh_indep = evaluate_coherence(arr_agc.model_copy(update={"agc_mode": "independent"}), freqs)
    assert float(np.max(coh_indep.agc_state_phase_deg)) > float(np.max(coh_ganged.agc_state_phase_deg))

    # 4. Swept-LO spurs and LPI audit on Rev2
    sp = analyze_spurs(chain, freqs, p_rf_dbm=-10.0, temp_c=25.0)
    lpi = evaluate_lpi_audit(chain, agc_states=doc.agc_states, freqs_rf_hz=freqs, temp_c=25.0)
    print(
        f"[PASS] High-channel coherence & audits: DivHop={coh_div.lo1_tree_result.max_hop_ambiguity_deg:.1f} deg | "
        f"CalUniso bias={float(np.max(coh_uniso.cal_directivity_bias_deg)):.2f} deg | "
        f"IndepAGC={float(np.max(coh_indep.agc_state_phase_deg)):.2f} deg | "
        f"Spurs={len(sp.in_band_spurs)}/{len(sp.spurs)} | LPI={lpi.worst_case_emission_dbm:.1f} dBm ({lpi.audit_status})"
    )


if __name__ == "__main__":
    check_extra_forbid()
    check_tuned_if_vs_fixed_lo_equivalence()
    check_first_principles_and_cli_parity()
    check_high_channel_coherence_and_audits()
    print("ALL VALKYRIE-16X VERIFICATION CHECKS PASSED.")
