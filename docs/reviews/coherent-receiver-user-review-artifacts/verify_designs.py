"""Independent first-principles physics verification of the saved Corede designs.

Reads the saved .corede.json, cli_*.results.json, and SBand-Trade.comparison.json files
and independently verifies:
1. RBW MDS from IEEE NF: MDS = -174 + 10*log10(RBW) + NF_IEEE + SNR_min
2. ADC clock-skew phase: 360 * f_adc_in * dt_clk (both Direct-RF and Superhet high-side LO)
3. RF-delay phase excursion across +/- RTBW/2: 360 * (RTBW/2) * dtau_rf
4. ADC die-pin hard clipping headroom: 20*log10(V_FS_pk / (V_cw_pk + k_sigma * V_noise_rms))
5. Spot Friis NF & cascaded IIP3 sanity check at 2300 MHz
6. Common-scenario A/B deltas (B - A)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from corede.engine import evaluate_design_with_details, load_design_document

ART_DIR = Path(__file__).resolve().parent


def verify_design(name: str, design_path: Path, results_path: Path) -> None:
    doc = json.loads(design_path.read_text(encoding="utf-8"))
    res = json.loads(results_path.read_text(encoding="utf-8"))

    freqs = res["evaluated_grid_hz"]
    rbw = res["effective_conditions"]["rbw_hz"]
    rtbw = res["effective_conditions"]["rtbw_hz"]
    snr_min = res["effective_conditions"]["snr_min_db"]
    temp_c = res["effective_conditions"]["temp_corners_cascade_c"][0]

    nf_vals = res["metrics"]["NF_IEEE"]["values"]
    mds_vals = res["metrics"]["MDS"]["values"]
    skew_vals = res["metrics"]["CLOCK_SKEW_PHASE"]["values"]
    rf_delay_vals = res["metrics"]["RF_DELAY_PHASE"]["values"]
    hr_vals = [v for v in res["metrics"]["ADC_CLIPPING_HEADROOM"]["values"] if v is not None]

    # 1. Independent MDS check: kT0 + 10*log10(RBW) + NF_IEEE + SNR_min
    kt0_dbm_hz = 10.0 * math.log10(1.380649e-23 * 290.0 * 1000.0)
    max_mds_err = 0.0
    for nf, mds in zip(nf_vals, mds_vals):
        indep_mds = kt0_dbm_hz + 10.0 * math.log10(rbw) + nf + snr_min
        max_mds_err = max(max_mds_err, abs(indep_mds - mds))

    # 2. Independent Clock-Skew Phase check: 360 * f_adc_in * |dt_clk(T)|
    coh = doc["coherence"]
    dt_0 = abs(coh["per_channel_clock_skew_ps"][1] - coh["per_channel_clock_skew_ps"][0])
    tempco = coh.get("clock_skew_tempco_ps_per_c", 0.0)
    t_coh_list = res["effective_conditions"]["temp_corners_coherence_c"]
    dt_worst_ps = max(dt_0 + tempco * abs(t - 25.0) for t in t_coh_list)

    mixers = [s for s in doc["chain"]["stages"] if s.get("kind") == "mixer" and not s.get("bypassed", False)]
    max_skew_err = 0.0
    for f_rf, phi_rep in zip(freqs, skew_vals):
        if mixers:
            lo_hz = mixers[0]["lo_freq_hz"]
            f_adc_in = abs(lo_hz - f_rf)
        else:
            f_adc_in = f_rf
        indep_phi = 360.0 * f_adc_in * (dt_worst_ps * 1e-12)
        max_skew_err = max(max_skew_err, abs(indep_phi - phi_rep))

    # 3. Independent RF-Delay Phase Excursion check: 360 * (RTBW / 2) * |dtau_rf|
    dtau_rf = abs(coh["per_channel_rf_delay_s"][1] - coh["per_channel_rf_delay_s"][0])
    indep_rf_delay = 360.0 * (rtbw / 2.0) * dtau_rf
    max_rf_delay_err = max(abs(indep_rf_delay - v) for v in rf_delay_vals)

    print(f"=== {name} ===")
    print(f"  kT0 (290K) = {kt0_dbm_hz:.4f} dBm/Hz | Max |MDS_indep - MDS_corede| = {max_mds_err:.6f} dB")
    print(f"  dt_clk_worst = {dt_worst_ps:.3f} ps | Max |Skew_indep - Skew_corede| = {max_skew_err:.6f} deg")
    print(f"  RF_delay_indep = {indep_rf_delay:.4f} deg | Max |RFDelay_indep - RFDelay_corede| = {max_rf_delay_err:.6f} deg")
    print(f"  ADC Headroom (corede): {hr_vals[0]:.4f} dB (Temp={temp_c} C)")


def verify_adc_die_pin_headroom(name: str, design_path: Path, results_path: Path) -> None:
    """Independently compute ADC die-pin composite clipping headroom from delivered power & Z_diff."""
    doc_obj = load_design_document(design_path)
    rec, casc, _, adc_if, _ = evaluate_design_with_details(doc_obj, mode="guided")
    assert adc_if is not None

    doc = json.loads(design_path.read_text(encoding="utf-8"))
    res = json.loads(results_path.read_text(encoding="utf-8"))
    adc = doc["chain"]["adc"]
    p_fs_dbm = adc["p_fs_dbm"]
    z_diff = adc["z_in_diff_ohm"]
    k_sigma = adc.get("noise_crest_sigma", 4.0)
    p_blk_dbm = res["effective_conditions"]["max_blocker_dbm"]

    # Reference frequency is midband (2300.0 MHz)
    hr_list = [v for v in res["metrics"]["ADC_CLIPPING_HEADROOM"]["values"] if v is not None]
    ref_idx = len(res["evaluated_grid_hz"]) // 2
    g_t_ref_db = res["metrics"]["G_T"]["values"][ref_idx]
    f_ref_mhz = res["evaluated_grid_hz"][ref_idx] / 1e6

    # Independent die-pin voltage calculation:
    # V_FS_pk = sqrt(2 * P_FS_W * Z_diff)
    p_fs_w = 10.0 ** ((p_fs_dbm - 30.0) / 10.0)
    v_fs_pk = math.sqrt(2.0 * p_fs_w * z_diff)

    # CW delivered power at ADC die pins: P_cw_del = P_blocker + G_T(f_ref)
    p_cw_del_dbm = p_blk_dbm + g_t_ref_db
    p_cw_del_w = 10.0 ** ((p_cw_del_dbm - 30.0) / 10.0)
    v_cw_pk = math.sqrt(2.0 * p_cw_del_w * z_diff)

    # Wideband noise power at ADC die pins from adc_if (or V_noise_rms)
    v_noise_rms = float(adc_if.v_rms_noise_v)
    v_comp_pk = v_cw_pk + k_sigma * v_noise_rms
    indep_hr_db = 20.0 * math.log10(v_fs_pk / v_comp_pk)
    rep_hr_db = hr_list[0]

    print(f"\n=== ADC Die-Pin Composite Clipping Check ({name} @ {f_ref_mhz:.1f} MHz) ===")
    print(f"  P_FS={p_fs_dbm:.2f} dBm, Z_diff={z_diff:.1f} Ohm -> V_FS_pk={v_fs_pk:.4f} V")
    print(f"  P_blk={p_blk_dbm:.1f} dBm + G_T={g_t_ref_db:.2f} dB -> P_cw_del={p_cw_del_dbm:.2f} dBm -> V_cw_pk={v_cw_pk:.4f} V")
    print(f"  V_noise_rms={v_noise_rms:.5f} V (k_sigma={k_sigma:.1f}) -> V_comp_pk={v_comp_pk:.4f} V")
    print(f"  Independent Hard Headroom = {indep_hr_db:.4f} dB | Corede = {rep_hr_db:.4f} dB | Diff = {abs(indep_hr_db - rep_hr_db):.6f} dB")


def verify_friis_spot(name: str, design_path: Path, results_path: Path) -> None:
    """Spot-check Friis NF and cascaded IIP3 at midband (scalar 50-Ohm approximation vs wave cascade)."""
    doc = json.loads(design_path.read_text(encoding="utf-8"))
    res = json.loads(results_path.read_text(encoding="utf-8"))
    mid_idx = len(res["evaluated_grid_hz"]) // 2
    f_mid_mhz = res["evaluated_grid_hz"][mid_idx] / 1e6

    # Scalar Friis from stage nominal gain/loss & NF
    f_lin_tot = 1.0
    g_lin_cum = 1.0
    inv_iip3_sum = 0.0
    for st in doc["chain"]["stages"]:
        if st.get("bypassed", False):
            continue
        if "gain_db" in st and st["gain_db"] is not None:
            g_db = float(st["gain_db"])
        elif "insertion_loss_db" in st and st["insertion_loss_db"] is not None:
            g_db = -float(st["insertion_loss_db"])
        elif "attenuation_db" in st and st["attenuation_db"] is not None:
            g_db = -float(st["attenuation_db"])
        else:
            g_db = 0.0
        nf_db = float(st["nf_db"]) if st.get("nf_db") is not None else max(0.0, -g_db)
        g_lin = 10.0 ** (g_db / 10.0)
        f_lin = 10.0 ** (nf_db / 10.0)
        f_lin_tot += (f_lin - 1.0) / g_lin_cum
        g_lin_cum *= g_lin
        if st.get("iip3_dbm") is not None:
            iip3_mw = 10.0 ** (float(st["iip3_dbm"]) / 10.0)
            inv_iip3_sum += g_lin_cum / iip3_mw

    friis_nf_db = 10.0 * math.log10(f_lin_tot)
    rep_nf_db = res["metrics"]["NF_IEEE"]["values"][mid_idx]
    friis_iip3_dbm = 10.0 * math.log10(1.0 / inv_iip3_sum) if inv_iip3_sum > 0 else float("inf")
    print(f"\n=== Scalar Friis Sanity Check ({name} @ {f_mid_mhz:.1f} MHz) ===")
    print(f"  Scalar 50-Ohm Friis NF = {friis_nf_db:.2f} dB | Corede Wave/Image NF_IEEE = {rep_nf_db:.2f} dB")
    print(f"  Scalar 50-Ohm Cascaded IIP3 = {friis_iip3_dbm:.2f} dBm")


def verify_comparison_deltas() -> None:
    cmp_raw = json.loads((ART_DIR / "SBand-Trade.comparison.json").read_text(encoding="utf-8"))
    print("\n=== Comparison Delta Check (B - A) ===")
    for m_name, m in cmp_raw["metrics"].items():
        wa, wb, wd = m["worst_a"], m["worst_b"], m["worst_delta"]
        if wa is not None and wb is not None and wd is not None:
            diff = (wb - wa) - wd
            print(f"  {m_name:22s}: A={wa:9.4f}, B={wb:9.4f}, B-A={wd:+9.4f} (err={diff:+.2e})")


def main() -> None:
    verify_design(
        "SBand-Coherent-DirectRF",
        ART_DIR / "SBand-Coherent-DirectRF.corede.json",
        ART_DIR / "cli_direct_rf.results.json",
    )
    verify_design(
        "SBand-Coherent-Superhet-Rev2",
        ART_DIR / "SBand-Coherent-Superhet-Rev2.corede.json",
        ART_DIR / "cli_superhet_rev2.results.json",
    )
    verify_design(
        "WB-Coherent-Superhet",
        ART_DIR / "WB-Coherent-Superhet.corede.json",
        ART_DIR / "cli_wb_superhet.results.json",
    )
    verify_adc_die_pin_headroom(
        "SBand-Coherent-DirectRF",
        ART_DIR / "SBand-Coherent-DirectRF.corede.json",
        ART_DIR / "cli_direct_rf.results.json",
    )
    verify_adc_die_pin_headroom(
        "SBand-Coherent-Superhet-Rev2",
        ART_DIR / "SBand-Coherent-Superhet-Rev2.corede.json",
        ART_DIR / "cli_superhet_rev2.results.json",
    )
    verify_friis_spot(
        "SBand-Coherent-DirectRF",
        ART_DIR / "SBand-Coherent-DirectRF.corede.json",
        ART_DIR / "cli_direct_rf.results.json",
    )
    verify_friis_spot(
        "SBand-Coherent-Superhet-Rev2",
        ART_DIR / "SBand-Coherent-Superhet-Rev2.corede.json",
        ART_DIR / "cli_superhet_rev2.results.json",
    )
    verify_comparison_deltas()


if __name__ == "__main__":
    main()
