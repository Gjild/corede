"""Independent first-principles physics & parity verification for HYPERION-32."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import corede.engine  # noqa: F401
from corede.engine import (
    K_BOLTZMANN,
    T0_K,
    evaluate_design,
    load_design_document,
    replay_comparison,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = ARTIFACTS_DIR / "workspace"
CLI_DIR = ARTIFACTS_DIR / "cli"


def albersheim_snr_db(pd: float, pfa: float, n_pulses: int) -> float:
    """Albersheim single-pulse / N-pulse noncoherent integration required SNR (dB)."""
    a = math.log(0.62 / pfa)
    b = math.log(pd / (1.0 - pd))
    snr1_lin = a + 0.12 * a * b + 1.7 * b
    if n_pulses <= 1:
        return 10.0 * math.log10(snr1_lin)
    # Albersheim N-pulse: SNR_N = -5*log10(N) + (6.2 + 4.54/sqrt(N+0.44)) * log10(A + 0.12*A*B + 1.7*B)
    snr_n_db = -5.0 * math.log10(n_pulses) + (6.2 + 4.54 / math.sqrt(n_pulses + 0.44)) * math.log10(snr1_lin)
    return snr_n_db


def itu_urban_tant_k(freq_hz: float) -> float:
    """ITU-R P.372-16 urban man-made + galactic noise temperature (K)."""
    f_mhz = max(freq_hz / 1e6, 0.1)
    fa_manmade_db = 76.8 - 27.7 * math.log10(f_mhz)
    fa_galactic_db = 52.0 - 23.0 * math.log10(f_mhz)
    t_ext = T0_K * (10.0 ** (fa_manmade_db / 10.0) + 10.0 ** (fa_galactic_db / 10.0))
    return max(t_ext, 50.0)


def main() -> None:
    checks: dict[str, dict[str, float | bool | str]] = {}

    # 1. ITU-R P.372 urban T_ant & Band A MDS
    t_ant_2m = itu_urban_tant_k(2.0e6)
    t_ant_50m = itu_urban_tant_k(50.0e6)
    rec_a_cli = json.loads((CLI_DIR / "Hyperion-BandA-HF-UHF-DirectRF.results.json").read_text())
    mds_a_2m_corede = rec_a_cli["metrics"]["MDS"]["values"][0]
    nf_a_2m_corede = rec_a_cli["metrics"]["NF_IEEE"]["values"][0]
    t_rx_2m = T0_K * (10.0 ** (nf_a_2m_corede / 10.0) - 1.0)
    t_sys_2m = t_ant_2m + t_rx_2m
    rbw = 200.0
    snr_db = 10.0
    mds_2m_fp = 10.0 * math.log10(K_BOLTZMANN * t_sys_2m * rbw / 1e-3) + snr_db
    checks["band_a_2mhz_mds"] = {
        "t_ant_2mhz_k": t_ant_2m,
        "t_ant_50mhz_k": t_ant_50m,
        "corede_mds_dbm": mds_a_2m_corede,
        "fp_mds_dbm": mds_2m_fp,
        "abs_err_db": abs(mds_a_2m_corede - mds_2m_fp),
    }

    # 2. Pulsed-ELINT ELINT_MDS vs COMINT MDS offset (tau_p = 20 ns -> B_det = 1/tau_p = 50 MHz)
    rec_b_cli = json.loads((CLI_DIR / "Hyperion-BandB-LSC-DirectRF.results.json").read_text())
    mds_b = np.array(rec_b_cli["metrics"]["MDS"]["values"], dtype=float)
    elint_b = np.array(rec_b_cli["metrics"]["ELINT_MDS"]["values"], dtype=float)
    # Check offset: ELINT_MDS - MDS = 10*log10(B_det / RBW) + (SNR_elint - SNR_comint)
    b_det = 1.0 / 20e-9
    snr_elint_1 = albersheim_snr_db(0.9, 1e-6, 1)
    snr_elint_16 = albersheim_snr_db(0.9, 1e-6, 16)
    expected_offset_db = 10.0 * math.log10(b_det / 200.0) + (snr_elint_1 - 10.0)
    actual_offset_db = float(np.max(elint_b - mds_b))
    checks["elint_offset_20ns"] = {
        "snr_elint_np1_db": snr_elint_1,
        "snr_elint_np16_db": snr_elint_16,
        "corede_offset_db": actual_offset_db,
        "fp_offset_db": expected_offset_db,
        "abs_err_db": abs(actual_offset_db - expected_offset_db),
    }

    # 3. Die-pin ADC clipping margin check on Band B Direct-RF
    hr_meta = rec_b_cli["metrics"]["ADC_CLIPPING_HEADROOM"]["metadata"]
    hr_val = rec_b_cli["metrics"]["ADC_CLIPPING_HEADROOM"]["values"][0]
    v_pk_hard = hr_meta["v_pk_hard_v"]
    v_fs_pk = hr_meta["v_fs_die_pk_v"]
    hr_fp = 20.0 * math.log10(v_fs_pk / v_pk_hard)
    checks["adc_die_pin_headroom"] = {
        "corede_headroom_db": hr_val,
        "fp_headroom_db": hr_fp,
        "abs_err_db": abs(hr_val - hr_fp),
    }

    # 4. RF_DELAY_PHASE & Multi-Corner CLOCK_SKEW_PHASE on Band C Dual-Superhet
    rec_c_cli = json.loads((CLI_DIR / "Hyperion-BandC-KuK-DualSuperhet.results.json").read_text())
    rf_del_corede = max(rec_c_cli["metrics"]["RF_DELAY_PHASE"]["values"])
    rf_del_fp = 360.0 * (2.0e9 / 2.0) * 4.5e-12
    skew_corede = max(rec_c_cli["metrics"]["CLOCK_SKEW_PHASE"]["values"])
    f_adc_in_max = max(rec_c_cli["metrics"]["CLOCK_SKEW_PHASE"]["metadata"]["adc_input_freqs_hz"])
    # Check across corners (-40, +25, +85 C): skew(T) = 1.5 ps + 0.02 ps/C * (T - 25)
    skew_ps_worst = max(abs(1.5 + 0.02 * (tc - 25.0)) for tc in (-40.0, 25.0, 85.0))
    skew_fp = 360.0 * f_adc_in_max * (skew_ps_worst * 1e-12)
    checks["coherence_phases_band_c"] = {
        "rf_delay_corede_deg": rf_del_corede,
        "rf_delay_fp_deg": rf_del_fp,
        "rf_delay_abs_err_deg": abs(rf_del_corede - rf_del_fp),
        "clock_skew_corede_deg": skew_corede,
        "clock_skew_fp_deg": skew_fp,
        "clock_skew_abs_err_deg": abs(skew_corede - skew_fp),
        "f_adc_in_max_hz": f_adc_in_max,
        "worst_skew_ps": skew_ps_worst,
    }

    # 5. 16-way LOTree split loss & x3 Multiplier scaling
    # source=10 dBm, /2 div=0 dB, x3 mult=-10 dB, com_buf=+14 dB -> +14 dBm into 16-way split (10*log10(16)+1.5 = 13.5412 dB) + 14 dB branch buf = 14.4588 dBm
    split_16_loss_fp = 10.0 * math.log10(16.0) + 1.5
    delivered_fp = 10.0 - 10.0 + 14.0 - split_16_loss_fp + 14.0
    summary = json.loads((ARTIFACTS_DIR / "hyperion_32_summary.json").read_text())
    delivered_corede = summary["coherence_and_signoff"]["lo_clean_min_dbm"]
    checks["lo_tree_16way"] = {
        "corede_delivered_dbm": delivered_corede,
        "fp_delivered_dbm": delivered_fp,
        "abs_err_db": abs(delivered_corede - delivered_fp),
    }

    # 6. Cross-entry-point parity: Python evaluate_design vs CLI eval vs Isolated Replay
    doc_rev2 = load_design_document(WORKSPACE_DIR / "Hyperion-BandC-KuK-DualSuperhet-Rev2-HW.corede.json")
    rec_py = evaluate_design(doc_rev2, mode="guided")
    rec_rev2_cli = json.loads((CLI_DIR / "Hyperion-BandC-KuK-DualSuperhet-Rev2-HW.results.json").read_text())
    rep_res = replay_comparison(Path("/tmp/hyperion32_isolated_replay/BandC-Trade-CLI.comparison.json"))
    mds_py = np.array(rec_py.metrics["MDS"].values, dtype=float)
    mds_cli = np.array(rec_rev2_cli["metrics"]["MDS"]["values"], dtype=float)
    checks["entry_point_parity"] = {
        "eval_id_match": rec_py.full_evaluation_id == rec_rev2_cli["full_evaluation_id"],
        "max_mds_diff_py_vs_cli_db": float(np.max(np.abs(mds_py - mds_cli))),
        "isolated_replay_reconciled": rep_res.reconciled,
        "isolated_replay_discrepancies": len(rep_res.discrepancies),
    }

    out_path = ARTIFACTS_DIR / "verify_hyperion_32_results.json"
    out_path.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
