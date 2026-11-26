"""Independent first-principles physics verification, CLI parity check,
comparison replay check, and Rev2 DSA closure check for Aegis-WB2.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from corede.engine import (
    evaluate_design_with_details,
    load_comparison_json,
    load_design_document,
    replace_stage,
    replay_comparison,
)

ART_DIR = Path(__file__).resolve().parent
K_BOLTZMANN = 1.380649e-23


def _first_principles_check(name: str, design_path: Path, cli_json_path: Path) -> None:
    doc = load_design_document(design_path)
    rec, casc, _coh, adc_iface, _comp = evaluate_design_with_details(doc, mode="guided")
    cli_data = json.loads(cli_json_path.read_text(encoding="utf-8"))

    # 1. Programmatic vs CLI Eval ID & overall status parity
    assert rec.full_short_id == cli_data["full_short_id"], (name, rec.full_short_id, cli_data["full_short_id"])
    assert rec.overall_status.value == cli_data["overall_status"], (name, rec.overall_status.value, cli_data["overall_status"])

    # 2. Independent MDS from T_sys (including ITU-R P.372 T_ant), RBW, SNR
    t_sys = np.asarray(casc.t_sys_k, dtype=float)
    mds_expected = 10.0 * np.log10(K_BOLTZMANN * t_sys * doc.scenario.rbw_hz * 1000.0) + doc.scenario.snr_min_db
    mds_reported = np.asarray(rec.metrics["MDS"].values, dtype=float)
    max_mds_err = float(np.max(np.abs(mds_expected - mds_reported)))
    assert max_mds_err < 1e-6, (name, max_mds_err)

    # 3. Independent RF-delay phase excursion: 360 * (RTBW/2) * max_delta_tau_rf
    delays = np.asarray(doc.coherence.per_channel_rf_delay_s, dtype=float)
    delta_tau_rf = float(np.max(delays) - np.min(delays))
    rf_delay_expected = 360.0 * (doc.scenario.rtbw_hz / 2.0) * delta_tau_rf
    rf_delay_reported = max(float(v) for v in rec.metrics["RF_DELAY_PHASE"].values if v is not None)
    rf_delay_err = abs(rf_delay_expected - rf_delay_reported)
    assert rf_delay_err < 1e-6, (name, rf_delay_expected, rf_delay_reported)

    # 4. Independent ADC clock-skew phase across [-40, 25, 85] C at mapped ADC input freq
    skews = np.asarray(doc.coherence.per_channel_clock_skew_ps, dtype=float)
    base_skew_ps = float(np.max(skews) - np.min(skews))
    tempco = float(doc.coherence.clock_skew_tempco_ps_per_c)
    worst_skew_s = max(abs(base_skew_ps + tempco * abs(t - 25.0)) for t in doc.scenario.coherence_temp_corners_c) * 1e-12
    f_adc_raw = casc.freqs_if2_hz if casc.freqs_if2_hz is not None else (
        casc.freqs_if_hz if casc.freqs_if_hz is not None else casc.freqs_rf_hz
    )
    f_adc_in = np.asarray(f_adc_raw, dtype=float)
    skew_expected = float(np.max(360.0 * f_adc_in * worst_skew_s))
    skew_reported = max(float(v) for v in rec.metrics["CLOCK_SKEW_PHASE"].values if v is not None)
    skew_err = abs(skew_expected - skew_reported)
    assert skew_err < 1e-4, (name, skew_expected, skew_reported)

    # 5. Independent ADC die-pin hard clipping headroom
    assert adc_iface is not None
    v_fs_pk = float(adc_iface.v_fs_die_pk_v)
    v_pk_hard = float(adc_iface.v_pk_hard_v)
    hr_expected = 20.0 * math.log10(v_fs_pk / v_pk_hard)
    hr_vals = [float(v) for v in rec.metrics["ADC_CLIPPING_HEADROOM"].values if v is not None]
    hr_reported = min(hr_vals)
    hr_err = abs(hr_expected - hr_reported)
    assert hr_err < 1e-4, (name, hr_expected, hr_reported)

    print(
        f"[OK] {name:26s} | EvalID={rec.full_short_id} | "
        f"|MDS_err|={max_mds_err:.2e} dB | |RF_err|={rf_delay_err:.2e} deg | "
        f"|Skew_err|={skew_err:.2e} deg (exp={skew_expected:.2f} deg) | "
        f"|HR_err|={hr_err:.2e} dB (exp={hr_expected:.2f} dB)"
    )


def _check_comparison_replay(name: str, cmp_path: Path) -> None:
    cmp_rec = load_comparison_json(cmp_path)
    replay = replay_comparison(cmp_rec)
    assert replay.reconciled, (name, replay.discrepancies)
    for row in cmp_rec.metrics.values():
        if row.worst_a is not None and row.worst_b is not None and row.worst_delta is not None:
            err = abs((row.worst_b - row.worst_a) - row.worst_delta)
            assert err < 1e-9, (name, row.metric, err)
    print(
        f"[OK] Replay {name:16s} | Reconciled={replay.reconciled} | "
        f"Decision={cmp_rec.decision_note.decision if cmp_rec.decision_note else None} | "
        f"Deltas checked={len(cmp_rec.metrics)}"
    )


def _check_pulsed_elint_and_rev2_closure() -> None:
    doc = load_design_document(ART_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    _rec, casc, _coh, _ai, _comp = evaluate_design_with_details(doc, mode="guided")
    tau_p = 100e-9
    b_det = 1.0 / tau_p  # 10 MHz matched-filter BW
    t_sys_max = float(np.max(casc.t_sys_k))
    mds_pulse_10db = 10.0 * math.log10(K_BOLTZMANN * t_sys_max * b_det * 1000.0) + 10.0
    mds_pulse_13db = 10.0 * math.log10(K_BOLTZMANN * t_sys_max * b_det * 1000.0) + 13.0
    print(
        f"[OK] Pulsed-ELINT (tau_p=100 ns, B_det=10 MHz) on HB-DualSuperhet-Rev2: "
        f"max T_sys={t_sys_max:.1f} K | "
        f"MDS(SNR=10 dB)={mds_pulse_10db:.2f} dBm | MDS(SNR=13 dB)={mds_pulse_13db:.2f} dBm"
    )

    # Rev2 DSA Closure Sweep (0..10 dB)
    print("\n--- Rev2 DSA Closure Sweep (7400-7800 MHz, 400 MHz RTBW, -15 dBm blocker) ---")
    dsa1 = next(s for s in doc.chain.stages if s.id == "dsa1")
    feasible = []
    for att in np.linspace(0.0, 10.0, 21):
        d_test = doc.model_copy(
            update={"chain": replace_stage(doc.chain, "dsa1", dsa1.model_copy(update={"attenuation_db": float(att)}))}
        )
        rec, _c, _coh, _ai, _comp = evaluate_design_with_details(d_test, mode="guided")
        mds_max = max(float(v) for v in rec.metrics["MDS"].values if v is not None)
        sfdr3_min = min(float(v) for v in rec.metrics["SFDR3"].values if v is not None)
        hr_min = min(float(v) for v in rec.metrics["ADC_CLIPPING_HEADROOM"].values if v is not None)
        rf_max = max(float(v) for v in rec.metrics["RF_DELAY_PHASE"].values if v is not None)
        ok = (mds_max <= -125.0) and (sfdr3_min >= 80.0) and (hr_min >= 6.0) and (rf_max <= 3.0)
        if ok:
            feasible.append((att, mds_max, sfdr3_min, hr_min))
        if att in (0.0, 2.5, 4.0, 4.5, 5.0, 5.5, 6.0, 9.9):
            print(
                f"  dsa1={att:4.1f} dB | MDS={mds_max:7.2f} dBm | SFDR3={sfdr3_min:5.2f} dB | "
                f"HR={hr_min:5.2f} dB | RF_delay={rf_max:4.2f} deg | FEASIBLE={ok}"
            )
    print(f"Feasible dsa1 points closing all 4 criteria: {[round(x[0], 1) for x in feasible]}")


def main() -> None:
    for name in [
        "Aegis-LB-DirectRF",
        "Aegis-LB-Superhet",
        "Aegis-HB-SingleSuperhet",
        "Aegis-HB-DualSuperhet",
        "Aegis-HB-DualSuperhet-Rev2",
    ]:
        _first_principles_check(name, ART_DIR / f"{name}.corede.json", ART_DIR / f"cli_{name}.results.json")

    _check_comparison_replay("Aegis-LB-Trade", ART_DIR / "Aegis-LB-Trade.comparison.json")
    _check_comparison_replay("Aegis-HB-Trade", ART_DIR / "Aegis-HB-Trade.comparison.json")
    _check_pulsed_elint_and_rev2_closure()


if __name__ == "__main__":
    main()
