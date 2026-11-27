"""Generate custom synthetic hardware fixtures for HYPERION-32 stress testing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURES_DIR.mkdir(parents=True, exist_ok=True)


def write_lna_kband_partial_noise_s2p() -> Path:
    """Touchstone v1.0: S-params 6.0-26.5 GHz, noise block stops early at 18.0 GHz."""
    freqs_ghz = np.linspace(6.0, 26.5, 42)
    lines = [
        "! Synthetic K-Band LNA with 6-26.5 GHz S-params and 6-18 GHz partial noise block",
        "# GHz S MA R 50",
    ]
    for f in freqs_ghz:
        t = (f - 6.0) / (26.5 - 6.0)
        s21_db = 21.0 - 2.5 * t
        s21_mag = 10.0 ** (s21_db / 20.0)
        s21_ang = (-120.0 * t - 30.0) % 360.0 - 180.0
        s11_mag = 0.14 + 0.08 * t
        s11_ang = (-95.0 * t + 20.0) % 360.0 - 180.0
        s22_mag = 0.12 + 0.07 * t
        s22_ang = (-110.0 * t - 15.0) % 360.0 - 180.0
        s12_db = -42.0 + 4.0 * t
        s12_mag = 10.0 ** (s12_db / 20.0)
        s12_ang = 70.0 - 40.0 * t
        lines.append(
            f"{f:.4f}  {s11_mag:.5f} {s11_ang:7.2f}  {s21_mag:.5f} {s21_ang:7.2f}  "
            f"{s12_mag:.6f} {s12_ang:7.2f}  {s22_mag:.5f} {s22_ang:7.2f}"
        )

    lines.append("! Noise parameters (stop at 18.0 GHz; r_n normalized to R0=50 Ohm)")
    noise_freqs_ghz = np.linspace(6.0, 18.0, 13)
    for f in noise_freqs_ghz:
        t = (f - 6.0) / (18.0 - 6.0)
        fmin_db = 1.40 + 0.70 * t
        gopt_mag = 0.18 + 0.06 * t
        gopt_ang = 35.0 - 50.0 * t
        rn_norm = 0.22 + 0.08 * t  # R_n = 11..15 Ohm -> normalized r_n = 0.22..0.30
        lines.append(f"{f:.4f}  {fmin_db:.4f}  {gopt_mag:.5f} {gopt_ang:7.2f}  {rn_norm:.5f}")

    out = FIXTURES_DIR / "lna_kband_partial_noise.s2p"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_bench_nf_csv() -> Path:
    """Bench NF table covering 6.0-18.0 GHz (stops before 26.5 GHz)."""
    freqs_hz = np.linspace(6.0e9, 18.0e9, 13)
    lines = ["freq_hz,nf_db"]
    for f in freqs_hz:
        t = (f - 6.0e9) / (18.0e9 - 6.0e9)
        nf = 1.65 + 0.75 * t + 0.05 * math.sin(4.0 * t)
        lines.append(f"{f:.1f},{nf:.4f}")
    out = FIXTURES_DIR / "lna_bench_nf_50ohm.csv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def write_malformed_s2p() -> Path:
    """Corrupted Touchstone file for UI/engine negative control."""
    out = FIXTURES_DIR / "malformed_bad.s2p"
    out.write_text(
        "! Corrupted Touchstone\n# GHz S MA R 50\n6.000  not_a_number  0.0\n",
        encoding="utf-8",
    )
    return out


if __name__ == "__main__":
    p1 = write_lna_kband_partial_noise_s2p()
    p2 = write_bench_nf_csv()
    p3 = write_malformed_s2p()
    print(f"Wrote: {p1}, {p2}, {p3}")
