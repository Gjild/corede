"""Mechanically locked static external/S2P physics benchmarks (Phase 2).

Verifies SHA-256 hashes of every file in tests/fixtures/ against
tests/fixture_hashes.sha256 before asserting <0.05 dB physics agreement.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import skrf
from skrf.network import cascade_list

from corede.engine import (
    ADC,
    LNA,
    T0_K,
    Antenna,
    Chain,
    Fidelity,
    Filter,
    adc_load_reflection_coeff,
    evaluate_cascade,
    load_touchstone_noise_si,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
HASH_MANIFEST = REPO_ROOT / "tests" / "fixture_hashes.sha256"


def test_fixture_hashes_intact() -> None:
    """Mechanical immutability gate: verify all fixture SHA-256 digests match manifest."""
    assert HASH_MANIFEST.exists(), "Missing tests/fixture_hashes.sha256"
    entries: list[tuple[str, str]] = []
    for line in HASH_MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel_path = line.split(None, 1)
        entries.append((digest, rel_path.strip()))
    assert len(entries) >= 4
    for expected_sha, rel_path in entries:
        fpath = REPO_ROOT / rel_path
        assert fpath.exists(), f"Missing locked fixture: {rel_path}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch on locked fixture {rel_path}"


def test_touchstone_v1_vs_v2_noise_rn_equivalence_under_mismatch() -> None:
    """Locked v1.0 (normalized rn=Rn/50) and v2.0 (SI Ohms) .s2p LNAs match to <1e-6 dB."""
    p_v1 = FIXTURES_DIR / "lna_v1_full_noise.s2p"
    p_v2 = FIXTURES_DIR / "lna_v2_full_noise.s2p"

    n1 = load_touchstone_noise_si(p_v1)
    n2 = load_touchstone_noise_si(p_v2)
    assert n1 is not None and n2 is not None
    assert n1[4] == "1.0" and n2[4] == "2.0"
    np.testing.assert_allclose(n1[3], n2[3], rtol=1e-6)  # Exact SI-Ohm R_n agreement

    freqs = np.linspace(2.0e9, 18.0e9, 9)
    ant = Antenna(id="ant", vswr=2.3, t_ant_mode="ieee_290k")
    lna_v1 = LNA(id="lna1", fidelity=Fidelity.SPARAM, s2p_path=p_v1)
    lna_v2 = LNA(id="lna1", fidelity=Fidelity.SPARAM, s2p_path=p_v2)

    res_v1 = evaluate_cascade(Chain(stages=[lna_v1], antenna=ant), freqs)
    res_v2 = evaluate_cascade(Chain(stages=[lna_v2], antenna=ant), freqs)

    np.testing.assert_allclose(res_v1.nf_ieee_db, res_v2.nf_ieee_db, atol=1e-6)
    np.testing.assert_allclose(res_v1.g_a_tot_db, res_v2.g_a_tot_db, atol=1e-6)
    assert not any(w.code == "ACTIVE_MISMATCH_NF_UNCERTAINTY" for w in res_v1.warnings)


def test_synthetic_scalar_nf_s2p_lna_and_if_filter_benchmark() -> None:
    """Locked synthetic constant-NF .s2p LNA + IF filter .s2p matches skrf + Friis <0.05 dB."""
    p_lna = FIXTURES_DIR / "lna_scalar_nf_synth_block.s2p"
    p_flt = FIXTURES_DIR / "bpf_if1_6g.s2p"
    freqs = np.linspace(5.4e9, 6.6e9, 7)

    ant = Antenna(id="ant", vswr=2.0, t_ant_mode="ieee_290k")
    lna = LNA(id="lna_synth", fidelity=Fidelity.SPARAM, s2p_path=p_lna)
    flt = Filter(id="flt_if1", fidelity=Fidelity.SPARAM, s2p_path=p_flt, topology="scalar")

    res = evaluate_cascade(Chain(stages=[lna, flt], antenna=ant), freqs)
    assert any(w.code == "ACTIVE_MISMATCH_NF_UNCERTAINTY" for w in res.warnings)

    # Independent skrf G_A reference + exact constant F_min=1.8 dB Friis
    net_lna = skrf.Network(str(p_lna)).interpolate(skrf.Frequency.from_f(freqs, unit="Hz"))
    net_flt = skrf.Network(str(p_flt)).interpolate(skrf.Frequency.from_f(freqs, unit="Hz"))
    net_casc = cascade_list([net_lna, net_flt])

    gs = ant.reflection_coeff(freqs)
    s11_1, s12_1, s21_1, s22_1 = net_lna.s[:, 0, 0], net_lna.s[:, 0, 1], net_lna.s[:, 1, 0], net_lna.s[:, 1, 1]
    gout_1 = s22_1 + (s12_1 * s21_1 * gs) / (1.0 - s11_1 * gs)
    ga_1 = (np.abs(s21_1) ** 2 * (1.0 - np.abs(gs) ** 2)) / (
        np.abs(1.0 - s11_1 * gs) ** 2 * (1.0 - np.abs(gout_1) ** 2)
    )
    s11_2, s12_2, s21_2, s22_2 = net_flt.s[:, 0, 0], net_flt.s[:, 0, 1], net_flt.s[:, 1, 0], net_flt.s[:, 1, 1]
    gout_2 = s22_2 + (s12_2 * s21_2 * gout_1) / (1.0 - s11_2 * gout_1)
    ga_2 = (np.abs(s21_2) ** 2 * (1.0 - np.abs(gout_1) ** 2)) / (
        np.abs(1.0 - s11_2 * gout_1) ** 2 * (1.0 - np.abs(gout_2) ** 2)
    )

    f1 = 10.0 ** (1.8 / 10.0)
    f2 = 1.0 + (1.0 / ga_2 - 1.0)
    nf_ref_db = 10.0 * np.log10(f1 + (f2 - 1.0) / ga_1)

    assert np.max(np.abs(res.nf_ieee_db - nf_ref_db)) < 0.05
    assert np.max(np.abs(res.g_t_tot_db - 10.0 * np.log10(
        (np.abs(net_casc.s[:, 1, 0]) ** 2 * (1.0 - np.abs(gs) ** 2))
        / np.abs(1.0 - gs * net_casc.s[:, 0, 0]) ** 2
    ))) < 0.05


def test_adc_s1p_load_fixture_matches_lumped_rc() -> None:
    """Locked .s1p ADC load fixture matches 100 Ohm || 0.3 pF analytical reflection."""
    p_s1p = FIXTURES_DIR / "adc_load_rc.s1p"
    freqs = np.linspace(50e6, 1.8e9, 10)
    adc_s1p = ADC(id="adc_s1p", fs_hz=2.5e9, p_fs_dbm=10.0, s1p_path=p_s1p)
    adc_rc = ADC(id="adc_rc", fs_hz=2.5e9, p_fs_dbm=10.0, r_in_diff_ohm=100.0, c_in_diff_f=0.3e-12)

    g_s1p = adc_load_reflection_coeff(adc_s1p, freqs, z_ref_load=100.0)
    g_rc = adc_load_reflection_coeff(adc_rc, freqs, z_ref_load=100.0)
    np.testing.assert_allclose(g_s1p, g_rc, atol=2e-3)
