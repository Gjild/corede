"""Regression tests for second adversarial review findings (Phases 1–4).

Covers all 5 fix workstreams without touching locked benchmark files or fixtures:
1. Unified requirement & coverage compliance (RBW/SNR mismatch, out-of-coverage
   extrapolation, partial freq/temp coverage, unevaluated requirements, unknown keys).
2. Shared EvaluationIdentity & cache/export invalidation (temperature, linearity,
   tolerances, stale cascade/MC/Tornado, same-path .s2p edits, Phase 3 scenario tags).
3. Honest synthesis feasibility & validation coverage (optimizer_converged vs feasible,
   failed corner, narrow feature between search points, forward die-pin ADC check).
4. Parameter-level provenance, strict overlays, honest s2p importer, and MC yield
   transparency (nominal_only vs assumed vs explicit, 95% failure UB, custom temp corners).
5. Export round-trips (compilable/executable Python override, complex JSON sidecar),
   FilterBranch topology validation, nested overlay addressability, and corede CLI.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from pydantic import ValidationError
import pytest
import skrf

from corede.designs.presets.elint_dual_superhet import elint_dual_superhet_chain
from corede.designs.presets.sub6_baseline import direct_rf_shelter_chain, get_presets
from corede.engine import (
    ADC,
    DSA,
    LNA,
    BandSpec,
    BlockerProfile,
    ButterworthFilter,
    Chain,
    ComplianceStatus,
    ConservatismConfig,
    CWBlocker,
    Fidelity,
    Filter,
    FilterBranch,
    GenericDSA,
    GenericLNA,
    GenericMixer,
    GenericSwitchedBank,
    InlineSParams,
    RequirementSpec,
    align_chain_to_spec,
    apply_evb_overlays,
    bypass_stage,
    deembed_2x_thru_audited,
    evaluate_cascade,
    evaluate_compliance,
    evaluate_cosite,
    export_chain_sidecar_json,
    generate_override_snippet,
    insert_stage,
    load_chain_sidecar_json,
    replace_stage,
    run_monte_carlo,
    run_oat_tornado,
    synthesize_gain_distribution,
    validate_spec_limits,
)
from corede.render.report import generate_pdr_cdr_report, resolve_report_spec_limits
from corede.tools.import_s2p import build_cots_node_from_s2p, inspect_s2p
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"


# ---------------------------------------------------------------------------
# 1. Unified Requirement & Coverage Compliance
# ---------------------------------------------------------------------------
def test_compliance_rbw_snr_condition_mismatch_never_passes_and_fails_at_spec() -> None:
    """Review probe 1: 1 kHz / 10 dB chain vs 100 kHz / 20 dB spec (-125 dBm) must never PASS."""
    freqs = np.array([0.9e9, 1.0e9, 1.1e9])
    amp = LNA(id="amp", gain_db=18.0, nf_db=2.0, iip3_dbm=15.0, iip2_dbm=40.0, p1db_dbm=5.0, dc_power_w=1.5)
    chain = Chain(name="bench", stages=[amp], rbw_hz=1e3, snr_min_db=10.0)
    spec = RequirementSpec(
        f_min_hz=float(freqs[0]),
        f_max_hz=float(freqs[-1]),
        rbw_hz=1e5,
        rtbw_hz=20e6,
        ref_snr_db=20.0,
        target_mds_dbm=-125.0,
        max_dc_power_w=1.0,
    )

    # Default compliance detects condition mismatch (never awards PASS!)
    comp_mismatch = evaluate_compliance(chain, freqs, spec=spec)
    mds_row = comp_mismatch.row_by_metric("MDS")
    assert mds_row is not None
    assert mds_row.status == ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH
    assert mds_row.condition_mismatch is True
    assert comp_mismatch.overall_status != ComplianceStatus.PASS
    assert any(w.code == "COMPLIANCE_CONDITION_MISMATCH" for w in comp_mismatch.warnings)

    # Explicit max_dc_power_w requirement is evaluated (1.5 W > 1.0 W -> FAIL)
    dc_row = comp_mismatch.row_by_metric("MAX_DC_POWER")
    assert dc_row is not None
    assert dc_row.status == ComplianceStatus.FAIL
    assert dc_row.nominal_margin == pytest.approx(-0.5, abs=1e-6)

    # Unevaluated requirements (e.g. MAX_LPI, FIXED_SPUR_SFDR) have explicit rows
    lpi_row = comp_mismatch.row_by_metric("MAX_LPI")
    assert lpi_row is not None and lpi_row.status == ComplianceStatus.UNEVALUATED

    # Enforcing spec conditions evaluates at 100 kHz / 20 dB -> MDS ~ -101.98 dBm -> FAIL (-23.02 dB margin)
    comp_enforced = evaluate_compliance(chain, freqs, spec=spec, enforce_spec_conditions=True)
    mds_enf = comp_enforced.row_by_metric("MDS")
    assert mds_enf is not None
    assert mds_enf.status == ComplianceStatus.FAIL
    assert mds_enf.nominal_value == pytest.approx(-101.98, abs=0.05)
    assert mds_enf.nominal_margin == pytest.approx(-23.02, abs=0.05)

    # Report HTML reflects the mismatch (never renders PASS badge for MDS)
    html_doc = generate_pdr_cdr_report(chain, freqs, spec=spec)
    mds_start = html_doc.index("<tr><td>MDS</td>")
    mds_end = html_doc.index("</tr>", mds_start)
    mds_html = html_doc[mds_start:mds_end]
    assert "UNEVALUATED (COND MISMATCH)" in mds_html
    assert ">PASS<" not in mds_html


def test_compliance_out_of_coverage_extrapolation_and_unknown_metric_rejected() -> None:
    """Out-of-coverage inline/s2p extrapolation cannot earn unconditional PASS; unknown keys raise ValueError."""
    f_data = np.array([0.9e9, 1.0e9, 1.1e9])
    s_data = np.zeros((3, 2, 2), dtype=np.complex128)
    s_data[:, 1, 0] = 10.0 ** (18.0 / 20.0)
    s_data[:, 0, 1] = 0.01
    amp = LNA(
        id="amp_oob",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=f_data, s=s_data),
        nf_db=2.0,
        iip3_dbm=15.0,
    )
    chain = Chain(name="oob_bench", stages=[amp])
    freqs_oob = np.array([0.9e9, 1.1e9, 1.4e9])  # 1.4 GHz is outside [0.9, 1.1] GHz!

    comp = evaluate_compliance(chain, freqs_oob, spec_limits={"NF_IEEE": 3.0})
    assert comp.extrapolated is True
    assert "amp_oob" in comp.extrapolated_stages
    nf_row = comp.row_by_metric("NF_IEEE")
    assert nf_row is not None
    assert nf_row.extrapolated is True
    assert nf_row.status == ComplianceStatus.PROVISIONAL_EXTRAPOLATED
    assert comp.overall_status == ComplianceStatus.PROVISIONAL_EXTRAPOLATED

    html_doc = generate_pdr_cdr_report(chain, freqs_oob, spec_limits={"NF_IEEE": 3.0})
    nf_start = html_doc.index("<tr><td>NF_IEEE</td>")
    nf_end = html_doc.index("</tr>", nf_start)
    nf_html = html_doc[nf_start:nf_end]
    assert "PROVISIONAL (EXTRAPOLATED)" in nf_html
    assert ">PASS<" not in nf_html

    # Unknown override key (typo NF_IIEE) must raise ValueError immediately
    with pytest.raises(ValueError, match="Unknown compliance metric"):
        validate_spec_limits({"NF_IIEE": 3.0})
    with pytest.raises(ValueError, match="Unknown compliance metric"):
        resolve_report_spec_limits(None, {"NF_IIEE": 3.0})
    with pytest.raises(ValueError, match="Unknown compliance metric"):
        generate_pdr_cdr_report(chain, freqs_oob, spec_limits={"NF_IIEE": 3.0})


def test_compliance_partial_vs_full_freq_and_temp_coverage() -> None:
    """Partial temp/freq coverage yields PROVISIONAL_PARTIAL_COVERAGE; full coverage yields PASS."""
    freqs_full = np.array([0.9e9, 1.0e9, 1.1e9])
    amp = LNA(id="amp_cov", gain_db=18.0, nf_db=2.0, iip3_dbm=20.0, iip2_dbm=50.0, p1db_dbm=10.0)
    spec = RequirementSpec(
        f_min_hz=0.9e9,
        f_max_hz=1.1e9,
        rbw_hz=1e3,
        rtbw_hz=20e6,
        ref_snr_db=10.0,
        target_mds_dbm=-125.0,
        sfdr3_db=60.0,
        sfdr2_db=50.0,
    )
    chain = align_chain_to_spec(Chain(name="cov_chain", stages=[amp]), spec)

    # Nominal 25C only -> partial temperature coverage relative to [-40, +85] C
    comp_nom = evaluate_compliance(chain, freqs_full, spec=spec, conservatism=ConservatismConfig.nominal())
    assert comp_nom.freq_coverage_full is True
    assert comp_nom.temp_coverage_full is False
    mds_nom = comp_nom.row_by_metric("MDS")
    assert mds_nom is not None and mds_nom.status == ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE

    # Worst-case corner (-40/25/85C) + full frequency span -> unconditional PASS on evaluated RF metrics
    comp_full = evaluate_compliance(chain, freqs_full, spec=spec, conservatism=ConservatismConfig.worst_case_revA())
    assert comp_full.freq_coverage_full is True
    assert comp_full.temp_coverage_full is True
    mds_full = comp_full.row_by_metric("MDS")
    assert mds_full is not None and mds_full.status == ComplianceStatus.PASS


# ---------------------------------------------------------------------------
# 2. Shared Evaluation Identity & Cache/Export Invalidation
# ---------------------------------------------------------------------------
def test_workbench_temperature_and_linearity_sync_and_report_export() -> None:
    """Review probe 2a: changing operating temp to 85C updates cascade, MC, Tornado & exports cleanly."""
    from corede.engine.document import DesignDocument, DesignRequirements, EvaluationScenario

    freqs = np.array([0.9e9, 1.0e9, 1.1e9])
    amp = LNA(
        id="amp_t",
        gain_db=18.0,
        nf_db=2.0,
        iip3_dbm=15.0,
        iip2_dbm=40.0,
        p1db_dbm=5.0,
        nf_tempco_db_per_c=0.03,
    )
    spec = RequirementSpec(
        f_min_hz=0.9e9,
        f_max_hz=1.1e9,
        rbw_hz=1e3,
        rtbw_hz=20e6,
        ref_snr_db=10.0,
        target_mds_dbm=-125.0,
    )
    chain = align_chain_to_spec(Chain(name="temp_bench", stages=[amp]), spec)
    doc = DesignDocument(
        name="temp_bench",
        chain=chain,
        requirements=DesignRequirements(spec=spec, enabled_targets=["MDS"]),
        scenario=EvaluationScenario(
            freqs_hz=[float(f) for f in freqs],
            grid_mode="fixed",
            f_min_hz=float(freqs[0]),
            f_max_hz=float(freqs[-1]),
            rbw_hz=float(chain.rbw_hz),
            rtbw_hz=float(chain.rtbw_hz),
            snr_min_db=float(chain.snr_min_db),
            temp_c=25.0,
        ),
    )

    session = WorkbenchSession()
    slot = session.open_document(doc, evaluate=True)
    caches = session.ensure_domain(slot.slot_id, "signoff")
    assert slot.last_cascade is not None and caches.mc is not None and caches.tornado is not None
    assert float(np.max(slot.last_cascade.nf_ieee_db)) == pytest.approx(2.0, abs=1e-6)
    assert caches.mc.distributions["NF_IEEE"].nominal == pytest.approx(2.0, abs=1e-6)

    # Switch session temperature to 85C (+60C * 0.03 dB/C = +1.80 dB -> 3.80 dB)
    old_mc_key = caches.keys["mc"]
    old_tor_key = caches.keys["tornado"]
    session.update_operating_corners(slot.slot_id, mode="nominal", temp_c=85.0)
    session.evaluate_slot_sync(slot.slot_id)
    caches = session.ensure_domain(slot.slot_id, "signoff")
    assert caches.keys["mc"] != old_mc_key
    assert caches.keys["tornado"] != old_tor_key
    assert slot.last_cascade is not None and caches.mc is not None
    assert float(np.max(slot.last_cascade.nf_ieee_db)) == pytest.approx(3.80, abs=1e-6)
    assert caches.mc.distributions["NF_IEEE"].nominal == pytest.approx(3.80, abs=1e-6)
    assert caches.mc.temp_corners_c == (85.0,)

    # Exporting this state through the unified report API must succeed cleanly with zero stale-result exception
    html_doc, _ = session.build_slot_report_html(slot.slot_id, ensure_signoff=True)
    assert "3.80 dB" in html_doc
    assert "Canonical Evaluation Identity" in html_doc


def test_report_rejects_stale_tolerance_mc_stale_cascade_and_same_path_s2p_edit(tmp_path: Path) -> None:
    """Review probe 2b: tolerance-only edit, stale cascade, and same-path .s2p edit must all be caught."""
    freqs = np.array([0.9e9, 1.0e9, 1.1e9])
    amp = LNA(id="amp", gain_db=18.0, nf_db=2.0, iip3_dbm=15.0, iip2_dbm=40.0, p1db_dbm=5.0)
    chain = Chain(name="bench", stages=[amp])
    cfg = ConservatismConfig.nominal()
    limits = {"NF_IEEE": 2.05}

    # 1. Tolerance-only edit (same name, same nominal NF=2.0 dB) must reject stale MC
    changed = chain.model_copy(update={"stages": [amp.model_copy(update={"nf_tol_db": 6.0})]})
    original_mc = run_monte_carlo(chain, freqs, n_trials=200, conservatism=cfg, spec_limits=limits)
    with pytest.raises(ValueError, match="Precomputed mc_result is stale"):
        generate_pdr_cdr_report(changed, freqs, conservatism=cfg, mc_result=original_mc, spec_limits=limits)

    # 2. Stale cascade_result alone must be rejected (no mixed executive 18 dB vs compliance 8 dB)
    chain_8db = chain.model_copy(update={"stages": [amp.model_copy(update={"gain_db": 8.0})]})
    stale_casc = evaluate_cascade(chain, freqs, conservatism=cfg)
    with pytest.raises(ValueError, match="Precomputed cascade_result is stale"):
        generate_pdr_cdr_report(chain_8db, freqs, conservatism=cfg, cascade_result=stale_casc)

    # 3. Same-path .s2p file edit invalidates Touchstone loader, UI cache, and report identity
    s2p_file = tmp_path / "amp_live.s2p"
    s2p_file.write_text(
        "# GHz S MA R 50\n"
        "0.9 0.1 0 5.0 0 0.01 0 0.1 0\n"
        "1.1 0.1 0 5.0 0 0.01 0 0.1 0\n",
        encoding="utf-8",
    )
    lna_f = LNA(id="lna_f", fidelity=Fidelity.SPARAM, s2p_path=s2p_file, nf_db=1.5, iip3_dbm=15.0)
    ch_f = Chain(name="file_bench", stages=[lna_f])
    casc_before = evaluate_cascade(ch_f, freqs, conservatism=cfg)
    mc_before = run_monte_carlo(ch_f, freqs, n_trials=20, conservatism=cfg)
    g_before = float(casc_before.g_t_tot_db[0])

    # Overwrite exact same path with different S21 (5.0 -> 2.0)
    s2p_file.write_text(
        "# GHz S MA R 50\n"
        "0.9 0.1 0 2.0 0 0.01 0 0.1 0\n"
        "1.1 0.1 0 2.0 0 0.01 0 0.1 0\n",
        encoding="utf-8",
    )
    casc_after = evaluate_cascade(ch_f, freqs, conservatism=cfg)
    assert float(casc_after.g_t_tot_db[0]) < g_before - 7.0
    assert casc_after.eval_identity is not None and casc_before.eval_identity is not None
    assert casc_after.eval_identity.chain_digest != casc_before.eval_identity.chain_digest
    with pytest.raises(ValueError, match="Precomputed mc_result is stale"):
        generate_pdr_cdr_report(ch_f, freqs, conservatism=cfg, mc_result=mc_before)

    # 4. Unattributed Phase 3 cosite result on different chain is rejected unless explicitly allowed
    profile = BlockerProfile(name="test_blk", cw_blockers=[CWBlocker(id="b1", freq_hz=1.0e9, tx_power_dbm=20.0)])
    cs_other = evaluate_cosite(chain_8db, profile, freqs, conservatism=cfg)
    with pytest.raises(ValueError, match="cosite_result chain identity"):
        generate_pdr_cdr_report(chain, freqs, conservatism=cfg, cosite_result=cs_other)
    html_alt = generate_pdr_cdr_report(
        chain, freqs, conservatism=cfg, cosite_result=cs_other, allow_alternate_phase3_scenarios=True
    )
    assert "Scenario Identity:" in html_alt


# ---------------------------------------------------------------------------
# 3. Honest Synthesis Feasibility & Validation Coverage
# ---------------------------------------------------------------------------
def test_synthesis_separates_optimizer_termination_from_feasibility_and_catches_corners_and_features() -> None:
    """Review probe 3: infeasible constraint, failed corner, and narrow feature between search points."""
    freqs = np.array([0.9e9, 1.0e9, 1.1e9])
    amp = LNA(id="amp", gain_db=18.0, nf_db=2.0, iip3_dbm=15.0, iip2_dbm=40.0, p1db_dbm=5.0)
    adc = ADC(id="adc", fs_hz=3e9, f_adc_bw_hz=1.5e9, v_fs_pp_v=0.4, enob=11.0)
    with_adc = Chain(name="synth_bench", stages=[amp, DSA(id="pad", attenuation_db=6.0)], adc=adc)
    band = BandSpec(band_id="bench", f_low_hz=freqs[0], f_high_hz=freqs[-1], max_blocker_dbm=-20.0, n_points=30)

    # 1. Impossible 100 dB clipping margin -> optimizer may terminate, but feasible=False & converged=False
    res_infeas = synthesize_gain_distribution(
        with_adc, ["pad"], [band], temp_corners=[25.0], min_clip_margin_db=100.0
    )
    assert res_infeas.optimizer_converged is True
    assert res_infeas.feasible is False
    assert res_infeas.converged is False
    assert res_infeas.validation_grid_points_per_band["bench"] >= 30
    assert res_infeas.search_grid_points_per_band["bench"] <= 7
    assert len(res_infeas.constraint_violations) >= 1
    assert any(w.code == "SYNTHESIS_CONSTRAINT_MARGIN_LOW" for w in res_infeas.warnings)

    # 2. Failed cold corner (-40C active gain rise causes P1dB violation even if +25C passes)
    amp_cold = LNA(
        id="amp_cold",
        gain_db=20.0,
        nf_db=2.0,
        iip3_dbm=15.0,
        p1db_dbm=-10.0,
        gain_tempco_db_per_c=-0.12,  # +7.8 dB gain rise at -40C!
    )
    amp_driver = LNA(id="drv", gain_db=10.0, nf_db=3.0, iip3_dbm=20.0, p1db_dbm=8.0)
    ch_corner = Chain(
        name="corner_synth",
        stages=[amp_cold, DSA(id="pad", attenuation_db=0.0, max_attenuation_db=2.0), amp_driver],
        adc=adc,
    )
    res_25 = synthesize_gain_distribution(
        ch_corner,
        ["pad"],
        [BandSpec(band_id="b1", f_low_hz=1.0e9, f_high_hz=1.1e9, max_blocker_dbm=-36.0, n_points=11)],
        temp_corners=[25.0],
        min_p1db_margin_db=5.0,
        min_clip_margin_db=1.0,
    )
    res_cold = synthesize_gain_distribution(
        ch_corner,
        ["pad"],
        [BandSpec(band_id="b1", f_low_hz=1.0e9, f_high_hz=1.1e9, max_blocker_dbm=-36.0, n_points=11)],
        temp_corners=[-40.0, 25.0],
        min_p1db_margin_db=5.0,
        min_clip_margin_db=1.0,
    )
    assert res_25.feasible is True
    assert res_cold.feasible is False
    assert any("-40C" in v for v in res_cold.constraint_violations)

    # 3. Narrow gain spike between 7 coarse search points (placed strictly at 1.075 GHz between grid points!)
    f_dense = np.linspace(1.0e9, 1.3e9, 61)  # step 5 MHz; 7-pt search hits 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30 GHz
    s_spike = np.zeros((f_dense.size, 2, 2), dtype=np.complex128)
    s_spike[:, 1, 0] = 10.0 ** (10.0 / 20.0)
    # Place +22 dB spike strictly at 1.075 GHz (index 15), right between coarse points 1.05 and 1.10 GHz
    s_spike[15, 1, 0] = 10.0 ** (32.0 / 20.0)
    lna_spike = LNA(
        id="lna_spike",
        fidelity=Fidelity.SPARAM,
        s_params=InlineSParams(freqs_hz=f_dense, s=s_spike),
        nf_db=2.0,
        iip3_dbm=20.0,
        p1db_dbm=10.0,
    )
    ch_spike = Chain(
        name="spike_synth",
        stages=[lna_spike, DSA(id="pad", attenuation_db=0.0, max_attenuation_db=5.0)],
        adc=adc,
    )
    band_spike = BandSpec(band_id="narrow", f_low_hz=1.0e9, f_high_hz=1.3e9, max_blocker_dbm=-25.0, n_points=61)
    res_spike = synthesize_gain_distribution(
        ch_spike, ["pad"], [band_spike], temp_corners=[25.0], min_clip_margin_db=10.0, min_p1db_margin_db=1.0
    )
    assert res_spike.feasible is False
    assert res_spike.validation_grid_points_per_band["narrow"] >= 61
    assert res_spike.band_clipping_margin_min_db["narrow"] < 10.0


# ---------------------------------------------------------------------------
# 4. Parameter-Level Provenance, Honest Importer Defaults & Yield Transparency
# ---------------------------------------------------------------------------
def test_overlays_reject_empty_upgrade_kind_mismatch_and_preserve_unrelated_provenance(tmp_path: Path) -> None:
    """Empty {} overlay preserves fidelity; kind mismatch fails; S21 overlay leaves IIP3/Pmax provenance intact."""
    lna = LNA(id="lna1", fidelity=Fidelity.ESTIMATED, gain_db=18.0, nf_db=2.0, iip3_dbm=15.0, p_max_cw_dbm=18.0)
    ch = Chain(name="ov_test", stages=[lna])

    # 1. Empty file-backed overlay `{}` must NOT upgrade fidelity or provenance
    empty_yaml = tmp_path / "empty_overlay.yaml"
    empty_yaml.write_text("{}\n", encoding="utf-8")
    ch_empty = apply_evb_overlays(ch, {"lna1": empty_yaml})
    assert ch_empty.stages[0].fidelity == Fidelity.ESTIMATED
    assert ch_empty.stages[0].evb_source_path is None

    # 2. Topology-mutating overlay (changing LNA -> DSA) must raise ValueError
    with pytest.raises(ValueError, match="does not match target stage"):
        apply_evb_overlays(ch, {"lna1": {"kind": "dsa", "attenuation_db": 6.0}})

    # 3. Unknown/inapplicable field on LNA must raise ValueError
    with pytest.raises(ValueError, match="unsupported/inapplicable field"):
        apply_evb_overlays(ch, {"lna1": {"attenuation_db": 6.0}})

    # 4. S21-only EVB overlay upgrades s_params provenance while leaving iip3 / p_max_cw at estimated/datasheet
    s2p_meas = tmp_path / "meas.s2p"
    s2p_meas.write_text(
        "# GHz S MA R 50\n1.0 0.1 0 6.0 0 0.01 0 0.1 0\n2.0 0.1 0 6.0 0 0.01 0 0.1 0\n",
        encoding="utf-8",
    )
    ch_s21 = apply_evb_overlays(ch, {"lna1": {"s2p_path": s2p_meas}})
    st_s21 = ch_s21.stages[0]
    assert st_s21.get_param_provenance("s_params").source == "evb_measured"
    assert st_s21.get_param_provenance("iip3").source != "evb_measured"
    assert st_s21.get_param_provenance("p_max_cw").source != "evb_measured"

    # 5. Asymmetric / partial-coverage 2x-thru triggers explicit fixture audit warnings
    f_dut = np.array([1.0e9, 2.0e9, 3.0e9])
    s_dut = np.zeros((3, 2, 2), dtype=np.complex128)
    s_dut[:, 1, 0] = 0.8
    s_dut[:, 0, 1] = 0.8
    f_thru = np.array([1.5e9, 2.5e9])  # narrower than DUT!
    s_thru = np.zeros((2, 2, 2), dtype=np.complex128)
    s_thru[:, 0, 0] = 0.25
    s_thru[:, 1, 1] = 0.02  # asymmetric |S11 - S22| = 0.23 > 0.05!
    s_thru[:, 1, 0] = 0.9
    s_thru[:, 0, 1] = 0.9
    net_thru = skrf.Network(frequency=skrf.Frequency.from_f(f_thru, unit="Hz"), s=s_thru, z0=50.0)
    audit = deembed_2x_thru_audited(InlineSParams(freqs_hz=f_dut, s=s_dut), net_thru, stage_id="dut")
    codes = {w.code for w in audit.warnings}
    assert "EVB_THRU_EXTRAPOLATED" in codes
    assert "EVB_THRU_ASYMMETRY_WARNING" in codes
    assert audit.thru_covers_dut is False


def test_import_s2p_does_not_fabricate_unmeasured_ratings_as_sparam() -> None:
    """Small-signal .s2p import leaves unprovided nonlinear/power ratings None with provenance 'unknown'."""
    rep = inspect_s2p(FIXTURES_DIR / "lna_v1_full_noise.s2p", is_passive=False)
    node = build_cots_node_from_s2p(rep, kind="lna", node_id="s2p_only_lna")
    assert isinstance(node, LNA)
    assert node.iip3_dbm is None
    assert node.iip2_dbm is None
    assert node.p1db_dbm is None
    assert node.p_max_cw_dbm is None
    assert node.get_param_provenance("s_params").source == "sparam"
    assert node.get_param_provenance("nf").source == "sparam"
    assert node.get_param_provenance("iip3").source == "unknown"
    assert node.get_param_provenance("p1db").source == "unknown"
    assert node.get_param_provenance("p_max_cw").source == "unknown"


@pytest.mark.parametrize(
    "chain_builder,freqs",
    [
        (direct_rf_shelter_chain, np.array([1.0e9, 1.5e9])),
        (
            lambda: Chain(
                name="sh_corner",
                stages=[
                    LNA(id="lna1", gain_db=18.0, nf_db=1.8, iip3_dbm=14.0, nf_tempco_db_per_c=0.02),
                    GenericMixer("m1", conversion_gain_db=-7.0, nf_db=7.5, lo_freq_hz=700e6, lo_side="low", r_irm_db=25.0),
                    LNA(id="if1", gain_db=15.0, nf_db=3.0, iip3_dbm=20.0, nf_tempco_db_per_c=0.01),
                ],
            ),
            np.array([1.0e9, 1.1e9]),
        ),
        (elint_dual_superhet_chain, np.array([17.3e9, 17.8e9])),
    ],
)
def test_monte_carlo_custom_corners_match_nominal_and_yield_provenance_transparent(chain_builder, freqs: np.ndarray) -> None:
    """Zero-tol MC matches deterministic custom corner envelope (70, 85C) & labels yield regime/bounds."""
    ch = chain_builder()
    mc_nom = run_monte_carlo(
        ch,
        freqs,
        n_trials=200,
        temp_corners=(70.0, 85.0),
        spec_limits={"NF_IEEE": 30.0},
        use_fidelity_defaults=False,
    )
    assert mc_nom.uncertainty_regime == "nominal_only"
    assert any(w.code == "MONTE_CARLO_NOMINAL_ONLY" for w in mc_nom.warnings)
    assert mc_nom.temp_corners_c == (70.0, 85.0)
    assert "70.0" in mc_nom.nominal_definition and "85.0" in mc_nom.nominal_definition
    # Nominal and P50 must agree to machine precision on zero-tolerance multi-corner runs!
    nf_d = mc_nom.distributions["NF_IEEE"]
    assert nf_d.nominal == pytest.approx(nf_d.p50, abs=1e-9)
    assert nf_d.nominal == pytest.approx(nf_d.mean, abs=1e-9)
    # Exact one-sided 95% upper bound on 0/200 failures is 1 - 0.05^(1/200) ~ 1.4866%
    assert mc_nom.empirical_failure_upper_95_pct == pytest.approx((1.0 - 0.05 ** (1.0 / 200.0)) * 100.0, abs=1e-4)
    assert "NF_IEEE" in mc_nom.checked_criteria
    assert "P1dB_margin" in mc_nom.distributions

    # Assumed fidelity defaults vs explicit tolerances regimes
    mc_assumed = run_monte_carlo(ch, freqs, n_trials=20, use_fidelity_defaults=True, spec_limits={"NF_IEEE": 30.0})
    assert mc_assumed.uncertainty_regime in ("assumed_fidelity_defaults", "mixed_explicit_and_assumed")
    assert len(mc_assumed.tolerance_sources) > 0
    assert any(w.code == "MONTE_CARLO_ASSUMED_DEFAULTS" for w in mc_assumed.warnings)

    # Explicit-only regime
    lna_exp = LNA(id="exp_lna", gain_db=18.0, nf_db=2.0, nf_tol_db=0.5, iip3_dbm=15.0)
    mc_exp = run_monte_carlo(
        Chain(name="exp_only", stages=[lna_exp]),
        np.array([1.0e9]),
        n_trials=30,
        use_fidelity_defaults=False,
        spec_limits={"NF_IEEE": 2.5},
    )
    assert mc_exp.uncertainty_regime == "explicit_tolerances_only"
    assert all(r.source == "explicit" for r in mc_exp.tolerance_sources)


# ---------------------------------------------------------------------------
# 5. Export Round-Trips, Topology Validation & Package Entrypoint
# ---------------------------------------------------------------------------
def test_python_override_snippet_compiles_and_reproduces_edits_and_json_roundtrips_complex() -> None:
    """Override snippet compiles/executes after pad insert/edit/reorder/RBW; JSON round-trips complex S-params."""
    base = direct_rf_shelter_chain()
    f_sp = np.array([1.0e9, 2.0e9])
    s_cplx = np.zeros((2, 2, 2), dtype=np.complex128)
    s_cplx[:, 1, 0] = 0.8 + 0.2j
    s_cplx[:, 0, 1] = 0.8 + 0.2j
    s_cplx[:, 0, 0] = 0.05 - 0.08j
    s_cplx[:, 1, 1] = 0.05 - 0.08j

    edited = insert_stage(base, "lna1", GenericDSA("pad-1", attenuation_db=3.0, min_loss_db=0.0, step_db=0.5))
    edited = insert_stage(
        edited,
        "lna1",
        Filter(id="inline_flt", fidelity=Fidelity.SPARAM, s_params=InlineSParams(freqs_hz=f_sp, s=s_cplx)),
        after=True,
    )
    edited = bypass_stage(edited, "dsa1", bypassed=True)
    lna1_mod = next(s for s in edited.stages if s.id == "lna1").model_copy(update={"gain_db": 23.5})
    edited = replace_stage(edited, "lna1", lna1_mod)
    # Remove one stage and swap two stages to exercise removal & reorder
    stages_re = [s for s in edited.stages if s.id != "bt1"]
    stages_re[0], stages_re[1] = stages_re[1], stages_re[0]
    edited = edited.model_copy(update={"stages": stages_re, "rbw_hz": 50e3, "snr_min_db": 15.0})

    # 1. Python override snippet must compile and execute cleanly to reproduce edited chain
    snippet = generate_override_snippet(base, edited, chain_var="chain")
    assert "<Fidelity." not in snippet
    code_obj = compile(snippet, "<override_snippet>", "exec")
    ns: dict[str, object] = {"chain": base.model_copy(deep=True)}
    exec(code_obj, ns)
    rebuilt = ns["chain"]
    assert isinstance(rebuilt, Chain)
    assert [s.id for s in rebuilt.stages] == [s.id for s in edited.stages]
    assert rebuilt.rbw_hz == pytest.approx(50e3)
    assert rebuilt.snr_min_db == pytest.approx(15.0)
    assert next(s for s in rebuilt.stages if s.id == "lna1").gain_db == pytest.approx(23.5)
    assert next(s for s in rebuilt.stages if s.id == "dsa1").bypassed is True
    rebuilt_inline = next(s for s in rebuilt.stages if s.id == "inline_flt")
    assert rebuilt_inline.s_params is not None
    assert np.allclose(rebuilt_inline.s_params.s, s_cplx)

    # 2. JSON sidecar must serialize & deserialize inline complex S-parameters + full edits losslessly
    sidecar_txt = export_chain_sidecar_json(edited, eval_conditions={"freqs_hz": f_sp, "temp_c": 85.0})
    loaded_chain, meta = load_chain_sidecar_json(sidecar_txt)
    assert meta["schema_version"] == "1.0"
    assert [s.id for s in loaded_chain.stages] == [s.id for s in edited.stages]
    assert loaded_chain.rbw_hz == pytest.approx(50e3)
    assert loaded_chain.snr_min_db == pytest.approx(15.0)
    loaded_inline = next(s for s in loaded_chain.stages if s.id == "inline_flt")
    assert loaded_inline.s_params is not None
    assert np.allclose(loaded_inline.s_params.s, s_cplx)


def test_filter_branch_rejects_non_linear_nodes_and_overlays_address_nested_bank_stages(tmp_path: Path) -> None:
    """FilterBranch rejects Mixer/ADC/SwitchedBank at validation time; apply_evb_overlays traverses SwitchedBank."""
    with pytest.raises(ValidationError):
        FilterBranch(
            branch_id="bad_mix",
            f_low_hz=1e9,
            f_high_hz=2e9,
            stages=[GenericMixer("mix_bad", lo_freq_hz=500e6)],  # type: ignore[list-item]
        )

    with pytest.raises(ValidationError):
        FilterBranch(
            branch_id="bad_adc",
            f_low_hz=1e9,
            f_high_hz=2e9,
            stages=[ADC(id="adc_bad", fs_hz=1e9, p_fs_dbm=10.0)],  # type: ignore[list-item]
        )

    # Valid SwitchedBank with nested Filter stage addressable by apply_evb_overlays
    f1 = ButterworthFilter("nested_f1", f_low_hz=1.0e9, f_high_hz=2.0e9, order=5)
    bank = GenericSwitchedBank(
        "sb1",
        branches=[FilterBranch(branch_id="b1", f_low_hz=1.0e9, f_high_hz=2.0e9, stages=[f1])],
    )
    ch = Chain(name="nested_ov", stages=[bank])

    s2p_flt = tmp_path / "nested_f1.s2p"
    s2p_flt.write_text(
        "# GHz S MA R 50\n1.0 0.1 0 0.85 0 0.85 0 0.1 0\n2.0 0.1 0 0.85 0 0.85 0 0.1 0\n",
        encoding="utf-8",
    )
    ch_ov = apply_evb_overlays(ch, {"nested_f1": {"s2p_path": s2p_flt}})
    nested_after = ch_ov.stages[0].branches[0].stages[0]  # type: ignore[attr-defined]
    assert nested_after.fidelity == Fidelity.EVB_MEASURED
    assert nested_after.s2p_path == s2p_flt

    # Unknown overlay stage_id raises KeyError
    with pytest.raises(KeyError, match="not found"):
        apply_evb_overlays(ch, {"nonexistent_stage": {"insertion_loss_db": 2.0}})


def test_corede_cli_entrypoint_help_and_headless_eval() -> None:
    """`corede` CLI provides real help & headless eval instead of placeholder output."""
    from corede import main as corede_main

    # Smoke test headless eval via CLI entrypoint function & subprocess
    rc_list = corede_main(["eval", "--list-presets"])
    assert rc_list == 0

    proc = subprocess.run(
        [sys.executable, "-m", "corede", "eval", "--preset", "Direct-RF Shelter LNA (L/S-Band)"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Hello from corede!" not in proc.stdout
    assert "Chain:" in proc.stdout and "Compliance:" in proc.stdout
