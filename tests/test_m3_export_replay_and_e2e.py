"""Milestone 3 tests: JSON/CSV exports, HTML parity, snapshot replay, analytical/coherence controls, and CLI."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import pytest

import corede.engine as rf
from corede.render import generate_pdr_cdr_report
from corede.ui.session import WorkbenchSession


def _starter_doc(arch_kind: str, name: str) -> rf.DesignDocument:
    spec = rf.RequirementSpec(
        name=name,
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=-129.0,
        temp_min_c=25.0,
        temp_nom_c=25.0,
        temp_max_c=25.0,
    )
    suggestions = rf.suggest_architectures(spec)
    sug = next(s for s in suggestions if s.architecture_kind == arch_kind)
    return rf.DesignDocument(
        name=name,
        chain=sug.chain,
        coherence=rf.CoherenceSetup(n_antennas=2, n_channels=2, per_channel_rf_delay_s=[0.0, 1.0e-9]),
        requirements=rf.DesignRequirements(
            spec=spec,
            enabled_targets=["MDS", "RF_DELAY_PHASE"],
            target_temp_scopes_c={"MDS": (25.0, 25.0), "RF_DELAY_PHASE": (25.0, 25.0)},
            max_rf_delay_phase_deg=3.0,
            rf_delay_rtbw_hz=10e6,
        ),
        scenario=rf.EvaluationScenario(
            f_min_hz=2.1e9,
            f_max_hz=2.3e9,
            n_points=9,
            grid_mode="fixed",
            rbw_hz=1e3,
            rtbw_hz=10e6,
            snr_min_db=10.0,
            temp_c=25.0,
            p_avail_s_dbm=-100.0,
            max_blocker_dbm=-100.0,
            linearity_mode="incoherent",
            conservatism=rf.ConservatismConfig.nominal().model_copy(update={"linearity_mode": "incoherent"}),
        ),
    )


def test_estimated_sensitivity_control_2_1_to_2_3_ghz_9pts() -> None:
    """Direct-RF (-129.97 dBm) vs Single-Superhet (-127.54 dBm) on 9 pts with assumption qualification."""
    doc_drf = _starter_doc("direct_rf", "Direct-RF Starter")
    doc_sh = _starter_doc("single_superhet", "Single-Superhet Starter")

    cmp_rec = rf.compare_common_scenario(
        doc_drf,
        doc_sh,
        common_scenario=doc_drf.scenario,
        governing_targets=doc_drf.requirements,
    )
    mds_mc = cmp_rec.metrics["MDS"]
    assert mds_mc.worst_a is not None and mds_mc.worst_b is not None
    assert math.isclose(mds_mc.worst_a, -129.97, abs_tol=0.15)
    assert math.isclose(mds_mc.worst_b, -127.54, abs_tol=0.15)
    assert mds_mc.evidence_qual_a in ("assumption_qualified", "provisional")
    assert mds_mc.evidence_qual_b in ("assumption_qualified", "provisional")
    assert mds_mc.delta_qualification in ("assumption_qualified", "provisional")

    mds_row_a = next(r for r in cmp_rec.target_rows_a if r.metric == "MDS")
    mds_row_b = next(r for r in cmp_rec.target_rows_b if r.metric == "MDS")
    assert mds_row_a.nominal_margin is not None and mds_row_a.nominal_margin > 0.0
    assert mds_row_a.evidence_qualification in ("assumption_qualified", "provisional")
    assert mds_row_b.status == rf.ComplianceStatus.FAIL

    # Tighten target to -131 dBm -> both miss
    tight_reqs = doc_drf.requirements.model_copy(
        update={"spec": doc_drf.requirements.spec.model_copy(update={"target_mds_dbm": -131.0})}
    )
    cmp_tight = rf.compare_common_scenario(
        doc_drf, doc_sh, common_scenario=doc_drf.scenario, governing_targets=tight_reqs
    )
    assert next(r for r in cmp_tight.target_rows_a if r.metric == "MDS").status == rf.ComplianceStatus.FAIL
    assert next(r for r in cmp_tight.target_rows_b if r.metric == "MDS").status == rf.ComplianceStatus.FAIL


def test_analytical_290k_matched_pad_unqualified_pass_and_exports() -> None:
    """Matched 3 dB pad at 290 K (16.85 C), 1 kHz RBW, 10 dB SNR gives -130.98 dBm MDS & unqualified PASS."""
    pad = rf.DSA(id="pad3", attenuation_db=3.0, insertion_loss_0db=0.0, vswr=1.0, iip3_dbm=None).model_copy(
        update={
            "fidelity": rf.Fidelity.DATASHEET,
            "param_provenance": {
                "s_params": rf.ParameterProvenance(source="analytical", origin="ideal_pad"),
                "nf": rf.ParameterProvenance(source="analytical", origin="ideal_pad"),
            },
        }
    )
    ant = rf.Antenna(id="ant", vswr=1.0, gain_db=0.0, t_ant_mode="ieee_290k").model_copy(
        update={
            "fidelity": rf.Fidelity.DATASHEET,
            "param_provenance": {"s_params": rf.ParameterProvenance(source="analytical", origin="ideal_50ohm")},
        }
    )
    chain = rf.Chain(name="Analytical 3dB Pad", antenna=ant, stages=[pad], rbw_hz=1e3, rtbw_hz=10e6, snr_min_db=10.0)
    t_290k_c = 290.0 - 273.15  # 16.85 C
    spec = rf.RequirementSpec(
        name="290K Ref",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=-130.0,
        temp_min_c=t_290k_c,
        temp_nom_c=t_290k_c,
        temp_max_c=t_290k_c,
    )
    doc = rf.DesignDocument(
        name="Analytical 3dB Pad",
        chain=chain,
        requirements=rf.DesignRequirements(
            spec=spec,
            enabled_targets=["MDS"],
            target_temp_scopes_c={"MDS": (t_290k_c, t_290k_c)},
        ),
        scenario=rf.EvaluationScenario(
            f_min_hz=2.1e9,
            f_max_hz=2.3e9,
            n_points=5,
            grid_mode="fixed",
            rbw_hz=1e3,
            rtbw_hz=10e6,
            snr_min_db=10.0,
            temp_c=t_290k_c,
        ),
    )
    rec = rf.evaluate_design(doc)
    assert np.allclose(rec.metrics["G_T"].values, -3.0, atol=1e-6)
    assert np.allclose(rec.metrics["NF_IEEE"].values, 3.0, atol=1e-6)
    assert np.allclose(rec.metrics["MDS"].values, -130.98, atol=0.05)
    mds_row = next(r for r in rec.target_rows if r.metric == "MDS")
    assert mds_row.status == rf.ComplianceStatus.PASS
    assert mds_row.evidence_qualification == "supported"

    # Verify JSON & CSV exports preserve unrounded values and units
    j_data = json.loads(rf.export_evaluation_json(rec))
    assert j_data["metrics"]["ADC_CLIPPING_HEADROOM"]["values"] == [None]
    c_rows = list(csv.DictReader(io.StringIO(rf.export_evaluation_csv(rec))))
    adc_csv = next(r for r in c_rows if r["metric"] == "ADC_CLIPPING_HEADROOM")
    assert adc_csv["value"] == ""
    assert adc_csv["status"] == "UNAVAILABLE"


def test_coherence_decisive_trade_decision_note_and_portable_replay(tmp_path: Path) -> None:
    """1 ns vs 2 ns RF delay (1.8° vs 3.6° @ 10 MHz RTBW), decision note outside eval ID, and portable replay."""
    doc_a = _starter_doc("direct_rf", "Candidate A (1ns)")
    doc_b = _starter_doc("single_superhet", "Candidate B (2ns)")
    doc_b = doc_b.model_copy(
        update={"coherence": doc_b.coherence.model_copy(update={"per_channel_rf_delay_s": [0.0, 2.0e-9]})}
    )

    # Dirty unsaved edit on doc_a + non-default common scenario (max_blocker_dbm differs from default)
    doc_a_dirty = doc_a.model_copy(update={"name": "Candidate A (Dirty)"})
    common_scen = doc_a.scenario.model_copy(update={"max_blocker_dbm": -40.0, "p_avail_s_dbm": -40.0})

    sess = WorkbenchSession()
    sl_a = sess.open_document(doc_a_dirty, evaluate=True)
    sl_b = sess.open_document(doc_b, evaluate=True)
    sess.compare.source_a = f"doc:{sl_a.slot_id}"
    sess.compare.source_b = f"doc:{sl_b.slot_id}"
    sess.compare.mode = "common_scenario"
    sess.compare.common_scenario = common_scen
    sess.compare.governing_targets = doc_a.requirements
    cmp_rec = sess.run_comparison()

    rf_del = cmp_rec.metrics["RF_DELAY_PHASE"]
    assert rf_del.channel_pair == "ch0-ch1"
    assert math.isclose(rf_del.worst_a or 0.0, 1.8, abs_tol=1e-6)
    assert math.isclose(rf_del.worst_b or 0.0, 3.6, abs_tol=1e-6)
    assert next(r for r in cmp_rec.target_rows_a if r.metric == "RF_DELAY_PHASE").status == rf.ComplianceStatus.PASS
    assert next(r for r in cmp_rec.target_rows_b if r.metric == "RF_DELAY_PHASE").status == rf.ComplianceStatus.FAIL

    # Record decision note and verify numerical IDs are unchanged
    id_a_before = cmp_rec.full_evaluation_id_a
    id_b_before = cmp_rec.full_evaluation_id_b
    cmp_with_note = sess.set_decision_note(
        "select_a",
        "Candidate A meets 3 deg RF-delay limit (1.8 deg vs 3.6 deg at 10 MHz RTBW); ratings remain estimated.",
        decisive_metric="RF_DELAY_PHASE",
        coverage_limitations=["estimated_component_ratings"],
    )
    assert cmp_with_note.full_evaluation_id_a == id_a_before
    assert cmp_with_note.full_evaluation_id_b == id_b_before

    # Export to path with spaces, save newer revisions under original filenames, and replay from moved file
    spaced_dir = tmp_path / "trade export dir"
    cmp_path = spaced_dir / "trade_decision.comparison.json"
    csv_path = spaced_dir / "trade_decision.comparison.csv"
    rf.export_comparison_json(cmp_with_note, cmp_path)
    rf.export_comparison_csv(cmp_with_note, csv_path)

    # Save newer edits under original names (must not affect moved comparison replay)
    rf.save_design_document(doc_a.model_copy(update={"name": "Newer A"}), tmp_path / "a.corede.json")
    rf.save_design_document(doc_b.model_copy(update={"name": "Newer B"}), tmp_path / "b.corede.json")

    fresh_sess = WorkbenchSession()
    opened = fresh_sess.open_json_text(cmp_path.read_text(encoding="utf-8"), filename=cmp_path.name)
    assert opened["kind"] == "comparison_replay"
    rep: rf.ReplayVerificationResult = opened["replay"]
    assert rep.reconciled
    assert rep.decision_basis_reproduced
    assert rep.decision_note is not None and rep.decision_note.decision == "select_a"
    assert math.isclose(rep.replayed_record.metrics["RF_DELAY_PHASE"].worst_a or 0.0, 1.8, abs_tol=1e-6)
    assert math.isclose(rep.replayed_record.metrics["RF_DELAY_PHASE"].worst_b or 0.0, 3.6, abs_tol=1e-6)

    # Edit A's RF delay to 2 ns -> both fail
    doc_a_2ns = doc_a.model_copy(
        update={"coherence": doc_a.coherence.model_copy(update={"per_channel_rf_delay_s": [0.0, 2.0e-9]})}
    )
    cmp_both_fail = rf.compare_common_scenario(
        doc_a_2ns, doc_b, common_scenario=common_scen, governing_targets=doc_a.requirements
    )
    assert next(r for r in cmp_both_fail.target_rows_a if r.metric == "RF_DELAY_PHASE").status == rf.ComplianceStatus.FAIL

    # Verify CSV contains target rows, decision_note row, and unrounded numbers
    csv_rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert any(r["row_kind"] == "target" and r["metric"] == "RF_DELAY_PHASE" for r in csv_rows)
    assert any(r["row_kind"] == "decision_note" and r["reduction_kind"] == "select_a" for r in csv_rows)


def test_replay_negative_controls_equal_shift_tamper_and_crossed_nf() -> None:
    """Equal shifts on A & B fail replay; tampered snapshot fails; inspection-only fails replay; crossed [2,5] vs [5,2]."""
    doc_a = _starter_doc("direct_rf", "A")
    doc_b = _starter_doc("single_superhet", "B")
    cmp_rec = rf.compare_common_scenario(
        doc_a, doc_b, common_scenario=doc_a.scenario, governing_targets=doc_a.requirements
    )

    # 1. Equal shift on both A and B keeps delta identical but must still fail replay reconciliation
    shifted_nf = cmp_rec.metrics["NF_IEEE"].model_copy(
        update={
            "worst_a": (cmp_rec.metrics["NF_IEEE"].worst_a or 0.0) + 1.0,
            "worst_b": (cmp_rec.metrics["NF_IEEE"].worst_b or 0.0) + 1.0,
        }
    )
    tampered_vals = cmp_rec.model_copy(update={"metrics": {**cmp_rec.metrics, "NF_IEEE": shifted_nf}})
    rep_shift = rf.replay_comparison(tampered_vals)
    assert not rep_shift.reconciled
    assert any("worst_a" in d for d in rep_shift.discrepancies)

    # 2. Tampered snapshot revision fails loudly
    assert cmp_rec.snapshot_a is not None
    bad_snap = cmp_rec.model_copy(
        update={"snapshot_a": cmp_rec.snapshot_a.model_copy(update={"name": "Tampered"})},
    )
    # Name alone doesn't alter content_revision; alter scenario inside snapshot_a to break content_revision
    bad_snap = cmp_rec.model_copy(
        update={
            "snapshot_a": cmp_rec.snapshot_a.model_copy(
                update={"scenario": cmp_rec.snapshot_a.scenario.model_copy(update={"rbw_hz": 2000.0})}
            )
        }
    )
    with pytest.raises(ValueError, match="content_revision mismatch"):
        rf.replay_comparison(bad_snap)

    # 3. Inspection-only export cannot replay
    insp_only = cmp_rec.model_copy(update={"replay_capability": "inspection_only", "snapshot_a": None, "snapshot_b": None})
    with pytest.raises(ValueError, match="inspection_only"):
        rf.replay_comparison(insp_only)

    # 4. Crossed NF traces [2, 5] vs [5, 2] -> +3 and -3 dB pointwise deltas, 0 dB worst-value delta, distinct limiting freqs
    lna_25 = rf.LNA(id="lna1", gain_db=18.0, nf_db=2.0, nf_vs_freq_hz=[(2.1e9, 2.0), (2.3e9, 5.0)], vswr_in=1.0, vswr_out=1.0, iip3_dbm=15.0)
    lna_52 = rf.LNA(id="lna1", gain_db=18.0, nf_db=2.0, nf_vs_freq_hz=[(2.1e9, 5.0), (2.3e9, 2.0)], vswr_in=1.0, vswr_out=1.0, iip3_dbm=15.0)
    d1 = doc_a.model_copy(
        update={
            "chain": rf.Chain(name="NF25", antenna=rf.Antenna(id="ant", vswr=1.0), stages=[lna_25]),
            "scenario": doc_a.scenario.model_copy(update={"freqs_hz": [2.1e9, 2.3e9], "grid_mode": "fixed"}),
        }
    )
    d2 = d1.model_copy(update={"chain": rf.Chain(name="NF52", antenna=rf.Antenna(id="ant", vswr=1.0), stages=[lna_52])})
    cmp_cross = rf.compare_common_scenario(d1, d2, common_scenario=d1.scenario, governing_targets=d1.requirements)
    nf_c = cmp_cross.metrics["NF_IEEE"]
    assert np.allclose(nf_c.pointwise_deltas, [3.0, -3.0], atol=1e-6)
    assert math.isclose(nf_c.worst_delta or 0.0, 0.0, abs_tol=1e-6)
    assert nf_c.limiting_freq_a_hz == pytest.approx(2.3e9)
    assert nf_c.limiting_freq_b_hz == pytest.approx(2.1e9)


def test_html_report_shared_record_parity_and_cli_cwd_spaces(tmp_path: Path) -> None:
    """HTML report surfaces shared_record identity/verdicts; CLI eval --design works from changed CWD with spaces."""
    doc = _starter_doc("direct_rf", "CLI Space Test")
    rec, casc, coh, adc_res, _ = rf.evaluate_design_with_details(doc, mode="guided")
    html_txt = generate_pdr_cdr_report(
        doc.chain,
        np.asarray(rec.evaluated_grid_hz, dtype=float),
        spec=doc.requirements.spec,
        conservatism=doc.scenario.conservatism,
        temp_c=doc.scenario.temp_c,
        cascade_result=casc,
        coherence_result=coh,
        adc_interface=adc_res,
        max_blocker_dbm=float(doc.scenario.max_blocker_dbm),
        shared_record=rec,
    )
    assert rec.full_short_id in html_txt
    assert "Shared Guided Record:" in html_txt
    assert "NF Source Consumed" in html_txt

    # CLI eval from a directory with spaces in its path
    work_dir = tmp_path / "dir with spaces"
    work_dir.mkdir(parents=True)
    dsn_file = work_dir / "my design.corede.json"
    res_file = work_dir / "out.results.json"
    csv_file = work_dir / "out.results.csv"
    rf.save_design_document(doc, dsn_file)

    proc = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(Path(__file__).resolve().parents[1]),
            "corede",
            "eval",
            "--design",
            str(dsn_file),
            "--results",
            str(res_file),
            "--csv",
            str(csv_file),
        ],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    assert rec.full_short_id in proc.stdout
    cli_json = json.loads(res_file.read_text(encoding="utf-8"))
    assert cli_json["full_evaluation_id"] == rec.full_evaluation_id
    assert csv_file.exists()
