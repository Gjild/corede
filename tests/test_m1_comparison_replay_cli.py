"""Milestone 1 tests: A/B comparison, snapshot replay, JSON/CSV/HTML parity, CLI, and UI-independence."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from corede import engine as rf
from corede.cli import main as cli_main
from corede.designs.presets.sub6_baseline import get_presets
from corede.render.report import generate_pdr_cdr_report


def _doc_from_preset(name: str, *, rbw_hz: float = 1e3, target_mds_dbm: float = -129.0) -> rf.DesignDocument:
    chain, spec, _ = get_presets()[name]
    grid = np.linspace(2.1e9, 2.3e9, 9)
    return rf.DesignDocument(
        name=name,
        chain=chain,
        coherence=rf.CoherenceSetup(n_antennas=2, n_channels=2),
        requirements=rf.DesignRequirements(
            spec=spec.model_copy(
                update={
                    "f_min_hz": 2.1e9,
                    "f_max_hz": 2.3e9,
                    "rbw_hz": rbw_hz,
                    "rtbw_hz": 10e6,
                    "target_mds_dbm": target_mds_dbm,
                    "temp_min_c": 25.0,
                    "temp_nom_c": 25.0,
                    "temp_max_c": 25.0,
                }
            ),
            enabled_targets=["MDS"],
            target_temp_scopes_c={"MDS": (25.0, 25.0)},
        ),
        scenario=rf.EvaluationScenario(
            freqs_hz=grid.tolist(),
            grid_mode="fixed",
            f_min_hz=2.1e9,
            f_max_hz=2.3e9,
            rbw_hz=rbw_hz,
            rtbw_hz=10e6,
            snr_min_db=10.0,
            temp_c=25.0,
            max_blocker_dbm=-30.0,
        ),
    )


def test_fair_comparison_1khz_vs_2khz_and_crossed_traces() -> None:
    """As-evaluated omits MDS delta on RBW mismatch; Common-scenario gives 0 dB delta; crossed traces reduce properly."""
    doc_1k = _doc_from_preset("Direct-RF Shelter LNA (L/S-Band)", rbw_hz=1e3, target_mds_dbm=-129.0)
    doc_2k = _doc_from_preset("Direct-RF Shelter LNA (L/S-Band)", rbw_hz=2e3, target_mds_dbm=-131.0)

    rec_1k = rf.evaluate_design(doc_1k)
    rec_2k = rf.evaluate_design(doc_2k)
    as_ev = rf.compare_as_evaluated(rec_1k, rec_2k)
    assert as_ev.metrics["MDS"].delta_available is False
    assert "RBW mismatch" in (as_ev.metrics["MDS"].delta_unavailable_reason or "")
    assert as_ev.metrics["G_T"].delta_available is True

    common = rf.compare_common_scenario(
        doc_1k,
        doc_2k,
        common_scenario=doc_1k.scenario,
        governing_targets=doc_1k.requirements,
    )
    assert common.metrics["MDS"].delta_available is True
    assert common.metrics["MDS"].worst_delta == pytest.approx(0.0, abs=1e-9)

    # Crossed NF traces [2, 5] vs [5, 2] -> pointwise +3 / -3, worst_delta 0 with distinct limiting freqs
    lna_a = rf.LNA(id="lna1", fidelity=rf.Fidelity.EVB_MEASURED, gain_db=15.0, nf_vs_freq_hz=[(2.1e9, 2.0), (2.3e9, 5.0)])
    lna_b = rf.LNA(id="lna1", fidelity=rf.Fidelity.EVB_MEASURED, gain_db=15.0, nf_vs_freq_hz=[(2.1e9, 5.0), (2.3e9, 2.0)])
    ch_a = rf.Chain(name="A", stages=[lna_a])
    ch_b = rf.Chain(name="B", stages=[lna_b])
    scen = doc_1k.scenario.model_copy(update={"freqs_hz": [2.1e9, 2.3e9]})
    d_a = doc_1k.model_copy(update={"chain": ch_a, "scenario": scen})
    d_b = doc_1k.model_copy(update={"chain": ch_b, "scenario": scen})
    cmp_x = rf.compare_common_scenario(d_a, d_b, common_scenario=scen, governing_targets=doc_1k.requirements)
    nf_cmp = cmp_x.metrics["NF_IEEE"]
    assert nf_cmp.pointwise_deltas == pytest.approx([3.0, -3.0], abs=1e-6)
    assert nf_cmp.worst_delta == pytest.approx(0.0, abs=1e-6)
    assert nf_cmp.limiting_freq_a_hz == pytest.approx(2.3e9)
    assert nf_cmp.limiting_freq_b_hz == pytest.approx(2.1e9)


def test_replayable_comparison_with_decision_note_and_tamper_checks(tmp_path: Path) -> None:
    """Replay portable comparison JSON after source designs change; reject tampered or inspection-only records."""
    doc_a = _doc_from_preset("Direct-RF Shelter LNA (L/S-Band)")
    doc_b = _doc_from_preset("Single-Superhet (L/S-Band)")

    # Add RF delay spread: 1 ns vs 2 ns against 3 deg limit at 10 MHz RTBW
    doc_a = doc_a.model_copy(
        update={"coherence": doc_a.coherence.model_copy(update={"per_channel_rf_delay_s": [0.0, 1e-9]})}
    )
    doc_b = doc_b.model_copy(
        update={"coherence": doc_b.coherence.model_copy(update={"per_channel_rf_delay_s": [0.0, 2e-9]})}
    )
    gov = doc_a.requirements.model_copy(
        update={"enabled_targets": ["MDS", "RF_DELAY_PHASE"], "max_rf_delay_phase_deg": 3.0, "rf_delay_rtbw_hz": 10e6}
    )
    note = rf.DecisionNote(
        decision="select_a",
        rationale="Direct-RF meets 3 deg RF-delay limit (1.8 deg <= 3.0 deg) while B fails (3.6 deg).",
        decisive_metric="RF_DELAY_PHASE",
    )
    cmp_rec = rf.compare_common_scenario(
        doc_a,
        doc_b,
        common_scenario=doc_a.scenario,
        governing_targets=gov,
        decision_note=note,
        embed_snapshots=True,
    )
    assert cmp_rec.metrics["RF_DELAY_PHASE"].worst_a == pytest.approx(1.8)
    assert cmp_rec.metrics["RF_DELAY_PHASE"].worst_b == pytest.approx(3.6)

    cmp_path = tmp_path / "trade_replay.json"
    rf.export_comparison_json(cmp_rec, cmp_path)
    csv_text = rf.export_comparison_csv(cmp_rec, tmp_path / "trade_replay.csv")
    assert "dBm" in csv_text and "dB" in csv_text

    # Editing decision note leaves numerical evaluation IDs unchanged
    note_edited = note.model_copy(update={"rationale": "Updated rationale"})
    cmp_note = cmp_rec.model_copy(update={"decision_note": note_edited})
    assert cmp_note.full_evaluation_id_a == cmp_rec.full_evaluation_id_a

    # Replay from moved file
    moved_cmp = tmp_path / "moved" / "trade_replay.json"
    moved_cmp.parent.mkdir(parents=True)
    shutil.copy2(cmp_path, moved_cmp)
    replay_res = rf.replay_comparison(moved_cmp)
    assert replay_res.reconciled is True
    assert replay_res.decision_basis_reproduced is True
    assert replay_res.decision_note is not None and replay_res.decision_note.decision == "select_a"

    # Tamper equal shift on both worst_a and worst_b (delta unchanged) -> replay must catch discrepancy
    parsed = json.loads(moved_cmp.read_text(encoding="utf-8"))
    parsed["metrics"]["MDS"]["worst_a"] += 1.0
    parsed["metrics"]["MDS"]["worst_b"] += 1.0
    rep_bad = rf.replay_comparison(rf.load_comparison_json(json.dumps(parsed)))
    assert rep_bad.reconciled is False

    # Inspection-only comparison cannot replay
    insp_only = rf.compare_common_scenario(
        doc_a, doc_b, common_scenario=doc_a.scenario, governing_targets=gov, embed_snapshots=False
    )
    assert insp_only.replay_capability == "inspection_only"
    with pytest.raises(ValueError, match="inspection_only"):
        rf.replay_comparison(insp_only)


def test_cli_design_and_sidecar_parity_and_json_csv_exports(tmp_path: Path) -> None:
    """Verify CLI --design, --sidecar workspace replay, --results JSON, --csv, and HTML report parity."""
    doc = _doc_from_preset("Direct-RF Shelter LNA (L/S-Band)")
    doc_path = tmp_path / "test_design.corede.json"
    res_path = tmp_path / "out.json"
    csv_path = tmp_path / "out.csv"
    rf.save_design_document(doc, doc_path)

    rc = cli_main(["eval", "--design", str(doc_path), "--results", str(res_path), "--csv", str(csv_path)])
    assert rc == 0

    cli_rec = rf.load_evaluation_json(res_path)
    direct_rec = rf.evaluate_design(doc)
    assert cli_rec.full_evaluation_id == direct_rec.full_evaluation_id
    assert cli_rec.metrics["MDS"].values == pytest.approx(direct_rec.metrics["MDS"].values)

    rows = list(csv.DictReader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert any(r["metric"] == "MDS" and r["units"] == "dBm" for r in rows)

    # HTML report parity with shared_record
    aligned_chain = doc.chain.model_copy(
        update={
            "rbw_hz": doc.scenario.rbw_hz,
            "rtbw_hz": doc.scenario.rtbw_hz,
            "snr_min_db": doc.scenario.snr_min_db,
        }
    )
    html = generate_pdr_cdr_report(
        aligned_chain,
        np.asarray(doc.scenario.freqs_hz, dtype=float),
        spec=doc.requirements.spec,
        conservatism=doc.scenario.conservatism,
        temp_c=doc.scenario.temp_c,
        max_blocker_dbm=doc.scenario.max_blocker_dbm,
        shared_record=direct_rec,
    )
    assert doc.chain.name in html

    # Legacy workspace CLI replay reproduces saved -26 dBm blocker & compliance
    ws_res = tmp_path / "ws_out.json"
    rc_ws = cli_main([
        "eval",
        "--sidecar",
        "docs/reviews/workbench-mission-evidence/coherence-workspace.json",
        "--results",
        str(ws_res),
    ])
    assert rc_ws == 0
    ws_rec = rf.load_evaluation_json(ws_res)
    assert ws_rec.effective_conditions["max_blocker_dbm"] == -26.0
    assert ws_rec.overall_status != rf.ComplianceStatus.UNEVALUATED

    # Malformed design returns nonzero exit
    bad_file = tmp_path / "bad.corede.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    assert cli_main(["eval", "--design", str(bad_file)]) != 0


def test_ui_independence_of_engine_and_render() -> None:
    """Verify engine/ and render/ never import nicegui, and engine/ never imports corede.ui."""
    code = (
        "import sys; "
        "import corede.engine, corede.render.report; "
        "assert 'nicegui' not in sys.modules, 'nicegui imported by engine/render'; "
        "assert not any(m.startswith('corede.ui') for m in sys.modules), 'corede.ui imported by engine/render'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_governing_target_switching_partial_disjoint_overlap_and_outside_guided() -> None:
    """Governing target switching applies one limit to both; disjoint overlap omits delta; non-guided target is UNEVALUATED."""
    doc_a = _doc_from_preset("Direct-RF Shelter LNA (L/S-Band)", target_mds_dbm=-115.0)
    doc_b = _doc_from_preset("Direct-RF Shelter LNA (L/S-Band)", target_mds_dbm=-135.0)
    # Common evaluated MDS is ~ -122.08 dBm: passes -115 dBm, fails -135 dBm
    cmp_a = rf.compare_common_scenario(
        doc_a, doc_b, common_scenario=doc_a.scenario, governing_targets=doc_a.requirements
    )
    assert cmp_a.target_rows_a[0].status != rf.ComplianceStatus.FAIL
    assert cmp_a.target_rows_b[0].status != rf.ComplianceStatus.FAIL
    cmp_b = rf.compare_common_scenario(
        doc_a, doc_b, common_scenario=doc_a.scenario, governing_targets=doc_b.requirements
    )
    assert cmp_b.target_rows_a[0].status == rf.ComplianceStatus.FAIL
    assert cmp_b.target_rows_b[0].status == rf.ComplianceStatus.FAIL

    # Disjoint frequency grids -> As-evaluated omits delta with overlap reason
    doc_lo = doc_a.model_copy(
        update={"scenario": doc_a.scenario.model_copy(update={"freqs_hz": [1.0e9, 1.2e9], "f_min_hz": 1.0e9, "f_max_hz": 1.2e9})}
    )
    doc_hi = doc_a.model_copy(
        update={"scenario": doc_a.scenario.model_copy(update={"freqs_hz": [2.0e9, 2.2e9], "f_min_hz": 2.0e9, "f_max_hz": 2.2e9})}
    )
    disj = rf.compare_as_evaluated(rf.evaluate_design(doc_lo), rf.evaluate_design(doc_hi))
    assert disj.metrics["G_T"].delta_available is False
    assert "overlap" in (disj.metrics["G_T"].delta_unavailable_reason or "").lower()

    # Enabled target outside guided set (MAX_LPI) is marked UNEVALUATED with reason
    doc_lpi = doc_a.model_copy(
        update={"requirements": doc_a.requirements.model_copy(update={"enabled_targets": ["MDS", "MAX_LPI"]})}
    )
    rec_lpi = rf.evaluate_design(doc_lpi, mode="guided")
    lpi_row = next(r for r in rec_lpi.target_rows if r.metric == "MAX_LPI")
    assert lpi_row.status == rf.ComplianceStatus.UNEVALUATED
    assert "outside the guided" in (lpi_row.note or "")
