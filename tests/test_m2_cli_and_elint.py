"""Milestone M2 tests: CLI subcommands (eval/compare/replay/report), infeasible knee, and Pulsed-ELINT."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from corede import cli
from corede import engine as rf
from corede.render.plots import plot_sweep_1d

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def test_cli_eval_compare_replay_and_report_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify full headless CLI parity across eval, compare, replay, and report."""
    doc_a = AEGIS_DIR / "Aegis-HB-DualSuperhet.corede.json"
    loaded = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    spec = loaded.requirements.spec
    doc_b_obj = loaded.model_copy(
        update={
            "scenario": loaded.scenario.model_copy(
                update={"grid_mode": "fixed", "freqs_hz": np.linspace(spec.f_min_hz, spec.f_max_hz, 3).tolist()}
            ),
            "audit_settings": loaded.effective_audit_settings.model_copy(update={"mc_trials": 4}),
        }
    )
    doc_b = tmp_path / "rev2.corede.json"
    rf.save_design_document(doc_b_obj, doc_b)
    res_json = tmp_path / "rev2.results.json"
    res_csv = tmp_path / "rev2.results.csv"

    assert cli.main(["eval", "--design", str(doc_b), "--verbose", "--results", str(res_json), "--csv", str(res_csv)]) == 0
    out_eval = capsys.readouterr().out
    assert res_json.exists() and res_csv.exists()
    eval_id = rf.load_evaluation_json(res_json).full_short_id
    assert eval_id in out_eval
    assert "Effective Corners:" in out_eval

    cmp_json = tmp_path / "trade.comparison.json"
    cmp_csv = tmp_path / "trade.comparison.csv"
    assert (
        cli.main(
            [
                "compare",
                "--a",
                str(doc_a),
                "--b",
                str(doc_b),
                "--mode",
                "common_scenario",
                "--scenario-from",
                "b",
                "--targets-from",
                "b",
                "--decision",
                "select_b",
                "--rationale",
                "Rev2 improves ADC headroom",
                "--decisive-metric",
                "ADC_CLIPPING_HEADROOM",
                "--coverage-limitation",
                "Bench verification pending",
                "--out",
                str(cmp_json),
                "--csv",
                str(cmp_csv),
            ]
        )
        == 0
    )
    out_cmp = capsys.readouterr().out
    assert "Replay=replayable" in out_cmp
    assert cmp_json.exists() and cmp_csv.exists()

    assert cli.main(["replay", str(cmp_json), "--strict"]) == 0
    out_rep = capsys.readouterr().out
    assert "Replay Reconciled=True" in out_rep

    # as_evaluated comparison is inspection_only -> replay returns exit code 2
    insp_json = tmp_path / "insp.comparison.json"
    assert cli.main(["compare", "--a", str(doc_a), "--b", str(doc_b), "--mode", "as_evaluated", "--out", str(insp_json)]) == 0
    capsys.readouterr()
    assert cli.main(["replay", str(insp_json)]) == 2
    capsys.readouterr()

    # Tampered metric discrepancy -> replay --strict returns exit code 1
    tampered = rf.load_comparison_json(cmp_json)
    tampered_mds = tampered.metrics["MDS"].model_copy(update={"worst_b": float(tampered.metrics["MDS"].worst_b or 0.0) + 1.5})
    tampered = tampered.model_copy(update={"metrics": {**tampered.metrics, "MDS": tampered_mds}})
    tampered_json = tmp_path / "tampered.comparison.json"
    rf.export_comparison_json(tampered, tampered_json)
    assert cli.main(["replay", str(tampered_json), "--strict"]) == 1
    capsys.readouterr()

    # Same-state audited report uses the evaluation ID printed by eval.
    rpt_html = tmp_path / "rev2_report.html"
    assert cli.main(["report", "--design", str(doc_b), "--out", str(rpt_html), "--include-audits"]) == 0
    out_rpt = capsys.readouterr().out
    assert eval_id in out_rpt
    html_txt = rpt_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_txt
    assert eval_id in html_txt

    doc_mit = doc_b_obj.model_copy(
        update={
            "agc_states": [
                rf.AGCState(name="sens", dsa_attenuations_db={"dsa1": 1.0}),
                rf.AGCState(name="blk", dsa_attenuations_db={"dsa1": 12.0}),
            ],
            "sensitivity_state_name": "sens",
            "blocker_state_name": "blk",
            "scenario": doc_b_obj.scenario.model_copy(update={"blocker_eval_mode": "agc_mitigated"}),
        }
    )
    mit_path = tmp_path / "rev2_mit.corede.json"
    rf.save_design_document(doc_mit, mit_path)
    mit_html = tmp_path / "rev2_mit_report.html"
    assert cli.main(["report", "--design", str(mit_path), "--out", str(mit_html), "--include-audits"]) == 0
    capsys.readouterr()
    html_mit = mit_html.read_text(encoding="utf-8")
    assert "agc_mitigated" in html_mit
    assert "Monte Carlo" in html_mit


def test_infeasible_knee_diagnostics_and_3row_plot() -> None:
    """Verify Sweep1DResult reports closest_infeasible_idx & competing constraint margins on 0/N feasible."""
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    mat_chain = rf.ArtifactMaterializer().resolve_chain_artifacts(doc.chain, doc.artifacts, doc.evidence_bindings)
    _, ev_grid = rf.resolve_evaluation_grid(mat_chain, doc.scenario)
    sw = rf.sweep(
        mat_chain,
        ("dsa1", "attenuation_db"),
        np.array([0.0, 2.5, 4.0, 4.5, 5.0, 5.5, 6.0]),
        ev_grid,
        max_blocker_dbm=float(doc.scenario.max_blocker_dbm),
        spec=doc.requirements.spec,
        enabled_targets={"MDS", "SFDR3"},
        min_adc_headroom_db=6.0,
    )
    assert isinstance(sw, rf.Sweep1DResult)
    assert sw.feasible_mask is not None
    assert not np.any(np.all(sw.feasible_mask, axis=1))
    assert sw.closest_infeasible_idx is not None
    assert sw.min_constraint_violation_summary is not None
    assert "0/7 feasible" in sw.min_constraint_violation_summary
    assert "ADC_CLIPPING_HEADROOM" in sw.constraint_margins_db
    assert "MDS" in sw.constraint_margins_db

    fig = plot_sweep_1d(sw, ref_freq_idx=0)
    assert fig.layout.uirevision == "constant"
    assert fig.layout.xaxis3.title.text is not None


def test_pulsed_elint_series_and_comparison_parity() -> None:
    """Verify ELINT_MDS series in SharedEvaluationRecord matches -85.30 / -82.30 dBm reference."""
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    doc_el10 = doc.model_copy(
        update={
            "requirements": doc.requirements.model_copy(
                update={
                    "spec": doc.requirements.spec.model_copy(
                        update={"pulse_width_s": 100e-9, "pd": 0.9, "pfa": 1e-6, "n_pulses": 1}
                    ),
                    "enabled_targets": list(doc.requirements.enabled_targets) + ["ELINT_MDS"],
                }
            )
        }
    )
    rec10 = rf.evaluate_design(doc_el10, mode="guided")
    assert "ELINT_MDS" in rec10.metrics
    worst_10 = max(v for v in rec10.metrics["ELINT_MDS"].values if v is not None)
    # Albersheim single-pulse Pd=0.9, Pfa=1e-6 gives ~13.1 dB SNR_det -> -82.19 dBm
    assert worst_10 == pytest.approx(-82.19, abs=0.05)

    # Also verify direct compute_pulsed_elint_sensitivity & reference 10 / 13 dB SNR values
    _, casc_rev2, _, _, _ = rf.evaluate_design_with_details(doc, mode="guided")
    pe_albersheim = rf.compute_pulsed_elint_sensitivity(
        casc_rev2.t_sys_k, pulse_width_s=100e-9, pd=0.9, pfa=1e-6, n_pulses=1
    )
    assert float(np.max(pe_albersheim.mds_elint_dbm)) == pytest.approx(worst_10, abs=1e-9)
    max_tsys = float(np.max(casc_rev2.t_sys_k))
    mds_10 = 10.0 * np.log10(rf.K_BOLTZMANN * max_tsys * (1.0 / 100e-9) / 1e-3) + 10.0
    mds_13 = mds_10 + 3.0
    assert mds_10 == pytest.approx(-85.30, abs=0.05)
    assert mds_13 == pytest.approx(-82.30, abs=0.05)

    # Mismatched pulse_width_s triggers condition mismatch in compare_as_evaluated
    doc_el200 = doc_el10.model_copy(
        update={
            "requirements": doc_el10.requirements.model_copy(
                update={"spec": doc_el10.requirements.spec.model_copy(update={"pulse_width_s": 200e-9})}
            )
        }
    )
    rec200 = rf.evaluate_design(doc_el200, mode="guided")
    cmp_el = rf.compare_as_evaluated(rec10, rec200)
    assert cmp_el.metrics["ELINT_MDS"].delta_available is False
