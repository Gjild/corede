"""Regression tests for remediations from docs/reviews/coherent-receiver-user-review.md."""

from __future__ import annotations

from pathlib import Path

from corede.engine import (
    ArtifactMaterializer,
    CoherenceSetup,
    DecisionNote,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    RequirementSpec,
    apply_s2p_same_part,
    compare_common_scenario_with_details,
    evaluate_compliance,
    evaluate_design_with_details,
    export_comparison_json,
    fork_design,
    load_comparison_json,
    load_design_document,
    parse_nf_table_csv_bytes,
    replay_comparison,
    run_monte_carlo,
    run_oat_tornado,
    save_design_document,
    suggest_architectures,
)
from corede.engine.evidence import embed_chain_artifacts
from corede.engine.stage_evidence import apply_bench_nf_update
from corede.render import plot_sweep_1d
from corede.engine import sweep
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sband_doc(name: str, arch_key: str) -> DesignDocument:
    spec = RequirementSpec(
        name=name,
        f_min_hz=2150e6,
        f_max_hz=2450e6,
        rtbw_hz=20e6,
        rbw_hz=2e3,
        ref_snr_db=10.0,
        target_mds_dbm=-125.0,
        sfdr3_db=82.0,
    )
    sug = next(s for s in suggest_architectures(spec, max_blocker_dbm=-25.0) if s.architecture_kind == arch_key)
    return DesignDocument(
        name=name,
        chain=sug.chain.model_copy(update={"name": name, "rbw_hz": 2e3, "rtbw_hz": 20e6, "snr_min_db": 10.0}),
        requirements=DesignRequirements(spec=spec, enabled_targets=["MDS", "SFDR3"]),
        scenario=EvaluationScenario(
            f_min_hz=2150e6,
            f_max_hz=2450e6,
            rbw_hz=2e3,
            rtbw_hz=20e6,
            snr_min_db=10.0,
            max_blocker_dbm=-25.0,
        ),
        coherence=CoherenceSetup(n_antennas=2, n_channels=2),
    )


def test_embed_chain_artifacts_preserves_s_params_and_nf_bindings_idempotently() -> None:
    doc = _make_sband_doc("Superhet", "single_superhet")
    s2p_bytes = (REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p").read_bytes()
    doc_s2p, _ = apply_s2p_same_part(doc, "lna1", s2p_bytes, "lna_wb_2_18g.s2p")
    nf_bytes = (REPO_ROOT / "src/corede/parts/evb/lna_wb_2_18g_nf.csv").read_bytes()
    doc_evb, _ = apply_bench_nf_update(
        doc_s2p,
        "lna1",
        parse_nf_table_csv_bytes(nf_bytes),
        source_condition="matched_50ohm",
        raw_csv_bytes=nf_bytes,
        csv_filename="lna_wb_2_18g_nf.csv",
    )

    rev_before = doc_evb.content_revision
    arts, binds, unres = embed_chain_artifacts(
        doc_evb.chain,
        existing_artifacts=doc_evb.artifacts,
        existing_bindings=doc_evb.evidence_bindings,
    )
    assert unres == []
    assert {(b.stage_id, b.param_group, b.field_name) for b in binds} == {
        ("lna1", "s_params", "s2p_path"),
        ("lna1", "nf", "s2p_path"),
        ("lna1", "nf", "nf_vs_freq_hz"),
    }
    snap = doc_evb.model_copy(update={"artifacts": arts, "evidence_bindings": binds}, deep=True)
    assert snap.content_revision == rev_before


def test_comparison_json_replay_with_embedded_s2p_and_bench_nf(tmp_path: Path) -> None:
    doc_a = _make_sband_doc("DirectRF", "direct_rf")
    doc_b = fork_design(_make_sband_doc("Superhet", "single_superhet"), new_name="Superhet-Rev2")
    s2p_bytes = (REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p").read_bytes()
    doc_b, _ = apply_s2p_same_part(doc_b, "lna1", s2p_bytes, "lna_wb_2_18g.s2p")
    nf_bytes = (REPO_ROOT / "src/corede/parts/evb/lna_wb_2_18g_nf.csv").read_bytes()
    doc_b, _ = apply_bench_nf_update(
        doc_b,
        "lna1",
        parse_nf_table_csv_bytes(nf_bytes),
        source_condition="matched_50ohm",
        raw_csv_bytes=nf_bytes,
        csv_filename="lna_wb_2_18g_nf.csv",
    )

    note = DecisionNote(decision="select_b", rationale="Higher ADC headroom", decisive_metric="ADC_CLIPPING_HEADROOM")
    cmp_rec, _, _, _ = compare_common_scenario_with_details(
        doc_a,
        doc_b,
        common_scenario=doc_a.scenario,
        governing_targets=doc_a.requirements,
        decision_note=note,
        embed_snapshots=True,
    )
    out_path = tmp_path / "trade.comparison.json"
    export_comparison_json(cmp_rec, out_path)
    loaded = load_comparison_json(out_path)
    rep = replay_comparison(loaded)
    assert rep.reconciled is True
    assert rep.discrepancies == []
    assert loaded.decision_note is not None and loaded.decision_note.decision == "select_b"


def test_materialized_embedded_s2p_runs_reva_solvers(tmp_path: Path) -> None:
    doc = _make_sband_doc("Superhet", "single_superhet")
    s2p_bytes = (REPO_ROOT / "src/corede/parts/cots/lna_wb_2_18g.s2p").read_bytes()
    doc, _ = apply_s2p_same_part(doc, "lna1", s2p_bytes, "nonexistent_in_cwd.s2p")
    saved = tmp_path / "design.corede.json"
    save_design_document(doc, saved)
    reopened = load_design_document(saved)
    resolved = ArtifactMaterializer().resolve_chain_artifacts(
        reopened.chain, reopened.artifacts, reopened.evidence_bindings
    )
    rec, casc, _, _, _ = evaluate_design_with_details(reopened, mode="guided")
    import numpy as np

    freqs = np.asarray(rec.evaluated_grid_hz, dtype=float)
    torn = run_oat_tornado(resolved, freqs, target_metric="NF_IEEE")
    mc = run_monte_carlo(resolved, freqs, n_trials=20, use_fidelity_defaults=True)
    comp = evaluate_compliance(
        resolved, freqs, spec=reopened.requirements.spec, cascade_result=casc, mc_result=mc
    )
    assert len(torn.entries) > 0
    assert comp is not None


def test_direct_rf_nyquist_warning_and_session_scenario_bw() -> None:
    spec = RequirementSpec(name="WB", f_min_hz=1000e6, f_max_hz=2600e6, rtbw_hz=40e6, rbw_hz=1e3)
    sug = next(s for s in suggest_architectures(spec, max_blocker_dbm=-20.0) if s.architecture_kind == "direct_rf")
    doc = DesignDocument(
        name="WB",
        chain=sug.chain,
        requirements=DesignRequirements(spec=spec),
        scenario=EvaluationScenario(f_min_hz=1000e6, f_max_hz=2600e6, rbw_hz=1e3, rtbw_hz=40e6, max_blocker_dbm=-20.0),
        coherence=CoherenceSetup(n_antennas=2, n_channels=2),
    )
    rec, _, _, _, _ = evaluate_design_with_details(doc, mode="guided")
    assert any(w.code == "NYQUIST_DEAD_ZONE_COLLISION" for w in rec.warnings)

    sess = WorkbenchSession()
    sl = sess.open_document(doc, evaluate=True)
    old_id = sl.last_record.full_evaluation_id if sl.last_record else ""
    sess.update_scenario_bw(sl.slot_id, rbw_hz=2e3, rtbw_hz=20e6, snr_min_db=12.0)
    sess.evaluate_slot_sync(sl.slot_id)
    assert sl.doc.scenario.rbw_hz == 2e3
    assert sl.doc.chain.rbw_hz == 2e3
    assert sl.last_record is not None and sl.last_record.full_evaluation_id != old_id


def test_plot_sweep_1d_working_annotation_clears_title() -> None:
    doc = _make_sband_doc("Superhet", "single_superhet")
    import numpy as np

    freqs = np.linspace(2150e6, 2450e6, 11)
    sw = sweep(doc.chain, "dsa1.attenuation_db", [0.0, 2.0, 4.0, 6.0], freqs)
    fig = plot_sweep_1d(sw, working_value=2.0)
    ann = next(a for a in fig.layout.annotations if a.text == "Working design")
    assert float(ann.y) > 1.0
    assert int(fig.layout.margin.t) >= 72
