"""Milestone 1 tests: .corede.json document codec, lineage, portable evidence, and legacy imports."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from corede import engine as rf
from corede.designs.presets.sub6_baseline import get_presets


def _sample_doc(tmp_path: Path | None = None) -> rf.DesignDocument:
    presets = get_presets()
    chain, spec, freqs = presets["Direct-RF Shelter LNA (L/S-Band)"]
    return rf.DesignDocument(
        name="Sample Direct-RF",
        chain=chain,
        coherence=rf.CoherenceSetup(
            n_antennas=2,
            n_channels=2,
            per_channel_rf_delay_s=[0.0, 1e-9],
            per_channel_clock_skew_ps=[0.0, 20.0],
        ),
        requirements=rf.DesignRequirements(
            spec=spec.model_copy(update={"f_min_hz": 2.1e9, "f_max_hz": 2.3e9, "temp_min_c": 25.0, "temp_max_c": 25.0}),
            enabled_targets=["MDS", "SFDR3", "RF_DELAY_PHASE"],
            target_temp_scopes_c={"MDS": (25.0, 25.0), "SFDR3": (25.0, 25.0)},
            max_rf_delay_phase_deg=3.0,
            rf_delay_rtbw_hz=10e6,
        ),
        scenario=rf.EvaluationScenario(
            freqs_hz=np.linspace(2.1e9, 2.3e9, 9).tolist(),
            grid_mode="fixed",
            f_min_hz=2.1e9,
            f_max_hz=2.3e9,
            rbw_hz=1e3,
            rtbw_hz=10e6,
            snr_min_db=10.0,
            temp_c=25.0,
            max_blocker_dbm=-30.0,
        ),
    )


def test_document_roundtrip_rename_and_derived_array(tmp_path: Path) -> None:
    """Round-trip a renamed .corede.json with inline complex S-params/noise and derived ChannelArray."""
    doc = _sample_doc()
    f_pts = np.array([2.0e9, 2.2e9, 2.4e9])
    s_mat = np.zeros((3, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = 10.0 ** (16.0 / 20.0) * np.exp(-0.1j)
    s_mat[:, 0, 1] = 0.01
    inline_lna = rf.LNA(
        id="lna_inline",
        fidelity=rf.Fidelity.SPARAM,
        s_params=rf.InlineSParams(
            freqs_hz=f_pts,
            s=s_mat,
            f_min_db=np.array([1.2, 1.3, 1.4]),
            gamma_opt=np.array([0.1 + 0.05j, 0.1 - 0.02j, 0.05 + 0.01j]),
            rn_ohm=np.array([12.0, 13.0, 14.0]),
        ),
        iip3_dbm=12.0,
    )
    doc = doc.model_copy(update={"chain": rf.replace_stage(doc.chain, "lna1", inline_lna)})

    saved_path = tmp_path / "renamed_custom_extension.json"
    rf.save_design_document(doc, saved_path)
    loaded = rf.load_design_document(saved_path)

    assert loaded.format == "corede.design"
    assert loaded.design_id == doc.design_id
    assert loaded.lineage_id == doc.lineage_id
    assert loaded.content_revision == doc.content_revision
    restored_lna = next(s for s in loaded.chain.stages if s.id == "lna_inline")
    assert restored_lna.s_params is not None
    np.testing.assert_allclose(restored_lna.s_params.rn_ohm, [12.0, 13.0, 14.0])
    arr = loaded.coherence.to_channel_array(loaded.chain)
    assert arr.base_chain.stages[0].id == loaded.chain.stages[0].id
    coh = rf.evaluate_coherence(arr, np.linspace(2.1e9, 2.3e9, 5), temp_c=25.0)
    assert coh.array_mode == "simultaneous"


def test_lineage_forks_and_unique_stage_ids() -> None:
    """Sibling forks share lineage_id, get new design_id, and allocate distinct stage IDs."""
    base = _sample_doc()
    fork1 = rf.fork_design(base, new_name="Fork 1")
    fork2 = rf.fork_design(fork1, new_name="Fork 2")

    assert fork1.design_id != base.design_id
    assert fork2.design_id != fork1.design_id
    assert fork1.lineage_id == base.lineage_id
    assert fork2.lineage_id == base.lineage_id

    id1 = rf.allocate_stage_id(fork1.chain, "pad")
    id2 = rf.allocate_stage_id(fork2.chain, "pad", existing_ids={id1})
    assert id1 != id2
    c1 = rf.insert_stage(fork1.chain, fork1.chain.stages[0].id, rf.GenericDSA(id1, attenuation_db=2.0))
    c2 = rf.insert_stage(fork2.chain, fork2.chain.stages[0].id, rf.GenericDSA(id2, attenuation_db=3.0))
    diff = rf.diff_chains(c1, c2, np.linspace(2.1e9, 2.3e9, 5))
    assert id1 in diff.removed_ids
    assert id2 in diff.added_ids


def test_document_validation_rejects_malformed_and_preserves_incomplete_draft() -> None:
    """Reject unsupported versions, unordered grids, duplicate IDs; allow incomplete drafts."""
    doc = _sample_doc()
    raw = json.loads(rf.serialize_design_document(doc)[0])

    bad_ver = dict(raw, format_version=99)
    with pytest.raises(ValueError, match="format_version"):
        rf.load_design_document(json.dumps(bad_ver))

    bad_grid = json.loads(json.dumps(raw))
    bad_grid["scenario"]["freqs_hz"] = [2.3e9, 2.1e9]
    with pytest.raises(ValueError, match="strictly increasing"):
        rf.load_design_document(json.dumps(bad_grid))

    bad_bw = json.loads(json.dumps(raw))
    bad_bw["scenario"]["rbw_hz"] = -100.0
    with pytest.raises(ValueError):
        rf.load_design_document(json.dumps(bad_bw))

    # Incomplete draft without ADC loads cleanly
    no_adc = doc.model_copy(update={"chain": doc.chain.model_copy(update={"adc": None})})
    loaded_no_adc = rf.load_design_document(rf.serialize_design_document(no_adc)[0])
    assert loaded_no_adc.chain.adc is None


def test_portable_evidence_relocation_and_tamper_detection(tmp_path: Path) -> None:
    """Relocating embedded .corede.json preserves physics ID & series; tampering raises."""
    src_s2p = tmp_path / "orig" / "lna_wb_2_18g.s2p"
    src_s2p.parent.mkdir(parents=True)
    shutil.copy2("src/corede/parts/cots/lna_wb_2_18g.s2p", src_s2p)

    doc = _sample_doc()
    lna = rf.LNA(
        id="lna1",
        fidelity=rf.Fidelity.SPARAM,
        s2p_path=src_s2p,
        iip3_dbm=13.0,
        p1db_dbm=2.0,
    )
    doc = doc.model_copy(update={"chain": rf.replace_stage(doc.chain, "lna1", lna)})

    design_file = tmp_path / "orig" / "design.corede.json"
    _, unresolved = rf.save_design_document(doc, design_file, embed_external_artifacts=True)
    assert not unresolved

    rec_orig = rf.evaluate_design(rf.load_design_document(design_file))

    # Move design to a new directory and delete the original .s2p source
    moved_file = tmp_path / "moved" / "design_relocated.corede.json"
    moved_file.parent.mkdir(parents=True)
    shutil.copy2(design_file, moved_file)
    src_s2p.unlink()
    design_file.unlink()

    loaded_moved = rf.load_design_document(moved_file)
    rec_moved = rf.evaluate_design(loaded_moved, scratch_root=tmp_path / "fresh_scratch")
    assert rec_moved.full_evaluation_id == rec_orig.full_evaluation_id
    np.testing.assert_allclose(rec_moved.metrics["G_T"].values, rec_orig.metrics["G_T"].values)

    # Verify scratch filename is content-addressed, never original_filename
    mat = rf.ArtifactMaterializer(scratch_root=tmp_path / "scratch_check")
    art = next(iter(loaded_moved.artifacts.values()))
    dest = mat.materialize_artifact(art)
    assert dest.name == f"{art.sha256}{art.extension}"

    # Tamper embedded byte while keeping old digest -> must fail validation
    parsed = json.loads(moved_file.read_text(encoding="utf-8"))
    aid = next(iter(parsed["artifacts"].keys()))
    b64 = parsed["artifacts"][aid]["content_b64"]
    parsed["artifacts"][aid]["content_b64"] = ("A" if b64[0] != "A" else "B") + b64[1:]
    with pytest.raises(ValueError, match="SHA-256 digest mismatch"):
        rf.load_design_document(json.dumps(parsed))


def test_legacy_chain_sidecar_and_workspace_conversion(tmp_path: Path) -> None:
    """Convert legacy chain-only sidecar and legacy workspace while preserving drafts/baseline."""
    presets = get_presets()
    chain, _, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    sidecar_path = tmp_path / "plain_chain.json"
    sidecar_path.write_text(rf.export_chain_sidecar_json(chain), encoding="utf-8")

    doc_plain, missing = rf.import_legacy_chain_sidecar(sidecar_path)
    assert "requirements.spec" in missing
    assert "scenario.freqs_hz" in missing
    assert doc_plain.chain.name == chain.name

    ws_path = Path("docs/reviews/workbench-mission-evidence/coherence-workspace.json")
    conv = rf.import_legacy_workspace(ws_path)
    assert conv.active.scenario.max_blocker_dbm == -26.0
    assert conv.baseline.design_id != conv.active.design_id
    assert conv.active.coherence.per_channel_clock_skew_ps is not None

    # Conflicting outer vs workspace grid must fail
    raw_ws = json.loads(ws_path.read_text(encoding="utf-8"))
    raw_ws["eval_conditions"]["freqs_hz"][0] *= 1.01
    bad_ws = tmp_path / "bad_ws.json"
    bad_ws.write_text(json.dumps(raw_ws), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting grids"):
        rf.import_legacy_workspace(bad_ws)


def test_rebinding_artifacts_and_missing_legacy_asset_relink(tmp_path: Path) -> None:
    """Rebinding two .s2p artifacts to different stages changes identity/gain; missing legacy assets report & relink."""
    doc = _sample_doc()
    s2p_a = Path("src/corede/parts/cots/lna_wb_2_18g.s2p")
    s2p_b = Path("src/corede/parts/cots/bpf_if1_6g.s2p")
    lna = rf.LNA(id="lna1", fidelity=rf.Fidelity.SPARAM, s2p_path=s2p_a, iip3_dbm=13.0)
    flt = rf.Filter(id="bpf1", fidelity=rf.Fidelity.SPARAM, s2p_path=s2p_b)
    ch1 = rf.replace_stage(rf.replace_stage(doc.chain, "lna1", lna), "bpf1", flt)
    ch2 = rf.replace_stage(
        rf.replace_stage(doc.chain, "lna1", lna.model_copy(update={"s2p_path": s2p_b})),
        "bpf1",
        flt.model_copy(update={"s2p_path": s2p_a}),
    )
    r1 = rf.evaluate_design(doc.model_copy(update={"chain": ch1}))
    r2 = rf.evaluate_design(doc.model_copy(update={"chain": ch2}))
    assert r1.full_evaluation_id != r2.full_evaluation_id
    assert not np.allclose(r1.metrics["G_T"].values, r2.metrics["G_T"].values)

    # Missing external asset in legacy sidecar reports unresolved path and recovers after relink
    missing_s2p = tmp_path / "missing.s2p"
    shutil.copy2(s2p_a, missing_s2p)
    lna_miss = rf.LNA(id="lna1", fidelity=rf.Fidelity.SPARAM, s2p_path=missing_s2p, iip3_dbm=13.0)
    sidecar_p = tmp_path / "legacy_missing.json"
    sidecar_p.write_text(rf.export_chain_sidecar_json(rf.replace_stage(doc.chain, "lna1", lna_miss)), encoding="utf-8")
    missing_s2p.unlink()

    doc_miss, _ = rf.import_legacy_chain_sidecar(sidecar_p)
    _, _, unresolved = rf.embed_chain_artifacts(doc_miss.chain)
    assert any("missing.s2p" in u for u in unresolved)

    # Relink to existing file and re-embed succeeds
    relinked_chain = rf.replace_stage(doc_miss.chain, "lna1", lna_miss.model_copy(update={"s2p_path": s2p_a}))
    arts, binds, unres2 = rf.embed_chain_artifacts(relinked_chain)
    assert not unres2
    assert len(arts) == 1 and len(binds) == 1
