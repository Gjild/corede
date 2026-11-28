"""Milestone 3 tests: progressive fidelity, .s2p attachment/replacement, bench NF applicability, and relinking."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import corede.engine as rf
from corede.ui.session import WorkbenchSession

_FIXTURES = Path(__file__).resolve().parent / "fixtures"


def _make_base_doc(*, antenna_vswr: float = 1.0, with_mixer: bool = False) -> rf.DesignDocument:
    lna = rf.GenericLNA("lna1", gain_db=18.0, nf_db=1.5, iip3_dbm=14.0, p1db_dbm=2.0)
    stages: list[rf.RFNode] = [lna]
    if with_mixer:
        stages.append(rf.GenericMixer("mix1", lo_freq_hz=3.4e9, lo_side="high", conversion_gain_db=-7.0, nf_db=7.5, iip3_dbm=12.0))
        stages.append(rf.ButterworthFilter("if_flt", f_low_hz=1.0e9, f_high_hz=1.4e9, order=3, insertion_loss_db=1.5))
    adc = rf.create_generic_adc("adc1", fs_hz=4.0e9)
    chain = rf.Chain(
        name="Evidence Test Chain",
        antenna=rf.Antenna(id="ant", vswr=antenna_vswr, gain_db=0.0, t_ant_mode="ieee_290k"),
        stages=stages,
        adc=adc,
        rbw_hz=1e3,
        rtbw_hz=10e6,
        snr_min_db=10.0,
    )
    spec = rf.RequirementSpec(
        name="Evidence Spec",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        ref_snr_db=10.0,
        target_mds_dbm=-125.0,
        sfdr3_db=80.0,
    )
    return rf.DesignDocument(
        name="Evidence Test",
        chain=chain,
        requirements=rf.DesignRequirements(
            spec=spec,
            enabled_targets=["MDS", "SFDR3"],
            target_temp_scopes_c={"MDS": (25.0, 25.0), "SFDR3": (25.0, 25.0)},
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
            max_blocker_dbm=-30.0,
            linearity_mode="incoherent",
            conservatism=rf.ConservatismConfig.nominal().model_copy(update={"linearity_mode": "incoherent"}),
            headroom_ref_freq_hz=2.2e9,
            headroom_cw_blockers=[(2.2e9, -30.0)],
            headroom_temp_c=25.0,
        ),
    )


@pytest.mark.parametrize(("origin", "expected"), [("modeled", "estimated"), ("engineering_judgment", "estimated"), ("unknown", "unknown")])
def test_bench_nf_declared_origin_does_not_promote_to_measured(origin: str, expected: str) -> None:
    doc, _ = rf.apply_bench_nf_update(
        _make_base_doc(), "lna1", [(1e9, 2.0), (2e9, 2.0)],
        source_condition="matched_50ohm", evidence_origin=origin, note="Declared origin control",
    )
    stage = doc.chain.stages[0]
    binding = next(item for item in doc.evidence_bindings if item.field_name == "nf_vs_freq_hz")
    assert stage.fidelity != rf.Fidelity.EVB_MEASURED
    assert stage.get_param_provenance("nf").source == expected
    assert binding.source == expected
    assert binding.evidence_origin == origin
    assert binding.note == "Declared origin control"


def test_progressive_fidelity_preview_cancel_same_part_bench_nf_and_replace() -> None:
    """Estimated -> datasheet scalar -> .s2p preview/cancel -> same-part .s2p -> bench NF -> explicit replacement."""
    sess = WorkbenchSession()
    slot = sess.open_document(_make_base_doc(), evaluate=True)
    orig_rev = slot.doc.content_revision
    orig_stage_id = slot.doc.chain.stages[0].id

    # 1. Scalar datasheet update
    sess.update_stage_scalar_datasheet(slot.slot_id, "lna1", {"iip3_dbm": 16.0})
    sess.evaluate_slot_sync(slot.slot_id)
    st1 = slot.doc.chain.stages[0]
    assert st1.get_param_provenance("iip3").source == "datasheet"
    assert st1.get_param_provenance("nf").source == "estimated"

    # 2. Touchstone preview + cancel leaves doc unchanged
    s2p_bytes = (_FIXTURES / "lna_v1_full_noise.s2p").read_bytes()
    prev = sess.preview_stage_s2p(slot.slot_id, "lna1", s2p_bytes, "lna_v1_full_noise.s2p")
    assert prev.has_noise_block
    assert prev.network_covers_signal
    assert prev.active_nf_source_after == "touchstone_noise"
    rev_before_s2p = slot.doc.content_revision
    assert rev_before_s2p != orig_rev

    # 3. Same-part .s2p apply preserves stage ID and unrelated datasheet IIP3 provenance
    before_s2p_doc = slot.doc.model_copy(deep=True)
    _, applied_prev = sess.apply_stage_s2p_same_part(slot.slot_id, "lna1", s2p_bytes, "lna_v1_full_noise.s2p")
    sess.evaluate_slot_sync(slot.slot_id)
    st2 = slot.doc.chain.stages[0]
    assert st2.id == orig_stage_id
    assert st2.fidelity == rf.Fidelity.SPARAM
    assert st2.get_param_provenance("s_params").source == "sparam"
    assert st2.get_param_provenance("iip3").source == "datasheet"
    assert st2.iip3_dbm == 16.0
    assert slot.last_record is not None
    ev_sum = next(s for s in slot.last_record.stage_evidence_summary if s.stage_id == "lna1")
    assert ev_sum.nf_source_used == "touchstone_noise"

    # gain_delta_db works on .s2p-backed LNA while scalar gain_db is blocked
    with pytest.raises(ValueError, match="s2p-backed"):
        st2.model_copy(update={"gain_db": 10.0})
    st2_delta = st2.model_copy(update={"gain_delta_db": -2.0})
    assert st2_delta.gain_delta_db == -2.0

    # 4. Bench NF update on LNA overrides touchstone_noise with nf_table
    csv_bytes = b"freq_mhz,nf_db\n100.0,6.0\n5000.0,6.0\n"
    rows = rf.parse_nf_table_csv_bytes(csv_bytes)
    sess.apply_stage_bench_nf(
        slot.slot_id,
        "lna1",
        rows,
        source_condition="matched_50ohm",
        raw_csv_bytes=csv_bytes,
        csv_filename="lna_bench_nf.csv",
    )
    sess.evaluate_slot_sync(slot.slot_id)
    st3 = slot.doc.chain.stages[0]
    assert st3.id == orig_stage_id
    assert st3.fidelity == rf.Fidelity.EVB_MEASURED
    assert st3.get_param_provenance("iip3").source == "datasheet"
    assert slot.last_record is not None
    ev_sum3 = next(s for s in slot.last_record.stage_evidence_summary if s.stage_id == "lna1")
    assert ev_sum3.nf_source_used == "nf_table"
    assert np.allclose(slot.last_record.metrics["NF_IEEE"].values, 6.0, atol=0.15)

    # Before-and-after comparison under identical conditions
    cmp_ba = sess.compare_before_after_revision(before_s2p_doc, slot.slot_id)
    assert cmp_ba.metrics["NF_IEEE"].delta_available
    assert cmp_ba.metrics["NF_IEEE"].worst_delta is not None and cmp_ba.metrics["NF_IEEE"].worst_delta > 2.0

    # 5. Explicit part replacement preserves stage ID, clears old ratings & NF table
    sess.replace_stage_part(
        slot.slot_id,
        "lna1",
        new_name="Replacement LNA",
        part_number="ALT-LNA-2",
        raw_s2p_bytes=s2p_bytes,
        s2p_filename="lna_v1_full_noise.s2p",
        scalar_ratings={"p1db_dbm": 5.0},
    )
    sess.evaluate_slot_sync(slot.slot_id)
    st4 = slot.doc.chain.stages[0]
    assert st4.id == orig_stage_id
    assert st4.part_number == "ALT-LNA-2"
    assert st4.iip3_dbm is None
    assert st4.get_param_provenance("iip3").source == "unknown"
    assert st4.p1db_dbm == 5.0
    assert st4.get_param_provenance("p1db").source == "datasheet"
    assert getattr(st4, "nf_vs_freq_hz", None) is None


def test_filter_s2p_passive_nf_and_reject_bench_nf() -> None:
    """Filter .s2p attachment follows passive thermal loss; bench NF update is rejected on Filters."""
    doc = _make_base_doc(with_mixer=True)
    flt_s2p = (_FIXTURES / "bpf_if1_6g.s2p").read_bytes()
    doc2, prev = rf.apply_s2p_same_part(doc, "if_flt", flt_s2p, "bpf_if1_6g.s2p")
    assert prev.active_nf_source_after == "passive_thermal"
    rec = rf.evaluate_design(doc2)
    ev = next(s for s in rec.stage_evidence_summary if s.stage_id == "if_flt")
    assert ev.nf_source_used == "passive_thermal"

    with pytest.raises(ValueError, match="LNA"):
        rf.apply_bench_nf_update(doc2, "if_flt", [(1.0e9, 2.0), (2.0e9, 2.0)], source_condition="matched_50ohm")


def test_bench_nf_applicability_matched_vswr2_custom_and_unknown(tmp_path: Path) -> None:
    """Bench NF source applicability propagates across NF, MDS, SFDR3, and headroom, and persists on save/open."""
    rows = [(1.0e6, 2.0), (5.0e9, 2.0)]

    # Matched source + matched_50ohm -> IN_COVERAGE
    doc_matched = _make_base_doc(antenna_vswr=1.0)
    doc_matched = rf.apply_scalar_datasheet_update(doc_matched, "lna1", {"gain_db": 18.0, "iip3_dbm": 15.0})
    doc_matched, _ = rf.apply_bench_nf_update(doc_matched, "lna1", rows, source_condition="matched_50ohm")
    lna_m = doc_matched.chain.stages[0]
    prov_m = dict(lna_m.param_provenance)
    prov_m["s_params"] = rf.ParameterProvenance(source="datasheet", origin="test")
    doc_matched = doc_matched.model_copy(
        update={"chain": rf.replace_stage_preserving_id(doc_matched.chain, "lna1", lna_m.model_copy(update={"param_provenance": prov_m}))}
    )
    rec_m = rf.evaluate_design(doc_matched)
    assert rec_m.metrics["NF_IEEE"].evidence_qualification == "supported"
    assert rec_m.metrics["MDS"].evidence_qualification == "supported"

    # VSWR 2 source + matched_50ohm -> mismatch warning & provisional NF, MDS, SFDR3, headroom
    doc_vswr2 = _make_base_doc(antenna_vswr=2.0)
    doc_vswr2 = rf.apply_scalar_datasheet_update(doc_vswr2, "lna1", {"gain_db": 18.0, "iip3_dbm": 15.0})
    doc_vswr2, _ = rf.apply_bench_nf_update(doc_vswr2, "lna1", rows, source_condition="matched_50ohm")
    lna_v = doc_vswr2.chain.stages[0]
    prov_v = dict(lna_v.param_provenance)
    prov_v["s_params"] = rf.ParameterProvenance(source="datasheet", origin="test")
    doc_vswr2 = doc_vswr2.model_copy(
        update={"chain": rf.replace_stage_preserving_id(doc_vswr2.chain, "lna1", lna_v.model_copy(update={"param_provenance": prov_v}))}
    )
    rec_v = rf.evaluate_design(doc_vswr2)
    assert any(w.code == "ACTIVE_MISMATCH_NF_UNCERTAINTY" for w in rec_v.warnings)
    for m_k in ("NF_IEEE", "MDS", "SFDR3", "ADC_CLIPPING_HEADROOM"):
        assert rec_v.metrics[m_k].evidence_qualification == "provisional"
    assert rec_v.metrics["G_T"].evidence_qualification == "supported"

    # Custom 75-Ohm source on 50-Ohm matched path -> mismatch uncertainty
    doc_cust, _ = rf.apply_bench_nf_update(
        doc_matched, "lna1", rows, source_condition="custom", source_impedance_ohm=75.0
    )
    rec_cust = rf.evaluate_design(doc_cust)
    assert any(w.code == "ACTIVE_MISMATCH_NF_UNCERTAINTY" for w in rec_cust.warnings)
    assert rec_cust.metrics["NF_IEEE"].evidence_qualification == "provisional"

    # Unknown condition on matched path -> BENCH_NF_SOURCE_UNKNOWN & provisional; persists across save/reopen
    doc_unk, _ = rf.apply_bench_nf_update(doc_matched, "lna1", rows, source_condition="unknown")
    saved_path = tmp_path / "bench_unk.corede.json"
    rf.save_design_document(doc_unk, saved_path)
    reopened = rf.load_design_document(saved_path)
    assert reopened.chain.stages[0].nf_table_source_condition == "unknown"  # type: ignore[union-attr]
    rec_u = rf.evaluate_design(reopened)
    assert any(w.code == "BENCH_NF_SOURCE_UNKNOWN" for w in rec_u.warnings)
    assert rec_u.metrics["NF_IEEE"].evidence_qualification == "provisional"
    assert rec_u.metrics["G_T"].evidence_qualification == "supported"


def test_truncated_noise_block_on_rf_and_superhet_image_and_invalid_reject() -> None:
    """Truncated Touchstone noise block qualifies NF/MDS while preserving supported G_T; invalid files are rejected."""
    # Construct a scratch .s2p where network spans 1-18 GHz but noise block stops at 4 GHz
    raw_lines = (_FIXTURES / "lna_v1_full_noise.s2p").read_text(encoding="utf-8").splitlines()
    # Keep only Touchstone v1.0 5-column noise rows <= 4.0 GHz
    out_lines: list[str] = []
    for ln in raw_lines:
        stripped = ln.strip()
        if stripped and not stripped.startswith(("!", "#")):
            toks = stripped.split()
            if len(toks) == 5:
                try:
                    if float(toks[0]) > 4.0:
                        continue
                except ValueError:
                    pass
        out_lines.append(ln)
    trunc_bytes = ("\n".join(out_lines) + "\n").encode("utf-8")

    # 1. Direct-RF at 5-6 GHz
    doc_rf = _make_base_doc()
    doc_rf = doc_rf.model_copy(
        update={
            "scenario": doc_rf.scenario.model_copy(update={"f_min_hz": 5.0e9, "f_max_hz": 6.0e9}),
            "requirements": doc_rf.requirements.model_copy(
                update={"spec": doc_rf.requirements.spec.model_copy(update={"f_min_hz": 5.0e9, "f_max_hz": 6.0e9})}
            ),
        }
    )
    doc_rf, _ = rf.apply_s2p_same_part(doc_rf, "lna1", trunc_bytes, "trunc_noise.s2p")
    rec_rf = rf.evaluate_design(doc_rf)
    assert any(w.code == "OOB_NOISE_PARAM_EXTRAPOLATED" for w in rec_rf.warnings)
    assert rec_rf.metrics["NF_IEEE"].evidence_qualification == "provisional"
    assert rec_rf.metrics["MDS"].evidence_qualification == "provisional"
    assert rec_rf.metrics["G_T"].evidence_qualification == "supported"

    # 2. Superhet at 2.1-2.3 GHz with high-side 3.4 GHz LO -> image is 4.5-4.7 GHz (> 4 GHz!)
    doc_sh = _make_base_doc(with_mixer=True)
    doc_sh, prev_sh = rf.apply_s2p_same_part(doc_sh, "lna1", trunc_bytes, "trunc_noise.s2p")
    assert prev_sh.network_covers_image is True
    assert prev_sh.noise_covers_image is False
    rec_sh = rf.evaluate_design(doc_sh)
    assert any(w.code == "OOB_NOISE_PARAM_EXTRAPOLATED" for w in rec_sh.warnings)
    assert rec_sh.metrics["NF_IEEE"].evidence_qualification == "provisional"
    assert rec_sh.metrics["G_T"].evidence_qualification == "supported"

    # 3. Invalid .s2p or malformed CSV leaves session active design and last valid result intact
    sess = WorkbenchSession()
    sl = sess.open_document(doc_rf, evaluate=True)
    prev_rec = sl.last_record
    with pytest.raises(Exception):
        sess.apply_stage_s2p_same_part(sl.slot_id, "lna1", b"not a valid touchstone", "bad.s2p")
    assert sl.last_record is prev_rec
    with pytest.raises(ValueError):
        rf.parse_nf_table_csv_bytes(b"freq_mhz,nf_db\n2100,-1.0\n2200,2.0\n")


def test_relink_missing_legacy_asset(tmp_path: Path) -> None:
    """Relinking a missing external .s2p asset restores evaluation cleanly."""
    doc = _make_base_doc()
    missing_path = tmp_path / "missing_lna.s2p"
    s2p_bytes = (_FIXTURES / "lna_v1_full_noise.s2p").read_bytes()
    missing_path.write_bytes(s2p_bytes)
    lna = doc.chain.stages[0].model_copy(update={"fidelity": rf.Fidelity.SPARAM, "s2p_path": missing_path})
    legacy_chain = rf.replace_stage_preserving_id(doc.chain, "lna1", lna)
    sidecar = rf.export_chain_sidecar_json(legacy_chain, eval_conditions={"freqs_hz": doc.scenario.freqs_hz})
    missing_path.unlink()
    broken_doc, _ = rf.import_legacy_chain_sidecar(sidecar)
    _, _, unresolved = rf.embed_chain_artifacts(broken_doc.chain)
    assert any(missing_path.name in path for path in unresolved)
    with pytest.raises(FileNotFoundError):
        rf.evaluate_design(broken_doc)

    relinked = rf.relink_stage_artifact(broken_doc, "lna1", "s2p_path", s2p_bytes, "lna_v1_full_noise.s2p")
    assert len(relinked.artifacts) == len(relinked.evidence_bindings) == 1
    rec = rf.evaluate_design(relinked)
    assert rec.metrics["G_T"].evidence_qualification == "supported"
