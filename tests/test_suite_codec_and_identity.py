"""SystemSuite codec, strict JSON, portable asset import, and 3-tier identity tests (§6.2)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import pytest

from corede import engine as rf
from corede.engine.document import json_safe

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"
S2P_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "bpf_if1_6g.s2p"


def _minimal_suite(tmp_path: Path | None = None) -> rf.SystemSuite:
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    def_obj = rf.ReceiverDefinition(definition_id="def_lb", label="LB Receiver", design=doc)
    inst = rf.ReceiverInstance(
        instance_id="inst_lb",
        definition_id="def_lb",
        label="LB Unit",
        native_plane_id="plane_ant",
        chassis_membership="included",
    )
    iface = rf.SystemInterface(
        interface_id="if_lb",
        label="LB RF Input",
        target_instance_id="inst_lb",
        exposed_plane_ids=["plane_ant"],
        direct_plane_correspondence={"plane_ant": "plane_ant"},
    )
    cfg = rf.OperatingConfiguration(
        config_id="cfg_nom",
        label="Nominal",
        instance_modes={"inst_lb": "active"},
        interface_availability={"if_lb": "available"},
    )
    case = rf.OperatingCase(
        case_id="case_1",
        label="Steady Dwell",
        sampled_temp_corners_c=[25.0],
        conditions=[rf.OperatingCondition(condition_id="cond_1", label="25C Dwell", temp_c=25.0)],
    )
    svc = rf.Service(
        service_id="svc_lb",
        case_id="case_1",
        label="LB Service",
        required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=500e6)],
        required_plane_id="plane_ant",
        sample_grid=rf.SampleGridSpec(ranges=[rf.FreqGridRange(f_min_hz=100e6, f_max_hz=500e6, n_points=5)]),
        rbw_hz=1e3,
        rtbw_hz=20e6,
        ref_snr_db=10.0,
    )
    req = rf.SampledTargetRequirement(
        requirement_id="req_mds",
        label="LB MDS",
        service_id="svc_lb",
        metric="MDS",
        limit=-110.0,
        admit_estimated=True,
    )
    return rf.SystemSuite(
        name="Minimal Suite",
        brief=rf.SuiteBrief(
            engineering_question="Does LB close MDS?",
            physical_planes=[rf.PhysicalRFPlane(plane_id="plane_ant", label="Antenna Port")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="chassis_main", label="Main Chassis"),
            cases=[case],
            services=[svc],
            requirements=[req],
        ),
        designs=[def_obj],
        instances=[inst],
        interfaces=[iface],
        configurations=[cfg],
        case_assignments=[rf.CaseAssignment(case_id="case_1", config_id="cfg_nom")],
        allocations=[
            rf.Allocation(
                allocation_id="alloc_lb",
                service_id="svc_lb",
                instance_id="inst_lb",
                interface_id="if_lb",
                eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=500e6)],
                priority=10,
            )
        ],
    )


def test_strict_json_rejects_duplicate_keys_nonfinite_overflow_and_dangling_ids() -> None:
    """Reject duplicate keys inside nested documents, NaN/Inf/overflow, collapsed intervals, and dangling IDs."""
    suite = _minimal_suite()
    raw = rf.serialize_system_suite(suite)

    # Duplicate key inside nested DesignDocument
    dup_nested = raw.replace('"design_id":', '"design_id": "dup", "design_id":', 1)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        rf.load_system_suite(dup_nested)

    # Nonfinite / overflow
    with pytest.raises(ValueError, match="Non-finite"):
        rf.parse_strict_json('{"a": NaN}')
    with pytest.raises(ValueError, match="overflowed|Non-finite"):
        rf.parse_strict_json('{"a": 1e400}')

    # Collapsed binary64 interval
    with pytest.raises(ValueError, match="collapsed"):
        rf.FreqIntervalHz(f_min_hz=1.0e9, f_max_hz=1.0e9 + 1e-10)

    # Dangling live reference
    parsed = json.loads(raw)
    parsed["allocations"][0]["interface_id"] = "nonexistent_if"
    with pytest.raises(ValueError, match="unknown interface_id"):
        rf.load_system_suite(json.dumps(parsed))


def test_draft_with_missing_asset_survives_save_reopen_without_auto_resolution(tmp_path: Path) -> None:
    """Missing external asset creates UnresolvedAssetEntry; appearing later on disk stays unresolved until attached."""
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    ext_path = tmp_path / "later_filter.s2p"
    # Reference an external s2p_path that does not exist yet
    new_stages = [
        st.model_copy(update={"s2p_path": ext_path}) if st.id == doc.chain.stages[0].id else st
        for st in doc.chain.stages
    ]
    bad_doc = doc.model_copy(update={"chain": doc.chain.model_copy(update={"stages": new_stages}), "artifacts": {}, "evidence_bindings": []})
    design_file = tmp_path / "draft_src.corede.json"
    design_file.write_text(json.dumps(json_safe(bad_doc.model_dump(mode="python"))), encoding="utf-8")

    def_obj, unresolved = rf.import_design_into_suite(design_file, definition_id="def_draft")
    assert len(unresolved) >= 1

    suite = _minimal_suite()
    suite = suite.model_copy(
        update={
            "designs": [def_obj.model_copy(update={"definition_id": "def_lb"})],
            "unresolved_assets": [u.model_copy(update={"definition_id": "def_lb"}) for u in unresolved],
        }
    )
    suite_file = tmp_path / "draft.corede-suite.json"
    rf.save_system_suite(suite, suite_file)

    # Copy actual s2p file to locator after save: reopen MUST remain unresolved!
    shutil.copy2(S2P_FIXTURE, ext_path)
    reopened = rf.load_system_suite(suite_file)
    assert len(reopened.unresolved_assets) >= 1

    # Evaluation leaves dependent sampled check open while independent routing check still passes!
    rec = rf.evaluate_suite(reopened)
    row_route = next(r for r in rec.governing_rows if r.method == "allocated_centers")
    row_mds = next(r for r in rec.governing_rows if r.row_id == "req_mds")
    assert row_route.status == rf.ComplianceStatus.PASS
    assert row_mds.status == rf.ComplianceStatus.UNEVALUATED

    # Explicit attachment resolves it
    attached = rf.attach_asset_to_suite_definition(
        reopened,
        "def_lb",
        reopened.unresolved_assets[0].stage_id,
        reopened.unresolved_assets[0].field_name,
        S2P_FIXTURE.read_bytes(),
        S2P_FIXTURE.name,
        evidence_origin="measured",
    )
    assert attached.unresolved_assets == []


def test_import_source_context_and_workspace_containment(tmp_path: Path) -> None:
    """Resolve relative asset against owner's source dir from different CWD; reject workspace escape."""
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.s2p"
    shutil.copy2(S2P_FIXTURE, outside)

    sub_dir = ws / "designs"
    sub_dir.mkdir()
    rel_s2p = sub_dir / "local_bpf.s2p"
    shutil.copy2(S2P_FIXTURE, rel_s2p)

    doc = rf.load_design_document(AEGIS_DIR / "Aegis-LB-DirectRF.corede.json")
    st0 = doc.chain.stages[0].model_copy(update={"s2p_path": Path("local_bpf.s2p")})
    rel_doc = doc.model_copy(
        update={
            "chain": doc.chain.model_copy(update={"stages": [st0, *doc.chain.stages[1:]]}),
            "artifacts": {},
            "evidence_bindings": [],
        }
    )
    d_file = sub_dir / "member.corede.json"
    d_file.write_text(json.dumps(json_safe(rel_doc.model_dump(mode="python"))), encoding="utf-8")

    # Run from a different CWD
    old_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        def_obj, unres = rf.import_design_into_suite(d_file, definition_id="d1", workspace_root=ws)
        assert unres == []
        assert len(def_obj.design.artifacts) >= 1
    finally:
        os.chdir(old_cwd)

    # Escape attempt rejected before reading bytes
    esc_st = doc.chain.stages[0].model_copy(update={"s2p_path": Path("../../outside.s2p")})
    esc_doc = doc.model_copy(
        update={
            "chain": doc.chain.model_copy(update={"stages": [esc_st, *doc.chain.stages[1:]]}),
            "artifacts": {},
            "evidence_bindings": [],
        }
    )
    esc_file = sub_dir / "escape.corede.json"
    esc_file.write_text(json.dumps(json_safe(esc_doc.model_dump(mode="python"))), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes workspace"):
        rf.import_design_into_suite(esc_file, definition_id="d_esc", workspace_root=ws)

    # Upload lacking source context yields explicit unresolved asset
    _, unres_up = rf.import_design_into_suite(d_file.read_text(encoding="utf-8"), definition_id="d_up", source_dir=None)
    assert any(u.reason == "upload_missing_source_context" for u in unres_up)


def test_portable_captured_bytes_and_three_tier_identity(tmp_path: Path) -> None:
    """Relocating suite after modifying original disk file keeps digests/values/run_id; rename keeps run_id."""
    s2p_src = tmp_path / "orig.s2p"
    s2p_src.write_text(
        "# Hz S MA R 50\n"
        "50000000 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "1000000000 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    suite = _minimal_suite()
    suite_att = rf.attach_asset_to_suite_definition(
        suite,
        "def_lb",
        suite.designs[0].design.chain.stages[0].id,
        "s2p_path",
        s2p_src.read_bytes(),
        s2p_src.name,
        evidence_origin="measured",
    )
    rec1 = rf.evaluate_suite(suite_att)

    # Save, move, and overwrite original source file
    moved = tmp_path / "relocated" / "suite.corede-suite.json"
    rf.save_system_suite(suite_att, moved)
    s2p_src.write_bytes(b"! corrupted original\n")
    reloaded = rf.load_system_suite(moved)
    rec2 = rf.evaluate_suite(reloaded)
    assert rec1.suite_run_id == rec2.suite_run_id
    assert rec1.governing_rows[0].value == rec2.governing_rows[0].value
    pt1 = rec1.sample_traces[0].points[0]
    pt2 = rec2.sample_traces[0].points[0]
    assert pt1.value is not None and pt1.value == pytest.approx(pt2.value)

    # Label/rename edit changes authoring_checkpoint, preserves suite_run_id
    renamed = reloaded.model_copy(
        update={
            "name": "Renamed Suite",
            "brief": reloaded.brief.model_copy(update={"engineering_question": "New wording"}),
        }
    )
    rec_ren = rf.evaluate_suite(renamed)
    assert rec_ren.authoring_checkpoint != rec2.authoring_checkpoint
    assert rec_ren.suite_run_id == rec2.suite_run_id

    # Changing limit changes suite_run_id
    new_req = renamed.brief.requirements[0].model_copy(update={"limit": -105.0})
    changed_lim = renamed.model_copy(update={"brief": renamed.brief.model_copy(update={"requirements": [new_req]})})
    rec_lim = rf.evaluate_suite(changed_lim)
    assert rec_lim.suite_run_id != rec2.suite_run_id


def test_review_p1_1_unbound_locator_and_p2_3_atomic_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject unbound machine-consumed locators on SystemSuite and preserve file on save failure."""
    base = _minimal_suite()
    doc0 = base.designs[0].design
    bad_stage = doc0.chain.stages[0].model_copy(update={"s2p_path": str(S2P_FIXTURE)})
    bad_doc = doc0.model_copy(update={"chain": doc0.chain.model_copy(update={"stages": [bad_stage, *doc0.chain.stages[1:]]})})
    bad_data = base.model_dump(mode="python")
    bad_data["designs"][0]["design"] = bad_doc.model_dump(mode="python")
    with pytest.raises(ValueError, match=r"unbound|captured"):
        rf.SystemSuite.model_validate(bad_data)

    # P2-3: Atomic save_system_suite preserves prior file on failure
    dest = tmp_path / "atomic.corede-suite.json"
    rf.save_system_suite(base, dest)
    orig_bytes = dest.read_bytes()

    def _fail_replace(src: object, dst: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("corede.engine.suite_codec.os.replace", _fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        rf.save_system_suite(base.model_copy(update={"name": "Corrupted"}), dest)
    assert dest.read_bytes() == orig_bytes
