"""Milestone 2 workbench session, multi-document, stage edit, ADC endpoint, and compare tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from corede import engine as rf
from corede.designs.presets.sub6_baseline import get_presets
from corede.ui.session import WorkbenchSession


def _create_drf_and_sh(session: WorkbenchSession) -> tuple[str, str]:
    spec = rf.RequirementSpec(name="Trade", f_min_hz=2.1e9, f_max_hz=2.3e9, rtbw_hz=10e6, rbw_hz=1e3)
    sugs = rf.suggest_architectures(spec)
    drf_chain = next(s for s in sugs if s.architecture_kind == "direct_rf").chain
    sh_chain = next(s for s in sugs if s.architecture_kind == "single_superhet").chain

    slot_a = session.create_from_brief(
        name="Design A (Direct-RF)",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        chain=drf_chain,
        enabled_targets=[],
    )
    slot_b = session.create_from_brief(
        name="Design B (Superhet)",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        chain=sh_chain,
        enabled_targets=[],
    )
    return slot_a.slot_id, slot_b.slot_id


def test_independent_documents_forks_lineage_and_stage_ids(tmp_path: Path) -> None:
    """Create two files, switch with dirty state, save, fork, insert independently, and diff cleanly."""
    session = WorkbenchSession()
    sid_a, sid_b = _create_drf_and_sh(session)
    assert session.slots[sid_a].last_record is not None
    assert session.slots[sid_a].last_record.target_rows == []  # blank targets -> zero rows

    # Save both to disk and reopen in a fresh session
    raw_a, fname_a, _ = session.save_slot_json(sid_a)
    raw_b, fname_b, _ = session.save_slot_json(sid_b)
    assert not session.slots[sid_a].is_dirty
    (tmp_path / fname_a).write_text(raw_a, encoding="utf-8")
    (tmp_path / fname_b).write_text(raw_b, encoding="utf-8")

    # Edit A without saving, switch to B, edit B, switch back to A -> dirty state & selection preserved
    session.slots[sid_a].selected_stage_id = "lna1"
    session.add_stage(sid_a, "dsa")
    assert session.slots[sid_a].is_dirty
    session.switch_slot(sid_b)
    session.bypass_stage(sid_b, "lna1", True)
    assert session.slots[sid_b].is_dirty
    session.switch_slot(sid_a)
    assert session.active_slot_id == sid_a
    assert session.slots[sid_a].is_dirty

    # Fresh session reopen
    fresh = WorkbenchSession()
    res_a = fresh.open_json_text((tmp_path / fname_a).read_text(encoding="utf-8"), filename=fname_a)
    res_b = fresh.open_json_text((tmp_path / fname_b).read_text(encoding="utf-8"), filename=fname_b)
    assert res_a["kind"] == "design" and res_b["kind"] == "design"
    fa_id = res_a["slot"].slot_id
    fb_id = res_b["slot"].slot_id

    # Unrelated designs sharing starter IDs ('lna1') must NOT produce same-lineage stage diff
    fresh.compare.source_a = f"doc:{fa_id}"
    fresh.compare.source_b = f"doc:{fb_id}"
    fresh.compare.mode = "common_scenario"
    cmp_unrel = fresh.run_comparison()
    assert cmp_unrel.stage_diff_available is False

    # Fork twice, insert same stage kind independently in both forks -> distinct IDs & separate additions
    fork1 = fresh.fork_slot(fa_id, new_name="Fork 1")
    fork2 = fresh.fork_slot(fa_id, new_name="Fork 2")
    assert fork1.doc.design_id != fork2.doc.design_id
    assert fork1.doc.lineage_id == fork2.doc.lineage_id == fresh.slots[fa_id].doc.lineage_id

    _, st1 = fresh.add_stage(fork1.slot_id, "lna")
    _, st2 = fresh.add_stage(fork2.slot_id, "lna")
    assert st1.id != st2.id

    fresh.compare.source_a = f"doc:{fork1.slot_id}"
    fresh.compare.source_b = f"doc:{fork2.slot_id}"
    cmp_forks = fresh.run_comparison()
    assert cmp_forks.stage_diff_available is True
    assert cmp_forks.stage_diff is not None
    assert st2.id in cmp_forks.stage_diff["added_ids"]
    assert st1.id in cmp_forks.stage_diff["removed_ids"]


def test_stage_editing_logical_replace_and_adc_delete_restore() -> None:
    """Verify add/replace/move/bypass/delete and ADC delete/restore across Direct-RF & Superhet."""
    session = WorkbenchSession()
    sid_drf, sid_sh = _create_drf_and_sh(session)

    # Logical replacement preserves stage ID
    idx_before = next(i for i, s in enumerate(session.slots[sid_drf].doc.chain.stages) if s.id == "lna1")
    session.replace_stage_kind(sid_drf, "lna1", "dsa")
    assert any(s.id == "lna1" and isinstance(s, rf.DSA) for s in session.slots[sid_drf].doc.chain.stages)
    session.move_stage(sid_drf, "lna1", +1)
    assert session.slots[sid_drf].doc.chain.stages[idx_before + 1].id == "lna1"

    # Delete and restore ADC on both candidate types with nonzero skew
    for sid in (sid_drf, sid_sh):
        session.update_doc(
            sid,
            lambda doc: doc.model_copy(
                update={"coherence": doc.coherence.model_copy(update={"per_channel_clock_skew_ps": [0.0, 20.0]})}
            ),
        )
        session.delete_adc(sid)
        assert session.evaluate_slot_sync(sid) is True
        rec_no_adc = session.slots[sid].last_record
        assert rec_no_adc is not None
        assert rec_no_adc.metrics["G_T"].values[0] is not None
        assert rec_no_adc.metrics["CLOCK_SKEW_PHASE"].values[0] is None
        assert rec_no_adc.metrics["ADC_CLIPPING_HEADROOM"].values[0] is None

        session.restore_adc(sid)
        assert session.evaluate_slot_sync(sid) is True
        rec_restored = session.slots[sid].last_record
        assert rec_restored is not None
        assert rec_restored.metrics["CLOCK_SKEW_PHASE"].values[0] is not None
        assert rec_restored.metrics["ADC_CLIPPING_HEADROOM"].values[0] is not None


def test_out_of_order_run_completion_and_staleness_guard() -> None:
    """Late async completions must be discarded when inputs change or documents switch/close."""
    session = WorkbenchSession()
    sid_a, sid_b = _create_drf_and_sh(session)
    assert session.slots[sid_a].last_record is not None
    rec_initial = session.slots[sid_a].last_record

    # Start run 1
    ticket1 = session.begin_evaluation(sid_a)
    # Edit input before run 1 completes -> immediately stale, run_token advances
    session.update_operating_temp(sid_a, 85.0)
    assert session.slots[sid_a].result_stale is True

    # Run 2 completes first
    assert session.evaluate_slot_sync(sid_a) is True
    rec_run2 = session.slots[sid_a].last_record
    assert rec_run2 is not None and rec_run2.full_evaluation_id != rec_initial.full_evaluation_id

    # Late run 1 finishes -> MUST be rejected
    late_outcome = rf.evaluate_design_with_details(session.slots[sid_a].doc)
    assert session.commit_evaluation(ticket1, late_outcome) is False
    assert session.slots[sid_a].last_record.full_evaluation_id == rec_run2.full_evaluation_id

    # Preview staleness check
    session.create_preview(sid_a, "Test Preview", session.slots[sid_a].doc.chain, "desc")
    assert session.is_preview_current(sid_a) is True
    session.update_operating_temp(sid_a, -40.0)
    assert session.is_preview_current(sid_a) is False
    assert session.adopt_preview(sid_a) is False

    # Unaffected document B keeps its valid result
    assert session.slots[sid_b].result_stale is False
    assert session.slots[sid_b].last_record is not None


def test_target_temp_scope_persistence_and_compare_modes() -> None:
    """Operating temp edits preserve saved target scopes; As-Evaluated & Common-Scenario behave fairly."""
    session = WorkbenchSession()
    spec = rf.RequirementSpec(name="ScopeTest", f_min_hz=2.1e9, f_max_hz=2.3e9, rtbw_hz=10e6, rbw_hz=1e3)
    drf = next(s for s in rf.suggest_architectures(spec) if s.architecture_kind == "direct_rf").chain

    sl_1k = session.create_from_brief(
        name="DRF 1kHz",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=1e3,
        chain=drf,
        temp_nom_c=25.0,
        enabled_targets=["MDS"],
        target_mds_dbm=-125.0,
    )
    assert sl_1k.doc.requirements.target_temp_scopes_c["MDS"] == (25.0, 25.0)
    session.update_operating_temp(sl_1k.slot_id, 85.0)
    assert sl_1k.doc.requirements.target_temp_scopes_c["MDS"] == (25.0, 25.0)

    sl_2k = session.create_from_brief(
        name="DRF 2kHz",
        f_min_hz=2.1e9,
        f_max_hz=2.3e9,
        rtbw_hz=10e6,
        rbw_hz=2e3,
        chain=drf,
        temp_nom_c=25.0,
        enabled_targets=["MDS"],
        target_mds_dbm=-135.0,
    )
    session.evaluate_slot_sync(sl_1k.slot_id)
    session.evaluate_slot_sync(sl_2k.slot_id)

    # As-evaluated omits MDS delta due to 1 kHz vs 2 kHz RBW
    session.compare.source_a = f"doc:{sl_1k.slot_id}"
    session.compare.source_b = f"doc:{sl_2k.slot_id}"
    session.compare.mode = "as_evaluated"
    as_ev = session.run_comparison()
    assert as_ev.metrics["MDS"].delta_available is False

    # Common scenario gives 0 dB MDS delta and preserves each design's saved target
    session.compare.mode = "common_scenario"
    session.seed_common_scenario_from("a")
    cmp_comm = session.run_comparison()
    assert cmp_comm.metrics["MDS"].delta_available is True
    assert cmp_comm.metrics["MDS"].worst_delta == pytest.approx(0.0, abs=1e-9)
    assert sl_1k.doc.requirements.spec.target_mds_dbm == -125.0
    assert sl_2k.doc.requirements.spec.target_mds_dbm == -135.0

    # Result-only export cannot be rerun in common_scenario
    res_json = rf.export_evaluation_json(sl_1k.last_record)  # type: ignore[arg-type]
    res_open = session.open_json_text(res_json, filename="saved_res.json")
    assert res_open["kind"] == "evaluation_result"
    session.compare.source_a = f"res:{res_open['entry'].entry_id}"
    with pytest.raises(ValueError, match="inspection-only"):
        session.run_comparison()


def test_legacy_workspace_and_sidecar_import_and_ui_independence() -> None:
    """Legacy workspace and chain sidecars import cleanly; engine/render remain free of nicegui."""
    session = WorkbenchSession()
    ws_text = Path("docs/reviews/workbench-mission-evidence/coherence-workspace.json").read_text(encoding="utf-8")
    ws_res = session.open_json_text(ws_text, filename="coherence-workspace.json")
    assert ws_res["kind"] == "legacy_workspace"
    conv = ws_res["conversion"]
    s_act = session.open_document(conv.active, evaluate=True)
    assert s_act.last_record is not None

    # Plain chain sidecar reports missing scenario fields
    plain_json = rf.export_chain_sidecar_json(next(iter(get_presets().values()))[0])
    plain_res = session.open_json_text(plain_json, filename="plain_chain.json")
    assert plain_res["kind"] == "legacy_sidecar"
    assert plain_res["missing_fields"]

    # UI independence of engine & render
    code = (
        "import sys; "
        "import corede.engine, corede.render, corede.ui.session; "
        "assert 'nicegui' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
