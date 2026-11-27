"""Milestone M1 verification tests: single-source-of-truth session, corners, compliance, AuditSettings, & workspace-dir."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from pydantic import ValidationError
import pytest

from corede import engine as rf
from corede.cli import main as cli_main
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def test_canonical_presets_undo_redo_and_kpi_summary() -> None:
    """Presets open as canonical OpenDesignSlots with Undo/Redo stacks and Spot vs. Band-Worst KPIs."""
    session = WorkbenchSession()
    slot = session.open_preset("Direct-RF Mast-Head LNA (L/S-Band)", evaluate=True)
    assert slot.source_origin == "preset"
    assert slot.is_dirty is False
    rev_0 = slot.doc.content_revision

    kpi_0 = session.compute_slot_kpi_summary(slot)
    assert kpi_0["available"] is True
    assert "dB" in kpi_0["G_T"]["spot"] and "dB" in kpi_0["G_T"]["worst"]
    assert kpi_0["G_T"]["f_lim_mhz"] is not None

    # Edit stage -> dirty, undo_stack populated
    lna1 = next(s for s in slot.doc.chain.stages if s.id == "lna1")
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"chain": rf.replace_stage(doc.chain, "lna1", lna1.model_copy(update={"gain_db": 25.0}))}
        ),
    )
    assert slot.is_dirty is True
    assert len(slot.undo_stack) == 1
    assert len(slot.redo_stack) == 0

    # Undo restores original revision; Redo reapplies edit
    assert session.undo(slot.slot_id) is True
    assert slot.doc.content_revision == rev_0
    assert len(slot.redo_stack) == 1

    assert session.redo(slot.slot_id) is True
    assert slot.doc.content_revision != rev_0
    assert getattr(next(s for s in slot.doc.chain.stages if s.id == "lna1"), "gain_db") == pytest.approx(25.0)

    # New edit clears redo_stack
    assert session.undo(slot.slot_id) is True
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"chain": rf.replace_stage(doc.chain, "lna1", lna1.model_copy(update={"gain_db": 22.0}))}
        ),
    )
    assert len(slot.redo_stack) == 0


def test_unified_multi_corner_parity_on_aegis_rev2() -> None:
    """All Corners (-40, 25, 85 C) propagates T_casc == T_hr == T_coh across record, solvers, MC, and report."""
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    session = WorkbenchSession()
    slot = session.open_document(doc, evaluate=False)
    session.update_audit_settings(slot.slot_id, mc_trials=4)
    session.update_operating_corners(slot.slot_id, mode="all_corners", clear_domain_overrides=True)
    assert session.evaluate_slot_sync(slot.slot_id) is True
    assert slot.last_record is not None
    assert slot.last_cascade is not None
    assert slot.last_coherence is not None

    expected_corners = [-40.0, 25.0, 85.0]
    assert slot.last_record.effective_conditions["temp_corners_cascade_c"] == expected_corners
    assert slot.last_record.effective_conditions["temp_corners_headroom_c"] == expected_corners
    assert slot.last_record.effective_conditions["temp_corners_coherence_c"] == expected_corners
    assert list(slot.last_cascade.evaluated_temp_corners_c) == expected_corners
    assert list(slot.last_coherence.evaluated_temp_corners_c) == expected_corners

    caches = session.ensure_domain(slot.slot_id, "mc")
    assert caches.mc is not None
    assert list(caches.mc.temp_corners_c) == expected_corners

    html_doc, _ = session.build_slot_report_html(slot.slot_id, ensure_signoff=False)
    assert "-40 C, +25 C, +85 C" in html_doc


def test_governing_vs_diagnostic_compliance_parity_and_promotion() -> None:
    """Sign-off and report agree with evaluation, and promoting a diagnostic makes it governing."""
    rev2_path = AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json"
    doc = rf.load_design_document(rev2_path)
    spec = doc.requirements.spec
    doc = doc.model_copy(
        update={
            "scenario": doc.scenario.model_copy(
                update={"grid_mode": "fixed", "freqs_hz": np.linspace(spec.f_min_hz, spec.f_max_hz, 3).tolist()}
            ),
            "audit_settings": doc.effective_audit_settings.model_copy(update={"mc_trials": 4}),
        }
    )
    session = WorkbenchSession()
    slot = session.open_document(doc, evaluate=True)
    assert slot.last_record is not None

    caches = session.ensure_domain(slot.slot_id, "signoff")
    assert caches.signoff_compliance is not None
    assert caches.signoff_compliance.overall_status == slot.last_record.overall_status
    diag_metrics = {r.metric for r in caches.signoff_compliance.diagnostic_rows}
    assert "IMAGE_REJECTION" in diag_metrics
    assert "MAX_LPI" in diag_metrics
    assert "FIXED_SPUR_SFDR" in diag_metrics
    assert all(r.role == "diagnostic" for r in caches.signoff_compliance.diagnostic_rows)

    html_doc, _ = session.build_slot_report_html(slot.slot_id, ensure_signoff=True)
    assert "Diagnostic Audits (Advisory" in html_doc
    assert "Governing Targets" in html_doc

    # Promote MAX_LPI to Governing Target -> moves from diagnostic_rows to governing_rows
    session.promote_diagnostic_target(slot.slot_id, "MAX_LPI")
    assert "MAX_LPI" in slot.doc.requirements.enabled_targets
    caches2 = session.ensure_domain(slot.slot_id, "signoff")
    assert caches2.signoff_compliance is not None
    assert any(r.metric == "MAX_LPI" and r.role == "governing" for r in caches2.signoff_compliance.governing_rows)
    assert all(r.metric != "MAX_LPI" for r in caches2.signoff_compliance.diagnostic_rows)

    # Demote back
    session.demote_governing_target(slot.slot_id, "MAX_LPI")
    assert "MAX_LPI" not in slot.doc.requirements.enabled_targets


def test_audit_settings_persistence_and_v1_revision_lock() -> None:
    """AuditSettings persists with extra='forbid' while v1 documents retain identical content_revision."""
    rev2_path = AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json"
    raw_v1 = json.loads(rev2_path.read_text(encoding="utf-8"))
    doc_v1 = rf.load_design_document(rev2_path)
    assert doc_v1.audit_settings is None
    assert doc_v1.content_revision == raw_v1["content_revision"]

    with pytest.raises(ValidationError):
        rf.AuditSettings(bogus_setting=True)  # type: ignore[call-arg]

    doc_with_audit = doc_v1.model_copy(
        update={
            "audit_settings": rf.AuditSettings(
                cosite_notch_enabled=True,
                pll_f_loop_khz=250.0,
                ping_pong_lo=True,
                mc_trials=500,
            )
        }
    )
    assert doc_with_audit.content_revision != doc_v1.content_revision
    raw_txt, _ = rf.serialize_design_document(doc_with_audit)
    reloaded = rf.load_design_document(raw_txt)
    assert reloaded.audit_settings is not None
    assert reloaded.audit_settings.cosite_notch_enabled is True
    assert reloaded.audit_settings.pll_f_loop_khz == pytest.approx(250.0)
    assert reloaded.audit_settings.ping_pong_lo is True
    assert reloaded.audit_settings.mc_trials == 500


def test_workspace_dir_manager_atomic_save_and_containment(tmp_path: Path) -> None:
    """WorkspaceDirManager performs atomic writes, clears is_dirty, and blocks traversal/symlinks."""
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")

    mgr = WorkspaceDirManager(ws_dir)
    with pytest.raises(ValueError, match="traversal|escapes"):
        mgr.resolve_safe_path("../outside.json")
    with pytest.raises(ValueError, match="escapes"):
        mgr.resolve_safe_path(outside)

    esc_link = ws_dir / "escape_link.json"
    try:
        os.symlink(outside, esc_link)
        with pytest.raises(ValueError, match="escapes"):
            mgr.resolve_safe_path("escape_link.json")
    except OSError:
        pass

    session = WorkbenchSession()
    slot = session.open_preset("Direct-RF Shelter LNA (L/S-Band)", evaluate=True)
    lna1 = next(s for s in slot.doc.chain.stages if s.id == "lna1")
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"chain": rf.replace_stage(doc.chain, "lna1", lna1.model_copy(update={"gain_db": 24.0}))}
        ),
    )
    assert slot.is_dirty is True

    written, _ = session.save_slot_to_workspace(slot.slot_id, mgr)
    assert written.exists()
    assert written.parent == ws_dir.resolve()
    assert slot.is_dirty is False
    assert not list(ws_dir.glob(".*.tmp"))

    entries = mgr.list_workspace_files()
    assert any(e.name == written.name and e.kind == "design" for e in entries)

    # CLI --workspace-dir parser check
    proc = subprocess.run(
        [sys.executable, "-m", "corede", "ui", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--workspace-dir" in proc.stdout
