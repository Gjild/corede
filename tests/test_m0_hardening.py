"""Milestone M0 hardening tests: strict schema extra='forbid', v1 migration, guided report parity, and budget isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import ValidationError
import pytest

from corede import engine as rf
from corede.designs.presets.sub6_baseline import get_presets
from corede.render import generate_pdr_cdr_report
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts"


def test_strict_extra_forbid_rejects_typos_on_persisted_models() -> None:
    """Persisted contract models must reject unknown/typo fields instead of silently dropping them."""
    with pytest.raises(ValidationError):
        rf.DecisionNote(
            decision="select_a",
            rationale="Carry forward A.",
            coverage_limitation="typo_singular_field",  # type: ignore[call-arg]
        )

    presets = get_presets()
    chain, spec, freqs = presets["Direct-RF Shelter LNA (L/S-Band)"]

    with pytest.raises(ValidationError):
        rf.CoherenceSetup(n_antennas=2, n_channels=2, bogus_field=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        rf.DesignRequirements(spec=spec, bogus_req=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        rf.EvaluationScenario(f_min_hz=2.1e9, f_max_hz=2.3e9, bogus_scen=42)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        rf.ReferenceViewSelection(freq_idx=0, bogus_view="x")  # type: ignore[call-arg]

    doc = rf.DesignDocument(
        name="Strict Test",
        chain=chain,
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=2.1e9, f_max_hz=2.3e9),
    )
    with pytest.raises(ValidationError):
        rf.DesignDocument(
            name="Strict Test",
            chain=chain,
            requirements=doc.requirements,
            scenario=doc.scenario,
            bogus_doc=123,  # type: ignore[call-arg]
        )

    rec = rf.evaluate_design(doc, mode="guided")
    raw_rec = json.loads(rf.export_evaluation_json(rec))
    raw_rec["bogus_eval"] = True
    with pytest.raises(ValidationError):
        rf.SharedEvaluationRecord.model_validate(raw_rec)

    cmp_rec = rf.compare_as_evaluated(rec, rec)
    raw_cmp = json.loads(rf.export_comparison_json(cmp_rec))
    raw_cmp["bogus_cmp"] = True
    with pytest.raises(ValidationError):
        rf.ComparisonRecord.model_validate(raw_cmp)


def test_v1_aegis_artifacts_load_and_replay_under_strict_schema() -> None:
    """Historical v1 artifacts still load and disclose the changed solver during replay."""
    design_paths = sorted(AEGIS_DIR.glob("*.corede.json"))
    res_paths = sorted(AEGIS_DIR.glob("cli_*.results.json"))
    cmp_paths = sorted(AEGIS_DIR.glob("*.comparison.json"))
    assert len(design_paths) == 5
    assert len(res_paths) == 5
    assert len(cmp_paths) == 2

    for design_path in design_paths:
        doc = rf.load_design_document(design_path)
        assert doc.format == "corede.design"
        assert doc.format_version == 1

    for res_path in res_paths:
        rec = rf.load_evaluation_json(res_path)
        assert rec.result_version == 1

    for cmp_path in cmp_paths:
        cmp_rec = rf.load_comparison_json(cmp_path)
        rep = rf.replay_comparison(cmp_rec)
        assert rep.solver_version_changed
        assert not rep.reconciled
        assert any("ADC_CLIPPING_HEADROOM" in discrepancy for discrepancy in rep.discrepancies)


def test_guided_report_tracks_blocker_and_rejects_stale_temperature() -> None:
    doc = rf.load_design_document(AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json")
    scenario = rf.EvaluationScenario(
        freqs_hz=[7.4e9, 7.6e9, 7.8e9],
        grid_mode="fixed",
        f_min_hz=7.4e9,
        f_max_hz=7.8e9,
        rbw_hz=2e3,
        rtbw_hz=400e6,
        max_blocker_dbm=-15.0,
    )
    session = WorkbenchSession()
    slot = session.open_document(doc.model_copy(update={"scenario": scenario}), evaluate=True)
    assert slot.last_record is not None
    assert slot.last_cascade is not None and slot.last_resolved_chain is not None
    assert scenario.effective_p_avail_s_dbm == -15.0
    assert slot.last_record.effective_conditions["p_avail_s_dbm"] == -15.0

    html_doc, _ = session.build_slot_report_html(slot.slot_id)
    assert html_doc.startswith("<!DOCTYPE html>")
    assert slot.last_record.full_short_id in html_doc
    assert "<svg" in html_doc
    assert '<script src="http' not in html_doc and '<link rel="stylesheet" href="http' not in html_doc

    with pytest.raises(ValueError, match="stale"):
        generate_pdr_cdr_report(
            slot.last_resolved_chain,
            np.asarray(slot.last_record.evaluated_grid_hz, dtype=float),
            spec=slot.doc.requirements.spec,
            temp_corners_c=(85.0,),
            p_avail_s_dbm=-15.0,
            max_blocker_dbm=-15.0,
            cascade_result=slot.last_cascade,
            shared_record=slot.last_record,
        )


def test_guided_budget_excludes_hardcoded_preset_bands() -> None:
    """Guided slots must compute Budget only for the active band, without injecting legacy preset bands."""
    presets = get_presets()
    name = next(iter(presets.keys()))
    chain, spec, freqs = presets[name]

    session = WorkbenchSession()
    guided_slot = session.create_from_brief(
        name="Budget Isolation Guided",
        f_min_hz=float(freqs[0]),
        f_max_hz=float(freqs[-1]),
        rtbw_hz=float(spec.rtbw_hz),
        rbw_hz=float(spec.rbw_hz),
        chain=chain,
    )
    caches_g = session.ensure_domain(guided_slot.slot_id, "budget")
    assert caches_g.budget is not None
    assert list(caches_g.budget.bands.keys()) == ["active"]

    preset_slot = session.open_preset(name, evaluate=True)
    caches_p = session.ensure_domain(preset_slot.slot_id, "budget")
    assert caches_p.budget is not None
    assert list(caches_p.budget.bands.keys()) == ["active"]
