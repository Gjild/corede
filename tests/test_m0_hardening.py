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
from corede.ui.app import WorkbenchState
from corede.ui.session import WorkbenchSession

REPO_ROOT = Path(__file__).resolve().parents[1]
AEGIS_DIR = REPO_ROOT / "docs" / "reviews" / "extreme-wideband-coherent-artifacts"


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
    """All v1 Aegis-WB2 .corede.json, .results.json, and .comparison.json artifacts load and replay cleanly."""
    for design_path in sorted(AEGIS_DIR.glob("*.corede.json")):
        doc = rf.load_design_document(design_path)
        assert doc.format == "corede.design"
        assert doc.format_version == 1

    for res_path in sorted(AEGIS_DIR.glob("cli_*.results.json")):
        rec = rf.load_evaluation_json(res_path)
        assert rec.result_version == 1

    for cmp_path in sorted(AEGIS_DIR.glob("*.comparison.json")):
        cmp_rec = rf.load_comparison_json(cmp_path)
        rep = rf.replay_comparison(cmp_rec)
        assert rep.reconciled is True, f"{cmp_path.name}: {rep.discrepancies}"


def test_guided_pdr_cdr_report_on_aegis_rev2_and_new_blocker_scenario() -> None:
    """Guided HTML report succeeds on Aegis-HB-DualSuperhet-Rev2 (.s2p) and aligns p_avail_s_dbm with max_blocker_dbm."""
    rev2_path = AEGIS_DIR / "Aegis-HB-DualSuperhet-Rev2.corede.json"
    doc = rf.load_design_document(rev2_path)
    sess = WorkbenchSession()
    slot = sess.open_document(doc, evaluate=True)
    assert slot.last_record is not None
    assert slot.last_cascade is not None
    assert slot.last_resolved_chain is not None

    html_doc = generate_pdr_cdr_report(
        slot.last_resolved_chain,
        np.asarray(slot.last_record.evaluated_grid_hz, dtype=float),
        spec=slot.doc.requirements.spec,
        conservatism=slot.doc.scenario.conservatism,
        temp_c=slot.doc.scenario.temp_c,
        temp_corners_c=slot.doc.scenario.temp_corners_c,
        linearity_mode=slot.doc.scenario.linearity_mode or slot.doc.scenario.conservatism.linearity_mode,
        p_avail_s_dbm=slot.doc.scenario.effective_p_avail_s_dbm,
        cascade_result=slot.last_cascade,
        coherence_result=slot.last_coherence,
        adc_interface=slot.last_adc_res,
        ladder_corner_c=slot.doc.reference_view.ladder_corner_c,
        allow_alternate_phase3_scenarios=True,
        max_blocker_dbm=float(slot.doc.scenario.max_blocker_dbm),
        ref_freq_idx=slot.freq_idx,
        shared_record=slot.last_record,
    )
    assert "<!DOCTYPE html>" in html_doc
    assert "<svg" in html_doc
    assert "Aegis-HB-DualSuperhet" in html_doc
    assert '<script src="http' not in html_doc and '<link rel="stylesheet" href="http' not in html_doc

    # Fresh EvaluationScenario with p_avail_s_dbm=None automatically tracks max_blocker_dbm=-15.0
    scen_new = rf.EvaluationScenario(
        f_min_hz=7.4e9,
        f_max_hz=7.8e9,
        rbw_hz=2e3,
        rtbw_hz=400e6,
        max_blocker_dbm=-15.0,
    )
    assert scen_new.effective_p_avail_s_dbm == -15.0
    doc_new = doc.model_copy(update={"scenario": scen_new})
    rec_new, casc_new, coh_new, adc_new, _ = rf.evaluate_design_with_details(doc_new, mode="guided")
    assert rec_new.effective_conditions["p_avail_s_dbm"] == -15.0
    html_new = generate_pdr_cdr_report(
        rf.ArtifactMaterializer().resolve_chain_artifacts(doc_new.chain, doc_new.artifacts, doc_new.evidence_bindings).model_copy(
            update={"rbw_hz": scen_new.rbw_hz, "rtbw_hz": scen_new.rtbw_hz, "snr_min_db": scen_new.snr_min_db}
        ),
        np.asarray(rec_new.evaluated_grid_hz, dtype=float),
        spec=doc_new.requirements.spec,
        conservatism=scen_new.conservatism,
        temp_c=scen_new.temp_c,
        temp_corners_c=scen_new.temp_corners_c,
        linearity_mode=scen_new.linearity_mode or scen_new.conservatism.linearity_mode,
        p_avail_s_dbm=scen_new.effective_p_avail_s_dbm,
        cascade_result=casc_new,
        coherence_result=coh_new,
        adc_interface=adc_new,
        allow_alternate_phase3_scenarios=True,
        max_blocker_dbm=float(scen_new.max_blocker_dbm),
        shared_record=rec_new,
    )
    assert "<!DOCTYPE html>" in html_new

    # Negative control: genuinely stale cascade_result (different temperature) must still raise ValueError
    with pytest.raises(ValueError, match="stale"):
        generate_pdr_cdr_report(
            slot.last_resolved_chain,
            np.asarray(slot.last_record.evaluated_grid_hz, dtype=float),
            spec=slot.doc.requirements.spec,
            conservatism=slot.doc.scenario.conservatism,
            temp_c=85.0,
            temp_corners_c=(85.0,),
            p_avail_s_dbm=slot.doc.scenario.effective_p_avail_s_dbm,
            cascade_result=slot.last_cascade,
            shared_record=slot.last_record,
        )


def test_guided_budget_excludes_hardcoded_preset_bands() -> None:
    """Guided slots must compute Budget only for the active band, without injecting legacy preset bands."""
    presets = get_presets()
    name = next(iter(presets.keys()))
    chain, spec, freqs = presets[name]

    guided_state = WorkbenchState(
        presets=presets,
        preset_name=name,
        chain=chain,
        baseline_chain=chain,
        spec=spec,
        freqs_hz=freqs,
        is_guided_slot=True,
    )
    guided_state.ensure_domain("budget")
    assert guided_state.budget is not None
    assert list(guided_state.budget.bands.keys()) == ["active"]

    legacy_state = WorkbenchState(
        presets=presets,
        preset_name=name,
        chain=chain,
        baseline_chain=chain,
        spec=spec,
        freqs_hz=freqs,
        is_guided_slot=False,
    )
    legacy_state.ensure_domain("budget")
    assert legacy_state.budget is not None
    assert "active" in legacy_state.budget.bands
    assert len(legacy_state.budget.bands) > 1
