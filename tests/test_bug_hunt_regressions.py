"""Regression coverage for workbench state, portable evidence, and CLI failures."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from corede import engine as rf
from corede.cli import main as cli_main
from corede.engine import comparison as comparison_module
from corede.ui import session as session_module
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager


PRESET = "Direct-RF Shelter LNA (L/S-Band)"
TOUCHSTONE = Path(__file__).resolve().parents[1] / "src/corede/parts/cots/lna_wb_2_18g.s2p"


def test_design_save_preserves_embedded_evidence_when_local_name_collides(tmp_path, monkeypatch):
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    doc, _ = rf.apply_s2p_same_part(doc, "lna1", TOUCHSTONE.read_bytes(), "measurement.s2p")
    monkeypatch.chdir(tmp_path)
    Path("measurement.s2p").write_bytes(b"unrelated local measurement")

    raw, unresolved = rf.serialize_design_document(doc)
    saved = rf.load_design_document(raw)

    assert unresolved == []
    assert saved.content_revision == doc.content_revision
    assert saved.evidence_bindings == doc.evidence_bindings


def test_new_touchstone_network_wins_over_obsolete_noise_binding(tmp_path):
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    original = TOUCHSTONE.read_bytes()
    doc, _ = rf.apply_s2p_same_part(doc, "lna1", original, "with-noise.s2p")
    new_network = b"\n".join(line for line in original.splitlines() if len(line.split()) != 5) + b"\n"
    updated, preview = rf.apply_s2p_same_part(doc, "lna1", new_network, "without-noise.s2p")
    assert not preview.has_noise_block
    assert all(binding.param_group != "nf" for binding in updated.evidence_bindings)
    updated_lna = next(stage for stage in updated.chain.stages if stage.id == "lna1")
    assert updated_lna.get_param_provenance("nf").source != "sparam"

    # Older documents can contain an NF binding for a superseded network.
    old_noise_binding = next(binding for binding in doc.evidence_bindings if binding.param_group == "nf")
    legacy_bindings = [binding for binding in updated.evidence_bindings if binding.param_group != "nf"]
    legacy_bindings.append(old_noise_binding)
    resolved = rf.ArtifactMaterializer(tmp_path).resolve_chain_artifacts(
        updated.chain, updated.artifacts, legacy_bindings,
    )
    lna = next(stage for stage in resolved.stages if stage.id == "lna1")
    assert lna.s2p_path is not None
    assert lna.s2p_path.stem == hashlib.sha256(new_network).hexdigest()


def test_materialized_evidence_is_reused_and_cleaned_up_at_process_exit(tmp_path):
    env = dict(os.environ, TMPDIR=str(tmp_path), TEMP=str(tmp_path), TMP=str(tmp_path))
    subprocess.run(
        [sys.executable, "-c", """
from pathlib import Path
import tempfile

from corede.engine import ArtifactMaterializer, EmbeddedArtifact

scratch_parent = Path(tempfile.gettempdir())
first = ArtifactMaterializer()
second = ArtifactMaterializer()
assert not list(scratch_parent.glob('corede_artifacts_*'))
artifact = EmbeddedArtifact.from_bytes(b'evidence', artifact_id='one', original_filename='one.csv')
path = first.materialize_artifact(artifact)
assert path == second.materialize_artifact(artifact)
assert path.read_bytes() == b'evidence'
"""],
        env=env,
        check=True,
    )

    assert list(tmp_path.glob("corede_artifacts_*")) == []


def test_failed_workspace_save_leaves_slot_dirty(tmp_path):
    session = WorkbenchSession()
    slot = session.open_preset(PRESET, evaluate=False)
    session.update_operating_temp(slot.slot_id, 45.0)
    (tmp_path / "blocked.corede.json").mkdir()
    workspace = WorkspaceDirManager(tmp_path)
    previous_save = (slot.saved_revision, slot.source_filename, slot.workspace_rel_path)

    with pytest.raises(OSError):
        session.save_slot_to_workspace(slot.slot_id, workspace, filename="blocked.corede.json")

    assert slot.is_dirty
    assert (slot.saved_revision, slot.source_filename, slot.workspace_rel_path) == previous_save
    written, unresolved = session.save_slot_to_workspace(slot.slot_id, workspace, filename="saved.corede.json")
    assert unresolved == []
    assert rf.load_design_document(written).content_revision == slot.doc.content_revision
    assert not slot.is_dirty


def test_comparison_and_audit_reject_a_stale_record_after_failed_reevaluation(tmp_path):
    session = WorkbenchSession()
    slot = session.open_preset(PRESET)
    assert slot.last_record is not None
    lna = next(stage for stage in slot.doc.chain.stages if stage.id == "lna1")
    missing_lna = lna.model_copy(update={"s2p_path": tmp_path / "missing.s2p"})
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(update={"chain": rf.replace_stage(doc.chain, lna.id, missing_lna)}),
    )

    session.compare.mode = "as_evaluated"
    with pytest.raises(ValueError, match="missing.s2p"):
        session.run_comparison()
    with pytest.raises(ValueError, match="missing.s2p"):
        session.ensure_domain(slot.slot_id, "budget")
    with pytest.raises(ValueError, match="missing.s2p"):
        session.build_slot_report_html(slot.slot_id)


def test_signoff_report_requires_successful_audits(monkeypatch):
    session = WorkbenchSession()
    slot = session.open_preset(PRESET)

    def fail_spur_audit(*args, **kwargs):
        raise ValueError("Spur audit did not complete")

    monkeypatch.setattr(session_module, "analyze_spurs", fail_spur_audit)
    with pytest.raises(ValueError, match="spurs: Spur audit did not complete"):
        session.build_slot_report_html(slot.slot_id, ensure_signoff=True)
    assert slot.domain_caches.signoff_compliance is None


def test_multichannel_power_matches_compliance_and_cli_report(tmp_path):
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    targets = doc.requirements.model_copy(update={
        "enabled_targets": ["MAX_DC_POWER"],
        "spec": doc.requirements.spec.model_copy(update={"max_dc_power_w": 6.0}),
    })
    doc = doc.model_copy(update={"requirements": targets})
    record = rf.evaluate_design(doc)
    assert record.target_rows[0].nominal_value == pytest.approx(8.2)
    assert record.target_rows[0].status == rf.ComplianceStatus.FAIL

    design = tmp_path / "power.corede.json"
    report = tmp_path / "power.html"
    rf.save_design_document(doc, design)
    assert cli_main(["report", "--design", str(design), "--out", str(report)]) == 0
    html = report.read_text(encoding="utf-8")
    assert "8.20 W (In:" in html
    assert 'Requirements Compliance &amp; Monte Carlo Yield Matrix &nbsp;<span class="badge badge-fail">FAIL</span>' in html


def test_cli_audited_report_uses_audit_verdict_in_matrix(tmp_path):
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    adc = doc.chain.adc.model_copy(update={"clock_kickback_dbm": -20.0})
    targets = doc.requirements.model_copy(update={
        "enabled_targets": ["MAX_LPI"],
        "spec": doc.requirements.spec.model_copy(update={"max_lpi_dbm": -180.0}),
    })
    doc = doc.model_copy(update={
        "chain": doc.chain.model_copy(update={"adc": adc}),
        "requirements": targets,
        "audit_settings": rf.AuditSettings(mc_trials=2),
    })
    assert rf.evaluate_design(doc).target_rows[0].status == rf.ComplianceStatus.UNEVALUATED
    design = tmp_path / "audit.corede.json"
    report = tmp_path / "audit.html"
    rf.save_design_document(doc, design)
    assert cli_main(["report", "--design", str(design), "--out", str(report), "--include-audits"]) == 0
    html = report.read_text(encoding="utf-8")
    assert 'Requirements Compliance &amp; Monte Carlo Yield Matrix &nbsp;<span class="badge badge-fail">FAIL</span>' in html


def test_single_temperature_audits_do_not_inherit_cascade_corner_coverage():
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    adc = doc.chain.adc.model_copy(update={"clock_kickback_dbm": -30.0})
    chain = doc.chain.model_copy(update={"adc": adc})
    freqs = np.linspace(doc.requirements.spec.f_min_hz, doc.requirements.spec.f_max_hz, 5)
    scenario = doc.scenario.model_copy(update={
        "grid_mode": "fixed", "freqs_hz": freqs.tolist(), "temp_corners_c": (-40.0, 85.0),
    })
    spec = doc.requirements.spec.model_copy(update={"max_lpi_dbm": 0.0, "fixed_spur_sfdr_db": 60.0})
    doc = doc.model_copy(update={"chain": chain, "scenario": scenario})
    _, cascade, *_ = rf.evaluate_design_with_details(doc)
    lpi = rf.evaluate_lpi_audit(chain, freqs_rf_hz=freqs, temp_c=25.0)
    spurs = rf.analyze_spurs(chain, freqs, temp_c=25.0).model_copy(
        update={"fixed_spur_sfdr_db": np.full(freqs.shape, 80.0)}
    )
    scopes = {"MAX_LPI": (-40.0, 85.0), "FIXED_SPUR_SFDR": (-40.0, 85.0)}
    result = rf.evaluate_compliance(
        chain, freqs, spec=spec, cascade_result=cascade, lpi_result=lpi, spur_result=spurs,
        enabled_targets=set(scopes), target_temp_scopes_c=scopes,
    )
    for metric in scopes:
        row = result.row_by_metric(metric)
        assert row.status == rf.ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE
        assert row.limiting_temp_c == 25.0
        assert row.partial_temp_coverage

    result = rf.evaluate_compliance(
        chain, freqs, spec=spec, cascade_result=cascade, lpi_result=lpi,
        enabled_targets={"MAX_LPI"}, target_temp_scopes_c={"MAX_LPI": (85.0, 85.0)},
    )
    assert result.row_by_metric("MAX_LPI").status == rf.ComplianceStatus.UNEVALUATED_CONDITION_MISMATCH


def test_promoted_target_keeps_zero_degree_temperature_scope():
    session = WorkbenchSession()
    slot = session.open_preset(PRESET, evaluate=False)
    session.update_operating_temp(slot.slot_id, 0.0)
    session.promote_diagnostic_target(slot.slot_id, "GROUP_DELAY_RIPPLE")

    assert slot.doc.requirements.target_temp_scopes_c["GROUP_DELAY_RIPPLE"] == (0.0, 0.0)


def test_older_evaluation_of_same_revision_cannot_replace_new_result():
    session = WorkbenchSession()
    slot = session.open_preset(PRESET, evaluate=False)
    first = session.begin_evaluation(slot.slot_id)
    second = session.begin_evaluation(slot.slot_id)
    outcome = rf.evaluate_design_with_details(slot.doc, mode=slot.eval_mode)

    assert session.commit_evaluation(second, outcome)
    assert not session.commit_evaluation(first, None, error="Old run failed")
    assert slot.last_record is outcome[0]
    assert not slot.result_stale
    assert slot.last_error is None


def test_comparison_tracks_scenario_and_governing_targets_independently():
    session = WorkbenchSession()
    slot_a = session.open_preset(PRESET, evaluate=False)
    slot_b = session.open_preset("Direct-RF Mast-Head LNA (L/S-Band)", evaluate=False)
    session.compare.source_b = f"doc:{slot_b.slot_id}"
    session.update_operating_temp(slot_b.slot_id, 0.0)
    session.seed_common_scenario_from("b")

    scenario, targets = session.prepare_common_comparison(slot_a, slot_b)
    assert scenario.temp_c == 0.0
    assert targets == slot_a.doc.requirements
    comparison = session.run_comparison()
    assert comparison.common_scenario == scenario
    assert comparison.governing_targets == targets

    session.compare.governing_source = "b"
    session.update_operating_temp(slot_b.slot_id, 12.0)
    scenario, targets = session.prepare_common_comparison(slot_a, slot_b)
    assert scenario.temp_c == 12.0
    assert targets == slot_b.doc.requirements


def test_cli_compare_prints_unavailable_deltas_after_bandwidth_changes(tmp_path, capsys):
    session = WorkbenchSession()
    slot = session.open_preset(PRESET, evaluate=False)
    candidate_a = tmp_path / "a.corede.json"
    candidate_b = tmp_path / "b.corede.json"
    rf.save_design_document(slot.doc, candidate_a)
    scenario = slot.doc.scenario
    session.update_scenario_bw(slot.slot_id, rbw_hz=2e3, rtbw_hz=scenario.rtbw_hz, snr_min_db=scenario.snr_min_db)
    rf.save_design_document(slot.doc, candidate_b)

    assert cli_main([
        "compare", "--a", str(candidate_a), "--b", str(candidate_b), "--mode", "as_evaluated",
    ]) == 0
    assert "MDS: Delta unavailable" in capsys.readouterr().out


def test_comparison_pairs_exact_frequencies_and_keeps_fixed_grid_points():
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    freqs = [2e9, 2e9 + 0.0001, 2e9 + 1.0]
    stage = rf.LNA(id="lna", gain_db=15.0, nf_vs_freq_hz=list(zip(freqs, [2.0, 4.0, 5.0])))
    scenario = doc.scenario.model_copy(update={"grid_mode": "fixed", "freqs_hz": freqs})
    doc = doc.model_copy(update={"chain": rf.Chain(name="Narrow grid", stages=[stage]), "scenario": scenario})
    record = rf.evaluate_design(doc)
    common = rf.compare_common_scenario(doc, doc, common_scenario=scenario, governing_targets=doc.requirements)

    for comparison in (common, rf.compare_as_evaluated(record, record)):
        metric = comparison.metrics["NF_IEEE"]
        assert metric.common_freqs_hz == freqs
        assert metric.values_a == pytest.approx([2.0, 4.0, 5.0])
        assert metric.pointwise_deltas == [0.0, 0.0, 0.0]

    shifted_metric = record.metrics["NF_IEEE"].model_copy(update={"freqs_hz": [f + 0.2 for f in freqs]})
    shifted = record.model_copy(update={"metrics": {"NF_IEEE": shifted_metric}})
    assert not rf.compare_as_evaluated(record, shifted).metrics["NF_IEEE"].delta_available


def test_comparison_accepts_adc_stimulus_after_export_and_reload():
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    record = rf.evaluate_design(doc)
    reloaded = rf.load_evaluation_json(rf.export_evaluation_json(record))
    headroom = rf.compare_as_evaluated(record, reloaded).metrics["ADC_CLIPPING_HEADROOM"]
    assert headroom.delta_available
    assert headroom.pointwise_deltas == [0.0]


def test_comparison_reports_measured_limiting_corner_and_requires_matching_temperatures():
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    lna = rf.LNA(id="lna", gain_db=15.0, gain_tempco_db_per_c=0.1)
    scenario = doc.scenario.model_copy(update={
        "grid_mode": "fixed", "freqs_hz": [2e9, 2.2e9], "temp_corners_c": (-40.0, 80.0),
    })
    doc = doc.model_copy(update={"chain": rf.Chain(name="Temperature sweep", stages=[lna]), "scenario": scenario})
    record, cascade, *_ = rf.evaluate_design_with_details(doc)
    assert cascade.worst_corner_temp_c["G_T"][0] == -40.0
    gain = rf.compare_as_evaluated(record, record).metrics["G_T"]
    assert gain.limiting_temp_a_c == gain.limiting_temp_b_c == -40.0
    assert gain.delta_available

    cold_only = rf.evaluate_design(doc, scenario_override=scenario.model_copy(update={"temp_corners_c": (-40.0,)}))
    gain = rf.compare_as_evaluated(record, cold_only).metrics["G_T"]
    assert not gain.delta_available
    assert "Evaluated temperature mismatch" in gain.delta_unavailable_reason


def test_stage_diff_uses_canonical_common_scenario_cascade():
    doc_a = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    lna = rf.LNA(id="lna", gain_db=15.0, gain_tempco_db_per_c=-0.1)
    doc_a = doc_a.model_copy(update={"chain": rf.Chain(name="Temperature sweep", stages=[lna])})
    doc_b = rf.fork_design(doc_a)
    scenario = doc_a.scenario.model_copy(update={
        "grid_mode": "fixed", "freqs_hz": [2e9, 2.2e9], "temp_corners_c": (-40.0, 80.0),
        "rbw_hz": 5e3, "linearity_mode": "incoherent",
    })

    comparison, details_a, details_b, diff = rf.compare_common_scenario_with_details(
        doc_a, doc_b, common_scenario=scenario, governing_targets=doc_a.requirements,
    )

    assert comparison.stage_diff_available
    assert diff.result_a is details_a[1]
    assert diff.result_b is details_b[1]
    assert diff.result_a.evaluated_temp_corners_c == (-40.0, 80.0)
    assert diff.chain_a.rbw_hz == 5e3
    np.testing.assert_allclose(diff.result_a.g_t_tot_db, [9.5, 9.5])


def test_stage_diff_handles_forked_bank_branches_with_inline_sparams():
    freqs = np.array([2e9, 2.2e9])
    s = np.zeros((2, 2, 2), dtype=complex)
    s[:, 1, 0] = s[:, 0, 1] = 0.8
    filt = rf.Filter(id="filter", s_params=rf.InlineSParams(freqs_hz=freqs, s=s))
    branch = rf.FilterBranch(branch_id="band", f_low_hz=freqs[0], f_high_hz=freqs[-1], stages=[filt])
    bank = rf.SwitchedBank(id="bank", branches=[branch])
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    scenario = doc.scenario.model_copy(update={"grid_mode": "fixed", "freqs_hz": freqs.tolist()})
    doc = doc.model_copy(update={"chain": rf.Chain(name="Filter bank", stages=[bank]), "scenario": scenario})

    comparison = rf.compare_common_scenario(
        doc, rf.fork_design(doc), common_scenario=scenario, governing_targets=doc.requirements,
    )
    assert comparison.stage_diff_available
    assert comparison.stage_diff["modified_ids"] == []


def test_common_scenario_evaluates_the_same_evidence_it_exports(tmp_path, monkeypatch):
    external = tmp_path / "external.s2p"
    external.write_bytes(TOUCHSTONE.read_bytes())
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    lna = rf.LNA(id="lna", gain_db=15.0, s2p_path=external)
    doc = doc.model_copy(update={"chain": rf.Chain(name="External evidence", stages=[lna])})
    evaluate = comparison_module.evaluate_design_with_details

    def evaluate_then_remove_original(*args, **kwargs):
        outcome = evaluate(*args, **kwargs)
        external.unlink(missing_ok=True)
        return outcome

    monkeypatch.setattr(comparison_module, "evaluate_design_with_details", evaluate_then_remove_original)
    comparison, details_a, details_b, _ = rf.compare_common_scenario_with_details(
        doc, doc, common_scenario=doc.scenario, governing_targets=doc.requirements,
    )
    assert not external.exists()
    assert details_a[0].content_revision == comparison.content_revision_a
    assert details_b[0].content_revision == comparison.content_revision_b
    assert rf.replay_comparison(rf.export_comparison_json(comparison)).reconciled


def test_legacy_common_scenario_replays_original_evaluation_mode():
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    comparison = rf.compare_common_scenario(
        doc, doc, common_scenario=doc.scenario, governing_targets=doc.requirements, mode="legacy",
    )
    older = comparison.model_copy(update={
        "effective_conditions_a": {k: v for k, v in comparison.effective_conditions_a.items() if k != "evaluation_mode"},
        "effective_conditions_b": {k: v for k, v in comparison.effective_conditions_b.items() if k != "evaluation_mode"},
    })
    for recorded in (comparison, older):
        replay = rf.replay_comparison(rf.export_comparison_json(recorded))
        assert replay.reconciled
        assert replay.replayed_record.full_evaluation_id_a == comparison.full_evaluation_id_a
        assert replay.replayed_record.full_evaluation_id_b == comparison.full_evaluation_id_b

    altered = comparison.model_copy(update={"full_evaluation_id_a": "changed"})
    replay = rf.replay_comparison(altered)
    assert not replay.reconciled
    assert "Candidate A full evaluation ID mismatch." in replay.discrepancies


def test_strict_replay_detects_omitted_metrics_and_targets(tmp_path, capsys):
    doc = WorkbenchSession().open_preset(PRESET, evaluate=False).doc
    comparison = rf.compare_common_scenario(
        doc, doc, common_scenario=doc.scenario, governing_targets=doc.requirements,
    )
    assert comparison.metrics and comparison.target_rows_a
    altered = comparison.model_copy(update={"metrics": {}, "target_rows_a": []})
    artifact = tmp_path / "truncated.comparison.json"
    rf.export_comparison_json(altered, artifact)

    assert cli_main(["replay", str(artifact), "--strict"]) == 1
    output = capsys.readouterr().out
    assert "Metric 'MDS' missing from recorded comparison" in output
    assert "missing from recorded comparison" in next(line for line in output.splitlines() if "Target row A." in line)


def test_comparison_cannot_export_after_candidate_or_scenario_changes():
    session = WorkbenchSession()
    slot_a = session.open_preset(PRESET, evaluate=False)
    slot_b = session.open_preset("Direct-RF Mast-Head LNA (L/S-Band)", evaluate=False)
    session.compare.source_b = f"doc:{slot_b.slot_id}"
    original = session.run_comparison()
    assert not session.comparison_is_stale()

    session.compare.source_b = f"doc:{slot_a.slot_id}"
    assert session.comparison_is_stale()
    with pytest.raises(ValueError, match="current comparison before exporting"):
        session.export_active_comparison()
    with pytest.raises(ValueError, match="current comparison before recording"):
        session.set_decision_note("select_a", "The comparison is out of date.")

    session.compare.source_b = f"doc:{slot_b.slot_id}"
    session.compare.common_scenario = original.common_scenario.model_copy(update={"temp_c": 30.0})
    session.compare.common_scenario_customized = True
    assert session.comparison_is_stale()
    session.run_comparison()
    assert not session.comparison_is_stale()
    session.update_operating_temp(slot_b.slot_id, 40.0)
    assert session.comparison_is_stale()


def test_opening_discrepant_replay_preserves_recorded_comparison():
    session = WorkbenchSession()
    session.open_preset(PRESET, evaluate=False)
    original = session.run_comparison()
    altered = original.model_copy(update={"metrics": {}})
    opened = session.open_json_text(rf.export_comparison_json(altered))

    assert not opened["replay"].reconciled
    assert opened["replay"].replayed_record.metrics
    assert not session.comparison_is_stale()
    raw, _, _ = session.export_active_comparison()
    assert rf.load_comparison_json(raw).metrics == {}


def test_deleting_stage_removes_agc_references_and_saves_valid_design():
    session = WorkbenchSession()
    slot = session.open_preset(PRESET, evaluate=False)
    session.add_stage(slot.slot_id, "dsa")
    dsa_id = slot.doc.chain.stages[-1].id
    session.set_agc_states(
        slot.slot_id,
        [rf.AGCState(name="low", dsa_attenuations_db={dsa_id: 5.0}, bypassed_stage_ids=["lna1", dsa_id])],
    )
    session.delete_stage(slot.slot_id, dsa_id)
    raw, _, _ = session.save_slot_json(slot.slot_id)

    saved = rf.load_design_document(raw)
    assert saved.agc_states == [rf.AGCState(name="low", bypassed_stage_ids=["lna1"])]
    assert saved.sensitivity_state_name == saved.blocker_state_name == "low"
    assert session.undo(slot.slot_id)
    assert slot.doc.agc_states[0].dsa_attenuations_db == {dsa_id: 5.0}


def test_cli_rejects_non_object_sidecar_with_friendly_error(tmp_path, capsys):
    sidecar = tmp_path / "invalid.json"
    sidecar.write_text("[]", encoding="utf-8")

    assert cli_main(["eval", "--sidecar", str(sidecar)]) == 2
    assert "must be a JSON object" in capsys.readouterr().err


@pytest.mark.parametrize("conditions", [
    {"freqs_hz": 2e9},
    {"freqs_hz": [2e9, None]},
    {"temp_c": None},
    {"max_blocker_dbm": {}},
])
def test_cli_rejects_malformed_legacy_conditions(tmp_path, capsys, conditions):
    chain = WorkbenchSession().open_preset(PRESET, evaluate=False).doc.chain
    raw = rf.export_chain_sidecar_json(chain, eval_conditions=conditions)
    sidecar = tmp_path / "invalid.json"
    sidecar.write_text(raw, encoding="utf-8")
    assert cli_main(["eval", "--sidecar", str(sidecar)]) == 2
    assert "Error evaluating design" in capsys.readouterr().err


def test_open_plain_legacy_chain_in_workbench_and_cli(tmp_path):
    session = WorkbenchSession()
    chain = session.open_preset(PRESET, evaluate=False).doc.chain
    raw = json.dumps(chain.model_dump(mode="json"))
    sidecar = tmp_path / "plain.json"
    sidecar.write_text(raw, encoding="utf-8")

    assert session.open_json_text(raw)["kind"] == "legacy_sidecar"
    assert cli_main(["eval", "--sidecar", str(sidecar)]) == 0


def test_legacy_sidecar_preserves_distinct_cascade_and_blocker_powers():
    chain = WorkbenchSession().open_preset(PRESET, evaluate=False).doc.chain
    raw = rf.export_chain_sidecar_json(
        chain, eval_conditions={"p_avail_s_dbm": -42.0, "max_blocker_dbm": -21.0},
    )
    doc, _ = rf.import_legacy_chain_sidecar(raw)
    record = rf.evaluate_design(doc, mode="legacy")

    assert record.effective_conditions["p_avail_s_dbm"] == -42.0
    assert record.effective_conditions["max_blocker_dbm"] == -21.0


def test_import_s2p_help_shows_importer_arguments(capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["import-s2p", "--help"])

    assert exc.value.code == 0
    assert "--non-interactive" in capsys.readouterr().out


def test_directory_import_round_trips_all_touchstone_states(tmp_path, monkeypatch):
    source = tmp_path / "measurements"
    source.mkdir()
    active = source / "active.s2p"
    bypass = source / "bypass.S2P"
    active.write_bytes(TOUCHSTONE.read_bytes())
    bypass.write_bytes(b"! Bypass state\n" + TOUCHSTONE.read_bytes())
    output = tmp_path / "parts" / "lna.yaml"
    assert cli_main(["import-s2p", "--non-interactive", str(source), "--output", str(output)]) == 0

    monkeypatch.chdir(output.parent)
    expected = {"active": active, "bypass": bypass}
    assert rf.load_cots_yaml(output).state_s2p_paths == expected
    assert rf.load_part(output).state_s2p_paths == expected

    legacy = yaml.safe_load(output.read_text(encoding="utf-8"))
    legacy.pop("state_s2p_paths")
    legacy["state_s2p_map"] = {state: path.name for state, path in expected.items()}
    output.write_text(yaml.safe_dump(legacy), encoding="utf-8")
    assert rf.load_cots_yaml(output).state_s2p_paths == expected
    assert rf.load_part(output).state_s2p_paths == expected
