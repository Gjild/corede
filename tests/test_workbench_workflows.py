"""Regression tests for scope, evidence handoff, and candidate decisions (WorkbenchSession)."""

from __future__ import annotations

import json
import re

import numpy as np

from corede.designs.presets.sub6_baseline import get_presets
from corede.engine import export_chain_sidecar_json, load_chain_sidecar_json, replace_stage, sweep_2d
from corede.engine.compare import sweep_point_findings
from corede.engine.document import import_legacy_workspace
from corede.render import plot_level_ladder, plot_sweep_2d, render_chain_svg
from corede.ui.session import OpenDesignSlot, WorkbenchSession


def make_workbench_slot() -> tuple[WorkbenchSession, OpenDesignSlot]:
    session = WorkbenchSession()
    slot = session.open_preset("Direct-RF Mast-Head LNA (L/S-Band)", evaluate=True)
    return session, slot


def test_core_warning_and_proof_use_the_same_blocker_scenario() -> None:
    session, slot = make_workbench_slot()
    assert slot.last_record is not None
    first_id = slot.last_record.full_short_id
    assert "ADC_CLIPPING_EXCEEDED" not in {w.code for w in slot.last_record.warnings}

    session.update_audit_settings(slot.slot_id, mc_trials=4)
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={"scenario": doc.scenario.model_copy(update={"max_blocker_dbm": -26.0, "p_avail_s_dbm": -26.0})}
        ),
    )
    assert session.evaluate_slot_sync(slot.slot_id) is True
    assert slot.last_adc_res is not None
    assert slot.last_adc_res.clipping_margin_hard_db < 0
    assert slot.last_record is not None
    assert "ADC_CLIPPING_EXCEEDED" in {w.code for w in slot.last_record.warnings}
    assert slot.last_record.full_short_id != first_id

    report, _ = session.build_slot_report_html(slot.slot_id, ensure_signoff=True)
    assert re.search(r"Full Eval ID: <code>([a-z0-9]+)", report)[1] == slot.last_record.full_short_id
    assert report.index("ADC_CLIPPING_EXCEEDED") < report.index("Requirements Compliance &amp; Monte Carlo Yield Matrix")
    assert "Die-Pin Mgn -3.0 dB" in report


def test_out_of_band_comparison_keeps_topology_and_suppresses_rf_in_evidence() -> None:
    from corede.engine import diff_chains
    from corede.render import build_stage_table

    session, slot = make_workbench_slot()
    presets = get_presets()
    vhf_chain, _, vhf_grid = presets["Direct-RF Shelter LNA (VHF 70-100 MHz)"]
    assert slot.last_cascade is not None and slot.last_resolved_chain is not None
    freqs = np.asarray(slot.last_record.evaluated_grid_hz, dtype=float)  # type: ignore[union-attr]
    diff = diff_chains(
        vhf_chain,
        slot.last_resolved_chain,
        freqs,
        ref_freq_idx=slot.freq_idx,
        max_blocker_dbm=float(slot.doc.scenario.max_blocker_dbm),
        baseline_supported_span_hz=(float(vhf_grid[0]), float(vhf_grid[-1])),
    )
    tbl = build_stage_table(
        slot.last_resolved_chain,
        slot.last_cascade,
        freq_idx=slot.freq_idx,
        max_blocker_dbm=float(slot.doc.scenario.max_blocker_dbm),
        diff_result=diff,
    )
    assert not diff.ref_freq_baseline_in_scope
    assert diff.common_freq_span_hz is None
    for metric in ("nf_ieee_db", "t_sys_k", "mds_rbw_dbm", "iip3_dbm", "sfdr3_thermal_db"):
        assert diff.summary_deltas[metric].improved is None
    assert diff.stage_diffs
    assert all(not row.deltas for row in tbl.rows)
    ladder = plot_level_ladder(slot.last_resolved_chain, slot.last_cascade, freq_idx=slot.freq_idx, diff_result=diff)
    assert all("Baseline A" not in trace.name for trace in ladder.data)
    svg = render_chain_svg(slot.last_resolved_chain, slot.last_cascade, freq_idx=slot.freq_idx, diff_result=diff)
    assert "dNF=" not in svg
    sidecar = json.loads(export_chain_sidecar_json(slot.last_resolved_chain, diff=diff))
    assert sidecar["diff_summary"]["rf_comparison_available"] is False
    assert set(sidecar["diff_summary"]["summary_deltas"]) == {"dc_power_w", "cost_usd"}


def test_workspace_round_trips_evaluation_requirements_draft_and_pinned_baseline() -> None:
    session, slot = make_workbench_slot()
    lna = next(stage for stage in slot.doc.chain.stages if stage.id == "lna1")
    session.update_doc(
        slot.slot_id,
        lambda doc: doc.model_copy(
            update={
                "chain": replace_stage(doc.chain, lna.id, lna.model_copy(update={"gain_db": 21.0})),
                "requirements": doc.requirements.model_copy(
                    update={"spec": doc.requirements.spec.model_copy(update={"target_mds_dbm": -121.0})}
                ),
                "scenario": doc.scenario.model_copy(update={"max_blocker_dbm": -26.0, "p_avail_s_dbm": -26.0}),
                "reference_view": doc.reference_view.model_copy(update={"freq_idx": 2, "active_tab": "optimize"}),
            }
        ),
    )
    session.evaluate_slot_sync(slot.slot_id)
    assert slot.last_record is not None

    raw_json, fname, _ = session.save_slot_json(slot.slot_id)
    fresh = WorkbenchSession()
    opened = fresh.open_json_text(raw_json, filename=fname)
    restored: OpenDesignSlot = opened["slot"]
    assert restored.doc.chain == slot.doc.chain
    assert restored.doc.requirements == slot.doc.requirements
    assert restored.doc.scenario.max_blocker_dbm == slot.doc.scenario.max_blocker_dbm
    assert restored.doc.reference_view.freq_idx == 2
    assert restored.doc.reference_view.active_tab == "optimize"
    assert restored.last_record is not None
    assert restored.last_record.full_evaluation_id == slot.last_record.full_evaluation_id

    # Legacy workspace sidecar conversion also preserves active, baseline, and drafts
    from pathlib import Path

    conv = import_legacy_workspace(Path("tests/historical_artifacts/workbench-mission-evidence/coherence-workspace.json"))
    ws_slots = fresh.open_legacy_workspace_conversion(conv, load_baseline=True, load_drafts=True)
    assert len(ws_slots) >= 2
    assert ws_slots[0].doc.lineage_id == ws_slots[1].doc.lineage_id


def test_pareto_points_carry_both_settings_and_explain_the_same_feasibility_mask() -> None:
    session, slot = make_workbench_slot()
    caches = session.ensure_domain(slot.slot_id, "budget")
    assert caches.budget is not None and slot.last_record is not None
    freqs = np.asarray(slot.last_record.evaluated_grid_hz, dtype=float)
    result = sweep_2d(
        slot.doc.chain,
        ("lna1", "gain_db"),
        [10.0, 30.0],
        ("dsa1", "attenuation_db"),
        [0.0, 10.0],
        freqs,
        spec=slot.doc.requirements.spec,
        budget=caches.budget,
        max_blocker_dbm=float(slot.doc.scenario.max_blocker_dbm),
    )
    assert result.feasible_mask is not None
    for point in np.ndindex(result.feasible_mask.shape[:-1]):
        checks = sweep_point_findings(result, point, spec=slot.doc.requirements.spec, budget=caches.budget)
        actual = [all(check.passed for check in checks if check.freq_hz == freq) for freq in freqs]
        assert np.array_equal(actual, result.feasible_mask[point])

    fig = plot_sweep_2d(result, ref_freq_idx=slot.freq_idx, working_values=(20.0, 4.0))
    frontier = next(trace for trace in fig.data if "Front" in trace.name)
    frequency_idx = slot.freq_idx
    for nf, iip3, (gain, attenuation) in zip(frontier.x, frontier.y, frontier.customdata):
        ix = list(result.values_x).index(gain)
        iy = list(result.values_y).index(attenuation)
        assert nf == result.nf_ieee_db[ix, iy, frequency_idx]
        assert iip3 == result.iip3_dbm[ix, iy, frequency_idx]
    assert any(trace.name == "Working design" for trace in fig.data)
