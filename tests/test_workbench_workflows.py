"""Regression tests for scope, evidence handoff and candidate decisions."""

from __future__ import annotations

import json
import re

import numpy as np

from corede.designs.presets.sub6_baseline import get_presets
from corede.engine import export_chain_sidecar_json, load_chain_sidecar_json, replace_stage, sweep_2d
from corede.engine.compare import sweep_point_findings
from corede.render import plot_level_ladder, plot_sweep_2d, render_chain_svg
from corede.render.report import generate_pdr_cdr_report
from corede.ui.app import WorkbenchState
from corede.ui.workspace import WorkspaceSidecar


def make_workbench() -> WorkbenchState:
    presets = get_presets()
    name = "Direct-RF Mast-Head LNA (L/S-Band)"
    chain, spec, freqs = presets[name]
    state = WorkbenchState(
        presets=presets, preset_name=name, chain=chain, baseline_chain=chain,
        spec=spec, freqs_hz=freqs, freq_idx=freqs.size // 2,
        baseline_preset_label=name,
    )
    state.recompute_hot_path()
    return state


def test_core_warning_and_proof_use_the_same_blocker_scenario() -> None:
    state = make_workbench()
    state.active_tab = "svg"
    first = state.scenario_id()
    assert "ADC_CLIPPING_EXCEEDED" not in {warning.code for warning in state.warnings}

    state.max_blocker_dbm = -26.0
    state.recompute_hot_path()
    assert state.adc_interface is not None
    assert state.adc_interface.clipping_margin_hard_db < 0
    assert "ADC_CLIPPING_EXCEEDED" in {warning.code for warning in state.warnings}
    assert state.scenario_id() != first

    report = generate_pdr_cdr_report(
        state.chain, state.freqs_hz, spec=state.spec, cascade_result=state.result,
        conservatism=state.conservatism, temp_c=state.effective_temp_c(),
        scenario_context=state.report_context(), max_blocker_dbm=state.max_blocker_dbm, ref_freq_idx=state.freq_idx,
    )
    assert re.search(r"Scenario ID: <code>([a-z0-9]+)", report)[1] == state.scenario_id()
    assert report.index("ADC_CLIPPING_EXCEEDED") < report.index("Requirements Compliance &amp; Monte Carlo Yield Matrix")
    assert "Die-Pin Mgn -3.0 dB" in report


def test_out_of_band_comparison_keeps_topology_and_suppresses_rf_in_evidence() -> None:
    state = make_workbench()
    name = "Direct-RF Shelter LNA (VHF 70-100 MHz)"
    state.baseline_chain, _, baseline_grid = state.presets[name]
    state.baseline_freq_span_hz = (float(baseline_grid[0]), float(baseline_grid[-1]))
    state.recompute_hot_path()
    assert state.diff_result is not None and state.table_data is not None and state.result is not None
    assert not state.diff_result.ref_freq_baseline_in_scope
    assert state.diff_result.stage_diffs
    assert all(not row.deltas for row in state.table_data.rows)
    ladder = plot_level_ladder(state.chain, state.result, freq_idx=state.freq_idx, diff_result=state.diff_result)
    assert all("Baseline A" not in trace.name for trace in ladder.data)
    svg = render_chain_svg(state.chain, state.result, freq_idx=state.freq_idx, diff_result=state.diff_result)
    assert "dNF=" not in svg
    sidecar = json.loads(export_chain_sidecar_json(state.chain, diff=state.diff_result))
    assert sidecar["diff_summary"]["rf_comparison_available"] is False
    assert set(sidecar["diff_summary"]["summary_deltas"]) == {"dc_power_w", "cost_usd"}


def test_workspace_round_trips_evaluation_requirements_draft_and_pinned_baseline() -> None:
    state = make_workbench()
    lna = next(stage for stage in state.chain.stages if stage.id == "lna1")
    state.chain = replace_stage(state.chain, lna.id, lna.model_copy(update={"gain_db": 26.0}))
    state.baseline_chain = state.chain
    state.baseline_preset_label = "Snapshot: gain review"
    state.chain = replace_stage(state.chain, lna.id, lna.model_copy(update={"gain_db": 21.0}))
    state.spec = state.spec.model_copy(update={"target_mds_dbm": -121.0})
    state.requirement_source = "receiver-requirements.json"
    state.freq_idx = 2
    state.max_blocker_dbm = -26.0
    state.active_tab = "ab"
    state.recompute_hot_path()

    chain, meta = load_chain_sidecar_json(state.workspace_json())
    restored = WorkbenchState.restore_workspace(
        state.presets, chain, WorkspaceSidecar.model_validate(meta["eval_conditions"]["workspace"]),
    )
    assert restored.evaluation_view() == state.evaluation_view()
    assert restored.baseline_preset_label == state.baseline_preset_label
    assert restored.baseline_chain == state.baseline_chain
    assert restored.chain == state.chain
    assert restored.max_blocker_dbm == state.max_blocker_dbm
    assert restored.active_tab == "ab"
    assert restored.scenario_id() == state.scenario_id()


def test_pareto_points_carry_both_settings_and_explain_the_same_feasibility_mask() -> None:
    state = make_workbench()
    state.ensure_domain("budget")
    result = sweep_2d(
        state.chain, ("lna1", "gain_db"), [10.0, 30.0], ("dsa1", "attenuation_db"), [0.0, 10.0],
        state.freqs_hz, spec=state.spec, budget=state.budget, max_blocker_dbm=state.max_blocker_dbm,
    )
    assert result.feasible_mask is not None
    for point in np.ndindex(result.feasible_mask.shape[:-1]):
        checks = sweep_point_findings(result, point, spec=state.spec, budget=state.budget)
        actual = [all(check.passed for check in checks if check.freq_hz == freq) for freq in state.freqs_hz]
        assert np.array_equal(actual, result.feasible_mask[point])

    fig = plot_sweep_2d(result, ref_freq_idx=state.freq_idx, working_values=(20.0, 4.0))
    frontier = next(trace for trace in fig.data if "Front" in trace.name)
    frequency_idx = state.freq_idx
    for nf, iip3, (gain, attenuation) in zip(frontier.x, frontier.y, frontier.customdata):
        ix = list(result.values_x).index(gain)
        iy = list(result.values_y).index(attenuation)
        assert nf == result.nf_ieee_db[ix, iy, frequency_idx]
        assert iip3 == result.iip3_dbm[ix, iy, frequency_idx]
    assert any(trace.name == "Working design" for trace in fig.data)
