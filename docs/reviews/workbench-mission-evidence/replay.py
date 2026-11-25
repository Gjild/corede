"""Replay the numerical cases in the workbench mission review from the repository root."""

from pathlib import Path

import numpy as np

from corede import engine as rf
from corede.designs.presets.sub6_baseline import get_presets
from corede.engine.compare import sweep_point_findings
from corede.engine.parts import load_part
from corede.tools.import_s2p import build_cots_node_from_s2p, inspect_s2p
from corede.ui.app import WorkbenchState
from corede.ui.workspace import WorkspaceSidecar

EVIDENCE = Path(__file__).parent
PARTS = Path("src/corede/parts")
PRESET = "Direct-RF Mast-Head LNA (L/S-Band)"


def evidence_rows(chain, grid, spec):
    cascade = rf.evaluate_cascade(chain, grid, temp_c=25, p_avail_s_dbm=-30)
    compliance = rf.evaluate_compliance(chain, grid, spec=spec, cascade_result=cascade)
    return {
        row.metric: (
            round(row.nominal_value, 3) if row.nominal_value is not None else None,
            row.limit,
            row.status.value,
            row.evidence_status,
        )
        for row in compliance.rows
        if row.metric in {"MDS", "SFDR3"}
    }


def main():
    presets = get_presets()
    original, preset_spec, preset_grid = presets[PRESET]
    grid = np.linspace(2.1e9, 2.3e9, 9)
    spec = rf.RequirementSpec.model_validate_json((EVIDENCE / "lab-requirements.json").read_text())
    spec = spec.model_copy(update={"temp_min_c": 25, "temp_max_c": 25})
    chain = original.model_copy(update={"rbw_hz": spec.rbw_hz, "rtbw_hz": spec.rtbw_hz})

    delta = rf.diff_chains(original, chain, grid).summary_deltas["mds_rbw_dbm"]
    np.testing.assert_allclose(delta.delta, 10 * np.log10(2))
    print("Identical topology at 1 and 2 kHz RBW", delta.value_a, delta.value_b, delta.delta)
    print("Unaligned requirement", evidence_rows(original, grid, spec))

    estimated = next(stage for stage in chain.stages if stage.id == "lna1")
    scalars = {
        "nf_db": 1.4, "iip3_dbm": 13.0, "iip2_dbm": 45.0,
        "p1db_dbm": 2.0, "p_max_cw_dbm": 18.0, "dc_power_w": 0.55,
    }
    datasheet = estimated.model_copy(update={"fidelity": rf.Fidelity.DATASHEET, "gain_db": 17.0, **scalars})
    inspection = inspect_s2p(PARTS / "cots/lna_wb_2_18g.s2p", is_passive=False)
    touchstone = build_cots_node_from_s2p(inspection, node_id="lna1", **scalars)
    evb = load_part(PARTS / "cots/lna_wb_2_18g.yaml", PARTS / "evb/lna_wb_2_18g_evb.yaml")
    evb = evb.model_copy(update={"id": "lna1"})
    for label, stage in (("Estimate", estimated), ("Datasheet", datasheet), ("Touchstone", touchstone), ("EVB", evb)):
        print(label, evidence_rows(rf.replace_stage(chain, "lna1", stage), grid, spec))

    tight = spec.model_copy(update={"target_mds_dbm": -130.0})
    print("EVB tighter requirement", evidence_rows(rf.replace_stage(chain, "lna1", evb), grid, tight))
    for stage, edge in ((touchstone, 1e9), (evb, 2e9)):
        edge_grid = edge + np.array([-50e6, 0, 50e6])
        edge_spec = tight.model_copy(update={"f_min_hz": edge_grid[0], "f_max_hz": edge_grid[-1]})
        print(stage.fidelity, "coverage edge",
              evidence_rows(rf.replace_stage(chain, "lna1", stage), edge_grid, edge_spec))

    known = build_cots_node_from_s2p(inspection, node_id="lna1", **{**scalars, "iip3_dbm": 12.0})
    omitted = build_cots_node_from_s2p(
        inspection, node_id="lna1", **{**scalars, "iip3_dbm": None},
    )
    sfdr_spec = spec.model_copy(update={"sfdr3_db": 103.0})
    for stage in (known, omitted):
        print("IIP3 input", stage.iip3_dbm,
              evidence_rows(rf.replace_stage(chain, "lna1", stage), grid, sfdr_spec))

    working = rf.replace_stage(original, "lna1", estimated.model_copy(update={"gain_db": 25}))
    stages = list(working.stages)
    preselector = stages.pop(next(i for i, stage in enumerate(stages) if stage.id == "bpf1"))
    stages.insert(next(i for i, stage in enumerate(stages) if stage.id == "lna1"), preselector)
    working = working.model_copy(update={"stages": stages})
    state = WorkbenchState(presets=presets, preset_name=PRESET, chain=working, baseline_chain=original,
                           spec=preset_spec, freqs_hz=preset_grid, freq_idx=5, baseline_preset_label=PRESET)
    state.recompute_hot_path()
    state.ensure_domain("budget")
    sweep = rf.sweep_2d(working, ("lna1", "gain_db"), np.linspace(10, 30, 11),
                        ("dsa1", "attenuation_db"), np.linspace(0, 20, 7), preset_grid, spec=preset_spec,
                        budget=state.budget, max_blocker_dbm=-30, conservatism=state.conservatism,
                        linearity_mode=state.conservatism.linearity_mode)
    mask = sweep.feasible_mask
    print("Sweep feasible counts", np.count_nonzero(mask[..., 5]), np.count_nonzero(np.all(mask, axis=-1)))
    print("Point with 10 dB gain and 6.67 dB attenuation",
          [(point.freq_hz / 1e6, point.name) for point in
           sweep_point_findings(sweep, (0, 2), spec=preset_spec, budget=state.budget) if not point.passed])

    pad = rf.GenericDSA("test_pad", attenuation_db=3, min_loss_db=0, vswr=1)
    passive = rf.evaluate_cascade(rf.Chain(stages=[pad]), grid, temp_c=16.85)
    np.testing.assert_allclose(passive.g_t_tot_db, -3, atol=1e-9)
    np.testing.assert_allclose(passive.nf_ieee_db, 3, atol=1e-9)
    print("Matched 3 dB pad at 290 K", passive.g_t_tot_db[0], passive.nf_ieee_db[0])

    array = rf.ChannelArray(id="lab", base_chain=chain, n_antennas=2, n_channels=2,
                            per_channel_rf_delay_s=[0, 2e-9])
    delay_result = rf.evaluate_coherence(array, grid, temp_c=25)
    np.testing.assert_allclose(delay_result.rf_coax_slope_phase_deg, 3.6)
    print("2 ns delay, 10 MHz RTBW, phase excursion at band edge", delay_result.rf_coax_slope_phase_deg[0])

    pad = rf.GenericDSA("test_pad", attenuation_db=10, min_loss_db=0, vswr=1)
    lossy = rf.insert_stage(chain, chain.stages[0].id, pad)
    delta_gain = rf.evaluate_cascade(lossy, grid, temp_c=25).g_t_tot_db
    delta_gain -= rf.evaluate_cascade(chain, grid, temp_c=25).g_t_tot_db
    matched_array = array.model_copy(update={"per_channel_rf_delay_s": [0, 0], "channel_chains": [chain, chain]})
    unequal_array = matched_array.model_copy(update={"channel_chains": [chain, lossy]})
    matched = rf.evaluate_coherence(matched_array, grid, temp_c=25)
    unequal = rf.evaluate_coherence(unequal_array, grid, temp_c=25)
    print("Changed channel gain range", float(delta_gain.min()), float(delta_gain.max()))
    print("AOA delta and identities", np.max(np.abs(unequal.aoa_total_rms_deg - matched.aoa_total_rms_deg)),
          matched.eval_identity.short_id, unequal.eval_identity.short_id)

    saved, meta = rf.load_chain_sidecar_json(EVIDENCE / "coherence-workspace.json")
    snapshot = WorkspaceSidecar.model_validate(meta["eval_conditions"]["workspace"])
    restored = WorkbenchState.restore_workspace(presets, saved, snapshot)
    restored.ensure_domain("coherence")
    restored.ensure_domain("reva")
    result = restored.result
    skew = restored.coherence_result.clock_skew_phase_deg
    np.testing.assert_allclose(skew, restored.freqs_hz * 360 * 20e-12)
    print("Saved and restored scenario", meta["eval_conditions"]["scenario_id"], restored.scenario_id())
    print("Restored blocker, skew, IIP3 and compliance", restored.max_blocker_dbm,
          skew[[0, -1]].tolist(), round(float(np.nanmin(result.iip3_dbm)), 2),
          restored.compliance_result.overall_status.value)


if __name__ == "__main__":
    main()
