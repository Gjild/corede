"""Independent controls for the physics, evidence and replay review findings."""

from __future__ import annotations

import math

import numpy as np
import pytest
import skrf
from scipy.integrate import quad

from corede import engine as rf
from corede.engine.cascade import dbm_to_w
from corede.ui.session import WorkbenchSession
from corede.ui.workspace_io import WorkspaceDirManager
from tests.test_suite_adapter_and_eval import _stamp_power, _suite_for_power


def _doc(chain: rf.Chain, lo: float, hi: float) -> rf.DesignDocument:
    return rf.DesignDocument(
        chain=chain,
        requirements=rf.DesignRequirements(spec=rf.RequirementSpec(
            f_min_hz=lo, f_max_hz=hi, rbw_hz=chain.rbw_hz, rtbw_hz=chain.rtbw_hz,
        )),
        scenario=rf.EvaluationScenario(f_min_hz=lo, f_max_hz=hi, rtbw_hz=chain.rtbw_hz, n_points=5),
    )


def _suite(chain: rf.Chain, freqs: list[float], *, admit_estimated: bool = True) -> rf.SystemSuite:
    base = _suite_for_power([], max_power_w=50.0)
    lo, hi = min(freqs), max(freqs)
    service = rf.Service(
        service_id="scan", label="Scan", case_id="c1", required_plane_id="p1",
        required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=lo, f_max_hz=hi)],
        sample_grid=rf.SampleGridSpec(explicit_freqs_hz=freqs),
        rbw_hz=1e3, rtbw_hz=20e6, ref_snr_db=10.0, linearity_mode="coherent",
        source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
    )
    targets = [
        rf.SampledTargetRequirement(
            requirement_id=metric, label=metric, service_id="scan", metric=metric, limit=limit,
            admit_estimated=admit_estimated,
        )
        for metric, limit in (("MDS", -100.0), ("SFDR3", 95.0))
    ]
    cfg = base.configurations[0].model_copy(update={"interface_availability": {"in": "available"}})
    suite = base.model_copy(update={
        "brief": base.brief.model_copy(update={
            "services": [service], "requirements": [*base.brief.requirements, *targets],
        }),
        "designs": [base.designs[0].model_copy(update={"design": _doc(chain, lo, hi)})],
        "interfaces": [rf.SystemInterface(
            interface_id="in", label="Input", target_instance_id="i_a",
            direct_plane_correspondence={"p1": "p1"},
        )],
        "configurations": [cfg],
        "allocations": [rf.Allocation(
            allocation_id="main", service_id="scan", instance_id="i_a", interface_id="in",
            eligible_intervals_hz=service.required_intervals_hz, priority=1,
        )],
    })
    power = _stamp_power(suite, rf.ChassisPowerEntry(
        entry_id="42W", scope_kind="whole_boundary", boundary_id="cb1",
        covered_owner_ids=["i_a", "i_b", "res_1"], config_id="cfg1", condition_ids=["d1"],
        bound_kind="upper", power_w=42.0, origin="measured", source_ref="Bench power control",
    ))
    return suite.model_copy(update={"verification_inputs": rf.VerificationInputs(chassis_power_entries=[power])})


def test_suite_uses_stage_local_iip3_coverage() -> None:
    chain = rf.Chain(stages=[
        rf.Mixer(id="mix", lo_freq_hz=0.2e9, r_irm_db=60.0),
        rf.LNA(id="if_amp", iip3_vs_freq_hz=[(6e9, 25.0), (8e9, 25.0)]),
    ])
    result = rf.evaluate_suite(_suite(chain, [6.05e9, 8.05e9]))
    trace = next(t for t in result.sample_traces if t.requirement_id == "SFDR3")
    points = {p.freq_hz: p for p in trace.points}
    assert points[6.05e9].status == "open_extrapolated"
    assert points[8.05e9].status == "admissible"


def test_invalid_plan_keeps_valid_samples_and_independent_power() -> None:
    chain = rf.Chain(stages=[rf.Mixer(id="mix", lo_freq_hz=1e9, r_irm_db=40.0)])
    result = rf.evaluate_suite(_suite(chain, [0.9e9, 1.1e9]))
    trace = next(t for t in result.sample_traces if t.requirement_id == "MDS")
    points = {p.freq_hz: p for p in trace.points}
    assert points[0.9e9].status == "invalid"
    assert points[1.1e9].status == "admissible"
    assert result.power_summaries[0].upper_bound_w == 42.0
    assert result.power_summaries[0].status == rf.ComplianceStatus.PASS


def test_trade_admission_and_strict_replay_field_presence(tmp_path) -> None:
    chain = rf.Chain(stages=[rf.LNA(id="a", gain_db=15.0, nf_db=1.5)])
    excluded = _suite(chain, [1.1e9, 1.2e9], admit_estimated=False)
    comparison = rf.compare_suites(excluded, rf.fork_system_suite(excluded))
    pairs = [point for row in comparison.sampled_comparisons for point in row.paired_points]
    assert pairs and all(not p.available and p.delta_b_minus_a is None for p in pairs)
    assert all("Estimated inputs excluded" in p.unavailable_reason for p in pairs)
    a = _suite(chain, [1.1e9, 1.2e9])
    b = rf.fork_system_suite(a)
    comparison = rf.compare_suites(a, b)
    bundle = rf.create_suite_replay_bundle(comparison, a, b)
    assert rf.replay_suite_bundle(bundle).reconciled
    omitted = bundle.model_copy(update={"expected_comparison": comparison.model_copy(update={"sampled_comparisons": []})})
    assert any("comparison keys" in d for d in rf.replay_suite_bundle(omitted).discrepancies)
    row = comparison.sampled_comparisons[0]
    assert row.paired_points[0].available
    missing_delta = row.paired_points[0].model_copy(update={"delta_b_minus_a": None})
    bad_row = row.model_copy(update={"paired_points": [missing_delta, *row.paired_points[1:]]})
    bad = comparison.model_copy(update={"sampled_comparisons": [bad_row, *comparison.sampled_comparisons[1:]]})
    tampered = bundle.model_copy(update={"expected_comparison": bad})
    assert any("delta_b_minus_a availability" in d for d in rf.replay_suite_bundle(tampered).discrepancies)
    from corede import cli
    path = tmp_path / "tampered.suite-replay.json"
    rf.export_suite_replay_json(tampered, path)
    assert cli.main(["replay", str(path), "--strict"]) != 0


def test_standalone_workspace_focus_and_revision_guard(tmp_path) -> None:
    workspace = WorkspaceDirManager(tmp_path)
    doc = _doc(rf.Chain(stages=[rf.LNA(id="a")]), 1e9, 1.1e9)
    saved, _ = rf.serialize_design_document(doc)
    path = workspace.atomic_write_text("receiver.corede.json", saved)
    session = WorkbenchSession()
    prepared = session.prepare_open_json_payload(saved, filename=path.name)
    one = session.commit_prepared_open(prepared, ws_rel_path=path.name)["slot"]
    two = session.commit_prepared_open(prepared, ws_rel_path=path.name)
    assert two["already_open"] and two["slot"].slot_id == one.slot_id
    assert len(session.slots) == 1
    session.update_doc(one.slot_id, lambda d: d.model_copy(update={"name": "local edit"}))
    session.save_slot_to_workspace(one.slot_id, workspace)
    assert rf.load_design_document(path).name == "local edit"
    external, _ = rf.serialize_design_document(doc.model_copy(update={"name": "external edit"}))
    workspace.atomic_write_text(path.name, external)
    session.update_stage_fields(one.slot_id, "a", {"gain_db": 22.0})
    with pytest.raises(FileExistsError, match="changed since"):
        session.save_slot_to_workspace(one.slot_id, workspace)
    assert path.read_text() == external and session.slots[one.slot_id].is_dirty
    renamed, _ = session.save_slot_to_workspace(one.slot_id, workspace, filename="receiver-copy.corede.json")
    assert rf.load_design_document(renamed).chain.stages[0].gain_db == 22.0


def _adc(order: int = 1) -> rf.ADC:
    return rf.ADC(id="adc", z_in_diff_ohm=50.0, v_fs_pp_v=1.0, fs_hz=1e9, f_adc_bw_hz=1e9, bw_order=order)


def test_adc_clipping_image_beyond_bandwidth_and_broadband_edges() -> None:
    freqs = np.array([1.1e9])
    receiver = rf.Chain(stages=[rf.Mixer(
        id="mix", lo_freq_hz=1e9, conversion_gain_db=-6.0, lo_drive_nom_dbm=25.0, p1db_dbm=25.0,
    )], adc=_adc())
    for tone in (0.9e9, 1.1e9):
        checked = rf.evaluate_adc_interface(receiver, freqs, cw_blockers=[(tone, 13.0)])
        assert checked.headroom_available and checked.clipping_margin_hard_db < -2.9
    direct = rf.Chain(adc=_adc())
    quiet = rf.evaluate_adc_interface(direct, np.array([300e6]))
    expected_rms = math.sqrt(50 * rf.K_BOLTZMANN * rf.T0_K * 1e9 * math.pi / 2.0)
    assert quiet.v_rms_noise_v == pytest.approx(expected_rms, rel=1e-3)
    for tone in (1.499e9, 1.501e9, 2e9):
        checked = rf.evaluate_adc_interface(direct, np.array([300e6]), cw_blockers=[(tone, 15.0)])
        expected_peak = math.sqrt(100 * float(dbm_to_w(15)) / (1.0 + (tone / 1e9)**2))
        assert checked.v_pk_hard_v - quiet.v_pk_hard_v == pytest.approx(expected_peak)
        assert checked.clipping_margin_hard_db < 0
    hot = receiver.model_copy(update={
        "antenna": rf.Antenna(id="hot", t_ant_mode="custom", t_ant_k=1e8), "rtbw_hz": 100e3,
    })
    coarse = rf.evaluate_adc_interface(hot, freqs, n_if_grid=128)
    fine = rf.evaluate_adc_interface(hot, freqs, n_if_grid=4096)
    assert coarse.v_rms_noise_v == pytest.approx(fine.v_rms_noise_v, rel=5e-4)
    assert coarse.v_rms_noise_v > 55e-6
    a = rf.evaluate_adc_interface(receiver, freqs, barrage_psd_dbm_hz=-120)
    mixer = receiver.stages[0].model_copy(update={"conversion_gain_db": -36.0})
    b = rf.evaluate_adc_interface(receiver.model_copy(update={"stages": [mixer]}), freqs, barrage_psd_dbm_hz=-120)
    assert 20 * math.log10(a.v_rms_barrage_v / b.v_rms_barrage_v) == pytest.approx(30.0)


def test_noise_reference_active_bank_and_exact_stopband() -> None:
    f = np.array([1e9])
    s = np.array([[[0.08, .001], [2.0, .05]]], dtype=complex)
    network = skrf.Network(f=f, f_unit="hz", s=s, z0=50.0)
    for z0 in (50.0, 100.0):
        same_device = network.copy()
        same_device.renormalize(z0)
        inline = rf.InlineSParams(
            freqs_hz=f, s=same_device.s, z0_ohm=z0, f_min_db=np.array([1.0]),
            gamma_opt=np.array([(50 - z0) / (50 + z0)]), rn_ohm=np.array([20.0]),
        )
        result = rf.evaluate_cascade(rf.Chain(stages=[rf.LNA(id="lna", s_params=inline)]), f)
        assert result.nf_ieee_db[0] == pytest.approx(1.0, abs=1e-11)
    amp = rf.LNA(id="lna", gain_db=20.0, nf_db=2.0)
    bank = rf.SwitchedBank(id="bank", switch_loss_db=0.0, switch_vswr=1.0, branches=[
        rf.FilterBranch(branch_id="path", f_low_hz=0.5e9, f_high_hz=1.5e9, stages=[amp]),
    ])
    active = rf.evaluate_cascade(rf.Chain(stages=[bank]), f)
    assert active.g_t_tot_db[0] == pytest.approx(20.0, abs=1e-10)
    assert active.nf_ieee_db[0] == pytest.approx(2.0, abs=1e-10)

    stop = rf.DSA(id="stop", t_phys_k=290.0, s_params=rf.InlineSParams(
        freqs_hz=np.array([1e6, 1e12]), s=np.zeros((2, 2, 2), complex),
    ))
    headroom = rf.evaluate_adc_interface(rf.Chain(stages=[stop], adc=_adc()), f)
    assert headroom.headroom_available
    assert headroom.v_rms_noise_v == pytest.approx(math.sqrt(50 * rf.K_BOLTZMANN * 290 * 1e9 * math.pi / 2), rel=1e-3)


def test_group_delay_cosite_coherence_and_detection_controls() -> None:
    line = rf.CoaxCable("coax", length_m=20e-9 * 299792458 * .82, velocity_factor=.82)
    for grid in (np.array([1e9]), np.linspace(1e9, 1.4e9, 11)):
        np.testing.assert_allclose(rf.evaluate_linear_segment([line], grid).group_delay_s, 20e-9, atol=1e-15)
    lo = rf.LO(id="lo", freq_hz=1e9, pn_table_dbc_hz=[(1.0, -100), (20e6, -100)])
    array = rf.ChannelArray(id="array", base_chain=rf.Chain(antenna=rf.Antenna(id="ant")), n_channels=2,
        n_antennas=2, per_channel_rf_delay_s=[0.0, 30e-9], emitter_pn_dbc_hz=lo.pn_table_dbc_hz)
    expected = math.degrees(math.sqrt(quad(lambda f: 4e-10 * (1 - math.cos(2 * math.pi * f * 30e-9)), 100, 10e6)[0]))
    actual = rf.evaluate_coherence(array, np.array([1e9])).emitter_decorr_phase_deg[0]
    assert actual == pytest.approx(expected, rel=1e-10)
    bar = rf.WidebandBarrageBlocker(id="b1", f_low_hz=1.12e9, f_high_hz=1.13e9, tx_psd_dbm_hz=-80)
    chain = rf.Chain(stages=[rf.Mixer(id="mix", lo_freq_hz=1e9, r_irm_db=90, lo_source=lo)])
    prof = rf.BlockerProfile(cosite_coupling_db=0, barrage_blockers=[bar])
    dbl = prof.model_copy(update={"barrage_blockers": [bar, bar.model_copy(update={"id": "b2"})]})
    one, two = (rf.evaluate_reciprocal_mixing(chain, p, np.array([1.1e9])).p_recip_rbw_dbm[0] for p in (prof, dbl))
    assert two - one == pytest.approx(10 * math.log10(2))
    with pytest.raises(ValueError, match="pfa < pd"):
        rf.compute_pulsed_elint_sensitivity(290, 100e-9, pd=0.001, pfa=0.01)
    assert math.isfinite(rf.compute_pulsed_elint_sensitivity(290, 100e-9, pd=0.75, pfa=0.01).snr_required_db)


def _table(db: float, local_rf_hz: float, *, ref: float = -10.0) -> rf.MixerSpurTable:
    rows = rf.parse_mixer_spur_csv(
        f"rf_order,lo_order,sign,suppression_db,rf_hz\n1,2,difference,{db},{local_rf_hz}\n2,2,difference,,\n"
    )
    return rf.MixerSpurTable(
        source_ref=f"Bench bound {db:g} dB", origin="evb_measured", basis="lower_bound",
        rf_power_span_dbm=(-30, -10), reference_rf_dbm=ref,
        lo_drive_span_dbm=(13, 13), temp_span_c=(25, 25), rows=rows,
    )


def test_spur_tables_round_trip_and_both_mixers_use_evidence() -> None:
    m1 = rf.Mixer(id="m1", lo_freq_hz=1e9, conversion_gain_db=0.0, p1db_dbm=25,
        spur_table_dbc={(2, 2): 56.0}, spur_tables=[_table(42.0, 2.5e9)])
    m2 = rf.Mixer(id="m2", lo_freq_hz=1e9, p1db_dbm=25, spur_tables=[_table(72.0, 1.5e9)])
    chain = rf.Chain(stages=[m1, m2], rtbw_hz=2e6)
    f = np.array([2.5e9])
    doc = _doc(chain, f[0] - 100e3, f[0] + 100e3)
    text, _ = rf.serialize_design_document(doc)
    restored = rf.load_design_document(text)
    assert restored.chain.stages[0].spur_table_dbc == {(2, 2): 56.0}
    assert restored.chain.stages[0].spur_tables == m1.spur_tables
    assert restored.content_revision == doc.content_revision
    for db in (72.0, 42.0):
        chain = chain.model_copy(update={"stages": [m1, m2.model_copy(update={"spur_tables": [_table(db, 1.5e9)]})]})
        result = rf.analyze_spurs(chain, f, p_rf_dbm=-10.0, max_order=3, temp_c=25.0)
        by_origin = {p.source_id: p for p in result.in_band_spurs if p.product_sign == "difference"}
        assert set(by_origin) == {"m1", "m2"}
        assert by_origin["m1"].rejection_dbc == pytest.approx(42.0)
        assert by_origin["m2"].rejection_dbc == pytest.approx(db)
        assert not by_origin["m2"].estimated_table
        expected_bound = -20 * math.log10(10**(-42/20) + 10**(-db/20))
        assert result.mixer_spur_bound_db[0] == pytest.approx(expected_bound)


def test_folded_spur_and_missing_row_admission() -> None:
    mixer = rf.Mixer(id="m", lo_freq_hz=1e9, p1db_dbm=25,
        spur_tables=[_table(60.0, 1.1e9).model_copy(update={"rows": [
            rf.MixerSpurRow(rf_order=2, lo_order=2, sign="difference", suppression_db=60,
                           rf_span_hz=(1.1e9, 1.1e9)),
        ]})])
    adc = _adc().model_copy(update={"fs_hz": 300e6})
    chain = rf.Chain(stages=[mixer], adc=adc, rtbw_hz=1e6)
    result = rf.analyze_spurs(chain, np.array([1.1e9]), p_rf_dbm=-10.0, max_order=4, temp_c=25.0)
    product = next(p for p in result.in_band_spurs if (p.m_order, p.n_order, p.product_sign) == (2, 2, "difference"))
    assert product.spur_if_freq_hz == pytest.approx(200e6)
    assert product.spur_folded_hz == pytest.approx(100e6)
    assert not product.estimated_table
    assert any(p.estimated_table for p in result.in_band_spurs)
    assert np.isnan(result.mixer_spur_bound_db[0])

    measured_adc = adc.model_copy(update={"s1p_params": rf.InlineS1P(
        freqs_hz=np.array([90e6, 110e6]), gamma=np.array([0j, 0j]),
    )})
    checked = rf.analyze_spurs(chain.model_copy(update={"adc": measured_adc}), np.array([1.1e9]),
                               p_rf_dbm=-10.0, max_order=4, temp_c=25.0)
    out_of_scope = next(p for p in checked.in_band_spurs if (p.m_order, p.n_order, p.product_sign) == (2, 2, "difference"))
    assert out_of_scope.lower_bound_dbc is None
    assert out_of_scope.evidence_reason == "Propagation evidence unavailable."
    assert any(w.stage_id == adc.id and w.code == "OOB_SPARAM_EXTRAPOLATED" for w in checked.warnings)


def test_spur_half_if_uses_characterized_local_input() -> None:
    half_if = rf.MixerSpurRow(
        rf_order=2, lo_order=2, sign="difference", suppression_db=71,
        rf_span_hz=(1.25e9, 1.25e9), lo_span_hz=(1e9, 1e9), output_span_hz=(500e6, 500e6),
    )
    mixer = rf.Mixer(id="m", lo_freq_hz=1e9, spur_table_dbc={(2, 2): 53.0},
                     spur_tables=[_table(0.0, 1.25e9).model_copy(update={"rows": [half_if]})])
    result = rf.analyze_spurs(rf.Chain(stages=[mixer]), np.array([1.5e9]), p_rf_dbm=-10, temp_c=25)
    assert result.half_if_rejection_db[0] == pytest.approx(71.0)


def test_measured_spur_interpolation_stays_on_its_trajectory() -> None:
    rows = [rf.MixerSpurRow(
        rf_order=1, lo_order=2, sign="difference", suppression_db=level,
        rf_span_hz=(f_rf, f_rf), lo_span_hz=(1e9, 1e9), output_span_hz=(2e9 - f_rf, 2e9 - f_rf),
    ) for f_rf, level in [(1.498e9, 40.0), (1.502e9, 60.0)]]
    table = _table(0.0, 1.5e9).model_copy(update={
        "rows": rows, "origin": "evb_measured", "basis": "measurement", "uncertainty_db": 1.0,
        "interpolation": "linear_rf",
    })
    mixer = rf.Mixer(id="m", lo_freq_hz=1e9, p1db_dbm=25, spur_tables=[table])

    def product(stage: rf.Mixer, frequency: float):
        result = rf.analyze_spurs(rf.Chain(stages=[stage], rtbw_hz=100e6), np.array([frequency]),
                                  p_rf_dbm=-10, max_order=3, temp_c=25)
        return next(p for p in result.in_band_spurs if (p.m_order, p.n_order, p.product_sign) == (1, 2, "difference"))

    middle = product(mixer, 1.5e9)
    assert middle.rejection_dbc == pytest.approx(-10 * np.log10((10**-4 + 10**-6) / 2))
    assert middle.evidence_basis == "interpolated_measurement" and middle.lower_bound_dbc is None
    edge = product(mixer, 1.498e9)
    assert edge.rejection_dbc == pytest.approx(40.0) and edge.lower_bound_dbc == pytest.approx(39.0)
    assert product(mixer, 1.507e9).estimated_table
    assert product(mixer.model_copy(update={"lo_freq_hz": 1.001e9}), 1.5e9).estimated_table


def test_dual_conversion_image_rejection_and_local_nf() -> None:
    m1 = rf.Mixer(id="m1", lo_freq_hz=1e9, r_irm_db=80,
                  nf_vs_freq_hz=[(1.2e9, 3.0), (1.4e9, 13.0)])
    m2 = rf.Mixer(id="m2", lo_freq_hz=300e6, r_irm_db=0.0)
    single = rf.Chain(stages=[m1])
    chain = rf.Chain(stages=[m1, m2])
    wanted = np.array([1.4e9])
    image = np.array([1.2e9])
    single_sig, single_img = (rf.evaluate_cascade(single, f, temp_c=25.0) for f in (wanted, image))
    dual = rf.evaluate_cascade(chain, wanted, temp_c=25.0)
    result = rf.analyze_spurs(chain, wanted, temp_c=25.0)
    assert result.image_rejection_db[0] == pytest.approx(0, abs=1e-10)
    mix2_noise = (10**(m2.nf_db / 10.0) - 2.0) * 298.15
    expected = (
        single_sig.t_sys_k[0] * single_sig.g_a_tot[0]
        + single_img.t_sys_k[0] * single_img.g_a_tot[0] + mix2_noise
    ) / single_sig.g_a_tot[0]
    assert dual.t_sys_k[0] == pytest.approx(expected)


def test_adc_penalty_uses_local_folded_noise() -> None:
    knots = np.array([1e6, 100e6, 880e6, 900e6, 920e6, 1e12])
    s = np.zeros((knots.size, 2, 2), complex)
    s[:, 1, 0] = [1, 1, 1, math.sqrt(1000), 1, 1]
    amp = rf.LNA(id="a", s_params=rf.InlineSParams(freqs_hz=knots, s=s))
    checked = rf.evaluate_adc_interface(rf.Chain(stages=[amp], adc=_adc()), np.array([100e6]))
    two_contributors = 10 * math.log10((1/1.01 + 1000/1.81) / (1/1.01))
    assert checked.aliasing_penalty_db > two_contributors
    assert checked.in_channel_aliasing_penalty_db[0] == pytest.approx(checked.aliasing_penalty_db)


def test_spur_governing_and_blocker_scope() -> None:
    chain = rf.Chain(stages=[rf.Mixer(
        id="m", lo_freq_hz=1e9, p1db_dbm=25, spur_tables=[_table(77.0, 1.5e9)],
    )], rtbw_hz=1e6)
    points = np.array([1.5e9])
    spec = rf.RequirementSpec(
        f_min_hz=1.5e9, f_max_hz=1.5e9 + 1, rtbw_hz=1e6, rbw_hz=1e3,
        min_mixer_spur_suppression_db=70.0, mixer_spur_input_dbm=-10.0,
    )
    audit = rf.analyze_spurs(chain, points, p_rf_dbm=-10, max_order=3, temp_c=25)
    verified = rf.evaluate_compliance(
        chain, points, spec=spec, spur_result=audit, temp_c=25.0,
        enabled_targets={"MIXER_SPUR_SUPPRESSION"},
        target_temp_scopes_c={"MIXER_SPUR_SUPPRESSION": (25.0, 25.0)},
    )
    row = verified.governing_rows[0]
    assert row.nominal_value == pytest.approx(77.0)
    assert row.status in (rf.ComplianceStatus.PASS, rf.ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE)

    # A different input creates a 100 MHz spur at the parked 1 GHz LO.
    mixer = chain.stages[0].model_copy(update={"spur_tables": [_table(70.0, 1.9e9)]})
    tune_chain = chain.model_copy(update={"stages": [mixer]})
    blocked = rf.analyze_spurs(tune_chain, np.array([1.1e9]), p_rf_dbm=-20.0,
                               blocker_tone=(1.9e9, -10.0), max_order=3, temp_c=25)
    product = next(s for s in blocked.in_band_spurs if (s.m_order, s.n_order) == (1, 2))
    assert product.lo_hz == 1e9 and product.local_input_hz == 1.9e9
    assert product.rejection_dbc == pytest.approx(60.0)
