"""SystemSuite adapter, exact parity, evidence gating, and chassis power tests (§6.1)."""

from __future__ import annotations

import math

import numpy as np

from corede import engine as rf
from corede.designs.presets.sub6_baseline import get_presets


def _suite_for_power(
    entries: list[rf.ChassisPowerEntry],
    *,
    max_power_w: float = 25.0,
    inst_b_mode: str = "active",
    res_membership: str = "included",
    case_cond_scopes: dict[str, list[str]] | None = None,
    cases: list[rf.OperatingCase] | None = None,
) -> rf.SystemSuite:
    presets = get_presets()
    ch, spec, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    doc = rf.DesignDocument(
        name="Rx",
        chain=ch,
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=1e9, f_max_hz=2e9),
    )
    c_list = cases or [
        rf.OperatingCase(
            case_id="c1",
            label="Dwell",
            sampled_temp_corners_c=[25.0],
            conditions=[rf.OperatingCondition(condition_id="d1", label="D1", temp_c=25.0)],
        )
    ]
    return rf.SystemSuite(
        name="Power Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="cb1", label="Chassis"),
            cases=c_list,
            services=[],
            requirements=[
                rf.ChassisPowerRequirement(
                    requirement_id="req_pwr",
                    label="Chassis Power",
                    boundary_id="cb1",
                    max_power_w=max_power_w,
                    case_condition_scopes=case_cond_scopes or {"c1": ["d1"]},
                )
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="d_rx", label="Rx Def", design=doc)],
        instances=[
            rf.ReceiverInstance(instance_id="i_a", definition_id="d_rx", label="A", native_plane_id="p1", chassis_membership="included"),
            rf.ReceiverInstance(instance_id="i_b", definition_id="d_rx", label="B", native_plane_id="p1", chassis_membership="included"),
        ],
        resources=[
            rf.SharedResource(resource_id="res_1", label="Shared", kind="ref_clk", chassis_membership=res_membership)  # type: ignore[arg-type]
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg1",
                label="Cfg",
                instance_modes={"i_a": "active", "i_b": inst_b_mode},  # type: ignore[arg-type]
                resource_modes={"res_1": "active"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id=c.case_id, config_id="cfg1") for c in c_list],
        verification_inputs=rf.VerificationInputs(chassis_power_entries=entries),
    )


def _stamp_power(suite: rf.SystemSuite, e: rf.ChassisPowerEntry) -> rf.ChassisPowerEntry:
    rev = rf.compute_power_basis_revision(
        suite,
        boundary_id=e.boundary_id,
        config_id=e.config_id,
        scope_kind=e.scope_kind,
        owner_id=e.owner_id,
        covered_owner_ids=e.covered_owner_ids,
        condition_ids=e.condition_ids,
    )
    return e.model_copy(update={"basis_revision": rev})


def test_chassis_power_completeness_uncertainty_and_conflicts() -> None:
    """Two 10 W + 3 W = 23 W; uncertainty ±0.3 W opens 20 W; conflict leaves disputed scope open."""
    base = _suite_for_power([], max_power_w=25.0)
    entries = [
        _stamp_power(base, rf.ChassisPowerEntry(entry_id="e_a", scope_kind="owner", boundary_id="cb1", owner_id="i_a", config_id="cfg1", condition_ids=["d1"], bound_kind="upper", power_w=10.0, origin="measured", source_ref="Test Fixture")),
        _stamp_power(base, rf.ChassisPowerEntry(entry_id="e_b", scope_kind="owner", boundary_id="cb1", owner_id="i_b", config_id="cfg1", condition_ids=["d1"], bound_kind="upper", power_w=10.0, origin="measured", source_ref="Test Fixture")),
        _stamp_power(base, rf.ChassisPowerEntry(entry_id="e_r", scope_kind="owner", boundary_id="cb1", owner_id="res_1", config_id="cfg1", condition_ids=["d1"], bound_kind="upper", power_w=3.0, origin="measured", source_ref="Test Fixture")),
    ]
    rec = rf.evaluate_suite(base.model_copy(update={"verification_inputs": rf.VerificationInputs(chassis_power_entries=entries)}))
    assert rec.overall_status == rf.ComplianceStatus.PASS
    assert rec.power_summaries[0].upper_bound_w == 23.0

    # Measurement 20.0 ± 0.3 W: opens 20.0 W, passes 20.3 W, fails 19.6 W
    wb_unc = _stamp_power(
        base,
        rf.ChassisPowerEntry(
            entry_id="wb_u",
            scope_kind="whole_boundary",
            boundary_id="cb1",
            covered_owner_ids=["i_a", "i_b", "res_1"],
            config_id="cfg1",
            condition_ids=["d1"],
            bound_kind="nominal",
            power_w=20.0,
            uncertainty_plus_minus_w=0.3,
            uncertainty_admissible_as_bound=True,
            origin="measured",
            source_ref="Test Fixture",
        ),
    )
    for lim, exp in ((20.0, rf.ComplianceStatus.UNEVALUATED), (20.3, rf.ComplianceStatus.PASS), (19.6, rf.ComplianceStatus.FAIL)):
        s_u = _suite_for_power([wb_unc], max_power_w=lim)
        assert rf.evaluate_suite(s_u).overall_status == exp

    nominal = wb_unc.model_copy(update={"origin": "engineering_judgment", "uncertainty_admissible_as_bound": False})
    for limit, action in ((19.0, "Investigate the estimated exceedance"), (21.0, "Establish an admissible upper bound")):
        record = rf.evaluate_suite(_suite_for_power([nominal], max_power_w=limit))
        power_row = next(row for row in record.governing_rows if row.method == "chassis_power")
        assert power_row.status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED
        assert power_row.details["next_action"].startswith(action)

    # Conflicting bounds: 20 W whole-boundary upper vs 23 W ledger lower
    wb_20 = _stamp_power(
        base,
        rf.ChassisPowerEntry(entry_id="wb20", scope_kind="whole_boundary", boundary_id="cb1", covered_owner_ids=["i_a", "i_b", "res_1"], config_id="cfg1", condition_ids=["d1"], bound_kind="upper", power_w=20.0, origin="measured", source_ref="Test Fixture"),
    )
    led_lo = [
        _stamp_power(base, rf.ChassisPowerEntry(entry_id="la", scope_kind="owner", boundary_id="cb1", owner_id="i_a", config_id="cfg1", condition_ids=["d1"], bound_kind="lower", power_w=10.0, origin="measured", source_ref="Test Fixture")),
        _stamp_power(base, rf.ChassisPowerEntry(entry_id="lb", scope_kind="owner", boundary_id="cb1", owner_id="i_b", config_id="cfg1", condition_ids=["d1"], bound_kind="lower", power_w=10.0, origin="measured", source_ref="Test Fixture")),
        _stamp_power(base, rf.ChassisPowerEntry(entry_id="lr", scope_kind="owner", boundary_id="cb1", owner_id="res_1", config_id="cfg1", condition_ids=["d1"], bound_kind="lower", power_w=3.0, origin="measured", source_ref="Test Fixture")),
    ]
    rec_conf = rf.evaluate_suite(_suite_for_power([wb_20, *led_lo], max_power_w=25.0))
    assert rec_conf.overall_status == rf.ComplianceStatus.UNEVALUATED


def test_incomplete_nominal_power_subtotal_survives_missing_or_stale_load() -> None:
    from corede.render.suite_plots import plot_suite_chassis_power
    from corede.render.suite_report import generate_suite_report

    base = _suite_for_power([], max_power_w=32)
    entries = [
        _stamp_power(base, rf.ChassisPowerEntry(
            entry_id=f"e_{owner}", scope_kind="owner", boundary_id="cb1", owner_id=owner,
            config_id="cfg1", condition_ids=["d1"], bound_kind="nominal", power_w=power,
            origin="engineering_judgment", source_ref="Planning assumption",
        )) for owner, power in [("i_a", 14), ("i_b", 21), ("res_1", 3)]
    ]
    missing = rf.evaluate_suite(_suite_for_power(entries[:2], max_power_w=32))
    scope, = missing.power_summaries
    assert scope.status == rf.ComplianceStatus.UNEVALUATED
    assert scope.nominal_subtotal_w == 35
    assert scope.nominal_estimate_w is None and scope.lower_bound_w is None
    assert scope.missing_nominal_owners == ["res_1"] and not scope.stale_nominal_owners
    row, = missing.governing_rows
    assert row.value is None and row.signed_margin is None
    assert "Incomplete nominal subtotal · 35 W · above 32 W limit" in generate_suite_report(missing)
    trace = next(t for t in plot_suite_chassis_power(missing).data if t.name == "Incomplete Nominal Subtotal (W)")
    assert list(trace.y) == [35]

    complete = rf.evaluate_suite(_suite_for_power(entries, max_power_w=32)).power_summaries[0]
    assert complete.nominal_estimate_w == 38 and complete.nominal_subtotal_w is None
    changed = _suite_for_power(entries, max_power_w=32)
    config = changed.configurations[0].model_copy(update={"resource_modes": {"res_1": "standby"}})
    changed = changed.model_copy(update={"configurations": [config]})
    stale = rf.evaluate_suite(changed).power_summaries[0]
    assert stale.nominal_subtotal_w == 35
    assert stale.stale_nominal_owners == ["res_1"]


def test_omitted_switched_bank_iip3_rbw_control_and_synthetic_origin() -> None:
    """SwitchedBank nonlinear branch leaves SFDR3 open while keeping MDS usable; RBW 1->2 kHz shifts MDS by 3.01 dB."""
    presets = get_presets()
    ch, spec, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    bank = rf.SwitchedBank(
        id="bank_nl",
        name="Active Bank",
        switch_loss_db=1.0,
        switch_vswr=1.0,
        switch_isolation_db=60.0,
        branches=[
            rf.FilterBranch(
                branch_id="b1",
                name="B1",
                f_low_hz=1e9,
                f_high_hz=2e9,
                stages=[rf.GenericLNA("sub_lna", gain_db=15.0, nf_db=1.5, iip3_dbm=10.0)],
            )
        ],
    )
    doc_bank = rf.DesignDocument(
        name="Bank Rx",
        chain=ch.model_copy(update={"stages": [bank]}),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=1e9, f_max_hz=2e9),
    )

    def _mk_suite(rbw: float, *, synthetic_nf: bool = False) -> rf.SystemSuite:
        d_use = doc_bank
        if synthetic_nf:
            lna_top = rf.GenericLNA("lna_s", gain_db=18.0, nf_db=2.0, iip3_dbm=12.0)
            d_tmp = rf.DesignDocument(
                name="Syn Rx",
                chain=ch.model_copy(update={"stages": [lna_top]}),
                requirements=rf.DesignRequirements(spec=spec),
                scenario=rf.EvaluationScenario(f_min_hz=1e9, f_max_hz=2e9),
            )
            d_use, _ = rf.apply_bench_nf_update(
                d_tmp,
                "lna_s",
                [(1e9, 2.0), (2e9, 2.0)],
                source_condition="matched_50ohm",
                evidence_origin="synthetic",
                is_synthetic=True,
            )
        return rf.SystemSuite(
            name="Adapter Test",
            brief=rf.SuiteBrief(
                physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
                cases=[rf.OperatingCase(case_id="c1", label="C1", sampled_temp_corners_c=[25.0])],
                services=[
                    rf.Service(
                        service_id="s1",
                        case_id="c1",
                        label="S1",
                        required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.2e9, f_max_hz=1.8e9)],
                        required_plane_id="p1",
                        sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[1.5e9]),
                        rbw_hz=rbw,
                        rtbw_hz=20e6,
                        ref_snr_db=10.0,
                        source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
                    )
                ],
                requirements=[
                    rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, admit_estimated=True),
                    rf.SampledTargetRequirement(requirement_id="r_sfdr3", label="SFDR3", service_id="s1", metric="SFDR3", limit=50.0, admit_estimated=True),
                ],
            ),
            designs=[rf.ReceiverDefinition(definition_id="d1", label="D1", design=d_use)],
            instances=[rf.ReceiverInstance(instance_id="i1", definition_id="d1", label="I1", native_plane_id="p1")],
            interfaces=[rf.SystemInterface(interface_id="if1", label="IF1", target_instance_id="i1", direct_plane_correspondence={"p1": "p1"})],
            configurations=[rf.OperatingConfiguration(config_id="cfg1", label="Cfg", instance_modes={"i1": "active"}, interface_availability={"if1": "available"})],
            case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
            allocations=[rf.Allocation(allocation_id="a1", service_id="s1", instance_id="i1", interface_id="if1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.2e9, f_max_hz=1.8e9)], priority=1)],
        )

    rec_1k = rf.evaluate_suite(_mk_suite(1e3))
    rec_2k = rf.evaluate_suite(_mk_suite(2e3))

    mds_1k = next(r for r in rec_1k.governing_rows if r.row_id == "r_mds")
    mds_2k = next(r for r in rec_2k.governing_rows if r.row_id == "r_mds")
    sfdr_1k = next(r for r in rec_1k.governing_rows if r.row_id == "r_sfdr3")
    assert mds_1k.status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED
    assert sfdr_1k.status == rf.ComplianceStatus.UNEVALUATED
    assert mds_2k.value is not None and mds_1k.value is not None
    assert abs((mds_2k.value - mds_1k.value) - 10.0 * math.log10(2.0)) < 1e-9

    # Synthetic NF intake keeps actual hardware obligation open
    rec_syn = rf.evaluate_suite(_mk_suite(1e3, synthetic_nf=True))
    assert next(r for r in rec_syn.governing_rows if r.row_id == "r_mds").status == rf.ComplianceStatus.UNEVALUATED


def test_complete_governing_reduction_and_filtered_case_run() -> None:
    """Open governing row prevents PASS; filtered run lists omitted required case as UNEVALUATED."""
    s = _suite_for_power([], max_power_w=25.0)
    # Add an exploratory failing case and a second required case
    exp_case = rf.OperatingCase(case_id="c_exp", label="Exploratory", role="exploratory", sampled_temp_corners_c=[25.0])
    req2 = rf.ExternalObligationRequirement(requirement_id="ext_1", label="Ext", scope_description="S", case_id="c_exp", reason="open")
    s2 = s.model_copy(
        update={
            "brief": s.brief.model_copy(update={"cases": [*s.brief.cases, exp_case], "requirements": [*s.brief.requirements, req2]})
        }
    )
    rec = rf.evaluate_suite(s2, case_ids=["c_exp"])
    assert "c1" in rec.omitted_required_case_ids
    assert any(r.row_id == "omitted:c1" and r.status == rf.ComplianceStatus.UNEVALUATED for r in rec.governing_rows)
    assert rec.overall_status == rf.ComplianceStatus.UNEVALUATED


def test_exact_submillihertz_grid_agc_state_plane_mismatch_and_staleness() -> None:
    """Sub-0.001 Hz coordinates, named AGCState before breakpoints, plane mismatch, and staleness."""
    presets = get_presets()
    ch, spec, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    dsa = rf.GenericDSA("dsa1", attenuation_db=0.0)
    lna = rf.GenericLNA("lna1", gain_db=18.0, nf_db=2.0, iip3_dbm=12.0)
    doc = rf.DesignDocument(
        name="Exact Rx",
        chain=ch.model_copy(update={"stages": [dsa, lna]}),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=100e6, f_max_hz=200e6),
        agc_states=[rf.AGCState(name="bypass_lna", dsa_attenuations_db={"dsa1": 10.0}, bypassed_stage_ids=["lna1"])],
    )
    f_a = 150_000_000.0
    f_b = 150_000_000.0004
    f_seam = 150_000_000.0002

    suite = rf.SystemSuite(
        name="Exact Grid Suite",
        brief=rf.SuiteBrief(
            physical_planes=[
                rf.PhysicalRFPlane(plane_id="p_req", label="Required"),
                rf.PhysicalRFPlane(plane_id="p_nat", label="Native"),
            ],
            cases=[
                rf.OperatingCase(
                    case_id="c1",
                    label="C1",
                    sampled_temp_corners_c=[-40.0, 25.0, 85.0],
                    conditions=[rf.OperatingCondition(condition_id="d1", label="D1", temp_c=25.0)],
                )
            ],
            services=[
                rf.Service(
                    service_id="s1",
                    case_id="c1",
                    label="S1",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)],
                    required_plane_id="p_req",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[100e6, f_a, f_b, 200e6]),
                    rbw_hz=1e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                    source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, admit_estimated=True)
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="d1", label="D1", design=doc)],
        instances=[
            rf.ReceiverInstance(instance_id="i1", definition_id="d1", label="I1", native_plane_id="p_nat"),
            rf.ReceiverInstance(instance_id="i2", definition_id="d1", label="I2", native_plane_id="p_nat"),
        ],
        interfaces=[
            rf.SystemInterface(interface_id="if_mapped", label="Mapped", target_instance_id="i1", direct_plane_correspondence={"p_nat": "p_req"}),
            rf.SystemInterface(interface_id="if_unmapped", label="Unmapped", target_instance_id="i2", direct_plane_correspondence={}),
        ],
        configurations=[
            rf.OperatingConfiguration(
                config_id="cfg1",
                label="Cfg",
                instance_modes={"i1": "active", "i2": "active"},
                interface_availability={"if_mapped": "available", "if_unmapped": "available"},
                instance_rf_states={"i1": "bypass_lna"},
            )
        ],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
        allocations=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="i1", interface_id="if_mapped", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=f_seam)], priority=1),
            rf.Allocation(allocation_id="a2", service_id="s1", instance_id="i2", interface_id="if_unmapped", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=f_seam, f_max_hz=200e6)], priority=2),
        ],
    )
    rec = rf.evaluate_suite(suite)
    # Distinct sub-0.001 Hz points and fractional seam preserved in trace
    trace_freqs = {p.freq_hz for p in rec.sample_traces[0].points}
    assert f_a in trace_freqs and f_b in trace_freqs and f_seam in trace_freqs
    # Unmapped plane i2 keeps native values visible in trace while leaving governing row partial/open
    assert any(p.instance_id == "i2" and not p.plane_mapped and p.value is not None for p in rec.sample_traces[0].points)
    r_mds = next(r for r in rec.governing_rows if r.row_id == "r_mds")
    assert r_mds.status == rf.ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE

    # Evidence staleness: mode change invalidates power basis while rename preserves it
    s_pwr = _suite_for_power([], max_power_w=25.0)
    rev1 = rf.compute_power_basis_revision(s_pwr, boundary_id="cb1", config_id="cfg1", scope_kind="owner", owner_id="i_a", condition_ids=["d1"])
    s_renamed = s_pwr.model_copy(update={"name": "Renamed Power Suite"})
    rev_ren = rf.compute_power_basis_revision(s_renamed, boundary_id="cb1", config_id="cfg1", scope_kind="owner", owner_id="i_a", condition_ids=["d1"])
    assert rev1 == rev_ren
    s_mode = s_pwr.model_copy(
        update={
            "configurations": [
                s_pwr.configurations[0].model_copy(update={"instance_modes": {"i_a": "standby", "i_b": "active"}})
            ]
        }
    )
    rev_mode = rf.compute_power_basis_revision(s_mode, boundary_id="cb1", config_id="cfg1", scope_kind="owner", owner_id="i_a", condition_ids=["d1"])
    assert rev1 != rev_mode


def test_shared_config_different_conditions_and_envelope_power_rules() -> None:
    """Different-dwell lower bounds cannot be summed inside an envelope; single point lower bound can fail."""
    env_case = rf.OperatingCase(
        case_id="c_env",
        label="Envelope",
        sampled_temp_corners_c=[25.0],
        conditions=[
            rf.OperatingCondition(condition_id="env", label="All Tunes", kind="bounded_envelope", covers_condition_ids=["d1", "d2"]),
            rf.OperatingCondition(condition_id="d1", label="Dwell 1"),
            rf.OperatingCondition(condition_id="d2", label="Dwell 2"),
        ],
    )
    base = _suite_for_power([], max_power_w=15.0, cases=[env_case], case_cond_scopes={"c_env": ["env"]})
    # i_a=10W in d1, i_b=10W in d2 -> sum is 20W > 15W, but in DIFFERENT dwells, so must NOT fail!
    e_d1 = _stamp_power(base, rf.ChassisPowerEntry(entry_id="e1", scope_kind="owner", boundary_id="cb1", owner_id="i_a", config_id="cfg1", condition_ids=["d1"], bound_kind="lower", power_w=10.0, origin="measured", source_ref="Test Fixture"))
    e_d2 = _stamp_power(base, rf.ChassisPowerEntry(entry_id="e2", scope_kind="owner", boundary_id="cb1", owner_id="i_b", config_id="cfg1", condition_ids=["d2"], bound_kind="lower", power_w=10.0, origin="measured", source_ref="Test Fixture"))
    rec_diff = rf.evaluate_suite(_suite_for_power([e_d1, e_d2], max_power_w=15.0, cases=[env_case], case_cond_scopes={"c_env": ["env"]}))
    assert rec_diff.overall_status == rf.ComplianceStatus.UNEVALUATED

    # A single admissible 18 W point lower bound inside the envelope CAN fail 15 W
    e_pt = _stamp_power(base, rf.ChassisPowerEntry(entry_id="e_pt", scope_kind="owner", boundary_id="cb1", owner_id="i_a", config_id="cfg1", condition_ids=["d1"], bound_kind="lower", power_w=18.0, origin="measured", source_ref="Test Fixture"))
    rec_fail = rf.evaluate_suite(_suite_for_power([e_pt], max_power_w=15.0, cases=[env_case], case_cond_scopes={"c_env": ["env"]}))
    assert rec_fail.overall_status == rf.ComplianceStatus.FAIL


def test_review_p1_3_p1_5_p2_2_regressions() -> None:
    """Regressions for missing brief inputs, measured_only gating, dual-mixer noise, power envelope & exploratory."""
    presets = get_presets()
    ch, spec, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    doc = rf.DesignDocument(
        name="Rx",
        chain=ch.model_copy(update={"stages": [rf.GenericLNA("lna_s", gain_db=18.0, nf_db=2.0, iip3_dbm=12.0)]}),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=1e9, f_max_hz=2e9),
    )
    base = rf.SystemSuite(
        name="Adapter Regression",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p1", label="P1")],
            chassis_boundary=rf.ChassisBoundary(boundary_id="b1", label="B1"),
            cases=[rf.OperatingCase(case_id="c1", label="C1", sampled_temp_corners_c=[25.0])],
            services=[
                rf.Service(
                    service_id="s1",
                    case_id="c1",
                    label="S1",
                    required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.2e9, f_max_hz=1.8e9)],
                    required_plane_id="p1",
                    sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[1.5e9]),
                    rbw_hz=1e3,
                    rtbw_hz=20e6,
                    ref_snr_db=10.0,
                    linearity_mode="coherent",
                    source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
                )
            ],
            requirements=[
                rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, admit_estimated=True),
                rf.SampledTargetRequirement(requirement_id="r_sfdr", label="SFDR3", service_id="s1", metric="SFDR3", limit=50.0, admit_estimated=True),
            ],
        ),
        designs=[rf.ReceiverDefinition(definition_id="d1", label="D1", design=doc)],
        instances=[rf.ReceiverInstance(instance_id="i1", definition_id="d1", label="I1", native_plane_id="p1", chassis_membership="included")],
        interfaces=[rf.SystemInterface(interface_id="if1", label="IF1", target_instance_id="i1", direct_plane_correspondence={"p1": "p1"})],
        configurations=[rf.OperatingConfiguration(config_id="cfg1", label="Cfg", instance_modes={"i1": "active"}, interface_availability={"if1": "available"})],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg1")],
        allocations=[rf.Allocation(allocation_id="a1", service_id="s1", instance_id="i1", interface_id="if1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=1.2e9, f_max_hz=1.8e9)], priority=1)],
    )

    # P1-3a: Missing rbw_hz / ref_snr_db / linearity_mode leaves MDS/SFDR3 UNEVALUATED
    svc_missing = base.brief.services[0].model_copy(update={"rbw_hz": None, "ref_snr_db": None, "linearity_mode": None})
    s_missing = base.model_copy(update={"brief": base.brief.model_copy(update={"services": [svc_missing]})})
    rec_missing = rf.evaluate_suite(s_missing)
    assert all(r.status == rf.ComplianceStatus.UNEVALUATED for r in rec_missing.governing_rows if r.method == "sampled_target")

    # P1-3b: measured_only=True on datasheet-only chain returns UNEVALUATED
    s_meas = base.model_copy(
        update={
            "brief": base.brief.model_copy(
                update={
                    "requirements": [
                        rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, measured_only=True)
                    ]
                }
            )
        }
    )
    rec_meas = rf.evaluate_suite(s_meas)
    assert next(r for r in rec_meas.governing_rows if r.row_id == "r_mds").status == rf.ComplianceStatus.UNEVALUATED

    # P1-3c: Dual-conversion chain with brief_explicit lacking im2_sig/im2_im1 leaves MDS UNEVALUATED
    from pathlib import Path
    aegis_dual = Path(__file__).resolve().parents[1] / "tests" / "historical_artifacts" / "extreme-wideband-coherent-artifacts" / "Aegis-HB-DualSuperhet-Rev2.corede.json"
    doc_dual = rf.load_design_document(aegis_dual)
    s_dual = base.model_copy(
        update={
            "brief": base.brief.model_copy(
                update={
                    "services": [
                        base.brief.services[0].model_copy(
                            update={
                                "required_intervals_hz": [rf.FreqIntervalHz(f_min_hz=6.0e9, f_max_hz=6.5e9)],
                                "sample_grid": rf.SampleGridSpec(explicit_freqs_hz=[6.2e9]),
                                "source_noise_basis": rf.SourceNoiseBasis(
                                    source_mode="nominal_50ohm",
                                    noise_mode="brief_explicit",
                                    t_ant_leaves_k={"sig_sig": 290.0, "sig_im1": 290.0},
                                ),
                            }
                        )
                    ]
                }
            ),
            "designs": [rf.ReceiverDefinition(definition_id="d1", label="D1", design=doc_dual)],
            "allocations": [
                rf.Allocation(allocation_id="a1", service_id="s1", instance_id="i1", interface_id="if1", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=6.0e9, f_max_hz=6.5e9)], priority=1)
            ],
        }
    )
    rec_dual = rf.evaluate_suite(s_dual)
    assert next(r for r in rec_dual.governing_rows if r.row_id == "r_mds").status == rf.ComplianceStatus.UNEVALUATED

    # P1-5a: 30 W lower bound at 99 C / 24 V inside 0..70 C envelope child is rejected (stays UNEVALUATED)
    c_env = rf.OperatingCondition(condition_id="c_env", label="Env", kind="bounded_envelope", temp_span_c=(0.0, 70.0), supply_v=12.0, covers_condition_ids=["c_hot"])
    c_hot = rf.OperatingCondition(condition_id="c_hot", label="Hot", kind="steady_dwell", temp_c=25.0, supply_v=12.0)
    p_req = rf.ChassisPowerRequirement(
        requirement_id="r_pwr",
        label="Power",
        boundary_id="b1",
        max_power_w=25.0,
        case_condition_scopes={"c1": ["c_env"]},
    )
    p_entry_bad = rf.ChassisPowerEntry(
        entry_id="pe_bad",
        scope_kind="whole_boundary",
        boundary_id="b1",
        covered_owner_ids=["i1"],
        config_id="cfg1",
        condition_ids=["c_hot"],
        condition_match={"temp_c": 99.0, "supply_v": 24.0},
        bound_kind="lower",
        power_w=30.0,
        origin="measured",
    )
    s_pwr_base = base.model_copy(
        update={
            "brief": base.brief.model_copy(
                update={
                    "cases": [base.brief.cases[0].model_copy(update={"conditions": [c_env, c_hot]})],
                    "requirements": [p_req],
                }
            ),
        }
    )
    p_rev = rf.compute_power_basis_revision(
        s_pwr_base,
        boundary_id="b1",
        config_id="cfg1",
        scope_kind="whole_boundary",
        owner_id=None,
        covered_owner_ids=["i1"],
        condition_ids=["c_hot"],
    )
    s_pwr = s_pwr_base.model_copy(
        update={"verification_inputs": rf.VerificationInputs(chassis_power_entries=[p_entry_bad.model_copy(update={"basis_revision": p_rev})])}
    )
    rec_pwr = rf.evaluate_suite(s_pwr)
    assert next(r for r in rec_pwr.governing_rows if r.row_id == "r_pwr").status == rf.ComplianceStatus.UNEVALUATED

    # P1-5b: Exploratory-only ChassisPowerRequirement routes to exploratory_rows and does NOT fail overall_status
    c_exp = base.brief.cases[0].model_copy(update={"case_id": "c_exp", "role": "exploratory", "conditions": [c_hot]})
    p_req_exp = rf.ChassisPowerRequirement(
        requirement_id="r_pwr_exp",
        label="Exp Power",
        boundary_id="b1",
        max_power_w=25.0,
        case_condition_scopes={"c_exp": ["c_hot"]},
    )
    p_entry_fail = rf.ChassisPowerEntry(
        entry_id="pe_fail",
        scope_kind="whole_boundary",
        boundary_id="b1",
        covered_owner_ids=["i1"],
        config_id="cfg1",
        condition_ids=["c_hot"],
        bound_kind="exact",
        exact_admitted=True,
        power_w=40.0,
        origin="measured",
        source_ref="Test Fixture",
        basis_revision=p_rev,
    )
    s_exp_base = base.model_copy(
        update={
            "brief": base.brief.model_copy(
                update={
                    "cases": [base.brief.cases[0], c_exp],
                    "requirements": [base.brief.requirements[0], p_req_exp],
                }
            ),
            "case_assignments": [rf.CaseAssignment(case_id="c1", config_id="cfg1"), rf.CaseAssignment(case_id="c_exp", config_id="cfg1")],
        }
    )
    p_rev_exp = rf.compute_power_basis_revision(
        s_exp_base,
        boundary_id="b1",
        config_id="cfg1",
        scope_kind="whole_boundary",
        owner_id=None,
        covered_owner_ids=["i1"],
        condition_ids=["c_hot"],
    )
    s_exp = s_exp_base.model_copy(
        update={"verification_inputs": rf.VerificationInputs(chassis_power_entries=[p_entry_fail.model_copy(update={"basis_revision": p_rev_exp})])}
    )
    rec_exp = rf.evaluate_suite(s_exp)
    assert any(r.parent_requirement_id == "r_pwr_exp" and r.status == rf.ComplianceStatus.FAIL for r in rec_exp.exploratory_rows)
    assert all(r.parent_requirement_id != "r_pwr_exp" for r in rec_exp.governing_rows)

    # P2-2: effective_member_inputs populated
    rec_ok = rf.evaluate_suite(base)
    assert rec_ok.effective_member_inputs
    assert any(v.get("rbw_hz") == 1e3 and v.get("required_plane_id") == "p1" for v in rec_ok.effective_member_inputs.values())


def test_power_case_scope_disambiguates_reused_condition_ids() -> None:
    nominal = rf.OperatingCase(
        case_id="nom", label="Nominal",
        conditions=[rf.OperatingCondition(condition_id="dwell", label="Dwell", temp_c=25.0)],
    )
    hot = rf.OperatingCase(
        case_id="hot", label="Hot",
        conditions=[rf.OperatingCondition(condition_id="dwell", label="Dwell", temp_c=85.0)],
    )
    suite = _suite_for_power(
        [], cases=[nominal, hot],
        case_cond_scopes={"nom": ["dwell"], "hot": ["dwell"]},
    )
    fields = {
        "boundary_id": "cb1", "config_id": "cfg1", "scope_kind": "whole_boundary",
        "covered_owner_ids": ["i_a", "i_b", "res_1"], "condition_ids": ["dwell"],
    }
    legacy = rf.ChassisPowerEntry(
        entry_id="bound", **fields, bound_kind="upper", power_w=21,
        origin="engineering_judgment", source_ref="Nominal fixture only",
        basis_revision=rf.compute_power_basis_revision(suite, **fields),
    )
    qualified = legacy.model_copy(update={
        "case_id": nominal.case_id,
        "basis_revision": rf.compute_power_basis_revision(suite, **fields, case_id=nominal.case_id),
    })

    def checked(entry: rf.ChassisPowerEntry) -> rf.SuiteEvaluationRecord:
        captured = suite.model_copy(update={
            "verification_inputs": rf.VerificationInputs(chassis_power_entries=[entry]),
        })
        return rf.evaluate_suite(captured)

    ambiguous = checked(legacy)
    assert all(scope.status == rf.ComplianceStatus.UNEVALUATED for scope in ambiguous.power_summaries)
    assert all("ambiguous conditions" in scope.reason for scope in ambiguous.power_summaries)
    for entry in (qualified, legacy.model_copy(update={"condition_match": {"temp_c": 25.0}})):
        record = checked(entry)
        by_case = {scope.case_id: scope for scope in record.power_summaries}
        assert by_case["nom"].status == rf.ComplianceStatus.PROVISIONAL_ESTIMATED
        assert by_case["nom"].value_kind == "declared_upper_bound"
        assert by_case["nom"].upper_bound_w == 21.0
        assert by_case["hot"].status == rf.ComplianceStatus.UNEVALUATED
        assert by_case["hot"].evidence_refs == []
        # Measured upper bound satisfies PASS
        meas_rec = checked(entry.model_copy(update={"origin": "measured"}))
        meas_by_case = {scope.case_id: scope for scope in meas_rec.power_summaries}
        assert meas_by_case["nom"].status == rf.ComplianceStatus.PASS
    assert checked(qualified).observation_ledger[0]["case_id"] == "nom"
    assert "case_id" not in legacy.model_dump()
