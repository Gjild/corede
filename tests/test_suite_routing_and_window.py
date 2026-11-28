"""SystemSuite routing, gaps, endpoints, seams, simultaneous tunes, and window tests (§6.1)."""

from __future__ import annotations

import pytest

from corede import engine as rf
from corede.designs.presets.sub6_baseline import get_presets


def _base_two_rx_suite(
    *,
    acq_mode: str = "separate_dwells",
    allocs: list[rf.Allocation] | None = None,
    handoffs: list[rf.Handoff] | None = None,
    reqs: list[rf.SuiteRequirement] | None = None,
    window_spec: rf.WindowSpec | None = None,
    window_obs: list[rf.WindowObservation] | None = None,
    joint_decls: list[rf.JointAcquisitionDeclaration] | None = None,
    cfg_overrides: dict | None = None,
    assign_config: bool = True,
) -> rf.SystemSuite:
    presets = get_presets()
    ch, spec, _ = presets["Direct-RF Shelter LNA (L/S-Band)"]
    doc_a = rf.DesignDocument(
        name="Rx A",
        chain=ch.model_copy(update={"stages": [rf.GenericLNA("lna_a", gain_db=20.0, nf_db=1.5, iip3_dbm=0.0)]}),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=100e6, f_max_hz=200e6),
    )
    doc_b = rf.DesignDocument(
        name="Rx B",
        chain=ch.model_copy(update={"stages": [rf.GenericLNA("lna_b", gain_db=10.0, nf_db=8.0, iip3_dbm=25.0)]}),
        requirements=rf.DesignRequirements(spec=spec),
        scenario=rf.EvaluationScenario(f_min_hz=100e6, f_max_hz=200e6),
    )
    defs = [
        rf.ReceiverDefinition(definition_id="def_a", label="Def A", design=doc_a),
        rf.ReceiverDefinition(definition_id="def_b", label="Def B", design=doc_b),
    ]
    insts = [
        rf.ReceiverInstance(instance_id="inst_a", definition_id="def_a", label="Inst A", native_plane_id="p_ant", chassis_membership="included"),
        rf.ReceiverInstance(instance_id="inst_b", definition_id="def_b", label="Inst B", native_plane_id="p_ant", chassis_membership="included"),
    ]
    ifaces = [
        rf.SystemInterface(interface_id="if_a", label="If A", target_instance_id="inst_a", direct_plane_correspondence={"p_ant": "p_ant"}),
        rf.SystemInterface(interface_id="if_a2", label="If A2", target_instance_id="inst_a", direct_plane_correspondence={"p_ant": "p_ant"}),
        rf.SystemInterface(interface_id="if_b", label="If B", target_instance_id="inst_b", direct_plane_correspondence={"p_ant": "p_ant"}),
    ]
    cfg_kw = {
        "config_id": "cfg_1",
        "label": "Cfg 1",
        "instance_modes": {"inst_a": "active", "inst_b": "active"},
        "interface_availability": {"if_a": "available", "if_a2": "available", "if_b": "available"},
    }
    if cfg_overrides:
        cfg_kw.update(cfg_overrides)
    cfg = rf.OperatingConfiguration(**cfg_kw)

    case = rf.OperatingCase(
        case_id="c1",
        label="Case 1",
        acquisition_mode=acq_mode,  # type: ignore[arg-type]
        sampled_temp_corners_c=[25.0],
        conditions=[
            rf.OperatingCondition(condition_id="d1", label="Dwell 1", temp_c=25.0),
            rf.OperatingCondition(condition_id="d2", label="Dwell 2", temp_c=25.0),
        ],
    )
    svc = rf.Service(
        service_id="s1",
        case_id="c1",
        label="Svc 1",
        required_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)],
        required_plane_id="p_ant",
        sample_grid=rf.SampleGridSpec(explicit_freqs_hz=[100e6, 150e6, 200e6]),
        rbw_hz=1e3,
        rtbw_hz=20e6,
        ref_snr_db=10.0,
        linearity_mode="coherent",
        source_noise_basis=rf.SourceNoiseBasis(source_mode="nominal_50ohm", noise_mode="nominal_290k"),
        window_spec=window_spec,
        joint_acquisition_condition_ids=["d1"],
    )
    return rf.SystemSuite(
        name="Routing Suite",
        brief=rf.SuiteBrief(
            physical_planes=[rf.PhysicalRFPlane(plane_id="p_ant", label="Antenna")],
            cases=[case],
            services=[svc],
            requirements=reqs or [],
        ),
        designs=defs,
        instances=insts,
        interfaces=ifaces,
        configurations=[cfg],
        case_assignments=[rf.CaseAssignment(case_id="c1", config_id="cfg_1" if assign_config else None)],
        allocations=allocs or [],
        handoffs=handoffs or [],
        verification_inputs=rf.VerificationInputs(
            window_observations=window_obs or [],
            joint_acquisition_declarations=joint_decls or [],
        ),
    )


def test_allocation_gap_subgrid_gap_and_missing_assignment() -> None:
    """140-150 MHz gap and sub-grid-spacing gap fail coverage; missing assignment opens rows."""
    suite_gap = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=140e6)], priority=1),
            rf.Allocation(allocation_id="a2", service_id="s1", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=150e6, f_max_hz=200e6)], priority=1),
        ],
        reqs=[rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-100.0, admit_estimated=True)],
    )
    rec = rf.evaluate_suite(suite_gap)
    ac_row = next(r for r in rec.governing_rows if r.method == "allocated_centers")
    assert ac_row.status == rf.ComplianceStatus.FAIL
    assert rec.routing_by_service["s1"].uncovered_spans

    # Sub-grid-spacing positive-width gap (149.9999 MHz to 150.0001 MHz)
    suite_tiny = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=149.9999e6)], priority=1),
            rf.Allocation(allocation_id="a2", service_id="s1", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=150.0001e6, f_max_hz=200e6)], priority=1),
        ]
    )
    rec_tiny = rf.evaluate_suite(suite_tiny)
    assert next(r for r in rec_tiny.governing_rows if r.method == "allocated_centers").status == rf.ComplianceStatus.FAIL

    # Missing assignment opens coverage
    suite_unass = _base_two_rx_suite(
        allocs=[rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1)],
        assign_config=False,
    )
    rec_unass = rf.evaluate_suite(suite_unass)
    assert next(r for r in rec_unass.governing_rows if r.method == "allocated_centers").status == rf.ComplianceStatus.UNEVALUATED


def test_sampled_findings_keep_between_grid_gaps_and_admissible_extrema() -> None:
    from corede.render.suite_report import generate_suite_report

    target = rf.SampledTargetRequirement(
        requirement_id="full", label="Full MDS", service_id="s1", metric="MDS", limit=-100, admit_estimated=True,
    )
    suite = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a",
                          eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=140e6)], priority=1),
            rf.Allocation(allocation_id="a2", service_id="s1", instance_id="inst_b", interface_id="if_b",
                          eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=150e6, f_max_hz=200e6)], priority=1),
        ],
        reqs=[
            target,
            target.model_copy(update={"requirement_id": "lower", "scope_intervals_hz": [
                rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=140e6),
            ]}),
            target.model_copy(update={"requirement_id": "clipped", "scope_intervals_hz": [
                rf.FreqIntervalHz(f_min_hz=144e6, f_max_hz=200e6),
            ]}),
            target.model_copy(update={"requirement_id": "violating", "limit": -150.0}),
        ],
    )
    service = suite.brief.services[0].model_copy(update={
        "sample_grid": rf.SampleGridSpec(explicit_freqs_hz=[100e6, 140e6, 150e6, 200e6]),
    })
    suite = suite.model_copy(update={"brief": suite.brief.model_copy(update={"services": [service]})})
    record = rf.evaluate_suite(suite)
    rows = {row.row_id: row for row in record.governing_rows}
    assert rows["full"].status == rf.ComplianceStatus.PROVISIONAL_PARTIAL_COVERAGE
    assert rows["full"].value is not None
    assert not rows["full"].details["inadmissible_pairs"]
    gap, = rows["full"].details["routing_gaps"]
    assert (gap["f_lo_hz"], gap["f_hi_hz"], gap["include_lo"], gap["include_hi"]) == (140e6, 150e6, False, False)
    assert [(span["f_lo_hz"], span["f_hi_hz"], span["instance_id"])
            for span in rows["full"].details["routed_spans"]] == [(100e6, 140e6, "inst_a"), (150e6, 200e6, "inst_b")]
    assert "routing_gaps" not in rows["lower"].details
    clipped, = rows["clipped"].details["routing_gaps"]
    assert (clipped["f_lo_hz"], clipped["include_lo"], clipped["include_hi"]) == (144e6, True, False)
    assert rows["violating"].status == rf.ComplianceStatus.FAIL
    assert rows["violating"].details["routing_gaps"] == [gap]
    assert "Uncovered · (140, 150) MHz" in generate_suite_report(record)


def test_selector_availability_exact_endpoint_and_one_acquisition_one_path() -> None:
    """Selector availability, priority tie rejection, exact endpoint ownership, and single-path selection."""
    # Unresolved higher-priority opens ownership; unavailable higher-priority lets lower-priority win
    s_unres = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a_hi", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=10),
            rf.Allocation(allocation_id="b_lo", service_id="s1", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1),
        ],
        cfg_overrides={"interface_availability": {"if_a": "unresolved", "if_b": "available"}},
    )
    assert next(r for r in rf.evaluate_suite(s_unres).governing_rows if r.method == "allocated_centers").status == rf.ComplianceStatus.UNEVALUATED

    s_unavail = _base_two_rx_suite(
        allocs=s_unres.allocations,
        cfg_overrides={"interface_availability": {"if_a": "unavailable", "if_b": "available"}},
    )
    rec_unavail = rf.evaluate_suite(s_unavail)
    assert rec_unavail.routing_by_service["s1"].selected_spans[0]["instance_id"] == "inst_b"

    # Exact endpoint ownership: A 100-150 (prio 1), B 150-200 (prio 2) -> B owns 150 MHz
    # Also one acquisition, one path: A meets MDS only, B meets SFDR3 only
    s_ep = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=150e6)], priority=1),
            rf.Allocation(allocation_id="b1", service_id="s1", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=150e6, f_max_hz=200e6)], priority=2),
        ],
        reqs=[
            rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-130.0, admit_estimated=True),
            rf.SampledTargetRequirement(requirement_id="r_sfdr3", label="SFDR3", service_id="s1", metric="SFDR3", limit=95.0, admit_estimated=True),
        ],
    )
    rec_ep = rf.evaluate_suite(s_ep)
    r_sfdr = next(r for r in rec_ep.governing_rows if r.row_id == "r_sfdr3")
    assert r_sfdr.status == rf.ComplianceStatus.FAIL
    assert r_sfdr.instance_id == "inst_a"

    # Equal winning priority rejected
    s_tie = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=5),
            rf.Allocation(allocation_id="b1", service_id="s1", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=5),
        ]
    )
    with pytest.raises(ValueError, match="priority tie"):
        rf.evaluate_suite(s_tie)


def test_owned_interior_synthesis_and_physical_handoff_identity() -> None:
    """Short path losing both endpoints gets deterministic interior sample; same route touching produces no seam."""
    s_short = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1),
            rf.Allocation(allocation_id="b1", service_id="s1", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=151.1e6, f_max_hz=151.2e6)], priority=2),
        ],
        reqs=[rf.SampledTargetRequirement(requirement_id="r_mds", label="MDS", service_id="s1", metric="MDS", limit=-120.0, admit_estimated=True)],
    )
    rec_short = rf.evaluate_suite(s_short)
    pts = rec_short.sample_traces[0].points
    assert any(151.1e6 < p.freq_hz < 151.2e6 and p.instance_id == "inst_b" for p in pts)

    # Touching allocations of same (instance_id, interface_id) produce 0 seams
    s_same = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=150e6)], priority=1),
            rf.Allocation(allocation_id="a2", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=150e6, f_max_hz=200e6)], priority=1),
        ],
        reqs=[
            rf.StaticHandoffRequirement(
                requirement_id="ho_every",
                label="Every Seam",
                service_id="s1",
                handoff_scope="every_change",
                check_kind="metric_step",
                metric="MDS",
                max_abs_step=5.0,
                admit_estimated=True,
            )
        ],
    )
    rec_same = rf.evaluate_suite(s_same)
    assert rec_same.routing_by_service["s1"].seams == []
    assert next(r for r in rec_same.governing_rows if r.row_id == "ho_every").status == rf.ComplianceStatus.NOT_APPLICABLE

    # Interface change on same receiver produces a seam
    s_ifchg = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=150e6)], priority=1),
            rf.Allocation(allocation_id="a2", service_id="s1", instance_id="inst_a", interface_id="if_a2", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=150e6, f_max_hz=200e6)], priority=2),
        ],
    )
    assert len(rf.evaluate_suite(s_ifchg).routing_by_service["s1"].seams) == 1


def test_simultaneous_tuner_assignment_and_joint_acquisition() -> None:
    """Simultaneous case fails tuner assignment on shared instance; distinct instances require joint decl."""
    base = _base_two_rx_suite(acq_mode="simultaneous_independent")
    svc2 = base.brief.services[0].model_copy(
        update={
            "service_id": "s2",
            "required_intervals_hz": [rf.FreqIntervalHz(f_min_hz=300e6, f_max_hz=400e6)],
            "sample_grid": rf.SampleGridSpec(explicit_freqs_hz=[300e6, 400e6]),
        }
    )
    # Conflict: inst_a owns both s1 and s2
    s_conf = base.model_copy(
        update={
            "brief": base.brief.model_copy(update={"services": [base.brief.services[0], svc2]}),
            "allocations": [
                rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1),
                rf.Allocation(allocation_id="a2", service_id="s2", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=300e6, f_max_hz=400e6)], priority=1),
            ],
        }
    )
    rec_conf = rf.evaluate_suite(s_conf)
    assert next(r for r in rec_conf.governing_rows if r.method == "tuner_assignment").status == rf.ComplianceStatus.FAIL

    # Distinct tuners without declaration -> tuner PASS, joint acquisition UNEVALUATED
    s_dist = s_conf.model_copy(
        update={
            "allocations": [
                s_conf.allocations[0],
                rf.Allocation(allocation_id="b2", service_id="s2", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=300e6, f_max_hz=400e6)], priority=1),
            ]
        }
    )
    rec_dist = rf.evaluate_suite(s_dist)
    assert next(r for r in rec_dist.governing_rows if r.method == "tuner_assignment").status == rf.ComplianceStatus.PASS
    assert next(r for r in rec_dist.governing_rows if r.method == "joint_acquisition").status == rf.ComplianceStatus.UNEVALUATED

    # Fresh declaration closes it
    rev = rf.compute_joint_acquisition_basis_revision(
        s_dist,
        case_id="c1",
        config_id="cfg_1",
        path_pairs=[("inst_a", "if_a"), ("inst_b", "if_b")],
        condition_ids=["d1"],
    )
    s_ok = s_dist.model_copy(
        update={
            "verification_inputs": rf.VerificationInputs(
                joint_acquisition_declarations=[
                    rf.JointAcquisitionDeclaration(
                        declaration_id="ja1",
                        case_id="c1",
                        config_id="cfg_1",
                        path_pairs=[("inst_a", "if_a"), ("inst_b", "if_b")],
                        condition_ids=["d1"],
                        outcome="supported",
                        origin="engineering_judgment",
                        source_ref="Test Fixture",
                        basis_revision=rev,
                    )
                ]
            )
        }
    )
    assert next(r for r in rf.evaluate_suite(s_ok).governing_rows if r.method == "joint_acquisition").status == rf.ComplianceStatus.PASS

    rerouted = s_conf.model_copy(update={"verification_inputs": s_ok.verification_inputs})
    preview = rf.preview_routing_edit(s_ok, rerouted, service_ids=["s2"])
    assert preview.tuner_assignments["c1"]["route_scope_changed"]
    assert "conflict" in preview.tuner_assignments["c1"]["reason"]
    joint = next(r for r in rf.evaluate_suite(rerouted).governing_rows if r.method == "joint_acquisition")
    assert joint.status == rf.ComplianceStatus.UNEVALUATED
    assert "same tuner" in joint.reason


def test_window_support_intervals_exclusions_and_conflicts() -> None:
    """Centered 20 MHz window on [85, 162] & [144, 220] supports <= 152 & >= 154; 153 fails if exhaustive."""
    ws = rf.WindowSpec(occupied_width_hz=20e6, edge_guard_hz=0.0, acceptance_criterion="full_path_acq", required_condition_ids=["d1"])
    base = _base_two_rx_suite(
        window_spec=ws,
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1)
        ],
    )
    rev = rf.compute_window_basis_revision(
        base,
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        criterion="full_path_acq",
        acquisition_setting="default",
        condition_ids=["d1"],
    )
    # Positive support only on [85, 162] and [144, 220] (different acquisition settings -> don't merge)
    obs_pos = [
        rf.WindowObservation(
            observation_id="wo1",
            instance_id="inst_a",
            interface_id="if_a",
            config_id="cfg_1",
            plane_id="p_ant",
            condition_ids=["d1"],
            acquisition_setting="band_lo",
            criterion="full_path_acq",
            support_mode="usable_rf_intervals",
            intervals_hz=[rf.FreqIntervalHz(f_min_hz=85e6, f_max_hz=162e6)],
            origin="measured",
            source_ref="Test Fixture",
            basis_revision=rev,
        ),
        rf.WindowObservation(
            observation_id="wo2",
            instance_id="inst_a",
            interface_id="if_a",
            config_id="cfg_1",
            plane_id="p_ant",
            condition_ids=["d1"],
            acquisition_setting="band_hi",
            criterion="full_path_acq",
            support_mode="usable_rf_intervals",
            intervals_hz=[rf.FreqIntervalHz(f_min_hz=144e6, f_max_hz=220e6)],
            origin="measured",
            source_ref="Test Fixture",
            basis_revision=rev,
        ),
    ]
    # Note: basis_revision depends on acquisition_setting, so compute per setting
    obs_pos = [
        o.model_copy(
            update={
                "basis_revision": rf.compute_window_basis_revision(
                    base,
                    instance_id="inst_a",
                    interface_id="if_a",
                    config_id="cfg_1",
                    plane_id="p_ant",
                    criterion="full_path_acq",
                    acquisition_setting=o.acquisition_setting,
                    condition_ids=["d1"],
                )
            }
        )
        for o in obs_pos
    ]
    rec_open = rf.evaluate_suite(base.model_copy(update={"verification_inputs": rf.VerificationInputs(window_observations=obs_pos)}))
    w_row = next(r for r in rec_open.governing_rows if r.method == "instantaneous_window")
    assert w_row.status == rf.ComplianceStatus.UNEVALUATED
    assert w_row.details["per_condition"]["d1"]["pending"]

    # Add explicit exclusion at 153 MHz -> FAIL
    obs_excl = rf.WindowObservation(
        observation_id="wo_ex",
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        condition_ids=["d1"],
        acquisition_setting="default",
        criterion="full_path_acq",
        support_mode="explicit_exclusion",
        centers_hz=[153e6],
        origin="measured",
        source_ref="Test Fixture",
        basis_revision=rev,
    )
    rec_fail = rf.evaluate_suite(
        base.model_copy(update={"verification_inputs": rf.VerificationInputs(window_observations=[*obs_pos, obs_excl])})
    )
    assert next(r for r in rec_fail.governing_rows if r.method == "instantaneous_window").status == rf.ComplianceStatus.FAIL

    verified_point = obs_excl.model_copy(update={
        "observation_id": "wo_single",
        "support_mode": "verified_centers",
        "observed_window_hz": 20e6,
    })
    dispute = rf.evaluate_suite(base.model_copy(update={
        "verification_inputs": rf.VerificationInputs(window_observations=[*obs_pos, obs_excl, verified_point]),
    }))
    window = next(row for row in dispute.governing_rows if row.method == "instantaneous_window")
    assert window.status == rf.ComplianceStatus.UNEVALUATED
    assert window.details["per_condition"]["d1"]["disputed"] == [(153e6, 153e6)]

    from corede.render import plot_suite_coverage_layers

    fig = plot_suite_coverage_layers(dispute, "s1")
    assert any(trace.name == "Window Disputed" and tuple(trace.x) == (153.0,) for trace in fig.data)
    assert not any("No centered instantaneous window" in annotation.text for annotation in fig.layout.annotations)

    exhaustive = obs_pos[0].model_copy(update={
        "observation_id": "wo_exhaustive", "support_mode": "exhaustive_support_bound",
    })
    bound_record = rf.evaluate_suite(base.model_copy(update={
        "verification_inputs": rf.VerificationInputs(window_observations=[obs_pos[0], exhaustive]),
    }))
    bound_row = next(row for row in bound_record.governing_rows if row.method == "instantaneous_window")
    bound = bound_row.details["per_condition"]["d1"]
    assert bound["supported"] == [(100e6, 152e6)]
    assert not bound["disputed"]
    assert bound["excluded"][0][0] > 152e6


def test_review_p1_2_p1_4_p2_1_regressions() -> None:
    """Regressions for misconnected interface, driver mode, ungrouped/wide window obs, and joint gap."""
    base = _base_two_rx_suite(
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1)
        ]
    )

    # P1-2a: Allocation referencing interface connected to inst_b while instance_id is inst_a -> ValueError
    bad_data = base.model_dump(mode="python")
    bad_data["allocations"] = [
        rf.Allocation(
            allocation_id="a_bad",
            service_id="s1",
            instance_id="inst_a",
            interface_id="if_b",
            eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)],
            priority=1,
        ).model_dump(mode="python")
    ]
    with pytest.raises(ValueError, match="assigns instance"):
        rf.SystemSuite.model_validate(bad_data)

    # P1-2b: Inactive driver_resource_id makes allocation ineligible
    if_drv = rf.SystemInterface(
        interface_id="if_a",
        label="If A",
        target_instance_id="inst_a",
        driver_resource_id="inst_b",
        direct_plane_correspondence={"p_ant": "p_ant"},
    )
    cfg_drv_off = base.configurations[0].model_copy(update={"instance_modes": {"inst_a": "active", "inst_b": "standby"}})
    s_drv = base.model_copy(
        update={
            "interfaces": [if_drv, base.interfaces[1], base.interfaces[2]],
            "configurations": [cfg_drv_off],
        }
    )
    rec_drv = rf.evaluate_suite(s_drv)
    assert not rec_drv.routing_by_service["s1"].is_fully_allocated
    assert rec_drv.routing_by_service["s1"].uncovered_spans or rec_drv.routing_by_service["s1"].unresolved_spans

    # P1-4a: Two ungrouped intervals [85, 150] and [150, 220] must NOT merge before shrinking for 20 MHz window
    ws = rf.WindowSpec(occupied_width_hz=20e6, edge_guard_hz=0.0, acceptance_criterion="full_path_acq", required_condition_ids=["d1"])
    s_win = _base_two_rx_suite(
        window_spec=ws,
        allocs=[
            rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1)
        ],
    )
    rev = rf.compute_window_basis_revision(
        s_win,
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        criterion="full_path_acq",
        acquisition_setting="default",
        condition_ids=["d1"],
    )
    wo_lo = rf.WindowObservation(
        observation_id="wo_lo",
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        condition_ids=["d1"],
        acquisition_setting="default",
        criterion="full_path_acq",
        support_mode="usable_rf_intervals",
        intervals_hz=[rf.FreqIntervalHz(f_min_hz=85e6, f_max_hz=150e6)],
        origin="measured",
        basis_revision=rev,
    )
    wo_hi = rf.WindowObservation(
        observation_id="wo_hi",
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        condition_ids=["d1"],
        acquisition_setting="default",
        criterion="full_path_acq",
        support_mode="usable_rf_intervals",
        intervals_hz=[rf.FreqIntervalHz(f_min_hz=150e6, f_max_hz=220e6)],
        origin="measured",
        basis_revision=rev,
    )
    rec_unmerged = rf.evaluate_suite(s_win.model_copy(update={"verification_inputs": rf.VerificationInputs(window_observations=[wo_lo, wo_hi])}))
    assert next(r for r in rec_unmerged.governing_rows if r.method == "instantaneous_window").status == rf.ComplianceStatus.UNEVALUATED

    # P1-4b: 40 MHz exclusion does NOT fail a 20 MHz window
    wo_wide_ex = rf.WindowObservation(
        observation_id="wo_wide_ex",
        instance_id="inst_a",
        interface_id="if_a",
        config_id="cfg_1",
        plane_id="p_ant",
        condition_ids=["d1"],
        acquisition_setting="default",
        criterion="full_path_acq",
        support_mode="explicit_exclusion",
        observed_window_hz=40e6,
        centers_hz=[150e6],
        origin="measured",
        basis_revision=rev,
    )
    rec_wide_ex = rf.evaluate_suite(s_win.model_copy(update={"verification_inputs": rf.VerificationInputs(window_observations=[wo_lo, wo_hi, wo_wide_ex])}))
    assert next(r for r in rec_wide_ex.governing_rows if r.method == "instantaneous_window").status == rf.ComplianceStatus.UNEVALUATED

    # P1-4c: Losing path exclusion at 150 MHz does NOT fail seam owned by winning path
    s_seam = _base_two_rx_suite(
        window_spec=ws,
        allocs=[
            rf.Allocation(allocation_id="a_lo", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=150e6)], priority=1),
            rf.Allocation(allocation_id="a_hi", service_id="s1", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=150e6, f_max_hz=200e6)], priority=2),
        ],
    )
    rev_a = rf.compute_window_basis_revision(s_seam, instance_id="inst_a", interface_id="if_a", config_id="cfg_1", plane_id="p_ant", criterion="full_path_acq", acquisition_setting="default", condition_ids=["d1"])
    rev_b = rf.compute_window_basis_revision(s_seam, instance_id="inst_b", interface_id="if_b", config_id="cfg_1", plane_id="p_ant", criterion="full_path_acq", acquisition_setting="default", condition_ids=["d1"])
    obs_seam = [
        rf.WindowObservation(observation_id="w_a", instance_id="inst_a", interface_id="if_a", config_id="cfg_1", plane_id="p_ant", condition_ids=["d1"], criterion="full_path_acq", support_mode="usable_rf_intervals", intervals_hz=[rf.FreqIntervalHz(f_min_hz=85e6, f_max_hz=165e6)], origin="measured", source_ref="Test Fixture", basis_revision=rev_a),
        rf.WindowObservation(observation_id="w_a_ex", instance_id="inst_a", interface_id="if_a", config_id="cfg_1", plane_id="p_ant", condition_ids=["d1"], criterion="full_path_acq", support_mode="explicit_exclusion", centers_hz=[150e6], origin="measured", source_ref="Test Fixture", basis_revision=rev_a),
        rf.WindowObservation(observation_id="w_b", instance_id="inst_b", interface_id="if_b", config_id="cfg_1", plane_id="p_ant", condition_ids=["d1"], criterion="full_path_acq", support_mode="usable_rf_intervals", intervals_hz=[rf.FreqIntervalHz(f_min_hz=135e6, f_max_hz=215e6)], origin="measured", source_ref="Test Fixture", basis_revision=rev_b),
    ]
    rec_seam = rf.evaluate_suite(s_seam.model_copy(update={"verification_inputs": rf.VerificationInputs(window_observations=obs_seam)}))
    assert next(r for r in rec_seam.governing_rows if r.method == "instantaneous_window").status == rf.ComplianceStatus.PASS

    # P2-1: Joint acquisition remains UNEVALUATED when one simultaneous service has an allocation gap
    s_base = _base_two_rx_suite(acq_mode="simultaneous_independent")
    svc2 = s_base.brief.services[0].model_copy(update={"service_id": "s2", "label": "Svc 2"})
    s_joint_base = s_base.model_copy(
        update={
            "brief": s_base.brief.model_copy(update={"services": [s_base.brief.services[0], svc2]}),
            "allocations": [
                rf.Allocation(allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1),
                rf.Allocation(allocation_id="a2", service_id="s2", instance_id="inst_b", interface_id="if_b", eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=125e6)], priority=1),
            ],
        }
    )
    j_rev = rf.compute_joint_acquisition_basis_revision(
        s_joint_base,
        case_id="c1",
        config_id="cfg_1",
        path_pairs=[("inst_a", "if_a"), ("inst_b", "if_b")],
        shared_resource_ids=[],
        condition_ids=["d1"],
    )
    s_joint = s_joint_base.model_copy(
        update={
            "verification_inputs": rf.VerificationInputs(
                joint_acquisition_declarations=[
                    rf.JointAcquisitionDeclaration(
                        declaration_id="jd1",
                        case_id="c1",
                        condition_ids=["d1"],
                        config_id="cfg_1",
                        path_pairs=[("inst_a", "if_a"), ("inst_b", "if_b")],
                        outcome="supported",
                        origin="measured",
                        basis_revision=j_rev,
                    )
                ]
            ),
        }
    )
    rec_joint = rf.evaluate_suite(s_joint)
    assert next(r for r in rec_joint.governing_rows if r.method == "joint_acquisition").status == rf.ComplianceStatus.UNEVALUATED


def test_case_qualified_window_does_not_credit_a_different_dwell() -> None:
    window = rf.WindowSpec(
        occupied_width_hz=20e6, acceptance_criterion="full_path_acq", required_condition_ids=["d1"],
    )
    allocation = rf.Allocation(
        allocation_id="a1", service_id="s1", instance_id="inst_a", interface_id="if_a",
        eligible_intervals_hz=[rf.FreqIntervalHz(f_min_hz=100e6, f_max_hz=200e6)], priority=1,
    )
    initial = _base_two_rx_suite(allocs=[allocation], window_spec=window)
    hot_case = rf.OperatingCase(
        case_id="hot", label="Hot",
        conditions=[rf.OperatingCondition(condition_id="d1", label="Hot dwell", temp_c=85)],
    )
    suite = initial.model_copy(update={
        "brief": initial.brief.model_copy(update={
            "cases": [*initial.brief.cases, hot_case],
            "services": [*initial.brief.services, initial.brief.services[0].model_copy(update={
                "service_id": "hot_svc", "case_id": "hot",
            })],
        }),
        "case_assignments": [*initial.case_assignments, rf.CaseAssignment(case_id="hot", config_id="cfg_1")],
        "allocations": [allocation, allocation.model_copy(update={"allocation_id": "hot_route", "service_id": "hot_svc"})],
    })
    scope = {
        "instance_id": "inst_a", "interface_id": "if_a", "config_id": "cfg_1",
        "plane_id": "p_ant", "criterion": "full_path_acq", "acquisition_setting": "default", "condition_ids": ["d1"],
    }
    legacy = rf.WindowObservation(
        observation_id="win", **scope, support_mode="usable_rf_intervals",
        intervals_hz=[rf.FreqIntervalHz(f_min_hz=90e6, f_max_hz=210e6)],
        origin="engineering_judgment", source_ref="25 C fixture only",
        basis_revision=rf.compute_window_basis_revision(suite, **scope),
    )
    qualified = legacy.model_copy(update={
        "case_id": "c1", "basis_revision": rf.compute_window_basis_revision(suite, **scope, case_id="c1"),
    })

    def statuses(observation: rf.WindowObservation) -> dict[str | None, rf.ComplianceStatus]:
        captured = suite.model_copy(update={
            "verification_inputs": rf.VerificationInputs(window_observations=[observation]),
        })
        assert rf.SystemSuite.model_validate(captured) is captured
        return {
            row.service_id: row.status for row in rf.evaluate_suite(captured).governing_rows
            if row.method == "instantaneous_window"
        }

    assert statuses(legacy) == {
        "s1": rf.ComplianceStatus.UNEVALUATED, "hot_svc": rf.ComplianceStatus.UNEVALUATED,
    }
    assert statuses(qualified) == {
        "s1": rf.ComplianceStatus.PASS, "hot_svc": rf.ComplianceStatus.UNEVALUATED,
    }
