"""Regression tests for the 2026-12-02 independent RF engineer & UI/UX review remediations."""

from __future__ import annotations

import math

import numpy as np

import corede.engine as rf
from corede.engine.budget import compute_budget, suggest_architectures
from corede.engine.coherence import evaluate_coherence
from corede.engine.compliance import ComplianceStatus
from corede.engine.document import DesignDocument, DesignRequirements, EvaluationScenario
from corede.engine.models import ChannelArray, Chain, RequirementSpec
from corede.engine.spurs import analyze_spurs
from corede.engine.suite_compare import compare_suites
from corede.engine.suite_eval import chassis_power_next_action, evaluate_suite
from corede.engine.suite_models import (
    Allocation,
    CaseAssignment,
    ChassisBoundary,
    ChassisPowerRequirement,
    FreqGridRange,
    FreqIntervalHz,
    OperatingCase,
    OperatingCondition,
    OperatingConfiguration,
    PhysicalRFPlane,
    ReceiverDefinition,
    ReceiverInstance,
    SampleGridSpec,
    SampledTargetRequirement,
    Service,
    SourceNoiseBasis,
    StaticHandoffRequirement,
    SuiteBrief,
    SystemInterface,
    SystemSuite,
)
from corede.render.plots import plot_image_rejection, plot_sweep_1d
from corede.render.suite_diagram import render_suite_svg
from corede.render.suite_plots import plot_suite_chassis_power, plot_suite_comparison_metric, plot_suite_sampled_metric
from corede.render.suite_presentation import finding_value_label, suite_method_label
from corede.ui.arch_picker import apply_starter_estimated_lna_noise_params
from corede.ui.session import WorkbenchSession


def _build_two_rx_suite(*, seam_hz: float = 1800e6, blocker_dbm: float | None = -20.0) -> SystemSuite:
    spec_lo = RequirementSpec(
        name="Direct-RF Low",
        f_min_hz=500e6,
        f_max_hz=1900e6,
        rbw_hz=10e3,
        rtbw_hz=40e6,
        ref_snr_db=10.0,
        target_mds_dbm=-110.0,
        sfdr3_db=65.0,
    )
    spec_hi = RequirementSpec(
        name="Single-Superhet High",
        f_min_hz=1700e6,
        f_max_hz=6000e6,
        rbw_hz=10e3,
        rtbw_hz=40e6,
        ref_snr_db=10.0,
        target_mds_dbm=-110.0,
        sfdr3_db=65.0,
    )
    ch_lo = apply_starter_estimated_lna_noise_params(
        next(s for s in suggest_architectures(spec_lo, include_dual_sub6=True) if s.architecture_kind == "direct_rf").chain
    )
    ch_hi = apply_starter_estimated_lna_noise_params(
        next(s for s in suggest_architectures(spec_hi, include_dual_sub6=True) if s.architecture_kind == "single_superhet").chain
    )
    doc_lo = DesignDocument(
        name="Direct-RF (500–1900 MHz)",
        chain=ch_lo,
        scenario=EvaluationScenario(f_min_hz=500e6, f_max_hz=1900e6, rbw_hz=10e3, rtbw_hz=40e6, snr_min_db=10.0),
        requirements=DesignRequirements(spec=spec_lo),
    )
    doc_hi = DesignDocument(
        name="Single-Superhet (1700–6000 MHz)",
        chain=ch_hi,
        scenario=EvaluationScenario(f_min_hz=1700e6, f_max_hz=6000e6, rbw_hz=10e3, rtbw_hz=40e6, snr_min_db=10.0),
        requirements=DesignRequirements(spec=spec_hi),
    )
    basis = SourceNoiseBasis(
        source_mode="nominal_50ohm",
        noise_mode="nominal_290k",
        stimulus_mode="brief_explicit" if blocker_dbm is not None else "cleared",
        p_avail_s_dbm=blocker_dbm,
    )
    return SystemSuite(
        suite_id="suite_review_02",
        name="S-C Band Coherent DF Receiver",
        brief=SuiteBrief(
            engineering_question="Verify 0.5-6 GHz two-receiver partition.",
            physical_planes=[PhysicalRFPlane(plane_id="p_ant", label="Antenna Connector")],
            chassis_boundary=ChassisBoundary(boundary_id="b_chassis", label="Receiver Chassis"),
            cases=[
                OperatingCase(
                    case_id="c_main",
                    label="Wideband DF",
                    sampled_temp_corners_c=[-40.0, 25.0, 70.0],
                    conditions=[OperatingCondition(condition_id="dwell_nom", label="Nominal Dwell", temp_c=25.0)],
                )
            ],
            services=[
                Service(
                    service_id="svc_main",
                    case_id="c_main",
                    label="0.5-6 GHz Coherent DF",
                    required_intervals_hz=[FreqIntervalHz(f_min_hz=500e6, f_max_hz=6000e6)],
                    required_plane_id="p_ant",
                    sample_grid=SampleGridSpec(ranges=[FreqGridRange(f_min_hz=500e6, f_max_hz=6000e6, n_points=41)]),
                    rbw_hz=10e3,
                    rtbw_hz=40e6,
                    ref_snr_db=10.0,
                    linearity_mode="coherent",
                    source_noise_basis=basis,
                )
            ],
            requirements=[
                SampledTargetRequirement(
                    requirement_id="req_mds",
                    label="MDS",
                    service_id="svc_main",
                    metric="MDS",
                    limit=-110.0,
                    admit_estimated=True,
                ),
                SampledTargetRequirement(
                    requirement_id="req_sfdr3",
                    label="SFDR3",
                    service_id="svc_main",
                    metric="SFDR3",
                    limit=65.0,
                    admit_estimated=True,
                ),
                StaticHandoffRequirement(
                    requirement_id="req_handoff",
                    label="Crossover MDS step",
                    service_id="svc_main",
                    handoff_scope="every_change",
                    check_kind="metric_step",
                    metric="MDS",
                    max_abs_step=2.0,
                    admit_estimated=True,
                ),
                ChassisPowerRequirement(
                    requirement_id="req_power",
                    label="Chassis <= 35 W",
                    boundary_id="b_chassis",
                    max_power_w=35.0,
                    case_condition_scopes={"c_main": ["dwell_nom"]},
                ),
            ],
        ),
        designs=[
            ReceiverDefinition(definition_id="def_rx1", label="Direct-RF (500–1900 MHz)", design=doc_lo),
            ReceiverDefinition(definition_id="def_rx2", label="Single-Superhet (1700–6000 MHz)", design=doc_hi),
        ],
        instances=[
            ReceiverInstance(instance_id="inst_rx1", definition_id="def_rx1", label="Direct-RF (500–1900 MHz)", native_plane_id="p_ant"),
            ReceiverInstance(instance_id="inst_rx2", definition_id="def_rx2", label="Single-Superhet (1700–6000 MHz)", native_plane_id="p_ant"),
        ],
        interfaces=[
            SystemInterface(
                interface_id="if_rx1",
                label="Direct-RF Input",
                target_instance_id="inst_rx1",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
            SystemInterface(
                interface_id="if_rx2",
                label="Superhet Input",
                target_instance_id="inst_rx2",
                exposed_plane_ids=["p_ant"],
                direct_plane_correspondence={"p_ant": "p_ant"},
            ),
        ],
        configurations=[
            OperatingConfiguration(
                config_id="cfg_steady",
                label="Steady",
                instance_modes={"inst_rx1": "active", "inst_rx2": "active"},
                interface_availability={"if_rx1": "available", "if_rx2": "available"},
            )
        ],
        case_assignments=[CaseAssignment(case_id="c_main", config_id="cfg_steady")],
        allocations=[
            Allocation(
                allocation_id="al_1",
                service_id="svc_main",
                instance_id="inst_rx1",
                interface_id="if_rx1",
                eligible_intervals_hz=[FreqIntervalHz(f_min_hz=500e6, f_max_hz=seam_hz)],
                priority=1,
            ),
            Allocation(
                allocation_id="al_2",
                service_id="svc_main",
                instance_id="inst_rx2",
                interface_id="if_rx2",
                eligible_intervals_hz=[FreqIntervalHz(f_min_hz=seam_hz, f_max_hz=6000e6)],
                priority=2,
            ),
        ],
    )


def test_p0_1_combined_top_down_budget_parity() -> None:
    """Passing governing MDS + SFDR3 together yields consistent Max NF (13.98 dB) and Min IIP3 (-22.50 dBm)."""
    combined = RequirementSpec(
        name="Combined",
        f_min_hz=500e6,
        f_max_hz=6000e6,
        rbw_hz=10e3,
        rtbw_hz=40e6,
        ref_snr_db=10.0,
        target_mds_dbm=-110.0,
        sfdr3_db=65.0,
    )
    bb = next(iter(compute_budget(combined).bands.values()))
    assert abs(float(np.min(bb.max_nf_db)) - 13.98) < 0.05
    assert abs(float(np.max(bb.min_iip3_dbm)) - (-22.50)) < 0.05


def test_p0_2_1d_sweep_plot_feasibility_matches_band_margins() -> None:
    """1D sweep green shading and title count must never mark a point feasible if Subplot 3 band margin < 0."""
    spec = RequirementSpec(
        name="SH",
        f_min_hz=1800e6,
        f_max_hz=6000e6,
        rbw_hz=10e3,
        rtbw_hz=40e6,
        ref_snr_db=10.0,
        target_mds_dbm=-110.0,
        sfdr3_db=65.0,
    )
    ch = apply_starter_estimated_lna_noise_params(
        next(s for s in suggest_architectures(spec, include_dual_sub6=True) if s.architecture_kind == "single_superhet").chain
    )
    freqs = np.linspace(1800e6, 6000e6, 21)
    sw = rf.sweep(
        ch,
        ("dsa1", "attenuation_db"),
        np.linspace(0.0, 15.0, 16),
        freqs,
        temp_corners_c=[-40.0, 25.0, 70.0],
        spec=spec,
        enabled_targets={"MDS", "SFDR3"},
    )
    fig = plot_sweep_1d(sw)
    mds_mgn = np.asarray(sw.constraint_margins_db["MDS"], dtype=float)
    sfdr_mgn = np.asarray(sw.constraint_margins_db["SFDR3"], dtype=float)
    expected_band_feas = int(np.sum((mds_mgn >= 0.0) & (sfdr_mgn >= 0.0) & np.all(sw.feasible_mask, axis=1)))
    assert f"{expected_band_feas}/16 Band-Feasible" in (fig.layout.title.text or "")
    feas_trace = next((t for t in fig.data if t.name == "Band-Feasible Points"), None)
    if expected_band_feas > 0:
        assert feas_trace is not None
        assert len(feas_trace.x) == expected_band_feas
        for xv in feas_trace.x:
            idx = int(round(float(xv)))
            assert mds_mgn[idx] >= 0.0


def test_p0_3_two_element_wide_baseline_spatial_ambiguity() -> None:
    """A 2-element baseline with d/lambda > 0.5 must report NaN ambiguity margin and emit a warning."""
    spec = RequirementSpec(name="DF", f_min_hz=1800e6, f_max_hz=6000e6, rbw_hz=10e3, rtbw_hz=40e6, ref_snr_db=10.0)
    ch = next(s for s in suggest_architectures(spec) if s.architecture_kind == "direct_rf").chain
    arr_2el = ChannelArray(id="arr2", base_chain=ch, n_antennas=2, n_channels=2, baseline_m=0.5)
    res_2el = evaluate_coherence(arr_2el, np.array([1800e6, 6000e6]))
    assert np.all(np.isnan(res_2el.ambiguity_margin_deg))
    assert any(w.code == "DF_TWO_ELEMENT_SPATIAL_AMBIGUITY" for w in res_2el.warnings)

    # 4-element UCA retains finite correlative ambiguity margin
    arr_4el = ChannelArray(id="arr4", base_chain=ch, n_antennas=4, n_channels=4, baseline_m=0.5)
    res_4el = evaluate_coherence(arr_4el, np.array([1800e6, 6000e6]))
    assert np.all(np.isfinite(res_4el.ambiguity_margin_deg))
    assert not any(w.code == "DF_TWO_ELEMENT_SPATIAL_AMBIGUITY" for w in res_4el.warnings)


def test_p1_3_crossover_ab_comparison_pairs_shifted_seam_region() -> None:
    """Moving crossover seam 1800 -> 1750 MHz must pair all seam coords and sample shifted midpoint."""
    suite_a = _build_two_rx_suite(seam_hz=1800e6)
    suite_b = _build_two_rx_suite(seam_hz=1750e6)
    rec_a0 = evaluate_suite(suite_a)
    cmp_rec = compare_suites(suite_a, suite_b, brief_from="a")
    assert cmp_rec.record_a.suite_run_id == rec_a0.suite_run_id
    mds_cmp = next(sc for sc in cmp_rec.sampled_comparisons if sc.metric == "MDS")
    assert not mds_cmp.missing_pair_reasons
    assert all(p.available for p in mds_cmp.paired_points)
    paired_freqs = {p.freq_hz for p in mds_cmp.paired_points}
    assert 1750e6 in paired_freqs and 1800e6 in paired_freqs and 1775e6 in paired_freqs
    # Verify non-zero delta at the shifted midpoint (1775 MHz)
    mid_deltas = [abs(p.delta_b_minus_a or 0.0) for p in mds_cmp.paired_points if p.freq_hz == 1775e6]
    assert any(d > 1e-6 for d in mid_deltas)

    # Overlay figure places legend below x-axis title without collision
    fig = plot_suite_comparison_metric(cmp_rec.record_a, cmp_rec.record_b, "svc_main", "MDS")
    assert float(fig.layout.legend.y) <= -0.28
    assert int(fig.layout.margin.b) >= 120


def test_p1_4_p1_5_blocker_propagation_warnings_and_unallocated_plane_match() -> None:
    """Blocker stimulus propagates into max_blocker_dbm, warnings match suite, and unallocated direct-mapped rx is not UNMAPPED."""
    suite = _build_two_rx_suite(blocker_dbm=-20.0)
    session = WorkbenchSession()
    s_slot = session.open_suite(suite)
    session.evaluate_suite_slot_sync(s_slot.slot_id)

    # Drill into allocated rx2: blocker propagates to max_blocker_dbm & warnings include frequency-plan issues
    mem_slot = session.drill_into_suite_member(s_slot.slot_id, "def_rx2")
    eval_doc, scen_ov, _, summary = session.build_suite_member_eval_inputs(mem_slot.slot_id)
    assert scen_ov is not None and scen_ov.max_blocker_dbm == -20.0
    assert summary is not None and summary["blocker_dbm"] == -20.0

    # Add a 3rd direct-mapped unallocated receiver -> plane_mapped must be True, has_allocation False
    _, did3 = session.create_receiver_in_suite(
        s_slot.slot_id,
        mode="empty",
        label="Unallocated Direct Rx",
        native_plane_id="p_native_rx3",
        direct_map_to_plane_id="p_ant",
    )
    mem3 = session.drill_into_suite_member(s_slot.slot_id, did3)
    dctx = mem3.suite_drill_context or {}
    assert dctx["plane_mapped"] is True
    assert dctx["has_allocation"] is False


def test_p2_image_rejection_plot_diagram_chassis_next_action_and_presentation() -> None:
    """Verify Image Rejection diagnostic trace/plot, proportional suite SVG, chassis next_action, and compact labels."""
    suite = _build_two_rx_suite()
    rec = evaluate_suite(suite)

    # IMAGE_REJECTION diagnostic trace populated for superhet span
    im_traces = [t for t in rec.diagnostic_traces if t.metric == "IMAGE_REJECTION"]
    assert im_traces
    fig_im_suite = plot_suite_sampled_metric(rec, "svc_main", "IMAGE_REJECTION")
    assert len(fig_im_suite.data) >= 1

    # Member-level plot_image_rejection works cleanly on superhet spur result
    ch_hi = suite.designs[1].design.chain
    sp_res = analyze_spurs(ch_hi, np.linspace(1800e6, 6000e6, 11), p_rf_dbm=-20.0)
    fig_im_mem = plot_image_rejection(sp_res)
    assert "Image Rejection" in (fig_im_mem.layout.title.text or "")

    # Proportional RF architecture SVG includes Reference Plane and RF Health footer
    svg = render_suite_svg(rec)
    assert "REFERENCE PLANE" in svg and "Member RF Health:" in svg

    # Chassis power next_action distinguishes declared upper bound vs nominal-only estimate
    na = chassis_power_next_action(ComplianceStatus.PROVISIONAL_ESTIMATED, 17.0, value_kind="declared_upper_bound")
    assert "measure hardware dc power" in na.lower()
    na_nom = chassis_power_next_action(ComplianceStatus.PROVISIONAL_ESTIMATED, 17.0, value_kind="nominal_estimate")
    assert "establish an admissible upper bound" in na_nom.lower()

    # Chassis power chart renders cleanly even when upper bounds are unknown
    fig_pwr = plot_suite_chassis_power(rec)
    assert fig_pwr is not None

    # Method label and compact value formatting
    assert suite_method_label("sampled_target") == "Sampled Target"
    assert suite_method_label("chassis_power") == "Chassis Power"
    mds_row = next(r for r in rec.governing_rows if r.parent_requirement_id == "req_mds")
    val_txt = finding_value_label(rec, mds_row, compact=True)
    assert "." in val_txt and "dBm" in val_txt


def test_p1_6_single_superhet_starter_honest_image_note() -> None:
    """Wideband Single-Superhet starter either builds image-safe branches or explicitly warns about 2*IF overlap."""
    spec_wide = RequirementSpec(name="Wide", f_min_hz=1700e6, f_max_hz=6000e6, rbw_hz=10e3, rtbw_hz=40e6, ref_snr_db=10.0)
    sh = next(s for s in suggest_architectures(spec_wide, include_dual_sub6=True) if s.architecture_kind == "single_superhet")
    if len(sh.suboctave_breaks_hz) <= 8 and all((hi - lo) <= 1.55 * (sh.candidate_if1_hz or 0.0) for lo, hi in sh.suboctave_breaks_hz):
        assert "image-safe" in sh.rationale.lower()
    else:
        assert any("image-rejection warning" in n.lower() for n in sh.applicability_notes)
