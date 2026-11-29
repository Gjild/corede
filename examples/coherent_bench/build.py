"""Generate the reference SystemSuite and its crossover alternative."""

from __future__ import annotations

import argparse
from pathlib import Path

from corede import engine as rf

from .receivers import BOARDS, GHZ, MHZ, NARROW_OCCUPIED_HZ, RBW_HZ, SNR_DB, TEMPS_C, WIDE_OCCUPIED_HZ, Board, receiver

SWEEP_SPAN = (5 * MHZ, 18 * GHZ)
WIDE_SPAN = (100 * MHZ, SWEEP_SPAN[1])
CROSSOVERS_A = (1.0 * GHZ, 6.15 * GHZ)
CROSSOVERS_B = (1.05 * GHZ, 6.25 * GHZ)
SOURCE_REF = "example_requirements"
WINDOW_CRITERION = "Single-dwell unaliased acquisition of the complete guarded window with at most 2 dB gain variation and no ADC clipping"
POWER_W = {"direct": 9.0, "mid": 12.0, "high": 28.0, "clock": 4.0, "digital": 17.0}


def interval(low_hz: float, high_hz: float) -> rf.FreqIntervalHz:
    return rf.FreqIntervalHz(f_min_hz=low_hz, f_max_hz=high_hz)


def sample_range(low_hz: float, high_hz: float, count: int) -> rf.FreqGridRange:
    return rf.FreqGridRange(f_min_hz=low_hz, f_max_hz=high_hz, n_points=count)


def nominal_condition(label: str) -> rf.OperatingCondition:
    return rf.OperatingCondition(condition_id="nominal", label=label, temp_c=25.0, supply_v=12.0)


def window(occupied_hz: float, guard_hz: float) -> rf.WindowSpec:
    return rf.WindowSpec(
        occupied_width_hz=occupied_hz, edge_guard_hz=guard_hz, acceptance_criterion=WINDOW_CRITERION,
        required_condition_ids=["nominal"], evidence_policy="measured_only",
    )


def concurrent_service(board: Board) -> rf.Service:
    return rf.Service(
        service_id=f"concurrent_{board.key}", case_id="concurrent", label=f"{board.label} independent capture",
        required_intervals_hz=[interval(board.reference_hz - 10 * MHZ, board.reference_hz + 10 * MHZ)],
        required_plane_id=f"{board.key}_input", joint_acquisition_condition_ids=["nominal"],
        joint_acquisition_policy="measured_only", window_spec=window(WIDE_OCCUPIED_HZ, 5 * MHZ),
    )


def sampled_requirements() -> list[rf.SampledTargetRequirement]:
    # These scopes belong to the brief. A candidate moving a route seam cannot move a target.
    scopes = ((SWEEP_SPAN[0], GHZ), (GHZ, 6.15 * GHZ), (6.15 * GHZ, SWEEP_SPAN[1]))
    return [
        rf.SampledTargetRequirement(
            requirement_id=f"{metric.lower()}_{board.key}", label=f"{board.label} region {metric}",
            service_id="survey", metric=metric, limit=limit, scope_intervals_hz=[interval(*span)],
            admit_estimated=True, source_ref=SOURCE_REF,
        )
        for board, span in zip(BOARDS, scopes, strict=True)
        for metric, limit in [("MDS", board.mds_dbm), ("SFDR3", board.sfdr3_db)]
    ]


def brief() -> rf.SuiteBrief:
    return rf.SuiteBrief(
        brief_id="brf_wideband_example", source_revision="Wideband instrumentation example v1",
        engineering_question="Which overlapping tuning partition gives better sampled margins while preserving the same window, coherence and chassis obligations?",
        source_documents=[
            rf.SourceDocumentRef(
                doc_id=SOURCE_REF, label="Wideband coherent example brief", ref="README.md",
                revision="1", note="Illustrative laboratory acceptance criteria.",
            ),
        ],
        physical_planes=[
            rf.PhysicalRFPlane(
                plane_id="launch", label="Moved calibrated test-lead plane",
                description="Directly mates to the selected 50 Ω board input in a separate dwell.",
            ),
            *[rf.PhysicalRFPlane(plane_id=f"{board.key}_input", label=f"{board.label} native 50 Ω input") for board in BOARDS],
        ],
        chassis_boundary=rf.ChassisBoundary(
            boundary_id="chassis", label="12 V DC chassis inlet",
            description="Three RF boards, shared clocks and waveform acquisition backplane. External sources and launch cables are outside the DC boundary.",
        ),
        cases=[
            rf.OperatingCase(
                case_id="survey", label="Stepped frequency characterization", sampled_temp_corners_c=list(TEMPS_C),
                conditions=[nominal_condition("25 °C stepped dwell")],
            ),
            rf.OperatingCase(
                case_id="concurrent", label="Concurrent three-board waveform capture",
                acquisition_mode="simultaneous_independent", conditions=[nominal_condition("25 °C concurrent capture")],
            ),
        ],
        services=[
            rf.Service(
                service_id="survey", case_id="survey", label="5 MHz–18 GHz tuning and narrow-window characterization",
                required_intervals_hz=[interval(*SWEEP_SPAN)], required_plane_id="launch",
                sample_grid=rf.SampleGridSpec(
                    ranges=[
                        sample_range(5 * MHZ, 100 * MHZ, 8), sample_range(100 * MHZ, GHZ, 19),
                        sample_range(GHZ, 6.15 * GHZ, 34), sample_range(6.15 * GHZ, 18 * GHZ, 37),
                    ],
                    explicit_freqs_hz=[*CROSSOVERS_A, *CROSSOVERS_B, 1_025 * MHZ, 6_200 * MHZ],
                ),
                rbw_hz=RBW_HZ, rtbw_hz=NARROW_OCCUPIED_HZ, ref_snr_db=SNR_DB, linearity_mode="coherent",
                source_noise_basis=rf.SourceNoiseBasis(
                    source_mode="nominal_50ohm", noise_mode="nominal_290k", stimulus_mode="brief_explicit", p_avail_s_dbm=-75.0,
                ),
                window_spec=window(NARROW_OCCUPIED_HZ, 0.25 * MHZ),
            ),
            rf.Service(
                service_id="wide", case_id="survey", label="100 MHz–18 GHz wide-window characterization",
                required_intervals_hz=[interval(*WIDE_SPAN)], required_plane_id="launch",
                window_spec=window(WIDE_OCCUPIED_HZ, 5 * MHZ),
            ),
            *[concurrent_service(board) for board in BOARDS],
        ],
        requirements=[
            *sampled_requirements(),
            rf.StaticHandoffRequirement(
                requirement_id="seam_mds", label="Static MDS change at each route crossover",
                service_id="survey", handoff_scope="every_change", check_kind="metric_step", metric="MDS",
                max_abs_step=2.5, admit_estimated=True, source_ref=SOURCE_REF,
            ),
            rf.StaticHandoffRequirement(
                requirement_id="seam_wide", label="110 MHz guarded capture on both sides of each crossover",
                service_id="wide", handoff_scope="every_change", check_kind="window", measured_only=True, source_ref=SOURCE_REF,
            ),
            rf.ChassisPowerRequirement(
                requirement_id="power", label="Steady-state chassis draw", boundary_id="chassis", max_power_w=75.0,
                case_condition_scopes={"survey": ["nominal"], "concurrent": ["nominal"]}, source_ref=SOURCE_REF,
            ),
            rf.ExternalObligationRequirement(
                requirement_id="coherence", label="Residual relative gain and phase after calibration",
                scope_description="Each board at 0, 25 and 55 °C and in both gain states",
                description="Target residual magnitude spread ≤ 0.5 dB and phase spread ≤ 3° within the occupied window after bench calibration.",
                reason="Needs a split reference waveform and repeat captures across gain settings, retuning, temperature, and elapsed time.",
                source_ref=SOURCE_REF,
            ),
            rf.ExternalObligationRequirement(
                requirement_id="phase_transfer", label="Phase transfer across the route crossovers",
                case_id="survey", service_id="wide", scope_description="Same reference stimulus connected to both paths at each crossover",
                reason="Member coherence is relative within a board. Cross-board transfer and its repeatability need a shared test reference.",
                source_ref=SOURCE_REF,
            ),
            rf.ExternalObligationRequirement(
                requirement_id="headroom", label="ADC headroom, image and alias characterization",
                scope_description="All three boards with the named conducted bench stimuli and gain states",
                description="At least 6 dB modeled ADC peak headroom under the declared stimulus, followed by an instrumented verification of the usable capture window.",
                reason="Member headroom and frequency-plan screens have limited stimulus and corner scope. No governing suite-wide model or bench record is attached.",
                source_ref=SOURCE_REF,
            ),
        ],
    )


def partition(crossovers_hz: tuple[float, float]) -> tuple[list[rf.Allocation], list[rf.Handoff]]:
    allocations = []
    handoffs = []
    for service_id, start_hz in [("survey", SWEEP_SPAN[0]), ("wide", WIDE_SPAN[0])]:
        edges = (start_hz, *crossovers_hz, SWEEP_SPAN[1])
        for index, board in enumerate(BOARDS):
            allocations.append(rf.Allocation(
                allocation_id=f"{service_id}_{board.key}", service_id=service_id, instance_id=board.key,
                interface_id=f"patch_{board.key}", eligible_intervals_hz=[interval(edges[index], edges[index + 1])],
                priority=10 * (index + 1),
            ))
        for index, seam_hz in enumerate(crossovers_hz):
            from_board, to_board = BOARDS[index], BOARDS[index + 1]
            handoffs.append(rf.Handoff(
                handoff_id=f"{service_id}_{from_board.key}_{to_board.key}", service_id=service_id, seam_freq_hz=seam_hz,
                from_allocation_id=f"{service_id}_{from_board.key}", to_allocation_id=f"{service_id}_{to_board.key}",
            ))
    return allocations, handoffs


def board_interfaces(board: Board) -> list[rf.SystemInterface]:
    native = f"{board.key}_input"
    return [
        rf.SystemInterface(
            interface_id=f"patch_{board.key}", label=f"Calibrated launch to {board.label}", target_instance_id=board.key,
            exposed_plane_ids=[native, "launch"], direct_plane_correspondence={native: "launch"},
        ),
        rf.SystemInterface(
            interface_id=f"dedicated_{board.key}", label=f"Dedicated {board.label} lead", target_instance_id=board.key,
            exposed_plane_ids=[native], direct_plane_correspondence={native: native},
        ),
        rf.SystemInterface(
            interface_id=f"clock_{board.key}", label=f"Clock to {board.label}", role="clk_dist", driver_resource_id="clock",
            internal_attachment=rf.InternalAttachment(instance_id=board.key, stage_id="adc", port="clk"),
        ),
        rf.SystemInterface(
            interface_id=f"capture_{board.key}", label=f"{board.label} digital output", role="aux", target_instance_id=board.key,
            internal_attachment=rf.InternalAttachment(instance_id=board.key, stage_id="adc", port="out"),
        ),
    ]


def configuration(*, concurrent: bool) -> rf.OperatingConfiguration:
    return rf.OperatingConfiguration(
        config_id="parallel_capture" if concurrent else "stepped_dwell",
        label="Independent leads and 12 dB pad" if concurrent else "Repatched lead and nominal gain",
        instance_modes={board.key: "active" for board in BOARDS},
        resource_modes={"clock": "active", "digital": "active"},
        instance_rf_states={board.key: "headroom" if concurrent else "sensitivity" for board in BOARDS},
        interface_availability={
            **{f"patch_{board.key}": "unavailable" if concurrent else "available" for board in BOARDS},
            **{f"dedicated_{board.key}": "available" if concurrent else "unavailable" for board in BOARDS},
            **{f"{kind}_{board.key}": "available" for kind in ("clock", "capture") for board in BOARDS},
        },
    )


def power_entries(suite: rf.SystemSuite) -> list[rf.ChassisPowerEntry]:
    entries = []
    for assignment in suite.case_assignments:
        for owner_id, watts in POWER_W.items():
            allocated_watts = watts + 4.0 if assignment.case_id == "concurrent" and owner_id == "digital" else watts
            entry = rf.ChassisPowerEntry(
                entry_id=f"power_{assignment.case_id}_{owner_id}", scope_kind="owner", boundary_id="chassis",
                owner_id=owner_id, config_id=assignment.config_id, case_id=assignment.case_id,
                condition_ids=["nominal"], bound_kind="nominal", power_w=allocated_watts,
                origin="engineering_judgment", source_ref=SOURCE_REF,
            )
            entry.basis_revision = rf.compute_power_basis_revision(
                suite, boundary_id=entry.boundary_id, config_id=entry.config_id, scope_kind=entry.scope_kind,
                owner_id=owner_id, condition_ids=entry.condition_ids, case_id=entry.case_id,
            )
            entries.append(entry)
    return entries


def baseline() -> rf.SystemSuite:
    system_brief = brief()
    allocations, handoffs = partition(CROSSOVERS_A)
    allocations.extend(
        rf.Allocation(
            allocation_id=service.service_id, service_id=service.service_id, instance_id=board.key,
            interface_id=f"dedicated_{board.key}", eligible_intervals_hz=service.required_intervals_hz,
        )
        for board, service in zip(BOARDS, system_brief.services[2:], strict=True)
    )
    suite = rf.SystemSuite(
        suite_id="suite_wideband_a", lineage_id="lin_wideband", name="Wideband coherent bench A · 1.00 and 6.15 GHz crossovers",
        brief=system_brief, designs=[receiver(board) for board in BOARDS],
        instances=[
            rf.ReceiverInstance(
                instance_id=board.key, definition_id=f"def_{board.key}", label=f"{board.label} · {board.channels} channels",
                native_plane_id=f"{board.key}_input", chassis_membership="included",
            )
            for board in BOARDS
        ],
        resources=[
            rf.SharedResource(
                resource_id="clock", label="Shared reference, 3 GHz sampling clock and sync", kind="clock",
                chassis_membership="included", metadata={"sample_clock_hz": 3 * GHZ, "frequency_reference_hz": 10 * MHZ},
            ),
            rf.SharedResource(resource_id="digital", label="Waveform acquisition and control", kind="digital", chassis_membership="included"),
        ],
        interfaces=[interface for board in BOARDS for interface in board_interfaces(board)],
        configurations=[configuration(concurrent=False), configuration(concurrent=True)],
        case_assignments=[rf.CaseAssignment(case_id="survey", config_id="stepped_dwell"),
                          rf.CaseAssignment(case_id="concurrent", config_id="parallel_capture")],
        allocations=allocations, handoffs=handoffs,
    )
    return suite.model_copy(update={"verification_inputs": rf.VerificationInputs(chassis_power_entries=power_entries(suite))})


def alternative(suite: rf.SystemSuite) -> rf.SystemSuite:
    fork = rf.fork_system_suite(suite, new_name="Wideband coherent bench B · 1.05 and 6.25 GHz crossovers")
    allocations, handoffs = partition(CROSSOVERS_B)
    return fork.model_copy(update={
        "suite_id": "suite_wideband_b",
        "allocations": allocations + [route for route in fork.allocations if route.service_id.startswith("concurrent_")],
        "handoffs": handoffs,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory for the two editable SystemSuite files")
    args = parser.parse_args()
    suite_a = baseline()
    for name, suite in [("a", suite_a), ("b", alternative(suite_a))]:
        print(rf.save_system_suite(suite, args.output_dir / f"bench-{name}.corede-suite.json"))


if __name__ == "__main__":
    main()
