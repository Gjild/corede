"""Guided 4-step New SystemSuite wizard for creating installed-system projects in the browser (UX-01).

Zero RF physics math: delegates strictly to ``WorkbenchSession`` and ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import uuid

from nicegui import ui

from corede.designs.presets.elint_dual_superhet import get_elint_presets
from corede.designs.presets.sub6_baseline import get_presets
from corede.ui.arch_picker import (
    apply_starter_estimated_lna_noise_params,
    preset_option_labels,
    render_architecture_suggestion_cards,
)
from corede.engine import (
    ADC,
    Allocation,
    CaseAssignment,
    Chain,
    ChassisBoundary,
    ChassisPowerEntry,
    ChassisPowerRequirement,
    DesignDocument,
    DesignRequirements,
    EvaluationScenario,
    ExternalObligationRequirement,
    FreqGridRange,
    FreqIntervalHz,
    Handoff,
    LNA,
    OperatingCase,
    OperatingCondition,
    OperatingConfiguration,
    ParameterProvenance,
    PhysicalRFPlane,
    ReceiverDefinition,
    ReceiverInstance,
    RequirementSpec,
    SampledTargetRequirement,
    SampleGridSpec,
    Service,
    SourceNoiseBasis,
    StaticHandoffRequirement,
    SuiteBrief,
    SystemInterface,
    SystemSuite,
    VerificationInputs,
    WindowSpec,
    compute_power_basis_revision,
    import_design_into_suite,
    preview_routing_edit,
    suggest_architectures,
)
from corede.engine.document import resize_coherence_channels
from corede.render.suite_presentation import frequency_mhz, path_center_plan_issues
from corede.ui.form_parsing import (
    parse_required_float,
    parse_required_int,
    parse_temp_corners,
    validate_freq_interval_mhz,
)
from corede.ui.session import OpenSuiteSlot, WorkbenchSession, build_preset_design_document
from corede.ui.suite_route_ui import describe_route_preview
from corede.ui.workspace_io import WorkspaceDirManager


@dataclass
class _WizardMemberEntry:
    definition_id: str
    label: str
    design: DesignDocument
    instance_id: str
    native_plane_id: str
    direct_map: bool = False
    chassis_membership: Literal["included", "excluded", "unresolved"] = "included"
    f_lo_mhz: Any = 2000.0
    f_hi_mhz: Any = 6000.0
    priority: Any = 1
    custom_route: bool = False
    custom_priority: bool = False
    custom_role: bool = False
    role: Literal["primary", "diagnostic"] = "primary"
    estimated_starter: bool = False
    unresolved_assets: list[Any] = field(default_factory=list)


def open_new_suite_wizard(
    session: WorkbenchSession,
    *,
    workspace_io: WorkspaceDirManager | None = None,
    on_created: Callable[[OpenSuiteSlot], None],
    on_evaluate: Callable[[str], None],
    modeled: bool = False,
) -> None:
    """Open the guided New SystemSuite dialog supporting workspace files, uploads, open slots, presets & starters."""
    state: dict[str, Any] = {
        "step": 1,
        "suite_name": "New SystemSuite",
        "question": "Can the proposed partition satisfy the required service and leave enough evidence to proceed?",
        "source_revision": "Rev A",
        "plane_id": "p_ant",
        "plane_label": "Antenna Connector",
        "use_chassis": True,
        "boundary_id": "b_chassis",
        "boundary_label": "Main Chassis",
        "max_power_w": 50.0,
        "seed_modeled_power": True,
        "case_id": "c_main",
        "case_label": "Steady Acquisition",
        "case_role": "required",
        "acq_mode": "separate_dwells",
        "corners_txt": "25",
        "cond_id": "dwell_nom",
        "cond_label": "Nominal Steady Dwell",
        "svc_id": "svc_main",
        "svc_label": "Primary Acquisition Service",
        "f_min_mhz": 2000.0,
        "f_max_mhz": 8000.0,
        "second_label": "Secondary Acquisition Service",
        "second_min_mhz": 2000.0,
        "second_max_mhz": 8000.0,
        "primary_tuner": None,
        "secondary_tuner": None,
        "rbw_khz": 1.0,
        "rtbw_mhz": 20.0,
        "snr_db": 10.0,
        "base_sample_points": 21,
        "linearity": "coherent",
        "enable_mds": True,
        "mds_limit_dbm": -110.0,
        "enable_sfdr3": False,
        "sfdr3_limit_db": 70.0,
        "add_ext_obligation": False,
        "ext_label": "Phase Continuity Obligation",
        "ext_reason": "Pending cross-receiver phase continuity evidence.",
        "create_handoff": True,
        "seam_mhz": 6000.0,
        "next_instance": 1,
        "from_instance": None,
        "to_instance": None,
        "seam_moved": False,
        "seam_check": "none",
        "seam_scope": "every_change",
        "seam_step_db": 1.0,
        "dwell_temp": 25.0,
        "window_width_mhz": 0.0,
        "window_guard_mhz": 0.0,
        "window_criterion": "",
        "window_measured": False,
        "source_mode": "member_antenna",
        "noise_mode": "member_antenna",
        "blocker_dbm": None,
        "members": [],
        "error": None,
    }
    presets = {**get_presets(), **get_elint_presets()}

    def _validate_step(step_num: int) -> list[str]:
        errs: list[str] = []
        if step_num == 1:
            if not str(state["plane_id"]).strip():
                errs.append("Required Plane ID cannot be blank.")
            if state["use_chassis"]:
                _, err_p = parse_required_float(state["max_power_w"], "Max Power (W)", ge=0.0)
                if err_p:
                    errs.append(err_p)
        elif step_num == 2:
            _, err_c = parse_temp_corners(state["corners_txt"])
            if err_c:
                errs.append(err_c)
            _, err_iv = validate_freq_interval_mhz(state["f_min_mhz"], state["f_max_mhz"], "Service Band")
            if err_iv:
                errs.append(err_iv)
            pts_v, err_pts = parse_required_int(state.get("base_sample_points", 21), "Base Sample Points")
            if err_pts:
                errs.append(err_pts)
            elif pts_v is not None and pts_v < 2:
                errs.append("Base Sample Points must be at least 2.")
            if state["acq_mode"] == "simultaneous_independent":
                _, second_issue = validate_freq_interval_mhz(
                    state["second_min_mhz"], state["second_max_mhz"], "Secondary service band"
                )
                if second_issue:
                    errs.append(second_issue)
            _, err_rbw = parse_required_float(state["rbw_khz"], "RBW (kHz)", gt=0.0)
            if err_rbw:
                errs.append(err_rbw)
            _, err_rtbw = parse_required_float(state["rtbw_mhz"], "RTBW (MHz)", gt=0.0)
            if err_rtbw:
                errs.append(err_rtbw)
            _, err_snr = parse_required_float(state["snr_db"], "Ref SNR (dB)")
            if err_snr:
                errs.append(err_snr)
            if state["enable_mds"]:
                _, err_mds = parse_required_float(state["mds_limit_dbm"], "MDS Max (dBm)")
                if err_mds:
                    errs.append(err_mds)
            if state["enable_sfdr3"]:
                _, err_sfdr = parse_required_float(state["sfdr3_limit_db"], "SFDR3 Min (dB)")
                if err_sfdr:
                    errs.append(err_sfdr)
            for key, label, minimum in (
                ("dwell_temp", "Dwell temperature (°C)", None),
                ("window_width_mhz", "Centered window (MHz)", 0.0),
                ("window_guard_mhz", "Window edge guard (MHz per side)", 0.0),
            ):
                _, err = parse_required_float(state[key], label, ge=minimum)
                if err:
                    errs.append(err)
            if state["window_width_mhz"] and not state["window_criterion"].strip():
                errs.append("Enter a window acceptance criterion.")
        elif step_num == 4:
            for m in state["members"]:
                native_id = m.native_plane_id.strip()
                if not m.direct_map and not native_id:
                    errs.append(f"{m.label}: Native Plane ID cannot be blank.")
                elif not m.direct_map and native_id == state["plane_id"].strip():
                    errs.append(f"{m.label}: use a separate native plane ID or explicitly confirm the same physical plane.")
                _, err_miv = validate_freq_interval_mhz(m.f_lo_mhz, m.f_hi_mhz, f"Route '{m.instance_id}'")
                if err_miv:
                    errs.append(err_miv)
                _, err_pri = parse_required_int(m.priority, f"Priority for '{m.instance_id}'")
                if err_pri:
                    errs.append(err_pri)
            if _handoff_pair() is not None and state["create_handoff"]:
                _, err_seam = parse_required_float(state["seam_mhz"], "Seam (MHz)", gt=0.0)
                if err_seam:
                    errs.append(err_seam)
        return errs

    def _build_suite_from_state() -> SystemSuite:
        all_errs: list[str] = []
        for s_n in (1, 2, 4):
            all_errs.extend(_validate_step(s_n))
        if all_errs:
            raise ValueError("; ".join(all_errs))

        p_id = str(state["plane_id"]).strip()
        p_lbl = str(state["plane_label"]).strip() or p_id
        planes = [PhysicalRFPlane(plane_id=p_id, label=p_lbl)]
        members: list[_WizardMemberEntry] = list(state["members"])
        seen_planes = {p_id}
        for m in members:
            np_id = p_id if m.direct_map else m.native_plane_id.strip()
            if np_id not in seen_planes:
                planes.append(PhysicalRFPlane(plane_id=np_id, label=f"{m.label} Native Plane"))
                seen_planes.add(np_id)

        corners, _ = parse_temp_corners(state["corners_txt"])
        assert corners is not None
        cond_id = str(state["cond_id"]).strip() or "dwell_nom"
        case_id = str(state["case_id"]).strip() or "c_main"
        svc_id = str(state["svc_id"]).strip() or "svc_main"
        iv_pair, _ = validate_freq_interval_mhz(state["f_min_mhz"], state["f_max_mhz"], "Service Band")
        assert iv_pair is not None
        f_lo = iv_pair[0] * 1e6
        f_hi = iv_pair[1] * 1e6
        simultaneous = state["acq_mode"] == "simultaneous_independent"
        second_id = "svc_secondary"
        second_band = None
        if simultaneous:
            second_pair, _ = validate_freq_interval_mhz(state["second_min_mhz"], state["second_max_mhz"])
            assert second_pair is not None
            second_band = FreqIntervalHz(f_min_hz=second_pair[0] * 1e6, f_max_hz=second_pair[1] * 1e6)
        rbw_khz, _ = parse_required_float(state["rbw_khz"], "RBW (kHz)", gt=0.0)
        rtbw_mhz, _ = parse_required_float(state["rtbw_mhz"], "RTBW (MHz)", gt=0.0)
        snr_db, _ = parse_required_float(state["snr_db"], "Ref SNR (dB)")
        assert rbw_khz is not None and rtbw_mhz is not None and snr_db is not None

        reqs: list[Any] = []
        if state["enable_mds"]:
            mds_lim, _ = parse_required_float(state["mds_limit_dbm"], "MDS Max (dBm)")
            assert mds_lim is not None
            reqs.append(
                SampledTargetRequirement(
                    requirement_id="req_mds",
                    label=f"{state['svc_label']} MDS",
                    service_id=svc_id,
                    metric="MDS",
                    limit=mds_lim,
                    admit_estimated=True,
                )
            )
        if state["enable_sfdr3"]:
            sfdr_lim, _ = parse_required_float(state["sfdr3_limit_db"], "SFDR3 Min (dB)")
            assert sfdr_lim is not None
            reqs.append(
                SampledTargetRequirement(
                    requirement_id="req_sfdr3",
                    label=f"{state['svc_label']} SFDR3",
                    service_id=svc_id,
                    metric="SFDR3",
                    limit=sfdr_lim,
                    admit_estimated=True,
                )
            )
        boundary = None
        if state["use_chassis"]:
            b_id = str(state["boundary_id"]).strip() or "b_chassis"
            max_pwr, _ = parse_required_float(state["max_power_w"], "Max Power (W)", ge=0.0)
            assert max_pwr is not None
            boundary = ChassisBoundary(boundary_id=b_id, label=str(state["boundary_label"]).strip() or b_id)
            reqs.append(
                ChassisPowerRequirement(
                    requirement_id="req_power",
                    label=f"Chassis <= {max_pwr:g} W",
                    boundary_id=b_id,
                    max_power_w=max_pwr,
                    case_condition_scopes={case_id: [cond_id]},
                )
            )
        if state["add_ext_obligation"]:
            reqs.append(
                ExternalObligationRequirement(
                    requirement_id="req_ext",
                    label=str(state["ext_label"]).strip() or "External Obligation",
                    scope_description=str(state["svc_label"]),
                    case_id=case_id,
                    service_id=svc_id,
                    reason=str(state["ext_reason"]).strip() or "Open external obligation.",
                )
            )

        defs: list[ReceiverDefinition] = []
        insts: list[ReceiverInstance] = []
        ifaces: list[SystemInterface] = []
        unres_assets: list[Any] = []
        inst_modes: dict[str, Any] = {}
        iface_avail: dict[str, Any] = {}
        allocs: list[Allocation] = []

        for idx, m in enumerate(members):
            np_id = p_id if m.direct_map else m.native_plane_id.strip()
            defs.append(ReceiverDefinition(definition_id=m.definition_id, label=m.label, design=m.design))
            insts.append(
                ReceiverInstance(
                    instance_id=m.instance_id,
                    definition_id=m.definition_id,
                    label=m.label,
                    native_plane_id=np_id,
                    chassis_membership=m.chassis_membership,
                )
            )
            if_id = f"if_{m.instance_id}"
            corr = {np_id: p_id} if m.direct_map else {}
            ifaces.append(
                SystemInterface(
                    interface_id=if_id,
                    label=f"{m.label} Input",
                    target_instance_id=m.instance_id,
                    exposed_plane_ids=[p_id] if m.direct_map else [np_id],
                    direct_plane_correspondence=corr,
                )
            )
            inst_modes[m.instance_id] = "active"
            iface_avail[if_id] = "available"
            unres_assets.extend(m.unresolved_assets)
            if second_band is not None:
                for tuner_key, service_id, service_band in (
                    ("primary_tuner", svc_id, FreqIntervalHz(f_min_hz=f_lo, f_max_hz=f_hi)),
                    ("secondary_tuner", second_id, second_band),
                ):
                    if state[tuner_key] == m.instance_id:
                        allocs.append(Allocation(
                            allocation_id=f"al_{service_id}_{m.instance_id}", service_id=service_id,
                            instance_id=m.instance_id, interface_id=if_id, eligible_intervals_hz=[service_band],
                        ))
                continue
            m_iv, _ = validate_freq_interval_mhz(m.f_lo_mhz, m.f_hi_mhz, f"Route '{m.instance_id}'")
            m_pri, _ = parse_required_int(m.priority, f"Priority for '{m.instance_id}'")
            assert m_iv is not None and m_pri is not None
            allocs.append(
                Allocation(
                    allocation_id=f"al_{idx + 1}_{m.instance_id}",
                    service_id=svc_id,
                    instance_id=m.instance_id,
                    interface_id=if_id,
                    eligible_intervals_hz=[FreqIntervalHz(f_min_hz=m_iv[0] * 1e6, f_max_hz=m_iv[1] * 1e6)],
                    priority=m_pri,
                    role=m.role,
                )
            )

        handoffs: list[Handoff] = []
        pair = _handoff_pair()
        if state["create_handoff"] and pair:
            seam_mhz, _ = parse_required_float(state["seam_mhz"], "Seam (MHz)", gt=0.0)
            assert seam_mhz is not None
            if not f_lo < seam_mhz * 1e6 < f_hi:
                raise ValueError("Place the crossover inside the service band.")
            route_by_instance = {alloc.instance_id: alloc for alloc in allocs}
            from_alloc, to_alloc = (route_by_instance[entry.instance_id] for entry in pair)
            handoffs.append(Handoff(
                handoff_id="ho_1", service_id=svc_id, seam_freq_hz=seam_mhz * 1e6,
                from_allocation_id=from_alloc.allocation_id, to_allocation_id=to_alloc.allocation_id,
            ))
            method = state["seam_check"]
            scope = state["seam_scope"]
            requirement_frequency = seam_mhz * 1e6 if scope == "exact_center" else None
            if method == "window":
                if not state["window_width_mhz"]:
                    raise ValueError("Set a centered service window before requiring a window handoff.")
                reqs.append(StaticHandoffRequirement(
                    requirement_id="req_handoff", label="Crossover window support",
                    service_id=svc_id, handoff_scope=scope, seam_freq_hz=requirement_frequency,
                    check_kind="window", measured_only=state["window_measured"],
                ))
            elif method == "metric_step":
                step, issue = parse_required_float(state["seam_step_db"], "Maximum MDS step (dB)", ge=0.0)
                if issue:
                    raise ValueError(issue)
                reqs.append(StaticHandoffRequirement(
                    requirement_id="req_handoff", label="Crossover MDS step",
                    service_id=svc_id, handoff_scope=scope, seam_freq_hz=requirement_frequency,
                    check_kind="metric_step", metric="MDS", max_abs_step=step, admit_estimated=True,
                ))

        cfg = OperatingConfiguration(
            config_id="cfg_steady",
            label="Steady Configuration",
            instance_modes=inst_modes,
            interface_availability=iface_avail,
        )

        base_pts_raw, _ = parse_required_int(state.get("base_sample_points", 21), "Base Sample Points")
        base_pts = max(2, int(base_pts_raw or 21))

        primary = Service(
            service_id=svc_id,
            case_id=case_id,
            label=str(state["svc_label"]).strip() or svc_id,
            required_intervals_hz=[FreqIntervalHz(f_min_hz=f_lo, f_max_hz=f_hi)],
            required_plane_id=p_id,
            sample_grid=SampleGridSpec(
                ranges=[FreqGridRange(f_min_hz=f_lo, f_max_hz=f_hi, n_points=base_pts)]
            ),
            rbw_hz=rbw_khz * 1e3,
            rtbw_hz=rtbw_mhz * 1e6,
            ref_snr_db=snr_db,
            linearity_mode=state["linearity"],
            source_noise_basis=SourceNoiseBasis(
                source_mode=state["source_mode"],
                noise_mode=state["noise_mode"],
                stimulus_mode="brief_explicit" if state.get("blocker_dbm") is not None else "cleared",
                p_avail_s_dbm=float(state["blocker_dbm"]) if state.get("blocker_dbm") is not None else None,
            ),
            window_spec=WindowSpec(
                occupied_width_hz=state["window_width_mhz"] * 1e6,
                edge_guard_hz=state["window_guard_mhz"] * 1e6,
                acceptance_criterion=state["window_criterion"].strip(),
                required_condition_ids=[cond_id],
                evidence_policy="measured_only" if state["window_measured"] else "default",
            ) if state["window_width_mhz"] else None,
            joint_acquisition_condition_ids=[cond_id] if simultaneous else [],
        )
        services = [primary]
        if second_band is not None:
            services.append(primary.model_copy(update={
                "service_id": second_id, "label": state["second_label"].strip() or "Secondary Acquisition Service",
                "required_intervals_hz": [second_band],
                "sample_grid": SampleGridSpec(ranges=[FreqGridRange(
                    f_min_hz=second_band.f_min_hz, f_max_hz=second_band.f_max_hz, n_points=base_pts,
                )]),
            }))
            reqs.extend(
                requirement.model_copy(update={
                    "requirement_id": f"{requirement.requirement_id}_secondary",
                    "service_id": second_id,
                    "label": f"{services[1].label} {requirement.metric}",
                })
                for requirement in list(reqs) if isinstance(requirement, SampledTargetRequirement)
            )

        suite_built = SystemSuite(
            name=str(state["suite_name"]).strip() or "Untitled SystemSuite",
            brief=SuiteBrief(
                engineering_question=str(state["question"]).strip() or None,
                source_revision=str(state["source_revision"]).strip() or None,
                physical_planes=planes,
                chassis_boundary=boundary,
                cases=[
                    OperatingCase(
                        case_id=case_id,
                        label=str(state["case_label"]).strip() or case_id,
                        role=state["case_role"],
                        acquisition_mode=state["acq_mode"],
                        sampled_temp_corners_c=corners,
                        conditions=[
                            OperatingCondition(
                                condition_id=cond_id,
                                label=str(state["cond_label"]).strip() or cond_id,
                                temp_c=state["dwell_temp"],
                            )
                        ],
                    )
                ],
                services=services,
                requirements=reqs,
            ),
            designs=defs,
            instances=insts,
            interfaces=ifaces,
            configurations=[cfg],
            case_assignments=[CaseAssignment(case_id=case_id, config_id="cfg_steady")],
            allocations=allocs,
            handoffs=handoffs,
            unresolved_assets=unres_assets,
        )
        if state["use_chassis"] and boundary is not None and state.get("seed_modeled_power", True):
            seeded_entries: list[ChassisPowerEntry] = []
            for m in members:
                if m.chassis_membership != "included":
                    continue
                n_ch_m = max(1, int(m.design.coherence.n_channels))
                dc_total = round(float(m.design.chain.total_dc_power_w()) * n_ch_m, 4)
                rev_p = compute_power_basis_revision(
                    suite_built,
                    boundary_id=boundary.boundary_id,
                    config_id="cfg_steady",
                    scope_kind="owner",
                    owner_id=m.instance_id,
                    covered_owner_ids=[],
                    condition_ids=[cond_id],
                    case_id=case_id,
                )
                seeded_entries.append(
                    ChassisPowerEntry(
                        entry_id=f"pe_mod_{m.instance_id}",
                        scope_kind="owner",
                        boundary_id=boundary.boundary_id,
                        owner_id=m.instance_id,
                        config_id="cfg_steady",
                        case_id=case_id,
                        condition_ids=[cond_id],
                        bound_kind="nominal",
                        power_w=dc_total,
                        origin="modeled",
                        source_ref=f"Receiver model rollup ({m.label})",
                        basis_revision=rev_p,
                    )
                )
            if seeded_entries:
                suite_built = suite_built.model_copy(
                    update={"verification_inputs": VerificationInputs(chassis_power_entries=seeded_entries)}
                )
        return suite_built

    def _handoff_pair() -> tuple[_WizardMemberEntry, _WizardMemberEntry] | None:
        members = state["members"]
        if len(members) < 2 or state["acq_mode"] == "simultaneous_independent":
            return None
        by_id = {member.instance_id: member for member in members}
        left = by_id.get(state["from_instance"], members[0])
        right = by_id.get(state["to_instance"], next(member for member in members if member is not left))
        if left is right:
            right = next(member for member in members if member is not left)
        return left, right

    def _sync_route_defaults() -> None:
        interval, _ = validate_freq_interval_mhz(state["f_min_mhz"], state["f_max_mhz"])
        if interval is None:
            return
        lo, hi = interval
        installed = [member.instance_id for member in state["members"]]
        for index, key in enumerate(("primary_tuner", "secondary_tuner")):
            if state[key] not in installed:
                state[key] = installed[index] if len(installed) > index else None
        pair = _handoff_pair()
        if pair:
            state["from_instance"], state["to_instance"] = (member.instance_id for member in pair)
        else:
            state["from_instance"] = state["to_instance"] = None

        seam, _ = parse_required_float(state["seam_mhz"], "Seam", gt=0.0)
        if not state["seam_moved"]:
            inferred_seam: float | None = None
            if pair is not None:
                left, right = pair
                l_lo = getattr(left.design.scenario, "f_min_hz", None)
                l_hi = getattr(left.design.scenario, "f_max_hz", None)
                r_lo = getattr(right.design.scenario, "f_min_hz", None)
                r_hi = getattr(right.design.scenario, "f_max_hz", None)
                if (
                    l_lo is not None and l_hi is not None and r_lo is not None and r_hi is not None
                    and l_hi < r_hi
                ):
                    l_hi_m = float(l_hi) / 1e6
                    r_lo_m = float(r_lo) / 1e6
                    # Prefer explicit contiguous/overlapping boundary between authored Step 3 sub-bands
                    cand_seam = l_hi_m if abs(l_hi_m - r_lo_m) <= 1e-6 else (0.5 * (l_hi_m + r_lo_m) if r_lo_m <= l_hi_m else l_hi_m)
                    if lo < cand_seam < hi and (l_hi_m < hi - 1e-6 or r_lo_m > lo + 1e-6):
                        inferred_seam = round(cand_seam, 6)
            if inferred_seam is not None:
                seam = inferred_seam
                state["seam_mhz"] = seam
            elif seam is None or not lo < seam < hi:
                seam = lo + (hi - lo) / 2
                state["seam_mhz"] = seam
        for member in state["members"]:
            if not member.custom_role:
                member.role = "primary" if pair is None or any(member is endpoint for endpoint in pair) else "diagnostic"
            if member.custom_route:
                continue
            if pair is not None and seam is not None and lo < seam < hi:
                left, right = pair
                member.f_lo_mhz = seam if member is right else lo
                member.f_hi_mhz = seam if member is left else hi
            else:
                member.f_lo_mhz, member.f_hi_mhz = lo, hi
        # Compact default priorities sequentially (1, 2, 3...) only for untouched priorities
        for p_idx, member in enumerate(state["members"], start=1):
            if not member.custom_priority:
                member.priority = p_idx

    def _next_def_id() -> str:
        return f"def_rx{state['next_instance']}_{uuid.uuid4().hex[:4]}"

    def _add_member_doc(
        doc: DesignDocument,
        *,
        definition_id: str | None = None,
        label: str | None = None,
        unresolved: list[Any] | None = None,
        estimated_starter: bool = False,
    ) -> None:
        idx = state["next_instance"]
        did = definition_id or _next_def_id()
        native_id = f"p_native_rx{idx}"
        if native_id == state["plane_id"].strip():
            native_id += "_input"
        state["next_instance"] += 1
        state["members"].append(
            _WizardMemberEntry(
                definition_id=did,
                label=label or (f"{doc.name} {idx}" if estimated_starter else doc.name),
                design=doc.model_copy(deep=True),
                instance_id=f"inst_rx{idx}",
                native_plane_id=native_id,
                priority=idx,
                estimated_starter=estimated_starter,
                unresolved_assets=list(unresolved or []),
            )
        )
        _sync_route_defaults()

    def _load_modeled_example() -> None:
        receivers = []
        for name, nf in (("Ideal low-band receiver", 1.0), ("Ideal high-band receiver", 2.5)):
            band = {"f_min_hz": 1.5e9, "f_max_hz": 1.6e9, "rtbw_hz": 10e6, "rbw_hz": 1e3}
            receivers.append(DesignDocument(
                name=name,
                chain=Chain(
                    name=name,
                    stages=[LNA(id="lna", name="Modeled matched LNA", gain_db=20.0, nf_db=nf, s12_db=-80.0)],
                    adc=ADC(id="adc", name="Modeled ADC", fs_hz=4e9, v_fs_pp_v=1.0),
                ),
                scenario=EvaluationScenario(**band),
                requirements=DesignRequirements(spec=RequirementSpec(name=name, **band)),
            ))
        state.update(
            suite_name="Matched-source MDS example", source_revision="Modeled example",
            question="How does moving the crossover change modeled sensitivity at a matched 50 Ω input?",
            plane_label="Ideal matched RF input", use_chassis=False,
            case_label="Matched-load dwell", acq_mode="separate_dwells", corners_txt="25", dwell_temp=25.0,
            svc_label="Tutorial survey", f_min_mhz=1500.0, f_max_mhz=1600.0,
            rtbw_mhz=10.0, rbw_khz=1.0, snr_db=10.0, base_sample_points=11, enable_mds=True, mds_limit_dbm=-128.0,
            enable_sfdr3=False, add_ext_obligation=False,
            source_mode="nominal_50ohm", noise_mode="nominal_290k",
            window_width_mhz=10.0, window_guard_mhz=0.0,
            window_criterion="Modeled exercise: contiguous 10 MHz single-dwell acquisition",
            window_measured=False, create_handoff=True, seam_mhz=1550.0, seam_moved=False,
            seam_check="metric_step", seam_scope="every_change", seam_step_db=3.0, error=None,
        )
        for doc in receivers:
            _add_member_doc(doc)
            state["members"][-1].direct_map = True

    if modeled:
        _load_modeled_example()
        _sync_route_defaults()
        state["step"] = 4

    with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-3xl p-4"):
        with ui.row().classes("w-full items-center justify-between mb-2"):
            ui.label("New SystemSuite — Project Setup Wizard").classes("text-base font-bold text-slate-900")
            ui.button(icon="close", on_click=dlg.close).props('flat dense round size=sm aria-label="Close wizard"')

        @ui.refreshable
        def _wizard_body() -> None:
            step = int(state["step"])
            with ui.row().classes("w-full gap-2 mb-2 pb-1.5 border-b border-slate-100"):
                for s_idx, s_lbl in (
                    (1, "1. Brief & Planes"),
                    (2, "2. Case & Service"),
                    (3, "3. Receivers"),
                    (4, "4. Planes & Routes"),
                ):
                    col = "primary" if step == s_idx else ("positive" if step > s_idx else "grey-5")
                    ui.badge(s_lbl, color=col).props("dense")

            with ui.column().classes("w-full min-h-0 overflow-y-auto px-1").style("max-height: max(180px, calc(100dvh - 220px))"):
                if state.get("error"):
                    ui.label(str(state["error"])).classes(
                        "w-full text-xs text-red-800 bg-red-50 border border-red-200 rounded p-2 mb-2"
                    )

                if step == 1:
                    ui.label(
                        "Define the system study question, the physical RF reference plane where sensitivity/linearity targets apply "
                        "(e.g., Antenna Connector or receiver board input), and an optional chassis DC power budget."
                    ).classes("text-[11px] text-slate-600 mb-2")
                    ui.input("Suite Name", value=state["suite_name"], on_change=lambda e: state.__setitem__("suite_name", str(e.value or ""))).props("outlined dense").classes("w-full mb-2")
                    ui.textarea("Engineering Question", value=state["question"], on_change=lambda e: state.__setitem__("question", str(e.value or ""))).props("outlined dense autogrow rows=2").classes("w-full mb-2")
                    with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
                        ui.input("Requirements / Spec Revision", value=state["source_revision"], on_change=lambda e: state.__setitem__("source_revision", str(e.value or ""))).props("outlined dense").classes("min-w-36 flex-1").tooltip("Brief or requirements baseline revision for traceability (e.g. Rev A).")
                        ui.input("RF Reference Plane Label", value=state["plane_label"], on_change=lambda e: state.__setitem__("plane_label", str(e.value or ""))).props("outlined dense").classes("min-w-44 flex-1").tooltip("Physical RF reference location where system MDS/SFDR3 limits are specified.")
                    ui.checkbox("Include Chassis DC Power Budget", value=state["use_chassis"], on_change=lambda e: (state.__setitem__("use_chassis", bool(e.value)), _wizard_body.refresh())).classes("text-xs").tooltip("Track a governing total DC input power ceiling across receivers, clock/sync, and backplane.")
                    if state["use_chassis"]:
                        with ui.row().classes("w-full gap-2 mt-1 flex-wrap"):
                            ui.input("Power Budget Scope", value=state["boundary_label"], on_change=lambda e: state.__setitem__("boundary_label", str(e.value or ""))).props("outlined dense").classes("min-w-44 flex-1").tooltip("Chassis or platform boundary name for total DC rail input power.")
                            ui.number("Max DC Power (W)", value=state["max_power_w"], min=0.0, step=1.0, on_change=lambda e: state.__setitem__("max_power_w", e.value)).props("outlined dense").classes("w-36").tooltip("Total chassis DC rail input power ceiling (W).")
                    with ui.expansion("Advanced Identifiers (Plane / Budget IDs)", value=False).classes("w-full mt-1 mb-2 text-xs"):
                        with ui.row().classes("w-full gap-2 flex-wrap"):
                            ui.input("RF Reference Plane ID", value=state["plane_id"], on_change=lambda e: state.__setitem__("plane_id", str(e.value or ""))).props("outlined dense").classes("min-w-36 flex-1")
                            if state["use_chassis"]:
                                ui.input("Power Budget ID", value=state["boundary_id"], on_change=lambda e: state.__setitem__("boundary_id", str(e.value or ""))).props("outlined dense").classes("min-w-36 flex-1")
                    if not state["members"]:
                        ui.button(
                            "Load modeled MDS example", icon="science",
                            on_click=lambda: (_load_modeled_example(), _wizard_body.refresh()),
                        ).props("outline dense size=sm no-caps")

                elif step == 2:
                    with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
                        ui.input("Case Label", value=state["case_label"], on_change=lambda e: state.__setitem__("case_label", str(e.value or ""))).props("outlined dense").classes("min-w-36 flex-1")
                        ui.select({"separate_dwells": "Separate Dwells", "simultaneous_independent": "Simultaneous Independent"}, value=state["acq_mode"], label="Acquisition Mode", on_change=lambda e: (state.__setitem__("acq_mode", str(e.value)), _wizard_body.refresh())).props("outlined dense").classes("w-52")
                        ui.input("Corners (°C)", value=state["corners_txt"], placeholder="e.g. -20, 25, 65", on_change=lambda e: state.__setitem__("corners_txt", str(e.value or ""))).props("outlined dense").classes("w-40")
                    with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
                        ui.input("Service Label", value=state["svc_label"], on_change=lambda e: state.__setitem__("svc_label", str(e.value or ""))).props("outlined dense").classes("min-w-36 flex-1")
                        ui.number("f_min (MHz)", value=state["f_min_mhz"], min=0.001, step=100.0, on_change=lambda e: state.__setitem__("f_min_mhz", e.value)).props("outlined dense").classes("w-32")
                        ui.number("f_max (MHz)", value=state["f_max_mhz"], min=0.001, step=100.0, on_change=lambda e: state.__setitem__("f_max_mhz", e.value)).props("outlined dense").classes("w-32")
                    with ui.row().classes("w-full gap-2 mb-2 flex-wrap"):
                        ui.number("RBW (kHz)", value=state["rbw_khz"], min=0.001, step=0.5, on_change=lambda e: state.__setitem__("rbw_khz", e.value)).props("outlined dense").classes("w-28")
                        ui.number("RTBW (MHz)", value=state["rtbw_mhz"], min=0.001, step=1.0, on_change=lambda e: state.__setitem__("rtbw_mhz", e.value)).props("outlined dense").classes("w-28")
                        ui.number("Ref SNR (dB)", value=state["snr_db"], step=1.0, on_change=lambda e: state.__setitem__("snr_db", e.value)).props("outlined dense").classes("w-28")
                        ui.number(
                            "Base Sample Points",
                            value=state["base_sample_points"],
                            min=2,
                            max=201,
                            step=1,
                            on_change=lambda e: state.__setitem__("base_sample_points", e.value),
                        ).props("outlined dense").classes("w-36").tooltip("Base uniform RF sample count across the service span (filter/bank breakpoints and crossover seams are added automatically).")
                        ui.select({"coherent": "Coherent IIP3", "incoherent": "Incoherent IIP3"}, value=state["linearity"], label="Linearity", on_change=lambda e: state.__setitem__("linearity", str(e.value))).props("outlined dense").classes("w-40")
                    ui.label(
                        "RBW + Ref SNR govern narrowband MDS; RTBW governs instantaneous acquisition bandwidth and filter/ADC checks. "
                        "A centered window adds a separate full-path acquisition obligation."
                    ).classes("text-xs text-slate-600")
                    width_control = ui.number(
                        "Centered Window (MHz, 0=none)", value=state["window_width_mhz"], min=0,
                        on_change=lambda e: state.__setitem__("window_width_mhz", e.value),
                    ).props("outlined dense").classes("w-64")
                    with ui.column().classes("w-full gap-2").bind_visibility_from(width_control, "value", lambda value: value is not None and value > 0):
                        with ui.row().classes("w-full gap-2 flex-wrap"):
                            ui.number("Window edge guard (MHz per side)", value=state["window_guard_mhz"], min=0, on_change=lambda e: state.__setitem__("window_guard_mhz", e.value)).props("outlined dense").classes("w-56")
                            ui.input(
                                "Window acceptance criterion *",
                                value=state["window_criterion"],
                                placeholder="e.g. <= 2 dB gain flatness, no clipping or aliasing",
                                on_change=lambda e: state.__setitem__("window_criterion", e.value or ""),
                            ).props("outlined dense").classes("flex-1 min-w-56")
                        ui.checkbox("Window evidence must be measured", value=state["window_measured"], on_change=lambda e: state.__setitem__("window_measured", e.value))
                    with ui.row().classes("w-full gap-3 items-center flex-wrap"):
                        mds_chk = ui.checkbox("Band MDS (Swept)", value=state["enable_mds"], on_change=lambda e: state.__setitem__("enable_mds", bool(e.value))).classes("text-xs")
                        mds_in = ui.number("MDS Max (dBm)", value=state["mds_limit_dbm"], step=1.0, on_change=lambda e: state.__setitem__("mds_limit_dbm", e.value)).props("outlined dense").classes("w-32")
                        mds_in.bind_enabled_from(mds_chk, "value")
                        sfdr_chk = ui.checkbox("Band SFDR3 (Swept)", value=state["enable_sfdr3"], on_change=lambda e: state.__setitem__("enable_sfdr3", bool(e.value))).classes("text-xs")
                        sfdr_in = ui.number("SFDR3 Min (dB)", value=state["sfdr3_limit_db"], step=1.0, on_change=lambda e: state.__setitem__("sfdr3_limit_db", e.value)).props("outlined dense").classes("w-32")
                        sfdr_in.bind_enabled_from(sfdr_chk, "value")
                    with ui.row().classes("w-full items-center gap-2 flex-wrap mt-1"):
                        ui.checkbox(
                            "Track Cross-Receiver Phase Continuity (External Check)",
                            value=state["add_ext_obligation"],
                            on_change=lambda e: state.__setitem__("add_ext_obligation", bool(e.value)),
                        ).classes("text-xs").tooltip(
                            "Adds a manual sign-off check tracking phase continuity across receiver crossovers or external calibration (stays Open until verified)."
                        )
                        ui.label("(Edit scope & rationale in Brief → Requirements)").classes("text-[11px] text-slate-500")
                    if state["acq_mode"] == "simultaneous_independent":
                        ui.label("Secondary service uses the same initial acquisition settings and limits. Refine it in Brief after setup.").classes("text-xs text-slate-700")
                        with ui.row().classes("w-full gap-2 flex-wrap"):
                            ui.input("Secondary Service Label", value=state["second_label"], on_change=lambda e: state.__setitem__("second_label", e.value or "")).props("outlined dense").classes("flex-1 min-w-44")
                            for key, label in (("second_min_mhz", "Secondary min (MHz)"), ("second_max_mhz", "Secondary max (MHz)")):
                                ui.number(label, value=state[key], min=0.001, on_change=lambda e, k=key: state.__setitem__(k, e.value)).props("outlined dense").classes("w-44")
                    with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2 mt-2 gap-1.5"):
                        ui.label("Source, Antenna Noise & Dwell Conditions").classes("text-xs font-bold text-slate-800")
                        ui.label(
                            "Use Nominal 50 Ω / Nominal 290 K for conducted bench sensitivity specs, or Member antenna to include "
                            "each receiver's antenna VSWR and ITU sky/environmental noise (which can dominate below 300 MHz). "
                            "Corners (°C) above govern swept MDS/SFDR3; Dwell temperature (°C) sets the reference condition for window and chassis power checks."
                        ).classes("text-[11px] text-slate-600")
                        with ui.row().classes("w-full flex-wrap gap-2 items-center"):
                            ui.select(
                                {"member_antenna": "Member antenna", "nominal_50ohm": "Nominal 50 Ω (conducted)", "unset": "Unresolved"},
                                value=state["source_mode"],
                                label="Input source",
                                on_change=lambda e: state.__setitem__("source_mode", e.value),
                            ).props("outlined dense").classes("min-w-52 flex-1")
                            ui.select(
                                {"member_antenna": "Member antenna", "nominal_290k": "Nominal 290 K (IEEE thermal)", "unset": "Unresolved"},
                                value=state["noise_mode"],
                                label="Antenna noise",
                                on_change=lambda e: state.__setitem__("noise_mode", e.value),
                            ).props("outlined dense").classes("min-w-52 flex-1")
                            ui.number(
                                "Dwell temperature (°C)",
                                value=state["dwell_temp"],
                                on_change=lambda e: state.__setitem__("dwell_temp", e.value),
                            ).props("outlined dense").classes("w-36")
                            ui.number(
                                "Blocker Stimulus (dBm)",
                                value=state.get("blocker_dbm"),
                                min=-120.0,
                                max=30.0,
                                step=2.0,
                                placeholder="e.g. -20 (optional)",
                                on_change=lambda e: state.__setitem__("blocker_dbm", e.value),
                            ).props("outlined dense clearable").classes("w-44").tooltip(
                                "Optional suite-level RF blocker power applied to member ADC headroom, level ladder, and compression checks (leave blank to use each receiver's default)."
                            )


                elif step == 3:
                    design_files = [f for f in workspace_io.list_workspace_files() if f.kind == "design"] if workspace_io is not None else []
                    standalone_open = [sl for sl in session.slots.values() if not sl.parent_suite_slot_id]
                    src_bits = [
                        *(["Workspace"] if design_files else []),
                        *(["Open Design"] if standalone_open else []),
                        "Preset",
                        "Estimated Starter",
                        "Upload",
                    ]
                    ui.label(f"Add Embedded Receivers ({', '.join(src_bits)})").classes("text-xs font-bold text-slate-800 mb-1")
                    with ui.row().classes("w-full gap-2 flex-wrap mb-2"):
                        if workspace_io is not None and design_files:
                                sel_ws = {"path": design_files[0].rel_path}
                                ui.select(
                                    options={f.rel_path: f.rel_path for f in design_files},
                                    value=sel_ws["path"],
                                    label="Workspace .corede.json",
                                    on_change=lambda e: sel_ws.__setitem__("path", str(e.value)),
                                ).props("outlined dense").classes("w-64")

                                def _add_ws_design() -> None:
                                    try:
                                        full_p = workspace_io.resolve_safe_path(sel_ws["path"])
                                        did = _next_def_id()
                                        def_obj, unres = import_design_into_suite(
                                            full_p,
                                            definition_id=did,
                                            workspace_root=workspace_io.root,
                                        )
                                        state["error"] = None
                                        _add_member_doc(
                                            def_obj.design,
                                            definition_id=def_obj.definition_id,
                                            label=def_obj.label,
                                            unresolved=unres,
                                        )
                                        _wizard_body.refresh()
                                    except Exception as exc:
                                        state["error"] = f"Import failed: {exc}"
                                        _wizard_body.refresh()

                                ui.button("Add from Workspace", icon="add", on_click=_add_ws_design).props("outline dense size=sm no-caps color=primary")

                        standalone_open = [sl for sl in session.slots.values() if not sl.parent_suite_slot_id]
                        if standalone_open:
                            sel_open = {"sid": standalone_open[0].slot_id}
                            ui.select(
                                options={sl.slot_id: sl.doc.name for sl in standalone_open},
                                value=sel_open["sid"],
                                label="Open Design",
                                on_change=lambda e: sel_open.__setitem__("sid", str(e.value)),
                            ).props("outlined dense").classes("w-48")
                            ui.button(
                                "Copy Open Design",
                                icon="content_copy",
                                on_click=lambda: (
                                    state.__setitem__("error", None),
                                    _add_member_doc(session.slots[sel_open["sid"]].doc),
                                    _wizard_body.refresh(),
                                ),
                            ).props("outline dense size=sm no-caps")

                        sel_pre = {"name": next(iter(presets))}
                        ui.select(
                            options=preset_option_labels(presets),
                            value=sel_pre["name"],
                            label="Preset",
                            on_change=lambda e: sel_pre.__setitem__("name", str(e.value)),
                        ).props("outlined dense").classes("min-w-72 flex-1")

                        def _add_preset() -> None:
                            try:
                                doc = build_preset_design_document(sel_pre["name"])
                                state["error"] = None
                                _add_member_doc(doc, label=sel_pre["name"])
                                _wizard_body.refresh()
                            except Exception as exc:
                                state["error"] = f"Add Preset failed: {exc}"
                                _wizard_body.refresh()

                        ui.button("Add Preset", icon="library_books", on_click=_add_preset).props("outline dense size=sm no-caps")

                    # Architecture-Aware Estimated Starter Builder (sub-band, channel count & Nyquist badges)
                    starter_state = state.setdefault(
                        "starter_picker",
                        {
                            "f_min_mhz": None,
                            "f_max_mhz": None,
                            "selected_arch": None,
                            "n_channels": 2,
                        },
                    )
                    if starter_state.get("f_min_mhz") is None:
                        starter_state["f_min_mhz"] = state["f_min_mhz"]
                    if starter_state.get("f_max_mhz") is None:
                        starter_state["f_max_mhz"] = state["f_max_mhz"]
                    if starter_state.get("n_channels") is None:
                        starter_state["n_channels"] = 2

                    def _compute_step3_starters() -> tuple[RequirementSpec | None, list[Any], str | None]:
                        try:
                            iv_pair, err_iv = validate_freq_interval_mhz(
                                starter_state["f_min_mhz"], starter_state["f_max_mhz"], "Starter Band"
                            )
                            if err_iv or iv_pair is None:
                                return None, [], err_iv or "Invalid band."
                            rbw_v, err_rbw = parse_required_float(state["rbw_khz"], "RBW (kHz)", gt=0.0)
                            rtbw_v, err_rtbw = parse_required_float(state["rtbw_mhz"], "RTBW (MHz)", gt=0.0)
                            snr_v, err_snr = parse_required_float(state["snr_db"], "Ref SNR (dB)")
                            if err_rbw or err_rtbw or err_snr or rbw_v is None or rtbw_v is None or snr_v is None:
                                return None, [], err_rbw or err_rtbw or err_snr or "Invalid starter parameters."
                            sizing_targets = {}
                            for enabled, key, label, spec_field in (
                                ("enable_mds", "mds_limit_dbm", "MDS maximum", "target_mds_dbm"),
                                ("enable_sfdr3", "sfdr3_limit_db", "SFDR3 minimum", "sfdr3_db"),
                            ):
                                if state[enabled]:
                                    limit, error = parse_required_float(state[key], label)
                                    if error:
                                        return None, [], error
                                    sizing_targets[spec_field] = limit
                            spec = RequirementSpec(
                                name="Suite Starter",
                                f_min_hz=iv_pair[0] * 1e6,
                                f_max_hz=iv_pair[1] * 1e6,
                                rtbw_hz=rtbw_v * 1e6,
                                rbw_hz=rbw_v * 1e3,
                                ref_snr_db=snr_v,
                                **sizing_targets,
                            )
                            n_ch_s = max(1, min(64, int(starter_state.get("n_channels") or 2)))
                            return spec, suggest_architectures(spec, include_dual_sub6=True, n_channels=n_ch_s), None
                        except Exception as exc:
                            return None, [], str(exc)

                    @ui.refreshable
                    def _step3_starter_panel() -> None:
                        spec_s, sugs_s, err_s = _compute_step3_starters()
                        valid_keys = [s.architecture_kind for s in sugs_s]
                        if valid_keys and starter_state.get("selected_arch") not in valid_keys:
                            starter_state["selected_arch"] = valid_keys[0]

                        def _add_starter(arch_override: str | None = None) -> None:
                            try:
                                if err_s or spec_s is None:
                                    raise ValueError(err_s or "Invalid starter parameters.")
                                if not sugs_s:
                                    raise ValueError("No starter architecture could be synthesized for the specified band.")
                                target_arch = arch_override or starter_state.get("selected_arch")
                                chosen = next(
                                    (s for s in sugs_s if s.architecture_kind == target_arch),
                                    sugs_s[0],
                                )
                                starter_chain = apply_starter_estimated_lna_noise_params(chosen.chain)
                                _arch_short = {
                                    "direct_rf": "Direct-RF",
                                    "single_superhet": "Single-Superhet",
                                    "dual_superhet": "Dual-Superhet",
                                }.get(chosen.architecture_kind, chosen.architecture_kind)
                                _span_lbl = f"{spec_s.f_min_hz / 1e6:g}–{spec_s.f_max_hz / 1e6:g} MHz"
                                starter_label = f"{_arch_short} ({_span_lbl})"
                                n_ch_req = max(1, min(64, int(starter_state.get("n_channels") or 2)))
                                doc = DesignDocument(
                                    name=starter_label,
                                    chain=starter_chain,
                                    scenario=EvaluationScenario(
                                        f_min_hz=spec_s.f_min_hz,
                                        f_max_hz=spec_s.f_max_hz,
                                        rtbw_hz=spec_s.rtbw_hz,
                                        rbw_hz=spec_s.rbw_hz,
                                        snr_min_db=spec_s.ref_snr_db,
                                    ),
                                    requirements=DesignRequirements(spec=spec_s),
                                )
                                if n_ch_req != doc.coherence.n_channels or n_ch_req != doc.coherence.n_antennas:
                                    coh_resized = resize_coherence_channels(
                                        doc.coherence.model_copy(update={"n_antennas": n_ch_req}),
                                        n_ch_req,
                                    )
                                    doc = doc.model_copy(update={"coherence": coh_resized})
                                state["error"] = None
                                _add_member_doc(doc, label=starter_label, estimated_starter=True)
                                _wizard_body.refresh()
                            except Exception as exc:
                                state["error"] = f"Starter generation failed: {exc}"
                                _wizard_body.refresh()

                        with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2.5 mb-2 gap-1.5"):
                            with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                ui.label("Synthesize Estimated Starter (choose sub-band, channels & architecture)").classes(
                                    "text-xs font-bold text-slate-800"
                                )
                                ui.button("Add Estimated Starter", icon="auto_fix_high", on_click=lambda: _add_starter()).props(
                                    "unelevated color=primary dense size=sm no-caps"
                                ).tooltip("Synthesize the selected estimated starter receiver sized to the sub-band below.")
                            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                                def _upd_starter_bound(key: str, val: Any) -> None:
                                    starter_state[key] = val
                                    if val is not None and str(val).strip() != "":
                                        _step3_starter_panel.refresh()

                                ui.number(
                                    "Starter f_min (MHz)",
                                    value=starter_state["f_min_mhz"],
                                    min=0.001,
                                    step=50.0,
                                    on_change=lambda e: _upd_starter_bound("f_min_mhz", e.value),
                                ).props("outlined dense").classes("w-36 bg-white")
                                ui.number(
                                    "Starter f_max (MHz)",
                                    value=starter_state["f_max_mhz"],
                                    min=0.001,
                                    step=50.0,
                                    on_change=lambda e: _upd_starter_bound("f_max_mhz", e.value),
                                ).props("outlined dense").classes("w-36 bg-white")
                                ui.number(
                                    "Array Channels",
                                    value=starter_state["n_channels"],
                                    min=1,
                                    max=64,
                                    step=1,
                                    on_change=lambda e: _upd_starter_bound(
                                        "n_channels", max(1, min(64, int(e.value or 2)))
                                    ),
                                ).props("outlined dense").classes("w-28 bg-white").tooltip(
                                    "Simultaneous coherent channels (and antenna elements) for the synthesized starter."
                                )
                                ui.label(
                                    "Estimated starters include provenance-tagged noise parameters so they evaluate provisionally under mismatch."
                                ).classes("text-[11px] text-slate-600 flex-1 min-w-44")
                            if err_s:
                                ui.label(err_s).classes("text-xs text-red-700")
                                prev_sugs = starter_state.get("last_valid_sugs") or []
                                if prev_sugs:
                                    with ui.column().classes("w-full opacity-50 pointer-events-none"):
                                        render_architecture_suggestion_cards(
                                            prev_sugs,
                                            str(starter_state.get("selected_arch") or prev_sugs[0].architecture_kind),
                                            on_select=lambda _k: None,
                                            allow_manual=False,
                                            compact=True,
                                        )
                            elif sugs_s:
                                starter_state["last_valid_sugs"] = sugs_s
                                render_architecture_suggestion_cards(
                                    sugs_s,
                                    str(starter_state.get("selected_arch") or valid_keys[0]),
                                    on_select=lambda k: (starter_state.__setitem__("selected_arch", k), _step3_starter_panel.refresh()),
                                    on_add=lambda k: _add_starter(k),
                                    allow_manual=False,
                                    compact=True,
                                )

                    _step3_starter_panel()

                    async def _on_upload_design(e: Any) -> None:
                        try:
                            raw = (await e.file.read()).decode("utf-8")
                            fname = getattr(e.file, "name", None) or "uploaded.corede.json"
                            did = _next_def_id()
                            def_obj, unres = import_design_into_suite(raw, definition_id=did, label=Path(fname).stem)
                            state["error"] = None
                            _add_member_doc(
                                def_obj.design,
                                definition_id=def_obj.definition_id,
                                label=def_obj.label,
                                unresolved=unres,
                            )
                            _wizard_body.refresh()
                        except Exception as exc:
                            state["error"] = f"Upload failed: {exc}"
                            _wizard_body.refresh()

                    ui.upload(label="Upload .corede.json", on_upload=_on_upload_design, auto_upload=True).props("accept=.json flat bordered").classes("w-full mb-2")

                    if not state["members"]:
                        ui.label("No receivers added yet (you can still create an empty draft and add receivers later).").classes("text-xs text-slate-500")
                    else:
                        for m_idx, m in enumerate(state["members"]):
                            def _rename_member(e: Any, member: _WizardMemberEntry = m) -> None:
                                new_lbl = (e.value or "").strip() or member.design.name
                                member.label = new_lbl
                                member.design = member.design.model_copy(update={"name": new_lbl})

                            with ui.row().classes("w-full items-center justify-between border border-slate-200 rounded p-1.5 mb-1"):
                                with ui.row().classes("items-center gap-1.5 flex-wrap flex-1 min-w-0"):
                                    ui.input("Receiver label", value=m.label, on_change=_rename_member).props("outlined dense").classes("min-w-72 flex-1")
                                    ui.label(m.instance_id).classes("text-[10px] font-mono text-slate-400")
                                    n_stg = len(m.design.chain.stages)
                                    has_adc = "+ ADC" if m.design.chain.adc is not None else "analog"
                                    ui.badge(f"{n_stg} stages {has_adc}", color="blue-grey").props("outline dense")
                                    span_lo_m = m.design.scenario.f_min_hz / 1e6
                                    span_hi_m = m.design.scenario.f_max_hz / 1e6
                                    ui.badge(f"{span_lo_m:g}–{span_hi_m:g} MHz", color="indigo").props("outline dense")
                                    dc_ch = float(m.design.chain.total_dc_power_w())
                                    n_ch_m = max(1, int(m.design.coherence.n_channels))
                                    dc_lbl = f"{dc_ch:.1f} W/ch ({dc_ch * n_ch_m:.1f} W × {n_ch_m} ch)" if n_ch_m > 1 else f"{dc_ch:.1f} W"
                                    ui.badge(dc_lbl, color="teal").props("outline dense")
                                    if m.estimated_starter:
                                        ui.badge("Estimated starter", color="blue-grey").props("outline")
                                    if m.unresolved_assets:
                                        ui.badge(f"{len(m.unresolved_assets)} missing asset(s)", color="orange").props("dense")
                                ui.button(
                                    icon="delete",
                                    color="negative",
                                    on_click=lambda k=m_idx: (state["members"].pop(k), _sync_route_defaults(), _wizard_body.refresh()),
                                ).props("flat dense round size=xs")

                elif step == 4:
                    ui.label("Confirm Physical Plane Correspondence & Initial Route Intervals").classes("text-xs font-bold text-slate-800 mb-2")
                    if not state["members"]:
                        ui.label("No installed receivers added; suite will start as an editable brief draft.").classes("text-xs text-slate-500")
                    ui.label(
                        f"Required plane · {state['plane_label']} ({state['plane_id']}). "
                        "Confirm a direct match only when the receiver's native input is at that same physical location; "
                        "leaving it unchecked keeps governing MDS/SFDR3 obligations Open until mapped."
                    ).classes("text-xs text-slate-600 mb-1")

                    preview_ref: dict[str, Callable[[], None]] = {}

                    def _trigger_preview() -> None:
                        fn = preview_ref.get("run")
                        if fn is not None:
                            fn()

                    if state["acq_mode"] == "simultaneous_independent":
                        receiver_choices = {member.instance_id: member.label for member in state["members"]}
                        with ui.row().classes("w-full flex-wrap gap-2"):
                            for key, service_label in (
                                ("primary_tuner", state["svc_label"]), ("secondary_tuner", state["second_label"]),
                            ):
                                ui.select(
                                    receiver_choices, value=state[key], label=f"Primary receiver · {service_label}",
                                    clearable=True, on_change=lambda e, k=key: (state.__setitem__(k, e.value), _trigger_preview()),
                                ).props("outlined dense").classes("min-w-52 flex-1")

                    @ui.refreshable
                    def _route_fields() -> None:
                        for m in state["members"]:
                            with ui.card().classes("w-full p-2 border border-slate-200 mb-2"):
                                with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                                    ui.label(m.label).tooltip(m.instance_id).classes("text-xs font-bold")
                                    def _set_direct(member: _WizardMemberEntry, checked: bool) -> None:
                                        member.direct_map = checked
                                        _route_fields.refresh()
                                        _trigger_preview()

                                    if m.direct_map:
                                        ui.label(f"Native plane · {state['plane_label'] or state['plane_id']}").tooltip(state["plane_id"]).classes("text-xs")
                                    else:
                                        ui.input("Native Plane", value=m.native_plane_id, on_change=lambda e, x=m: (setattr(x, "native_plane_id", str(e.value or "")), _trigger_preview())).props("outlined dense").classes("w-40")
                                    ui.checkbox("Direct same-plane match to required plane", value=m.direct_map, on_change=lambda e, x=m: _set_direct(x, bool(e.value))).classes("text-xs")
                                if state["acq_mode"] == "simultaneous_independent":
                                    continue
                                with ui.row().classes("w-full gap-2 items-center flex-wrap"):
                                    for key, label in (("f_lo_mhz", "f_lo (MHz)"), ("f_hi_mhz", "f_hi (MHz)")):
                                        ui.number(
                                            label, value=getattr(m, key), min=0.001, step=50.0,
                                            on_change=lambda e, x=m, k=key: (setattr(x, k, e.value), setattr(x, "custom_route", True), _trigger_preview()),
                                        ).props("outlined dense").classes("w-28")
                                    ui.number("Priority", value=m.priority, step=1, on_change=lambda e, x=m: (setattr(x, "priority", e.value), setattr(x, "custom_priority", True), _trigger_preview())).props("outlined dense").classes("w-24").tooltip("Higher integer priority wins overlap ties; at an exact shared seam the higher-priority (or upper-band) path owns the boundary point.")
                                    ui.select({"primary": "Primary", "diagnostic": "Diagnostic only"}, value=m.role, label="Route role", on_change=lambda e, x=m: (setattr(x, "role", e.value), setattr(x, "custom_role", True), _trigger_preview())).props("outlined dense").classes("w-40")
                        if state["members"] and state["acq_mode"] != "simultaneous_independent":
                            ui.label(
                                "Routing priority: higher priority numbers win overlap ties; keep priorities distinct across overlapping routes."
                            ).classes("text-[11px] text-slate-500 mb-1")

                    if _handoff_pair() is not None:
                        def _set_seam(event: Any) -> None:
                            state.update(seam_mhz=event.value, seam_moved=True)
                            _sync_route_defaults()
                            _route_fields.refresh()
                            _trigger_preview()

                        def _select_seam_side(key: str, instance: str) -> None:
                            other = "to_instance" if key == "from_instance" else "from_instance"
                            if state[other] == instance:
                                state[other] = state[key]
                            state[key] = instance
                            _sync_route_defaults()
                            _route_fields.refresh()
                            _seam_paths.refresh()
                            _trigger_preview()

                        with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                            ui.checkbox("Declare static crossover", value=state["create_handoff"], on_change=lambda e: (state.__setitem__("create_handoff", bool(e.value)), _trigger_preview())).classes("text-xs")
                            ui.number("Seam (MHz)", value=state["seam_mhz"], min=0.001, step=50.0, on_change=_set_seam).props("outlined dense").classes("w-32")
                            seam_check_sel = ui.select(
                                {"none": "Declaration only", "window": "Full window on both paths", "metric_step": "MDS step"},
                                value=state["seam_check"], label="Governing seam check",
                                on_change=lambda e: (state.__setitem__("seam_check", e.value), _trigger_preview()),
                            ).props("outlined dense").classes("min-w-44 flex-1")
                            ui.select(
                                {"every_change": "At each physical crossover", "exact_center": "At this exact frequency"},
                                value=state["seam_scope"], label="Apply handoff check",
                                on_change=lambda e: (state.__setitem__("seam_scope", e.value), _trigger_preview()),
                            ).props("outlined dense").classes("min-w-60 flex-1")
                            step_in = ui.number("Max MDS step (dB)", value=state["seam_step_db"], min=0, on_change=lambda e: (state.__setitem__("seam_step_db", e.value), _trigger_preview())).props("outlined dense").classes("w-36")
                            step_in.bind_enabled_from(seam_check_sel, "value", lambda val: val == "metric_step")
                            ui.label("A declaration records the crossover. Add a governing check to require evidence at that point.").classes("text-xs text-slate-600")

                        @ui.refreshable
                        def _seam_paths() -> None:
                            choices = {member.instance_id: f"{member.label} ({member.instance_id})" for member in state["members"]}
                            with ui.row().classes("w-full flex-wrap gap-2"):
                                for key, label in (("from_instance", "Lower-frequency path"), ("to_instance", "Upper-frequency path")):
                                    ui.select(
                                        choices, value=state[key], label=label,
                                        on_change=lambda e, k=key: _select_seam_side(k, e.value),
                                    ).props("outlined dense").classes("min-w-40 flex-1")
                        _seam_paths()

                    _route_fields()
                    with ui.card().classes("w-full p-2 bg-blue-50/40 border border-blue-200 mb-1"):
                        ui.label("Live Routing Preview").classes("text-[11px] font-bold text-slate-700")
                        preview_msg = ui.label("").classes("w-full whitespace-pre-line text-xs text-slate-700")

                    def _preview(notify_user: bool = False) -> None:
                        try:
                            candidate = _build_suite_from_state()
                            preview_msg.set_text("\n".join(describe_route_preview(preview_routing_edit(candidate, candidate), suite=candidate)))
                            _summarize.refresh()
                            if notify_user:
                                ui.notify("Routing preview updated.", type="positive")
                        except ValueError as exc:
                            preview_msg.set_text(str(exc))
                            if notify_user:
                                ui.notify(str(exc), type="warning")

                    preview_ref["run"] = lambda: _preview(False)
                    ui.button("Preview Routing", icon="preview", on_click=lambda: _preview(True)).props("outline dense no-caps")
                    if state["use_chassis"] and state["members"]:
                        ui.checkbox(
                            "Seed modeled nominal DC entries (provisional estimate only; set Upper bounds in System → Power & Evidence)",
                            value=state["seed_modeled_power"],
                            on_change=lambda e: (state.__setitem__("seed_modeled_power", bool(e.value)), _trigger_preview()),
                        ).classes("text-xs mt-1")

                    with ui.card().classes("w-full p-2 bg-slate-50 border border-slate-200 mt-2"):
                        @ui.refreshable
                        def _summarize() -> None:
                            ui.label("Resolved Input Summary").classes("text-xs font-bold text-slate-800")
                            try:
                                draft = _build_suite_from_state()
                            except ValueError as exc:
                                ui.label(str(exc)).classes("text-xs text-amber-900")
                                return
                            case = draft.brief.cases[0]
                            ui.label(
                                f"{case.label} · {case.acquisition_mode.replace('_', ' ')} · "
                                f"sampled corners {state['corners_txt']} °C · dwell {state['dwell_temp']} °C"
                            ).classes("text-xs")
                            for service in draft.brief.services:
                                band = service.required_intervals_hz[0]
                                n_base_s = (
                                    service.sample_grid.ranges[0].n_points
                                    if (service.sample_grid and service.sample_grid.ranges and service.sample_grid.ranges[0].n_points)
                                    else int(state.get("base_sample_points") or 21)
                                )
                                ui.label(
                                    f"{service.label} · {band.f_min_hz / 1e6:g}–{band.f_max_hz / 1e6:g} MHz · "
                                    f"{n_base_s} base samples plus required breakpoints and handoffs"
                                ).classes("text-xs")
                                ui.label("Allocated centers · checked against the selected routes").classes("text-xs")
                                if service.window_spec:
                                    window = service.window_spec
                                    basis = "measured only" if window.evidence_policy == "measured_only" else "applicable measured or declared"
                                    ui.label(
                                        f"{window.required_window_hz / 1e6:g} MHz centered window including both guards · "
                                        f"{window.acceptance_criterion} · {basis} evidence"
                                    ).classes("text-xs")
                                else:
                                    ui.label("Instantaneous window · unset, no window check will be added").classes("text-xs text-amber-900")
                            if case.acquisition_mode == "simultaneous_independent":
                                ui.label("Tuner assignment and joint acquisition · required").classes("text-xs")
                            blk_sum = (
                                f" · Blocker {float(state['blocker_dbm']):g} dBm (evaluated for ADC clipping headroom & stage stress)"
                                if state.get("blocker_dbm") is not None
                                else ""
                            )
                            ui.label(
                                f"RBW {state['rbw_khz']} kHz · RTBW {state['rtbw_mhz']} MHz · "
                                f"Reference SNR {state['snr_db']} dB · "
                                f"Source {state['source_mode'].replace('_', ' ')} · Noise {state['noise_mode'].replace('_', ' ')}{blk_sum}"
                            ).classes("text-xs")
                            for member in state["members"]:
                                match = "direct plane confirmed" if member.direct_map else "plane match pending"
                                power = f" · chassis {member.chassis_membership}" if draft.brief.chassis_boundary else ""
                                ui.label(f"{member.label} · {match} · active, input available{power}").classes("text-xs")
                                if member.estimated_starter and (state["enable_mds"] or state["enable_sfdr3"]):
                                    stages = ", ".join(
                                        stage.name or stage.id for stage in member.design.chain.stages
                                        if isinstance(stage, LNA) and stage.f_min_db is None
                                    )
                                    ui.label(
                                        "Estimated starter: ladder results are exploratory. "
                                        + (f"Check scalar NF source applicability for {stages}. " if stages else "")
                                        + "The suite can qualify sampled checks when the selected path, source model, and stage evidence apply."
                                    ).classes("text-xs text-amber-900")
                            for requirement in draft.brief.requirements:
                                scope = f" · {requirement.handoff_scope.replace('_', ' ')}" if isinstance(requirement, StaticHandoffRequirement) else ""
                                ui.label(f"{requirement.label}{scope}").classes("text-xs")
                            routing = preview_routing_edit(draft, draft)
                            paths = {instance.instance_id: instance.label for instance in draft.instances}
                            diffs = {item.service_id: item for item in routing.services}
                            for service in draft.brief.services:
                                diff = diffs.get(service.service_id)
                                if diff and (issues := path_center_plan_issues(draft, service, diff.after_selected)):
                                    ui.label("Frequency-plan diagnostics at checked RF centers · base receiver state").classes(
                                        "text-xs font-semibold text-amber-900"
                                    )
                                    for iid, _, center, message in issues:
                                        ui.label(f"{paths[iid]} · {frequency_mhz(center)} MHz RF · {message}").classes("text-xs text-amber-900")

                        _summarize()
                    if state["members"]:
                        _preview()

            def _go_next() -> None:
                errs = _validate_step(step)
                if errs:
                    state["error"] = "; ".join(errs)
                    _wizard_body.refresh()
                    return
                state["error"] = None
                state["step"] = step + 1
                _sync_route_defaults()
                _wizard_body.refresh()

            def _create(evaluate_now: bool) -> None:
                try:
                    suite_obj = _build_suite_from_state()
                    routing = preview_routing_edit(suite_obj, suite_obj)
                    if routing.blocking_issues:
                        raise ValueError(" ".join(issue.message for issue in routing.blocking_issues))
                    if evaluate_now and suite_obj.handoffs:
                        handoff = suite_obj.handoffs[0]
                        route_by_id = {allocation.allocation_id: allocation for allocation in suite_obj.allocations}
                        lower = route_by_id[handoff.from_allocation_id]
                        upper = route_by_id[handoff.to_allocation_id]
                        if not any(
                            seam["seam_freq_hz"] == handoff.seam_freq_hz
                            and seam["from_interface_id"] == lower.interface_id
                            and seam["to_interface_id"] == upper.interface_id
                            for service in routing.services for seam in service.after_seams
                        ):
                            raise ValueError("The declared crossover does not match a selected route transition. Preview routing to check the two paths and exact frequency.")
                    state["error"] = None
                    ssl = session.create_new_suite(suite_obj, evaluate=False)
                    dlg.close()
                    on_created(ssl)
                    if evaluate_now:
                        on_evaluate(ssl.slot_id)
                    ui.notify(f"Created SystemSuite '{ssl.suite.name}'.", type="positive")
                except Exception as exc:
                    state["error"] = f"Suite creation error: {exc}"
                    _wizard_body.refresh()

            with ui.row().classes("w-full justify-between items-center flex-wrap gap-2 mt-2 pt-2 border-t border-slate-200"):
                with ui.row().classes("gap-2"):
                    ui.button("Cancel", on_click=dlg.close).props("flat dense no-caps")
                    ui.button("Create Draft Now", icon="save_as", on_click=lambda: _create(False)).props("outline dense color=indigo no-caps")
                with ui.row().classes("gap-2"):
                    if step > 1:
                        ui.button("Back", on_click=lambda: (state.__setitem__("error", None), state.__setitem__("step", step - 1), _wizard_body.refresh())).props("flat dense no-caps")
                    if step < 4:
                        ui.button("Next", icon="arrow_forward", on_click=_go_next).props("unelevated color=primary dense no-caps")
                    else:
                        ui.button("Create & Evaluate Suite", icon="check", on_click=lambda: _create(True)).props("unelevated color=positive dense no-caps")

        _wizard_body()
    dlg.open()
