"""Typed SystemSuite schemas, intervals, brief, inventory, and verification inputs.

Zero NiceGUI imports.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, Union
import uuid

from pydantic import BaseModel, ConfigDict, Field, model_validator

from corede.engine.document import DesignDocument
from corede.engine.evidence import (
    KNOWN_ARTIFACT_PATH_FIELDS,
    EvidenceOrigin,
    _binding_field,
)
from corede.engine.models import RFNode, SwitchedBank

ElectricalMode = Literal["active", "standby", "off"]
InterfaceAvailability = Literal["available", "unavailable", "unresolved"]
ChassisMembership = Literal["included", "excluded", "unresolved"]
EvidencePolicy = Literal["default", "measured_only"]


def _is_finite_pos(val: float) -> bool:
    f = float(val)
    return math.isfinite(f) and f > 0.0


class FreqIntervalHz(BaseModel):
    """Closed frequency interval in IEEE-754 binary64 Hz."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    f_min_hz: float = Field(gt=0.0)
    f_max_hz: float = Field(gt=0.0)
    allow_point: bool = False

    @model_validator(mode="after")
    def _validate_interval(self) -> FreqIntervalHz:
        lo = float(self.f_min_hz)
        hi = float(self.f_max_hz)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo > 0.0 and hi > 0.0):
            raise ValueError(f"Frequency interval endpoints must be finite and > 0 Hz, got ({lo}, {hi}).")
        if self.allow_point:
            if lo > hi:
                raise ValueError(f"Frequency interval requires f_min_hz <= f_max_hz, got ({lo}, {hi}).")
        else:
            if not (lo < hi):
                raise ValueError(
                    f"Positive-width frequency interval collapsed or inverted in binary64 Hz: ({lo!r}, {hi!r})."
                )
        self.f_min_hz = lo
        self.f_max_hz = hi
        return self


class FreqGridRange(BaseModel):
    """Authored parent range for generating brief evaluation sample coordinates."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    f_min_hz: float = Field(gt=0.0)
    f_max_hz: float = Field(gt=0.0)
    n_points: int | None = Field(default=None, ge=2)
    step_hz: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_range(self) -> FreqGridRange:
        lo = float(self.f_min_hz)
        hi = float(self.f_max_hz)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
            raise ValueError(f"FreqGridRange requires 0 < f_min_hz < f_max_hz in binary64, got ({lo!r}, {hi!r}).")
        if self.n_points is None and self.step_hz is None:
            raise ValueError("FreqGridRange requires either n_points (>= 2) or step_hz (> 0).")
        if self.n_points is not None and self.step_hz is not None:
            raise ValueError("FreqGridRange accepts either n_points or step_hz, not both.")
        self.f_min_hz = lo
        self.f_max_hz = hi
        return self


class SampleGridSpec(BaseModel):
    """Brief sample-grid definition preserving authored parent ranges."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    ranges: list[FreqGridRange] = Field(default_factory=list)
    explicit_freqs_hz: list[float] = Field(default_factory=list)
    adaptive_refinements: bool = False

    @model_validator(mode="after")
    def _validate_grid(self) -> SampleGridSpec:
        for f in self.explicit_freqs_hz:
            if not _is_finite_pos(f):
                raise ValueError(f"SampleGridSpec explicit frequency must be finite > 0 Hz, got {f!r}.")
        if not self.ranges and not self.explicit_freqs_hz:
            raise ValueError("SampleGridSpec must specify at least one range or explicit_freqs_hz.")
        return self


class PhysicalRFPlane(BaseModel):
    """Named installed physical RF reference plane."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    plane_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str | None = None


class ChassisBoundary(BaseModel):
    """Named steady-state chassis power boundary."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    boundary_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str | None = None


class OperatingCondition(BaseModel):
    """Named case-local operating condition (steady dwell or bounded envelope)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    condition_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    kind: Literal["steady_dwell", "bounded_envelope"] = "steady_dwell"
    temp_c: float | None = None
    temp_span_c: tuple[float, float] | None = None
    supply_v: float | None = Field(default=None, gt=0.0)
    dwell_label: str | None = None
    tuning_activity: str | None = None
    load_profile: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    covers_condition_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_condition(self) -> OperatingCondition:
        if self.temp_span_c is not None:
            if self.temp_span_c[0] > self.temp_span_c[1]:
                raise ValueError(f"OperatingCondition '{self.condition_id}' temp_span_c must have min <= max.")
        return self


class OperatingCase(BaseModel):
    """System-level operating case owning shared conditions and temperature corners."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    case_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    role: Literal["required", "exploratory"] = "required"
    acquisition_mode: Literal["separate_dwells", "simultaneous_independent"] = "separate_dwells"
    sampled_temp_corners_c: list[float] = Field(default_factory=list)
    conditions: list[OperatingCondition] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_case(self) -> OperatingCase:
        seen: set[str] = set()
        for c in self.conditions:
            if c.condition_id in seen:
                raise ValueError(f"Duplicate condition_id '{c.condition_id}' in case '{self.case_id}'.")
            seen.add(c.condition_id)
        for tc in self.sampled_temp_corners_c:
            if not math.isfinite(float(tc)):
                raise ValueError("OperatingCase.sampled_temp_corners_c must contain finite values.")
        return self


class SourceNoiseBasis(BaseModel):
    """Explicit brief-authorized source impedance, antenna noise, and stimulus basis."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    source_mode: Literal["brief_explicit", "member_antenna", "nominal_50ohm", "unset"] = "member_antenna"
    gamma_s_real: float | None = None
    gamma_s_imag: float | None = None
    noise_mode: Literal["brief_explicit", "member_antenna", "nominal_290k", "unset"] = "member_antenna"
    t_ant_signal_k: float | None = Field(default=None, ge=0.0)
    t_ant_image_k: float | None = Field(default=None, ge=0.0)
    t_ant_leaves_k: dict[str, float] | None = None
    stimulus_mode: Literal["brief_explicit", "cleared", "member_blocker_authorized"] = "cleared"
    p_avail_s_dbm: float | None = None

    @model_validator(mode="after")
    def _validate_basis(self) -> SourceNoiseBasis:
        if self.t_ant_leaves_k is not None:
            valid_leaves = {"sig_sig", "sig_im1", "im2_sig", "im2_im1"}
            for k, v in self.t_ant_leaves_k.items():
                if k not in valid_leaves:
                    raise ValueError(
                        f"SourceNoiseBasis.t_ant_leaves_k has unknown leaf '{k}'; allowed: {sorted(valid_leaves)}."
                    )
                if not (math.isfinite(float(v)) and float(v) >= 0.0):
                    raise ValueError(f"SourceNoiseBasis.t_ant_leaves_k['{k}'] must be finite >= 0 K.")
        if self.source_mode == "brief_explicit":
            if self.gamma_s_real is None or self.gamma_s_imag is None:
                raise ValueError("SourceNoiseBasis with source_mode='brief_explicit' requires gamma_s_real and gamma_s_imag.")
            if abs(complex(self.gamma_s_real, self.gamma_s_imag)) >= 1.0:
                raise ValueError("SourceNoiseBasis brief_explicit gamma_s must satisfy |Gamma_s| < 1.")
        if self.noise_mode == "brief_explicit":
            has_sig = self.t_ant_signal_k is not None or (
                self.t_ant_leaves_k is not None and "sig_sig" in self.t_ant_leaves_k
            )
            if not has_sig:
                raise ValueError(
                    "SourceNoiseBasis with noise_mode='brief_explicit' requires t_ant_signal_k or t_ant_leaves_k['sig_sig']."
                )
        if self.stimulus_mode == "brief_explicit" and self.p_avail_s_dbm is None:
            raise ValueError("SourceNoiseBasis with stimulus_mode='brief_explicit' requires p_avail_s_dbm.")
        return self


class WindowSpec(BaseModel):
    """Centered occupied instantaneous window requirement for a service."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    occupied_width_hz: float = Field(gt=0.0)
    edge_guard_hz: float = Field(default=0.0, ge=0.0)
    acceptance_criterion: str = Field(min_length=1)
    required_condition_ids: list[str] = Field(default_factory=list)
    evidence_policy: EvidencePolicy = "default"

    @property
    def required_window_hz(self) -> float:
        """Total required centered window width including symmetric edge guards."""
        return float(self.occupied_width_hz) + 2.0 * float(self.edge_guard_hz)


class Service(BaseModel):
    """Required receiver service belonging to an operating case."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    service_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    required_intervals_hz: list[FreqIntervalHz] = Field(min_length=1)
    required_plane_id: str = Field(min_length=1)
    sample_grid: SampleGridSpec | None = None
    rbw_hz: float | None = Field(default=None, gt=0.0)
    rtbw_hz: float | None = Field(default=None, gt=0.0)
    ref_snr_db: float | None = None
    linearity_mode: Literal["coherent", "incoherent"] | None = None
    source_noise_basis: SourceNoiseBasis = Field(default_factory=SourceNoiseBasis)
    window_spec: WindowSpec | None = None
    joint_acquisition_condition_ids: list[str] = Field(default_factory=list)
    joint_acquisition_policy: EvidencePolicy = "default"


class SampledTargetRequirement(BaseModel):
    """Scoped sampled MDS maximum or SFDR3 minimum requirement."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    method: Literal["sampled_target"] = "sampled_target"
    requirement_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str | None = None
    source_ref: str | None = None
    role: Literal["governing", "diagnostic"] = "governing"
    service_id: str = Field(min_length=1)
    metric: Literal["MDS", "SFDR3"]
    limit: float
    scope_intervals_hz: list[FreqIntervalHz] | None = None
    admit_estimated: bool = False
    measured_only: bool = False
    source_text: str | None = None
    verification_method_note: str | None = None


class StaticHandoffRequirement(BaseModel):
    """Static seam window or paired metric step requirement."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    method: Literal["static_handoff"] = "static_handoff"
    requirement_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str | None = None
    source_ref: str | None = None
    role: Literal["governing", "diagnostic"] = "governing"
    service_id: str = Field(min_length=1)
    handoff_scope: Literal["every_change", "exact_center"]
    seam_freq_hz: float | None = Field(default=None, gt=0.0)
    check_kind: Literal["window", "metric_step"]
    metric: Literal["MDS", "SFDR3"] | None = None
    max_abs_step: float | None = Field(default=None, ge=0.0)
    admit_estimated: bool = False
    measured_only: bool = False
    source_text: str | None = None
    verification_method_note: str | None = None

    @model_validator(mode="after")
    def _validate_handoff_req(self) -> StaticHandoffRequirement:
        if self.handoff_scope == "exact_center" and self.seam_freq_hz is None:
            raise ValueError("StaticHandoffRequirement with handoff_scope='exact_center' requires seam_freq_hz.")
        if self.check_kind == "metric_step":
            if self.metric is None or self.max_abs_step is None:
                raise ValueError("StaticHandoffRequirement with check_kind='metric_step' requires metric and max_abs_step.")
        return self


class ChassisPowerRequirement(BaseModel):
    """Steady-state W maximum at a named chassis boundary across scoped cases/conditions."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    method: Literal["chassis_power"] = "chassis_power"
    requirement_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str | None = None
    source_ref: str | None = None
    role: Literal["governing", "diagnostic"] = "governing"
    boundary_id: str = Field(min_length=1)
    max_power_w: float = Field(ge=0.0)
    case_condition_scopes: dict[str, list[str]] = Field(min_length=1)
    measured_only: bool = False
    source_text: str | None = None
    verification_method_note: str | None = None


class ExternalObligationRequirement(BaseModel):
    """Named open engineering obligation tracked with source citations."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    method: Literal["external_obligation"] = "external_obligation"
    requirement_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    description: str | None = None
    source_ref: str | None = None
    role: Literal["governing", "diagnostic"] = "governing"
    scope_description: str = Field(min_length=1)
    case_id: str | None = None
    service_id: str | None = None
    reason: str = Field(min_length=1)
    source_text: str | None = None
    verification_method_note: str | None = None


SuiteRequirement = Annotated[
    Union[
        SampledTargetRequirement,
        StaticHandoffRequirement,
        ChassisPowerRequirement,
        ExternalObligationRequirement,
    ],
    Field(discriminator="method"),
]


class SourceDocumentRef(BaseModel):
    """Reference to an incoming specification or supporting source document."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    doc_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    ref: str = Field(min_length=1)
    revision: str | None = None
    note: str | None = None


class BriefClauseDraft(BaseModel):
    """Unmapped or ambiguous incoming specification clause preserved on SuiteBrief."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    clause_id: str = Field(min_length=1)
    source_ref: str | None = None
    raw_text: str = Field(min_length=1)
    proposed_method: str | None = None
    proposed_service_id: str | None = None
    ambiguity_note: str | None = None
    status: Literal["unmapped", "needs_confirmation", "deferred"] = "unmapped"
    raw_fields: dict[str, str] = Field(default_factory=dict)


class DerivedAllocationRef(BaseModel):
    """Derived receiver-level budget allocation traced back to a parent SuiteRequirement."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    allocation_ref_id: str = Field(min_length=1)
    parent_requirement_id: str = Field(min_length=1)
    target_definition_id: str | None = None
    target_metric: str = Field(min_length=1)
    allocated_limit: float | None = None
    unit: str | None = None
    rationale: str = ""


class StageGroupMeta(BaseModel):
    """Navigational/review grouping of stages within a ReceiverDefinition (zero solver impact)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    group_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    stage_ids: list[str] = Field(default_factory=list)
    collapsed_default: bool = False


class SuiteBrief(BaseModel):
    """Shared system-level brief frozen across architecture comparisons."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    brief_id: str = Field(default_factory=lambda: f"brf_{uuid.uuid4().hex[:12]}", min_length=1)
    engineering_question: str | None = None
    source_revision: str | None = None
    source_documents: list[SourceDocumentRef] = Field(default_factory=list)
    physical_planes: list[PhysicalRFPlane] = Field(default_factory=list)
    chassis_boundary: ChassisBoundary | None = None
    cases: list[OperatingCase] = Field(default_factory=list)
    services: list[Service] = Field(default_factory=list)
    requirements: list[SuiteRequirement] = Field(default_factory=list)
    unmapped_clauses: list[BriefClauseDraft] = Field(default_factory=list)
    derived_allocations: list[DerivedAllocationRef] = Field(default_factory=list)


class ReceiverDefinition(BaseModel):
    """Reusable embedded receiver definition backed by DesignDocument."""

    model_config = ConfigDict(arbitrary_types_allowed=True, allow_inf_nan=False, extra="forbid")

    definition_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    design: DesignDocument
    native_input_plane_label: str = "antenna_available_input"
    stage_groups: list[StageGroupMeta] = Field(default_factory=list)


class ReceiverInstance(BaseModel):
    """Installed physical receiver assembly referencing a ReceiverDefinition."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    instance_id: str = Field(min_length=1)
    definition_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    native_plane_id: str = Field(min_length=1)
    chassis_membership: ChassisMembership = "unresolved"


class SharedResource(BaseModel):
    """Shared or auxiliary installed hardware item."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    resource_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    chassis_membership: ChassisMembership = "unresolved"
    metadata: dict[str, Any] = Field(default_factory=dict)


class InternalAttachment(BaseModel):
    """Live attachment to a stage port inside an instance's current definition."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    instance_id: str = Field(min_length=1)
    stage_id: str = Field(min_length=1)
    port: Literal["in", "out", "lo", "clk", "aux"] = "in"


class UnresolvedAttachment(BaseModel):
    """Explicitly unresolved attachment preserving historical context for repair."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    instance_id: str = Field(min_length=1)
    prior_stage_id: str | None = None
    prior_port: str | None = None
    reason: str = Field(min_length=1)


class SystemInterface(BaseModel):
    """Declared RF/control connection exposing physical planes and optional correspondence."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    interface_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    role: Literal["rf_input", "rf_feed", "internal_tap", "lo_dist", "clk_dist", "aux"] = "rf_input"
    source_endpoint: str | None = None
    target_instance_id: str | None = None
    internal_attachment: InternalAttachment | None = None
    unresolved_attachment: UnresolvedAttachment | None = None
    exposed_plane_ids: list[str] = Field(default_factory=list)
    direct_plane_correspondence: dict[str, str] = Field(default_factory=dict)
    driver_resource_id: str | None = None

    @property
    def connected_instances(self) -> set[str]:
        endpoints = [self.target_instance_id]
        if self.internal_attachment is not None:
            endpoints.append(self.internal_attachment.instance_id)
        if self.unresolved_attachment is not None:
            endpoints.append(self.unresolved_attachment.instance_id)
        return {instance_id for instance_id in endpoints if instance_id is not None}

    @model_validator(mode="after")
    def _validate_attachments(self) -> SystemInterface:
        if self.internal_attachment is not None and self.unresolved_attachment is not None:
            raise ValueError(
                f"SystemInterface '{self.interface_id}' cannot have both internal_attachment and unresolved_attachment."
            )
        return self


class OperatingConfiguration(BaseModel):
    """Steady operating configuration with modes, interface availabilities, and RF states."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    config_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    instance_modes: dict[str, ElectricalMode] = Field(default_factory=dict)
    resource_modes: dict[str, ElectricalMode] = Field(default_factory=dict)
    interface_availability: dict[str, InterfaceAvailability] = Field(default_factory=dict)
    instance_rf_states: dict[str, str | None] = Field(default_factory=dict)


class CaseAssignment(BaseModel):
    """Maps an OperatingCase to an OperatingConfiguration (or explicit None/unresolved)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    case_id: str = Field(min_length=1)
    config_id: str | None = None


class Allocation(BaseModel):
    """Candidate-specific receiver route for a service over eligible intervals."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    allocation_id: str = Field(min_length=1)
    service_id: str = Field(min_length=1)
    instance_id: str = Field(min_length=1)
    interface_id: str = Field(min_length=1)
    eligible_intervals_hz: list[FreqIntervalHz] = Field(min_length=1)
    role: Literal["primary", "diagnostic"] = "primary"
    priority: int = 0


class Handoff(BaseModel):
    """Static seam declaration between two physical routes at an exact center."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    handoff_id: str = Field(min_length=1)
    service_id: str = Field(min_length=1)
    seam_freq_hz: float = Field(gt=0.0)
    from_allocation_id: str = Field(min_length=1)
    to_allocation_id: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_distinct_allocs(self) -> Handoff:
        if self.from_allocation_id == self.to_allocation_id:
            raise ValueError("Handoff from_allocation_id and to_allocation_id must be distinct.")
        return self


class WindowObservation(BaseModel):
    """Full-path instantaneous window observation or exclusion bound."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    observation_id: str = Field(min_length=1)
    instance_id: str = Field(min_length=1)
    interface_id: str = Field(min_length=1)
    config_id: str = Field(min_length=1)
    plane_id: str = Field(min_length=1)
    case_id: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    condition_ids: list[str] = Field(default_factory=list)
    condition_match: dict[str, Any] = Field(default_factory=dict)
    acquisition_setting: str = "default"
    criterion: str = ""
    observed_window_hz: float | None = Field(default=None, gt=0.0)
    support_mode: Literal[
        "verified_centers",
        "usable_rf_intervals",
        "explicit_exclusion",
        "exhaustive_support_bound",
    ]
    intervals_hz: list[FreqIntervalHz] = Field(default_factory=list)
    centers_hz: list[float] = Field(default_factory=list)
    jointly_usable_group: str | None = None
    covers_full_path: bool = True
    origin: EvidenceOrigin = "unknown"
    source_ref: str = ""
    basis_revision: str | None = None
    revalidation_note: str | None = None
    recorded_at: str | None = None

    @model_validator(mode="after")
    def _validate_obs(self) -> WindowObservation:
        for f in self.centers_hz:
            if not _is_finite_pos(f):
                raise ValueError("WindowObservation.centers_hz must contain finite > 0 Hz.")
        return self


class ChassisPowerEntry(BaseModel):
    """Scoped steady-state chassis power bound, measurement, or estimate."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    entry_id: str = Field(min_length=1)
    scope_kind: Literal["whole_boundary", "owner"]
    boundary_id: str = Field(min_length=1)
    owner_id: str | None = None
    covered_owner_ids: list[str] = Field(default_factory=list)
    config_id: str = Field(min_length=1)
    case_id: str | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    condition_ids: list[str] = Field(default_factory=list)
    condition_match: dict[str, Any] = Field(default_factory=dict)
    applies_to_envelope: bool = False
    bound_kind: Literal["unasserted", "upper", "lower", "interval", "nominal", "exact"] = "unasserted"
    power_w: float | None = Field(default=None, ge=0.0)
    lower_w: float | None = Field(default=None, ge=0.0)
    upper_w: float | None = Field(default=None, ge=0.0)
    uncertainty_plus_minus_w: float | None = Field(default=None, ge=0.0)
    uncertainty_admissible_as_bound: bool = False
    exact_admitted: bool = False
    is_zero_draw_declaration: bool = False
    origin: EvidenceOrigin = "unknown"
    source_ref: str = ""
    basis_revision: str | None = None
    revalidation_note: str | None = None
    recorded_at: str | None = None

    @model_validator(mode="after")
    def _validate_power_entry(self) -> ChassisPowerEntry:
        if self.scope_kind == "owner" and not self.owner_id:
            raise ValueError("ChassisPowerEntry with scope_kind='owner' requires owner_id.")
        if self.bound_kind == "unasserted":
            return self
        if self.bound_kind == "interval":
            if self.lower_w is None or self.upper_w is None:
                raise ValueError("ChassisPowerEntry with bound_kind='interval' requires lower_w and upper_w.")
            if self.lower_w > self.upper_w:
                raise ValueError("ChassisPowerEntry interval requires lower_w <= upper_w.")
        elif self.bound_kind == "exact":
            if not self.exact_admitted:
                raise ValueError("ChassisPowerEntry with bound_kind='exact' requires exact_admitted=True.")
            if self.power_w is None:
                raise ValueError("ChassisPowerEntry with bound_kind='exact' requires power_w.")
        elif self.bound_kind in ("upper", "lower", "nominal"):
            if self.power_w is None:
                raise ValueError(f"ChassisPowerEntry with bound_kind='{self.bound_kind}' requires power_w.")
        return self


class JointAcquisitionDeclaration(BaseModel):
    """Simultaneous-case joint acquisition support or conflict declaration."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    declaration_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    config_id: str = Field(min_length=1)
    path_pairs: list[tuple[str, str]] = Field(default_factory=list)
    shared_resource_ids: list[str] = Field(default_factory=list)
    condition_ids: list[str] = Field(default_factory=list)
    condition_match: dict[str, Any] = Field(default_factory=dict)
    outcome: Literal["unasserted", "supported", "conflict"] = "unasserted"
    origin: EvidenceOrigin = "unknown"
    source_ref: str = ""
    basis_revision: str | None = None
    revalidation_note: str | None = None
    recorded_at: str | None = None


class VerificationInputs(BaseModel):
    """Container for suite-level window, power, and joint-acquisition declarations."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    window_observations: list[WindowObservation] = Field(default_factory=list)
    chassis_power_entries: list[ChassisPowerEntry] = Field(default_factory=list)
    joint_acquisition_declarations: list[JointAcquisitionDeclaration] = Field(default_factory=list)


class UnresolvedAssetEntry(BaseModel):
    """Explicitly unresolved external asset recorded on a suite draft for repair."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    definition_id: str = Field(min_length=1)
    stage_id: str = Field(min_length=1)
    field_name: str = Field(min_length=1)
    state_key: str | None = None
    locator: str = Field(min_length=1)
    reason: str = "missing_asset"


def find_unbound_machine_locators(
    def_obj: ReceiverDefinition,
    unresolved_assets: list[UnresolvedAssetEntry],
) -> list[tuple[str, str, str | None, str]]:
    """Return any (stage_id, field_name, state_key, locator) not bound to embedded bytes or UnresolvedAssetEntry."""
    doc = def_obj.design
    bound_keys = {
        (b.stage_id, _binding_field(b), b.state_key)
        for b in doc.evidence_bindings
        if b.artifact_id is not None and b.artifact_id in doc.artifacts
    }
    unresolved_keys = {
        (u.stage_id, u.field_name, u.state_key)
        for u in unresolved_assets
        if u.definition_id == def_obj.definition_id
    }
    unbound: list[tuple[str, str, str | None, str]] = []

    def _visit(node: RFNode) -> None:
        if isinstance(node, SwitchedBank):
            for br in node.branches:
                for sub in br.stages:
                    _visit(sub)
        for attr in KNOWN_ARTIFACT_PATH_FIELDS:
            val = getattr(node, attr, None)
            if val is not None:
                key = (node.id, attr, None)
                if key not in bound_keys and key not in unresolved_keys:
                    unbound.append((node.id, attr, None, str(val)))
        smap = getattr(node, "state_s2p_paths", None)
        if isinstance(smap, dict):
            for sk, sp in smap.items():
                key = (node.id, "state_s2p_paths", str(sk))
                if key not in bound_keys and key not in unresolved_keys:
                    unbound.append((node.id, "state_s2p_paths", str(sk), str(sp)))

    ch = doc.chain
    if ch.antenna is not None:
        _visit(ch.antenna)
    for st in ch.stages:
        _visit(st)
    if ch.adc is not None:
        _visit(ch.adc)
    return unbound


def _collect_chain_stage_ids(def_obj: ReceiverDefinition) -> set[str]:
    chain = def_obj.design.chain
    ids: set[str] = set()
    if chain.antenna is not None:
        ids.add(chain.antenna.id)
    for st in chain.stages:
        ids.add(st.id)
        if isinstance(st, SwitchedBank):
            for br in st.branches:
                for sub in br.stages:
                    ids.add(sub.id)
    if chain.adc is not None:
        ids.add(chain.adc.id)
    return ids


def _check_unique(items: list[Any], attr: str, label: str) -> set[str]:
    seen: set[str] = set()
    for item in items:
        val = getattr(item, attr)
        if val in seen:
            raise ValueError(f"Duplicate {label} '{val}'.")
        seen.add(val)
    return seen


class SystemSuite(BaseModel):
    """Editable multi-receiver SystemSuite artifact (.corede-suite.json)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, allow_inf_nan=False, extra="forbid")

    format: Literal["corede.suite"] = "corede.suite"
    format_version: Literal[1] = 1
    suite_id: str = Field(default_factory=lambda: f"ste_{uuid.uuid4().hex[:12]}", min_length=1)
    lineage_id: str = Field(default_factory=lambda: f"slin_{uuid.uuid4().hex[:12]}", min_length=1)
    name: str = Field(default="Untitled SystemSuite", min_length=1)
    brief: SuiteBrief
    designs: list[ReceiverDefinition] = Field(default_factory=list)
    instances: list[ReceiverInstance] = Field(default_factory=list)
    resources: list[SharedResource] = Field(default_factory=list)
    interfaces: list[SystemInterface] = Field(default_factory=list)
    configurations: list[OperatingConfiguration] = Field(default_factory=list)
    case_assignments: list[CaseAssignment] = Field(default_factory=list)
    allocations: list[Allocation] = Field(default_factory=list)
    handoffs: list[Handoff] = Field(default_factory=list)
    verification_inputs: VerificationInputs = Field(default_factory=VerificationInputs)
    unresolved_assets: list[UnresolvedAssetEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_suite_references(self) -> SystemSuite:
        plane_ids = _check_unique(self.brief.physical_planes, "plane_id", "plane_id")
        case_ids = _check_unique(self.brief.cases, "case_id", "case_id")
        service_ids = _check_unique(self.brief.services, "service_id", "service_id")
        _check_unique(self.brief.requirements, "requirement_id", "requirement_id")
        def_ids = _check_unique(self.designs, "definition_id", "definition_id")
        inst_ids = _check_unique(self.instances, "instance_id", "instance_id")
        res_ids = _check_unique(self.resources, "resource_id", "resource_id")
        iface_ids = _check_unique(self.interfaces, "interface_id", "interface_id")
        cfg_ids = _check_unique(self.configurations, "config_id", "config_id")
        alloc_ids = _check_unique(self.allocations, "allocation_id", "allocation_id")
        _check_unique(self.handoffs, "handoff_id", "handoff_id")
        _check_unique(self.verification_inputs.window_observations, "observation_id", "observation_id")
        _check_unique(self.verification_inputs.chassis_power_entries, "entry_id", "entry_id")
        _check_unique(self.verification_inputs.joint_acquisition_declarations, "declaration_id", "declaration_id")

        defs_by_id = {d.definition_id: d for d in self.designs}
        inst_by_id = {i.instance_id: i for i in self.instances}
        cases_by_id = {c.case_id: c for c in self.brief.cases}
        svcs_by_id = {s.service_id: s for s in self.brief.services}
        allocs_by_id = {a.allocation_id: a for a in self.allocations}

        for inst in self.instances:
            if inst.definition_id not in def_ids:
                raise ValueError(
                    f"ReceiverInstance '{inst.instance_id}' references unknown definition_id '{inst.definition_id}'."
                )

        for svc in self.brief.services:
            if svc.case_id not in case_ids:
                raise ValueError(f"Service '{svc.service_id}' references unknown case_id '{svc.case_id}'.")
            if svc.required_plane_id not in plane_ids:
                raise ValueError(
                    f"Service '{svc.service_id}' references unknown required_plane_id '{svc.required_plane_id}'."
                )
            if svc.window_spec is not None:
                c_ids = {c.condition_id for c in cases_by_id[svc.case_id].conditions}
                for cid in svc.window_spec.required_condition_ids:
                    if cid not in c_ids:
                        raise ValueError(
                            f"Service '{svc.service_id}' window_spec references unknown condition_id '{cid}'."
                        )

        for req in self.brief.requirements:
            if isinstance(req, (SampledTargetRequirement, StaticHandoffRequirement)):
                if req.service_id not in service_ids:
                    raise ValueError(
                        f"Requirement '{req.requirement_id}' references unknown service_id '{req.service_id}'."
                    )
                if isinstance(req, SampledTargetRequirement) and req.scope_intervals_hz is not None:
                    svc = svcs_by_id[req.service_id]
                    for sc in req.scope_intervals_hz:
                        if not any(
                            iv.f_min_hz <= sc.f_min_hz and sc.f_max_hz <= iv.f_max_hz
                            for iv in svc.required_intervals_hz
                        ):
                            raise ValueError(
                                f"Requirement '{req.requirement_id}' scope interval ({sc.f_min_hz}, {sc.f_max_hz}) "
                                f"falls outside service '{svc.service_id}' required intervals."
                            )
            elif isinstance(req, ChassisPowerRequirement):
                if self.brief.chassis_boundary is None or req.boundary_id != self.brief.chassis_boundary.boundary_id:
                    raise ValueError(
                        f"ChassisPowerRequirement '{req.requirement_id}' references unknown boundary_id '{req.boundary_id}'."
                    )
                for cid in req.case_condition_scopes:
                    if cid not in case_ids:
                        raise ValueError(
                            f"ChassisPowerRequirement '{req.requirement_id}' references unknown case_id '{cid}'."
                        )
            elif isinstance(req, ExternalObligationRequirement):
                if req.case_id is not None and req.case_id not in case_ids:
                    raise ValueError(
                        f"ExternalObligationRequirement '{req.requirement_id}' references unknown case_id '{req.case_id}'."
                    )
                if req.service_id is not None and req.service_id not in service_ids:
                    raise ValueError(
                        f"ExternalObligationRequirement '{req.requirement_id}' references unknown service_id '{req.service_id}'."
                    )

        for iface in self.interfaces:
            if iface.target_instance_id is not None and iface.target_instance_id not in inst_ids:
                raise ValueError(
                    f"SystemInterface '{iface.interface_id}' references unknown target_instance_id '{iface.target_instance_id}'."
                )
            if iface.driver_resource_id is not None and iface.driver_resource_id not in res_ids:
                raise ValueError(
                    f"SystemInterface '{iface.interface_id}' references unknown driver_resource_id '{iface.driver_resource_id}'."
                )
            if iface.internal_attachment is not None:
                att = iface.internal_attachment
                if att.instance_id not in inst_ids:
                    raise ValueError(
                        f"SystemInterface '{iface.interface_id}' internal_attachment references unknown instance_id '{att.instance_id}'."
                    )
                d_obj = defs_by_id[inst_by_id[att.instance_id].definition_id]
                if att.stage_id not in _collect_chain_stage_ids(d_obj):
                    raise ValueError(
                        f"SystemInterface '{iface.interface_id}' internal_attachment references unknown stage_id "
                        f"'{att.stage_id}' in definition '{d_obj.definition_id}'."
                    )
            if iface.unresolved_attachment is not None:
                if iface.unresolved_attachment.instance_id not in inst_ids:
                    raise ValueError(
                        f"SystemInterface '{iface.interface_id}' unresolved_attachment references unknown instance_id "
                        f"'{iface.unresolved_attachment.instance_id}'."
                    )

        seen_ca_cases: set[str] = set()
        for ca in self.case_assignments:
            if ca.case_id not in case_ids:
                raise ValueError(f"CaseAssignment references unknown case_id '{ca.case_id}'.")
            if ca.case_id in seen_ca_cases:
                raise ValueError(f"Duplicate CaseAssignment for case_id '{ca.case_id}'.")
            seen_ca_cases.add(ca.case_id)
            if ca.config_id is not None and ca.config_id not in cfg_ids:
                raise ValueError(f"CaseAssignment for '{ca.case_id}' references unknown config_id '{ca.config_id}'.")

        for cfg in self.configurations:
            for iid in cfg.instance_modes:
                if iid not in inst_ids:
                    raise ValueError(f"OperatingConfiguration '{cfg.config_id}' references unknown instance_id '{iid}'.")
            for rid in cfg.resource_modes:
                if rid not in res_ids:
                    raise ValueError(f"OperatingConfiguration '{cfg.config_id}' references unknown resource_id '{rid}'.")
            for ifid in cfg.interface_availability:
                if ifid not in iface_ids:
                    raise ValueError(
                        f"OperatingConfiguration '{cfg.config_id}' references unknown interface_id '{ifid}'."
                    )

        ifaces_by_id = {x.interface_id: x for x in self.interfaces}
        for alloc in self.allocations:
            if alloc.service_id not in service_ids:
                raise ValueError(f"Allocation '{alloc.allocation_id}' references unknown service_id '{alloc.service_id}'.")
            if alloc.instance_id not in inst_ids:
                raise ValueError(
                    f"Allocation '{alloc.allocation_id}' references unknown instance_id '{alloc.instance_id}'."
                )
            if alloc.interface_id not in iface_ids:
                raise ValueError(
                    f"Allocation '{alloc.allocation_id}' references unknown interface_id '{alloc.interface_id}'."
                )
            iface = ifaces_by_id[alloc.interface_id]
            connected_insts = iface.connected_instances
            if connected_insts != {alloc.instance_id}:
                raise ValueError(
                    f"Allocation '{alloc.allocation_id}' assigns instance '{alloc.instance_id}' to interface "
                    f"'{alloc.interface_id}', which connects {sorted(connected_insts) or ['<none>']}."
                )

        for evidence in [*self.verification_inputs.window_observations, *self.verification_inputs.chassis_power_entries]:
            if evidence.case_id is not None:
                case = cases_by_id.get(evidence.case_id)
                if case is None:
                    raise ValueError(f"Evidence references unknown case '{evidence.case_id}'.")
                unknown = set(evidence.condition_ids) - {condition.condition_id for condition in case.conditions}
                if unknown:
                    raise ValueError(f"Evidence references unknown conditions in case '{case.case_id}': {sorted(unknown)}.")

        for ho in self.handoffs:
            if ho.service_id not in service_ids:
                raise ValueError(f"Handoff '{ho.handoff_id}' references unknown service_id '{ho.service_id}'.")
            if ho.from_allocation_id not in alloc_ids or ho.to_allocation_id not in alloc_ids:
                raise ValueError(f"Handoff '{ho.handoff_id}' references unknown allocation_id.")
            if allocs_by_id[ho.from_allocation_id].service_id != ho.service_id or allocs_by_id[ho.to_allocation_id].service_id != ho.service_id:
                raise ValueError(f"Handoff '{ho.handoff_id}' allocations must belong to service '{ho.service_id}'.")

        for ua in self.unresolved_assets:
            if ua.definition_id not in def_ids:
                raise ValueError(
                    f"UnresolvedAssetEntry references unknown definition_id '{ua.definition_id}'."
                )

        for def_obj in self.designs:
            unbound = find_unbound_machine_locators(def_obj, self.unresolved_assets)
            if unbound:
                desc = ", ".join(
                    f"{sid}.{fld}{f'[{sk}]' if sk else ''}={loc}" for sid, fld, sk, loc in unbound
                )
                raise ValueError(
                    f"Definition '{def_obj.definition_id}' contains unbound machine-consumed asset locator(s): {desc}. "
                    "Embed the asset bytes via import_design_into_suite/attach_asset_to_suite_definition or record an explicit UnresolvedAssetEntry."
                )

        return self
