"""Versioned declarative DesignDocument (.corede.json) codec and legacy importers.

Zero NiceGUI imports.
"""

from __future__ import annotations

from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, Literal, Sequence
import uuid

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from corede.engine.evidence import (
    EmbeddedArtifact,
    EvidenceBinding,
    embed_chain_artifacts,
)
from corede.engine.identity import canonical_digest, normalize_v1_chain_dump
from corede.engine.models import (
    AGCState,
    CalTree,
    Chain,
    ChannelArray,
    ConservatismConfig,
    LOBranch,
    LOTree,
    RequirementSpec,
    RFNode,
    SwitchedBank,
)


# ---------------------------------------------------------------------------
# Pure-Pydantic legacy workspace models (shared with corede.ui.workspace)
# ---------------------------------------------------------------------------
class EvaluationView(BaseModel):
    """Requirements and the independent evaluation grid for a draft."""

    model_config = ConfigDict(allow_inf_nan=False)

    requirement: RequirementSpec
    requirement_source: str
    freqs_hz: list[float] = Field(min_length=2)
    freq_idx: int = Field(ge=0)
    ladder_corner_c: float | None = None

    @model_validator(mode="after")
    def validate_grid(self) -> EvaluationView:
        if self.freqs_hz[0] <= 0 or any(a >= b for a, b in zip(self.freqs_hz, self.freqs_hz[1:])):
            raise ValueError("Evaluation frequencies must be positive and strictly increasing.")
        if self.freq_idx >= len(self.freqs_hz):
            raise ValueError("Reference frequency index falls outside the evaluation grid.")
        return self


class WorkspaceSettings(BaseModel):
    """Inputs shared by the current design and a pinned comparison."""

    model_config = ConfigDict(allow_inf_nan=False)

    max_blocker_dbm: float
    temp_c: float
    conservatism: ConservatismConfig
    cosite_profile_name: str
    cosite_coupling_db: float
    cosite_notch_enabled: bool
    cosite_blanking_enabled: bool
    pll_f_loop_khz: float = Field(gt=0)
    ping_pong_lo: bool
    df_n_antennas: int = Field(ge=2, le=16)
    df_n_channels: int = Field(ge=1, le=16)
    df_baseline_m: float = Field(gt=0)
    df_agc_mode: Literal["ganged", "independent"]
    df_clock_skew_ps: float
    df_cal_directivity_db: float
    df_cal_ant_isolated: bool
    df_tdoa_sync_ns: float
    df_signal_power_dbm: float
    evb_overlay_enabled: bool
    evb_deembed_enabled: bool
    mc_trials_active: int = Field(default=200, ge=1)
    reva_target_metric: Literal["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS"]


class WorkspaceSidecar(BaseModel):
    """Session metadata layered onto a CLI-compatible chain sidecar."""

    version: Literal[1] = 1
    source_preset: str
    active_view: EvaluationView
    settings: WorkspaceSettings
    baseline_label: str
    baseline_span_hz: tuple[float, float] | None = None
    baseline: dict[str, Any]
    draft_views: dict[str, EvaluationView] = Field(default_factory=dict)
    drafts: dict[str, dict[str, Any]] = Field(default_factory=dict)
    active_tab: str = "ladder"
    show_baseline_overlay: bool = False

    @model_validator(mode="after")
    def validate_baseline_span(self) -> WorkspaceSidecar:
        if self.baseline_span_hz is not None:
            lo, hi = self.baseline_span_hz
            if not 0 < lo <= hi < float("inf"):
                raise ValueError("Baseline coverage must be a positive finite frequency span.")
        return self


# ---------------------------------------------------------------------------
# JSON serialization helpers (preserving complex arrays & InlineSParams/S1P)
# ---------------------------------------------------------------------------
def json_safe(obj: Any) -> Any:
    """Convert Pydantic, numpy, Path, complex, and Enum objects into JSON-safe primitives."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, np.complexfloating):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, complex):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, BaseModel):
        return json_safe(obj.model_dump(mode="python"))
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def json_restore(obj: Any) -> Any:
    """Inverse of ``json_safe`` restoring complex scalars and inline S-param/noise arrays."""
    if isinstance(obj, dict):
        if (
            set(obj.keys()) == {"real", "imag"}
            and isinstance(obj["real"], (int, float))
            and isinstance(obj["imag"], (int, float))
        ):
            return complex(float(obj["real"]), float(obj["imag"]))
        restored = {k: json_restore(v) for k, v in obj.items()}
        if "freqs_hz" in restored and "s" in restored and isinstance(restored["freqs_hz"], list):
            restored["freqs_hz"] = np.asarray(restored["freqs_hz"], dtype=float)
            restored["s"] = np.asarray(restored["s"], dtype=np.complex128)
            if restored.get("f_min_db") is not None:
                restored["f_min_db"] = np.asarray(restored["f_min_db"], dtype=float)
            if restored.get("gamma_opt") is not None:
                restored["gamma_opt"] = np.asarray(restored["gamma_opt"], dtype=np.complex128)
            if restored.get("rn_ohm") is not None:
                restored["rn_ohm"] = np.asarray(restored["rn_ohm"], dtype=float)
        elif "freqs_hz" in restored and "gamma" in restored and isinstance(restored["freqs_hz"], list):
            restored["freqs_hz"] = np.asarray(restored["freqs_hz"], dtype=float)
            restored["gamma"] = np.asarray(restored["gamma"], dtype=np.complex128)
        elif "freqs_hz" in restored and "s11" in restored and isinstance(restored["freqs_hz"], list):
            restored["freqs_hz"] = np.asarray(restored["freqs_hz"], dtype=float)
            restored["s11"] = np.asarray(restored["s11"], dtype=np.complex128)
        return restored
    if isinstance(obj, list):
        return [json_restore(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Versioned DesignDocument Schema
# ---------------------------------------------------------------------------
class CoherenceSetup(BaseModel):
    """Persisted array/coherence setup; derives ChannelArray.base_chain from document Chain."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    n_antennas: int = Field(default=2, ge=2)
    n_channels: int = Field(default=2, ge=1)
    baseline_m: float = Field(default=0.5, gt=0.0)
    baseline_over_lambda: float | None = Field(default=None, gt=0.0)
    array_geometry: Literal["ula", "uca"] = "uca"
    agc_mode: Literal["ganged", "independent"] = "ganged"
    rf_switch_matrix_iso_db: float = Field(default=70.0, ge=0.0)
    channel_amplitude_disparity_db: float = Field(default=0.0, ge=0.0)
    per_channel_rf_delay_s: list[float] | None = None
    per_channel_if1_delay_s: list[float] | None = None
    per_channel_if2_delay_s: list[float] | None = None
    per_channel_clock_skew_ps: list[float] | None = None
    clock_skew_tempco_ps_per_c: float = 0.0
    per_channel_dsa_step_delta_db: list[float] | None = None
    lo1_tree: LOTree | None = None
    lo2_tree: LOTree | None = None
    adc_clk_tree: LOTree | None = None
    cal_tree: CalTree | None = None
    dwell_time_s: float = Field(default=1e-3, gt=0.0)
    mux_switch_time_s: float = Field(default=10e-6, ge=0.0)
    target_doppler_hz: float = 0.0
    emitter_pn_dbc_hz: list[tuple[float, float]] | None = None
    aoa_boresight_deg: float = 0.0
    tdoa_clock_sync_ns: float = Field(default=60.0, ge=0.0)
    tdoa_signal_bw_hz: float | None = Field(default=None, gt=0.0)
    am_pm_deg_at_p1db: float | None = None
    signal_power_dbm: float = -100.0
    field_strength_uv_m: float | None = None
    blocker_power_dbm: float | None = None

    @model_validator(mode="after")
    def _validate_coherence_setup(self) -> CoherenceSetup:
        if self.n_channels > self.n_antennas:
            raise ValueError("CoherenceSetup requires n_channels <= n_antennas.")
        for name, vec in (
            ("per_channel_rf_delay_s", self.per_channel_rf_delay_s),
            ("per_channel_if1_delay_s", self.per_channel_if1_delay_s),
            ("per_channel_if2_delay_s", self.per_channel_if2_delay_s),
            ("per_channel_clock_skew_ps", self.per_channel_clock_skew_ps),
            ("per_channel_dsa_step_delta_db", self.per_channel_dsa_step_delta_db),
        ):
            if vec is not None:
                if len(vec) != self.n_channels:
                    raise ValueError(
                        f"CoherenceSetup.{name} length ({len(vec)}) must equal n_channels ({self.n_channels})."
                    )
                if not all(math.isfinite(float(v)) for v in vec):
                    raise ValueError(f"CoherenceSetup.{name} must contain finite values.")
        return self

    def to_channel_array(self, chain: Chain, *, array_id: str | None = None) -> ChannelArray:
        """Assemble a ChannelArray whose base_chain is derived strictly from ``chain``."""
        return ChannelArray(
            id=array_id or f"{chain.name or 'design'}_array",
            name=f"{chain.name} Array",
            base_chain=chain,
            channel_chains=None,
            n_antennas=self.n_antennas,
            n_channels=self.n_channels,
            baseline_m=self.baseline_m,
            baseline_over_lambda=self.baseline_over_lambda,
            array_geometry=self.array_geometry,
            agc_mode=self.agc_mode,
            rf_switch_matrix_iso_db=self.rf_switch_matrix_iso_db,
            channel_amplitude_disparity_db=self.channel_amplitude_disparity_db,
            per_channel_rf_delay_s=list(self.per_channel_rf_delay_s) if self.per_channel_rf_delay_s is not None else None,
            per_channel_if1_delay_s=list(self.per_channel_if1_delay_s) if self.per_channel_if1_delay_s is not None else None,
            per_channel_if2_delay_s=list(self.per_channel_if2_delay_s) if self.per_channel_if2_delay_s is not None else None,
            per_channel_clock_skew_ps=list(self.per_channel_clock_skew_ps) if self.per_channel_clock_skew_ps is not None else None,
            clock_skew_tempco_ps_per_c=self.clock_skew_tempco_ps_per_c,
            per_channel_dsa_step_delta_db=list(self.per_channel_dsa_step_delta_db) if self.per_channel_dsa_step_delta_db is not None else None,
            lo1_tree=self.lo1_tree,
            lo2_tree=self.lo2_tree,
            adc_clk_tree=self.adc_clk_tree,
            cal_tree=self.cal_tree,
            dwell_time_s=self.dwell_time_s,
            mux_switch_time_s=self.mux_switch_time_s,
            target_doppler_hz=self.target_doppler_hz,
            emitter_pn_dbc_hz=list(self.emitter_pn_dbc_hz) if self.emitter_pn_dbc_hz is not None else None,
            aoa_boresight_deg=self.aoa_boresight_deg,
            tdoa_clock_sync_ns=self.tdoa_clock_sync_ns,
            tdoa_signal_bw_hz=self.tdoa_signal_bw_hz,
            am_pm_deg_at_p1db=self.am_pm_deg_at_p1db,
        )


class DesignRequirements(BaseModel):
    """Typed requirements paired with explicit target enablement and per-target scopes."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    spec: RequirementSpec
    enabled_targets: list[str] = Field(default_factory=list)
    target_temp_scopes_c: dict[str, tuple[float, float]] = Field(default_factory=dict)
    max_rf_delay_phase_deg: float | None = Field(default=None, gt=0.0)
    rf_delay_rtbw_hz: float | None = Field(default=None, gt=0.0)
    min_adc_headroom_db: float | None = None

    @model_validator(mode="after")
    def _validate_scopes(self) -> DesignRequirements:
        for metric, span in self.target_temp_scopes_c.items():
            if len(span) != 2 or span[0] > span[1]:
                raise ValueError(
                    f"Target temperature scope for '{metric}' must satisfy t_min <= t_max, got {span}."
                )
        return self


class EvaluationScenario(BaseModel):
    """Explicit operating conditions and grid settings saved with a DesignDocument."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    freqs_hz: list[float] | None = None
    grid_mode: Literal["fixed", "adaptive"] = "adaptive"
    f_min_hz: float | None = Field(default=None, gt=0.0)
    f_max_hz: float | None = Field(default=None, gt=0.0)
    n_points: int = Field(default=41, ge=2)
    rbw_hz: float = Field(default=1e3, gt=0.0)
    rtbw_hz: float = Field(default=20e6, gt=0.0)
    snr_min_db: float = 10.0
    temp_c: float | None = 25.0
    temp_corners_c: tuple[float, ...] | None = None
    coherence_temp_corners_c: tuple[float, ...] | None = None
    p_avail_s_dbm: float | None = None
    max_blocker_dbm: float = -30.0
    conservatism: ConservatismConfig = Field(default_factory=ConservatismConfig.nominal)
    linearity_mode: Literal["coherent", "incoherent"] | None = None
    headroom_ref_freq_hz: float | None = Field(default=None, gt=0.0)
    headroom_cw_blockers: list[tuple[float, float]] = Field(default_factory=list)
    headroom_barrage_psd_dbm_hz: float | None = None
    headroom_temp_c: float | None = None
    headroom_n_if_grid: int = Field(default=128, ge=32)
    blocker_eval_mode: Literal["same_state", "agc_mitigated"] = "same_state"
    assumption_sources: dict[str, str] = Field(default_factory=dict)

    @property
    def effective_p_avail_s_dbm(self) -> float:
        """Canonical cascade available blocker power (defaults to max_blocker_dbm when unset)."""
        return float(self.p_avail_s_dbm if self.p_avail_s_dbm is not None else self.max_blocker_dbm)

    @model_validator(mode="after")
    def _validate_scenario(self) -> EvaluationScenario:
        if self.p_avail_s_dbm is not None and not math.isfinite(self.p_avail_s_dbm):
            raise ValueError("EvaluationScenario.p_avail_s_dbm must be finite when specified.")
        if self.freqs_hz is not None:
            if len(self.freqs_hz) < 2:
                raise ValueError("EvaluationScenario.freqs_hz must contain at least 2 points.")
            if self.freqs_hz[0] <= 0 or any(a >= b for a, b in zip(self.freqs_hz, self.freqs_hz[1:])):
                raise ValueError("EvaluationScenario.freqs_hz must be positive and strictly increasing.")
        if self.f_min_hz is not None and self.f_max_hz is not None and self.f_min_hz >= self.f_max_hz:
            raise ValueError("EvaluationScenario requires f_min_hz < f_max_hz.")
        if self.freqs_hz is None and (self.f_min_hz is None or self.f_max_hz is None):
            raise ValueError("EvaluationScenario requires either freqs_hz or both f_min_hz and f_max_hz.")
        for f_b, p_b in self.headroom_cw_blockers:
            if not (math.isfinite(f_b) and f_b > 0.0 and math.isfinite(p_b)):
                raise ValueError("EvaluationScenario.headroom_cw_blockers must have finite positive freq and power.")
        return self


class ReferenceViewSelection(BaseModel):
    """Display-only reference slice selection (outside numerical evaluation identity)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    freq_idx: int = Field(default=0, ge=0)
    ladder_corner_c: float | None = None
    active_tab: str = "ladder"


class AuditSettings(BaseModel):
    """Persisted optional audit/sign-off settings (Co-Site, PLL, Rev A, EVB)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    cosite_profile_name: str = "Tactical Co-Site EW (C2 + Jammer)"
    cosite_coupling_db: float = -35.0
    cosite_notch_enabled: bool = False
    cosite_blanking_enabled: bool = False
    pll_f_loop_khz: float = Field(default=100.0, gt=0.0)
    ping_pong_lo: bool = False
    reva_target_metric: Literal["NF_IEEE", "IIP3", "SFDR3", "G_T", "MDS"] = "NF_IEEE"
    mc_trials: int = Field(default=200, ge=1)
    evb_overlay_enabled: bool = False
    evb_deembed_enabled: bool = False
    mixer_spur_blocker: tuple[float, float] | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("mixer_spur_blocker")
    @classmethod
    def _validate_mixer_spur_blocker(cls, value: tuple[float, float] | None) -> tuple[float, float] | None:
        if value is not None and value[0] <= 0.0:
            raise ValueError("Mixer spur blocker frequency must be positive.")
        return value


def _collect_all_stage_ids(chain: Chain) -> set[str]:
    ids: set[str] = set()

    def _visit(node: RFNode) -> None:
        ids.add(node.id)
        if isinstance(node, SwitchedBank):
            for br in node.branches:
                for sub in br.stages:
                    _visit(sub)

    if chain.antenna is not None:
        _visit(chain.antenna)
    for st in chain.stages:
        _visit(st)
    if chain.adc is not None:
        _visit(chain.adc)
    return ids


def allocate_stage_id(
    chain: Chain,
    prefix: str,
    *,
    existing_ids: set[str] | None = None,
) -> str:
    """Allocate a globally unique stage ID across forks within a lineage."""
    used = _collect_all_stage_ids(chain)
    if existing_ids:
        used |= existing_ids
    clean_prefix = "".join(c if (c.isalnum() or c == "_") else "_" for c in prefix).strip("_") or "stage"
    token = uuid.uuid4().hex[:6]
    candidate = f"{clean_prefix}_{token}"
    while candidate in used:
        token = uuid.uuid4().hex[:6]
        candidate = f"{clean_prefix}_{token}"
    return candidate


class DesignDocument(BaseModel):
    """Versioned declarative receiver design document (.corede.json)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    format: Literal["corede.design"] = "corede.design"
    format_version: Literal[1] = 1
    design_id: str = Field(default_factory=lambda: f"dsn_{uuid.uuid4().hex[:12]}")
    lineage_id: str = Field(default_factory=lambda: f"lin_{uuid.uuid4().hex[:12]}")
    name: str = "Untitled Design"
    chain: Chain
    coherence: CoherenceSetup = Field(default_factory=CoherenceSetup)
    requirements: DesignRequirements
    scenario: EvaluationScenario
    reference_view: ReferenceViewSelection = Field(default_factory=ReferenceViewSelection)
    audit_settings: AuditSettings | None = None
    agc_states: list[AGCState] = Field(default_factory=list)
    sensitivity_state_name: str | None = None
    blocker_state_name: str | None = None
    artifacts: dict[str, EmbeddedArtifact] = Field(default_factory=dict)
    evidence_bindings: list[EvidenceBinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_agc_states(self) -> DesignDocument:
        seen_names: set[str] = set()
        all_stage_ids: set[str] = set()
        for st in self.chain.stages:
            all_stage_ids.add(st.id)
            if isinstance(st, SwitchedBank):
                for br in st.branches:
                    for sub in br.stages:
                        all_stage_ids.add(sub.id)
        for state in self.agc_states:
            if state.name in seen_names:
                raise ValueError(f"Duplicate AGCState name '{state.name}'.")
            seen_names.add(state.name)
            for sid in state.dsa_attenuations_db:
                if sid not in all_stage_ids:
                    raise ValueError(f"AGCState '{state.name}' references unknown DSA stage id '{sid}'.")
            for sid in state.bypassed_stage_ids:
                if sid not in all_stage_ids:
                    raise ValueError(f"AGCState '{state.name}' references unknown bypassed stage id '{sid}'.")
        if self.sensitivity_state_name is not None and self.sensitivity_state_name not in seen_names:
            raise ValueError(
                f"sensitivity_state_name '{self.sensitivity_state_name}' not found in agc_states."
            )
        if self.blocker_state_name is not None and self.blocker_state_name not in seen_names:
            raise ValueError(
                f"blocker_state_name '{self.blocker_state_name}' not found in agc_states."
            )
        return self

    @property
    def effective_audit_settings(self) -> AuditSettings:
        """Return persisted AuditSettings or default settings when unset."""
        return self.audit_settings or AuditSettings()

    @property
    def content_revision(self) -> str:
        """Deterministic SHA-256 of design physics, requirements, scenario, and evidence."""
        chain_dump = normalize_v1_chain_dump(self.chain.model_dump(mode="python"))
        req_dump = self.requirements.model_dump(mode="python")
        if req_dump.get("min_adc_headroom_db") is None:
            req_dump.pop("min_adc_headroom_db", None)
        scen_dump = self.scenario.model_dump(mode="python")
        if scen_dump.get("blocker_eval_mode") == "same_state":
            scen_dump.pop("blocker_eval_mode", None)
        bindings_dump = []
        for b in self.evidence_bindings:
            bd = b.model_dump(mode="python")
            if bd.get("evidence_origin") is None:
                bd.pop("evidence_origin", None)
            bindings_dump.append(bd)
        payload: dict[str, Any] = {
            "format_version": self.format_version,
            "design_id": self.design_id,
            "lineage_id": self.lineage_id,
            "chain": chain_dump,
            "coherence": self.coherence,
            "requirements": req_dump,
            "scenario": scen_dump,
            "artifacts_sha": {k: v.sha256 for k, v in sorted(self.artifacts.items())},
            "evidence_bindings": bindings_dump,
        }
        if self.audit_settings is not None:
            payload["audit_settings"] = self.audit_settings
        if self.agc_states:
            payload["agc_states"] = self.agc_states
        if self.sensitivity_state_name is not None:
            payload["sensitivity_state_name"] = self.sensitivity_state_name
        if self.blocker_state_name is not None:
            payload["blocker_state_name"] = self.blocker_state_name
        return canonical_digest(payload)


def fork_design(doc: DesignDocument, *, new_name: str | None = None) -> DesignDocument:
    """Save as New Design: issue a new design_id while preserving lineage_id."""
    return doc.model_copy(
        update={
            "design_id": f"dsn_{uuid.uuid4().hex[:12]}",
            "name": new_name if new_name is not None else f"{doc.name} (Fork)",
        },
        deep=True,
    )


def serialize_design_document(
    doc: DesignDocument,
    *,
    embed_external_artifacts: bool = True,
) -> tuple[str, list[str]]:
    """Serialize a DesignDocument to RFC-compliant JSON. Returns (json_text, unresolved_assets)."""
    unresolved: list[str] = []
    out_doc = doc
    if embed_external_artifacts:
        arts, binds, unresolved = embed_chain_artifacts(
            doc.chain,
            existing_artifacts=doc.artifacts,
            existing_bindings=doc.evidence_bindings,
        )
        out_doc = doc.model_copy(update={"artifacts": arts, "evidence_bindings": binds})

    payload = json_safe(out_doc.model_dump(mode="python"))
    payload["content_revision"] = out_doc.content_revision
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), unresolved


def save_design_document(
    doc: DesignDocument,
    path: Path | str,
    *,
    embed_external_artifacts: bool = True,
) -> tuple[Path, list[str]]:
    """Write a DesignDocument to disk (defaulting to .corede.json)."""
    p = Path(path)
    raw_json, unresolved = serialize_design_document(doc, embed_external_artifacts=embed_external_artifacts)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(raw_json, encoding="utf-8")
    return p, unresolved


def _normalize_v1_design_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    """Strip serialized computed keys on v1 payloads before strict extra='forbid' validation."""
    if parsed.get("format_version") == 1:
        return {k: v for k, v in parsed.items() if k != "content_revision"}
    return dict(parsed)


def load_design_document(source: str | Path) -> DesignDocument:
    """Load and validate a DesignDocument from JSON text or a file path."""
    if isinstance(source, Path):
        raw_str = source.read_text(encoding="utf-8")
    else:
        s = str(source)
        if not s.lstrip().startswith("{") and Path(s).exists():
            raw_str = Path(s).read_text(encoding="utf-8")
        else:
            raw_str = s

    try:
        parsed = json.loads(raw_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed design document JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Design document must be a JSON object.")
    if parsed.get("format") != "corede.design":
        raise ValueError(
            f"Unrecognized design document format marker: {parsed.get('format')!r} (expected 'corede.design')."
        )
    if parsed.get("format_version") != 1:
        raise ValueError(
            f"Unsupported design document format_version: {parsed.get('format_version')!r} (supported: 1)."
        )

    parsed_clean = _normalize_v1_design_payload(parsed)
    restored = json_restore(parsed_clean)
    doc = DesignDocument.model_validate(restored)

    # Verify every evidence_binding points to an existing verified artifact when artifact_id is set
    for b in doc.evidence_bindings:
        if b.artifact_id is not None and b.artifact_id not in doc.artifacts:
            raise ValueError(
                f"EvidenceBinding for stage '{b.stage_id}' ({b.param_group}) references missing "
                f"embedded artifact '{b.artifact_id}'."
            )
    return doc


# ---------------------------------------------------------------------------
# Legacy Sidecar & Workspace Converters
# ---------------------------------------------------------------------------
_LEGACY_FREQUENCIES = TypeAdapter(list[float], config=ConfigDict(allow_inf_nan=False))
_LEGACY_NUMBER = TypeAdapter(float, config=ConfigDict(allow_inf_nan=False))


def import_legacy_chain_sidecar(
    source: str | Path,
    *,
    name: str | None = None,
) -> tuple[DesignDocument, list[str]]:
    """Convert a plain legacy chain sidecar into a DesignDocument + missing scenario fields."""
    from corede.engine.compare import load_chain_sidecar_json

    chain, meta = load_chain_sidecar_json(source)
    ec = meta.get("eval_conditions") or {}
    missing: list[str] = []

    raw_freqs = ec.get("freqs_hz")
    freqs = _LEGACY_FREQUENCIES.validate_python(raw_freqs) if raw_freqs is not None else []
    if len(freqs) < 2:
        freqs = [1.0e9, 2.0e9]
        missing.append("scenario.freqs_hz")

    if "temp_c" not in ec:
        missing.append("scenario.temp_c")
    if "max_blocker_dbm" not in ec and "p_avail_s_dbm" not in ec:
        missing.append("scenario.max_blocker_dbm")
    missing.append("requirements.spec")

    temp_c = _LEGACY_NUMBER.validate_python(ec.get("temp_c", 25.0))
    raw_available_power = ec.get("p_avail_s_dbm")
    available_power = _LEGACY_NUMBER.validate_python(raw_available_power) if raw_available_power is not None else None
    blocker_default = available_power if available_power is not None else -30.0
    blocker = _LEGACY_NUMBER.validate_python(ec.get("max_blocker_dbm", blocker_default))
    spec = RequirementSpec(
        name=f"{chain.name} (Imported)",
        f_min_hz=float(freqs[0]),
        f_max_hz=float(freqs[-1]),
        rtbw_hz=float(chain.rtbw_hz),
        rbw_hz=float(chain.rbw_hz),
        ref_snr_db=float(chain.snr_min_db),
        temp_min_c=temp_c,
        temp_nom_c=temp_c,
        temp_max_c=temp_c,
    )
    scenario = EvaluationScenario(
        freqs_hz=freqs,
        grid_mode="fixed",
        f_min_hz=float(freqs[0]),
        f_max_hz=float(freqs[-1]),
        rbw_hz=float(chain.rbw_hz),
        rtbw_hz=float(chain.rtbw_hz),
        snr_min_db=float(chain.snr_min_db),
        temp_c=temp_c,
        p_avail_s_dbm=available_power if available_power is not None else blocker,
        max_blocker_dbm=blocker,
        assumption_sources={"import": "legacy_chain_sidecar"},
    )
    doc = DesignDocument(
        name=name or chain.name,
        chain=chain,
        requirements=DesignRequirements(spec=spec, enabled_targets=[]),
        scenario=scenario,
    )
    return doc, missing


def _enabled_targets_from_spec(spec: RequirementSpec) -> tuple[list[str], dict[str, tuple[float, float]]]:
    enabled: list[str] = []
    if spec.target_mds_dbm is not None:
        enabled.append("MDS")
    if spec.target_field_uv_m is not None:
        enabled.append("FIELD_SENSITIVITY")
    enabled.extend(["SFDR3", "SFDR2", "FIXED_SPUR_SFDR", "IMAGE_REJECTION", "MAX_LPI"])
    if spec.max_dc_power_w is not None:
        enabled.append("MAX_DC_POWER")
    if spec.target_elint_mds_dbm is not None:
        enabled.append("ELINT_MDS")
    if spec.max_group_delay_ripple_ns is not None:
        enabled.append("GROUP_DELAY_RIPPLE")
    t_span = (float(spec.temp_min_c), float(spec.temp_max_c))
    scopes = {m: t_span for m in enabled}
    return enabled, scopes


def _doc_from_workspace_parts(
    chain: Chain,
    view: EvaluationView,
    settings: WorkspaceSettings,
    *,
    name: str,
    lineage_id: str | None = None,
) -> tuple[DesignDocument, list[str]]:
    enabled, scopes = _enabled_targets_from_spec(view.requirement)
    coherence = CoherenceSetup(
        n_antennas=settings.df_n_antennas,
        n_channels=settings.df_n_channels,
        baseline_m=settings.df_baseline_m,
        agc_mode=settings.df_agc_mode,
        per_channel_clock_skew_ps=[0.0] * (settings.df_n_channels - 1) + [settings.df_clock_skew_ps]
        if settings.df_n_channels >= 2
        else [settings.df_clock_skew_ps],
        tdoa_clock_sync_ns=settings.df_tdoa_sync_ns,
        signal_power_dbm=settings.df_signal_power_dbm,
        blocker_power_dbm=settings.max_blocker_dbm,
    )
    scenario = EvaluationScenario(
        freqs_hz=list(view.freqs_hz),
        grid_mode="fixed",
        f_min_hz=float(view.freqs_hz[0]),
        f_max_hz=float(view.freqs_hz[-1]),
        rbw_hz=float(chain.rbw_hz),
        rtbw_hz=float(chain.rtbw_hz),
        snr_min_db=float(chain.snr_min_db),
        temp_c=float(settings.temp_c),
        p_avail_s_dbm=float(settings.max_blocker_dbm),
        max_blocker_dbm=float(settings.max_blocker_dbm),
        conservatism=settings.conservatism,
        linearity_mode=settings.conservatism.linearity_mode,
        headroom_ref_freq_hz=float(view.freqs_hz[view.freq_idx]),
        headroom_cw_blockers=[(float(view.freqs_hz[view.freq_idx]), float(settings.max_blocker_dbm))],
        headroom_temp_c=float(view.ladder_corner_c if view.ladder_corner_c is not None else settings.temp_c),
        assumption_sources={"import": "legacy_workspace"},
    )
    arts, binds, unresolved = embed_chain_artifacts(chain)
    doc = DesignDocument(
        lineage_id=lineage_id or f"lin_{uuid.uuid4().hex[:12]}",
        name=name,
        chain=chain,
        coherence=coherence,
        requirements=DesignRequirements(
            spec=view.requirement,
            enabled_targets=enabled,
            target_temp_scopes_c=scopes,
        ),
        scenario=scenario,
        reference_view=ReferenceViewSelection(
            freq_idx=view.freq_idx,
            ladder_corner_c=view.ladder_corner_c,
        ),
        audit_settings=AuditSettings(
            cosite_profile_name=settings.cosite_profile_name,
            cosite_coupling_db=settings.cosite_coupling_db,
            cosite_notch_enabled=settings.cosite_notch_enabled,
            cosite_blanking_enabled=settings.cosite_blanking_enabled,
            pll_f_loop_khz=settings.pll_f_loop_khz,
            ping_pong_lo=settings.ping_pong_lo,
            reva_target_metric=settings.reva_target_metric,
            mc_trials=settings.mc_trials_active,
            evb_overlay_enabled=settings.evb_overlay_enabled,
            evb_deembed_enabled=settings.evb_deembed_enabled,
        ),
        artifacts=arts,
        evidence_bindings=binds,
    )
    return doc, unresolved


class LegacyWorkspaceConversion(BaseModel):
    """Independent DesignDocuments extracted from a legacy WorkspaceSidecar."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    active: DesignDocument
    baseline: DesignDocument
    drafts: dict[str, DesignDocument] = Field(default_factory=dict)
    unresolved_assets: list[str] = Field(default_factory=list)


def import_legacy_workspace(source: str | Path) -> LegacyWorkspaceConversion:
    """Convert a legacy workspace sidecar into independent DesignDocuments without losing drafts/baseline."""
    from corede.engine.compare import load_chain_sidecar_json

    chain, meta = load_chain_sidecar_json(source)
    ec = meta.get("eval_conditions") or {}
    ws_raw = ec.get("workspace")
    if ws_raw is None:
        raise ValueError("Legacy file does not contain 'eval_conditions.workspace' metadata.")
    ws = WorkspaceSidecar.model_validate(ws_raw)

    # Validate conflicting outer eval_conditions.freqs_hz vs workspace.active_view.freqs_hz
    outer_freqs = ec.get("freqs_hz")
    if outer_freqs is not None:
        outer_freqs = _LEGACY_FREQUENCIES.validate_python(outer_freqs)
        if len(outer_freqs) != len(ws.active_view.freqs_hz) or not np.allclose(
            np.asarray(outer_freqs, dtype=float),
            np.asarray(ws.active_view.freqs_hz, dtype=float),
            rtol=1e-9,
            atol=1e-9,
        ):
            raise ValueError(
                "Conflicting grids in legacy workspace: outer eval_conditions.freqs_hz disagrees "
                "with workspace.active_view.freqs_hz."
            )

    shared_lineage = f"lin_{uuid.uuid4().hex[:12]}"
    all_unresolved: list[str] = []

    active_doc, unres_a = _doc_from_workspace_parts(
        chain, ws.active_view, ws.settings, name=chain.name, lineage_id=shared_lineage
    )
    all_unresolved.extend(unres_a)

    base_chain, _ = load_chain_sidecar_json(json.dumps(ws.baseline))
    base_doc, unres_b = _doc_from_workspace_parts(
        base_chain, ws.active_view, ws.settings, name=ws.baseline_label or base_chain.name, lineage_id=shared_lineage
    )
    all_unresolved.extend(unres_b)

    draft_docs: dict[str, DesignDocument] = {}
    for d_name, d_payload in ws.drafts.items():
        d_chain, _ = load_chain_sidecar_json(json.dumps(d_payload))
        d_view = ws.draft_views.get(d_name, ws.active_view)
        d_doc, unres_d = _doc_from_workspace_parts(
            d_chain, d_view, ws.settings, name=d_name, lineage_id=shared_lineage
        )
        draft_docs[d_name] = d_doc
        all_unresolved.extend(unres_d)

    return LegacyWorkspaceConversion(
        active=active_doc,
        baseline=base_doc,
        drafts=draft_docs,
        unresolved_assets=sorted(set(all_unresolved)),
    )


def _resize_vector(
    vec: list[float] | None,
    new_n: int,
    *,
    remove_set: set[int] | None = None,
) -> list[float] | None:
    if vec is None:
        return None
    if remove_set:
        kept = [float(v) for idx, v in enumerate(vec) if idx not in remove_set]
    else:
        kept = [float(v) for v in vec]
    if len(kept) < new_n:
        kept.extend([0.0] * (new_n - len(kept)))
    elif len(kept) > new_n:
        kept = kept[:new_n]
    return kept


def _resize_lo_tree_preserving(
    tree: LOTree | None,
    new_n: int,
    *,
    remove_set: set[int] | None = None,
) -> LOTree | None:
    if tree is None:
        return None
    upd_splitter = tree.splitter.model_copy(update={"n_ways": max(2, new_n)}) if tree.splitter is not None else None
    src_branches = list(tree.branches)
    if remove_set:
        kept = [br for idx, br in enumerate(src_branches) if idx not in remove_set]
    else:
        kept = list(src_branches)
    if len(kept) > new_n:
        kept = kept[:new_n]
    while len(kept) < new_n:
        i = len(kept)
        if src_branches:
            tpl = src_branches[-1]
            cloned_stages = [st.model_copy(update={"id": f"{st.id}_ch{i + 1}"}) for st in tpl.stages]
            kept.append(
                tpl.model_copy(
                    update={
                        "channel_id": f"ch{i + 1}",
                        "stages": cloned_stages,
                        "path_delay_s": float(tpl.path_delay_s),
                    }
                )
            )
        else:
            kept.append(LOBranch(channel_id=f"ch{i + 1}", stages=[], path_delay_s=0.15e-9))
    return tree.model_copy(update={"splitter": upd_splitter, "branches": kept})


def resize_coherence_channels(
    coh: CoherenceSetup,
    new_n_channels: int,
    *,
    remove_indices: Sequence[int] | None = None,
) -> CoherenceSetup:
    """Resize CoherenceSetup channel count while preserving all authored per-channel vectors & LO trees."""
    n_ch = int(new_n_channels)
    if n_ch < 1 or n_ch > coh.n_antennas:
        raise ValueError(f"n_channels must satisfy 1 <= n_channels <= n_antennas ({coh.n_antennas}), got {n_ch}.")
    remove_set = set(int(i) for i in remove_indices) if remove_indices is not None else None
    return coh.model_copy(
        update={
            "n_channels": n_ch,
            "per_channel_rf_delay_s": _resize_vector(coh.per_channel_rf_delay_s, n_ch, remove_set=remove_set),
            "per_channel_if1_delay_s": _resize_vector(coh.per_channel_if1_delay_s, n_ch, remove_set=remove_set),
            "per_channel_if2_delay_s": _resize_vector(coh.per_channel_if2_delay_s, n_ch, remove_set=remove_set),
            "per_channel_clock_skew_ps": _resize_vector(coh.per_channel_clock_skew_ps, n_ch, remove_set=remove_set),
            "per_channel_dsa_step_delta_db": _resize_vector(
                coh.per_channel_dsa_step_delta_db, n_ch, remove_set=remove_set
            ),
            "lo1_tree": _resize_lo_tree_preserving(coh.lo1_tree, n_ch, remove_set=remove_set),
            "lo2_tree": _resize_lo_tree_preserving(coh.lo2_tree, n_ch, remove_set=remove_set),
            "adc_clk_tree": _resize_lo_tree_preserving(coh.adc_clk_tree, n_ch, remove_set=remove_set),
        }
    )
