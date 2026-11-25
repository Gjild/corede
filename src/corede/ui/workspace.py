"""Validated workbench session data carried in the existing chain JSON sidecar."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from corede.engine import Chain, ConservatismConfig, RequirementSpec, export_chain_sidecar_json, load_chain_sidecar_json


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


def chain_payload(chain: Chain) -> dict[str, Any]:
    """Use the lossless engine serializer for nested drafts and the baseline."""
    return json.loads(export_chain_sidecar_json(chain))


def chain_from_payload(payload: dict[str, Any]) -> Chain:
    return load_chain_sidecar_json(json.dumps(payload))[0]
