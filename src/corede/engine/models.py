"""Core Pydantic schemas, immutable chain helpers, and parametric COTS factory.

All physical quantities strictly use SI base units:
Hz, dBm, dB, rad, s, K, W, V, A, Ohm.

Reference: docs/SPEC.md §2.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Self, Union

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------
K_BOLTZMANN: float = 1.380649e-23  # J/K (exact SI 2019 definition)
T0_K: float = 290.0  # IEEE standard reference temperature (K)
T_REF_C: float = 25.0  # Reference ambient temperature for thermal drift (C)
C_LIGHT: float = 299_792_458.0  # Speed of light in vacuum (m/s)


# ---------------------------------------------------------------------------
# Enums & solver-emitted warnings
# ---------------------------------------------------------------------------
class Fidelity(str, Enum):
    """Data fidelity tier for an RF stage."""

    ESTIMATED = "ESTIMATED"
    DATASHEET = "DATASHEET"
    SPARAM = "SPARAM"
    EVB_MEASURED = "EVB_MEASURED"


class WarningSeverity(str, Enum):
    """Severity level for solver-emitted audit warnings."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class ParameterProvenance(BaseModel):
    """Per-parameter evidence provenance tracked independently of whole-stage fidelity."""

    model_config = ConfigDict(frozen=True)

    source: Literal["unknown", "estimated", "datasheet", "sparam", "evb_measured", "synthetic_demo", "analytical"] = "estimated"
    origin: str | None = None
    freq_span_hz: tuple[float, float] | None = None
    is_synthetic: bool = False
    note: str | None = None


class AuditWarning(BaseModel):
    """Structured diagnostic warning emitted by physics solvers."""

    model_config = ConfigDict(frozen=True)

    code: str
    severity: WarningSeverity
    stage_id: str | None = None
    message: str
    freq_hz: float | None = None
    details: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# S-parameter container
# ---------------------------------------------------------------------------
class InlineSParams(BaseModel):
    """In-memory 2-port S-parameter (and optional noise-parameter) data.

    Supports both 1D ``(n_freq, 2, 2)`` and batched ``(..., n_freq, 2, 2)``
    complex scattering arrays aligned with 1D strictly increasing ``freqs_hz``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freqs_hz: np.ndarray
    s: np.ndarray
    z0_ohm: float = Field(default=50.0, gt=0.0)
    f_min_db: np.ndarray | None = None
    gamma_opt: np.ndarray | None = None
    rn_ohm: np.ndarray | None = None

    @model_validator(mode="after")
    def _validate_shapes(self) -> Self:
        freqs = np.asarray(self.freqs_hz, dtype=float)
        if freqs.ndim != 1 or freqs.size < 1:
            raise ValueError("InlineSParams.freqs_hz must be a non-empty 1D array.")
        if not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
            raise ValueError("InlineSParams.freqs_hz must be finite and > 0 Hz.")
        if freqs.size > 1 and np.any(np.diff(freqs) <= 0.0):
            raise ValueError("InlineSParams.freqs_hz must be strictly increasing.")

        s_arr = np.asarray(self.s, dtype=np.complex128)
        if s_arr.ndim < 3 or s_arr.shape[-2:] != (2, 2):
            raise ValueError("InlineSParams.s must have shape (..., n_freq, 2, 2).")
        if s_arr.shape[-3] != freqs.size:
            raise ValueError(
                f"InlineSParams.s frequency axis ({s_arr.shape[-3]}) does not match "
                f"freqs_hz length ({freqs.size})."
            )
        if not np.all(np.isfinite(s_arr)):
            raise ValueError("InlineSParams.s contains non-finite values.")

        self.freqs_hz = freqs
        self.s = s_arr

        n_freq = freqs.size
        if self.f_min_db is not None:
            fmin = np.asarray(self.f_min_db, dtype=float)
            if fmin.shape[-1] != n_freq or np.any(fmin < 0.0):
                raise ValueError("InlineSParams.f_min_db must align with freqs_hz and be >= 0 dB.")
            self.f_min_db = fmin
        if self.gamma_opt is not None:
            gopt = np.asarray(self.gamma_opt, dtype=np.complex128)
            if gopt.shape[-1] != n_freq or np.any(np.abs(gopt) >= 1.0):
                raise ValueError("InlineSParams.gamma_opt must align with freqs_hz and have |Gamma_opt| < 1.")
            self.gamma_opt = gopt
        if self.rn_ohm is not None:
            rn = np.asarray(self.rn_ohm, dtype=float)
            if rn.shape[-1] != n_freq or np.any(rn < 0.0):
                raise ValueError("InlineSParams.rn_ohm must align with freqs_hz and be >= 0 Ohm.")
            self.rn_ohm = rn

        return self


class InlineS1P(BaseModel):
    """In-memory 1-port reflection coefficient S11(f) for complex ADC/load models."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    freqs_hz: np.ndarray
    gamma: np.ndarray
    z0_ohm: float = Field(default=50.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_s1p(self) -> Self:
        freqs = np.asarray(self.freqs_hz, dtype=float)
        if freqs.ndim != 1 or freqs.size < 1:
            raise ValueError("InlineS1P.freqs_hz must be a non-empty 1D array.")
        if not np.all(np.isfinite(freqs)) or np.any(freqs <= 0.0):
            raise ValueError("InlineS1P.freqs_hz must be finite and > 0 Hz.")
        if freqs.size > 1 and np.any(np.diff(freqs) <= 0.0):
            raise ValueError("InlineS1P.freqs_hz must be strictly increasing.")

        gamma_arr = np.asarray(self.gamma, dtype=np.complex128)
        if gamma_arr.ndim != 1 or gamma_arr.shape[0] != freqs.size:
            raise ValueError("InlineS1P.gamma must be 1D aligned with freqs_hz.")
        if not np.all(np.isfinite(gamma_arr)) or np.any(np.abs(gamma_arr) >= 1.0):
            raise ValueError("InlineS1P.gamma must be finite with |Gamma| < 1.")

        self.freqs_hz = freqs
        self.gamma = gamma_arr
        return self


# ---------------------------------------------------------------------------
# Phase 4 Supply Rail, Conservatism & Hardware Overlay Schemas
# ---------------------------------------------------------------------------
class SupplyRail(BaseModel):
    """Per-rail DC supply draw and regulator efficiency for power-tree rollups."""

    rail_name: str = Field(min_length=1)
    voltage_v: float = Field(gt=0.0)
    current_ma: float = Field(ge=0.0)
    regulator_efficiency: float | None = Field(default=None, gt=0.0, le=1.0)
    max_current_ma: float | None = Field(default=None, gt=0.0)


class ConservatismConfig(BaseModel):
    """Named preset + independent per-assumption conservatism toggles (docs/SPEC.md §8.4)."""

    preset_name: str = "nominal"
    temp_corner: Literal["nom", "min", "max", "worst"] = "nom"
    temp_min_c: float = -40.0
    temp_nom_c: float = 25.0
    temp_max_c: float = 85.0
    linearity_mode: Literal["coherent", "incoherent"] = "incoherent"
    pcb_isolation_floor_db: float = Field(default=-55.0, le=0.0)
    active_mismatch_nf_penalty_db: float = Field(default=0.0, ge=0.0)
    worst_case_vswr_phase: bool = False
    filter_stopband_floor_db: float | None = Field(default=None, le=0.0)
    sigma_multiplier: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_temps(self) -> Self:
        if not (self.temp_min_c <= self.temp_nom_c <= self.temp_max_c):
            raise ValueError("ConservatismConfig requires temp_min_c <= temp_nom_c <= temp_max_c.")
        return self

    @classmethod
    def nominal(cls) -> Self:
        """Nominal ambient (+25 C), incoherent IIP3, -55 dB PCB floor, zero artificial penalties."""
        return cls(
            preset_name="nominal",
            temp_corner="nom",
            linearity_mode="incoherent",
            pcb_isolation_floor_db=-55.0,
            active_mismatch_nf_penalty_db=0.0,
            worst_case_vswr_phase=False,
            filter_stopband_floor_db=None,
            sigma_multiplier=1.0,
        )

    @classmethod
    def pdr_rss(cls) -> Self:
        """PDR statistical RSS conservatism: hot corner, -52 dB PCB floor, +0.25 dB mismatch NF."""
        return cls(
            preset_name="pdr_rss",
            temp_corner="max",
            linearity_mode="incoherent",
            pcb_isolation_floor_db=-52.0,
            active_mismatch_nf_penalty_db=0.25,
            worst_case_vswr_phase=False,
            filter_stopband_floor_db=-65.0,
            sigma_multiplier=1.0,
        )

    @classmethod
    def worst_case_revA(cls) -> Self:
        """Rev A tape-out worst-case corner: min/nom/max envelope, coherent IIP3, worst VSWR phase."""
        return cls(
            preset_name="worst_case_revA",
            temp_corner="worst",
            linearity_mode="coherent",
            pcb_isolation_floor_db=-50.0,
            active_mismatch_nf_penalty_db=0.5,
            worst_case_vswr_phase=True,
            filter_stopband_floor_db=-55.0,
            sigma_multiplier=1.0,
        )

    @classmethod
    def from_preset(cls, preset: Literal["nominal", "pdr_rss", "worst_case_revA"]) -> Self:
        """Instantiate a named ConservatismConfig preset."""
        if preset == "nominal":
            return cls.nominal()
        if preset == "pdr_rss":
            return cls.pdr_rss()
        if preset == "worst_case_revA":
            return cls.worst_case_revA()
        raise ValueError(f"Unknown ConservatismConfig preset '{preset}'.")


# ---------------------------------------------------------------------------
# Base RFNode & .s2p override contract
# ---------------------------------------------------------------------------
_SPARAM_PROTECTED_GAIN_FIELDS = frozenset({"gain_db", "insertion_loss_db", "conversion_gain_db"})


class RFNode(BaseModel):
    """Base schema for any 1-port/2-port RF component in a receiver chain."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(min_length=1)
    name: str = ""
    kind: str
    fidelity: Fidelity = Fidelity.ESTIMATED
    is_passive: bool = True
    z0_ohm: float = Field(default=50.0, gt=0.0)
    t_phys_k: float | None = Field(default=None, ge=0.0)
    s2p_path: Path | None = None
    s_params: InlineSParams | None = None
    gain_delta_db: float | None = None
    bypassed: bool = False
    dc_power_w: float = Field(default=0.0, ge=0.0)
    cost_usd: float | None = Field(default=None, ge=0.0)
    # Phase 4 optional per-rail DC supply, statistical 3-sigma tolerances & EVB overlays (inert unless set)
    power_rails: list[SupplyRail] | None = None
    gain_tol_db: float | None = Field(default=None, ge=0.0)
    nf_tol_db: float | None = Field(default=None, ge=0.0)
    iip3_tol_db: float | None = Field(default=None, ge=0.0)
    p1db_tol_db: float | None = Field(default=None, ge=0.0)
    phase_tol_deg: float | None = Field(default=None, ge=0.0)
    vswr_tol: float | None = Field(default=None, ge=0.0)
    delay_tol_ps: float | None = Field(default=None, ge=0.0)
    state_s2p_paths: dict[str, Path] | None = None
    nf_vs_freq_hz: list[tuple[float, float]] | None = None
    iip3_vs_freq_hz: list[tuple[float, float]] | None = None
    sfdr_vs_freq_power: list[tuple[float, float, float]] | None = None
    evb_deembedded_thru: Path | None = None
    evb_source_path: Path | None = None
    # Parameter-level provenance & part binding (optional, keeps numeric fields pure floats/arrays)
    param_provenance: dict[str, ParameterProvenance] = Field(default_factory=dict)
    part_number: str | None = None
    applicable_states: list[str] | None = None
    data_origin: Literal["measured", "datasheet", "estimated", "synthetic_demo"] | None = None
    nf_table_source_condition: Literal["matched_50ohm", "custom", "unknown"] | None = None
    nf_table_source_z0_ohm: float | None = Field(default=None, gt=0.0)

    def get_param_provenance(self, param_group: str) -> ParameterProvenance:
        """Return explicit parameter-level provenance or an honest fallback from field presence."""
        if param_group in self.param_provenance:
            return self.param_provenance[param_group]

        # Check whether the underlying parameter is absent -> unknown (never overstated by stage fidelity)
        group_fields: dict[str, tuple[str, ...]] = {
            "s_params": ("s2p_path", "s_params", "state_s2p_paths"),
            "nf": ("nf_vs_freq_hz", "nf_db", "f_min_db"),
            "iip3": ("iip3_vs_freq_hz", "iip3_dbm"),
            "iip2": ("iip2_dbm",),
            "p1db": ("p1db_dbm",),
            "p_max_cw": ("p_max_cw_dbm",),
            "dc_power": ("power_rails", "dc_power_w"),
            "tolerances": (
                "gain_tol_db",
                "nf_tol_db",
                "iip3_tol_db",
                "p1db_tol_db",
                "phase_tol_deg",
                "vswr_tol",
                "delay_tol_ps",
            ),
            "am_pm": ("am_pm_deg_at_p1db",),
        }
        fields = group_fields.get(param_group, ())
        if fields:
            present = any(getattr(self, fn, None) is not None for fn in fields if hasattr(self, fn))
            if not present:
                return ParameterProvenance(source="unknown", note=f"No '{param_group}' data populated.")

        if self.data_origin == "synthetic_demo":
            return ParameterProvenance(source="synthetic_demo", is_synthetic=True, note="Bundled synthetic demo data.")

        # Map stage fidelity conservatively: S-param backing proves s_params (and noise block if present),
        # not unmeasured nonlinear/power ratings unless explicitly recorded in param_provenance.
        if param_group == "s_params":
            if self.s2p_path is not None or self.s_params is not None or self.state_s2p_paths is not None:
                src: Literal["unknown", "estimated", "datasheet", "sparam", "evb_measured", "synthetic_demo", "analytical"] = (
                    "evb_measured" if self.fidelity == Fidelity.EVB_MEASURED else "sparam"
                )
                return ParameterProvenance(source=src, origin=str(self.s2p_path) if self.s2p_path else None)
            return ParameterProvenance(
                source="datasheet" if self.fidelity == Fidelity.DATASHEET else "estimated"
            )

        if self.fidelity == Fidelity.EVB_MEASURED:
            # Without explicit param_provenance, only treat CSV-backed curves/rails as EVB-measured
            if (
                (param_group == "nf" and self.nf_vs_freq_hz is not None)
                or (param_group == "iip3" and self.iip3_vs_freq_hz is not None)
                or (param_group == "dc_power" and self.power_rails is not None)
            ):
                return ParameterProvenance(
                    source="evb_measured",
                    origin=str(self.evb_source_path) if self.evb_source_path else None,
                )
            return ParameterProvenance(source="datasheet")
        if self.fidelity == Fidelity.SPARAM:
            return ParameterProvenance(source="datasheet")
        if self.fidelity == Fidelity.DATASHEET:
            return ParameterProvenance(source="datasheet")
        return ParameterProvenance(source="estimated")

    @property
    def is_sparam_backed(self) -> bool:
        """True if stage frequency response comes from Touchstone or inline S-parameters."""
        return (
            self.fidelity in (Fidelity.SPARAM, Fidelity.EVB_MEASURED)
            or self.s2p_path is not None
            or self.s_params is not None
            or self.state_s2p_paths is not None
        )

    def effective_dc_power_w(self, *, include_regulator_loss: bool = False) -> float:
        """Return effective DC power draw (sum of power_rails if present, else scalar dc_power_w)."""
        if self.power_rails:
            total = 0.0
            for rail in self.power_rails:
                p_load = float(rail.voltage_v) * float(rail.current_ma) * 1e-3
                if include_regulator_loss and rail.regulator_efficiency is not None:
                    total += p_load / float(rail.regulator_efficiency)
                else:
                    total += p_load
            return total
        return float(self.dc_power_w)

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Return a validated copy, blocking silent scalar gain overwrites on .s2p nodes.

        docs/SPEC.md §3.3: On `.s2p`-backed nodes (`SPARAM` / `EVB_MEASURED`),
        scalar gain/loss fields are protected against silent overwrite; callers must set
        `gain_delta_db` or explicitly call `.to_parametric()`.
        """
        if update:
            forbidden = _SPARAM_PROTECTED_GAIN_FIELDS.intersection(update.keys())
            if forbidden and self.is_sparam_backed:
                raise ValueError(
                    f"Node '{self.id}' is .s2p-backed; cannot silently overwrite {sorted(forbidden)}. "
                    "Use .model_copy(update={'gain_delta_db': ...}) or call .to_parametric()."
                )

        data: dict[str, Any] = {}
        for field_name in type(self).model_fields:
            val = getattr(self, field_name)
            data[field_name] = copy.deepcopy(val) if deep else val
        if update:
            data.update(update)
        return type(self).model_validate(data)

    def to_parametric(self, **overrides: Any) -> Self:
        """Detach S-parameter backing and return a validated parametric node."""
        data: dict[str, Any] = {
            field_name: getattr(self, field_name)
            for field_name in type(self).model_fields
        }
        data["s2p_path"] = None
        data["s_params"] = None
        data["state_s2p_paths"] = None
        data["gain_delta_db"] = None
        if data["fidelity"] in (Fidelity.SPARAM, Fidelity.EVB_MEASURED):
            data["fidelity"] = Fidelity.DATASHEET
        data.update(overrides)
        return type(self).model_validate(data)


# ---------------------------------------------------------------------------
# Concrete Phase 1 Core COTS RFNode Primitives
# ---------------------------------------------------------------------------
class Antenna(RFNode):
    """Receive antenna interface (IEEE vs realized gain and ITU-R P.372 noise temp)."""

    kind: Literal["antenna"] = "antenna"
    is_passive: bool = True
    vswr: float = Field(default=1.0, ge=1.0)
    gamma_complex: complex | None = None
    gain_type: Literal["ieee", "realized"] = "ieee"
    gain_db: float = 0.0
    t_ant_mode: Literal["ieee_290k", "quiet_rural", "residential", "urban", "custom"] = "ieee_290k"
    t_ant_k: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_antenna(self) -> Self:
        if self.gamma_complex is not None and abs(self.gamma_complex) >= 1.0:
            raise ValueError("Antenna gamma_complex must satisfy |Gamma| < 1.")
        if self.t_ant_mode == "custom" and self.t_ant_k is None:
            raise ValueError("Antenna with t_ant_mode='custom' requires t_ant_k.")
        return self

    def reflection_coeff(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Return complex source reflection coefficient Gamma_ant over freqs_hz."""
        freqs = np.asarray(freqs_hz, dtype=float)
        if self.gamma_complex is not None:
            return np.full(freqs.shape, self.gamma_complex, dtype=np.complex128)
        mag = (self.vswr - 1.0) / (self.vswr + 1.0)
        return np.full(freqs.shape, complex(mag, 0.0), dtype=np.complex128)

    def noise_temp_k(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Return external antenna noise temperature T_ant(f) in Kelvin.

        Uses IEEE T0=290 K, custom scalar T_ant, or ITU-R P.372 man-made + galactic curves.
        """
        freqs = np.asarray(freqs_hz, dtype=float)
        if self.t_ant_mode == "ieee_290k":
            return np.full(freqs.shape, T0_K, dtype=float)
        if self.t_ant_mode == "custom":
            assert self.t_ant_k is not None
            return np.full(freqs.shape, float(self.t_ant_k), dtype=float)

        # ITU-R P.372-16 man-made noise coefficients: Fa = c - d * log10(f_MHz)
        coeffs = {
            "quiet_rural": (53.6, 28.6),
            "residential": (72.5, 27.7),
            "urban": (76.8, 27.7),
        }
        c_val, d_val = coeffs[self.t_ant_mode]
        f_mhz = np.maximum(freqs / 1e6, 0.1)
        fa_manmade_db = c_val - d_val * np.log10(f_mhz)
        fa_galactic_db = 52.0 - 23.0 * np.log10(f_mhz)
        t_ext = T0_K * (10.0 ** (fa_manmade_db / 10.0) + 10.0 ** (fa_galactic_db / 10.0))
        return np.maximum(t_ext, 50.0)


class SurgeArrestor(RFNode):
    """Coaxial lightning/EMP surge arrestor."""

    kind: Literal["surge_arrestor"] = "surge_arrestor"
    is_passive: bool = True
    insertion_loss_db: float = Field(default=0.2, ge=0.0)
    vswr: float = Field(default=1.15, ge=1.0)
    f_low_cutoff_hz: float = Field(default=1e6, ge=0.0)
    p_max_cw_dbm: float = 50.0
    p_max_peak_dbm: float = 60.0


class TransmissionLine(RFNode):
    """Dispersive lossy coaxial cable / transmission line."""

    kind: Literal["transmission_line"] = "transmission_line"
    is_passive: bool = True
    length_m: float = Field(default=1.0, ge=0.0)
    velocity_factor: float = Field(default=0.82, gt=0.0, le=1.0)
    z0_line_ohm: float = Field(default=50.0, gt=0.0)
    alpha_skin_db_per_m_sqrt_ghz: float = Field(default=0.2, ge=0.0)
    alpha_diel_db_per_m_ghz: float = Field(default=0.05, ge=0.0)
    dc_resistance_ohm_per_m: float = Field(default=0.0, ge=0.0)
    phase_tempco_ppm_per_c: float = 0.0


class BiasTee(RFNode):
    """Wideband RF/DC bias injector for remote mast-head LNA powering."""

    kind: Literal["bias_tee"] = "bias_tee"
    is_passive: bool = True
    insertion_loss_db: float = Field(default=0.5, ge=0.0)
    vswr: float = Field(default=1.25, ge=1.0)
    f_low_cutoff_hz: float = Field(default=10e6, ge=0.0)
    resonance_notches: list[tuple[float, float, float]] = Field(default_factory=list)
    dc_resistance_ohm: float = Field(default=0.5, ge=0.0)
    i_max_a: float = Field(default=0.5, gt=0.0)


class Limiter(RFNode):
    """PIN / Schottky RF power limiter."""

    kind: Literal["limiter"] = "limiter"
    is_passive: bool = True
    insertion_loss_db: float = Field(default=0.5, ge=0.0)
    vswr: float = Field(default=1.2, ge=1.0)
    clamping_threshold_dbm: float = 10.0
    flat_leakage_dbm: float = 15.0
    iip3_dbm: float | None = None
    iip2_dbm: float | None = None
    p1db_dbm: float | None = None
    p_max_cw_dbm: float | None = 40.0
    p_max_peak_dbm: float = 50.0
    i_rms_max_a: float = Field(default=1.0, gt=0.0)
    v_peak_max_v: float = Field(default=50.0, gt=0.0)
    recovery_time_s: float = Field(default=100e-9, ge=0.0)
    # Optional Phase 3 harmonic override & inert AM-to-PM plugin
    am_pm_deg_at_p1db: float | None = None
    hd2_dbc_ref: float | None = None
    hd3_dbc_ref: float | None = None
    hd_ref_pin_dbm: float | None = None


class Switch(RFNode):
    """RF solid-state / electromechanical switch."""

    kind: Literal["switch"] = "switch"
    is_passive: bool = True
    insertion_loss_db: float = Field(default=0.6, ge=0.0)
    isolation_db: float = Field(default=50.0, ge=0.0)
    vswr: float = Field(default=1.2, ge=1.0)
    iip3_dbm: float | None = 55.0
    iip2_dbm: float | None = 90.0
    p1db_dbm: float | None = 30.0
    p_max_cw_dbm: float | None = 30.0
    state_phase_tracking_deg: float = 0.0
    hd2_dbc_ref: float | None = None
    hd3_dbc_ref: float | None = None
    hd_ref_pin_dbm: float | None = None
    # Strictly optional plugin fields (inert unless populated)
    p_max_hot_switch_dbm: float | None = None
    video_feedthrough_settling_s: float | None = None
    sub_200mhz_iip3_curve: Any = None


class Filter(RFNode):
    """Analytical or .s2p RF/IF filter with configurable stopband leakage floor."""

    kind: Literal["filter"] = "filter"
    is_passive: bool = True
    insertion_loss_db: float = Field(default=1.5, ge=0.0)
    vswr: float = Field(default=1.3, ge=1.0)
    filter_response: Literal["lowpass", "highpass", "bandpass"] = "bandpass"
    topology: Literal["butterworth", "chebyshev", "bessel", "scalar"] = "butterworth"
    order: int = Field(default=5, ge=1)
    f_low_hz: float | None = Field(default=None, gt=0.0)
    f_high_hz: float | None = Field(default=None, gt=0.0)
    ripple_db: float = Field(default=0.1, gt=0.0)
    stopband_floor_db: float = Field(default=-55.0, le=0.0)
    reentry_center_hz: float | None = Field(default=None, gt=0.0)
    reentry_depth_db: float | None = Field(default=None, le=0.0)
    fc_tolerance_frac: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _validate_cutoffs(self) -> Self:
        if self.topology == "scalar" or self.is_sparam_backed:
            return self
        if self.filter_response == "bandpass":
            if self.f_low_hz is None or self.f_high_hz is None:
                raise ValueError("Bandpass Filter requires both f_low_hz and f_high_hz.")
            if self.f_low_hz >= self.f_high_hz:
                raise ValueError("Bandpass Filter requires f_low_hz < f_high_hz.")
        elif self.filter_response == "lowpass":
            if self.f_high_hz is None:
                raise ValueError("Lowpass Filter requires f_high_hz.")
        elif self.filter_response == "highpass":
            if self.f_low_hz is None:
                raise ValueError("Highpass Filter requires f_low_hz.")
        return self


class LNA(RFNode):
    """Active RF/IF amplifier stage (LNA, driver, VGA)."""

    kind: Literal["lna"] = "lna"
    is_passive: bool = False
    gain_db: float = 15.0
    nf_db: float = Field(default=1.5, ge=0.0)
    iip3_dbm: float | None = 10.0
    iip2_dbm: float | None = 40.0
    p1db_dbm: float | None = 0.0
    p_max_cw_dbm: float | None = 15.0
    vswr_in: float = Field(default=1.0, ge=1.0)
    vswr_out: float = Field(default=1.0, ge=1.0)
    s11_complex: complex | None = None
    s22_complex: complex | None = None
    s12_db: float = -40.0
    bypass_loss_db: float | None = Field(default=None, ge=0.0)
    bypass_phase_shift_deg: float = 0.0
    bias_recovery_time_s: float = Field(default=0.0, ge=0.0)
    v_gate_peak_max_v: float | None = Field(default=None, gt=0.0)
    # Optional Touchstone noise parameters (Rn strictly in SI Ohms)
    f_min_db: float | None = Field(default=None, ge=0.0)
    gamma_opt: complex | None = None
    rn_ohm: float | None = Field(default=None, ge=0.0)
    # Optional active thermal drift scalars
    gain_tempco_db_per_c: float = 0.0
    nf_tempco_db_per_c: float = 0.0
    # Optional direct datasheet harmonic overrides
    hd2_dbc_ref: float | None = None
    hd3_dbc_ref: float | None = None
    hd_ref_pin_dbm: float | None = None
    # Strictly optional plugin field (inert unless populated)
    am_pm_deg_at_p1db: float | None = None

    @model_validator(mode="after")
    def _validate_lna(self) -> Self:
        if self.s11_complex is not None and abs(self.s11_complex) >= 1.0:
            raise ValueError("LNA s11_complex must satisfy |s11| < 1 for passive port reference.")
        if self.s22_complex is not None and abs(self.s22_complex) >= 1.0:
            raise ValueError("LNA s22_complex must satisfy |s22| < 1 for passive port reference.")
        if self.gamma_opt is not None and abs(self.gamma_opt) >= 1.0:
            raise ValueError("LNA gamma_opt must satisfy |Gamma_opt| < 1.")
        return self


class DSA(RFNode):
    """Digital step attenuator."""

    kind: Literal["dsa"] = "dsa"
    is_passive: bool = True
    attenuation_db: float = Field(default=0.0, ge=0.0)
    min_loss_db: float = Field(default=0.0, ge=0.0)
    step_db: float = Field(default=0.5, gt=0.0)
    max_attenuation_db: float = Field(default=31.5, ge=0.0)
    vswr: float = Field(default=1.0, ge=1.0)
    iip3_dbm: float | None = None
    iip2_dbm: float | None = None
    p1db_dbm: float | None = None
    p_max_cw_dbm: float | None = 24.0
    phase_shift_per_db_deg: float = 0.0
    state_phase_deg: dict[float, float] | None = None


class Multiplier(RFNode):
    """Frequency multiplier (xN) for LO chains with +20*log10(N) phase-noise scaling."""

    kind: Literal["multiplier"] = "multiplier"
    is_passive: bool = False
    factor: int = Field(default=2, ge=2)
    conversion_loss_db: float = Field(default=10.0, ge=0.0)
    vswr: float = Field(default=1.3, ge=1.0)
    p_out_dbm: float | None = None
    subharmonic_rejection_dbc: float = Field(default=25.0, ge=0.0)
    additive_phase_noise_dbc_hz: float | None = None

    def phase_noise_scaling_db(self) -> float:
        """Ideal 20*log10(N) phase-noise scaling in dB."""
        return 20.0 * math.log10(self.factor)

    @property
    def hop_phase_ambiguity_deg(self) -> float:
        """Multipliers introduce 0 deg deterministic hop ambiguity."""
        return 0.0


class Divider(RFNode):
    """Frequency divider (/N) for LO chains with -20*log10(N) PN and 360/N hop ambiguity."""

    kind: Literal["divider"] = "divider"
    is_passive: bool = False
    factor: int = Field(default=2, ge=2)
    gain_db: float = 0.0
    vswr: float = Field(default=1.25, ge=1.0)
    p_out_dbm: float | None = None
    additive_phase_noise_dbc_hz: float | None = None

    def phase_noise_scaling_db(self) -> float:
        """Ideal -20*log10(N) phase-noise scaling in dB."""
        return -20.0 * math.log10(self.factor)

    @property
    def hop_phase_ambiguity_deg(self) -> float:
        """Phase ambiguity per hop/power-cycle (360 / N degrees)."""
        return 360.0 / float(self.factor)


class ParametricPLL(BaseModel):
    """5-parameter analytical PLL SSB phase-noise & lock-time generator (docs/SPEC.md §8.3).

    Couples loop bandwidth ``f_loop_hz`` directly between hop lock time
    (``tau_lock = K / f_loop``) and in-band vs. VCO-filtered phase noise.
    """

    f_loop_hz: float = Field(default=100e3, gt=0.0)
    fom_dbc_hz: float = -228.0
    f_pfd_hz: float = Field(default=100e6, gt=0.0)
    ref_floor_dbc_hz: float = -155.0
    ref_freq_hz: float | None = Field(default=None, gt=0.0)
    vco_pn_1mhz_dbc_hz: float = -125.0
    vco_flicker_corner_hz: float = Field(default=100e3, ge=0.0)
    broadband_floor_dbc_hz: float = -160.0
    damping_zeta: float = Field(default=0.707, gt=0.0)
    lock_time_k: float = Field(default=4.0, gt=0.0)

    def lock_time_s(self) -> float:
        """PLL settling/lock time tau_lock = K / f_loop (seconds)."""
        return float(self.lock_time_k) / float(self.f_loop_hz)

    def ssb_phase_noise_lin(
        self,
        offsets_hz: float | np.ndarray,
        f_out_hz: float,
    ) -> np.ndarray:
        """Return linear SSB phase noise L(df) in Hz^-1 (where L = 0.5 * S_phi)."""
        df = np.maximum(np.asarray(offsets_hz, dtype=float), 1e-3)
        u = df / float(self.f_loop_hz)
        z2 = (2.0 * float(self.damping_zeta) * u) ** 2
        denom = (1.0 - u**2) ** 2 + z2
        h_lp_sq = (1.0 + z2) / np.maximum(denom, 1e-30)
        h_hp_sq = (u**4) / np.maximum(denom, 1e-30)

        f_pfd = float(self.f_pfd_hz)
        f_ref = float(self.ref_freq_hz) if self.ref_freq_hz is not None else f_pfd
        l_pfd_dbc = float(self.fom_dbc_hz) + 20.0 * math.log10(f_out_hz / f_pfd) + 10.0 * math.log10(f_pfd)
        l_ref_dbc = float(self.ref_floor_dbc_hz) + 20.0 * math.log10(f_out_hz / f_ref)

        l_pfd = 10.0 ** (l_pfd_dbc / 10.0)
        l_ref = 10.0 ** (l_ref_dbc / 10.0)
        l_vco = (
            (10.0 ** (float(self.vco_pn_1mhz_dbc_hz) / 10.0))
            * ((1e6 / df) ** 2)
            * (1.0 + float(self.vco_flicker_corner_hz) / df)
        )
        l_floor = 10.0 ** (float(self.broadband_floor_dbc_hz) / 10.0)
        return (l_pfd + l_ref) * h_lp_sq + l_vco * h_hp_sq + l_floor

    def ssb_phase_noise_dbc_hz(
        self,
        offsets_hz: float | np.ndarray,
        f_out_hz: float,
    ) -> np.ndarray:
        """Return SSB phase noise L(df) in dBc/Hz."""
        return 10.0 * np.log10(np.maximum(self.ssb_phase_noise_lin(offsets_hz, f_out_hz), 1e-300))


class LO(BaseModel):
    """Local oscillator / ADC clock source with tabulated or ParametricPLL phase noise."""

    id: str = Field(min_length=1)
    name: str = ""
    freq_hz: float = Field(default=1e9, gt=0.0)
    power_dbm: float = 13.0
    parametric_pll: ParametricPLL | None = None
    pn_table_dbc_hz: list[tuple[float, float]] | None = None
    lock_time_override_s: float | None = Field(default=None, ge=0.0)
    ping_pong_lo: bool = False
    ping_pong_switch_time_s: float = Field(default=1e-6, ge=0.0)
    pll_ref_hz: float | None = Field(default=None, gt=0.0)
    pll_is_fractional: bool = False
    dc_power_w: float = Field(default=0.5, ge=0.0)

    @model_validator(mode="after")
    def _validate_lo_pn_table(self) -> Self:
        if self.pn_table_dbc_hz is not None:
            if len(self.pn_table_dbc_hz) < 1:
                raise ValueError(f"LO '{self.id}' pn_table_dbc_hz cannot be empty when provided.")
            prev_f = 0.0
            for f_off, _ in self.pn_table_dbc_hz:
                if f_off <= prev_f:
                    raise ValueError(
                        f"LO '{self.id}' pn_table_dbc_hz offsets must be > 0 and strictly increasing."
                    )
                prev_f = f_off
        return self

    def lock_time_s(self) -> float:
        """Return effective LO tuning lock time (override > ParametricPLL > 0)."""
        if self.lock_time_override_s is not None:
            return float(self.lock_time_override_s)
        if self.parametric_pll is not None:
            return self.parametric_pll.lock_time_s()
        return 0.0

    def eval_ssb_pn_lin(
        self,
        offsets_hz: float | np.ndarray,
        *,
        multiplier_n: int = 1,
        divider_n: int = 1,
    ) -> np.ndarray:
        """Evaluate linear SSB phase noise L(df) [Hz^-1] scaled by (N_mult / N_div)^2."""
        df = np.maximum(np.asarray(offsets_hz, dtype=float), 1e-3)
        scale = (float(multiplier_n) / float(max(divider_n, 1))) ** 2
        if self.parametric_pll is not None:
            return self.parametric_pll.ssb_phase_noise_lin(df, self.freq_hz) * scale
        if self.pn_table_dbc_hz is not None:
            knots_f = np.array([k[0] for k in self.pn_table_dbc_hz], dtype=float)
            knots_dbc = np.array([k[1] for k in self.pn_table_dbc_hz], dtype=float)
            dbc = np.interp(np.log10(df), np.log10(knots_f), knots_dbc)
            return (10.0 ** (dbc / 10.0)) * scale
        return np.zeros(df.shape, dtype=float)

    def eval_ssb_pn_dbc_hz(
        self,
        offsets_hz: float | np.ndarray,
        *,
        multiplier_n: int = 1,
        divider_n: int = 1,
    ) -> np.ndarray:
        """Evaluate SSB phase noise L(df) in dBc/Hz."""
        l_lin = self.eval_ssb_pn_lin(offsets_hz, multiplier_n=multiplier_n, divider_n=divider_n)
        return np.where(l_lin > 0.0, 10.0 * np.log10(np.maximum(l_lin, 1e-300)), -np.inf)


class Splitter(RFNode):
    """N-way passive RF / LO power splitter with excess loss, isolation, and imbalance."""

    kind: Literal["splitter"] = "splitter"
    is_passive: bool = True
    n_ways: int = Field(default=2, ge=2)
    excess_loss_db: float = Field(default=0.8, ge=0.0)
    port_isolation_db: float = Field(default=22.0, ge=0.0)
    phase_imbalance_deg: float = Field(default=1.0, ge=0.0)
    amp_imbalance_db: float = Field(default=0.2, ge=0.0)
    vswr: float = Field(default=1.25, ge=1.0)
    additive_phase_noise_dbc_hz: float | None = None
    group_delay_s: float = Field(default=0.0, ge=0.0)

    @property
    def total_loss_db(self) -> float:
        """Nominal split + excess insertion loss per arm (dB)."""
        return 10.0 * math.log10(self.n_ways) + float(self.excess_loss_db)


class Coupler(RFNode):
    """Directional coupler (calibration injection or monitoring) with explicit directivity."""

    kind: Literal["coupler"] = "coupler"
    is_passive: bool = True
    coupling_db: float = Field(default=20.0, gt=0.0)
    thru_loss_db: float = Field(default=0.4, ge=0.0)
    directivity_db: float = Field(default=20.0, ge=0.0)
    vswr: float = Field(default=1.2, ge=1.0)
    group_delay_s: float = Field(default=0.0, ge=0.0)


class LOBuffer(RFNode):
    """Active LO distribution buffer amplifier with reverse isolation and saturation."""

    kind: Literal["lo_buffer"] = "lo_buffer"
    is_passive: bool = False
    gain_db: float = 12.0
    p_sat_dbm: float = 18.0
    reverse_isolation_db: float = Field(default=35.0, ge=0.0)
    vswr: float = Field(default=1.3, ge=1.0)
    additive_phase_noise_dbc_hz: float | None = None
    group_delay_s: float = Field(default=0.0, ge=0.0)


class MixerSpurRow(BaseModel):
    """One characterized RF/LO product, with optional row-specific frequency scope."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rf_order: int = Field(ge=0, le=64)
    lo_order: int = Field(ge=0, le=64)
    sign: Literal["difference", "sum", "either"] = "either"
    suppression_db: float
    rf_span_hz: tuple[float, float] | None = None
    lo_span_hz: tuple[float, float] | None = None
    output_span_hz: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _validate_row(self) -> Self:
        if self.rf_order == self.lo_order == 0:
            raise ValueError("A mixer spur needs at least one nonzero order.")
        for span in (self.rf_span_hz, self.lo_span_hz, self.output_span_hz):
            if span is not None and not (0.0 < span[0] <= span[1]):
                raise ValueError("Spur frequency spans must be positive and ordered.")
        return self


class MixerSpurTable(BaseModel):
    """Datasheet or EVB suppression data at a declared mixer measurement plane."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    source_ref: str = Field(min_length=1)
    basis: Literal["typical", "measurement", "lower_bound"] = "typical"
    origin: Literal["datasheet", "evb_measured", "estimated"] = "datasheet"
    reference_rf_dbm: float = -10.0
    rf_power_basis: Literal["available_50ohm", "delivered"] = "available_50ohm"
    rf_power_span_dbm: tuple[float, float] | None = None
    lo_drive_span_dbm: tuple[float, float] | None = None
    temp_span_c: tuple[float, float] | None = None
    reference_plane: Literal["mixer_output", "evb_output"] = "mixer_output"
    uncertainty_db: float | None = Field(default=None, ge=0.0)
    interpolation: Literal["none", "linear_rf"] = Field(
        default="none", exclude_if=lambda value: value == "none",
    )
    rows: list[MixerSpurRow] = Field(min_length=1)
    source_csv: str | None = Field(default=None, exclude_if=lambda value: value is None, repr=False)

    @model_validator(mode="after")
    def _validate_table(self) -> Self:
        if not self.source_ref.strip():
            raise ValueError("A spur table needs a traceable source reference.")
        for span in (self.rf_power_span_dbm, self.lo_drive_span_dbm, self.temp_span_c):
            if span is not None and span[0] > span[1]:
                raise ValueError("Spur characterization spans must be ordered.")
        if self.rf_power_span_dbm is not None and not (
            self.rf_power_span_dbm[0] <= self.reference_rf_dbm <= self.rf_power_span_dbm[1]
        ):
            raise ValueError("The spur reference RF drive must be within its declared span.")
        return self


class Mixer(RFNode):
    """Frequency-translating mixer (passive or active, SSB or DSB noise spec)."""

    kind: Literal["mixer"] = "mixer"
    is_passive: bool = True
    conversion_gain_db: float = -7.0
    nf_db: float = Field(default=7.5, gt=0.0)
    nf_spec_type: Literal["ssb", "dsb"] = "ssb"
    lo_side: Literal["high", "low"] = "low"
    mixing_mode: Literal["diff", "sum"] = "diff"
    lo_mode: Literal["fixed_lo", "tuned_if"] = "fixed_lo"
    if_freq_hz: float | None = Field(default=None, gt=0.0)
    lo_freq_hz: float = Field(default=1e9, gt=0.0)
    r_irm_db: float = Field(default=0.0, ge=0.0)
    lo_drive_nom_dbm: float = 13.0
    iip3_dbm: float | None = 20.0
    iip2_dbm: float | None = 50.0
    p1db_dbm: float | None = 10.0
    p_max_cw_dbm: float | None = 20.0
    vswr_rf: float = Field(default=1.0, ge=1.0)
    vswr_if: float = Field(default=1.0, ge=1.0)
    s11_rf_complex: complex | None = None
    s22_if_complex: complex | None = None
    z0_if_ohm: float | None = Field(default=None, gt=0.0)
    lo_to_rf_iso_db: float = Field(default=40.0, ge=0.0)
    rf_to_if_iso_db: float = Field(default=30.0, ge=0.0)
    lo_to_if_iso_db: float = Field(default=35.0, ge=0.0)
    lo_phase_rad: float = 0.0
    group_delay_s: float = Field(default=0.0, ge=0.0)
    spur_table_dbc: dict[tuple[int, int], float] | None = None
    spur_ref_rf_dbm: float = -10.0
    spur_tables: list[MixerSpurTable] | None = Field(default=None, exclude_if=lambda value: value is None)
    lo_multiplier: Multiplier | None = None
    lo_source: LO | None = None
    pll_ref_hz: float | None = Field(default=None, gt=0.0)
    pll_is_fractional: bool = False
    gain_tempco_db_per_c: float = 0.0
    nf_tempco_db_per_c: float = 0.0
    # Strictly optional plugin field (inert unless populated)
    lo_drive_derating_curve: Any = None

    @field_validator("spur_table_dbc", mode="before")
    @classmethod
    def _decode_legacy_spur_keys(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = {}
        for key, suppression in value.items():
            if isinstance(key, str):
                match = re.fullmatch(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", key)
                if match is None:
                    raise ValueError(f"Invalid legacy spur order key {key!r}.")
                key = tuple(int(part) for part in match.groups())
            if key in data:
                raise ValueError(f"Duplicate spur order {key!r}.")
            data[key] = suppression
        return data

    @model_validator(mode="after")
    def _validate_mixer(self) -> Self:
        if self.s11_rf_complex is not None and abs(self.s11_rf_complex) >= 1.0:
            raise ValueError("Mixer s11_rf_complex must satisfy |s11_rf| < 1.")
        if self.s22_if_complex is not None and abs(self.s22_if_complex) >= 1.0:
            raise ValueError("Mixer s22_if_complex must satisfy |s22_if| < 1.")
        if self.lo_mode == "tuned_if" and self.if_freq_hz is None:
            raise ValueError(f"Mixer '{self.id}' with lo_mode='tuned_if' requires positive if_freq_hz.")
        return self

    @property
    def if_z0_ohm(self) -> float:
        """IF launch reference impedance (z0_if_ohm if set, else mixer z0_ohm)."""
        return float(self.z0_if_ohm if self.z0_if_ohm is not None else self.z0_ohm)


class Balun(RFNode):
    """Impedance-transforming single-ended-to-differential balun / transformer."""

    kind: Literal["balun"] = "balun"
    is_passive: bool = True
    impedance_ratio_nz: float = Field(default=2.0, gt=0.0)
    insertion_loss_db: float = Field(default=0.8, ge=0.0)
    vswr: float = Field(default=1.2, ge=1.0)
    amp_imbalance_db: float = Field(default=0.2, ge=0.0)
    phase_imbalance_deg: float = Field(default=2.0, ge=0.0)

    @property
    def voltage_ratio(self) -> float:
        """Secondary-to-primary voltage transformation ratio sqrt(N_Z)."""
        return math.sqrt(self.impedance_ratio_nz)

    @property
    def current_ratio(self) -> float:
        """Secondary-to-primary current transformation ratio 1/sqrt(N_Z)."""
        return 1.0 / math.sqrt(self.impedance_ratio_nz)

    def transform_load_impedance(self, z_diff: complex | np.ndarray) -> complex | np.ndarray:
        """Reflect differential load impedance Z_diff to primary side Z_se = Z_diff / N_Z."""
        return z_diff / self.impedance_ratio_nz

    def transform_load_gamma(
        self,
        gamma_diff: complex | np.ndarray,
        *,
        z0_se: float = 50.0,
        z_diff_ref: float | None = None,
    ) -> complex | np.ndarray:
        """Map differential load Gamma_diff into primary single-ended Z0_se reference."""
        z_diff_r = z0_se * self.impedance_ratio_nz if z_diff_ref is None else float(z_diff_ref)
        if abs(z_diff_r - z0_se * self.impedance_ratio_nz) <= 1e-12:
            return gamma_diff
        z_diff = z_diff_r * (1.0 + gamma_diff) / np.where(np.abs(1.0 - gamma_diff) > 1e-15, 1.0 - gamma_diff, 1e-15)
        z_se = self.transform_load_impedance(z_diff)
        return (z_se - z0_se) / (z_se + z0_se)

    def estimated_hd2_dbc(self) -> float:
        """Estimate balun differential-balance HD2 rejection (dBc) from amplitude/phase imbalance."""
        g_imb = 10.0 ** (self.amp_imbalance_db / 20.0)
        phi = math.radians(self.phase_imbalance_deg)
        num = abs(1.0 - g_imb * complex(math.cos(phi), math.sin(phi)))
        den = abs(1.0 + g_imb * complex(math.cos(phi), math.sin(phi)))
        ratio = max(num / max(den, 1e-15), 1e-12)
        return -20.0 * math.log10(ratio)


class ADC(RFNode):
    """High-speed RF/IF analog-to-digital converter."""

    kind: Literal["adc"] = "adc"
    is_passive: bool = False
    fs_hz: float = Field(default=1e9, gt=0.0)
    v_fs_pp_v: float | None = Field(default=None, gt=0.0)
    p_fs_dbm: float | None = None
    z_in_diff_ohm: float = Field(default=100.0, gt=0.0)
    nsd_dbfs_hz: float = -155.0
    enob: float = Field(default=10.5, gt=0.0)
    sigma_t_int_s: float = Field(default=50e-15, ge=0.0)
    f_adc_bw_hz: float = Field(default=6e9, gt=0.0)
    bw_order: int = Field(default=1, ge=1, le=4)
    t_aperture_s: float = Field(default=0.0, ge=0.0)
    noise_crest_sigma: float = Field(default=4.0, gt=0.0)
    sfdr_db: float = Field(default=75.0, gt=0.0)
    sfdr_vs_freq_hz: list[tuple[float, float]] | None = None
    sfdr_envelope: list[tuple[float, float, float]] | None = None
    s1p_path: Path | None = None
    s1p_params: InlineS1P | None = None
    r_in_diff_ohm: float | None = Field(default=None, gt=0.0)
    c_in_diff_f: float | None = Field(default=None, ge=0.0)
    n_interleave: int = Field(default=1, ge=1)
    offset_spur_dbfs: float | None = None
    gain_mismatch_db: float | None = None
    timing_skew_rms_s: float | None = None
    hd2_dbfs: float | None = None
    hd3_dbfs: float | None = None
    clock_kickback_dbm: float | None = None
    dither_power_dbfs: float | None = None
    dither_crest_db: float | None = None
    dither_band_hz: tuple[float, float] | None = None
    clock_skew_ps: float = 0.0
    clock_skew_tempco_ps_per_c: float = 0.0
    clock_lo: LO | None = None
    f_clk_bw_hz: float | None = Field(default=None, gt=0.0)
    clk_filter_order: int | None = Field(default=None, ge=1, le=8)
    # Strictly optional plugin fields (inert unless populated)
    h_clk_curve: Any = None
    dnl_spur_floor_dbfs: float | None = None
    interleave_cal_poison_risk: bool | None = None


LinearBranchNode = Annotated[
    Union[
        SurgeArrestor,
        TransmissionLine,
        BiasTee,
        Limiter,
        Switch,
        Filter,
        LNA,
        DSA,
        Splitter,
        Coupler,
        LOBuffer,
        Balun,
    ],
    Field(discriminator="kind"),
]

_ALLOWED_BRANCH_NODE_TYPES = (
    SurgeArrestor,
    TransmissionLine,
    BiasTee,
    Limiter,
    Switch,
    Filter,
    LNA,
    DSA,
    Splitter,
    Coupler,
    LOBuffer,
    Balun,
)


class FilterBranch(BaseModel):
    """Single frequency-band branch inside a SwitchedBank (single linear frequency domain only)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    branch_id: str = Field(min_length=1)
    f_low_hz: float = Field(gt=0.0)
    f_high_hz: float = Field(gt=0.0)
    stages: list[LinearBranchNode] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_band(self) -> Self:
        if self.f_low_hz >= self.f_high_hz:
            raise ValueError(f"FilterBranch '{self.branch_id}' requires f_low_hz < f_high_hz.")
        for st in self.stages:
            if not isinstance(st, _ALLOWED_BRANCH_NODE_TYPES):
                raise ValueError(
                    f"FilterBranch '{self.branch_id}' cannot contain '{st.kind}' node '{st.id}'. "
                    "SwitchedBank branches operate strictly within a single linear frequency domain "
                    "(mixers, ADCs, antennas, nested switched banks, multipliers, and dividers are unsupported)."
                )
        return self


class SwitchedBank(RFNode):
    """Switched sub-octave preselector / filter bank with SPnT switch parasitics & caveats."""

    kind: Literal["switched_bank"] = "switched_bank"
    is_passive: bool = True
    branches: list[FilterBranch] = Field(min_length=1)
    active_branch_id: str | None = None
    switch_loss_db: float = Field(default=0.6, ge=0.0)
    switch_vswr: float = Field(default=1.2, ge=1.0)
    switch_isolation_db: float = Field(default=50.0, ge=0.0)
    off_path_leakage_floor_db: float | None = Field(default=None, le=0.0)
    c_junc_f: float | None = Field(default=None, ge=0.0)
    recombine_adjacent: bool = False
    crossover_guard_frac: float = Field(default=0.05, ge=0.0, lt=0.5)

    @model_validator(mode="after")
    def _validate_branches(self) -> Self:
        ids = [b.branch_id for b in self.branches]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate branch_id in SwitchedBank '{self.id}'.")
        if self.active_branch_id is not None and self.active_branch_id not in ids:
            raise ValueError(
                f"SwitchedBank '{self.id}' active_branch_id='{self.active_branch_id}' not found."
            )
        return self

    def select_branch_for_freq(self, freq_hz: float) -> FilterBranch:
        """Select active branch explicitly or by frequency containment (nearest if outside)."""
        if self.active_branch_id is not None:
            return next(b for b in self.branches if b.branch_id == self.active_branch_id)
        for b in self.branches:
            if b.f_low_hz <= freq_hz <= b.f_high_hz:
                return b
        # Nearest branch center when evaluating out-of-band frequencies
        return min(
            self.branches,
            key=lambda b: min(abs(freq_hz - b.f_low_hz), abs(freq_hz - b.f_high_hz)),
        )

    def crossover_frequencies_hz(self) -> list[float]:
        """Return sorted crossover boundary frequencies between consecutive branches."""
        ordered = sorted(self.branches, key=lambda b: b.f_low_hz)
        crossovers: list[float] = []
        for i in range(len(ordered) - 1):
            crossovers.append(0.5 * (ordered[i].f_high_hz + ordered[i + 1].f_low_hz))
        return crossovers


AnyRFNode = Annotated[
    Union[
        Antenna,
        SurgeArrestor,
        TransmissionLine,
        BiasTee,
        Limiter,
        Switch,
        Filter,
        SwitchedBank,
        LNA,
        DSA,
        Mixer,
        Multiplier,
        Divider,
        Splitter,
        Coupler,
        LOBuffer,
        Balun,
        ADC,
    ],
    Field(discriminator="kind"),
]

FilterBranch.model_rebuild()
SwitchedBank.model_rebuild()


# ---------------------------------------------------------------------------
# Phase 3 Co-Site Blocker & Multi-Channel Coherence Schemas (docs/SPEC.md §2)
# ---------------------------------------------------------------------------
class CWBlocker(BaseModel):
    """Single continuous or pulsed co-site CW aggressor (with optional TX PA harmonics)."""

    id: str = Field(min_length=1)
    freq_hz: float = Field(gt=0.0)
    tx_power_dbm: float
    tx_hd2_dbc: float | None = Field(default=None, le=0.0)
    tx_hd3_dbc: float | None = Field(default=None, le=0.0)
    is_pulsed: bool = False
    pulse_width_s: float | None = Field(default=None, gt=0.0)
    prf_hz: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate_pulsed(self) -> Self:
        if self.is_pulsed and (self.pulse_width_s is None or self.prf_hz is None):
            raise ValueError(f"Pulsed CWBlocker '{self.id}' requires pulse_width_s and prf_hz.")
        return self


class TwoToneBlockerPair(BaseModel):
    """Two-tone out-of-band co-site blocker pair for IMD evaluation."""

    id: str = Field(min_length=1)
    f1_hz: float = Field(gt=0.0)
    f2_hz: float = Field(gt=0.0)
    p1_tx_dbm: float
    p2_tx_dbm: float


class SweptChirpBlocker(BaseModel):
    """Swept-chirp co-site jammer crossing the tuned receiver RTBW."""

    id: str = Field(min_length=1)
    f_start_hz: float = Field(gt=0.0)
    f_stop_hz: float = Field(gt=0.0)
    tx_power_dbm: float
    sweep_rate_hz_s: float = Field(gt=0.0)
    sweep_span_hz: float | None = Field(default=None, gt=0.0)
    retrace_time_s: float = Field(default=0.0, ge=0.0)
    tx_hd2_dbc: float | None = Field(default=None, le=0.0)
    tx_hd3_dbc: float | None = Field(default=None, le=0.0)

    @property
    def effective_span_hz(self) -> float:
        """Total swept bandwidth span in Hz."""
        if self.sweep_span_hz is not None:
            return float(self.sweep_span_hz)
        return abs(float(self.f_stop_hz) - float(self.f_start_hz))


class WidebandBarrageBlocker(BaseModel):
    """Bandlimited modulated / barrage co-site jammer PSD S_blocker(f)."""

    id: str = Field(min_length=1)
    f_low_hz: float = Field(gt=0.0)
    f_high_hz: float = Field(gt=0.0)
    tx_psd_dbm_hz: float | None = None
    tx_total_power_dbm: float | None = None
    psd_mask_dbm_hz: list[tuple[float, float]] | None = None

    @model_validator(mode="after")
    def _validate_barrage(self) -> Self:
        if self.f_low_hz >= self.f_high_hz:
            raise ValueError(f"WidebandBarrageBlocker '{self.id}' requires f_low_hz < f_high_hz.")
        if self.tx_psd_dbm_hz is None and self.tx_total_power_dbm is None and self.psd_mask_dbm_hz is None:
            raise ValueError(
                f"WidebandBarrageBlocker '{self.id}' must specify tx_psd_dbm_hz, tx_total_power_dbm, or psd_mask_dbm_hz."
            )
        return self

    def psd_dbm_hz_at(self, freqs_hz: float | np.ndarray) -> np.ndarray:
        """Return flat or interpolated TX PSD in dBm/Hz inside [f_low_hz, f_high_hz]."""
        f = np.asarray(freqs_hz, dtype=float)
        in_band = (f >= self.f_low_hz) & (f <= self.f_high_hz)
        if self.psd_mask_dbm_hz is not None:
            kf = np.array([p[0] for p in self.psd_mask_dbm_hz], dtype=float)
            kp = np.array([p[1] for p in self.psd_mask_dbm_hz], dtype=float)
            val = np.interp(f, kf, kp)
        elif self.tx_psd_dbm_hz is not None:
            val = np.full(f.shape, float(self.tx_psd_dbm_hz), dtype=float)
        else:
            assert self.tx_total_power_dbm is not None
            bw = self.f_high_hz - self.f_low_hz
            val = np.full(f.shape, float(self.tx_total_power_dbm) - 10.0 * math.log10(bw), dtype=float)
        return np.where(in_band, val, -np.inf)


class SwitchedNotchState(BaseModel):
    """Switched front-end notch filter state for co-site CW mitigation."""

    enabled: bool = False
    notch_freqs_hz: list[float] = Field(default_factory=list)
    notch_bw_hz: float = Field(default=10e6, gt=0.0)
    notch_depth_db: float = Field(default=35.0, ge=0.0)
    passband_loss_db: float = Field(default=1.0, ge=0.0)


class BlankingState(BaseModel):
    """C2-synchronized (Pastka-class) time-domain blanking switch state."""

    enabled: bool = False
    blanking_duty_cycle: float = Field(default=0.0, ge=0.0, lt=1.0)
    blanking_isolation_db: float = Field(default=45.0, ge=0.0)
    blanking_rate_hz: float = Field(default=0.0, ge=0.0)
    # Strictly optional plugin (inert when None)
    switch_video_settling_s: float | None = Field(default=None, ge=0.0)


class BlockerProfile(BaseModel):
    """Co-site EW RF environment profile (CW, pulsed, swept-chirp, barrage, TX noise & spurs)."""

    name: str = "cosite_profile"
    cosite_coupling_db: float = Field(default=-35.0, le=0.0)
    cosite_coupling_curve_db: list[tuple[float, float]] | None = None
    cw_blockers: list[CWBlocker] = Field(default_factory=list)
    two_tone_pairs: list[TwoToneBlockerPair] = Field(default_factory=list)
    swept_chirps: list[SweptChirpBlocker] = Field(default_factory=list)
    barrage_blockers: list[WidebandBarrageBlocker] = Field(default_factory=list)
    tx_noise_floor_dbm_hz: float | None = None
    tx_noise_mask_dbm_hz: list[tuple[float, float]] | None = None
    notch_state: SwitchedNotchState = Field(default_factory=SwitchedNotchState)
    blanking_state: BlankingState = Field(default_factory=BlankingState)
    # Strictly optional plugin (inert unless explicitly enabled)
    enable_noise_im3_regrowth: bool = False

    def coupling_db_at(self, freqs_hz: float | np.ndarray) -> np.ndarray:
        """Return co-site antenna coupling S21_cosite(f) in dB (<= 0)."""
        f = np.asarray(freqs_hz, dtype=float)
        if self.cosite_coupling_curve_db is not None and len(self.cosite_coupling_curve_db) >= 1:
            kf = np.array([p[0] for p in self.cosite_coupling_curve_db], dtype=float)
            kc = np.array([p[1] for p in self.cosite_coupling_curve_db], dtype=float)
            return np.minimum(0.0, np.interp(f, kf, kc))
        return np.full(f.shape, float(self.cosite_coupling_db), dtype=float)

    def tx_noise_psd_dbm_hz_at(self, freqs_hz: float | np.ndarray) -> np.ndarray:
        """Return jammer TX broadband noise / OOB regrowth PSD N_TX(f) in dBm/Hz."""
        f = np.asarray(freqs_hz, dtype=float)
        if self.tx_noise_mask_dbm_hz is not None and len(self.tx_noise_mask_dbm_hz) >= 1:
            kf = np.array([p[0] for p in self.tx_noise_mask_dbm_hz], dtype=float)
            kn = np.array([p[1] for p in self.tx_noise_mask_dbm_hz], dtype=float)
            return np.interp(f, kf, kn)
        if self.tx_noise_floor_dbm_hz is not None:
            return np.full(f.shape, float(self.tx_noise_floor_dbm_hz), dtype=float)
        return np.full(f.shape, -np.inf, dtype=float)


class LOBranch(BaseModel):
    """Per-channel distribution arm inside an LOTree."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    channel_id: str = Field(min_length=1)
    stages: list[AnyRFNode] = Field(default_factory=list)
    path_delay_s: float = Field(default=0.0, ge=0.0)
    phase_offset_deg: float = 0.0


class LOTree(BaseModel):
    """Shared LO1, LO2, or ADC-clock distribution tree across N coherent channels."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(min_length=1)
    name: str = ""
    lo_id: Literal["lo1", "lo2", "adc_clk"] = "lo1"
    source: LO
    common_stages: list[AnyRFNode] = Field(default_factory=list)
    splitter: Splitter | None = None
    branches: list[LOBranch] = Field(default_factory=list)
    mixer_lo_drive_nom_dbm: float | None = None
    lo_underdrive_margin_db: float = -2.0
    target_mixer_id: str | None = None


class CalTree(BaseModel):
    """Internal DF calibration injection tree and uncalibrated external domains."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(min_length=1)
    name: str = ""
    coupler: Coupler
    antenna_isolated_during_cal: bool = False
    cal_term_vswr: float = Field(default=1.15, ge=1.0)
    antenna_iso_switch_db: float = Field(default=45.0, ge=0.0)
    switch_repeatability_deg: float = Field(default=0.2, ge=0.0)
    cal_cable_skew_ps: float = Field(default=2.0, ge=0.0)
    cal_snr_db: float = Field(default=40.0, gt=0.0)
    residual_amp_db: float = Field(default=0.1, ge=0.0)
    antenna_manifold_error_deg: float = Field(default=1.5, ge=0.0)
    antenna_to_coupler_cable_m: float = Field(default=0.0, ge=0.0)
    antenna_to_coupler_tempco_ppm_per_c: float = 0.0
    platform_heading_error_deg: float = Field(default=0.2, ge=0.0)


class ChannelArray(BaseModel):
    """Multi-channel coherent DF / TDOA receiver array architecture (docs/SPEC.md §8.3)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    id: str = Field(min_length=1)
    name: str = ""
    base_chain: Chain
    channel_chains: list[Chain] | None = None
    n_antennas: int = Field(default=5, ge=2)
    n_channels: int = Field(default=5, ge=1)
    mux_reference_channel: bool = True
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
    # Strictly optional plugin field (inert unless populated)
    am_pm_deg_at_p1db: float | None = None

    @model_validator(mode="after")
    def _validate_array(self) -> Self:
        if self.n_channels > self.n_antennas:
            raise ValueError("ChannelArray requires n_channels <= n_antennas.")
        if self.channel_chains is not None and len(self.channel_chains) != self.n_channels:
            raise ValueError("ChannelArray channel_chains length must equal n_channels.")
        for name, vec in (
            ("per_channel_rf_delay_s", self.per_channel_rf_delay_s),
            ("per_channel_if1_delay_s", self.per_channel_if1_delay_s),
            ("per_channel_if2_delay_s", self.per_channel_if2_delay_s),
            ("per_channel_clock_skew_ps", self.per_channel_clock_skew_ps),
            ("per_channel_dsa_step_delta_db", self.per_channel_dsa_step_delta_db),
        ):
            if vec is not None and len(vec) != self.n_channels:
                raise ValueError(f"ChannelArray.{name} length ({len(vec)}) must equal n_channels ({self.n_channels}).")
        return self

    @property
    def is_time_multiplexed(self) -> bool:
        """True when M antenna elements are time-multiplexed into N < M channels."""
        return self.n_channels < self.n_antennas


LOBranch.model_rebuild()
LOTree.model_rebuild()
CalTree.model_rebuild()


# ---------------------------------------------------------------------------
# System Requirements, DomainSegment, Chain & Native Python List Helpers
# ---------------------------------------------------------------------------
class RequirementSpec(BaseModel):
    """Top-level receiver mission requirements (Phase 1 COMINT + Phase 2 nullable ELINT)."""

    name: str = "spec"
    f_min_hz: float = Field(gt=0.0)
    f_max_hz: float = Field(gt=0.0)
    rtbw_hz: float = Field(gt=0.0)
    rbw_hz: float = Field(gt=0.0)
    target_mds_dbm: float | None = None
    target_field_uv_m: float | None = Field(default=None, gt=0.0)
    ref_snr_db: float = 10.0
    sfdr3_db: float = Field(default=70.0, gt=0.0)
    sfdr2_db: float = Field(default=70.0, gt=0.0)
    fixed_spur_sfdr_db: float = Field(default=75.0, gt=0.0)
    min_mixer_spur_suppression_db: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda value: value is None,
    )
    mixer_spur_input_dbm: float | None = Field(
        default=None, allow_inf_nan=False, exclude_if=lambda value: value is None,
    )
    image_rejection_db: float = Field(default=70.0, ge=0.0)
    max_lpi_dbm: float = -90.0
    temp_min_c: float = -40.0
    temp_nom_c: float = 25.0
    temp_max_c: float = 85.0
    max_dc_power_w: float | None = Field(default=None, gt=0.0)
    # Nullable Phase 2 Pulsed-ELINT fields (inert in Phase 1)
    pulse_width_s: float | None = Field(default=None, gt=0.0)
    pd: float | None = Field(default=None, gt=0.0, lt=1.0)
    pfa: float | None = Field(default=None, gt=0.0, lt=1.0)
    n_pulses: int | None = Field(default=None, ge=1)
    target_elint_mds_dbm: float | None = None
    max_group_delay_ripple_ns: float | None = Field(default=None, gt=0.0)
    lpi_pcb_isolation_floor_db: float = Field(default=-55.0, le=0.0)

    @property
    def is_pulsed_elint(self) -> bool:
        """True when Pulsed-ELINT matched-filter parameters are populated."""
        return self.pulse_width_s is not None

    @model_validator(mode="after")
    def _validate_ranges(self) -> Self:
        if self.f_min_hz >= self.f_max_hz:
            raise ValueError("RequirementSpec requires f_min_hz < f_max_hz.")
        if not (self.temp_min_c <= self.temp_nom_c <= self.temp_max_c):
            raise ValueError("RequirementSpec requires temp_min_c <= temp_nom_c <= temp_max_c.")
        return self


class DomainSegment(BaseModel):
    """Single-frequency-domain contiguous sub-chain between frequency translations."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    stages: list[AnyRFNode]
    upstream_mixer_id: str | None = None


class Chain(BaseModel):
    """Ordered RF receiver chain enforcing unique node IDs across all stages."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "chain"
    stages: list[AnyRFNode] = Field(default_factory=list)
    antenna: Antenna | None = None
    adc: ADC | None = None
    rbw_hz: float = Field(default=1e3, gt=0.0)
    rtbw_hz: float = Field(default=20e6, gt=0.0)
    snr_min_db: float = 10.0

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> Self:
        seen: set[str] = set()

        def _visit(node: RFNode) -> None:
            if node.id in seen:
                raise ValueError(f"Duplicate node.id '{node.id}' in Chain '{self.name}'.")
            seen.add(node.id)
            if isinstance(node, SwitchedBank):
                for br in node.branches:
                    for sub in br.stages:
                        _visit(sub)

        for st in self.stages:
            _visit(st)
        if self.antenna is not None:
            _visit(self.antenna)
        if self.adc is not None:
            _visit(self.adc)
        return self

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Return a validated Chain copy, re-enforcing unique node IDs."""
        data: dict[str, Any] = {
            field_name: copy.deepcopy(getattr(self, field_name)) if deep else getattr(self, field_name)
            for field_name in type(self).model_fields
        }
        if update:
            data.update(update)
        return type(self).model_validate(data)

    def total_dc_power_w(self, *, include_regulator_loss: bool = False) -> float:
        """Sum active stage + antenna + ADC DC power using per-rail draws when populated."""
        total = sum(
            st.effective_dc_power_w(include_regulator_loss=include_regulator_loss)
            for st in self.stages
            if not st.bypassed
        )
        if self.antenna is not None:
            total += self.antenna.effective_dc_power_w(include_regulator_loss=include_regulator_loss)
        if self.adc is not None:
            total += self.adc.effective_dc_power_w(include_regulator_loss=include_regulator_loss)
        return float(total)


ChannelArray.model_rebuild()


def insert_stage(
    chain: Chain,
    before_id: str,
    new_stage: RFNode,
    *,
    after: bool = False,
) -> Chain:
    """Return a new Chain with ``new_stage`` inserted before (or after) ``before_id``."""
    idx = next((i for i, s in enumerate(chain.stages) if s.id == before_id), None)
    if idx is None:
        raise KeyError(f"Stage id '{before_id}' not found in Chain '{chain.name}'.")
    insert_at = idx + 1 if after else idx
    new_stages = [*chain.stages[:insert_at], new_stage, *chain.stages[insert_at:]]
    return chain.model_copy(update={"stages": new_stages})


def replace_stage(chain: Chain, node_id: str, new_stage: RFNode) -> Chain:
    """Return a new Chain with stage ``node_id`` replaced by ``new_stage``."""
    idx = next((i for i, s in enumerate(chain.stages) if s.id == node_id), None)
    if idx is None:
        raise KeyError(f"Stage id '{node_id}' not found in Chain '{chain.name}'.")
    new_stages = [*chain.stages[:idx], new_stage, *chain.stages[idx + 1 :]]
    return chain.model_copy(update={"stages": new_stages})


def bypass_stage(chain: Chain, node_id: str, bypassed: bool = True) -> Chain:
    """Return a new Chain with stage ``node_id`` marked bypassed (or un-bypassed)."""
    idx = next((i for i, s in enumerate(chain.stages) if s.id == node_id), None)
    if idx is None:
        raise KeyError(f"Stage id '{node_id}' not found in Chain '{chain.name}'.")
    updated = chain.stages[idx].model_copy(update={"bypassed": bypassed})
    new_stages = [*chain.stages[:idx], updated, *chain.stages[idx + 1 :]]
    return chain.model_copy(update={"stages": new_stages})


def replace_stage_preserving_id(chain: Chain, node_id: str, new_stage: RFNode) -> Chain:
    """Return a new Chain replacing stage ``node_id`` while preserving its logical stage ID."""
    preserved = new_stage if new_stage.id == node_id else new_stage.model_copy(update={"id": node_id})
    return replace_stage(chain, node_id, preserved)


def move_stage(chain: Chain, node_id: str, delta: int) -> Chain:
    """Return a new Chain with stage ``node_id`` shifted by ``delta`` positions."""
    stages = list(chain.stages)
    idx = next((i for i, s in enumerate(stages) if s.id == node_id), None)
    if idx is None:
        raise KeyError(f"Stage id '{node_id}' not found in Chain '{chain.name}'.")
    new_idx = idx + delta
    if not (0 <= new_idx < len(stages)):
        return chain
    stages[idx], stages[new_idx] = stages[new_idx], stages[idx]
    return chain.model_copy(update={"stages": stages})


def delete_stage(chain: Chain, node_id: str) -> Chain:
    """Return a new Chain with stage ``node_id`` removed."""
    if not any(s.id == node_id for s in chain.stages):
        raise KeyError(f"Stage id '{node_id}' not found in Chain '{chain.name}'.")
    return chain.model_copy(update={"stages": [s for s in chain.stages if s.id != node_id]})


def create_generic_stage(
    kind: str,
    stage_id: str,
    *,
    f_min_hz: float = 2.1e9,
    f_max_hz: float = 2.3e9,
    filter_topology: Literal["butterworth", "chebyshev", "bessel"] = "butterworth",
) -> RFNode:
    """Construct a generic estimated stage of ``kind`` for routine stage insertion/replacement."""
    norm = kind.strip().lower()
    if norm == "adc":
        raise ValueError("ADC is a terminal chain endpoint; use Chain.adc / create_generic_adc instead.")
    if norm == "lna":
        return GenericLNA(stage_id, gain_db=16.0, nf_db=1.8, iip3_dbm=14.0, p1db_dbm=2.0, dc_power_w=0.45)
    if norm == "filter":
        f_lo = max(1e5, 0.92 * float(f_min_hz))
        f_hi = max(f_lo + 1e6, 1.08 * float(f_max_hz))
        if filter_topology == "chebyshev":
            return ChebyshevFilter(stage_id, f_low_hz=f_lo, f_high_hz=f_hi, order=5, insertion_loss_db=1.5)
        if filter_topology == "bessel":
            return BesselFilter(stage_id, f_low_hz=f_lo, f_high_hz=f_hi, order=5, insertion_loss_db=1.5)
        return ButterworthFilter(stage_id, f_low_hz=f_lo, f_high_hz=f_hi, order=5, insertion_loss_db=1.5)
    if norm == "mixer":
        lo_hz = float(f_max_hz) + (0.7e9 if f_max_hz <= 6.0e9 else 6.0e9)
        return GenericMixer(
            stage_id,
            lo_freq_hz=lo_hz,
            lo_side="high",
            conversion_gain_db=-7.5,
            nf_db=8.0,
            nf_spec_type="ssb",
            r_irm_db=20.0,
            iip3_dbm=22.0,
            p1db_dbm=12.0,
        )
    if norm in ("dsa", "attenuator"):
        return GenericDSA(stage_id, attenuation_db=3.0, min_loss_db=0.5, step_db=0.5, iip3_dbm=52.0)
    if norm == "balun":
        return GenericBalun(stage_id, impedance_ratio_nz=2.0, insertion_loss_db=0.8)
    if norm == "limiter":
        return GenericLimiter(stage_id, insertion_loss_db=0.5, clamping_threshold_dbm=10.0)
    if norm == "switch":
        return GenericSwitch(stage_id, insertion_loss_db=0.6, isolation_db=50.0)
    if norm in ("cable", "transmission_line"):
        return CoaxCable(stage_id, length_m=1.0)
    if norm == "surge_arrestor":
        return SurgeArrestor(id=stage_id, name=stage_id, fidelity=Fidelity.ESTIMATED)
    if norm == "bias_tee":
        return BiasTee(id=stage_id, name=stage_id, fidelity=Fidelity.ESTIMATED)
    if norm == "switched_bank":
        f_lo = max(1e5, float(f_min_hz))
        f_hi = max(f_lo + 2.0e6, float(f_max_hz))
        f_mid = 0.5 * (f_lo + f_hi)
        return SwitchedBank(
            id=stage_id,
            name=f"Switched Bank ({stage_id})",
            fidelity=Fidelity.ESTIMATED,
            branches=[
                FilterBranch(
                    branch_id="b1",
                    f_low_hz=f_lo,
                    f_high_hz=f_mid,
                    stages=[ButterworthFilter(f"{stage_id}_b1_bpf", f_low_hz=f_lo, f_high_hz=f_mid, order=5, insertion_loss_db=1.5)],
                ),
                FilterBranch(
                    branch_id="b2",
                    f_low_hz=f_mid,
                    f_high_hz=f_hi,
                    stages=[ButterworthFilter(f"{stage_id}_b2_bpf", f_low_hz=f_mid, f_high_hz=f_hi, order=5, insertion_loss_db=1.5)],
                ),
            ],
        )
    if norm in ("placeholder", "opaque"):
        f_lo = max(1e5, 0.92 * float(f_min_hz))
        f_hi = max(f_lo + 1e6, 1.08 * float(f_max_hz))
        return Filter(
            id=stage_id,
            name=f"Placeholder ({stage_id})",
            fidelity=Fidelity.ESTIMATED,
            data_origin="estimated",
            filter_response="bandpass",
            topology="scalar",
            f_low_hz=f_lo,
            f_high_hz=f_hi,
            insertion_loss_db=1.0,
            param_provenance={
                "s_params": ParameterProvenance(
                    source="estimated",
                    origin="opaque_placeholder",
                    note="Opaque/unsupported assembly placeholder — requires full modeling or measurement evidence.",
                )
            },
        )
    raise ValueError(f"Unsupported generic stage kind: {kind!r}.")


def create_generic_adc(
    adc_id: str = "adc1",
    *,
    fs_hz: float = 3.0e9,
    f_adc_bw_hz: float | None = None,
    name: str = "Generic RF/IF ADC",
) -> ADC:
    """Construct a standard estimated terminal ADC endpoint."""
    bw = float(f_adc_bw_hz) if f_adc_bw_hz is not None else max(2.5e9, 1.5 * float(fs_hz))
    return ADC(
        id=adc_id,
        name=name,
        fidelity=Fidelity.ESTIMATED,
        fs_hz=float(fs_hz),
        p_fs_dbm=10.0,
        z_in_diff_ohm=100.0,
        nsd_dbfs_hz=-153.0,
        enob=10.5,
        f_adc_bw_hz=bw,
        sfdr_db=76.0,
        dc_power_w=2.5,
    )


# ---------------------------------------------------------------------------
# Parametric Component Factory (Fidelity.ESTIMATED)
# ---------------------------------------------------------------------------
def ButterworthFilter(
    id: str,
    *,
    f_low_hz: float | None = None,
    f_high_hz: float | None = None,
    order: int = 5,
    insertion_loss_db: float = 1.5,
    vswr: float = 1.3,
    stopband_floor_db: float = -55.0,
    reentry_center_hz: float | None = None,
    reentry_depth_db: float | None = None,
    t_phys_k: float | None = None,
    name: str = "",
) -> Filter:
    """Construct a parametric Butterworth filter with configurable stopband floor."""
    resp: Literal["lowpass", "highpass", "bandpass"]
    if f_low_hz is not None and f_high_hz is not None:
        resp = "bandpass"
    elif f_high_hz is not None:
        resp = "lowpass"
    else:
        resp = "highpass"
    return Filter(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        filter_response=resp,
        topology="butterworth",
        order=order,
        f_low_hz=f_low_hz,
        f_high_hz=f_high_hz,
        insertion_loss_db=insertion_loss_db,
        vswr=vswr,
        stopband_floor_db=stopband_floor_db,
        reentry_center_hz=reentry_center_hz,
        reentry_depth_db=reentry_depth_db,
        t_phys_k=t_phys_k,
    )


def ChebyshevFilter(
    id: str,
    *,
    f_low_hz: float | None = None,
    f_high_hz: float | None = None,
    order: int = 5,
    ripple_db: float = 0.1,
    insertion_loss_db: float = 1.5,
    vswr: float = 1.35,
    stopband_floor_db: float = -55.0,
    reentry_center_hz: float | None = None,
    reentry_depth_db: float | None = None,
    t_phys_k: float | None = None,
    name: str = "",
) -> Filter:
    """Construct a parametric Chebyshev Type-I filter with configurable stopband floor."""
    resp: Literal["lowpass", "highpass", "bandpass"]
    if f_low_hz is not None and f_high_hz is not None:
        resp = "bandpass"
    elif f_high_hz is not None:
        resp = "lowpass"
    else:
        resp = "highpass"
    return Filter(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        filter_response=resp,
        topology="chebyshev",
        order=order,
        ripple_db=ripple_db,
        f_low_hz=f_low_hz,
        f_high_hz=f_high_hz,
        insertion_loss_db=insertion_loss_db,
        vswr=vswr,
        stopband_floor_db=stopband_floor_db,
        reentry_center_hz=reentry_center_hz,
        reentry_depth_db=reentry_depth_db,
        t_phys_k=t_phys_k,
    )


def BesselFilter(
    id: str,
    *,
    f_low_hz: float | None = None,
    f_high_hz: float | None = None,
    order: int = 5,
    insertion_loss_db: float = 1.5,
    vswr: float = 1.25,
    stopband_floor_db: float = -55.0,
    reentry_center_hz: float | None = None,
    reentry_depth_db: float | None = None,
    t_phys_k: float | None = None,
    name: str = "",
) -> Filter:
    """Construct a parametric Bessel linear-phase filter with configurable stopband floor."""
    resp: Literal["lowpass", "highpass", "bandpass"]
    if f_low_hz is not None and f_high_hz is not None:
        resp = "bandpass"
    elif f_high_hz is not None:
        resp = "lowpass"
    else:
        resp = "highpass"
    return Filter(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        filter_response=resp,
        topology="bessel",
        order=order,
        f_low_hz=f_low_hz,
        f_high_hz=f_high_hz,
        insertion_loss_db=insertion_loss_db,
        vswr=vswr,
        stopband_floor_db=stopband_floor_db,
        reentry_center_hz=reentry_center_hz,
        reentry_depth_db=reentry_depth_db,
        t_phys_k=t_phys_k,
    )


def GenericLNA(
    id: str,
    *,
    gain_db: float = 18.0,
    nf_db: float = 1.5,
    iip3_dbm: float = 10.0,
    iip2_dbm: float = 40.0,
    p1db_dbm: float = 0.0,
    p_max_cw_dbm: float = 15.0,
    vswr_in: float = 1.3,
    vswr_out: float = 1.3,
    s12_db: float = -40.0,
    dc_power_w: float = 0.25,
    name: str = "",
) -> LNA:
    """Construct a parametric LNA / gain block."""
    return LNA(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        gain_db=gain_db,
        nf_db=nf_db,
        iip3_dbm=iip3_dbm,
        iip2_dbm=iip2_dbm,
        p1db_dbm=p1db_dbm,
        p_max_cw_dbm=p_max_cw_dbm,
        vswr_in=vswr_in,
        vswr_out=vswr_out,
        s12_db=s12_db,
        dc_power_w=dc_power_w,
    )


def GenericMixer(
    id: str,
    *,
    lo_freq_hz: float,
    conversion_gain_db: float = -7.0,
    nf_db: float = 7.5,
    nf_spec_type: Literal["ssb", "dsb"] = "ssb",
    lo_side: Literal["high", "low"] = "low",
    lo_mode: Literal["fixed_lo", "tuned_if"] = "fixed_lo",
    if_freq_hz: float | None = None,
    r_irm_db: float = 0.0,
    iip3_dbm: float = 20.0,
    iip2_dbm: float = 50.0,
    p1db_dbm: float = 10.0,
    is_passive: bool = True,
    vswr_rf: float = 1.3,
    vswr_if: float = 1.3,
    name: str = "",
) -> Mixer:
    """Construct a parametric frequency-translating mixer."""
    return Mixer(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        is_passive=is_passive,
        lo_freq_hz=lo_freq_hz,
        lo_mode=lo_mode,
        if_freq_hz=if_freq_hz,
        conversion_gain_db=conversion_gain_db,
        nf_db=nf_db,
        nf_spec_type=nf_spec_type,
        lo_side=lo_side,
        r_irm_db=r_irm_db,
        iip3_dbm=iip3_dbm,
        iip2_dbm=iip2_dbm,
        p1db_dbm=p1db_dbm,
        vswr_rf=vswr_rf,
        vswr_if=vswr_if,
    )


def GenericBalun(
    id: str,
    *,
    impedance_ratio_nz: float = 2.0,
    insertion_loss_db: float = 0.8,
    vswr: float = 1.2,
    amp_imbalance_db: float = 0.2,
    phase_imbalance_deg: float = 2.0,
    name: str = "",
) -> Balun:
    """Construct a parametric RF/IF impedance-transforming balun."""
    return Balun(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        impedance_ratio_nz=impedance_ratio_nz,
        insertion_loss_db=insertion_loss_db,
        vswr=vswr,
        amp_imbalance_db=amp_imbalance_db,
        phase_imbalance_deg=phase_imbalance_deg,
    )


def GenericDSA(
    id: str,
    *,
    attenuation_db: float = 0.0,
    min_loss_db: float = 0.8,
    step_db: float = 0.5,
    max_attenuation_db: float = 31.5,
    vswr: float = 1.2,
    iip3_dbm: float = 50.0,
    name: str = "",
) -> DSA:
    """Construct a parametric digital step attenuator."""
    return DSA(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        attenuation_db=attenuation_db,
        min_loss_db=min_loss_db,
        step_db=step_db,
        max_attenuation_db=max_attenuation_db,
        vswr=vswr,
        iip3_dbm=iip3_dbm,
    )


def GenericSwitch(
    id: str,
    *,
    insertion_loss_db: float = 0.6,
    isolation_db: float = 50.0,
    vswr: float = 1.2,
    iip3_dbm: float = 55.0,
    p_max_cw_dbm: float = 30.0,
    name: str = "",
) -> Switch:
    """Construct a parametric RF switch."""
    return Switch(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        insertion_loss_db=insertion_loss_db,
        isolation_db=isolation_db,
        vswr=vswr,
        iip3_dbm=iip3_dbm,
        p_max_cw_dbm=p_max_cw_dbm,
    )


def GenericLimiter(
    id: str,
    *,
    insertion_loss_db: float = 0.5,
    vswr: float = 1.2,
    clamping_threshold_dbm: float = 10.0,
    flat_leakage_dbm: float = 15.0,
    p_max_cw_dbm: float = 40.0,
    name: str = "",
) -> Limiter:
    """Construct a parametric PIN/Schottky limiter."""
    return Limiter(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        insertion_loss_db=insertion_loss_db,
        vswr=vswr,
        clamping_threshold_dbm=clamping_threshold_dbm,
        flat_leakage_dbm=flat_leakage_dbm,
        p_max_cw_dbm=p_max_cw_dbm,
    )


def GenericBiasTee(
    id: str,
    *,
    insertion_loss_db: float = 0.5,
    vswr: float = 1.25,
    f_low_cutoff_hz: float = 10e6,
    dc_resistance_ohm: float = 0.5,
    t_phys_k: float | None = None,
    name: str = "",
) -> BiasTee:
    """Construct a parametric wideband bias-tee."""
    return BiasTee(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        insertion_loss_db=insertion_loss_db,
        vswr=vswr,
        f_low_cutoff_hz=f_low_cutoff_hz,
        dc_resistance_ohm=dc_resistance_ohm,
        t_phys_k=t_phys_k,
    )


def GenericSurgeArrestor(
    id: str,
    *,
    insertion_loss_db: float = 0.2,
    vswr: float = 1.15,
    f_low_cutoff_hz: float = 1e6,
    t_phys_k: float | None = None,
    name: str = "",
) -> SurgeArrestor:
    """Construct a parametric coaxial surge arrestor."""
    return SurgeArrestor(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        insertion_loss_db=insertion_loss_db,
        vswr=vswr,
        f_low_cutoff_hz=f_low_cutoff_hz,
        t_phys_k=t_phys_k,
    )


def CoaxCable(
    id: str,
    *,
    length_m: float = 10.0,
    velocity_factor: float = 0.82,
    z0_line_ohm: float = 50.0,
    alpha_skin_db_per_m_sqrt_ghz: float = 0.25,
    alpha_diel_db_per_m_ghz: float = 0.05,
    dc_resistance_ohm_per_m: float = 0.02,
    phase_tempco_ppm_per_c: float = 0.0,
    t_phys_k: float | None = None,
    name: str = "",
) -> TransmissionLine:
    """Construct a parametric dispersive coaxial cable."""
    return TransmissionLine(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        length_m=length_m,
        velocity_factor=velocity_factor,
        z0_line_ohm=z0_line_ohm,
        alpha_skin_db_per_m_sqrt_ghz=alpha_skin_db_per_m_sqrt_ghz,
        alpha_diel_db_per_m_ghz=alpha_diel_db_per_m_ghz,
        dc_resistance_ohm_per_m=dc_resistance_ohm_per_m,
        phase_tempco_ppm_per_c=phase_tempco_ppm_per_c,
        t_phys_k=t_phys_k,
    )


def GenericSwitchedBank(
    id: str,
    branches: list[FilterBranch],
    *,
    switch_loss_db: float = 0.6,
    switch_vswr: float = 1.2,
    switch_isolation_db: float = 50.0,
    c_junc_f: float | None = None,
    recombine_adjacent: bool = False,
    name: str = "",
) -> SwitchedBank:
    """Construct a parametric switched sub-octave filter bank."""
    return SwitchedBank(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        branches=branches,
        switch_loss_db=switch_loss_db,
        switch_vswr=switch_vswr,
        switch_isolation_db=switch_isolation_db,
        c_junc_f=c_junc_f,
        recombine_adjacent=recombine_adjacent,
    )


def GenericMultiplier(
    id: str,
    *,
    factor: int = 2,
    conversion_loss_db: float = 10.0,
    subharmonic_rejection_dbc: float = 25.0,
    dc_power_w: float = 0.2,
    name: str = "",
) -> Multiplier:
    """Construct a parametric LO frequency multiplier (xN)."""
    return Multiplier(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        factor=factor,
        conversion_loss_db=conversion_loss_db,
        subharmonic_rejection_dbc=subharmonic_rejection_dbc,
        dc_power_w=dc_power_w,
    )


def GenericDivider(
    id: str,
    *,
    factor: int = 2,
    gain_db: float = 0.0,
    dc_power_w: float = 0.15,
    name: str = "",
) -> Divider:
    """Construct a parametric LO frequency divider (/N)."""
    return Divider(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        factor=factor,
        gain_db=gain_db,
        dc_power_w=dc_power_w,
    )


def GenericSplitter(
    id: str,
    *,
    n_ways: int = 4,
    excess_loss_db: float = 0.8,
    port_isolation_db: float = 22.0,
    phase_imbalance_deg: float = 1.0,
    amp_imbalance_db: float = 0.2,
    name: str = "",
) -> Splitter:
    """Construct a parametric N-way RF/LO power splitter."""
    return Splitter(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        n_ways=n_ways,
        excess_loss_db=excess_loss_db,
        port_isolation_db=port_isolation_db,
        phase_imbalance_deg=phase_imbalance_deg,
        amp_imbalance_db=amp_imbalance_db,
    )


def GenericCoupler(
    id: str,
    *,
    coupling_db: float = 20.0,
    thru_loss_db: float = 0.4,
    directivity_db: float = 20.0,
    vswr: float = 1.2,
    name: str = "",
) -> Coupler:
    """Construct a parametric directional calibration coupler."""
    return Coupler(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        coupling_db=coupling_db,
        thru_loss_db=thru_loss_db,
        directivity_db=directivity_db,
        vswr=vswr,
    )


def GenericLOBuffer(
    id: str,
    *,
    gain_db: float = 12.0,
    p_sat_dbm: float = 18.0,
    reverse_isolation_db: float = 35.0,
    dc_power_w: float = 0.25,
    name: str = "",
) -> LOBuffer:
    """Construct a parametric LO distribution buffer amplifier."""
    return LOBuffer(
        id=id,
        name=name or id,
        fidelity=Fidelity.ESTIMATED,
        gain_db=gain_db,
        p_sat_dbm=p_sat_dbm,
        reverse_isolation_db=reverse_isolation_db,
        dc_power_w=dc_power_w,
    )


def GenericLO(
    id: str,
    *,
    freq_hz: float = 1e9,
    power_dbm: float = 13.0,
    f_loop_hz: float = 100e3,
    fom_dbc_hz: float = -228.0,
    f_pfd_hz: float = 100e6,
    ref_floor_dbc_hz: float = -155.0,
    vco_pn_1mhz_dbc_hz: float = -125.0,
    vco_flicker_corner_hz: float = 100e3,
    broadband_floor_dbc_hz: float = -160.0,
    ping_pong_lo: bool = False,
    name: str = "",
) -> LO:
    """Construct a ParametricPLL-backed LO / clock synthesizer."""
    return LO(
        id=id,
        name=name or id,
        freq_hz=freq_hz,
        power_dbm=power_dbm,
        parametric_pll=ParametricPLL(
            f_loop_hz=f_loop_hz,
            fom_dbc_hz=fom_dbc_hz,
            f_pfd_hz=f_pfd_hz,
            ref_floor_dbc_hz=ref_floor_dbc_hz,
            vco_pn_1mhz_dbc_hz=vco_pn_1mhz_dbc_hz,
            vco_flicker_corner_hz=vco_flicker_corner_hz,
            broadband_floor_dbc_hz=broadband_floor_dbc_hz,
        ),
        ping_pong_lo=ping_pong_lo,
        pll_ref_hz=f_pfd_hz,
    )


def collect_required_check_points_hz(
    chain: Chain,
    f_min_hz: float,
    f_max_hz: float,
) -> np.ndarray:
    """Collect required in-band check points: edges, filter/bank transitions, and consumed table knots."""
    pts: list[float] = [float(f_min_hz), float(f_max_hz)]
    mixers_before: list[Mixer] = []

    def _map_stage_freq_to_rf(f_local: float) -> float | None:
        f_cur = float(f_local)
        for m in reversed(mixers_before):
            if m.lo_mode == "tuned_if":
                return None
            if m.mixing_mode == "diff":
                f_cur = m.lo_freq_hz + f_cur if m.lo_side == "low" else m.lo_freq_hz - f_cur
            else:
                f_cur = f_cur - m.lo_freq_hz
            if f_cur <= 0.0:
                return None
        return f_cur

    def _add_local(f_local: float) -> None:
        f_rf = _map_stage_freq_to_rf(f_local)
        if f_rf is not None and f_min_hz <= f_rf <= f_max_hz:
            pts.append(f_rf)

    def _visit(st: RFNode) -> None:
        if isinstance(st, Filter):
            if st.f_low_hz is not None:
                _add_local(st.f_low_hz)
            if st.f_high_hz is not None:
                _add_local(st.f_high_hz)
        elif isinstance(st, SwitchedBank):
            for f_c in st.crossover_frequencies_hz():
                _add_local(f_c)
            for br in st.branches:
                for sub in br.stages:
                    _visit(sub)
        if st.nf_vs_freq_hz:
            for f_k, _ in st.nf_vs_freq_hz:
                _add_local(f_k)
        if st.iip3_vs_freq_hz:
            for f_k, _ in st.iip3_vs_freq_hz:
                _add_local(f_k)

    for st in chain.stages:
        if st.bypassed:
            continue
        _visit(st)
        if isinstance(st, Mixer):
            mixers_before.append(st)

    return np.unique(np.round(np.asarray(pts, dtype=float), decimals=3))


def generate_adaptive_freq_grid(
    chain: Chain,
    f_min_hz: float,
    f_max_hz: float,
    *,
    base_points: int = 41,
    max_points: int = 401,
) -> np.ndarray:
    """Generate a compact 1D adaptive frequency grid (docs/SPEC.md §4.1).

    Refines around SwitchedBank crossovers, Filter band edges, consumed table knots,
    and long TransmissionLine standing-wave periods delta_f_sw = v_p / (2 * L).
    """
    if f_min_hz <= 0.0 or f_min_hz >= f_max_hz:
        raise ValueError("generate_adaptive_freq_grid requires 0 < f_min_hz < f_max_hz.")

    pts: list[float] = np.linspace(f_min_hz, f_max_hz, max(base_points, 3)).tolist()
    pts.extend(collect_required_check_points_hz(chain, f_min_hz, f_max_hz).tolist())

    def _add_edge_cluster(fc: float) -> None:
        if fc <= 0.0:
            return
        for frac in (0.95, 0.985, 0.995, 1.0, 1.005, 1.015, 1.05):
            f = fc * frac
            if f_min_hz <= f <= f_max_hz:
                pts.append(f)

    def _visit_stage(st: RFNode) -> None:
        if isinstance(st, Filter):
            if st.f_low_hz is not None:
                _add_edge_cluster(st.f_low_hz)
            if st.f_high_hz is not None:
                _add_edge_cluster(st.f_high_hz)
        elif isinstance(st, SwitchedBank):
            for f_c in st.crossover_frequencies_hz():
                _add_edge_cluster(f_c)
            for br in st.branches:
                for sub in br.stages:
                    _visit_stage(sub)
        elif isinstance(st, TransmissionLine) and st.length_m > 0.5:
            df_sw = (C_LIGHT * st.velocity_factor) / (2.0 * st.length_m)
            n_sw = min(int((f_max_hz - f_min_hz) / max(df_sw / 4.0, 1.0)), 60)
            if n_sw >= 4:
                pts.extend(np.linspace(f_min_hz, f_max_hz, n_sw + 2).tolist())

    for st in chain.stages:
        if not st.bypassed:
            _visit_stage(st)

    arr = np.unique(np.round(np.asarray(pts, dtype=float), decimals=3))
    arr = arr[(arr >= f_min_hz) & (arr <= f_max_hz)]
    if arr.size > max_points:
        req = collect_required_check_points_hz(chain, f_min_hz, f_max_hz)
        idx = np.linspace(0, arr.size - 1, max_points, dtype=int)
        arr = np.unique(np.concatenate([arr[np.unique(idx)], req]))
    return arr


class AGCState(BaseModel):
    """Single discrete AGC/DSA/LNA-bypass configuration."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    name: str = Field(min_length=1)
    dsa_attenuations_db: dict[str, float] = Field(default_factory=dict)
    bypassed_stage_ids: list[str] = Field(default_factory=list)

    @field_validator("dsa_attenuations_db")
    @classmethod
    def _validate_dsa_attenuations(cls, v: dict[str, float]) -> dict[str, float]:
        for sid, atten in v.items():
            if not math.isfinite(atten) or atten < 0.0:
                raise ValueError(
                    f"AGCState DSA attenuation for stage '{sid}' must be finite and >= 0.0 dB, got {atten}."
                )
        return v


def _resolve_state_s2p_paths(data: dict[str, Any], base_dir: Path) -> None:
    paths = data.get("state_s2p_paths")
    if paths is None and isinstance(data.get("state_s2p_map"), Mapping):
        # Older importer output stored basenames next to the primary Touchstone file.
        paths = data["state_s2p_map"]
        if data.get("s2p_path") is not None:
            primary = Path(data["s2p_path"])
            base_dir = (base_dir / primary).parent
    if isinstance(paths, Mapping):
        resolved = {}
        for state, value in paths.items():
            path = Path(str(value))
            resolved[str(state)] = path if path.is_absolute() else (base_dir / path).resolve()
        data["state_s2p_paths"] = resolved


def load_cots_yaml(yaml_path: Path) -> AnyRFNode:
    """Load and validate a COTS RFNode YAML file produced by tools/import_s2p.py."""
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in COTS YAML '{yaml_path}'.")
    data = dict(raw)
    if data.get("s2p_path") is not None:
        p = Path(str(data["s2p_path"]))
        if not p.is_absolute():
            p = (yaml_path.parent / p).resolve()
        data["s2p_path"] = p
    if data.get("s1p_path") is not None:
        p = Path(str(data["s1p_path"]))
        if not p.is_absolute():
            p = (yaml_path.parent / p).resolve()
        data["s1p_path"] = p
    _resolve_state_s2p_paths(data, yaml_path.parent)
    from pydantic import TypeAdapter

    return TypeAdapter(AnyRFNode).validate_python(data)
