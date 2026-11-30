"""Canonical evaluation identity, file artifact stamping, and cache fingerprinting.

Provides a single immutable EvaluationContext / EvaluationIdentity contract shared across:
- engine/cascade.py, engine/montecarlo.py, engine/budget.py, engine/cosite.py,
  engine/coherence.py, engine/compare.py
- render/report.py (strict precomputed-result validation & scenario labeling)
- ui/app.py (deterministic MC/Tornado cache invalidation on any edit, temp, or file change)

Zero NiceGUI imports.
"""

from __future__ import annotations

from enum import Enum
import hashlib
from importlib import metadata as importlib_metadata
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.models import (
    T_REF_C,
    BlockerProfile,
    Chain,
    ChannelArray,
    ConservatismConfig,
    RFNode,
    SwitchedBank,
)


class FileArtifactStamp(BaseModel):
    """Immutable content + metadata fingerprint for an external .s2p/.s1p/YAML/CSV artifact."""

    model_config = ConfigDict(frozen=True)

    path: str
    exists: bool = True
    size_bytes: int = 0
    mtime_ns: int = 0
    sha256: str = ""


def get_solver_version() -> str:
    """Return installed corede package version for result/replay provenance."""
    try:
        return importlib_metadata.version("corede")
    except importlib_metadata.PackageNotFoundError:
        return "0.1.0"


def get_solver_code_revision() -> str:
    """Fingerprint the installed engine implementation for decision replay."""
    version = get_solver_version()
    digest = hashlib.sha256(version.encode("utf-8"))
    for source in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(source.name.encode("utf-8"))
        digest.update(source.read_bytes())
    return f"{version}+{digest.hexdigest()[:12]}"


class EvaluationIdentity(BaseModel):
    """Immutable identity attached to solver outputs to guarantee cache/export consistency."""

    model_config = ConfigDict(frozen=True)

    kind: Literal[
        "cascade",
        "monte_carlo",
        "tornado",
        "rail_rollup",
        "cosite",
        "coherence",
        "evb_diff",
        "adc_headroom",
        "shared_evaluation",
    ]
    chain_name: str
    chain_digest: str
    freqs_digest: str
    core_fingerprint: str
    full_fingerprint: str
    rbw_hz: float
    rtbw_hz: float
    snr_min_db: float
    temp_corners_c: tuple[float, ...]
    linearity_mode: Literal["coherent", "incoherent"]
    conservatism_preset: str
    conservatism_digest: str
    p_avail_s_dbm: float | None = None
    scenario_label: str | None = None
    scenario_digest: str | None = None
    file_stamps: tuple[FileArtifactStamp, ...] = ()
    solver_version: str = Field(default_factory=get_solver_version)
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def short_id(self) -> str:
        """Compact 12-char hex identifier for core fingerprint."""
        return self.core_fingerprint[:12]

    @property
    def full_short_id(self) -> str:
        """Compact 12-char hex identifier for the full evaluation identity."""
        return self.full_fingerprint[:12]


def _canonicalize(obj: Any) -> Any:
    """Convert Pydantic, numpy, Path, complex, and Enum objects into deterministic JSON primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if np.isnan(obj):
            return "__NaN__"
        if np.isposinf(obj):
            return "__+Inf__"
        if np.isneginf(obj):
            return "__-Inf__"
        return float(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, complex):
        return {"__complex__": [_canonicalize(float(obj.real)), _canonicalize(float(obj.imag))]}
    if isinstance(obj, Path):
        return str(obj.resolve()) if obj.exists() else str(obj)
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": {
                "dtype": str(obj.dtype),
                "shape": list(obj.shape),
                "sha256": hashlib.sha256(np.ascontiguousarray(obj).tobytes()).hexdigest(),
            }
        }
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return _canonicalize(obj.item())
    if isinstance(obj, np.complexfloating):
        return _canonicalize(complex(obj))
    if hasattr(obj, "model_dump"):
        return _canonicalize(obj.model_dump(mode="python"))
    if isinstance(obj, dict):
        return {str(k): _canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonicalize(x) for x in obj]
    return repr(obj)


def canonical_digest(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest of any nested Python/Pydantic/NumPy structure."""
    raw = json.dumps(_canonicalize(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_file_stamp(path: Path | str) -> FileArtifactStamp:
    """Compute a content + mtime stamp for an external artifact file."""
    p = Path(path)
    try:
        resolved = p.resolve()
        st = resolved.stat()
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
        return FileArtifactStamp(
            path=str(resolved),
            exists=True,
            size_bytes=int(st.st_size),
            mtime_ns=int(st.st_mtime_ns),
            sha256=digest,
        )
    except OSError:
        return FileArtifactStamp(path=str(p), exists=False)


def _iter_chain_nodes(chain: Chain) -> list[RFNode]:
    nodes: list[RFNode] = []

    def _visit(node: RFNode) -> None:
        nodes.append(node)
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
    return nodes


def collect_chain_file_stamps(chain: Chain) -> tuple[FileArtifactStamp, ...]:
    """Collect sorted, deduplicated file stamps for every external artifact referenced by ``chain``."""
    paths: set[str] = set()
    for node in _iter_chain_nodes(chain):
        for attr in ("s2p_path", "s1p_path", "evb_deembedded_thru", "evb_source_path"):
            val = getattr(node, attr, None)
            if val is not None:
                paths.add(str(Path(val)))
        state_map = getattr(node, "state_s2p_paths", None)
        if isinstance(state_map, dict):
            for p_val in state_map.values():
                if p_val is not None:
                    paths.add(str(Path(p_val)))
    stamps = [compute_file_stamp(p) for p in sorted(paths)]
    stamps.sort(key=lambda s: s.path)
    return tuple(stamps)


def resolve_eval_temp_corners(
    temp_c: float | None = None,
    conservatism: ConservatismConfig | None = None,
    temp_corners: tuple[float, ...] | None = None,
) -> tuple[float, ...]:
    """Resolve the effective temperature corner(s) evaluated by cascade / MC / Tornado."""
    if temp_corners is not None:
        return tuple(float(t) for t in temp_corners)
    if temp_c is not None:
        return (float(temp_c),)
    if conservatism is not None:
        if conservatism.temp_corner == "min":
            return (float(conservatism.temp_min_c),)
        if conservatism.temp_corner == "max":
            return (float(conservatism.temp_max_c),)
        if conservatism.temp_corner == "worst":
            return (
                float(conservatism.temp_min_c),
                float(conservatism.temp_nom_c),
                float(conservatism.temp_max_c),
            )
        return (float(conservatism.temp_nom_c),)
    return (float(T_REF_C),)


def resolve_eval_linearity_mode(
    linearity_mode: Literal["coherent", "incoherent"] | None = None,
    conservatism: ConservatismConfig | None = None,
) -> Literal["coherent", "incoherent"]:
    """Resolve the effective linearity summation mode with unambiguous conservatism precedence."""
    if conservatism is not None:
        return conservatism.linearity_mode
    if linearity_mode is not None:
        return linearity_mode
    return "coherent"


def _normalized_conservatism_payload(
    conservatism: ConservatismConfig | None,
    eff_lin_mode: Literal["coherent", "incoherent"],
    eff_temps: tuple[float, ...],
) -> tuple[str, dict[str, Any]]:
    """Build a normalized conservatism dictionary capturing all physics-affecting knobs."""
    if conservatism is None:
        return (
            "default",
            {
                "linearity_mode": eff_lin_mode,
                "temp_corners_c": list(eff_temps),
                "pcb_isolation_floor_db": -200.0,
                "active_mismatch_nf_penalty_db": 0.0,
                "worst_case_vswr_phase": False,
                "filter_stopband_floor_db": None,
                "sigma_multiplier": 1.0,
            },
        )
    return (
        conservatism.preset_name,
        {
            "linearity_mode": eff_lin_mode,
            "temp_corners_c": list(eff_temps),
            "pcb_isolation_floor_db": float(conservatism.pcb_isolation_floor_db),
            "active_mismatch_nf_penalty_db": float(conservatism.active_mismatch_nf_penalty_db),
            "worst_case_vswr_phase": bool(conservatism.worst_case_vswr_phase),
            "filter_stopband_floor_db": conservatism.filter_stopband_floor_db,
            "sigma_multiplier": float(conservatism.sigma_multiplier),
        },
    )


def _strip_v1_default_mixer_fields(node_dict: dict[str, Any]) -> None:
    """Omit M2 default Mixer fields so v1 fixed_lo chains keep bit-identical digests."""
    if node_dict.get("kind") == "mixer":
        if node_dict.get("lo_mode", "fixed_lo") == "fixed_lo" and node_dict.get("if_freq_hz") is None:
            node_dict.pop("lo_mode", None)
            node_dict.pop("if_freq_hz", None)


def normalize_v1_chain_dump(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize a Chain.model_dump(mode='python') dict for v1 hash-lock compatibility."""

    def _walk(node_dict: dict[str, Any] | None) -> None:
        if not isinstance(node_dict, dict):
            return
        _strip_v1_default_mixer_fields(node_dict)
        branches = node_dict.get("branches")
        if isinstance(branches, list):
            for br in branches:
                if isinstance(br, dict) and isinstance(br.get("stages"), list):
                    for sub in br["stages"]:
                        _walk(sub)

    _walk(data.get("antenna"))
    for st in data.get("stages", []):
        _walk(st)
    _walk(data.get("adc"))
    return data


def _location_independent_chain_payload(
    chain: Chain,
    stamps_by_raw_path: dict[str, FileArtifactStamp],
) -> dict[str, Any]:
    """Build a canonical chain payload where artifact paths are replaced by content SHA-256 tokens."""
    data = chain.model_dump(mode="python")

    def _token_for(raw_val: Any) -> str | None:
        if raw_val is None:
            return None
        key = str(Path(raw_val))
        st = stamps_by_raw_path.get(key)
        if st is not None and st.exists and st.sha256:
            return f"sha256:{st.sha256}"
        return f"missing:{key}"

    def _scrub_node(node_dict: dict[str, Any] | None) -> None:
        if not isinstance(node_dict, dict):
            return
        _strip_v1_default_mixer_fields(node_dict)
        for attr in ("s2p_path", "s1p_path", "evb_deembedded_thru", "evb_source_path"):
            if attr in node_dict and node_dict[attr] is not None:
                node_dict[attr] = _token_for(node_dict[attr])
        smap = node_dict.get("state_s2p_paths")
        if isinstance(smap, dict):
            node_dict["state_s2p_paths"] = {str(k): _token_for(v) for k, v in sorted(smap.items())}
        branches = node_dict.get("branches")
        if isinstance(branches, list):
            for br in branches:
                if isinstance(br, dict) and isinstance(br.get("stages"), list):
                    for sub in br["stages"]:
                        _scrub_node(sub)

    _scrub_node(data.get("antenna"))
    for st in data.get("stages", []):
        _scrub_node(st)
    _scrub_node(data.get("adc"))
    return data


def build_chain_digest(chain: Chain) -> tuple[str, tuple[FileArtifactStamp, ...]]:
    """Compute location-independent SHA-256 digest of ``chain`` bound to artifact content hashes."""
    stamps = collect_chain_file_stamps(chain)
    stamps_by_raw: dict[str, FileArtifactStamp] = {}
    for node in _iter_chain_nodes(chain):
        for attr in ("s2p_path", "s1p_path", "evb_deembedded_thru", "evb_source_path"):
            val = getattr(node, attr, None)
            if val is not None:
                raw_k = str(Path(val))
                if raw_k not in stamps_by_raw:
                    stamps_by_raw[raw_k] = compute_file_stamp(raw_k)
        state_map = getattr(node, "state_s2p_paths", None)
        if isinstance(state_map, dict):
            for p_val in state_map.values():
                if p_val is not None:
                    raw_k = str(Path(p_val))
                    if raw_k not in stamps_by_raw:
                        stamps_by_raw[raw_k] = compute_file_stamp(raw_k)

    payload = _location_independent_chain_payload(chain, stamps_by_raw)
    digest = canonical_digest({"chain": payload})
    return digest, stamps


def build_freqs_digest(freqs_hz: np.ndarray) -> str:
    """Compute canonical SHA-256 digest of a 1D float64 frequency vector."""
    arr = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64))
    return hashlib.sha256(f"{arr.shape}:".encode("utf-8") + arr.tobytes()).hexdigest()


def build_evaluation_identity(
    *,
    kind: Literal[
        "cascade",
        "monte_carlo",
        "tornado",
        "rail_rollup",
        "cosite",
        "coherence",
        "evb_diff",
        "adc_headroom",
        "shared_evaluation",
    ],
    chain: Chain,
    freqs_hz: np.ndarray | None = None,
    temp_c: float | None = None,
    temp_corners: tuple[float, ...] | None = None,
    linearity_mode: Literal["coherent", "incoherent"] | None = None,
    conservatism: ConservatismConfig | None = None,
    p_avail_s_dbm: float | None = None,
    scenario_label: str | None = None,
    scenario_payload: Any = None,
    extra: dict[str, Any] | None = None,
) -> EvaluationIdentity:
    """Construct a canonical immutable EvaluationIdentity for any solver result."""
    chain_digest, stamps = build_chain_digest(chain)
    freqs_digest = build_freqs_digest(freqs_hz) if freqs_hz is not None else "no_freqs"
    eff_temps = resolve_eval_temp_corners(temp_c=temp_c, conservatism=conservatism, temp_corners=temp_corners)
    eff_lin = resolve_eval_linearity_mode(linearity_mode=linearity_mode, conservatism=conservatism)
    preset_name, cons_payload = _normalized_conservatism_payload(conservatism, eff_lin, eff_temps)
    cons_digest = canonical_digest(cons_payload)

    core_fp = canonical_digest(
        {
            "chain_digest": chain_digest,
            "freqs_digest": freqs_digest,
            "rbw_hz": float(chain.rbw_hz),
            "rtbw_hz": float(chain.rtbw_hz),
            "snr_min_db": float(chain.snr_min_db),
            "temp_corners_c": list(eff_temps),
            "linearity_mode": eff_lin,
            "conservatism_digest": cons_digest,
        }
    )
    scen_digest = canonical_digest(scenario_payload) if scenario_payload is not None else None
    extra_norm = dict(extra) if extra else {}
    full_fp = canonical_digest(
        {
            "kind": kind,
            "core_fingerprint": core_fp,
            "p_avail_s_dbm": float(p_avail_s_dbm) if p_avail_s_dbm is not None else None,
            "scenario_digest": scen_digest,
            "extra": extra_norm,
        }
    )

    return EvaluationIdentity(
        kind=kind,
        chain_name=chain.name,
        chain_digest=chain_digest,
        freqs_digest=freqs_digest,
        core_fingerprint=core_fp,
        full_fingerprint=full_fp,
        rbw_hz=float(chain.rbw_hz),
        rtbw_hz=float(chain.rtbw_hz),
        snr_min_db=float(chain.snr_min_db),
        temp_corners_c=eff_temps,
        linearity_mode=eff_lin,
        conservatism_preset=preset_name,
        conservatism_digest=cons_digest,
        p_avail_s_dbm=float(p_avail_s_dbm) if p_avail_s_dbm is not None else None,
        scenario_label=scenario_label,
        scenario_digest=scen_digest,
        file_stamps=stamps,
        extra=extra_norm,
    )


def build_cosite_scenario_payload(profile: BlockerProfile) -> dict[str, Any]:
    """Canonical scenario payload for Co-Site EW evaluations."""
    return {"blocker_profile": profile.model_dump(mode="python")}


def build_coherence_scenario_payload(
    array: ChannelArray,
    *,
    signal_power_dbm: float,
    blocker_power_dbm: float | None,
    field_strength_uv_m: float | None = None,
) -> dict[str, Any]:
    """Canonical scenario payload capturing all inputs consumed by Multi-Channel Coherence."""
    return {
        "array_id": array.id,
        "n_antennas": array.n_antennas,
        "n_channels": array.n_channels,
        "mux_reference_channel": array.mux_reference_channel,
        "baseline_m": array.baseline_m,
        "baseline_over_lambda": array.baseline_over_lambda,
        "array_geometry": array.array_geometry,
        "agc_mode": array.agc_mode,
        "rf_switch_matrix_iso_db": array.rf_switch_matrix_iso_db,
        "channel_amplitude_disparity_db": array.channel_amplitude_disparity_db,
        "per_channel_rf_delay_s": array.per_channel_rf_delay_s,
        "per_channel_if1_delay_s": array.per_channel_if1_delay_s,
        "per_channel_if2_delay_s": array.per_channel_if2_delay_s,
        "per_channel_clock_skew_ps": array.per_channel_clock_skew_ps,
        "clock_skew_tempco_ps_per_c": array.clock_skew_tempco_ps_per_c,
        "per_channel_dsa_step_delta_db": array.per_channel_dsa_step_delta_db,
        "dwell_time_s": array.dwell_time_s,
        "mux_switch_time_s": array.mux_switch_time_s,
        "target_doppler_hz": array.target_doppler_hz,
        "emitter_pn_dbc_hz": array.emitter_pn_dbc_hz,
        "aoa_boresight_deg": array.aoa_boresight_deg,
        "tdoa_clock_sync_ns": array.tdoa_clock_sync_ns,
        "tdoa_signal_bw_hz": array.tdoa_signal_bw_hz,
        "am_pm_deg_at_p1db": array.am_pm_deg_at_p1db,
        "cal_tree": array.cal_tree.model_dump(mode="python") if array.cal_tree is not None else None,
        "lo1_tree": array.lo1_tree.model_dump(mode="python") if array.lo1_tree is not None else None,
        "lo2_tree": array.lo2_tree.model_dump(mode="python") if array.lo2_tree is not None else None,
        "adc_clk_tree": array.adc_clk_tree.model_dump(mode="python") if array.adc_clk_tree is not None else None,
        "signal_power_dbm": float(signal_power_dbm),
        "field_strength_uv_m": None if field_strength_uv_m is None else float(field_strength_uv_m),
        "blocker_power_dbm": None if blocker_power_dbm is None else float(blocker_power_dbm),
    }
