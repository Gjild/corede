"""Layered COTS + EVB hardware overlay loader, thru de-embedding, and YAML snapshots.

Implements SPEC_v10 Section 3.7 (Phase 4):
- Layered `load_part(base_yaml, overlay=None, *, deembed_thru_s2p=None)` and
  `apply_evb_overlays(chain, overlays)` upgrading stage fidelity monotonically
  (`ESTIMATED -> DATASHEET -> SPARAM -> EVB_MEASURED`) without touching topology code.
- State-mapped `.s2p` dictionaries (`state_s2p_paths`) and 1D/2D SA/NFA CSV ingestion
  (`nf_vs_freq_csv`, `iip3_vs_freq_csv`, `sfdr_vs_freq_power_csv`).
- Symmetric 2x-thru fixture de-embedding via `scipy.linalg.sqrtm` + `skrf.Network.inv`
  (no manual transfer-matrix inversion).
- Unidirectional YAML tuning snapshots (`export_tuning_snapshot_yaml`,
  `apply_tuning_snapshot_yaml`) honoring the `.s2p` `gain_delta_db` contract and
  emitting `SNAPSHOT_ORPHAN_STAGE_ID` on missing stages.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import skrf
import yaml
from pydantic import TypeAdapter
from scipy import linalg as scipy_linalg

from engine.models import (
    AnyRFNode,
    AuditWarning,
    Chain,
    Fidelity,
    InlineSParams,
    WarningSeverity,
)

FIDELITY_RANK: dict[Fidelity, int] = {
    Fidelity.ESTIMATED: 0,
    Fidelity.DATASHEET: 1,
    Fidelity.SPARAM: 2,
    Fidelity.EVB_MEASURED: 3,
}

# Tunable snapshot fields applied safely (filtered for .s2p-backed stages)
_TUNABLE_FIELDS: tuple[str, ...] = (
    "gain_db",
    "gain_delta_db",
    "insertion_loss_db",
    "conversion_gain_db",
    "attenuation_db",
    "bypassed",
    "nf_db",
    "iip3_dbm",
    "iip2_dbm",
    "p1db_dbm",
    "lo_freq_hz",
    "f_low_hz",
    "f_high_hz",
    "r_irm_db",
)
_SPARAM_PROTECTED_FIELDS = frozenset({"gain_db", "insertion_loss_db", "conversion_gain_db"})


def _resolve_rel_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(str(raw))
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return p


def _freq_unit_multiplier(header_cell: str) -> float:
    h = header_cell.strip().lower()
    if "ghz" in h:
        return 1e9
    if "mhz" in h:
        return 1e6
    if "khz" in h:
        return 1e3
    return 1.0


def load_1d_freq_csv(csv_path: Path) -> list[tuple[float, float]]:
    """Parse a 2-column SA/NFA frequency CSV into sorted ``(freq_hz, value)`` tuples."""
    rows: list[tuple[float, float]] = []
    mult = 1.0
    first_row = True
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for raw_row in reader:
            cells = [c.strip() for c in raw_row if c.strip()]
            if not cells or cells[0].startswith("#"):
                continue
            if first_row:
                first_row = False
                try:
                    f0 = float(cells[0])
                    v0 = float(cells[1])
                    rows.append((f0, v0))
                except ValueError:
                    mult = _freq_unit_multiplier(cells[0])
                continue
            rows.append((float(cells[0]) * mult, float(cells[1])))
    rows.sort(key=lambda pair: pair[0])
    return rows


def load_2d_sfdr_csv(csv_path: Path) -> list[tuple[float, float, float]]:
    """Parse a 3-column SA SFDR CSV into sorted ``(freq_hz, pin_dbm, sfdr_db)`` tuples."""
    rows: list[tuple[float, float, float]] = []
    mult = 1.0
    first_row = True
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        for raw_row in reader:
            cells = [c.strip() for c in raw_row if c.strip()]
            if not cells or cells[0].startswith("#"):
                continue
            if first_row:
                first_row = False
                try:
                    rows.append((float(cells[0]), float(cells[1]), float(cells[2])))
                except ValueError:
                    mult = _freq_unit_multiplier(cells[0])
                continue
            rows.append((float(cells[0]) * mult, float(cells[1]), float(cells[2])))
    rows.sort(key=lambda tup: (tup[0], tup[1]))
    return rows


def deembed_2x_thru(
    dut_source: Path | str | skrf.Network | InlineSParams,
    thru_s2p: Path | str | skrf.Network,
) -> InlineSParams:
    """De-embed a symmetric 2x-thru EVB fixture from measured 2-port DUT S-parameters.

    Computes the symmetric half-fixture ABCD matrix via ``scipy.linalg.sqrtm(thru.a[k])``
    and applies ``skrf.Network.inv`` cascading without raw matrix inversion.
    """
    if isinstance(dut_source, InlineSParams):
        net_dut = skrf.Network(
            frequency=skrf.Frequency.from_f(dut_source.freqs_hz, unit="Hz"),
            s=np.asarray(dut_source.s, dtype=np.complex128),
            z0=dut_source.z0_ohm,
        )
    elif isinstance(dut_source, skrf.Network):
        net_dut = dut_source
    else:
        net_dut = skrf.Network(str(Path(dut_source).resolve()))

    net_thru = (
        thru_s2p
        if isinstance(thru_s2p, skrf.Network)
        else skrf.Network(str(Path(thru_s2p).resolve()))
    )

    if float(np.real(net_thru.z0[0, 0])) != float(np.real(net_dut.z0[0, 0])):
        net_thru = net_thru.copy()
        net_thru.renormalize(float(np.real(net_dut.z0[0, 0])))

    if net_thru.f.size != net_dut.f.size or not np.allclose(net_thru.f, net_dut.f, rtol=1e-9, atol=1e-3):
        net_thru = net_thru.interpolate(net_dut.frequency)

    a_thru = np.asarray(net_thru.a, dtype=np.complex128)
    a_half = np.empty_like(a_thru)
    for k in range(a_thru.shape[0]):
        root = np.asarray(scipy_linalg.sqrtm(a_thru[k]), dtype=np.complex128)
        # Ensure reciprocal determinant branch (+1 rather than -1 if eigenvalues split signs)
        if np.real(root[0, 0] * root[1, 1] - root[0, 1] * root[1, 0]) < 0.0:
            eigvals, eigvecs = scipy_linalg.eig(a_thru[k])
            root_eigs = np.sqrt(eigvals)
            if np.real(root_eigs[0] * root_eigs[1]) < 0.0:
                root_eigs[1] = -root_eigs[1]
            root = eigvecs @ np.diag(root_eigs) @ scipy_linalg.solve(eigvecs, np.eye(2))
        a_half[k] = root

    net_half = skrf.Network(frequency=net_dut.frequency, a=a_half, z0=float(np.real(net_dut.z0[0, 0])))
    net_half_inv = net_half.inv
    net_deembedded = net_half_inv ** net_dut ** net_half_inv

    return InlineSParams(
        freqs_hz=np.asarray(net_deembedded.f, dtype=float),
        s=np.asarray(net_deembedded.s, dtype=np.complex128),
        z0_ohm=float(np.real(net_dut.z0[0, 0])),
    )


def _resolve_layer_paths(raw: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve relative file paths inside a YAML part/overlay dictionary."""
    out = dict(raw)
    for key in ("s2p_path", "s1p_path", "nf_vs_freq_csv", "iip3_vs_freq_csv", "sfdr_vs_freq_power_csv", "deembed_thru_s2p", "evb_deembedded_thru"):
        if out.get(key) is not None:
            out[key] = _resolve_rel_path(out[key], base_dir)
    if isinstance(out.get("state_s2p_paths"), Mapping):
        out["state_s2p_paths"] = {
            str(k): _resolve_rel_path(v, base_dir)
            for k, v in out["state_s2p_paths"].items()
        }
    return out


def _ingest_overlay_artifacts(data: dict[str, Any], *, explicit_thru: Path | str | None = None) -> dict[str, Any]:
    """Consume CSV & thru-deembed fields and attach validated RFNode attributes."""
    out = dict(data)
    if out.get("nf_vs_freq_csv") is not None:
        csv_p = Path(out.pop("nf_vs_freq_csv"))
        out["nf_vs_freq_hz"] = load_1d_freq_csv(csv_p)
    else:
        out.pop("nf_vs_freq_csv", None)

    if out.get("iip3_vs_freq_csv") is not None:
        csv_p = Path(out.pop("iip3_vs_freq_csv"))
        out["iip3_vs_freq_hz"] = load_1d_freq_csv(csv_p)
    else:
        out.pop("iip3_vs_freq_csv", None)

    if out.get("sfdr_vs_freq_power_csv") is not None:
        csv_p = Path(out.pop("sfdr_vs_freq_power_csv"))
        out["sfdr_vs_freq_power"] = load_2d_sfdr_csv(csv_p)
    else:
        out.pop("sfdr_vs_freq_power_csv", None)

    thru_val = explicit_thru if explicit_thru is not None else out.pop("deembed_thru_s2p", None)
    out.pop("deembed_thru_s2p", None)
    if thru_val is not None:
        thru_p = Path(str(thru_val)).resolve()
        out["evb_deembedded_thru"] = thru_p
        if out.get("s_params") is not None:
            out["s_params"] = deembed_2x_thru(out["s_params"], thru_p)
        elif out.get("s2p_path") is not None:
            out["s_params"] = deembed_2x_thru(Path(out["s2p_path"]), thru_p)
    return out


def _monotonic_fidelity(base_val: Fidelity | str | None, overlay_val: Fidelity | str | None, *, has_evb_data: bool) -> Fidelity:
    f_base = Fidelity(base_val) if base_val is not None else Fidelity.ESTIMATED
    if overlay_val is not None:
        f_ov = Fidelity(overlay_val)
    elif has_evb_data:
        f_ov = Fidelity.EVB_MEASURED
    else:
        f_ov = f_base
    return f_ov if FIDELITY_RANK[f_ov] >= FIDELITY_RANK[f_base] else f_base


def load_part(
    base_yaml: Path | str,
    overlay: Path | str | None = None,
    *,
    deembed_thru_s2p: Path | str | None = None,
) -> AnyRFNode:
    """Load a COTS YAML part and optionally merge an EVB characterization overlay.

    Enforces monotonic fidelity upgrade (``ESTIMATED -> DATASHEET -> SPARAM -> EVB_MEASURED``),
    loads 1D/2D SA/NFA CSV tables, preserves state-mapped ``.s2p`` dictionaries, and
    optionally runs symmetric 2x-thru fixture de-embedding.
    """
    base_path = Path(base_yaml).resolve()
    raw_base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(raw_base, dict):
        raise ValueError(f"Expected YAML mapping in '{base_path}'.")
    merged = _resolve_layer_paths(raw_base, base_path.parent)
    base_fid = merged.get("fidelity", Fidelity.ESTIMATED)

    ov_fid = None
    has_evb_data = False
    if overlay is not None:
        ov_path = Path(overlay).resolve()
        raw_ov = yaml.safe_load(ov_path.read_text(encoding="utf-8"))
        if not isinstance(raw_ov, dict):
            raise ValueError(f"Expected YAML mapping in EVB overlay '{ov_path}'.")
        ov_resolved = _resolve_layer_paths(raw_ov, ov_path.parent)
        ov_fid = ov_resolved.get("fidelity")
        has_evb_data = any(
            ov_resolved.get(k) is not None
            for k in (
                "s2p_path",
                "state_s2p_paths",
                "nf_vs_freq_csv",
                "iip3_vs_freq_csv",
                "sfdr_vs_freq_power_csv",
                "nf_vs_freq_hz",
                "iip3_vs_freq_hz",
                "sfdr_vs_freq_power",
                "deembed_thru_s2p",
            )
        )
        # Merge nested state_s2p_paths cleanly rather than losing base states
        if isinstance(merged.get("state_s2p_paths"), dict) and isinstance(ov_resolved.get("state_s2p_paths"), dict):
            combined_states = {**merged["state_s2p_paths"], **ov_resolved["state_s2p_paths"]}
            ov_resolved["state_s2p_paths"] = combined_states
        # Clear inline s_params if overlay provides a fresh measured s2p_path
        if ov_resolved.get("s2p_path") is not None and "s_params" not in ov_resolved:
            merged.pop("s_params", None)
        merged.update(ov_resolved)
        merged["evb_source_path"] = ov_path

    if deembed_thru_s2p is not None:
        has_evb_data = True
    merged["fidelity"] = _monotonic_fidelity(base_fid, ov_fid, has_evb_data=has_evb_data)
    merged = _ingest_overlay_artifacts(merged, explicit_thru=deembed_thru_s2p)
    return TypeAdapter(AnyRFNode).validate_python(merged)


def _apply_overlay_to_node(
    node: AnyRFNode,
    overlay_spec: Path | str | Mapping[str, Any],
    *,
    deembed_thru_s2p: Path | str | None = None,
) -> AnyRFNode:
    """Apply a file-backed or dict EVB overlay to an existing RFNode."""
    base_data = node.model_dump()
    base_fid = node.fidelity
    ov_path: Path | None = None

    if isinstance(overlay_spec, Mapping):
        ov_resolved = dict(overlay_spec)
    else:
        ov_path = Path(overlay_spec).resolve()
        raw_ov = yaml.safe_load(ov_path.read_text(encoding="utf-8"))
        if not isinstance(raw_ov, dict):
            raise ValueError(f"Expected YAML mapping in overlay '{ov_path}'.")
        ov_resolved = _resolve_layer_paths(raw_ov, ov_path.parent)

    ov_fid = ov_resolved.get("fidelity")
    has_evb_data = (ov_path is not None) or any(
        ov_resolved.get(k) is not None
        for k in (
            "s2p_path",
            "state_s2p_paths",
            "nf_vs_freq_csv",
            "iip3_vs_freq_csv",
            "sfdr_vs_freq_power_csv",
            "nf_vs_freq_hz",
            "iip3_vs_freq_hz",
            "sfdr_vs_freq_power",
            "deembed_thru_s2p",
        )
    )
    if isinstance(base_data.get("state_s2p_paths"), dict) and isinstance(ov_resolved.get("state_s2p_paths"), dict):
        ov_resolved["state_s2p_paths"] = {**base_data["state_s2p_paths"], **ov_resolved["state_s2p_paths"]}
    if ov_resolved.get("s2p_path") is not None and "s_params" not in ov_resolved:
        base_data["s_params"] = None

    # Do not accidentally overwrite node.id unless overlay didn't provide a mismatching ID; preserve stage topology ID
    ov_resolved.pop("id", None)
    base_data.update(ov_resolved)
    if ov_path is not None:
        base_data["evb_source_path"] = ov_path
    if deembed_thru_s2p is not None:
        has_evb_data = True
    base_data["fidelity"] = _monotonic_fidelity(base_fid, ov_fid, has_evb_data=has_evb_data)
    base_data = _ingest_overlay_artifacts(base_data, explicit_thru=deembed_thru_s2p)
    return TypeAdapter(AnyRFNode).validate_python(base_data)


def apply_evb_overlays(
    chain: Chain,
    overlays: Mapping[str, Path | str | Mapping[str, Any]],
    *,
    deembed_thru_map: Mapping[str, Path | str] | None = None,
) -> Chain:
    """Apply EVB characterization overlays keyed by ``stage_id`` without altering topology."""
    thru_map = deembed_thru_map or {}
    new_stages: list[AnyRFNode] = []
    for st in chain.stages:
        if st.id in overlays:
            new_stages.append(_apply_overlay_to_node(st, overlays[st.id], deembed_thru_s2p=thru_map.get(st.id)))
        else:
            new_stages.append(st)

    new_ant = (
        _apply_overlay_to_node(chain.antenna, overlays[chain.antenna.id], deembed_thru_s2p=thru_map.get(chain.antenna.id))
        if (chain.antenna is not None and chain.antenna.id in overlays)
        else chain.antenna
    )
    new_adc = (
        _apply_overlay_to_node(chain.adc, overlays[chain.adc.id], deembed_thru_s2p=thru_map.get(chain.adc.id))
        if (chain.adc is not None and chain.adc.id in overlays)
        else chain.adc
    )
    return chain.model_copy(update={"stages": new_stages, "antenna": new_ant, "adc": new_adc})


def export_tuning_snapshot_yaml(
    chain: Chain,
    path: Path | str | None = None,
    *,
    base_chain: Chain | None = None,
) -> str:
    """Export a sparse unidirectional YAML tuning snapshot of GUI/stage parameters."""
    base_by_id = {st.id: st for st in base_chain.stages} if base_chain is not None else {}
    stage_entries: dict[str, dict[str, Any]] = {}
    for st in chain.stages:
        base_st = base_by_id.get(st.id)
        entry: dict[str, Any] = {}
        for fname in _TUNABLE_FIELDS:
            if not hasattr(st, fname):
                continue
            if st.is_sparam_backed and fname in _SPARAM_PROTECTED_FIELDS:
                continue
            val = getattr(st, fname)
            if val is None:
                continue
            if base_st is not None and hasattr(base_st, fname) and getattr(base_st, fname) == val:
                continue
            entry[fname] = val
        if entry:
            stage_entries[st.id] = entry

    payload = {
        "schema": "corede.tuning_snapshot.v1",
        "chain_name": chain.name,
        "stages": stage_entries,
    }
    text = yaml.safe_dump(payload, sort_keys=False)
    if path is not None:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    return text


def apply_tuning_snapshot_yaml(
    chain: Chain,
    snapshot_yaml: Path | str,
) -> tuple[Chain, list[AuditWarning]]:
    """Apply a YAML tuning snapshot unidirectionally onto ``chain``.

    Enforces the ``.s2p`` ``gain_delta_db`` contract and emits
    ``SNAPSHOT_ORPHAN_STAGE_ID`` warnings for snapshot stage IDs absent from ``chain``.
    """
    cand = Path(snapshot_yaml) if isinstance(snapshot_yaml, Path) else (
        Path(snapshot_yaml) if ("\n" not in snapshot_yaml and len(snapshot_yaml) < 260 and Path(snapshot_yaml).exists()) else None
    )
    raw_text = cand.read_text(encoding="utf-8") if cand is not None else str(snapshot_yaml)
    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError("Tuning snapshot YAML must decode to a mapping.")
    stage_updates = parsed.get("stages", {})
    if not isinstance(stage_updates, Mapping):
        raise ValueError("Tuning snapshot YAML 'stages' section must be a mapping.")

    warnings: list[AuditWarning] = []
    stage_ids_in_chain = {st.id for st in chain.stages}
    for sid in stage_updates:
        if sid not in stage_ids_in_chain:
            warnings.append(
                AuditWarning(
                    code="SNAPSHOT_ORPHAN_STAGE_ID",
                    severity=WarningSeverity.WARNING,
                    stage_id=str(sid),
                    message=(
                        f"Tuning snapshot references stage_id '{sid}' which no longer exists "
                        f"in Chain '{chain.name}'; skipped cleanly."
                    ),
                )
            )

    new_stages: list[AnyRFNode] = []
    for st in chain.stages:
        if st.id not in stage_updates:
            new_stages.append(st)
            continue
        raw_u = stage_updates[st.id]
        if not isinstance(raw_u, Mapping):
            new_stages.append(st)
            continue
        upd: dict[str, Any] = {}
        for k, v in raw_u.items():
            if not hasattr(st, k):
                continue
            if st.is_sparam_backed and k in _SPARAM_PROTECTED_FIELDS:
                # Honor .s2p contract cleanly; callers use gain_delta_db instead of gain_db
                continue
            upd[k] = v
        new_stages.append(st.model_copy(update=upd) if upd else st)

    return chain.model_copy(update={"stages": new_stages}), warnings
