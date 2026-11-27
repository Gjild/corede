"""Layered COTS + EVB hardware overlay loader, thru de-embedding, and YAML snapshots.

Implements docs/SPEC.md §§3.3 and 8.4 with strict parameter-level provenance:
- Layered `load_part(base_yaml, overlay=None, *, deembed_thru_s2p=None)` and
  `apply_evb_overlays(chain, overlays)` preserving parameter-level provenance
  independently of whole-stage `fidelity`, rejecting topology/kind/part/field
  mismatches, and ensuring empty `{}` overlays never inflate fidelity.
- State-mapped `.s2p` dictionaries (`state_s2p_paths`) and 1D/2D SA/NFA CSV ingestion
  (`nf_vs_freq_csv`, `iip3_vs_freq_csv`, `sfdr_vs_freq_power_csv`).
- Symmetric 2x-thru fixture de-embedding via `scipy.linalg.sqrtm` + `skrf.Network.inv`
  paired with symmetry, frequency-coverage, and conditioning diagnostics.
- Unidirectional YAML tuning snapshots (`export_tuning_snapshot_yaml`,
  `apply_tuning_snapshot_yaml`) honoring the `.s2p` `gain_delta_db` contract and
  emitting `SNAPSHOT_ORPHAN_STAGE_ID` on missing stages.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import skrf
import yaml
from pydantic import TypeAdapter
from scipy import linalg as scipy_linalg

from corede.engine.models import (
    AnyRFNode,
    AuditWarning,
    Chain,
    Fidelity,
    InlineSParams,
    ParameterProvenance,
    SwitchedBank,
    WarningSeverity,
    _resolve_state_s2p_paths,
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

# Allowed overlay meta/artifact keys beyond concrete RFNode model_fields
_OVERLAY_ARTIFACT_KEYS = frozenset(
    {
        "nf_vs_freq_csv",
        "iip3_vs_freq_csv",
        "sfdr_vs_freq_power_csv",
        "deembed_thru_s2p",
        "target_part",
        "target_stage_id",
        "applicable_states",
        "data_origin",
        "state_s2p_map",
    }
)

_MEASURED_EVIDENCE_KEYS = frozenset(
    {
        "s2p_path",
        "s_params",
        "state_s2p_paths",
        "nf_vs_freq_csv",
        "iip3_vs_freq_csv",
        "sfdr_vs_freq_power_csv",
        "nf_vs_freq_hz",
        "iip3_vs_freq_hz",
        "sfdr_vs_freq_power",
        "deembed_thru_s2p",
        "power_rails",
        "am_pm_deg_at_p1db",
    }
)


@dataclass(frozen=True)
class ThruDeembedAudit:
    """Applicability, symmetry, coverage, and conditioning audit for 2x-thru de-embedding."""

    s_params: InlineSParams
    dut_span_hz: tuple[float, float]
    thru_span_hz: tuple[float, float]
    thru_covers_dut: bool
    max_asymmetry_s11_s22: float
    max_nonreciprocity_s21_s12: float
    min_thru_s21_mag: float
    max_half_cond: float
    warnings: list[AuditWarning] = field(default_factory=list)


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


def deembed_2x_thru_audited(
    dut_source: Path | str | skrf.Network | InlineSParams,
    thru_s2p: Path | str | skrf.Network,
    *,
    stage_id: str | None = None,
) -> ThruDeembedAudit:
    """De-embed a symmetric 2x-thru EVB fixture and return coverage/symmetry/conditioning audit."""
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

    net_thru_raw = (
        thru_s2p
        if isinstance(thru_s2p, skrf.Network)
        else skrf.Network(str(Path(thru_s2p).resolve()))
    )
    net_thru = net_thru_raw

    dut_f = np.asarray(net_dut.f, dtype=float)
    thru_f_raw = np.asarray(net_thru_raw.f, dtype=float)
    dut_span = (float(dut_f[0]), float(dut_f[-1]))
    thru_span = (float(thru_f_raw[0]), float(thru_f_raw[-1]))
    thru_covers_dut = bool(thru_span[0] <= dut_span[0] * (1.0 + 1e-9) and thru_span[1] >= dut_span[1] * (1.0 - 1e-9))

    s_thru_raw = np.asarray(net_thru_raw.s, dtype=np.complex128)
    max_asym = float(np.max(np.abs(s_thru_raw[:, 0, 0] - s_thru_raw[:, 1, 1])))
    max_nonrecip = float(np.max(np.abs(s_thru_raw[:, 1, 0] - s_thru_raw[:, 0, 1])))
    min_s21 = float(np.min(np.abs(s_thru_raw[:, 1, 0])))

    warnings: list[AuditWarning] = []
    if not thru_covers_dut:
        warnings.append(
            AuditWarning(
                code="EVB_THRU_EXTRAPOLATED",
                severity=WarningSeverity.WARNING,
                stage_id=stage_id,
                message=(
                    f"2x-thru fixture span [{thru_span[0]:.3e}, {thru_span[1]:.3e}] Hz does not fully cover "
                    f"DUT span [{dut_span[0]:.3e}, {dut_span[1]:.3e}] Hz."
                ),
            )
        )
    if max_asym > 0.05 or max_nonrecip > 0.02:
        warnings.append(
            AuditWarning(
                code="EVB_THRU_ASYMMETRY_WARNING",
                severity=WarningSeverity.WARNING,
                stage_id=stage_id,
                message=(
                    f"2x-thru fixture violates symmetric-fixture assumption "
                    f"(max|S11-S22|={max_asym:.4f}, max|S21-S12|={max_nonrecip:.4f})."
                ),
            )
        )

    if float(np.real(net_thru.z0[0, 0])) != float(np.real(net_dut.z0[0, 0])):
        net_thru = net_thru.copy()
        net_thru.renormalize(float(np.real(net_dut.z0[0, 0])))

    if net_thru.f.size != net_dut.f.size or not np.allclose(net_thru.f, net_dut.f, rtol=1e-9, atol=1e-3):
        if not thru_covers_dut:
            # Edge-clamp out-of-coverage fixture S-parameters (consistent with engine/sparam.py)
            # instead of crashing interp1d; EVB_THRU_EXTRAPOLATED warning is already emitted above.
            f_src = np.asarray(net_thru.f, dtype=float)
            f_dst = np.asarray(net_dut.f, dtype=float)
            s_src = np.asarray(net_thru.s, dtype=np.complex128)
            s_dst = np.empty((f_dst.size, 2, 2), dtype=np.complex128)
            for i in range(2):
                for j in range(2):
                    s_dst[:, i, j] = (
                        np.interp(f_dst, f_src, np.real(s_src[:, i, j]))
                        + 1j * np.interp(f_dst, f_src, np.imag(s_src[:, i, j]))
                    )
            net_thru = skrf.Network(
                frequency=net_dut.frequency,
                s=s_dst,
                z0=float(np.real(net_dut.z0[0, 0])),
            )
        else:
            net_thru = net_thru.interpolate(net_dut.frequency)

    a_thru = np.asarray(net_thru.a, dtype=np.complex128)
    a_half = np.empty_like(a_thru)
    max_cond = 0.0
    for k in range(a_thru.shape[0]):
        root = np.asarray(scipy_linalg.sqrtm(a_thru[k]), dtype=np.complex128)
        if np.real(root[0, 0] * root[1, 1] - root[0, 1] * root[1, 0]) < 0.0:
            eigvals, eigvecs = scipy_linalg.eig(a_thru[k])
            root_eigs = np.sqrt(eigvals)
            if np.real(root_eigs[0] * root_eigs[1]) < 0.0:
                root_eigs[1] = -root_eigs[1]
            root = eigvecs @ np.diag(root_eigs) @ scipy_linalg.solve(eigvecs, np.eye(2))
        a_half[k] = root
        max_cond = max(max_cond, float(np.linalg.cond(root)))

    if min_s21 < 0.1 or max_cond > 1e4:
        warnings.append(
            AuditWarning(
                code="EVB_THRU_ILL_CONDITIONED",
                severity=WarningSeverity.WARNING,
                stage_id=stage_id,
                message=(
                    f"2x-thru de-embedding is poorly conditioned (min|S21|={min_s21:.4f}, max cond={max_cond:.1e})."
                ),
            )
        )

    net_half = skrf.Network(frequency=net_dut.frequency, a=a_half, z0=float(np.real(net_dut.z0[0, 0])))
    net_half_inv = net_half.inv
    net_deembedded = net_half_inv ** net_dut ** net_half_inv

    sp = InlineSParams(
        freqs_hz=np.asarray(net_deembedded.f, dtype=float),
        s=np.asarray(net_deembedded.s, dtype=np.complex128),
        z0_ohm=float(np.real(net_dut.z0[0, 0])),
    )
    return ThruDeembedAudit(
        s_params=sp,
        dut_span_hz=dut_span,
        thru_span_hz=thru_span,
        thru_covers_dut=thru_covers_dut,
        max_asymmetry_s11_s22=max_asym,
        max_nonreciprocity_s21_s12=max_nonrecip,
        min_thru_s21_mag=min_s21,
        max_half_cond=max_cond,
        warnings=warnings,
    )


def deembed_2x_thru(
    dut_source: Path | str | skrf.Network | InlineSParams,
    thru_s2p: Path | str | skrf.Network,
) -> InlineSParams:
    """De-embed a symmetric 2x-thru EVB fixture from measured 2-port DUT S-parameters.

    Computes the symmetric half-fixture ABCD matrix via ``scipy.linalg.sqrtm(thru.a[k])``
    and applies ``skrf.Network.inv`` cascading without raw matrix inversion.
    """
    return deembed_2x_thru_audited(dut_source, thru_s2p).s_params


def _resolve_layer_paths(raw: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """Resolve relative file paths inside a YAML part/overlay dictionary."""
    out = dict(raw)
    for key in (
        "s2p_path",
        "s1p_path",
        "nf_vs_freq_csv",
        "iip3_vs_freq_csv",
        "sfdr_vs_freq_power_csv",
        "deembed_thru_s2p",
        "evb_deembedded_thru",
    ):
        if out.get(key) is not None:
            out[key] = _resolve_rel_path(out[key], base_dir)
    _resolve_state_s2p_paths(out, base_dir)
    return out


def _ingest_overlay_artifacts(
    data: dict[str, Any],
    *,
    explicit_thru: Path | str | None = None,
) -> tuple[dict[str, Any], ThruDeembedAudit | None]:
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
    thru_audit: ThruDeembedAudit | None = None
    if thru_val is not None:
        thru_p = Path(str(thru_val)).resolve()
        out["evb_deembedded_thru"] = thru_p
        if out.get("s_params") is not None:
            thru_audit = deembed_2x_thru_audited(out["s_params"], thru_p, stage_id=str(out.get("id", "")))
            out["s_params"] = thru_audit.s_params
        elif out.get("s2p_path") is not None:
            thru_audit = deembed_2x_thru_audited(Path(out["s2p_path"]), thru_p, stage_id=str(out.get("id", "")))
            out["s_params"] = thru_audit.s_params
    return out, thru_audit


def _monotonic_fidelity(
    base_val: Fidelity | str | None,
    overlay_val: Fidelity | str | None,
    *,
    has_evb_data: bool,
) -> Fidelity:
    f_base = Fidelity(base_val) if base_val is not None else Fidelity.ESTIMATED
    if overlay_val is not None and has_evb_data:
        f_ov = Fidelity(overlay_val)
    elif has_evb_data:
        f_ov = Fidelity.EVB_MEASURED
    else:
        f_ov = f_base
    return f_ov if FIDELITY_RANK[f_ov] >= FIDELITY_RANK[f_base] else f_base


def _record_overlay_provenance(
    existing: Mapping[str, Any] | None,
    overlay_raw: Mapping[str, Any],
    merged: Mapping[str, Any],
    *,
    origin: str | None,
    thru_audit: ThruDeembedAudit | None,
) -> dict[str, ParameterProvenance]:
    """Update per-parameter provenance ONLY for parameter groups supplied by the overlay."""
    prov: dict[str, ParameterProvenance] = {}
    if existing:
        for k, v in existing.items():
            prov[str(k)] = v if isinstance(v, ParameterProvenance) else ParameterProvenance.model_validate(v)

    is_synth = merged.get("data_origin") == "synthetic_demo" or overlay_raw.get("data_origin") == "synthetic_demo"
    ev_src: str = "synthetic_demo" if is_synth else "evb_measured"

    if any(overlay_raw.get(k) is not None for k in ("s2p_path", "s_params", "state_s2p_paths")) or thru_audit is not None:
        span: tuple[float, float] | None = None
        note: str | None = None
        if thru_audit is not None:
            span = thru_audit.dut_span_hz
            note = (
                f"2x-thru de-embedded (covers_dut={thru_audit.thru_covers_dut}, "
                f"max|S11-S22|={thru_audit.max_asymmetry_s11_s22:.4f}, "
                f"max_cond={thru_audit.max_half_cond:.1f})"
            )
        prov["s_params"] = ParameterProvenance(
            source=ev_src,  # type: ignore[arg-type]
            origin=str(overlay_raw.get("s2p_path") or origin or "overlay"),
            freq_span_hz=span,
            is_synthetic=is_synth,
            note=note,
        )

    if any(overlay_raw.get(k) is not None for k in ("nf_vs_freq_csv", "nf_vs_freq_hz", "nf_db")):
        nf_tbl = merged.get("nf_vs_freq_hz")
        span_nf = (float(nf_tbl[0][0]), float(nf_tbl[-1][0])) if nf_tbl else None
        prov["nf"] = ParameterProvenance(
            source=ev_src if any(overlay_raw.get(k) is not None for k in ("nf_vs_freq_csv", "nf_vs_freq_hz")) else "datasheet",  # type: ignore[arg-type]
            origin=str(overlay_raw.get("nf_vs_freq_csv") or origin or "overlay"),
            freq_span_hz=span_nf,
            is_synthetic=is_synth,
        )

    if any(overlay_raw.get(k) is not None for k in ("iip3_vs_freq_csv", "iip3_vs_freq_hz", "iip3_dbm")):
        i3_tbl = merged.get("iip3_vs_freq_hz")
        span_i3 = (float(i3_tbl[0][0]), float(i3_tbl[-1][0])) if i3_tbl else None
        prov["iip3"] = ParameterProvenance(
            source=ev_src if any(overlay_raw.get(k) is not None for k in ("iip3_vs_freq_csv", "iip3_vs_freq_hz")) else "datasheet",  # type: ignore[arg-type]
            origin=str(overlay_raw.get("iip3_vs_freq_csv") or origin or "overlay"),
            freq_span_hz=span_i3,
            is_synthetic=is_synth,
        )

    if overlay_raw.get("iip2_dbm") is not None:
        prov["iip2"] = ParameterProvenance(source="datasheet", origin=origin, is_synthetic=is_synth)
    if overlay_raw.get("p1db_dbm") is not None:
        prov["p1db"] = ParameterProvenance(source="datasheet", origin=origin, is_synthetic=is_synth)
    if overlay_raw.get("p_max_cw_dbm") is not None:
        prov["p_max_cw"] = ParameterProvenance(source="datasheet", origin=origin, is_synthetic=is_synth)
    if any(overlay_raw.get(k) is not None for k in ("power_rails", "dc_power_w")):
        prov["dc_power"] = ParameterProvenance(
            source=ev_src if overlay_raw.get("power_rails") is not None else "datasheet",  # type: ignore[arg-type]
            origin=origin,
            is_synthetic=is_synth,
        )
    if any(
        overlay_raw.get(k) is not None
        for k in ("gain_tol_db", "nf_tol_db", "iip3_tol_db", "p1db_tol_db", "phase_tol_deg", "vswr_tol", "delay_tol_ps")
    ):
        prov["tolerances"] = ParameterProvenance(source=ev_src, origin=origin, is_synthetic=is_synth)  # type: ignore[arg-type]
    if overlay_raw.get("am_pm_deg_at_p1db") is not None:
        prov["am_pm"] = ParameterProvenance(source=ev_src, origin=origin, is_synthetic=is_synth)  # type: ignore[arg-type]

    return prov


def _validate_overlay_against_node(
    node_cls: type[Any],
    base_data: Mapping[str, Any],
    ov_resolved: Mapping[str, Any],
) -> None:
    """Reject kind mismatches, part/stage mismatches, and unknown/inapplicable fields."""
    base_kind = base_data.get("kind")
    if "kind" in ov_resolved and ov_resolved["kind"] is not None and str(ov_resolved["kind"]) != str(base_kind):
        raise ValueError(
            f"EVB overlay kind='{ov_resolved['kind']}' does not match target stage '{base_data.get('id')}' "
            f"kind='{base_kind}'; topology-mutating overlays are prohibited."
        )

    if "target_stage_id" in ov_resolved and ov_resolved["target_stage_id"] is not None:
        if str(ov_resolved["target_stage_id"]) != str(base_data.get("id")):
            raise ValueError(
                f"EVB overlay target_stage_id='{ov_resolved['target_stage_id']}' does not match "
                f"stage '{base_data.get('id')}'."
            )

    target_part = ov_resolved.get("target_part") or ov_resolved.get("part_number")
    base_part = base_data.get("part_number")
    if target_part is not None and base_part is not None and str(target_part) != str(base_part):
        raise ValueError(
            f"EVB overlay part '{target_part}' does not match target stage part_number '{base_part}'."
        )

    allowed_fields = set(node_cls.model_fields.keys()) | set(_OVERLAY_ARTIFACT_KEYS)
    unknown = sorted(k for k in ov_resolved.keys() if k not in allowed_fields)
    if unknown:
        raise ValueError(
            f"EVB overlay for stage '{base_data.get('id')}' ({node_cls.__name__}) contains "
            f"unsupported/inapplicable field(s): {unknown}."
        )


def _overlay_has_evidence(ov_resolved: Mapping[str, Any], explicit_thru: Path | str | None) -> bool:
    if explicit_thru is not None:
        return True
    return any(ov_resolved.get(k) is not None for k in _MEASURED_EVIDENCE_KEYS)


def load_part(
    base_yaml: Path | str,
    overlay: Path | str | None = None,
    *,
    deembed_thru_s2p: Path | str | None = None,
) -> AnyRFNode:
    """Load a COTS YAML part and optionally merge an EVB characterization overlay.

    Enforces monotonic fidelity upgrade ONLY when actual characterization evidence is
    supplied, tracks parameter-level provenance per provided group, validates overlay
    kind/part/field compatibility, loads 1D/2D SA/NFA CSV tables, preserves state-mapped
    ``.s2p`` dictionaries, and optionally runs symmetric 2x-thru fixture de-embedding.
    """
    base_path = Path(base_yaml).resolve()
    raw_base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    if not isinstance(raw_base, dict):
        raise ValueError(f"Expected YAML mapping in '{base_path}'.")
    merged = _resolve_layer_paths(raw_base, base_path.parent)
    base_node = TypeAdapter(AnyRFNode).validate_python(merged)
    base_fid = base_node.fidelity

    ov_fid = None
    ov_resolved: dict[str, Any] = {}
    ov_origin: str | None = None
    has_evb_data = False
    if overlay is not None:
        ov_path = Path(overlay).resolve()
        ov_origin = str(ov_path)
        raw_ov = yaml.safe_load(ov_path.read_text(encoding="utf-8"))
        if raw_ov is None:
            raw_ov = {}
        if not isinstance(raw_ov, dict):
            raise ValueError(f"Expected YAML mapping in EVB overlay '{ov_path}'.")
        ov_resolved = _resolve_layer_paths(raw_ov, ov_path.parent)
        _validate_overlay_against_node(type(base_node), merged, ov_resolved)
        ov_fid = ov_resolved.get("fidelity")
        has_evb_data = _overlay_has_evidence(ov_resolved, deembed_thru_s2p)

        if ov_resolved:
            if isinstance(merged.get("state_s2p_paths"), dict) and isinstance(ov_resolved.get("state_s2p_paths"), dict):
                ov_resolved["state_s2p_paths"] = {**merged["state_s2p_paths"], **ov_resolved["state_s2p_paths"]}
            if ov_resolved.get("s2p_path") is not None and "s_params" not in ov_resolved:
                merged.pop("s_params", None)
            clean_ov = {k: v for k, v in ov_resolved.items() if k not in ("target_part", "target_stage_id", "fidelity")}
            merged.update(clean_ov)
            if has_evb_data:
                merged["evb_source_path"] = ov_path
    else:
        has_evb_data = deembed_thru_s2p is not None

    merged["fidelity"] = _monotonic_fidelity(base_fid, ov_fid, has_evb_data=has_evb_data)
    merged, thru_audit = _ingest_overlay_artifacts(merged, explicit_thru=deembed_thru_s2p)
    if has_evb_data or ov_resolved:
        merged["param_provenance"] = _record_overlay_provenance(
            base_node.param_provenance,
            ov_resolved,
            merged,
            origin=ov_origin,
            thru_audit=thru_audit,
        )
    return TypeAdapter(AnyRFNode).validate_python(merged)


def _apply_overlay_to_node(
    node: AnyRFNode,
    overlay_spec: Path | str | Mapping[str, Any],
    *,
    deembed_thru_s2p: Path | str | None = None,
) -> AnyRFNode:
    """Apply a file-backed or dict EVB overlay to an existing RFNode safely."""
    base_data = node.model_dump()
    base_fid = node.fidelity
    ov_path: Path | None = None

    if isinstance(overlay_spec, Mapping):
        ov_resolved = dict(overlay_spec)
    else:
        ov_path = Path(overlay_spec).resolve()
        raw_ov = yaml.safe_load(ov_path.read_text(encoding="utf-8"))
        if raw_ov is None:
            raw_ov = {}
        if not isinstance(raw_ov, dict):
            raise ValueError(f"Expected YAML mapping in overlay '{ov_path}'.")
        ov_resolved = _resolve_layer_paths(raw_ov, ov_path.parent)

    _validate_overlay_against_node(type(node), base_data, ov_resolved)

    ov_fid = ov_resolved.get("fidelity")
    has_evb_data = _overlay_has_evidence(ov_resolved, deembed_thru_s2p)

    # Empty overlay {} with no de-embed thru is a pure no-op preserving fidelity & provenance
    if not ov_resolved and deembed_thru_s2p is None:
        return node

    if isinstance(base_data.get("state_s2p_paths"), dict) and isinstance(ov_resolved.get("state_s2p_paths"), dict):
        ov_resolved["state_s2p_paths"] = {**base_data["state_s2p_paths"], **ov_resolved["state_s2p_paths"]}
    if ov_resolved.get("s2p_path") is not None and "s_params" not in ov_resolved:
        base_data["s_params"] = None

    # Preserve topology ID and exclude meta-only keys / premature fidelity overwrite
    clean_ov = {
        k: v
        for k, v in ov_resolved.items()
        if k not in ("id", "target_part", "target_stage_id", "fidelity")
    }
    base_data.update(clean_ov)
    if ov_path is not None and has_evb_data:
        base_data["evb_source_path"] = ov_path

    base_data["fidelity"] = _monotonic_fidelity(base_fid, ov_fid, has_evb_data=has_evb_data)
    base_data, thru_audit = _ingest_overlay_artifacts(base_data, explicit_thru=deembed_thru_s2p)
    base_data["param_provenance"] = _record_overlay_provenance(
        node.param_provenance,
        ov_resolved,
        base_data,
        origin=str(ov_path) if ov_path is not None else "dict_overlay",
        thru_audit=thru_audit,
    )
    return type(node).model_validate(base_data)


def apply_evb_overlays(
    chain: Chain,
    overlays: Mapping[str, Path | str | Mapping[str, Any]],
    *,
    deembed_thru_map: Mapping[str, Path | str] | None = None,
    strict_ids: bool = True,
) -> Chain:
    """Apply EVB characterization overlays keyed by unique ``stage_id`` without altering topology.

    Traverses top-level stages, nested ``SwitchedBank`` branch stages, ``antenna``, and ``adc``
    consistently with ``Chain._validate_unique_ids``. Raises ``KeyError`` when ``strict_ids=True``
    and an overlay targets a stage ID absent from ``chain``.
    """
    thru_map = deembed_thru_map or {}
    matched_ids: set[str] = set()

    def _visit_node(st: AnyRFNode) -> AnyRFNode:
        curr = st
        if isinstance(curr, SwitchedBank):
            new_branches = []
            for br in curr.branches:
                new_sub = []
                for sub in br.stages:
                    if sub.id in overlays:
                        matched_ids.add(sub.id)
                        new_sub.append(
                            _apply_overlay_to_node(sub, overlays[sub.id], deembed_thru_s2p=thru_map.get(sub.id))
                        )
                    else:
                        new_sub.append(sub)
                new_branches.append(br.model_copy(update={"stages": new_sub}))
            curr = curr.model_copy(update={"branches": new_branches})
        if curr.id in overlays:
            matched_ids.add(curr.id)
            curr = _apply_overlay_to_node(curr, overlays[curr.id], deembed_thru_s2p=thru_map.get(curr.id))
        return curr

    new_stages: list[AnyRFNode] = [_visit_node(st) for st in chain.stages]

    new_ant = chain.antenna
    if chain.antenna is not None and chain.antenna.id in overlays:
        matched_ids.add(chain.antenna.id)
        new_ant = _apply_overlay_to_node(
            chain.antenna, overlays[chain.antenna.id], deembed_thru_s2p=thru_map.get(chain.antenna.id)
        )
    new_adc = chain.adc
    if chain.adc is not None and chain.adc.id in overlays:
        matched_ids.add(chain.adc.id)
        new_adc = _apply_overlay_to_node(
            chain.adc, overlays[chain.adc.id], deembed_thru_s2p=thru_map.get(chain.adc.id)
        )

    if strict_ids:
        missing = sorted(set(overlays.keys()) - matched_ids)
        if missing:
            raise KeyError(f"EVB overlay stage_id(s) not found in Chain '{chain.name}': {missing}.")

    return chain.model_copy(update={"stages": new_stages, "antenna": new_ant, "adc": new_adc})


def export_tuning_snapshot_yaml(
    chain: Chain,
    path: Path | str | None = None,
    *,
    base_chain: Chain | None = None,
) -> str:
    """Export a sparse unidirectional YAML tuning snapshot of stage scalar parameters.

    Note: YAML snapshots capture stage-level scalar patches only (not topology edits or
    chain-level RBW/RTBW/SNR settings). Use ``export_chain_sidecar_json`` /
    ``load_chain_sidecar_json`` for complete lossless round-trip persistence.
    """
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
        "scope": "stage_parameter_patch_only",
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
    cand = (
        Path(snapshot_yaml)
        if isinstance(snapshot_yaml, Path)
        else (
            Path(snapshot_yaml)
            if ("\n" not in snapshot_yaml and len(snapshot_yaml) < 260 and Path(snapshot_yaml).exists())
            else None
        )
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
                continue
            upd[k] = v
        new_stages.append(st.model_copy(update=upd) if upd else st)

    return chain.model_copy(update={"stages": new_stages}), warnings


def list_packaged_cots_parts() -> list[dict[str, Any]]:
    """Discover and summarize bundled COTS YAML parts under ``corede/parts/cots``."""
    cots_dir = Path(__file__).resolve().parent.parent / "parts" / "cots"
    if not cots_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for yml in sorted(cots_dir.glob("*.yaml")):
        try:
            node = load_part(yml)
        except Exception:
            continue
        entries.append(
            {
                "key": yml.stem,
                "yaml_path": str(yml),
                "id": node.id,
                "name": node.name or yml.stem,
                "kind": node.kind,
                "part_number": node.part_number,
                "fidelity": node.fidelity.value,
                "is_passive": bool(node.is_passive),
                "has_s2p": bool(getattr(node, "s2p_path", None) is not None),
                "summary_text": (
                    f"{node.name or yml.stem} ({node.kind}"
                    + (f" · {node.part_number}" if node.part_number else "")
                    + f" · {node.fidelity.value})"
                ),
            }
        )
    return entries


def instantiate_cots_part(yaml_path: Path | str, *, stage_id: str) -> AnyRFNode:
    """Load a COTS YAML part and assign ``stage_id`` for chain insertion."""
    node = load_part(yaml_path)
    return node.model_copy(update={"id": stage_id})
