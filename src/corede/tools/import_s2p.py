"""30-second Touchstone .s2p auto-importer CLI for corede COTS parts.

Implements SPEC_v10 Section 2, 3.2 & 5.2:
- Inspects vendor .s2p files (or directories of state-mapped .s2p files).
- Reports frequency coverage, S21 gain, S11/S22 VSWR, S12 isolation,
  full-span Rollett K / Edwards-Sinsky mu, and passive passivity margins.
- Explicitly verifies/converts Touchstone v1.0 normalized r_n = R_n / Z0
  versus Touchstone v2.0 SI Ohms into SI Ohms R_n without double-scaling
  (verified against scikit-rf's Network.rn internal handling).
- Prompts solely for missing datasheet scalars (or accepts --non-interactive)
  and writes a validated parts/cots/<part>.yaml file.
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import skrf
import yaml
from skrf.io import touchstone as skrf_touchstone

from corede.engine.models import (
    DSA,
    LNA,
    AuditWarning,
    Balun,
    Fidelity,
    Filter,
    Limiter,
    ParameterProvenance,
    RFNode,
    Switch,
    WarningSeverity,
)

# Bundled human-verified COTS library (src/corede/parts/cots/)
_DEFAULT_COTS_DIR = Path(__file__).resolve().parents[1] / "parts" / "cots"
from corede.engine.sparam import compute_rollett_k_mu


@dataclass
class TouchstoneNoiseInfo:
    """Audited Touchstone noise parameters strictly in SI Ohms for R_n."""

    touchstone_version: str
    z0_ohm: float
    freqs_hz: np.ndarray
    f_min_db: np.ndarray
    gamma_opt: np.ndarray
    rn_ohm: np.ndarray
    raw_rn_col5: np.ndarray
    warnings: list[AuditWarning] = field(default_factory=list)


@dataclass
class S2PInspectionReport:
    """Summary of a Touchstone .s2p file's RF performance and stability/passivity."""

    path: Path
    touchstone_version: str
    z0_ohm: float
    f_min_hz: float
    f_max_hz: float
    n_points: int
    s21_min_db: float
    s21_mid_db: float
    s21_max_db: float
    vswr_in_max: float
    vswr_out_max: float
    s12_worst_db: float
    rollett_k_min: float
    mu_min: float
    max_singular_value: float
    passivity_margin: float
    noise: TouchstoneNoiseInfo | None = None
    warnings: list[AuditWarning] = field(default_factory=list)


def extract_touchstone_noise_si(
    path: Path,
    *,
    stage_id: str = "s2p_import",
) -> TouchstoneNoiseInfo | None:
    """Extract Touchstone noise parameters with verified SI-Ohm R_n conversion.

    Touchstone v1.0 specifies column 5 as normalized r_n = R_n / Z0;
    Touchstone v2.0 specifies [Noise Data] column 5 directly in SI Ohms.
    scikit-rf 2.x multiplies v1.0 column 5 by z0[0, 0] inside Network.read_touchstone(),
    so Network.rn is already in Ohms. We verify raw Touchstone.noise[:, 4] directly
    against Network.rn to guarantee zero 50x double-normalization or missed conversion.
    """
    ts = skrf_touchstone.Touchstone(str(path))
    if ts.noise is None or len(ts.noise) == 0:
        return None

    net = skrf.Network(str(path))
    z0_ohm = float(np.real(net.z0[0, 0]))
    noise_arr = np.asarray(ts.noise, dtype=float)
    freqs_hz = noise_arr[:, 0].copy()
    f_min_db = noise_arr[:, 1].copy()
    g_opt_mag = noise_arr[:, 2]
    g_opt_deg = noise_arr[:, 3]
    gamma_opt = g_opt_mag * np.exp(1j * np.deg2rad(g_opt_deg))
    raw_col5 = noise_arr[:, 4].copy()

    version = str(ts.get_format_version() if hasattr(ts, "get_format_version") else getattr(ts, "_version", "1.0"))
    # Handle skrf Touchstone._version ("1.0" vs "2.0")
    raw_ver = getattr(ts, "_version", version)
    version_str = "2.0" if "2" in str(raw_ver) else "1.0"

    if version_str == "1.0":
        rn_ohm = raw_col5 * z0_ohm
    else:
        rn_ohm = raw_col5

    warnings: list[AuditWarning] = []
    if net.rn is not None:
        skrf_rn = np.asarray(np.real(net.rn), dtype=float)
        if skrf_rn.shape == rn_ohm.shape and not np.allclose(rn_ohm, skrf_rn, rtol=1e-5, atol=1e-9):
            warnings.append(
                AuditWarning(
                    code="TOUCHSTONE_RN_MISMATCH",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage_id,
                    message=(
                        f"Touchstone v{version_str} R_n check differed from skrf.Network.rn; "
                        "using explicit Touchstone-spec SI Ohms."
                    ),
                )
            )

    if np.any(rn_ohm < 0.0):
        raise ValueError(f"Negative noise resistance R_n found in '{path}'.")

    # Sanity bounds for non-synthetic active 50-Ohm parts (allow R_n == 0 synthetic constant-NF blocks)
    nonzero_rn = rn_ohm[rn_ohm > 0.0]
    if nonzero_rn.size > 0:
        med_rn = float(np.median(nonzero_rn))
        if med_rn < 0.5 or med_rn > 500.0:
            warnings.append(
                AuditWarning(
                    code="TOUCHSTONE_RN_SANITY_BOUNDS",
                    severity=WarningSeverity.WARNING,
                    stage_id=stage_id,
                    message=(
                        f"Extracted median R_n={med_rn:.3f} Ohm in '{path.name}' is outside "
                        "typical [0.5, 500] Ohm bounds (check Touchstone v1.0 vs v2.0 normalization)."
                    ),
                    details={"median_rn_ohm": med_rn, "version": version_str},
                )
            )

    return TouchstoneNoiseInfo(
        touchstone_version=version_str,
        z0_ohm=z0_ohm,
        freqs_hz=freqs_hz,
        f_min_db=f_min_db,
        gamma_opt=gamma_opt,
        rn_ohm=rn_ohm,
        raw_rn_col5=raw_col5,
        warnings=warnings,
    )


def inspect_s2p(
    path: Path,
    *,
    is_passive: bool = False,
    stage_id: str | None = None,
) -> S2PInspectionReport:
    """Inspect a Touchstone .s2p file for gain, VSWR, full-span K/mu, passivity, and noise."""
    net = skrf.Network(str(path))
    if net.nports != 2:
        raise ValueError(f"Expected 2-port .s2p file, got {net.nports} ports in '{path}'.")

    ts = skrf_touchstone.Touchstone(str(path))
    raw_ver = getattr(ts, "_version", "1.0")
    version_str = "2.0" if "2" in str(raw_ver) else "1.0"

    freqs = np.asarray(net.f, dtype=float)
    s = np.asarray(net.s, dtype=np.complex128)
    z0_ohm = float(np.real(net.z0[0, 0]))

    s21_mag = np.maximum(np.abs(s[:, 1, 0]), 1e-15)
    s21_db = 20.0 * np.log10(s21_mag)
    s12_mag = np.maximum(np.abs(s[:, 0, 1]), 1e-15)
    s12_db = 20.0 * np.log10(s12_mag)

    g11 = np.minimum(np.abs(s[:, 0, 0]), 0.9999)
    g22 = np.minimum(np.abs(s[:, 1, 1]), 0.9999)
    vswr_in_max = float(np.max((1.0 + g11) / (1.0 - g11)))
    vswr_out_max = float(np.max((1.0 + g22) / (1.0 - g22)))

    k_arr, abs_delta, mu_arr = compute_rollett_k_mu(s)
    k_min = float(np.min(k_arr))
    mu_min = float(np.min(mu_arr))

    sv = np.linalg.svd(s, compute_uv=False)
    max_sv = float(np.max(sv))
    passivity_margin = 1.0 - max_sv

    sid = stage_id or path.stem
    warnings: list[AuditWarning] = []
    if not is_passive and (np.any(k_arr < 1.0) or np.any(abs_delta >= 1.0) or np.any(mu_arr <= 1.0)):
        warnings.append(
            AuditWarning(
                code="CONDITIONAL_INSTABILITY_OOB",
                severity=WarningSeverity.WARNING,
                stage_id=sid,
                message=(
                    f"Active .s2p '{path.name}' is conditionally unstable across span "
                    f"(min K={k_min:.3f}, min mu={mu_min:.3f})."
                ),
            )
        )
    if is_passive and max_sv > 1.0 + 1e-9:
        warnings.append(
            AuditWarning(
                code="PASSIVE_SPARAM_PASSIVITY_CLAMPED",
                severity=WarningSeverity.WARNING,
                stage_id=sid,
                message=(
                    f"Passive .s2p '{path.name}' exceeds unitary passivity "
                    f"(sigma_max={max_sv:.6f}; engine will clamp to 1 - 1e-12)."
                ),
            )
        )

    noise_info = extract_touchstone_noise_si(path, stage_id=sid)
    if noise_info is not None:
        warnings.extend(noise_info.warnings)

    mid_idx = freqs.size // 2
    return S2PInspectionReport(
        path=path,
        touchstone_version=version_str,
        z0_ohm=z0_ohm,
        f_min_hz=float(freqs[0]),
        f_max_hz=float(freqs[-1]),
        n_points=int(freqs.size),
        s21_min_db=float(np.min(s21_db)),
        s21_mid_db=float(s21_db[mid_idx]),
        s21_max_db=float(np.max(s21_db)),
        vswr_in_max=vswr_in_max,
        vswr_out_max=vswr_out_max,
        s12_worst_db=float(np.max(s12_db)),
        rollett_k_min=k_min,
        mu_min=mu_min,
        max_singular_value=max_sv,
        passivity_margin=passivity_margin,
        noise=noise_info,
        warnings=warnings,
    )


def build_cots_node_from_s2p(
    report: S2PInspectionReport,
    *,
    kind: str = "lna",
    node_id: str | None = None,
    name: str | None = None,
    nf_db: float | None = None,
    iip3_dbm: float | None = None,
    iip2_dbm: float | None = None,
    p1db_dbm: float | None = None,
    p_max_cw_dbm: float | None = None,
    dc_power_w: float = 0.0,
    s2p_ref_path: Path | None = None,
) -> RFNode:
    """Construct and Pydantic-validate an RFNode backed by an inspected .s2p file.

    Preserves honest parameter-level provenance: small-signal S-parameters are tagged
    ``sparam`` with exact frequency span; explicitly supplied scalars are tagged
    ``datasheet``; unprovided nonlinear/power ratings remain ``None`` with provenance
    ``unknown`` rather than fabricating synthetic numbers under ``SPARAM``.
    """
    sid = node_id or report.path.stem
    sname = name or sid
    s2p_field = s2p_ref_path if s2p_ref_path is not None else report.path
    span = (float(report.f_min_hz), float(report.f_max_hz))

    prov: dict[str, ParameterProvenance] = {
        "s_params": ParameterProvenance(
            source="sparam",
            origin=report.path.name,
            freq_span_hz=span,
        )
    }

    def _opt_prov(group: str, val: float | None) -> None:
        if val is not None:
            prov[group] = ParameterProvenance(source="datasheet", origin="cli_or_datasheet")
        else:
            prov[group] = ParameterProvenance(
                source="unknown",
                note=f"Not present in small-signal {report.path.name} and not provided during import.",
            )

    if kind == "lna":
        if nf_db is not None:
            eff_nf = float(nf_db)
            prov["nf"] = ParameterProvenance(source="datasheet", origin="cli_or_datasheet")
        elif report.noise is not None:
            eff_nf = float(np.median(report.noise.f_min_db))
            prov["nf"] = ParameterProvenance(
                source="sparam",
                origin=report.path.name,
                freq_span_hz=(float(report.noise.freqs_hz[0]), float(report.noise.freqs_hz[-1])),
            )
        else:
            eff_nf = 2.0
            prov["nf"] = ParameterProvenance(
                source="estimated",
                origin="importer_fallback",
                note="No Touchstone noise block or datasheet NF supplied; 2.0 dB placeholder used.",
            )
        _opt_prov("iip3", iip3_dbm)
        _opt_prov("iip2", iip2_dbm)
        _opt_prov("p1db", p1db_dbm)
        _opt_prov("p_max_cw", p_max_cw_dbm)
        prov["dc_power"] = ParameterProvenance(
            source="datasheet" if dc_power_w > 0.0 else "unknown",
            origin="cli_or_datasheet" if dc_power_w > 0.0 else None,
        )
        return LNA(
            id=sid,
            name=sname,
            fidelity=Fidelity.SPARAM,
            is_passive=False,
            z0_ohm=report.z0_ohm,
            s2p_path=s2p_field,
            gain_db=report.s21_mid_db,
            nf_db=eff_nf,
            iip3_dbm=iip3_dbm,
            iip2_dbm=iip2_dbm,
            p1db_dbm=p1db_dbm,
            p_max_cw_dbm=p_max_cw_dbm,
            vswr_in=report.vswr_in_max,
            vswr_out=report.vswr_out_max,
            s12_db=report.s12_worst_db,
            dc_power_w=dc_power_w,
            param_provenance=prov,
        )

    if kind == "filter":
        return Filter(
            id=sid,
            name=sname,
            fidelity=Fidelity.SPARAM,
            is_passive=True,
            z0_ohm=report.z0_ohm,
            s2p_path=s2p_field,
            topology="scalar",
            insertion_loss_db=max(0.0, -report.s21_max_db),
            vswr=max(report.vswr_in_max, report.vswr_out_max),
            dc_power_w=0.0,
            param_provenance=prov,
        )

    if kind == "switch":
        _opt_prov("iip3", iip3_dbm)
        _opt_prov("iip2", iip2_dbm)
        _opt_prov("p1db", p1db_dbm)
        _opt_prov("p_max_cw", p_max_cw_dbm)
        return Switch(
            id=sid,
            name=sname,
            fidelity=Fidelity.SPARAM,
            is_passive=True,
            z0_ohm=report.z0_ohm,
            s2p_path=s2p_field,
            insertion_loss_db=max(0.0, -report.s21_mid_db),
            vswr=max(report.vswr_in_max, report.vswr_out_max),
            iip3_dbm=iip3_dbm,
            iip2_dbm=iip2_dbm,
            p1db_dbm=p1db_dbm,
            p_max_cw_dbm=p_max_cw_dbm,
            dc_power_w=dc_power_w,
            param_provenance=prov,
        )

    if kind == "dsa":
        _opt_prov("iip3", iip3_dbm)
        _opt_prov("iip2", iip2_dbm)
        _opt_prov("p1db", p1db_dbm)
        _opt_prov("p_max_cw", p_max_cw_dbm)
        return DSA(
            id=sid,
            name=sname,
            fidelity=Fidelity.SPARAM,
            is_passive=True,
            z0_ohm=report.z0_ohm,
            s2p_path=s2p_field,
            min_loss_db=max(0.0, -report.s21_max_db),
            vswr=max(report.vswr_in_max, report.vswr_out_max),
            iip3_dbm=iip3_dbm,
            iip2_dbm=iip2_dbm,
            p1db_dbm=p1db_dbm,
            p_max_cw_dbm=p_max_cw_dbm,
            dc_power_w=dc_power_w,
            param_provenance=prov,
        )

    if kind == "balun":
        return Balun(
            id=sid,
            name=sname,
            fidelity=Fidelity.SPARAM,
            is_passive=True,
            z0_ohm=report.z0_ohm,
            s2p_path=s2p_field,
            insertion_loss_db=max(0.0, -report.s21_mid_db),
            vswr=max(report.vswr_in_max, report.vswr_out_max),
            param_provenance=prov,
        )

    if kind == "limiter":
        _opt_prov("iip3", iip3_dbm)
        _opt_prov("p_max_cw", p_max_cw_dbm)
        return Limiter(
            id=sid,
            name=sname,
            fidelity=Fidelity.SPARAM,
            is_passive=True,
            z0_ohm=report.z0_ohm,
            s2p_path=s2p_field,
            insertion_loss_db=max(0.0, -report.s21_mid_db),
            vswr=max(report.vswr_in_max, report.vswr_out_max),
            iip3_dbm=iip3_dbm,
            p_max_cw_dbm=p_max_cw_dbm,
            param_provenance=prov,
        )

    raise ValueError(f"Unsupported COTS kind '{kind}'.")


def write_cots_yaml(
    node: RFNode,
    output_path: Path,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Serialize a validated RFNode to clean YAML under parts/cots/."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = node.model_dump(mode="json", exclude={"s_params"}, exclude_none=True)

    def _output_relative(path: Path) -> str:
        try:
            return Path(os.path.relpath(path.resolve(), output_path.parent.resolve())).as_posix()
        except ValueError:
            return path.resolve().as_posix()

    if node.s2p_path is not None:
        payload["s2p_path"] = _output_relative(node.s2p_path)
    if node.state_s2p_paths is not None:
        payload["state_s2p_paths"] = {state: _output_relative(path) for state, path in node.state_s2p_paths.items()}
    if extra_metadata:
        payload.update(extra_metadata)
    output_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return output_path


def _prompt_optional_float(prompt_text: str) -> float | None:
    raw = input(f"{prompt_text} [unknown/blank]: ").strip()
    return None if not raw else float(raw)


def _prompt_float(prompt_text: str, default: float) -> float:
    raw = input(f"{prompt_text} [{default}]: ").strip()
    return default if not raw else float(raw)


def _format_report(report: S2PInspectionReport) -> str:
    lines = [
        f"S2P Inspection: {report.path.name} (Touchstone v{report.touchstone_version}, Z0={report.z0_ohm:.1f} Ohm)",
        f"  Span       : {report.f_min_hz / 1e6:.2f} - {report.f_max_hz / 1e6:.2f} MHz ({report.n_points} pts)",
        f"  S21 (dB)   : min={report.s21_min_db:+.2f}, mid={report.s21_mid_db:+.2f}, max={report.s21_max_db:+.2f}",
        f"  Max VSWR   : in={report.vswr_in_max:.2f}:1, out={report.vswr_out_max:.2f}:1",
        f"  Worst S12  : {report.s12_worst_db:+.2f} dB",
        f"  Stability  : min K={report.rollett_k_min:.3f}, min mu={report.mu_min:.3f}",
        f"  Passivity  : sigma_max={report.max_singular_value:.6f} (margin={report.passivity_margin:+.6f})",
    ]
    if report.noise is not None:
        rn = report.noise.rn_ohm
        lines.append(
            f"  Noise Data : Fmin=[{np.min(report.noise.f_min_db):.2f}, {np.max(report.noise.f_min_db):.2f}] dB, "
            f"Rn(SI)=[{np.min(rn):.2f}, {np.max(rn):.2f}] Ohm"
        )
    else:
        lines.append("  Noise Data : none (scalar NF fallback)")
    for w in report.warnings:
        lines.append(f"  [WARN {w.code}] {w.message}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    """CLI entrypoint for inspecting .s2p files and writing parts/cots/<part>.yaml."""
    parser = argparse.ArgumentParser(prog=prog, description="Inspect vendor .s2p files and emit validated COTS YAML.")
    parser.add_argument("source", type=Path, help="Path to .s2p file or directory of state-mapped .s2p files.")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output YAML path (default: the bundled corede/parts/cots/<id>.yaml library).")
    parser.add_argument(
        "--kind",
        choices=("lna", "filter", "switch", "dsa", "balun", "limiter"),
        default="lna",
        help="Component kind.",
    )
    parser.add_argument("--id", dest="node_id", default=None, help="Unique node ID.")
    parser.add_argument("--name", default=None, help="Human-readable part name.")
    parser.add_argument("--nf-db", type=float, default=None, help="Datasheet 50-Ohm NF (dB).")
    parser.add_argument("--iip3-dbm", type=float, default=None, help="Datasheet 50-Ohm IIP3 (dBm).")
    parser.add_argument("--iip2-dbm", type=float, default=None, help="Datasheet 50-Ohm IIP2 (dBm).")
    parser.add_argument("--p1db-dbm", type=float, default=None, help="Datasheet 50-Ohm IP1dB (dBm).")
    parser.add_argument("--p-max-cw-dbm", type=float, default=None, help="Max continuous CW power (dBm).")
    parser.add_argument("--dc-power-w", type=float, default=0.0, help="DC power dissipation (W).")
    parser.add_argument("--non-interactive", action="store_true", help="Do not prompt for missing scalars.")
    args = parser.parse_args(argv)

    is_passive = args.kind in ("filter", "switch", "dsa", "balun", "limiter")
    src = args.source
    state_paths: dict[str, Path] = {}
    if src.is_dir():
        s2p_files = sorted(path for path in src.iterdir() if path.is_file() and path.suffix.lower() == ".s2p")
        if not s2p_files:
            raise FileNotFoundError(f"No .s2p files found in directory '{src}'.")
        state_paths = {path.stem: path for path in s2p_files}
        if len({state.strip().lower() for state in state_paths}) != len(s2p_files):
            raise ValueError(f"Directory '{src}' contains duplicate .s2p state names.")
        reports = [inspect_s2p(p, is_passive=is_passive, stage_id=args.node_id) for p in s2p_files]
        primary = reports[0]
        for rep in reports:
            print(_format_report(rep))
    else:
        primary = inspect_s2p(src, is_passive=is_passive, stage_id=args.node_id)
        print(_format_report(primary))

    nf_db = args.nf_db
    iip3_dbm = args.iip3_dbm
    p1db_dbm = args.p1db_dbm
    p_max_cw_dbm = args.p_max_cw_dbm
    dc_power_w = args.dc_power_w

    if not args.non_interactive:
        if args.kind == "lna":
            if nf_db is None and primary.noise is None:
                nf_db = _prompt_optional_float("Datasheet NF (dB)")
            if iip3_dbm is None:
                iip3_dbm = _prompt_optional_float("Datasheet IIP3 (dBm)")
            if p1db_dbm is None:
                p1db_dbm = _prompt_optional_float("Datasheet IP1dB (dBm)")
            if dc_power_w == 0.0:
                dc_prompt = _prompt_optional_float("DC Power (W)")
                if dc_prompt is not None:
                    dc_power_w = dc_prompt
        if p_max_cw_dbm is None:
            p_max_cw_dbm = _prompt_optional_float("P_max,CW (dBm)")

    node = build_cots_node_from_s2p(
        primary,
        kind=args.kind,
        node_id=args.node_id,
        name=args.name,
        nf_db=nf_db,
        iip3_dbm=iip3_dbm,
        iip2_dbm=args.iip2_dbm,
        p1db_dbm=p1db_dbm,
        p_max_cw_dbm=p_max_cw_dbm,
        dc_power_w=dc_power_w,
    )
    if state_paths:
        node = node.model_copy(update={"state_s2p_paths": state_paths})
    out_path = args.output or (_DEFAULT_COTS_DIR / f"{node.id}.yaml")
    write_cots_yaml(node, out_path)
    print(f"Wrote validated COTS YAML: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
