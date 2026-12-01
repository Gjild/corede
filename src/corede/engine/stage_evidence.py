"""UI-independent stage evidence preview, attachment, part replacement, and relinking service.

Zero NiceGUI imports.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
import tempfile
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.cascade import map_single_mixer_freqs, split_domain_segments
from corede.engine.comparison import ComparisonRecord, compare_common_scenario_with_details
from corede.engine.document import DesignDocument
from corede.engine.evaluation import resolve_evaluation_grid
from corede.engine.evidence import (
    EmbeddedArtifact,
    EvidenceApplicability,
    EvidenceBinding,
    EvidenceOrigin,
)
from corede.engine.models import (
    LNA,
    AuditWarning,
    Chain,
    Fidelity,
    Filter,
    ParameterProvenance,
    RFNode,
    SwitchedBank,
    create_generic_stage,
    replace_stage_preserving_id,
)
from corede.engine.parts import FIDELITY_RANK


class StageLocalEvalSpan(BaseModel):
    """Stage-local RF/IF frequency spans evaluated for signal, image, and wideband noise."""

    stage_id: str
    domain: Literal["RF", "IF1", "IF2"]
    signal_span_hz: tuple[float, float]
    image_span_hz: tuple[float, float] | None = None
    wideband_span_hz: tuple[float, float] | None = None
    mapped_rf_span_hz: tuple[float, float] | None = None


class S2PAttachmentPreview(BaseModel):
    """Preview summary for a local Touchstone .s2p attachment before applying."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    stage_id: str
    stage_kind: str
    filename: str
    sha256: str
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
    has_noise_block: bool
    noise_f_min_hz: float | None = None
    noise_f_max_hz: float | None = None
    noise_fmin_db_range: tuple[float, float] | None = None
    noise_rn_ohm_range: tuple[float, float] | None = None
    local_span: StageLocalEvalSpan
    network_covers_signal: bool
    network_covers_image: bool | None = None
    noise_covers_signal: bool | None = None
    noise_covers_image: bool | None = None
    affected_parameters: list[str] = Field(default_factory=list)
    preserved_parameters: list[str] = Field(default_factory=list)
    active_nf_source_after: str
    warnings: list[AuditWarning] = Field(default_factory=list)


class BenchNFPreview(BaseModel):
    """Preview summary for a scoped LNA bench/EVB NF table update."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    stage_id: str
    filename: str | None = None
    sha256: str | None = None
    rows: list[tuple[float, float]]
    f_min_hz: float
    f_max_hz: float
    nf_min_db: float
    nf_max_db: float
    source_condition: Literal["matched_50ohm", "custom", "unknown"]
    source_impedance_ohm: float | None = None
    local_span: StageLocalEvalSpan
    covers_signal: bool
    covers_image: bool | None = None
    covers_wideband: bool | None = None
    active_nf_source_after: str = "nf_table"


def _find_stage(chain: Chain, stage_id: str) -> RFNode:
    for st in chain.stages:
        if st.id == stage_id:
            return st
        if isinstance(st, SwitchedBank):
            for br in st.branches:
                for sub in br.stages:
                    if sub.id == stage_id:
                        return sub
    raise KeyError(f"Stage '{stage_id}' not found in chain '{chain.name}'.")


def _replace_stage_any(chain: Chain, stage_id: str, new_stage: RFNode) -> Chain:
    if any(st.id == stage_id for st in chain.stages):
        return replace_stage_preserving_id(chain, stage_id, new_stage)
    new_stages: list[RFNode] = []
    replaced = False
    for st in chain.stages:
        if isinstance(st, SwitchedBank):
            new_branches = []
            for br in st.branches:
                br_stages = []
                for sub in br.stages:
                    if sub.id == stage_id:
                        br_stages.append(new_stage.model_copy(update={"id": stage_id}))
                        replaced = True
                    else:
                        br_stages.append(sub)
                new_branches.append(br.model_copy(update={"stages": br_stages}))
            new_stages.append(st.model_copy(update={"branches": new_branches}))
        else:
            new_stages.append(st)
    if not replaced:
        raise KeyError(f"Stage '{stage_id}' not found in chain '{chain.name}'.")
    return chain.model_copy(update={"stages": new_stages})


def _span_covers(data_span: tuple[float, float], req_span: tuple[float, float]) -> bool:
    tol_lo = 1e-9 * max(1.0, abs(req_span[0]))
    tol_hi = 1e-9 * max(1.0, abs(req_span[1]))
    return data_span[0] <= req_span[0] + tol_lo and data_span[1] >= req_span[1] - tol_hi


def resolve_stage_local_eval_span(doc: DesignDocument, stage_id: str) -> StageLocalEvalSpan:
    """Resolve the local RF/IF frequency spans seen by ``stage_id`` under ``doc.scenario``."""
    _ = _find_stage(doc.chain, stage_id)
    _, ev_grid = resolve_evaluation_grid(doc.chain, doc.scenario)
    segments, mixers, _ = split_domain_segments(doc.chain)

    seg_idx = 0
    for idx, seg in enumerate(segments):
        for st in seg.stages:
            if st.id == stage_id:
                seg_idx = idx
                break
            if isinstance(st, SwitchedBank) and any(sub.id == stage_id for br in st.branches for sub in br.stages):
                seg_idx = idx
                break

    freqs_cur = np.asarray(ev_grid, dtype=float)
    rf_span = (float(np.min(freqs_cur)), float(np.max(freqs_cur)))
    im_span: tuple[float, float] | None = None
    domain_name: Literal["RF", "IF1", "IF2"] = "RF"

    if seg_idx == 0:
        domain_name = "RF"
        sig_span = rf_span
        if mixers:
            _, f_im = map_single_mixer_freqs(freqs_cur, mixers[0], allow_nonpositive_image=True)
            pos_im = f_im[f_im > 0.0]
            if pos_im.size > 0:
                im_span = (float(np.min(pos_im)), float(np.max(pos_im)))
    else:
        for m_i in range(seg_idx):
            freqs_cur, _ = map_single_mixer_freqs(freqs_cur, mixers[m_i], allow_nonpositive_image=True)
        domain_name = "IF1" if seg_idx == 1 else "IF2"
        if any(m.lo_mode == "tuned_if" for m in mixers[:seg_idx]):
            f_center = float(np.median(freqs_cur))
            half_bw = 0.5 * float(doc.requirements.spec.rtbw_hz)
            sig_span = (max(1.0, f_center - half_bw), f_center + half_bw)
        else:
            sig_span = (float(np.min(freqs_cur)), float(np.max(freqs_cur)))

    wb_span: tuple[float, float] | None = None
    if doc.chain.adc is not None:
        if mixers and seg_idx == len(segments) - 1:
            wb_span = (1.0e6, float(doc.chain.adc.f_adc_bw_hz))
        elif not mixers:
            wb_span = (min(sig_span[0], 1.0e6), max(sig_span[1], float(doc.chain.adc.f_adc_bw_hz)))
        else:
            wb_span = sig_span

    return StageLocalEvalSpan(
        stage_id=stage_id,
        domain=domain_name,
        signal_span_hz=sig_span,
        image_span_hz=im_span,
        wideband_span_hz=wb_span,
        mapped_rf_span_hz=rf_span,
    )


def _upsert_binding(
    bindings: Sequence[EvidenceBinding],
    new_binding: EvidenceBinding,
) -> list[EvidenceBinding]:
    out: list[EvidenceBinding] = []
    replaced = False
    for b in bindings:
        if (
            b.stage_id == new_binding.stage_id
            and b.param_group == new_binding.param_group
            and (b.field_name or "") == (new_binding.field_name or "")
            and (b.state_key or "") == (new_binding.state_key or "")
        ):
            out.append(new_binding)
            replaced = True
        else:
            out.append(b)
    if not replaced:
        out.append(new_binding)
    return out


def _monotone_fidelity(cur: Fidelity, target: Fidelity) -> Fidelity:
    return target if FIDELITY_RANK[target] >= FIDELITY_RANK[cur] else cur


def _active_nf_source_label(stage: RFNode, *, has_touchstone_noise: bool) -> str:
    if stage.is_passive or stage.bypassed:
        return "passive_thermal"
    if getattr(stage, "nf_vs_freq_hz", None):
        return "nf_table"
    if has_touchstone_noise:
        return "touchstone_noise"
    return "scalar_nf"


def preview_s2p_attachment(
    doc: DesignDocument,
    stage_id: str,
    raw_bytes: bytes,
    filename: str,
) -> S2PAttachmentPreview:
    """Inspect and validate a local .s2p file against ``stage_id`` without mutating ``doc``."""
    if Path(filename).suffix.lower() != ".s2p":
        raise ValueError(f"Expected a .s2p Touchstone file, got '{filename}'.")
    stage = _find_stage(doc.chain, stage_id)
    if not hasattr(stage, "s2p_path"):
        raise ValueError(f"Stage '{stage_id}' ({stage.kind}) does not support .s2p attachments.")

    from corede.tools.import_s2p import inspect_s2p

    sha = hashlib.sha256(raw_bytes).hexdigest()
    with tempfile.TemporaryDirectory(prefix="corede_s2p_preview_") as td:
        tmp_path = Path(td) / (Path(filename).name or "upload.s2p")
        tmp_path.write_bytes(raw_bytes)
        rep = inspect_s2p(tmp_path, is_passive=stage.is_passive, stage_id=stage_id)

    local_span = resolve_stage_local_eval_span(doc, stage_id)
    net_span = (float(rep.f_min_hz), float(rep.f_max_hz))
    net_cov_sig = _span_covers(net_span, local_span.signal_span_hz)
    net_cov_im = _span_covers(net_span, local_span.image_span_hz) if local_span.image_span_hz is not None else None

    has_noise = rep.noise is not None
    noise_span: tuple[float, float] | None = None
    noise_cov_sig: bool | None = None
    noise_cov_im: bool | None = None
    fmin_rng: tuple[float, float] | None = None
    rn_rng: tuple[float, float] | None = None
    if rep.noise is not None:
        nf_freqs = rep.noise.freqs_hz
        noise_span = (float(np.min(nf_freqs)), float(np.max(nf_freqs)))
        noise_cov_sig = _span_covers(noise_span, local_span.signal_span_hz)
        noise_cov_im = _span_covers(noise_span, local_span.image_span_hz) if local_span.image_span_hz is not None else None
        fmin_rng = (float(np.min(rep.noise.f_min_db)), float(np.max(rep.noise.f_min_db)))
        rn_rng = (float(np.min(rep.noise.rn_ohm)), float(np.max(rep.noise.rn_ohm)))

    affected = ["s_params"]
    if has_noise and not stage.is_passive and not getattr(stage, "nf_vs_freq_hz", None):
        affected.append("nf")
    preserved = [
        k for k in ("iip3", "iip2", "p1db", "p_max_cw", "dc_power", "nf") if k not in affected
    ]

    return S2PAttachmentPreview(
        stage_id=stage_id,
        stage_kind=stage.kind,
        filename=Path(filename).name or "upload.s2p",
        sha256=sha,
        touchstone_version=rep.touchstone_version,
        z0_ohm=rep.z0_ohm,
        f_min_hz=rep.f_min_hz,
        f_max_hz=rep.f_max_hz,
        n_points=rep.n_points,
        s21_min_db=rep.s21_min_db,
        s21_mid_db=rep.s21_mid_db,
        s21_max_db=rep.s21_max_db,
        vswr_in_max=rep.vswr_in_max,
        vswr_out_max=rep.vswr_out_max,
        s12_worst_db=rep.s12_worst_db,
        rollett_k_min=rep.rollett_k_min,
        mu_min=rep.mu_min,
        max_singular_value=rep.max_singular_value,
        passivity_margin=rep.passivity_margin,
        has_noise_block=has_noise,
        noise_f_min_hz=noise_span[0] if noise_span else None,
        noise_f_max_hz=noise_span[1] if noise_span else None,
        noise_fmin_db_range=fmin_rng,
        noise_rn_ohm_range=rn_rng,
        local_span=local_span,
        network_covers_signal=net_cov_sig,
        network_covers_image=net_cov_im,
        noise_covers_signal=noise_cov_sig,
        noise_covers_image=noise_cov_im,
        affected_parameters=affected,
        preserved_parameters=preserved,
        active_nf_source_after=_active_nf_source_label(stage, has_touchstone_noise=has_noise),
        warnings=list(rep.warnings),
    )


def apply_s2p_same_part(
    doc: DesignDocument,
    stage_id: str,
    raw_bytes: bytes,
    filename: str,
    *,
    gain_delta_db: float | None = None,
    evidence_origin: EvidenceOrigin | None = None,
    note: str | None = None,
) -> tuple[DesignDocument, S2PAttachmentPreview]:
    """Attach a local .s2p file to ``stage_id`` as same-part small-signal evidence.

    Preserves ``stage.id``, ``part_number``, and all unrelated nonlinear/power ratings
    with their original ``ParameterProvenance``.
    """
    preview = preview_s2p_attachment(doc, stage_id, raw_bytes, filename)
    stage = _find_stage(doc.chain, stage_id)

    art = EmbeddedArtifact.from_bytes(
        raw_bytes,
        artifact_id=f"art_{preview.sha256[:12]}",
        original_filename=preview.filename,
        extension=".s2p",
    )
    artifacts = dict(doc.artifacts)
    artifacts[art.artifact_id] = art

    eff_is_synthetic = evidence_origin == "synthetic"
    eff_sp_src: Literal["sparam", "synthetic_demo"] = "synthetic_demo" if eff_is_synthetic else "sparam"

    # Preserve unrelated parameter provenances explicitly
    prov: dict[str, ParameterProvenance] = {
        grp: stage.get_param_provenance(grp)
        for grp in ("s_params", "nf", "iip3", "iip2", "p1db", "p_max_cw", "dc_power")
    }
    prov["s_params"] = ParameterProvenance(
        source=eff_sp_src,
        origin=preview.filename,
        freq_span_hz=(preview.f_min_hz, preview.f_max_hz),
        is_synthetic=eff_is_synthetic,
        note=note,
    )

    bindings = [
        binding for binding in doc.evidence_bindings
        if not (binding.stage_id == stage_id and binding.param_group == "nf" and binding.field_name == "s2p_path")
    ]
    bindings = _upsert_binding(
        bindings,
        EvidenceBinding(
            stage_id=stage_id,
            param_group="s_params",
            field_name="s2p_path",
            artifact_id=art.artifact_id,
            source=eff_sp_src,
            applicability=EvidenceApplicability(freq_span_hz=(preview.f_min_hz, preview.f_max_hz), note=note),
            is_synthetic=eff_is_synthetic,
            evidence_origin=evidence_origin,
            note=note or f"Same-part Touchstone .s2p ({preview.filename})",
        ),
    )

    if preview.has_noise_block and not stage.is_passive and preview.noise_f_min_hz is not None and preview.noise_f_max_hz is not None:
        if not getattr(stage, "nf_vs_freq_hz", None):
            prov["nf"] = ParameterProvenance(
                source=eff_sp_src,
                origin=preview.filename,
                freq_span_hz=(preview.noise_f_min_hz, preview.noise_f_max_hz),
                is_synthetic=eff_is_synthetic,
                note=note,
            )
        bindings = _upsert_binding(
            bindings,
            EvidenceBinding(
                stage_id=stage_id,
                param_group="nf",
                field_name="s2p_path",
                artifact_id=art.artifact_id,
                source=eff_sp_src,
                applicability=EvidenceApplicability(freq_span_hz=(preview.noise_f_min_hz, preview.noise_f_max_hz), note=note),
                is_synthetic=eff_is_synthetic,
                evidence_origin=evidence_origin,
                note=note or f"Touchstone noise parameters ({preview.filename})",
            ),
        )
    elif prov["nf"].source == "sparam":
        prov["nf"] = ParameterProvenance(
            source="estimated" if getattr(stage, "nf_db", None) is not None else "unknown",
            note="Replacement Touchstone file contains no noise parameters.",
        )

    updates: dict[str, Any] = {
        "fidelity": _monotone_fidelity(stage.fidelity, Fidelity.SPARAM),
        "s2p_path": Path(preview.filename),
        "s_params": None,
        "z0_ohm": preview.z0_ohm,
        "param_provenance": prov,
    }
    if gain_delta_db is not None:
        updates["gain_delta_db"] = float(gain_delta_db)
    if stage.is_passive:
        if hasattr(stage, "vswr"):
            updates["vswr"] = max(preview.vswr_in_max, preview.vswr_out_max)
    else:
        if hasattr(stage, "vswr_in"):
            updates["vswr_in"] = preview.vswr_in_max
        if hasattr(stage, "vswr_out"):
            updates["vswr_out"] = preview.vswr_out_max
        if hasattr(stage, "s12_db"):
            updates["s12_db"] = preview.s12_worst_db

    # Bypass scalar-gain overwrite guard via model_validate on updated dump when s_params/s2p_path changes
    merged = stage.model_dump(mode="python")
    merged.update(updates)
    new_stage = type(stage).model_validate(merged)
    new_chain = _replace_stage_any(doc.chain, stage_id, new_stage)
    new_doc = doc.model_copy(
        update={
            "chain": new_chain,
            "artifacts": artifacts,
            "evidence_bindings": bindings,
        }
    )
    return new_doc, preview


def apply_part_replacement(
    doc: DesignDocument,
    stage_id: str,
    *,
    new_name: str,
    part_number: str | None = None,
    raw_s2p_bytes: bytes | None = None,
    s2p_filename: str | None = None,
    scalar_ratings: Mapping[str, float | None] | None = None,
    carry_forward_estimates: Sequence[str] = (),
    evidence_origin: EvidenceOrigin | None = None,
    note: str | None = None,
) -> DesignDocument:
    """Explicitly replace the part at logical position ``stage_id`` while preserving ``stage_id``.

    Missing nonlinear/power ratings remain ``None`` with provenance ``unknown`` unless
    explicitly listed in ``carry_forward_estimates`` (tagged ``estimated``).
    """
    old_stage = _find_stage(doc.chain, stage_id)
    ratings = dict(scalar_ratings or {})
    carry_set = set(carry_forward_estimates)

    # Clear prior stage bindings for stage_id
    bindings = [b for b in doc.evidence_bindings if b.stage_id != stage_id]
    artifacts = dict(doc.artifacts)

    if raw_s2p_bytes is not None:
        from corede.tools.import_s2p import build_cots_node_from_s2p, inspect_s2p

        if not s2p_filename or Path(s2p_filename).suffix.lower() != ".s2p":
            raise ValueError("Part replacement with .s2p requires a valid .s2p filename.")
        with tempfile.TemporaryDirectory(prefix="corede_s2p_rep_") as td:
            tmp_path = Path(td) / (Path(s2p_filename).name or "part.s2p")
            tmp_path.write_bytes(raw_s2p_bytes)
            rep = inspect_s2p(tmp_path, is_passive=old_stage.is_passive, stage_id=stage_id)

        sha = hashlib.sha256(raw_s2p_bytes).hexdigest()
        art = EmbeddedArtifact.from_bytes(
            raw_s2p_bytes,
            artifact_id=f"art_{sha[:12]}",
            original_filename=Path(s2p_filename).name,
            extension=".s2p",
        )
        artifacts[art.artifact_id] = art

        kind = old_stage.kind if old_stage.kind in ("lna", "filter", "switch", "dsa", "balun", "limiter") else "lna"
        new_node = build_cots_node_from_s2p(
            rep,
            kind=kind,
            node_id=stage_id,
            name=new_name.strip() or part_number or stage_id,
            nf_db=ratings.get("nf_db"),
            iip3_dbm=ratings.get("iip3_dbm"),
            iip2_dbm=ratings.get("iip2_dbm"),
            p1db_dbm=ratings.get("p1db_dbm"),
            p_max_cw_dbm=ratings.get("p_max_cw_dbm"),
            dc_power_w=float(ratings.get("dc_power_w") or 0.0),
            s2p_ref_path=Path(art.original_filename),
        )
        prov = dict(new_node.param_provenance)
        extra_upd: dict[str, Any] = {"part_number": part_number or None}
        for grp, field in (
            ("iip3", "iip3_dbm"),
            ("iip2", "iip2_dbm"),
            ("p1db", "p1db_dbm"),
            ("p_max_cw", "p_max_cw_dbm"),
            ("nf", "nf_db"),
        ):
            if ratings.get(field) is None and grp in carry_set and hasattr(old_stage, field):
                old_val = getattr(old_stage, field, None)
                if old_val is not None:
                    extra_upd[field] = float(old_val)
                    prov[grp] = ParameterProvenance(
                        source="estimated",
                        origin="carried_forward_estimate",
                        note="Explicitly carried forward as estimate on part replacement.",
                    )
        extra_upd["param_provenance"] = prov
        new_node = new_node.model_copy(update=extra_upd)
        bindings.append(
            EvidenceBinding(
                stage_id=stage_id,
                param_group="s_params",
                field_name="s2p_path",
                artifact_id=art.artifact_id,
                source="synthetic_demo" if evidence_origin == "synthetic" else "sparam",
                applicability=EvidenceApplicability(freq_span_hz=(rep.f_min_hz, rep.f_max_hz), note=note),
                is_synthetic=(evidence_origin == "synthetic"),
                evidence_origin=evidence_origin,
                note=note or f"Part replacement ({new_node.name})",
            )
        )
        if rep.noise is not None and not new_node.is_passive:
            bindings.append(
                EvidenceBinding(
                    stage_id=stage_id,
                    param_group="nf",
                    field_name="s2p_path",
                    artifact_id=art.artifact_id,
                    source="synthetic_demo" if evidence_origin == "synthetic" else "sparam",
                    applicability=EvidenceApplicability(
                        freq_span_hz=(float(np.min(rep.noise.freqs_hz)), float(np.max(rep.noise.freqs_hz))),
                        note=note,
                    ),
                    is_synthetic=(evidence_origin == "synthetic"),
                    evidence_origin=evidence_origin,
                    note=note,
                )
            )
    else:
        f_lo = float(doc.scenario.f_min_hz or (doc.scenario.freqs_hz or [2.1e9])[0])
        f_hi = float(doc.scenario.f_max_hz or (doc.scenario.freqs_hz or [2.3e9])[-1])
        base_node = create_generic_stage(old_stage.kind, stage_id, f_min_hz=f_lo, f_max_hz=f_hi)
        prov = {}
        upd: dict[str, Any] = {
            "name": new_name.strip() or part_number or stage_id,
            "part_number": part_number or None,
            "fidelity": Fidelity.DATASHEET if ratings else Fidelity.ESTIMATED,
        }
        for grp, field in (
            ("s_params", "gain_db"),
            ("nf", "nf_db"),
            ("iip3", "iip3_dbm"),
            ("iip2", "iip2_dbm"),
            ("p1db", "p1db_dbm"),
            ("p_max_cw", "p_max_cw_dbm"),
            ("dc_power", "dc_power_w"),
        ):
            if not hasattr(base_node, field):
                continue
            if ratings.get(field) is not None:
                upd[field] = float(ratings[field])  # type: ignore[arg-type]
                prov[grp] = ParameterProvenance(source="datasheet", origin="part_replacement")
            elif grp in carry_set and hasattr(old_stage, field) and getattr(old_stage, field) is not None:
                upd[field] = float(getattr(old_stage, field))
                prov[grp] = ParameterProvenance(
                    source="estimated",
                    origin="carried_forward_estimate",
                    note="Explicitly carried forward as estimate on part replacement.",
                )
            elif field in ("iip3_dbm", "iip2_dbm", "p1db_dbm", "p_max_cw_dbm"):
                upd[field] = None
                prov[grp] = ParameterProvenance(source="unknown", note="Not supplied on part replacement.")
            else:
                prov[grp] = ParameterProvenance(source="estimated", origin="generic_default")
        upd["param_provenance"] = prov
        new_node = base_node.model_copy(update=upd)

    new_chain = _replace_stage_any(doc.chain, stage_id, new_node)
    return doc.model_copy(
        update={
            "chain": new_chain,
            "artifacts": artifacts,
            "evidence_bindings": bindings,
        }
    )


def apply_scalar_datasheet_update(
    doc: DesignDocument,
    stage_id: str,
    updates: Mapping[str, float | complex],
    *,
    clear_fields: Sequence[str] = (),
    source: Literal["datasheet", "estimated", "evb_measured", "unknown"] = "datasheet",
    note: str | None = None,
) -> DesignDocument:
    """Update scalar datasheet ratings on ``stage_id`` while preserving untouched provenances."""
    stage = _find_stage(doc.chain, stage_id)
    prov: dict[str, ParameterProvenance] = {
        grp: stage.get_param_provenance(grp)
        for grp in ("s_params", "nf", "iip3", "iip2", "p1db", "p_max_cw", "dc_power")
    }
    field_to_group = {
        "gain_db": "s_params",
        "insertion_loss_db": "s_params",
        "conversion_gain_db": "s_params",
        "gain_delta_db": "s_params",
        "nf_db": "nf",
        "f_min_db": "nf",
        "gamma_opt": "nf",
        "rn_ohm": "nf",
        "iip3_dbm": "iip3",
        "iip2_dbm": "iip2",
        "p1db_dbm": "p1db",
        "p_max_cw_dbm": "p_max_cw",
        "dc_power_w": "dc_power",
    }

    upd_dict: dict[str, Any] = {}
    for fn, val in updates.items():
        if not hasattr(stage, fn):
            continue
        if isinstance(val, complex):
            upd_dict[fn] = complex(val)
        elif isinstance(val, int) and not isinstance(val, bool):
            upd_dict[fn] = int(val)
        else:
            upd_dict[fn] = float(val)
        grp = field_to_group.get(fn)
        if grp is not None and not (grp == "s_params" and stage.is_sparam_backed):
            prov[grp] = ParameterProvenance(source=source, origin="datasheet_scalar_update", note=note)

    for fn in clear_fields:
        if not hasattr(stage, fn):
            continue
        upd_dict[fn] = None
        grp = field_to_group.get(fn)
        if grp is not None:
            prov[grp] = ParameterProvenance(source="unknown", note="Explicitly cleared.")

    upd_dict["param_provenance"] = prov
    if source == "datasheet" and upd_dict:
        upd_dict["fidelity"] = _monotone_fidelity(stage.fidelity, Fidelity.DATASHEET)

    new_stage = stage.model_copy(update=upd_dict)
    return doc.model_copy(update={"chain": _replace_stage_any(doc.chain, stage_id, new_stage)})


def parse_nf_table_csv_bytes(raw_bytes: bytes) -> list[tuple[float, float]]:
    """Parse 2-column frequency/NF CSV bytes into strictly sorted ``(freq_hz, nf_db)`` rows."""
    text = raw_bytes.decode("utf-8")
    rows: list[tuple[float, float]] = []
    mult = 1.0
    first_row = True
    reader = csv.reader(io.StringIO(text))
    for raw_row in reader:
        cells = [c.strip() for c in raw_row if c.strip()]
        if not cells or cells[0].startswith("#"):
            continue
        if len(cells) < 2:
            raise ValueError(f"Expected 2 columns (freq, nf_db) in bench NF CSV, got: {cells!r}.")
        if first_row:
            first_row = False
            try:
                f0 = float(cells[0])
                v0 = float(cells[1])
                rows.append((f0, v0))
            except ValueError:
                h = cells[0].lower()
                mult = 1e9 if "ghz" in h else (1e6 if "mhz" in h else (1e3 if "khz" in h else 1.0))
            continue
        rows.append((float(cells[0]) * mult, float(cells[1])))
    if len(rows) < 2:
        raise ValueError("Bench NF table must contain at least 2 frequency points.")
    rows.sort(key=lambda pair: pair[0])
    for i, (f_hz, nf_db) in enumerate(rows):
        if not (math.isfinite(f_hz) and f_hz > 0.0 and math.isfinite(nf_db) and nf_db >= 0.0):
            raise ValueError(f"Invalid bench NF row ({f_hz}, {nf_db}): frequency must be > 0 and NF >= 0.")
        if i > 0 and f_hz <= rows[i - 1][0]:
            raise ValueError(f"Bench NF table contains duplicate or non-increasing frequency {f_hz} Hz.")
    return rows


def preview_bench_nf_update(
    doc: DesignDocument,
    stage_id: str,
    rows: Sequence[tuple[float, float]],
    *,
    source_condition: Literal["matched_50ohm", "custom", "unknown"],
    source_impedance_ohm: float | None = None,
    raw_csv_bytes: bytes | None = None,
    csv_filename: str | None = None,
) -> BenchNFPreview:
    """Validate and preview a scoped LNA bench/EVB NF table update without mutating ``doc``."""
    stage = _find_stage(doc.chain, stage_id)
    if not isinstance(stage, LNA):
        raise ValueError(
            f"Bench/EVB NF table updates apply only to LNA stages; '{stage_id}' is '{stage.kind}' "
            "(passive filter NF follows modeled loss and physical temperature)."
        )
    if source_condition == "custom" and (source_impedance_ohm is None or source_impedance_ohm <= 0.0):
        raise ValueError("Custom source condition requires a positive source_impedance_ohm.")
    if len(rows) < 2:
        raise ValueError("Bench NF table requires at least 2 (freq_hz, nf_db) points.")
    sorted_rows = sorted(((float(f), float(nf)) for f, nf in rows), key=lambda p: p[0])
    for i, (f_hz, nf_db) in enumerate(sorted_rows):
        if not (math.isfinite(f_hz) and f_hz > 0.0 and math.isfinite(nf_db) and nf_db >= 0.0):
            raise ValueError(f"Invalid bench NF row ({f_hz}, {nf_db}).")
        if i > 0 and f_hz <= sorted_rows[i - 1][0]:
            raise ValueError(f"Duplicate or non-increasing frequency {f_hz} Hz in bench NF table.")

    local_span = resolve_stage_local_eval_span(doc, stage_id)
    tbl_span = (sorted_rows[0][0], sorted_rows[-1][0])
    cov_sig = _span_covers(tbl_span, local_span.signal_span_hz)
    cov_im = _span_covers(tbl_span, local_span.image_span_hz) if local_span.image_span_hz is not None else None
    cov_wb = _span_covers(tbl_span, local_span.wideband_span_hz) if local_span.wideband_span_hz is not None else None

    eff_z0 = 50.0 if source_condition == "matched_50ohm" else (float(source_impedance_ohm) if source_condition == "custom" else None)
    sha = hashlib.sha256(raw_csv_bytes).hexdigest() if raw_csv_bytes is not None else None
    nf_vals = [v for _, v in sorted_rows]

    return BenchNFPreview(
        stage_id=stage_id,
        filename=Path(csv_filename).name if csv_filename else None,
        sha256=sha,
        rows=sorted_rows,
        f_min_hz=tbl_span[0],
        f_max_hz=tbl_span[1],
        nf_min_db=float(min(nf_vals)),
        nf_max_db=float(max(nf_vals)),
        source_condition=source_condition,
        source_impedance_ohm=eff_z0,
        local_span=local_span,
        covers_signal=cov_sig,
        covers_image=cov_im,
        covers_wideband=cov_wb,
    )


def apply_bench_nf_update(
    doc: DesignDocument,
    stage_id: str,
    rows: Sequence[tuple[float, float]],
    *,
    source_condition: Literal["matched_50ohm", "custom", "unknown"],
    source_impedance_ohm: float | None = None,
    raw_csv_bytes: bytes | None = None,
    csv_filename: str | None = None,
    note: str | None = None,
    evidence_origin: Literal["measured", "modeled", "synthetic", "engineering_judgment", "unknown"] | None = None,
    is_synthetic: bool = False,
) -> tuple[DesignDocument, BenchNFPreview]:
    """Apply a scoped bench/EVB NF table update to an LNA stage with source applicability."""
    preview = preview_bench_nf_update(
        doc,
        stage_id,
        rows,
        source_condition=source_condition,
        source_impedance_ohm=source_impedance_ohm,
        raw_csv_bytes=raw_csv_bytes,
        csv_filename=csv_filename,
    )
    stage = _find_stage(doc.chain, stage_id)
    assert isinstance(stage, LNA)

    artifacts = dict(doc.artifacts)
    art_id: str | None = None
    if raw_csv_bytes is not None:
        fname = preview.filename or f"{stage_id}_nf.csv"
        sha = preview.sha256 or hashlib.sha256(raw_csv_bytes).hexdigest()
        art = EmbeddedArtifact.from_bytes(
            raw_csv_bytes,
            artifact_id=f"art_{sha[:12]}",
            original_filename=fname,
            extension=".csv",
        )
        artifacts[art.artifact_id] = art
        art_id = art.artifact_id

    eff_is_synthetic = bool(is_synthetic or evidence_origin == "synthetic")
    eff_source: Literal["synthetic_demo", "evb_measured", "estimated", "unknown"]
    if eff_is_synthetic:
        eff_source = "synthetic_demo"
    elif evidence_origin in (None, "measured"):
        eff_source = "evb_measured"
    elif evidence_origin == "unknown":
        eff_source = "unknown"
    else:
        eff_source = "estimated"
    eff_fidelity = (
        _monotone_fidelity(stage.fidelity, Fidelity.EVB_MEASURED)
        if eff_source == "evb_measured" else stage.fidelity
    )

    prov: dict[str, ParameterProvenance] = {
        grp: stage.get_param_provenance(grp)
        for grp in ("s_params", "nf", "iip3", "iip2", "p1db", "p_max_cw", "dc_power")
    }
    prov["nf"] = ParameterProvenance(
        source=eff_source,
        origin=preview.filename or f"bench_nf ({source_condition})",
        freq_span_hz=(preview.f_min_hz, preview.f_max_hz),
        is_synthetic=eff_is_synthetic,
        note=note,
    )

    bindings = _upsert_binding(
        doc.evidence_bindings,
        EvidenceBinding(
            stage_id=stage_id,
            param_group="nf",
            field_name="nf_vs_freq_hz",
            artifact_id=art_id,
            source=eff_source,
            applicability=EvidenceApplicability(
                freq_span_hz=(preview.f_min_hz, preview.f_max_hz),
                source_condition=source_condition,
                source_impedance_ohm=preview.source_impedance_ohm,
                note=note,
            ),
            is_synthetic=eff_is_synthetic,
            evidence_origin=evidence_origin,
            note=note or f"Bench NF table ({source_condition})",
        ),
    )

    new_stage = stage.model_copy(
        update={
            "fidelity": eff_fidelity,
            "nf_vs_freq_hz": list(preview.rows),
            "nf_table_source_condition": source_condition,
            "nf_table_source_z0_ohm": preview.source_impedance_ohm,
            "param_provenance": prov,
        }
    )
    new_chain = _replace_stage_any(doc.chain, stage_id, new_stage)
    new_doc = doc.model_copy(
        update={
            "chain": new_chain,
            "artifacts": artifacts,
            "evidence_bindings": bindings,
        }
    )
    return new_doc, preview


def preview_evidence_impact(before_doc: DesignDocument, after_doc: DesignDocument) -> ComparisonRecord:
    """Compare ``before_doc`` and ``after_doc`` under identical scenario & targets."""
    cmp_rec, *_ = compare_common_scenario_with_details(
        before_doc,
        after_doc,
        common_scenario=before_doc.scenario,
        governing_targets=before_doc.requirements,
        embed_snapshots=False,
    )
    return cmp_rec


class ADCS1PPreview(BaseModel):
    """Inspection result for attaching a 1-port Touchstone (.s1p) ADC load file."""

    model_config = ConfigDict(extra="forbid")

    filename: str
    f_min_hz: float
    f_max_hz: float
    n_points: int
    max_s11_mag: float
    covers_adc_bw: bool
    warnings: list[str] = Field(default_factory=list)


def preview_adc_s1p(
    doc: DesignDocument,
    raw_bytes: bytes,
    filename: str,
) -> ADCS1PPreview:
    """Validate and inspect a 1-port Touchstone .s1p file for ``doc.chain.adc``."""
    if doc.chain.adc is None:
        raise ValueError("DesignDocument.chain has no ADC attached.")
    import skrf as rf

    with tempfile.TemporaryDirectory(prefix="corede_s1p_") as td:
        p = Path(td) / (Path(filename).name or "adc_load.s1p")
        p.write_bytes(raw_bytes)
        net = rf.Network(str(p))
        if net.number_of_ports != 1:
            raise ValueError(f"Expected 1-port Touchstone (.s1p), got {net.number_of_ports} ports.")
        s = np.asarray(net.s, dtype=complex)
        if not np.all(np.isfinite(s)):
            raise ValueError(f"Touchstone .s1p '{filename}' contains non-finite S11 values.")
        max_s11 = float(np.max(np.abs(s[:, 0, 0])))
        if max_s11 > 1.0 + 1e-6:
            raise ValueError(
                f"Passive ADC .s1p '{filename}' violates |S11| <= 1 (max |S11| = {max_s11:.4f})."
            )
        f_hz = np.asarray(net.f, dtype=float)
        f_min_hz = float(np.min(f_hz))
        f_max_hz = float(np.max(f_hz))
        adc_bw = float(doc.chain.adc.f_adc_bw_hz)
        covers = f_min_hz <= 1e6 and f_max_hz >= adc_bw
        warnings: list[str] = []
        if f_max_hz < adc_bw:
            warnings.append(
                f"S1P max frequency ({f_max_hz / 1e6:.2f} MHz) is below ADC bandwidth ({adc_bw / 1e6:.2f} MHz); "
                "OOB values will clamp."
            )
        return ADCS1PPreview(
            filename=Path(filename).name or "adc_load.s1p",
            f_min_hz=f_min_hz,
            f_max_hz=f_max_hz,
            n_points=int(f_hz.size),
            max_s11_mag=max_s11,
            covers_adc_bw=covers,
            warnings=warnings,
        )


def apply_adc_s1p(
    doc: DesignDocument,
    raw_bytes: bytes,
    filename: str,
    *,
    evidence_origin: EvidenceOrigin | None = None,
    note: str | None = None,
) -> tuple[DesignDocument, ADCS1PPreview]:
    """Embed a verified 1-port .s1p artifact onto ``doc.chain.adc``."""
    preview = preview_adc_s1p(doc, raw_bytes, filename)
    adc = doc.chain.adc
    assert adc is not None
    art = EmbeddedArtifact.from_bytes(
        raw_bytes,
        artifact_id=f"art_{hashlib.sha256(raw_bytes).hexdigest()[:12]}",
        original_filename=preview.filename,
        extension=".s1p",
    )
    artifacts = dict(doc.artifacts)
    artifacts[art.artifact_id] = art
    eff_is_synthetic = evidence_origin == "synthetic"
    bindings = _upsert_binding(
        doc.evidence_bindings,
        EvidenceBinding(
            stage_id=adc.id,
            param_group="s1p",
            field_name="s1p_path",
            artifact_id=art.artifact_id,
            source="synthetic_demo" if eff_is_synthetic else "measured_s2p",
            applicability=EvidenceApplicability(freq_span_hz=(preview.f_min_hz, preview.f_max_hz), note=note),
            is_synthetic=eff_is_synthetic,
            evidence_origin=evidence_origin,
            note=note or f"Embedded ADC S1P {preview.filename}",
        ),
    )
    new_adc = adc.model_copy(
        update={
            "s1p_path": Path(preview.filename),
            "fidelity": _monotone_fidelity(adc.fidelity, Fidelity.SPARAM),
        }
    )
    new_chain = doc.chain.model_copy(update={"adc": new_adc})
    new_doc = doc.model_copy(
        update={
            "chain": new_chain,
            "artifacts": artifacts,
            "evidence_bindings": bindings,
        }
    )
    return new_doc, preview


def relink_stage_artifact(
    doc: DesignDocument,
    stage_id: str,
    field_name: str,
    raw_bytes: bytes,
    filename: str,
    *,
    state_key: str | None = None,
) -> DesignDocument:
    """Relink a missing external legacy artifact on ``stage_id`` by embedding verified bytes."""
    stage = _find_stage(doc.chain, stage_id)
    ext = Path(filename).suffix.lower()
    if ext == ".s2p":
        from corede.tools.import_s2p import inspect_s2p

        with tempfile.TemporaryDirectory(prefix="corede_relink_") as td:
            p = Path(td) / (Path(filename).name or "relink.s2p")
            p.write_bytes(raw_bytes)
            inspect_s2p(p, is_passive=stage.is_passive, stage_id=stage_id)

    art = EmbeddedArtifact.from_bytes(
        raw_bytes,
        artifact_id=f"art_{hashlib.sha256(raw_bytes).hexdigest()[:12]}",
        original_filename=Path(filename).name or f"relink{ext}",
        extension=ext,
    )
    artifacts = dict(doc.artifacts)
    artifacts[art.artifact_id] = art

    param_group = "s_params" if field_name in ("s2p_path", "state_s2p_paths", "evb_deembedded_thru") else ("s1p" if field_name == "s1p_path" else "evb_source")
    bindings = _upsert_binding(
        doc.evidence_bindings,
        EvidenceBinding(
            stage_id=stage_id,
            param_group=param_group,
            field_name=field_name,
            state_key=state_key,
            artifact_id=art.artifact_id,
            source=str(stage.fidelity.value).lower(),
            note=f"Relinked {art.original_filename}",
        ),
    )

    if field_name == "state_s2p_paths" and state_key is not None:
        smap = dict(getattr(stage, "state_s2p_paths", None) or {})
        smap[state_key] = Path(art.original_filename)
        merged = stage.model_dump(mode="python")
        merged["state_s2p_paths"] = smap
        new_stage = type(stage).model_validate(merged)
    else:
        merged = stage.model_dump(mode="python")
        merged[field_name] = Path(art.original_filename)
        new_stage = type(stage).model_validate(merged)

    return doc.model_copy(
        update={
            "chain": _replace_stage_any(doc.chain, stage_id, new_stage),
            "artifacts": artifacts,
            "evidence_bindings": bindings,
        }
    )
