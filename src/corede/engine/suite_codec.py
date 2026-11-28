"""Strict SystemSuite JSON codec, portable asset import, and 3-tier identity.

Zero NiceGUI imports.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
import uuid

from corede.engine.document import (
    DesignDocument,
    _normalize_v1_design_payload,
    json_restore,
    json_safe,
)
from corede.engine.evidence import (
    KNOWN_ARTIFACT_PATH_FIELDS,
    EmbeddedArtifact,
    EvidenceApplicability,
    EvidenceBinding,
    EvidenceOrigin,
    _binding_field,
)
from corede.engine.identity import canonical_digest, get_solver_version, normalize_v1_chain_dump
from corede.engine.models import Chain, RFNode, SwitchedBank
from corede.engine.suite_models import (
    OperatingConfiguration,
    ReceiverDefinition,
    SystemSuite,
    UnresolvedAssetEntry,
)

_ENGINE_DIR = Path(__file__).resolve().parent


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key '{k}' is forbidden.")
        out[k] = v
    return out


def _reject_nonfinite_constant(const: str) -> Any:
    raise ValueError(f"Non-finite JSON constant '{const}' is forbidden.")


def _assert_all_finite_numbers(obj: Any) -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite or overflowed numeric value '{obj}' is forbidden.")
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_all_finite_numbers(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_all_finite_numbers(v)


def parse_strict_json(raw_text: str) -> Any:
    """Parse JSON strictly, rejecting duplicate keys, NaN/Inf constants, and numeric overflows."""
    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_constant,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON: {exc}") from exc
    _assert_all_finite_numbers(parsed)
    return parsed


def get_solver_code_revision() -> str:
    """Compute deterministic revision covering package version and engine source files."""
    h = hashlib.sha256()
    h.update(get_solver_version().encode("utf-8"))
    for py_path in sorted(_ENGINE_DIR.glob("*.py")):
        h.update(py_path.name.encode("utf-8"))
        h.update(py_path.read_bytes())
    return f"{get_solver_version()}+{h.hexdigest()[:12]}"


def _verify_workspace_containment(candidate: Path, workspace_root: Path) -> Path:
    root = workspace_root.resolve(strict=True)
    if not candidate.is_absolute():
        if any(part == ".." for part in candidate.parts):
            raise ValueError(f"Path traversal ('..') escapes workspace directory '{root}': {candidate}")
        cand = root / candidate
    else:
        cand = candidate

    probe = cand
    while True:
        if probe.exists() or probe.is_symlink():
            resolved_probe = probe.resolve(strict=False)
            if not resolved_probe.is_relative_to(root):
                raise ValueError(f"Path '{candidate}' escapes workspace directory '{root}'.")
        if probe == root or probe.parent == probe:
            break
        probe = probe.parent

    resolved = cand.resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path '{candidate}' escapes workspace directory '{root}'.")
    return resolved


def _param_group_for_attr(attr: str) -> str:
    if attr in ("s2p_path", "state_s2p_paths", "evb_deembedded_thru"):
        return "s_params"
    if attr == "s1p_path":
        return "s1p"
    return "evb_source"


def import_design_into_suite(
    source: Path | str,
    *,
    definition_id: str,
    label: str | None = None,
    workspace_root: Path | str | None = None,
    source_dir: Path | str | None = None,
) -> tuple[ReceiverDefinition, list[UnresolvedAssetEntry]]:
    """Import a standalone .corede.json design as an embedded ReceiverDefinition.

    Resolves relative external locators against ``source_dir`` (or ``source.parent`` when
    ``source`` is a Path), enforces optional ``workspace_root`` containment before reading
    bytes, and records missing/unresolvable assets as explicit ``UnresolvedAssetEntry`` items.
    """
    eff_source_dir: Path | None = Path(source_dir) if source_dir is not None else None
    if isinstance(source, Path):
        raw_text = source.read_text(encoding="utf-8")
        if eff_source_dir is None:
            eff_source_dir = source.parent
    else:
        s = str(source)
        if not s.lstrip().startswith("{") and Path(s).exists():
            p = Path(s)
            raw_text = p.read_text(encoding="utf-8")
            if eff_source_dir is None:
                eff_source_dir = p.parent
        else:
            raw_text = s

    parsed = parse_strict_json(raw_text)
    if not isinstance(parsed, dict) or parsed.get("format") != "corede.design" or parsed.get("format_version") != 1:
        raise ValueError("Imported design must be a v1 'corede.design' JSON object.")
    doc = DesignDocument.model_validate(json_restore(_normalize_v1_design_payload(parsed)))
    for b in doc.evidence_bindings:
        if b.artifact_id is not None and b.artifact_id not in doc.artifacts:
            raise ValueError(
                f"EvidenceBinding for stage '{b.stage_id}' ({b.param_group}) references missing artifact '{b.artifact_id}'."
            )

    ws_root = Path(workspace_root) if workspace_root is not None else None
    artifacts = dict(doc.artifacts)
    bindings_by_key: dict[tuple[str, str, str, str | None], EvidenceBinding] = {
        (b.stage_id, b.param_group, b.field_name or b.param_group, b.state_key): b
        for b in doc.evidence_bindings
    }
    bound_fields = {
        (b.stage_id, _binding_field(b), b.state_key)
        for b in bindings_by_key.values()
        if b.artifact_id is not None and b.artifact_id in artifacts
    }
    unresolved: list[UnresolvedAssetEntry] = []

    def _handle_locator(node: RFNode, attr: str, raw_val: Path, state_key: str | None = None) -> None:
        if (node.id, attr, state_key) in bound_fields:
            return
        raw_path = Path(raw_val)
        if raw_path.is_absolute():
            candidate = raw_path
        elif eff_source_dir is not None:
            candidate = eff_source_dir / raw_path
        else:
            unresolved.append(
                UnresolvedAssetEntry(
                    definition_id=definition_id,
                    stage_id=node.id,
                    field_name=attr,
                    state_key=state_key,
                    locator=str(raw_val),
                    reason="upload_missing_source_context",
                )
            )
            return

        if ws_root is not None:
            candidate = _verify_workspace_containment(candidate, ws_root)

        if not candidate.is_file():
            unresolved.append(
                UnresolvedAssetEntry(
                    definition_id=definition_id,
                    stage_id=node.id,
                    field_name=attr,
                    state_key=state_key,
                    locator=str(raw_val),
                    reason="missing_asset",
                )
            )
            return

        art = EmbeddedArtifact.from_file(candidate)
        artifacts[art.artifact_id] = art
        group = _param_group_for_attr(attr)
        key = (node.id, group, attr, state_key)
        prev = bindings_by_key.get(key)
        bindings_by_key[key] = EvidenceBinding(
            stage_id=node.id,
            param_group=group,
            field_name=attr,
            state_key=state_key,
            artifact_id=art.artifact_id,
            source=prev.source if prev is not None else node.fidelity.value.lower(),
            applicability=prev.applicability if prev is not None else EvidenceApplicability(),
            is_synthetic=(node.data_origin == "synthetic_demo"),
            evidence_origin=prev.evidence_origin if prev is not None else None,
            note=prev.note if prev is not None else None,
        )

    def _visit(node: RFNode) -> None:
        if isinstance(node, SwitchedBank):
            for br in node.branches:
                for sub in br.stages:
                    _visit(sub)
        for attr in KNOWN_ARTIFACT_PATH_FIELDS:
            val = getattr(node, attr, None)
            if val is not None:
                _handle_locator(node, attr, val)
        smap = getattr(node, "state_s2p_paths", None)
        if isinstance(smap, dict):
            for sk, sp in smap.items():
                _handle_locator(node, "state_s2p_paths", sp, str(sk))

    chain = doc.chain
    if chain.antenna is not None:
        _visit(chain.antenna)
    for st in chain.stages:
        _visit(st)
    if chain.adc is not None:
        _visit(chain.adc)

    updated_doc = doc.model_copy(update={"artifacts": artifacts, "evidence_bindings": list(bindings_by_key.values())})
    def_obj = ReceiverDefinition(
        definition_id=definition_id,
        label=label or doc.name,
        design=updated_doc,
    )
    return def_obj, unresolved


def attach_asset_to_suite_definition(
    suite: SystemSuite,
    definition_id: str,
    stage_id: str,
    field_name: str,
    raw_bytes: bytes,
    filename: str,
    *,
    state_key: str | None = None,
    evidence_origin: EvidenceOrigin = "unknown",
    source: str | None = None,
    note: str | None = None,
) -> SystemSuite:
    """Explicitly attach verified bytes to a suite member definition and clear its unresolved entry."""
    defs = list(suite.designs)
    idx = next((i for i, d in enumerate(defs) if d.definition_id == definition_id), None)
    if idx is None:
        raise ValueError(f"Unknown definition_id '{definition_id}'.")
    def_obj = defs[idx]
    doc = def_obj.design

    art = EmbeddedArtifact.from_bytes(
        raw_bytes,
        artifact_id=f"art_{hashlib.sha256(raw_bytes).hexdigest()[:12]}",
        original_filename=Path(filename).name,
    )
    artifacts = dict(doc.artifacts)
    artifacts[art.artifact_id] = art
    group = _param_group_for_attr(field_name)
    is_synth = evidence_origin == "synthetic"
    eff_source = source or ("synthetic_demo" if is_synth else evidence_origin)

    new_binding = EvidenceBinding(
        stage_id=stage_id,
        param_group=group,
        field_name=field_name,
        state_key=state_key,
        artifact_id=art.artifact_id,
        source=eff_source,
        applicability=EvidenceApplicability(),
        is_synthetic=is_synth,
        evidence_origin=evidence_origin,
        note=note,
    )
    bindings = [
        b
        for b in doc.evidence_bindings
        if not (
            b.stage_id == stage_id
            and (b.field_name or _binding_field(b)) == field_name
            and b.state_key == state_key
        )
    ]
    bindings.append(new_binding)
    updated_doc = doc.model_copy(update={"artifacts": artifacts, "evidence_bindings": bindings})
    defs[idx] = def_obj.model_copy(update={"design": updated_doc})

    remaining_unresolved = [
        ua
        for ua in suite.unresolved_assets
        if not (
            ua.definition_id == definition_id
            and ua.stage_id == stage_id
            and ua.field_name == field_name
            and ua.state_key == state_key
        )
    ]
    return suite.model_copy(update={"designs": defs, "unresolved_assets": remaining_unresolved})


def _normalized_design_payload_for_checkpoint(doc: DesignDocument) -> dict[str, Any]:
    raw = doc.model_dump(mode="python")
    raw["chain"] = normalize_v1_chain_dump(raw["chain"])
    return raw


def compute_authoring_checkpoint(suite: SystemSuite) -> str:
    """Compute canonical SHA-256 of the exact editable SystemSuite snapshot (including labels)."""
    payload = suite.model_dump(mode="python")
    payload["designs"] = [
        {
            "definition_id": d.definition_id,
            "label": d.label,
            "native_input_plane_label": d.native_input_plane_label,
            "design": _normalized_design_payload_for_checkpoint(d.design),
        }
        for d in suite.designs
    ]
    return canonical_digest(payload)


def _hardware_basis_for_definition(def_obj: ReceiverDefinition) -> dict[str, Any]:
    doc = def_obj.design
    chain_dump = normalize_v1_chain_dump(doc.chain.model_dump(mode="python"))

    def _scrub_labels(node: dict[str, Any] | None) -> None:
        if not isinstance(node, dict):
            return
        node.pop("name", None)
        if isinstance(node.get("branches"), list):
            for br in node["branches"]:
                if isinstance(br, dict):
                    br.pop("name", None)
                    for sub in br.get("stages", []):
                        _scrub_labels(sub)

    _scrub_labels(chain_dump.get("antenna"))
    for st in chain_dump.get("stages", []):
        _scrub_labels(st)
    _scrub_labels(chain_dump.get("adc"))
    chain_dump.pop("name", None)

    return {
        "definition_id": def_obj.definition_id,
        "chain": chain_dump,
        "artifacts_sha": {k: v.sha256 for k, v in sorted(doc.artifacts.items())},
        "evidence_bindings": [b.model_dump(mode="python") for b in doc.evidence_bindings],
        "agc_states": [s.model_dump(mode="python") for s in doc.agc_states],
    }


def _condition_basis_payload(suite: SystemSuite, case_id: str | None, condition_ids: Sequence[str]) -> list[dict[str, Any]]:
    conds: list[dict[str, Any]] = []
    for c in suite.brief.cases:
        if case_id is not None and c.case_id != case_id:
            continue
        for cond in c.conditions:
            if not condition_ids or cond.condition_id in condition_ids:
                cd = cond.model_dump(mode="python")
                cd.pop("label", None)
                conds.append(cd)
    return conds


def compute_window_basis_revision(
    suite: SystemSuite,
    *,
    instance_id: str,
    interface_id: str,
    config_id: str,
    plane_id: str,
    criterion: str,
    acquisition_setting: str,
    condition_ids: Sequence[str] = (),
    case_id: str | None = None,
) -> str:
    """Compute basis revision for a WindowObservation (excludes display names/labels)."""
    inst = next((i for i in suite.instances if i.instance_id == instance_id), None)
    def_obj = next((d for d in suite.designs if inst is not None and d.definition_id == inst.definition_id), None)
    iface = next((x for x in suite.interfaces if x.interface_id == interface_id), None)
    cfg = next((c for c in suite.configurations if c.config_id == config_id), None)
    driver = (
        next((r for r in suite.resources if iface is not None and r.resource_id == iface.driver_resource_id), None)
        if iface is not None and iface.driver_resource_id is not None
        else None
    )
    payload = {
        "kind": "window_basis",
        "instance_id": instance_id,
        "native_plane_id": inst.native_plane_id if inst else None,
        "hardware": _hardware_basis_for_definition(def_obj) if def_obj else None,
        "interface": {
            "interface_id": interface_id,
            "role": iface.role if iface else None,
            "internal_attachment": iface.internal_attachment.model_dump(mode="python") if iface and iface.internal_attachment else None,
            "direct_plane_correspondence": iface.direct_plane_correspondence if iface else None,
            "exposed_plane_ids": iface.exposed_plane_ids if iface else None,
            "driver": driver.metadata if driver else None,
        },
        "config": {
            "config_id": config_id,
            "instance_mode": cfg.instance_modes.get(instance_id) if cfg else None,
            "interface_availability": cfg.interface_availability.get(interface_id) if cfg else None,
            "rf_state": cfg.instance_rf_states.get(instance_id) if cfg else None,
        },
        "plane_id": plane_id,
        "criterion": criterion,
        "acquisition_setting": acquisition_setting,
        "conditions": _condition_basis_payload(suite, case_id, condition_ids),
    }
    if case_id is not None:
        payload["case_id"] = case_id
    return canonical_digest(payload)


def compute_power_basis_revision(
    suite: SystemSuite,
    *,
    boundary_id: str,
    config_id: str,
    scope_kind: str,
    owner_id: str | None = None,
    covered_owner_ids: Sequence[str] = (),
    condition_ids: Sequence[str] = (),
    case_id: str | None = None,
) -> str:
    """Compute basis revision for a ChassisPowerEntry (excludes display names/labels)."""
    cfg = next((c for c in suite.configurations if c.config_id == config_id), None)
    if scope_kind == "whole_boundary":
        target_insts = [i for i in suite.instances if i.chassis_membership == "included" or i.instance_id in covered_owner_ids]
        target_res = [r for r in suite.resources if r.chassis_membership == "included" or r.resource_id in covered_owner_ids]
    else:
        target_insts = [i for i in suite.instances if i.instance_id == owner_id]
        target_res = [r for r in suite.resources if r.resource_id == owner_id]

    defs_by_id = {d.definition_id: d for d in suite.designs}
    payload = {
        "kind": "power_basis",
        "boundary_id": boundary_id,
        "config_id": config_id,
        "scope_kind": scope_kind,
        "owner_id": owner_id,
        "covered_owner_ids": sorted(covered_owner_ids),
        "instances": [
            {
                "instance_id": i.instance_id,
                "chassis_membership": i.chassis_membership,
                "mode": cfg.instance_modes.get(i.instance_id) if cfg else None,
                "rf_state": cfg.instance_rf_states.get(i.instance_id) if cfg else None,
                "hardware": _hardware_basis_for_definition(defs_by_id[i.definition_id]),
            }
            for i in sorted(target_insts, key=lambda x: x.instance_id)
        ],
        "resources": [
            {
                "resource_id": r.resource_id,
                "kind": r.kind,
                "chassis_membership": r.chassis_membership,
                "mode": cfg.resource_modes.get(r.resource_id) if cfg else None,
                "metadata": r.metadata,
            }
            for r in sorted(target_res, key=lambda x: x.resource_id)
        ],
        "conditions": _condition_basis_payload(suite, case_id, condition_ids),
    }
    if case_id is not None:
        payload["case_id"] = case_id
    return canonical_digest(payload)


def compute_joint_acquisition_basis_revision(
    suite: SystemSuite,
    *,
    case_id: str,
    config_id: str,
    path_pairs: Sequence[tuple[str, str]],
    shared_resource_ids: Sequence[str] = (),
    condition_ids: Sequence[str] = (),
) -> str:
    """Compute basis revision for a JointAcquisitionDeclaration (excludes display names/labels)."""
    cfg = next((c for c in suite.configurations if c.config_id == config_id), None)
    inst_by_id = {i.instance_id: i for i in suite.instances}
    defs_by_id = {d.definition_id: d for d in suite.designs}
    iface_by_id = {x.interface_id: x for x in suite.interfaces}
    res_by_id = {r.resource_id: r for r in suite.resources}
    payload = {
        "kind": "joint_acq_basis",
        "case_id": case_id,
        "config_id": config_id,
        "paths": [
            {
                "instance_id": iid,
                "interface_id": ifid,
                "mode": cfg.instance_modes.get(iid) if cfg else None,
                "availability": cfg.interface_availability.get(ifid) if cfg else None,
                "rf_state": cfg.instance_rf_states.get(iid) if cfg else None,
                "hardware": _hardware_basis_for_definition(defs_by_id[inst_by_id[iid].definition_id])
                if iid in inst_by_id and inst_by_id[iid].definition_id in defs_by_id
                else None,
                "interface_role": iface_by_id[ifid].role if ifid in iface_by_id else None,
            }
            for iid, ifid in sorted(path_pairs)
        ],
        "shared_resources": [
            {
                "resource_id": rid,
                "mode": cfg.resource_modes.get(rid) if cfg else None,
                "metadata": res_by_id[rid].metadata if rid in res_by_id else None,
            }
            for rid in sorted(shared_resource_ids)
        ],
        "conditions": _condition_basis_payload(suite, case_id, condition_ids),
    }
    return canonical_digest(payload)


def compute_suite_run_id(
    suite: SystemSuite,
    *,
    evaluated_case_ids: Sequence[str],
    effective_member_inputs: Mapping[str, Any],
    observation_digests: Sequence[Any],
    solver_code_revision: str,
) -> str:
    """Compute canonical suite_run_id excluding display labels, engineering_question, paths, and timestamps."""
    defs_by_id = {d.definition_id: d for d in suite.designs}
    brief_dump = suite.brief.model_dump(mode="python")
    brief_dump.pop("engineering_question", None)
    brief_dump.pop("source_revision", None)
    brief_dump.pop("source_documents", None)
    brief_dump.pop("unmapped_clauses", None)
    brief_dump.pop("derived_allocations", None)
    for c in brief_dump.get("cases", []):
        c.pop("label", None)
        for cond in c.get("conditions", []):
            cond.pop("label", None)
    for s in brief_dump.get("services", []):
        s.pop("label", None)
    for p in brief_dump.get("physical_planes", []):
        p.pop("label", None)
        p.pop("description", None)
    if brief_dump.get("chassis_boundary"):
        brief_dump["chassis_boundary"].pop("label", None)
        brief_dump["chassis_boundary"].pop("description", None)
    for r in brief_dump.get("requirements", []):
        r.pop("label", None)
        r.pop("description", None)
        r.pop("source_text", None)
        r.pop("verification_method_note", None)

    payload = {
        "solver_code_revision": solver_code_revision,
        "suite_id": suite.suite_id,
        "lineage_id": suite.lineage_id,
        "evaluated_case_ids": sorted(evaluated_case_ids),
        "brief": brief_dump,
        "instances": [
            {
                "instance_id": i.instance_id,
                "definition_id": i.definition_id,
                "native_plane_id": i.native_plane_id,
                "chassis_membership": i.chassis_membership,
                "hardware": _hardware_basis_for_definition(defs_by_id[i.definition_id]),
            }
            for i in sorted(suite.instances, key=lambda x: x.instance_id)
        ],
        "resources": [
            {
                "resource_id": r.resource_id,
                "kind": r.kind,
                "chassis_membership": r.chassis_membership,
                "metadata": r.metadata,
            }
            for r in sorted(suite.resources, key=lambda x: x.resource_id)
        ],
        "interfaces": [
            {
                "interface_id": x.interface_id,
                "role": x.role,
                "source_endpoint": x.source_endpoint,
                "target_instance_id": x.target_instance_id,
                "internal_attachment": x.internal_attachment.model_dump(mode="python") if x.internal_attachment else None,
                "unresolved_attachment": x.unresolved_attachment.model_dump(mode="python") if x.unresolved_attachment else None,
                "exposed_plane_ids": x.exposed_plane_ids,
                "direct_plane_correspondence": x.direct_plane_correspondence,
                "driver_resource_id": x.driver_resource_id,
            }
            for x in sorted(suite.interfaces, key=lambda x: x.interface_id)
        ],
        "configurations": [
            {
                "config_id": c.config_id,
                "instance_modes": c.instance_modes,
                "resource_modes": c.resource_modes,
                "interface_availability": c.interface_availability,
                "instance_rf_states": c.instance_rf_states,
            }
            for c in sorted(suite.configurations, key=lambda x: x.config_id)
        ],
        "case_assignments": [
            ca.model_dump(mode="python")
            for ca in sorted(suite.case_assignments, key=lambda x: x.case_id)
        ],
        "allocations": [a.model_dump(mode="python") for a in sorted(suite.allocations, key=lambda x: x.allocation_id)],
        "handoffs": [h.model_dump(mode="python") for h in sorted(suite.handoffs, key=lambda x: x.handoff_id)],
        "unresolved_assets": [
            {
                "definition_id": u.definition_id,
                "stage_id": u.stage_id,
                "field_name": u.field_name,
                "state_key": u.state_key,
                "reason": u.reason,
            }
            for u in sorted(suite.unresolved_assets, key=lambda x: (x.definition_id, x.stage_id, x.field_name, x.state_key or ""))
        ],
        "effective_member_inputs": effective_member_inputs,
        "observation_digests": observation_digests,
    }
    return canonical_digest(payload)


def serialize_system_suite(suite: SystemSuite) -> str:
    """Serialize a SystemSuite to strict, sorted, indented UTF-8 JSON."""
    payload = json_safe(suite.model_dump(mode="python"))
    for d_entry in payload.get("designs", []):
        if isinstance(d_entry, dict) and isinstance(d_entry.get("design"), dict):
            d_obj = next((d for d in suite.designs if d.definition_id == d_entry.get("definition_id")), None)
            if d_obj is not None:
                d_entry["design"]["content_revision"] = d_obj.design.content_revision
    payload["authoring_checkpoint"] = compute_authoring_checkpoint(suite)
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)


def save_system_suite(suite: SystemSuite, path: Path | str) -> Path:
    """Atomically write a SystemSuite to disk (.corede-suite.json) via temp file + fsync + os.replace."""
    p = Path(path)
    raw_json = serialize_system_suite(suite)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(raw_json)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, p)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return p


def load_system_suite(source: str | Path) -> SystemSuite:
    """Load and strictly validate a SystemSuite from JSON text or a file path."""
    if isinstance(source, Path):
        raw_str = source.read_text(encoding="utf-8")
    else:
        s = str(source)
        if not s.lstrip().startswith("{") and Path(s).exists():
            raw_str = Path(s).read_text(encoding="utf-8")
        else:
            raw_str = s

    parsed = parse_strict_json(raw_str)
    if not isinstance(parsed, dict):
        raise ValueError("SystemSuite must be a JSON object.")
    if parsed.get("format") != "corede.suite":
        raise ValueError(
            f"Unrecognized suite format marker: {parsed.get('format')!r} (expected 'corede.suite')."
        )
    if parsed.get("format_version") != 1:
        raise ValueError(
            f"Unsupported suite format_version: {parsed.get('format_version')!r} (supported: 1)."
        )

    cleaned = {k: v for k, v in parsed.items() if k != "authoring_checkpoint"}
    for d_entry in cleaned.get("designs", []):
        if isinstance(d_entry, dict) and isinstance(d_entry.get("design"), dict):
            d_entry["design"] = _normalize_v1_design_payload(d_entry["design"])

    restored = json_restore(cleaned)
    suite = SystemSuite.model_validate(restored)
    for def_obj in suite.designs:
        for b in def_obj.design.evidence_bindings:
            if b.artifact_id is not None and b.artifact_id not in def_obj.design.artifacts:
                raise ValueError(
                    f"Definition '{def_obj.definition_id}' EvidenceBinding for stage '{b.stage_id}' "
                    f"references missing embedded artifact '{b.artifact_id}'."
                )
    return suite


def fork_system_suite(suite: SystemSuite, *, new_name: str | None = None) -> SystemSuite:
    """Fork a SystemSuite: fresh suite_id, preserving lineage_id and inherited IDs."""
    return suite.model_copy(
        update={
            "suite_id": f"ste_{uuid.uuid4().hex[:12]}",
            "name": new_name if new_name is not None else f"{suite.name} (Fork)",
        },
        deep=True,
    )


def export_member_design(suite: SystemSuite, definition_id: str, path: Path | str) -> tuple[Path, list[str]]:
    """Export an embedded ReceiverDefinition as a standalone .corede.json file."""
    from corede.engine.document import save_design_document

    def_obj = next((d for d in suite.designs if d.definition_id == definition_id), None)
    if def_obj is None:
        raise ValueError(f"Unknown definition_id '{definition_id}'.")
    return save_design_document(def_obj.design, path, embed_external_artifacts=True)
