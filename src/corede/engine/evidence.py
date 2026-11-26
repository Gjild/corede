"""Portable evidence storage, SHA-256 verification, and managed scratch materialization.

Zero NiceGUI imports.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import tempfile
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from corede.engine.models import Chain, RFNode, SwitchedBank

ALLOWED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset({".s2p", ".s1p", ".csv", ".yaml", ".yml"})
KNOWN_ARTIFACT_PATH_FIELDS: tuple[str, ...] = (
    "s2p_path",
    "s1p_path",
    "evb_deembedded_thru",
    "evb_source_path",
)


class EmbeddedArtifact(BaseModel):
    """Self-contained, digest-verified artifact payload embedded inside a DesignDocument."""

    model_config = ConfigDict(frozen=True)

    artifact_id: str = Field(min_length=1)
    original_filename: str = Field(min_length=1)
    extension: str
    sha256: str = Field(min_length=64, max_length=64)
    content_b64: str = Field(min_length=1)
    size_bytes: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_integrity(self) -> EmbeddedArtifact:
        ext = self.extension.lower()
        if ext not in ALLOWED_ARTIFACT_EXTENSIONS:
            raise ValueError(
                f"Artifact '{self.artifact_id}' has unsupported extension '{self.extension}'. "
                f"Allowed: {sorted(ALLOWED_ARTIFACT_EXTENSIONS)}."
            )
        if ext != self.extension:
            object.__setattr__(self, "extension", ext)

        try:
            raw = base64.b64decode(self.content_b64.encode("ascii"), validate=True)
        except Exception as exc:
            raise ValueError(f"Artifact '{self.artifact_id}' has malformed base64 payload: {exc}") from exc

        if len(raw) != self.size_bytes:
            raise ValueError(
                f"Artifact '{self.artifact_id}' byte length mismatch: "
                f"declared size_bytes={self.size_bytes}, actual={len(raw)}."
            )
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != self.sha256.lower():
            raise ValueError(
                f"Artifact '{self.artifact_id}' SHA-256 digest mismatch: "
                f"expected={self.sha256}, actual={actual_sha}."
            )
        if self.sha256 != actual_sha:
            object.__setattr__(self, "sha256", actual_sha)
        return self

    def decode_verified_bytes(self) -> bytes:
        """Decode and re-verify SHA-256 before returning raw bytes."""
        raw = base64.b64decode(self.content_b64.encode("ascii"), validate=True)
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != self.sha256 or len(raw) != self.size_bytes:
            raise ValueError(
                f"Artifact '{self.artifact_id}' failed integrity verification on decode."
            )
        return raw

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        *,
        artifact_id: str,
        original_filename: str,
        extension: str | None = None,
    ) -> EmbeddedArtifact:
        """Construct a verified EmbeddedArtifact from raw bytes."""
        ext = (extension or Path(original_filename).suffix).lower()
        sha = hashlib.sha256(raw).hexdigest()
        b64 = base64.b64encode(raw).decode("ascii")
        return cls(
            artifact_id=artifact_id,
            original_filename=Path(original_filename).name or f"{artifact_id}{ext}",
            extension=ext,
            sha256=sha,
            content_b64=b64,
            size_bytes=len(raw),
        )

    @classmethod
    def from_file(cls, path: Path | str, *, artifact_id: str | None = None) -> EmbeddedArtifact:
        """Read a local file and package it into a verified EmbeddedArtifact."""
        p = Path(path)
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        aid = artifact_id or f"art_{sha[:12]}"
        return cls.from_bytes(raw, artifact_id=aid, original_filename=p.name, extension=p.suffix)


class EvidenceApplicability(BaseModel):
    """Declared applicability metadata for stage-bound evidence."""

    model_config = ConfigDict(frozen=True)

    freq_span_hz: tuple[float, float] | None = None
    source_condition: Literal["matched_50ohm", "custom", "unknown"] | None = None
    source_impedance_ohm: float | None = Field(default=None, gt=0.0)
    note: str | None = None


class EvidenceBinding(BaseModel):
    """Per-parameter evidence binding linking a stage parameter group to an artifact or source."""

    model_config = ConfigDict(frozen=True)

    stage_id: str = Field(min_length=1)
    param_group: str = Field(min_length=1)
    field_name: str | None = None
    state_key: str | None = None
    artifact_id: str | None = None
    source: str = "estimated"
    applicability: EvidenceApplicability = Field(default_factory=EvidenceApplicability)
    is_synthetic: bool = False
    note: str | None = None


class ArtifactMaterializer:
    """Materializes verified EmbeddedArtifact bytes into a managed scratch directory."""

    def __init__(self, scratch_root: Path | str | None = None) -> None:
        if scratch_root is None:
            self._scratch_root = Path(tempfile.mkdtemp(prefix="corede_artifacts_"))
        else:
            self._scratch_root = Path(scratch_root)
            self._scratch_root.mkdir(parents=True, exist_ok=True)

    @property
    def scratch_root(self) -> Path:
        return self._scratch_root

    def materialize_artifact(self, artifact: EmbeddedArtifact) -> Path:
        """Verify SHA-256 and write bytes to `<scratch_root>/<sha256><ext>`.

        Display metadata (`original_filename`) never influences the destination path.
        """
        raw = artifact.decode_verified_bytes()
        dest = (self._scratch_root / f"{artifact.sha256}{artifact.extension}").resolve()
        if dest.parent != self._scratch_root.resolve():
            raise ValueError(f"Unsafe scratch destination computed for artifact '{artifact.artifact_id}'.")
        if dest.exists():
            existing_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
            if existing_sha == artifact.sha256:
                return dest
        dest.write_bytes(raw)
        return dest

    def resolve_chain_artifacts(
        self,
        chain: Chain,
        artifacts: Mapping[str, EmbeddedArtifact],
        bindings: Sequence[EvidenceBinding],
    ) -> Chain:
        """Bind verified materialized artifact paths onto a copy of ``chain``."""
        by_stage_field: dict[tuple[str, str, str | None], EvidenceBinding] = {}
        for b in bindings:
            if b.artifact_id is not None:
                if b.artifact_id not in artifacts:
                    raise ValueError(
                        f"EvidenceBinding for stage '{b.stage_id}' ({b.param_group}) references "
                        f"missing artifact_id '{b.artifact_id}'."
                    )
                f_name = b.field_name or ("s2p_path" if b.param_group == "s_params" else "s1p_path" if b.param_group == "s1p" else "")
                if f_name:
                    by_stage_field[(b.stage_id, f_name, b.state_key)] = b

        materialized: dict[str, Path] = {}

        def _get_path(artifact_id: str) -> Path:
            if artifact_id not in materialized:
                materialized[artifact_id] = self.materialize_artifact(artifacts[artifact_id])
            return materialized[artifact_id]

        def _resolve_node(node: RFNode) -> RFNode:
            updates: dict[str, Any] = {}
            if isinstance(node, SwitchedBank):
                new_branches = []
                for br in node.branches:
                    new_stages = [_resolve_node(sub) for sub in br.stages]
                    new_branches.append(br.model_copy(update={"stages": new_stages}))
                updates["branches"] = new_branches

            for attr in KNOWN_ARTIFACT_PATH_FIELDS:
                if not hasattr(node, attr):
                    continue
                b = by_stage_field.get((node.id, attr, None))
                if b is not None and b.artifact_id is not None:
                    updates[attr] = _get_path(b.artifact_id)
                else:
                    cur_val = getattr(node, attr, None)
                    if cur_val is not None and not Path(cur_val).exists():
                        raise FileNotFoundError(
                            f"Stage '{node.id}' references missing external artifact '{cur_val}' "
                            f"for '{attr}' with no embedded artifact fallback."
                        )

            state_map = getattr(node, "state_s2p_paths", None)
            if isinstance(state_map, dict):
                new_state_map: dict[str, Path] = {}
                changed_state = False
                for sk, sp in state_map.items():
                    b = by_stage_field.get((node.id, "state_s2p_paths", str(sk)))
                    if b is not None and b.artifact_id is not None:
                        new_state_map[str(sk)] = _get_path(b.artifact_id)
                        changed_state = True
                    else:
                        p = Path(sp)
                        if not p.exists():
                            raise FileNotFoundError(
                                f"Stage '{node.id}' state '{sk}' references missing external artifact '{sp}'."
                            )
                        new_state_map[str(sk)] = p
                if changed_state:
                    updates["state_s2p_paths"] = new_state_map

            return node.model_copy(update=updates) if updates else node

        new_ant = _resolve_node(chain.antenna) if chain.antenna is not None else None
        new_stages = [_resolve_node(st) for st in chain.stages]
        new_adc = _resolve_node(chain.adc) if chain.adc is not None else None
        return chain.model_copy(update={"antenna": new_ant, "stages": new_stages, "adc": new_adc})


def embed_chain_artifacts(
    chain: Chain,
    *,
    existing_artifacts: Mapping[str, EmbeddedArtifact] | None = None,
    existing_bindings: Sequence[EvidenceBinding] | None = None,
) -> tuple[dict[str, EmbeddedArtifact], list[EvidenceBinding], list[str]]:
    """Package readable external artifact paths referenced by ``chain`` into EmbeddedArtifacts.

    Returns ``(artifacts, bindings, unresolved_paths)``. Existing verified bindings are preserved
    when the referenced path is already backed by an embedded artifact.
    """
    artifacts: dict[str, EmbeddedArtifact] = dict(existing_artifacts or {})
    bindings_by_key: dict[tuple[str, str, str, str | None], EvidenceBinding] = {
        (b.stage_id, b.param_group, b.field_name or b.param_group, b.state_key): b
        for b in (existing_bindings or ())
    }
    unresolved: list[str] = []

    def _find_existing(stage_id: str, attr: str, state_key: str | None) -> EvidenceBinding | None:
        return next(
            (
                b
                for b in bindings_by_key.values()
                if b.stage_id == stage_id
                and (b.field_name or b.param_group) == attr
                and b.state_key == state_key
                and b.artifact_id is not None
                and b.artifact_id in artifacts
            ),
            None,
        )

    def _param_group_for(attr: str) -> str:
        if attr in ("s2p_path", "state_s2p_paths", "evb_deembedded_thru"):
            return "s_params"
        if attr == "s1p_path":
            return "s1p"
        return "evb_source"

    def _visit(node: RFNode) -> None:
        if isinstance(node, SwitchedBank):
            for br in node.branches:
                for sub in br.stages:
                    _visit(sub)

        for attr in KNOWN_ARTIFACT_PATH_FIELDS:
            val = getattr(node, attr, None)
            if val is None:
                continue
            pg = _param_group_for(attr)
            key = (node.id, pg, attr, None)
            p = Path(val)
            if p.exists() and p.is_file():
                raw_bytes = p.read_bytes()
                sha = hashlib.sha256(raw_bytes).hexdigest()
                existing_b = bindings_by_key.get(key) or _find_existing(node.id, attr, None)
                if (
                    existing_b is not None
                    and existing_b.artifact_id is not None
                    and existing_b.artifact_id in artifacts
                    and artifacts[existing_b.artifact_id].sha256 == sha
                ):
                    continue
                art = EmbeddedArtifact.from_bytes(
                    raw_bytes,
                    artifact_id=f"art_{sha[:12]}",
                    original_filename=p.name,
                    extension=p.suffix,
                )
                artifacts[art.artifact_id] = art
                bindings_by_key[key] = EvidenceBinding(
                    stage_id=node.id,
                    param_group=pg,
                    field_name=attr,
                    artifact_id=art.artifact_id,
                    source=existing_b.source if existing_b is not None else str(node.fidelity.value).lower(),
                    applicability=existing_b.applicability if existing_b is not None else EvidenceApplicability(),
                    is_synthetic=(node.data_origin == "synthetic_demo"),
                    note=existing_b.note if existing_b is not None else None,
                )
            else:
                existing_b = bindings_by_key.get(key) or _find_existing(node.id, attr, None)
                if existing_b is None:
                    unresolved.append(f"{node.id}.{attr}: {val}")

        state_map = getattr(node, "state_s2p_paths", None)
        if isinstance(state_map, dict):
            for sk, sp in state_map.items():
                key = (node.id, "s_params", "state_s2p_paths", str(sk))
                p = Path(sp)
                if p.exists() and p.is_file():
                    raw_bytes = p.read_bytes()
                    sha = hashlib.sha256(raw_bytes).hexdigest()
                    existing_b = bindings_by_key.get(key) or _find_existing(node.id, "state_s2p_paths", str(sk))
                    if (
                        existing_b is not None
                        and existing_b.artifact_id is not None
                        and existing_b.artifact_id in artifacts
                        and artifacts[existing_b.artifact_id].sha256 == sha
                    ):
                        continue
                    art = EmbeddedArtifact.from_bytes(
                        raw_bytes,
                        artifact_id=f"art_{sha[:12]}",
                        original_filename=p.name,
                        extension=p.suffix,
                    )
                    artifacts[art.artifact_id] = art
                    bindings_by_key[key] = EvidenceBinding(
                        stage_id=node.id,
                        param_group="s_params",
                        field_name="state_s2p_paths",
                        state_key=str(sk),
                        artifact_id=art.artifact_id,
                        source=existing_b.source if existing_b is not None else str(node.fidelity.value).lower(),
                        applicability=existing_b.applicability if existing_b is not None else EvidenceApplicability(),
                        is_synthetic=(node.data_origin == "synthetic_demo"),
                        note=existing_b.note if existing_b is not None else None,
                    )
                else:
                    existing_b = bindings_by_key.get(key) or _find_existing(node.id, "state_s2p_paths", str(sk))
                    if existing_b is None:
                        unresolved.append(f"{node.id}.state_s2p_paths[{sk}]: {sp}")

    if chain.antenna is not None:
        _visit(chain.antenna)
    for st in chain.stages:
        _visit(st)
    if chain.adc is not None:
        _visit(chain.adc)

    return artifacts, list(bindings_by_key.values()), unresolved
