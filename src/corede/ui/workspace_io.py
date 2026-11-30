"""Atomic local workspace-dir persistence and path-containment guard for RF-as-Code.

Zero NiceGUI imports and zero RF physics math.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import re
import threading
from typing import Any, Literal
import uuid


def safe_filename(name: str, suffix: str) -> str:
    """Sanitize a design name into a cross-platform safe filename."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return f"{cleaned or 'corede_export'}{suffix}"


def workspace_text_digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class WorkspaceFileEntry:
    """Metadata for a JSON artifact discovered inside a workspace directory."""

    rel_path: str
    name: str
    kind: Literal[
        "design",
        "suite",
        "suite_result",
        "suite_comparison",
        "suite_replay",
        "comparison",
        "results",
        "sidecar",
    ]
    size_bytes: int


def _classify_json_kind(
    path: Path,
) -> Literal[
    "design",
    "suite",
    "suite_result",
    "suite_comparison",
    "suite_replay",
    "comparison",
    "results",
    "sidecar",
]:
    n = path.name.lower()
    if n.endswith(".corede-suite.json"):
        return "suite"
    if n.endswith(".suite-result.json"):
        return "suite_result"
    if n.endswith(".suite-comparison.json"):
        return "suite_comparison"
    if n.endswith(".suite-replay.json"):
        return "suite_replay"
    if n.endswith(".corede.json"):
        return "design"
    if n.endswith(".comparison.json"):
        return "comparison"
    if n.endswith(".results.json"):
        return "results"
    return "sidecar"


class WorkspaceDirManager:
    """Containment-enforced atomic file reader/writer scoped to a local directory."""

    _sync_guard = threading.Lock()
    _sync_locks: dict[Path, threading.Lock] = {}

    def __init__(self, root_dir: Path | str) -> None:
        raw = Path(root_dir)
        if not raw.exists():
            raise FileNotFoundError(f"Workspace directory does not exist: {raw}")
        if not raw.is_dir():
            raise NotADirectoryError(f"Workspace path is not a directory: {raw}")
        self.root: Path = raw.resolve(strict=True)
        self._guard = threading.Lock()
        self._async_locks: dict[Path, asyncio.Lock] = {}

    def _sync_lock_for(self, target: Path) -> threading.Lock:
        with self._sync_guard:
            lk = self._sync_locks.get(target)
            if lk is None:
                lk = threading.Lock()
                self._sync_locks[target] = lk
            return lk

    def _async_lock_for(self, target: Path) -> asyncio.Lock:
        with self._guard:
            lk = self._async_locks.get(target)
            if lk is None:
                lk = asyncio.Lock()
                self._async_locks[target] = lk
            return lk

    def resolve_safe_path(self, rel_or_name: str | Path) -> Path:
        """Resolve ``rel_or_name`` strictly inside ``self.root``, rejecting traversal & escaping symlinks."""
        req = Path(rel_or_name)
        if req.is_absolute():
            # Allow an absolute path ONLY if it resolves strictly inside self.root
            candidate = req
        else:
            if any(part == ".." for part in req.parts):
                raise ValueError(f"Path traversal ('..') is forbidden outside workspace directory: {rel_or_name!r}")
            candidate = self.root / req

        # Check every existing prefix component to catch escaping symlinks
        probe = candidate
        while True:
            if probe.exists() or probe.is_symlink():
                resolved_probe = probe.resolve(strict=False)
                if not resolved_probe.is_relative_to(self.root):
                    raise ValueError(
                        f"Path escapes workspace directory '{self.root}': {rel_or_name!r}"
                    )
            if probe == self.root or probe.parent == probe:
                break
            probe = probe.parent

        resolved = candidate.resolve(strict=False)
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Path escapes workspace directory '{self.root}': {rel_or_name!r}")
        if resolved == self.root:
            raise ValueError("Target path must name a file inside the workspace directory, not the root itself.")
        return resolved

    def atomic_write_text(
        self, rel_or_name: str | Path, content: str, *,
        replace_existing: bool = True, expected_digest: str | None = None,
    ) -> Path:
        """Publish a complete UTF-8 file, optionally requiring a new destination."""
        target = self.resolve_safe_path(rel_or_name)
        with self._sync_lock_for(target):
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.parent.resolve(strict=True).is_relative_to(self.root):
                raise ValueError(f"Target parent escapes workspace directory: {target.parent}")

            tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(content)
                    fh.flush()
                    os.fsync(fh.fileno())
                if replace_existing:
                    if expected_digest is not None and (
                        not target.is_file()
                        or workspace_text_digest(target.read_text(encoding="utf-8")) != expected_digest
                    ):
                        raise FileExistsError(
                            f"Workspace file '{target.name}' changed since it was opened or saved. "
                            "Reopen the file or save under a new name."
                        )
                    os.replace(tmp_path, target)
                else:
                    os.link(tmp_path, target)
            finally:
                with suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            return target

    async def atomic_write_text_serialized(
        self,
        rel_or_name: str | Path,
        content: str,
        *,
        writer_fn: Any = None,
        replace_existing: bool = True,
    ) -> Path:
        """Queue-serialize async writes to the same resolved target in request order."""
        target = self.resolve_safe_path(rel_or_name)
        async with self._async_lock_for(target):
            write = self.atomic_write_text if replace_existing else partial(self.atomic_write_text, replace_existing=False)
            if writer_fn is not None:
                return await writer_fn(write, target, content)
            return await asyncio.to_thread(write, target, content)

    def read_text(self, rel_or_name: str | Path) -> str:
        """Read UTF-8 text from a containment-verified path inside ``self.root``."""
        target = self.resolve_safe_path(rel_or_name)
        return target.read_text(encoding="utf-8")

    def list_workspace_files(self) -> list[WorkspaceFileEntry]:
        """List JSON design, comparison, result, and sidecar files inside ``self.root``."""
        entries: list[WorkspaceFileEntry] = []
        for item in sorted(self.root.rglob("*.json")):
            # Skip hidden files/directories (including temp files or .git)
            try:
                rel = item.relative_to(self.root)
            except ValueError:
                continue
            if any(part.startswith(".") for part in rel.parts):
                continue
            if item.is_symlink():
                try:
                    if not item.resolve(strict=True).is_relative_to(self.root):
                        continue
                except OSError:
                    continue
            if not item.is_file():
                continue
            entries.append(
                WorkspaceFileEntry(
                    rel_path=rel.as_posix(),
                    name=item.name,
                    kind=_classify_json_kind(item),
                    size_bytes=item.stat().st_size,
                )
            )
        return entries
