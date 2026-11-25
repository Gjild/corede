"""Validated workbench session data carried in the existing chain JSON sidecar."""

from __future__ import annotations

import json
from typing import Any

from corede.engine import Chain, export_chain_sidecar_json, load_chain_sidecar_json
from corede.engine.document import EvaluationView, WorkspaceSettings, WorkspaceSidecar

__all__ = [
    "EvaluationView",
    "WorkspaceSettings",
    "WorkspaceSidecar",
    "chain_payload",
    "chain_from_payload",
]


def chain_payload(chain: Chain) -> dict[str, Any]:
    """Use the lossless engine serializer for nested drafts and the baseline."""
    return json.loads(export_chain_sidecar_json(chain))


def chain_from_payload(payload: dict[str, Any]) -> Chain:
    return load_chain_sidecar_json(json.dumps(payload))[0]
