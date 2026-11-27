"""Strict JSON exporters and loaders for SystemSuite results, comparisons, and replay bundles.

Zero NiceGUI imports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from corede.engine.document import _normalize_v1_design_payload, json_restore, json_safe
from corede.engine.exports import _sanitize_json_numbers
from corede.engine.suite_codec import parse_strict_json
from corede.engine.suite_compare import SuiteComparisonRecord, SuiteReplayBundle
from corede.engine.suite_eval import SuiteEvaluationRecord, SuiteExportContext


def _read_json_source(source: str | Path) -> str:
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8")
    s = str(source)
    if not s.lstrip().startswith("{") and Path(s).exists():
        return Path(s).read_text(encoding="utf-8")
    return s


def export_suite_result_json(
    record: SuiteEvaluationRecord,
    path: Path | str | None = None,
    *,
    export_context: SuiteExportContext | None = None,
) -> str:
    """Serialize a SuiteEvaluationRecord to strict sorted JSON."""
    rec_to_dump = record.model_copy(update={"export_context": export_context}) if export_context is not None else record
    dumped = rec_to_dump.model_dump(mode="python")
    if dumped.get("export_context") is None:
        dumped.pop("export_context", None)
    raw = _sanitize_json_numbers(json_safe(dumped))
    text = json.dumps(raw, indent=2, sort_keys=True, allow_nan=False)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def load_suite_result_json(source: str | Path) -> SuiteEvaluationRecord:
    """Load and validate a SuiteEvaluationRecord from JSON text or file path."""
    parsed = parse_strict_json(_read_json_source(source))
    if not isinstance(parsed, dict) or parsed.get("format") != "corede.suite_result":
        raise ValueError("Expected a 'corede.suite_result' JSON object.")
    return SuiteEvaluationRecord.model_validate(json_restore(parsed))


def export_suite_comparison_json(record: SuiteComparisonRecord, path: Path | str | None = None) -> str:
    """Serialize a SuiteComparisonRecord to strict sorted JSON."""
    raw = _sanitize_json_numbers(json_safe(record.model_dump(mode="python")))
    text = json.dumps(raw, indent=2, sort_keys=True, allow_nan=False)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def load_suite_comparison_json(source: str | Path) -> SuiteComparisonRecord:
    """Load and validate a SuiteComparisonRecord from JSON text or file path."""
    parsed = parse_strict_json(_read_json_source(source))
    if not isinstance(parsed, dict) or parsed.get("format") != "corede.suite_comparison":
        raise ValueError("Expected a 'corede.suite_comparison' JSON object.")
    return SuiteComparisonRecord.model_validate(json_restore(parsed))


def _strip_computed_keys_in_suite_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in snap.items() if k != "authoring_checkpoint"}
    for d_entry in out.get("designs", []):
        if isinstance(d_entry, dict) and isinstance(d_entry.get("design"), dict):
            d_entry["design"] = _normalize_v1_design_payload(d_entry["design"])
    return out


def export_suite_replay_json(bundle: SuiteReplayBundle, path: Path | str | None = None) -> str:
    """Serialize a SuiteReplayBundle to strict sorted JSON."""
    raw = _sanitize_json_numbers(json_safe(bundle.model_dump(mode="python")))
    for snap_key in ("snapshot_a", "snapshot_b"):
        snap = raw.get(snap_key)
        if isinstance(snap, dict):
            for d_entry in snap.get("designs", []):
                if isinstance(d_entry, dict) and isinstance(d_entry.get("design"), dict):
                    pass
    text = json.dumps(raw, indent=2, sort_keys=True, allow_nan=False)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def load_suite_replay_json(source: str | Path) -> SuiteReplayBundle:
    """Load and validate a SuiteReplayBundle from JSON text or file path."""
    parsed = parse_strict_json(_read_json_source(source))
    if not isinstance(parsed, dict) or parsed.get("format") != "corede.suite_replay":
        raise ValueError("Expected a 'corede.suite_replay' JSON object.")
    cleaned = dict(parsed)
    for snap_key in ("snapshot_a", "snapshot_b"):
        if isinstance(cleaned.get(snap_key), dict):
            cleaned[snap_key] = _strip_computed_keys_in_suite_snapshot(cleaned[snap_key])
    return SuiteReplayBundle.model_validate(json_restore(cleaned))
