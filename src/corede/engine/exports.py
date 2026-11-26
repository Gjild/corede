"""Machine-readable JSON and tabular CSV exporters for evaluations and comparisons.

Zero NiceGUI imports.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from corede.engine.comparison import ComparisonRecord
from corede.engine.document import json_restore, json_safe
from corede.engine.evaluation import SharedEvaluationRecord


def _sanitize_json_numbers(obj: Any) -> Any:
    if isinstance(obj, float):
        import math

        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


def export_evaluation_json(record: SharedEvaluationRecord, path: Path | str | None = None) -> str:
    """Serialize a SharedEvaluationRecord to strict RFC-compliant JSON (null for missing floats)."""
    raw = _sanitize_json_numbers(json_safe(record.model_dump(mode="python")))
    text = json.dumps(raw, indent=2, sort_keys=True, allow_nan=False)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def load_evaluation_json(source: str | Path) -> SharedEvaluationRecord:
    """Load a SharedEvaluationRecord from JSON text or a file path."""
    raw_str = (
        source.read_text(encoding="utf-8")
        if isinstance(source, Path)
        else (Path(source).read_text(encoding="utf-8") if not str(source).lstrip().startswith("{") and Path(str(source)).exists() else str(source))
    )
    parsed = json.loads(raw_str)
    return SharedEvaluationRecord.model_validate(json_restore(parsed))


def export_comparison_json(record: ComparisonRecord, path: Path | str | None = None) -> str:
    """Serialize a ComparisonRecord (with optional snapshots & decision note) to strict JSON."""
    raw = _sanitize_json_numbers(json_safe(record.model_dump(mode="python")))
    text = json.dumps(raw, indent=2, sort_keys=True, allow_nan=False)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def _normalize_v1_comparison_payload(parsed: dict[str, Any]) -> dict[str, Any]:
    """Strip serialized computed keys inside embedded v1 snapshots before strict validation."""
    out = dict(parsed)
    for snap_key in ("snapshot_a", "snapshot_b"):
        snap = out.get(snap_key)
        if isinstance(snap, dict) and snap.get("format_version") == 1 and "content_revision" in snap:
            out[snap_key] = {k: v for k, v in snap.items() if k != "content_revision"}
    return out


def load_comparison_json(source: str | Path) -> ComparisonRecord:
    """Load a ComparisonRecord from JSON text or a file path."""
    raw_str = (
        source.read_text(encoding="utf-8")
        if isinstance(source, Path)
        else (Path(source).read_text(encoding="utf-8") if not str(source).lstrip().startswith("{") and Path(str(source)).exists() else str(source))
    )
    parsed = json.loads(raw_str)
    if isinstance(parsed, dict):
        parsed = _normalize_v1_comparison_payload(parsed)
    return ComparisonRecord.model_validate(json_restore(parsed))


def export_evaluation_csv(record: SharedEvaluationRecord, path: Path | str | None = None) -> str:
    """Export unrounded evaluation metrics and target verdicts to CSV (empty cell + status for missing)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "record_type",
        "design_id",
        "design_name",
        "full_evaluation_id",
        "metric",
        "freq_hz",
        "value",
        "units",
        "reference_plane",
        "channel_pair",
        "evaluated_temps_c",
        "evidence_status",
        "evidence_qualification",
        "status",
        "limit",
        "margin",
        "note",
    ])
    for m_name, ms in record.metrics.items():
        temps_str = ";".join(str(t) for t in ms.evaluated_temps_c)
        for f_hz, val in zip(ms.freqs_hz, ms.values):
            writer.writerow([
                "series",
                record.design_id,
                record.design_name,
                record.full_evaluation_id,
                m_name,
                repr(float(f_hz)),
                "" if val is None else repr(float(val)),
                ms.units,
                ms.reference_plane,
                ms.channel_pair or "",
                temps_str,
                ms.evidence_status,
                ms.evidence_qualification,
                "UNAVAILABLE" if val is None else "EVALUATED",
                "",
                "",
                ms.unavailable_reason or "",
            ])
    for row in record.target_rows:
        writer.writerow([
            "target",
            record.design_id,
            record.design_name,
            record.full_evaluation_id,
            row.metric,
            "" if row.limiting_freq_hz is None else repr(float(row.limiting_freq_hz)),
            "" if row.nominal_value is None else repr(float(row.nominal_value)),
            row.unit,
            "",
            "",
            "" if row.limiting_temp_c is None else repr(float(row.limiting_temp_c)),
            row.evidence_status,
            row.evidence_qualification,
            row.status.value,
            "" if row.limit is None else repr(float(row.limit)),
            "" if row.nominal_margin is None else repr(float(row.nominal_margin)),
            row.note or "",
        ])
    text = buf.getvalue()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def export_comparison_csv(record: ComparisonRecord, path: Path | str | None = None) -> str:
    """Export unrounded A/B comparison metrics, target verdicts, and decision note to CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "mode",
        "replay_capability",
        "solver_version",
        "design_a_id",
        "design_a_name",
        "content_revision_a",
        "full_evaluation_id_a",
        "design_b_id",
        "design_b_name",
        "content_revision_b",
        "full_evaluation_id_b",
        "metric",
        "row_kind",
        "freq_hz",
        "value_a",
        "value_b",
        "delta_b_minus_a",
        "units_value",
        "units_delta",
        "reference_plane",
        "channel_pair",
        "reduction_kind",
        "limiting_freq_a_hz",
        "limiting_temp_a_c",
        "limiting_freq_b_hz",
        "limiting_temp_b_c",
        "delta_status",
        "evidence_qual_a",
        "evidence_qual_b",
        "delta_qualification",
        "reason",
    ])
    prefix = [
        record.mode,
        record.replay_capability,
        record.solver_version,
        record.design_a_id,
        record.design_a_name,
        record.content_revision_a,
        record.full_evaluation_id_a,
        record.design_b_id,
        record.design_b_name,
        record.content_revision_b,
        record.full_evaluation_id_b,
    ]
    for m_name, mc in record.metrics.items():
        status_str = "AVAILABLE" if mc.delta_available else "OMITTED"
        writer.writerow([
            *prefix,
            m_name,
            "summary",
            "",
            "" if mc.worst_a is None else repr(float(mc.worst_a)),
            "" if mc.worst_b is None else repr(float(mc.worst_b)),
            "" if mc.worst_delta is None else repr(float(mc.worst_delta)),
            mc.units_value,
            mc.units_delta,
            mc.reference_plane,
            mc.channel_pair or "",
            mc.reduction_kind,
            "" if mc.limiting_freq_a_hz is None else repr(float(mc.limiting_freq_a_hz)),
            "" if mc.limiting_temp_a_c is None else repr(float(mc.limiting_temp_a_c)),
            "" if mc.limiting_freq_b_hz is None else repr(float(mc.limiting_freq_b_hz)),
            "" if mc.limiting_temp_b_c is None else repr(float(mc.limiting_temp_b_c)),
            status_str,
            mc.evidence_qual_a,
            mc.evidence_qual_b,
            mc.delta_qualification,
            mc.delta_unavailable_reason or "",
        ])
        for f_hz, va, vb, d in zip(mc.common_freqs_hz, mc.values_a, mc.values_b, mc.pointwise_deltas):
            writer.writerow([
                *prefix,
                m_name,
                "point",
                repr(float(f_hz)),
                "" if va is None else repr(float(va)),
                "" if vb is None else repr(float(vb)),
                "" if d is None else repr(float(d)),
                mc.units_value,
                mc.units_delta,
                mc.reference_plane,
                mc.channel_pair or "",
                "point",
                "",
                "",
                "",
                "",
                status_str,
                mc.evidence_qual_a,
                mc.evidence_qual_b,
                mc.delta_qualification,
                mc.delta_unavailable_reason or "",
            ])
    map_a = {r.metric: r for r in record.target_rows_a}
    map_b = {r.metric: r for r in record.target_rows_b}
    for m_k in list(dict.fromkeys([*map_a.keys(), *map_b.keys()])):
        ra = map_a.get(m_k)
        rb = map_b.get(m_k)
        ref_r = ra or rb
        assert ref_r is not None
        writer.writerow([
            *prefix,
            m_k,
            "target",
            "",
            "" if (ra is None or ra.nominal_value is None) else repr(float(ra.nominal_value)),
            "" if (rb is None or rb.nominal_value is None) else repr(float(rb.nominal_value)),
            "" if (ra is None or rb is None or ra.nominal_value is None or rb.nominal_value is None) else repr(float(rb.nominal_value - ra.nominal_value)),
            ref_r.unit,
            _delta_unit_str(ref_r.unit),
            "target_verdict",
            "",
            f"{ref_r.operator} {'' if ref_r.limit is None else repr(float(ref_r.limit))}",
            "" if (ra is None or ra.limiting_freq_hz is None) else repr(float(ra.limiting_freq_hz)),
            "" if (ra is None or ra.limiting_temp_c is None) else repr(float(ra.limiting_temp_c)),
            "" if (rb is None or rb.limiting_freq_hz is None) else repr(float(rb.limiting_freq_hz)),
            "" if (rb is None or rb.limiting_temp_c is None) else repr(float(rb.limiting_temp_c)),
            f"A={ra.status.value if ra else 'N/A'}; B={rb.status.value if rb else 'N/A'}",
            ra.evidence_qualification if ra else "not_applicable",
            rb.evidence_qualification if rb else "not_applicable",
            f"margin_a={'' if (ra is None or ra.nominal_margin is None) else repr(float(ra.nominal_margin))}; margin_b={'' if (rb is None or rb.nominal_margin is None) else repr(float(rb.nominal_margin))}",
            (ra.note if ra and ra.note else "") or (rb.note if rb and rb.note else ""),
        ])
    if record.decision_note is not None:
        dn = record.decision_note
        writer.writerow([
            *prefix,
            dn.decisive_metric or "",
            "decision_note",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            dn.decision,
            "",
            "",
            "",
            "",
            "RECORDED",
            "",
            "",
            "; ".join(dn.coverage_limitations),
            dn.rationale,
        ])
    text = buf.getvalue()
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return text


def _delta_unit_str(unit: str) -> str:
    return "dB" if unit == "dBm" else unit
