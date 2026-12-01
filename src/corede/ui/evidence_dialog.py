"""Preview-first Touchstone .s2p, part replacement, LNA bench NF, and relink dialogs.

Zero RF physics math: delegates all inspection, coverage checking, and impact
comparison to ``WorkbenchSession`` and ``corede.engine``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from nicegui import ui

from corede.engine import (
    LNA,
    BenchNFPreview,
    ComparisonRecord,
    DesignDocument,
    EvidenceOrigin,
    Mixer,
    MixerSpurTable,
    RFNode,
    S2PAttachmentPreview,
    parse_nf_table_csv_bytes,
    parse_mixer_spur_csv,
    preview_evidence_impact,
)
from corede.ui.session import WorkbenchSession


def open_mixer_spur_dialog(
    session: WorkbenchSession, slot_id: str, stage: Mixer, *,
    table_index: int | None = None, on_applied: Callable[[], None],
) -> None:
    """Preview and apply one characterized mixer spur dataset."""
    tables = list(stage.spur_tables or ())
    original = tables[table_index] if table_index is not None else None
    revision = session.slots[slot_id].doc.content_revision
    source_csv = original.source_csv if original else None
    imported_rows = original.rows if original and source_csv else None
    axes = ("rf", "lo", "output")

    def grid_row(row: Any) -> dict[str, Any]:
        data = row.model_dump(exclude={f"{axis}_span_hz" for axis in axes})
        for axis in axes:
            span = getattr(row, f"{axis}_span_hz")
            if span is not None:
                data[f"{axis}_min_hz"], data[f"{axis}_max_hz"] = span
        return data

    with ui.dialog().props("persistent") as dialog, ui.card().classes("w-[74rem] max-w-[95vw] max-h-[90vh] overflow-auto"):
        ui.label(f"Mixer Spur Data · {stage.name or stage.id}").classes("text-lg font-semibold")
        ui.label("Enter positive suppression for a spur below the desired IF. A blank level leaves the product uncharacterized.").classes("text-sm")
        source = ui.input("Source and revision", value=original.source_ref if original else "").props("outlined dense").classes("w-full")
        with ui.row().classes("w-full gap-3"):
            origin = ui.select(
                {"datasheet": "Datasheet", "evb_measured": "Measured EVB", "estimated": "Engineering estimate"},
                value=original.origin if original else "datasheet", label="Origin",
            ).props("outlined dense")
            basis = ui.select(
                {"typical": "Typical", "measurement": "Measurement", "lower_bound": "Lower bound"},
                value=original.basis if original else "typical", label="Evidence basis",
            ).props("outlined dense")
            plane = ui.select(
                {"mixer_output": "Mixer output", "evb_output": "EVB output"},
                value=original.reference_plane if original else "mixer_output", label="Reference plane",
            ).props("outlined dense")
            uncertainty = ui.number("Uncertainty (dB, optional)", value=original.uncertainty_db if original else None, min=0).props("outlined dense")
            interpolation = ui.select(
                {"none": "Exact data / declared ranges", "linear_rf": "Interpolate measured RF sweeps (exploratory)"},
                value=original.interpolation if original else "none", label="Frequency interpolation",
            ).props("outlined dense")
        with ui.row().classes("w-full gap-3"):
            power_basis = ui.select(
                {"available_50ohm": "Available from 50 Ω", "delivered": "Delivered at mixer input"},
                value=original.rf_power_basis if original else "available_50ohm", label="RF drive basis",
            ).props("outlined dense")
            reference = ui.number("Reference RF drive (dBm)", value=original.reference_rf_dbm if original else -10.0).props("outlined dense")
        bounds = {}
        for key, label in (
            ("rf_power_span_dbm", "RF drive (dBm)"),
            ("lo_drive_span_dbm", "LO drive (dBm)"),
            ("temp_span_c", "Temperature (°C)"),
        ):
            values = getattr(original, key) if original else None
            with ui.row().classes("gap-3"):
                lo = ui.number(f"Minimum {label}", value=values[0] if values else None).props("outlined dense")
                hi = ui.number(f"Maximum {label}", value=values[1] if values else None).props("outlined dense")
            bounds[key] = (lo, hi)
        ui.label("Equal frequency bounds describe a measured point. Use Hz in the grid and imported CSV.").classes("text-sm")
        column_names = {
            "rf_order": "RF order", "lo_order": "LO order", "sign": "Product",
            "suppression_db": "Suppression (dB)",
            **{f"{axis}_{edge}_hz": f"{axis.upper()} {edge} (Hz)" for axis in axes for edge in ("min", "max")},
        }
        grid = ui.aggrid({
            "columnDefs": [
                {"field": k, "headerName": v, "editable": True, "minWidth": 104,
                 **({"cellEditor": "agSelectCellEditor",
                     "cellEditorParams": {"values": ["difference", "sum", "either"]}} if k == "sign" else
                    {"cellDataType": "number"})}
                for k, v in column_names.items()
            ],
            "rowData": [grid_row(row) for row in original.rows] if original else [],
            "rowSelection": {"mode": "multiRow"},
            "stopEditingWhenCellsLoseFocus": True,
        }).classes("w-full h-52")

        async def add_row() -> None:
            grid.options["rowData"] = [*await grid.get_client_data(), {"rf_order": 2, "lo_order": 2, "sign": "either"}]
            grid.update()

        async def remove_rows() -> None:
            selected = await grid.get_selected_rows()
            grid.options["rowData"] = [row for row in await grid.get_client_data() if row not in selected]
            grid.update()

        def import_csv(text: str) -> None:
            nonlocal source_csv, imported_rows
            rows = parse_mixer_spur_csv(text)
            source_csv, imported_rows = text, rows
            grid.options["rowData"] = [grid_row(row) for row in rows]
            grid.update()
            preview.set_text(f"Imported {len(rows)} characterized products. Review the conditions and preview before applying.")

        async def upload_csv(event: Any) -> None:
            try:
                import_csv((await event.file.read()).decode("utf-8-sig"))
                if not source.value:
                    source.set_value(event.file.name)
            except (UnicodeError, ValueError) as exc:
                preview.set_text(str(exc))

        with ui.row().classes("w-full items-center gap-2"):
            ui.button("Add row", on_click=add_row).props("outline dense")
            ui.button("Remove selected rows", on_click=remove_rows).props("outline dense")
            ui.upload(label="Import spur CSV", on_upload=upload_csv, auto_upload=True).props("accept=.csv")
        with ui.expansion("Paste CSV").classes("w-full"):
            pasted = ui.textarea(
                "CSV", placeholder="rf_order,lo_order,sign,suppression_db,rf_hz,lo_hz,output_hz",
            ).props("outlined dense").classes("w-full")

            def load_pasted() -> None:
                try:
                    import_csv(pasted.value)
                except ValueError as exc:
                    preview.set_text(str(exc))

            ui.button("Load CSV rows", on_click=load_pasted).props("outline dense")
        preview = ui.label("").classes("text-sm break-words")

        async def prepare() -> MixerSpurTable:
            import csv
            import io

            for key, (lo, hi) in bounds.items():
                if (lo.value is None) != (hi.value is None):
                    raise ValueError(f"Enter both bounds for {key.replace('_', ' ')}.")
            text = io.StringIO()
            writer = csv.DictWriter(text, fieldnames=list(column_names), extrasaction="ignore")
            writer.writeheader()
            # Numeric cells in the browser can be floats. Preserve integer order
            # values and let the shared parser validate the result.
            for row in await grid.get_client_data():
                for key in ("rf_order", "lo_order"):
                    value = row.get(key)
                    if isinstance(value, float) and value.is_integer():
                        row[key] = int(value)
                writer.writerow(row)
            rows = parse_mixer_spur_csv(text.getvalue())
            return MixerSpurTable(
                source_ref=source.value.strip(), origin=origin.value, basis=basis.value,
                reference_plane=plane.value, uncertainty_db=uncertainty.value,
                rf_power_basis=power_basis.value, reference_rf_dbm=reference.value,
                interpolation=interpolation.value,
                rows=rows, source_csv=source_csv if rows == imported_rows else None,
                **{key: (lo.value, hi.value) if lo.value is not None else None for key, (lo, hi) in bounds.items()},
            )

        candidate = None

        async def show_preview() -> None:
            nonlocal candidate
            try:
                candidate = await prepare()
                plane_note = "EVB output requires de-embedding before the mixer solver can use it." if candidate.reference_plane == "evb_output" else "Applies at the mixer output."
                preview.set_text(f"{len(candidate.rows)} products from {candidate.source_ref} at {candidate.reference_rf_dbm:g} dBm RF drive. {plane_note}")
                apply.enable()
            except (ValueError, TimeoutError) as exc:
                candidate = None
                apply.disable()
                preview.set_text(str(exc))

        def commit(next_tables: list[MixerSpurTable]) -> None:
            if session.slots[slot_id].doc.content_revision != revision:
                raise ValueError("The receiver changed while this editor was open. Reopen Mixer Spur Data.")
            session.update_stage_fields(slot_id, stage.id, {"spur_tables": next_tables or None})
            dialog.close()
            on_applied()

        async def apply_table() -> None:
            try:
                checked = await prepare()
                if checked != candidate:
                    raise ValueError("The dataset changed after preview. Preview it again before applying.")
                updated = list(tables)
                if table_index is None:
                    updated.append(checked)
                else:
                    updated[table_index] = checked
                commit(updated)
            except (ValueError, TimeoutError) as exc:
                preview.set_text(str(exc))

        def remove_dataset() -> None:
            try:
                commit([table for idx, table in enumerate(tables) if idx != table_index])
            except ValueError as exc:
                preview.set_text(str(exc))

        with ui.row().classes("w-full justify-end gap-2"):
            if table_index is not None:
                ui.button("Remove dataset", on_click=remove_dataset, color="negative").props("flat dense")
            ui.button("Cancel", on_click=dialog.close).props("flat dense")
            ui.button("Preview", on_click=show_preview).props("outline dense")
            apply = ui.button("Apply spur data", on_click=apply_table).props("unelevated dense")
            apply.disable()
    dialog.open()


def _format_impact_summary(cmp_rec: ComparisonRecord) -> list[str]:
    lines: list[str] = []
    for m_key in ("G_T", "NF_IEEE", "MDS", "SFDR3", "ADC_CLIPPING_HEADROOM"):
        mc = cmp_rec.metrics.get(m_key)
        if mc is None:
            continue
        wa = f"{mc.worst_a:.3g}" if mc.worst_a is not None else "n/a"
        wb = f"{mc.worst_b:.3g}" if mc.worst_b is not None else "n/a"
        wd = f"{mc.worst_delta:+.3g} {mc.units_delta}" if (mc.delta_available and mc.worst_delta is not None) else "n/a"
        lines.append(f"{m_key}: {wa} -> {wb} {mc.units_value} (Δ {wd}, qual={mc.delta_qualification})")
    return lines


def open_s2p_or_replace_dialog(
    session: WorkbenchSession,
    slot_id: str,
    stage: RFNode,
    *,
    on_applied: Callable[[], None],
    on_applied_and_compare: Callable[[], None],
) -> None:
    """Open preview-first dialog to attach a local .s2p file or explicitly replace a part."""
    state_box: dict[str, Any] = {
        "mode": "same_part",
        "raw_bytes": None,
        "filename": None,
        "preview": None,
        "error": None,
        "new_name": f"{stage.name or stage.id} (New)",
        "part_number": stage.part_number or "",
        "nf_db": None,
        "iip3_dbm": None,
        "iip2_dbm": None,
        "p1db_dbm": None,
        "p_max_cw_dbm": None,
        "dc_power_w": float(getattr(stage, "dc_power_w", 0.0) or 0.0),
        "carry_forward": [],
        "impact": None,
        "evidence_origin": "measured",
        "note": "",
    }

    with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-2xl p-4 bg-white"):
        with ui.row().classes("w-full items-center justify-between mb-2"):
            ui.label(f"Touchstone .s2p / Part Revision — {stage.id} ({stage.kind})").classes(
                "text-base font-bold text-slate-900"
            )
            ui.button(icon="close", on_click=dlg.close).props("flat dense")

        ui.radio(
            options={
                "same_part": "Refine Same Part (Small-Signal .s2p; preserves stage ID & nonlinear ratings)",
                "replace_part": "Replace with Different Part (Preserves stage ID; clears old ratings)",
            },
            value=state_box["mode"],
            on_change=lambda e: (state_box.__setitem__("mode", str(e.value)), body_box.refresh()),
        ).props("dense").classes("mb-2")

        async def _on_upload(event: Any) -> None:
            try:
                raw = await event.file.read()
                fname = str(event.file.name or "upload.s2p")
                prev: S2PAttachmentPreview = session.preview_stage_s2p(slot_id, stage.id, raw, fname)
                state_box["raw_bytes"] = raw
                state_box["filename"] = fname
                state_box["preview"] = prev
                state_box["error"] = None
                state_box["impact"] = None
            except Exception as exc:
                state_box["raw_bytes"] = None
                state_box["filename"] = None
                state_box["preview"] = None
                state_box["error"] = str(exc)
            body_box.refresh()

        ui.upload(
            label="Select local Touchstone .s2p file",
            auto_upload=True,
            on_upload=_on_upload,
        ).props('accept=".s2p"').classes("w-full mb-2")

        # Bundled synthetic demo COTS .s2p / YAML template quick-picker
        cots_dir = Path(__file__).resolve().parent.parent / "parts" / "cots"
        cots_s2ps = sorted(cots_dir.glob("*.s2p")) if cots_dir.is_dir() else []
        if cots_s2ps:
            import yaml as _yaml

            def _cots_label(p: Path) -> tuple[int, str]:
                yml = p.with_suffix(".yaml")
                kind_match = 1
                desc = f"{p.name} (bundled synthetic demo)"
                if yml.is_file():
                    try:
                        meta = _yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
                        p_kind = str(meta.get("kind") or "").lower()
                        p_name = str(meta.get("name") or meta.get("part_number") or p.stem)
                        if p_kind and p_kind == str(stage.kind).lower():
                            kind_match = 0
                        kind_tag = f" · {p_kind.upper()}" if p_kind else ""
                        desc = f"{p_name}{kind_tag} [{p.name}] (synthetic demo)"
                    except Exception:
                        pass
                return (kind_match, desc)

            ranked = sorted(((p, *_cots_label(p)) for p in cots_s2ps), key=lambda t: (t[1], t[2]))
            cots_opts = {str(p): lbl for p, _, lbl in ranked}

            def _load_bundled_s2p(path_str: str | None) -> None:
                if not path_str:
                    return
                try:
                    p = Path(path_str)
                    raw = p.read_bytes()
                    prev = session.preview_stage_s2p(slot_id, stage.id, raw, p.name)
                    state_box["raw_bytes"] = raw
                    state_box["filename"] = p.name
                    state_box["preview"] = prev
                    state_box["evidence_origin"] = "synthetic"
                    state_box["note"] = state_box["note"] or f"Bundled demo COTS asset ({p.name})"
                    state_box["error"] = None
                    state_box["impact"] = None
                except Exception as exc:
                    state_box["error"] = str(exc)
                body_box.refresh()

            ui.select(
                options=cots_opts,
                value=None,
                label="Or load bundled demo COTS .s2p (synthetic)",
                on_change=lambda e: _load_bundled_s2p(str(e.value) if e.value else None),
            ).props("outlined dense clearable").classes("w-full mb-2")

        with ui.row().classes("w-full gap-2 items-center flex-wrap mb-2"):
            ui.select(
                options={
                    "measured": "measured",
                    "modeled": "modeled",
                    "synthetic": "synthetic",
                    "engineering_judgment": "engineering_judgment",
                    "unknown": "unknown",
                },
                value=state_box["evidence_origin"],
                label="Evidence Origin",
                on_change=lambda e: state_box.__setitem__("evidence_origin", str(e.value)),
            ).props("outlined dense").classes("w-48")
            ui.input(
                "Source / Conditions Note (temp, supply, fixture)",
                value=state_box["note"],
                on_change=lambda e: state_box.__setitem__("note", str(e.value or "")),
            ).props("outlined dense").classes("flex-1 min-w-[180px]")

        def _build_candidate_doc() -> DesignDocument:
            sl = session.slots[slot_id]
            if state_box["mode"] == "same_part":
                if state_box["raw_bytes"] is None:
                    raise ValueError("Upload a valid .s2p file first.")
                next_doc, _ = session.preview_stage_s2p(
                    slot_id, stage.id, state_box["raw_bytes"], state_box["filename"]
                ), None
                # Use engine helper indirectly via temporary preview on doc copy
                from corede.engine import apply_s2p_same_part

                cand_doc, _ = apply_s2p_same_part(
                    sl.doc, stage.id, state_box["raw_bytes"], state_box["filename"]
                )
                return cand_doc
            from corede.engine import apply_part_replacement

            ratings = {
                k: state_box[k]
                for k in ("nf_db", "iip3_dbm", "iip2_dbm", "p1db_dbm", "p_max_cw_dbm", "dc_power_w")
                if state_box.get(k) is not None
            }
            return apply_part_replacement(
                sl.doc,
                stage.id,
                new_name=str(state_box["new_name"] or stage.id),
                part_number=str(state_box["part_number"] or "").strip() or None,
                raw_s2p_bytes=state_box["raw_bytes"],
                s2p_filename=state_box["filename"],
                scalar_ratings=ratings,
                carry_forward_estimates=list(state_box["carry_forward"]),
            )

        def _preview_impact() -> None:
            try:
                cand_doc = _build_candidate_doc()
                state_box["impact"] = preview_evidence_impact(session.slots[slot_id].doc, cand_doc)
                state_box["error"] = None
            except Exception as exc:
                state_box["error"] = str(exc)
            body_box.refresh()

        @ui.refreshable
        def body_box() -> None:
            if state_box["error"]:
                ui.label(f"Validation error: {state_box['error']}").classes(
                    "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mb-2"
                )

            prev: S2PAttachmentPreview | None = state_box["preview"]
            if prev is not None:
                with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2.5 mb-2 gap-1"):
                    ui.label(
                        f"Preview: {prev.filename} (Touchstone v{prev.touchstone_version}, Z0={prev.z0_ohm:g} Ω, "
                        f"{prev.f_min_hz/1e6:g}–{prev.f_max_hz/1e6:g} MHz, {prev.n_points} pts)"
                    ).classes("text-xs font-bold text-slate-900")
                    ui.label(
                        f"S21: min={prev.s21_min_db:+.2f}, mid={prev.s21_mid_db:+.2f}, max={prev.s21_max_db:+.2f} dB | "
                        f"VSWR in={prev.vswr_in_max:.2f}:1, out={prev.vswr_out_max:.2f}:1 | Worst S12={prev.s12_worst_db:+.2f} dB"
                    ).classes("text-[11px] text-slate-700")
                    ui.label(
                        f"Stability: K_min={prev.rollett_k_min:.3f}, mu_min={prev.mu_min:.3f} | "
                        f"Passivity σ_max={prev.max_singular_value:.4f} (margin={prev.passivity_margin:+.4f})"
                    ).classes("text-[11px] text-slate-700")
                    if prev.has_noise_block and prev.noise_f_min_hz is not None and prev.noise_f_max_hz is not None:
                        ui.label(
                            f"Noise block: {prev.noise_f_min_hz/1e6:g}–{prev.noise_f_max_hz/1e6:g} MHz | "
                            f"Signal covered={prev.noise_covers_signal} | Image covered={prev.noise_covers_image}"
                        ).classes("text-[11px] text-slate-700")
                    else:
                        ui.label("Noise block: None (NF uses bench table, scalar NF, or passive thermal loss).").classes(
                            "text-[11px] text-slate-600"
                        )
                    ui.label(
                        f"Stage-local {prev.local_span.domain} span: "
                        f"{prev.local_span.signal_span_hz[0]/1e6:g}–{prev.local_span.signal_span_hz[1]/1e6:g} MHz "
                        f"(Network covered={prev.network_covers_signal}) | Active NF source after={prev.active_nf_source_after}"
                    ).classes("text-[11px] text-slate-700")
                    if prev.local_span.domain != "RF" and prev.local_span.mapped_rf_span_hz is not None:
                        ui.label(
                            f"Mapped RF center coverage: {prev.local_span.mapped_rf_span_hz[0]/1e6:g}–{prev.local_span.mapped_rf_span_hz[1]/1e6:g} MHz"
                        ).classes("text-[11px] text-indigo-800")
                    ui.label(
                        "Parameter qualification: S2P qualifies small-signal S-parameters (and Touchstone noise if present); "
                        "it does NOT qualify IIP3, IIP2, P1dB, or P_max,CW."
                    ).classes("text-[10px] text-slate-500")
                    if state_box["mode"] == "same_part":
                        ui.label(
                            f"Affected: {', '.join(prev.affected_parameters)} | Preserved: {', '.join(prev.preserved_parameters)}"
                        ).classes("text-[11px] text-emerald-800")
                    for w in prev.warnings:
                        ui.badge(f"{w.code}: {w.message}", color="warning").props("outline dense")

            if state_box["mode"] == "replace_part":
                suite_impact = session.preview_suite_member_replacement_impact(slot_id, stage.id)
                if suite_impact is not None:
                    with ui.card().classes("w-full bg-amber-50 border border-amber-300 p-2.5 mb-2 gap-0.5"):
                        ui.label(
                            f"Suite Impact Preview ({suite_impact['definition_label']}): "
                            f"{len(suite_impact['affected_instance_ids'])} instance(s), "
                            f"{len(suite_impact['affected_interface_ids'])} tapped interface(s)"
                        ).classes("text-xs font-bold text-amber-900")
                        ui.label(
                            f"Observations requiring revalidation after replacement: "
                            f"power={len(suite_impact['stale_power_entry_ids'])}, "
                            f"window={len(suite_impact['stale_window_observation_ids'])}, "
                            f"joint={len(suite_impact['stale_joint_declaration_ids'])}"
                        ).classes("text-[11px] text-amber-900")
                with ui.card().classes("w-full border border-slate-200 p-2.5 mb-2 gap-1.5"):
                    ui.label("New Part Identity & Verified Ratings (blank stays unknown)").classes(
                        "text-xs font-bold text-slate-800"
                    )
                    with ui.row().classes("w-full gap-2 flex-wrap"):
                        ui.input(
                            "Part Name",
                            value=state_box["new_name"],
                            on_change=lambda e: state_box.__setitem__("new_name", str(e.value or "")),
                        ).props("outlined dense").classes("w-48")
                        ui.input(
                            "Part Number",
                            value=state_box["part_number"],
                            on_change=lambda e: state_box.__setitem__("part_number", str(e.value or "")),
                        ).props("outlined dense").classes("w-40")
                        for fn, lbl in (
                            ("nf_db", "NF (dB)"),
                            ("iip3_dbm", "IIP3 (dBm)"),
                            ("iip2_dbm", "IIP2 (dBm)"),
                            ("p1db_dbm", "IP1dB (dBm)"),
                            ("p_max_cw_dbm", "P_max,CW (dBm)"),
                            ("dc_power_w", "DC Power (W)"),
                        ):
                            ui.number(
                                lbl,
                                value=state_box[fn],
                                placeholder="unknown",
                                on_change=lambda e, k=fn: state_box.__setitem__(k, float(e.value) if e.value is not None else None),
                            ).props("outlined dense clearable").classes("w-32")

            if state_box["impact"] is not None:
                with ui.card().classes("w-full bg-blue-50/70 border border-blue-200 p-2.5 mb-2 gap-0.5"):
                    ui.label("Before vs. After Impact Preview (Same Scenario)").classes("text-xs font-bold text-blue-900")
                    for line in _format_impact_summary(state_box["impact"]):
                        ui.label(line).classes("text-[11px] text-slate-800")

        body_box()

        def _commit(*, and_compare: bool) -> None:
            before_doc = session.slots[slot_id].doc.model_copy(deep=True)
            orig: EvidenceOrigin = state_box["evidence_origin"]
            note_txt = str(state_box["note"] or "").strip() or None
            try:
                if state_box["mode"] == "same_part":
                    if state_box["raw_bytes"] is None:
                        raise ValueError("Upload a valid .s2p file first.")
                    session.apply_stage_s2p_same_part(
                        slot_id,
                        stage.id,
                        state_box["raw_bytes"],
                        state_box["filename"],
                        evidence_origin=orig,
                        note=note_txt,
                    )
                else:
                    ratings = {
                        k: state_box[k]
                        for k in ("nf_db", "iip3_dbm", "iip2_dbm", "p1db_dbm", "p_max_cw_dbm", "dc_power_w")
                        if state_box.get(k) is not None
                    }
                    session.replace_stage_part(
                        slot_id,
                        stage.id,
                        new_name=str(state_box["new_name"] or stage.id),
                        part_number=str(state_box["part_number"] or "").strip() or None,
                        raw_s2p_bytes=state_box["raw_bytes"],
                        s2p_filename=state_box["filename"],
                        scalar_ratings=ratings,
                        carry_forward_estimates=list(state_box["carry_forward"]),
                        evidence_origin=orig,
                        note=note_txt,
                    )
                if and_compare:
                    session.compare_before_after_revision(
                        before_doc, slot_id, before_label=f"{before_doc.name} (Before)"
                    )
            except Exception as exc:
                state_box["error"] = str(exc)
                body_box.refresh()
                return
            dlg.close()
            if and_compare:
                on_applied_and_compare()
            else:
                on_applied()

        with ui.row().classes("w-full justify-between items-center gap-2 mt-2"):
            ui.button("Preview Impact", icon="analytics", on_click=_preview_impact).props("outline dense no-caps")
            with ui.row().classes("gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button("Apply", icon="check", on_click=lambda: _commit(and_compare=False)).props(
                    "outline color=primary dense"
                )
                ui.button(
                    "Apply & Compare Before/After",
                    icon="compare_arrows",
                    on_click=lambda: _commit(and_compare=True),
                ).props("unelevated color=primary dense")
    dlg.open()


def _bench_nf_binding(doc: DesignDocument, stage_id: str):
    return next((b for b in doc.evidence_bindings if b.stage_id == stage_id
                 and b.field_name == "nf_vs_freq_hz" and b.state_key is None), None)


def bench_nf_origin(doc: DesignDocument, stage: RFNode) -> str | None:
    if not isinstance(stage, LNA) or not stage.nf_vs_freq_hz:
        return None
    binding = _bench_nf_binding(doc, stage.id)
    if binding and binding.is_synthetic:
        return "synthetic"
    return (binding.evidence_origin if binding else None) or "unknown"


def open_bench_nf_dialog(
    session: WorkbenchSession,
    slot_id: str,
    stage: RFNode,
    *,
    on_applied: Callable[[], None],
    on_applied_and_compare: Callable[[], None],
) -> None:
    """Open scoped bench/EVB NF table update dialog for an LNA stage."""
    if not isinstance(stage, LNA):
        ui.notify(
            f"Bench/EVB NF tables apply only to LNA stages ('{stage.id}' is {stage.kind}; passive filter NF follows loss & temperature).",
            type="warning",
        )
        return

    doc = session.slots[slot_id].doc
    binding = _bench_nf_binding(doc, stage.id)
    artifact = doc.artifacts.get(binding.artifact_id) if binding and binding.artifact_id else None
    existing_rows = list(stage.nf_vs_freq_hz or [])
    original_text = "\n".join(f"{f/1e6:.17g}, {nf:.17g}" for f, nf in existing_rows)
    state_box: dict[str, Any] = {
        "rows": existing_rows,
        "raw_csv_bytes": artifact.decode_verified_bytes() if artifact else None,
        "csv_filename": artifact.original_filename if artifact else None,
        "source_rows": existing_rows,
        "source_text": original_text,
        "source_condition": stage.nf_table_source_condition or "matched_50ohm",
        "source_z0": float(stage.nf_table_source_z0_ohm or 50.0),
        "evidence_origin": bench_nf_origin(doc, stage) or "unknown",
        "note": (binding.note or "") if binding else "",
        "inline_text": original_text,
        "preview": None,
        "impact": None,
        "error": None,
    }

    with ui.dialog().props("persistent") as dlg, ui.card().classes("w-full max-w-2xl p-4 bg-white"):
        with ui.row().classes("w-full items-center justify-between mb-2"):
            ui.label(f"Bench / EVB NF Table — {stage.id} (LNA)").classes("text-base font-bold text-slate-900")
            ui.button(icon="close", on_click=dlg.close).props("flat dense")

        def _parse_inline() -> list[tuple[float, float]]:
            if state_box["inline_text"] == state_box["source_text"]:
                return state_box["source_rows"]
            rows: list[tuple[float, float]] = []
            for raw_line in str(state_box["inline_text"]).splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if len(parts) != 2:
                    raise ValueError(f"Expected 'freq_MHz, nf_dB' per line, got: {line!r}")
                rows.append((float(parts[0]) * 1e6, float(parts[1])))
            return rows

        def _source_file(rows: list[tuple[float, float]]) -> dict[str, Any]:
            if sorted(rows) == sorted(state_box["source_rows"]):
                return {key: state_box[key] for key in ("raw_csv_bytes", "csv_filename")}
            return {}

        async def _on_csv_upload(event: Any) -> None:
            try:
                raw = await event.file.read()
                rows = parse_nf_table_csv_bytes(raw)
                state_box["raw_csv_bytes"] = raw
                state_box["csv_filename"] = str(event.file.name or "bench_nf.csv")
                state_box["source_rows"] = rows
                state_box["source_text"] = "\n".join(f"{f/1e6:.17g}, {nf:.17g}" for f, nf in rows)
                state_box["inline_text"] = state_box["source_text"]
                rows_input.value = state_box["source_text"]
                state_box["error"] = None
            except Exception as exc:
                state_box["error"] = str(exc)
                preview_box.refresh()
                return
            _refresh_preview()

        ui.upload(
            label="Upload 2-column NF CSV (freq, NF_dB)",
            auto_upload=True,
            on_upload=_on_csv_upload,
        ).props('accept=".csv"').classes("w-full mb-2")

        rows_input = ui.textarea(
            "Or edit frequency/NF rows (MHz, dB — one pair per line)",
            value=state_box["inline_text"],
            placeholder="Enter frequency in MHz and NF in dB, separated by a comma",
            on_change=lambda e: state_box.__setitem__("inline_text", str(e.value or "")),
        ).props("outlined dense rows=4").classes("w-full mb-2")

        with ui.row().classes("w-full gap-2 items-end flex-wrap mb-2"):
            ui.select(
                options={
                    "matched_50ohm": "Matched 50 Ω measurement source",
                    "custom": "Custom source impedance (Ω)",
                    "unknown": "Unknown measurement source condition",
                },
                value=state_box["source_condition"],
                label="Measurement Source Applicability (LNA input plane)",
                on_change=lambda e: (
                    state_box.__setitem__("source_condition", str(e.value)),
                    z0_inp.set_visibility(state_box["source_condition"] == "custom"),
                    _refresh_preview(),
                ),
            ).props("outlined dense").classes("w-72")
            z0_inp = ui.number(
                "Source Z0 (Ω)",
                value=state_box["source_z0"],
                min=1.0,
                max=1000.0,
                on_change=lambda e: state_box.__setitem__("source_z0", float(e.value or 50.0)),
            ).props("outlined dense").classes("w-32")
            z0_inp.set_visibility(state_box["source_condition"] == "custom")
            ui.select(
                options={
                    "measured": "measured",
                    "modeled": "modeled",
                    "synthetic": "synthetic",
                    "engineering_judgment": "engineering_judgment",
                    "unknown": "unknown",
                },
                value=state_box["evidence_origin"],
                label="Evidence Origin",
                on_change=lambda e: (state_box.__setitem__("evidence_origin", str(e.value)), preview_box.refresh()),
            ).props("outlined dense").classes("w-40")
            ui.input(
                "Evidence Note",
                value=state_box["note"],
                on_change=lambda e: state_box.__setitem__("note", str(e.value or "")),
            ).props("outlined dense").classes("flex-1 min-w-[160px]")

        def _refresh_preview(*, compute_impact: bool = False) -> None:
            try:
                rows = _parse_inline()
                state_box["rows"] = rows
                src_cond: Literal["matched_50ohm", "custom", "unknown"] = state_box["source_condition"]
                z0_val = float(state_box["source_z0"]) if src_cond == "custom" else None
                prev = session.preview_stage_bench_nf(
                    slot_id,
                    stage.id,
                    rows,
                    source_condition=src_cond,
                    source_impedance_ohm=z0_val,
                    **_source_file(rows),
                )
                state_box["preview"] = prev
                if compute_impact:
                    from corede.engine import apply_bench_nf_update

                    cand_doc, _ = apply_bench_nf_update(
                        session.slots[slot_id].doc,
                        stage.id,
                        rows,
                        source_condition=src_cond,
                        source_impedance_ohm=z0_val,
                        note=state_box["note"] or None,
                        evidence_origin=state_box["evidence_origin"],
                        **_source_file(rows),
                    )
                    state_box["impact"] = preview_evidence_impact(session.slots[slot_id].doc, cand_doc)
                state_box["error"] = None
            except Exception as exc:
                state_box["error"] = str(exc)
            preview_box.refresh()

        @ui.refreshable
        def preview_box() -> None:
            if state_box["error"]:
                ui.label(f"Error: {state_box['error']}").classes(
                    "text-xs text-red-700 bg-red-50 border border-red-200 rounded p-2 mb-2"
                )
            prev: BenchNFPreview | None = state_box["preview"]
            if prev is not None:
                with ui.card().classes("w-full bg-slate-50 border border-slate-200 p-2.5 mb-2 gap-1"):
                    ui.label(f"Declared origin · {state_box['evidence_origin'].replace('_', ' ')}").classes("text-xs")
                    ui.label(
                        f"Table: {prev.f_min_hz/1e6:g}–{prev.f_max_hz/1e6:g} MHz ({len(prev.rows)} pts) | "
                        f"NF=[{prev.nf_min_db:.2f}, {prev.nf_max_db:.2f}] dB | Source={prev.source_condition}"
                    ).classes("text-xs font-bold text-slate-900")
                    ui.label(
                        f"Coverage: Signal ({prev.local_span.signal_span_hz[0]/1e6:g}–{prev.local_span.signal_span_hz[1]/1e6:g} MHz)={prev.covers_signal} | "
                        f"Image={prev.covers_image} | ADC Wideband={prev.covers_wideband} | Active solver NF source=nf_table"
                    ).classes("text-[11px] text-slate-700")
                    if prev.local_span.domain != "RF" and prev.local_span.mapped_rf_span_hz is not None:
                        ui.label(
                            f"Mapped RF center coverage: {prev.local_span.mapped_rf_span_hz[0]/1e6:g}–{prev.local_span.mapped_rf_span_hz[1]/1e6:g} MHz"
                        ).classes("text-[11px] text-indigo-800")
            if state_box["impact"] is not None:
                with ui.card().classes("w-full bg-blue-50/70 border border-blue-200 p-2.5 mb-2 gap-0.5"):
                    ui.label("Before vs. After Impact Preview (Same Scenario)").classes("text-xs font-bold text-blue-900")
                    for line in _format_impact_summary(state_box["impact"]):
                        ui.label(line).classes("text-[11px] text-slate-800")

        preview_box()

        def _commit(*, and_compare: bool) -> None:
            before_doc = session.slots[slot_id].doc.model_copy(deep=True)
            try:
                rows = _parse_inline()
                src_cond: Literal["matched_50ohm", "custom", "unknown"] = state_box["source_condition"]
                z0_val = float(state_box["source_z0"]) if src_cond == "custom" else None
                session.apply_stage_bench_nf(
                    slot_id,
                    stage.id,
                    rows,
                    source_condition=src_cond,
                    source_impedance_ohm=z0_val,
                    note=state_box["note"] or None,
                    evidence_origin=state_box["evidence_origin"],
                    **_source_file(rows),
                )
                if and_compare:
                    session.compare_before_after_revision(
                        before_doc, slot_id, before_label=f"{before_doc.name} (Before)"
                    )
            except Exception as exc:
                state_box["error"] = str(exc)
                preview_box.refresh()
                return
            dlg.close()
            if and_compare:
                on_applied_and_compare()
            else:
                on_applied()

        with ui.row().classes("w-full justify-between items-center gap-2 mt-2"):
            ui.button(
                "Validate & Preview Impact",
                icon="analytics",
                on_click=lambda: _refresh_preview(compute_impact=True),
            ).props("outline dense no-caps")
            with ui.row().classes("gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat dense")
                ui.button("Apply", icon="check", on_click=lambda: _commit(and_compare=False)).props(
                    "outline color=primary dense"
                )
                ui.button(
                    "Apply & Compare Before/After",
                    icon="compare_arrows",
                    on_click=lambda: _commit(and_compare=True),
                ).props("unelevated color=primary dense")
    dlg.open()


def open_relink_artifact_dialog(
    session: WorkbenchSession,
    slot_id: str,
    stage: RFNode,
    *,
    field_name: str = "s2p_path",
    on_relinked: Callable[[], None],
) -> None:
    """Open a dialog to relink a missing external legacy artifact on ``stage``."""
    with ui.dialog() as dlg, ui.card().classes("w-full max-w-md p-4"):
        ui.label(f"Relink Missing Artifact — {stage.id}.{field_name}").classes("text-base font-bold text-slate-900 mb-1")
        cur_val = getattr(stage, field_name, None)
        ui.label(f"Unresolved path: {cur_val}").classes("text-xs text-amber-900 mb-2")

        async def _on_upload(event: Any) -> None:
            try:
                raw = await event.file.read()
                session.relink_stage_artifact(slot_id, stage.id, field_name, raw, str(event.file.name or "relink.s2p"))
            except Exception as exc:
                ui.notify(f"Relink failed: {exc}", type="negative")
                return
            dlg.close()
            on_relinked()

        ui.upload(label="Select replacement artifact file", auto_upload=True, on_upload=_on_upload).classes("w-full mb-2")
        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense")
    dlg.open()


def open_adc_s1p_dialog(
    session: WorkbenchSession,
    slot_id: str,
    *,
    on_applied: Callable[[], None],
) -> None:
    """Open a dialog to attach a 1-port Touchstone (.s1p) ADC input reflection file."""
    box: dict[str, Any] = {"evidence_origin": "measured", "note": ""}
    with ui.dialog() as dlg, ui.card().classes("w-full max-w-md p-4"):
        ui.label("Attach ADC Load .s1p (1-Port Touchstone)").classes("text-base font-bold text-slate-900 mb-1")
        ui.label("Embeds verified S11(f) into the DesignDocument via SHA-256 artifact storage.").classes(
            "text-xs text-slate-600 mb-2"
        )
        ui.select(
            options={
                "measured": "measured",
                "modeled": "modeled",
                "synthetic": "synthetic",
                "engineering_judgment": "engineering_judgment",
                "unknown": "unknown",
            },
            value=box["evidence_origin"],
            label="Evidence Origin",
            on_change=lambda e: box.__setitem__("evidence_origin", str(e.value)),
        ).props("outlined dense").classes("w-full mb-2")
        ui.input(
            "Source / Conditions Note",
            value=box["note"],
            on_change=lambda e: box.__setitem__("note", str(e.value or "")),
        ).props("outlined dense").classes("w-full mb-2")

        async def _on_upload(event: Any) -> None:
            try:
                raw = await event.file.read()
                _, prev = session.attach_adc_s1p(
                    slot_id,
                    raw,
                    str(event.file.name or "adc_load.s1p"),
                    evidence_origin=box["evidence_origin"],
                    note=str(box["note"] or "").strip() or None,
                )
                for w in prev.warnings:
                    ui.notify(w, type="warning")
                ui.notify(f"Attached {prev.filename} ({prev.n_points} pts, max |S11|={prev.max_s11_mag:.3f})", type="positive")
            except Exception as exc:
                ui.notify(f"ADC .s1p attach failed: {exc}", type="negative")
                return
            dlg.close()
            on_applied()

        ui.upload(label="Select .s1p file", auto_upload=True, on_upload=_on_upload).props('accept=".s1p"').classes(
            "w-full mb-2"
        )
        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=dlg.close).props("flat dense")
    dlg.open()
