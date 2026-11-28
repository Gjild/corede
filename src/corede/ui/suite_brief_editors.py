"""Author operating cases and acquisition services without changing their identities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from nicegui import ui

from corede.engine import (
    FreqGridRange, FreqIntervalHz, OperatingCase, OperatingCondition, PhysicalRFPlane,
    SampleGridSpec, Service, SourceNoiseBasis, WindowSpec,
)
from corede.ui.form_parsing import parse_required_float, parse_required_int, parse_temp_corners, validate_freq_interval_mhz


def format_mhz_intervals(intervals: Sequence[FreqIntervalHz]) -> str:
    return "\n".join(f"{iv.f_min_hz / 1e6!r}, {iv.f_max_hz / 1e6!r}" for iv in intervals)


def parse_mhz_intervals(text: str, label: str) -> list[FreqIntervalHz]:
    result = []
    for row in text.splitlines():
        if not row.strip():
            continue
        parts = row.split(",")
        if len(parts) != 2:
            raise ValueError(f"{label}: enter one min, max pair per line in MHz.")
        pair, error = validate_freq_interval_mhz(*parts, label)
        if pair is None:
            raise ValueError(error)
        result.append(FreqIntervalHz(f_min_hz=pair[0] * 1e6, f_max_hz=pair[1] * 1e6))
    return result


def _number(label: str, fields: dict[str, Any], key: str) -> None:
    ui.number(label, value=fields[key], on_change=lambda e: fields.__setitem__(key, e.value)).props(
        "outlined dense clearable"
    ).classes("min-w-32 flex-1")


def _input(label: str, fields: dict[str, Any], key: str, *, readonly: bool = False) -> None:
    ui.input(label, value=fields[key] or "", on_change=lambda e: fields.__setitem__(key, e.value or "")).props(
        "outlined dense" + (" readonly" if readonly else "")
    ).classes("min-w-36 flex-1")


def open_case_editor(
    original: OperatingCase, on_save: Callable[[OperatingCase], None], *, editing: bool,
) -> None:
    fields = original.model_dump()
    fields["corners"] = ", ".join(map(str, original.sampled_temp_corners_c))
    locked_ids = {condition.condition_id for condition in original.conditions} if editing else set()
    with ui.dialog() as dialog, ui.card().classes("w-full max-w-2xl p-4"):
        ui.label("Edit Operating Case" if editing else "Add Operating Case").classes("text-base font-bold")
        error = ui.label("").classes("text-sm text-red-800")
        with ui.row().classes("w-full flex-wrap gap-2"):
            _input("Case ID", fields, "case_id", readonly=editing)
            _input("Label", fields, "label")
        with ui.row().classes("w-full flex-wrap gap-2"):
            ui.select(
                {"required": "Required", "exploratory": "Exploratory"},
                value=fields["role"], label="Role", on_change=lambda e: fields.__setitem__("role", e.value),
            ).props("outlined dense").classes("min-w-36 flex-1")
            ui.select(
                {"separate_dwells": "Separate Dwells", "simultaneous_independent": "Simultaneous Independent"},
                value=fields["acquisition_mode"], label="Acquisition",
                on_change=lambda e: fields.__setitem__("acquisition_mode", e.value),
            ).props("outlined dense").classes("min-w-36 flex-1")
            _input("Temp Corners (°C)", fields, "corners")
        ui.label("Named evidence conditions").classes("text-sm font-semibold")
        ui.label("Set dwell conditions independently of the sampled temperature corners.").classes("text-xs text-slate-600")

        @ui.refreshable
        def _conditions() -> None:
            for idx, condition in enumerate(fields["conditions"]):
                with ui.card().classes("w-full p-2 border"):
                    with ui.row().classes("w-full flex-wrap gap-2"):
                        _input("Condition ID", condition, "condition_id", readonly=condition["condition_id"] in locked_ids)
                        _input("Condition label", condition, "label")
                        _number("Dwell temperature (°C)", condition, "temp_c")
                        _number("Supply (V)", condition, "supply_v")
                    with ui.expansion("Dwell scope and envelope").classes("w-full"):
                        with ui.row().classes("w-full flex-wrap gap-2"):
                            _input("Dwell activity", condition, "dwell_label")
                            _input("Tuning activity", condition, "tuning_activity")
                            _input("Load profile", condition, "load_profile")
                        with ui.row().classes("w-full flex-wrap gap-2"):
                            ui.select(
                                {"steady_dwell": "Steady dwell", "bounded_envelope": "Bounded envelope"},
                                value=condition["kind"], label="Condition type",
                                on_change=lambda e, c=condition: c.__setitem__("kind", e.value),
                            ).props("outlined dense")
                            _input("Temperature envelope (°C, min,max)", condition, "span_text")
                            _input("Covered condition IDs (comma-separated)", condition, "coverage_text")
                    ui.button(
                        "Remove condition", icon="delete",
                        on_click=lambda i=idx: (fields["conditions"].pop(i), _conditions.refresh()),
                    ).props("flat dense no-caps color=negative")

        def _condition_draft(condition: OperatingCondition) -> dict[str, Any]:
            return {
                **condition.model_dump(),
                "span_text": ", ".join(map(str, condition.temp_span_c or ())),
                "coverage_text": ", ".join(condition.covers_condition_ids),
            }

        def _add_condition() -> None:
            used = {condition["condition_id"] for condition in fields["conditions"]} | locked_ids
            idx = len(used) + 1
            while f"dwell_{idx}" in used:
                idx += 1
            fields["conditions"].append(_condition_draft(OperatingCondition(
                condition_id=f"dwell_{idx}", label=f"Dwell {idx}",
            )))
            _conditions.refresh()

        fields["conditions"] = [_condition_draft(condition) for condition in original.conditions]
        _conditions()
        ui.button("Add condition", icon="add", on_click=_add_condition).props("outline dense no-caps")

        def _save() -> None:
            try:
                corners, issue = parse_temp_corners(fields["corners"]) if fields["corners"].strip() else ([], None)
                if issue:
                    raise ValueError(issue)
                conditions = []
                for condition in fields["conditions"]:
                    cooked = {k: v for k, v in condition.items() if k not in {"span_text", "coverage_text"}}
                    for key in ("dwell_label", "tuning_activity", "load_profile"):
                        cooked[key] = cooked[key].strip() or None if cooked[key] else None
                    cooked["condition_id"] = cooked["condition_id"].strip()
                    cooked["label"] = cooked["label"].strip() or cooked["condition_id"]
                    if condition["span_text"].strip():
                        span, issue = parse_temp_corners(condition["span_text"])
                        if issue or span is None or len(span) != 2:
                            raise ValueError("A temperature envelope needs a minimum and maximum.")
                        cooked["temp_span_c"] = tuple(span)
                    else:
                        cooked["temp_span_c"] = None
                    cooked["covers_condition_ids"] = [
                        value.strip() for value in condition["coverage_text"].split(",") if value.strip()
                    ]
                    conditions.append(OperatingCondition.model_validate(cooked))
                known_ids = {condition.condition_id for condition in conditions}
                if any(set(condition.covers_condition_ids) - known_ids for condition in conditions):
                    raise ValueError("Covered condition IDs must identify conditions in this case.")
                on_save(OperatingCase(
                    case_id=fields["case_id"].strip(), label=fields["label"].strip() or fields["case_id"].strip(),
                    role=fields["role"], acquisition_mode=fields["acquisition_mode"],
                    sampled_temp_corners_c=corners or [], conditions=conditions,
                ))
                dialog.close()
            except ValueError as exc:
                error.set_text(str(exc))

        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=dialog.close).props("flat dense")
            ui.button("Save Case" if editing else "Add Case", on_click=_save).props("unelevated dense color=primary")
    dialog.open()


def open_service_editor(
    original: Service, cases: Sequence[OperatingCase], planes: Sequence[PhysicalRFPlane],
    on_save: Callable[[Service], None], *, editing: bool,
) -> None:
    case_by_id = {case.case_id: case for case in cases}
    first, *extra = original.required_intervals_hz
    window = original.window_spec
    grid = original.sample_grid
    fields: dict[str, Any] = {
        "id": original.service_id, "label": original.label, "case": original.case_id, "plane": original.required_plane_id,
        "f_lo": first.f_min_hz / 1e6, "f_hi": first.f_max_hz / 1e6, "extra": format_mhz_intervals(extra),
        "rbw": original.rbw_hz / 1e3 if original.rbw_hz is not None else None,
        "rtbw": original.rtbw_hz / 1e6 if original.rtbw_hz is not None else None,
        "snr": original.ref_snr_db, "linearity": original.linearity_mode,
        "width": window.occupied_width_hz / 1e6 if window else 0.0,
        "guard": window.edge_guard_hz / 1e6 if window else 0.0,
        "criterion": window.acceptance_criterion if window else "centered_flatness",
        "window_conditions": list(window.required_condition_ids) if window else [
            condition.condition_id for condition in case_by_id[original.case_id].conditions[:1]
        ],
        "window_policy": window.evidence_policy if window else "default",
        "joint_conditions": list(original.joint_acquisition_condition_ids), "joint_policy": original.joint_acquisition_policy,
        "grid_ranges": "\n".join(
            f"{item.f_min_hz / 1e6!r}, {item.f_max_hz / 1e6!r}, "
            + (f"{item.n_points} points" if item.n_points else f"{item.step_hz!r} Hz")
            for item in grid.ranges
        ) if grid else "",
        "exact": ", ".join(repr(freq / 1e6) for freq in grid.explicit_freqs_hz) if grid else "",
        "adaptive": bool(grid and grid.adaptive_refinements),
    }
    initial = fields.copy()
    basis = original.source_noise_basis.model_dump()
    for leaf in ("sig_sig", "sig_im1", "im2_sig", "im2_im1"):
        basis[leaf] = (basis["t_ant_leaves_k"] or {}).get(leaf)
    initial_basis = basis.copy()
    policy = {"default": "Applicable declaration or measurement", "measured_only": "Measured only"}

    with ui.dialog() as dialog, ui.card().classes("w-full max-w-2xl p-4"):
        ui.label("Edit Service" if editing else "Add Required Service").classes("text-base font-bold")
        error = ui.label("").classes("text-sm text-red-800")
        with ui.row().classes("w-full flex-wrap gap-2"):
            _input("Service ID", fields, "id", readonly=editing)
            _input("Label", fields, "label")
            ui.select(
                {c.case_id: f"{c.label} ({c.case_id})" for c in cases}, value=fields["case"], label="Case",
                on_change=lambda e: (
                    fields.update(case=e.value, window_conditions=[], joint_conditions=[]), _acquisition.refresh()
                ),
            ).props("outlined dense").classes("min-w-40 flex-1")
            ui.select(
                {p.plane_id: f"{p.label} ({p.plane_id})" for p in planes}, value=fields["plane"], label="Required Plane",
                on_change=lambda e: fields.__setitem__("plane", e.value),
            ).props("outlined dense").classes("min-w-40 flex-1")
        with ui.row().classes("w-full flex-wrap gap-2"):
            _number("f_min (MHz)", fields, "f_lo")
            _number("f_max (MHz)", fields, "f_hi")
            _number("RBW (kHz)", fields, "rbw")
            _number("RTBW (MHz)", fields, "rtbw")
            _number("SNR (dB)", fields, "snr")
            ui.select(
                {"coherent": "Coherent IIP3", "incoherent": "Incoherent IIP3"}, value=fields["linearity"], label="Linearity",
                on_change=lambda e: fields.__setitem__("linearity", e.value), clearable=True,
            ).props("outlined dense").classes("min-w-40 flex-1")
        _number("Centered Window (MHz, 0=none)", fields, "width")

        @ui.refreshable
        def _acquisition() -> None:
            opts = {
                c.condition_id: f"{c.label} ({c.condition_id})"
                for c in case_by_id[fields["case"]].conditions
            }
            with ui.expansion("Window and simultaneous acquisition conditions").classes("w-full"):
                with ui.row().classes("w-full flex-wrap gap-2"):
                    _number("Window edge guard (MHz per side)", fields, "guard")
                    _input("Acceptance criterion", fields, "criterion")
                for key, label in (("window", "Window conditions"), ("joint", "Joint acquisition conditions")):
                    ui.select(
                        opts, value=fields[key + "_conditions"], multiple=True, label=label,
                        on_change=lambda e, k=key: fields.__setitem__(k + "_conditions", list(e.value or [])),
                    ).props("outlined dense").classes("w-full")
                    ui.select(
                        policy, value=fields[key + "_policy"], label=label.replace("conditions", "evidence"),
                        on_change=lambda e, k=key: fields.__setitem__(k + "_policy", e.value),
                    ).props("outlined dense").classes("w-full")

        _acquisition()
        with ui.expansion("Additional bands and sample grid").classes("w-full"):
            for key, label in (
                ("extra", "Additional center intervals (MHz, min,max per line)"),
                ("grid_ranges", "Grid ranges (MHz, one min,max,count points or min,max,step Hz per line)"),
                ("exact", "Exact sample centers (MHz, comma-separated)"),
            ):
                ui.textarea(
                    label, value=fields[key], on_change=lambda e, k=key: fields.__setitem__(k, e.value or ""),
                ).props("outlined dense rows=2").classes("w-full")
            ui.checkbox(
                "Allow adaptive refinements", value=fields["adaptive"],
                on_change=lambda e: fields.__setitem__("adaptive", e.value),
            )
            ui.label("The authored grid stays fixed when you change the service band. Clear the grid ranges and exact centers to use an automatic grid.").classes("text-xs text-slate-600")
        with ui.expansion("Source, noise and available stimulus").classes("w-full"):
            for key, label, choices in (
                ("source_mode", "Input source", {"member_antenna": "Member antenna", "nominal_50ohm": "Nominal 50 Ω", "brief_explicit": "Explicit Γ", "unset": "Unresolved"}),
                ("noise_mode", "Antenna noise", {"member_antenna": "Member antenna", "nominal_290k": "Nominal 290 K", "brief_explicit": "Explicit temperature", "unset": "Unresolved"}),
                ("stimulus_mode", "Available stimulus", {"cleared": "Cleared", "brief_explicit": "Explicit input power", "member_blocker_authorized": "Authorize member blocker"}),
            ):
                ui.select(
                    choices, value=basis[key], label=label, on_change=lambda e, k=key: basis.__setitem__(k, e.value),
                ).props("outlined dense").classes("w-full")
            with ui.row().classes("w-full flex-wrap gap-2"):
                for key, label in (
                    ("gamma_s_real", "Γ real"), ("gamma_s_imag", "Γ imaginary"), ("t_ant_signal_k", "Signal (K)"),
                    ("t_ant_image_k", "Image (K)"), ("p_avail_s_dbm", "Input power (dBm)"),
                    *((k, f"{k} noise (K)") for k in ("sig_sig", "sig_im1", "im2_sig", "im2_im1")),
                ):
                    _number(label, basis, key)

        def _save() -> None:
            try:
                pair, issue = validate_freq_interval_mhz(fields["f_lo"], fields["f_hi"], "Service band")
                if pair is None:
                    raise ValueError(issue)
                intervals = [
                    first if (fields["f_lo"], fields["f_hi"]) == (initial["f_lo"], initial["f_hi"])
                    else FreqIntervalHz(f_min_hz=pair[0] * 1e6, f_max_hz=pair[1] * 1e6),
                    *(extra if fields["extra"] == initial["extra"] else parse_mhz_intervals(fields["extra"], "Additional center intervals")),
                ]
                sample_grid = grid
                if any(fields[k] != initial[k] for k in ("grid_ranges", "exact", "adaptive")):
                    ranges = []
                    for line in fields["grid_ranges"].splitlines():
                        if not line.strip():
                            continue
                        parts = line.split(",")
                        if len(parts) != 3:
                            raise ValueError("Each sample-grid range needs min, max and a count or step.")
                        span = parse_mhz_intervals(",".join(parts[:2]), "Grid range")[0]
                        raw = parts[2].strip()
                        kwargs: dict[str, int | float | None]
                        if raw.endswith("Hz"):
                            step, issue = parse_required_float(raw.removesuffix("Hz"), "Grid step", gt=0)
                            kwargs = {"step_hz": step}
                        else:
                            count, issue = parse_required_int(raw.removesuffix("points").strip(), "Grid point count")
                            kwargs = {"n_points": count}
                        if issue:
                            raise ValueError(issue)
                        ranges.append(FreqGridRange(f_min_hz=span.f_min_hz, f_max_hz=span.f_max_hz, **kwargs))
                    exact = [float(value) * 1e6 for value in fields["exact"].split(",") if value.strip()]
                    sample_grid = SampleGridSpec(
                        ranges=ranges, explicit_freqs_hz=exact, adaptive_refinements=fields["adaptive"],
                    ) if ranges or exact else None
                elif not editing:
                    sample_grid = SampleGridSpec(ranges=[
                        FreqGridRange(f_min_hz=iv.f_min_hz, f_max_hz=iv.f_max_hz, n_points=11)
                        for iv in intervals
                    ])
                window_spec = None
                if fields["width"] and window and all(
                    fields[key] == initial[key] for key in ("width", "guard", "criterion", "window_conditions", "window_policy")
                ):
                    window_spec = window
                elif fields["width"]:
                    window_spec = WindowSpec(
                        occupied_width_hz=fields["width"] * 1e6, edge_guard_hz=(fields["guard"] or 0.0) * 1e6,
                        acceptance_criterion=fields["criterion"].strip(),
                        required_condition_ids=fields["window_conditions"], evidence_policy=fields["window_policy"],
                    )
                basis_data = {
                    key: basis[key] for key in SourceNoiseBasis.model_fields if key != "t_ant_leaves_k"
                }
                leaves = {key: basis[key] for key in ("sig_sig", "sig_im1", "im2_sig", "im2_im1") if basis[key] is not None}
                basis_data["t_ant_leaves_k"] = leaves or None
                updated = original.model_dump()
                updated.update(
                    service_id=fields["id"].strip(), label=fields["label"].strip() or fields["id"].strip(),
                    case_id=fields["case"], required_plane_id=fields["plane"], required_intervals_hz=intervals,
                    sample_grid=sample_grid, source_noise_basis=(
                        original.source_noise_basis if basis == initial_basis else SourceNoiseBasis.model_validate(basis_data)
                    ),
                    rbw_hz=original.rbw_hz if fields["rbw"] == initial["rbw"] else (
                        fields["rbw"] * 1e3 if fields["rbw"] is not None else None
                    ),
                    rtbw_hz=original.rtbw_hz if fields["rtbw"] == initial["rtbw"] else (
                        fields["rtbw"] * 1e6 if fields["rtbw"] is not None else None
                    ),
                    ref_snr_db=fields["snr"], linearity_mode=fields["linearity"],
                    window_spec=window_spec, joint_acquisition_condition_ids=fields["joint_conditions"],
                    joint_acquisition_policy=fields["joint_policy"],
                )
                on_save(Service.model_validate(updated))
                dialog.close()
            except ValueError as exc:
                error.set_text(str(exc))

        with ui.row().classes("w-full justify-end"):
            ui.button("Cancel", on_click=dialog.close).props("flat dense")
            ui.button("Save Service" if editing else "Add Service", on_click=_save).props("unelevated dense color=primary")
    dialog.open()
