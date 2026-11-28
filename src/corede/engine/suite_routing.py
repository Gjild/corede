"""Exact binary64 Hz interval routing, seam detection, sample-plan, and tuner assignment.

Zero NiceGUI imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from corede.engine.suite_models import (
    Allocation,
    FreqIntervalHz,
    OperatingCase,
    OperatingConfiguration,
    SampleGridSpec,
    Service,
    SystemInterface,
    SystemSuite,
)


@dataclass(frozen=True)
class RouteAtom:
    """Atomic open span or exact boundary point in normalized service centers."""

    kind: Literal["point", "open_span"]
    f_lo_hz: float
    f_hi_hz: float
    status: Literal["owned", "uncovered", "unresolved"]
    allocation_id: str | None = None
    instance_id: str | None = None
    interface_id: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class SelectedSpan:
    """Maximal contiguous owned region for one physical route (instance_id, interface_id)."""

    instance_id: str
    interface_id: str
    f_lo_hz: float
    f_hi_hz: float
    include_lo: bool
    include_hi: bool
    allocation_ids: tuple[str, ...] = ()

    def contains(self, f_hz: float) -> bool:
        if self.f_lo_hz == self.f_hi_hz:
            return self.include_lo and self.include_hi and f_hz == self.f_lo_hz
        lo_ok = (f_hz >= self.f_lo_hz) if self.include_lo else (f_hz > self.f_lo_hz)
        hi_ok = (f_hz <= self.f_hi_hz) if self.include_hi else (f_hz < self.f_hi_hz)
        return lo_ok and hi_ok


@dataclass(frozen=True)
class DetectedSeam:
    """Physical route change at an exact boundary frequency within a contiguous union interval."""

    seam_freq_hz: float
    from_instance_id: str
    from_interface_id: str
    from_allocation_id: str
    to_instance_id: str
    to_interface_id: str
    to_allocation_id: str
    owner_at_seam_instance_id: str | None
    owner_at_seam_interface_id: str | None
    owner_at_seam_allocation_id: str | None


@dataclass(frozen=True)
class ServiceRoutingResult:
    """Complete binary64 routing, coverage, seam, and owned-span result for one Service."""

    service_id: str
    normalized_union_hz: list[tuple[float, float]]
    atoms: list[RouteAtom]
    selected_spans: list[SelectedSpan]
    uncovered_spans: list[RouteAtom]
    unresolved_spans: list[RouteAtom]
    seams: list[DetectedSeam]
    owned_instances: frozenset[str]
    owned_paths: frozenset[tuple[str, str]]
    is_fully_allocated: bool
    has_uncovered: bool
    has_unresolved: bool


@dataclass(frozen=True)
class PlannedCoordinate:
    """Single sample coordinate tagged with purposes, mandatory status, and exact owner."""

    freq_hz: float
    mandatory: bool
    purposes: tuple[str, ...]
    owner_status: Literal["owned", "uncovered", "unresolved"]
    owner_instance_id: str | None = None
    owner_interface_id: str | None = None
    owner_allocation_id: str | None = None


@dataclass(frozen=True)
class SamplePlan:
    """Requirement-scoped sample plan with owned regions and mandatory/optional coordinates."""

    coordinates: list[PlannedCoordinate]
    unrepresentable_regions: list[tuple[float, float]] = field(default_factory=list)
    routed_spans: list[SelectedSpan] = field(default_factory=list)


@dataclass(frozen=True)
class TunerAssignmentResult:
    """Simultaneous-case instance assignment check."""

    case_id: str
    status: Literal["PASS", "FAIL", "UNEVALUATED", "NOT_APPLICABLE"]
    conflicts: list[tuple[str, str, str]] = field(default_factory=list)  # (instance_id, svc_a, svc_b)
    uncovered_services: list[str] = field(default_factory=list)
    unresolved_services: list[str] = field(default_factory=list)
    reason: str = ""


def normalize_intervals_union(intervals: Sequence[FreqIntervalHz | tuple[float, float]]) -> list[tuple[float, float]]:
    """Form the exact binary64 union of touching or overlapping closed intervals."""
    pairs: list[tuple[float, float]] = []
    for iv in intervals:
        if isinstance(iv, FreqIntervalHz):
            pairs.append((float(iv.f_min_hz), float(iv.f_max_hz)))
        else:
            pairs.append((float(iv[0]), float(iv[1])))
    if not pairs:
        return []
    pairs.sort(key=lambda p: (p[0], p[1]))
    merged: list[tuple[float, float]] = [pairs[0]]
    for lo, hi in pairs[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def intersect_intervals(
    a_list: Sequence[tuple[float, float]],
    b_list: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Exact binary64 intersection of two sorted disjoint closed-interval lists."""
    out: list[tuple[float, float]] = []
    i, j = 0, 0
    while i < len(a_list) and j < len(b_list):
        a_lo, a_hi = a_list[i]
        b_lo, b_hi = b_list[j]
        lo = max(a_lo, b_lo)
        hi = min(a_hi, b_hi)
        if lo <= hi:
            out.append((lo, hi))
        if a_hi < b_hi:
            i += 1
        else:
            j += 1
    return out


def scoped_routing_gaps(
    routing: ServiceRoutingResult, scope: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Clip unresolved or uncovered atoms to a closed requirement scope, preserving endpoint ownership."""
    gaps = []
    for atom in routing.atoms:
        if atom.status == "owned":
            continue
        is_point = atom.kind == "point"
        for lo, hi in intersect_intervals([(atom.f_lo_hz, atom.f_hi_hz)], scope):
            include_lo = is_point or lo > atom.f_lo_hz
            include_hi = is_point or hi < atom.f_hi_hz
            if lo < hi or (include_lo and include_hi):
                gaps.append({
                    "f_lo_hz": lo, "include_lo": include_lo,
                    "f_hi_hz": hi, "include_hi": include_hi,
                    "status": atom.status, "reason": atom.reason,
                })
    return gaps


def _alloc_covers_point(alloc: Allocation, f_hz: float) -> bool:
    return any(iv.f_min_hz <= f_hz <= iv.f_max_hz for iv in alloc.eligible_intervals_hz)


def _alloc_covers_open_span(alloc: Allocation, lo_hz: float, hi_hz: float) -> bool:
    return any(iv.f_min_hz <= lo_hz and hi_hz <= iv.f_max_hz for iv in alloc.eligible_intervals_hz)


def classify_route_eligibility(
    instance_id: str,
    interface_id: str,
    config: OperatingConfiguration | None,
    interfaces: Mapping[str, SystemInterface],
) -> tuple[Literal["eligible", "ineligible", "unresolved"], str | None]:
    """Resolve configuration eligibility for a physical path before priority selection."""
    if config is None:
        return "unresolved", "missing_case_assignment"
    iface = interfaces.get(interface_id)
    if iface is None:
        return "unresolved", f"unknown_interface:{interface_id}"
    if iface.unresolved_attachment is not None:
        return "unresolved", f"unresolved_attachment:{iface.interface_id}"
    if iface.target_instance_id not in (None, instance_id) or (
        iface.internal_attachment is not None and iface.internal_attachment.instance_id != instance_id
    ):
        return "ineligible", f"interface_instance_mismatch:{iface.interface_id}"

    mode = config.instance_modes.get(instance_id)
    avail = config.interface_availability.get(interface_id)
    if avail == "unavailable":
        return "ineligible", f"interface_unavailable:{interface_id}"
    if mode in ("standby", "off"):
        return "ineligible", f"instance_{mode}:{instance_id}"
    if mode is None:
        return "unresolved", f"missing_instance_mode:{instance_id}"
    if avail is None or avail == "unresolved":
        return "unresolved", f"unresolved_interface_availability:{interface_id}"
    if iface.driver_resource_id is not None:
        drv_mode = config.resource_modes.get(iface.driver_resource_id)
        if drv_mode in ("standby", "off"):
            return "ineligible", f"driver_inactive:{iface.driver_resource_id}"
        if drv_mode is None:
            return "unresolved", f"missing_driver_mode:{iface.driver_resource_id}"
    return "eligible", None


def _resolve_atom_owner(
    kind: Literal["point", "open_span"],
    f_lo: float,
    f_hi: float,
    primaries: Sequence[Allocation],
    config: OperatingConfiguration | None,
    interfaces: Mapping[str, SystemInterface],
    service_id: str,
) -> RouteAtom:
    covering = [
        a
        for a in primaries
        if (_alloc_covers_point(a, f_lo) if kind == "point" else _alloc_covers_open_span(a, f_lo, f_hi))
    ]
    if not covering:
        return RouteAtom(kind=kind, f_lo_hz=f_lo, f_hi_hz=f_hi, status="uncovered", reason="no_primary_allocation")

    eligible: list[Allocation] = []
    unresolved: list[tuple[Allocation, str]] = []
    ineligible_reasons: set[str] = set()
    for a in covering:
        cls, reason = classify_route_eligibility(a.instance_id, a.interface_id, config, interfaces)
        if cls == "eligible":
            eligible.append(a)
        elif cls == "unresolved":
            unresolved.append((a, reason or "unresolved"))
        elif reason:
            ineligible_reasons.add(reason)

    if not eligible and not unresolved:
        reason = "; ".join(sorted(ineligible_reasons)) or "all_primaries_inactive_or_unavailable"
        return RouteAtom(kind=kind, f_lo_hz=f_lo, f_hi_hz=f_hi, status="uncovered", reason=reason)

    max_elig = max((a.priority for a in eligible), default=-math.inf)
    blocking_unres = [(a, r) for a, r in unresolved if a.priority >= max_elig]
    if blocking_unres:
        reasons = "; ".join(sorted({r for _, r in blocking_unres}))
        return RouteAtom(kind=kind, f_lo_hz=f_lo, f_hi_hz=f_hi, status="unresolved", reason=reasons)

    winners = [a for a in eligible if a.priority == max_elig]
    distinct_routes = {(w.instance_id, w.interface_id) for w in winners}
    if len(distinct_routes) > 1:
        ids = ", ".join(sorted(w.allocation_id for w in winners))
        raise ValueError(
            f"Established winning primary priority tie (priority={max_elig}) on service '{service_id}' "
            f"at [{f_lo!r}, {f_hi!r}] Hz between allocations: {ids}."
        )
    w = winners[0]
    return RouteAtom(
        kind=kind,
        f_lo_hz=f_lo,
        f_hi_hz=f_hi,
        status="owned",
        allocation_id=w.allocation_id,
        instance_id=w.instance_id,
        interface_id=w.interface_id,
    )


def resolve_service_routing(
    service: Service,
    allocations: Sequence[Allocation],
    config: OperatingConfiguration | None,
    interfaces: Mapping[str, SystemInterface],
) -> ServiceRoutingResult:
    """Resolve exact binary64 ownership, uncovered gaps, unresolved spans, and physical seams."""
    union_ivs = normalize_intervals_union(service.required_intervals_hz)
    primaries = [a for a in allocations if a.service_id == service.service_id and a.role == "primary"]

    atoms: list[RouteAtom] = []
    seams: list[DetectedSeam] = []

    for u_lo, u_hi in union_ivs:
        if u_lo == u_hi:
            atoms.append(_resolve_atom_owner("point", u_lo, u_hi, primaries, config, interfaces, service.service_id))
            continue

        pts: set[float] = {u_lo, u_hi}
        for a in primaries:
            for iv in a.eligible_intervals_hz:
                if u_lo <= iv.f_min_hz <= u_hi:
                    pts.add(iv.f_min_hz)
                if u_lo <= iv.f_max_hz <= u_hi:
                    pts.add(iv.f_max_hz)
        sorted_pts = sorted(pts)

        local_atoms: list[RouteAtom] = []
        for idx, pt in enumerate(sorted_pts):
            local_atoms.append(
                _resolve_atom_owner("point", pt, pt, primaries, config, interfaces, service.service_id)
            )
            if idx + 1 < len(sorted_pts):
                nxt = sorted_pts[idx + 1]
                if pt < nxt:
                    local_atoms.append(
                        _resolve_atom_owner("open_span", pt, nxt, primaries, config, interfaces, service.service_id)
                    )

        # Detect physical route changes within this contiguous union interval
        for i in range(1, len(local_atoms) - 1):
            mid = local_atoms[i]
            if mid.kind != "point":
                continue
            left = local_atoms[i - 1]
            right = local_atoms[i + 1]
            if left.kind == "open_span" and right.kind == "open_span":
                if left.status == "owned" and right.status == "owned":
                    if (left.instance_id, left.interface_id) != (right.instance_id, right.interface_id):
                        seams.append(
                            DetectedSeam(
                                seam_freq_hz=mid.f_lo_hz,
                                from_instance_id=left.instance_id or "",
                                from_interface_id=left.interface_id or "",
                                from_allocation_id=left.allocation_id or "",
                                to_instance_id=right.instance_id or "",
                                to_interface_id=right.interface_id or "",
                                to_allocation_id=right.allocation_id or "",
                                owner_at_seam_instance_id=mid.instance_id,
                                owner_at_seam_interface_id=mid.interface_id,
                                owner_at_seam_allocation_id=mid.allocation_id,
                            )
                        )
        atoms.extend(local_atoms)

    # Merge maximal contiguous SelectedSpans for identical physical route (instance_id, interface_id)
    selected_spans: list[SelectedSpan] = []
    cur_span: SelectedSpan | None = None
    for atom in atoms:
        if atom.status != "owned":
            if cur_span is not None:
                selected_spans.append(cur_span)
                cur_span = None
            continue
        assert atom.instance_id is not None and atom.interface_id is not None and atom.allocation_id is not None
        if cur_span is None:
            cur_span = SelectedSpan(
                instance_id=atom.instance_id,
                interface_id=atom.interface_id,
                f_lo_hz=atom.f_lo_hz,
                f_hi_hz=atom.f_hi_hz,
                include_lo=True,
                include_hi=True,
                allocation_ids=(atom.allocation_id,),
            )
        else:
            same_route = (cur_span.instance_id == atom.instance_id and cur_span.interface_id == atom.interface_id)
            contiguous = atom.f_lo_hz == cur_span.f_hi_hz
            if same_route and contiguous:
                a_ids = tuple(sorted(set(cur_span.allocation_ids) | {atom.allocation_id}))
                cur_span = SelectedSpan(
                    instance_id=cur_span.instance_id,
                    interface_id=cur_span.interface_id,
                    f_lo_hz=cur_span.f_lo_hz,
                    f_hi_hz=atom.f_hi_hz,
                    include_lo=cur_span.include_lo,
                    include_hi=True,
                    allocation_ids=a_ids,
                )
            else:
                selected_spans.append(cur_span)
                cur_span = SelectedSpan(
                    instance_id=atom.instance_id,
                    interface_id=atom.interface_id,
                    f_lo_hz=atom.f_lo_hz,
                    f_hi_hz=atom.f_hi_hz,
                    include_lo=True,
                    include_hi=True,
                    allocation_ids=(atom.allocation_id,),
                )
    if cur_span is not None:
        selected_spans.append(cur_span)

    # Refine include_lo / include_hi for selected_spans against point atoms at endpoints
    point_owner = {
        a.f_lo_hz: (a.status, a.instance_id, a.interface_id)
        for a in atoms
        if a.kind == "point"
    }
    refined_spans: list[SelectedSpan] = []
    for sp in selected_spans:
        if sp.f_lo_hz == sp.f_hi_hz:
            refined_spans.append(sp)
            continue
        p_lo = point_owner.get(sp.f_lo_hz)
        p_hi = point_owner.get(sp.f_hi_hz)
        inc_lo = p_lo is not None and p_lo[0] == "owned" and p_lo[1] == sp.instance_id and p_lo[2] == sp.interface_id
        inc_hi = p_hi is not None and p_hi[0] == "owned" and p_hi[1] == sp.instance_id and p_hi[2] == sp.interface_id
        refined_spans.append(
            SelectedSpan(
                instance_id=sp.instance_id,
                interface_id=sp.interface_id,
                f_lo_hz=sp.f_lo_hz,
                f_hi_hz=sp.f_hi_hz,
                include_lo=inc_lo,
                include_hi=inc_hi,
                allocation_ids=sp.allocation_ids,
            )
        )

    uncovered = [a for a in atoms if a.status == "uncovered"]
    unresolved = [a for a in atoms if a.status == "unresolved"]
    owned_insts = frozenset(a.instance_id for a in atoms if a.status == "owned" and a.instance_id is not None)
    owned_paths = frozenset(
        (a.instance_id, a.interface_id)
        for a in atoms
        if a.status == "owned" and a.instance_id is not None and a.interface_id is not None
    )
    return ServiceRoutingResult(
        service_id=service.service_id,
        normalized_union_hz=union_ivs,
        atoms=atoms,
        selected_spans=refined_spans,
        uncovered_spans=uncovered,
        unresolved_spans=unresolved,
        seams=seams,
        owned_instances=owned_insts,
        owned_paths=owned_paths,
        is_fully_allocated=(not uncovered and not unresolved),
        has_uncovered=bool(uncovered),
        has_unresolved=bool(unresolved),
    )


def generate_parent_grid_hz(sample_grid: SampleGridSpec | None, union_ivs: Sequence[tuple[float, float]]) -> list[float]:
    """Generate exact binary64 brief coordinates on authored parent ranges before clipping."""
    pts: set[float] = set()
    if sample_grid is not None:
        for rng in sample_grid.ranges:
            if rng.n_points is not None:
                arr = np.linspace(rng.f_min_hz, rng.f_max_hz, int(rng.n_points), dtype=np.float64)
                pts.update(float(x) for x in arr)
            elif rng.step_hz is not None:
                cur = rng.f_min_hz
                k = 0
                while True:
                    val = rng.f_min_hz + k * rng.step_hz
                    if val >= rng.f_max_hz:
                        break
                    pts.add(float(val))
                    k += 1
                    if k > 200_000:
                        raise ValueError("FreqGridRange step_hz generates > 200,000 points.")
                pts.add(float(rng.f_min_hz))
                pts.add(float(rng.f_max_hz))
        for f in sample_grid.explicit_freqs_hz:
            pts.add(float(f))
    else:
        for lo, hi in union_ivs:
            pts.add(float(lo))
            pts.add(float(hi))
    return sorted(pts)


def lookup_atom_owner(routing: ServiceRoutingResult, f_hz: float) -> RouteAtom | None:
    """Find the exact RouteAtom owning ``f_hz`` in binary64."""
    for a in routing.atoms:
        if a.kind == "point" and a.f_lo_hz == f_hz:
            return a
    for a in routing.atoms:
        if a.kind == "open_span" and a.f_lo_hz < f_hz < a.f_hi_hz:
            return a
    return None


def generate_requirement_sample_plan(
    service: Service,
    routing: ServiceRoutingResult,
    scope_intervals: Sequence[tuple[float, float]],
    *,
    member_breakpoints_by_instance: Mapping[str, Sequence[float]] = (),
    optional_refinements_hz: Sequence[float] = (),
) -> SamplePlan:
    """Build exact binary64 sample coordinates for a sampled requirement scope."""
    parent_pts = generate_parent_grid_hz(service.sample_grid, routing.normalized_union_hz)

    def _in_scope(f: float) -> bool:
        return any(lo <= f <= hi for lo, hi in scope_intervals)

    purposes_by_f: dict[float, set[str]] = {}
    mandatory_fs: set[float] = set()

    def _add(f: float, purpose: str, *, mandatory: bool) -> None:
        if not _in_scope(f):
            return
        purposes_by_f.setdefault(f, set()).add(purpose)
        if mandatory:
            mandatory_fs.add(f)

    for f in parent_pts:
        _add(f, "brief_grid", mandatory=True)
    for lo, hi in scope_intervals:
        _add(lo, "scope_edge", mandatory=True)
        _add(hi, "scope_edge", mandatory=True)
    for seam in routing.seams:
        _add(seam.seam_freq_hz, "seam", mandatory=True)
    for f in optional_refinements_hz:
        _add(float(f), "optional_refinement", mandatory=False)

    # Member breakpoints only on coordinates owned by that instance (or if owned by it)
    for inst_id, bps in member_breakpoints_by_instance.items():
        for bp in bps:
            f_bp = float(bp)
            if not _in_scope(f_bp):
                continue
            atom = lookup_atom_owner(routing, f_bp)
            if atom is not None and atom.status == "owned" and atom.instance_id == inst_id:
                _add(f_bp, "member_breakpoint", mandatory=True)

    # Ensure every owned positive-width region in scope has at least one mandatory interior point
    unrepresentable: list[tuple[float, float]] = []
    routed_spans: list[SelectedSpan] = []
    for sp in routing.selected_spans:
        clipped = intersect_intervals([(sp.f_lo_hz, sp.f_hi_hz)], scope_intervals)
        for c_lo, c_hi in clipped:
            if c_lo < c_hi or sp.contains(c_lo):
                routed_spans.append(SelectedSpan(
                    sp.instance_id, sp.interface_id, c_lo, c_hi, sp.contains(c_lo), sp.contains(c_hi),
                ))
            if c_lo == c_hi:
                atom = lookup_atom_owner(routing, c_lo)
                if atom is not None and atom.status == "owned" and atom.instance_id == sp.instance_id:
                    _add(c_lo, "singleton", mandatory=True)
                continue
            has_interior = any(c_lo < f < c_hi for f in mandatory_fs)
            if not has_interior:
                mid = 0.5 * (c_lo + c_hi)
                if not (c_lo < mid < c_hi):
                    mid = math.nextafter(c_lo, c_hi)
                if c_lo < mid < c_hi:
                    _add(mid, "owned_interior", mandatory=True)
                else:
                    unrepresentable.append((c_lo, c_hi))

    coords: list[PlannedCoordinate] = []
    for f in sorted(purposes_by_f):
        atom = lookup_atom_owner(routing, f)
        if atom is None:
            o_stat: Literal["owned", "uncovered", "unresolved"] = "uncovered"
            o_inst = o_iface = o_alloc = None
        else:
            o_stat = atom.status
            o_inst = atom.instance_id
            o_iface = atom.interface_id
            o_alloc = atom.allocation_id
        coords.append(
            PlannedCoordinate(
                freq_hz=f,
                mandatory=(f in mandatory_fs),
                purposes=tuple(sorted(purposes_by_f[f])),
                owner_status=o_stat,
                owner_instance_id=o_inst,
                owner_interface_id=o_iface,
                owner_allocation_id=o_alloc,
            )
        )
    return SamplePlan(coordinates=coords, unrepresentable_regions=unrepresentable, routed_spans=routed_spans)


def evaluate_tuner_assignment(
    case: OperatingCase,
    services: Sequence[Service],
    routings_by_service: Mapping[str, ServiceRoutingResult],
) -> TunerAssignmentResult:
    """Verify feasible disjoint instance assignment for simultaneous_independent cases."""
    if case.acquisition_mode != "simultaneous_independent":
        return TunerAssignmentResult(
            case_id=case.case_id,
            status="NOT_APPLICABLE",
            reason="Case does not require simultaneous independent acquisition.",
        )

    case_svcs = [s for s in services if s.case_id == case.case_id]
    inst_to_svcs: dict[str, list[str]] = {}
    uncovered: list[str] = []
    unresolved: list[str] = []

    for svc in case_svcs:
        rt = routings_by_service[svc.service_id]
        if rt.has_uncovered:
            uncovered.append(svc.service_id)
        if rt.has_unresolved:
            unresolved.append(svc.service_id)
        for iid in sorted(rt.owned_instances):
            inst_to_svcs.setdefault(iid, []).append(svc.service_id)

    conflicts: list[tuple[str, str, str]] = []
    for iid, svcs in sorted(inst_to_svcs.items()):
        if len(svcs) >= 2:
            for i in range(len(svcs)):
                for j in range(i + 1, len(svcs)):
                    conflicts.append((iid, svcs[i], svcs[j]))

    if conflicts:
        desc = ", ".join(f"{iid} ({sa} & {sb})" for iid, sa, sb in conflicts)
        return TunerAssignmentResult(
            case_id=case.case_id,
            status="FAIL",
            conflicts=conflicts,
            uncovered_services=uncovered,
            unresolved_services=unresolved,
            reason=f"Simultaneous tuner assignment conflict on instance(s): {desc}.",
        )
    if uncovered:
        return TunerAssignmentResult(
            case_id=case.case_id,
            status="FAIL",
            uncovered_services=uncovered,
            unresolved_services=unresolved,
            reason=f"Simultaneous tuner assignment incomplete due to uncovered service(s): {', '.join(uncovered)}.",
        )
    if unresolved:
        return TunerAssignmentResult(
            case_id=case.case_id,
            status="UNEVALUATED",
            unresolved_services=unresolved,
            reason=f"Simultaneous tuner assignment unresolved on service(s): {', '.join(unresolved)}.",
        )
    return TunerAssignmentResult(
        case_id=case.case_id,
        status="PASS",
        reason="All simultaneous services have complete ownership on disjoint receiver instances.",
    )


class RoutingValidationIssue(BaseModel):
    """Structured routing validation finding (blocking tie or non-blocking coverage gap)."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    service_id: str
    kind: Literal["priority_tie", "uncovered", "unresolved"]
    f_lo_hz: float
    f_hi_hz: float
    allocation_ids: list[str] = Field(default_factory=list)
    priority: int | None = None
    message: str


class RoutingServiceDiff(BaseModel):
    """Before/after routing comparison and validation findings for a single service."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    service_id: str
    before_selected: list[dict[str, Any]] = Field(default_factory=list)
    after_selected: list[dict[str, Any]] = Field(default_factory=list)
    before_uncovered: list[dict[str, Any]] = Field(default_factory=list)
    after_uncovered: list[dict[str, Any]] = Field(default_factory=list)
    before_unresolved: list[dict[str, Any]] = Field(default_factory=list)
    after_unresolved: list[dict[str, Any]] = Field(default_factory=list)
    before_seams: list[dict[str, Any]] = Field(default_factory=list)
    after_seams: list[dict[str, Any]] = Field(default_factory=list)
    issues: list[RoutingValidationIssue] = Field(default_factory=list)


class RoutingDiffPreview(BaseModel):
    """Pre-commit routing diff and validation preview across affected services."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    valid: bool
    blocking_issues: list[RoutingValidationIssue] = Field(default_factory=list)
    services: list[RoutingServiceDiff] = Field(default_factory=list)
    tuner_assignments: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _selected_to_dicts(rt: ServiceRoutingResult) -> list[dict[str, Any]]:
    return [
        {
            "instance_id": sp.instance_id,
            "interface_id": sp.interface_id,
            "f_lo_hz": sp.f_lo_hz,
            "f_hi_hz": sp.f_hi_hz,
            "include_lo": sp.include_lo,
            "include_hi": sp.include_hi,
            "allocation_ids": list(sp.allocation_ids),
        }
        for sp in rt.selected_spans
    ]


def _atoms_to_dicts(atoms: Sequence[RouteAtom]) -> list[dict[str, Any]]:
    return [
        {"kind": a.kind, "f_lo_hz": a.f_lo_hz, "f_hi_hz": a.f_hi_hz, "reason": a.reason}
        for a in atoms
    ]


def _seams_to_dicts(seams: Sequence[DetectedSeam]) -> list[dict[str, Any]]:
    return [
        {
            "seam_freq_hz": sm.seam_freq_hz,
            "from_instance_id": sm.from_instance_id,
            "from_interface_id": sm.from_interface_id,
            "to_instance_id": sm.to_instance_id,
            "to_interface_id": sm.to_interface_id,
        }
        for sm in seams
    ]


def _collect_priority_ties_for_service(
    service: Service,
    allocations: Sequence[Allocation],
    config: OperatingConfiguration | None,
    interfaces: Mapping[str, SystemInterface],
) -> list[RoutingValidationIssue]:
    """Detect all winning-priority ties for a service without raising."""
    union_ivs = normalize_intervals_union(service.required_intervals_hz)
    primaries = [a for a in allocations if a.service_id == service.service_id and a.role == "primary"]
    ties: list[RoutingValidationIssue] = []

    def _check_atom(kind: Literal["point", "open_span"], f_lo: float, f_hi: float) -> None:
        covering = [
            a
            for a in primaries
            if (_alloc_covers_point(a, f_lo) if kind == "point" else _alloc_covers_open_span(a, f_lo, f_hi))
        ]
        if not covering:
            return
        eligible: list[Allocation] = []
        unresolved: list[tuple[Allocation, str]] = []
        for a in covering:
            cls, reason = classify_route_eligibility(a.instance_id, a.interface_id, config, interfaces)
            if cls == "eligible":
                eligible.append(a)
            elif cls == "unresolved":
                unresolved.append((a, reason or "unresolved"))
        if not eligible:
            return
        max_elig = max(a.priority for a in eligible)
        if any(a.priority >= max_elig for a, _ in unresolved):
            return
        winners = [a for a in eligible if a.priority == max_elig]
        distinct_routes = {(w.instance_id, w.interface_id) for w in winners}
        if len(distinct_routes) > 1:
            ids = sorted(w.allocation_id for w in winners)
            coord_txt = (
                f"{f_lo / 1e6:.6f} MHz"
                if f_lo == f_hi
                else f"[{f_lo / 1e6:.6f}, {f_hi / 1e6:.6f}] MHz"
            )
            ties.append(
                RoutingValidationIssue(
                    service_id=service.service_id,
                    kind="priority_tie",
                    f_lo_hz=f_lo,
                    f_hi_hz=f_hi,
                    allocation_ids=ids,
                    priority=int(max_elig),
                    message=(
                        f"Winning primary priority tie (priority={int(max_elig)}) on service '{service.service_id}' "
                        f"at {coord_txt} between allocations: {', '.join(ids)}."
                    ),
                )
            )

    for u_lo, u_hi in union_ivs:
        if u_lo == u_hi:
            _check_atom("point", u_lo, u_hi)
            continue
        pts: set[float] = {u_lo, u_hi}
        for a in primaries:
            for iv in a.eligible_intervals_hz:
                if u_lo <= iv.f_min_hz <= u_hi:
                    pts.add(iv.f_min_hz)
                if u_lo <= iv.f_max_hz <= u_hi:
                    pts.add(iv.f_max_hz)
        sorted_pts = sorted(pts)
        for idx, pt in enumerate(sorted_pts):
            _check_atom("point", pt, pt)
            if idx + 1 < len(sorted_pts) and pt < sorted_pts[idx + 1]:
                _check_atom("open_span", pt, sorted_pts[idx + 1])
    return ties


def preview_routing_edit(
    current_suite: SystemSuite,
    candidate_suite: SystemSuite,
    *,
    service_ids: Sequence[str] | None = None,
) -> RoutingDiffPreview:
    """Compute before/after routing diffs and catch priority ties as structured blocking issues."""
    wanted = set(service_ids) if service_ids is not None else None
    cur_cfg_map = {c.config_id: c for c in current_suite.configurations}
    cur_assign = {ca.case_id: ca.config_id for ca in current_suite.case_assignments}
    cur_ifaces = {x.interface_id: x for x in current_suite.interfaces}

    cand_cfg_map = {c.config_id: c for c in candidate_suite.configurations}
    cand_assign = {ca.case_id: ca.config_id for ca in candidate_suite.case_assignments}
    cand_ifaces = {x.interface_id: x for x in candidate_suite.interfaces}
    cur_svcs = {s.service_id: s for s in current_suite.brief.services}

    blocking: list[RoutingValidationIssue] = []
    diffs: list[RoutingServiceDiff] = []
    after_routings: dict[str, ServiceRoutingResult] = {}

    for svc in candidate_suite.brief.services:
        if wanted is not None and svc.service_id not in wanted:
            continue

        b_sel: list[dict[str, Any]] = []
        b_unc: list[dict[str, Any]] = []
        b_unr: list[dict[str, Any]] = []
        b_seams: list[dict[str, Any]] = []
        c_svc = cur_svcs.get(svc.service_id)
        if c_svc is not None:
            c_cfg_id = cur_assign.get(c_svc.case_id)
            c_cfg = cur_cfg_map.get(c_cfg_id) if c_cfg_id is not None else None
            try:
                rt_before = resolve_service_routing(c_svc, current_suite.allocations, c_cfg, cur_ifaces)
                b_sel = _selected_to_dicts(rt_before)
                b_unc = _atoms_to_dicts(rt_before.uncovered_spans)
                b_unr = _atoms_to_dicts(rt_before.unresolved_spans)
                b_seams = _seams_to_dicts(rt_before.seams)
            except ValueError:
                pass

        n_cfg_id = cand_assign.get(svc.case_id)
        n_cfg = cand_cfg_map.get(n_cfg_id) if n_cfg_id is not None else None
        svc_issues: list[RoutingValidationIssue] = []
        a_sel: list[dict[str, Any]] = []
        a_unc: list[dict[str, Any]] = []
        a_unr: list[dict[str, Any]] = []
        a_seams: list[dict[str, Any]] = []

        ties = _collect_priority_ties_for_service(svc, candidate_suite.allocations, n_cfg, cand_ifaces)
        if ties:
            svc_issues.extend(ties)
            blocking.extend(ties)
        else:
            rt_after = resolve_service_routing(svc, candidate_suite.allocations, n_cfg, cand_ifaces)
            after_routings[svc.service_id] = rt_after
            a_sel = _selected_to_dicts(rt_after)
            a_unc = _atoms_to_dicts(rt_after.uncovered_spans)
            a_unr = _atoms_to_dicts(rt_after.unresolved_spans)
            a_seams = _seams_to_dicts(rt_after.seams)
            for ua in rt_after.uncovered_spans:
                svc_issues.append(
                    RoutingValidationIssue(
                        service_id=svc.service_id,
                        kind="uncovered",
                        f_lo_hz=ua.f_lo_hz,
                        f_hi_hz=ua.f_hi_hz,
                        message=f"Uncovered {ua.kind} [{ua.f_lo_hz / 1e6:.6f}, {ua.f_hi_hz / 1e6:.6f}] MHz ({ua.reason or 'gap'}).",
                    )
                )
            for ura in rt_after.unresolved_spans:
                svc_issues.append(
                    RoutingValidationIssue(
                        service_id=svc.service_id,
                        kind="unresolved",
                        f_lo_hz=ura.f_lo_hz,
                        f_hi_hz=ura.f_hi_hz,
                        message=f"Unresolved {ura.kind} [{ura.f_lo_hz / 1e6:.6f}, {ura.f_hi_hz / 1e6:.6f}] MHz ({ura.reason or 'unresolved'}).",
                    )
                )

        diffs.append(
            RoutingServiceDiff(
                service_id=svc.service_id,
                before_selected=b_sel,
                after_selected=a_sel,
                before_uncovered=b_unc,
                after_uncovered=a_unc,
                before_unresolved=b_unr,
                after_unresolved=a_unr,
                before_seams=b_seams,
                after_seams=a_seams,
                issues=svc_issues,
            )
        )

    tuner_assignments: dict[str, dict[str, Any]] = {}
    if not blocking:
        for case in candidate_suite.brief.cases:
            if case.acquisition_mode != "simultaneous_independent":
                continue
            services = [svc for svc in candidate_suite.brief.services if svc.case_id == case.case_id]
            touched = {service.service_id for service in services} & after_routings.keys()
            if not touched:
                continue
            cfg = cand_cfg_map.get(cand_assign.get(case.case_id, ""))
            try:
                case_routings = {
                    svc.service_id: after_routings.get(svc.service_id) or resolve_service_routing(
                        svc, candidate_suite.allocations, cfg, cand_ifaces,
                    )
                    for svc in services
                }
            except ValueError:
                # An existing conflict on another service prevents a complete case preview.
                tuner_assignments[case.case_id] = {"reason": "Resolve route conflicts on the other services in this case."}
                continue
            tuner = evaluate_tuner_assignment(case, services, case_routings)
            tuner_assignments[case.case_id] = {
                "reason": tuner.reason,
                "route_scope_changed": any(
                    diff.service_id in touched and diff.before_selected != diff.after_selected for diff in diffs
                ),
            }
    return RoutingDiffPreview(
        valid=not blocking, blocking_issues=blocking, services=diffs, tuner_assignments=tuner_assignments,
    )
