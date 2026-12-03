"""Sparse / dense layout sampling for PickPlaceMulti.

Host-runnable (numpy only). Used by ``generate_layouts.py`` to build the
offline layout bank, and by the env reset event to validate online jitter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence

import numpy as np

try:
    from .object_set import (
        DUPLO_BRICK_XY,
        NUM_OBJECTS,
        OBJECT_SET_DUPLO_DEFAULT,
        SO101_GRIPPER,
        SPARSE_TARGET_POOL,
        TARGET_R_MIN,
        WORKSPACE_THETA_DEG,
        WORKSPACE_R,
        ZONE_SIZE,
        ZONE_SLOTS,
        DuploObject,
        GraspAxis,
    )
except ImportError:  # host scripts import this file as a top-level module
    from object_set import (
        DUPLO_BRICK_XY,
        NUM_OBJECTS,
        OBJECT_SET_DUPLO_DEFAULT,
        SO101_GRIPPER,
        SPARSE_TARGET_POOL,
        TARGET_R_MIN,
        WORKSPACE_THETA_DEG,
        WORKSPACE_R,
        ZONE_SIZE,
        ZONE_SLOTS,
        DuploObject,
        GraspAxis,
    )

# Clearance / mode thresholds (metres).
MIN_GAP_GENERIC = 0.003
SPARSE_EDGE_GAP = 0.040
DENSE_NEIGHBOR_GAP = (0.005, 0.020)
DENSE_OTHER_GAP = 0.010
ZONE_INFLATE = 0.020
TABLE_EDGE_MARGIN = 0.05
FINGER_CLEARANCE = 0.0  # extra gap on top of geometric SAT


@dataclass
class Layout:
    layout_id: int
    mode: str  # "sparse" | "dense"
    template: str  # "" | "cluster" | "row" | "pair"
    active_slots: tuple[int, ...]
    target_slot: int
    zone_slot: int
    object_xy: tuple[tuple[float, float], ...]  # length 5, unused = (nan, nan)
    object_yaw: tuple[float, ...]  # length 5
    seed: int

    def to_json(self) -> dict:
        objects = []
        names = [obj.name for obj in OBJECT_SET_DUPLO_DEFAULT]
        for i, name in enumerate(names):
            xy = self.object_xy[i]
            if not np.isfinite(xy[0]):
                continue
            objects.append({"name": name, "xy": [float(xy[0]), float(xy[1])], "yaw": float(self.object_yaw[i])})
        zone_xy = ZONE_SLOTS[self.zone_slot]
        return {
            "layout_id": int(self.layout_id),
            "mode": self.mode,
            "template": self.template,
            "zone": {"slot": int(self.zone_slot), "xy": [float(zone_xy[0]), float(zone_xy[1])], "size": ZONE_SIZE},
            "target": names[self.target_slot],
            "active_slots": [int(s) for s in self.active_slots],
            "objects": objects,
            "seed": int(self.seed),
        }

    @classmethod
    def from_json(cls, data: dict, object_set: Sequence[DuploObject] | None = None) -> "Layout":
        object_set = OBJECT_SET_DUPLO_DEFAULT if object_set is None else object_set
        name_to_slot = {obj.name: obj.slot for obj in object_set}
        xy = [(float("nan"), float("nan"))] * NUM_OBJECTS
        yaw = [0.0] * NUM_OBJECTS
        active = []
        for item in data["objects"]:
            slot = name_to_slot[item["name"]]
            xy[slot] = (float(item["xy"][0]), float(item["xy"][1]))
            yaw[slot] = float(item["yaw"])
            active.append(slot)
        target = data["target"]
        target_slot = name_to_slot[target] if isinstance(target, str) else int(target)
        zone_slot = int(data["zone"]["slot"]) if isinstance(data["zone"], dict) else int(data["zone"])
        return cls(
            layout_id=int(data.get("layout_id", -1)),
            mode=str(data.get("mode", "sparse")),
            template=str(data.get("template", "")),
            active_slots=tuple(sorted(active)),
            target_slot=target_slot,
            zone_slot=zone_slot,
            object_xy=tuple(xy),
            object_yaw=tuple(yaw),
            seed=int(data.get("seed", 0)),
        )


def _rot2(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def square_corners(center: np.ndarray, yaw: float, size: float = DUPLO_BRICK_XY) -> np.ndarray:
    half = size * 0.5
    local = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], dtype=np.float64)
    return local @ _rot2(yaw).T + center.reshape(1, 2)


def _project(poly: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
    dots = poly @ axis
    return float(dots.min()), float(dots.max())


def _sat_interval_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Negative if overlapping, otherwise the gap."""
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return -min(a[1] - b[0], b[1] - a[0])


def polygon_gap(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Signed gap between two convex polygons. Negative = penetration depth."""
    axes = []
    for poly in (poly_a, poly_b):
        n = len(poly)
        edges = np.roll(poly, -1, axis=0) - poly
        normals = np.stack([-edges[:, 1], edges[:, 0]], axis=1)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        axes.append(normals / np.clip(norms, 1e-9, None))
    axes = np.concatenate(axes, axis=0)
    min_gap = -1e9
    min_sep = 1e9
    overlapping = True
    for axis in axes:
        gap = _sat_interval_distance(_project(poly_a, axis), _project(poly_b, axis))
        if gap > 0:
            overlapping = False
            min_sep = min(min_sep, gap)
        else:
            min_gap = max(min_gap, gap)
    if overlapping:
        return float(min_gap)
    # separating: also consider vertex-edge distances via the SAT gap
    return float(min_sep)


def footprint_polygons(obj: DuploObject, xy: np.ndarray, yaw: float) -> list[np.ndarray]:
    squares = obj.footprint_squares()
    polys = []
    rot = _rot2(yaw)
    for local in squares:
        world = rot @ local + xy
        polys.append(square_corners(world, yaw, obj.brick_size))
    return polys


def pair_edge_gap(obj_a: DuploObject, xy_a: np.ndarray, yaw_a: float, obj_b: DuploObject, xy_b: np.ndarray, yaw_b: float) -> float:
    polys_a = footprint_polygons(obj_a, xy_a, yaw_a)
    polys_b = footprint_polygons(obj_b, xy_b, yaw_b)
    gap = 1e9
    for pa in polys_a:
        for pb in polys_b:
            gap = min(gap, polygon_gap(pa, pb))
    return float(gap)


def zone_polygon(zone_xy: tuple[float, float], inflate: float = 0.0) -> np.ndarray:
    hx = ZONE_SIZE * 0.5 + inflate
    hy = ZONE_SIZE * 0.5 + inflate
    c = np.asarray(zone_xy, dtype=np.float64)
    return np.array([[c[0] - hx, c[1] - hy], [c[0] + hx, c[1] - hy], [c[0] + hx, c[1] + hy], [c[0] - hx, c[1] + hy]])


def in_fan(xy: np.ndarray, obj: DuploObject, r_range=WORKSPACE_R, theta_range=WORKSPACE_THETA_DEG) -> bool:
    """True if the object centre is inside the reachable fan."""
    del obj
    r = float(np.linalg.norm(xy))
    theta = float(np.degrees(np.arctan2(xy[1], xy[0])))
    return r_range[0] <= r <= r_range[1] and theta_range[0] <= theta <= theta_range[1]


def finger_polygons(obj: DuploObject, xy: np.ndarray, yaw: float, axis: GraspAxis) -> list[np.ndarray]:
    """Two finger sweep rectangles in the world xy plane for one grasp candidate."""
    rot = _rot2(yaw)
    center = rot @ np.asarray(axis.center_xy, dtype=np.float64) + xy
    close_yaw = yaw + np.radians(axis.close_dir_deg)
    close_dir = np.array([np.cos(close_yaw), np.sin(close_yaw)])
    along = np.array([-close_dir[1], close_dir[0]])  # jaw direction
    half_obj = obj.brick_size * 0.5
    offset = half_obj + SO101_GRIPPER["opening_margin_m"] + SO101_GRIPPER["finger_width_m"] * 0.5
    fl = SO101_GRIPPER["finger_length_m"]
    fw = SO101_GRIPPER["finger_width_m"]
    polys = []
    for sign in (-1.0, 1.0):
        c = center + sign * offset * close_dir
        # rectangle corners: ±along * fl/2, ±close * fw/2
        corners = []
        for a in (-0.5, 0.5):
            for b in (-0.5, 0.5):
                corners.append(c + a * fl * along + b * fw * close_dir)
        # order as a convex quad
        pts = np.stack(corners)
        # sort by angle around centre for a stable polygon
        ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
        polys.append(pts[np.argsort(ang)])
    return polys


def grasp_feasible(
    target: DuploObject,
    target_xy: np.ndarray,
    target_yaw: float,
    others: Iterable[tuple[DuploObject, np.ndarray, float]],
) -> bool:
    """True if at least one grasp axis has both fingers free of other objects and of self-occlusion."""
    self_polys = footprint_polygons(target, target_xy, target_yaw)
    other_polys = []
    for obj, xy, yaw in others:
        other_polys.extend(footprint_polygons(obj, xy, yaw))
    for axis in target.grasp_axes:
        fingers = finger_polygons(target, target_xy, target_yaw, axis)
        blocked = False
        for finger in fingers:
            for other in other_polys:
                if polygon_gap(finger, other) < FINGER_CLEARANCE:
                    blocked = True
                    break
            if blocked:
                break
            # self collision: ignore squares whose centre is the contacted brick
            contact = _rot2(target_yaw) @ np.asarray(axis.center_xy) + target_xy
            for sp in self_polys:
                sc = sp.mean(axis=0)
                if np.linalg.norm(sc - contact) < target.brick_size * 0.25:
                    continue  # this is the contacted brick
                if polygon_gap(finger, sp) < FINGER_CLEARANCE:
                    blocked = True
                    break
            if blocked:
                break
        if not blocked:
            return True
    return False


def _geometry_ok(
    mode: str,
    objects: Sequence[DuploObject],
    active: Sequence[int],
    target_slot: int,
    xy: np.ndarray,
    yaw: np.ndarray,
    zone_slot: int,
) -> bool:
    """Fan / zone / pairwise SAT. Grasp-axis clearance is optional (too strict for 20k banks)."""
    zone_poly = zone_polygon(ZONE_SLOTS[zone_slot], inflate=ZONE_INFLATE)
    for i in active:
        if not in_fan(xy[i], objects[i]):
            return False
        for poly in footprint_polygons(objects[i], xy[i], yaw[i]):
            if polygon_gap(poly, zone_poly) < 0.0:
                return False
    neighbor_in_band = False
    for a_i, i in enumerate(active):
        for j in active[a_i + 1 :]:
            gap = pair_edge_gap(objects[i], xy[i], yaw[i], objects[j], xy[j], yaw[j])
            if gap < MIN_GAP_GENERIC:
                return False
            if mode == "sparse" and gap < SPARSE_EDGE_GAP:
                return False
            if mode == "dense":
                if i != target_slot and j != target_slot and gap < DENSE_OTHER_GAP:
                    return False
                if target_slot in (i, j) and DENSE_NEIGHBOR_GAP[0] <= gap <= DENSE_NEIGHBOR_GAP[1]:
                    neighbor_in_band = True
    if mode == "dense" and not neighbor_in_band:
        return False
    return True


def _layout_ok(
    mode: str,
    objects: Sequence[DuploObject],
    active: Sequence[int],
    target_slot: int,
    xy: np.ndarray,
    yaw: np.ndarray,
    zone_slot: int,
    require_grasp: bool = False,
) -> bool:
    if not _geometry_ok(mode, objects, active, target_slot, xy, yaw, zone_slot):
        return False
    if not require_grasp:
        return True
    if target_slot not in active or not np.isfinite(xy[target_slot, 0]):
        return True
    others = [(objects[i], xy[i], yaw[i]) for i in active if i != target_slot]
    return grasp_feasible(objects[target_slot], xy[target_slot], yaw[target_slot], others)


def _sample_fan_xy(rng: np.random.Generator, r_range=WORKSPACE_R, theta_range=WORKSPACE_THETA_DEG) -> np.ndarray:
    # sample uniformly in area: r = sqrt(u) scaled
    t0, t1 = np.radians(theta_range[0]), np.radians(theta_range[1])
    u = rng.random()
    r = np.sqrt(u * (r_range[1] ** 2 - r_range[0] ** 2) + r_range[0] ** 2)
    theta = rng.uniform(t0, t1)
    return np.array([r * np.cos(theta), r * np.sin(theta)], dtype=np.float64)


def _sample_active(rng: np.random.Generator, n_probs: Sequence[float] | None = None) -> list[int]:
    """Every layout places the full object set on the table (no parked leftovers)."""
    del rng, n_probs
    return list(range(NUM_OBJECTS))


def _circles_clear(xy: np.ndarray, yaw: np.ndarray, active: Sequence[int], objects: Sequence[DuploObject], gap: float, new_i: int) -> bool:
    del yaw
    ri = objects[new_i].footprint_radius + gap
    for j in active:
        if j == new_i or not np.isfinite(xy[j, 0]):
            continue
        need = ri + objects[j].footprint_radius
        if np.linalg.norm(xy[new_i] - xy[j]) < need:
            return False
    return True


def _away_from_zone(xy: np.ndarray, obj: DuploObject, zone_slot: int) -> bool:
    zc = np.asarray(ZONE_SLOTS[zone_slot], dtype=np.float64)
    half = ZONE_SIZE * 0.5 + ZONE_INFLATE + 0.5 * obj.brick_size + 0.005
    return abs(xy[0] - zc[0]) >= half or abs(xy[1] - zc[1]) >= half


def sample_sparse(
    rng: np.random.Generator,
    objects: Sequence[DuploObject] = OBJECT_SET_DUPLO_DEFAULT,
    target_pool: Sequence[int] = SPARSE_TARGET_POOL,
    n_probs: Sequence[float] | None = None,
    max_tries: int = 150,
) -> Layout | None:
    for _ in range(max_tries):
        active = _sample_active(rng, n_probs)
        pool = [s for s in active if s in target_pool]
        if not pool:
            continue
        target_slot = int(rng.choice(pool))
        zone_slot = int(rng.integers(0, len(ZONE_SLOTS)))
        xy = np.full((NUM_OBJECTS, 2), np.nan)
        yaw = rng.uniform(0.0, 2.0 * np.pi, size=NUM_OBJECTS)  # overwritten per object below
        ok = True
        for i in active:
            placed = False
            for _try in range(80):
                cand = _sample_fan_xy(rng)
                if i == target_slot and float(np.linalg.norm(cand)) < TARGET_R_MIN:
                    continue
                xy[i] = cand
                if (
                    in_fan(cand, objects[i])
                    and _away_from_zone(cand, objects[i], zone_slot)
                    and _circles_clear(xy, yaw, active, objects, SPARSE_EDGE_GAP, i)
                ):
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if not ok:
            continue
        return Layout(
            layout_id=-1,
            mode="sparse",
            template="",
            active_slots=tuple(active),
            target_slot=target_slot,
            zone_slot=zone_slot,
            object_xy=tuple((float(a), float(b)) for a, b in xy),
            object_yaw=tuple(float(v) for v in yaw),
            seed=0,
        )
    return None


def _grasp_clear_heading(obj: DuploObject, yaw: float) -> float:
    """World heading along which a neighbour should sit so a grasp axis stays free.

    Objects that only pinch along local y get a neighbour along local x.
    """
    axes = obj.grasp_axes
    if len(axes) == 1:
        close = np.radians(axes[0].close_dir_deg)
        along = close + np.pi / 2.0
        return float(yaw + along)
    return float(yaw)


def _half_extent_along(obj: DuploObject, yaw: float, direction: np.ndarray) -> float:
    """Support distance of the footprint from the object origin along ``direction``."""
    u = direction / max(float(np.linalg.norm(direction)), 1e-9)
    rot = _rot2(yaw)
    ex = rot @ np.array([1.0, 0.0])
    ey = rot @ np.array([0.0, 1.0])
    half_sq = 0.5 * obj.brick_size * (abs(float(u @ ex)) + abs(float(u @ ey)))
    squares = obj.footprint_squares()
    if squares.size == 0:
        return half_sq
    world = squares @ rot.T
    return float(np.max(np.abs(world @ u)) + half_sq)


def _offset_for_gap(obj_a: DuploObject, obj_b: DuploObject, heading: float, gap: float) -> np.ndarray:
    direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    dist = _half_extent_along(obj_a, 0.0, direction) + _half_extent_along(obj_b, 0.0, direction) + gap
    # yaw is applied by the caller; extents here are a yaw=0 estimate used only as fallback.
    return dist * direction


def _nudge_to_gap(
    obj_a: DuploObject,
    xy_a: np.ndarray,
    yaw_a: float,
    obj_b: DuploObject,
    yaw_b: float,
    heading: float,
    gap_lo: float,
    gap_hi: float,
) -> np.ndarray | None:
    """One-shot placement along ``heading`` using support extents, then a SAT check."""
    direction = np.array([np.cos(heading), np.sin(heading)], dtype=np.float64)
    target_gap = 0.5 * (gap_lo + gap_hi)
    dist = _half_extent_along(obj_a, yaw_a, direction) + _half_extent_along(obj_b, yaw_b, direction) + target_gap
    xy_b = xy_a + dist * direction
    gap = pair_edge_gap(obj_a, xy_a, yaw_a, obj_b, xy_b, yaw_b)
    if gap_lo - 0.002 <= gap <= gap_hi + 0.01 and gap >= MIN_GAP_GENERIC:
        return xy_b
    if gap < MIN_GAP_GENERIC:
        xy_b = xy_a + (dist + (MIN_GAP_GENERIC - gap) + 0.002) * direction
        gap = pair_edge_gap(obj_a, xy_a, yaw_a, obj_b, xy_b, yaw_b)
        if gap >= MIN_GAP_GENERIC:
            return xy_b
        return None
    return xy_b


def _dense_cluster(rng: np.random.Generator, active: list[int], target_slot: int, objects: Sequence[DuploObject]) -> tuple[np.ndarray, np.ndarray] | None:
    xy = np.full((NUM_OBJECTS, 2), np.nan)
    yaw = rng.uniform(0.0, 2.0 * np.pi, size=NUM_OBJECTS)
    centre = _sample_fan_xy(rng, r_range=(0.14, 0.22), theta_range=(-45.0, 45.0))
    xy[target_slot] = centre
    others = [i for i in active if i != target_slot]
    base_h = _grasp_clear_heading(objects[target_slot], yaw[target_slot])
    placed = [target_slot]
    for k, i in enumerate(others):
        if k < 2:
            heading = base_h + (0.0 if k == 0 else np.pi)
            cand = _nudge_to_gap(
                objects[target_slot], centre, yaw[target_slot],
                objects[i], yaw[i], heading, *DENSE_NEIGHBOR_GAP,
            )
        else:
            heading = base_h + rng.uniform(-0.6, 0.6) + np.pi / 2.0
            cand = _nudge_to_gap(
                objects[target_slot], centre, yaw[target_slot],
                objects[i], yaw[i], heading, 0.04, 0.10,
            )
        if cand is None:
            return None
        xy[i] = cand
        placed.append(i)
    return xy, yaw


def _dense_row(rng: np.random.Generator, active: list[int], target_slot: int, objects: Sequence[DuploObject]) -> tuple[np.ndarray, np.ndarray] | None:
    xy = np.full((NUM_OBJECTS, 2), np.nan)
    yaw = np.full(NUM_OBJECTS, rng.uniform(0.0, 2.0 * np.pi))
    heading = _grasp_clear_heading(objects[target_slot], yaw[target_slot])
    n_near = 1 if len(active) == 3 else 2
    others = [i for i in active if i != target_slot]
    rng.shuffle(others)
    centre = _sample_fan_xy(rng, r_range=(0.14, 0.22), theta_range=(-45.0, 45.0))
    xy[target_slot] = centre
    prev = target_slot
    for k, i in enumerate(others):
        sign = 1.0 if k % 2 == 0 else -1.0
        h = heading if sign > 0 else heading + np.pi
        lo, hi = DENSE_NEIGHBOR_GAP if k < n_near else (0.04, 0.10)
        cand = _nudge_to_gap(objects[prev], xy[prev], yaw[prev], objects[i], yaw[i], h, lo, hi)
        if cand is None:
            return None
        xy[i] = cand
        prev = i if k < n_near else target_slot
    return xy, yaw


def _dense_pair(rng: np.random.Generator, active: list[int], target_slot: int, objects: Sequence[DuploObject]) -> tuple[np.ndarray, np.ndarray] | None:
    xy = np.full((NUM_OBJECTS, 2), np.nan)
    yaw = rng.uniform(0.0, 2.0 * np.pi, size=NUM_OBJECTS)
    others = [i for i in active if i != target_slot]
    neighbour = others[int(rng.integers(0, len(others)))]
    centre = _sample_fan_xy(rng, r_range=(0.14, 0.22), theta_range=(-45.0, 45.0))
    xy[target_slot] = centre
    heading = _grasp_clear_heading(objects[target_slot], yaw[target_slot])
    cand = _nudge_to_gap(
        objects[target_slot], centre, yaw[target_slot],
        objects[neighbour], yaw[neighbour], heading, *DENSE_NEIGHBOR_GAP,
    )
    if cand is None:
        return None
    xy[neighbour] = cand
    for i in others:
        if i == neighbour:
            continue
        placed = False
        for _try in range(80):
            trial = _sample_fan_xy(rng)
            xy[i] = trial
            if not in_fan(trial, objects[i]):
                continue
            clear = True
            for j in active:
                if j == i or not np.isfinite(xy[j, 0]):
                    continue
                if pair_edge_gap(objects[i], xy[i], yaw[i], objects[j], xy[j], yaw[j]) < DENSE_OTHER_GAP:
                    clear = False
                    break
            if clear:
                placed = True
                break
        if not placed:
            return None
    return xy, yaw


def sample_dense(
    rng: np.random.Generator,
    objects: Sequence[DuploObject] = OBJECT_SET_DUPLO_DEFAULT,
    target_pool: Sequence[int] = tuple(range(NUM_OBJECTS)),
    n_probs: Sequence[float] | None = None,
    template_weights: Sequence[float] = (0.34, 0.33, 0.33),
    max_tries: int = 250,
) -> Layout | None:
    templates = ("cluster", "row", "pair")
    samplers = {"cluster": _dense_cluster, "row": _dense_row, "pair": _dense_pair}
    w = np.asarray(template_weights, dtype=np.float64)
    w = w / w.sum()
    for _ in range(max_tries):
        active = _sample_active(rng, n_probs)
        pool = [s for s in active if s in target_pool]
        if not pool:
            continue
        target_slot = int(rng.choice(pool))
        template = str(rng.choice(templates, p=w))
        packed = samplers[template](rng, active, target_slot, objects)
        if packed is None:
            continue
        xy, yaw = packed
        if float(np.linalg.norm(xy[target_slot])) < TARGET_R_MIN:
            continue
        penetrated = False
        for a_i, i in enumerate(active):
            for j in active[a_i + 1 :]:
                if pair_edge_gap(objects[i], xy[i], yaw[i], objects[j], xy[j], yaw[j]) < MIN_GAP_GENERIC:
                    penetrated = True
                    break
            if penetrated:
                break
        if penetrated:
            continue
        zone_slot = None
        for zs in range(len(ZONE_SLOTS)):
            if all(_away_from_zone(xy[i], objects[i], zs) for i in active):
                zone_slot = zs
                break
        if zone_slot is None:
            continue
        return Layout(
            layout_id=-1,
            mode="dense",
            template=template,
            active_slots=tuple(active),
            target_slot=target_slot,
            zone_slot=zone_slot,
            object_xy=tuple((float(a), float(b)) for a, b in xy),
            object_yaw=tuple(float(v) for v in yaw),
            seed=0,
        )
    return None


def sample_layout(mode: str, rng: np.random.Generator, **kwargs) -> Layout | None:
    if mode == "sparse":
        return sample_sparse(rng, **kwargs)
    if mode == "dense":
        return sample_dense(rng, **kwargs)
    raise ValueError(f"Unknown mode {mode}")


def layout_signature(layout: Layout) -> tuple:
    xy = tuple((round(a, 4), round(b, 4)) if np.isfinite(a) else (None, None) for a, b in layout.object_xy)
    yaw = tuple(round(v, 4) if np.isfinite(layout.object_xy[i][0]) else None for i, v in enumerate(layout.object_yaw))
    return (layout.mode, layout.target_slot, layout.zone_slot, layout.active_slots, xy, yaw)


def resample_rigid_jitter(
    layout: Layout,
    rng: np.random.Generator,
    max_tries: int = 8,
    rot_deg: float = 10.0,
    trans_m: float = 0.01,
    objects: Sequence[DuploObject] = OBJECT_SET_DUPLO_DEFAULT,
) -> Layout:
    """Rigid SE2 jitter about the fan centre. Retry until valid, else keep the seed layout."""
    r_mid = 0.5 * (WORKSPACE_R[0] + WORKSPACE_R[1])
    theta_mid = np.radians(0.5 * (WORKSPACE_THETA_DEG[0] + WORKSPACE_THETA_DEG[1]))
    centre = np.array([r_mid * np.cos(theta_mid), r_mid * np.sin(theta_mid)])
    for _ in range(max(1, int(max_tries))):
        dtheta = np.radians(rng.uniform(-rot_deg, rot_deg))
        dxy = rng.uniform(-trans_m, trans_m, size=2)
        rot = _rot2(dtheta)
        new_xy = []
        new_yaw = []
        for xy, yaw in zip(layout.object_xy, layout.object_yaw):
            if not np.isfinite(xy[0]):
                new_xy.append((float("nan"), float("nan")))
                new_yaw.append(0.0)
                continue
            p = rot @ (np.asarray(xy) - centre) + centre + dxy
            new_xy.append((float(p[0]), float(p[1])))
            new_yaw.append(float(yaw + dtheta))
        xy_arr = np.asarray(new_xy, dtype=np.float64)
        yaw_arr = np.asarray(new_yaw, dtype=np.float64)
        if _layout_ok(layout.mode, objects, layout.active_slots, layout.target_slot, xy_arr, yaw_arr, layout.zone_slot):
            return Layout(
                layout_id=layout.layout_id,
                mode=layout.mode,
                template=layout.template,
                active_slots=layout.active_slots,
                target_slot=layout.target_slot,
                zone_slot=layout.zone_slot,
                object_xy=tuple(new_xy),
                object_yaw=tuple(new_yaw),
                seed=layout.seed,
            )
    return layout


def apply_rigid_jitter(
    layout: Layout,
    rng: np.random.Generator,
    rot_deg: float = 10.0,
    trans_m: float = 0.01,
    objects: Sequence[DuploObject] = OBJECT_SET_DUPLO_DEFAULT,
) -> Layout:
    """One jitter attempt; revert if it leaves the fan or collides."""
    return resample_rigid_jitter(layout, rng, max_tries=1, rot_deg=rot_deg, trans_m=trans_m, objects=objects)
