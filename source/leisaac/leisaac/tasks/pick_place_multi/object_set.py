"""Duplo 2x2 object library for PickPlaceMulti.

This module is the single source of truth for geometry, color, mass, symmetry,
and grasp axes. It has no Isaac / Isaac Lab imports so host scripts can import
it directly.

Robot-base frame
----------------
Origin: SO101 ``base`` link.
+z: up. The table top is at env z = 0, the height used by recorded demos,
4 cm below the base's lowest support face. See ``table_geom.py``.
At ``shoulder_pan = 0`` the arm hangs along −y, and that direction is into
the table. The table edge is the rear edge of the base (max y). +x runs
along that edge, toward front-camera image left.

Gripper / workspace parameters
------------------------------
USD: ``assets/robots/so101_follower.usd``.
Joint limit: gripper in [-10, 100] deg (see ``SO101_FOLLOWER_USD_JOINT_LIMLITS``).
Nominal SO-101 inner pad-to-pad opening at the open stop is ~50 mm, which clears
a 31.7 mm Duplo 2x2 brick. Finger pad dimensions used for grasp feasibility are
20 mm (along the jaw) by 15 mm (thickness in the closing direction).

Reachable fan used for layouts: ``shoulder_pan`` is limited to ±110 deg and
``theta_ee ≈ -90 deg - pan``, covering r in [0.12, 0.24] m, theta in [-150, -30] deg.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Brick nominals (metres unless noted)
# ---------------------------------------------------------------------------
DUPLO_PITCH = 0.0160
DUPLO_BRICK_XY = 0.0317
DUPLO_BODY_H = 0.0192
DUPLO_STUD_H = 0.0045
DUPLO_STUD_D = 0.0094
MASS_PER_BRICK_KG = 0.005
FRICTION_STATIC = 0.50
FRICTION_DYNAMIC = 0.40
RESTITUTION = 0.0

# Gripper geometry used by layout feasibility and grasp checks.
# Inner pad opening is ~50 mm; body-origin gripper<->jaw distance is 36.2 mm
# at both joint stops (link frames, not pads).
SO101_GRIPPER = {
    "max_opening_m": 0.050,
    "min_opening_m": 0.000,
    "finger_length_m": 0.020,  # along jaw / object long axis in top view
    "finger_width_m": 0.015,  # thickness along closing direction
    "opening_margin_m": 0.005,
    "required_opening_m": 0.042,  # 31.7 mm + 10 mm
    "sim_body_origin_dist_m": 0.0362,
    "feasible": True,
}

WORKSPACE_R = (0.12, 0.24)
WORKSPACE_THETA_DEG = (-150.0, -30.0)
# Target centre must sit far enough out for a top-down pinch clear of the base.
TARGET_R_MIN = 0.18

ZONE_SIZE = 0.10
# 10 cm squares centred on the -y fan (r = 0.17 m). Corners stay inside the fan.
ZONE_SLOTS = (
    (-0.0581, -0.1597),  # -110 deg
    (0.0, -0.1700),  # -90 deg, along -y
    (0.0581, -0.1597),  # -70 deg
)

# Fixed 0-1 linear RGB values for the four Cube-task objects (written directly to
# UsdPreviewSurface diffuseColor), matched to the real Duplo bricks while keeping
# the original object/asset names so recorded demos and layouts stay valid:
#   yellow_cube  (2x2 stacked)  -> peach / coral orange
#   blue_step    (2-brick step) -> pastel mint / light teal
#   green_bridge (3-brick arch) -> warm pastel yellow
#   black_diag   (2-brick diag) -> charcoal black
COLOR_SRGB = {
    "orange": (1.0000, 0.3800, 0.1900),
    "mint": (0.2500, 0.6100, 0.5800),
    "yellow": (1.0000, 0.5700, 0.1500),
    "black": (0.0650, 0.0620, 0.0720),
    # Legacy aliases for the object slots.
    "blue": (0.2500, 0.6100, 0.5800),
    "green": (1.0000, 0.5700, 0.1500),
}


@dataclass(frozen=True)
class GraspAxis:
    """One pinch candidate in the object local frame.

    ``close_dir_deg`` is the yaw of the line connecting the two fingers
    (0 = close along +x, 90 = close along +y). ``z_range`` is the contact
    height band in metres. ``center_xy`` is the pinch point in the object
    xy plane.
    """

    center_xy: tuple[float, float]
    close_dir_deg: float
    z_range: tuple[float, float]


@dataclass
class DuploObject:
    """One rigid Duplo assembly."""

    name: str
    color_name: str
    color_rgb: tuple[float, float, float]
    bricks: tuple[tuple[float, float, int], ...]  # (x_m, y_m, layer)
    brick_size: float = DUPLO_BRICK_XY
    mass_per_brick: float = MASS_PER_BRICK_KG
    friction: tuple[float, float] = (FRICTION_STATIC, FRICTION_DYNAMIC)
    shape_symmetry_deg: float = 90.0
    grasp_axes: tuple[GraspAxis, ...] = ()
    nl_name: str = ""  # spoken appearance; ``name`` is the asset id and is not the color
    slot: int = 0

    @property
    def n_bricks(self) -> int:
        return len(self.bricks)

    @property
    def mass(self) -> float:
        return self.n_bricks * self.mass_per_brick

    @property
    def rest_height(self) -> float:
        """Root origin z when sitting flat on the table (origin = bbox bottom centre)."""
        return 0.0

    @property
    def body_height(self) -> float:
        max_layer = max(layer for _, _, layer in self.bricks)
        return (max_layer + 1) * DUPLO_BODY_H

    @property
    def height_with_studs(self) -> float:
        return self.body_height + DUPLO_STUD_H

    def brick_centers(self) -> np.ndarray:
        """(N, 3) brick body centres in the object frame (origin at bbox bottom centre)."""
        pts = []
        for x, y, layer in self.bricks:
            z = DUPLO_BODY_H * (layer + 0.5)
            pts.append((x, y, z))
        return np.asarray(pts, dtype=np.float64)

    def center_of_mass(self) -> np.ndarray:
        return self.brick_centers().mean(axis=0)

    def footprint_squares(self) -> np.ndarray:
        """(M, 2) unique brick xy centres projected to the table (metres)."""
        xy = np.asarray([(x, y) for x, y, _ in self.bricks], dtype=np.float64)
        # unique rows
        rounded = np.round(xy, 6)
        _, idx = np.unique(rounded, axis=0, return_index=True)
        return xy[np.sort(idx)]

    def box_corners(self) -> np.ndarray:
        """(8 * n_bricks, 3) corners of every brick body box, in the object frame.

        Origin is the bbox bottom centre, so an upright object has z in
        [0, body_height]. The studs are visual only and are not included.
        """
        half = self.brick_size * 0.5
        pts = []
        for x, y, layer in self.bricks:
            z0 = DUPLO_BODY_H * layer
            z1 = z0 + DUPLO_BODY_H
            for sx in (-half, half):
                for sy in (-half, half):
                    for z in (z0, z1):
                        pts.append((x + sx, y + sy, z))
        return np.asarray(pts, dtype=np.float64)

    @property
    def footprint_radius(self) -> float:
        squares = self.footprint_squares()
        half = self.brick_size * 0.5 * np.sqrt(2.0)
        radii = np.linalg.norm(squares, axis=1) + half
        return float(radii.max())

    def bbox_lwh(self) -> tuple[float, float, float]:
        squares = self.footprint_squares()
        half = self.brick_size * 0.5
        xs = np.concatenate([squares[:, 0] - half, squares[:, 0] + half])
        ys = np.concatenate([squares[:, 1] - half, squares[:, 1] + half])
        return float(xs.max() - xs.min()), float(ys.max() - ys.min()), self.height_with_studs


def _axes_xy(z_hi: float) -> tuple[GraspAxis, ...]:
    return (
        GraspAxis((0.0, 0.0), 0.0, (0.0, z_hi)),
        GraspAxis((0.0, 0.0), 90.0, (0.0, z_hi)),
    )


def _default_objects() -> list[DuploObject]:
    body2 = DUPLO_BODY_H * 2
    body1 = DUPLO_BODY_H
    pitch = DUPLO_PITCH
    return [
        DuploObject(
            slot=0,
            name="yellow_cube",
            color_name="orange",
            color_rgb=COLOR_SRGB["orange"],
            bricks=((0.0, 0.0, 0), (0.0, 0.0, 1)),
            shape_symmetry_deg=90.0,
            grasp_axes=_axes_xy(body2),
            nl_name="coral orange cube",
        ),
        DuploObject(
            slot=1,
            name="blue_step",
            color_name="mint",
            color_rgb=COLOR_SRGB["mint"],
            bricks=((-pitch * 0.5, 0.0, 0), (pitch * 0.5, 0.0, 1)),
            shape_symmetry_deg=360.0,
            grasp_axes=(GraspAxis((0.0, 0.0), 90.0, (0.0, body2)),),
            nl_name="mint step",
        ),
        DuploObject(
            slot=2,
            name="green_bridge",
            color_name="yellow",
            color_rgb=COLOR_SRGB["yellow"],
            bricks=((-pitch, 0.0, 0), (pitch, 0.0, 0), (0.0, 0.0, 1)),
            shape_symmetry_deg=180.0,
            grasp_axes=(GraspAxis((0.0, 0.0), 90.0, (0.0, body2)),),
            nl_name="yellow bridge",
        ),
        DuploObject(
            slot=3,
            name="black_diag",
            color_name="black",
            color_rgb=COLOR_SRGB["black"],
            bricks=((-pitch * 0.5, -pitch * 0.5, 0), (pitch * 0.5, pitch * 0.5, 1)),
            shape_symmetry_deg=360.0,
            grasp_axes=(
                GraspAxis((pitch * 0.5, pitch * 0.5), 0.0, (body1, body2)),
                GraspAxis((pitch * 0.5, pitch * 0.5), 90.0, (body1, body2)),
            ),
            nl_name="charcoal diagonal",
        ),
    ]


OBJECT_SET_DUPLO_DEFAULT: tuple[DuploObject, ...] = tuple(_default_objects())
OBJECT_NAMES: tuple[str, ...] = tuple(obj.name for obj in OBJECT_SET_DUPLO_DEFAULT)
NUM_OBJECTS = len(OBJECT_SET_DUPLO_DEFAULT)

# L1 (sparse) does not use black_diag as a target; it is always on the table as a distractor.
SPARSE_TARGET_POOL: tuple[int, ...] = (0, 1, 2)
FULL_TARGET_POOL: tuple[int, ...] = (0, 1, 2, 3)

BUILD_INSTRUCTIONS = {
    "yellow_cube": "Stack two coral-orange 2x2 bricks. Align all four studs.",
    "blue_step": "Put one mint 2x2 on the table. Offset the second mint 2x2 by one stud (16 mm) along the long axis and stack it.",
    "green_bridge": "Place two warm-yellow 2x2 bricks 32 mm apart (one stud gap). Span them with a third warm-yellow 2x2 on top.",
    "black_diag": "Put one charcoal 2x2 on the table. Stack the second charcoal 2x2 shifted one stud along both x and y (diagonal).",
}


def get_object_set(name: str = "duplo_default") -> tuple[DuploObject, ...]:
    if name in ("duplo_default", "default"):
        return OBJECT_SET_DUPLO_DEFAULT
    raise KeyError(f"Unknown object set {name!r}")


def object_by_name(name: str, object_set: Sequence[DuploObject] | None = None) -> DuploObject:
    object_set = OBJECT_SET_DUPLO_DEFAULT if object_set is None else object_set
    for obj in object_set:
        if obj.name == name:
            return obj
    raise KeyError(name)


def task_description(nl_name: str) -> str:
    return f"Pick up the {nl_name} and place it in the target zone."
