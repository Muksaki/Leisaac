"""Real-desk table for PickPlaceMulti. No Isaac imports.

The robot stays at ``(0, 0, 0.01)`` with identity rotation, so the base frame
is the env frame shifted up by 1 cm. Measurements are from
``assets/robots/so101_follower.usd`` link ``base``, mesh ``base_so101_v2``.

At ``shoulder_pan = 0`` the arm hangs along **−Y**, and that is the direction
into the table. The clamp edge is the long edge of the base, perpendicular to
the arm: the rear edge (max Y, the side opposite the gripper). The short ends
of the plate (min/max X) are rounded and are not the table edge.

* rear edge: y = 0.0381 m
* image-right end (min X): x = -0.0347 m
* image-left end (max X): x = 0.0763 m
* lowest support face: z = 0.0300817 m

The simulated table top stays at the original task height (env z = 0), where
all recorded teleop demos placed their objects, so recordings stay valid. That
is ``BASE_LIFT`` (4.0 cm) below the support face. On the real desk the base is
raised by the same amount on a spacer. The carpet and walls keep their measured
offsets from the table top.
The table edge sits 2.5 mm outside the rear edge, on the carpet side (+Y).
The table extends toward −Y. Along the edge, +X is front-camera image left
(the handoff's image-left axis, once "into the table" is aligned with −Y).
The calibration-board seam is 210 mm past the image-right end, and the wall
is 1081 mm past the image-left end. A second table continues past the seam,
out of frame.
"""

from __future__ import annotations

# Base-link frame, metres. Rear edge is the long edge opposite the arm.
BASE_REAR_EDGE_Y = 0.0381
BASE_EDGE_X_RIGHT = -0.0347
BASE_EDGE_X_LEFT = 0.0763
BASE_SUPPORT_Z = 0.0300817

TABLE_EDGE_CLEARANCE = 0.0025
TABLE_RIGHT_SEAM = 0.210
TABLE_LEFT_TO_WALL = 1.081
TABLE_RIGHT_EXTRA = 0.70
TABLE_DEPTH = 1.20
TABLE_THICKNESS = 0.004
TABLE_HALF_HEIGHT = TABLE_THICKNESS * 0.5
GROUND_BELOW_TOP = 0.734
GROUND_THICKNESS = 0.02
# Carpet walls stand on the four carpet edges. The desk wall is the measured
# image-left end: its inner face is the table's +X face. Height is not measured.
WALL_THICKNESS = 0.04
WALL_HEIGHT = 2.4
# Env-frame table top of the original task, used by every recorded demo.
RECORDED_TABLE_TOP_Z = 0.0

# PickPlaceMultiEnvCfg.__post_init__ pose. Do not move the robot to match the table.
ROBOT_POS = (0.0, 0.0, 0.01)
# Gap between the base support face and the table top. The real base is raised
# by this much on a spacer. Must match base_lift_mm in correction_camera_raised.json.
BASE_LIFT = ROBOT_POS[2] + BASE_SUPPORT_Z - RECORDED_TABLE_TOP_Z


def table_layout(robot_pos: tuple[float, float, float] = ROBOT_POS) -> dict[str, tuple[float, float, float] | float]:
    """Env-frame table box and the carpet height for ``robot_pos``."""
    rx, ry, _ = robot_pos
    # Edge is horizontal (constant Y). Carpet is on the +Y side of the rear edge.
    y1 = BASE_REAR_EDGE_Y + TABLE_EDGE_CLEARANCE
    y0 = y1 - TABLE_DEPTH
    x0 = BASE_EDGE_X_RIGHT - TABLE_RIGHT_SEAM - TABLE_RIGHT_EXTRA
    x1 = BASE_EDGE_X_LEFT + TABLE_LEFT_TO_WALL
    top_z = RECORDED_TABLE_TOP_Z
    ground_size = (6.0, 6.0, GROUND_THICKNESS)
    floor_top = top_z - GROUND_BELOW_TOP
    return {
        "pos": ((x0 + x1) * 0.5 + rx, (y0 + y1) * 0.5 + ry, top_z - TABLE_HALF_HEIGHT),
        "size": (x1 - x0, y1 - y0, TABLE_THICKNESS),
        "top_z": top_z,
        "near_edge_y": y1,
        "ground_z": floor_top,
        "ground_pos": (rx, ry, floor_top - GROUND_THICKNESS * 0.5),
        "ground_size": ground_size,
        # Inner faces sit on the four edges of the carpet. Slabs overlap at the corners.
        "wall_px_pos": (rx + ground_size[0] * 0.5 + WALL_THICKNESS * 0.5, ry, floor_top + WALL_HEIGHT * 0.5),
        "wall_nx_pos": (rx - ground_size[0] * 0.5 - WALL_THICKNESS * 0.5, ry, floor_top + WALL_HEIGHT * 0.5),
        "wall_py_pos": (rx, ry + ground_size[1] * 0.5 + WALL_THICKNESS * 0.5, floor_top + WALL_HEIGHT * 0.5),
        "wall_ny_pos": (rx, ry - ground_size[1] * 0.5 - WALL_THICKNESS * 0.5, floor_top + WALL_HEIGHT * 0.5),
        "wall_x_size": (WALL_THICKNESS, ground_size[1] + WALL_THICKNESS, WALL_HEIGHT),
        "wall_y_size": (ground_size[0] + WALL_THICKNESS, WALL_THICKNESS, WALL_HEIGHT),
        # Inner face flush with the table's +X end, spanning the carpet in Y.
        "wall_desk_pos": (x1 + rx + WALL_THICKNESS * 0.5, ry, floor_top + WALL_HEIGHT * 0.5),
        "wall_desk_size": (WALL_THICKNESS, ground_size[1] + WALL_THICKNESS, WALL_HEIGHT),
    }
