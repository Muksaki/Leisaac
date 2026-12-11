"""SO101 sim-to-real numbers shared by the lift-cube scene and dataset conversion.

Joint order is the SO101 USD order used by LeIsaac recordings:
shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.

Arm conversion follows scheme A. Sim trajectories stay in URDF radians.
The bias is not applied inside the simulator. The real follower reports
``RANGE_M100_100`` values computed from servo ticks with its LeRobot
calibration; the bias table was fitted in LeRobot ``DEGREES`` mode
(``(tick - mid) * 360 / 4095``, ``mid = (range_min + range_max) / 2``)::

    lerobot_deg = q_urdf_deg - bias_deg
    tick        = mid + lerobot_deg * 4095 / 360
    value       = (tick - range_min) / (range_max - range_min) * 200 - 100

Values are clipped to [-100, 100], as the servo driver bounds ticks to the
calibrated range.

Gripper percent uses the real LeRobot endpoints (closed 21.402%, open 97.470%).
Values below 21.402% are kept so a squeeze command still exists. Only the
servo range [0, 100] is clipped.

``q_closed`` / ``q_open`` are sim joint radians, defaulting to
``GRIPPER_SIM_CLOSED_RAD`` / ``GRIPPER_SIM_OPEN_RAD``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
ARM_JOINTS = JOINT_NAMES[:5]

# URDF_deg = LeRobot_deg + bias, matching joint_offsets_deg in
# assets/cameras/correction_camera_raised.json (including wrist_roll = -90.0).
JOINT_BIAS_DEG = {
    "shoulder_pan": -5.405120089836143,
    "shoulder_lift": -4.211568620219837,
    "elbow_flex": -6.91,
    "wrist_flex": -1.184517716907948,
    "wrist_roll": -90.0,
}

# (range_min, range_max) ticks from motor_calibration_snapshot in the same JSON.
# A recalibrated follower invalidates these and the bias table.
MOTOR_RANGE_TICKS = {
    "shoulder_pan": (692, 3250),
    "shoulder_lift": (1106, 3495),
    "elbow_flex": (824, 3038),
    "wrist_flex": (938, 3235),
    "wrist_roll": (0, 4095),
    "gripper": (1370, 3267),
}
# STS3215 resolution minus one, as in LeRobot's DEGREES normalization.
MOTOR_MAX_TICK = 4095

GRIPPER_REAL_CLOSED_PERCENT = 21.402
GRIPPER_REAL_OPEN_PERCENT = 97.470
# The fingertips still have a ~2 mm gap at the USD lower stop, so the stop is
# the most closed sim pose. Open is the USD upper stop.
GRIPPER_SIM_CLOSED_RAD = float(np.deg2rad(-10.0))
GRIPPER_SIM_OPEN_RAD = float(np.deg2rad(100.0))

# Measured from assets/robots/so101_follower.usd, link frames at the default pose.
# `base` and `gripper` have identity local transforms; they are the URDF link frames.
# Base +X points into the table, +Y is image-left, +Z is up.
BASE_STRAIGHT_EDGE_X = -0.0347
BASE_EDGE_Y_IMAGE_RIGHT = -0.0489
BASE_EDGE_Y_IMAGE_LEFT = 0.0381
# First full-footprint vertex band of the upper clamp plate. Table top seats here.
CLAMP_SEAT_Z = 0.044
TABLE_EDGE_CLEARANCE = 0.0025
TABLE_RIGHT_SEAM_M = 0.210
TABLE_LEFT_TO_WALL_M = 1.081
TABLE_RIGHT_EXTRA_M = 0.70
TABLE_FAR_X = 1.20
TABLE_THICKNESS = 0.025
GROUND_BELOW_TOP = 0.734
# Previous table_with_cube mesh top, world Z. Recorded cube poses sit on this.
OLD_TABLE_TOP_Z = 0.0409
CUBE_HALF_HEIGHT = 0.015
CUBE_SPAWN_XY = (0.3461, -0.3616)
# LiftCubeEnvCfg robot pose. Quaternion (w, x, y, z) = (0, 0, 0, 1) is yaw 180 deg.
ROBOT_POS = (0.35, -0.64, 0.01)

FRONT_WIDTH = 1280
FRONT_HEIGHT = 720
FRONT_K = (640.0, 0.0, 640.0, 0.0, 640.0, 360.0, 0.0, 0.0, 1.0)
FRONT_CLIP = (0.01, 10.0)
WRIST_WIDTH = 640
WRIST_HEIGHT = 480
WRIST_K = (530.0, 0.0, 320.0, 0.0, 530.0, 240.0, 0.0, 0.0, 1.0)
WRIST_CLIP = (0.005, 10.0)
# The hand-eye fit used wrist_roll bias 0, so it absorbed Rz(bias) about gripper_link +Z.
WRIST_HANDEYE_ROLL_CORRECTION_DEG = -JOINT_BIAS_DEG["wrist_roll"]

FRONT_EXTRINSIC_NAME = "correction_camera_raised.json"
WRIST_EXTRINSIC_NAME = "handeye.json"
FRONT_POSE_KEY = "T_base_from_camera"
WRIST_POSE_KEY = "T_gripper_from_wristcam"


def sim_to_real(
    q_rad, q_closed_rad: float = GRIPPER_SIM_CLOSED_RAD, q_open_rad: float = GRIPPER_SIM_OPEN_RAD
) -> np.ndarray:
    """Map sim joint radians to real LeRobot units. Arm is normalized, gripper is percent."""
    q = np.asarray(q_rad, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q.reshape(1, -1)
    if q.shape[-1] != 6:
        raise ValueError(f"expected 6 joints, got shape {q.shape}")
    out = np.empty_like(q)
    deg = np.rad2deg(q)
    for i, name in enumerate(ARM_JOINTS):
        lerobot_deg = deg[:, i] - JOINT_BIAS_DEG[name]
        out[:, i] = np.clip(lerobot_deg / _arm_half_span_deg(name) * 100.0, -100.0, 100.0)
    out[:, 5] = gripper_sim_to_percent(q[:, 5], q_closed_rad, q_open_rad)
    return out[0] if single else out


def _arm_half_span_deg(name: str) -> float:
    """LeRobot degrees from the calibrated mid tick to range_max, i.e. the value at +100."""
    lo, hi = MOTOR_RANGE_TICKS[name]
    return (hi - lo) / 2.0 * 360.0 / MOTOR_MAX_TICK


def real_to_sim(
    q_real, q_closed_rad: float = GRIPPER_SIM_CLOSED_RAD, q_open_rad: float = GRIPPER_SIM_OPEN_RAD
) -> np.ndarray:
    """Inverse of :func:`sim_to_real`. Arm values outside the motor range are not restored."""
    q = np.asarray(q_real, dtype=np.float64)
    single = q.ndim == 1
    if single:
        q = q.reshape(1, -1)
    if q.shape[-1] != 6:
        raise ValueError(f"expected 6 joints, got shape {q.shape}")
    out = np.empty_like(q)
    for i, name in enumerate(ARM_JOINTS):
        lerobot_deg = q[:, i] / 100.0 * _arm_half_span_deg(name)
        out[:, i] = np.deg2rad(lerobot_deg + JOINT_BIAS_DEG[name])
    span = GRIPPER_REAL_OPEN_PERCENT - GRIPPER_REAL_CLOSED_PERCENT
    fraction = (q[:, 5] - GRIPPER_REAL_CLOSED_PERCENT) / span
    out[:, 5] = q_closed_rad + fraction * (q_open_rad - q_closed_rad)
    return out[0] if single else out


def gripper_sim_to_percent(
    q_rad, q_closed_rad: float = GRIPPER_SIM_CLOSED_RAD, q_open_rad: float = GRIPPER_SIM_OPEN_RAD
) -> np.ndarray:
    q = np.asarray(q_rad, dtype=np.float64)
    if q_open_rad == q_closed_rad:
        raise ValueError("q_open_rad and q_closed_rad must differ")
    fraction = (q - q_closed_rad) / (q_open_rad - q_closed_rad)
    percent = GRIPPER_REAL_CLOSED_PERCENT + fraction * (GRIPPER_REAL_OPEN_PERCENT - GRIPPER_REAL_CLOSED_PERCENT)
    return np.clip(percent, 0.0, 100.0)


def base_to_world(bx: float, by: float, bz: float, robot_pos=ROBOT_POS) -> tuple[float, float, float]:
    """Lift-cube robot yaw is 180 deg, so base +X/+Y point along world -X/-Y."""
    rx, ry, rz = robot_pos
    return (rx - bx, ry - by, rz + bz)


def table_layout() -> dict[str, tuple[float, float, float] | float]:
    """World-frame table box for the current lift-cube robot pose."""
    x0 = BASE_STRAIGHT_EDGE_X - TABLE_EDGE_CLEARANCE
    x1 = TABLE_FAR_X
    y0 = BASE_EDGE_Y_IMAGE_RIGHT - TABLE_RIGHT_SEAM_M - TABLE_RIGHT_EXTRA_M
    y1 = BASE_EDGE_Y_IMAGE_LEFT + TABLE_LEFT_TO_WALL_M
    center_b = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, CLAMP_SEAT_Z - TABLE_THICKNESS * 0.5)
    top_z = base_to_world(0.0, 0.0, CLAMP_SEAT_Z)[2]
    return {
        "pos": base_to_world(*center_b),
        "size": (x1 - x0, y1 - y0, TABLE_THICKNESS),
        "top_z": top_z,
        "ground_z": top_z - GROUND_BELOW_TOP,
        "near_edge_x": x0,
        "cube_z_offset": top_z - OLD_TABLE_TOP_Z,
    }


def cube_spawn_pos() -> tuple[float, float, float]:
    layout = table_layout()
    return (CUBE_SPAWN_XY[0], CUBE_SPAWN_XY[1], float(layout["top_z"]) + CUBE_HALF_HEIGHT)


def cube_xy_sample_range() -> dict[str, tuple[float, float]]:
    """World-frame XY offsets around the spawn pose that stay on the tabletop.

    The near edge is the clamp edge. A 2 cm margin keeps the 3 cm cube from
    hanging over that edge. The previous ±7.5 cm box crossed it.
    """
    layout = table_layout()
    edge_world_x = base_to_world(float(layout["near_edge_x"]), 0.0, 0.0)[0]
    max_center_x = edge_world_x - 0.02
    x_hi = max_center_x - CUBE_SPAWN_XY[0]
    if x_hi <= 0.0:
        raise RuntimeError("cube spawn is already past the clamp edge")
    return {"x": (-0.06, min(0.06, x_hi)), "y": (-0.06, 0.06), "z": (0.0, 0.0)}


def load_wrist_handeye_pose(
    path: str | Path,
    roll_correction_deg: float = 0.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return the OpenCV optical camera pose relative to URDF ``gripper_link``.

    The saved column-vector transform maps optical points into the fixed
    gripper link. Its last column is already in metres; do not invert it or
    convert axes here. ``roll_correction_deg`` left-multiplies a rotation about
    gripper_link +Z (the wrist_roll axis).
    """
    file_path = Path(path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    key = "T_gripper_from_wristcam_m"
    matrix = np.asarray(data[key], dtype=np.float64)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], (0, 0, 0, 1), rtol=0.0, atol=1e-8)
    ):
        raise ValueError(f"{file_path}: {key} must be a finite 4x4 column-vector transform")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-6
    ):
        raise ValueError(f"{file_path}: {key} must contain a proper rotation")
    angle = np.deg2rad(roll_correction_deg)
    correction = np.eye(4)
    correction[:2, :2] = ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle)))
    matrix = correction @ matrix
    x, y, z = matrix[:3, 3]
    return (float(x), float(y), float(z)), _mat_to_quat_wxyz(matrix[:3, :3])


def load_pose_json(path: str | Path, key: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return (position_m, quaternion_wxyz) for ``key`` inside a calibration JSON.

    Translation is millimetres when the key name contains ``mm`` or when a
    component is larger than 5 (a camera on this arm is not 5 m away).
    Quaternion is (w, x, y, z). A 4x4 matrix uses column vectors; a row-vector
    matrix (translation on the last row) is accepted too.
    """
    file_path = Path(path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    node = _find_key(data, key)
    if node is None:
        raise KeyError(f"{file_path} has no {key!r}. Top-level keys: {_top_keys(data)}")
    position, quat = _interpret_pose(node)
    return position, quat


def _find_key(node, key: str):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        for value in node.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


def _top_keys(data) -> list[str]:
    if isinstance(data, dict):
        return list(data.keys())
    return [type(data).__name__]


def _interpret_pose(node) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if _is_matrix(node):
        return _pose_from_matrix(np.asarray(node, dtype=np.float64))
    if not isinstance(node, dict):
        raise ValueError(f"pose value must be a 4x4 matrix or an object, got {type(node).__name__}")
    matrix = None
    for name in ("matrix", "T", "transform", "homogeneous"):
        if name in node and _is_matrix(node[name]):
            matrix = np.asarray(node[name], dtype=np.float64)
            break
    quat = _find_quat(node)
    translation, from_mm = _find_translation(node)
    if matrix is not None and translation is None and quat is None:
        return _pose_from_matrix(matrix)
    if translation is None or quat is None:
        raise ValueError(f"pose object needs translation and quaternion_wxyz, keys={list(node.keys())}")
    position = tuple(v / 1000.0 for v in translation) if from_mm else tuple(translation)
    return position, quat  # type: ignore[return-value]


def _is_matrix(node) -> bool:
    if not isinstance(node, list) or len(node) != 4:
        return False
    return all(isinstance(row, list) and len(row) == 4 for row in node)


def _pose_from_matrix(matrix: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    if abs(matrix[3, 0]) + abs(matrix[3, 1]) + abs(matrix[3, 2]) < 1e-8:
        rotation = matrix[:3, :3]
        translation = matrix[:3, 3]
    elif abs(matrix[0, 3]) + abs(matrix[1, 3]) + abs(matrix[2, 3]) < 1e-8:
        rotation = matrix[:3, :3].T
        translation = matrix[3, :3]
    else:
        raise ValueError("4x4 pose is neither a column-vector nor a row-vector matrix")
    from_mm = float(np.max(np.abs(translation))) > 5.0
    if from_mm:
        translation = translation / 1000.0
    quat = _mat_to_quat_wxyz(rotation)
    return (float(translation[0]), float(translation[1]), float(translation[2])), quat


def _find_quat(node: dict) -> tuple[float, float, float, float] | None:
    for name in ("quaternion_wxyz", "quat_wxyz", "rotation_wxyz", "quaternion", "quat"):
        if name not in node:
            continue
        value = node[name]
        if isinstance(value, list) and len(value) == 4:
            quat = tuple(float(v) for v in value)
            norm = sum(v * v for v in quat) ** 0.5
            if norm < 1e-8:
                raise ValueError(f"{name} has zero length")
            return tuple(v / norm for v in quat)  # type: ignore[return-value]
    if "rotation" in node and isinstance(node["rotation"], list) and len(node["rotation"]) == 3:
        rotation = np.asarray(node["rotation"], dtype=np.float64)
        if rotation.shape == (3, 3):
            return _mat_to_quat_wxyz(rotation)
    return None


def _find_translation(node: dict) -> tuple[list[float], bool] | tuple[None, bool]:
    for name in ("translation_mm", "t_mm", "position_mm", "trans_mm", "xyz_mm"):
        if name in node:
            return [float(v) for v in node[name]], True
    for name in ("translation", "position", "pos", "t", "xyz"):
        if name in node and isinstance(node[name], list) and len(node[name]) == 3:
            values = [float(v) for v in node[name]]
            unit = str(node.get("unit", node.get("translation_unit", ""))).lower()
            from_mm = unit == "mm" or max(abs(v) for v in values) > 5.0
            return values, from_mm
    return None, False


def _mat_to_quat_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def calibration_paths(directory: str | Path | None = None) -> tuple[Path, Path] | None:
    """Return (front_json, wrist_json) if both files are present.

    Optional lookup for lift-cube ``apply_real_cameras``. PickPlaceMulti does not
    call this; it loads ``assets/cameras/correction_camera_raised.json`` directly.
    Search order is ``directory``, ``SO101_REAL_CAMERA_DIR``, the
    ``SO101_FRONT_EXTRINSIC`` / ``SO101_WRIST_EXTRINSIC`` pair, then ``/calibration``.
    """
    import os

    candidates: list[Path] = []
    if directory:
        candidates.append(Path(directory))
    env_dir = os.environ.get("SO101_REAL_CAMERA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    front_env = os.environ.get("SO101_FRONT_EXTRINSIC")
    wrist_env = os.environ.get("SO101_WRIST_EXTRINSIC")
    if front_env and wrist_env and Path(front_env).is_file() and Path(wrist_env).is_file():
        return Path(front_env), Path(wrist_env)
    candidates.append(Path("/calibration"))
    for folder in candidates:
        front = folder / FRONT_EXTRINSIC_NAME
        wrist = folder / WRIST_EXTRINSIC_NAME
        if front.is_file() and wrist.is_file():
            return front, wrist
    return None
