"""Front-camera pose relative to the USD ``Robot/base`` link. No Isaac imports.

``correction_camera_raised.json`` stores ``T_camera_from_base_mm``: a
column-vector transform from the calibration base into the OpenCV optical
frame (X right, Y down, Z forward), translation in millimetres. The inverse
is the camera pose in that calibration base, in metres.

The matrix is the desk-fixed front camera with the robot base raised
``base_lift_mm`` on a spacer: the on-desk calibration right-multiplied by
``Trans(0, 0, base_lift_mm)``. ``base_lift_mm`` equals ``table_geom.BASE_LIFT``.

The calibration base is ``base_link`` in the official ``so101_new_calib.urdf``
identified by the JSON's URDF hash. It has a different origin and XY axes
from ``Robot/base`` in ``assets/robots/so101_follower.usd``. Compose the full
USD-from-URDF base transform with the inverse calibration matrix. The camera
prim is parented to the USD link, so its offset does not include the robot's
world pose. ``OffsetCfg(convention="ros")`` takes OpenCV optical axes directly.

The simulation camera uses the calibrated OpenCV fisheye model
(``camera_matrix`` and ``distortion_coefficients``). This Isaac Sim renders
that model as ``fisheyePolynomial``: ``theta = A + B r + C r^2 + D r^3 + E r^4``,
with ``r`` the pixel radius from the optical centre. The coefficients are the
degree-4 fit used by ``Camera.set_kannala_brandt_properties``. On the two
image diagonals the fit stays within 0.15 px of the OpenCV fisheye projection.
``K_new`` remains the undistorted pinhole the real images are rectified to;
it is not the simulation lens.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from leisaac.utils.constant import ASSETS_ROOT

FRONT_CALIB_PATH = Path(ASSETS_ROOT) / "cameras" / "correction_camera_raised.json"
FRONT_WIDTH = 1280
FRONT_HEIGHT = 720
FRONT_K_NEW = (640.0, 0.0, 640.0, 0.0, 640.0, 360.0, 0.0, 0.0, 1.0)
FRONT_CLIP = (0.01, 10.0)
# OpenCV fisheye K, D from correction_camera_raised.json.
FRONT_FISHEYE_K = (
    597.2418129518127,
    0.0,
    642.4189185813458,
    0.0,
    595.1859198184693,
    352.78545387444694,
    0.0,
    0.0,
    1.0,
)
FRONT_FISHEYE_D = (
    -0.06754162045782686,
    0.09130980983028779,
    -0.08038551259084346,
    0.02264859773023699,
)
# theta(r) fit of that fisheye, consumed by projection type fisheyePolynomial.
# Aperture is 1 cm wide; focal length keeps fx, fy averaged in the USD pinhole ratio.
FRONT_FISHEYE_FOCAL_CM = (FRONT_FISHEYE_K[0] + FRONT_FISHEYE_K[4]) / 2.0 / FRONT_WIDTH
FRONT_FISHEYE_H_APERTURE_CM = 1.0
FRONT_FISHEYE_V_APERTURE_CM = FRONT_HEIGHT / FRONT_WIDTH
FRONT_FISHEYE_CX = FRONT_FISHEYE_K[2]
FRONT_FISHEYE_CY = FRONT_FISHEYE_K[5]
# A corner pixel is 75.4 deg from the optical axis. Rays past max_fov/2 are dropped.
FRONT_FISHEYE_MAX_FOV_DEG = 154.0
FRONT_FISHEYE_POLY = (
    2.773980250533e-04,
    1.663015685221e-03,
    1.345362854494e-07,
    -1.342352241047e-10,
    1.816515133923e-13,
    0.0,
)
# Calibration +X -> USD −Y, calibration +Y -> USD +X, +Z unchanged.
_USD_FROM_CALIB_ROT = (
    (0.0, 1.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0),
)
# URDF base_link origin in the USD base (metres), measured by aligning their
# base_so101_v2 meshes and cross-checked against the shoulder_pan joint anchor.
_USD_FROM_CALIB_POS_M = (0.0207909, 0.0157608, 0.0324817)


def front_offset(path: Path = FRONT_CALIB_PATH) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Camera origin (m) and OpenCV optical quaternion (w, x, y, z) in the USD base."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    matrix = data["T_camera_from_base_mm"]
    rotation = tuple(tuple(float(matrix[i][j]) for j in range(3)) for i in range(3))
    translation_m = tuple(float(matrix[i][3]) / 1000.0 for i in range(3))
    calib_from_camera = _transpose(rotation)
    position_calib = _mul_vec(calib_from_camera, tuple(-v for v in translation_m))
    x, y, z = _mul_vec(_USD_FROM_CALIB_ROT, position_calib)
    dx, dy, dz = _USD_FROM_CALIB_POS_M
    position = (x + dx, y + dy, z + dz)
    usd_from_camera = _mul(_USD_FROM_CALIB_ROT, calib_from_camera)
    return position, _mat_to_quat_wxyz(usd_from_camera)


def front_fisheye(path: Path = FRONT_CALIB_PATH) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """OpenCV fisheye ``K`` (row-major 9) and ``D`` (4). Not used by the pinhole camera."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    matrix = data["camera_matrix"]
    intrinsics = tuple(float(matrix[i][j]) for i in range(3) for j in range(3))
    distortion = tuple(float(v) for v in data["distortion_coefficients"])
    return intrinsics, distortion


def _mul(a, b):
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


def _transpose(m):
    return tuple(tuple(m[j][i] for j in range(3)) for i in range(3))


def _mul_vec(m, v):
    return tuple(m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3))


def _mat_to_quat_wxyz(m) -> tuple[float, float, float, float]:
    """Rotation matrix to (w, x, y, z), with w >= 0."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        xyzw = (
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        )
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2])
        xyzw = (
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        )
    elif m[1][1] > m[2][2]:
        s = 2.0 * math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2])
        xyzw = (
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        )
    else:
        s = 2.0 * math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1])
        xyzw = (
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        )
    norm = math.sqrt(sum(v * v for v in xyzw))
    xyzw = tuple(v / norm for v in xyzw)
    if xyzw[3] < 0.0:
        xyzw = tuple(-v for v in xyzw)
    return (xyzw[3], xyzw[0], xyzw[1], xyzw[2])
