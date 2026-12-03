"""Footprint / top-height geometry for tipped objects, on CPU (no Isaac Sim).

    python scripts/pick_place_multi/test_footprint_geometry.py

``isaaclab.utils.math`` is stubbed with equivalent torch implementations, so the
real ``mdp/common.py`` runs. Checks yellow_cube (3.17 x 3.17 x 3.84 cm) upright,
rolled 45 deg and rolled 90 deg (lying on a side face), and that the zone test no
longer accepts a lying cube sticking out of the frame.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
PPM = ROOT / "source" / "leisaac" / "leisaac" / "tasks" / "pick_place_multi"


# --- isaaclab stub ---------------------------------------------------------
def _quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def _quat_inverse(q: torch.Tensor) -> torch.Tensor:
    return torch.stack([q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]], dim=-1)


def _quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return _quat_apply(_quat_inverse(q), v)


def _stub_isaaclab() -> None:
    class _Any:
        def __init__(self, *a, **k):
            pass

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    root = mod("isaaclab")
    root.assets = mod("isaaclab.assets", Articulation=_Any, RigidObject=_Any)
    root.envs = mod("isaaclab.envs", ManagerBasedRLEnv=_Any)
    root.managers = mod("isaaclab.managers", SceneEntityCfg=_Any)
    root.utils = mod("isaaclab.utils")
    root.utils.math = mod(
        "isaaclab.utils.math",
        quat_apply=_quat_apply,
        quat_apply_inverse=_quat_apply_inverse,
        quat_mul=_quat_mul,
        quat_inv=_quat_inverse,
    )


def _load_common():
    _stub_isaaclab()
    pkg = types.ModuleType("ppm_g")
    pkg.__path__ = [str(PPM)]
    sys.modules["ppm_g"] = pkg
    mdp = types.ModuleType("ppm_g.mdp")  # skip mdp/__init__.py
    mdp.__path__ = [str(PPM / "mdp")]
    sys.modules["ppm_g.mdp"] = mdp
    return importlib.import_module("ppm_g.mdp.common")


COMMON = _load_common()


def quat_roll_x(deg: float) -> list[float]:
    a = torch.tensor(deg * torch.pi / 180.0 / 2.0)
    return [float(torch.cos(a)), float(torch.sin(a)), 0.0, 0.0]


def make_env(poses: list[tuple[list[float], list[float], float]]) -> SimpleNamespace:
    """One env per entry in ``poses`` = (object xy in base frame, quat wxyz, origin z)."""
    n = len(poses)
    objs = COMMON.OBJECT_SET_DUPLO_DEFAULT
    scene = {}
    for obj in objs:
        scene[obj.name] = SimpleNamespace(
            data=SimpleNamespace(root_pos_w=torch.zeros(n, 3), root_quat_w=torch.zeros(n, 4))
        )
    base_z = 0.01  # task puts the robot base 1 cm above the table top
    for i, (xy, quat, z) in enumerate(poses):
        for obj in objs:
            d = scene[obj.name].data
            d.root_pos_w[i] = torch.tensor([xy[0], xy[1], base_z + z])
            d.root_quat_w[i] = torch.tensor(quat)
    scene["robot"] = SimpleNamespace(
        data=SimpleNamespace(
            body_names=["base"],
            # robot.data.* is (num_envs, num_bodies, dim)
            body_pos_w=torch.tensor([[[0.0, 0.0, base_z]]] * n),
            body_quat_w=torch.tensor([[[1.0, 0.0, 0.0, 0.0]]] * n),
        )
    )
    return SimpleNamespace(num_envs=n, device="cpu", scene=scene)


def extent(corners_row: torch.Tensor) -> tuple[float, float, float, float]:
    """(xmin, xmax, ymin, ymax) in cm over the non-NaN corners."""
    xy = corners_row[torch.isfinite(corners_row).all(dim=-1)]
    return (
        float(xy[:, 0].min() * 100),
        float(xy[:, 0].max() * 100),
        float(xy[:, 1].min() * 100),
        float(xy[:, 1].max() * 100),
    )


def test_upright_and_tipped() -> None:
    # A cube lying on a side face rests with its origin half a brick-width above the
    # table (the origin is the bottom centre of the *upright* bbox).
    lying_z = 0.0317 / 2
    poses = [
        ([0.18, -0.10], [1.0, 0.0, 0.0, 0.0], 0.0),  # upright, origin on the table
        ([0.18, -0.10], quat_roll_x(45), lying_z * 0.7),  # leaning
        ([0.18, -0.10], quat_roll_x(90), lying_z),  # lying on a side face
    ]
    env = make_env(poses)
    corners = COMMON.footprint_corners_xy(env)[:, 0]  # slot 0 = yellow_cube
    top = COMMON.object_top_z_b(env)[:, 0]

    # upright: 3.17 x 3.17 centred on the origin, 3.84 cm tall
    x0, x1, y0, y1 = extent(corners[0])
    assert abs(x1 - x0 - 3.17) < 0.02 and abs(y1 - y0 - 3.17) < 0.02, (x0, x1, y0, y1)
    assert abs(top[0] - 0.0384) < 1e-6, top[0]

    # lying 90 deg: footprint 3.17 (x) by 3.84 (y), extending to -y, 3.17 cm tall
    x0, x1, y0, y1 = extent(corners[2])
    assert abs(x1 - x0 - 3.17) < 0.02 and abs(y1 - y0 - 3.84) < 0.02, (x0, x1, y0, y1)
    assert abs(top[2] - 0.0317) < 1e-3, top[2]  # highest point is now the former side

    # leaning 45 deg: taller footprint than upright, lower top
    _, _, ly0, ly1 = extent(corners[1])
    assert abs(ly1 - ly0 - 4.97) < 0.15, (ly0, ly1)


def test_zone_edge_case() -> None:
    """A lying cube whose real body pokes out of the zone must fail the zone test."""
    zone = torch.tensor([-0.0581, -0.1597])
    half = 0.10 / 2
    y_min = float(zone[1] - half)
    # Rolled 90 deg about x, the body extends 3.84 cm towards -y from its origin. Put the
    # origin 1.65 cm above the -y edge: the old 3.17 cm square fits, the real body does not.
    origin = torch.tensor([float(zone[0]), y_min + 0.0165])
    env = make_env([([float(origin[0]), float(origin[1])], quat_roll_x(90), 0.0317 / 2)])
    corners = COMMON.footprint_corners_xy(env)[0, 0]
    inside = (
        (corners[..., 0] >= zone[0] - half)
        & (corners[..., 0] <= zone[0] + half)
        & (corners[..., 1] >= zone[1] - half)
        & (corners[..., 1] <= zone[1] + half)
    )
    inside = torch.where(torch.isfinite(corners[..., 0]), inside, torch.ones_like(inside))
    assert not bool(inside.all()), "true 3D projection must stick out of the zone"

    # the old yaw-only footprint (square centred on the origin, yaw=0) would have passed
    old_corners = torch.tensor([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=torch.float32) * 0.01585
    old = old_corners + origin
    old_inside = (
        (old[:, 0] >= zone[0] - half)
        & (old[:, 0] <= zone[0] + half)
        & (old[:, 1] >= zone[1] - half)
        & (old[:, 1] <= zone[1] + half)
    )
    assert bool(old_inside.all()), "the old upright-only footprint missed the overhang"


def test_top_height_not_origin() -> None:
    """A lying cube's origin rises, but its top is still 6.7 mm lower than upright."""
    env = make_env(
        [
            ([0.18, -0.10], [1.0, 0.0, 0.0, 0.0], 0.0),
            ([0.18, -0.10], quat_roll_x(90), 0.0317 / 2),
        ]
    )
    pos_b, _ = COMMON.stacked_object_pose_base(env)
    top = COMMON.object_top_z_b(env)[:, 0]
    assert not torch.allclose(pos_b[0, 0, 2], pos_b[1, 0, 2])  # origin height differs
    assert abs(float(top[0]) - 0.0384) < 1e-6 and abs(float(top[1]) - 0.0317) < 1e-3, top


if __name__ == "__main__":
    for fn in (test_upright_and_tipped, test_zone_edge_case, test_top_height_not_origin):
        fn()
        print(f"ok  {fn.__name__}")
    print("ALL_OK")
