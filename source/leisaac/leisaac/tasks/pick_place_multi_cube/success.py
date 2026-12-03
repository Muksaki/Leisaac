"""Success predicate for ``LeIsaac-SO101-PickPlaceMulti-Cube-v0``.

A step counts only when all four hold at once:

1. Every projected corner of the target lies inside the 10 cm zone. The projection uses
   the true 3D brick boxes, so a cube lying on a side face is measured correctly.
2. The jaw point is more than 3 cm above the object's highest point (not its root
   origin, which moves when the cube lies on a side).
3. Some face of the target box is against the table: all four corners of that
   face are within 1 cm of the table top. Any of the six faces qualifies.
4. The gripper is released: gripper joint > GRASP_OPEN_THRESH (0.55 rad, ~31.5 deg).
   A grasp counts as closed below GRASP_CLOSED_THRESH (0.35 rad), so an open gripper
   is not holding the object.
"""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv

from leisaac.tasks.pick_place_multi.mdp.common import (
    SUCCESS_HOLD_STEPS,
    base_from_world,
    base_pose,
    ee_jaw_pos_w,
    gather_target,
    gripper_joint,
    object_top_z_b,
    ppm,
    stacked_object_pose_w,
    target_corners_in_zone,
)
from leisaac.tasks.pick_place_multi.mdp.observations import GRASP_OPEN_THRESH
from leisaac.tasks.pick_place_multi.object_set import OBJECT_SET_DUPLO_DEFAULT


# Table cuboid is 4 cm thick and its root sits at the centre, so the top is 2 cm up.
_TABLE_HALF_HEIGHT = 0.02
_FACE_ON_TABLE = 0.01


def _local_faces() -> torch.Tensor:
    """(num_objects, 6, 4, 3) corners of each box face, in the object frame."""
    faces = []
    for obj in OBJECT_SET_DUPLO_DEFAULT:
        half = obj.brick_size * 0.5
        xs = [x for x, _, _ in obj.bricks]
        ys = [y for _, y, _ in obj.bricks]
        x0, x1 = min(xs) - half, max(xs) + half
        y0, y1 = min(ys) - half, max(ys) + half
        z0, z1 = 0.0, obj.body_height
        corners = (
            ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)),
            ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
            ((x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)),
            ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)),
            ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
            ((x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)),
        )
        faces.append(corners)
    return torch.tensor(faces, dtype=torch.float32)


_LOCAL_FACES = _local_faces()


def _some_face_on_table(pos_w: torch.Tensor, quat_w: torch.Tensor, table_top: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """True when one whole face of the target box lies on the table."""
    n = pos_w.shape[0]
    local = _LOCAL_FACES.to(device=pos_w.device, dtype=pos_w.dtype)[target.long()]
    flat = local.reshape(n, -1, 3)
    n_pts = flat.shape[1]
    quat = quat_w.unsqueeze(1).expand(-1, n_pts, -1).reshape(-1, 4)
    world = math_utils.quat_apply(quat, flat.reshape(-1, 3)).reshape(n, 6, 4, 3)
    world = world + pos_w.view(n, 1, 1, 3)
    gap = (world[..., 2] - table_top.view(n, 1, 1)).abs()
    return (gap < _FACE_ON_TABLE).all(dim=-1).any(dim=-1)


def success_easy_now(env: ManagerBasedRLEnv) -> torch.Tensor:
    """In the zone, jaw clear of the object, one face flat on the table, gripper released."""
    in_zone = target_corners_in_zone(env)
    pos_w, quat_w = stacked_object_pose_w(env)
    target = ppm(env).target_slot
    tgt_w = gather_target(pos_w, target)
    tgt_q = gather_target(quat_w, target)
    # Jaw link above the highest point of the object, not above its root origin: a cube
    # lying on a side face has a different top than an upright one.
    base_pos, base_quat = base_pose(env)
    ee_b = base_from_world(base_pos, base_quat, ee_jaw_pos_w(env))
    ee_clear = (ee_b[:, 2] - gather_target(object_top_z_b(env), target)) > 0.03
    table_top = env.scene["table"].data.root_pos_w[:, 2] + _TABLE_HALF_HEIGHT
    on_table = _some_face_on_table(tgt_w, tgt_q, table_top, target)
    released = gripper_joint(env) > GRASP_OPEN_THRESH
    return in_zone & ee_clear & on_table & released


def success_easy(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Same 10-step hold as PickPlaceMulti, with the conditions above."""
    ns = ppm(env)
    now = success_easy_now(env)
    ns.success_hold = torch.where(now, ns.success_hold + 1, torch.zeros_like(ns.success_hold))
    return ns.success_hold >= SUCCESS_HOLD_STEPS
