"""Shared PickPlaceMulti tensors. Attached to the env as ``env.ppm``."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import ManagerBasedRLEnv
import isaaclab.utils.math as math_utils

from ..object_set import (
    NUM_OBJECTS,
    OBJECT_NAMES,
    OBJECT_SET_DUPLO_DEFAULT,
    ZONE_SLOTS,
    ZONE_SIZE,
)

OBJECT_NAMES_LIST = list(OBJECT_NAMES)
PARK_Z = -0.50
PARK_XY = [(0.0, -0.18 - 0.08 * i) for i in range(NUM_OBJECTS)]
SUCCESS_HOLD_STEPS = 10


def ppm(env: ManagerBasedRLEnv) -> SimpleNamespace:
    if not hasattr(env, "ppm"):
        from .events import init_buffers

        init_buffers(env)
    return env.ppm


def object_asset(env: ManagerBasedRLEnv, slot: int) -> RigidObject:
    return env.scene[OBJECT_NAMES_LIST[slot]]


def base_pose(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    robot: Articulation = env.scene["robot"]
    names = robot.data.body_names
    idx = names.index("base")
    return robot.data.body_pos_w[:, idx], robot.data.body_quat_w[:, idx]


def world_from_base(base_pos: torch.Tensor, base_quat: torch.Tensor, pos_b: torch.Tensor) -> torch.Tensor:
    return base_pos + math_utils.quat_apply(base_quat, pos_b)


def base_from_world(base_pos: torch.Tensor, base_quat: torch.Tensor, pos_w: torch.Tensor) -> torch.Tensor:
    return math_utils.quat_apply_inverse(base_quat, pos_w - base_pos)


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """Extract yaw (around z) from wxyz quaternion."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    quat = torch.zeros(yaw.shape[0], 4, device=yaw.device, dtype=yaw.dtype)
    quat[:, 0] = torch.cos(half)
    quat[:, 3] = torch.sin(half)
    return quat


def stacked_object_pose_w(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (num_envs, 5, 3) positions and (num_envs, 5, 4) quats in world frame."""
    pos = []
    quat = []
    for slot in range(NUM_OBJECTS):
        obj = object_asset(env, slot)
        pos.append(obj.data.root_pos_w)
        quat.append(obj.data.root_quat_w)
    return torch.stack(pos, dim=1), torch.stack(quat, dim=1)


def stacked_object_pose_base(env: ManagerBasedRLEnv) -> tuple[torch.Tensor, torch.Tensor]:
    pos_w, quat_w = stacked_object_pose_w(env)
    base_pos, base_quat = base_pose(env)
    n, k, _ = pos_w.shape
    pos_b = base_from_world(base_pos.unsqueeze(1).expand(-1, k, -1).reshape(-1, 3),
                            base_quat.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4),
                            pos_w.reshape(-1, 3)).reshape(n, k, 3)
    yaw_w = yaw_from_quat(quat_w.reshape(-1, 4)).reshape(n, k)
    yaw_b = yaw_w - yaw_from_quat(base_quat).unsqueeze(1)
    return pos_b, yaw_b


def gather_target(tensor5: torch.Tensor, target_slot: torch.Tensor) -> torch.Tensor:
    """tensor5: (N, 5, ...) ; target_slot: (N,) -> (N, ...)"""
    idx = target_slot.long().view(-1, 1, *([1] * (tensor5.ndim - 2))).expand(-1, 1, *tensor5.shape[2:])
    return tensor5.gather(1, idx).squeeze(1)


def ee_jaw_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    ee = env.scene["ee_frame"]
    return ee.data.target_pos_w[:, 1, :]


def gripper_joint(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot: Articulation = env.scene["robot"]
    names = robot.data.joint_names
    idx = names.index("gripper")
    return robot.data.joint_pos[:, idx]


def box_corners_in_frame(local: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Rotate object-frame points into a target frame.

    local (K, 3), pos (n, 3), quat (n, 4, wxyz) -> (n, K, 3). The full quaternion is
    used, so this is correct for a tipped object (the old yaw-only path was not).
    """
    n, k = pos.shape[0], local.shape[0]
    q = quat.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4)
    v = local.unsqueeze(0).expand(n, -1, -1).reshape(-1, 3)
    return math_utils.quat_apply(q, v).reshape(n, k, 3) + pos.unsqueeze(1)


MAX_BOX_CORNERS = max(obj.box_corners().shape[0] for obj in OBJECT_SET_DUPLO_DEFAULT)


def object_corners_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(num_envs, 5, MAX_BOX_CORNERS, 3) brick-box corners in the robot-base frame.

    NaN-padded. This is the true 3D shape, so the xy projection is the real footprint
    whatever the object's orientation (upright, leaning or lying on a side face).
    """
    pos_b, _ = stacked_object_pose_base(env)
    _, quat_w = stacked_object_pose_w(env)
    base_pos, base_quat = base_pose(env)
    n = pos_b.shape[0]
    device, dtype = pos_b.device, pos_b.dtype
    q_world_to_base = math_utils.quat_inv(base_quat)
    corners = torch.full((n, NUM_OBJECTS, MAX_BOX_CORNERS, 3), float("nan"), device=device, dtype=dtype)
    for s, obj in enumerate(OBJECT_SET_DUPLO_DEFAULT):
        local = torch.as_tensor(obj.box_corners(), device=device, dtype=dtype)
        quat_b = math_utils.quat_mul(q_world_to_base, quat_w[:, s])
        corners[:, s, : local.shape[0]] = box_corners_in_frame(local, pos_b[:, s], quat_b)
    return corners


def object_top_z_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(num_envs, 5) highest point of each object in the robot-base frame."""
    z = object_corners_b(env)[..., 2]
    return torch.amax(torch.nan_to_num(z, nan=-float("inf")), dim=-1)


def footprint_corners_xy(env: ManagerBasedRLEnv, slot: int | None = None) -> torch.Tensor:
    """(num_envs, 5, MAX_BOX_CORNERS, 2) table projection of the true 3D shape, base frame.

    The projection of each brick box is the convex hull of its 8 projected corners, and
    the zone is convex, so testing every corner is exact for any orientation. NaN-padded.
    """
    return object_corners_b(env)[..., :2]


def zone_xy(env: ManagerBasedRLEnv) -> torch.Tensor:
    slots = ppm(env).zone_slot.long()
    table = torch.tensor(ZONE_SLOTS, device=env.device, dtype=torch.float32)
    return table[slots]


def target_corners_in_zone(env: ManagerBasedRLEnv) -> torch.Tensor:
    corners = footprint_corners_xy(env)  # (n, 5, MAX_BOX_CORNERS, 2)
    n = env.num_envs
    target = ppm(env).target_slot.long()
    tgt_corners = corners[torch.arange(n, device=env.device), target]  # (n, MAX_BOX_CORNERS, 2)
    zc = zone_xy(env)
    half = ZONE_SIZE * 0.5
    valid = torch.isfinite(tgt_corners[..., 0])
    inside = (
        (tgt_corners[..., 0] >= (zc[:, 0] - half).unsqueeze(1))
        & (tgt_corners[..., 0] <= (zc[:, 0] + half).unsqueeze(1))
        & (tgt_corners[..., 1] >= (zc[:, 1] - half).unsqueeze(1))
        & (tgt_corners[..., 1] <= (zc[:, 1] + half).unsqueeze(1))
    )
    inside = torch.where(valid, inside, torch.ones_like(inside))
    return inside.all(dim=-1)
