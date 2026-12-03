"""Policy / state / subtask observations for PickPlaceMulti."""

from __future__ import annotations

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.assets import Articulation, RigidObject
import isaaclab.utils.math as math_utils

from ..object_set import NUM_OBJECTS, OBJECT_SET_DUPLO_DEFAULT, ZONE_SIZE
from .common import (
    base_from_world,
    base_pose,
    ee_jaw_pos_w,
    gather_target,
    gripper_joint,
    object_asset,
    ppm,
    stacked_object_pose_base,
    stacked_object_pose_w,
    target_corners_in_zone,
    zone_xy,
)

GRASP_POS_THRESH = 0.03
GRASP_CLOSED_THRESH = 0.35  # rad; smaller = more closed
GRASP_OPEN_THRESH = 0.55


def target_onehot(env: ManagerBasedRLEnv) -> torch.Tensor:
    slot = ppm(env).target_slot.long()
    return torch.nn.functional.one_hot(slot, num_classes=NUM_OBJECTS).float()


def objects_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_b, _ = stacked_object_pose_base(env)
    mask = ppm(env).active_mask.unsqueeze(-1)
    return torch.where(mask, pos_b, torch.zeros_like(pos_b)).reshape(env.num_envs, -1)


def objects_yaw_feat(env: ManagerBasedRLEnv) -> torch.Tensor:
    _, yaw_b = stacked_object_pose_base(env)
    ks = torch.tensor(
        [360.0 / max(obj.shape_symmetry_deg, 1.0) for obj in OBJECT_SET_DUPLO_DEFAULT],
        device=env.device,
        dtype=yaw_b.dtype,
    )
    ang = ks.unsqueeze(0) * yaw_b
    feat = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)  # (n, 5, 2)
    mask = ppm(env).active_mask.unsqueeze(-1)
    feat = torch.where(mask, feat, torch.zeros_like(feat))
    return feat.reshape(env.num_envs, -1)


def objects_active(env: ManagerBasedRLEnv) -> torch.Tensor:
    return ppm(env).active_mask.float()


def ee_pos_base(env: ManagerBasedRLEnv) -> torch.Tensor:
    base_pos, base_quat = base_pose(env)
    return base_from_world(base_pos, base_quat, ee_jaw_pos_w(env))


def ee_quat_base(env: ManagerBasedRLEnv) -> torch.Tensor:
    base_pos, base_quat = base_pose(env)
    ee = env.scene["ee_frame"]
    ee_quat = ee.data.target_quat_w[:, 1, :]
    _, quat_b = math_utils.subtract_frame_transforms(base_pos, base_quat, base_pos, ee_quat)
    # subtract_frame_transforms(t01, q01, t02, q02) -> t12, q12
    t, q = math_utils.subtract_frame_transforms(base_pos, base_quat, ee.data.target_pos_w[:, 1, :], ee_quat)
    del t
    return q


def gripper_opening(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Normalised gripper opening in [0, 1], 1 = fully open."""
    q = gripper_joint(env)
    lo, hi = -10.0 * math.pi / 180.0, 100.0 * math.pi / 180.0
    return ((q - lo) / (hi - lo)).clamp(0.0, 1.0).unsqueeze(-1)


def target_pos_rel_ee(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_b, _ = stacked_object_pose_base(env)
    target = gather_target(pos_b, ppm(env).target_slot)
    return target - ee_pos_base(env)


def target_to_zone(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_b, _ = stacked_object_pose_base(env)
    target = gather_target(pos_b, ppm(env).target_slot)
    zc = zone_xy(env)
    delta = torch.zeros_like(target)
    delta[:, :2] = zc - target[:, :2]
    delta[:, 2] = 0.0 - target[:, 2]
    return delta


def zone_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    return zone_xy(env)


def _grasp_points_world(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(num_envs, 5, max_axes, 3) grasp points in world; unused = inf."""
    pos_w, quat_w = stacked_object_pose_w(env)
    n = env.num_envs
    max_axes = max(len(obj.grasp_axes) for obj in OBJECT_SET_DUPLO_DEFAULT)
    pts = torch.full((n, NUM_OBJECTS, max_axes, 3), 1e6, device=env.device)
    for s, obj in enumerate(OBJECT_SET_DUPLO_DEFAULT):
        for a, axis in enumerate(obj.grasp_axes):
            z = 0.5 * (axis.z_range[0] + axis.z_range[1])
            local = torch.tensor([axis.center_xy[0], axis.center_xy[1], z], device=env.device)
            pts[:, s, a] = pos_w[:, s] + math_utils.quat_apply(quat_w[:, s], local.expand(n, 3))
    return pts


def object_grasped_slot(env: ManagerBasedRLEnv, slot: torch.Tensor | int) -> torch.Tensor:
    """Vectorised grasp check for a (possibly per-env) slot index."""
    pts = _grasp_points_world(env)
    jaw = ee_jaw_pos_w(env)
    n = env.num_envs
    if isinstance(slot, int):
        slot_t = torch.full((n,), slot, device=env.device, dtype=torch.long)
    else:
        slot_t = slot.long()
    sel = pts[torch.arange(n, device=env.device), slot_t]  # (n, max_axes, 3)
    dist = torch.linalg.vector_norm(sel - jaw.unsqueeze(1), dim=-1)
    nearest = dist.min(dim=-1).values
    closed = gripper_joint(env) < GRASP_CLOSED_THRESH
    return (nearest < GRASP_POS_THRESH) & closed


def grasp_target(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_grasped_slot(env, ppm(env).target_slot)


def target_in_zone(env: ManagerBasedRLEnv) -> torch.Tensor:
    return target_corners_in_zone(env)


def target_object_pose_real(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Target object pose (xy + yaw) in the robot-base frame. Used by state_real."""
    pos_b, yaw_b = stacked_object_pose_base(env)
    target_pos = gather_target(pos_b, ppm(env).target_slot)
    target_yaw = gather_target(yaw_b.unsqueeze(-1), ppm(env).target_slot).squeeze(-1)
    return torch.cat([target_pos, target_yaw.unsqueeze(-1)], dim=-1)
