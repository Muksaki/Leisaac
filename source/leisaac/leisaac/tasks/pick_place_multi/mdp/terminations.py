"""Success / failure terminations for PickPlaceMulti."""

from __future__ import annotations

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv

from ..object_set import OBJECT_SET_DUPLO_DEFAULT, WORKSPACE_R
from .common import (
    SUCCESS_HOLD_STEPS,
    ee_jaw_pos_w,
    gather_target,
    gripper_joint,
    ppm,
    stacked_object_pose_base,
    stacked_object_pose_w,
    target_corners_in_zone,
)
from .observations import GRASP_OPEN_THRESH, grasp_target as grasp_target_obs


def success_now(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Single-step success predicate, without the hold counter."""
    pos_b, yaw_b = stacked_object_pose_base(env)
    pos_w, quat_w = stacked_object_pose_w(env)
    ns = ppm(env)
    target = ns.target_slot
    tgt_b = gather_target(pos_b, target)
    tgt_w = gather_target(pos_w, target)
    tgt_q = gather_target(quat_w, target)
    rest = torch.tensor([obj.rest_height for obj in OBJECT_SET_DUPLO_DEFAULT], device=env.device)
    z_rest = rest[target]

    in_zone = target_corners_in_zone(env)
    z_ok = (tgt_b[:, 2] - z_rest).abs() < 0.01
    # local z axis vs world z: rotate (0,0,1) by object quat and take angle to +z
    z_axis = torch.zeros_like(tgt_w)
    z_axis[:, 2] = 1.0
    obj_z = math_utils_quat_apply(tgt_q, z_axis)
    cosang = obj_z[:, 2].clamp(-1.0, 1.0)
    tilt = torch.acos(cosang)
    upright = tilt < math.radians(15.0)

    open_g = gripper_joint(env) > GRASP_OPEN_THRESH
    ee = ee_jaw_pos_w(env)
    ee_clear = (ee[:, 2] - tgt_w[:, 2]) > 0.03

    other = ns.active_mask.clone()
    other[torch.arange(env.num_envs, device=env.device), target] = False
    dxy = torch.linalg.vector_norm(pos_b[:, :, :2] - ns.reset_xy, dim=-1)
    others_still = (~other) | (dxy < 0.02)
    others_ok = others_still.all(dim=-1)

    lin_vel = gather_target(torch.stack([env.scene[obj.name].data.root_lin_vel_w for obj in OBJECT_SET_DUPLO_DEFAULT], dim=1), target)
    slow = torch.linalg.vector_norm(lin_vel, dim=-1) < 0.05

    return in_zone & z_ok & upright & open_g & ee_clear & others_ok & slow


def math_utils_quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    import isaaclab.utils.math as math_utils

    return math_utils.quat_apply(quat, vec)


def success(env: ManagerBasedRLEnv) -> torch.Tensor:
    ns = ppm(env)
    now = success_now(env)
    ns.success_hold = torch.where(now, ns.success_hold + 1, torch.zeros_like(ns.success_hold))
    done = ns.success_hold >= SUCCESS_HOLD_STEPS
    return done


def object_dropped(env: ManagerBasedRLEnv) -> torch.Tensor:
    pos_b, _ = stacked_object_pose_base(env)
    active = ppm(env).active_mask
    dropped_z = pos_b[:, :, 2] < -0.05
    r = torch.linalg.norm(pos_b[:, :, :2], dim=-1)
    away = r > (WORKSPACE_R[1] + 0.15)
    bad = (dropped_z | away) & active
    return bad.any(dim=-1)
