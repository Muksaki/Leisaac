"""Four-object cube task layered on a PickPlaceMulti reset.

Slot 0 (asset ``yellow_cube``, coral orange) is the only target. The three
remaining assemblies (``blue_step``, ``green_bridge``, ``black_diag``) are
distractors. Asset names are library ids and are not the rendered colours.
"""

from __future__ import annotations

import torch

from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedRLEnv

from leisaac.tasks.pick_place_multi.mdp.common import (
    base_pose,
    ppm,
    world_from_base,
)
from leisaac.tasks.pick_place_multi.mdp.events import table_top_z
from leisaac.tasks.pick_place_multi.object_set import OBJECT_NAMES, ZONE_SIZE, ZONE_SLOTS

CUBE_SLOT = 0
TASK_TEXT = "Pick up the coral orange cube and place it in the target zone."

# (asset name, dx, dy, size x, size y). 2 mm wide, lying on the table, on the 10 cm boundary.
_HALF = ZONE_SIZE * 0.5
_T = 0.0005
_LINE = 0.002
ZONE_EDGES = (
    ("zone_edge_px", _HALF, 0.0, _LINE, ZONE_SIZE),
    ("zone_edge_nx", -_HALF, 0.0, _LINE, ZONE_SIZE),
    ("zone_edge_py", 0.0, _HALF, ZONE_SIZE, _LINE),
    ("zone_edge_ny", 0.0, -_HALF, ZONE_SIZE, _LINE),
)


def sparse_success_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Sparse 0/1 reward on the terminal success step.

    Isaac Lab's ``RewardManager.compute`` multiplies every term by ``dt``, so we
    divide by ``env.step_dt`` to make the per-step reward exactly 1.0 on the
    success step and 0.0 otherwise. ``termination_manager.compute()`` always runs
    before ``reward_manager.compute()`` in ``ManagerBasedRLEnv.step()``, so
    reading the ``"success"`` term avoids double-incrementing ``success_hold``.
    """
    return env.termination_manager.get_term("success").float() / env.step_dt


def configure_cube_episode(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Run after the shared layout reset."""
    ns = ppm(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.long()

    ns.target_slot[env_ids] = CUBE_SLOT
    env.scene["zone"].set_visibility(False, env_ids)
    _place_zone_edges(env, env_ids)
    for env_i in env_ids.tolist():
        ns.task_nl[env_i] = TASK_TEXT
    if ns.print_target and 0 in env_ids.tolist():
        distractors = [name for s, name in enumerate(OBJECT_NAMES) if s != CUBE_SLOT]
        print(
            f"[CubeTask] target={OBJECT_NAMES[CUBE_SLOT]}  distractors={distractors}  "
            f"zone_slot={int(ns.zone_slot[env_ids[0]].item())}  "
            f"layout_id={int(ns.layout_id[env_ids[0]].item())}",
            flush=True,
        )


def _place_zone_edges(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    ns = ppm(env)
    base_pos, base_quat = base_pose(env)
    top_z = table_top_z(env, env_ids)
    centers = torch.tensor(ZONE_SLOTS, device=env.device, dtype=torch.float32)
    center = centers[ns.zone_slot[env_ids].long()]
    n = env_ids.shape[0]
    for name, dx, dy, _sx, _sy in ZONE_EDGES:
        edge: RigidObject = env.scene[name]
        local = torch.zeros(n, 3, device=env.device)
        local[:, 0] = center[:, 0] + dx
        local[:, 1] = center[:, 1] + dy
        pos_w = world_from_base(base_pos[env_ids], base_quat[env_ids], local)
        pos_w[:, 2] = top_z + _T * 0.5
        pose = torch.zeros(n, 7, device=env.device)
        pose[:, :3] = pos_w
        pose[:, 3:] = base_quat[env_ids]
        edge.write_root_pose_to_sim(pose, env_ids=env_ids)
        edge.write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)
