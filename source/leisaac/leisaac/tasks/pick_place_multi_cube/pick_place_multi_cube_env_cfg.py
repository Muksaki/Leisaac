"""Sparse pick-and-place where the only target is the yellow stacked cube."""

from __future__ import annotations

import copy
from typing import Literal

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from leisaac.tasks.pick_place_multi.pick_place_multi_env_cfg import PickPlaceMultiSparseEnvCfg

from .cube_task import ZONE_EDGES, _T, configure_cube_episode, sparse_success_reward
from .success import success_easy

_RED = (0.90, 0.05, 0.02)


def _edge_cfg(size_x: float, size_y: float) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + "EDGE",
        spawn=sim_utils.CuboidCfg(
            size=(size_x, size_y, _T),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_RED, roughness=0.4, metallic=0.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -0.17, _T * 0.5)),
    )


@configclass
class CubeRewardsCfg:
    """Sparse terminal success reward only (1.0 on success step, 0.0 otherwise)."""

    success = RewTerm(func=sparse_success_reward, weight=1.0)


@configclass
class PickPlaceMultiCubeEnvCfg(PickPlaceMultiSparseEnvCfg):
    """One yellow stacked cube to grasp. Three coloured distractors. Red zone outline.

    Layouts: ``cube_layouts_60.json``.

    * ``layout_id`` 0-49 are training layouts, 50-59 are evaluation layouts.
      Training data must not be collected on 50-59.
    * Default reset: uniform over the first ``layout_limit`` (= 50) layouts, i.e. the
      training layouts. Set ``layout_limit`` to 10/20/30 to train on a prefix.
    * ``layout_id = k`` pins every reset to layout k. It is read at each reset, so a
      collection or evaluation loop can set ``env.cfg.layout_id`` before ``env.reset()``.
    * A JSON layout file keeps the reset jitter off.
    * Two-layer front camera pose DR (zero random-walk drift, opengl convention):
      - Layer 1 ``randomize_camera_mount`` (startup, defaults to ``False``): one-time
        per-env fixed mounting error (±2 cm, ±3 deg) persisted across resets.
      - Layer 2 ``randomize_camera`` (reset, defaults to ``True``): per-reset uniform
        jitter (±5 mm, ±0.5 deg) around the mounted (or nominal) pose.
    * ``randomize_light`` defaults to ``False``; pass ``randomize_light=True`` when
      creating the env config to enable per-reset dome light intensity scaling around
      the nominal 1200 intensity.
    * ``gripper_effort_limit_sim`` defaults to ``0.07`` N·m (matching the ~0.067 N·m
      limit that ``dynamic_reset_gripper_effort_limit_sim`` applies for a 10 g cube
      during teleop), so teleop, replay, BC evaluation, and parallel RL all share the
      same grasp dynamics without requiring external per-step torque overrides.
    """

    rewards: CubeRewardsCfg = CubeRewardsCfg()
    layout_file: str | None = "cube_layouts_60.json"
    layout_sampling: Literal["sequential", "random"] = "random"
    layout_limit: int | None = 50
    target_pool: tuple[int, ...] | None = (0,)
    gripper_effort_limit_sim: float = 0.07
    randomize_camera_mount: bool = False
    randomize_camera: bool = True
    randomize_light: bool = False
    randomize_color: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self.terminations.success = DoneTerm(func=success_easy)
        self.scene.target_marker = None
        actuators = copy.deepcopy(self.scene.robot.actuators)
        actuators["sts3215-gripper"].effort_limit_sim = float(self.gripper_effort_limit_sim)
        self.scene.robot.actuators = actuators
        zone = copy.deepcopy(self.scene.zone)
        zone.spawn.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 1.0, 1.0), opacity=0.0, roughness=1.0
        )
        self.scene.zone = zone
        for name, _dx, _dy, size_x, size_y in ZONE_EDGES:
            cfg = _edge_cfg(size_x, size_y)
            cfg.prim_path = "{ENV_REGEX_NS}/" + name
            setattr(self.scene, name, cfg)
        self.events.cube_task = EventTerm(func=configure_cube_episode, mode="reset")
