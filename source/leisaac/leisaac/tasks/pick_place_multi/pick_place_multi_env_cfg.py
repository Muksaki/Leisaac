"""Manager-based PickPlaceMulti environment (LeIsaac v0.1.2, no template base class)."""

from __future__ import annotations

import math
from dataclasses import MISSING
from pathlib import Path
from typing import Any, Literal, Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg as RecordTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg, TiledCameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from leisaac.assets.robots.lerobot import SO101_FOLLOWER_CFG
from leisaac.devices.action_process import init_action_cfg, preprocess_device_action
from leisaac.utils.constant import ASSETS_ROOT
from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.so101_real import (
    WRIST_CLIP,
    WRIST_EXTRINSIC_NAME,
    WRIST_HANDEYE_ROLL_CORRECTION_DEG,
    WRIST_HEIGHT,
    WRIST_K,
    WRIST_WIDTH,
    load_wrist_handeye_pose,
)

from . import mdp
from .mdp.actions import DelayedJointPositionActionCfg, DelayedRelativeJointPositionActionCfg
from .object_set import (
    DUPLO_BODY_H,
    OBJECT_NAMES,
    OBJECT_SET_DUPLO_DEFAULT,
    object_by_name,
)
from .front_camera import (
    FRONT_CLIP,
    FRONT_FISHEYE_CX,
    FRONT_FISHEYE_CY,
    FRONT_FISHEYE_FOCAL_CM,
    FRONT_FISHEYE_H_APERTURE_CM,
    FRONT_FISHEYE_MAX_FOV_DEG,
    FRONT_FISHEYE_POLY,
    FRONT_FISHEYE_V_APERTURE_CM,
    FRONT_HEIGHT,
    FRONT_WIDTH,
    front_offset,
)
from .table_geom import table_layout

_TABLE = table_layout()
_FRONT_POS, _FRONT_ROT = front_offset()
_WRIST_POS, _WRIST_ROT = load_wrist_handeye_pose(
    Path(ASSETS_ROOT) / "cameras" / WRIST_EXTRINSIC_NAME, WRIST_HANDEYE_ROLL_CORRECTION_DEG
)

DUPLO_DIR = Path(ASSETS_ROOT) / "objects" / "duplo"
# Local copy of NVIDIA Base Material Carpet_Charcoal (MDL + textures).
_CARPET_MDL = Path(ASSETS_ROOT) / "materials" / "carpet" / "Carpet_Charcoal.mdl"
_WALL_MDL = Path(ASSETS_ROOT) / "materials" / "wall" / "Wall_Plaster.mdl"
# Closer to the table, looking back at the arm and the place zone.
# OpenGL look-at from this eye to FRONT_CAMERA_TARGET is FRONT_CAMERA_ROT.
FRONT_CAMERA_EYE = (-0.22, -0.55, 0.28)
FRONT_CAMERA_TARGET = (0.00, -0.18, 0.02)
FRONT_CAMERA_ROT = (0.839782, 0.473851, -0.130233, -0.230806)
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_LO = -10.0 * math.pi / 180.0
GRIPPER_HI = 100.0 * math.pi / 180.0


def _duplo_cfg(name: str) -> RigidObjectCfg:
    obj = object_by_name(name)
    usd = DUPLO_DIR / f"{name}.usda"
    rigid_props = sim_utils.RigidBodyPropertiesCfg(
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=4,
        max_depenetration_velocity=1.0,
        disable_gravity=False,
        linear_damping=0.05,
        angular_damping=0.05,
    )
    collision_props = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)
    mass_props = sim_utils.MassPropertiesCfg(mass=obj.mass)
    if usd.is_file():
        spawn = sim_utils.UsdFileCfg(
            usd_path=str(usd),
            rigid_props=rigid_props,
            mass_props=mass_props,
            collision_props=collision_props,
        )
    else:
        l, w, h = obj.bbox_lwh()
        spawn = sim_utils.CuboidCfg(
            size=(max(l, DUPLO_BODY_H), max(w, DUPLO_BODY_H), obj.body_height),
            rigid_props=rigid_props,
            mass_props=mass_props,
            collision_props=collision_props,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=obj.color_rgb, roughness=0.4, metallic=0.0
            ),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="average",
                restitution_combine_mode="min",
                static_friction=obj.friction[0],
                dynamic_friction=obj.friction[1],
                restitution=0.0,
            ),
        )
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.20, 0.0, 0.05)),
    )


def _wall_cfg(name: str, pos_key: str, size_key: str) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        spawn=sim_utils.CuboidCfg(
            size=_TABLE[size_key],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=str(_WALL_MDL),
                project_uvw=True,
                texture_scale=(2.0, 2.0),
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_TABLE[pos_key]),
    )


@configclass
class PickPlaceMultiSceneCfg(InteractiveSceneCfg):
    """White table, grey carpet, four perimeter walls, Duplo objects, place zone, SO101, cameras.

    The robot pose is fixed. The table is sized from the real desk and the
    SO101 clamp (see ``table_geom.py``).
    """

    robot: ArticulationCfg = SO101_FOLLOWER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(
            size=_TABLE["size"],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0), roughness=0.85, metallic=0.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=_TABLE["pos"]),
    )

    # Static carpet. Not a RigidObject, so it stays out of recorded scene state.
    ground: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Ground",
        spawn=sim_utils.CuboidCfg(
            size=_TABLE["ground_size"],
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.MdlFileCfg(
                mdl_path=str(_CARPET_MDL),
                project_uvw=True,
                texture_scale=(1.0, 1.0),
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=_TABLE["ground_pos"]),
    )

    # Carpet perimeter. Not RigidObjects, so the walls stay out of recorded state.
    wall_px: AssetBaseCfg = _wall_cfg("WallPX", "wall_px_pos", "wall_x_size")
    wall_nx: AssetBaseCfg = _wall_cfg("WallNX", "wall_nx_pos", "wall_x_size")
    wall_py: AssetBaseCfg = _wall_cfg("WallPY", "wall_py_pos", "wall_y_size")
    wall_ny: AssetBaseCfg = _wall_cfg("WallNY", "wall_ny_pos", "wall_y_size")
    wall_desk: AssetBaseCfg = _wall_cfg("WallDesk", "wall_desk_pos", "wall_desk_size")

    zone: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/zone",
        spawn=sim_utils.CuboidCfg(
            size=(0.10, 0.10, 0.0005),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.72, 0.72, 0.72), roughness=0.8, metallic=0.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, -0.17, 0.0004)),
    )

    yellow_cube: RigidObjectCfg = _duplo_cfg("yellow_cube")
    blue_step: RigidObjectCfg = _duplo_cfg("blue_step")
    green_bridge: RigidObjectCfg = _duplo_cfg("green_bridge")
    black_diag: RigidObjectCfg = _duplo_cfg("black_diag")

    target_marker: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/target_marker",
        spawn=sim_utils.SphereCfg(
            radius=0.012,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 1.0), roughness=0.25, metallic=0.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.20, 0.0, 0.08)),
    )

    ee_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/gripper", name="gripper"),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/jaw",
                name="jaw",
                offset=OffsetCfg(pos=(-0.021, -0.070, 0.02)),
            ),
        ],
    )

    front: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_camera",
        offset=TiledCameraCfg.OffsetCfg(
            # front_offset() already maps the official URDF base pose into this USD parent.
            pos=_FRONT_POS,
            rot=_FRONT_ROT,
            convention="ros",
        ),
        data_types=["rgb"],
        spawn=sim_utils.FisheyeCameraCfg(
            projection_type="fisheyePolynomial",
            clipping_range=FRONT_CLIP,
            focal_length=FRONT_FISHEYE_FOCAL_CM,
            horizontal_aperture=FRONT_FISHEYE_H_APERTURE_CM,
            vertical_aperture=FRONT_FISHEYE_V_APERTURE_CM,
            fisheye_nominal_width=float(FRONT_WIDTH),
            fisheye_nominal_height=float(FRONT_HEIGHT),
            fisheye_optical_centre_x=FRONT_FISHEYE_CX,
            fisheye_optical_centre_y=FRONT_FISHEYE_CY,
            fisheye_max_fov=FRONT_FISHEYE_MAX_FOV_DEG,
            fisheye_polynomial_a=FRONT_FISHEYE_POLY[0],
            fisheye_polynomial_b=FRONT_FISHEYE_POLY[1],
            fisheye_polynomial_c=FRONT_FISHEYE_POLY[2],
            fisheye_polynomial_d=FRONT_FISHEYE_POLY[3],
            fisheye_polynomial_e=FRONT_FISHEYE_POLY[4],
            fisheye_polynomial_f=FRONT_FISHEYE_POLY[5],
        ),
        width=FRONT_WIDTH,
        height=FRONT_HEIGHT,
        update_period=1 / 30.0,
    )

    wrist: TiledCameraCfg = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper/wrist_camera",
        offset=TiledCameraCfg.OffsetCfg(
            # Robot/gripper is the wrist_roll child and matches URDF gripper_link.
            pos=_WRIST_POS,
            rot=_WRIST_ROT,
            convention="ros",  # OpenCV optical axes; IsaacLab converts to USD/OpenGL.
        ),
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            intrinsic_matrix=list(WRIST_K),
            width=WRIST_WIDTH,
            height=WRIST_HEIGHT,
            clipping_range=WRIST_CLIP,
        ),
        width=WRIST_WIDTH,
        height=WRIST_HEIGHT,
        update_period=1 / 30.0,
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.85, 0.85, 0.85), intensity=1200.0),
    )

    distant_light = AssetBaseCfg(
        prim_path="/World/distant_light",
        spawn=sim_utils.DistantLightCfg(color=(1.0, 0.98, 0.92), intensity=400.0, angle=12.0),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.9238795, 0.3826834, 0.0, 0.0)),
    )


@configclass
class ActionsCfg:
    arm_action: mdp.ActionTermCfg = MISSING
    gripper_action: mdp.ActionTermCfg = MISSING


@configclass
class EventCfg:
    init_buffers = EventTerm(func=mdp.init_buffers, mode="startup")
    disable_auto_exposure = EventTerm(func=mdp.disable_rtx_auto_exposure, mode="startup")
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_layout = EventTerm(func=mdp.reset_layout, mode="reset")


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        wrist = ObsTerm(func=mdp.image, params={"sensor_cfg": SceneEntityCfg("wrist"), "data_type": "rgb", "normalize": False})
        front = ObsTerm(func=mdp.image, params={"sensor_cfg": SceneEntityCfg("front"), "data_type": "rgb", "normalize": False})
        ee_frame_state = ObsTerm(func=mdp.ee_frame_state, params={"ee_frame_cfg": SceneEntityCfg("ee_frame"), "robot_cfg": SceneEntityCfg("robot")})
        joint_pos_target = ObsTerm(func=mdp.joint_pos_target, params={"asset_cfg": SceneEntityCfg("robot")})
        target_onehot = ObsTerm(func=mdp.target_onehot)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = False

    @configclass
    class StateCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        ee_pos = ObsTerm(func=mdp.ee_pos_base)
        ee_quat = ObsTerm(func=mdp.ee_quat_base)
        gripper_opening = ObsTerm(func=mdp.gripper_opening)
        objects_pos = ObsTerm(func=mdp.objects_pos, noise=Unoise(n_min=-0.005, n_max=0.005))
        objects_yaw_feat = ObsTerm(func=mdp.objects_yaw_feat, noise=Unoise(n_min=-0.02, n_max=0.02))
        objects_active = ObsTerm(func=mdp.objects_active)
        target_onehot = ObsTerm(func=mdp.target_onehot)
        target_pos_rel_ee = ObsTerm(func=mdp.target_pos_rel_ee)
        target_to_zone = ObsTerm(func=mdp.target_to_zone)
        zone_pos = ObsTerm(func=mdp.zone_pos)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class StateRealCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        target_pose = ObsTerm(func=mdp.target_object_pose_real, noise=Unoise(n_min=-0.01, n_max=0.01))
        zone_pos = ObsTerm(func=mdp.zone_pos)
        target_onehot = ObsTerm(func=mdp.target_onehot)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class SubtaskCfg(ObsGroup):
        grasp_target = ObsTerm(func=mdp.grasp_target)
        target_in_zone = ObsTerm(func=mdp.target_in_zone)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    state: StateCfg = StateCfg()
    state_real: StateRealCfg = StateRealCfg()
    subtask_terms: SubtaskCfg = SubtaskCfg()


@configclass
class RewardsCfg:
    """Placeholder reward config; concrete tasks define their own reward terms."""


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.success)
    object_dropped = DoneTerm(func=mdp.object_dropped)


@configclass
class PickPlaceMultiEnvCfg(ManagerBasedRLEnvCfg):
    """Default mixed-layout, cameras on, 30 Hz, teleop-ready."""

    scene: PickPlaceMultiSceneCfg = PickPlaceMultiSceneCfg(env_spacing=8.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    recorders: RecordTerm = RecordTerm()

    layout_mode: Literal["sparse", "dense", "mixed", "stacked"] = "mixed"
    p_dense: float = 0.5
    enable_cameras: bool = True
    dr_level: Literal["none", "basic", "full"] = "basic"
    # Optional visual DR switches. None follows dr_level; bool explicitly forces on/off.
    # Camera DR is split into two layers (both front camera only, opengl convention):
    #   Layer 1 (randomize_camera_mount, startup): static per-env mounting error.
    #   Layer 2 (randomize_camera, reset): per-episode jitter around the mounted/nominal pose.
    randomize_camera_mount: bool | None = None
    camera_mount_pos_m: float = 0.02
    camera_mount_rot_deg: float = 3.0
    randomize_camera: bool | None = None
    camera_jitter_pos_m: float = 0.005
    camera_jitter_rot_deg: float = 0.5
    randomize_light: bool | None = None
    randomize_color: bool | None = None
    layout_file: str | None = None
    layout_id: int | None = None  # pins every reset to this layout; read at each reset, so it can change between resets
    # How a reset picks from ``layout_file`` when layout_id is None (ignored for the npz banks):
    #   "sequential"  next layout on every reset
    #   "random"      uniform over the first ``layout_limit`` layouts
    layout_sampling: Literal["sequential", "random"] = "sequential"
    layout_limit: int | None = None  # only the first N layouts of layout_file are drawn (read at each reset)
    sparse_bank_path: str = "train_sparse.npz"
    dense_bank_path: str = "train_dense.npz"
    target_pool: tuple[int, ...] | None = None
    num_objects_probs: tuple[float, float, float] = (0.0, 0.0, 1.0)  # all objects on-table
    print_target_on_reset: bool = True
    require_rest_pose: bool = False
    rl_action_mode: str | None = None
    action_delay_max: int = 0
    visual_image_size: tuple[int, int] | None = None  # (h, w); None keeps each camera's calibrated size
    skip_layout_reset: bool = False
    dr_scale: float = 1.0
    reset_jitter: bool | None = None  # None: on for train banks, off for eval JSON
    reset_jitter_trans_m: float = 0.01
    reset_jitter_rot_deg: float = 10.0
    reset_jitter_tries: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        self.sim.dt = 1.0 / 120.0
        self.decimation = 4  # 30 Hz control, matches LeRobot fps
        self.sim.render_interval = 4
        # The camera annotator still holds the spawn frame until the next render.
        # Render once after the reset events, before the reset observation is read.
        self.rerender_on_reset = True
        self.episode_length_s = 30.0
        self.viewer.eye = FRONT_CAMERA_EYE
        self.viewer.lookat = (0.20, 0.0, 0.04)
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.friction_correlation_distance = 0.00625
        self.sim.render.enable_translucency = True
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.01)
        self.scene.robot.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        self.scene.ee_frame.visualizer_cfg.markers["frame"].scale = (0.05, 0.05, 0.05)

        if self.layout_mode == "stacked":
            raise NotImplementedError("stacked layout is reserved")

        if not self.enable_cameras:
            self.scene.front = None
            self.scene.wrist = None
            self.observations.policy.front = None
            self.observations.policy.wrist = None

        if self.visual_image_size is not None and self.enable_cameras:
            h, w = self.visual_image_size
            self.scene.front.height = h
            self.scene.front.width = w
            self.scene.wrist.height = h
            self.scene.wrist.width = w

        if self.dr_level == "full":
            self.action_delay_max = max(int(self.action_delay_max), 2)
        if self.rl_action_mode:
            self.use_rl_action(self.rl_action_mode)
        else:
            self.use_teleop_device("so101leader")

        self._apply_dr()
        if self.dr_level == "none":
            self.observations.state.objects_pos.noise = None
            self.observations.state.objects_yaw_feat.noise = None
            self.observations.state_real.target_pose.noise = None

    def use_teleop_device(self, teleop_device) -> None:
        self.actions = init_action_cfg(self.actions, device=teleop_device)
        if teleop_device == "keyboard":
            self.scene.robot.spawn.rigid_props.disable_gravity = True

    def preprocess_device_action(self, action: dict[str, Any], teleop_device) -> torch.Tensor:
        return preprocess_device_action(action, teleop_device)

    def use_rl_action(self, mode: str = "joint_pos_delta") -> None:
        delay = int(self.action_delay_max)
        if mode == "joint_pos_delta":
            self.actions.arm_action = DelayedRelativeJointPositionActionCfg(
                asset_name="robot",
                joint_names=ARM_JOINTS,
                scale=0.05,
                delay_max_steps=delay,
            )
            self.actions.gripper_action = DelayedJointPositionActionCfg(
                asset_name="robot",
                joint_names=["gripper"],
                scale=0.5 * (GRIPPER_HI - GRIPPER_LO),
                offset=0.5 * (GRIPPER_HI + GRIPPER_LO),
                use_default_offset=False,
                delay_max_steps=delay,
            )
        elif mode == "joint_pos_abs":
            self.actions.arm_action = DelayedJointPositionActionCfg(
                asset_name="robot",
                joint_names=ARM_JOINTS,
                scale=1.0,
                use_default_offset=False,
                delay_max_steps=delay,
            )
            self.actions.gripper_action = DelayedJointPositionActionCfg(
                asset_name="robot",
                joint_names=["gripper"],
                scale=1.0,
                use_default_offset=False,
                delay_max_steps=delay,
            )
        else:
            raise ValueError(f"Unknown rl action mode {mode}")
        self.rl_action_mode = mode

    def set_p_dense(self, value: float) -> None:
        self.p_dense = float(value)

    def set_num_objects_probs(self, probs: Sequence[float]) -> None:
        self.num_objects_probs = tuple(float(x) for x in probs)

    def set_dr_scale(self, value: float) -> None:
        self.dr_scale = float(value)

    def _apply_dr(self) -> None:
        basic = self.dr_level in ("basic", "full")
        full = self.dr_level == "full"
        use_camera_mount = full if self.randomize_camera_mount is None else bool(self.randomize_camera_mount)
        use_camera = basic if self.randomize_camera is None else bool(self.randomize_camera)
        use_light = basic if self.randomize_light is None else bool(self.randomize_light)
        use_color = basic if self.randomize_color is None else bool(self.randomize_color)
        terms = []
        if basic:
            mass_scale = (0.5, 2.0) if full else (0.8, 1.2)
            mu_scale = (0.5, 1.5) if full else (0.8, 1.2)
            for name in OBJECT_NAMES:
                terms.append(
                    EventTerm(
                        func=mdp.randomize_rigid_body_mass,
                        mode="startup",
                        params={
                            "asset_cfg": SceneEntityCfg(name),
                            "mass_distribution_params": mass_scale,
                            "operation": "scale",
                        },
                    )
                )
                terms.append(
                    EventTerm(
                        func=mdp.randomize_rigid_body_material,
                        mode="startup",
                        params={
                            "asset_cfg": SceneEntityCfg(name),
                            "static_friction_range": (0.5 * mu_scale[0], 0.5 * mu_scale[1]),
                            "dynamic_friction_range": (0.4 * mu_scale[0], 0.4 * mu_scale[1]),
                            "restitution_range": (0.0, 0.0),
                            "num_buckets": 64,
                        },
                    )
                )
            if full:
                terms.append(
                    EventTerm(
                        func=mdp.randomize_actuator_gains,
                        mode="reset",
                        params={
                            "asset_cfg": SceneEntityCfg("robot"),
                            "stiffness_distribution_params": (0.8, 1.2),
                            "damping_distribution_params": (0.8, 1.2),
                            "operation": "scale",
                        },
                    )
                )
        if use_camera_mount and self.enable_cameras:
            m_pos = float(self.camera_mount_pos_m)
            m_ang = float(self.camera_mount_rot_deg) * math.pi / 180.0
            terms.append(
                EventTerm(
                    func=mdp.randomize_camera_mount,
                    mode="startup",
                    params={
                        "asset_cfg": SceneEntityCfg("front"),
                        "pose_range": {
                            "x": (-m_pos, m_pos),
                            "y": (-m_pos, m_pos),
                            "z": (-m_pos, m_pos),
                            "roll": (-m_ang, m_ang),
                            "pitch": (-m_ang, m_ang),
                            "yaw": (-m_ang, m_ang),
                        },
                        "convention": "opengl",
                    },
                )
            )
        if use_camera and self.enable_cameras:
            pos_lim = float(self.camera_jitter_pos_m)
            ang_lim = float(self.camera_jitter_rot_deg) * math.pi / 180.0
            terms.append(
                EventTerm(
                    func=mdp.randomize_camera_pose,
                    mode="reset",
                    params={
                        "asset_cfg": SceneEntityCfg("front"),
                        "pose_range": {
                            "x": (-pos_lim, pos_lim),
                            "y": (-pos_lim, pos_lim),
                            "z": (-pos_lim, pos_lim),
                            "roll": (-ang_lim, ang_lim),
                            "pitch": (-ang_lim, ang_lim),
                            "yaw": (-ang_lim, ang_lim),
                        },
                        "convention": "opengl",
                    },
                )
            )
        if use_light:
            terms.append(
                EventTerm(
                    func=mdp.randomize_light_intensity,
                    mode="reset",
                    params={
                        "scale_range": (0.5, 1.5) if full else (0.8, 1.2),
                        "base_intensity": float(self.scene.light.spawn.intensity),
                    },
                )
            )
        if use_color:
            hue = 15.0 if full else 8.0
            terms.append(
                EventTerm(
                    func=mdp.randomize_object_hsv,
                    mode="reset",
                    params={
                        "hue_deg": hue,
                        "sat_scale": (0.7, 1.3) if full else (0.85, 1.15),
                        "val_scale": (0.7, 1.3) if full else (0.85, 1.15),
                    },
                )
            )
        if terms:
            domain_randomization(self, random_options=terms)


@configclass
class PickPlaceMultiSparseEnvCfg(PickPlaceMultiEnvCfg):
    layout_mode: Literal["sparse", "dense", "mixed", "stacked"] = "sparse"
    p_dense: float = 0.0
    target_pool: tuple[int, ...] | None = (0, 1, 2)


@configclass
class PickPlaceMultiDenseEnvCfg(PickPlaceMultiEnvCfg):
    layout_mode: Literal["sparse", "dense", "mixed", "stacked"] = "dense"
    p_dense: float = 1.0


@configclass
class PickPlaceMultiStateEnvCfg(PickPlaceMultiEnvCfg):
    enable_cameras: bool = False
    dr_level: Literal["none", "basic", "full"] = "full"
    rl_action_mode: str | None = "joint_pos_delta"
    layout_mode: Literal["sparse", "dense", "mixed", "stacked"] = "mixed"
    p_dense: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 15.0
        self.use_rl_action(self.rl_action_mode or "joint_pos_delta")
