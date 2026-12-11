#!/usr/bin/env python3
"""把已录制的状态重渲染成指定视角的视频。

这个脚本不重新仿真抓取过程。它读 HDF5 里存好的物体、红框和机械臂位姿，
按给定相机逐帧渲染。域随机化默认全部关闭。

主要配置就两项：数据集，和相机。

数据集
    --dataset_file PATH
        遥操录下来的 HDF5。每条 demo 要有 initial_state 和逐帧 states
        （目标方块、干扰物、红框、桌子、机械臂关节和底座）。文件里的旧相机图像不会读入。
        录制的桌子位姿会被替换成当前任务的桌子（按真机桌面尺寸建模，桌面高度与录制时相同）。
    --select_episodes I [J ...]
        渲染哪些条。下标从 0 开始，对应 data/demo_0、demo_1。不写就按文件顺序全渲染。
    --video_file PATH
        输出的 mp4，画面是前置相机。给出这个参数后按 30 fps 写文件，不再按实时速度等待。
    --output_hdf5 PATH
        输出重渲染后的 HDF5，直接交给 scripts/convert/isaaclab2lerobot.py 转换。每条 demo
        原样复制 initial_state、states、attrs 和 obs 里的其它字段，替换 obs/front 和
        obs/wrist。第 t 帧图像是第 t 个动作执行前的场景（第 0 帧为 initial_state，之后为
        states[t-1]），与 obs/joint_pos、actions 逐帧对齐。
        只支持 --mode state，不能与 --dataset_file 指向同一文件。

关节换算
    渲染始终使用录制的仿真关节角，手臂与物体的相对位置不变。写 --output_hdf5 时，
    actions、obs/actions、obs/joint_pos、obs/joint_pos_target 用
    leisaac.utils.so101_real.sim_to_real 换成真机 LeRobot 读数：手臂先扣除零位偏差，
    再按真机舵机标定量程（range_min/range_max）换成 [-100, 100]；夹爪按仿真 [-10°, 100°]
    线性对应真机 [21.402%, 97.470%]，只在 [0, 100] 截断。每条 demo 写入
    attrs["joint_units"] = "lerobot_real" 和 attrs["joint_conversion"]，isaaclab2lerobot.py
    见到后不再归一化。states、initial_state、obs/joint_pos_rel 与关节速度仍是仿真弧度。
    --keep_sim_joints 保留原始仿真关节角。

相机
    默认使用任务里的真机标定相机：front 为 1280x720 鱼眼（外参与鱼眼内参来自
    assets/cameras/correction_camera_raised.json，即底座垫高后的外参，对应真机原始画面，
    不去畸变）；wrist
    为 640x480 去畸变针孔（assets/cameras/handeye.json，K_new）。
    --calibration PATH
        可选。lerobot-rl-stu/calibration/camera.json 格式的针孔相机，覆盖 front（以及写了
        wrist 时的 wrist），用于额外视角增广。JSON 里 front 为 null 时仍用任务相机。

容器内示例：

    /isaac-sim/python.sh scripts/pick_place_multi/replay_states.py \\
        --headless --enable_cameras --device cuda:0 \\
        --dataset_file ./datasets/ppm_cube_leader.hdf5 \\
        --select_episodes 0 \\
        --video_file ./videos/ppm_cube/demo_0_rerender.mp4

    /isaac-sim/python.sh scripts/pick_place_multi/replay_states.py \\
        --headless --enable_cameras --device cuda:0 \\
        --dataset_file ./datasets/ppm_cube_leader.hdf5 \\
        --skip_failed \\
        --output_hdf5 ./datasets/ppm_cube_rerendered.hdf5
"""

from __future__ import annotations

import argparse
import contextlib
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any


def disable_all_dr(env_cfg: Any) -> None:
    """Strip all domain randomization terms and observation noise from ``env_cfg``."""
    for attr, val in (
        ("dr_level", "none"),
        ("randomize_camera_mount", False),
        ("randomize_camera", False),
        ("randomize_light", False),
        ("randomize_color", False),
        ("reset_jitter", False),
        ("action_delay_max", 0),
    ):
        if hasattr(env_cfg, attr):
            setattr(env_cfg, attr, val)

    events = getattr(env_cfg, "events", None)
    if events is not None:
        for name in list(vars(events).keys()):
            if name.startswith("domain_randomize_"):
                setattr(events, name, None)

    obs = getattr(env_cfg, "observations", None)
    if obs is not None:
        for group_name, term_names in (
            ("state", ("objects_pos", "objects_yaw_feat")),
            ("state_real", ("target_pose",)),
        ):
            group = getattr(obs, group_name, None)
            if group is None:
                continue
            for term_name in term_names:
                term = getattr(group, term_name, None)
                if term is not None and hasattr(term, "noise"):
                    term.noise = None


def as_batched_state(state: dict[str, Any], *, first_only: bool = False, device: Any = None) -> dict[str, Any]:
    """Ensure every leaf tensor in a scene state dict has shape ``(1, ...)``."""
    out: dict[str, Any] = {}
    for key, value in state.items():
        if isinstance(value, dict):
            out[key] = as_batched_state(value, first_only=first_only, device=device)
        else:
            t = value
            if device is not None:
                t = t.to(device)
            if t.ndim == 1:
                t = t.unsqueeze(0)
            elif first_only and t.ndim >= 2 and t.shape[0] > 1:
                t = t[:1]
            out[key] = t
    return out


def load_episode_motion(path: str, episode_name: str) -> Any:
    """Load poses and actions only. Camera images stay on disk so replay fits in GPU memory."""
    import h5py
    import torch
    from isaaclab.utils.datasets import EpisodeData

    episode = EpisodeData()
    with h5py.File(path, "r") as f:
        group = f["data"][episode_name]

        def read(node: Any) -> Any:
            if isinstance(node, h5py.Dataset):
                return torch.tensor(node[()], device="cpu")
            return {key: read(node[key]) for key in node}

        episode.data = {key: read(group[key]) for key in ("initial_state", "states", "actions") if key in group}
        if "seed" in group.attrs:
            episode.seed = int(group.attrs["seed"])
        if "success" in group.attrs:
            episode.success = bool(group.attrs["success"])
    return episode


def pin_table(env: Any, state: dict[str, Any]) -> dict[str, Any]:
    """Replace the recorded table pose in a batched state with the task's table.

    The table is a static RigidObject, so recordings carry its pose and reset_to
    would write it back. Older demos stored a smaller table; the current one has
    the same top height but the measured desk footprint.
    """
    table = state.get("rigid_object", {}).get("table")
    if table is None or "table" not in env.scene.rigid_objects:
        return state
    default = env.scene["table"].data.default_root_state[:1]
    table["root_pose"] = default[:, :7].clone()
    table["root_velocity"] = default[:, 7:].clone()
    return state


def state_num_frames(episode_data: Any) -> int:
    """Return number of frames stored under ``episode_data.data['states']``."""
    data = getattr(episode_data, "data", {})
    states = data.get("states")
    if not isinstance(states, dict):
        return 0

    def _first_tensor(node: Any):
        if isinstance(node, dict):
            for v in node.values():
                found = _first_tensor(v)
                if found is not None:
                    return found
            return None
        return node

    leaf = _first_tensor(states)
    return int(leaf.shape[0]) if leaf is not None else 0


FIRST_FRAME_RENDERS = 8
JOINT_VALUE_KEYS = ("actions", "obs/actions", "obs/joint_pos", "obs/joint_pos_target")
JOINT_UNITS_ATTR = "joint_units"
LEROBOT_REAL_UNITS = "lerobot_real"


class RerenderedHDF5Writer:
    """Copy demos from the source HDF5 and replace camera observations with re-rendered frames.

    With ``joint_conversion`` set, joint-position datasets are written in real LeRobot units.
    Scene states stay in sim joint space.
    """

    def __init__(
        self,
        src_path: str,
        out_path: str,
        cameras: tuple[str, ...],
        joint_conversion: tuple[Any, dict[str, Any]] | None = None,
    ) -> None:
        import h5py

        if Path(out_path).expanduser().resolve() == Path(src_path).expanduser().resolve():
            raise ValueError("--output_hdf5 must not overwrite --dataset_file")
        Path(out_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.path = out_path
        self.cameras = cameras
        self.joint_conversion = joint_conversion
        self.src = h5py.File(src_path, "r")
        self.out = h5py.File(out_path, "w")
        for key, value in self.src.attrs.items():
            self.out.attrs[key] = value
        self.data = self.out.create_group("data")
        for key, value in self.src["data"].attrs.items():
            self.data.attrs[key] = value
        self.data.attrs["total"] = 0
        self.num_written = 0
        self._name: str | None = None
        self._frames = 0
        self.frames_written = 0

    def num_frames(self, episode_name: str) -> int:
        return int(self.src["data"][episode_name]["actions"].shape[0])

    def begin(self, episode_name: str) -> None:
        src = self.src["data"][episode_name]
        dst = self.data.create_group(episode_name)
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for key in src:
            if key != "obs":
                src.copy(src[key], dst, name=key)
        obs = dst.create_group("obs")
        if "obs" in src:
            for key in src["obs"]:
                if key not in self.cameras:
                    src.copy(src["obs"][key], obs, name=key)
        if self.joint_conversion is not None:
            self._convert_joints(episode_name, dst)
        self._name = episode_name
        self._frames = self.num_frames(episode_name)
        self.frames_written = 0

    def _convert_joints(self, episode_name: str, dst: Any) -> None:
        import json

        convert, info = self.joint_conversion
        if JOINT_UNITS_ATTR in dst.attrs:
            raise ValueError(f"{episode_name}: joints are already in {dst.attrs[JOINT_UNITS_ATTR]!r} units")
        for key in JOINT_VALUE_KEYS:
            if key not in dst:
                continue
            values = dst[key][()]
            if values.ndim != 2 or values.shape[1] != 6:
                raise ValueError(f"{episode_name}/{key}: expected (T, 6), got {values.shape}")
            dst[key][...] = convert(values.astype("float64")).astype(values.dtype)
        dst.attrs[JOINT_UNITS_ATTR] = LEROBOT_REAL_UNITS
        dst.attrs["joint_conversion"] = json.dumps(info)

    def write(self, index: int, images: dict[str, Any]) -> None:
        import numpy as np

        src_obs = self.src["data"][self._name].get("obs")
        obs = self.data[self._name]["obs"]
        for name, image in images.items():
            if name not in obs:
                ref = src_obs.get(name) if src_obs is not None else None
                obs.create_dataset(
                    name,
                    shape=(self._frames, *image.shape),
                    dtype=np.uint8,
                    chunks=(1, *image.shape),
                    compression=ref.compression if ref is not None else None,
                    compression_opts=ref.compression_opts if ref is not None else None,
                )
            obs[name][index] = image
        self.frames_written = index + 1

    def finish(self) -> None:
        if self.frames_written != self._frames:
            raise RuntimeError(f"{self._name}: wrote {self.frames_written}/{self._frames} frames")
        group = self.data[self._name]
        self.data.attrs["total"] += int(group.attrs.get("num_samples", self._frames))
        self.out.flush()
        self.num_written += 1
        self._name = None

    def discard(self) -> None:
        if self._name is not None:
            del self.data[self._name]
            self._name = None

    def close(self) -> None:
        self.discard()
        self.out.close()
        self.src.close()


class RateLimiter:
    """Enforce a steady playback rate in Hz while keeping the viewport responsive."""

    def __init__(self, hz: float) -> None:
        self.hz = float(hz)
        self.sleep_duration = 1.0 / max(self.hz, 1e-3)
        self.render_period = min(0.0166, self.sleep_duration)
        self.last_time = time.time()

    def reset(self) -> None:
        self.last_time = time.time()

    def sleep(self, env: Any) -> None:
        next_wakeup = self.last_time + self.sleep_duration
        while time.time() < next_wakeup:
            time.sleep(self.render_period)
            env.sim.render()
        self.last_time += self.sleep_duration
        if self.last_time < time.time():
            self.last_time = time.time()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Re-render a recorded HDF5 episode from a chosen camera. DR is off.",
    )
    source = parser.add_argument_group("dataset and camera (the two settings to change)")
    source.add_argument(
        "--dataset_file",
        type=str,
        default="./datasets/ppm_cube_leader.hdf5",
        help="Recorded HDF5. Uses initial_state and per-frame states; stored images are not loaded.",
    )
    source.add_argument(
        "--select_episodes",
        type=int,
        nargs="+",
        default=[],
        help="Demo indices to render (0 = data/demo_0). Empty renders every episode in order.",
    )
    source.add_argument(
        "--video_file",
        type=str,
        default="",
        help="Output mp4 from the front camera. When set, frames are written at 30 fps with no realtime wait.",
    )
    source.add_argument(
        "--output_hdf5",
        type=str,
        default="",
        help="Output HDF5 for isaaclab2lerobot.py: the source demos with obs/front and obs/wrist re-rendered, "
        "frame t showing the scene before action t. State mode only.",
    )
    source.add_argument(
        "--keep_sim_joints",
        action="store_true",
        default=False,
        help="Write sim joint radians to --output_hdf5 unchanged. By default joint positions and actions "
        "are converted to real LeRobot readings (zero offsets, servo calibration ranges, gripper percent) "
        "with so101_real.sim_to_real.",
    )
    source.add_argument(
        "--calibration",
        type=str,
        default="",
        help="Optional camera.json with pinhole cameras that replace the task's calibrated front/wrist. "
        "Empty keeps the real-calibrated task cameras (front fisheye, wrist hand-eye).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="LeIsaac-SO101-PickPlaceMulti-Cube-v0",
        help="Registered Gym task ID.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="state",
        choices=["state", "action"],
        help="'state': exact frame-by-frame scene state replay (default); 'action': physics rollout from initial_state.",
    )
    parser.add_argument("--step_hz", type=float, default=30.0, help="Playback rate in Hz when not writing a video (0 disables pacing).")
    parser.add_argument(
        "--skip_failed",
        action="store_true",
        default=False,
        help="Skip episodes marked with success=False.",
    )
    parser.add_argument(
        "--enable_dr",
        action="store_true",
        default=False,
        help="Keep the task's default DR enabled during replay (default: all DR disabled).",
    )
    parser.add_argument(
        "--pause_between",
        type=float,
        default=0.5,
        help="Seconds to pause on the last frame of each episode before advancing.",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        default=False,
        help="Loop playback continuously until interrupted. Ignored when --video_file or --output_hdf5 is set.",
    )
    return parser


def camera_rgb(env: Any, name: str, calib: Any | None = None) -> Any:
    import numpy as np

    img = env.scene[name].data.output["rgb"][0].detach().cpu().numpy()
    if img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8) if float(img.max()) > 1.5 else (np.clip(img, 0, 1) * 255).astype(np.uint8)
    img = np.ascontiguousarray(img)
    if calib is None:
        return img
    cropped = img[calib.crop_y : calib.crop_y + calib.height, calib.crop_x : calib.crop_x + calib.width]
    if cropped.shape[0] != calib.height or cropped.shape[1] != calib.width:
        raise ValueError(
            f"{name} image {img.shape} cannot be cropped at ({calib.crop_x}, {calib.crop_y}) "
            f"to {calib.width}x{calib.height}"
        )
    return np.ascontiguousarray(cropped)


def load_shared_calibration(explicit: str) -> Any:
    """Import the starter loader so rerender applies the same pose, intrinsics, and crop."""
    path = Path(explicit).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Camera calibration file not found: {path}")
    src = path.parents[1] / "startcode-lerobot" / "src"
    if not (src / "starter" / "envs" / "calibration.py").is_file():
        raise FileNotFoundError(
            f"{path} is not inside lerobot-rl-stu (expected startcode-lerobot/src next to calibration/)."
        )
    src_text = str(src)
    if src_text not in sys.path:
        sys.path.insert(0, src_text)
    from starter.envs.calibration import apply_camera_calibration, load_calibration

    loaded = load_calibration(path)
    return loaded, apply_camera_calibration


def viewer_from_calibration(calib: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """World-frame eye and look-at. The robot base is at z = 0.01 with identity rotation."""
    forward = _camera_forward(calib.quaternion_wxyz, calib.isaac_convention)
    eye = (calib.position_m[0], calib.position_m[1], calib.position_m[2] + 0.01)
    look = tuple(eye[i] + 0.4 * forward[i] for i in range(3))
    return eye, look  # type: ignore[return-value]


def _camera_forward(quaternion_wxyz: tuple[float, float, float, float], convention: str) -> tuple[float, float, float]:
    w, x, y, z = quaternion_wxyz
    # Columns are the camera axes expressed in the parent frame.
    z_axis = (
        2.0 * (x * z + y * w),
        2.0 * (y * z - x * w),
        1.0 - 2.0 * (x * x + y * y),
    )
    x_axis = (
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + z * w),
        2.0 * (x * z - y * w),
    )
    axis = {"opengl": tuple(-v for v in z_axis), "ros": z_axis, "world": x_axis}[convention]
    norm = math.sqrt(sum(v * v for v in axis))
    return tuple(v / norm for v in axis)  # type: ignore[return-value]


def open_video_writer(path: str, fps: float):
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1)


def main() -> None:
    if multiprocessing.get_start_method() != "spawn":
        multiprocessing.set_start_method("spawn", force=True)

    from isaaclab.app import AppLauncher

    parser = build_arg_parser()
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()

    app_launcher = AppLauncher(vars(args_cli))
    simulation_app = app_launcher.app

    _src = Path("/leisaac/source/leisaac")
    if _src.is_dir():
        sys.path.insert(0, str(_src))
        for _name in list(sys.modules):
            if _name == "leisaac" or _name.startswith("leisaac."):
                del sys.modules[_name]

    import gymnasium as gym
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sim import SimulationContext
    from isaaclab.utils.datasets import HDF5DatasetFileHandler
    from isaaclab_tasks.utils import parse_env_cfg

    import leisaac  # noqa: F401
    from leisaac.utils.env_utils import dynamic_reset_gripper_effort_limit_sim, get_task_type
    from leisaac.utils import so101_real

    if not os.path.exists(args_cli.dataset_file):
        raise FileNotFoundError(f"Dataset file not found: {args_cli.dataset_file}")
    if args_cli.output_hdf5 and args_cli.mode != "state":
        raise ValueError("--output_hdf5 requires --mode state")

    handler = HDF5DatasetFileHandler()
    handler.open(args_cli.dataset_file)
    episode_names = list(handler.get_episode_names())
    if not episode_names:
        print(f"[ReplayStates] No episodes found in {args_cli.dataset_file}", flush=True)
        simulation_app.close()
        return

    if args_cli.select_episodes:
        indices = [i for i in args_cli.select_episodes if 0 <= i < len(episode_names)]
    else:
        indices = list(range(len(episode_names)))

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    task_type = get_task_type(args_cli.task)
    env_cfg.use_teleop_device(task_type)
    if hasattr(env_cfg, "skip_layout_reset"):
        env_cfg.skip_layout_reset = True
    if not args_cli.enable_dr:
        disable_all_dr(env_cfg)
    env_cfg.recorders = {}
    env_cfg.terminations = {}

    if getattr(env_cfg.scene, "front", None) is None:
        raise RuntimeError(f"{args_cli.task} has no front camera")
    wrist_cfg = getattr(env_cfg.scene, "wrist", None)
    front_calib = wrist_calib = None
    if args_cli.calibration:
        calibration, apply_camera_calibration = load_shared_calibration(args_cli.calibration)
        front_calib, wrist_calib = calibration.front, calibration.wrist
        if front_calib is not None:
            apply_camera_calibration(env_cfg.scene.front, front_calib)
        if wrist_cfg is not None and wrist_calib is not None:
            apply_camera_calibration(wrist_cfg, wrist_calib)
    if args_cli.video_file or args_cli.output_hdf5:
        env_cfg.scene.front.update_period = 0.0
        if wrist_cfg is not None:
            wrist_cfg.update_period = 0.0
    if front_calib is not None:
        env_cfg.viewer.eye, env_cfg.viewer.lookat = viewer_from_calibration(front_calib)

    env: ManagerBasedRLEnv = gym.make(args_cli.task, cfg=env_cfg).unwrapped
    env.reset()
    if "PickPlaceMulti" in str(args_cli.task):
        SimulationContext.instance().set_camera_view(eye=env_cfg.viewer.eye, target=env_cfg.viewer.lookat)

    env_ids = torch.tensor([0], dtype=torch.long, device=env.device)
    video_fps = args_cli.step_hz if args_cli.step_hz > 0 else 30.0
    offline = bool(args_cli.video_file or args_cli.output_hdf5)
    limiter = None if offline else (RateLimiter(args_cli.step_hz) if args_cli.step_hz > 0 else None)
    video = open_video_writer(args_cli.video_file, video_fps) if args_cli.video_file else None
    calib_by_camera = {"front": front_calib, "wrist": wrist_calib}
    writer = None
    if args_cli.output_hdf5:
        cameras = tuple(name for name in ("front", "wrist") if name in env.scene.sensors)
        joint_conversion = None
        if not args_cli.keep_sim_joints:
            joint_names = tuple(env.scene["robot"].joint_names)
            if joint_names != so101_real.JOINT_NAMES:
                raise ValueError(f"robot joint order {joint_names} != {so101_real.JOINT_NAMES}")
            info = {
                "arm": "LeRobot RANGE_M100_100 of tick = mid + (q_urdf_deg - bias_deg) * 4095 / 360",
                "bias_deg": dict(so101_real.JOINT_BIAS_DEG),
                "motor_range_ticks": {k: list(v) for k, v in so101_real.MOTOR_RANGE_TICKS.items()},
                "gripper_sim_deg": [math.degrees(so101_real.GRIPPER_SIM_CLOSED_RAD), math.degrees(so101_real.GRIPPER_SIM_OPEN_RAD)],
                "gripper_real_percent": [so101_real.GRIPPER_REAL_CLOSED_PERCENT, so101_real.GRIPPER_REAL_OPEN_PERCENT],
            }
            joint_conversion = (so101_real.sim_to_real, info)
            print(f"[ReplayStates] output joints in real LeRobot units: {info}", flush=True)
        writer = RerenderedHDF5Writer(args_cli.dataset_file, args_cli.output_hdf5, cameras, joint_conversion)
    print(
        f"[ReplayStates] task={args_cli.task}  mode={args_cli.mode}  dr={'on' if args_cli.enable_dr else 'off'}  "
        f"episodes={len(indices)}/{len(episode_names)}  hz={args_cli.step_hz}  "
        f"calibration={args_cli.calibration or 'task cameras'}  "
        f"front={env_cfg.scene.front.width}x{env_cfg.scene.front.height} "
        f"({type(env_cfg.scene.front.spawn).__name__})",
        flush=True,
    )

    with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
        while simulation_app.is_running() and not simulation_app.is_exiting():
            for ep_idx in indices:
                if not simulation_app.is_running() or simulation_app.is_exiting():
                    break
                ep_name = episode_names[ep_idx]
                ep = load_episode_motion(args_cli.dataset_file, ep_name)
                if ep is None:
                    continue
                if args_cli.skip_failed and ep.success is False:
                    print(f"[ReplayStates] skip {ep_name} (success=False)", flush=True)
                    continue

                init_state = ep.get_initial_state()
                if init_state is None:
                    print(f"[ReplayStates] skip {ep_name} (missing initial_state)", flush=True)
                    continue
                env.reset_to(
                    pin_table(env, as_batched_state(init_state, first_only=True, device=env.device)),
                    env_ids,
                    seed=int(ep.seed) if ep.seed is not None else None,
                    is_relative=True,
                )
                if limiter is not None:
                    limiter.reset()

                if args_cli.mode == "state":
                    n_frames = state_num_frames(ep)
                    if n_frames == 0:
                        print(f"[ReplayStates] skip {ep_name} (missing states)", flush=True)
                        continue
                    n_obs = writer.num_frames(ep_name) if writer is not None else 0
                    if writer is not None and n_frames < n_obs - 1:
                        print(f"[ReplayStates] skip {ep_name} ({n_frames} states < {n_obs} actions - 1)", flush=True)
                        continue
                    print(f"[ReplayStates] {ep_name} (index={ep_idx}, frames={n_frames}, mode=state)", flush=True)
                    # Render index 0 is initial_state and index i is states[i-1]. Policy observations
                    # are recorded before each action, so HDF5 frame t uses render index t, while the
                    # video shows the post-step states (render index >= 1).
                    if writer is not None:
                        writer.begin(ep_name)
                        first = 0
                        last = n_frames if video is not None else n_obs - 1
                    else:
                        first, last = 1, n_frames
                    for render_i in range(first, last + 1):
                        if not simulation_app.is_running() or simulation_app.is_exiting():
                            break
                        state_t = init_state if render_i == 0 else ep.get_state(render_i - 1)
                        if state_t is None:
                            break
                        env.scene.reset_to(
                            pin_table(env, as_batched_state(state_t, first_only=render_i == 0, device=env.device)),
                            env_ids,
                            is_relative=True,
                        )
                        env.sim.forward()
                        # RTX accumulates across frames; the jump to initial_state leaves ghosts unless re-rendered.
                        for _ in range(FIRST_FRAME_RENDERS if render_i == first else 1):
                            env.sim.render()
                        env.scene.update(dt=env.step_dt)
                        if writer is not None and render_i < n_obs:
                            writer.write(
                                render_i,
                                {name: camera_rgb(env, name, calib_by_camera[name]) for name in writer.cameras},
                            )
                        if render_i == 0:
                            continue
                        step_i = render_i - 1
                        if video is not None:
                            video.append_data(camera_rgb(env, "front", front_calib))
                        if offline and step_i % 100 == 0:
                            print(f"[ReplayStates] {ep_name} frame {step_i}/{n_frames}", flush=True)
                        if limiter is not None:
                            limiter.sleep(env)
                    if writer is not None:
                        if writer.frames_written == n_obs:
                            writer.finish()
                        else:
                            print(f"[ReplayStates] drop {ep_name} from {writer.path} (incomplete)", flush=True)
                            writer.discard()
                else:
                    actions_all = ep.data.get("actions")
                    n_steps = int(actions_all.shape[0]) if actions_all is not None else 0
                    print(f"[ReplayStates] {ep_name} (index={ep_idx}, steps={n_steps}, mode=action)", flush=True)
                    for step_i in range(n_steps):
                        if not simulation_app.is_running() or simulation_app.is_exiting():
                            break
                        act = ep.get_action(step_i)
                        if act is None:
                            break
                        if act.ndim == 1:
                            act = act.unsqueeze(0)
                        dynamic_reset_gripper_effort_limit_sim(env, task_type)
                        env.step(act)
                        if limiter is not None:
                            limiter.sleep(env)

                if args_cli.pause_between > 0:
                    end_t = time.time() + args_cli.pause_between
                    while time.time() < end_t and simulation_app.is_running():
                        time.sleep(0.02)
                        env.sim.render()

            if offline or not args_cli.loop:
                break

    if video is not None:
        video.close()
        print(f"[ReplayStates] wrote {args_cli.video_file}", flush=True)
    if writer is not None:
        writer.close()
        print(f"[ReplayStates] wrote {writer.num_written} episodes to {args_cli.output_hdf5}", flush=True)
    env.close()
    handler.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
