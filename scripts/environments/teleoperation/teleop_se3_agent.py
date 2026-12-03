# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run a leisaac teleoperation with leisaac manipulation environments."""

"""Launch Isaac Sim Simulator first."""
import multiprocessing
if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)
import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="leisaac teleoperation for leisaac environments.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--teleop_device", type=str, default="keyboard", choices=['keyboard', 'so101leader', 'bi-so101leader'], help="Device for interacting with environment")
parser.add_argument("--port", type=str, default='/dev/ttyACM0', help="Port for the teleop device:so101leader, default is /dev/ttyACM0")
parser.add_argument("--leader_id", type=str, default="", help="SO101 leader calibration id. Loads .cache/<id>.json, e.g. so101_leader.")
parser.add_argument("--leader_remote", type=str, default="", help="Listen address for a remote leader bridge, e.g. 0.0.0.0:8765. The arm is not opened on this machine.")
parser.add_argument("--left_arm_port", type=str, default='/dev/ttyACM0', help="Port for the left teleop device:bi-so101leader, default is /dev/ttyACM0")
parser.add_argument("--right_arm_port", type=str, default='/dev/ttyACM1', help="Port for the right teleop device:bi-so101leader, default is /dev/ttyACM1")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed for the environment.")
parser.add_argument("--sensitivity", type=float, default=1.0, help="Sensitivity factor.")

# recorder_parameter
parser.add_argument("--record", action="store_true", default=False, help="whether to enable record function")
parser.add_argument("--step_hz", type=int, default=60, help="Environment stepping rate in Hz.")
parser.add_argument("--dataset_file", type=str, default="./datasets/dataset.hdf5", help="File path to export recorded demos.")
parser.add_argument("--num_demos", type=int, default=0, help="Number of demonstrations to record. Set to 0 for infinite.")
parser.add_argument("--layout_id", type=int, default=None, help="PickPlaceMulti: pin every reset to this layout of the task's layout file.")

parser.add_argument("--recalibrate", action="store_true", default=False, help="recalibrate SO101-Leader or Bi-SO101Leader")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()
app_launcher_args = vars(args_cli).copy()
app_launcher_args.pop("leader_id", None)
app_launcher_args.pop("leader_remote", None)
if args_cli.task and "PickPlaceMulti" in str(args_cli.task) and "--step_hz" not in sys.argv:
    args_cli.step_hz = 30

# launch omniverse app
app_launcher = AppLauncher(app_launcher_args)
simulation_app = app_launcher.app

import os
import time
from pathlib import Path

_src = Path("/leisaac/source/leisaac")
if _src.is_dir():
    sys.path.insert(0, str(_src))
    for _name in list(sys.modules):
        if _name == "leisaac" or _name.startswith("leisaac."):
            del sys.modules[_name]

import torch
import gymnasium as gym

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.datasets import EpisodeData

from leisaac.enhance.managers import StreamingRecorderManager
from leisaac.utils.env_utils import dynamic_reset_gripper_effort_limit_sim


def _drop_open_episode(env) -> None:
    """Forget the episode buffer and any partial demo already flushed to disk."""
    recorder = env.recorder_manager
    handler = getattr(recorder, "_dataset_file_handler", None)
    discard = getattr(handler, "discard_unfinished_demo", None)
    if discard is not None:
        discard()
    for env_id in range(env.num_envs):
        recorder._episodes[env_id] = EpisodeData()
        recorder._env_steps_record[env_id] = 0


def _success_just_fired(env) -> bool:
    terms = env.termination_manager
    if "success" not in terms.active_terms:
        return False
    return bool(terms.get_term("success").any().item())


class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        """
        Args:
            hz (int): frequency to enforce
        """
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        """Attempt to sleep at the specified rate in hz."""
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration

        # detect time jumping forwards (e.g. loop is too slow)
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def main():
    """Running lerobot teleoperation with leisaac manipulation environment."""

    # get directory path and file name (without extension) from cli arguments
    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]
    # create directory if it does not exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_teleop_device(args_cli.teleop_device)
    if args_cli.layout_id is not None and hasattr(env_cfg, "layout_id"):
        env_cfg.layout_id = args_cli.layout_id
    env_cfg.seed = args_cli.seed if args_cli.seed is not None else int(time.time())
    task_name = args_cli.task

    # precheck task and teleop device
    if "BiArm" in task_name:
        assert args_cli.teleop_device == "bi-so101leader", "only support bi-so101leader for bi-arm task"

    # Keep the task's own success term. Timeout and drops do not end an episode:
    # only that success term saves the trajectory and resets.
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    if hasattr(env_cfg.terminations, "object_dropped"):
        env_cfg.terminations.object_dropped = None
    if args_cli.record:
        env_cfg.recorders.dataset_export_dir_path = output_dir
        env_cfg.recorders.dataset_filename = output_file_name
    else:
        env_cfg.recorders = None

    # create environment
    env: ManagerBasedRLEnv = gym.make(task_name, cfg=env_cfg).unwrapped
    # replace the original recorder manager with the streaming recorder manager
    if args_cli.record:
        del env.recorder_manager
        env.recorder_manager = StreamingRecorderManager(env_cfg.recorders, env)
        env.recorder_manager.flush_steps = 100
        env.recorder_manager.compression = 'lzf'

    # create controller
    if args_cli.teleop_device == "keyboard":
        from leisaac.devices import Se3Keyboard

        teleop_interface = Se3Keyboard(env, sensitivity=0.25 * args_cli.sensitivity)
    elif args_cli.teleop_device == "so101leader":
        if args_cli.leader_remote:
            from leisaac.devices.lerobot.so101_leader_remote import SO101LeaderRemote

            host, port_s = args_cli.leader_remote.rsplit(":", 1)
            teleop_interface = SO101LeaderRemote(env, listen_host=host, listen_port=int(port_s))
        else:
            from leisaac.devices import SO101Leader

            calib_name = f"{args_cli.leader_id}.json" if args_cli.leader_id else "so101_leader.json"
            teleop_interface = SO101Leader(
                env, port=args_cli.port, recalibrate=args_cli.recalibrate, calibration_file_name=calib_name
            )
    elif args_cli.teleop_device == "bi-so101leader":
        from leisaac.devices import BiSO101Leader

        teleop_interface = BiSO101Leader(env, left_port=args_cli.left_arm_port, right_port=args_cli.right_arm_port, recalibrate=args_cli.recalibrate)
    else:
        raise ValueError(
            f"Invalid device interface '{args_cli.teleop_device}'. Supported: 'keyboard', 'so101leader', 'bi-so101leader'."
        )

    # R discards the open episode. Success comes from the env, not from N.
    should_reset_recording_instance = False

    def reset_recording_instance():
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True

    teleop_interface.add_callback("R", reset_recording_instance)
    print(teleop_interface)

    rate_limiter = RateLimiter(args_cli.step_hz)

    # reset environment
    env.reset()
    teleop_interface.reset()
    if "PickPlaceMulti" in str(task_name):
        from isaaclab.sim import SimulationContext

        from leisaac.tasks.pick_place_multi.pick_place_multi_env_cfg import (
            FRONT_CAMERA_EYE,
            FRONT_CAMERA_TARGET,
        )

        SimulationContext.instance().set_camera_view(eye=FRONT_CAMERA_EYE, target=FRONT_CAMERA_TARGET)

    current_recorded_demo_count = 0

    start_record_state = False

    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            dynamic_reset_gripper_effort_limit_sim(env, args_cli.teleop_device)
            actions = teleop_interface.advance()
            if should_reset_recording_instance:
                should_reset_recording_instance = False
                if args_cli.record:
                    _drop_open_episode(env)
                    print("Discarded the current episode.")
                env.reset()
                if start_record_state:
                    start_record_state = False
            elif actions is None:
                env.render()
            # apply actions
            else:
                if not start_record_state:
                    if args_cli.record:
                        print("Start Recording!!!")
                    start_record_state = True
                env.step(actions)
                if _success_just_fired(env):
                    print("Task Success!!!")
                    start_record_state = False
                    if args_cli.record and env.recorder_manager.exported_successful_episode_count > current_recorded_demo_count:
                        current_recorded_demo_count = env.recorder_manager.exported_successful_episode_count
                        print(f"Recorded {current_recorded_demo_count} successful demonstrations.")
                    if args_cli.record and args_cli.num_demos > 0 and env.recorder_manager.exported_successful_episode_count >= args_cli.num_demos:
                        print(f"All {args_cli.num_demos} demonstrations recorded. Exiting the app.")
                        break
            if rate_limiter:
                rate_limiter.sleep(env)

    # close the simulator
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    # run the main function
    main()
