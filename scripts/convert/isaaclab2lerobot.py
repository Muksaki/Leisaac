import copy
import os
import h5py
import numpy as np

from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset
"""
NOTE: Please use the environment of lerobot.

Because lerobot is rapidly developing, we don't guarantee the compatibility for the latest version of lerobot.
Currently, the commit we used is https://github.com/huggingface/lerobot/commit/26cb4614c961e6da04e4b83b6178331f4150650d
"""

def _video_feature_template() -> dict:
    """Video feature template; height/width/channels/fps are filled from HDF5 by ``build_features``."""
    return {
        "dtype": "video",
        "shape": None,
        "names": ["height", "width", "channels"],
        "video_info": {
            "video.height": None,
            "video.width": None,
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": None,
            "video.channels": None,
            "has_audio": False,
        },
    }


# Feature templates (image dimensions are populated from HDF5 in build_features)
SINGLE_ARM_FEATURES = {
    "action": {
        "dtype": "float32",
        "shape": (6,),
        "names": [
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        ]
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (6,),
        "names": [
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        ]

    },
    "observation.images.front": _video_feature_template(),
    "observation.images.wrist": _video_feature_template(),
}

# Feature template for bi-arm so101_follower
BI_ARM_FEATURES = {
    "action": {
        "dtype": "float32",
        "shape": (12,),
        "names": [
            "left_shoulder_pan.pos",
            "left_shoulder_lift.pos",
            "left_elbow_flex.pos",
            "left_wrist_flex.pos",
            "left_wrist_roll.pos",
            "left_gripper.pos",
            "right_shoulder_pan.pos",
            "right_shoulder_lift.pos",
            "right_elbow_flex.pos",
            "right_wrist_flex.pos",
            "right_wrist_roll.pos",
            "right_gripper.pos",
        ]
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (12,),
        "names": [
            "left_shoulder_pan.pos",
            "left_shoulder_lift.pos",
            "left_elbow_flex.pos",
            "left_wrist_flex.pos",
            "left_wrist_roll.pos",
            "left_gripper.pos",
            "right_shoulder_pan.pos",
            "right_shoulder_lift.pos",
            "right_elbow_flex.pos",
            "right_wrist_flex.pos",
            "right_wrist_roll.pos",
            "right_gripper.pos",
        ]

    },
    "observation.images.left": _video_feature_template(),
    "observation.images.top": _video_feature_template(),
    "observation.images.right": _video_feature_template(),
}

# preprocess actions and joint pos
ISAACLAB_JOINT_POS_LIMIT_RANGE = [
    (-110.0, 110.0),
    (-100.0, 100.0),
    (-100.0, 90.0),
    (-95.0, 95.0),
    (-160.0, 160.0),
    (-10, 100.0),
]
LEROBOT_JOINT_POS_LIMIT_RANGE = [
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (0, 100),
]


def preprocess_joint_pos(joint_pos: np.ndarray) -> np.ndarray:
    joint_pos = joint_pos / np.pi * 180
    for i in range(6):
        isaaclab_min, isaaclab_max = ISAACLAB_JOINT_POS_LIMIT_RANGE[i]
        lerobot_min, lerobot_max = LEROBOT_JOINT_POS_LIMIT_RANGE[i]
        joint_pos[:, i] = (joint_pos[:, i] - isaaclab_min) / (isaaclab_max - isaaclab_min) * (lerobot_max - lerobot_min) + lerobot_min
    return joint_pos


def process_single_arm_data(
    dataset: LeRobotDataset, task: str, demo_group: h5py.Group, demo_name: str, allow_sim_units: bool = False
) -> bool:
    try:
        actions = np.array(demo_group['actions'])
        joint_pos = np.array(demo_group['obs/joint_pos'])
        front_images = np.array(demo_group['obs/front'])
        wrist_images = np.array(demo_group['obs/wrist'])
    except KeyError:
        print(f'Demo {demo_name} is not valid, skip it')
        return False

    if actions.shape[0] < 10:
        print(f'Demo {demo_name} has less than 10 frames, skip it')
        return False

    # replay_states.py --output_hdf5 already writes real LeRobot readings (zero offsets, servo ranges, gripper percent).
    if demo_group.attrs.get('joint_units') != 'lerobot_real':
        if not allow_sim_units:
            raise ValueError(
                f'{demo_name}: joints are sim radians. Run scripts/pick_place_multi/replay_states.py --output_hdf5 '
                'first to get real LeRobot readings, or pass --allow-sim-units for the approximate USD-limit map.'
            )
        actions = preprocess_joint_pos(actions)
        joint_pos = preprocess_joint_pos(joint_pos)

    assert actions.shape[0] == joint_pos.shape[0] == front_images.shape[0] == wrist_images.shape[0]
    total_state_frames = actions.shape[0]
    # skip the first 5 frames
    for frame_index in tqdm(range(5, total_state_frames), desc='Processing each frame'):
        frame = {
            "action": actions[frame_index],
            "observation.state": joint_pos[frame_index],
            "observation.images.front": front_images[frame_index],
            "observation.images.wrist": wrist_images[frame_index],
        }
        dataset.add_frame(frame=frame, task=task)

    return True


def process_bi_arm_data(dataset: LeRobotDataset, task: str, demo_group: h5py.Group, demo_name: str) -> bool:
    try:
        actions = np.array(demo_group['actions'])
        left_joint_pos = np.array(demo_group['obs/left_joint_pos'])
        right_joint_pos = np.array(demo_group['obs/right_joint_pos'])
        left_images = np.array(demo_group['obs/left'])
        right_images = np.array(demo_group['obs/right'])
        top_images = np.array(demo_group['obs/top'])
    except KeyError:
        print(f'Demo {demo_name} is not valid, skip it')
        return False

    if actions.shape[0] < 10:
        print(f'Demo {demo_name} has less than 10 frames, skip it')
        return False

    # preprocess actions and joint pos
    actions = preprocess_joint_pos(actions)
    left_joint_pos = preprocess_joint_pos(left_joint_pos)
    right_joint_pos = preprocess_joint_pos(right_joint_pos)

    assert actions.shape[0] == left_joint_pos.shape[0] == right_joint_pos.shape[0] == left_images.shape[0] == right_images.shape[0] == top_images.shape[0]
    total_state_frames = actions.shape[0]
    # skip the first 5 frames
    for frame_index in tqdm(range(5, total_state_frames), desc='Processing each frame'):
        frame = {
            "action": actions[frame_index],
            "observation.state": np.concatenate([left_joint_pos[frame_index], right_joint_pos[frame_index]]),
            "observation.images.left": left_images[frame_index],
            "observation.images.top": top_images[frame_index],
            "observation.images.right": right_images[frame_index],
        }
        dataset.add_frame(frame=frame, task=task)

    return True


def _image_obs_keys(robot_type: str) -> dict[str, str]:
    if robot_type == "so101_follower":
        return {
            "observation.images.front": "obs/front",
            "observation.images.wrist": "obs/wrist",
        }
    if robot_type == "bi_so101_follower":
        return {
            "observation.images.left": "obs/left",
            "observation.images.top": "obs/top",
            "observation.images.right": "obs/right",
        }
    raise ValueError(f"Unsupported robot_type: {robot_type!r}")


def infer_image_shapes(hdf5_files: list[str], robot_type: str) -> dict[str, tuple[int, int, int]]:
    """Inspect the first valid demo across ``hdf5_files`` and return {feature_key: (H, W, C)}."""
    key_map = _image_obs_keys(robot_type)
    shapes: dict[str, tuple[int, int, int]] = {}
    for hdf5_file in hdf5_files:
        with h5py.File(hdf5_file, "r") as f:
            if "data" not in f:
                continue
            for demo_name in f["data"].keys():
                demo_group = f["data"][demo_name]
                if "success" in demo_group.attrs and not demo_group.attrs["success"]:
                    continue
                for feat_key, obs_key in key_map.items():
                    if feat_key in shapes or obs_key not in demo_group:
                        continue
                    ds_shape = demo_group[obs_key].shape
                    if len(ds_shape) == 4:
                        shapes[feat_key] = (int(ds_shape[1]), int(ds_shape[2]), int(ds_shape[3]))
                if len(shapes) == len(key_map):
                    return shapes
    return shapes


def build_features(
    robot_type: str,
    fps: int,
    image_shapes: dict[str, tuple[int, int, int]],
) -> dict:
    """Build LeRobot feature dict with image sizes matched to the actual HDF5 frames."""
    base = SINGLE_ARM_FEATURES if robot_type == "so101_follower" else BI_ARM_FEATURES
    features = copy.deepcopy(base)
    for feat_key, spec in features.items():
        if spec.get("dtype") != "video":
            continue
        if feat_key not in image_shapes:
            raise ValueError(f"Could not infer image shape for {feat_key!r} from HDF5 files")
        h, w, c = image_shapes[feat_key]
        spec["shape"] = [h, w, c]
        spec["video_info"]["video.height"] = h
        spec["video_info"]["video.width"] = w
        spec["video_info"]["video.channels"] = c
        spec["video_info"]["video.fps"] = float(fps)
    return features


def convert_isaaclab_to_lerobot():
    """Convert Isaac Lab HDF5 demos to a LeRobot dataset.

    Per-episode ``task`` is read from hdf5 attrs when present (PickPlaceMulti
    writes a natural-language instruction). A global default is used otherwise.
    Image feature shapes are inferred directly from the HDF5 files.
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="local/so101_pick_place_multi")
    parser.add_argument("--robot-type", default="so101_follower", choices=["so101_follower", "bi_so101_follower"])
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--hdf5", nargs="+", default=["./datasets/dataset.hdf5"])
    parser.add_argument("--task", default="Pick up the coral orange cube and place it in the target zone.")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument(
        "--allow-sim-units",
        action="store_true",
        help="Accept single-arm demos still in sim radians and map them with the USD-limit approximation.",
    )
    args, _unknown = parser.parse_known_args()

    repo_id = args.repo_id
    robot_type = args.robot_type
    fps = args.fps
    hdf5_files = args.hdf5
    task = args.task
    push_to_hub = args.push_to_hub

    """parameters check"""
    assert robot_type in ['so101_follower', 'bi_so101_follower'], 'robot_type must be so101_follower or bi_so101_follower'

    image_shapes = infer_image_shapes(hdf5_files, robot_type)
    features = build_features(robot_type, fps=fps, image_shapes=image_shapes)
    print(f"Inferred image shapes: {image_shapes}")

    """convert to LeRobotDataset"""
    now_episode_index = 0
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        features=features,
    )

    for hdf5_id, hdf5_file in enumerate(hdf5_files):
        print(f'[{hdf5_id+1}/{len(hdf5_files)}] Processing hdf5 file: {hdf5_file}')
        with h5py.File(hdf5_file, 'r') as f:
            demo_names = list(f['data'].keys())
            print(f'Found {len(demo_names)} demos: {demo_names}')

            for demo_name in tqdm(demo_names, desc='Processing each demo'):
                demo_group = f['data'][demo_name]
                if "success" in demo_group.attrs and not demo_group.attrs["success"]:
                    print(f'Demo {demo_name} is not successful, skip it')
                    continue

                episode_task = demo_group.attrs.get("task", task)
                if isinstance(episode_task, bytes):
                    episode_task = episode_task.decode("utf-8")
                if robot_type == 'so101_follower':
                    valid = process_single_arm_data(
                        dataset, str(episode_task), demo_group, demo_name, args.allow_sim_units
                    )
                elif robot_type == 'bi_so101_follower':
                    valid = process_bi_arm_data(dataset, str(episode_task), demo_group, demo_name)

                if valid:
                    now_episode_index += 1
                    dataset.save_episode()
                    print(f'Saving episode {now_episode_index} successfully')

    if push_to_hub:
        dataset.push_to_hub()


if __name__ == '__main__':
    convert_isaaclab_to_lerobot()
