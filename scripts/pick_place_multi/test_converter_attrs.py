#!/usr/bin/env python3
"""Unit test: isaaclab2lerobot reads per-episode ``task`` and infers image shapes from HDF5."""

from __future__ import annotations

import importlib
import sys
import tempfile
import types
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "convert"))


def _write_fake_demo(path: Path, task: str, shape: tuple[int, int, int] = (640, 640, 3)) -> None:
    h, w, c = shape
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        demo = data.create_group("demo_0")
        demo.attrs["success"] = True
        demo.attrs["task"] = task
        demo.attrs["layout_id"] = 17
        demo.attrs["target_slot"] = 0
        n = 4
        demo.create_dataset("actions", data=np.zeros((n, 6), dtype=np.float32))
        obs = demo.create_group("obs")
        obs.create_dataset("joint_pos", data=np.zeros((n, 6), dtype=np.float32))
        obs.create_dataset("front", data=np.zeros((n, h, w, c), dtype=np.uint8))
        obs.create_dataset("wrist", data=np.zeros((n, h, w, c), dtype=np.uint8))


def _load_converter():
    # Stub lerobot when running on host Python outside the lerobot env.
    if "lerobot" not in sys.modules:
        lerobot = types.ModuleType("lerobot")
        datasets = types.ModuleType("lerobot.datasets")
        ld = types.ModuleType("lerobot.datasets.lerobot_dataset")
        ld.LeRobotDataset = object
        sys.modules["lerobot"] = lerobot
        sys.modules["lerobot.datasets"] = datasets
        sys.modules["lerobot.datasets.lerobot_dataset"] = ld
    return importlib.import_module("isaaclab2lerobot")


def main() -> None:
    conv = _load_converter()
    task = "Pick up the coral orange cube and place it in the target zone."
    with tempfile.TemporaryDirectory() as tmp:
        hdf5 = Path(tmp) / "ppm.hdf5"
        _write_fake_demo(hdf5, task, shape=(640, 640, 3))
        with h5py.File(hdf5, "r") as f:
            demo = f["data"]["demo_0"]
            episode_task = demo.attrs.get("task", "DEFAULT")
            if isinstance(episode_task, bytes):
                episode_task = episode_task.decode("utf-8")
            assert str(episode_task) == task, episode_task
            assert int(demo.attrs["layout_id"]) == 17
            assert int(demo.attrs["target_slot"]) == 0

        shapes = conv.infer_image_shapes([str(hdf5)], "so101_follower")
        assert shapes == {
            "observation.images.front": (640, 640, 3),
            "observation.images.wrist": (640, 640, 3),
        }, shapes
        feats = conv.build_features("so101_follower", fps=30, image_shapes=shapes)
        for key in ("observation.images.front", "observation.images.wrist"):
            assert feats[key]["shape"] == [640, 640, 3], feats[key]
            assert feats[key]["video_info"]["video.height"] == 640
            assert feats[key]["video_info"]["video.width"] == 640
            assert feats[key]["video_info"]["video.fps"] == 30.0
    print("TEST_CONVERTER_ATTRS_OK")


if __name__ == "__main__":
    main()
