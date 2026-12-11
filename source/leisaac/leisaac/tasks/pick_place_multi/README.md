# PickPlaceMulti-Cube (`LeIsaac-SO101-PickPlaceMulti-Cube-v0`)

Desktop pick-and-place task on the SO-101 arm. Four Duplo 2×2 assemblies sit on
the table; the policy must grasp the target yellow stacked cube and place it
inside the 10×10 cm red-outlined target zone.

## Coordinate frame

Robot-base frame: origin at the SO-101 `base` link, **+z up**. At
`shoulder_pan = 0` the arm hangs along **−y**, and that direction is into the
table. The table edge follows the rear edge of the base (max y) and runs
along **x**; **+x** is front-camera image left. The base is raised on a
spacer: its lowest support face (base-frame z = 0.03008 m) is 40.08 mm above
the table top, so the table top is at base-frame z = −0.01 m, as in every
recorded teleop demo. All layout JSON coordinates use this frame.

The nominal front camera pose comes from `assets/cameras/correction_camera_raised.json`:
`correction_camera_updated.json` (calibrated with the base on the desk)
re-expressed for the raised base, with the desk-fixed camera unchanged.
`front_camera.py` inverts the calibration matrix and maps the official URDF
`base_link` into the USD `Robot/base`, including the offset between their origins.
Camera pose randomization, when enabled, is applied around this nominal pose.

The wrist camera is a direct child of the fixed claw (`Robot/gripper`, the USD
link corresponding to URDF `gripper_link`), not `Robot/jaw` or the tool frame.
Its local pose is `T_gripper_from_wristcam_m` in `assets/cameras/handeye.json`,
which maps OpenCV optical points into the fixed link. Translation is already
in metres, and IsaacLab converts only the camera axes through `convention="ros"`.
The fit assumed a `wrist_roll` zero offset of 0, but the real offset is −90°
(`JOINT_BIAS_DEG` in `leisaac/utils/so101_real.py`). The configured pose is therefore
`Rz(+90°) · T_gripper_from_wristcam_m` about `gripper_link` +Z, which matches the real
claw silhouettes. The correction is derived from the bias, so changing one updates both.
The camera renders a rectified pinhole view (`fx = fy = 530`, `cx = 320`,
`cy = 240` pixels, near clip 5 mm). Rectify real wrist frames to this same
matrix before comparing or using them with models trained on the simulated view.

## Task specification

| Property | Value |
|---|---|
| Gym ID | `LeIsaac-SO101-PickPlaceMulti-Cube-v0` |
| Control frequency | **30 Hz** (`sim.dt = 1/120`, `decimation = 4`) |
| Episode length | 30 s (900 steps; configurable by wrapper/training script) |
| Cameras | `front`: 1280×720 fisheye RGB; `wrist`: 640×480 rectified RGB |
| Public reward | Sparse terminal reward (`1.0` on success step, `0.0` otherwise) |
| Privileged observations | `state` / `state_real` groups remain enabled for RL reward shaping |

### Objects

See `object_set.py`. Generated USD assets live in `assets/objects/duplo/`:

| slot | name | role | bricks |
|---|---|---|---|
| 0 | `yellow_cube` | target | 2 stacked |
| 1 | `blue_step` | distractor | 2 offset |
| 2 | `green_bridge` | distractor | 3 |
| 3 | `black_diag` | distractor | 2 diagonal |

To regenerate USD assets after modifying `object_set.py`:

```bash
python scripts/pick_place_multi/build_duplo_assets.py
```

### Success condition

Defined in `source/leisaac/leisaac/tasks/pick_place_multi_cube/success.py`.
All four conditions must hold continuously for 10 control steps (~0.33 s):

1. Every projected 3D corner of `yellow_cube` lies inside the 10×10 cm target zone.
2. The jaw point is more than 3 cm above the cube's highest point.
3. At least one face of the cube lies flat on the table (all four corners within 1 cm of the table top).
4. The gripper is released (`gripper` joint > 0.55 rad).

## Layouts (`layouts/cube_layouts_60.json`)

| `layout_id` | Split | Usage |
|---|---|---|
| 0–49 | `train` | Behavior cloning demonstrations and RL training resets |
| 50–59 | `eval` | Held-out evaluation layouts (do not collect training data on these) |

- Default reset draws uniformly from the first `layout_limit` layouts (default `50`, i.e., `0–49`).
- Setting `cfg.layout_id = k` pins subsequent resets to layout `k` (e.g., for evaluation or targeted data collection).

## Teleoperation, replay, and conversion

```bash
# Teleoperation with SO-101 leader
python scripts/environments/teleoperation/teleop_se3_agent.py \
    --task LeIsaac-SO101-PickPlaceMulti-Cube-v0 --teleop_device so101leader \
    --num_envs 1 --record --step_hz 30 --dataset_file ./datasets/ppm_cube.hdf5

# Keyboard teleoperation
python scripts/environments/teleoperation/teleop_se3_agent.py \
    --task LeIsaac-SO101-PickPlaceMulti-Cube-v0 --teleop_device keyboard \
    --num_envs 1 --step_hz 30

# State replay / re-rendering
python scripts/pick_place_multi/replay_states.py \
    --task LeIsaac-SO101-PickPlaceMulti-Cube-v0 \
    --dataset_file ./datasets/ppm_cube.hdf5 --step_hz 30

# Convert recorded HDF5 demos to LeRobot dataset format
python scripts/convert/isaaclab2lerobot.py \
    --hdf5 ./datasets/ppm_cube.hdf5 --repo-id local/so101_pick_place_cube --fps 30
```

State replay restores the recorded table and object poses. It does not apply
the new table height to older recordings.

## Joint conversion

Do not call `leisaac.utils.robot_utils.convert_leisaac_action_to_lerobot` or
`convert_lerobot_action_to_leisaac`. They only rescale USD joint limits into
LeRobot `[-100, 100]` / `[0, 100]` and omit the joint bias and the real servo
ranges. `scripts/evaluation/policy_inference.py` and `service_policy_clients.py`
still call them; do not use that entry for a policy trained in real units.

Use `leisaac.utils.so101_real.sim_to_real` to map sim radians to LeRobot
readings, and `real_to_sim` for the inverse. On the real robot, read and write
LeRobot `use_degrees=False` values directly and do not call either pair.

## Domain randomisation

`dr_level ∈ {none, basic, full}` (default `basic`), with per-feature overrides
`randomize_camera_mount`, `randomize_camera`, `randomize_light`, and
`randomize_color` on `PickPlaceMultiCubeEnvCfg`.
