# PickPlaceMulti-Cube (`LeIsaac-SO101-PickPlaceMulti-Cube-v0`)

Desktop pick-and-place task on the SO-101 arm. Four Duplo 2×2 assemblies sit on
the table; the policy must grasp the target yellow stacked cube and place it
inside the 10×10 cm red-outlined target zone.

## Coordinate frame

Robot-base frame: origin at the SO-101 `base` link, **+z up** (table top at
z = 0 in the environment frame), **+x base-link forward** (at `shoulder_pan = 0`
the arm hangs along **−y**), **+y left**. All layout JSON coordinates use this
frame.

## Task specification

| Property | Value |
|---|---|
| Gym ID | `LeIsaac-SO101-PickPlaceMulti-Cube-v0` |
| Control frequency | **30 Hz** (`sim.dt = 1/120`, `decimation = 4`) |
| Episode length | 30 s (900 steps; configurable by wrapper/training script) |
| Cameras | `front` + `wrist`, 640×640 RGB |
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

## Domain randomisation

`dr_level ∈ {none, basic, full}` (default `basic`), with per-feature overrides
`randomize_camera_mount`, `randomize_camera`, `randomize_light`, and
`randomize_color` on `PickPlaceMultiCubeEnvCfg`.
