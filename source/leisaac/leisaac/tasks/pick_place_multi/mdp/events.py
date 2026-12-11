"""Reset / startup events for PickPlaceMulti."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
import isaaclab.utils.math as math_utils

from ..layout_sampler import Layout, resample_rigid_jitter
from ..table_geom import TABLE_HALF_HEIGHT
from ..object_set import (
    NUM_OBJECTS,
    OBJECT_NAMES,
    OBJECT_SET_DUPLO_DEFAULT,
    WORKSPACE_R,
    WORKSPACE_THETA_DEG,
    ZONE_SLOTS,
    ZONE_SIZE,
    task_description,
)
from .common import (
    OBJECT_NAMES_LIST,
    PARK_Z,
    base_pose,
    object_asset,
    quat_from_yaw,
    world_from_base,
    yaw_from_quat,
)

_BANK_CACHE: dict[str, dict[str, np.ndarray]] = {}


def table_top_z(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """World-frame z of the table top surface for ``env_ids``."""
    scene = getattr(env, "scene", None)
    if scene is not None and "table" in scene.keys():
        return scene["table"].data.root_pos_w[env_ids, 2] + TABLE_HALF_HEIGHT
    return torch.zeros(env_ids.shape[0], device=env.device, dtype=torch.float32)


def _as_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    here = Path(__file__).resolve().parents[1] / "layouts" / p.name
    if here.is_file():
        return here
    return p


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    key = str(path)
    if key not in _BANK_CACHE:
        data = np.load(path, allow_pickle=False)
        _BANK_CACHE[key] = {k: data[k] for k in data.files}
    return _BANK_CACHE[key]


def _load_json_layouts(path: Path) -> list[Layout]:
    items = json.loads(path.read_text())
    if isinstance(items, dict):
        items = [items]
    return [Layout.from_json(it) for it in items]


def init_buffers(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None = None) -> None:
    """Allocate per-env PickPlaceMulti buffers. Called once at startup."""
    n = env.num_envs
    device = env.device
    cfg = env.cfg
    ns = SimpleNamespace()
    ns.active_mask = torch.zeros(n, NUM_OBJECTS, dtype=torch.bool, device=device)
    ns.target_slot = torch.zeros(n, dtype=torch.long, device=device)
    ns.zone_slot = torch.zeros(n, dtype=torch.long, device=device)
    ns.layout_id = torch.zeros(n, dtype=torch.long, device=device)
    ns.layout_mode_id = torch.zeros(n, dtype=torch.long, device=device)  # 0 sparse, 1 dense
    ns.reset_xy = torch.zeros(n, NUM_OBJECTS, 2, device=device)
    ns.success_hold = torch.zeros(n, dtype=torch.long, device=device)
    ns.p_dense = torch.full((n,), float(getattr(cfg, "p_dense", 0.5)), device=device)
    ns.dr_scale = torch.full((n,), 1.0, device=device)
    ns.num_objects_probs = torch.tensor(getattr(cfg, "num_objects_probs", (0.0, 0.0, 1.0)), device=device)
    ns.eval_cursor = torch.zeros(n, dtype=torch.long, device=device)
    ns.action_delay = torch.zeros(n, dtype=torch.long, device=device)
    ns.last_action = torch.zeros(n, 6, device=device)
    ns.task_nl = [""] * n
    ns.print_target = bool(getattr(cfg, "print_target_on_reset", True))

    layout_file = getattr(cfg, "layout_file", None)
    ns.json_layouts = _load_json_layouts(_as_path(layout_file)) if layout_file else None

    sparse_bank = getattr(cfg, "sparse_bank_path", "train_sparse.npz")
    dense_bank = getattr(cfg, "dense_bank_path", "train_dense.npz")
    ns.sparse_bank = None
    ns.dense_bank = None
    if ns.json_layouts is None:
        try:
            ns.sparse_bank = _load_npz(_as_path(sparse_bank))
        except (FileNotFoundError, OSError):
            ns.sparse_bank = None
        try:
            ns.dense_bank = _load_npz(_as_path(dense_bank))
        except (FileNotFoundError, OSError):
            ns.dense_bank = None
    env.ppm = ns


def get_target_slot(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.ppm.target_slot


def _write_object_pose(env: ManagerBasedRLEnv, slot: int, env_ids: torch.Tensor, pos_w: torch.Tensor, quat_w: torch.Tensor) -> None:
    obj: RigidObject = object_asset(env, slot)
    pose = torch.zeros(env_ids.shape[0], 7, device=env.device)
    pose[:, :3] = pos_w
    pose[:, 3:] = quat_w
    vel = torch.zeros(env_ids.shape[0], 6, device=env.device)
    obj.write_root_pose_to_sim(pose, env_ids=env_ids)
    obj.write_root_velocity_to_sim(vel, env_ids=env_ids)


def _set_disable_gravity(obj: RigidObject, env_ids: torch.Tensor, disable: bool) -> None:
    """PhysX 4.5 ``setDisableGravities`` wants a CPU tensor of length ``num_envs``."""
    view = getattr(obj, "root_physx_view", None)
    if view is None or not hasattr(view, "set_disable_gravities"):
        return
    n_all = int(obj.num_instances)
    env_ids_cpu = env_ids.detach().to("cpu").long()
    buf = getattr(obj, "_ppm_disable_g", None)
    if buf is None or buf.numel() != n_all:
        buf = torch.zeros(n_all, dtype=torch.bool)
        obj._ppm_disable_g = buf
    buf[env_ids_cpu] = bool(disable)
    flags = buf.to(dtype=torch.uint8)
    try:
        view.set_disable_gravities(flags)
    except Exception:
        try:
            view.set_disable_gravities(flags, torch.arange(n_all, dtype=torch.long))
        except Exception:
            return


def _sample_fan_xy_torch(n: int, device: torch.device) -> torch.Tensor:
    r0, r1 = WORKSPACE_R
    t0 = math.radians(WORKSPACE_THETA_DEG[0])
    t1 = math.radians(WORKSPACE_THETA_DEG[1])
    u = torch.rand(n, device=device)
    r = torch.sqrt(u * (r1 * r1 - r0 * r0) + r0 * r0)
    theta = torch.empty(n, device=device).uniform_(t0, t1)
    return torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)


def _ensure_all_on_table(xy: torch.Tensor, yaw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every slot gets a table pose. Missing bank entries are filled in the fan."""
    missing = ~torch.isfinite(xy[..., 0])
    if missing.any():
        fill = _sample_fan_xy_torch(int(missing.sum().item()), xy.device)
        xy = xy.clone()
        yaw = yaw.clone()
        xy[missing] = fill
        yaw[missing] = torch.empty(int(missing.sum().item()), device=xy.device).uniform_(0.0, 2.0 * math.pi)
    active = torch.ones(xy.shape[0], NUM_OBJECTS, dtype=torch.bool, device=xy.device)
    return xy, yaw, active


def _place_zone(env: ManagerBasedRLEnv, env_ids: torch.Tensor, zone_slot: torch.Tensor) -> None:
    zone: RigidObject = env.scene["zone"]
    base_pos, base_quat = base_pose(env)
    table = torch.tensor(ZONE_SLOTS, device=env.device, dtype=torch.float32)
    xy = table[zone_slot.long()]
    local = torch.stack([xy[:, 0], xy[:, 1], torch.zeros(env_ids.shape[0], device=env.device)], dim=-1)
    pos_w = world_from_base(base_pos[env_ids], base_quat[env_ids], local)
    pos_w[:, 2] = table_top_z(env, env_ids) + 0.0004
    pose = torch.zeros(env_ids.shape[0], 7, device=env.device)
    pose[:, :3] = pos_w
    pose[:, 3:] = base_quat[env_ids]
    vel = torch.zeros(env_ids.shape[0], 6, device=env.device)
    zone.write_root_pose_to_sim(pose, env_ids=env_ids)
    zone.write_root_velocity_to_sim(vel, env_ids=env_ids)


def _draw_from_bank(env: ManagerBasedRLEnv, env_ids: torch.Tensor, want_dense: torch.Tensor) -> None:
    ns = env.ppm
    n = env_ids.shape[0]
    device = env.device
    cfg = env.cfg
    layout_mode = getattr(cfg, "layout_mode", "mixed")

    if ns.json_layouts is not None:
        layouts = ns.json_layouts
        n_all = len(layouts)
        limit = getattr(cfg, "layout_limit", None)
        n_lay = n_all if limit is None else max(1, min(int(limit), n_all))
        sampling = getattr(cfg, "layout_sampling", "sequential")
        cursor = ns.eval_cursor[env_ids]
        if getattr(cfg, "layout_id", None) is not None:
            ids = torch.full((n,), int(cfg.layout_id) % n_all, device=device, dtype=torch.long)
        elif sampling == "random":
            ids = torch.randint(0, n_lay, (n,), device=device)
        elif sampling == "sequential":
            ids = cursor % n_lay
            ns.eval_cursor[env_ids] = cursor + 1
        else:
            raise ValueError(f"Unknown layout_sampling {sampling!r}")
        active = torch.zeros(n, NUM_OBJECTS, dtype=torch.bool, device=device)
        xy = torch.full((n, NUM_OBJECTS, 2), float("nan"), device=device)
        yaw = torch.zeros(n, NUM_OBJECTS, device=device)
        target = torch.zeros(n, dtype=torch.long, device=device)
        zone = torch.zeros(n, dtype=torch.long, device=device)
        mode_id = torch.zeros(n, dtype=torch.long, device=device)
        layout_id = ids.clone()
        for i, env_i in enumerate(env_ids.tolist()):
            lay = layouts[int(ids[i].item())]
            for s in lay.active_slots:
                active[i, s] = True
                xy[i, s, 0] = lay.object_xy[s][0]
                xy[i, s, 1] = lay.object_xy[s][1]
                yaw[i, s] = lay.object_yaw[s]
            target[i] = lay.target_slot
            zone[i] = lay.zone_slot
            mode_id[i] = 0 if lay.mode == "sparse" else 1
        ns.active_mask[env_ids] = active
        ns.target_slot[env_ids] = target
        ns.zone_slot[env_ids] = zone
        ns.layout_id[env_ids] = layout_id
        ns.layout_mode_id[env_ids] = mode_id
        ns._pending_xy = xy
        ns._pending_yaw = yaw
        return

    # npz banks
    def _sample(bank: dict[str, np.ndarray], idx: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        cpu_idx = idx.detach().cpu().numpy()
        for key, arr in bank.items():
            t = torch.as_tensor(arr[cpu_idx], device=device)
            out[key] = t
        return out

    sparse_ids = torch.zeros(n, dtype=torch.long, device=device)
    dense_ids = torch.zeros(n, dtype=torch.long, device=device)
    if ns.sparse_bank is not None:
        n_s = ns.sparse_bank["layout_id"].shape[0]
        sparse_ids = torch.randint(0, n_s, (n,), device=device)
    if ns.dense_bank is not None:
        n_d = ns.dense_bank["layout_id"].shape[0]
        dense_ids = torch.randint(0, n_d, (n,), device=device)

    use_dense = want_dense
    if layout_mode == "sparse":
        use_dense = torch.zeros(n, dtype=torch.bool, device=device)
    elif layout_mode == "dense":
        use_dense = torch.ones(n, dtype=torch.bool, device=device)

    # default empty
    active = torch.zeros(n, NUM_OBJECTS, dtype=torch.bool, device=device)
    xy = torch.full((n, NUM_OBJECTS, 2), float("nan"), device=device)
    yaw = torch.zeros(n, NUM_OBJECTS, device=device)
    target = torch.zeros(n, dtype=torch.long, device=device)
    zone = torch.zeros(n, dtype=torch.long, device=device)
    layout_id = torch.zeros(n, dtype=torch.long, device=device)

    if ns.sparse_bank is not None and (~use_dense).any():
        sel = _sample(ns.sparse_bank, sparse_ids)
        mask = ~use_dense
        active[mask] = sel["active_slots"][mask].bool()
        xy[mask] = sel["object_xy"][mask].float()
        yaw[mask] = sel["object_yaw"][mask].float()
        target[mask] = sel["target_slot"][mask].long()
        zone[mask] = sel["zone_slot"][mask].long()
        layout_id[mask] = sel["layout_id"][mask].long()
    if ns.dense_bank is not None and use_dense.any():
        sel = _sample(ns.dense_bank, dense_ids)
        mask = use_dense
        active[mask] = sel["active_slots"][mask].bool()
        xy[mask] = sel["object_xy"][mask].float()
        yaw[mask] = sel["object_yaw"][mask].float()
        target[mask] = sel["target_slot"][mask].long()
        zone[mask] = sel["zone_slot"][mask].long()
        layout_id[mask] = sel["layout_id"][mask].long()

    ns.active_mask[env_ids] = active
    ns.target_slot[env_ids] = target
    ns.zone_slot[env_ids] = zone
    ns.layout_id[env_ids] = layout_id
    ns.layout_mode_id[env_ids] = use_dense.long()
    ns._pending_xy = xy
    ns._pending_yaw = yaw


def _should_jitter(cfg) -> bool:
    if getattr(cfg, "layout_file", None) is not None:
        return False
    if getattr(cfg, "layout_id", None) is not None:
        return False
    flag = getattr(cfg, "reset_jitter", None)
    return True if flag is None else bool(flag)


def _jitter_batch(
    xy: torch.Tensor,
    yaw: torch.Tensor,
    mode_id: torch.Tensor,
    target: torch.Tensor,
    zone: torch.Tensor,
    cfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU SAT-checked rigid jitter around each seed layout; fall back to the seed."""
    tries = int(getattr(cfg, "reset_jitter_tries", 8))
    rot = float(getattr(cfg, "reset_jitter_rot_deg", 10.0))
    trans = float(getattr(cfg, "reset_jitter_trans_m", 0.01))
    xy_np = xy.detach().cpu().numpy()
    yaw_np = yaw.detach().cpu().numpy()
    mode_np = mode_id.detach().cpu().numpy()
    tgt_np = target.detach().cpu().numpy()
    zone_np = zone.detach().cpu().numpy()
    rng = np.random.default_rng()
    out_xy = xy_np.copy()
    out_yaw = yaw_np.copy()
    active = tuple(range(NUM_OBJECTS))
    for i in range(xy_np.shape[0]):
        lay = Layout(
            layout_id=-1,
            mode="dense" if int(mode_np[i]) else "sparse",
            template="",
            active_slots=active,
            target_slot=int(tgt_np[i]),
            zone_slot=int(zone_np[i]),
            object_xy=tuple((float(a), float(b)) for a, b in xy_np[i]),
            object_yaw=tuple(float(v) for v in yaw_np[i]),
            seed=0,
        )
        j = resample_rigid_jitter(lay, rng, max_tries=tries, rot_deg=rot, trans_m=trans)
        out_xy[i] = np.asarray(j.object_xy, dtype=np.float32)
        out_yaw[i] = np.asarray(j.object_yaw, dtype=np.float32)
    return (
        torch.as_tensor(out_xy, device=xy.device, dtype=xy.dtype),
        torch.as_tensor(out_yaw, device=yaw.device, dtype=yaw.dtype),
    )


def reset_layout(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Joint layout reset: lookup from the bank (or JSON) and write poses."""
    if getattr(env.cfg, "skip_layout_reset", False):
        return
    if not hasattr(env, "ppm"):
        init_buffers(env, env_ids)
    ns = env.ppm
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.long()
    n = env_ids.shape[0]
    device = env.device
    p_dense = float(getattr(env.cfg, "p_dense", 0.5))
    ns.p_dense[env_ids] = p_dense
    want_dense = torch.rand(n, device=device) < p_dense
    _draw_from_bank(env, env_ids, want_dense)

    xy, yaw, active = _ensure_all_on_table(ns._pending_xy, ns._pending_yaw)
    target = ns.target_slot[env_ids]
    zone = ns.zone_slot[env_ids]
    if _should_jitter(env.cfg):
        xy, yaw = _jitter_batch(xy, yaw, ns.layout_mode_id[env_ids], target, zone, env.cfg)
    ns._pending_xy = xy
    ns._pending_yaw = yaw
    ns.active_mask[env_ids] = active

    base_pos, base_quat = base_pose(env)
    top_z = table_top_z(env, env_ids)
    rest_z = torch.tensor([obj.rest_height + 0.001 for obj in OBJECT_SET_DUPLO_DEFAULT], device=device)

    for slot in range(NUM_OBJECTS):
        local = torch.zeros(n, 3, device=device)
        local[:, 0] = xy[:, slot, 0]
        local[:, 1] = xy[:, slot, 1]
        pos_w = world_from_base(base_pos[env_ids], base_quat[env_ids], local)
        pos_w[:, 2] = top_z + rest_z[slot]
        local_q = quat_from_yaw(yaw[:, slot])
        quat_w = math_utils.quat_mul(base_quat[env_ids], local_q)
        _write_object_pose(env, slot, env_ids, pos_w, quat_w)
        _set_disable_gravity(object_asset(env, slot), env_ids, False)

    _place_zone(env, env_ids, zone)
    if "target_marker" in env.scene.keys():
        marker: RigidObject = env.scene["target_marker"]
        local = torch.zeros(n, 3, device=device)
        local[:, 0] = xy[torch.arange(n, device=device), target, 0]
        local[:, 1] = xy[torch.arange(n, device=device), target, 1]
        local[:, 2] = 0.08
        finite = torch.isfinite(local[:, 0])
        local[~finite] = torch.tensor([0.0, 0.0, PARK_Z], device=device)
        pos_w = world_from_base(base_pos[env_ids], base_quat[env_ids], local)
        pose = torch.zeros(n, 7, device=device)
        pose[:, :3] = pos_w
        pose[:, 3:] = base_quat[env_ids]
        marker.write_root_pose_to_sim(pose, env_ids=env_ids)
        marker.write_root_velocity_to_sim(torch.zeros(n, 6, device=device), env_ids=env_ids)
    ns.reset_xy[env_ids] = torch.nan_to_num(xy[..., :2], nan=0.0)
    ns.success_hold[env_ids] = 0

    names = OBJECT_NAMES
    for i, env_i in enumerate(env_ids.tolist()):
        tslot = int(target[i].item())
        ns.task_nl[env_i] = task_description(OBJECT_SET_DUPLO_DEFAULT[tslot].nl_name)
        if ns.print_target and env_i == 0:
            active_names = [names[s] for s in range(NUM_OBJECTS) if bool(active[i, s])]
            print(
                f"[PickPlaceMulti] target={names[tslot]}  active={active_names}  "
                f"zone_slot={int(zone[i].item())}  layout_id={int(ns.layout_id[env_ids[i]].item())}  "
                f"mode={'dense' if int(ns.layout_mode_id[env_ids[i]]) else 'sparse'}",
                flush=True,
            )


def _get_nominal_camera_pose(asset, convention: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache and return the camera's initial (nominal) world pose for ``convention``."""
    cache_attr = f"_ppm_nom_pose_{convention}"
    if not hasattr(asset, cache_attr):
        if convention == "ros":
            nom_quat = asset.data.quat_w_ros.clone()
        elif convention == "opengl":
            nom_quat = asset.data.quat_w_opengl.clone()
        elif convention == "world":
            nom_quat = asset.data.quat_w_world.clone()
        else:
            raise ValueError(f"Unknown camera convention {convention!r}")
        setattr(asset, cache_attr, (asset.data.pos_w.clone(), nom_quat))
    return getattr(asset, cache_attr)


def _sample_camera_offset(
    base_pos_w: torch.Tensor,
    base_quat_w: torch.Tensor,
    pose_range: dict[str, tuple[float, float]] | None,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    pose_range = pose_range or {}
    range_list = [pose_range.get(key, (0.0, 0.0)) for key in ("x", "y", "z", "roll", "pitch", "yaw")]
    ranges = torch.tensor(range_list, device=device, dtype=base_pos_w.dtype)
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (base_pos_w.shape[0], 6), device=device)

    positions = base_pos_w + rand_samples[:, 0:3]
    orientations_delta = math_utils.quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
    orientations = math_utils.quat_mul(base_quat_w, orientations_delta)
    return positions, orientations


def randomize_camera_mount(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("front"),
    pose_range: dict[str, tuple[float, float]] | None = None,
    convention: str = "opengl",
) -> None:
    """Layer 1 (startup): sample a fixed per-env camera mounting error around the nominal pose.

    Each env gets an independent static offset (stored on ``_ppm_mount_pose_{convention}``)
    that persists across resets. Layer 2 (``randomize_camera_pose``) then jitters around
    this mounted pose on every reset without random-walk drift.
    """
    asset = env.scene[asset_cfg.name]
    nom_pos_w, nom_quat_w = _get_nominal_camera_pose(asset, convention)
    mount_attr = f"_ppm_mount_pose_{convention}"
    if not hasattr(asset, mount_attr):
        setattr(asset, mount_attr, (nom_pos_w.clone(), nom_quat_w.clone()))
    mount_pos_w, mount_quat_w = getattr(asset, mount_attr)

    positions, orientations = _sample_camera_offset(nom_pos_w[env_ids], nom_quat_w[env_ids], pose_range, asset.device)
    mount_pos_w[env_ids] = positions
    mount_quat_w[env_ids] = orientations
    asset.set_world_poses(positions, orientations, env_ids, convention)


def randomize_camera_pose(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("front"),
    pose_range: dict[str, tuple[float, float]] | None = None,
    convention: str = "opengl",
) -> None:
    """Layer 2 (reset): jitter camera pose around its mounted (or nominal) pose without drift."""
    asset = env.scene[asset_cfg.name]
    mount_attr = f"_ppm_mount_pose_{convention}"
    if hasattr(asset, mount_attr):
        base_pos_w, base_quat_w = getattr(asset, mount_attr)
    else:
        base_pos_w, base_quat_w = _get_nominal_camera_pose(asset, convention)

    positions, orientations = _sample_camera_offset(base_pos_w[env_ids], base_quat_w[env_ids], pose_range, asset.device)
    asset.set_world_poses(positions, orientations, env_ids, convention)


def randomize_light_intensity(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    scale_range: tuple[float, float] = (0.8, 1.2),
    base_intensity: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("light"),
) -> None:
    """Scale dome light intensity around its nominal cfg value. Visual DR helper.

    Supports both a singleton world light (e.g. ``/World/light`` — the default so
    multi-env parallel rendering does not stack dome lights) and per-env paths
    containing ``{ENV_REGEX_NS}``.
    """
    light_cfg = getattr(getattr(env, "cfg", None), "scene", None)
    light_cfg = getattr(light_cfg, asset_cfg.name, None) if light_cfg is not None else None
    if base_intensity is None:
        try:
            base_intensity = float(light_cfg.spawn.intensity)
        except Exception:
            base_intensity = 1200.0
    prim_path_tpl = getattr(light_cfg, "prim_path", "/World/light")
    # Intensity is a USD property; skip silently if the prim is missing.
    try:
        import omni.usd
        from pxr import UsdLux

        stage = omni.usd.get_context().get_stage()
        if "{ENV_REGEX_NS}" in prim_path_tpl:
            for env_id in env_ids.tolist():
                path = prim_path_tpl.replace("{ENV_REGEX_NS}", f"/World/envs/env_{env_id}")
                prim = stage.GetPrimAtPath(path)
                if prim.IsValid():
                    scale = float(torch.empty(1).uniform_(scale_range[0], scale_range[1]))
                    attr = UsdLux.DomeLight(prim).GetIntensityAttr()
                    if attr:
                        attr.Set(float(base_intensity) * scale)
        else:
            if len(env_ids) == 0:
                return
            prim = stage.GetPrimAtPath(prim_path_tpl)
            if prim.IsValid():
                scale = float(torch.empty(1).uniform_(scale_range[0], scale_range[1]))
                attr = UsdLux.DomeLight(prim).GetIntensityAttr()
                if attr:
                    attr.Set(float(base_intensity) * scale)
    except Exception:
        return


def _rgb_to_hsv(r: float, g: float, b: float) -> tuple[float, float, float]:
    mx, mn = max(r, g, b), min(r, g, b)
    df = mx - mn
    if df < 1e-8:
        h = 0.0
    elif mx == r:
        h = (60.0 * ((g - b) / df) + 360.0) % 360.0
    elif mx == g:
        h = (60.0 * ((b - r) / df) + 120.0) % 360.0
    else:
        h = (60.0 * ((r - g) / df) + 240.0) % 360.0
    s = 0.0 if mx < 1e-8 else df / mx
    return h, s, mx


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    c = v * s
    x = c * (1.0 - abs((h / 60.0) % 2.0 - 1.0))
    m = v - c
    if h < 60:
        rp, gp, bp = c, x, 0.0
    elif h < 120:
        rp, gp, bp = x, c, 0.0
    elif h < 180:
        rp, gp, bp = 0.0, c, x
    elif h < 240:
        rp, gp, bp = 0.0, x, c
    elif h < 300:
        rp, gp, bp = x, 0.0, c
    else:
        rp, gp, bp = c, 0.0, x
    return rp + m, gp + m, bp + m


def randomize_object_hsv(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    hue_deg: float = 8.0,
    sat_scale: tuple[float, float] = (0.85, 1.15),
    val_scale: tuple[float, float] = (0.85, 1.15),
) -> None:
    """Jitter Duplo PreviewSurface colours in HSV. Visual DR only."""
    try:
        import omni.usd
        from pxr import Gf, UsdShade
    except Exception:
        return
    try:
        stage = omni.usd.get_context().get_stage()
    except Exception:
        return
    for env_id in env_ids.tolist():
        for obj in OBJECT_SET_DUPLO_DEFAULT:
            path = f"/World/envs/env_{env_id}/{obj.name}/Looks/Preview"
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            shader = UsdShade.Shader(prim)
            attr = shader.GetInput("diffuseColor")
            if not attr:
                continue
            h, s, v = _rgb_to_hsv(*obj.color_rgb)
            h = (h + float(torch.empty(1).uniform_(-hue_deg, hue_deg))) % 360.0
            s = min(1.0, max(0.0, s * float(torch.empty(1).uniform_(*sat_scale))))
            v = min(1.0, max(0.0, v * float(torch.empty(1).uniform_(*val_scale))))
            r, g, b = _hsv_to_rgb(h, s, v)
            try:
                attr.Set(Gf.Vec3f(float(r), float(g), float(b)))
            except Exception:
                continue


def disable_rtx_auto_exposure(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Disable RTX histogram auto-exposure so frame brightness stays fixed.

    Keeps background brightness stable as the arm moves into frame (matching the
    real cameras, both with AE off) and prevents auto-exposure from cancelling
    ``randomize_light`` intensity changes.
    """
    del env, env_ids
    try:
        import carb
    except ImportError:
        return
    carb.settings.get_settings().set_bool("/rtx/post/histogram/enabled", False)
