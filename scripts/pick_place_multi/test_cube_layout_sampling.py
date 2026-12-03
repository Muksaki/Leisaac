"""Layout-file sampling for the Cube task, without Isaac Sim.

    python scripts/pick_place_multi/test_cube_layout_sampling.py

isaaclab is stubbed so the real ``mdp/events.py`` (init_buffers, _draw_from_bank,
_should_jitter) runs on CPU torch. Covers ``cube_layouts_60.json`` (0-49 train,
50-59 eval), the default random draw over the training layouts, ``layout_limit``,
and pinning ``layout_id`` between resets.
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
PPM = ROOT / "source" / "leisaac" / "leisaac" / "tasks" / "pick_place_multi"


def _stub_isaaclab() -> None:
    def mod(name: str, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class _Any:  # stands in for asset / env / cfg classes
        def __init__(self, *a, **k):
            pass

    root = mod("isaaclab")
    root.assets = mod("isaaclab.assets", Articulation=_Any, RigidObject=_Any)
    root.envs = mod("isaaclab.envs", ManagerBasedRLEnv=_Any)
    root.managers = mod("isaaclab.managers", SceneEntityCfg=_Any)
    root.utils = mod("isaaclab.utils")
    root.utils.math = mod("isaaclab.utils.math")


def _load_events():
    _stub_isaaclab()
    pkg = types.ModuleType("ppm_t")
    pkg.__path__ = [str(PPM)]
    sys.modules["ppm_t"] = pkg
    mdp = types.ModuleType("ppm_t.mdp")  # skip mdp/__init__.py (imports all of isaaclab.envs.mdp)
    mdp.__path__ = [str(PPM / "mdp")]
    sys.modules["ppm_t.mdp"] = mdp
    return importlib.import_module("ppm_t.mdp.events")


EV = _load_events()


LAYOUTS = PPM / "layouts" / "cube_layouts_60.json"


def make_env(num_envs: int = 4, **cfg) -> SimpleNamespace:
    # mirrors PickPlaceMultiCubeEnvCfg defaults
    base = dict(layout_file="cube_layouts_60.json", layout_id=None, layout_sampling="random",
                layout_limit=50, p_dense=0.0, layout_mode="sparse")
    base.update(cfg)
    env = SimpleNamespace(num_envs=num_envs, device="cpu", cfg=SimpleNamespace(**base))
    EV.init_buffers(env)
    return env


def draw(env, env_ids=None) -> torch.Tensor:
    ids = torch.arange(env.num_envs) if env_ids is None else torch.as_tensor(env_ids)
    EV._draw_from_bank(env, ids, torch.zeros(len(ids), dtype=torch.bool))
    return env.ppm.layout_id[ids].clone()


def test_file() -> None:
    items = json.loads(LAYOUTS.read_text())
    assert len(items) == 60
    assert [it["layout_id"] for it in items] == list(range(60))
    assert [it["split"] for it in items] == ["train"] * 50 + ["eval"] * 10
    for it in items:
        assert it["target"] == "yellow_cube", it
        assert {o["name"] for o in it["objects"]} == {"yellow_cube", "blue_step", "green_bridge", "black_diag"}, it
        assert it["active_slots"] == [0, 1, 2, 3], it
    src = [it["source_layout_id"] for it in items]
    assert len(set(src)) == 60, "duplicate source layouts"
    assert src[0] == 69 and src[50] == 181


def test_default_random_is_train_only() -> None:
    torch.manual_seed(0)
    env = make_env(num_envs=64)
    seen = torch.cat([draw(env) for _ in range(40)])
    assert set(torch.unique(seen).tolist()) == set(range(50))  # never 50-59
    assert (env.ppm.target_slot == 0).all()
    assert not EV._should_jitter(env.cfg)
    env10 = make_env(num_envs=64, layout_limit=10)
    seen10 = torch.cat([draw(env10) for _ in range(20)])
    assert set(torch.unique(seen10).tolist()) == set(range(10))


def test_pin_layout_id_between_resets() -> None:
    items = json.loads(LAYOUTS.read_text())
    env = make_env(num_envs=2)
    for k in (0, 12, 49, 50, 59):  # pin each layout explicitly, then reset
        env.cfg.layout_id = k
        assert draw(env).tolist() == [k, k]
        xy = env.ppm._pending_xy[0, 0]
        assert torch.allclose(xy, torch.tensor(items[k]["objects"][0]["xy"], dtype=xy.dtype), atol=1e-6)
    env.cfg.layout_id = None
    assert draw(env).max().item() < 50  # back to random over the training layouts


if __name__ == "__main__":
    for fn in (test_file, test_default_random_is_train_only, test_pin_layout_id_between_resets):
        fn()
        print(f"ok  {fn.__name__}")
    print("ALL_OK")
