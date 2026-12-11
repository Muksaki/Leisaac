"""Startup events for the lift-cube scene."""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv


def set_cube_color(env: ManagerBasedRLEnv, env_ids: torch.Tensor, color: tuple[float, float, float]) -> None:
    """Replace the cube texture with a flat preview color. ``color`` is RGB in 0..1."""
    del env_ids
    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdShade

    stage = omni.usd.get_context().get_stage()
    prim_paths = list(env.scene["cube"].root_physx_view.prim_paths)
    for prim_path in prim_paths:
        _bind_flat_color(stage, prim_path, color)


def disable_rtx_auto_exposure(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> None:
    """Keep exposure fixed so the arm does not change the brightness of the frame.

    The carb key below is the histogram auto-exposure toggle used by Isaac Sim 4.5.
    Confirm it on this install if the rendered brightness still tracks the arm.
    """
    del env, env_ids
    try:
        import carb
    except ImportError:
        return
    carb.settings.get_settings().set_bool("/rtx/post/histogram/enabled", False)


def _bind_flat_color(stage, root_path: str, color: tuple[float, float, float]) -> None:
    from pxr import Gf, Sdf, Usd, UsdShade

    root = stage.GetPrimAtPath(root_path)
    if not root:
        return
    material_path = f"{root_path}/Looks/cube_color"
    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for prim in Usd.PrimRange(root):
        if prim.GetTypeName() == "Mesh":
            UsdShade.MaterialBindingAPI(prim).Bind(material)
