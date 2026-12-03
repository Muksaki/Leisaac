#!/usr/bin/env python3
"""Write USDA files for the Duplo object library.

Each file is a single rigid body with one collision cube per brick and
visual-only stud cylinders. Run on the host (no pxr required):

    python scripts/pick_place_multi/build_duplo_assets.py
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source" / "leisaac" / "leisaac" / "tasks" / "pick_place_multi"))

from object_set import (  # noqa: E402
    DUPLO_BODY_H,
    DUPLO_BRICK_XY,
    DUPLO_STUD_D,
    DUPLO_STUD_H,
    OBJECT_SET_DUPLO_DEFAULT,
    DuploObject,
)

DEFAULT_OUT = ROOT / "assets" / "objects" / "duplo"


def _usda(obj: DuploObject) -> str:
    com = obj.center_of_mass()
    r, g, b = obj.color_rgb
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{obj.name}"',
        "    metersPerUnit = 1",
        "    kilogramsPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        f'def Xform "{obj.name}" (',
        '    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
        ")",
        "{",
        "    bool physics:rigidBodyEnabled = 1",
        f"    float physics:mass = {obj.mass:.6f}",
        f"    vector3f physics:centerOfMass = ({com[0]:.6f}, {com[1]:.6f}, {com[2]:.6f})",
        "    quatf xformOp:orient = (1, 0, 0, 0)",
        "    double3 xformOp:scale = (1, 1, 1)",
        "    double3 xformOp:translate = (0, 0, 0)",
        '    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
        "",
        '    def Material "Looks"',
        "    {",
        '        token outputs:surface.connect = </' + obj.name + "/Looks/Preview.outputs:surface>",
        '        def Shader "Preview"',
        "        {",
        '            uniform token info:id = "UsdPreviewSurface"',
        f"            color3f inputs:diffuseColor = ({r:.4f}, {g:.4f}, {b:.4f})",
        "            float inputs:roughness = 0.4",
        "            float inputs:metallic = 0",
        "            token outputs:surface",
        "        }",
        "    }",
        "",
    ]
    # USD Cube default size is 2 (edge from -1 to 1). Scale to brick size.
    sx = DUPLO_BRICK_XY / 2.0
    sy = DUPLO_BRICK_XY / 2.0
    sz = DUPLO_BODY_H / 2.0
    for i, (x, y, z) in enumerate(obj.brick_centers()):
        lines += [
            f'    def Cube "brick_{i}" (',
            '        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMaterialAPI"]',
            "    )",
            "    {",
            "        double size = 2",
            f"        double3 xformOp:scale = ({sx:.6f}, {sy:.6f}, {sz:.6f})",
            f"        double3 xformOp:translate = ({x:.6f}, {y:.6f}, {z:.6f})",
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
            "        bool physics:collisionEnabled = 1",
            "        float physics:contactOffset = 0.002",
            "        float physics:restOffset = 0",
            f"        float physics:staticFriction = {obj.friction[0]:.3f}",
            f"        float physics:dynamicFriction = {obj.friction[1]:.3f}",
            "        float physics:restitution = 0",
            f"        color3f[] primvars:displayColor = [({r:.4f}, {g:.4f}, {b:.4f})]",
            f'        rel material:binding = </{obj.name}/Looks>',
            "    }",
            "",
        ]
        # Four visual-only studs on the top face of this brick.
        top_z = z + DUPLO_BODY_H * 0.5 + DUPLO_STUD_H * 0.5
        stud_r = DUPLO_STUD_D * 0.5
        pitch = 0.016
        for j, (dx, dy) in enumerate(((-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5))):
            sx_ = x + dx * pitch
            sy_ = y + dy * pitch
            lines += [
                f'    def Cylinder "stud_{i}_{j}"',
                "    {",
                '        token axis = "Z"',
                f"        double height = {DUPLO_STUD_H:.6f}",
                f"        double radius = {stud_r:.6f}",
                f"        double3 xformOp:translate = ({sx_:.6f}, {sy_:.6f}, {top_z:.6f})",
                '        uniform token[] xformOpOrder = ["xformOp:translate"]',
                f"        color3f[] primvars:displayColor = [({r:.4f}, {g:.4f}, {b:.4f})]",
                f'        rel material:binding = </{obj.name}/Looks>',
                "    }",
                "",
            ]
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for obj in OBJECT_SET_DUPLO_DEFAULT:
        path = args.out / f"{obj.name}.usda"
        path.write_text(_usda(obj))
        print(f"Wrote {path}  mass={obj.mass:.4f} kg  bbox={obj.bbox_lwh()}")
    print(f"Assets in {args.out}")


if __name__ == "__main__":
    main()
