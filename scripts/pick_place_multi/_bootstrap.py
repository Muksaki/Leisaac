"""Put the LeIsaac Python package ahead of the repo-root folder.

Inside a container where the workdir is ``/leisaac``, if that directory (or ``/``)
appears on ``sys.path`` first, ``import leisaac.assets`` can resolve to the root
asset tree instead of the Python package. Inserting ``source/leisaac`` first
avoids that shadow.
"""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_leisaac_on_path() -> str:
    candidates = [
        Path("/leisaac/source/leisaac"),
        Path(__file__).resolve().parents[2] / "source" / "leisaac",
    ]
    src = next((c for c in candidates if (c / "leisaac" / "tasks").is_dir()), None)
    if src is None:
        return ""
    s = str(src)
    while s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    for name in list(sys.modules):
        if name == "leisaac" or name.startswith("leisaac."):
            mod = sys.modules[name]
            file = getattr(mod, "__file__", None) or ""
            if "source/leisaac/leisaac" not in str(file).replace("\\", "/"):
                del sys.modules[name]
    return s
