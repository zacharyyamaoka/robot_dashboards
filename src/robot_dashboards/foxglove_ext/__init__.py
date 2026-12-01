"""The Foxglove extension shipped with the layout generator (package.json + dist/extension.js; `package()` zips them)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

HERE = Path(__file__).parent


def package(out: Path) -> Path:
    """Write the .foxe (a zip of package.json and dist/extension.js) to `out`; Foxglove/Lichtblick install it by drop."""
    manifest = json.loads((HERE / "package.json").read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(HERE / "package.json", "package.json")
        zf.write(HERE / "dist" / "extension.js", manifest["main"].lstrip("./"))
    return out
