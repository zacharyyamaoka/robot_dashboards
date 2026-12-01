"""Draw a layout over a selection of runs: the .rrd the app embeds and Open in Rerun opens, and the Foxglove export.

    rrd, facts = render.rerun_page(layout, entries, cache)        # cached by layout + each run's size and mtime
    export = render.foxglove_export(layout, entry, out_dir)       # {layout: <json path>, mcaps: [...], argv, ...}

Foxglove exports go beside the cache, never into the run folder: run/1 lets nobody edit a closed run but its kind,
keep and tags (RUN_FOLDER.md "Who may change what"), and the storage monitor and uploader treat the folder as the record.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from robot_dashboards import layouts
from robot_dashboards.dashboard import catalog

FOXGLOVE_APP = "/snap/bin/foxglove-studio"


def rerun_page(layout: layouts.Layout, entries: Sequence[Any], cache: Path) -> tuple[Path, dict[str, Any]]:
    if layout.draw == "robot_viewer":
        return catalog.viewer_rrd(entries, cache)
    info = layouts.inputs_of(entries)
    why = layout.ready(info)
    if why:
        raise ValueError(f"{layout.label}: {why}")
    cache.mkdir(parents=True, exist_ok=True)
    key = f"{layout.key.replace(':', '_')}-{catalog.cache_key(entries)}"
    out, facts_file = cache / f"{key}.rrd", cache / f"{key}.json"
    if out.is_file() and facts_file.is_file():
        return out, json.loads(facts_file.read_text())
    tmp = cache / f"{key}.tmp.rrd"
    if layout.draw == "spec":
        from robot_dashboards.layouts import rerun as layout_rerun

        notes = layout_rerun.save(tmp, layout, entries, info)
    elif layout.draw.startswith("dashboard:"):
        from robot_dashboards.layouts import usecases

        notes = usecases.save(tmp, layout, entries)
    elif layout.draw.startswith("sppm:"):
        from robot_dashboards.layouts import sppm

        notes = sppm.save(tmp, entries, layout.draw.split(":", 1)[1])
    else:
        raise ValueError(f"{layout.label} has no Rerun rendering ({layout.draw})")
    tmp.replace(out)
    names = catalog.source_names(entries)
    facts = {"runs": [e.run_id for e in entries], "notes": notes, "layout": layout.key,
             "sources": [{"run": e.run_id, "source": s, "colour": list(c)}
                         for e, s, c in zip(entries, names, catalog.source_colours(names))]}  # fmt: skip
    facts_file.write_text(json.dumps(facts))
    return out, facts


def foxglove_export(layout: layouts.Layout, entry: Any, out_dir: Path) -> dict[str, Any]:
    """The run's MCAP chunks (in place) and this layout as a Foxglove layout JSON under `out_dir/<run_id>/`."""
    from data_recorder import runs as recorder
    from robot_dashboards.layouts import foxglove

    if layout.foxglove is not None:
        doc = layout.foxglove
    elif layout.spec is not None:
        info = layouts.inputs_of([entry])
        doc = foxglove.layout_json(layout.spec(info))
    else:
        raise ValueError(f"{layout.label} has no Foxglove layout ({layout.adapter or layout.draw})")
    # WHY one file per robot (deployment) and layout, not per run: Foxglove keeps an imported layout in its Layouts
    # menu under the file's name, and every run of one deployment has the same topics, so one import serves them all
    folder = out_dir / "layouts"
    folder.mkdir(parents=True, exist_ok=True)
    owner = entry.manifest.get("deployment") or entry.manifest.get("robot") or entry.run_id
    target = folder / f"{owner}.{layout.key.replace(':', '_')}.json"
    target.write_text(json.dumps(doc, indent=2))
    mcaps = [str(c.path) for c in recorder.chunks(entry.path)] or [str(p) for p in sorted(entry.path.glob("run*.mcap"))]
    app = FOXGLOVE_APP if Path(FOXGLOVE_APP).exists() else (shutil.which("foxglove-studio") or "foxglove-studio")
    problems = foxglove.validate(doc, {t.topic for t in layouts.inputs_of([entry]).topics}) if layout.foxglove is None else []
    from robot_dashboards import foxglove_ext

    # the converters the layout needs (robot_msgs Pose -> foxglove.PoseInFrame), installed once by dropping the .foxe
    extension = foxglove_ext.package(out_dir / "robot-dashboard-converters.foxe")
    return {"layout": str(target), "layout_name": target.stem, "mcaps": mcaps, "argv": [app, *mcaps],
            "extension": str(extension),
            "panels": len(doc.get("configById", {})), "problems": problems,
            "how": f"Foxglove ▸ Layouts ▸ Import from file… ▸ {target} (once per robot; then pick “{target.stem}”)"}


def foxglove_links(chunk_urls: Sequence[str], layout_url: str, lichtblick: str | None = None) -> dict[str, Any]:
    """Deep links that open a run's chunks (served over HTTP with Range) as ONE stitched source.

    - `foxglove_link`: Foxglove desktop, `foxglove://open?ds=remote-file&ds.url=…` (one ds.url per chunk). Its layout
      cannot ride along: Foxglove 3.6.1 takes only `layoutId`, a layout saved in the account (Import from file once).
    - `lichtblick_link`: Lichtblick (the MPL fork, no sign-in), when its build is served (`lichtblick`, else
      `ROBOT_DASHBOARD_LICHTBLICK_URL`): the same source plus `layoutUrl`, so the layout comes with it (trial 7b).
    """
    import os
    from urllib.parse import quote

    sources = "&".join(f"ds.url={quote(u, safe='')}" for u in chunk_urls)
    links = {"chunk_urls": list(chunk_urls), "layout_url": layout_url,
             "foxglove_link": f"foxglove://open?ds=remote-file&{sources}"}  # fmt: skip
    lichtblick = lichtblick or os.environ.get("ROBOT_DASHBOARD_LICHTBLICK_URL")
    if lichtblick:
        links["lichtblick_link"] = f"{lichtblick.rstrip('/')}/?ds=remote-file&{sources}&layoutUrl={quote(layout_url, safe='')}"
    return links


def html_page(layout: layouts.Layout, entries: Sequence[Any], cache: Path) -> Path:
    """An HTML layout (traj_compare's dataset views) over these runs, built once per selection under `cache/sites/`;
    returns its index.html."""
    from robot_dashboards import traj_compare_views

    why = layout.ready(layouts.inputs_of(entries))
    if why:
        raise ValueError(f"{layout.label}: {why}")
    folder = cache / "sites" / f"{layout.key}-{catalog.cache_key(entries)}"
    done = folder / "index.path"
    if done.is_file() and Path(done.read_text()).is_file():
        return Path(done.read_text())
    key = layout.draw.split(":", 1)[1]
    if key == "dataset_report":
        index = traj_compare_views.write_dataset_site(entries, folder / "site")
    elif key == "runs_workbench":
        index = traj_compare_views.write_workbench(entries, folder)
    else:
        raise ValueError(f"no HTML page {key!r}")
    done.write_text(str(index))
    return index
