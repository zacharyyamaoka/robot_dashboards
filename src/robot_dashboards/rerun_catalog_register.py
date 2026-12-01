"""Register layouts on a running Rerun 0.44 catalog server. Runs in the pinned 0.44 env, never in this package's 0.40.

    <env>/bin/python rerun_catalog_register.py job.json    # job: {"url", "layouts": {dataset: [{name, path, default}]}}

Imports only the standard library and rerun 0.44 (`rerun.catalog`, `rerun.blueprint.table`), so it can live inside
robot_dashboards while the package itself stays on the shared 0.40 pin. Per dataset: every layout .rbl as a named
blueprint (composed_robot the default), and a runs-table blueprint over the run:* properties robot_dashboards'
catalog .rrd files carry. Prints one JSON line: {dataset: {"layouts": [...], "default": ..., "table": ...}}.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import rerun.blueprint as rrb
from rerun.catalog import CatalogClient

APP = "robot_runs"
# the runs table: run:* properties written by robot_dashboards.rerun_catalog._properties (order = column order)
COLUMNS = (("property:RecordingInfo:name", "run"), ("property:run:started_utc", "started"),
           ("property:run:backend", "backend"), ("property:run:kind", "kind"), ("property:run:status", "status"),
           ("property:run:fault", "fault"), ("property:run:n_events", "events"), ("property:run:duration_s", "duration s"),
           ("property:run:robot", "robot"), ("property:run:size_mb", "size MB"), ("property:run:keep", "kept"))  # fmt: skip


def table_blueprint(schema_names: set[str]) -> rrb.TableBlueprint:
    t = rrb.table
    columns = [t.Column(c, name=n) for c, n in COLUMNS if c in schema_names]
    # per-event counts (n_<event>) and tags (tag_<key>) vary by robot: every one this dataset has, after the fixed ones
    extra = sorted(c for c in schema_names if c.startswith(("property:run:n_", "property:run:tag_"))
                   and c != "property:run:n_events")  # fmt: skip
    columns += [t.Column(c, name=c.removeprefix("property:run:").replace("_", " ")) for c in extra]
    return rrb.TableBlueprint(
        table_layout=t.TableLayout(columns=columns),
        card_layout=t.CardLayout(title="property:RecordingInfo:name", link="recording link",
                                 fields=[t.Column(c, name=n) for c, n in COLUMNS[1:5] if c in schema_names]),
        default_layout="table",
        sort_by=t.SortBy("property:run:started_utc", direction="descending"),
    )  # fmt: skip


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text())
    client = CatalogClient(job["url"])
    result = {}
    for dataset_name, layouts in job["layouts"].items():
        dataset = client.get_dataset(dataset_name)
        names = []
        for layout in layouts:
            dataset.register_blueprint(Path(layout["path"]).as_uri(), name=layout["name"],
                                       set_default=bool(layout.get("default")))  # fmt: skip
            names.append(layout["name"])
        try:
            schema_names = {str(f.name) for f in dataset.segment_table().schema()}
        except Exception:  # an older table API: fall back to the fixed columns
            schema_names = {c for c, _ in COLUMNS}
        table_path = Path(tempfile.mkdtemp()) / f"{dataset_name}-runs.rbl"
        table_blueprint(schema_names).save(APP, str(table_path))
        dataset.register_table_blueprint(table_path.as_uri(), name="runs")
        result[dataset_name] = {"layouts": names, "default": str(dataset.default_blueprint()),
                                "table": str(dataset.default_segment_table_blueprint())}
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
