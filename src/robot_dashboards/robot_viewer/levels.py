"""The robot viewer as one recording per level of the hardware tree (round 2026-11-29: V4's files, V2's tabs inside).

    site = rv.save_levels("out/", rd, run, channels={"right/elbow": rv.Channels(...)}, sources=("real", "mujoco"))
    site = rv.save_levels("out/", rd, run, at="right")      # launch at any level: that level and everything below it
    rv.serve("out/")                                        # the files on http, the web viewer on every one

- **Every level is a recording**: a part, an arm, a station, the cell. Its application id is its type
  (`pages.application_id_of`), so a type has one page and the same level gives the same page wherever you launch from:
  the file written for ``right`` alone is the file written for ``right`` inside the cell.
- **A group's recording carries its subtree** (V2's tree tabs): its own page first, then a tab per child, each the
  child's own page rooted at ``/part/<child>``. So the data of a part is in its own file and in every ancestor's.
- **Contents** (``contents.rrd``) lists every level twice, by part type → part (Zach, 2026-11-29: "first group by part
  type and then the actual part") and as the description tree, each entry a link to that level's file URL. Rerun
  0.40 switches to an already-loaded recording when a markdown link names the URL it was loaded from (measured in the
  web viewer, 2026-11-29), so the files are served over http at fixed URLs (`serve`) and all loaded at start; the
  toolbar's ← comes back to Contents.

Entity layout inside a level's recording: ``/part`` is the level; a part below it is ``/part/<seg>/...``, `seg` its
name with the parent's prefix and ``_joint`` cut (``right_elbow_joint`` under ``right`` -> ``elbow``), so two arms
composed with ``prefix`` have the same shape and share one arm page. Under a part root R: ``R/read/<signal>/<source>``
(position, velocity, effort, error; angles in degrees), ``R/read/<signal>/command``, ``R/image/<source>``, then the
channels (channels.py). ``/world/<source>/robot`` is the URDF, one arm per source, on a group's page.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
from robot_msg_viz import TIMELINE
from robot_msg_viz._engine import part as entity_part

from robot_dashboards.robot_viewer import pages
from robot_dashboards.robot_viewer.channels import Channels, _value, contract_facts, log_channels
from robot_dashboards.robot_viewer.layout import label
from robot_dashboards.robot_viewer.tree import Part, parts_of, type_of

DEFAULT_PORT = 47811
MANIFEST = "viewer.json"
CONTENTS_APP, CONTENTS_RECORDING = "contents_page", "contents"
RESERVED = {"read", "status", "health", "events", "diagnostics", "logs", "settings", "about", "image"}
FAMILY_ORDER = ("cell", "arm", "station", "group", "servo", "camera", "gripper", "conveyor", "encoder")
FAMILY_TITLES = {"cell": "Cell", "arm": "Arms", "station": "Stations", "group": "Groups", "servo": "Servos",
                 "camera": "Cameras", "gripper": "Grippers", "conveyor": "Conveyors", "encoder": "Encoders"}  # fmt: skip


def family_title(type_: str) -> str:
    """The Contents heading a type is listed under: ``camera/rgbd`` -> ``Cameras``."""
    fam = pages.family(type_)
    return FAMILY_TITLES.get(fam, fam.title())


# ── the levels ─────────────────────────────────────────────────────────────────────────────────────────────────────


def segments(part: Part) -> list[tuple[str, Part]]:
    """(entity segment, child): the child's short name, unique among its siblings and clear of the channel names."""
    out, taken = [], set()
    for child in part.children:
        seg = label(child.name, part.name, path=False)
        seg = entity_part(seg)
        if seg in taken or seg in RESERVED or not seg:
            seg = entity_part(child.name)
        if seg in taken or seg in RESERVED:
            raise ValueError(f"{part.name!r}: child {child.name!r} has no entity segment of its own ({seg!r})")
        taken.add(seg)
        out.append((seg, child))
    return out


# WHY only the cell draws the robot in 3D (the type decides its page, "including a 3d viewer if it wants it"): the URDF
# is the whole description, one arm per source, ~3 MB; on every arm and station page it tripled what the viewer had to
# ingest and an arm's 3D showed the whole cell anyway (measured on fb_cell, 2026-11-29)
THREE_D_TYPES = ("cell",)


def shape_of(part: Part, *, root: bool = False, has_3d: bool = False) -> pages.Shape:
    kids = tuple((seg, shape_of(child, has_3d=has_3d)) for seg, child in segments(part)) if part.kind == "group" else ()
    type_ = type_of(part, root=root)
    return pages.Shape(type_, part.kind, kids, has_3d and type_ in THREE_D_TYPES)


@dataclass(frozen=True)
class Level:
    """One level of the tree: its full tree path ("" = the root), its part, its type and the shape its page draws."""

    path: str
    part: Part
    type: str
    shape: pages.Shape
    depth: int
    tree_name: str
    parent: str = ""  # the parent part's name (titles: "elbow · right")

    @property
    def application_id(self) -> str:
        return pages.application_id_of(self.type, self.shape.digest() if self.part.kind == "group" else "")

    @property
    def recording_id(self) -> str:
        return self.path or self.tree_name

    @property
    def file_name(self) -> str:
        return entity_part((self.path or self.tree_name).replace("/", ".")) + ".rrd"

    @property
    def crumb(self) -> str:
        return " › ".join([self.tree_name, *self.path.split("/")]) if self.path else self.tree_name

    @property
    def title(self) -> str:
        """What Contents shows: ``elbow · right`` (short name and its parent), ``right``, the cell's name."""
        short = label(self.part.name, self.parent)
        return f"{short} · {label(self.parent)}" if self.parent and self.part.kind != "group" else short

    def blueprint(self) -> Any:
        return pages.blueprint(self.shape)


def levels(description: Any, *, urdf: str | Path | None = None, at: str | None = None,
           has_3d: bool | None = None) -> list[Level]:  # fmt: skip
    """Every level, parents before children; `at`: only that level and those below it (paths stay the full ones)."""
    from robot_dashboards.robot_viewer import _urdf_path

    tree = parts_of(description)
    three_d = has_3d if has_3d is not None else _urdf_path(description, urdf) is not None
    out: list[Level] = []

    def visit(path: str, part: Part, depth: int, parent: str) -> None:
        out.append(Level(path, part, type_of(part, root=path == ""),
                         shape_of(part, root=path == "", has_3d=three_d), depth, tree.name, parent))  # fmt: skip
        for child in part.children:
            visit(f"{path}/{child.name}" if path else child.name, child, depth + 1, part.name)

    visit("", tree, 0, "")
    if at is None:
        return out
    top = next((lv for lv in out if lv.path == at), None)
    if top is None:
        raise KeyError(f"no level {at!r}; the levels are {[lv.path for lv in out]}")
    return [replace_depth(lv, lv.depth - top.depth) for lv in out if lv.path == at or lv.path.startswith(at + "/")]


def replace_depth(level: Level, depth: int) -> Level:
    from dataclasses import replace

    return replace(level, depth=depth)


# ── Contents ───────────────────────────────────────────────────────────────────────────────────────────────────────


def contents_markdown(found: Sequence[Level], link: Any, title: str = "") -> str:
    """Both navigations, every entry a link (`link(level)` -> URL): by part type → part, then the tree."""
    name = title or found[0].crumb
    out = [f"# Contents · {name} · {len(found)} levels",
           "Each link opens that level's page: its type's one page, on that level's own recording. "
           "← in the toolbar comes back here; the panel on the left lists the same recordings by type.", "",
           "## By part type → part"]  # fmt: skip
    shelves: dict[str, list[Level]] = {}
    for level in found:
        shelves.setdefault(pages.family(level.type), []).append(level)
    for fam in [*FAMILY_ORDER, *sorted(set(shelves) - set(FAMILY_ORDER))]:
        if fam not in shelves:
            continue
        out += ["", f"### {family_title(fam)} ({len(shelves[fam])})"]
        out += [f"- {pages.ICONS.get(fam, '•')} [{lv.title}]({link(lv)})" + (f" · {lv.type}" if "/" in lv.type else "")
                for lv in shelves[fam]]  # fmt: skip
    out += ["", "## The tree"]
    for level in found:
        icon = pages.ICONS.get(pages.family(level.type), "•")
        short = label(level.part.name, level.parent)
        out.append(f"{'  ' * level.depth}- {icon} [{short}]({link(level)}) · {level.type}")
    return "\n".join(out) + "\n"


# ── writing a level ────────────────────────────────────────────────────────────────────────────────────────────────


def _sources_table(data: Any) -> str:
    rows = ["### Sources", "", "| source | colour | what it is | role |", "|---|---|---|---|"]
    for source in data.order:
        r, g, b = data.colours[source]
        role = "reference (errors are against it)" if source == data.reference else ""
        rows.append(f"| **{source}** | rgb({r},{g},{b}) | {data.titles.get(source, '') or '—'} | {role} |")
    return "\n".join(rows)


def _part_about(level_crumb: str, part: Part, type_: str, data: Any, channels: Channels | None) -> str:
    fam = pages.family(type_)
    facts = contract_facts(type_)
    out = [f"## {pages.ICONS.get(fam, '•')} {part.name}", f"**{type_}** · `{level_crumb}`", ""]
    if facts is None:
        out.append(f"No robot_models Contract is keyed `{type_}`.")
    else:
        out += ["| contract | |", "|---|---|", f"| key | `{type_}` |", f"| read() | {facts['read'] or '—'} |",
                f"| command() | {facts['command'] or '— (read-only)'} |", f"| settings | {facts['settings'] or '—'} |",
                f"| calls | {', '.join(facts['calls'])} |", f"| from | {facts['from']} |", "", "### Utilities",
                "| utility | side effect | what it does |", "|---|---|---|"]  # fmt: skip
        utilities = channels.utilities if channels is not None and channels.utilities is not None else facts["utilities"]
        out += [f"| {title} (`{name}`) | `{effect}` | {summary} |" for name, title, effect, summary in utilities]
    rows = list(part.config)
    if part.joints:
        rows.insert(0, ("joints", ", ".join(part.joints)))
    if rows:
        out += ["", "### Description", "| | |", "|---|---|", *[f"| {k} | {v} |" for k, v in rows]]
    out += ["", _sources_table(data)]
    return "\n".join(out)


def _group_about(part: Part, type_: str, crumb: str, data: Any) -> str:
    fam = pages.family(type_)
    out = [f"## {pages.ICONS.get(fam, '•')} {part.name}", f"**{type_}** · `{crumb}`", "",
           "### Tabs (its own page, then each child's page)", "| tab | part | type |", "|---|---|---|"]  # fmt: skip
    for seg, child in segments(part):
        out.append(f"| {seg} | {child.name} | {type_of(child)} |")
    out += ["", f"{len(part.leaves())} parts below.", "", _sources_table(data)]
    return "\n".join(out)


def _error_vs_command(rec: rr.RecordingStream, base: str, joint: str, joint_type: str, leaf: str, k: int,
                      data: Any) -> None:  # fmt: skip
    """One source, no reference: the tracking error is each source minus its command (where both exist)."""
    from robot_dashboards.robot_viewer import _scale, _send, _shade

    scale = _scale(joint_type, "position")
    for source in data.order:
        got, cmd = data.measured[source].get(joint), data.commanded[source].get(joint)
        if got is None or cmd is None or got.position is None or cmd.position is None:
            continue
        inside = (got.t >= cmd.t[0]) & (got.t <= cmd.t[-1])
        error = np.where(inside, got.position - np.interp(got.t, cmd.t, cmd.position), np.nan) * scale
        _send(rec, f"{base}/error{leaf}/{source}", got.t, error,
              rr.SeriesLines(colors=[_shade(data.colours[source], k)], widths=[2.0], names=[f"{source} − command"]))


def _log_spectra(rec: rr.RecordingStream, root: str, rows: Sequence[tuple], data: Any) -> None:
    """A cube per row, ``(t, frame)`` or ``(t, source, frame)``, `frame` robot_models' SpectralFrame (or anything with
    ``.data`` (lines, pixels, bands) and ``.wavelengths`` in metres): its centre pixel's spectrum, bar per band."""
    for row in sorted(rows, key=lambda r: float(r[0])):
        t, source, frame = (row[0], "real", row[1]) if len(row) == 2 else row
        cube = np.asarray(frame.data, dtype=np.float64)
        centre = cube[cube.shape[0] // 2, cube.shape[1] // 2]
        rec.set_time(TIMELINE, duration=float(t))
        colour = data.colours.get(source, (200, 200, 200))
        rec.log(f"{root}/read/spectrum/{source}",
                rr.BarChart(centre, abscissa=np.asarray(frame.wavelengths, dtype=np.float64) * 1e9, color=colour))


def _log_camera(rec: rr.RecordingStream, root: str, part: Part, type_: str, data: Any,
                spectra: Sequence[tuple] = ()) -> None:  # fmt: skip
    """Every source's frames side by side in one 2D space (an x offset each, labelled), and a cube's spectrum."""
    if spectra:
        _log_spectra(rec, root, [r for r in spectra if len(r) == 2 or r[1] in data.order], data)
    have = [s for s in data.order if part.name in data.images[s]]
    if not have:
        rec.log(f"{root}/image/missing", rr.Points2D([[0.0, 0.0]], labels=[f"no source recorded a stream named "
                                                                          f"{part.name!r} (an ImageTrajectory)"],
                                                     show_labels=True), static=True)  # fmt: skip
        return
    x = 0.0
    for source in have:
        traj = data.images[source][part.name]
        frames = np.asarray(traj.frames)
        h, w = frames.shape[1], frames.shape[2]
        rec.log(f"{root}/image/{source}", rr.Transform3D(translation=[x, 0.0, 0.0]), static=True)
        rec.log(f"{root}/image/{source}/label", rr.Points2D([[w / 2, -max(4.0, h * 0.04)]], labels=[source],
                                                            colors=[data.colours[source]], radii=[0.5],
                                                            show_labels=True), static=True)  # fmt: skip
        for t, frame in zip(np.asarray(traj.t, dtype=np.float64), frames, strict=True):
            rec.set_time(TIMELINE, duration=float(t))
            if frame.dtype.kind == "f":  # a band or a depth map: scaled to grey over the whole stream, so frames compare
                lo, hi = float(np.nanmin(frames)), float(np.nanmax(frames))
                image = rr.Image(((frame - lo) / ((hi - lo) or 1.0) * 255).astype(np.uint8))
            else:
                image = rr.Image(frame)
                image = image.compress(jpeg_quality=85) if frame.ndim == 3 and frame.dtype == np.uint8 else image
            rec.log(f"{root}/image/{source}/frame", image)
        x += w * 1.08


def _log_part(rec: rr.RecordingStream, root: str, crumb: str, part: Part, type_: str, data: Any,
              channels: Channels | None, spectra: Sequence[tuple] = ()) -> None:  # fmt: skip
    hidden = frozenset(getattr(data, "hidden", ()))
    from robot_dashboards.robot_viewer import _entity, _log_joint

    rec.log(f"{root}/about", rr.TextDocument(_part_about(crumb, part, type_, data, channels),
                                             media_type="text/markdown"), static=True)  # fmt: skip
    if part.kind == "camera":
        _log_camera(rec, root, part, type_, data, spectra)
    else:
        fingers = part.kind == "gripper"
        for k, joint in enumerate(part.joints):
            joint_type = part.joint_types.get(joint, "revolute")
            _log_joint(rec, f"{root}/read", joint, joint_type, k if fingers else None, data)
            if not (data.reference is not None and len(data.order) >= 2):
                _error_vs_command(rec, f"{root}/read", joint, joint_type, f"/{_entity(joint)}" if fingers else "",
                                  k, data)  # fmt: skip
    log_channels(rec, root, channels, hidden)


def _channels_for(channels: Mapping[str, Channels] | None, path: str, part: Part, tree: Part) -> Channels | None:
    if not channels:
        return None
    if path in channels:
        return channels[path]
    if part.name in channels and sum(1 for _, p in tree.walk() if p.name == part.name) == 1:
        return channels[part.name]
    return None


def _check_channels(channels: Mapping[str, Channels] | None, tree: Part) -> None:
    if not channels:
        return
    paths = {p for p, _ in tree.walk()}
    names = [p.name for _, p in tree.walk()]
    unknown = [k for k in channels if k not in paths and names.count(k) != 1]
    if unknown:
        raise KeyError(f"channels for {unknown}: no such part (keys are tree paths, or a part name used once)")


def _write_level(out: Path, level: Level, tree: Part, data: Any, channels: Mapping[str, Channels] | None,
                 urdf: Path | None, spectra: Mapping[str, Sequence[tuple]] | None = None) -> Path:  # fmt: skip
    from robot_dashboards.robot_viewer import _log_arms

    rec = rr.RecordingStream(level.application_id, recording_id=level.recording_id)
    rec.save(str(out))
    rec.send_recording_name(level.crumb)
    # WHY the blueprint first: sent after megabytes of data, the web viewer drew its own heuristic layout for seconds
    rec.send_blueprint(level.blueprint(), make_active=True, make_default=True)

    def visit(part: Part, path: str, root: str, crumb: str) -> list[str]:
        """Log one part (or a group and everything below it); returns the settings read back below, for the group's
        own settings document."""
        if part.kind != "group":
            ch = _channels_for(channels, path, part, tree)
            _log_part(rec, root, crumb, part, type_of(part), data, ch, (spectra or {}).get(path)
                      or (spectra or {}).get(part.name, ()))  # fmt: skip
            if ch is None or not ch.settings:
                return []
            t, values = max(ch.settings, key=lambda r: float(r[0]))
            return [f"| {crumb.split(' › ', 1)[-1] if ' › ' in crumb else crumb} | `{k}` | {_value(v)} | {float(t):.2f} s |"
                    for k, v in dict(values).items()]
        rows: list[str] = []
        for seg, child in segments(part):
            rows += visit(child, f"{path}/{child.name}" if path else child.name, f"{root}/{seg}", f"{crumb} › {seg}")
        about = _group_about(part, type_of(part, root=path == ""), crumb, data)
        rec.log(f"{root}/about", rr.TextDocument(about, media_type="text/markdown"), static=True)
        text = ("| part | field | value | read at |\n|---|---|---|---|\n" + "\n".join(rows) if rows
                else "Not read back for any part below, in this run.")
        rec.log(f"{root}/settings", rr.TextDocument(f"**Settings below** · each part's last read-back\n\n{text}",
                                                    media_type="text/markdown"), static=True)  # fmt: skip
        return rows

    visit(level.part, level.path, pages.ROOT, level.crumb)
    if level.shape.has_3d:
        if urdf is not None:
            rec.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
            _log_arms(rec, urdf, data)
    rec.flush()
    rec.disconnect()
    return out


class _Tier:
    """A `Sources` plus the run's sources this tier leaves out (`hidden`)."""

    def __init__(self, data: Any, hidden: frozenset[str]) -> None:
        self._data, self.hidden = data, hidden

    def __getattr__(self, name: str) -> Any:
        return getattr(self._data, name)


@dataclass
class Site:
    """What `save_levels` wrote: the levels, the Contents markdown, the files (contents.rrd first) and their URLs."""

    out_dir: Path
    levels: list[Level]
    contents: str
    files: list[Path]
    link_base: str
    port: int
    title: str = ""
    extra: dict = field(default_factory=dict)

    def url(self, level: Level) -> str:
        return f"{self.link_base}{level.file_name}"

    def file_for(self, url: str) -> Path:
        if not url.startswith(self.link_base):
            raise ValueError(f"{url!r} is not served from {self.link_base}")
        return self.out_dir / url[len(self.link_base):]

    @property
    def urls(self) -> list[str]:
        return [f"{self.link_base}{f.name}" for f in self.files]


def save_levels(out_dir: str | Path, description: Any, run: Any, *, channels: Mapping[str, Channels] | None = None,
                sources: Sequence[str] | None = None, reference: str | None = None,
                colours: Mapping[str, tuple[int, int, int]] | None = None, urdf: str | Path | None = None,
                at: str | None = None, port: int = DEFAULT_PORT, title: str = "",
                spectra: Mapping[str, Sequence[tuple]] | None = None) -> Site:  # fmt: skip
    """Write contents.rrd and one .rrd per level (module docstring) into `out_dir`, plus viewer.json for `serve`.

    `channels`: {tree path or part name: Channels}, each part's standard channels (channels.py). `spectra`: {camera
    path or name: [(t, source, SpectralFrame)]}, a hyperspectral camera's cubes (robot_msgs has no cube stream).

    `port`: where `serve` will put the files; the Contents links name ``http://127.0.0.1:<port>/<file>``."""
    from robot_dashboards.robot_viewer import _urdf_path, sources_of

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tree = parts_of(description)
    _check_channels(channels, tree)
    data = sources_of(run, sources=sources, reference=reference, colours=colours)
    # WHY a tier hides a source's channel rows too: "twin vs real" must not show the analytical model's diagnostics
    data = _Tier(data, frozenset(run.recordings) - set(data.order))
    path3d = _urdf_path(description, urdf)
    found = levels(tree, at=at, has_3d=path3d is not None)
    link_base = f"http://127.0.0.1:{port}/"
    name = title or getattr(run, "title", "") or tree.name
    # WHY only the files the last save listed: the folder may hold anything else; a level that left the tree must not
    # linger in what `serve` loads
    manifest = out / MANIFEST
    if manifest.exists():
        for old in json.loads(manifest.read_text()).get("files", []):
            (out / old).unlink(missing_ok=True)
    written = [_write_level(out / lv.file_name, lv, tree, data, channels, path3d, spectra) for lv in found]
    markdown = contents_markdown(found, lambda lv: f"{link_base}{lv.file_name}", title=found[0].crumb)
    rec = rr.RecordingStream(CONTENTS_APP, recording_id=CONTENTS_RECORDING)
    rec.save(str(out / "contents.rrd"))
    rec.send_recording_name(f"Contents · {found[0].crumb}")
    rec.send_blueprint(pages.contents_blueprint(), make_active=True, make_default=True)
    rec.log("/contents", rr.TextDocument(markdown, media_type="text/markdown"), static=True)
    rec.flush()
    rec.disconnect()
    files = [out / "contents.rrd", *written]
    manifest.write_text(json.dumps({"port": port, "title": name, "files": [f.name for f in files],
                                    "levels": [{"path": lv.path, "type": lv.type, "application_id": lv.application_id,
                                                "file": lv.file_name} for lv in found]}, indent=1))  # fmt: skip
    return Site(out, found, markdown, files, link_base, port, name)


def tab_titles(level: Level) -> list[str]:
    """A group level's tabs, in order (its own page first); [] for a part, whose page has none."""
    import rerun.blueprint as rrb

    root = level.blueprint().root_container
    return [str(c.name) for c in root.contents] if isinstance(root, rrb.Tabs) else []
