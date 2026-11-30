"""The robot viewer: one read-only Rerun page per robot, its tabs composed from the robot description, every backend of
one run overlaid on each joint's plots.

    from robot_dashboards import robot_viewer as rv

    rv.show(rd, run, urdf="pendulum.urdf")                  # the desktop viewer
    rv.save("e001.rrd", rd, run, urdf="pendulum.urdf")      # the same page, blueprint inside
    rv.save(..., sources=("real", "mujoco_twin"))           # a comparison tier: calibrated twin vs real

    site = rv.save_levels("out/", rd, run, channels={...})  # THE viewer (round 2026-11-29, V4 + V2): one recording per
    rv.serve("out/")                                        # level, a Contents page, V2's tabs inside each group (levels.py)

Two ways to look at one run. ``save_levels`` / ``serve`` (levels.py, pages.py, channels.py) write one recording per level
of the hardware tree, its application id its part type (one page per robot_models Contract key), with full visibility on
every page (streams, status/health, events, diagnostics/logs, settings, contract and utilities) and a Contents page
linking every level by part type → part and by the tree. ``save`` / ``show`` below are the earlier single page.

``rd`` is any description `parts_of` reads (a RobotDescription, a URDF path, a component tree, or a `Part`); ``run`` is
a robot_msgs ``compare.Run``: one ``Recording`` per source (``real``, ``mujoco_twin``, ``analytical``, ...), each with
its streams (``ServoStateTrajectory`` / ``JointTrajectory`` measured, ``ServoCommandTrajectory`` commanded,
``ImageTrajectory`` per camera, named as the camera part).

The page (Zach, 2026-11-28/29; the default of the 2026-11-28 babble round: V2's tabs built from the description tree,
plus V1's big per-joint plots and its Config tab):

- the URDF on the left, one arm per source in that source's colour, laid over each other (robot_msgs' recipe: Rerun's
  own URDF loader, a transform entity per joint);
- on the right one tab per top-level part; a part that nests parts gets a tab of its children's views (layout.py);
- every part kind has ONE stock view: servo = position / velocity / effort, command vs measured, and the position
  error against the reference source; camera = its image per source side by side; gripper = its fingers overlaid;
  conveyor = belt speed and travel;
- **overlay for comparison** (Zach, 2026-11-29: "see all of the different sensor streams in rerun... overlayed/set up
  for comparison"): every source of a joint on one plot, one colour per source across the whole page, the command once
  when every source ran the same one. ``sources=`` picks the tier: sims vs each other, sims vs real, twin vs real;
- a Config tab: the sources (what each backend is) and each part's read-only description rows.

Entity layout: ``/robot/<part path>/<signal>[/<finger>]/<source>`` (signal: position, velocity, effort, error),
``/robot/<part path>/<signal>/command[_<source>]``, ``/robot/<camera path>/image/<source>``, ``/world/<source>/robot``
the arm, ``/config/<doc>`` the Config tab's documents. Angles in degrees, prismatic travel in metres.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from robot_msg_viz import TIMELINE
from robot_msg_viz._engine import part as _entity

from robot_dashboards.robot_viewer.layout import blueprint as _blueprint
from robot_dashboards.robot_viewer.layout import label as _label
from robot_dashboards.robot_viewer.layout import tab_names as _tab_names
from robot_dashboards.robot_viewer.tree import Part, parts_of

# the per-level viewer (levels.py): one recording per level, a Contents page, V2's tabs inside a group
from robot_dashboards.robot_viewer.channels import Channels  # noqa: E402
from robot_dashboards.robot_viewer.pages import PAGES, application_id_of  # noqa: E402

__all__ = ["PAGES", "Channels", "Level", "Part", "Site", "Sources", "application_id_of", "blueprint", "family_title",
           "joints_without_view", "levels", "parts_of", "run_of", "save", "save_levels", "serve", "show", "sources_of",
           "tab_names", "tab_titles"]

DEG = 180.0 / np.pi
# One colour per source, the same on every plot and arm. WHY these: the first four are hardware_interface_agent's E001
# palette (real white, twin green, remote blue, frictionless orange), the rest distinct hues, never a shade of another.
NAMED_COLOURS = {
    "real": (235, 235, 240), "mujoco_twin": (95, 200, 120), "twin": (95, 200, 120), "remote": (90, 150, 255),
    "mujoco_frictionless": (255, 160, 60), "analytical": (200, 120, 230), "kinematic": (80, 210, 215),
    "mujoco": (255, 160, 60), "target": (150, 150, 150),
}  # fmt: skip
CYCLE = [(255, 160, 60), (90, 150, 255), (200, 120, 230), (80, 210, 215), (240, 90, 90), (230, 200, 70),
         (95, 200, 120), (255, 120, 190)]  # fmt: skip
COMMAND = (255, 220, 120)


@dataclass(frozen=True)
class Signal:
    t: np.ndarray
    position: np.ndarray | None = None
    velocity: np.ndarray | None = None
    effort: np.ndarray | None = None
    max_effort: np.ndarray | None = None


@dataclass(frozen=True)
class Sources:
    """A run read per source: measured and commanded per joint, frames per camera, and what each source is."""

    order: tuple[str, ...]
    measured: Mapping[str, Mapping[str, Signal]]  # source -> joint -> measured
    commanded: Mapping[str, Mapping[str, Signal]]  # source -> joint -> command
    images: Mapping[str, Mapping[str, Any]]  # source -> camera name -> ImageTrajectory
    titles: Mapping[str, str]
    reference: str | None
    colours: Mapping[str, tuple[int, int, int]]


def _column(traj: Any, field: str, index: int) -> np.ndarray | None:
    values = getattr(traj, field, None)
    return None if values is None else np.asarray(values, dtype=np.float64)[:, index]


def sources_of(run: Any, *, sources: Sequence[str] | None = None, reference: str | None = None,
               colours: Mapping[str, tuple[int, int, int]] | None = None) -> Sources:  # fmt: skip
    """Read a robot_msgs ``Run`` (``.recordings``: source -> Recording) into per-joint signals.

    `sources` picks and orders them (the comparison tier); `reference` is what the error plots subtract (default: "real"
    when present, else the first source)."""
    from robot_msgs.trajectory import ImageTrajectory, JointTrajectory, ServoCommandTrajectory, ServoStateTrajectory

    recordings = dict(run.recordings)
    order = tuple(sources) if sources else tuple(recordings)
    unknown = [s for s in order if s not in recordings]
    if unknown:
        raise KeyError(f"no source {unknown} in run {getattr(run, 'name', '')!r}; it has {list(recordings)}")
    measured: dict[str, dict[str, Signal]] = {}
    commanded: dict[str, dict[str, Signal]] = {}
    images: dict[str, dict[str, Any]] = {}
    titles: dict[str, str] = {}
    for source in order:
        rec = recordings[source]
        meta = dict(getattr(rec.header, "meta", {}) or {})
        titles[source] = str(meta.get("backend", meta.get("title", "")))
        mine, cmd, frames = {}, {}, {}
        # WHY servo states first: a ServoState carries effort, a JointTrajectory of the same joint may not
        streams = sorted(rec.streams.items(), key=lambda kv: not isinstance(kv[1], ServoStateTrajectory))
        for name, traj in streams:
            if isinstance(traj, ImageTrajectory):
                frames[name] = traj
                continue
            if not isinstance(traj, (ServoStateTrajectory, JointTrajectory, ServoCommandTrajectory)):
                continue
            t = np.asarray(traj.t, dtype=np.float64)
            for i, joint in enumerate(traj.joint_names):
                if isinstance(traj, ServoCommandTrajectory):
                    cmd[joint] = Signal(t, _column(traj, "positions", i), _column(traj, "velocities", i),
                                        _column(traj, "feedforward_effort", i), _column(traj, "max_effort", i))  # fmt: skip
                elif joint not in mine:
                    velocity = _column(traj, "velocities", i)
                    position = _column(traj, "positions", i)
                    if velocity is None and position is not None and len(t) > 1:
                        velocity = np.gradient(position, t)
                    mine[joint] = Signal(t, position, velocity, _column(traj, "effort", i))
        measured[source], commanded[source], images[source] = mine, cmd, frames
    if reference is None:
        reference = "real" if "real" in order else (order[0] if order else None)
    palette: dict[str, tuple[int, int, int]] = {}
    spare = iter(c for c in CYCLE if c not in {NAMED_COLOURS.get(s) for s in order})
    for source in order:
        palette[source] = (colours or {}).get(source) or NAMED_COLOURS.get(source) or next(spare, (200, 200, 200))
    return Sources(order, measured, commanded, images, titles, reference if reference in order else None, palette)


# ── logging ────────────────────────────────────────────────────────────────────────────────────────────────────────


def _scale(kind: str, signal: str) -> float:
    """Degrees for angles (Zach: angles on screen in degrees), SI otherwise."""
    return 1.0 if signal == "effort" or kind == "prismatic" else DEG


def _send(rec: rr.RecordingStream, entity: str, t: np.ndarray, values: np.ndarray | None, style: Any) -> bool:
    if values is None:
        return False
    keep = np.isfinite(values)
    if not keep.any():
        return False
    rec.log(entity, style, static=True)
    rec.send_columns(entity, indexes=[rr.TimeColumn(TIMELINE, duration=t[keep])],
                     columns=rr.Scalars.columns(scalars=values[keep]))  # fmt: skip
    return True


def _same(signals: list[Signal], field: str) -> bool:
    arrays = [(s.t, getattr(s, field)) for s in signals]
    if any(v is None for _, v in arrays):
        return False
    t0, v0 = arrays[0]
    return all(len(t) == len(t0) and np.allclose(t, t0) and np.allclose(v, v0, equal_nan=True) for t, v in arrays[1:])


def _shade(colour: tuple[int, int, int], k: int) -> tuple[int, int, int]:
    """A gripper's second finger: the source's colour, darker (so fingers differ, sources still read by hue)."""
    f = 1.0 - 0.35 * k
    return tuple(int(c * f) for c in colour)  # type: ignore[return-value]


def _log_joint(rec: rr.RecordingStream, base: str, joint: str, joint_type: str, finger: int | None,
               data: Sources) -> None:  # fmt: skip
    leaf = f"/{_entity(joint)}" if finger is not None else ""
    tag = f"{_label(joint)} · " if finger is not None else ""
    k = finger or 0
    for signal in ("position", "velocity", "effort"):
        scale = _scale(joint_type, signal)
        for source in data.order:
            got = data.measured[source].get(joint)
            if got is None:
                continue
            _send(rec, f"{base}/{signal}{leaf}/{source}", got.t, None if getattr(got, signal) is None
                  else getattr(got, signal) * scale,
                  rr.SeriesLines(colors=[_shade(data.colours[source], k)], widths=[2.0], names=[f"{tag}{source}"]))
        commands = [data.commanded[s][joint] for s in data.order if joint in data.commanded[s]]
        field = signal
        if not commands:
            continue
        owners = [s for s in data.order if joint in data.commanded[s]]
        shared = len(commands) == 1 or _same(commands, field)
        for source, command in (zip(["command"], commands[:1]) if shared else zip(owners, commands)):
            name = "command" if shared else f"command_{source}"
            colour = COMMAND if shared else data.colours[source]
            values = getattr(command, field)
            _send(rec, f"{base}/{signal}{leaf}/{name}", command.t, None if values is None else values * scale,
                  rr.SeriesLines(colors=[_shade(colour, k)], widths=[1.2], names=[f"{tag}{name}"],
                                 interpolation_mode="StepAfter"))  # fmt: skip
        if signal == "effort" and commands[0].max_effort is not None:
            cap = commands[0].max_effort
            _send(rec, f"{base}/effort{leaf}/cap", commands[0].t, cap,
                  rr.SeriesLines(colors=[(150, 150, 150)], widths=[1.0], names=[f"{tag}cap"],
                                 interpolation_mode="StepAfter"))  # fmt: skip
    ref = data.measured.get(data.reference or "", {}).get(joint)
    if ref is None or ref.position is None:
        return
    scale = _scale(joint_type, "position")
    for source in data.order:
        got = data.measured[source].get(joint)
        if source == data.reference or got is None or got.position is None:
            continue
        # WHY on the source's own clock, only where the reference ran: the real run is often shorter than a sim's
        inside = (got.t >= ref.t[0]) & (got.t <= ref.t[-1])
        error = np.where(inside, got.position - np.interp(got.t, ref.t, ref.position), np.nan) * scale
        _send(rec, f"{base}/error{leaf}/{source}", got.t, error,
              rr.SeriesLines(colors=[_shade(data.colours[source], k)], widths=[2.0],
                             names=[f"{tag}{source} − {data.reference}"]))  # fmt: skip


def _log_images(rec: rr.RecordingStream, base: str, name: str, data: Sources) -> None:
    for source in data.order:
        traj = data.images[source].get(name)
        if traj is None:
            continue
        for t, frame in zip(np.asarray(traj.t, dtype=np.float64), np.asarray(traj.frames), strict=True):
            rec.set_time(TIMELINE, duration=float(t))
            image = rr.Image(frame)
            rec.log(f"{base}/image/{source}", image.compress(jpeg_quality=85) if frame.ndim == 3 else image)


def _config_docs(tree: Part, data: Sources) -> dict[str, str]:
    rows = ["### Sources", "", "| source | colour | what it is | role |", "|---|---|---|---|"]
    for source in data.order:
        r, g, b = data.colours[source]
        role = "reference (errors are against it)" if source == data.reference else ""
        rows.append(f"| **{source}** | rgb({r},{g},{b}) | {data.titles.get(source, '') or '—'} | {role} |")
    docs = {"sources": "\n".join(rows)}
    for path, part in tree.walk():
        if part.config:
            body = [f"### {path} · {part.kind}", "", "| | |", "|---|---|"]
            body += [f"| {k} | {v} |" for k, v in part.config]
            top = path.split("/")[0] if "/" in path else "_root"
            docs[top] = docs.get(top, "") + ("\n\n" if top in docs else "") + "\n".join(body)
    return docs


def _write(rec: rr.RecordingStream, tree: Part, data: Sources, urdf: str | Path | None) -> None:
    rec.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for path, part in tree.leaves():
        base = f"/robot/{path}"
        if part.kind == "camera":
            if any(part.name in data.images[s] for s in data.order):
                _log_images(rec, base, part.name, data)
            else:
                rec.log(f"{base}/missing", rr.TextDocument(
                    f"**{path}** is in the description, but no source in this run recorded a stream named "
                    f"`{part.name}` (an ImageTrajectory).", media_type="text/markdown"), static=True)
            continue
        fingers = part.kind == "gripper"
        for k, joint in enumerate(part.joints):
            _log_joint(rec, base, joint, part.joint_types.get(joint, "revolute"), k if fingers else None, data)
    for doc, text in _config_docs(tree, data).items():
        rec.log(f"/config/{doc}", rr.TextDocument(text, media_type="text/markdown"), static=True)
    if urdf is not None:
        _log_arms(rec, Path(urdf), data)


def _log_arms(rec: rr.RecordingStream, urdf: Path, data: Sources) -> None:
    """One arm per source, in its colour, all at the origin: where they part is where the backends disagree."""
    from robot_dashboards.dashboards._motion_state_helpers import log_arm

    for source in data.order:
        joints = data.measured[source]
        if not joints:
            continue
        alpha = 255 if source == data.reference else 150
        tree = log_arm(rec, urdf, source, (*data.colours[source], alpha))
        for joint in tree.joints():
            entity = f"/world/{source}/robot/joint_transforms/{_entity(joint.name)}"
            if joint.joint_type == "fixed":
                continue  # log_arm drew it
            if joint.name not in joints or joints[joint.name].position is None:
                # WHY at zero, not left out: a joint nobody measures (a five-bar's passive one) still links its child
                rec.log(entity, joint.compute_transform(0.0, clamp=False), static=True)
                continue
            got = joints[joint.name]
            rec.send_columns(entity, indexes=[rr.TimeColumn(TIMELINE, duration=got.t)],
                             columns=joint.compute_transform_columns(got.position.tolist(), clamp=False))  # fmt: skip


# ── the public calls ───────────────────────────────────────────────────────────────────────────────────────────────


def _urdf_path(description: Any, urdf: str | Path | None) -> Path | None:
    if urdf is not None:
        return Path(urdf)
    if isinstance(description, (str, Path)) and str(description).endswith(".urdf"):
        return Path(description)
    to_urdf = getattr(description, "to_urdf_string", None)
    if callable(to_urdf):
        # WHY a file: Rerun's URDF loader reads a path; the description's meshes are absolute, so any folder works
        out = Path(tempfile.mkdtemp(prefix="robot_viewer_")) / f"{getattr(description, 'name', 'robot')}.urdf"
        out.write_text(to_urdf(), encoding="utf-8")
        return out
    return None


def blueprint(description: Any, run: Any, *, sources: Sequence[str] | None = None, urdf: str | Path | None = None,
              reference: str | None = None, title: str = "", active_tab: int = 0) -> rrb.Blueprint:  # fmt: skip
    tree = parts_of(description)
    data = sources_of(run, sources=sources, reference=reference)
    return _blueprint(tree, data, has_3d=_urdf_path(description, urdf) is not None, title=title, active_tab=active_tab)


def recording(description: Any, run: Any, *, sources: Sequence[str] | None = None, urdf: str | Path | None = None,
              reference: str | None = None, colours: Mapping[str, tuple[int, int, int]] | None = None,
              title: str = "", active_tab: int = 0, application_id: str | None = None) -> tuple[rr.RecordingStream, rrb.Blueprint]:  # fmt: skip
    tree = parts_of(description)
    data = sources_of(run, sources=sources, reference=reference, colours=colours)
    path = _urdf_path(description, urdf)
    rec = rr.RecordingStream(application_id or f"robot_viewer_{tree.name}")
    page = _blueprint(tree, data, has_3d=path is not None, title=title or getattr(run, "title", ""),
                      active_tab=active_tab, eye=_eye(path, data) if path is not None else None)  # fmt: skip
    return rec, page


def _eye(urdf: Path, data: Sources) -> Any:
    """A camera on the whole robot as the reference source moves (every link origin it passes through)."""
    from robot_dashboards.dashboards._motion_state_helpers import eye, forward_kinematics, urdf_tree

    joints = data.measured.get(data.reference or "", {})
    known = {j.name for j in urdf_tree(str(urdf)).joints()}
    names = tuple(j for j, s in joints.items() if j in known and s.position is not None)
    if names:
        t = joints[names[0]].t
        pick = np.unique(np.linspace(0, len(t) - 1, 12).round().astype(int))
        q = np.stack([np.interp(t[pick], joints[n].t, joints[n].position) for n in names], axis=1)
    else:
        names, q = (), np.zeros((1, 0))
    poses = forward_kinematics(urdf, names, q)
    points = np.concatenate([pose[:, :3, 3] for pose in poses.values()])
    return eye(np.vstack([points, np.zeros((1, 3))]), distance_radii=3.0)


def save(out: str | Path, description: Any, run: Any, **options: Any) -> Path:
    """Write the page as an .rrd with its blueprint inside (``rerun out.rrd`` opens it as laid out)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec, page = recording(description, run, **options)
    rec.save(str(out))
    rec.send_blueprint(page, make_active=True, make_default=True)
    _fill(rec, description, run, options)
    rec.flush()
    rec.disconnect()
    return out


def show(description: Any, run: Any, *, web: bool = False, **options: Any) -> rr.RecordingStream:
    """Open the page in the desktop viewer (or serve the web viewer with ``web=True``)."""
    rec, page = recording(description, run, **options)
    if web:
        url = rec.serve_grpc(default_blueprint=page)
        rr.serve_web_viewer(connect_to=url)
    else:
        rec.spawn(default_blueprint=page)
    _fill(rec, description, run, options)
    rec.flush()
    return rec


def _fill(rec: rr.RecordingStream, description: Any, run: Any, options: Mapping[str, Any]) -> None:
    tree = parts_of(description)
    data = sources_of(run, sources=options.get("sources"), reference=options.get("reference"),
                      colours=options.get("colours"))  # fmt: skip
    _write(rec, tree, data, _urdf_path(description, options.get("urdf")))


def tab_names(description: Any, run: Any, *, sources: Sequence[str] | None = None) -> list[str]:
    """The page's top-level tabs, in order: the description's top-level parts, then Config."""
    return _tab_names(parts_of(description), sources_of(run, sources=sources))


def run_of(recordings: Mapping[str, Mapping[str, Any]], *, name: str = "run", titles: Mapping[str, str] | None = None,
           title: str = "") -> Any:  # fmt: skip
    """A robot_msgs Run from ``{source: {stream name: trajectory}}`` (each source's ``backend`` title in its header)."""
    from robot_msgs.compare import Recording, Run
    from robot_msgs.std import Header

    return Run(name=name, title=title, recordings={
        source: Recording(streams=dict(streams), header=Header(meta={"backend": (titles or {}).get(source, "")}))
        for source, streams in recordings.items()})  # fmt: skip


def joints_without_view(description: Any, run: Any) -> list[str]:
    """Joints the run recorded that no part of the description shows (a description / data mismatch)."""
    tree = parts_of(description)
    shown = set(tree.joint_parts())
    data = sources_of(run)
    seen = {j for s in data.order for j in (*data.measured[s], *data.commanded[s])}
    return sorted(seen - shown)


from robot_dashboards.robot_viewer.levels import Level, Site, family_title, levels, save_levels, tab_titles  # noqa: E402
from robot_dashboards.robot_viewer.serve import serve  # noqa: E402
