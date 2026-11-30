"""The viewer's description tree: one `Part` per thing that has a stock view, nested as the robot description nests.

    tree = parts_of(rd)          # rd: a RobotDescription (URDF elements + interfaces), a URDF file, a component tree,
                                 #     or an already-built Part
    tree.walk()                  # [(path, part)], paths like "front_right/shoulder_joint"

Four part kinds, one stock view each (layout.py): ``servo`` (a driven joint), ``camera``, ``gripper`` (its finger
joints), ``conveyor`` (its belt joint). Everything else is a ``group``: it has no view of its own, only its children's.

WHY derived, never hand-written (Zach, 2026-11-28: "as you compose the robotdescription so should their visualization
compose"): adding an Actuator, a Sensor or a sub-description to the description adds a part here, and so its view,
with no layout edit. Three description shapes are read, all duck-typed so this package imports none of them:

- a **component tree** (``rd.components``, each with ``id`` / ``type`` / ``parent`` / ``binds``: bam_rack_twin's
  StationDescription, hardware_interface_agent's PartTree input): the tree is stated, each sim2real type maps to a kind;
- a **RobotDescription** (bam_robot_descriptions: ``.joints``, ``.actuators``, ``.sensors``), whose ``combine`` /
  ``prefix`` composition is flat by the time it reaches us, so the tree is read back off the kinematic tree: a group
  starts where two or more branches each drive two or more joints (four arms on a rack, three grippers on a hub);
- a **URDF file**: the same, every moving non-mimic joint driven.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

KINDS = ("group", "servo", "camera", "gripper", "conveyor", "encoder")
# WHY these: robot_models.interfaces.CONTRACTS keys (a part's page is keyed by its Contract), and the inner levels
GROUP_TYPES = ("cell", "station", "arm", "group")
CAMERA_TYPES = ("camera/rgb", "camera/rgbd", "camera/hyperspectral")
DEFAULT_TYPE = {"servo": "servo", "camera": "camera/rgb", "gripper": "gripper", "conveyor": "conveyor",
                "encoder": "encoder"}
GRIPPER_WORDS = re.compile(r"finger|gripper|claw|jaw|knuckle")
CONVEYOR_WORDS = re.compile(r"belt|conveyor|drum")
CAMERA_SENSORS = ("camera", "rgbd")

# sim2real's type ids (cards/domain.py TYPE_ORDER, plus the structural ones) -> the viewer's kind; a type not here is
# an internal of its parent (a servo's motor, gearbox, driver, encoder) and lands in that part's config text.
COMPONENT_KINDS = {
    "deployment": "group", "arm": "group", "rigid_body_chain": "group", "cell": "group", "group": "group",
    "integrated_servo": "servo", "servo": "servo", "station": "group",
    "gripper": "gripper", "conveyor": "conveyor", "encoder": "encoder",
    "camera": "camera", "depth_camera": "camera", "hyperspectral_camera": "camera",
}  # fmt: skip
# the type (Contract key / level type) each sim2real component type stands for
COMPONENT_TYPES = {"deployment": "cell", "cell": "cell", "arm": "arm", "rigid_body_chain": "arm", "station": "station",
                   "group": "group", "depth_camera": "camera/rgbd", "hyperspectral_camera": "camera/hyperspectral",
                   "camera": "camera/rgb"}  # fmt: skip


@dataclass(frozen=True)
class Part:
    """One node: its name (unique among siblings), kind, children, the joints it shows, and read-only config rows."""

    name: str
    kind: str = "group"
    children: tuple[Part, ...] = ()
    joints: tuple[str, ...] = ()  # servo/conveyor: its one joint; gripper: its fingers; group: none of its own
    joint_types: Mapping[str, str] = field(default_factory=dict)  # joint -> revolute | continuous | prismatic
    frame: str = ""  # camera: the link it is mounted on
    config: tuple[tuple[str, str], ...] = ()  # (field, value) rows for the Config tab, never edited by the viewer
    # its page's key: a robot_models Contract key for a part (servo, camera/rgbd, ...), cell / station / arm / group for
    # an inner level; "" = derived (`type_of`)
    type: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"Part {self.name!r}: kind {self.kind!r} is not one of {KINDS}")
        names = [c.name for c in self.children]
        doubles = sorted({n for n in names if names.count(n) > 1})
        if doubles:
            raise ValueError(f"Part {self.name!r} has two children named {doubles}: a path must name one part")
        allowed = GROUP_TYPES if self.kind == "group" else (CAMERA_TYPES if self.kind == "camera" else
                                                            (DEFAULT_TYPE.get(self.kind),))  # fmt: skip
        if self.type and self.type not in allowed:
            raise ValueError(f"Part {self.name!r}: type {self.type!r} does not fit kind {self.kind!r} ({allowed})")

    @staticmethod
    def group(name: str, *children: Part, type: str = "") -> Part:
        """Compose by hand: ``Part.group("cell", arm, Part.camera("overhead"), type="cell")``."""
        return Part(name, "group", tuple(children), type=type)

    @staticmethod
    def servo(joint: str, joint_type: str = "revolute", name: str | None = None) -> Part:
        return Part(name or joint, "servo", joints=(joint,), joint_types={joint: joint_type})

    @staticmethod
    def camera(name: str, frame: str = "", type: str = "") -> Part:
        return Part(name, "camera", frame=frame, type=type)

    def walk(self, prefix: str = "") -> list[tuple[str, Part]]:
        """(path, part) for every node below this one, depth first; the root is not named in paths."""
        out: list[tuple[str, Part]] = []
        for child in self.children:
            path = f"{prefix}{child.name}"
            out.append((path, child))
            out += child.walk(path + "/")
        return out

    def leaves(self) -> list[tuple[str, Part]]:
        return [(p, c) for p, c in self.walk() if c.kind != "group"]

    def joint_parts(self) -> dict[str, tuple[str, Part]]:
        """joint name -> (path, part) for every joint a view shows."""
        return {joint: (path, part) for path, part in self.leaves() for joint in part.joints}

    def describe(self, depth: int = 0) -> str:
        """The tree as indented text (tests and the report print it)."""
        label = f"{'  ' * depth}{self.name} [{self.kind}]" + (f" {', '.join(self.joints)}" if self.joints and
                                                               self.kind != "servo" else "")  # fmt: skip
        return "\n".join([label, *(c.describe(depth + 1) for c in self.children)])


# ── shape 1: a component tree ──────────────────────────────────────────────────────────────────────────────────────


def _from_components(rd: Any) -> Part:
    components = list(rd.components)
    by_id = {c.id: c for c in components}
    children: dict[str | None, list[Any]] = {}
    for c in components:
        children.setdefault(c.parent if c.parent in by_id else None, []).append(c)

    def kind_of(c: Any) -> str | None:
        return COMPONENT_KINDS.get(str(c.type))

    def build(c: Any) -> Part:
        kind = kind_of(c) or "group"
        binds = dict(getattr(c, "binds", {}) or {})
        rows = [("type", str(c.type))]
        if getattr(c, "title", ""):
            rows.append(("title", str(c.title)))
        if getattr(c, "part", None):
            rows.append(("part", str(c.part)))
        for key, value in dict(getattr(c, "parameters", {}) or {}).items():
            if value is not None:
                rows.append((key, _text(value)))
        kept: list[Part] = []
        for child in children.get(c.id, []):
            # an internal (motor, gearbox, a servo's own encoder): its rows join this part's config
            if kind_of(child) is None or (kind != "group" and kind_of(child) != "camera"):
                rows.append((f"{child.id}", f"{child.type}" + (f" · {child.part}" if getattr(child, "part", None) else "")))
                continue
            kept.append(build(child))
        joints: tuple[str, ...] = ()
        if kind in ("servo", "conveyor"):
            joints = (str(binds.get("joint", c.id)),)
        elif kind == "gripper":
            joints = tuple(binds.get("joints", ()))
        return Part(str(c.id), kind, tuple(kept), joints=joints, joint_types={j: "revolute" for j in joints},
                    frame=str(binds.get("frame", "")), config=tuple(rows),
                    type=COMPONENT_TYPES.get(str(c.type), "") if kind in ("group", "camera") else "")  # fmt: skip

    roots = children.get(None, [])
    if len(roots) == 1 and (kind_of(roots[0]) or "group") == "group":
        return replace(build(roots[0]), name=str(getattr(rd, "name", roots[0].id)))
    return Part(str(getattr(rd, "name", "robot")), "group", tuple(build(r) for r in roots))


def _text(value: Any) -> str:
    magnitude = getattr(value, "value", value)
    unit = getattr(value, "unit", "")
    try:
        return f"{float(magnitude):.6g} {unit}".strip()
    except (TypeError, ValueError):
        return str(value)


# ── shape 2 and 3: a kinematic tree (a RobotDescription or a URDF file) ────────────────────────────────────────────


@dataclass(frozen=True)
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    mimic: bool = False
    rows: tuple[tuple[str, str], ...] = ()


def _joints_of_description(rd: Any) -> tuple[list[_Joint], list[str]]:
    out = []
    for name, joint in rd.joints.items():
        kind = type(joint).__name__.replace("Joint", "").lower() or "fixed"
        rows = []
        limits = [getattr(joint, a, None) for a in ("lower", "upper")]
        if all(v is not None for v in limits) and kind != "continuous":
            rows.append(("limits", _limit_text(kind, *limits)))
        for attr, unit in (("velocity", "/s"), ("effort", "")):
            value = getattr(joint, attr, None)
            if value is not None:
                rows.append((attr, f"{float(value):g}"))
        out.append(_Joint(str(name), kind, str(joint.parent), str(joint.child), getattr(joint, "mimic", None) is not None,
                          tuple(rows)))  # fmt: skip
    roots = [link for link in rd.links if link not in {j.child for j in out}]
    return out, roots


def _joints_of_urdf(path: Path) -> tuple[list[_Joint], list[str]]:
    root = ElementTree.parse(path).getroot()
    out = []
    for element in root.findall("joint"):
        kind = element.get("type", "fixed")
        limit = element.find("limit")
        rows = []
        if limit is not None and kind != "continuous" and limit.get("lower") is not None:
            rows.append(("limits", _limit_text(kind, float(limit.get("lower", 0)), float(limit.get("upper", 0)))))
        out.append(_Joint(element.get("name", ""), kind, element.find("parent").get("link"),  # type: ignore[union-attr]
                          element.find("child").get("link"), element.find("mimic") is not None, tuple(rows)))  # type: ignore[union-attr]  # fmt: skip
    links = [link.get("name", "") for link in root.findall("link")]
    return out, [link for link in links if link not in {j.child for j in out}]


def _limit_text(kind: str, lower: float, upper: float) -> str:
    if kind == "prismatic":
        return f"{lower:+.3f} … {upper:+.3f} m"
    return f"{lower * 57.29577951308232:+.0f}° … {upper * 57.29577951308232:+.0f}°"


def _common_name(joints: Iterable[str], fallback: str) -> str:
    names = list(joints)
    prefix = os.path.commonprefix(names) if len(names) > 1 else ""
    if not all(n[len(prefix):][:1] in ("", "_", "-") for n in names):  # cut back to a whole word
        prefix = prefix[: prefix.rfind("_")] if "_" in prefix else ""
    return prefix.strip("_-") or fallback


def _from_kinematics(name: str, joints: list[_Joint], roots: list[str], actuators: Mapping[str, Any],
                     sensors: Iterable[Any]) -> Part:  # fmt: skip
    moving = {j.name for j in joints if j.type != "fixed" and not j.mimic}
    # WHY actuators win when there are any: a five-bar's passive joints move but nothing drives or measures them
    driven_by = {str(a.joint): a for a in actuators.values()} if actuators else {}
    driven = set(driven_by) & moving if driven_by else moving
    by_joint = {j.name: j for j in joints}
    below: dict[str, list[_Joint]] = {}
    for j in joints:
        below.setdefault(j.parent, []).append(j)

    def count(link: str) -> int:
        return sum((j.name in driven) + count(j.child) for j in below.get(link, []))

    def links_under(link: str) -> set[str]:
        out = {link}
        for j in below.get(link, []):
            out |= links_under(j.child)
        return out

    def servo(joint: str) -> Part:
        j = by_joint[joint]
        rows = [("joint", f"{j.type} {j.parent} → {j.child}"), *j.rows]
        actuator = driven_by.get(joint)
        if actuator is not None:
            rows.append(("actuator", f"{actuator.name} · {getattr(actuator, 'driver', '')}"))
            if getattr(actuator, "gear_ratio", 1.0) != 1.0:
                rows.append(("gear ratio", f"{actuator.gear_ratio:g}"))
            if getattr(actuator, "torque_limit_nm", None):
                rows.append(("torque limit", f"{actuator.torque_limit_nm:g} N·m"))
            peak = getattr(actuator, "peak_torque_nm", None)
            if peak:
                rows.append(("peak torque", f"{peak:.3g} N·m"))
        kind = "conveyor" if CONVEYOR_WORDS.search(joint) else "servo"
        return Part(joint, kind, joints=(joint,), joint_types={joint: j.type}, config=tuple(rows))

    def gather(link: str) -> list[Part | tuple[str, str]]:
        """Walk down from `link`: servos in tree order, and a ("group", link) marker where a group starts."""
        out: list[Part | tuple[str, str]] = []
        branches = [j for j in below.get(link, []) if (j.name in driven) + count(j.child) > 0]
        big = [j for j in branches if (j.name in driven) + count(j.child) >= 2]
        split = len(big) >= 2
        for j in branches:
            if split and j in big:
                out.append(("group", j.name))
                continue
            if j.name in driven:
                out.append(servo(j.name))
            out += gather(j.child)
        return out

    def build(group_name: str, top_link: str, entry: str | None) -> Part:
        items = ([servo(entry)] if entry in driven else []) + gather(top_link)
        kids: list[Part] = []
        for item in items:
            if isinstance(item, Part):
                kids.append(item)
                continue
            j = by_joint[item[1]]
            # WHY the links' common prefix: composition by ``prefix("front_right_")`` names every link of the part
            label = _common_name(sorted(links_under(j.child)), j.child)
            taken = {group_name, *(k.name for k in kids)}
            if label in taken:  # two branches of one part (a five-bar's two cranks): name each by its first link
                label = j.child
            kids.append(build(label, j.child, j.name))
        return Part(group_name, "group", tuple(kids))

    tree = (build(name, roots[0], None) if len(roots) == 1
            else Part(name, "group", tuple(build(r, r, None) for r in roots)))  # fmt: skip
    tree = _mark_grippers(tree)
    for sensor in sensors:
        if str(getattr(sensor, "kind", "")) in CAMERA_SENSORS:
            rows = (("kind", str(sensor.kind)), ("frame", str(sensor.frame)), ("rate", f"{sensor.rate_hz:g} Hz"),
                    ("vertical FOV", f"{sensor.fovy_deg:g}°"), ("driver", str(getattr(sensor, "driver", "")) or "—"))
            kind = "camera/rgbd" if str(sensor.kind) == "rgbd" else "camera/rgb"
            tree = _attach(tree, Part(str(sensor.name), "camera", frame=str(sensor.frame), config=rows, type=kind),
                           sensor.frame)  # fmt: skip
    return tree


def _mark_grippers(part: Part) -> Part:
    """Finger-like servos are a gripper (its view overlays the fingers): a group of nothing else becomes one, and two or
    more of them at the end of an arm's chain are pulled out into a ``gripper`` part of that arm."""
    kids = tuple(_mark_grippers(c) for c in part.children)

    def finger(c: Part) -> bool:
        return c.kind == "servo" and bool(GRIPPER_WORDS.search(c.joints[0]))

    def gripper(name: str, servos: list[Part]) -> Part:
        return Part(name, "gripper", (), joints=tuple(c.joints[0] for c in servos),
                    joint_types={j: t for c in servos for j, t in c.joint_types.items()},
                    config=tuple((c.name, dict(c.config).get("joint", "")) for c in servos))  # fmt: skip

    if part.kind != "group" or not kids:
        return replace(part, children=kids)
    fingers = [c for c in kids if finger(c)]
    if len(fingers) == len(kids):
        return gripper(part.name, fingers)
    if len(fingers) >= 2:
        name = "gripper" if "gripper" not in {c.name for c in kids} else f"{part.name}_gripper"
        return replace(part, children=(*[c for c in kids if not finger(c)], gripper(name, fingers)))
    return replace(part, children=kids)


def _attach(tree: Part, camera: Part, frame: str) -> Part:
    """Put `camera` in the deepest group whose name prefixes its mount link (composition by ``prefix`` names every
    link of a part with it), else at the root."""
    for i, child in enumerate(tree.children):
        if child.kind == "group" and frame.startswith(child.name + "_"):
            kids = list(tree.children)
            kids[i] = _attach(child, camera, frame)
            return replace(tree, children=tuple(kids))
    return replace(tree, children=(*tree.children, camera))


def type_of(part: Part, root: bool = False) -> str:
    """A level's type, the key of its page: the stated one, else a part's kind's Contract key; an inner level with no
    stated type is an ``arm`` when nothing below it nests, else the ``cell`` at the root and a ``group`` inside."""
    if part.type:
        return part.type
    if part.kind != "group":
        return DEFAULT_TYPE[part.kind]
    if not any(c.kind == "group" for c in part.children):
        return "arm"
    return "cell" if root else "group"


# ── the one entry point ────────────────────────────────────────────────────────────────────────────────────────────


def parts_of(description: Any, name: str | None = None) -> Part:
    """The viewer's tree for any of the description shapes (module docstring); a `Part` passes through."""
    if isinstance(description, Part):
        return description
    if isinstance(description, (str, os.PathLike)):
        path = Path(description)
        joints, roots = _joints_of_urdf(path)
        robot = ElementTree.parse(path).getroot().get("name", path.stem)
        return _from_kinematics(name or robot, joints, roots, {}, ())
    if hasattr(description, "components"):
        tree = _from_components(description)
        return replace(tree, name=name) if name else tree
    if hasattr(description, "joints") and hasattr(description, "links"):
        joints, roots = _joints_of_description(description)
        return _from_kinematics(name or str(description.name), joints, roots,
                                dict(getattr(description, "actuators", {}) or {}),
                                dict(getattr(description, "sensors", {}) or {}).values())  # fmt: skip
    raise TypeError(
        f"parts_of takes a Part, a URDF path, a component tree (.components) or a RobotDescription (.joints, "
        f".links), got {type(description).__name__}"
    )
