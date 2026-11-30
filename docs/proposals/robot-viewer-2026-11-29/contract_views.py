"""V5's stand-in for a `robot_models/interfaces/views.py`: each part type's standard page declared as DATA beside its
Contract, so "each robot model has a standard viewer for itself" (Zach, 2026-11-29) without robot_models importing a
viewer. Standard library only: build.py plants this file into a copy of robot_models and runs robot_models' own
import-direction checker (tests/test_import_direction.py `violations`) over it; robot_dashboards renders it.

A page is a list of stream panes (what of `read()` to plot, or an image, a spectrum, a 3D body) plus the standard
channels every part answers (status, diagnostics, events, logs, settings, about), which no type may drop.
"""

from __future__ import annotations

from dataclasses import dataclass

CHANNELS = ("status", "health", "events", "diagnostics", "logs", "settings", "about")
"""What every page shows, from the Contract's standard surfaces: status() and diagnostics() over time, utility calls
and configure as events, the driver's logs, settings() as read back, and the contract itself."""


@dataclass(frozen=True)
class Pane:
    """One stream pane. `kind`: plot (fields of read() / command()), image, spectrum, body_3d, subtree_error."""

    kind: str
    fields: tuple[str, ...] = ()
    title: str = ""


@dataclass(frozen=True)
class ViewSpec:
    """A part type's page: its stream panes, then the standard channels. `subtree`: the channels gather every part
    below (a group); `body_3d`: the type draws its body in 3D when it has one."""

    key: str
    panes: tuple[Pane, ...]
    subtree: bool = False
    channels: tuple[str, ...] = CHANNELS


_GROUP = (Pane("body_3d", title="3D"), Pane("subtree_error", ("position.error",), "tracking error ° (every servo below)"))

VIEWS: dict[str, ViewSpec] = {
    "servo": ViewSpec("servo", (
        Pane("plot", ("position.command", "position.state"), "position ° · command ··· state —"),
        Pane("plot", ("velocity",), "velocity °/s"),
        Pane("plot", ("effort",), "effort N·m"),
        Pane("plot", ("position.error", "temperature"), "tracking error ° · temperature °C"),
    )),
    "camera/rgb": ViewSpec("camera/rgb", (Pane("image", title="image (colour)"), Pane("plot", ("exposure",), "exposure ms"))),
    "camera/rgbd": ViewSpec("camera/rgbd", (Pane("image", title="image (colour)"),
                                            Pane("plot", ("depth_centre",), "depth m"))),
    "camera/hyperspectral": ViewSpec("camera/hyperspectral", (Pane("image", title="band (middle wavelength)"),
                                                              Pane("spectrum", title="spectrum at the centre pixel (nm)"))),
    "gripper": ViewSpec("gripper", (Pane("plot", ("width",), "width mm · command ··· state —"),
                                    Pane("plot", ("force",), "grip force N"))),
    "conveyor": ViewSpec("conveyor", (Pane("plot", ("speed",), "belt speed m/s · command ··· state —"),
                                      Pane("plot", ("travel",), "travel m"))),
    "encoder": ViewSpec("encoder", (Pane("plot", ("angle",), "drum angle °"),)),
    "arm": ViewSpec("arm", _GROUP, subtree=True),
    "station": ViewSpec("station", _GROUP, subtree=True),
    "group": ViewSpec("group", _GROUP[1:], subtree=True),
    "cell": ViewSpec("cell", _GROUP, subtree=True),
}


def spec_for(key: str) -> ViewSpec:
    """The page of a Contract key (`servo`, `camera/rgbd`, ...) or a tree level (`arm`, `cell`)."""
    try:
        return VIEWS[key]
    except KeyError:
        raise KeyError(f"no view declared for {key!r}; declared: {sorted(VIEWS)}") from None
