"""The Lichtblick backdoor without the network: a fixture tarball stands in for the release (fetch(archive=...))."""

from __future__ import annotations

import io
import json
import os
import tarfile
import urllib.request
from pathlib import Path

import pytest

os.environ["ROBOT_RUNS_LIVE"] = "off"

from robot_dashboards import lichtblick  # noqa: E402


def _tarball(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_fetch_from_a_local_archive_unpacks_and_records_where_it_came_from(tmp_path):
    archive = _tarball(tmp_path / "lichtblick-web.tar.gz", {"dist/index.html": b"<html>lichtblick</html>",
                                                            "dist/app.js": b"1"})  # fmt: skip
    root = lichtblick.fetch(tmp_path / "home", archive=archive)
    assert (root / "index.html").read_bytes() == b"<html>lichtblick</html>"
    source = json.loads((tmp_path / "home" / "SOURCE.json").read_text())
    assert source["version"] == lichtblick.VERSION and source["license"] == "MPL-2.0" and len(source["sha256"]) == 64
    assert lichtblick.web_root(tmp_path / "home") == root


def test_a_member_outside_the_build_is_refused(tmp_path):
    archive = _tarball(tmp_path / "bad.tar.gz", {"index.html": b"x", "../escape.txt": b"x"})
    with pytest.raises(ValueError, match="refusing"):
        lichtblick.fetch(tmp_path / "home", archive=archive)
    assert not (tmp_path / "escape.txt").exists()


def test_not_fetched_means_no_lichtblick(tmp_path):
    assert lichtblick.web_root(tmp_path / "nothing") is None


def test_the_dashboard_serves_it_and_open_in_foxglove_gives_a_lichtblick_link_with_the_layout(tmp_path):
    import numpy as np
    from data_recorder.runs import record
    from robot_msgs.control import ServoState

    from robot_dashboards.dashboard.server import start

    archive = _tarball(tmp_path / "lw.tar.gz", {"web/index.html": b"<html>lb</html>"})
    lichtblick.fetch(tmp_path / "home", archive=archive)
    root = tmp_path / "runs"
    with record("arm", kind="dev", deployment="cell", robot="arm", backend="real", root=root) as run:
        for k, t in enumerate(np.linspace(0, 1, 5)):
            run.log("/servo/state", ServoState(name=("j1",), position=[0.1 * k]), t=float(t))
    app = start([root], port=0, cache=tmp_path / "cache" / "viewer", lichtblick_home=tmp_path / "home")
    try:
        assert app.lichtblick_url and urllib.request.urlopen(app.lichtblick_url + "/index.html").read() == b"<html>lb</html>"
        reply = json.loads(urllib.request.urlopen(f"{app.url}api/foxglove?runs={run.run_id}&layout=joint_tracking").read())
        link = reply["lichtblick_link"]
        assert link.startswith(app.lichtblick_url + "/?ds=remote-file&ds.url=") and "&layoutUrl=" in link
        assert urllib.request.urlopen(reply["layout_url"]).status == 200
    finally:
        app.stop()


def test_an_archive_whose_sha256_is_not_the_pinned_one_installs_nothing(tmp_path):
    archive = _tarball(tmp_path / "lichtblick-web.tar.gz", {"web/index.html": b"tampered"})
    with pytest.raises(ValueError, match="not the pinned"):
        lichtblick.fetch(tmp_path / "home", archive=archive, expected=lichtblick.SHA256)
    assert lichtblick.web_root(tmp_path / "home") is None
