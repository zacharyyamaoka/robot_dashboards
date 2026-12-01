"""Lichtblick (Foxglove Studio's open-source fork, MPL-2.0, no sign-in) as the Foxglove backdoor's local web app.

    robot-dashboard lichtblick fetch      # downloads the pinned release once (YOU run it: it is a download), checks it
    robot-dashboard serve                 # then serves it beside the dashboard; Open in Foxglove gives a Lichtblick link

Why Lichtblick: Foxglove 3.6.1 needs a signed-in account even for local files, and no Foxglove link or flag loads a
layout from a file; Lichtblick's web build opens `?ds=remote-file&ds.url=<chunk>…&layoutUrl=<layout>` with no sign-in
(the trial of 2026-11-30, its screenshot 7b). Pinned to one release, its origin and sha256 recorded in SOURCE.json
beside it; nothing here runs a downloaded file, the browser only loads its static web build from 127.0.0.1.
"""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

VERSION = "v1.31.0"  # released 2026-11-16 (github.com/lichtblick-suite/lichtblick)
REPO = "lichtblick-suite/lichtblick"
ASSET = "lichtblick-web.tar.gz"
SIZE = 40_752_745  # bytes, as the release lists it (checked before extracting)
# the digest GitHub publishes for the asset (releases API, read 2026-11-30 without downloading); a mismatch is refused
SHA256 = "53e82b04c887cba89e6cb382128943929c13eedce5e80578f4a11c98cb5610df"
HOME = Path(os.environ.get("ROBOT_DASHBOARD_LICHTBLICK", Path.home() / ".local" / "share" / "robot-dashboard" /
                           f"lichtblick-{VERSION.lstrip('v')}"))  # fmt: skip


def web_root(home: Path | None = None) -> Path | None:
    """The extracted web build (the folder holding index.html), or None when it has not been fetched."""
    home = Path(home or HOME)
    if not (home / "SOURCE.json").is_file():
        return None
    found = sorted(home.glob("web/**/index.html"), key=lambda p: len(p.parts))
    return found[0].parent if found else None


def extract(archive: Path, into: Path) -> Path:
    """Unpack `archive` into `into/web`, refusing any member that would land outside it (links, absolute paths, ..)."""
    target = (into / "web").resolve()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            dest = (target / member.name).resolve()
            if member.issym() or member.islnk() or member.isdev() or target not in [dest, *dest.parents]:
                raise ValueError(f"{archive.name}: refusing member {member.name!r} (outside the build or a link)")
        tar.extractall(target, members=members, filter="data")
    return target


def fetch(home: Path | None = None, *, archive: Path | None = None, expected: str | None = None) -> Path:
    """Download the pinned release asset with `gh` (or take `archive`, a file already on disk), check its size, unpack
    it, and record SOURCE.json (where from, which version, sha256, when, licence). Returns the web root."""
    home = Path(home or HOME)
    home.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if archive is None:
            gh = shutil.which("gh")
            if not gh:
                raise FileNotFoundError("needs the GitHub CLI (gh) to download the release")
            subprocess.run([gh, "release", "download", VERSION, "-R", REPO, "-p", ASSET, "-D", tmp], check=True)
            archive = Path(tmp) / ASSET
            if archive.stat().st_size != SIZE:
                raise ValueError(f"{ASSET} is {archive.stat().st_size} bytes, the release lists {SIZE}")
            expected = expected or SHA256
        digest = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"{Path(archive).name}: sha256 {digest} is not the pinned {expected}; nothing installed")
        root = extract(Path(archive), home)
    (home / "SOURCE.json").write_text(json.dumps({
        "what": "Lichtblick web build (Foxglove Studio's MPL-2.0 fork), served locally by robot-dashboard",
        "repo": f"https://github.com/{REPO}", "version": VERSION, "asset": ASSET,
        "url": f"https://github.com/{REPO}/releases/download/{VERSION}/{ASSET}", "bytes": SIZE, "sha256": digest,
        "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "license": "MPL-2.0",
    }, indent=2))  # fmt: skip
    found = web_root(home)
    if found is None:
        raise ValueError(f"no index.html in {root}: not a Lichtblick web build")
    return found


class _Static(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, *args: object) -> None:
        pass


def serve(root: Path, port: int = 0) -> tuple[http.server.ThreadingHTTPServer, str]:
    """Serve the web build on 127.0.0.1 (a free port by default); returns the server and its base URL."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(_Static, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def main(args) -> int:
    if args.action == "fetch":
        root = fetch(archive=args.archive)
        print(f"Lichtblick {VERSION} ready at {root}; `robot-dashboard serve` now serves it (Open in Foxglove → Lichtblick)")
        return 0
    root = web_root()
    print(json.dumps({"home": str(HOME), "web_root": str(root) if root else None,
                      "source": json.loads((HOME / "SOURCE.json").read_text()) if root else None}, indent=1))  # fmt: skip
    return 0
