"""The Robot Dashboard's server: the shell page, the run catalog as JSON, and the composed robot viewer per selection.

    from robot_dashboards.dashboard.server import start
    app = start(port=8790)          # app.url; app.stop()

Endpoints (127.0.0.1 only; standard library HTTP):

    GET  /                               the shell (static/index.html): rail, run list, the view, Ctrl+K
    GET  /api/runs.base, /api/runs.json  the run list as a data-ui .base and its rows (catalog.rows)
    GET  /api/views.json                 the rail (views.VIEWS)
    GET  /api/picks.json?since=&until=&backend=&robot=   every pick in the window (picks.report): groups, hours,
                                         failures, rows, build_s; since/until epoch s or ISO, default the last 24 h of real
    GET  /api/picks.base?view=table|chart&…   the .base the Picks view's data-ui table / chart load (data: picks.json?…)
    GET  /api/layouts?runs=a,b           every layout (standard, use-case, custom), each ready or with the reason it can't
    GET  /api/viewer?runs=a,b&layout=k   draws that layout (default: the composed robot viewer) -> {rrd, viewer_url, notes}
    GET  /api/foxglove?runs=a&layout=k   writes the Foxglove layout JSON for one run -> {layout, mcaps, argv}
    POST /api/open-in-foxglove?runs=a&layout=k   the same, then Foxglove desktop on the run's chunks (&dry=1: no launch)
    GET  /api/sources                    roots, opened folders/files and live connections
    GET  /api/catalog.json               every run with its chunk URLs, deep links and events (the Foxglove Run browser)
    POST /api/sources {path} | {url}     open a run folder, a root, .mcap file(s), or a live connection (Rerun / Foxglove)
    GET  /rrd/<key>.rrd                  a built page (CORS on: the Rerun web viewer fetches it from its own origin)
    GET  /runs/<run_id>/<file>           a run's own files, read-only, with HTTP Range + CORS (Foxglove's remote-file source)
    GET  /foxglove/layouts/<name>.json   a generated Foxglove layout (Lichtblick's layoutUrl)
    POST /api/open-in-rerun?runs=a,b&layout=k   the same page in the native Rerun viewer (D5's backdoor); &dry=1 builds only
    POST /api/keep?run=<id>&keep=1|0     pins a run (run.json `keep`, through data_recorder.runs.update)

The embedded viewer is the pinned `rerun --serve-web` (the venv's, the SDK's version), started on the first view and
stopped with the server. WHY a served web viewer in an iframe, not the npm @rerun-io/web-viewer: it is the same binary
robot_viewer.serve already proved with these pages, and it needs no network or bundler.
"""

from __future__ import annotations

import http.server
import json
import mimetypes
import os
import re
import signal
import subprocess
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlsplit

from data_recorder import runs as recorder

from robot_dashboards import layouts
from robot_dashboards.dashboard import catalog, picks, render, views
from robot_dashboards.robot_viewer.serve import _free_port, _rerun

STATIC = Path(__file__).parent / "static"
DEFAULT_PORT = 8790
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "robot-dashboard" / "viewer"

RUNS_BASE = """\
# The Robot Dashboard's run list (robot_dashboards.dashboard.server); rows from data_recorder's run/1 catalog.
data: runs.json
facets:
  - kind
  - deployment
  - backend
  - robot
  - status
properties:
  name: {displayName: Run}
  started: {displayName: Started}
  deployment: {displayName: Deployment}
  robot: {displayName: Robot}
  backend: {displayName: Backend}
  kind: {displayName: Kind}
  status: {displayName: Status}
  duration_s: {displayName: Duration (s)}
  size_mb: {displayName: Size (MB)}
  keep: {displayName: Kept}
  fault: {displayName: Fault}
  tags: {displayName: Tags}
  git: {displayName: Git}
  host: {displayName: Host}
views:
  - type: table
    name: Runs
    order: [name, started, deployment, backend, kind, status, duration_s, size_mb, keep, fault, tags, robot, git, host]
    sort:
      - {property: started, direction: DESC}
  - type: table
    name: Compact
    order: [name, backend, kind, started]
    sort:
      - {property: started, direction: DESC}
  - type: table
    name: By deployment
    groupBy: {property: deployment, direction: ASC}
    order: [name, started, backend, kind, status, duration_s, size_mb, fault]
    sort:
      - {property: started, direction: DESC}
"""


@dataclass
class App:
    roots: list[Path]
    host: str
    port: int
    cache: Path
    server: http.server.ThreadingHTTPServer | None = None
    viewer: subprocess.Popen | None = None
    viewer_port: int | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    opened: list[subprocess.Popen] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)  # what was opened this session: folders, files, connections
    lichtblick: Any = None  # the Lichtblick static server, when its build has been fetched (robot_dashboards.lichtblick)
    lichtblick_url: str | None = None

    def add_source(self, body: dict) -> dict:
        """Open a path (a run folder, a root, .mcap file(s)) or a live connection URL; returns the source."""
        if body.get("url"):
            url = str(body["url"]).strip()
            if url.startswith(("rerun+http://", "rerun://", "rerun+https://")):
                kind = "rerun"
            elif url.startswith(("ws://", "wss://")):
                kind = "foxglove"
            else:
                raise ValueError(f"{url}: a connection is a Rerun gRPC URL (rerun+http://…/proxy) or a Foxglove "
                                 "WebSocket (ws://host:8765)")  # fmt: skip
            source = {"kind": kind, "url": url, "label": body.get("label") or url}
        else:
            paths = [Path(p).expanduser() for p in (body.get("paths") or [body.get("path")]) if p]
            if not paths or not all(p.exists() for p in paths):
                raise ValueError(f"no such path: {[str(p) for p in paths if not p.exists()] or 'none given'}")
            if all(p.is_file() and p.suffix == ".mcap" for p in paths):
                folder = catalog.wrap_mcap(paths, self.cache.parent / "files")
                kind, path = "file", folder
            elif len(paths) == 1 and paths[0].is_dir() and (paths[0] / "run.json").is_file():
                kind, path = "run", paths[0]
            elif len(paths) == 1 and paths[0].is_dir():
                kind, path = "root", paths[0]
            else:
                raise ValueError("open one run folder, one root of run folders, or one or more .mcap files")
            if path not in self.roots:
                self.roots.append(path)
            source = {"kind": kind, "path": str(path), "label": body.get("label") or ", ".join(p.name for p in paths)}
        if source not in self.sources:
            self.sources.append(source)
        return source

    def source_list(self) -> list[dict]:
        opened = {s.get("path") for s in self.sources}
        base = [{"kind": "root", "path": str(r), "label": str(r)} for r in self.roots if str(r) not in opened]
        return base + self.sources

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def web_viewer(self) -> int:
        """The Rerun web viewer's port, started on first use."""
        with self.lock:
            if self.viewer is None or self.viewer.poll() is not None:
                self.viewer_port = _free_port()
                self.viewer = subprocess.Popen(
                    [_rerun(), "--serve-web", "--bind", "127.0.0.1", "--web-viewer-port", str(self.viewer_port),
                     "--port", str(_free_port())],
                    start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
                time.sleep(1.0)  # its web server answers in about a second (robot_viewer.serve measured it)
            return int(self.viewer_port)

    def stop(self) -> None:
        if self.viewer is not None and self.viewer.poll() is None:
            try:
                os.killpg(self.viewer.pid, signal.SIGTERM)
                self.viewer.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        if self.lichtblick is not None:
            self.lichtblick.shutdown()
            self.lichtblick.server_close()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


class Handler(http.server.BaseHTTPRequestHandler):
    app: App

    def log_message(self, *args: object) -> None:
        pass

    # ── replies
    def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: object, status: int = 200) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _error(self, status: int, message: str) -> None:
        self._json({"ok": False, "error": message}, status)

    def _file(self, path: Path) -> None:
        if not path.is_file():
            return self._error(404, f"no {path.name}")
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            kind = "text/javascript"
        self._send(200, path.read_bytes(), kind)

    def _runs(self, query: dict) -> list:
        ids = [i for part in query.get("runs", []) for i in part.split(",") if i]
        if not ids:
            raise KeyError("pick at least one run (?runs=<run_id>,…)")
        return catalog.selection_of(ids, self.app.roots)

    def _run_file(self, route: str) -> None:
        """A run's file by run id: only what the folder holds or run.json's files[] names (a wrapped .mcap), never a
        path from the URL. Range requests answered with 206 (Foxglove's remote-file source reads MCAP by ranges)."""
        parts = [p for p in route.split("/") if p]
        if len(parts) != 3:
            return self._error(400, "/runs/<run_id>/<file>")
        _, run_id, name = parts
        entry = catalog.selection_of([run_id], self.app.roots)[0]
        listed = {Path(f["path"]).name: (entry.path / f["path"]) for f in entry.manifest.get("files", [])}
        target = listed.get(name) or entry.path / name
        if not target.is_file() or (target.parent != entry.path and name not in listed):
            return self._error(404, f"no {name} in run {run_id}")
        size = target.stat().st_size
        start, end = 0, size - 1
        wanted = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", ""))
        if wanted and (wanted.group(1) or wanted.group(2)):
            if wanted.group(1):
                start = int(wanted.group(1))
                end = min(int(wanted.group(2)), size - 1) if wanted.group(2) else size - 1
            else:
                start = max(0, size - int(wanted.group(2)))
            if start > end:
                return self._send(416, b"", "text/plain", {"Content-Range": f"bytes */{size}"})
        with open(target, "rb") as handle:
            handle.seek(start)
            body = handle.read(end - start + 1)
        status = 206 if wanted else 200
        extra = {"Accept-Ranges": "bytes", "Access-Control-Expose-Headers": "Content-Range, Content-Length, Accept-Ranges"}
        if wanted:
            extra["Content-Range"] = f"bytes {start}-{end}/{size}"
        return self._send(status, body, "application/octet-stream", extra)

    def _catalog(self, layout_key: str) -> dict:
        """Every run as the Foxglove Run browser panel lists it: what it is, its chunks over HTTP, its deep links (with
        this layout written beside them), and its events: epoch `start`/`end` as recorded, plus `t_run_start`/`t_run_end`
        on the run's own clock (0 at the run's `t0_epoch`)."""
        base = f"http://{self.app.host}:{self.app.port}"
        layout = layouts.get(layout_key)
        out = []
        for entry in catalog.entries(self.app.roots):
            row = catalog.row(entry)
            chunks = [f"{base}/runs/{entry.run_id}/{Path(f['path']).name}" for f in entry.manifest.get("files", [])
                      if f.get("format") == "mcap"] or [f"{base}/runs/{entry.run_id}/{p.name}"
                                                        for p in sorted(entry.path.glob("run*.mcap"))]  # fmt: skip
            owner = entry.manifest.get("deployment") or entry.manifest.get("robot") or entry.run_id
            layout_url = f"{base}/foxglove/layouts/{owner}.{layout.key.replace(':', '_')}.json"
            epoch = float(entry.manifest.get("t0_epoch") or 0.0)
            events = []
            events_file = entry.path / "events.jsonl"
            if events_file.is_file():
                for line in events_file.read_text().splitlines():
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    start = float(event.get("start", 0.0))
                    end = float(event.get("end", start))
                    # WHY both: the run folder's rule is epoch seconds everywhere but read_messages() (data_recorder,
                    # 2026-11-30); the panel seeks on the run's clock, so it is given too, named, never guessed
                    events.append({"name": event.get("name"), "start": start, "end": end,
                                   "t_run_start": round(start - epoch, 3), "t_run_end": round(end - epoch, 3),
                                   "fields": event.get("fields") or {}})  # fmt: skip
            out.append({k: row[k] for k in ("id", "name", "deployment", "robot", "backend", "kind", "status", "started",
                                            "duration_s", "fault")} | {"chunk_urls": chunks, "events": events,
                                                                       "t0_epoch": epoch or None,
                       **render.foxglove_links(chunks, layout_url, lichtblick=self.app.lichtblick_url)})  # fmt: skip
        return {"schema": "robot-dashboard-catalog/1", "layout": layout.key, "runs": out}

    def _foxglove(self, query: dict) -> dict:
        selected = self._runs(query)
        if len(selected) != 1:
            raise ValueError("Foxglove opens one run at a time (several runs share topic names and would merge)")
        layout = layouts.get(query.get("layout", [layouts.DEFAULT])[0])
        export = render.foxglove_export(layout, selected[0], self.app.cache.parent / "foxglove")
        base = f"http://{self.app.host}:{self.app.port}"
        chunk_urls = [f"{base}/runs/{selected[0].run_id}/{Path(m).name}" for m in export["mcaps"]]
        layout_url = f"{base}/foxglove/layouts/{Path(export['layout']).name}"
        export.update(render.foxglove_links(chunk_urls, layout_url, lichtblick=self.app.lichtblick_url))
        return export

    # ── routes
    def do_HEAD(self) -> None:
        self.do_GET()

    def do_OPTIONS(self) -> None:
        self._send(204, b"", "text/plain", {"Access-Control-Allow-Methods": "GET, POST", "Access-Control-Allow-Headers": "*"})

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        route = url.path
        try:
            if route in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if route.startswith("/static/"):
                target = (STATIC / route[len("/static/"):]).resolve()
                if STATIC.resolve() not in target.parents:
                    return self._error(403, "outside static/")
                return self._file(target)
            if route == "/api/runs.base":
                return self._send(200, RUNS_BASE.encode(), "text/yaml")
            if route == "/api/runs.json":
                # data-ui's runtime shape, so a run's peek is titled by its name, not its id (data-ui §3)
                return self._json({"id": "robot-runs", "title": "Runs", "titleProperty": "name",
                                   "rows": catalog.rows(self.app.roots)})  # fmt: skip
            if route == "/api/views.json":
                return self._json({"views": views.as_json(), "default_run_view": views.DEFAULT_RUN_VIEW,
                                   "roots": [str(r) for r in self.app.roots]})  # fmt: skip
            if route == "/api/picks.json":
                one = lambda k: (query.get(k) or [None])[0]  # noqa: E731
                return self._json(picks.report(self.app.roots, since=one("since"), until=one("until"),
                                               backend=one("backend"), robot=one("robot")))  # fmt: skip
            if route == "/api/picks.base":
                view = (query.get("view") or ["table"])[0]
                rest = "&".join(f"{k}={quote(v[0], safe='')}" for k, v in query.items() if k != "view" and v)
                return self._send(200, picks.base(rest, view).encode(), "text/yaml")
            if route == "/api/layouts":
                ids = [i for part in query.get("runs", []) for i in part.split(",") if i]
                info = layouts.inputs_of(catalog.selection_of(ids, self.app.roots)) if ids else None
                return self._json({"default": layouts.DEFAULT,
                                   "layouts": [lay.as_json(info) for lay in layouts.available()]})  # fmt: skip
            if route == "/api/sources":
                return self._json({"sources": self.app.source_list()})
            if route == "/api/catalog.json":
                return self._json(self._catalog(query.get("layout", [layouts.DEFAULT])[0]))
            if route == "/api/foxglove":
                return self._json({"ok": True, **self._foxglove(query)})
            if route == "/api/viewer":
                selected = self._runs(query)
                started = time.time()
                layout = layouts.get(query.get("layout", [layouts.DEFAULT])[0])
                if layout.draw.startswith("html:"):
                    index = render.html_page(layout, selected, self.app.cache)
                    rel = index.relative_to(self.app.cache / "sites")
                    return self._json({"ok": True, "layout": layout.key, "html": True, "viewer_url": f"/sites/{rel}",
                                       "notes": [], "sources": [], "bytes": index.stat().st_size,
                                       "build_s": round(time.time() - started, 2)})  # fmt: skip
                rrd, facts = render.rerun_page(layout, selected, self.app.cache)
                port = self.app.web_viewer()
                rrd_url = f"http://{self.app.host}:{self.app.port}/rrd/{rrd.name}"
                viewer_url = f"http://127.0.0.1:{port}/?hide_welcome_screen=true&url={quote(rrd_url, safe='')}"
                return self._json({"ok": True, "layout": layout.key, "rrd": rrd_url, "viewer_url": viewer_url,
                                   "notes": facts["notes"],
                                   "sources": facts["sources"], "bytes": rrd.stat().st_size,
                                   "build_s": round(time.time() - started, 2)})  # fmt: skip
            if route == "/api/connection":  # the embedded web viewer on a live Rerun gRPC proxy
                url = query.get("url", [""])[0]
                port = self.app.web_viewer()
                return self._json({"ok": True, "viewer_url":
                                   f"http://127.0.0.1:{port}/?hide_welcome_screen=true&url={quote(url, safe='')}"})
            if route.startswith("/sites/"):  # built HTML layouts (render.html_page), read-only, never outside sites/
                base = (self.app.cache / "sites").resolve()
                target = (base / unquote(route[len("/sites/"):])).resolve()
                if base not in target.parents:
                    return self._error(403, "outside sites/")
                if target.is_dir():
                    target = target / "index.html"
                return self._file(target)
            if route.startswith("/runs/"):
                return self._run_file(route)
            if route.startswith("/foxglove/layouts/"):
                name = Path(route).name
                if not name.endswith(".json") or "/" in name:
                    return self._error(400, "bad name")
                return self._file(self.app.cache.parent / "foxglove" / "layouts" / name)
            if route.startswith("/rrd/"):
                name = Path(route).name
                if not name.endswith(".rrd") or "/" in name:
                    return self._error(400, "bad name")
                return self._file(self.app.cache / name)
            return self._error(404, f"no route {route}")
        except KeyError as error:
            return self._error(404, str(error.args[0] if error.args else error))
        except ValueError as error:  # a layout that cannot draw these runs, a bad source: said, 400
            return self._error(400, str(error))
        except Exception as error:  # WHY: a run that cannot be drawn says why in the page, it never kills the server
            traceback.print_exc()
            return self._error(500, f"{type(error).__name__}: {error}")

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == "/api/sources":
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}") if length else {}
                try:
                    return self._json({"ok": True, "source": self.app.add_source(body)})
                except ValueError as error:
                    return self._error(400, str(error))
            if url.path == "/api/open-in-foxglove":
                export = self._foxglove(query)
                if query.get("dry", ["0"])[0] != "1":
                    self.app.opened.append(subprocess.Popen(export["argv"], start_new_session=True,
                                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))  # fmt: skip
                return self._json({"ok": True, **export, "dry": query.get("dry", ["0"])[0] == "1"})
            if url.path == "/api/open-in-rerun":
                selected = self._runs(query)
                rrd, _ = render.rerun_page(layouts.get(query.get("layout", [layouts.DEFAULT])[0]), selected,
                                           self.app.cache)  # fmt: skip
                argv = [_rerun(), "--new", str(rrd)]
                if query.get("dry", ["0"])[0] != "1":
                    # WHY --new: without it rerun hands the file to any viewer already on :9876 (someone else's window)
                    self.app.opened.append(subprocess.Popen(argv, start_new_session=True, stdout=subprocess.DEVNULL,
                                                            stderr=subprocess.DEVNULL))  # fmt: skip
                return self._json({"ok": True, "argv": argv, "rrd": str(rrd), "dry": query.get("dry", ["0"])[0] == "1"})
            if url.path == "/api/keep":
                selected = self._runs({"runs": query.get("run", [])})
                keep = query.get("keep", ["1"])[0] not in ("0", "false")
                for entry in selected:
                    recorder.update(entry.path, keep=keep)
                return self._json({"ok": True, "keep": keep, "runs": [e.run_id for e in selected]})
            return self._error(404, f"no route {url.path}")
        except KeyError as error:
            return self._error(404, str(error.args[0] if error.args else error))
        except ValueError as error:
            return self._error(400, str(error))
        except Exception as error:
            traceback.print_exc()
            return self._error(500, f"{type(error).__name__}: {error}")


def start(roots: list[Path] | None = None, *, host: str = "127.0.0.1", port: int | None = None,
          cache: Path | None = None, lichtblick_home: Path | bool | None = None) -> App:  # fmt: skip
    """Start the server in a thread (port None: DEFAULT_PORT, else the next free one)."""
    app = App(list(roots or recorder.roots()), host, 0, Path(cache or CACHE))
    handler = type("BoundHandler", (Handler,), {"app": app})
    candidates = [port] if port is not None else [DEFAULT_PORT + k for k in range(20)]
    last: OSError | None = None
    for candidate in candidates:
        try:
            app.server = http.server.ThreadingHTTPServer((host, candidate), handler)
            break
        except OSError as error:
            last = error
    if app.server is None:
        raise OSError(f"no free port among {candidates}: {last}")
    app.port = int(app.server.server_address[1])
    threading.Thread(target=app.server.serve_forever, daemon=True).start()
    picks.warm(app.roots)  # the Picks view's per-run cache, filled while the page loads (picks.warm's WHY)
    if lichtblick_home is not False:
        from robot_dashboards import lichtblick

        root = lichtblick.web_root(lichtblick_home or None)
        if root is not None:  # fetched once by `robot-dashboard lichtblick fetch`; served beside the dashboard
            app.lichtblick, app.lichtblick_url = lichtblick.serve(root)
    return app


__all__ = ["App", "RUNS_BASE", "STATIC", "start"]
