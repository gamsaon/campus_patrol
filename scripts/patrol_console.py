"""Loopback-only WS5 patrol journal. No ROS, Docker or camera access is required."""
import argparse
import errno
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser

import numpy as np

from patrol_history import Journal, STATES
from live_feed import ID, LiveFeed
from urllib.parse import parse_qs, urlsplit


from paths import ROOT as RESULTS, PLAN


def road_layer(plan, route_digest):
    """Render the checked WS5 occupancy grid at half resolution for the browser."""
    if not (plan / "checks.json").is_file():
        return None, None
    import cv2
    checks = json.loads((plan / "checks.json").read_text())
    data = (plan / "patrol_course.pgm").read_bytes()
    if (checks["hashes"]["course.csv"] != route_digest or
            checks["hashes"]["patrol_course.pgm"] != hashlib.sha256(data).hexdigest()):
        raise ValueError("순찰 경로와 도로 지도 검증값을 확인하세요.")
    grid = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = grid.shape
    meta = checks["new_grid"]
    x, y = meta["origin_m"]
    step = meta["resolution_m"]
    # PGM rows run down from the north. ROS map origin is the bottom left.
    extent = dict(left=x, top=y+h*step, width=w*step, height=h*step)
    palette = np.full(256, 255, np.uint8)
    palette[0], palette[254] = 77, 219
    road = cv2.resize(cv2.LUT(grid, palette), ((w+1)//2, (h+1)//2), interpolation=cv2.INTER_AREA)
    return extent, cv2.imencode(".png", road)[1].tobytes()


class Console(Journal):
    def __init__(self, plan, folder=None, demo=False, root=RESULTS):
        super().__init__(plan, root, folder)
        self.plan = plan
        self.live = LiveFeed(self)
        lane = self.route.lane
        self.points = np.vstack([lane[::10, 3:5], lane[-1, 3:5]]).round(3).tolist()
        self.extent, self.road = road_layer(plan, self.route.digest)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime if mime.startswith("image/") else mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "script-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                         "frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # A viewer can leave before its pending frame arrives.

    def local(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (self.headers.get("Host") == host and
                self.headers.get("Origin", "http://"+host) == "http://"+host)

    def do_GET(self):
        if not self.local():
            return self.reply(403, {})
        console = self.server.console
        try:
            if self.path == "/":
                page = Path(__file__).with_suffix(".html").read_bytes()
                if not console.demo and console.folder is None:
                    page = page.replace(b'id="watchLive" hidden', b'id="watchLive"')
                return self.reply(200, page, "text/html")
            request = urlsplit(self.path)
            if not console.demo and console.folder is None:
                if self.path == "/live":
                    page = Path(__file__).with_name("patrol_live.html")
                    return self.reply(200, page.read_bytes(), "text/html")
                if self.path == "/live-info":
                    return self.reply(200, dict(workspace=ID))
                if request.path == "/live.json":
                    after = parse_qs(request.query, max_num_fields=4).get("after", [""])[0]
                    return self.reply(200, console.live.snapshot(after))
                if request.path in ("/live-route.json", "/live-road.png"):
                    plan = console.live.route()
                    if request.path == "/live-route.json":
                        return self.reply(200, dict(points=plan.points, grid=plan.extent,
                                                    length_m=float(plan.route.arc[-1])))
                    return self.reply(200, plan.road, "image/png") if plan.road else self.reply(404, {})
            if self.path == "/route.json":
                return self.reply(200, dict(points=console.points, grid=console.extent))
            if self.path == "/road.png" and console.road:
                return self.reply(200, console.road, "image/png")
            if self.path.startswith("/photo/"):
                photo = console.photo(self.path)
                return self.reply(200, photo, "image/jpeg") if photo else self.reply(404, {})
            if self.path == "/events.json":
                return self.reply(200, console.snapshot())
            return self.reply(404, {})
        except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError, AttributeError):
            self.reply(503, {})

    def do_POST(self):
        if not self.local():
            return self.reply(403, {})
        if self.path != "/status":
            return self.reply(404, {})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 512:
                return self.reply(400, {})
            self.server.console.change(json.loads(self.rfile.read(length)))
        except (ValueError, KeyError, TypeError):
            return self.reply(400, {})
        except OSError:
            return self.reply(503, {})
        self.reply(200, dict(ok=True))


def serve(console, browser=True, port=0):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.console = console
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"{console.name} · {url}  (Ctrl+C 종료)", flush=True)
        if browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, nargs="?")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("포트 번호를 확인하세요.")
    try:
        console = Console(PLAN, args.trial.resolve() if args.trial else None)
        port = args.port if args.port is not None else (0 if args.trial else 8770)
        serve(console, not args.no_browser, port)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            parser.error("이미 사용 중인 포트입니다. 기존 화면을 확인하거나 --port 0을 사용하세요.")
        parser.error(str(exc))
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(f"관측 기록을 열 수 없습니다. {exc}")


if __name__ == "__main__":
    main()
