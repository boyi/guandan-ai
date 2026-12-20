"""Read-only loopback server. No checkpoint deserialization or arbitrary file routes."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import yaml

WEB = Path(__file__).parent / "web"


def experiments(root):
    return {
        p.name: p
        for p in sorted(root.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if p.is_dir() and not p.is_symlink() and (p / "metadata.json").is_file()
    }


def records(root, name, game=None):
    path = root / name
    if not path.is_file() or path.is_symlink():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            if game is None or row["sample"]["game_id"] == game:
                rows.append(row)
            elif row["sample"]["game_id"] > game:
                break
    return rows


def data(root):
    result = {}
    for name in ("metadata", "evaluation", "probe", "config"):
        file = root / (name + (".yaml" if name == "config" else ".json"))
        if file.is_file() and not file.is_symlink():
            result[name] = (
                yaml.safe_load(file.read_text())
                if name == "config"
                else json.loads(file.read_text())
            )
    for name in ("metrics", "replay", "diagnostic"):
        result[name] = records(root, name + ".jsonl")
    return result


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        static = {
            "/": ("index.html", "text/html"),
            "/app.js": ("app.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        try:
            if url.path in static:
                name, mime = static[url.path]
                body = (WEB / name).read_bytes()
            else:
                runs = experiments(self.server.root)
                if url.path == "/runs":
                    payload = list(runs)
                elif url.path == "/data":
                    payload = data(runs[q["id"][0]])
                elif url.path == "/samples":
                    payload = records(
                        runs[q["id"][0]], "samples.jsonl", int(q["game"][0])
                    )
                else:
                    return self.send_error(404)
                body = json.dumps(payload, ensure_ascii=False).encode()
                mime = "application/json"
        except (OSError, KeyError, ValueError, yaml.YAMLError):
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(root, port):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Dashboard)
    httpd.root = root
    print(f"http://127.0.0.1:{httpd.server_port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("experiments"))
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    serve(args.root, args.port)
