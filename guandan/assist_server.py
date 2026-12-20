"""Loopback-only live inference. The read-only experiment dashboard stays separate."""

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import torch

from guandan.advisor import Advisor, RANKS

WEB = Path(__file__).parent / "web" / "advisor"
FILES = {
    "/": ("index.html", "text/html"),
    "/advisor.js": ("advisor.js", "text/javascript"),
    "/advisor.css": ("advisor.css", "text/css"),
    "/skydive.txt": ("skydive.txt", "text/plain"),
}


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, mime, body):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def respond(self, status, obj):
        self.send_body(
            status,
            "application/json",
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(),
        )

    def fail(self, status, message):
        self.respond(status, dict(ok=False, action="stop", error=message))

    def local(self):
        host = self.headers.get("Host")
        allowed = {
            f"{addr}:{self.server.server_port}" for addr in ("127.0.0.1", "localhost")
        }
        return host in allowed and self.headers.get("Origin") in (
            None,
            f"http://{host}",
        )

    def do_GET(self):
        if not self.local():
            return self.fail(403, "仅支持本机访问")
        path = urlsplit(self.path).path
        if path == "/api/health":
            app = self.server.advisor
            levels = {
                key: [RANKS[n] for n in sorted(net.trained_levels)]
                for key, net in app.models.items()
            }
            return self.respond(
                200,
                dict(
                    ok=True,
                    models=app.versions,
                    level_two=app.two_versions,
                    trained_levels=levels,
                ),
            )
        if path not in FILES:
            return self.fail(404, "地址不存在")
        name, mime = FILES[path]
        self.send_body(200, mime, (WEB / name).read_bytes())

    def do_POST(self):
        if not self.local():
            return self.fail(403, "仅支持本机同源请求")
        if self.path != "/api/recommend":
            return self.fail(404, "地址不存在")
        if self.headers.get_content_type() != "application/json":
            return self.fail(415, "请发送 application/json")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 131072:
                return self.fail(413, "局面不能为空且不能超过 128 KiB")
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            with self.server.inference_lock:
                result = self.server.advisor.recommend(data)
            self.respond(200, result)
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            self.fail(400, "无法解析 JSON，请检查引号、逗号和括号")
        except ValueError as exc:
            self.fail(422, str(exc))
        except Exception:
            logging.exception("Inference failed")
            self.fail(500, "推理失败，停止出牌，检查本地服务")


def server(advisor, port):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.advisor = advisor
    httpd.inference_lock = Lock()
    return httpd


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--root", type=Path, default=Path("experiments"))
    args = p.parse_args()
    torch.set_num_threads(2)
    with server(Advisor(args.root), args.port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}/", flush=True)
        httpd.serve_forever()
