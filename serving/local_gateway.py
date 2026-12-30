"""Local OpenAI-compatible capture gateway forwarding harness episodes to a local Fast-RUA vLLM server."""
import argparse
from collections import OrderedDict
from hashlib import sha256
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import httpx


class ImageCache:
    """Restore Fast-RUA references in a newly decoded request, before forwarding."""

    def __init__(self, max_bytes=256 * 1024**2, max_entries=2048):
        self.lock = threading.Lock()
        self.urls = OrderedDict()
        self.size = 0
        self.max_bytes = max_bytes
        self.max_entries = max_entries

    def restore(self, body, limit):
        session = body.pop("rua_image_session", None)
        if session is not None and (not isinstance(session, str) or not re.fullmatch("[a-f0-9]{64}", session)):
            raise ValueError("Invalid image session")
        images = [part["image_url"] for msg in body.get("messages", []) if isinstance(msg.get("content"), list)
                  for part in msg["content"] if part.get("type") == "image_url"]
        if len(images) > limit:
            raise ValueError(f"Request exceeds the configured limit of {limit} images")
        updates = {}
        for image in images:
            url = image["url"]
            if session and url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
                updates[session, sha256(url.encode("ascii")).hexdigest()] = url
        with self.lock:
            for image in images:
                url = image["url"]
                if url.startswith("rua:sha256:"):
                    key = (session, url.removeprefix("rua:sha256:"))
                    if key not in self.urls:
                        return False
                    image["url"] = self.urls[key]
                    self.urls.move_to_end(key)
            for key, url in updates.items():
                if key not in self.urls:
                    self.size += len(url)
                    self.urls[key] = url
                self.urls.move_to_end(key)
            while self.size > self.max_bytes or len(self.urls) > self.max_entries:
                self.size -= len(self.urls.popitem(last=False)[1])
        return True


def write_json(path: Path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=48710)
    ap.add_argument("--model", required=True)
    ap.add_argument("--upstream", default="http://127.0.0.1:18080/v1/chat/completions")
    ap.add_argument("--records-dir", type=Path, default=Path("./gateway_records"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--images-max", type=int, choices=range(1, 101), metavar="N", default=20,
                    help="Set to the upstream image limit (1–100). 96 enables TRON2 auto-negotiation.")
    args = ap.parse_args()
    cache = ImageCache()

    args.records_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    serial = 1 + max(
        (int(p.name) for p in args.records_dir.iterdir() if p.is_dir() and p.name.isdigit()),
        default=-1,
    )
    client = httpx.Client(
        trust_env=False,
        timeout=httpx.Timeout(args.timeout, connect=30.0),
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, payload):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.reply(200, {"ready": True, "model": args.model, "upstream": args.upstream,
                             "images_max": args.images_max, "rua_image_delta": 1})

        def do_POST(self):
            nonlocal serial
            started = time.monotonic()
            folder = None
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                try:
                    restored = cache.restore(body, args.images_max)
                except (KeyError, TypeError, ValueError, AttributeError) as exc:
                    self.reply(400, {"error": {"message": str(exc)}})
                    return
                if not restored:
                    self.reply(409, {"error": {"code": "rua_image_miss"}})
                    return
                body["model"] = args.model
                body["temperature"] = args.temperature
                body["top_p"] = args.top_p
                body["chat_template_kwargs"] = {"enable_thinking": args.enable_thinking}
                body.pop("reasoning_effort", None)
                body["stream"] = False
                body.pop("stream_options", None)

                with lock:
                    idx = serial
                    serial += 1
                    folder = args.records_dir / f"{idx:05d}"
                    folder.mkdir(parents=True, exist_ok=True)

                write_json(folder / "request.json", body)
                resp = client.post(args.upstream, json=body)
                try:
                    data = resp.json()
                except Exception:
                    data = {"error": {"message": resp.text[:1000]}}
                write_json(folder / "response.json", data)
                write_json(folder / "result.json", {
                    "path": self.path,
                    "status": "completed" if resp.status_code == 200 else "provider_error",
                    "http_status": resp.status_code,
                    "seconds": round(time.monotonic() - started, 3),
                    "model": data.get("model") if isinstance(data, dict) else None,
                    "usage": data.get("usage") if isinstance(data, dict) else None,
                })
                self.reply(resp.status_code, data)
            except Exception as exc:
                if folder is not None:
                    write_json(folder / "result.json", {
                        "status": "failed",
                        "error": str(exc),
                        "seconds": round(time.monotonic() - started, 3),
                    })
                self.reply(502, {"error": {"message": str(exc)}})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Fast-RUA gateway listening on {args.host}:{args.port} -> {args.upstream} (model={args.model})", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        client.close()


if __name__ == "__main__":
    main()
