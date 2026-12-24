"""Local demonstration and offline trace viewer for the frozen 2D export."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from plane_runtime import HERE, ROOT, encode, load, tokenizer, trace


def page(model, tok):
    from plane_tasks import suite

    # Show all four variants of the first pilot scenario, in their original order.
    examples = []
    for item in suite()[:4]:
        example = trace(model, tok, item.text)
        example["expected"] = str(item.gold)
        examples.append(example)
    meta = json.loads((ROOT / "export.json").read_text())["arms"]["plane"]
    payload = dict(examples=examples, parameters=meta["parameters"], size=meta["bytes"])
    result = ROOT / "direct" / "test.json"
    if result.exists():
        stats = json.loads(result.read_text())
        payload["test"] = {k: [s["correct"], s["n"]] for k, s in stats.items()}
    html = (HERE / "plane_view.html").read_text()
    return html.replace(
        "/*TRACES*/", json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    )


def serve(model, tok, html, port):
    address = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def send(self, mime, data):
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/" or self.headers.get("Host") != address:
                return self.send_error(404)
            self.send("text/html", html.encode())

        def do_POST(self):
            if (
                self.path != "/trace"
                or self.headers.get("Host") != address
                or self.headers.get("Origin") != "http://" + address
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(403)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    return self.send_error(413)
                prompt = json.loads(self.rfile.read(size))
                if not isinstance(prompt, str) or not prompt.strip():
                    return self.send_error(400)
                if len(encode(tok, prompt)) > 512:
                    return self.send_error(413)
            except (ValueError, UnicodeError):
                return self.send_error(400)
            self.send(
                "application/json",
                json.dumps(trace(model, tok, prompt), allow_nan=False).encode(),
            )

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print("Live at http://" + address + "/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--prompt", help="Return a JSON trace for this complete prompt")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    model, tok = load(), tokenizer()
    if args.prompt:
        print(json.dumps(trace(model, tok, args.prompt)))
    else:
        html = page(model, tok)
        if args.serve:
            serve(model, tok, html, args.port)
        else:
            path = ROOT / "demo.html"
            path.write_text(html)
            print(path)
