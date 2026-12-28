"""Local, loopback-only dashboard and portable HTML export."""

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

from . import PROBLEMS
from .lab import comparison, export, page


def serve(port, launch):
    data = {n: comparison(n) for n in PROBLEMS}
    html = page(data, True).encode()

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, mime="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(html, "text/html")
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.path != "/run"
                or self.headers.get("Content-Type") != "application/json"
            ):
                self.send_error(400)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 2048:
                    raise ValueError
                obj = json.loads(self.rfile.read(n))
                result = comparison(
                    obj["name"], obj["start"], obj["alpha"], obj["limit"], obj["tol"]
                )
                self.send(json.dumps(result, allow_nan=False).encode())
            except (KeyError, ValueError, TypeError, ArithmeticError, RecursionError):
                self.send(b'{"error":"invalid parameters"}', status=400)

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if launch:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", metavar="HTML")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        serve(args.port, not args.no_browser)


if __name__ == "__main__":
    main()
