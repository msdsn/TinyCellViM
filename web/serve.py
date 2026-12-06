import argparse
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))


class Handler(SimpleHTTPRequestHandler):
    assets = out = None

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def translate_path(self, path):
        p = path.split("?")[0].split("#")[0]
        if p.startswith("/assets/"):
            f = os.path.realpath(os.path.join(self.assets, p[len("/assets/"):]))
            return f if f.startswith(os.path.realpath(self.assets) + os.sep) else os.path.join(self.assets, "-")
        return super().translate_path(path)

    def do_POST(self):
        name = os.path.basename(self.path.split("?")[0])
        if not name or name.startswith("."):
            self.send_error(400)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        with open(os.path.join(self.out, name), "wb") as f:
            f.write(body)
        self.send_response(204)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8790)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Handler.assets, Handler.out = os.path.abspath(a.assets), os.path.abspath(a.out)
    print(f"http://127.0.0.1:{a.port}/bench.html", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, directory=ROOT)).serve_forever()


if __name__ == "__main__":
    main()
