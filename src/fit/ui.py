"""Ephemeral loopback server. Images are processed in memory on this computer."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import webbrowser
from PIL import Image
from . import Encoder
from .files import read_image


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, payload, mime="text/plain"):
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src blob:; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/" or self.headers.get("Host") != self.server.address:
            return self.reply(404, b"Not found")
        self.reply(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        url = urlsplit(self.path)
        if (url.path != "/encode" or self.headers.get("Host") != self.server.address
                or self.headers.get("Origin") != "http://" + self.server.address
                or self.headers.get("X-Fit") != "local"):
            return self.reply(403, b"Open the local Fit page.")
        try:
            args = parse_qs(url.query)
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 32 * 1024**2:
                raise ValueError("Use the CLI for files above 32 MiB.")
            limit = int(args["bytes"][0])
            bg = args["bg"][0]
            if bg not in ("white", "black") or not 0 < limit < 2**63:
                raise ValueError("Check the size and background.")
            encoder = Encoder(args["mode"][0], min_quality=int(args["floor"][0]))
            im = read_image(BytesIO(self.rfile.read(n)), bg, max_pixels=32_000_000)
            result = encoder.encode(im, limit)
            if len(result) > limit:
                raise ValueError("No feasible JPEG")
        except (KeyError, OSError, ValueError, Image.DecompressionBombError) as exc:
            return self.reply(400, (str(exc) if isinstance(exc, ValueError) else
                                     "Could not open image. Try a still JPEG or PNG.").encode())
        self.reply(200, result, "image/jpeg")


def serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.address = "127.0.0.1:" + str(server.server_port)
    return server


def main():
    with serve() as server:
        url = "http://" + server.address + "/"
        print(f"Fit is running at {url}  •  Ctrl+C to stop", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
