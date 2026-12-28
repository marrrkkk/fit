import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from PIL import Image
from fit.ui import serve


class DeliveryTests(unittest.TestCase):
    def test_batch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for ext in ("png", "jpg"):
                Image.new("RGB", (160, 90), "teal").save(root / ("test." + ext))
            cmd = [sys.executable, "-m", "fit", td, "--max", "2KB"]
            subprocess.run(cmd, check=True, capture_output=True)
            outputs = list((root / "fit-output").glob("*.jpg"))
            self.assertEqual(len(outputs), 2)
            self.assertTrue(all(0 < o.stat().st_size <= 2000 for o in outputs))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)

    def test_loopback(self):
        with serve() as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                origin = "http://" + server.address
                self.assertIn(b"Choose image", urlopen(origin).read())
                url = origin + "/encode?mode=adaptive&bytes=3500&floor=1&bg=white"
                raw = Path("experiments/digits/example.png").read_bytes()
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(url, data=raw))
                self.assertEqual(error.exception.code, 403)
                req = Request(url, data=raw, headers={"Origin":origin,"X-Fit":"local"})
                data = urlopen(req).read()
                self.assertTrue(data.startswith(b'\xff\xd8'))
                self.assertLessEqual(len(data), 3500)
            finally:
                server.shutdown()
                worker.join()
