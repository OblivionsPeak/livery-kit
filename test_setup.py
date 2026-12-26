import hashlib, json, tempfile, unittest
from pathlib import Path
from unittest import mock
import cv2
import numpy as np
from PIL import Image
from kit import cars, flux, setup
from kit.forge import views


class Mirror(unittest.TestCase):
    def test_measured_cars(self):
        """The line found from the panels alone against the one measured by hand."""
        for d in sorted(f.parent for f in (setup.root() / "cars").glob("*/car.json")):
            rule = json.loads((d / "car.json").read_text(encoding="utf-8"))["mirrors"]["body"]; got = cars.mirror(np.load(d / "islands.npz")["islands"])
            self.assertLessEqual(abs(got["axis_sum"] - rule["axis_sum"]), 1, d.name)

    def test_nothing_mirrored(self):
        lab = np.zeros((400, 400), int); lab[10:90, 10:300] = 1; lab[150:350, 200:260] = 2; lab[np.tril_indices(400)] = 0; self.assertIsNone(cars.mirror(lab))


class Layer:
    kind, bbox, visible = "pixel", (0, 0, 400, 400), False
    def __init__(self, name, img=None): self.name, self.img = name, img
    def is_group(self): return False
    def topil(self): return self.img


class Template(unittest.TestCase):
    def psd(self, wire, lab):
        im = np.zeros((400, 400, 4), np.uint8); im[lab > 0] = 255
        class P(list): size = (400, 400); descendants = lambda s: list(s)
        return P([Layer(wire, Image.fromarray(im)), Layer("Car_decal", Image.new("RGBA", (400, 400)))])

    def add(self, root, wire, lab):
        with mock.patch("psd_tools.PSDImage.open", return_value=self.psd(wire, lab)): cars.new_car(root, "x", "X", "x", "x.psd", log=lambda m: None)

    def test_new_car_whatever_the_wireframe_is_called(self):
        lab = np.zeros((400, 400), int); lab[150:250, 20:380] = 1; lab[20:100, 40:200] = 1; lab[300:380, 40:200] = 1
        for wire in ("Wire", "wire", "Wireframe"):
            with tempfile.TemporaryDirectory() as t:
                self.add(t, wire, lab); self.assertTrue(cars.is_set_up(t, "x"), wire); self.assertTrue((Path(t) / "cars/x/local/Wire.png").is_file())

    def test_a_template_that_cannot_work_leaves_nothing_behind(self):
        lab = np.zeros((400, 400), int); lab[10:90, 10:300] = 1; lab[150:350, 200:260] = 1; lab[np.tril_indices(400)] = 0
        with tempfile.TemporaryDirectory() as t:
            for wire, says in (("Wire", "mirror images"), ("Lines", "wireframe")):
                with self.assertRaisesRegex(SystemExit, says): self.add(t, wire, lab)
                self.assertFalse((Path(t) / "cars/x").exists())


class Trim(unittest.TestCase):
    def test_same_view_smaller_file(self):
        with tempfile.TemporaryDirectory() as t:
            v = Path(t) / "cars/x/local/views"; v.mkdir(parents=True); rng = np.random.default_rng(1); m = np.zeros((300, 500), np.uint8); m[100:180, 200:330] = 255; m[20, 210] = 255
            np.savez(v / "a.npz", uv=rng.random((300, 500, 2)).astype(np.float32) * 2000, mask=m, shade=rng.random((300, 500)), verified=m, score=.9); cv2.imwrite(str(v / "a.png"), rng.integers(0, 255, (300, 500, 3), np.uint8))
            with mock.patch.object(views, "R", Path(t)):
                a = views.load("x", "a"); views.trim(v / "a.npz", v / "a.png"); b = views.load("x", "a")
            for k in ("uv", "mask", "shade", "grey", "verified"): np.testing.assert_array_equal(a[k], b[k], k)
            with np.load(v / "a.npz") as z: self.assertEqual((z["mask"].shape, float(z["score"])), ((219, 209), .9))


    def test_a_notification_is_not_part_of_the_car(self):
        m = np.zeros((600, 900), bool); m[100:300, 100:500] = 1; m[60:80, 200:400] = 1; m[550:570, 800:860] = 1; off = views.stray(m)
        self.assertTrue(off[560, 830]); self.assertFalse(off[100:300, 100:500].any() or off[60:80, 200:400].any())
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "a.npz"; k = m.astype(np.uint8) * 255; np.savez(f, mask=k, verified=k, uv=np.zeros(m.shape + (2,), np.float32)); cv2.imwrite(str(f.with_suffix(".png")), np.zeros(m.shape + (3,), np.uint8)); views.trim(f, f.with_suffix(".png"))
            self.assertEqual(cv2.imread(str(f.with_suffix(".png"))).shape, (319, 479, 3))


class Setup(unittest.TestCase):
    def comfy(self, base, py, main):
        for p in (base / py, base / main): p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b"")
        with mock.patch.dict("os.environ", LIVERY_COMFY_HOME=str(base)): return flux.comfy()

    def test_finds_both_kinds_of_comfy(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t).resolve()
            self.assertEqual(self.comfy(t / "a", "venv/Scripts/python.exe", "main.py")[0], t / "a")
            self.assertEqual(self.comfy(t / "b", "python_embeded/python.exe", "ComfyUI/main.py"), (t / "b/ComfyUI", t / "b/python_embeded/python.exe"))
            with mock.patch.dict("os.environ", LIVERY_COMFY_HOME=str(t / "none")), self.assertRaises(RuntimeError): flux.comfy()

    def test_download_carries_on_and_is_checked(self):
        data = bytes(range(256)) * 40; sha = hashlib.sha256(data).hexdigest(); asked = []
        class Answer:
            def __init__(s, req): h = req.get_header("Range"); asked.append(h); s.at = int(h[6:-1]) if h else 0; s.status = 206 if h else 200
            def __enter__(s): return s
            def __exit__(s, *a): pass
            def read(s, n): b = data[s.at:s.at + n]; s.at += n; return b
        with tempfile.TemporaryDirectory() as t, mock.patch.object(setup.urllib.request, "urlopen", lambda r, timeout: Answer(r)):
            f = Path(t) / "m/x.bin"; f.parent.mkdir(); (f.parent / "x.bin.part").write_bytes(data[:100]); setup.fetch("https://x/y", f, len(data), sha)
            self.assertEqual((f.read_bytes(), asked), (data, ["bytes=100-"]))
            with self.assertRaises(SystemExit): setup.fetch("https://x/y", Path(t) / "bad.bin", len(data), "0" * 64)
            self.assertEqual([p.name for p in Path(t).glob("bad*")], [])

    def test_no_means_no(self):
        with mock.patch.object(setup, "comfy", side_effect=RuntimeError), mock.patch.object(setup, "fetch", side_effect=AssertionError): setup.install(ask=lambda q: "")


if __name__ == "__main__": unittest.main()
