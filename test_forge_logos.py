import json, shutil, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from kit.forge import logos as G


class LogoContrast(unittest.TestCase):
    def test_contrast(self):
        self.assertLess(G.contrast((255, 255, 255), (90, 204, 255)), 2.6)     # white on light blue: needs a plate
        self.assertGreater(G.contrast((255, 255, 255), (0, 29, 107)), 4.5)    # white on navy: fine

    def test_apply_recolours_low_contrast_only(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); src = t / "pack"; (src / "art").mkdir(parents=True); dst = t / "forge"; dst.mkdir()
            Image.new("RGBA", (40, 10), (255, 255, 255, 255)).save(src / "art/w.png")
            json.dump({"car": "x", "art": {"w": {"file": "art/w.png"}}, "steps": [
                {"op": "place", "art": "w", "x": 30, "y": 30, "height": 10},        # on light blue
                {"op": "place", "art": "w", "x": 30, "y": 80, "height": 10}]}, open(src / "recipe.json", "w"))
            json.dump({"steps": [], "materials": {}}, open(dst / "recipe.json", "w"))
            lb = np.zeros((100, 100), np.int64); lb[60:] = 1
            pal = np.array([[90, 204, 255], [0, 29, 107]])
            old = G.V.R; G.V.R = t
            try:
                (t / "liveries").mkdir(); shutil.move(str(src), t / "liveries/pack")
                rec = G.apply(dst, "pack", lb, pal, adapt=True, log=lambda *a: None)
            finally:
                G.V.R = old
            arts = [s["art"] for s in rec["steps"]]
            self.assertEqual(arts, ["w_ink0", "w"])                              # only the logo on light blue recoloured
            ink = np.asarray(Image.open(dst / "art/logos/w_ink0.png"))
            self.assertEqual(tuple(ink[5, 20, :3]), (0, 29, 107))                # white became the navy
            self.assertTrue((dst / "art/logos/w.png").is_file())

    def test_apply_uses_dark_version_on_light_paint_only(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); src = t / "liveries/pack"; (src / "art").mkdir(parents=True); dst = t / "forge"; dst.mkdir()
            dark = t / "dark"; dark.mkdir()
            Image.new("RGBA", (40, 10), (255, 255, 255, 255)).save(src / "art/w.png")
            Image.new("RGBA", (40, 10), (10, 10, 10, 255)).save(dark / "w.png")
            json.dump({"car": "x", "art": {"w": {"file": "art/w.png"}}, "steps": [
                {"op": "place", "art": "w", "x": 30, "y": 30, "height": 10},        # on light blue
                {"op": "place", "art": "w", "x": 30, "y": 80, "height": 10}]}, open(src / "recipe.json", "w"))
            json.dump({"steps": [], "materials": {}}, open(dst / "recipe.json", "w"))
            lb = np.zeros((100, 100), np.int64); lb[60:] = 1
            pal = np.array([[90, 204, 255], [0, 29, 107]])
            old = G.V.R, G.DARK; G.V.R, G.DARK = t, dark
            try:
                rec = G.apply(dst, "pack", lb, pal, log=lambda *a: None)
            finally:
                G.V.R, G.DARK = old
            self.assertEqual([s["art"] for s in rec["steps"]], ["w_dark", "w"])  # white stays white on navy
            self.assertEqual(tuple(np.asarray(Image.open(dst / "art/logos/w_dark.png"))[5, 20, :3]), (10, 10, 10))


class Reads(unittest.TestCase):
    """What was seen on the Temerarios, 2026-12-25."""
    S = {"x": 200, "y": 100, "height": 40, "rot": 0}

    def setUp(self):
        a = np.zeros((40, 200, 4), np.uint8); self.img = a          # white letters, with tan ones beside them
        for x in range(4, 196, 12): a[6:34, x:x + 7] = (160, 132, 95, 255) if x < 70 else (250, 250, 250, 255)

    def paint(self, c): return np.full((200, 400, 3), c, np.uint8)

    def test_a_lost_colour_is_seen_beside_letters_that_read(self):
        self.assertGreater(G.reads(self.paint((7, 18, 64)), self.img, self.S)[0], .95); self.assertLess(G.reads(self.paint((255, 123, 11)), self.img, self.S)[0], G.KEPT); self.assertLess(G.reads(self.paint((245, 245, 245)), self.img, self.S)[0], .5)

    def test_a_logo_on_its_own_ground_reads_anywhere(self):
        a = np.full((40, 200, 4), (245, 245, 245, 255), np.uint8)
        for x in range(4, 196, 12): a[4:36, x:x + 6, :3] = 10
        self.assertGreater(G.reads(self.paint((245, 245, 245)), a, self.S)[0], .95)

    def test_camo_is_clutter(self):
        p = self.paint((0, 1, 64)); p[:, ::40] = 0
        for x in range(0, 400, 40): p[:, x:x + 20] = (200, 20, 25)
        self.assertGreater(G.reads(p, self.img, self.S)[1], G.CLUTTER); self.assertLess(G.reads(self.paint((0, 1, 64)), self.img, self.S)[1], .05)

    def test_the_whole_panel_changes_and_nothing_else(self):
        isl = np.ones((400, 800), int); isl[60:140, 60:340] = 2; lb = np.zeros((400, 800), int); lb[60:140, 60:340] = 1; pal = np.array([[7, 18, 64], [245, 245, 245]], np.uint8)
        out, names = G.repaint(lb, pal, isl, pal[lb], [("w", self.img, self.S)]); self.assertEqual(names, ["w"]); self.assertTrue((out == 0).all())
        self.assertIsNone(G.repaint(out, pal, isl, pal[out], [("w", self.img, self.S)])[0])
        isl[:] = 1; lb[:] = 1; self.assertIsNone(G.repaint(lb, pal, isl, pal[lb], [("w", self.img, self.S)])[0])          # not half the car for one logo


if __name__ == "__main__":
    unittest.main()
