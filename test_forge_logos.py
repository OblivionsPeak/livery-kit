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


if __name__ == "__main__":
    unittest.main()
