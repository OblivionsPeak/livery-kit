import json, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np
from PIL import Image
from kit.forge import feature as F, judge as J, layout as Y, pipeline as P

N = 2048 // J.EVERY


class Judge(unittest.TestCase):
    def setUp(self):
        m = np.zeros((N, N), bool); m[100:140, 100:140] = True; side = np.mgrid[400:800, 400:800].reshape(2, -1)
        x, z = np.meshgrid(np.linspace(.5, -.5, N), np.linspace(1, 0, N)); X = np.dstack([x, np.full_like(x, .2), z]); g = {"X": X, "numbers": [(m, .1)], "see": np.ones((N, N), bool), "rear": tuple(side), "side": tuple(side)}
        p = mock.patch.object(J, "places", lambda car: g); p.start(); self.addCleanup(p.stop)
        self.paint = np.full((2048, 2048, 3), (150, 15, 20), np.uint8); self.paint[800:1200, 800:1600] = 240

    def test_a_good_car_has_no_faults(self):
        self.assertEqual(J.measure("x", self.paint)["faults"], [])

    def test_white_under_the_number_is_a_fault(self):
        self.paint[200:280, 200:280] = 245; m = J.measure("x", self.paint); self.assertEqual(m["faults"], ["number hard to read"]); self.assertLess(J.grade(m), J.grade(J.measure("x", np.where(self.paint > 240, 20, self.paint).astype(np.uint8))))

    def test_a_black_number_needs_light_paint(self):
        J.places("x")["dark"] = True; self.assertEqual(J.measure("x", self.paint)["faults"], ["number hard to read"] if J.T.lab(self.paint[:1, :1])[0, 0, 0] < 40 else [])
        self.paint[200:280, 200:280] = 245; self.assertEqual(J.measure("x", self.paint)["faults"], []); self.paint[200:280, 200:280] = 15; self.assertEqual(J.measure("x", self.paint)["faults"], ["number hard to read"])

    def test_plain_sides_are_a_fault(self):
        self.paint[:] = (150, 15, 20); self.assertEqual(J.measure("x", self.paint)["faults"], ["bare rear sides"])

    def test_white_artwork_on_white_is_a_fault_and_on_red_is_not(self):
        fig = np.zeros((2048, 2048, 4), np.uint8); fig[1700:1900, 300:500] = 250
        self.paint[1600:2000, 200:600] = 240; a = self.paint.copy(); a[1700:1900, 300:500] = 250; self.assertIn("artwork lost against its background", J.measure("x", a, fig)["faults"])
        self.paint[1600:2000, 200:600] = (150, 15, 20); a = self.paint.copy(); a[1700:1900, 300:500] = 250; self.assertEqual(J.measure("x", a, fig)["faults"], [])


    def test_a_tiny_figure_is_a_fault(self):
        fig = np.zeros((2048, 2048, 4), np.uint8); fig[1700:1800, 300:400] = 250; self.paint[1700:1800, 300:400] = 250; self.assertIn("artwork too small", J.measure("x", self.paint, fig)["faults"])

    def test_a_whole_creature_all_in_black_is_a_fault_a_black_head_is_not(self):
        fig = np.zeros((2048, 2048, 4), np.uint8); fig[1700:1900, 300:500, 3] = 255; self.paint[1700:1900, 300:500] = 5
        self.assertEqual(J.measure("x", self.paint, fig, True)["faults"], ["drawing too dark to read"]); self.assertEqual(J.measure("x", self.paint, fig)["faults"], [])

    def test_unreadable_logos_are_a_fault_and_cost_the_layout_its_place(self):
        a = np.zeros((40, 200, 4), np.uint8); a[6:34, 10:190:12] = a[6:34, 14:190:12] = 250; a[..., :3] = 250; a[6:34, 20:180, 3] = 255
        marks = [("w", a, {"x": 600, "y": 1700, "height": 40})]; good = J.measure("x", self.paint, marks=marks); self.assertEqual(good["faults"], []); self.paint[1600:1800, 300:900] = 245
        bad = J.measure("x", self.paint, marks=marks); self.assertEqual((bad["faults"], bad["hard"]), (["logos hard to read"], ["w"])); self.assertLess(J.grade(bad), J.grade(good) - 1)


class Choice(unittest.TestCase):
    def test_the_graded_layout_wins(self):
        X = np.random.default_rng(0).uniform(-.5, .5, (60, 60, 3)); isl = np.ones((60, 60), int); p = [np.random.default_rng(i).choice(3, (60, 60), p=(.6, .3, .1)) for i in range(6)]
        for best in (1, 4): self.assertEqual(Y.rank(p, isl, X, "b", True, [2. if i == best else 0. for i in range(6)])[0], best)

    def test_a_low_head_with_long_streaks_is_drawn_larger_but_its_face_stays_clear(self):
        im = np.zeros((100, 210, 4), np.uint8); im[:, :95, 3] = 255; im[40:60, 95:, 3] = 255; room = np.zeros((60, 200), np.float32); room[10:46, 60:90] = 1          # a door as tall as .144, a wheel right behind it
        k, x, y, fit = F.spot(im, room, .004); self.assertGreater(100 * k, F.LOW); self.assertLess(100 * k, F.FULL + .01); self.assertGreaterEqual(x, .236); self.assertLessEqual(x + 95 * k, .37)
        room[:] = 0; room[20:42, 60:90] = 1; self.assertLess(100 * F.spot(im, room, .004)[0], F.LOW)          # no room for a taller face: as before

    def test_red_named_only_for_the_dragon_stays_small(self):
        X = np.random.default_rng(0).uniform(-.5, .5, (60, 60, 3)); isl = np.ones((60, 60), int); g = np.random.default_rng(1); p = [g.choice(3, (60, 60), p=q) for q in ((.44, .33, .23), (.7, .22, .08), (.5, .3, .2), (.68, .26, .06), (.45, .3, .25))]
        self.assertTrue(Y.borrowed("a white car and red mirrors", ["red dragon"])); self.assertFalse(Y.borrowed("orange body with black accents", ["rhino"])); self.assertFalse(Y.borrowed("white body with red accents, red mirrors", ["red dragon"]))
        for grades in (None, [9., 0., 5., 0., 9.]): self.assertIn(Y.rank(p, isl, X, "b", True, grades, True)[0], (1, 3))
        self.assertEqual(sorted(Y.rank(p, isl, X, "b", True, None, True)), list(range(5)))

    def test_named_accents_keep_the_artworks_colour_off_the_body(self):
        red = Y.A.rgb("red"); self.assertNotIn(red, Y.colours("white car with black accents", ["red dragon"])); self.assertFalse(Y.borrowed("white car with black accents", ["red dragon"])); self.assertIn(red, Y.colours("white car", ["red dragon"]))

    def test_a_whole_animal_gets_its_strip_only_over_paint_like_itself(self):
        a = np.zeros((20, 30, 4), np.uint8); a[5:15, 5:25] = (200, 20, 25, 255); rim = np.ones((20, 30), np.uint8); rim[:, 20:] = 2; lb = np.zeros((20, 30), int); lb[:, 10:] = 1
        self.assertEqual(F.needed(rim, a, lb, [(15, 15, 15), (205, 25, 30)])[0, [0, 15, 25]].tolist(), [False, True, True])

    def test_only_a_big_or_moving_animal_is_drawn_whole(self):
        for b in ("white car with a big red dragon on each side", "orange body, a charging rhino on each side", "black car with a large tiger graphic on each side"): self.assertTrue(F.big(b), b)
        for b in ("black car, a big tiger head on each side", "a big black car with a wolf on each side", "red car, a big scorpion on each side", "white car"): self.assertFalse(F.big(b), b)

    def test_a_whole_animal_runs_under_the_number_and_over_the_arch_with_its_face_clear(self):
        im = np.zeros((100, 300, 4), np.uint8); im[..., 3] = 255; room = np.zeros((60, 250), np.float32); room[10:50, 80:220] = 1; trail = room.copy(); room[20:35, 125:145] = F.HOLE
        k, x, y, fit = F.stretch(im, room, trail, .004); self.assertGreater(300 * k, .4); self.assertGreater(fit, .95); self.assertLessEqual(x + F.FACE * 300 * k, .505); self.assertEqual(F.stretch(im, room * 0, trail, .004), ())

    def test_a_figure_keeps_its_face_off_a_port(self):
        im = np.zeros((100, 200, 4), np.uint8); im[..., 3] = 255; room = np.ones((60, 150), np.float32); room[25:30, 20:25] = F.HOLE
        k, x, y, fit = F.spot(im, room, .004); self.assertGreater(fit, .99); self.assertFalse(x < 22 * .004 < x + 100 * k and y < 27 * .004 < y + 100 * k)


class Auto(unittest.TestCase):
    def run_auto(self, faults):
        with tempfile.TemporaryDirectory() as d:
            made = []; told = self.told = []
            def build(car, name, hero, log=print, logos=None):
                L = Path(d) / name; (L / "out").mkdir(parents=True); (L / "forge").mkdir(); (L / "forge/inspect.json").write_text("[]"); Image.new("RGB", (8, 8)).save(L / "out/car.tga"); made.append(name); return L
            ms = iter([{"number": 1., "rear": .3, "side": .3, "art": None, "faults": list(f)} for f in faults])
            with mock.patch.object(P, "concept", lambda *a, faults=(), **k: told.append(list(faults)) or ["h"]), mock.patch.object(P, "build", build), mock.patch.object(J, "measure", lambda *a: next(ms)): got = P.auto("x", "car", "brief", log=lambda *a: None)
            self.assertIn("grade", json.loads((got / "forge/judge.json").read_text())); return got.name, made

    def test_a_clean_first_try_is_kept(self): self.assertEqual(self.run_auto([[]]), ("car", ["car"]))
    def test_a_fault_gets_one_revision_that_knows_it(self): self.assertEqual(self.run_auto([["bare rear sides"], []]), ("car-rev", ["car", "car-rev"])); self.assertEqual(self.told, [[], ["bare rear sides"]])
    def test_a_worse_revision_is_dropped(self): self.assertEqual(self.run_auto([["a"], ["a", "b"]])[0], "car")
