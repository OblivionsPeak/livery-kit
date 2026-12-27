import unittest
from unittest import mock
from PIL import Image, ImageDraw
from kit.forge import feature as F, pick


def drawing(colour, box=(300, 200, 900, 600)):
    im = Image.new("RGB", (1600, 832), (230, 0, 200)); ImageDraw.Draw(im).ellipse(box, fill=colour); return im


class FakeComfy:
    made = []
    def __init__(self, log): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def edit(self, text, images, seed, **k): FakeComfy.made.append((text, seed)); return drawing([(20, 20, 20), (240, 240, 240), (250, 200, 0)][len(FakeComfy.made) % 3])


class Versions(unittest.TestCase):
    def go(self, subject, ready=True, best=None):
        FakeComfy.made = []
        with mock.patch("kit.forge.comfy.Comfy", FakeComfy), mock.patch.object(pick, "ready", lambda: ready), mock.patch.object(pick, "best", best or (lambda *a: (0, True))), mock.patch.object(pick, "release") as r:
            return F.versions(subject, [(20, 24, 40)], "magenta", 1, log=lambda *a: 0), FakeComfy.made, r

    def test_whole_creature_gets_three_poses_and_a_head_three_tries(self):
        _, made, r = self.go("hornet"); self.assertEqual(len({t for t, _ in made}), 3); self.assertEqual({s for _, s in made}, {1}); r.assert_called_once()
        _, made, _ = self.go("wolf head"); self.assertEqual(len({t for t, _ in made}), 1); self.assertEqual(len({s for _, s in made}), 3)

    def test_without_the_model_one_drawing_as_before(self):
        _, made, _ = self.go("wolf head", ready=False); self.assertEqual(made, [(F.prompt("wolf head", [(20, 24, 40)], "magenta"), 1)])

    def test_unrecognised_draws_once_more_with_the_best_so_far_in_the_running(self):
        seen = []
        def best(s, l, cuts, log): seen.append(len(cuts)); return 1, False
        _, made, _ = self.go("wolf head", best=best); self.assertEqual(seen, [3, 4]); self.assertEqual(len(set(made)), 6)

    def test_a_model_that_fails_costs_nothing(self):
        def best(*a): raise OSError("gone")
        im, made, r = self.go("wolf head", best=best); self.assertIsNotNone(im); self.assertEqual(len(made), 3); r.assert_called_once()

    def test_cobra_is_whole_but_older_words_stay(self):
        self.assertTrue(F.whole("striking cobra")); self.assertIn("huge close-up", F.prompt("striking cobra", [(0, 0, 0)], "green")); self.assertFalse(F.whole("rattlesnake"))

    def test_cobra_gets_its_own_wide_poses(self):
        _, made, _ = self.go("striking cobra"); self.assertTrue(all("twice as wide as tall" in t for t, _ in made)); self.assertEqual(len({t for t, _ in made}), 3)

    def test_too_tall_for_a_flank_loses_to_one_that_fits(self):
        seen = []; tall = drawing((20, 20, 20), (700, 100, 900, 700)); wide = drawing((240, 240, 240))
        def best(s, l, cuts, log): seen.append(len(cuts)); return 0, True
        for made, n in (([tall, wide, tall], 1), ([tall] * 3, 3)):          # all too tall: better than nothing
            it = iter(made)
            with mock.patch.object(FakeComfy, "edit", lambda self, *a, **k: next(it)): im, _, _ = self.go("hornet", best=best)
            self.assertEqual(seen.pop(), n); self.assertIs(im, wide if n == 1 else tall)


class Best(unittest.TestCase):
    def test_every_pair_both_ways_so_a_habit_of_saying_first_decides_nothing(self):
        n = []
        def ask(text, key, kind, images=()):
            if key == "better": n.append(1); return 1
            return "Wolf" if key == "name" else True
        with mock.patch.object(pick, "ask", ask): i, same = pick.best("wolf", "wolf", [drawing((0, 0, 0))] * 3, lambda *a: 0)
        self.assertEqual((len(n), i, same), (6, 0, True))

    def test_the_winner(self):
        def ask(text, key, kind, images=()):
            if key == "better": return 1 if images[0] == good else 2 if images[1] == good else 1
            return "Beetle" if key == "name" else False
        ims = [drawing((0, 0, 0)), drawing((255, 255, 255)), drawing((90, 90, 90))]; good = pick.picture(ims[1])
        with mock.patch.object(pick, "ask", ask): self.assertEqual(pick.best("hornet", "hornet", ims, lambda *a: 0), (1, False))

    def test_no_ollama(self):
        with mock.patch.object(pick, "call", side_effect=OSError): self.assertFalse(pick.ready()); pick.release()


if __name__ == "__main__": unittest.main()
