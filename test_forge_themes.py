import unittest
import numpy as np
from kit.forge import feature as F, geometry as Q, layout as Y, themes as T, wear as W


def read(brief):
    w, worn = W.plan(brief); w, art = F.plan(w); w, shapes = Q.plan(w); return Y.flat(w, shapes), [(i["kind"], i["colours"]) for i in shapes], worn, art


class Themes(unittest.TestCase):
    def test_the_users_rat_rod(self):          # klein made camouflage of it (Caterham, 2026-12-27)
        self.assertEqual(read("A ratrod inspired livery with bare metal shining through and flames on the front."), ("matte grey", [("flames", ["red", "orange", "yellow"])], 1.0, []))

    def test_a_theme_alone_is_a_whole_livery(self):
        for b in ("rat rod", "hot rod", "muscle car", "cyberpunk livery", "british racing green", "classic rally car", "stealth", "low rider"):
            body, shapes, _, _ = read(b); self.assertIsNotNone(body, b); self.assertEqual(len(shapes), 1, b)

    def test_the_users_own_words_win(self):
        self.assertEqual(read("black rat rod with blue flames")[:3], ("black", [("flames", ["blue"])], 1.0))
        self.assertEqual(read("red and white hot rod")[:2], ("red", [("flames", ["white"])]))
        self.assertEqual(read("a muscle car look, green body")[:2], ("green", [("centre", ["black"])]))
        self.assertEqual(read("classic rally car in blue and yellow")[:2], ("blue", [("lines", ["yellow"])]))
        self.assertEqual(read("I want a hot rod with yellow flames down the sides")[:2], ("black", [("flames", ["yellow"])]))

    def test_every_theme_is_written_in_words_forge_draws(self):
        for want, body, shape, rest in T.BOOK:
            words, worn = W.plan(f"{body} body" + (f" with {shape}" if shape else "") + (f" {rest}" if rest.startswith("fading") else f", {rest}" if rest else ""))
            words, items = Q.plan(words); self.assertEqual(len(items), bool(shape), shape); self.assertEqual(worn > 0, "worn" in rest)
            if shape: self.assertEqual(Y.flat(words, items), body.replace("gloss ", ""), body)

    def test_flames_belonging_to_artwork_stay_with_it(self):
        self.assertEqual(read("yellow body with a dragon breathing flames on each side")[1:], ([], 0.0, ["dragon breathing flames"])); self.assertEqual(read("black body with a flaming skull on each side")[1], [])

    def test_a_brief_without_a_theme_is_left_alone(self):
        for b in ("white body with orange hot rod flames", "navy blue body with orange accents, a wolf on each side"): self.assertEqual(T.plan(b), (b, None))


if __name__ == "__main__": unittest.main()
