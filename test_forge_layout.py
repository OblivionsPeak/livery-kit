import unittest
import numpy as np
from PIL import Image
from kit.forge import layout as Y, feature as F, geometry as Q, art as A


class Layer:
    def __init__(self, name, rgb=None, kids=()): self.name, self.rgb, self.kids, self.left, self.top = name, rgb, kids, 0, 0
    def is_group(self): return bool(self.kids)
    def topil(self): return Image.fromarray(self.rgb)
    def __iter__(self): return iter(self.kids)


class Psd:
    size = (30, 30)
    def __init__(self, *kids): self.g = Layer("Car Patterns", kids=kids)
    def descendants(self): return [self.g]


def bands(*c):
    a = np.zeros((30, 30, 4), np.uint8); a[..., 3] = 255
    for i, x in enumerate(c): a[i * 10:, :, :3] = x
    return a


def asks(brief):
    words, _ = F.plan(brief); words, shapes = Q.plan(words); return Y.wanted(brief, words, shapes)


class Layouts(unittest.TestCase):
    def test_only_colour_keyed_patterns_are_pulled(self):
        good = Layer("a", bands((255, 0, 0), (0, 255, 0), (0, 0, 255))); team = Layer("b", bands((200, 180, 170), (20, 20, 60), (255, 0, 0))); one = Layer("c", bands((255, 0, 0)))
        names, p = Y.extract(Psd(good, team, one), log=lambda m: None)
        self.assertEqual(names, ["a"]); self.assertEqual([int(p[0][i, 0]) for i in (5, 15, 25)], [0, 1, 2])

    def test_carbon_drawn_into_a_pattern_takes_the_colour_beside_it(self):
        a = bands((255, 0, 0), (0, 255, 0), (0, 0, 255)).repeat(10, 0).repeat(10, 1); a[130:170, 20:280, :3] = 30; psd = Psd(Layer("a", a)); psd.size = (300, 300)
        soft = []; names, p = Y.extract(psd, log=lambda m: None, soft=soft); self.assertEqual(names, ["a"])
        self.assertTrue((p[0][100:200] == 1).all()); self.assertFalse(soft[0].any())

    def test_a_brief_that_describes_a_layout_keeps_its_own(self):
        for b in ("forest green body, a gold stag head on each side, gold mirrors", "navy blue body with orange and white accents", "black body fading into purple, a roaring panther graphic on each side, silver mirrors",
                  "olive camouflage body with orange and black accents", "red body with white slash along the sides, layout 3"): self.assertTrue(asks(b), b)
        for b in ("bronze and black tiger stripes over the whole car", "white body with red stripes on the rear", "plain white body, red mirrors", "gloss white body with bold red and black angular shards bursting from the front wheel arches",
                  "olive, tan and dark brown camouflage, an eagle head on each side, orange mirrors", "white body with a black lower half"): self.assertFalse(asks(b), b)

    def test_talk_around_a_brief_is_not_a_layout(self):
        self.assertTrue(asks("I want a white car with a big red dragon on each side and red mirrors")); self.assertFalse(asks("a simple white livery")); self.assertFalse(asks("white over black"))

    def test_a_car_we_can_draw_alone_starts_in_its_body_colour(self):
        def flat(b): w, _ = F.plan(b); w, s = Q.plan(w); return Y.flat(w, s), [i["kind"] for i in s]
        said = "Give me a simple livery with dark purple base and gold pattern laid over the top."          # the user's own words: klein's veins fell apart (Valkyrie, 2026-12-26)
        self.assertEqual(flat(said)[0], "dark purple"); self.assertIn(flat(said)[1][0], ("veins", "honeycomb"))
        for b, c, k in (("Make it black with electric blue lightning bolts down the sides", "black", "lightning"), ("dark green car with two cream stripes along the sides and cream mirrors", "dark green", "lines"),
                        ("matte grey body with a lime green honeycomb pattern", "matte grey", "honeycomb"), ("cream body with a navy blue stripe down the middle and navy blue wings", "cream", "centre"),
                        ("gunmetal grey body with a wide lime green stripe down the centre", "gunmetal", "centre"), ("navy blue body with a broad white slash along the sides, red mirrors", "navy blue", "slash"),
                        ("I want a red car with a cool white pattern all over it please", "red", None)):
            got = flat(b); self.assertEqual(got[0], c, b); self.assertEqual(len(got[1]), 1, b); k and self.assertEqual(got[1], [k], b)
        for b, c in (("yellow body fading into black, a scorpion on each side", "yellow"), ("red to black fade", "red"), ("deep purple fading into pink over the whole body, white wing endplates", "deep purple")): self.assertEqual(flat(b), (c, []), b)
        for b in ("blue body fading into white with gold accents", "white body with red stripes on the rear", "navy blue body with orange and white accents", "black body, red roof scoop, gold veins", "white body with blue and red accents and a gold lightning bolt", "white body with a red pattern of koi fish"): self.assertIsNone(flat(b)[0], b)

    def test_a_dark_body_stays_dark_and_a_yellow_one_yellow(self):
        L = lambda c: float(A.T.lab(np.array([[c]], np.uint8))[0, 0, 0]); c = Y.colours("dark purple body with gold accents", []); self.assertLess(L(c[1]), L(c[0])); self.assertEqual(c[2], A.rgb("gold"))
        c = Y.colours("yellow body fading into black", []); self.assertLess(L(c[0]) - L(c[1]), 9); self.assertEqual(c[2], A.rgb("black"))

    def test_colours_come_from_the_brief(self):
        self.assertEqual(Y.colours("navy blue body with orange and white accents", []), [A.rgb("navy blue"), A.rgb("orange"), A.rgb("white")])
        c = Y.colours("forest green body, gold mirrors", ["gold stag head"]); self.assertEqual((c[0], c[2]), (A.rgb("forest green"), A.rgb("gold"))); self.assertEqual(c[1], A.quiet(c[0]))

    def test_mirrors_and_artwork_never_fill_a_big_area(self):
        c = Y.colours("chrome burgundy body, gold mirrors", ["black raven"]); self.assertEqual(c, [A.rgb("burgundy"), A.quiet(A.rgb("burgundy")), A.rgb("gold")])
        self.assertEqual(Y.colours("black body with orange accents, white mirrors", [])[1:], [A.rgb("orange"), A.rgb("white")])

    def test_artwork_as_dark_as_the_body_gets_an_outline(self):
        a = np.zeros((80, 80, 4), np.uint8); a[20:60, 20:60] = (15, 25, 60, 255); pal = np.array([[10, 20, 80], [240, 240, 240]], np.uint8)
        self.assertEqual(F.ring(a, pal, 0), [240, 240, 240]); a[..., :3] = 230; self.assertIsNone(F.ring(a, pal, 0))

    def test_the_body_colour_gets_the_biggest_area(self):
        a = np.zeros((300, 300), np.uint8); a[:40] = 1; a[40:260] = 2; X = np.zeros((300, 300, 3)); isl = np.ones((300, 300), int); isl[0] = 0
        lb, _ = Y.sheet(a, isl, X, [[1] * 3, [2] * 3, [3] * 3]); self.assertEqual((lb[100, 50], lb[280, 50], lb[20, 50], lb[0, 0]), (0, 1, 2, -1))


    def test_a_thin_border_along_a_panel_edge_stays_as_drawn(self):
        isl = np.ones((100, 100), int); a = np.zeros((100, 100), np.uint8); a[4:40] = 1; a[40:55] = 2; X = np.zeros((100, 100, 3))          # the stag Porsche's gold band, chewed by a clean-up (2026-12-23)
        lb, _ = Y.sheet(a, isl, X, [[1] * 3, [2] * 3, [3] * 3]); self.assertTrue((lb[:4] == 0).all() and (lb[4:40] == 1).all())

    def test_a_tiny_panel_takes_the_colour_around_it(self):
        isl = np.zeros((100, 100), int); isl[:, :60] = 1; isl[40:50, 80:90] = 2; X = np.dstack([*np.mgrid[:100, :100] * 1., np.zeros((100, 100))]); X[40:50, 80:90, 1] -= 60
        lb = np.where(isl == 1, 1, np.where(isl == 2, 0, -1)); self.assertEqual(Y.covers(lb, isl, X)[45, 85], 1)

    def test_a_nearly_blank_pattern_comes_last(self):
        isl = np.ones((100, 100), int); x, y = np.mgrid[-.5:.5:100j, -.2:.2:100j]; X = np.dstack([x, y, x * 0]); full = np.zeros((6, 100, 100), np.uint8); full[:, :25] = 1; full[:, 25:35] = 2; full[2] = 0; full[2, :3] = 1
        self.assertEqual(Y.rank(full, isl, X, "red body", False)[-1], 2)

    def test_the_close_shade_of_a_strong_colour_is_darker(self):
        self.assertLess(sum(A.quiet(A.rgb("crimson"))), sum(A.rgb("crimson"))); self.assertGreater(sum(A.quiet(A.rgb("forest green"))), sum(A.rgb("forest green")))

    def test_a_latch_used_in_several_places_takes_the_bodywork_colour(self):
        from unittest import mock
        isl = np.ones((400, 400), int); isl[:20, :20] = 2; isl[:20, 40:60] = 3; lb = np.where(isl == 1, 1, 0); lb[:, 200:] = 2; lb[:14, 40:60] = 1
        ty, tx = np.mgrid[100:200, 100:260]
        for y, x in ((20, 20), (60, 60), (40, 130)): ty[y:y + 10, x:x + 10], tx[y:y + 10, x:x + 10] = np.mgrid[5:15, 5:15]
        ty[80:95, 20:35], tx[80:95, 20:35] = np.mgrid[2:17, 42:57]
        with mock.patch("kit.forge.views.texel_index", lambda w, y, x: (ty[y, x], tx[y, x])): out = Y.blend(lb, isl, {"a": {"mask": np.ones(ty.shape, bool)}}, None, 100)
        self.assertTrue((out[:20, :20] == 1).all()); self.assertTrue((out[isl != 2] == lb[isl != 2]).all())

    def test_twin_panels_end_up_the_same_colour(self):
        from unittest import mock
        isl = np.ones((400, 400), int); isl[:20, :20] = 2; isl[380:, :20] = 3; lb = np.where(isl == 2, 0, 1); lb[0, 100] = 2; ty, tx = np.mgrid[100:200, 100:260]; ty[20:30, 20:30], tx[20:30, 20:30] = np.mgrid[5:15, 5:15]
        with mock.patch("kit.forge.views.texel_index", lambda w, y, x: (ty[y, x], tx[y, x])): out = Y.blend(lb, isl, {"a": {"mask": np.ones(ty.shape, bool)}}, np.array([0, 0, 3, 2]))
        self.assertEqual((out[5, 5], out[390, 5]), (1, 1))

    def test_generating_again_offers_other_layouts(self):
        g = np.random.default_rng(0); isl = np.ones((60, 60), int); x, y = np.mgrid[-.5:.5:60j, -.2:.2:60j]; X = np.dstack([x, y, x * 0]); p = np.stack([np.where(x < g.uniform(0, .2), 0, np.where(y < 0, 1, 2)) for _ in range(20)]).astype(np.uint8)
        a, b = (Y.rank(p, isl, X, f"red body|{s}", False)[:4] for s in (1, 2)); self.assertNotEqual(a, b); self.assertEqual(a, Y.rank(p, isl, X, "red body|1", False)[:4])

    def test_artwork_never_gets_a_busy_flank(self):
        isl = np.ones((60, 60), int); x, y = np.mgrid[-.5:.5:60j, -.2:.2:60j]; X = np.dstack([x, y, x * 0]); flank = np.abs(y) > .1
        calm = [np.where(x > .1 + .02 * i, 1, np.where(x > .05, 2, 0)) for i in range(6)]; busy = [np.where(flank & (np.floor(x * 40) % 2 == i % 2), 1, np.where(x > .35, 2, 0)) for i in range(6)]
        p = np.stack(busy + calm + [x * 0]).astype(np.uint8)          # the last one is blank
        for s in range(5): self.assertTrue(set(Y.rank(p, isl, X, f"red body, a skull|{s}", True)[:4]) <= set(range(6, 12)))

    def test_a_badge_every_pattern_carries_is_removed(self):
        ps = []
        for i in range(6):
            a = np.zeros((400, 400), np.uint8); a[:, 150 + 20 * i:] = 1; a[190:206, 120:220] = 0; a[193:203, 124:216:4] = 2; a[193:203, 125:216:4] = 2; ps.append(a)
        m = Y.badges(ps); self.assertTrue(m[191:205, 125:215].all()); self.assertLess(m.sum(), 4000); out = Y.tidy(ps[0], 50, m); self.assertFalse((out == 2).any()); self.assertTrue((out[190:206, 175:215] == 1).all())
        self.assertFalse(Y.badges([np.pad(np.full((200, 200), i % 3, np.uint8), 100, constant_values=(i + 1) % 3) for i in range(6)]).any())          # a panel's outline is no badge

    def test_small_lettering_goes(self):
        a = np.zeros((200, 200), np.uint8); a[50:150, 50:150] = 1; a[80:90, 80:90] = 2; out = Y.tidy(a); self.assertEqual((out[85, 85], out[60, 60], out[5, 5]), (1, 1, 0))


if __name__ == "__main__": unittest.main()
