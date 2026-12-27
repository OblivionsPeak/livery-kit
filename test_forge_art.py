import tempfile, unittest
from unittest import mock
from pathlib import Path
import numpy as np
from PIL import Image
from kit.forge import art as A, feature as F, wear as W, pipeline as P, shapes as H, geometry as Q, space, views as V


class PanelGaps(unittest.TestCase):
    """The strip between two panels is part of what the sim shows at a joint (a cream line across a bull's snout, 2026-12-26)."""
    def setUp(self):
        self.isl = np.zeros((60, 60), int); self.isl[5:25, 5:55] = 1; self.isl[33:55, 5:55] = 2          # 8 px apart
        self.im = np.zeros((60, 60, 4), np.uint8); self.im[self.isl == 1] = (200, 0, 0, 255); self.im[self.isl == 2] = (0, 0, 200, 255); self.im[:, 30:][self.isl[:, 30:] == 2] = 0

    def test_a_picture_runs_on_from_the_nearer_panel(self):
        a = A.past(self.im, self.isl); self.assertEqual(a[27, 15].tolist(), [200, 0, 0, 255]); self.assertEqual(a[31, 15].tolist(), [0, 0, 200, 255])

    def test_a_bare_panel_stays_bare_to_its_edge_and_no_panel_changes(self):
        a = A.past(self.im, self.isl); self.assertEqual(a[31, 45, 3], 0); on = self.isl > 0; np.testing.assert_array_equal(a[on], self.im[on]); self.assertEqual(A.past(self.im, self.isl, 2)[2, 15, 3], 0)

    def test_enlarged_by_the_engine_the_edge_keeps_its_full_colour(self):
        big = lambda a: np.asarray(Image.fromarray(a).resize((120, 120), Image.LANCZOS))[48:50, 20:60, 3].min()
        self.assertLess(big(self.im), 250); self.assertEqual(big(A.past(self.im, self.isl)), 255)


class Plan(unittest.TestCase):
    def test_fade_words_leave_a_solid_colour_for_klein(self):
        for b in ("silver body with a purple to orange colour fade along the sides", "silver body, sides fading from purple to orange",
                  "silver body with purple fading into orange on the sides"):
            t, i = A.plan(b); self.assertEqual(i, [{"kind": "fade", "on": "purple", "to": "orange"}], b); self.assertIn("purple", t); self.assertNotRegex(t, "orange|fad")

    def test_textures_and_plain_briefs(self):
        t, i = A.plan("matte navy body with a topographic pattern, orange nose"); self.assertEqual((t, i), ("matte navy body, orange nose", [{"kind": "topo", "on": "matte navy"}]))
        t, i = A.plan("white body with a black carbon fibre bonnet"); self.assertEqual(i[0]["on"], "black"); self.assertIn("black bonnet", t)
        t, i = A.plan("black body with gold speed streaks, red mirrors"); self.assertEqual((t, i), ("black body, red mirrors", [{"kind": "streaks", "on": "black", "to": "gold"}]))
        for b in ("two-tone: black upper half, lime green lower half split by a sharp diagonal line", "yellow body with a black camouflage pattern of large angular shapes"):
            self.assertEqual(A.plan(b), (b, []))

    def test_settle_finds_palette_colours(self):
        pal = np.array([[190, 190, 195], [110, 40, 150], [235, 120, 20]], np.uint8)
        self.assertEqual(A.settle([{"kind": "fade", "on": "purple", "to": "orange"}, {"kind": "topo", "on": None}], pal, 0),
                         [{"colour": 1, "kind": "fade", "to": [235, 120, 20]}, {"colour": 0, "kind": "topo"}])


class Draw(unittest.TestCase):
    def test_fade_runs_front_to_rear_across_panels_and_unplaced_texels_survive(self):
        lb = np.full((V.N, V.N), -1, np.int32); lb[:100, :400] = 0; X = np.full((V.N, V.N, 3), np.nan, np.float32)
        X[:100, :200] = 0; X[:100, :200, 0] = np.linspace(.5, 0, 200); X[:100, 200:390] = 0; X[:100, 200:390, 0] = np.linspace(-.5, 0, 190)      # second panel lies backwards
        with tempfile.TemporaryDirectory() as d:
            im = np.asarray(Image.open(A.write([{"colour": 0, "kind": "fade", "to": [255, 255, 255]}], lb, np.zeros((1, 3), np.uint8), X, Path(d))[0]))
        self.assertLess(im[50, 2, 0], 10); self.assertGreater(im[50, 202, 0], 245); self.assertLess(abs(int(im[50, 198, 0]) - int(im[50, 388, 0])), 4)
        self.assertEqual(im[50, 395, 3], 255)

    def test_every_texture_draws(self):
        p = np.random.default_rng(0).uniform(-.5, .5, (5000, 3)).astype(np.float32)
        for k in A.TEXTURES:
            t = A.tone(k, p, np.indices((50, 100)).reshape(2, -1)); self.assertTrue((t >= -.2).all() and (t <= 1.2).all() and t.std() > .05, k)


class Shape(unittest.TestCase):
    def test_two_cameras_give_back_the_points(self):
        rng = np.random.default_rng(1); G = V.N // space.Q; X = rng.uniform(-.3, .3, (G * G, 3)); cams = {}; obs = {}
        for v, r in (("a", [0, 0, 0]), ("b", [0, .8, 0])):
            cams[v] = np.array(r + [0, 0, 2, 1500, 500, 300], float); obs[v, 1] = space.project(cams[v], X).reshape(G, G, 2)
        Y, e = space.triangulate(cams, obs); self.assertLess(np.abs(Y.reshape(-1, 3) - X).max(), 1e-6); self.assertLess(e.max(), 1e-3)


class BodyFade(unittest.TestCase):
    def test_body_fading_into(self):
        brief, items = A.plan("deep teal body fading into black, orange mirrors"); self.assertEqual(items[0]["kind"], "fade"); self.assertEqual(items[0]["to"], "black"); self.assertNotIn("black", brief); self.assertIn("body", brief)


class Finish(unittest.TestCase):
    def test_wear_words(self):
        self.assertEqual(W.plan("weathered olive body, white stripe"), ("olive body, white stripe", .6))
        self.assertEqual(W.plan("olive body, white stripe, heavily worn paint"), ("olive body, white stripe", 1.0))
        self.assertEqual(W.plan("olive body with a slightly worn finish, white stripe"), ("olive body, white stripe", .3)); self.assertEqual(W.plan("red body"), ("red body", 0.0))

    def test_line_finish_stays_off_the_body(self):
        words, items = A.plan("matte black body with metallic gold contour lines"); pal = np.array([[15, 15, 15]], np.uint8)
        self.assertEqual(A.settle(items, pal, 0)[0]["finish"], "metallic"); self.assertEqual(P.finishes(words, pal, [1.0]), {0: "matte"})

    def test_panel_edges_face_like_their_panel(self):
        from kit.forge import shapes as H
        X = np.zeros((60, 80, 3), np.float32); X[..., 0] = np.arange(80) * .001; X[..., 2] = np.arange(60)[:, None] * .001; X[:, 40:, 1] = .008          # two upright panels, one a little further out
        isl = np.ones((60, 80), int); isl[:, 40:] = 2; self.assertGreater((np.abs(A.normals(X)[..., 1]) < .5).sum(), 0)
        self.assertGreater(np.abs(H.facing(X, isl)[..., 1]).min(), .99)

    def test_lines_stop_short_of_a_shape_in_their_colour(self):
        lb = np.zeros((60, 80), int); lb[:, 40:] = 1; pal = np.array([[0, 90, 0], [200, 160, 50]], np.uint8); it = {"kind": "topo", "colour": 0, "to": [200, 160, 50]}
        c = A.clear(it, 0, lb, pal); self.assertEqual(c[30, 35], 0); self.assertEqual(c[30, 5], 1)
        self.assertTrue((A.clear({**it, "to": [255, 255, 255]}, 0, lb, pal) == 1).all())

    def test_metal_starts_brighter(self):
        self.assertEqual(A.shine((200, 160, 50), "metallic"), [250, 200, 62]); self.assertEqual(A.shine((200, 160, 50), None), [200, 160, 50]); self.assertEqual(A.shine((10, 25, 90), "metallic"), [10, 25, 90])

    def test_more_wear_shows_more_metal(self):
        y, x = np.mgrid[:300, :300] / 300.; X = np.dstack([x - .5, np.full_like(x, .2), y * .3]).astype(np.float32); isl = np.ones((300, 300), int); isl[:, 150:] = 2
        m = [(W.sheets(X, isl, a)[1][..., 0] > 150).mean() for a in (.3, 1)]; self.assertGreater(m[1], m[0]); self.assertLess(m[1], .3)


class Snap(unittest.TestCase):
    def test_shades_join_the_named_colour(self):
        pal = np.array([[245, 245, 245], [192, 66, 255], [211, 0, 255], [192, 117, 255], [255, 209, 66]], np.uint8); lb = np.array([[0, 0, 0, 1, 2, 3, 3, 4, -1]])
        words = "silver body with a purple to orange colour fade along the sides"; out, p, l = H.snap(lb, pal, [False] * 5, words, A.plan(words)[1], log=lambda m: None)
        self.assertEqual(len(p), 2); self.assertEqual(out.tolist(), [[0, 0, 0, 1, 1, 1, 1, 1, -1]])

    def test_named_colours_stay_apart(self):
        pal = np.array([[245, 245, 245], [0, 10, 245], [237, 0, 6], [0, 130, 60]], np.uint8); lb = np.array([[0, 1, 2, 3]])
        self.assertEqual(len(H.snap(lb, pal, [False] * 4, "white body with blue and red chevrons", (), log=lambda m: None)[1]), 4)


class Geometry(unittest.TestCase):
    def test_brief(self):
        self.assertEqual(Q.plan("white body with bold blue and red chevrons sweeping back from the nose"), ("white body", [{"kind": "chevrons", "colours": ["blue", "red"]}]))
        self.assertEqual(Q.plan("matte black body with gold geometric triangles on the sides and a gold stripe over the roof"), ("matte black body and a gold stripe over the roof", [{"kind": "triangles", "colours": ["gold"]}]))
        self.assertEqual(Q.plan("two-tone: black upper half, lime green lower half split by a sharp diagonal line")[1][0]["kind"], "split")
        self.assertEqual(Q.plan("teal body, orange slash along the sides, orange mirrors"), ("teal body, orange mirrors", [{"kind": "slash", "colours": ["orange"]}]))
        self.assertEqual(Q.plan("deep red body with a white centre stripe")[1][0]["kind"], "centre")

    def test_camo_brief(self):
        self.assertEqual(Q.plan("sand body with a brown camouflage pattern, black mirrors"), ("sand body, black mirrors", [{"kind": "camo", "colours": ["brown"], "angular": False}]))
        self.assertEqual(Q.plan("dark green and black camo body, red mirrors")[0], "dark green body, red mirrors")
        self.assertTrue(Q.plan("yellow body with a black camouflage pattern of large angular shapes")[1][0]["angular"])
        self.assertEqual(Q.plan("navy body, large angular navy and grey camouflage shapes on the rear third only")[1], [])

    def test_lines_on_chrome_stand_well_clear_of_it(self):
        g = (24, 72, 40); self.assertGreater(A.etched(g)[1], A.quiet(g)[1] + 50); self.assertLess(sum(A.etched((230, 230, 230))), 400)

    def test_dark_coloured_chrome_is_lifted(self):
        g = A.mirror((24, 72, 40)); self.assertEqual(max(g), 200); self.assertGreater(g[1], g[0]); self.assertEqual(A.mirror((15, 15, 18)), [15, 15, 18]); self.assertEqual(max(A.mirror((200, 160, 50))), 250); self.assertEqual(A.shine((24, 72, 40), "chrome"), g)

    def test_digital_camo_comes_in_squares(self):
        x = np.linspace(-.5, .5, 4001); p = np.stack([x, x * 0 + .1, x * 0 + .1], 1); _, i = Q.camo(p, ["grey", "black"], "digital"); at = x[np.nonzero(np.diff(i))[0]]
        self.assertGreater(len(at), 5); off = np.abs((at / .011 - .5) - np.round(at / .011 - .5)); self.assertLess(off.max(), .05)

    def test_more_ways_to_say_it(self):
        two = lambda b: (Q.plan(b)[0], [(i["kind"], i["colours"]) for i in Q.plan(b)[1]])
        self.assertEqual(two("olive, tan and dark brown camouflage, orange mirrors"), ("olive body, orange mirrors", [("camo", ["olive", "tan", "dark brown"])]))
        self.assertEqual(two("white body with a black lower half and a thin red line between them, red mirrors"), ("white body, red mirrors", [("split", ["white", "black", "red"])]))
        self.assertEqual(two("bronze and black tiger stripes over the whole car, black mirrors"), ("bronze body, black mirrors", [("tiger", ["black"])]))
        self.assertEqual(two("grey digital camouflage with red accents"), ("grey body with red accents", [("camo", ["grey"])]))
        self.assertEqual(two("orange body with black tiger stripes"), ("orange body", [("tiger", ["black"])]))
        self.assertEqual(two("grey body with a wide lime green stripe down the centre, lime green mirrors"), ("grey body, lime green mirrors", [("centre", ["lime green"])]))
        self.assertTrue(Q.plan("black body with gold racing stripes")[1][0]["twin"]); self.assertEqual(Q.plan("white body with red stripes on the rear")[1], [])
        self.assertEqual(len(Q.camo(np.random.default_rng(0).uniform(-.5, .5, (3000, 3)), ["olive", "tan", "dark brown"])[0]), 3)

    def test_camo_covers_the_body_in_several_tones(self):
        X = np.full((V.N, V.N, 3), np.nan, np.float32); v, u = np.mgrid[0:600, 0:1000] * .001; isl = np.zeros((V.N, V.N), int)
        for i, y in enumerate((-.2, .2)): X[i * 700:i * 700 + 600, :1000] = np.stack([.5 - u, np.full_like(u, y), v * .4], -1); isl[i * 700:i * 700 + 600, :1000] = i + 1
        lb, pal, _, exact = Q.draw(np.where(isl > 0, 0, -1), np.array([[230, 176, 34]], np.uint8), [False], [{"kind": "camo", "colours": ["brown"]}], X, isl, "sand body, black mirrors", log=lambda m: 0)
        share = np.bincount(lb[lb >= 0], minlength=len(pal)) / (lb >= 0).sum(); self.assertEqual(share[0], 0); self.assertEqual(sum(share > .08), 4); self.assertEqual(pal[exact[0]].tolist(), A.rgb("sand"))

    def test_named_colour_wins_when_klein_is_far_off(self):
        lb = np.zeros((40, 40), int); quiet = lambda m: 0
        self.assertEqual(H.snap(lb, np.array([[230, 176, 34]], np.uint8), [False], "sand body", log=quiet)[1][0].tolist(), A.rgb("sand"))
        self.assertEqual(H.snap(lb, np.array([[0, 91, 0]], np.uint8), [False], "dark green body", log=quiet)[1][0].tolist(), [0, 91, 0]); self.assertLess(max(A.rgb("charcoal grey")), 70)

    def test_narrow_gaps_survive_when_exact(self):
        lb = np.zeros((V.N, V.N), int); lb[500:700, 500:700] = 1; lb[500:700, 707:900] = 1; isl = np.ones_like(lb)
        gap = lambda **k: P.T.vector_masks(lb, 2, isl, 0, **k)[1][1200, 1402:1412].any(); self.assertTrue(gap()); self.assertFalse(gap(exact=[1]))

    def test_other_face_of_an_endplate(self):
        isl = np.zeros((300, 300), int); isl[10:90, 10:60] = 1; isl[10:90, 100:150] = 2; isl[150:290, 10:200] = 3; X = np.full((300, 300, 3), np.nan); X[isl == 1] = 0; X[isl == 3] = 0
        f = H.faces(isl == 1, X, isl); self.assertTrue(f[isl == 2].all()); self.assertFalse(f[isl != 2].any())


class Figure(unittest.TestCase):
    def test_brief(self):
        self.assertEqual(F.plan("teal body, a roaring tiger graphic on each side, gold mirrors"), ("teal body, gold mirrors", ["roaring tiger"]))
        self.assertEqual(F.plan("white body with a fiery gargoyle artwork along the sides and red mirrors"), ("white body and red mirrors", ["fiery gargoyle"]))
        self.assertEqual(F.plan("black body, one wide white slash along each side")[1], [])

    def test_cutout_drops_backdrop_and_trapped_pockets(self):
        a = np.full((200, 300, 3), (230, 0, 200), np.uint8); a[50:150, 60:240] = (240, 140, 20); a[80:120, 100:150] = (230, 0, 200)
        c = np.asarray(F.cutout(Image.fromarray(a), "magenta")); self.assertLess(abs(c.shape[1] - 180), 6); self.assertEqual(c[50, 60, 3], 0); self.assertEqual(c[10, 100, 3], 255)

    def test_cutout_trims_streaks_and_backdrop_tint(self):
        a = np.full((300, 600, 3), (230, 0, 200), np.uint8); a[50:250, 60:260] = (120, 120, 125); a[145:149, 260:560] = (10, 10, 10); a[100:140, 100:140] = (150, 60, 140)
        c = np.asarray(F.cutout(Image.fromarray(a), "magenta")); self.assertLess(c.shape[1], 240); p = c[70, 60, :3].astype(int); self.assertLess(np.ptp(p), 12)

    def test_panther_is_described_as_one(self):
        self.assertIn("no stripes", F.prompt("roaring panther", [(25, 25, 25)], "green")); self.assertTrue(F.prompt("fiery gargoyle", [(25, 25, 25)], "green").startswith("fiery gargoyle: "))

    def test_tall_artwork_fits_the_flank(self):
        room = np.zeros((90, 250), np.float32); room[20:62, 40:200] = 1; big = lambda h, w: F.spot(np.full((h, w, 4), 255, np.uint8), room, .004)[0] * w
        self.assertLess(big(400, 400), .2); self.assertGreaterEqual(big(200, 400), .239)

    def test_smeared_pixels_are_left_out(self):
        from kit.forge import space, views as V
        y, x = np.mgrid[:80, :160].astype(np.float32); u = x * 4 + 200; u[:, 80:] = np.floor(u[:, 80:] / 60) * 60          # right half in blocks
        uv = np.dstack([u, y * 4 + 200]); view = {"mask": np.ones((80, 160), bool), "verified": np.ones((80, 160), bool), "uv": uv}
        with mock.patch.object(V, "texel_index", lambda v, ys, xs: (v["uv"][ys, xs, 1].astype(int), v["uv"][ys, xs, 0].astype(int))): m = space.sharp(view, np.ones((V.N, V.N), int))
        self.assertGreater(m[10:70, 10:70].mean(), .95); self.assertLess(m[10:70, 90:150].mean(), .2)

    def test_a_scorpion_is_drawn_whole(self):
        self.assertIn("whole creature", F.prompt("scorpion", [(25, 25, 25)], "green")); self.assertIn("head and neck", F.prompt("black wolf", [(25, 25, 25)], "green"))

    def test_a_parts_colour_is_cleared_elsewhere(self):
        X = np.full((40, 40, 3), np.nan, np.float32); g = np.linspace(-.5, .5, 40); X[..., 0], X[..., 1], X[..., 2] = g[None], g[:, None] * .4, .1
        lb = np.zeros((40, 40), int); lb[5:9, 5:9] = 1; pal = np.array([[245, 245, 245], [220, 20, 20]], np.uint8); isl = np.ones((40, 40), int)
        out, p, _, _ = Q.draw(lb, pal, np.zeros(2, bool), [{"kind": "tiger", "colours": ["black"]}], X, isl, "white car, red mirrors", lambda *a: 0); self.assertFalse((out == 1).any())
        out, p, _, _ = Q.draw(lb, pal, np.zeros(2, bool), [{"kind": "tiger", "colours": ["black"]}], X, isl, "white car with red accents", lambda *a: 0); self.assertTrue((out == 1).any())

    def test_black_is_no_silver_and_dark_is_dark(self):
        self.assertEqual(H.tinted([[25, 25, 25]], A.rgb("silver")).tolist(), [99]); lb = np.zeros((40, 40), int)
        self.assertEqual(H.snap(lb, np.array([[174, 0, 13]], np.uint8), [False], "dark red body", log=lambda m: 0)[1][0].tolist(), A.rgb("dark red")); self.assertLess(sum(A.rgb("royal blue")), sum(A.rgb("blue")))

    def test_figure_has_no_pinholes(self):
        isl = np.zeros((300, 300), int); isl[20:280, 20:280] = 1; ok = isl > 0; M = np.zeros_like(ok); M[60:240, 60:240] = True; M[100:112, 100:125] = False
        out = np.zeros_like(ok); out[ok] = F.solid(M[ok], np.ones(ok.sum(), bool), ok, isl); self.assertTrue(out[100:112, 100:125].all()); self.assertFalse(out[25:40, 25:40].any())

    def test_panel_without_a_partner_is_lonely(self):
        g = np.random.default_rng(0); a = g.uniform(0, .1, (2000, 3)) + (0, .2, .1); b = a * (1, -1, 1); c = a[:900] + (.3, 0, 0)
        sh = type("S", (), {"p": np.vstack([a, b, c]), "isl": np.r_[np.full(2000, 1), np.full(2000, 2), np.full(900, 3)]}); self.assertEqual(F.lonely(sh, np.ones(4900, bool)), [3])

    def test_fin_measured_askew_takes_no_figure(self):
        y = np.linspace(0, .24, 500); p = np.zeros((1500, 3)); p[:, 1] = np.r_[-y, y, np.full(500, .2)]; isl = np.repeat([1, 2, 3], 500)          # 1 askew, 2 the same but paired, 3 a lone flank panel
        self.assertEqual(F.astray(p, isl, [2], .24), [1])

    def test_colour_words(self):
        self.assertEqual(A.plan("burgundy body fading into black")[1], [{"kind": "fade", "on": "burgundy", "to": "black"}])
        self.assertEqual(A.plan("deep blue body fading into turquoise, white mirrors")[1][0]["to"], "turquoise")
        self.assertEqual(Q.plan("matte black body with bold copper chevrons, copper mirrors")[1][0]["colours"], ["copper"])
        self.assertEqual(A.rgb("forest green"), [24, 72, 40]); self.assertLess(sum(A.rgb("dark olive green")), sum(A.rgb("olive green"))); self.assertEqual(A.rgb("charcoal grey"), [56, 57, 60])
        import re; self.assertEqual(re.findall(A._C, "a covered tank in navy blue", re.I), ["navy blue"])          # no red, no tan
        self.assertEqual(A.unknown("puce body fading into zaffre, gold mirrors"), ["puce", "zaffre"]); self.assertEqual(A.unknown("matte black body, silver wing mirrors"), []); self.assertEqual(A.unknown("british racing green body, yellow accents"), [])

    def test_a_creature_needs_no_word_like_graphic(self):
        self.assertEqual(F.plan("forest green body, a gold stag head on each side, gold mirrors"), ("forest green body, gold mirrors", ["gold stag head"]))
        for b in ("black body, a gold stripe on each side", "white body with red numbers on the sides"): self.assertEqual(F.plan(b), (b, []))

    def test_a_bare_body_gets_quiet_lines(self):
        b = "forest green body, gold mirrors"; self.assertTrue(A.bare(b, b)); self.assertFalse(A.bare("green body, white roof", "")); self.assertFalse(A.bare(b, "plain " + b))
        L = lambda c: A.T.lab(np.array([[c]], np.uint8))[0, 0, 0]
        for n in ("black", "white", "navy", "forest green", "red", "yellow", "sand", "purple"): d = abs(L(A.quiet(A.rgb(n))) - L(A.rgb(n))); self.assertTrue(9 < d < 25, (n, d))

    def test_black_is_no_dark_brown(self):
        self.assertEqual(H.tinted([[66, 42, 24], [25, 25, 25]], A.rgb("black")).tolist(), [99, 0]); self.assertEqual(H.tinted([[66, 42, 24]], A.rgb("gold")).tolist(), [0])

    def test_a_whole_creature_stays_clear_of_the_wheel(self):
        im = np.full((100, 200, 4), 255.0, np.float32); room = np.zeros((90, 250), np.float32); room[20:62, 40:110] = .8; room[20:62, 110:160] = 1          # the squarest bodywork right by the wheel at 160
        end = lambda whole: (lambda r: (r[1] / .004) + 200 * r[0] / .004)(F.spot(im, room, .004, whole)); self.assertGreater(end(False), 164); self.assertLess(end(True), 162)

    def test_a_head_shrinks_to_stay_below_the_shoulder(self):
        im = np.full((200, 200, 4), 255.0, np.float32); room = np.zeros((90, 250), np.float32); room[30:62, 20:220] = 1
        k, x, y, fit = F.spot(im, room, .004); self.assertGreater(y / .004, 28); self.assertLess((y + 200 * k) / .004, 64); self.assertGreater(fit, .9)

    def test_spot_keeps_the_head_on_bodywork(self):
        im = np.full((100, 200, 4), 255.0, np.float32); room = np.ones((90, 250), np.float32); room[:, 100:140] = -.5                                     # a step in the bodywork
        k, x, y, fit = F.spot(im, room, .004); c0, c1 = x / .004, (x + .55 * 200 * k) / .004; self.assertTrue(c1 < 103 or c0 > 137, (c0, c1)); self.assertGreater(fit, .8)


class Tidy(unittest.TestCase):
    """A box car: each side panel and the top are flat panels on the sheet."""
    def setUp(self):
        n = V.N; self.X = np.full((n, n, 3), np.nan, np.float32); self.isl = np.zeros((n, n), np.int32); x = np.linspace(.5, -.5, 1000); z = np.linspace(.05, .25, 200)
        for i, (y0, f) in enumerate(((0, lambda t: (-.2, .25 - (t - .05))), (300, lambda t: ((t - .15) * 2, .25)), (600, lambda t: (.2, .25 - (t - .05))))):
            for r, t in enumerate(z): y, h = f(t); self.X[y0 + r, :1000] = np.stack([x, np.full(1000, y), np.full(1000, h)], -1)
            self.isl[y0:y0 + 200, :1000] = i + 1
        self.lb = np.where(self.isl > 0, 0, -1); self.pal = np.array([[20, 20, 20], [240, 110, 10]], np.uint8)

    def go(self, brief): return H.clean(self.lb, self.pal, [False, False], self.X, self.isl, brief, log=lambda m: None)[0]

    def test_ragged_band_is_straightened_and_mirrored(self):
        r = np.random.default_rng(0); top = 60 + np.cumsum(r.integers(-2, 3, 1000)).clip(-8, 8)
        for c in range(200, 800): self.lb[top[c]:top[c] + 70, c] = 1
        out = self.go("black body, orange slash along the sides"); a = out[:200, 300:700] == 1; self.assertGreater(a.sum(), 20000)
        self.assertLess(np.abs(np.diff(a.argmax(0))).sum(), 25); self.assertGreater((a == (out[600:800, 300:700] == 1)).mean(), .97)       # klein's edge: about 400

    def test_loose_blob_goes_unless_the_design_is_camo(self):
        self.lb[100:130, 300:330] = 1; self.lb[300:500, 600:900] = 1
        self.assertFalse((self.go("black body, orange slash")[100:130, 300:330] == 1).any())
        self.lb[60:180, 350:560] = 1; self.assertTrue((self.go("black body with orange camouflage")[100:130, 300:330] == 1).any())

    def test_colour_named_for_parts_only_leaves_the_body(self):
        self.lb[50:150, 100:600] = 1; self.assertFalse((self.go("black body, orange mirrors") == 1).any())

    def test_part_colour_leaves_a_fading_body_even_as_linework(self):
        self.pal = np.array([[21, 64, 144], [245, 245, 245]], np.uint8); self.lb[340:460, 200:500] = 1
        out = H.clean(self.lb, self.pal, [False, True], self.X, self.isl, "deep blue body fading into turquoise, white mirrors", log=lambda m: None)[0]; self.assertFalse((out[310:490, 150:700] == 1).any())

    def test_named_parts(self):
        self.assertEqual(H.named("navy body, orange mirrors and wing endplates, black lower sills")[0], [("orange", "mirrors"), ("orange", "endplates"), ("black", "sills")])


class AnySubject(unittest.TestCase):
    def test_anything_on_each_side_is_artwork_unless_it_is_a_shape(self):
        from kit.forge import feature as F
        for w in ("rattlesnake", "spider", "pirate", "oni mask", "t-rex", "palm tree", "lightning bolt", "roaring grizzly bear", "viking skull"): self.assertEqual(F.plan(f"red body with white accents, a {w} on each side"), ("red body with white accents", [w]), w)
        for w in ("white slash", "wide orange stripe", "gold chevron", "black panel", "white pinstripe", "red and white stripe", "blue lightning stripe", "carbon fibre panel", "white racing stripe", "gold contour line", "number"):
            self.assertEqual(F.plan(f"red body, a {w} on each side")[1], [], w)
        self.assertNotIn("bearded", F.prompt("viking skull", [], "green")); self.assertIn("bearded", F.prompt("viking", [], "green"))


class NamedCamo(unittest.TestCase):
    def test_a_named_camouflage_brings_its_colours(self):
        from kit.forge import geometry as Q
        self.assertEqual(Q.plan("desert camouflage body with orange accents"), ("sand body with orange accents", [{"kind": "camo", "colours": ["sand", "brown", "tan"], "angular": False}]))
        w, it = Q.plan("digital arctic camo, red mirrors"); self.assertEqual((it[0]["colours"], it[0]["angular"]), (["white", "light grey", "grey"], "digital")); self.assertIn("red mirrors", w)
        self.assertEqual(Q.plan("grey desert camouflage with red accents")[1][0]["colours"], ["grey"])


class Scraps(unittest.TestCase):
    def test_a_scrap_away_from_the_figure_goes_one_over_a_panel_gap_stays(self):
        from kit.forge import feature as F
        ty, tx = np.mgrid[:300, :300]; X = np.dstack([tx / 1000, np.full((300, 300), .2), ty / 1000]); isl = np.ones((300, 300), int); isl[:, 205:] = 2; on = np.zeros((300, 300), bool); on[50:250, 50:200] = True; on[100:115, 205:220] = True; on[180:195, 205:220] = True
        X[170:200, 205:, 1] = .16; bad = F.scraps(on, X, isl); self.assertTrue(bad[180:195, 205:220].all()); self.assertEqual(int(bad.sum()), 225)


class Edges(unittest.TestCase):
    def test_edge_pixels_blend_only_where_the_paint_follows_the_pattern(self):
        import tempfile
        from pathlib import Path
        from kit.forge import layout as Y, views as V
        a = np.zeros((40, 40), np.uint8); a[:, 20:] = 1; e = np.zeros((40, 40, 3), np.uint8); e[:, 20] = (64, 191, 0); isl = np.ones((40, 40), int); X = np.zeros((40, 40, 3)); lb = np.where(a == 0, 0, 1); a[:, 39] = 0; lb[:18] = 0
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(V, "R", Path(d)):
            (Path(d) / "cars/x/local").mkdir(parents=True); np.savez(Path(d) / "cars/x/local" / Y.SOFT, p0=e); out = Y.edges("x", 0, a, lb, isl, X, [(0, 0, 0), (200, 100, 0), (9, 9, 9)])
            self.assertIsNone(Y.edges("y", 0, a, lb, isl, X, [(0, 0, 0)] * 3))
        self.assertEqual(out[30, 20].tolist(), [150, 75, 0, 255]); self.assertEqual(int(out[5, 20, 3]), 0); self.assertEqual(int(out[30, 25, 3]), 0)


class Trim(unittest.TestCase):
    def test_short_trim_stays_and_letters_go(self):
        from kit.forge import layout as Y
        a = np.zeros((400, 400), np.uint8); a[100:200, 50:250] = 1; a[97:100, 50:250] = 2; a[300:320, 100:114] = 2; a[305:315, 104:110] = 0
        a[100:200, 300:340] = 1; a[97:100, 300:340] = 2; a[350:353, 300:340] = 2          # a short trim, and a dash of the same size on plain ground
        t = Y.tidy(a); self.assertTrue((t[97:100, 302:338] == 2).all()); self.assertTrue((t[345:358, 295:345] == 0).all()); self.assertTrue((t[97:100, 60:240] == 2).all()); self.assertTrue((t[295:325, 95:120] == 0).all())


class Lone(unittest.TestCase):
    def test_the_one_accent_named_leads(self):
        from kit.forge import layout as Y
        self.assertTrue(Y.lone("matte grey body with bright yellow accents")); self.assertFalse(Y.lone("white body with navy blue and red accents")); self.assertFalse(Y.lone("forest green body, gold mirrors"))


class Rim(unittest.TestCase):
    def test_loose_slivers_go_and_a_second_figure_stays(self):
        from kit.forge import feature as F
        im = np.zeros((400, 800, 4), np.float32); im[100:300, 100:400, 3] = 255; im[150:250, 500:600, 3] = 255; im[50:60, 700:730, 3] = 255
        al = F.outline(im)[0][..., 3]; self.assertEqual(int((al > 0).sum()), 200 * 300 + 100 * 100)

    def test_the_outline_has_no_chips_between_spikes(self):
        from scipy import ndimage as ndi
        from kit.forge import feature as F
        im = np.zeros((400, 800, 4), np.float32); im[100:300, 100:500, 3] = 255
        for y in range(105, 300, 24): im[y:y + 7, 500:640, 3] = 255
        im, rim = F.outline(im); seen = (rim > .5) & (im[..., 3] < 128); cc, n = ndi.label(seen); self.assertEqual(n, 1); self.assertTrue(seen[:, :200].any())


class Smaller(unittest.TestCase):
    def test_artwork_shrinks_a_little_rather_than_run_over_the_edge(self):
        from kit.forge import feature as F
        im = np.zeros((300, 600, 4), np.float32); im[..., 3] = 255; room = np.zeros((100, 250), np.float32); room[40:67, 20:200] = 1          # flank .108 high, picture at least .12 before
        k, x, y, fit = F.spot(im, room, .004); self.assertGreater(fit, .95); self.assertGreater(k * 600, .19)


class Bridge(unittest.TestCase):
    def test_a_strip_no_camera_read_is_crossed_evenly(self):
        from kit.forge import space
        y, x = np.mgrid[:60, :80]; flat = np.dstack([x * .004, y * .004, x * 0.]); P = flat + np.dstack([x * .001, x * 0., x * .002]); m = np.ones((60, 80), bool); sure = (x < 30) | (x >= 44) & (x < 65); bent = P.copy(); bent[:, 30:44, 0] = .15; bent[:, 65:, 0] = 9
        out = flat + space.bridge(bent - flat, m, sure); self.assertTrue(np.allclose(out[:, :65], P[:, :65], atol=1e-6)); self.assertTrue(np.allclose(out[:, 65:, 0], 9))          # past the last reading nothing changes


class OtherSide(unittest.TestCase):
    def test_an_unseen_panel_sits_opposite_its_mirror_image(self):
        from kit.forge.space import other_side
        fin = np.tril(np.ones((120, 200), bool), 40); isl = np.zeros((500, 500), int); isl[10:130, 10:210][fin] = 1; isl[300:420, 250:450][np.flipud(fin)] = 2
        yy, xx = np.mgrid[:500, :500]; X = np.full((500, 500, 3), np.nan, np.float32); m = isl == 1; X[m] = np.stack([xx / 500, np.full(xx.shape, .2), yy / 500], -1)[m]; was = X.copy()
        got = other_side(isl, X.copy()); np.testing.assert_array_equal(got[m], was[m]); self.assertTrue(np.isfinite(got[isl == 2]).all())
        np.testing.assert_allclose(got[419 - 60, 250 + 50], [60 / 500, -.2, 70 / 500], atol=.005)          # mirrored on the sheet and to the car's other side
        isl[isl == 2] = 0; isl[300:420, 250:450] = 3; isl[10:130, 250:450] = 4; X = was.copy(); X[isl == 4] = 0          # a rectangle fits every way round: no guess
        self.assertTrue(np.isnan(other_side(isl, X)[isl == 3]).all())


class Stance(unittest.TestCase):
    def test_a_nose_down_car_is_stood_level_and_one_length_long(self):
        from kit.forge import space
        g = np.random.default_rng(1); p = np.c_[g.uniform(-.7, .7, 40000), g.choice([-.3, .3], 40000), g.uniform(0, .3, 40000)]; t = np.radians(-10); c, s = np.cos(t), np.sin(t)
        X = np.c_[p[:, 0] * c - p[:, 2] * s, p[:, 1], p[:, 0] * s + p[:, 2] * c].reshape(200, 200, 3).astype(np.float32); out = space.level(X).reshape(-1, 3)
        self.assertAlmostEqual(float(np.ptp(out[:, 0])), 1, delta=.03); self.assertLess(abs(np.polyfit(out[:, 0], out[:, 2], 1)[0]), .02)

    def test_a_vent_in_the_flank_is_found(self):
        from unittest import mock
        from kit.forge import feature as F
        ty, tx = np.mgrid[:200, :200]; X = np.dstack([tx / 400, np.full((200, 200), .2), ty / 1000]).astype(np.float32); m = np.zeros((200, 200), bool); m[20:180, 20:180] = True; m[90:110, 60:90] = False
        with mock.patch("kit.forge.views.texel_index", lambda w, y, x: (y, x)), mock.patch("kit.forge.sweep.all_views", lambda car: {"a": {"mask": m}}): v = F.gaps("x", X)
        self.assertEqual(len(v), 600); self.assertTrue(np.allclose(v.mean(0), [74.5 / 400, .2, 99.5 / 1000], atol=.002))

    def test_a_flap_hanging_below_the_sill_does_not_tip_it(self):
        from kit.forge import space
        rng = np.random.default_rng(0); p = np.c_[rng.uniform(-.5, .5, 40000), np.where(rng.random(40000) < .5, -.2, .2), rng.uniform(0, .2, 40000)]; lo = (p[:, 0] > -.25) & (p[:, 0] < -.12) & (rng.random(40000) < .1); p[lo, 2] = -.1 * (p[lo, 0] + .12) / -.13
        c, s = np.cos(.1), np.sin(.1); X = np.c_[p[:, 0] * c - p[:, 2] * s, p[:, 1], p[:, 0] * s + p[:, 2] * c].reshape(200, 200, 3).astype(np.float32); out = space.level(X).reshape(-1, 3); k = ~lo
        self.assertLess(abs(np.polyfit(p[k, 0], out[k, 2] - p[k, 2], 1)[0]), .01); self.assertLess(np.abs(out[k, 2] - p[k, 2]).max(), .015)


if __name__ == "__main__": unittest.main()
