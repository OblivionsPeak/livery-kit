import json, tempfile, unittest
from pathlib import Path
import numpy as np
from kit.forge import transfer as T


class CentreLine(unittest.TestCase):
    """Synthetic car: axis y=1023.5 (axis_sum 2048); island 1 = nose, 2 = roof, both self-mirrored; 3/4 paired sides."""
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); r = Path(self.t.name); (r / "cars/x").mkdir(parents=True)
        json.dump({"mirrors": {"body": {"axis_sum": 2048, "pairs": [[3, 4]]}}}, open(r / "cars/x/car.json", "w"))
        self.old = T.V.R; T.V.R = r
        isl = np.zeros((T.N, T.N), np.int32)
        isl[900:1148, 100:600] = 1; isl[900:1148, 700:800] = 2; isl[900:1148, 850:1200] = 5   # windscreen gap, roof, engine cover
        isl[200:300, 100:600] = 3; isl[1748:1848, 100:600] = 4
        self.isl = isl

    def tearDown(self):
        T.V.R = self.old; self.t.cleanup()

    def test_bridges_roof_and_mirrors(self):
        lb = np.where(self.isl > 0, 0, -1)
        lb[1000:1048, 100:600] = 1; lb[1004:1044, 900:1200] = 1          # stripe on nose and engine cover, none on the roof
        lb[1048:1100, 300:400] = 1                                        # one-sided bulge below the axis
        out = T.centre_line(lb, self.isl, "x", 0)
        self.assertTrue((out[1010:1038, 710:790] == 1).all())             # roof carries the stripe
        m = self.isl == 1
        self.assertTrue((out[m] == out[2047 - np.arange(T.N)][m]).all())  # nose symmetric: the bulge is on both sides

    def test_grid_veto_drops_pair(self):
        lb = np.where(self.isl > 0, 0, -1); lb[220:260, 200:300] = 1; lb[1788:1828, 200:300] = 1
        gvt = np.zeros((2, T.N, T.N), np.float32); gvt[0] = 1.0           # grid says base everywhere
        seen = np.zeros((T.N, T.N), np.float32); seen[200:300] = 1.0       # only side 3 well seen
        out = T.grid_veto(lb, self.isl, "x", 0, gvt, seen, log=lambda *a: None)
        self.assertEqual(int((out == 1).sum()), 0)                        # both sides dropped



class Grounded(unittest.TestCase):
    def test_unseen_piece_off_the_stripe_is_dropped(self):
        from kit.forge import inspect as I
        with tempfile.TemporaryDirectory() as t:
            r = Path(t); (r / "cars/x").mkdir(parents=True)
            json.dump({"mirrors": {"body": {"axis_sum": 2048, "pairs": []}}}, open(r / "cars/x/car.json", "w"))
            old = I.V.R; I.V.R = r
            try:
                isl = np.zeros((T.N, T.N), np.int32); isl[900:1148, 100:1200] = 1
                lb = np.where(isl > 0, 0, -1)
                lb[1000:1048, 100:600] = 1                                # stripe, seen and supported
                lb[1000:1048, 700:900] = 1                                # unseen, on the axis 100 texels on: same stripe
                lb[920:960, 1000:1100] = 1                                # unseen blob off the axis, touching nothing
                gvt = np.zeros((2, T.N, T.N), np.float32); gvt[0] = 1; gvt[1, :, 100:600] = 5
                gseen = np.zeros((T.N, T.N), np.float32); gseen[:, 100:600] = 1
                ps, ok = I.grounded(lb, "x", isl, 0, gvt, gseen, {}, set())
            finally:
                I.V.R = old
            kept = sorted(int(np.nonzero(ps[i][1])[1].min()) for i in ok)
            self.assertEqual(kept, [100, 700])


class Finishes(unittest.TestCase):
    def test_brief_words_pick_finishes(self):
        from kit.forge import pipeline as P
        pal = np.array([[90, 204, 255], [243, 134, 0], [0, 29, 107]]); sh = [.9, .09, .01]
        self.assertEqual(P.finishes("powder blue body with a wide bright orange stripe", pal, sh), {})
        self.assertEqual(P.finishes("matte blue body, metallic orange stripe, gloss navy pinstripes", pal, sh),
                         {0: "matte", 1: "metallic", 2: "gloss"})
        pal2 = np.array([[200, 20, 25], [240, 130, 10], [245, 245, 245]])
        self.assertEqual(P.finishes("chrome red accents and satin white", pal2, [.2, .5, .3]), {0: "chrome", 2: "satin"})


class Keylines(unittest.TestCase):
    def test_line_drawn_beside_band_where_votes_had_it(self):
        isl = np.zeros((T.N, T.N), np.int32); isl[100:400, 100:900] = 1
        lb = np.where(isl > 0, 0, -1); lb[200:260, 200:800] = 1                  # band
        vt = np.zeros((3, T.N, T.N), np.float32); vt[0][isl > 0] = 1
        vt[1, 200:260, 200:800] = 2
        for x in range(200, 800, 40): vt[2, 270:278, x:x + 20] = 3             # broken navy line 10 texels below
        out = T.keylines(lb, vt, isl, 0, {2})
        row = out[268:282, 220:780]
        self.assertGreater((row == 2).any(0).mean(), .9)                        # one continuous line along the band
        self.assertFalse((out[100:190] == 2).any())                             # nothing on the side with no evidence
        self.assertFalse((T.thin_colours(vt, isl) & np.array([False, True, False])).any())   # band isn't "thin"


if __name__ == "__main__":
    unittest.main()
