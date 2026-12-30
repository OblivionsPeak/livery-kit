import unittest
from unittest import mock
import numpy as np
from kit.forge import judge as J, plates as P

H = 200


class Plates(unittest.TestCase):
    def setUp(self):
        self.isl = np.ones((H, H), int); self.isl[:, 150:] = 2; a, b = np.zeros((2, H, H), bool); a[40:70, 30:70] = True; b[120:150, 100:146] = True; self.boxes = [a, b]; self.dark = False
        for n, f in (("boxes", lambda *x: self.boxes), ("dark", lambda c: self.dark)): p = mock.patch.object(J, n, f); p.start(); self.addCleanup(p.stop)

    def sheet(self, rgb, pal): return P.sheet("x", self.isl, None, rgb, pal)

    def test_a_readable_number_gets_no_panel(self):
        self.assertIsNone(self.sheet(np.full((H, H, 3), (150, 15, 20), np.uint8), [(150, 15, 20)]))

    def test_yellow_gets_a_dark_one_from_the_livery(self):
        rgb = np.full((H, H, 3), (245, 210, 20), np.uint8); s = self.sheet(rgb, [(245, 210, 20), (20, 30, 90)]); self.assertEqual(s[55, 50].tolist(), [20, 30, 90, 255]); self.assertEqual(s[0, 0, 3], 0)
        self.assertEqual(s[35, 25, 3], 0); self.assertGreater(s[35, 50, 3], 0)          # past the number, corners rounded
        self.assertEqual(self.sheet(rgb, [(245, 210, 20)])[55, 50, :3].tolist(), [22, 22, 24])

    def test_a_black_number_on_a_navy_stripe_gets_the_cream(self):
        self.dark = True; rgb = np.full((H, H, 3), (242, 232, 205), np.uint8); rgb[:, :80] = (15, 25, 90); s = self.sheet(rgb, [(242, 232, 205), (15, 25, 90)])
        self.assertEqual(s[55, 50].tolist(), [242, 232, 205, 255]); self.assertEqual(s[135, 120, 3], 0)          # the other one reads

    def test_a_panel_stays_on_its_own_part(self):
        s = self.sheet(np.full((H, H, 3), 250, np.uint8), [(250, 250, 250)]); self.assertGreater(s[135, 149, 3], 0); self.assertEqual(s[:, 150:, 3].max(), 0)

    def test_an_almost_unreadable_number_matches_its_neighbour(self):
        rgb = np.full((H, H, 3), 163, np.uint8); self.assertIsNone(self.sheet(rgb, [(0, 0, 0)])); rgb[:100] = 250; self.assertGreater(self.sheet(rgb, [(0, 0, 0)])[135, 120, 3], 0)

    def test_a_place_the_sim_leaves_blank_is_no_number(self):
        ys, xs = np.nonzero(np.ones((H, H))); g = np.full((H, H), 120.); v = [(ys, xs, ys, xs, g)]; m = self.boxes[0]; self.assertTrue(J.empty(m, v)); self.assertFalse(J.empty(m, []))
        g[50:60, 40:60] = 200; self.assertFalse(J.empty(m, v)); name = np.zeros((H, H), bool); name[100:115, 20:90] = True; g[:] = 120; self.assertFalse(J.empty(name, v))


if __name__ == "__main__": unittest.main()
