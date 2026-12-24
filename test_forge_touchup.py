import unittest
import numpy as np
from kit.forge import touchup as U, views as V


class Region(unittest.TestCase):
    def setUp(self):
        ys, xs = np.mgrid[0:100, 0:200].astype(np.float32); self.view = dict(uv=np.stack([xs, ys], -1), mask=np.ones((100, 200), bool))
        self.isl = np.zeros((V.N, V.N), np.int32); self.isl[:100, :100] = 1; self.isl[:100, 100:200] = 2
        self.lb = np.where(self.isl > 0, 0, -1); self.lb[10:20, 90:110] = 1; self.lb[60:70, 20:40] = 1

    def test_patch_crosses_panels_and_leaves_others(self):
        m = U.region(self.lb, self.isl, self.view, 95, 15); self.assertEqual(m.sum(), 200); self.assertFalse(m[65, 30])

    def test_seam_sliver_does_not_pull_in_the_neighbour(self):
        self.lb[10:20, 90:110] = 0; self.lb[30:40, 60:100] = 1; self.lb[:60, 101:200] = 1       # patch on panel 1, big art on 2
        self.lb[35, 100] = 1; self.view["mask"][35, 101] = True; uv = self.view["uv"]
        uv[36, 100] = (150, 5)                                                                  # one stray pixel maps onto panel 2's art
        self.lb[:60, 101] = 0
        m = U.region(self.lb, self.isl, self.view, 70, 35); self.assertTrue(m[35, 70]); self.assertFalse(m[5, 150])

    def test_whole_panel_and_off_car(self):
        self.assertEqual(U.region(self.lb, self.isl, self.view, 30, 65, whole_panel=True).sum(), 10000)
        self.view["mask"][0, 0] = False; self.assertIsNone(U.region(self.lb, self.isl, self.view, 0, 0))

    def test_board_click_maps_to_the_right_row(self):
        vs = {"a": self.view, "b": self.view}                                   # rows are 450 high at 900 wide
        self.assertEqual(U.locate(vs, 912 + 450, 225), ("a", 100, 50)); self.assertEqual(U.locate(vs, 912 + 450, 462 + 225), ("b", 100, 50))
        self.assertIsNone(U.locate(vs, 400, 225))


if __name__ == "__main__": unittest.main()
