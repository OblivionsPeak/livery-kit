import unittest
import numpy as np
from kit.forge import sweep as S


class Put(unittest.TestCase):
    def setUp(self):
        self.mirror = lambda a, fill=-1: a[::-1]
        self.lb = np.full((8, 4), -1, np.int32); self.D = np.zeros((8, 4), np.float32)

    def test_better_seen_half_is_copied_whole(self):
        new = np.zeros((8, 4), np.int32); new[4:] = 1
        d = np.full((8, 4), .1, np.float32); d[:4] = .5; d[1] = .05          # one row the losing half sees better
        lb, D = S.put(self.lb, self.D, new, d, self.mirror, 8)
        self.assertTrue((lb == 0).all()); self.assertTrue((D == D[::-1]).all())

    def test_one_sided_view_is_mirrored_and_final(self):
        new = np.full((8, 4), -1, np.int32); new[:4] = 2; d = np.where(new >= 0, .5, 0).astype(np.float32)
        lb, D = S.put(self.lb, self.D, new, d, self.mirror, 8); self.assertTrue((lb == 2).all())
        lb2, _ = S.put(lb, D, np.ones((8, 4), np.int32), np.full((8, 4), 9., np.float32), self.mirror, 8)
        self.assertTrue((lb2 == 2).all())                                    # an earlier view's paint is never repainted

    def test_without_mirror(self):
        lb, _ = S.put(self.lb, self.D, np.ones((8, 4), np.int32), np.ones((8, 4), np.float32), None, 0)
        self.assertTrue((lb == 1).all())


class Stripe(unittest.TestCase):
    def test_offset_bent_stripe_is_drawn_straight_on_the_axis(self):
        isl = np.ones((400, 300), np.int32); lb = np.zeros((400, 300), np.int32)
        for x in range(300): lb[230 + x // 10:290 + x // 10, x] = 1            # 60 wide, off centre and slanted
        out, D = S.centre_stripe(lb, np.zeros((400, 300), np.float32), isl, lambda a, fill=-1: a[::-1], 400, 0, [False, False, True])
        self.assertTrue((out == out[::-1]).all()); self.assertTrue((out == out[:, :1]).all())
        self.assertEqual((out[:, 0] == 1).sum(), 60); self.assertEqual((out[:, 0] == 2).sum(), 20); self.assertTrue((D == 1).all())

    def test_only_when_asked(self):
        self.assertTrue(S.STRIPE.search("a white centre stripe")); self.assertFalse(S.STRIPE.search("a gold stripe over the roof"))


class Palette(unittest.TestCase):
    def test_small_grey_stays_only_when_asked_and_its_loss_costs_score(self):
        from kit.forge import transfer as T
        ys, xs = np.mgrid[0:200, 0:200].astype(np.float32); img = np.full((200, 200, 3), (17, 42, 71), np.uint8)
        img[:, :50] = (217, 76, 0); img[:8, 100:] = (150, 152, 158); one = np.ones((200, 200), np.float32)
        view = {"v": dict(uv=np.stack([xs, ys], -1), mask=one > 0, verified=one > 0, shade=one, grey=img)}
        self.assertEqual(len(T.palette({"v": img}, view)[0]), 2)
        self.assertEqual(len(T.palette({"v": img}, view, neutrals=True)[0]), 3)
        tex = np.full((T.N, T.N, 3), (17, 42, 71), np.uint8); tex[:200, :50] = (217, 76, 0)
        self.assertLess(T.agreement({"v": img}, view, T.palette({"v": img}, view)[0], tex)["v"], .985)

    def test_a_shade_put_right_on_purpose_is_no_drift(self):
        from kit.forge import transfer as T, views as V
        tex = np.zeros((V.N, V.N, 3), np.uint8); tex[:] = (70, 20, 70); tex[:, 1000:] = (215, 184, 24); ys, xs = np.mgrid[:200, :300]; uv = np.dstack([850 + xs, 900 + ys]).astype(np.float32)
        view = {"v": {"uv": uv, "mask": np.ones((200, 300), bool), "verified": np.ones((200, 300), bool), "shade": np.ones((200, 300), np.float32), "grey": np.zeros((200, 300, 3), np.uint8)}}; img = V.render(view["v"], tex)
        now = tex.copy(); now[:, :1000] = (55, 20, 114); pal = np.array([[55, 20, 114], [215, 184, 24]], np.uint8); self.assertLess(T.agreement({"v": img}, view, pal, now)["v"], .6)
        pairs = [[[70, 20, 70], [55, 20, 114]], [[215, 184, 24]] * 2]; self.assertGreater(T.agreement({"v": img}, view, pal, now, drawn=pairs)["v"], .95)
        now[:] = (55, 20, 114); self.assertLess(T.agreement({"v": img}, view, pal, now, drawn=pairs)["v"], .6)


class Twins(unittest.TestCase):
    def test_reflected_twin_found_and_rotated_copy_refused(self):
        from kit.forge import transfer as T
        m = np.zeros((60, 90), bool); m[:, :30] = True; m[:20] = True; m[40:, 60:75] = True       # no symmetry of its own
        for f, n in ((lambda x: x.T[::-1, ::-1], 1), (lambda x: x[::-1, ::-1], 0)):
            isl = np.zeros((300, 300), np.int32); g = f(m); isl[5:65, 5:95][m] = 1; isl[150:150 + g.shape[0], 150:150 + g.shape[1]][g] = 2
            self.assertEqual(len(T.twin_panels(isl, np.zeros_like(isl, bool))), n)


class Strays(unittest.TestCase):
    def test_patch_touching_known_art_stays_loose_one_goes(self):
        ys, xs = np.mgrid[0:200, 0:200].astype(np.float32); view = dict(uv=np.stack([xs, ys], -1), mask=np.ones((200, 200), bool))
        lb = np.full((S.V.N, S.V.N), -1, np.int32); D = np.zeros(lb.shape, np.float32); new = np.full(lb.shape, 0, np.int32)
        lb[:200, :100] = 0; lb[50:80, 60:100] = 1; D[:200, :100] = 1                    # left half known, a stripe reaching its edge
        new[50:80, 100:150] = 1; new[140:170, 150:180] = 1
        out = S.drop_strays(new, lb, D, view, 0)
        self.assertTrue((out[50:80, 100:150] == 1).all()); self.assertTrue((out[140:170, 150:180] == 0).all())


if __name__ == "__main__": unittest.main()
