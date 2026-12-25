"""Car space: where on the car each template texel sits (x forward, y across, z up, car length = 1).
The calibrated views show the same texels from several angles and the car is symmetric, which is enough to recover the
cameras and triangulate. Fades and textures drawn in these coordinates run straight over panel gaps."""
import hashlib
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from . import views as V, transfer as T

Q = 4                      # worked out on a 512 grid
FLIP = np.array([1, -1, 1.0])
# Old straight side shots, too rough at panel edges to paint from but good for heights. Checked by eye against the sim one by
# one: the Cadillac's laid an endplate flat (2026-12-23). Cars captured since have the side among their views.
OLD_SIDE = {"dallarap217"}


def observe(view, islands):
    """(G,G,2) mean screen position of each coarse texel in this view, NaN where unseen."""
    from .sweep import inner
    G = V.N // Q; view = inner(view); ys, xs = np.nonzero(view["mask"] & view["verified"]); ty, tx = V.texel_index(view, ys, xs)
    ok = islands[ty, tx] > 0; ys, xs, f = ys[ok], xs[ok], (ty[ok] // Q) * G + tx[ok] // Q
    n = np.bincount(f, None, G * G); out = np.full((G * G, 2), np.nan); s = n > 0
    for i, a in enumerate((xs, ys)):
        m = np.bincount(f, a, G * G)[s] / n[s]; out[s, i] = m
        sq = np.bincount(f, a.astype(float) ** 2, G * G)[s] / n[s] - m ** 2; out[np.nonzero(s)[0][sq > 9], i] = np.nan      # one texel, two places
    out[np.isnan(out).any(1)] = np.nan
    return out.reshape(G, G, 2)


def sharp(view, islands, r=4, tol=.7):
    """The pixels whose place on the template runs on evenly. Bodywork seen almost edge-on (a hood from a low camera) decodes in smears that are
    up to 50 px out. Measured as the misfit, in screen px, of a plane through each pixel's surroundings."""
    m = view["mask"] & view["verified"]; ys, xs = np.nonzero(m); ty, tx = V.texel_index(view, ys, xs); U = np.zeros((2,) + m.shape); U[0, ys, xs], U[1, ys, xs] = tx, ty; on = np.zeros(m.shape); on[ys, xs] = islands[ty, tx] > 0
    k = (2 * r + 1,) * 2; box = lambda a: cv2.boxFilter(a.astype(np.float64), -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT); n = np.maximum(box(on), 1); mean = lambda a: box(a * on) / n
    Y, X = np.mgrid[:m.shape[0], :m.shape[1]].astype(np.float64); mx, my = mean(X), mean(Y); sxx, syy, sxy = mean(X * X) - mx ** 2, mean(Y * Y) - my ** 2, mean(X * Y) - mx * my; D = np.maximum(sxx * syy - sxy ** 2, 1e-6); J, off = [], 0
    for u in U:
        mu = mean(u); a, b = mean(u * X) - mu * mx, mean(u * Y) - mu * my; gx, gy = (a * syy - b * sxy) / D, (b * sxx - a * sxy) / D
        J.append((gx, gy)); off = off + np.maximum(mean(u * u) - mu ** 2 - gx * a - gy * b, 0)
    E, G, F = J[0][0] ** 2 + J[1][0] ** 2, J[0][1] ** 2 + J[1][1] ** 2, J[0][0] * J[0][1] + J[1][0] * J[1][1]
    least = np.sqrt(np.maximum((E + G) / 2 - np.sqrt(((E - G) / 2) ** 2 + F ** 2), 1e-9)); return m & (n > .6 * k[0] * k[1]) & (least > .3) & (np.sqrt(off) / least < tol)          # no change at all from pixel to pixel is a smear too


def project(cam, X):
    p = cv2.Rodrigues(cam[:3])[0] @ X.T + cam[3:6, None]
    return (cam[6] * p[:2] / p[2] + cam[7:9, None]).T


def solve(car, islands, log=print, strict=False):
    """(cameras, sightings, views). strict: the cameras are worked out from sharply decoded pixels alone, then place all the others."""
    from .sweep import all_views
    views = all_views(car); d = V.R / f"cars/{car}/local/views"
    if car in OLD_SIDE and "side" not in views and (d / "side.npz").is_file() and (d / "side.png").is_file(): views["side"] = V.load(car, "side")
    keys = list(views); top = V.overhead(car); G = V.N // Q
    if top is None: raise RuntimeError(f"{car} has no screenshot from straight above, and its shape can't be measured without one. Add it with Capture car.bat.")
    mir = T.mirror_fn(car, islands, centre=True)
    obs, every = {}, None
    def sight(v, view):
        o = observe(view, islands); obs[v, 1] = o
        big = np.repeat(np.repeat(o, Q, 0), Q, 1); obs[v, -1] = np.stack([mir(big[..., i], fill=np.nan) for i in (0, 1)], -1)[Q // 2::Q, Q // 2::Q]
    for v in keys: sight(v, views[v])
    if strict:
        every = dict(obs)
        for v in keys: sight(v, dict(views[v], verified=sharp(views[v], islands)))
    ot = obs[top, 1]; L = np.nanmax(ot[..., 1]) - np.nanmin(ot[..., 1])
    pair = ot[..., 0] + obs[top, -1][..., 0]; mid = np.nanmedian(pair) / 2
    X0 = np.full((G, G, 3), np.nan); X0[..., 0] = (ot[..., 1] - np.nanmean(ot[..., 1])) / L; X0[..., 1] = (ot[..., 0] - mid) / L
    # height from the view that looks most along the car: the front one, where both sides are seen and x tracks y
    def frontness(v):
        a, b = obs[v, 1][..., 0], X0[..., 1]; ok = np.isfinite(a) & np.isfinite(b)
        return abs(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 100 else 0
    fr = max((v for v in keys if v != top), key=frontness); of = obs[fr, 1]
    ok = np.isfinite(of[..., 0]) & np.isfinite(X0[..., 1]); s = np.polyfit(X0[ok][:, 1], of[ok][:, 0], 1)[0]
    X0[..., 2] = -(of[..., 1] - np.nanmax(of[..., 1])) / abs(s)
    log(f"front view {fr}, correlation {frontness(fr):.3f}")
    def points(v, X):
        a, b = [], []
        for sgn in (1, -1):
            ok = np.isfinite(obs[v, sgn]).all(-1) & np.isfinite(X).all(-1); a.append(X[ok] * (FLIP if sgn < 0 else 1)); b.append(obs[v, sgn][ok])
        return np.concatenate(a).astype(np.float64), np.concatenate(b).astype(np.float64)

    def pose(v, X, tol):
        a, b = points(v, X); h, w = views[v]["mask"].shape; best = None
        if len(a) < 60: return None
        for f in (1.0, 1.4, 2, 2.8, 4, 6):
            K = np.array([[f * max(w, h), 0, w / 2], [0, f * max(w, h), h / 2], [0, 0, 1]])
            r, rv, tv, inl = cv2.solvePnPRansac(a, b, K, None, reprojectionError=tol, iterationsCount=300, flags=cv2.SOLVEPNP_EPNP)
            if r and (best is None or len(inl) > best[0]): best = (len(inl), np.r_[rv.ravel(), tv.ravel(), K[0, 0], w / 2, h / 2])
        return best and (best[0] / len(a), best[1])

    cams = {v: pose(v, X0, 25)[1] for v in (top, fr)}; cams = bundle(cams, obs, views, log)
    # the other cameras one at a time, best-supported first: a rear view shares little with the front ones
    while len(cams) < len(keys):
        X, e = triangulate(cams, obs); X[~(e < 6)] = np.nan
        v = max((k for k in keys if k not in cams), key=lambda k: len(points(k, X)[0])); got = pose(v, X, 10)
        if got is None: log(f"{v}: too little in common with the other views, left out"); keys.remove(v); continue
        log(f"{v}: {len(points(v, X)[0])} shared points, {got[0]:.0%} agree"); cams[v] = got[1]; cams = bundle(cams, obs, views, log)
    cams = bundle(cams, obs, views, log, sample=1500)
    if strict:          # views with few sharp pixels join by all they saw; the cameras already found stay put
        X, e = triangulate(cams, obs); X[~(e < 4)] = np.nan; obs = every
        for v in [v for v in views if v not in cams]:
            got = pose(v, X, 6)
            if got and got[0] > .5: cams[v] = got[1]
            log(f"{v}: {got[0] if got else 0:.0%} agree")
        return cams, obs, views
    X, e = triangulate(cams, obs); seen = np.isfinite(X[..., 0]); fit = (e[seen] < 4).mean() if seen.any() else 0; log(f"{fit:.0%} of the surface agrees")
    return (cams, obs, views) if len(cams) == len(views) and fit > .8 else solve(car, islands, log, strict=True)


def bundle(cams, obs, views, log, sample=700, rounds=2):
    """Refine cameras and shape together on texels seen at least twice (twin sightings count)."""
    keys = list(cams); rng = np.random.default_rng(0)
    seen = sum(np.isfinite(obs[v, g][..., 0]).astype(int) for v in keys for g in (1, -1))
    for rnd in range(rounds):
        X, e = triangulate(cams, obs)
        cand = (seen >= 2) & np.isfinite(X).all(-1) & (np.abs(X) < 1.5).all(-1); cand = np.argwhere(cand & (e <= max(np.percentile(e[cand], 85), 2)))
        # evenly over the views, or the panels only a rear camera sees are a handful of points among hundreds
        pick = np.concatenate([(lambda q: q[rng.permutation(len(q))[:sample // len(keys)]])(cand[np.isfinite(obs[v, 1][cand[:, 0], cand[:, 1], 0])]) for v in keys])
        P0 = X[pick[:, 0], pick[:, 1]]; rows = []
        for ci, v in enumerate(keys):
            for sgn in (1, -1):
                o = obs[v, sgn][pick[:, 0], pick[:, 1]]; g = np.isfinite(o[:, 0]); rows.append((ci, sgn, np.nonzero(g)[0], o[g]))
        nc = 9 * len(keys); scale = np.tile([1, 1, 1, 1, 1, 1, 1000, 100, 100], len(keys)); C0 = np.concatenate([cams[v] for v in keys])
        pp = np.array([[views[v]["mask"].shape[1] / 2, views[v]["mask"].shape[0] / 2] for v in keys])

        def fun(z):
            C = (z[:nc] * scale).reshape(-1, 9); P = z[nc:].reshape(-1, 3)
            r = [(project(C[ci], P[idx] * (FLIP if sgn < 0 else 1)) - o).ravel() for ci, sgn, idx, o in rows]
            return np.concatenate(r + [((C[:, 7:9] - pp) / 40).ravel(), (P - P0).ravel() * .5])

        nr = sum(2 * len(r[2]) for r in rows); J = lil_matrix((nr + 2 * len(keys) + P0.size, nc + P0.size), dtype=int); k = 0
        for ci, sgn, idx, o in rows:
            for j in range(len(idx)): J[k:k + 2, 9 * ci:9 * ci + 9] = 1; J[k:k + 2, nc + 3 * idx[j]:nc + 3 * idx[j] + 3] = 1; k += 2
        for ci in range(len(keys)): J[k:k + 2, 9 * ci + 7:9 * ci + 9] = 1; k += 2
        J[k + np.arange(P0.size), nc + np.arange(P0.size)] = 1
        z = least_squares(fun, np.r_[C0 / scale, P0.ravel()], jac_sparsity=J, loss="soft_l1", f_scale=2.0, max_nfev=30, x_scale="jac").x
        cams = {v: c for v, c in zip(keys, (z[:nc] * scale).reshape(-1, 9))}; e = np.abs(fun(z)[:nr])
    log(f"  {len(keys)} cameras: off by {np.median(e):.2f} px typically, {np.percentile(e, 90):.2f} px at the 90th percentile")
    return cams


def triangulate(cams, obs):
    """Linear triangulation of every coarse texel: (G,G,3) and its rms reprojection error in px."""
    G = V.N // Q; A = np.zeros((G * G, 3, 3)); B = np.zeros((G * G, 3)); n = np.zeros(G * G, int)
    for (v, sgn), o in obs.items():
        if v not in cams: continue
        c = cams[v]; R = cv2.Rodrigues(c[:3])[0]; o = o.reshape(-1, 2); ok = np.isfinite(o[:, 0])
        d = np.c_[(o[ok] - c[7:9]) / c[6], np.ones(ok.sum())] @ R; d /= np.linalg.norm(d, axis=1)[:, None]; e = -R.T @ c[3:6]
        if sgn < 0: d = d * FLIP; e = e * FLIP
        M = np.eye(3) - d[:, :, None] * d[:, None, :]; A[ok] += M; B[ok] += M @ e; n[ok] += 1
    X = np.full((G * G, 3), np.nan); w = np.zeros(G * G); g = n >= 2
    w[g] = np.linalg.eigvalsh(A[g])[:, 0]; g &= w > .02                   # rays less than ~15 degrees apart fix no depth
    X[g] = np.linalg.solve(A[g], B[g][..., None])[..., 0]; err = np.zeros(G * G); m = np.zeros(G * G)
    for (v, sgn), o in obs.items():
        if v not in cams: continue
        o = o.reshape(-1, 2); ok = np.isfinite(o[:, 0]) & g
        err[ok] += ((project(cams[v], X[ok] * (FLIP if sgn < 0 else 1)) - o[ok]) ** 2).sum(1); m[ok] += 1
    return X.reshape(G, G, 3), np.sqrt(err / np.maximum(m, 1)).reshape(G, G)


def bridge(P, m, sure, wide=12):
    """Narrow strips no camera read, crossed evenly from edge to edge: the blur stalled halfway and put a kink in a shark's nose (Cadillac in sim, 2026-12-23)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    known = cv2.morphologyEx((sure & m).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & m
    if not known.any(): return P
    hole = m & ~known & (ndi.distance_transform_edt(~known) <= wide)
    # a strip has readings on both sides of it; what runs on past the last reading is no strip
    both = np.zeros(m.shape, bool)
    for ax in (0, 1):
        k = 2 * wide + 1; f = [ndi.maximum_filter1d(known.astype(np.uint8), k, axis=ax, origin=o, mode="constant") for o in (wide, -wide)]; both |= (f[0] > 0) & (f[1] > 0)
    hole &= both
    if not hole.any(): return P
    at = np.full(m.shape, -1); ys, xs = np.nonzero(hole); at[ys, xs] = np.arange(len(ys)); d = np.zeros(len(ys)); B = np.zeros((len(ys), 3)); I, J = [], []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, x = ys + dy, xs + dx; ok = (y >= 0) & (x >= 0) & (y < m.shape[0]) & (x < m.shape[1]); ok[ok] = m[y[ok], x[ok]]; d += ok; q = np.nonzero(ok)[0]; t = at[y[q], x[q]]; inn = t >= 0
        I.append(q[inn]); J.append(t[inn]); np.add.at(B, q[~inn], P[y[q[~inn]], x[q[~inn]]])
    I, J = np.concatenate(I), np.concatenate(J); n = len(ys); A = coo_matrix((np.r_[np.maximum(d, 1e-9), -np.ones(len(I))], (np.r_[np.arange(n), I], np.r_[np.arange(n), J])), (n, n)).tocsc()
    out = P.copy(); out[ys, xs] = spsolve(A, B).reshape(n, 3); return out


def fill(X, e, cams, obs, isl):
    """Every texel of a panel gets a place: solved ones as they are (lightly smoothed), texels one camera saw by the depth
    of their neighbours on screen, unseen ones by running the panel on. Panels no camera saw stay NaN."""
    G = len(isl); X = np.where((e < 4)[..., None] & (isl > 0)[..., None], X, np.nan); good = np.isfinite(X[..., 0]); W = good.astype(np.float32); Y = X.copy()
    for v in cams:
        o = obs[v, 1]; seen = np.isfinite(o[..., 0]); a = seen & good; b = seen & np.isnan(Y[..., 0]) & (isl > 0)
        if not a.any() or not b.any(): continue
        c = cams[v]; R = cv2.Rodrigues(c[:3])[0]; z = (X[a] @ R.T + c[3:6])[:, 2]
        d, i = cKDTree(o[a]).query(o[b], k=4); z = (z[i] / (d + 1)).sum(1) / (1 / (d + 1)).sum(1)
        Y[b] = (np.c_[(o[b] - c[7:9]) / c[6], np.ones(b.sum())] * z[:, None] - c[3:6]) @ R; W[b] = .05
    out = np.full((G, G, 3), np.nan, np.float32); lo, hi = np.nanpercentile(X[good], .5, 0) - .04, np.nanpercentile(X[good], 99.5, 0) + .04
    for i, sl in enumerate(ndi.find_objects(isl), 1):
        if sl is None: continue
        m = isl[sl] == i; w = W[sl] * m; ys, xs = np.nonzero(w)
        if len(ys) < 12: continue
        A = np.c_[ys, xs, np.ones(len(ys))]; D = Y[sl][ys, xs]; q = np.sqrt(w[ys, xs])
        for _ in range(4):                                          # flat panel first, stray points losing their say
            P = np.linalg.lstsq(A * q[:, None], D * q[:, None], rcond=None)[0]; r = np.linalg.norm(D - A @ P, axis=1)
            q = np.sqrt(w[ys, xs] / (1 + (r / (np.median(r) * 3 + 1e-4)) ** 2))
        yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]; flat = np.stack([yy, xx, np.ones_like(yy)], -1) @ P
        res = np.zeros(m.shape + (3,), np.float32); res[ys, xs] = (D - A @ P); cur = np.zeros_like(res); sure = w >= 1
        for s in (40, 12, 5, 2.5):                                  # then its curve, coarse to fine
            if s < 12:      # detail only from solved points that agree with their surroundings: the rest scribbled the
                off = np.linalg.norm(res - cur, axis=-1); lim = max(3 * np.median(off[sure]), .004) if sure.any() else 0       # contour lines (P217, 2026-12-23)
                w = np.where(sure & (off < lim), w, 0)
            n = cv2.GaussianBlur(w.astype(np.float32), (0, 0), s); k = cv2.GaussianBlur(res * w[..., None].astype(np.float32), (0, 0), s) / np.maximum(n, 1e-6)[..., None]
            t = np.clip(n / .02, 0, 1)[..., None]; cur = cur * (1 - t) + k * t
        full = flat + bridge(cur, m, sure);          # only the curve: bridging the slope too squashed it at the panel's edges
        m = m & (full > lo).all(-1) & (full < hi).all(-1)          # run on past the car: position unknown
        out[sl] = np.where(m[..., None], full, out[sl])
    return out


def xyz(car, islands, log=print):
    """(N,N,3) car position of every template texel, NaN where no camera saw the panel. Worked out once per car."""
    d = V.R / f"cars/{car}/local"; src = sorted((d / "views").glob("*.npz"))
    key = hashlib.md5(Path(__file__).read_bytes() + islands.tobytes() + "".join(f"{p.name}{p.stat().st_mtime_ns}" for p in src).encode()).hexdigest()
    f = d / "space.npz"; isl = islands[Q // 2::Q, Q // 2::Q]
    if f.is_file() and str(np.load(f)["key"]) == key: C = np.load(f)["X"]
    else:
        log("working out the car's shape (once per car)..."); cams, obs, _ = solve(car, islands, log=lambda *a: None)
        C = fill(*triangulate(cams, obs), cams, obs, isl); np.savez_compressed(f, X=C, key=key)
    out = np.full((V.N, V.N, 3), np.nan, np.float32)
    for i, sl in enumerate(ndi.find_objects(islands), 1):
        if sl is None: continue
        a = tuple(slice(max(s.start // Q - 1, 0), min(s.stop // Q + 2, V.N // Q)) for s in sl); m = (isl[a] == i) & np.isfinite(C[a][..., 0])
        if not m.any(): continue
        ix = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True); c = C[a][ix[0], ix[1]]
        yy, xx = np.mgrid[sl].astype(np.float32)
        big = cv2.remap(c, (xx - Q / 2) / Q - a[1].start, (yy - Q / 2) / Q - a[0].start, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[sl] = np.where((islands[sl] == i)[..., None], big, out[sl])
    return small(car, islands, other_side(islands, level(out)))


def level(X):
    """The car standing on its wheels, one car length long. The cameras fix the shape but not which way is down or how big it is: cars came out
    up to 10 degrees nose-down and 1.4 long, so a size or a height meant something else on every car (Corvette, 2026-12-23)."""
    ok = np.isfinite(X[..., 0]); p = X[ok].astype(np.float64); y = np.abs(p[:, 1]); q = p[y > .7 * np.percentile(y, 98)]; b = []
    if len(q) < 5000: return X
    edges = np.linspace(*np.percentile(q[:, 0], (2, 98)), 40)
    for a, z in zip(edges[:-1], edges[1:]):
        h = q[(q[:, 0] >= a) & (q[:, 0] < z), 2]
        if len(h) > 100: b.append(((a + z) / 2, np.percentile(h, 1)))
    b = np.array(b); best = (0, 0, 0., None)
    for i in range(len(b)):          # the flat line most of the lower edge rests on. A few strays may hang below it: one badly placed sill flap tipped a 963 by 7 degrees (2026-12-24)
        for j in range(i + 1, len(b)):
            d = b[j] - b[i]
            if d[0] < .3 * np.ptp(edges): continue
            over = b[:, 1] - b[i, 1] - (b[:, 0] - b[i, 0]) * d[1] / d[0]; best = max(best, (int((np.abs(over) < .012).sum()) if (over < -.012).mean() < .16 else 0, d[0], np.arctan2(d[1], d[0]), tuple(b[i])))
    c, s_ = np.cos(best[2]), np.sin(best[2]); x, z = p[:, 0] * c + p[:, 2] * s_, p[:, 2] * c - p[:, 0] * s_; lo, hi = np.percentile(x, (.5, 99.5)); L = hi - lo
    floor = np.percentile(z, .5) if best[3] is None else best[3][1] * c - best[3][0] * s_
    out = X.copy(); out[ok] = np.c_[(x - (lo + hi) / 2) / L, p[:, 1] / L, (z - floor) / L]; return out


def other_side(islands, X, least=6000):
    """Big panels only the far side's camera would have seen (a left fin when both 3/4 shots show the right side) sit opposite their mirror image on
    the sheet. Only for an unmistakable match: small shapes find false twins, and left at NaN a panel just stays plain (Valkyrie, 2026-12-25)."""
    n = np.bincount(islands.ravel()); got = np.bincount(islands[np.isfinite(X[..., 0])], minlength=len(n)); n[0] = 0; box = ndi.find_objects(islands); cut = lambda i: islands[box[i - 1]] == i
    turns = {**T.REFLECT, "id": lambda m: m, "r180": lambda m: m[::-1, ::-1], "t_ud": lambda m: np.flipud(m.T), "t_lr": lambda m: np.fliplr(m.T)}
    for i in np.nonzero((n >= least) & (got < .1 * n))[0]:
        m, fits = cut(i), []
        for j in np.nonzero((n > .93 * n[i]) & (n < 1.07 * n[i]))[0]:
            if j == i: continue
            for k, f in turns.items():
                g = f(cut(j))
                if max(abs(g.shape[0] - m.shape[0]), abs(g.shape[1] - m.shape[1])) > 6: continue
                g = cv2.resize(g.astype(np.uint8), m.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0; fits.append(((g & m).sum() / (g | m).sum(), j, k))
        fits = sorted(fits, reverse=True)[:2]
        if not fits: continue
        a, j, k = fits[0]; clear = a - (fits[1][0] if len(fits) > 1 else 0)
        if k not in T.REFLECT or got[j] < .9 * n[j] or not (a > .94 and clear > .05 or a > .985 and clear > .02): continue
        g = np.where(cut(j)[..., None], X[box[j - 1]], np.nan); no = np.isnan(g[..., 0]); at = ndi.distance_transform_edt(no, return_distances=False, return_indices=True); g = g[at[0], at[1]] * FLIP
        g = np.stack([cv2.resize(np.ascontiguousarray(T.REFLECT[k](g[..., c])).astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_LINEAR) for c in range(3)], -1); X[box[i - 1]][m] = g[m]
    return X


def small(car, islands, X, most=6000):
    """Hinges, handles and covers too small to triangulate sit where the bodywork beside them on screen does: a fade left them at its middle."""
    size = np.bincount(islands.ravel()); got = np.bincount(islands[np.isfinite(X[..., 0])], minlength=len(size)) > 0; want = (size > 0) & (size < most) & ~got; want[0] = False; seen = {}
    if not want.any(): return X
    from .sweep import all_views
    for w in all_views(car).values():
        ys, xs = np.nonzero(w["mask"]); ty, tx = V.texel_index(w, ys, xs); at = np.full(w["mask"].shape + (3,), np.nan, np.float32); at[ys, xs] = X[ty, tx]; no = np.isnan(at[..., 0]); isl = islands[ty, tx]; hit = want[isl]
        if not hit.any() or no.all(): continue
        d, j = ndi.distance_transform_edt(no, return_indices=True); y, x = ys[hit], xs[hit]; close = d[y, x] < 25
        for i in np.unique(isl[hit][close]): m = close & (isl[hit] == i); seen.setdefault(i, []).append(at[j[0][y[m], x[m]], j[1][y[m], x[m]]])
    for i, p in seen.items(): X[islands == i] = np.median(np.vstack(p), 0)
    return X
