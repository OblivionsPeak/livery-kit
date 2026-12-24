"""Decode gradient calibration shots into a per-pixel template map (uv), no hand-read points.
Per view: three shots from one unmoved camera with grey, coarse (R=u, G=v ramps) and fine (triangle-wave) paint.
python tools/decode_calib.py <car> <view> grey.png coarse.png fine.png
Writes cars/<car>/local/views/<view>.npz (uv, mask, shade, err) and <view>.png (the grey shot), same format carview.show uses."""
import sys
from pathlib import Path
import numpy as np, cv2

R = Path(__file__).resolve().parents[1]
N = 2048
GREY = np.array([150, 150, 155], np.float32)  # paint used for the grey shot (RGB)

def lin(c):  # sRGB 0..255 -> linear 0..1
    c = c / 255.0
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)

def delin(l):  # linear -> sRGB 0..255
    l = np.clip(l, 0, 1)
    return np.where(l <= .0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - .055) * 255

def paint_of(shot, grey):
    """Recover the painted colour at each pixel: the grey shot tells how the scene lights a known colour."""
    r = lin(shot.astype(np.float32)) / np.maximum(lin(grey.astype(np.float32)), 1e-4)
    return delin(r * lin(GREY)[None, None])

def decode(grey, coarse, fine):
    g, c, f = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) for x in (grey, coarse, fine)]
    pc, pf = paint_of(c, g), paint_of(f, g)
    uc, vc = pc[..., 0] * (N - 1) / 255, pc[..., 1] * (N - 1) / 255
    def refine(coarse_pos, tri):
        t = np.clip(tri / 2, 0, 127)                      # position inside half a period
        k = np.floor(coarse_pos / 256)
        cands = np.stack([256 * (k + d) + o for d in (-1, 0, 1) for o in (t, 255 - t)])
        best = np.take_along_axis(cands, np.abs(cands - coarse_pos).argmin(0)[None], 0)[0]
        return best, np.abs(best - coarse_pos)
    uc, vc = cv2.medianBlur(uc.astype(np.float32), 5), cv2.medianBlur(vc.astype(np.float32), 5)
    changed0 = (np.abs(c - g).sum(-1) > 25) & (np.abs(pc[..., 2] - 128) < 28)
    # the renderer's tone curve bends the coarse ramp; learn the bend from the fine stripes and undo it (3 rounds)
    for _ in range(3):
        u, eu = refine(uc, pf[..., 0]); v, ev = refine(vc, pf[..., 1])
        for a, b, e in ((uc, u, eu), (vc, v, ev)):
            ok = changed0 & (e < 50)
            bins = np.clip((a[ok] / 64).astype(int), 0, 31)
            corr = np.array([np.median((b - a)[ok][bins == i]) if (bins == i).sum() > 50 else np.nan for i in range(32)])
            idx = np.arange(32); good = ~np.isnan(corr)
            if good.sum() > 3:
                corr = np.interp(idx, idx[good], corr[good])
                a += np.interp(a / 64, idx + .5, corr)
    u, eu = refine(uc, pf[..., 0]); v, ev = refine(vc, pf[..., 1])
    changed = (np.abs(c - g).sum(-1) > 25) | (np.abs(f - g).sum(-1) > 25)   # paintable pixels change with the paint
    blue_ok = (np.abs(pc[..., 2] - 128) < 28) & (np.abs(pf[..., 2] - 128) < 28)
    lit = lin(g).mean(-1) > .01
    mask = changed & blue_ok & lit & (eu < 70) & (ev < 70)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    # wrong-period picks show up as blocks that jump ~128-256 px from their neighbours: replace them with the local median
    for a in (u, v):
        med = cv2.medianBlur(np.where(mask, a, 0).astype(np.float32), 5)
        for _ in range(2):
            med = cv2.medianBlur(med, 5)
        bad = mask & (np.abs(a - med) > 48)
        a[bad] = med[bad]
    uv = np.dstack([u, v]).astype(np.float32)
    shade = (g.mean(-1) / GREY.mean()).astype(np.float16)   # carview: paint * shade * 1.05
    return uv, mask, shade, np.maximum(eu, ev)

def _main():
    car, view, *shots = sys.argv[1:]
    imgs = [cv2.imread(s) for s in shots]
    if len(imgs) == 4:      # v2 set: grey, coarse2, medium, fine2
        uv, mask, shade, err = decode_v2(*imgs)
    else:                   # v1 set: grey, coarse, fine
        uv, mask, shade = decode4(*imgs); err = np.zeros(mask.shape, np.float32)
    grey = imgs[0]
    out = R / f"cars/{car}/local/views"; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{view}.npz", uv=uv, mask=(mask * 255).astype(np.uint8), shade=shade, err=err.astype(np.float16))
    cv2.imwrite(str(out / f"{view}.png"), grey)
    print(view, "car pixels", int(mask.sum()))


KN = np.linspace(0, 256, 33)   # knots of the learned inverse tone curve, on observed 0..255 values

def _w(o):
    """Linear-interpolation weights of observed values over the knots."""
    o = np.clip(o, 0, 255.999); i = np.clip((o // 8).astype(int), 0, 31); f = (o - KN[i]) / 8
    W = np.zeros((o.size, 33), np.float32); r = np.arange(o.size)
    W[r, i] = 1 - f; W[r, i + 1] = f
    return W

def tri(a):
    t = a % 256; return np.where(t < 128, t, 255 - t) * 2

def learn_curve(shots, grey, u, v, conf, n=150000, seed=0):
    """Fit logF (inverse tone curve) so that F(obs)/F(grey_obs) = lin(paint)/lin(grey_paint) on confident pixels."""
    ys, xs = np.nonzero(conf)
    rng = np.random.default_rng(seed); pick = rng.choice(len(ys), min(n, len(ys)), replace=False); ys, xs = ys[pick], xs[pick]
    uu, vv = u[ys, xs], v[ys, xs]
    rows, rhs = [], []
    for kind, shot in shots:
        paint = kind(uu, vv) if callable(kind) else {"coarse": [uu * 255 / (N - 1), vv * 255 / (N - 1)], "fine": [tri(uu), tri(vv)]}[kind] + [np.full_like(uu, 128)]
        for ch in range(3):
            o = shot[ys, xs, ch]; g = grey[ys, xs, ch]; p = paint[ch]
            ok = (o > 3) & (g > 3) & (p > 8)
            rows.append(_w(o[ok]) - _w(g[ok])); rhs.append(np.log(lin(p[ok])) - np.log(lin(np.full(ok.sum(), GREY[ch]))))
    A = np.vstack(rows); b = np.concatenate(rhs)
    lam = 30.0; D = np.zeros((31, 33), np.float32)
    for i in range(31): D[i, i:i + 3] = [1, -2, 1]
    anchor = np.zeros((1, 33), np.float32); anchor[0, -1] = 1
    A2 = np.vstack([A, lam * D, 1e3 * anchor]); b2 = np.concatenate([b, np.zeros(31), [0]])
    return np.linalg.lstsq(A2, b2, rcond=None)[0]

def apply_curve(logF, o):
    return np.exp(np.interp(np.clip(o, 0, 255.999), KN, logF))

def decode2(grey, coarse, fine, rounds=3):
    """decode(), then learn the renderer's tone curve from the pixels it reads confidently and decode again with it."""
    uv, mask, shade, err = decode(grey, coarse, fine)
    g, c, f = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) for x in (grey, coarse, fine)]
    changed = (np.abs(c - g).sum(-1) > 25) | (np.abs(f - g).sum(-1) > 25)
    lit = g.mean(-1) > 12
    u, v = uv[..., 0].copy(), uv[..., 1].copy()
    for _ in range(rounds):
        mu = cv2.medianBlur(np.where(mask, u, 0).astype(np.float32), 5); mv = cv2.medianBlur(np.where(mask, v, 0).astype(np.float32), 5)
        conf = mask & (err < 12) & (np.abs(u - mu) < 6) & (np.abs(v - mv) < 6)
        logF = learn_curve([("coarse", c), ("fine", f)], g, u, v, conf)
        Fg = apply_curve(logF, g)
        pc = delin(apply_curve(logF, c) / Fg * lin(GREY)[None, None]); pf = delin(apply_curve(logF, f) / Fg * lin(GREY)[None, None])
        uc, vc = cv2.medianBlur((pc[..., 0] * (N - 1) / 255).astype(np.float32), 5), cv2.medianBlur((pc[..., 1] * (N - 1) / 255).astype(np.float32), 5)
        def refine(cp, t_):
            t = np.clip(t_ / 2, 0, 127); k = np.floor(cp / 256)
            cands = np.stack([256 * (k + d) + o for d in (-1, 0, 1) for o in (t, 255 - t)])
            best = np.take_along_axis(cands, np.abs(cands - cp).argmin(0)[None], 0)[0]
            return best, np.abs(best - cp)
        u, eu = refine(uc, pf[..., 0]); v, ev = refine(vc, pf[..., 1]); err = np.maximum(eu, ev)
        blue_ok = (np.abs(pc[..., 2] - 128) < 28) & (np.abs(pf[..., 2] - 128) < 28)
        mask = changed & lit & blue_ok & (err < 70)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    for a in (u, v):
        med = cv2.medianBlur(np.where(mask, a, 0).astype(np.float32), 5)
        for _ in range(2): med = cv2.medianBlur(med, 5)
        bad = mask & (np.abs(a - med) > 48); a[bad] = med[bad]
    return np.dstack([u, v]).astype(np.float32), mask, shade, err, logF


def unwrap(t, coarse, mask, max_dt=6, max_dc=48, min_size=40):
    """Choose each stripe band's half-period as a whole.
    t: position inside a half-period (0..127) from the fine stripes; coarse: rough position from the ramp.
    Half-period h maps t to 128h+t (h even) or 128h+127-t (h odd). Pixels joined into bands by continuity of t
    (cut near the stripe turning points, where neighbouring half-periods touch); each band takes the h whose
    positions agree best with the ramp across all its pixels."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    h_, w_ = t.shape
    inner = mask & (t > 3) & (t < 124)
    idx = -np.ones(t.shape, np.int64); idx[inner] = np.arange(inner.sum())
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, h_ - dy), slice(0, w_ - dx)); b = (slice(dy, h_), slice(dx, w_))
        ok = inner[a] & inner[b] & (np.abs(t[a] - t[b]) < max_dt) & (np.abs(coarse[a] - coarse[b]) < max_dc)
        rows.append(idx[a][ok]); cols.append(idx[b][ok])
    n = int(inner.sum()); r = np.concatenate(rows); c = np.concatenate(cols)
    ncomp, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    H = np.arange(16)
    tv, cv = t[inner], coarse[inner]
    cand = np.where(H[None] % 2 == 0, 128 * H[None] + tv[:, None], 128 * H[None] + 127 - tv[:, None])   # n x 16
    cost = np.abs(cand - cv[:, None])
    sizes = np.bincount(lab, minlength=ncomp)
    tot = np.zeros((ncomp, 16)); np.add.at(tot, lab, np.minimum(cost, 200))   # clipped so a few wild ramp reads can't outvote
    best_h = tot.argmin(1)
    pos = np.full(t.shape, np.nan, np.float32)
    big = sizes[lab] >= min_size
    pv = cand[np.arange(n), best_h[lab]]
    out = np.full(n, np.nan, np.float32); out[big] = pv[big]
    pos[inner] = out
    # leftovers (band edges, tiny fragments): pick the candidate nearest the surrounding solved positions
    solved = ~np.isnan(pos)
    ref = cv2.inpaint(np.nan_to_num(pos).astype(np.float32), (~solved & mask).astype(np.uint8), 5, cv2.INPAINT_TELEA) if solved.any() else coarse
    rest = mask & ~solved
    hh = np.arange(16)[None]
    tr = t[rest][:, None]
    cr = np.where(hh % 2 == 0, 128 * hh + tr, 128 * hh + 127 - tr)
    pos[rest] = cr[np.arange(rest.sum()), np.abs(cr - ref[rest][:, None]).argmin(1)]
    return pos, sizes[lab] if False else None

def decode3(grey, coarse, fine):
    """Tone-curve-corrected ramp + band-wise unwrapping of the stripes."""
    uv0, mask0, shade, err0, logF = decode2(grey, coarse, fine)
    g, c, f = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) for x in (grey, coarse, fine)]
    Fg = apply_curve(logF, g)
    pc = delin(apply_curve(logF, c) / Fg * lin(GREY)[None, None]); pf = delin(apply_curve(logF, f) / Fg * lin(GREY)[None, None])
    changed = (np.abs(c - g).sum(-1) > 25) | (np.abs(f - g).sum(-1) > 25)
    blue_ok = (np.abs(pc[..., 2] - 128) < 28) & (np.abs(pf[..., 2] - 128) < 28)
    mask = changed & blue_ok & (g.mean(-1) > 12)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    out = []
    for ch in (0, 1):
        cr = cv2.medianBlur((pc[..., ch] * (N - 1) / 255).astype(np.float32), 5)
        t = np.clip(pf[..., ch] / 2, 0, 127).astype(np.float32)
        out.append(unwrap(t, cr, mask)[0])
    return np.dstack(out).astype(np.float32), mask, shade


def unwrap2(t, coarse, mask, min_size=30):
    """Band-chain unwrapping. Band parity (even half-period: t rises with position) comes from the sign of
    grad(t).grad(coarse), which a biased ramp can't flip. Bands of one parity are linked by continuity; bands that
    meet across a stripe turning point are h and h±1 (direction fixed by parity and turn type), so whole chains are
    placed together and only their common offset is voted by the ramp, averaging its bias over a wide area."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy import ndimage as ndi
    H_, W_ = t.shape
    ts = cv2.GaussianBlur(t, (0, 0), 1.2); cs_ = cv2.GaussianBlur(coarse, (0, 0), 4)
    gtx, gty = cv2.Sobel(ts, cv2.CV_32F, 1, 0), cv2.Sobel(ts, cv2.CV_32F, 0, 1)
    gcx, gcy = cv2.Sobel(cs_, cv2.CV_32F, 1, 0), cv2.Sobel(cs_, cv2.CV_32F, 0, 1)
    dot = gtx * gcx + gty * gcy; nt = np.hypot(gtx, gty); nc = np.hypot(gcx, gcy)
    cos = dot / np.maximum(nt * nc, 1e-6)
    par = np.where(cos > 0, 0, 1)                    # 0 even, 1 odd
    inner = mask & (np.abs(cos) > .5) & (nt > .4) & (t > 2) & (t < 125)
    idx = -np.ones(t.shape, np.int64); idx[inner] = np.arange(inner.sum()); n = int(inner.sum())
    R, C = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, H_ - dy), slice(0, W_ - dx)); b = (slice(dy, H_), slice(dx, W_))
        ok = inner[a] & inner[b] & (par[a] == par[b]) & (np.abs(t[a] - t[b]) < 8) & (np.abs(coarse[a] - coarse[b]) < 60)
        R.append(idx[a][ok]); C.append(idx[b][ok])
    r, c = np.concatenate(R), np.concatenate(C)
    nb, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    L = -np.ones(t.shape, np.int64); L[inner] = lab
    size = np.bincount(lab, minlength=nb)
    L[(L >= 0) & (size[np.maximum(L, 0)] < min_size)] = -1
    bpar = np.zeros(nb, int); np.maximum.at(bpar, lab, par[inner])   # bands are single-parity by construction
    # band adjacency across turning points: every masked pixel takes its nearest band; label changes there are contacts
    dist, (iy, ix) = ndi.distance_transform_edt(L < 0, return_indices=True)
    NL = np.where(mask & (dist <= 6), L[iy, ix], -1)
    votes = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, H_ - dy), slice(0, W_ - dx)); b = (slice(dy, H_), slice(dx, W_))
        la, lb = NL[a], NL[b]
        ok = (la >= 0) & (lb >= 0) & (la != lb) & (np.abs(coarse[a] - coarse[b]) < 80)
        tm = (t[a][ok] + t[b][ok]) / 2
        turn = np.where(tm > 100, 1, np.where(tm < 27, 0, -1))   # 1: top turn (t~127), 0: bottom turn (t~0)
        for A, B, tu in zip(la[ok], lb[ok], turn):
            if tu < 0 or bpar[A] == bpar[B]: continue
            # even band: top turn -> neighbour is h+1, bottom -> h-1; odd band: the reverse
            d = (1 if tu == 1 else -1) * (1 if bpar[A] == 0 else -1)
            k = (A, B, d); votes[k] = votes.get(k, 0) + 1
    # strongest-first union with relative offsets (weighted union-find)
    parent = np.arange(nb); off = np.zeros(nb, int)
    def find(x):
        path = []
        while parent[x] != x: path.append(x); x = parent[x]
        root = x; acc = 0
        for p in reversed(path):
            acc += off[p]; off[p] = acc; parent[p] = root
        return root
    # merge votes A->B and B->A (opposite d) into one tally per pair
    pair = {}
    for (A, B, d), w in votes.items():
        if A > B: A, B, d = B, A, -d
        pair.setdefault((A, B), {}).setdefault(d, 0); pair[(A, B)][d] += w
    # the ramp's bias is smooth, so two touching bands share it: the right link direction makes their residuals agree
    ids = np.arange(nb)
    m_pos = ndi.median(t[inner] - coarse[inner], lab, ids); m_neg = ndi.median(-t[inner] - coarse[inner], lab, ids)
    def resid(b, h):  # median(pos_h - coarse) over band b
        return 128 * h + (m_pos[b] if h % 2 == 0 else 127 + m_neg[b])
    def ramp_agrees(A, B, d):
        hA = bpar[A]; e = [abs(resid(B, hA + dd) - resid(A, hA)) for dd in (d, -d)]
        return e[0] < e[1]
    edges = sorted(((max(v.values()), A, B, max(v, key=v.get)) for (A, B), v in pair.items()), reverse=True)
    edges = [e for e in edges if ramp_agrees(e[1], e[2], e[3])]
    for w, A, B, d in edges:
        if w < 3: break
        ra, rb = find(A), find(B)
        if ra == rb: continue
        # h_B = h_A + d ; off[x] = h_x - h_root
        parent[rb] = ra; off[rb] = off[A] + d - off[B]
    for x in range(nb): find(x)
    roots = parent
    # vote each tree's absolute offset: h_x = off[x] + base, base parity fixed by the root band
    hrange = np.arange(-20, 36)
    tv = t[inner]; cv_ = coarse[inner]; rl = roots[lab]; ol = off[lab]
    good = size[lab] >= min_size
    best = {}
    for root in np.unique(rl[good]):
        s = good & (rl == root)
        bases = hrange[(hrange % 2) == (bpar[root] % 2)] if True else hrange
        hh = ol[s][:, None] + bases[None]
        pos = np.where(hh % 2 == 0, 128 * hh + tv[s][:, None], 128 * hh + 127 - tv[s][:, None])
        valid = (hh >= 0) & (hh < 16)
        cost = np.where(valid, np.minimum(np.abs(pos - cv_[s][:, None]), 200), 200).sum(0)
        best[root] = bases[cost.argmin()]
    out = np.full(n, np.nan, np.float32)
    for root, base in best.items():
        s = good & (rl == root); hh = ol[s] + base
        out[s] = np.where(hh % 2 == 0, 128 * hh + tv[s], 128 * hh + 127 - tv[s])
    pos = np.full(t.shape, np.nan, np.float32); pos[inner] = out
    solved = ~np.isnan(pos)
    ref = cv2.inpaint(np.nan_to_num(pos).astype(np.float32), (mask & ~solved).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    rest = mask & ~solved
    hh = np.arange(16)[None]; tr = t[rest][:, None]
    cr = np.where(hh % 2 == 0, 128 * hh + tr, 128 * hh + 127 - tr)
    pos[rest] = cr[np.arange(rest.sum()), np.abs(cr - ref[rest][:, None]).argmin(1)]
    return pos

def decode4(grey, coarse, fine):
    uv0, mask0, shade, err0, logF = decode2(grey, coarse, fine)
    g, c, f = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) for x in (grey, coarse, fine)]
    Fg = apply_curve(logF, g)
    pc = delin(apply_curve(logF, c) / Fg * lin(GREY)[None, None]); pf = delin(apply_curve(logF, f) / Fg * lin(GREY)[None, None])
    changed = (np.abs(c - g).sum(-1) > 25) | (np.abs(f - g).sum(-1) > 25)
    blue_ok = (np.abs(pc[..., 2] - 128) < 28) & (np.abs(pf[..., 2] - 128) < 28)
    mask = changed & blue_ok & (g.mean(-1) > 12)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    out = []
    for ch in (0, 1):
        cr = cv2.medianBlur((pc[..., ch] * (N - 1) / 255).astype(np.float32), 5)
        out.append(unwrap2(np.clip(pf[..., ch] / 2, 0, 127).astype(np.float32), cr, mask))
    return np.dstack(out).astype(np.float32), mask, shade


# ---- v2 calibration set: grey, coarse ramp, medium stripes (period 512), fine stripes (period 256), all kept bright ----
LO = 40   # darkest paint value: dark paint is crushed by the renderer's tone curve and 8-bit capture

def bright(x):           # 0..255 code -> paint value LO..255
    return LO + x * (255 - LO) / 255
def unbright(p):
    return (p - LO) * 255 / (255 - LO)
def tri_p(a, period):     # triangle wave 0..255 over one period
    half = period / 2; t = a % period
    return np.where(t < half, t, period - 1 - t) * 255 / (half - 1)

def make_paints_v2(out_dir):
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    b = np.full((N, N), 128, np.float32); a = np.full((N, N), 255, np.float32)
    sets = {"coarse2": (x * 255 / (N - 1), y * 255 / (N - 1)), "medium": (tri_p(x, 512), tri_p(y, 512)), "fine2": (tri_p(x, 256), tri_p(y, 256))}
    from PIL import Image
    for name, (r, g) in sets.items():
        img = np.dstack([bright(r), bright(g), b, a])
        Image.fromarray(np.round(img).astype(np.uint8), "RGBA").save(Path(out_dir) / f"{name}.tga", compression=None)

def _pick(level_pos, code, period):
    """Candidate positions for a triangle-wave code (0..255) at this period, nearest to level_pos."""
    half = period // 2; s = np.clip(code, 0, 255) * (half - 1) / 255
    k = np.floor(level_pos / period)
    cands = np.stack([period * (k + d) + o for d in (-1, 0, 1) for o in (s, period - 1 - s)])
    best = np.take_along_axis(cands, np.abs(cands - level_pos).argmin(0)[None], 0)[0]
    return best, np.abs(best - level_pos)

V2_PAINT = {   # expected paint (r, g, b) of each v2 shot at template position (u, v)
    "coarse2": lambda u, v: [bright(u * 255 / (N - 1)), bright(v * 255 / (N - 1)), np.full_like(u, 128)],
    "medium": lambda u, v: [bright(tri_p(u, 512)), bright(tri_p(v, 512)), np.full_like(u, 128)],
    "fine2": lambda u, v: [bright(tri_p(u, 256)), bright(tri_p(v, 256)), np.full_like(u, 128)],
}

def decode_v2(grey, coarse, medium, fine, rounds=2, equalise=False):   # 2026-12-21 live run: rounds=2, no equalise won on all 4 angles (72-81%)
    """Decode with an sRGB guess, learn the renderer's tone curve from the confident pixels, decode again."""
    g, c, m, f = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) for x in (grey, coarse, medium, fine)]
    uv, mask, shade, err = _decode_v2(g, c, m, f, lambda x: unbright(paint_of(x, g)), equalise)
    for _ in range(rounds):
        conf = mask & (err < 3)
        logF = learn_curve([(V2_PAINT["coarse2"], c), (V2_PAINT["medium"], m), (V2_PAINT["fine2"], f)], g, uv[..., 0], uv[..., 1], conf)
        Fg = apply_curve(logF, g)
        uv, mask, shade, err = _decode_v2(g, c, m, f, lambda x: unbright(delin(apply_curve(logF, x) / Fg * lin(GREY)[None, None])), equalise)
    return uv, mask, shade, err

def _decode_v2(g, c, m, f, to_code, stretch=True):   # stretch: histogram-equalise the stripe codes
    pc, pm, pf = [to_code(x) for x in (c, m, f)]
    if stretch:
        # A triangle stripe covers every code equally often across the car, so the observed codes' CDF is the
        # renderer's true response (tone curve, ambient lift, rounded stripe turns): equalise each stripe shot
        # with it, and correct the ramp with the same response.
        car = (np.abs(c - g).sum(-1) > 25) & (g.mean(-1) > 40)
        if car.sum() > 1000:
            grid_ = np.linspace(-40, 300, 681)
            for ch in (0, 1):
                maps = []
                for x in (pm, pf):
                    vals = np.sort(x[..., ch][car])
                    cdf = np.searchsorted(vals, grid_) / len(vals) * 255
                    maps.append(cdf); x[..., ch] = np.interp(x[..., ch], grid_, cdf)
                pc[..., ch] = np.interp(pc[..., ch], grid_, (maps[0] + maps[1]) / 2)
    out, errs = [], []
    for ch in (0, 1):
        pos = cv2.medianBlur((pc[..., ch] * (N - 1) / 255).astype(np.float32), 5)
        pos, e1 = _pick(pos, cv2.medianBlur(pm[..., ch].astype(np.float32), 3), 512)
        pos, e2 = _pick(pos, pf[..., ch], 256)
        out.append(pos); errs.append(np.where(e1 > 110, 999, e2))   # e1: ramp vs wide stripes (may be ~100 px); e2: wide vs narrow (precision)
    changed = (np.abs(c - g).sum(-1) > 25) | (np.abs(f - g).sum(-1) > 25)
    blue_ok = np.all([np.abs(p[..., 2] - unbright(128)) < 30 for p in (pc, pm, pf)], 0)
    err = np.maximum(*errs)
    mask = changed & blue_ok & (g.mean(-1) > 12) & (err < 40)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    u, v = out
    for a in (u, v):   # isolated wrong-period picks -> local median
        med = cv2.medianBlur(np.where(mask, a, 0).astype(np.float32), 5)
        bad = mask & (np.abs(a - med) > 48); a[bad] = med[bad]
    shade = (g.mean(-1) / GREY.mean()).astype(np.float16)
    return np.dstack([u, v]).astype(np.float32), mask, shade, err


if __name__ == "__main__":
    _main()


def refine_with_grid(uv, mask, grey, calib_shot, grid, tol=40, penalty=6, patch=9, vote=0):
    """Fix whole-cell decode errors with the same-camera shot of the labelled grid (128 px cells).
    Each pixel tries its decoded position shifted by 0, ±128, ±256 in u and v and keeps the shift whose grid colour
    matches what the camera saw (small penalty per shift, errors judged over patch x patch areas). Returns corrected uv and a mask of pixels whose colour matches."""
    obs = cv2.GaussianBlur(calib_shot.astype(np.float32), (3, 3), 0) / np.maximum(cv2.GaussianBlur(grey.astype(np.float32), (3, 3), 0), 8) * 150
    offs = [(du, dv) for du in (-256, -128, 0, 128, 256) for dv in (-256, -128, 0, 128, 256)]
    E = np.stack([np.abs(cv2.remap(grid, uv[..., 0] + du, uv[..., 1] + dv, cv2.INTER_NEAREST).astype(np.float32) - obs).mean(-1)
                  + penalty * (abs(du) + abs(dv)) / 128 for du, dv in offs])
    E = np.stack([cv2.blur(e, (patch, patch)) for e in E])      # judge by patch, so text and edges don't decide alone
    k = E.argmin(0)
    if vote:    # majority shift over vote x vote: neighbours picking different cells broke every projected stroke
        k = np.stack([cv2.blur((k == i).astype(np.float32), (vote, vote)) for i in range(len(offs))]).argmax(0)
    du = np.array([o[0] for o in offs], np.float32)[k]; dv = np.array([o[1] for o in offs], np.float32)[k]
    out = uv + np.dstack([du, dv])
    pred = cv2.remap(grid, out[..., 0], out[..., 1], cv2.INTER_NEAREST).astype(np.float32)
    e = np.full(mask.shape, 1e9, np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            e = np.minimum(e, np.abs(np.roll(pred, (dy, dx), (0, 1)) - obs).mean(-1))
    good = mask & (e < tol)
    good = cv2.morphologyEx(good.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return out.astype(np.float32), good, float(np.mean(k[mask] != 12))


def refine_regions(uv, mask, grey, calib_shot, grid, jump=14, penalty=6, min_px=60):
    """refine_with_grid, but one shift per smooth region of the decode instead of per pixel.
    The raw decode is smooth (~3% neighbour jumps) and its errors come as whole regions a cell or two off;
    per-pixel shifts fixed those regions but tripled the jumps (neighbours picking different cells), which breaks
    every projected stroke. Regions = pixels joined by neighbour steps under `jump` texels; each takes the shift
    with the lowest summed grid error; regions under min_px keep the per-pixel choice."""
    from scipy import ndimage as ndi
    obs = cv2.GaussianBlur(calib_shot.astype(np.float32), (3, 3), 0) / np.maximum(cv2.GaussianBlur(grey.astype(np.float32), (3, 3), 0), 8) * 150
    offs = [(du, dv) for du in (-256, -128, 0, 128, 256) for dv in (-256, -128, 0, 128, 256)]
    E = np.stack([np.abs(cv2.remap(grid, uv[..., 0] + du, uv[..., 1] + dv, cv2.INTER_NEAREST).astype(np.float32) - obs).mean(-1)
                  + penalty * (abs(du) + abs(dv)) / 128 for du, dv in offs])
    edge = np.zeros(mask.shape, bool)
    edge[:, 1:] |= np.abs(uv[:, 1:] - uv[:, :-1]).max(-1) > jump
    edge[1:] |= np.abs(uv[1:] - uv[:-1]).max(-1) > jump
    lab, n = ndi.label(mask & ~edge)
    if n:
        _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        lab = np.where(mask, lab[iy, ix], 0)
    idx = np.arange(1, n + 1)
    tot = np.stack([ndi.sum(e, lab, idx) for e in E])            # offsets x regions
    size = ndi.sum(mask, lab, idx)
    k_reg = np.r_[12, tot.argmin(0)]                               # 12 = no shift
    k = k_reg[lab]
    small = np.r_[False, size < min_px][lab]
    k = np.where(small, np.stack([cv2.blur(e, (9, 9)) for e in E]).argmin(0), k)
    du = np.array([o[0] for o in offs], np.float32)[k]; dv = np.array([o[1] for o in offs], np.float32)[k]
    out = uv + np.dstack([du, dv])
    pred = cv2.remap(grid, out[..., 0], out[..., 1], cv2.INTER_NEAREST).astype(np.float32)
    e = np.full(mask.shape, 1e9, np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            e = np.minimum(e, np.abs(np.roll(pred, (dy, dx), (0, 1)) - obs).mean(-1))
    good = cv2.morphologyEx((mask & (e < 40)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    return out.astype(np.float32), good, float(np.mean(k[mask] != 12))
