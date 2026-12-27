"""Concept views -> paint template. Palette learned from the concept, soft colour votes from every view
(weighted by how squarely and reliably each view saw a texel), label cleanup inside each panel, mirror and fill.
Cleanup works on labels, never on pixels: klein's chrome reflections and shading don't survive into the paint."""
import json
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
from . import views as V

N = V.N


def lab(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]


def rgb_of_lab(l):
    a = (np.asarray(l, np.float32) + [0, 128, 128]) * [255 / 100, 1, 1]
    return cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]


def albedo(tile, view):
    """Divide out the sim's shading, so a panel in shadow and one in light read as the same paint."""
    return np.clip(tile.astype(np.float32) / np.clip(view["shade"], .45, 2.2)[..., None] / 1.05, 0, 255)


W = np.array([.55, 1, 1], np.float32)      # lightness counts less: shading and reflections move it most
CHROMA_LIFT = 1.6   # sim studio light shows paint at ~0.65x chroma, ~0.75x lightness (963 sim shots, 2026-12-22)
WM = np.array([.3, 1, 1], np.float32)      # palette merging: light and dark of one hue are usually one paint lit differently


def palette(tiles, views, k=10, merge=18.0, min_share=.004, seed=3, neutrals=False):
    """Weighted k-means in Lab over every reliable car pixel; near-duplicates merged; specks dropped.
    neutrals: the design has grey, sand or white in it, so a small grey is paint and light grey isn't a dark hue lit up.
    Returns (pal_rgb (K,3) uint8 sorted by share, shares)."""
    xs, ws = [], []
    for v, t in tiles.items():
        sh = views[v]["shade"]
        m = views[v]["verified"] & (sh > .8) & (sh < 1.25)    # well-lit body only: klein's own shadows read as grey paints
        a = lab(albedo(t, views[v]))[m]
        st = max(1, len(a) // 60000); xs.append(a[::st]); ws.append(np.full(len(a[::st]), float(st)))
    X = np.concatenate(xs); w = np.concatenate(ws)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, .2)
    cv2.setRNGSeed(seed)
    _, lbl, _ = cv2.kmeans((X * W).astype(np.float32), k, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel()
    cents = [np.median(X[lbl == i], 0) if (lbl == i).any() else None for i in range(k)]
    share = np.array([w[lbl == i].sum() for i in range(k)]) / w.sum()
    groups = [[i] for i in range(k) if cents[i] is not None]
    while True:     # agglomerative merge of the closest pair under `merge` (Delta E, lightness weighted)
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                ci = np.average([cents[g] for g in groups[i]], 0, [share[g] for g in groups[i]])
                cj = np.average([cents[g] for g in groups[j]], 0, [share[g] for g in groups[j]])
                d = float(np.linalg.norm((ci - cj) * (WM * [2, 1, 1] if neutrals else WM)))
                if d < merge and (best is None or d < best[0]): best = (d, i, j)
        if not best: break
        _, i, j = best; groups[i] += groups.pop(j)
    out = []
    for g in groups:
        s = share[g].sum()
        if s < min_share: continue
        c = np.average([cents[i] for i in g], 0, [share[i] for i in g])
        out.append((s, c))
    out.sort(key=lambda t: -t[0])
    out = [o for i, o in enumerate(out) if not blend_of(o, out[:i] + out[i + 1:])]
    # a small mid grey is klein's carbon, vents and shade, not a paint: it showed up as dark patches on the 963's
    # fender tops, fin and engine cover in the sim (2026-12-22). Real greys in a design cover more of the car.
    if not neutrals: out = [o for o in out if not (o[0] < .06 and 18 < o[1][0] < 72 and np.hypot(o[1][1], o[1][2]) < 10)] or out
    cs = []
    for _, c in out:      # near-black and near-white: what a painter would pick, not klein's lit grey
        c = c.copy()
        if c[0] < 40 and np.hypot(c[1], c[2]) < 10: c[:] = (9.0, 0, 0)       # klein's lit black
        if c[0] > 90 and np.hypot(c[1], c[2]) < 7: c[:] = (96.5, 0, 0)
        elif np.hypot(c[1], c[2]) > 12: c = lift(c)
        cs.append(c)
    pal = rgb_of_lab(np.array(cs))
    sh = np.array([s for s, _ in out]); return pal, sh / sh.sum()


def lift(c, factor=None, max_gain=22.0):
    """Raise a colour's chroma for the sim's greying light, keeping its lightness and hue: at most +max_gain,
    then pulled back until it fits in sRGB (clipping channels instead turns light blue cyan)."""
    factor = CHROMA_LIFT if factor is None else factor
    ch = float(np.hypot(c[1], c[2])); target = min(ch * factor, ch + max_gain)
    unit = c[1:] / max(ch, 1e-6)
    for t in np.linspace(target, ch, 24):
        x = np.array([c[0], *(unit * t)], np.float32)
        back = lab(rgb_of_lab(x[None])[None])[0, 0]
        if np.linalg.norm(back - x) < 1.5: return x
    return c


def blend_of(o, others, max_share=.035, tol=32.0):
    """A small cluster lying on the line between two bigger colours is their anti-aliased edge, not a paint.
    Tested in sRGB, where edge blending is (close to) linear; in Lab the blend curves away from the line."""
    s, c = o
    if s > max_share: return False
    c = rgb_of_lab(c[None])[0].astype(np.float32)
    big = [rgb_of_lab(b[None])[0].astype(np.float32) for t, b in others if t > s]
    for i in range(len(big)):
        for j in range(i + 1, len(big)):
            a, b = big[i], big[j]; ab = b - a; t = float(np.dot(c - a, ab) / max(np.dot(ab, ab), 1e-6))
            if -.05 < t < 1.05 and np.linalg.norm(a + np.clip(t, 0, 1) * ab - c) < tol: return True
    return False


def line_colours(tiles, views, pal, width=9, min_thin=.6):
    """Colours drawn mostly as thin lines (pinstripes, keylines): most of their screen pixels vanish under a
    `width`-px opening. They need protecting from the speck and sliver clean-up and a boost against the
    averaging that thins them. Measured in screen space, where klein draws lines a consistent few px wide."""
    P = lab(pal[None])[0]; thin = np.zeros(len(pal)); tot = np.zeros(len(pal))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    for v, t in tiles.items():
        m = views[v]["mask"]
        a = lab(albedo(t, views[v])); lab_ = np.sqrt((((a[..., None, :] - P) * W) ** 2).sum(-1)).argmin(-1)
        for c in range(len(pal)):
            x = ((lab_ == c) & m).astype(np.uint8)
            tot[c] += x.sum(); thin[c] += (x & (cv2.morphologyEx(x, cv2.MORPH_OPEN, k) == 0)).sum()
    return (thin / np.maximum(tot, 1)) > min_thin


def thin_colours(vt, islands, half=14, min_thin=.6, seen=.05):
    """Colours whose voted pieces on the texture are mostly thin (no point more than `half` texels from their edge):
    pinstripes and keylines. Backs up line_colours, which on the 963 missed the navy because navy also showed in
    shadowed intakes on screen; the navy line beside the side swoosh was then cleaned away as specks (2026-12-23)."""
    tot = vt.sum(0); am = np.where((tot > seen) & (islands > 0), vt.argmax(0), -1)
    out = np.zeros(len(vt), bool)
    for c in range(len(vt)):
        m = (am == c).astype(np.uint8)
        if m.sum() < 500: continue
        n, comp = cv2.connectedComponents(m)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        mx = ndi.maximum(dt, comp, range(1, n)); area = np.bincount(comp.ravel(), minlength=n)[1:]
        out[c] = area[mx <= half].sum() / max(area.sum(), 1) > min_thin
    return out


def votes(tiles, views, pal, sigma=11.0, unverified=.3, gamma=5.0, lines=None, line_boost=1.7, fill_only=(), well=.3):
    """(K,N,N) soft votes. Each car pixel splits one vote over the palette by colour distance; pixels near
    the silhouette (uv least reliable) and unverified pixels count less.
    Views rarely draw the exact same design, so averaging them blurs shapes into mush: each view's votes are
    weighted by (its screen density at the texel / the best view's)^gamma, close to "the view that saw it most
    squarely decides", with soft hand-overs where two views saw a spot about equally well."""
    per = {v: view_votes(t, views[v], pal, sigma, unverified) for v, t in tiles.items()}
    fields, dens, raw = {}, {}, {}
    for v, p in per.items():
        cnt = p.sum(0)
        c = cv2.GaussianBlur(cnt, (0, 0), 2.5)                       # one screen pixel per texel leaves moire holes:
        fields[v] = np.stack([cv2.GaussianBlur(x, (0, 0), 2.5) for x in p]) / np.maximum(c, 1e-6)[None]   # normalised fill
        # generated pixels per texel: screen density times how much of each screen pixel klein actually drew
        # (a grid cell or the top pass is smaller than the capture), so a far, small view counts for what it holds
        raw[v] = cv2.GaussianBlur(cnt, (0, 0), 6)                    # screen px per texel, as view_density()
        dens[v] = raw[v] * views[v].get("detail", 1.0) ** 2
    best = np.maximum(np.max(np.stack(list(dens.values())), 0), 1e-6)
    main = [raw[v] for v in per if v not in fill_only]
    gbest = np.max(np.stack(main), 0) if main else np.zeros((N, N), np.float32)
    K = len(pal); out = np.zeros((K, N, N), np.float32)
    for v in per:
        w = ((dens[v] / best) ** gamma) * np.minimum(dens[v] / .05, 1)
        # the top pass fills in what the concept's own views barely saw; where one of them saw well it has no say
        # (it repainted a white slash on the red 963's side red, bench 2026-12-23)
        if v in fill_only: w = w * np.clip(1 - gbest / well, 0, 1)
        out += fields[v] * w[None]
    if lines is not None:
        out[lines] *= line_boost
    return out


def view_votes(t, view, pal, sigma=11.0, unverified=.3):
    K = len(pal); P = lab(pal[None])[0]
    out = np.zeros((K, N, N), np.float32)
    m = view["mask"]
    a = lab(albedo(t, view))
    d = np.sqrt((((a[..., None, :] - P) * W) ** 2).sum(-1))                  # (h,w,K)
    p = np.exp(-(d - d.min(-1, keepdims=True)) ** 2 / (2 * sigma ** 2)); p /= p.sum(-1, keepdims=True)
    edge = ndi.distance_transform_edt(m)
    wgt = np.where(view["verified"], 1.0, unverified) * np.clip(edge / 4, .25, 1)
    wgt = wgt * np.clip((view["shade"].astype(np.float32) - .3) / .3, .05, 1)   # deep shadow: albedo is a guess
    ys, xs = np.nonzero(m)
    ty, tx = V.texel_index(view, ys, xs)
    flat = ty * N + tx
    for k in range(K):
        out[k] = np.bincount(flat, p[ys, xs, k] * wgt[ys, xs], N * N).reshape(N, N)
    return out


REFLECT = {"ud": np.flipud, "lr": np.fliplr, "t": lambda m: m.T, "t180": lambda m: m.T[::-1, ::-1]}


def twin_panels(islands, skip, min_area=1500, good=.94, clear=.05):
    """Panels that are mirror images of each other but lie anywhere on the sheet (endplates, mirrors, wing ends), found by
    shape: [(i, j, reflection)]. Only pairs where one reflection fits clearly better than any other placement."""
    box = {}
    for i, sl in enumerate(ndi.find_objects(islands), 1):
        if sl is None: continue
        m = islands[sl] == i
        if m.sum() >= min_area and skip[sl][m].mean() < .5: box[i] = m
    moves = dict(REFLECT, id=lambda m: m, r180=lambda m: m[::-1, ::-1], t_ud=lambda m: np.flipud(m.T), t_lr=lambda m: np.fliplr(m.T))
    best = {}
    for i, m in box.items():
        fits = []
        for j, n in box.items():
            if i == j or not .93 < m.sum() / n.sum() < 1.07: continue
            for nm, f in moves.items():
                g = f(n)
                if max(abs(g.shape[0] - m.shape[0]), abs(g.shape[1] - m.shape[1])) > 6: continue
                g = cv2.resize(g.astype(np.uint8), m.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
                fits.append(((g & m).sum() / (g | m).sum(), j, nm))
        fits.sort(reverse=True)
        if fits and fits[0][0] > good and fits[0][2] in REFLECT and (len(fits) < 2 or fits[0][0] - fits[1][0] > clear): best[i] = fits[0][1:]
    return [(i, j, nm) for i, (j, nm) in best.items() if i < j and best.get(j) == (i, nm)]


def mirror_fn(car, islands, centre=True, twins=False):
    """Texel -> its twin on the car's other side, from car.json mirrors.body (y' = axis_sum - 1 - y, paired panels).
    centre: nose, roof and engine cover mirror onto themselves. twins: add twin_panels(), listed in .twins."""
    rule = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("mirrors", {}).get("body")
    if not rule:
        return None
    src = np.clip(rule["axis_sum"] - 1 - np.arange(N), 0, N - 1); twin = islands[src]
    ok = np.zeros((N, N), bool); mid = np.zeros((N, N), bool)
    for a, b in rule["pairs"]:
        if a != b: ok |= ((islands == b) & (twin == a)) | ((islands == a) & (twin == b))
    # centre panels (nose, roof, engine cover) mirror onto themselves about the same axis
    same = (islands == twin) & (islands > 0)
    for i in np.unique(islands[same]):
        m = islands == i
        if same[m].mean() > .9: mid |= m
    if centre: ok |= mid
    if not twins: return lambda arr, fill=-1: np.where(ok, arr[src], fill)
    sy = np.repeat(src[:, None], N, 1); sx = np.repeat(np.arange(N)[None], N, 0); sls = ndi.find_objects(islands)
    pairs = twin_panels(islands, ok | mid)
    for i, j, nm in pairs:
        for a, b in ((i, j), (j, i)):
            A, B = sls[a - 1], sls[b - 1]; yy, xx = np.mgrid[B]; m = islands[A] == a
            for grid, dst in ((yy, sy), (xx, sx)):
                dst[A][m] = cv2.resize(REFLECT[nm](grid).astype(np.float32), m.shape[::-1], interpolation=cv2.INTER_NEAREST)[m].astype(int)
            ok[A] |= m
    f = lambda arr, fill=-1: np.where(ok, arr[sy, sx], fill)
    f.twins = [(i, j) for i, j, _ in pairs]
    return f


def symmetric(vt, mirror, accent=.06):
    """Liveries are mirrored left/right. Main colours: each texel's votes plus its twin's, so the two sides agree
    and a blob one view smeared onto one side is voted away. Accent colours (under `accent` of the votes:
    pinstripes, small details): the stronger of the two, so a detail klein drew on one side only appears on both."""
    if mirror is None: return vt
    tot = vt.sum(); out = []
    for x in vt:
        tw = np.maximum(mirror(x, fill=0), 0)
        # main colours: the mean of both sides (not the sum: a summed red beat the white slash on the red 963's side,
        # max-mirrored as an accent, with twice the scale, bench 2026-12-23)
        out.append(np.maximum(x, tw) if x.sum() < accent * tot else (x + tw) / 2)
    return np.stack(out)


def open_slivers(lb, K, islands, width=5, keep=()):
    """Strips thinner than `width` texels of any colour are uv noise at a panel edge or between two views,
    not design: open each colour's mask and hand the removed texels to their neighbours."""
    out = lb.copy(); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    for c in range(K):
        if c in keep: continue
        m = (lb == c).astype(np.uint8)
        thin = (m > 0) & (cv2.morphologyEx(m, cv2.MORPH_OPEN, k) == 0)
        out[thin] = -1
    return fill_within(out, islands, keep=out >= 0, only=islands > 0)


def labels(vt, islands, mirror=None, blur=1.6, speck=800, seen_min=.08, lines=None, line_speck=60):
    """Votes -> one palette index per texel inside the panels (-1 outside).
    Specks smaller than `speck` texels dissolve into their surroundings; unseen texels take their mirror twin,
    then the nearest decided texel IN THE SAME PANEL; a panel no view saw takes the dominant colour."""
    vt = symmetric(vt, mirror)
    isline = np.zeros(len(vt), bool) if lines is None else np.asarray(lines, bool)
    b = np.stack([cv2.GaussianBlur(x, (0, 0), blur * (.5 if isline[c] else 1)) for c, x in enumerate(vt)]); tot = b.sum(0)
    inside = islands > 0
    seen = (tot > seen_min) & inside
    lb = np.where(seen, b.argmax(0), -1)
    for _ in range(2):
        for c in range(len(vt)):
            comp, n = ndi.label(lb == c)
            if not n: continue
            sz = ndi.sum(np.ones_like(comp), comp, range(1, n + 1))
            lb[np.isin(comp, np.nonzero(sz < (line_speck if isline[c] else speck))[0] + 1)] = -1
        lb = fill_within(lb, islands, keep=lb >= 0, only=seen)
    if mirror is not None:
        tw = mirror(lb); m = (lb < 0) & (tw >= 0) & inside; lb[m] = tw[m]
    dom = int(np.bincount(lb[lb >= 0]).argmax()) if (lb >= 0).any() else 0
    lb = fill_within(lb, islands, keep=lb >= 0, default=dom)
    lb = open_slivers(lb, len(vt), islands, keep=set(np.nonzero(isline)[0].tolist()))
    lb[~inside] = -1
    return lb


def fill_within(lb, islands, keep, only=None, default=None):
    """Each undecided texel takes the nearest decided texel of its own panel."""
    out = lb.copy()
    for i, sl in enumerate(ndi.find_objects(islands), 1):
        if sl is None: continue
        m = islands[sl] == i
        if only is not None: m &= only[sl]
        k = keep[sl] & (islands[sl] == i)
        c = out[sl]
        if not k.any():
            if default is not None: c[m & (c < 0)] = default
            continue
        _, (iy, ix) = ndi.distance_transform_edt(~k, return_indices=True)
        todo = m & ~k
        c[todo] = c[iy, ix][todo]
    return out


def smooth_masks(lb, K, islands, up=2, sigma=1.4):
    """Per-colour masks at `up` x resolution with rounded, anti-aliased boundaries (argmax of blurred one-hots),
    bled into the gutters so mip levels and uv error never sample bare template."""
    _, (iy, ix) = ndi.distance_transform_edt(islands == 0, return_indices=True)
    full = lb[iy, ix]                                              # gutters take the nearest panel's colour
    S = N * up
    soft = np.stack([cv2.GaussianBlur(cv2.resize((full == k).astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR),
                                      (0, 0), sigma * up) for k in range(K)])
    win = soft.argmax(0)
    return [(win == k) for k in range(K)]


def agreement(tiles, views, pal, paint, off=25.0, drawn=None):
    """How much of each concept view the built paint reproduces: share of reliable car pixels whose nearest palette
    colour in the concept equals the one in the calibrated render of the paint. {view: 0..1}. A concept colour further than `off` from every
    palette colour is a miss: a livery that lost its grey camo scored 98% (Night Watch, 2026-12-23).
    drawn: [colour in the pictures, colour it was put right to] pairs. Without them a purple moved to the named shade read as 4% (Valkyrie, 2026-12-26)."""
    P = lab(pal[None])[0]; out = {}; Q = P if not drawn else lab(np.array([[a for a, _ in drawn]], np.uint8))[0]
    to = np.arange(len(P)) if not drawn else (((lab(np.array([[b for _, b in drawn]], np.uint8))[0][:, None] - P) * W) ** 2).sum(-1).argmin(1)
    dist = lambda img, v, P=P: np.sqrt((((lab(albedo(img, views[v]))[..., None, :] - P) * W) ** 2).sum(-1))
    for v, t in tiles.items():
        m = views[v]["verified"] & (views[v]["shade"] > .5)
        r = V.render(views[v], paint)
        d = dist(t, v, Q); out[v] = float(((to[d.argmin(-1)] == dist(r, v).argmin(-1)) & (d.min(-1) < off))[m].mean()) if m.any() else 0.0
    return out


def vector_masks(lb, K, islands, base, lines=(), up=2, tol=6.0, line_tol=2.0, min_area=2500, close=21, thin_width=12, exact=()):
    """Per-colour masks redrawn as clean graphic shapes: each colour region is closed/opened to drop the uv and
    cross-view raggedness, fragments under `min_area` texels go, and every outline is refit as a polyline with
    rounded shallow turns (vectors.curve) and filled anti-aliased at `up` x. Colours are drawn biggest first, so
    a later, smaller shape sits on top. Returns {k: bool mask (N*up, N*up)}; base gets no mask (it is the default).
    exact: colours drawn by code already, whose edges and gaps stay as they are."""
    from ..vectors import curve
    _, (iy, ix) = ndi.distance_transform_edt(islands == 0, return_indices=True)
    full = lb[iy, ix]
    S = N * up; order = sorted((k for k in range(K) if k != base), key=lambda k: -(full == k).sum())
    out = {}
    for k in order:
        m = (full == k).astype(np.uint8); line = k in lines
        if k in exact: out[k] = cv2.resize(cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.1), (S, S), interpolation=cv2.INTER_LINEAR) > .5; continue
        if not line:
            # long thin pieces (pinstripes) of any colour: kept as they are, the opening below would erase them
            thin = np.zeros_like(m)
            n0, c0, st0, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for i in range(1, n0):
                cm = (c0 == i).astype(np.uint8); a = st0[i, cv2.CC_STAT_AREA]
                per = cv2.arcLength(cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0], True)
                if per > 240 and 2 * a / max(per, 1) < thin_width: thin |= cm
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
            m = cv2.morphologyEx(cv2.morphologyEx(m & (1 - thin), cv2.MORPH_CLOSE, ker), cv2.MORPH_OPEN, ker)
            n1, c1, st1, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(n1, bool); keep[1:] = st1[1:, cv2.CC_STAT_AREA] >= min_area
            m = keep[c1].astype(np.uint8) | thin
            line_parts = thin > 0
        else:
            line_parts = m > 0
        if line:
            n, comp, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            keep = np.zeros(n, bool); keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area // 6
            m = keep[comp].astype(np.uint8)
        cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        img = np.zeros((S, S), np.uint8)
        if hier is not None:
            for i, c in enumerate(cs):
                p0 = tuple(c[0, 0]); thinc = bool(line_parts[p0[1], p0[0]])
                if cv2.contourArea(c) < (min_area // 6 if thinc else min_area // 3): continue
                r = curve(c, line_tol if thinc else tol)
                if r is None: continue
                pts = np.round((r[1] + .5) * up * 16).astype(np.int32)       # 4 fractional bits
                cv2.fillPoly(img, [pts], 0 if hier[0][i][3] >= 0 else 255, cv2.LINE_AA, shift=4)
        out[k] = img > 127
    return out


def bandify(lb, islands, base, lines=(), min_len=60, elong=1.6, single=.85, sigma_frac=.12):
    """Design intent over traced pixels: a colour region that is elongated and cut by its cross-sections in one
    piece is a stripe, so its two edges are refit as smooth curves along its length (a band with clean, nearly
    parallel edges, as a painter would draw it). Other regions are left for vector_masks. Works per panel."""
    out = lb.copy()
    K = int(lb.max()) + 1
    for k in range(K):
        if k == base or k in lines: continue
        n, comp, st, _ = cv2.connectedComponentsWithStats((lb == k).astype(np.uint8))
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if max(w, h) < min_len or a < 400: continue
            sl = (slice(y, y + h), slice(x, x + w)); m = comp[sl] == i
            ys, xs = np.nonzero(m)
            c = np.cov(np.stack([xs, ys]).astype(np.float64)); ev, evec = np.linalg.eigh(c)
            if ev[1] < elong ** 2 * max(ev[0], 1e-6): continue
            along_x = abs(evec[0, 1]) >= abs(evec[1, 1])          # main axis closer to template x than y
            mm = m if along_x else m.T                              # slices = columns of mm
            lo = np.full(mm.shape[1], np.nan); hi = lo.copy(); runs = 0; cols = 0
            for j in range(mm.shape[1]):
                col = np.nonzero(mm[:, j])[0]
                if not len(col): continue
                cols += 1; br = np.nonzero(np.diff(col) > 1)[0]
                if len(br): runs += 1
                seg = np.split(col, br + 1); seg = max(seg, key=len)
                lo[j], hi[j] = seg[0], seg[-1] + 1
            if cols < min_len or runs > (1 - single) * cols: continue
            good = ~np.isnan(lo); jj = np.arange(len(lo))
            sig = max(3.0, sigma_frac * good.sum())
            def smooth(v):
                vv = np.interp(jj, jj[good], v[good]); wt = good.astype(float)
                return ndi.gaussian_filter1d(vv * wt, sig, mode="nearest") / np.maximum(ndi.gaussian_filter1d(wt, sig, mode="nearest"), 1e-6)
            slo, shi = smooth(lo), smooth(hi)
            rows = np.arange(mm.shape[0])[:, None]
            band = (rows >= slo[None]) & (rows < shi[None]) & good[None]
            band = band if along_x else band.T
            region = out[sl]; isl = islands[sl]
            own = np.bincount(isl[m]).argmax()
            region[m] = -1
            region[band & (isl == own)] = k
    return fill_within(out, islands, keep=out >= 0, only=islands > 0)


def drop_guesses(lb, islands, seen, base, small=4000, small_seen=.5, unseen=.1):
    """Shapes no view really saw are guesses: any non-base piece whose mean view density (`seen`, screen pixels
    per texel of the best view) is under `unseen`, or a small one under `small_seen`, becomes base colour.
    In the 963 sim check these were an orange disc round the roof aerial and a stray strip on the roof (2026-12-22)."""
    out = lb.copy()
    for k in range(int(lb.max()) + 1):
        if k == base: continue
        n, comp, st, _ = cv2.connectedComponentsWithStats((lb == k).astype(np.uint8))
        if n < 2: continue
        mean = ndi.mean(seen, comp, range(1, n))
        for i in range(1, n):
            if mean[i - 1] < unseen or (st[i, cv2.CC_STAT_AREA] < small and mean[i - 1] < small_seen):
                out[comp == i] = base
    return out


def centre_line(lb, islands, car, base, lines=(), gap=400, smooth=41):
    """Nose, roof and engine cover are one surface on the car's centre line, split into uv panels.
    1. Each self-mirrored panel is made symmetric, seen colour winning over base: on the 963 the stripe behind the
       intake was drawn beside one side of the fin only and showed in the sim as an offset stripe (2026-12-23).
    2. A band crossing the centre line that stops at a windscreen or panel break and starts again within `gap`
       texels is carried across the centre panels between (the roof came out plain between nose and engine cover).
    3. Band half-widths are median-smoothed along the car so the edges run straight instead of wandering."""
    rule = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("mirrors", {}).get("body")
    if not rule: return lb
    src = np.clip(rule["axis_sum"] - 1 - np.arange(N), 0, N - 1); twin = islands[src]
    yc = (rule["axis_sum"] - 1) / 2; y0 = int(np.floor(yc))
    same = (islands == twin) & (islands > 0)
    centre = [int(i) for i in np.unique(islands[same]) if same[islands == i].mean() > .9]
    if not centre: return lb
    out = lb.copy(); cm = np.isin(islands, centre)
    tw = out[src]
    win = cm & (out == base) & (tw >= 0) & (tw != base)          # 1. seen colour on either side wins
    out[win] = tw[win]
    # half-width of the band through the axis, per column
    def widths():
        h = np.zeros(N, int); col = np.full(N, -1)
        for x in range(N):
            if not cm[y0, x] or out[y0, x] in (base, -1) or out[y0, x] in lines: continue
            c = out[y0, x]; d = 0
            while y0 + d + 1 < N and y0 - d - 1 >= 0 and out[y0 + d + 1, x] == c and out[y0 - d - 1, x] == c: d += 1
            h[x], col[x] = d, c
        return h, col
    h, col = widths()
    # 2. bridge gaps along the axis between same-colour bands
    xs = np.nonzero(col >= 0)[0]
    for a, b in zip(xs[:-1], xs[1:]):
        if b - a < 2 or b - a > gap or col[a] != col[b]: continue
        ha = int(np.median(h[max(a - 30, xs[0]):a + 1][col[max(a - 30, xs[0]):a + 1] == col[a]]))
        hb = int(np.median(h[b:b + 31][col[b:b + 31] == col[b]]))
        for x in range(a + 1, b):
            if not cm[y0, x] and not cm[:, x].any(): continue
            hx = round(ha + (hb - ha) * (x - a) / (b - a)); ys = slice(max(y0 - hx, 0), y0 + hx + 1)
            m = cm[ys, x] & (out[ys, x] == base); out[ys, x][m] = col[a]; h[x], col[x] = hx, col[a]
    # 4. a centre stripe is one piece: in panels that carry it, same-colour bits off the centre line (a crescent
    #    round the fin root, rings round the exhausts on the 963, 2026-12-23) and short separate sections of the
    #    line go to base. Panels with no band on the axis (twin stripes, say) are left alone.
    xs = np.nonzero(col >= 0)[0]
    if len(xs):
        # sections joined across breaks the bridge could cross (windscreen, panel seams) count as one, by span
        runs = np.split(xs, np.nonzero((np.diff(xs) > gap) | (np.diff(col[xs]) != 0))[0] + 1)
        span = lambda r: int(r[-1] - r[0] + 1)
        longest = {}
        for r in runs: longest[col[r[0]]] = max(longest.get(col[r[0]], 0), span(r))
        keep_cols = np.zeros(N, bool)
        for r in runs:
            if span(r) >= .25 * longest[col[r[0]]]: keep_cols[r] = True
        for c in np.unique(col[xs]):
            n, comp = cv2.connectedComponents(((out == c) & cm).astype(np.uint8))
            on_axis = {int(comp[y0, x]) for x in np.nonzero(keep_cols & (col == c))[0]} - {0}
            carriers = set(np.unique(islands[np.isin(comp, list(on_axis))]).tolist()) if on_axis else set()
            for i in range(1, n):
                if i in on_axis: continue
                m = comp == i
                short_section = m[y0].any()                                   # on the axis but not in a kept run
                if short_section or set(np.unique(islands[m]).tolist()) & carriers:
                    out[m] = base
        col[~keep_cols] = -1
    # 3. smooth the band edges along each run of columns
    xs = np.nonzero(col >= 0)[0]
    runs = np.split(xs, np.nonzero(np.diff(xs) > 1)[0] + 1) if len(xs) else []
    for r in runs:
        if len(r) < smooth: continue
        hs = ndi.median_filter(h[r], size=smooth, mode="nearest")
        for x, hx, hn in zip(r, h[r], hs):
            c = col[x]; lo, hi = y0 - max(hx, hn), y0 + max(hx, hn) + 1
            ys = np.arange(max(lo, 0), min(hi, N)); inside = np.abs(ys - yc) <= hn + .5
            m = cm[ys, x]
            grow = m & inside & (out[ys, x] == base); shrink = m & ~inside & (out[ys, x] == c)
            out[ys[grow], x] = c; out[ys[shrink], x] = base
    # 5. pinstripes beside the band (a line colour hugging its edge where the concept was seen, the 963 nose) run
    #    the band's whole length at the same gap and width: they stopped at the windscreen (2026-12-23)
    h = np.where(col >= 0, widths()[0], 0)                       # widths after smoothing
    for ln in range(int(out.max()) + 1):           # any colour hugging the band as a thin line, flagged as a line or not
        if ln == base: continue
        for c in {int(v) for v in col[col >= 0]} - {ln}:
            band_x = np.nonzero(col == c)[0]
            meas = []
            for x in band_x:
                hx = h[x]
                for sgn in (-1, 1):
                    d = np.arange(hx + 1, hx + 60); ys = (y0 + sgn * d).clip(0, N - 1)
                    hit = d[out[ys, x] == ln]
                    if len(hit) and hit[0] - hx - 1 <= 12: meas.append((hit[0] - hx - 1, int(np.sum(np.diff(hit) == 1)) + 1))
            if len(meas) < 40: continue                         # no pinstripe along this band in the concept
            g, w = (int(np.median([m[i] for m in meas])) for i in (0, 1))
            if w > 20: continue                                  # a second band, not a pinstripe
            for x in band_x:                 # redraw it uniform: the votes gave a wedge that overlapped the
                for sgn in (-1, 1):           # continuation and left slivers between them (963 nose, 2026-12-23)
                    d = np.arange(h[x] + 1, h[x] + 1 + g + w + 24); ys = (y0 + sgn * d).clip(0, N - 1)
                    old_ = cm[ys, x] & (out[ys, x] == ln); out[ys[old_], x] = base
                    d = np.arange(h[x] + 1 + g, h[x] + 1 + g + w); ys = (y0 + sgn * d).clip(0, N - 1)
                    m = cm[ys, x] & (out[ys, x] == base)
                    out[ys[m], x] = ln
    return out


def panel_pieces(mask, islands):
    """Connected pieces of `mask`, split where they cross a panel border: each panel's part is judged on its own
    (a white slash joined to a white area on the next panel was dropped with it, red 963, bench 2026-12-23)."""
    n, comp = cv2.connectedComponents(mask.astype(np.uint8))
    if n < 2: return
    key = comp.astype(np.int64) * 4096 + islands
    for kk in np.unique(key[comp > 0]):
        yield key == kk


def grid_veto(lb, islands, car, base, gvt, gseen, seen_min=.3, cover=.5, margin=1.5, log=print):
    """The top pass sees roof and engine cover best but, outside the centre line, it also repaints parts the grid
    views saw clearly; there the concept's own views decide. A non-base piece off the centre panels whose texels
    are mostly well seen by the grid (`gseen` > seen_min) and whose grid votes (`gvt`) favour base by `margin`
    becomes base. On the 963 these were orange blobs on the sidepod top and rear deck (2026-12-23)."""
    rule = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("mirrors", {}).get("body") or {}
    cm = np.zeros(lb.shape, bool)
    if rule:
        src = np.clip(rule["axis_sum"] - 1 - np.arange(N), 0, N - 1); twin = islands[src]
        same = (islands == twin) & (islands > 0)
        for i in np.unique(islands[same]):
            m = islands == i
            if same[m].mean() > .9: cm |= m
    out = lb.copy(); dropped = 0
    mirror = mirror_fn(car, islands)
    for k in range(int(lb.max()) + 1):
        if k == base: continue
        for m in panel_pieces((lb == k) & ~cm, islands):
            ok = m & (gseen > seen_min)
            ratio = gvt[base][m].sum() / max(gvt[k][m].sum(), 1e-6)
            well = ok.sum() >= cover * m.sum() and gvt[base][ok].sum() > margin * gvt[k][ok].sum()
            # partly seen but the grid is all but unanimous (base 20x the piece's colour): still the grid's call
            glimpsed = (gseen[m] > .05).mean() > .5 and ratio > 20
            if (well or glimpsed) and mirror is not None:
                # a mirrored pair is settled by its better-evidenced side: the red 963's white slash had 10:1 grid
                # support on one side and 2.3:1 against on the other, and the veto dropped both (bench 2026-12-23)
                tw = (mirror(m.astype(np.int8), fill=0) > 0) & (lb == k)
                if tw.sum() > .5 * m.sum() and gvt[k][tw].sum() > ratio * max(gvt[base][tw].sum(), 1e-6):
                    out[mirror(tw.astype(np.int8), fill=0) > 0] = k; continue
            if well or glimpsed:
                out[m] = base; dropped += int(m.sum())
    if dropped and mirror is not None:             # liveries are mirrored: a piece dropped on one side goes on the other too
        gone = (out == base) & (lb != base); tw = mirror(gone.astype(np.int8), fill=0) > 0
        extra = tw & ~gone & (lb != base) & (lb >= 0) & ~cm
        out[extra] = base; dropped += int(extra.sum())
    if dropped: log(f"grid views overruled the top view on {dropped} texels")
    return out


def keylines(lb, vt, islands, base, lines, mirror=None, reach=40, min_band=5000, min_evidence=300, seen=.05):
    """A line colour the concept drew alongside a band (the navy line under the 963's side swoosh) is lost to the
    clean-up as specks, so it is drawn instead: where the raw votes put line colour L within `reach` texels outside
    band B, measure its gap and width from B's edge, then draw one clean line at that offset following B's contour,
    as far along the edge as the evidence goes. Only onto base colour, inside the same panel (2026-12-23)."""
    tot = vt.sum(0); am = np.where((tot > seen) & (islands > 0), vt.argmax(0), -1)
    out = lb.copy(); drawn = 0
    # where along each band's edge the concept drew line L; with a mirror, only where both sides agree (one side's
    # votes on the 963 had a line along each swoosh edge, the other and the concept views only the lower one)
    evid = {}
    for L in lines:
        e = np.zeros(lb.shape, np.float32)
        for c in range(len(vt)):
            if c in (base, L) or c in lines: continue
            B = (lb == c); d = cv2.distanceTransform((~B).astype(np.uint8), cv2.DIST_L2, 5)
            e += ((am == L) & (d > 0) & (d <= reach)).astype(np.float32)
        a = cv2.GaussianBlur(e, (0, 0), 25) > .02
        if mirror is not None:
            tw = mirror(a.astype(np.int8), fill=-1)
            a = a & ((tw == 1) | (tw == -1))          # texels with no twin (centre panels) keep their own evidence
        evid[L] = a
    for L in lines:
        for c in range(len(vt)):
            if c in (base, L) or c in lines: continue
            n, comp, st, _ = cv2.connectedComponentsWithStats((lb == c).astype(np.uint8))
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] < min_band: continue
                B = comp == i; same = np.isin(islands, np.unique(islands[B]))
                d = cv2.distanceTransform((~B).astype(np.uint8), cv2.DIST_L2, 5)
                E = (am == L) & (d > 0) & (d <= reach) & same
                if E.sum() < min_evidence: continue
                g = max(int(np.percentile(d[E], 10)) - 1, 0); w = int(np.clip(np.percentile(d[E], 90) - g, 4, 20))
                along = evid[L]                                                          # stretch of edge with evidence
                # only where the line is missing: beside the 963 nose stripe it already existed and a second one
                # merged with it into one thick band (2026-12-23)
                have = cv2.dilate((out == L).astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
                ring = (d > g) & (d <= g + w) & same & along & (out == base) & ~have
                out[ring] = L; drawn += int(ring.sum())
    return out


def colour_field(tiles, views, sigma=2.5, gamma=5.0):
    """(N,N,3) Lab colour the concept shows at each texel, plus its weight (N,N): each view's albedo splatted to
    the texture and blended with the same "the view that saw it most squarely decides" weights as votes(). The
    flat palette keeps the shapes; this keeps what is between them (a fade, a pattern) for the art layer."""
    sums, dens = {}, {}
    for v, t in tiles.items():
        view = views[v]; m = view["mask"]
        a = lab(albedo(t, view)); ys, xs = np.nonzero(m); ty, tx = V.texel_index(view, ys, xs); flat = ty * N + tx
        edge = ndi.distance_transform_edt(m)
        wgt = (np.where(view["verified"], 1.0, .3) * np.clip(edge / 4, .25, 1)
               * np.clip((view["shade"].astype(np.float32) - .3) / .3, .05, 1))[ys, xs]
        cnt = np.bincount(flat, wgt, N * N).reshape(N, N).astype(np.float32)
        s = np.stack([np.bincount(flat, a[ys, xs, i] * wgt, N * N).reshape(N, N) for i in range(3)]).astype(np.float32)
        c = cv2.GaussianBlur(cnt, (0, 0), sigma)
        sums[v] = np.stack([cv2.GaussianBlur(x, (0, 0), sigma) for x in s]) / np.maximum(c, 1e-6)[None]
        dens[v] = cv2.GaussianBlur(cnt, (0, 0), 6) * view.get("detail", 1.0) ** 2
    best = np.maximum(np.max(np.stack(list(dens.values())), 0), 1e-6)
    acc = np.zeros((3, N, N), np.float32); wt = np.zeros((N, N), np.float32)
    for v in sums:
        w = ((dens[v] / best) ** gamma) * np.minimum(dens[v] / .05, 1)
        acc += sums[v] * w[None]; wt += w
    return np.moveaxis(acc / np.maximum(wt, 1e-6)[None], 0, -1), wt


def true_line_colours(tiles, views, pal, lines, q=5):
    """Klein draws pinstripes 2-3 px wide, so nearly every pixel of one is blended with what it sits on and the
    palette finds the blend: the black pinstripes inside the red Porsche's white stripe came out dark red
    (bench, 2026-12-23). A line's own colour is at the extreme of its pixels: the median of its darkest `q`%
    (lightest, for a line lighter than the body). Near-neutral results snap to black/white as a painter would."""
    pal = pal.copy(); P = lab(pal[None])[0]; body = P[0]
    for c in np.nonzero(lines)[0]:
        px = []
        for v, t in tiles.items():
            m = views[v]["verified"] & (views[v]["shade"] > .6)
            a = lab(albedo(t, views[v]))[m]
            px.append(a[np.sqrt((((a[:, None] - P) * W) ** 2).sum(-1)).argmin(-1) == c])
        px = np.concatenate(px)
        if len(px) < 200: continue
        L = px[:, 0]; dark = P[c, 0] < body[0]
        sel = px[L <= np.percentile(L, q)] if dark else px[L >= np.percentile(L, 100 - q)]
        t = np.median(sel, 0); ch = np.hypot(t[1], t[2])
        if ch < 15 and t[0] < 25: t = np.array([9.0, 0, 0])
        elif ch < 15 and t[0] > 85: t = np.array([96.5, 0, 0])
        elif ch > 12: t = lift(t)
        pal[c] = rgb_of_lab(t[None])[0]
    return pal
