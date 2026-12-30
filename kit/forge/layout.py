"""iRacing's own car patterns as layouts. Every paint template has a "Car Patterns" group: designs in pure red, green and
blue that fit every panel. One of them says where the colours go; the brief says which, and Forge's fades, textures, camo and artwork
fill the areas. Used when a brief names colours and artwork but no layout of its own.
Copied out of the user's own template into cars/<id>/local/ when a car is set up: never shared."""
import hashlib, re
import cv2, numpy as np
from . import art as A, shapes as H

FILE, SOFT = "patterns.npz", "patterns_soft.npz"
PLAIN = re.compile(r"\b(?:plain|solid|clean|simple|minimal|no layout)\b", re.I)
NUMBER = re.compile(r",?\s*\b(?:with |in |on )?(?:template )?layout (\d+)\b", re.I)
# all a brief may still say once colours, parts, art and artwork are out of it; anything else describes a layout of its own
FREE = re.compile(r"\b(?:solid|(?:over|across) the (?:whole|entire) (?:body|car)|body|bodywork|car|base|paint|livery|scheme|colou?rs?|racing|race|team|accents?|details?|trim|highlights?|metallic|matte|satin|gloss|glossy|chrome|pearl|bright|dark|light|deep|bold|sharp|modern|with|and|in|an?|the|of|on)\b", re.I)

# how people talk when they type a brief: "I want a white car" describes no layout (Dallara, 2026-12-26)
TALK = re.compile(r"^\s*(?:(?:hi|hey|please|can|could|you|i|we|would|like|want|need|give|make|create|design|build|paint|me|us|it|look|like)\b[ ,']*)+|\b(?:please|thanks|thank you|cool|nice|great|awesome|big|large|huge|some|something|that has|has)\b", re.I)


def extract(psd, log=print, soft=None):
    """(names, uint8 stack: 0, 1, 2 = the pattern's red, green, blue area). Left out: real team paints with sponsors, which are not
    in the three key colours, and patterns that are one colour all over. soft: a list that gets each kept pattern's blended edge pixels, 0 elsewhere."""
    groups = [l for l in psd.descendants() if l.is_group() and l.name.strip().lower() == "car patterns"]
    names, out, skipped = [], [], []
    for l in (groups[0] if groups else []):
        im = None if l.is_group() else l.topil()
        if im is None: continue
        a = np.asarray(im.convert("RGBA")); rgb = a[..., :3].astype(int); on = a[..., 3] > 128
        full = np.zeros((psd.size[1], psd.size[0]), np.uint8); y0, x0 = max(l.top, 0), max(l.left, 0); part = np.where(on, rgb.argmax(-1), 0)[y0 - l.top:, x0 - l.left:]
        part = part[:full.shape[0] - y0, :full.shape[1] - x0]; full[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = part
        key = (rgb.max(-1) > 200) & (np.sort(rgb, -1)[..., 1] < 60); pure = key[on].mean() if on.any() else 0
        bare = on & (rgb.max(-1) < 70) & (np.ptp(rgb, -1) < 14)
        if .5 < pure < .9 and key[on & ~bare].mean() >= .9:          # carbon parts drawn into the pattern itself (Acura ARX-06): they take the colour beside them
            from scipy import ndimage as ndi
            bare = cv2.dilate(bare.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; at = ndi.distance_transform_edt(~key | bare, return_distances=False, return_indices=True); at = at[:, bare]
            rgb = rgb.copy(); rgb[bare] = rgb[at[0], at[1]]; a = np.dstack([rgb.astype(np.uint8), a[..., 3]]); pure = 1
            part = np.where(on, rgb.argmax(-1), 0)[y0 - l.top:, x0 - l.left:][:part.shape[0], :part.shape[1]]; full[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = part
        share = np.bincount(full.ravel(), minlength=3) / full.size
        if pure < .9 or share.max() > .97: skipped.append(l.name); continue
        names.append(l.name); out.append(full)
        if soft is not None:
            e = np.zeros((*full.shape, 3), np.uint8); q = np.where((on & (np.sort(rgb, -1)[..., 1] > 12))[..., None], a[..., :3], 0)[y0 - l.top:, x0 - l.left:][:part.shape[0], :part.shape[1]]; e[y0:y0 + part.shape[0], x0:x0 + part.shape[1]] = q; soft.append(e)
    if out:
        mark = badges(out); raw, out = out, [tidy(a, 700 * a.size // 2048 ** 2, mark) for a in out]
        for e, r, a in zip(soft or (), raw, out):          # nor the blended edges of what went; a stripe's own fading tip is only a few pixels
            n, c, st, _ = cv2.connectedComponentsWithStats((r != a).astype(np.uint8)); big = st[:, cv2.CC_STAT_AREA] > 60; big[0] = False; e[cv2.dilate(big[c].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
    if groups: log(f"  layouts: {len(names)} patterns kept" + (f", {len(skipped)} left out ({', '.join(skipped)})" if skipped else ""))
    return names, np.array(out, np.uint8)


def badges(ps, most=6000):
    """Where nearly every pattern has the same small, busy detail: a maker's badge ("Z06 GT3.R" left a smudge on the Corvette, seen in sim
    2026-12-23). Panel outlines are shared too, but they are long or enclose a plain area."""
    if len(ps) < 4: return np.zeros(ps[0].shape, bool)
    edge = sum((cv2.morphologyEx(p, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).astype(np.uint8) for p in ps) >= .7 * len(ps)
    blob = cv2.morphologyEx(edge.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); n, c, st, _ = cv2.connectedComponentsWithStats(blob); dense = np.bincount(c[edge], minlength=n) / np.maximum(st[:, cv2.CC_STAT_AREA], 1)
    bad = (st[:, cv2.CC_STAT_AREA] > 150) & (st[:, cv2.CC_STAT_AREA] < most) & (dense > .6) & (st[:, cv2.CC_STAT_AREA] > .35 * st[:, cv2.CC_STAT_WIDTH] * st[:, cv2.CC_STAT_HEIGHT]) & (st[:, cv2.CC_STAT_HEIGHT] > 9) & (st[:, cv2.CC_STAT_WIDTH] > 9); bad[0] = False
    return cv2.dilate(bad[c].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0


def tidy(a, small=700, mark=None):
    """Without the makers' lettering, badges and specks the patterns carry: anything small goes to what surrounds it. Long thin pieces are trim: without
    them a stripe lost its outline on short panels (Porsche in sim, 2026-12-23)."""
    keep = np.zeros(a.shape, bool)
    for k in range(3):
        n, c, st, _ = cv2.connectedComponentsWithStats(((a == k) & (True if mark is None else ~mark)).astype(np.uint8), connectivity=4); size = st[:, cv2.CC_STAT_AREA].copy(); size[0] = 0
        far = np.hypot(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]); far[0] = 0; ok = (size >= small) | (far >= 70) & (size < 8 * far)
        for i in np.nonzero(~ok & (far >= 30) & (size < 8 * far))[0]:          # shorter ones only between two colours: lettering has the same on both sides
            x, y, w, h = st[i, :4]; s = (slice(max(y - 3, 0), y + h + 3), slice(max(x - 3, 0), x + w + 3)); m = c[s] == i; ring = np.bincount(a[s][(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~m], minlength=3); ring[k] = 0; ok[i] = np.sort(ring)[1] > .3 * ring.sum()
        keep |= ok[c]
    if not keep.any(): return a
    from scipy import ndimage as ndi
    iy, ix = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True); return a[iy, ix]


def save(psd, local, log=print):
    soft = []; names, p = extract(psd, log, soft)
    if names: np.savez_compressed(local / FILE, names=np.array(names), patterns=p); np.savez_compressed(local / SOFT, **{f"p{i}": e for i, e in enumerate(soft)})
    return len(names)


def load(car):
    from . import views as V
    f = V.R / f"cars/{car}/local" / FILE
    return np.load(f)["patterns"] if f.is_file() else None


def edges(car, at, a, lb, islands, X, colours):
    """(N,N,4) picture of the pattern's own blended edge pixels in this livery's colours, or None. Whole pixels of one colour or the other made
    staircases of shallow stripes (Porsche in sim, 2026-12-23). Only where the paint still follows the pattern: both colours must lie right there."""
    from . import views as V
    f = V.R / f"cars/{car}/local" / SOFT
    if not f.is_file(): return None
    e = np.load(f)[f"p{at}"].astype(np.float32); on = e.any(-1) & (islands > 0) & (lb >= 0); w = e / np.maximum(e.sum(-1, keepdims=True), 1); to = areas(a, islands, X)[0]; out = np.zeros((*lb.shape, 4), np.uint8)
    for c in range(3): on &= (w[..., c] < .1) | (cv2.dilate(((lb == to[c]) & (islands > 0)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)          # 4 px: the last of a fading tip is in no colour's area
    out[on, :3] = np.rint(w[on] @ np.asarray(colours, np.float32)[to]); out[on, 3] = 255; return out


def areas(a, islands, X):
    """(label per pattern colour, share of the car per label), biggest first."""
    seen = np.isfinite(X[..., 0]) & (islands > 0); n = np.bincount(a[seen], minlength=3); by = np.argsort(-n, kind="stable"); to = np.empty(3, int); to[by] = range(3); return to, n[by] / max(n.sum(), 1)


def wanted(brief, words, shapes):
    """Does this brief leave the layout open? words: the brief without geometry and artwork."""
    if NUMBER.search(brief): return True
    words = TALK.sub(" ", words)
    if PLAIN.search(brief) or any(s["kind"] != "camo" for s in shapes): return False
    rest = re.sub(A._C, " ", H.named(A.plan(words)[0])[1], flags=re.I); free = not re.sub(r"[^a-z]", "", FREE.sub(" ", rest.lower()))
    return free and (not shapes or bool(re.search(r"\b(?:accents?|details?|trim|highlights?)\b", words, re.I)))          # camo all over is a layout


def flat(words, shapes):
    """Is one body colour all that's left once our own shapes, parts and artwork are out of the brief? Then the car starts in it: klein, asked to paint
    the rest, put blots under the stripes (Caterham and Porsche, 2026-12-26), and a layout cuts a fade into panels (Temerario). The colour's name, or None."""
    rest = re.sub(r"\b(gunmetal|slate|charcoal|anthracite|graphite|titanium|silver) gr[ae]y\b", r"\1", TALK.sub(" ", H.named(A.plan(words)[0])[1]), flags=re.I); own = list(dict.fromkeys(c.lower() for c in re.findall(A._C, rest, re.I)))
    if not shapes and not any(i["kind"] == "fade" for i in A.plan(words)[1]) or len(own) > 1 or re.sub(r"[^a-z]", "", FREE.sub(" ", PLAIN.sub(" ", re.sub(A._C, " ", rest, flags=re.I))).lower()): return None
    return own[0] if own else "white"


def near(c, name=""):
    """The close shade for a body's second area. A lighter one made a dark purple car bright, a much darker one a yellow car mustard (2026-12-26)."""
    x = A.T.lab(np.array([[c]], np.uint8))[0, 0].astype(np.float32); strong = np.hypot(x[1], x[2]) >= 45
    if re.search(r"\b(?:dark|deep|midnight)\b", name) and x[0] > 16: x[0] *= .62; x[1:] *= .75
    elif x[0] > 72 and strong: x[0] -= 6
    else: return A.quiet(c)
    return [int(v) for v in (A.cv2.cvtColor(x[None, None], A.cv2.COLOR_LAB2RGB)[0, 0].clip(0, 1) * 255).round()]


def colours(words, subjects):
    """[body, second area, third area]. Named accents first; the colour of the parts or the artwork only ever gets the small third area (gold mirrors
    made a burgundy car yellow, 2026-12-23). An area nobody named gets a close shade of the body, so nothing is a colour the brief did not ask for."""
    parts, rest = H.named(A.plan(words)[0]); own = list(dict.fromkeys(c.lower() for c in re.findall(A._C, rest, re.I)))
    if not own: own = ["white"]
    more = [c for c in dict.fromkeys([p[0] for p in parts] + [c.lower() for s in subjects if len(own) < 2 for c in re.findall(A._C, s, re.I)]) if c not in own]
    body = A.rgb(own[0]); shade = near(body, own[0]); extra = [A.rgb(c) for c in (own[1:] + more[:1])[:2]] if len(own) > 1 else [A.rgb(c) for c in more[:1]]          # accents are named: a red dragon's red took half a white and black BMW and hid the dragon (2026-12-30)
    if len(extra) == 2: return [body, *extra]
    if len(extra) == 1: return [body, shade, extra[0]]
    far = next((i["to"] for i in A.plan(words)[1] if i["kind"] == "fade"), None)          # yellow into black: black is a colour of this car
    return [body, shade, A.rgb(far) if far else near(shade, own[0])]


SPARE = .13          # of the bodywork: the most a colour may take that the brief gives only to the artwork or a part


def borrowed(words, subjects):
    """Is the third area's colour named for the artwork or a part only? "A white car with a red dragon and red mirrors" came out half red (Dallara, 2026-12-30)."""
    parts, rest = H.named(A.plan(words)[0]); own = {c.lower() for c in re.findall(A._C, rest, re.I)}
    return len(own) < 3 and bool(({p[0] for p in parts} | {c.lower() for s in subjects if len(own) < 2 for c in re.findall(A._C, s, re.I)}) - own)


def rank(p, islands, X, brief, figure, grade=None, spare=False):
    """Layout numbers, best first: the body colour leads, all three areas count, and artwork stands on one colour. Among the good ones the brief
    decides, so not every car wears the same one. grade: judge.grade() of each layout in the brief's own colours with the artwork on it; then only
    layouts about as good as the best are good. spare: borrowed(), then layouts with a small third area come first."""
    seen = np.isfinite(X[..., 0]) & (islands > 0); x, y = X[..., 0][seen], np.abs(X[..., 1][seen]); W = np.percentile(y, 98); flank = (y > .72 * W) & (x < -.02) & (x > -.34); score, calm, third = [], [], []
    for a in p:
        v = a[seen]; s = np.sort(np.bincount(v, minlength=3) / len(v))[::-1]; big = np.bincount(v, minlength=3).argmax()
        third.append(s[2]); q = 1 - abs(s[0] - .6) - 2 * max(0, .06 - s[2]) - (max(0, .12 - s[1]))
        calm.append(np.bincount(v[flank], minlength=3).max() / max(flank.sum(), 1)); q += .8 * calm[-1] * figure
        bare = s[1] < .1 or s[2] < .015; score.append(q - 2 * bare); calm[-1] *= not bare                   # hardly a layout: nothing to see but the body
    order = np.argsort(score)[::-1]; good = max(4, len(order) // 2)
    if figure: order = np.array(sorted(order, key=lambda i: calm[i] < .65)); good = min(good, max(4, sum(c >= .65 for c in calm)))          # a skull across yellow slashes was lost (2026-12-23)
    if grade is not None:
        total = np.asarray(score) + 2 * np.asarray(grade) - 1000 * (spare & (np.asarray(third) > SPARE)); order = np.argsort(total)[::-1]; good = max(1, int((total >= total.max() - .25).sum()))
    if spare and any(third[i] <= SPARE for i in order[:good]): keep = [i for i in order[:good] if third[i] <= SPARE]; order = np.array([*keep, *(i for i in order if i not in keep)]); good = len(keep)
    g = np.random.default_rng(int(hashlib.md5(brief.encode()).hexdigest()[:8], 16))
    return [int(i) for i in [*g.permutation(order[:good]), *order[good:]]]


def covers(lb, islands, X, few=1500):
    """Tiny panels (caps, tabs) the pattern left in its ground colour: each takes the colour of the bodywork around it on the car."""
    from scipy.spatial import cKDTree
    size = np.bincount(islands.ravel()); ok = np.isfinite(X[..., 0]) & (islands > 0); tiny = ok & (size < few)[islands]; big = ok & ~tiny
    if not tiny.any() or not big.any(): return lb
    ids = np.unique(islands[tiny]); mid = np.array([np.median(X[tiny & (islands == i)], 0) for i in ids]); near = cKDTree(X[big][::7]).query(mid, k=25)[1]; col = lb[big][::7]; to = np.full(len(size), -1)
    to[ids] = [np.bincount(col[np.minimum(n, len(col) - 1)]).argmax() for n in np.atleast_2d(near)]
    return np.where(to[islands] >= 0, to[islands], lb)


def twins(car, islands):
    """Per panel, its twin on the car's other side (0: none)."""
    import json
    from . import views as V
    n = islands.max() + 1; out = np.zeros(n, int); rule = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("mirrors", {}).get("body")
    if not rule: return out
    src = rule["axis_sum"] - 1 - np.arange(len(islands)); far = np.where(((src >= 0) & (src < len(islands)))[:, None], islands[np.clip(src, 0, len(islands) - 1)], 0); size = np.bincount(islands.ravel()); ok = (islands > 0) & (far > 0) & (islands != far)
    pair, k = np.unique(islands[ok] * n + far[ok], return_counts=True); a, b = pair // n, pair % n; good = k > .8 * np.maximum(size[a], size[b]); out[a[good]] = b[good]; return out


def blend(lb, islands, views, twin=None, least=1500, most=6000):
    """Latches, hinges and covers in the colour of the bodywork they are seen in. One piece of the sheet can serve several places on the car (the
    Corvette's four latches do), so the views vote, not its place on the car: navy latches on orange showed in the sim (2026-12-23)."""
    from . import views as V
    size = np.bincount(islands.ravel()); few = (size > 0) & (size < most); few[0] = False; two = np.zeros(len(size), int) if twin is None else twin; K = lb.max() + 1; seen = []
    for w in views.values():
        ys, xs = np.nonzero(w["mask"]); ty, tx = V.texel_index(w, ys, xs); isl = islands[ty, tx]; m = few[isl]; at = np.zeros(w["mask"].shape, int); at[ys, xs] = isl; T_ = np.zeros((*at.shape, 2), int); T_[ys, xs] = np.c_[ty, tx]; seen.append((ys[m], xs[m], isl[m], at, T_))

    def vote(lb, small):
        votes = np.zeros((len(size), K))
        for ys, xs, own, at, T_ in seen:
            for r in (8, 12, 16):          # a ring well clear of the panel: right at its edge the two run into each other
                for t in np.arange(16) * np.pi / 8:
                    y, x = ys + int(round(r * np.sin(t))), xs + int(round(r * np.cos(t))); ok = (y >= 0) & (x >= 0) & (y < at.shape[0]) & (x < at.shape[1]); y, x, o = y[ok], x[ok], own[ok]; n = at[y, x]; q = T_[y, x]; c = lb[q[:, 0], q[:, 1]]
                    k = (n > 0) & (n != o) & (c >= 0) & (small | ~few[n]); np.add.at(votes, (o[k], c[k]), 1)
        votes = votes + np.where((two > 0)[:, None], votes[two], 0)          # both sides of the car decide together
        return votes, votes.sum(1), votes.argmax(1)
    votes, n, win = vote(lb, False); own = np.bincount(islands[lb >= 0], (lb == win[islands])[lb >= 0], minlength=len(size)) / np.maximum(size, 1)
    go = few & (size >= least) & (n >= 300) & (votes.max(1) > .55 * n) & (own < .5)          # a panel a stripe crosses keeps its stripe; smaller ones are covers()'s
    lb = np.where(go[islands] & (lb >= 0), win[islands], lb)
    for turn in (size >= least, size < least):          # one window panel navy, its twin orange; the slat in it has only that panel for a neighbour (Corvette in sim, 2026-12-23)
        main = np.array([np.bincount(islands[lb == k], minlength=len(size)) for k in range(K)]).argmax(0); go = few & turn & (two > 0) & (main != main[two])
        if not go.any(): continue
        _, n, win = vote(lb, True); lb = np.where((go & (n > 0))[islands] & (lb >= 0), win[islands], lb)
    return lb


def lone(words):
    """Does the brief itself (not its parts or artwork) name just one colour beside the body's?"""
    return len({c.lower() for c in re.findall(A._C, H.named(A.plan(words)[0])[1], re.I)}) == 2


def sheet(a, islands, X, cols, views=None, car=None, lone=False, rough=False):
    """(labels, palette): the biggest area is the body, the smallest the last colour. lone: the only accent named gets the second area unless that is
    a big one: as hairlines beside a grey nobody asked for, yellow left the car plain (Porsche in sim, 2026-12-23). rough: without the small panels, to compare layouts."""
    to, share = areas(a, islands, X)
    if lone and share[2] < .08 and share[1] < .35: cols = [cols[0], cols[2], cols[1]]
    if rough: return np.where(islands > 0, to[a], -1), np.array(cols, np.uint8)
    lb = covers(np.where(islands > 0, to[a], -1), islands, X); return blend(lb, islands, views, twins(car, islands) if car else None) if views else lb, np.array(cols, np.uint8)
