"""Hard-edged graphics drawn by code in car space: chevrons, triangles, side slashes, stripes down the centre or along the sides, a diagonal two-tone split, tiger stripes,
veins, honeycomb, lightning, hot rod flames, camouflage. klein
turns these into blobs; here each is one shape across every panel, alike on both sides."""
import hashlib, re
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from . import art as A, shapes as H

_AD = r"(?:(?:an?|the|one|two|three|bold|big|large|wide|broad|sharp|thin|geometric|angular|single|twin|small|cool|nice|some|bright|glowing|jagged|straight|horizontal|parallel) )*"
_CAMO = r"(?:(?:digital|pixel|splinter|angular|geometric|woodland|urban|desert|arctic|military|army) )*"
_COL = rf"{A._C}(?: and {A._C})?"; _END = r"(?:(?!,|;|\.| and | with ).)*"
_LIST = rf"{A._C}(?:(?:,? and |, ){A._C})?(?:(?:,? and |, ){A._C})?(?:(?:,? and |, ){A._C})?"
_BETWEEN = rf"(?:,?(?: and| with)? (?:an? )?(?:(?:thin|fine|narrow|sharp|bold) )*{A._C} (?:pin)?(?:line|stripe) (?:between(?: them| the two| the halves)?|dividing them|separating them|along the split))?"
_OVER = r"(?: (?:laid|painted|drawn|running|going|placed|put))?(?: (?:over (?:the )?top(?: of (?:it|that))?|on top(?: of (?:it|that))?|(?:all )?(?:over|across|on) (?:it|(?:the )?(?:(?:whole|entire) )?(?:car|body|bodywork))|all over(?: it)?|(?:down|along|on) (?:the |each |both )*(?:sides?|flanks?)))?"
WANT = {"lines": re.compile(rf",?\s*(?:\b(?:with|and) )*(?P<how>{_AD}){_COL} {_AD}stripes?\b (?:running |going )?(?:along|on|across|down) (?:the |each |both )*(?:sides?|flanks?)\b", re.I),
        "flames": re.compile(rf",?\s*(?:\b(?:with|and|in|has|having) )*{_AD}(?:{_LIST} )?(?:hot[ -]?rod |classic |old[ -]school |traditional )*{_AD}(?:flames?|flame ?jobs?)(?: (?:licks?|paint ?job|job|pattern|effect|design|graphics?))*\b(?P<at>(?: (?:coming|licking|running|flowing|going|sweeping|burning))?(?: back)?(?: (?:(?:on|over|from|off|at|down|along|across|up) (?:the |each |both |its )*(?:front(?: end)?(?: of (?:the |it)?(?:car)?)?|nose|hood|bonnet|sides?|flanks?|(?:whole |entire )?(?:car|body))|all over)(?: and (?:the )?(?:sides?|hood|bonnet|nose|front))?)?)", re.I),
        "veins": re.compile(rf",?\s*(?:\b(?:with|and|in) )*{_AD}{_COL} {_AD}(?:veins?|cracks?|crackle|cracked|kintsugi|marble|marbled|spider ?webs?|webs?|webbing)(?: (?:veins?|lines?|pattern|effect|design))*\b{_OVER}", re.I),
        "honeycomb": re.compile(rf",?\s*(?:\b(?:with|and|in) )*{_AD}{_COL} {_AD}(?:honeycombs?|hexagons?|hexagonal|hex)(?: (?:grid|mesh|pattern|effect|design|shapes))*\b{_OVER}", re.I),
        "lightning": re.compile(rf",?\s*(?:\b(?:with|and|in) )*{_AD}{_COL} {_AD}(?:lightning|thunder ?bolts?|electricity)(?: (?:bolts?|strikes?|streaks?|pattern|effect|design))*\b{_OVER}", re.I),
        # a pattern nobody described: one of ours. klein's own fell apart into scraps (Valkyrie, 2026-12-26)
        "pattern": re.compile(rf",?\s*(?:\b(?:with|and|in) )*{_AD}{_COL} {_AD}patterns?\b{_OVER}", re.I),
        "chevrons": re.compile(rf",?\s*(?:\b(?:with|and) )*{_AD}{_COL} {_AD}chevrons?\b{_END}", re.I),
        "triangles": re.compile(rf",?\s*(?:\b(?:with|and) )*{_AD}{_COL} {_AD}triangles?\b{_END}", re.I),
        "slash": re.compile(rf",?\s*(?:\b(?:with|and) )*{_AD}{_COL} {_AD}slash(?:es)?\b (?:along|on|across|down) (?:the |each |both )*(?:sides?|flanks?)\b", re.I),
        "split": re.compile(rf"(?:two[- ]tone:? ?)?{A._C} (?:upper|top)(?: half)?(?:,| and|, and) {A._C}(?: green)? (?:lower|bottom)(?: half)?(?:,? (?:split|divided|separated) by {_END})?", re.I),
        "lower": re.compile(rf"{A._C} (?:body|car|base|paint)(?: with|,| and)+ (?:an? |the )?{A._C} (?:lower|bottom) (?:half|part|section)" + _BETWEEN, re.I),
        "centre": re.compile(rf",?\s*(?:\b(?:with|and) )*(?P<how>(?:(?:an?|the|one|two|twin|double|dual|bold|big|large|wide|broad|thick|thin|narrow|single|small) )*){_COL} (?P<how2>(?:(?:racing|twin|double|centre|center|wide|thin) )*)stripes?\b(?P<at> (?:down|along|over|through|up|on) (?:the )?(?:centre|center|middle)(?: ?line)?(?: of the (?:car|body))?)?", re.I),
        "tiger": re.compile(rf",?\s*(?:\b(?:with|and|in) )*{_AD}{_COL} {_AD}(?:tiger|zebra)[ -](?:stripes?|stripe pattern|print|pattern)\b(?: (?:all )?(?:over|across|on) (?:the )?(?:whole |entire )?(?:car|body|bodywork))?", re.I),
        # all over the car only: camouflage on one part of it stays klein's
        "camo": re.compile(rf",?\s*(?:\b(?:with|and|in) )*{_AD}{_CAMO}{_LIST} {_AD}{_CAMO}camo(?:uflage)?\b(?P<rest>(?: (?:pattern|print|paint|body|shapes?|patches))*(?: (?:of|in|with) (?:(?!on )[\w-]+ )*?(?:shapes?|patches|blocks))?)", re.I)}


# "desert camouflage" names its colours without saying them; "grey desert camouflage" says its own
_NAMED = {"desert": "sand, brown and tan", "woodland": "olive, dark green, brown and black", "jungle": "olive, dark green, brown and black", "arctic": "white, light grey and grey", "snow": "white, light grey and grey", "winter": "white, light grey and grey",
          "urban": "grey, black and light grey", "military": "olive, brown and black", "army": "olive, brown and black"}


def plan(brief):
    """(brief without the geometry, [{"kind", "colours"}])."""
    m = re.search(rf"\b((?:digital|pixel|splinter|angular|geometric) )?({'|'.join(_NAMED)}) ((?:digital|pixel) )?camo(?:uflage)?\b", brief, re.I)
    if m and not re.search(rf"{A._C} {_AD}$", brief[:m.start()], re.I): brief = f"{brief[:m.start()]}{_NAMED[m[2].lower()]} {m[1] or m[3] or ''}camouflage{brief[m.end():]}"
    items = []
    for kind, w in WANT.items():
        m = w.search(brief)
        if m and kind == "pattern" and re.match(r" (?:of|with|like|on|at|in|along|across)\b", brief[m.end():], re.I): continue          # goes on to describe it
        if not m or kind == "camo" and re.match(r"[\w ]*?\b(?:on|over|at|across|along) (?!the whole|the entire|all)", brief[m.end():], re.I): continue
        if kind == "centre" and not (m["at"] or re.search(r"cent(?:re|er)|racing", m["how2"], re.I)): continue          # stripes elsewhere stay klein's
        cs = re.findall(A._C, m[0], re.I) if kind in ("camo", "lower") else [c for c in ((m[2], m[3]) if kind in ("centre", "lines") else m.groups()[:2]) if c]
        items.append({"kind": "split" if kind == "lower" else kind, "colours": [c.lower() for c in cs]}); stay = f"{cs[0]} body" if kind in ("split", "lower") else ""
        if kind == "flames": items[-1].update(colours=[c.lower() for c in re.findall(A._C, m[0], re.I)][:3] or ["red", "orange", "yellow"], reach=.85 if re.search("side|flank|whole|entire|all over", m["at"], re.I) else .6)
        if kind == "pattern": items[-1]["kind"] = ("veins", "honeycomb")[int(hashlib.md5(brief.encode()).hexdigest(), 16) % 2]
        if kind == "lines": how = m["how"].lower(); items[-1].update(count=1 if m[0].lower().endswith("stripe") or "stripes" not in m[0].lower() else 3 if "three" in how else 2, half=.012 if re.search("wide|broad|thick|big|large|bold", how) else .0045 if re.search("thin|narrow|small", how) else .008)
        if kind == "centre":
            how = (m["how"] + m["how2"]).lower(); items[-1].update(half=.055 if re.search("wide|broad|thick|big|large|bold", how) else .016 if re.search("thin|narrow|small", how) else .034, twin=bool(re.search("two|twin|double|dual|racing", how) and "stripes" in m[0].lower()))
        if kind == "tiger":
            if not re.search(rf"{A._C} (?:body|car|base|paint)", brief[:m.start()] + brief[m.end():], re.I): stay = f"{cs[0]} body"
            items[-1]["colours"] = [cs[-1].lower()]
        if kind == "camo":
            items[-1]["angular"] = "digital" if re.search(r"digital|pixel", m[0], re.I) else bool(re.search(r"angular|geometric|splinter|sharp", m[0], re.I))
            if "body" in m["rest"] or not re.search(rf"{A._C} (?:body|car|base|paint)", brief[:m.start()] + brief[m.end():], re.I): stay = f"{cs[0]} body"
        brief = brief[:m.start()] + stay + brief[m.end():]
    return re.sub(r"\s+([,.])", r"\1", re.sub(r"\s{2,}", " ", brief)).strip(" ,;"), items


def where(kind, sh, n, it={}):
    """(index 0..n-1 of the colour per body texel, -1 where the graphic is not)."""
    p, out = sh.p, np.full(len(sh.p), -1); x, z = p[:, 0], p[:, 2] - np.percentile(p[:, 2], 1); y = np.abs(p[:, 1]); W = np.percentile(y, 98); front = sh.x0
    off = H.part(sh, "mirrors") | H.part(sh, "endplates") | sh.fin; side = ~off & (y > .55 * W) & (sh.n[:, 1] > .35) & sh.outer & (z < .2)          # not the top deck, the fin or walls inside
    if kind == "split":
        # along the unwrapped side, so the line stays on the shoulder and never wanders over the flat deck; the nose by height
        v = np.abs(sh.iy - sh.c) * H.RES; edge = .125 - .16 * x; top = np.percentile(p[:, 2], 90) - np.percentile(p[:, 2], 1)
        low = np.where(x > front - .14, z < edge, v > W + np.maximum(top - edge, .012)); low[off] = z[off] < edge[off]; low[sh.fin] = False
        out[:] = low.astype(int)                                                                # climbs towards the rear
        if n > 2: d = np.where(x > front - .14, z - edge, W + np.maximum(top - edge, .012) - v); out[~off & (np.abs(d) < .0055)] = 2          # a line between the halves
        return out
    if kind == "flames":          # hot rod licks from the nose back: a full front that splits into long tongues with round notches between them, in bands from the rim to the core.
        # Placed by the angle round the car, so a lick runs over hood, shoulder and flank unbroken; klein's melted into camouflage from one view to the next (Caterham, 2026-12-27)
        lev = np.full(len(p), -1.); fend = H.part(sh, "fenders")
        def licks(m, a, back, reach, count, seed, solid):          # a: 0..1 across the licks, back: distance behind the front
            g = np.random.default_rng(seed); cuts = np.linspace(0, 1, count + 1); cuts[1:-1] += g.uniform(-.2, .2, count - 1) / count; long = reach * np.where(np.arange(count) % 2, g.uniform(.5, .7, count), g.uniform(.85, 1, count)); notch = solid * g.uniform(.45, 1, count + 1)
            t = np.clip(back / reach, 0, 1); a = np.clip(a + (.42 * np.sin(back / reach * 7.5 + 1) * t + .12 * np.sin(back / reach * 17)) / count, 0, .9999); i = np.clip(np.searchsorted(cuts, a, "right") - 1, 0, count - 1)
            w = cuts[i + 1] - cuts[i]; u = (a - cuts[i]) / w; right = u > .5; n0 = notch[i + right]; s = np.clip((back - n0) / (long[i] - n0), 0, 1)
            half = .5 * (1 - s ** .68); q = (half - np.abs(u - .5)) * w * count; lev[m] = np.where(back < n0, .5 + (n0 - back) / reach * 3, np.where((s < 1) & (q > 0), q, -1))
        body = ~off & ~fend; ang = np.arctan2(y, np.maximum(z, 0) * W / max(np.percentile(z, 90), 1e-3)) / (np.pi / 2); licks(body, ang[body], np.maximum(front - x[body], 0), it.get("reach", .6), 7, 3, .17)
        for k in np.unique(sh.isl[fend]):          # a wheel wing burns by itself
            m = fend & (sh.isl == k); lo, hi = np.percentile(y[m], (1, 99)); fr, bk = np.percentile(x[m], (99.5, .5)); licks(m, np.clip((y[m] - lo) / (hi - lo), 0, 1), np.maximum(fr - x[m], 0), .9 * (fr - bk), 3, 5, .3 * (fr - bk))
        for k in range(n): out[lev > (0, .06, .14)[k] if n > 1 else lev > 0] = k
        return out
    if kind == "centre":            # by the width of the car, so it stays straight over nose, roof and tail
        from .feature import lonely
        h = it["half"]; a = np.abs(p[:, 1]); on = ~off & ~H.part(sh, "wing") & (sh.n[:, 1] < .8); on &= ~np.isin(sh.isl, lonely(sh, np.isin(sh.isl, np.unique(sh.isl[on & (a < 1.25 * h)]))));          # a fin face measured askew is no deck
        out[on & ((a > .3 * h) & (a < 1.1 * h) if it["twin"] else a < h)] = 0
        if n > 1: out[on & (a >= h) & (a < 1.25 * h)] = 1                                         # the second colour edges it
        return out
    if kind == "tiger":             # bands round the body, bent by slow noise, swelling and tapering out; alike on both sides
        q = np.stack([x, np.abs(p[:, 1]), p[:, 2]], -1).astype(np.float32); bend = A.noise(q, (9, 9, 9), 71)[0]; fat = A.noise(q, (7, 16, 16), 72)[0]; rag = A.noise(q, (45, 45, 45), 73)[0]
        s = np.sin(2 * np.pi * (x * 13 + .35 * np.abs(p[:, 1]) * 13 + .42 * bend + .05 * rag)); out[~H.part(sh, "mirrors") & (s > .15 - .55 * fat)] = 0; return out
    if kind == "lines":             # level bands along the flank, at the height that has most bodywork: between the wheels and past them
        g = side & (z > .03) & (z < .17); n_, e = np.histogram(z[g & (np.abs(x) < .38)], 28, (.03, .17)); h, k = it["half"], it["count"]; tall = (2 * k - 1) * 2 * h; m = (e[:-1] + e[1:]) / 2
        room = [n_[(m > a) & (m < a + tall)].mean() if ((m > a) & (m < a + tall)).any() else 0 for a in m]; a = m[int(np.argmax(room))]
        t = (z - a) / (2 * h); on = side & (t >= 0) & (t < 2 * k - 1); band = t.astype(int); out[on & (band % 2 == 0)] = (band[on & (band % 2 == 0)] // 2) % n; return out
    if kind in ("veins", "lightning"):          # the walls between scattered points, bent and broken, thick and thin: nothing to line up at a joint, as they are cut from space
        # itself. The points lie on the bodywork: a wall between two floating ones ran along the nose as a blot. Lightning is the same drawn out along the car and jagged:
        # bolts laid on flat, from the side or unrolled, tore into scribble on a sculpted flank (Cadillac and Corvette, 2026-12-26)
        bolt = kind == "lightning"; pull = np.array([.36 if bolt else 1, 1, 1], np.float32); q = np.stack([x, y, p[:, 2]], -1).astype(np.float32)
        if bolt: saw = lambda t: np.abs(t % 1 - .5) * 4 - 1; q = q + np.stack([x * 0, .009 * saw(x / .075 + 3 * z), .012 * saw(x / .062 + 4 * y) + .005 * saw(x / .023)], -1).astype(np.float32)
        else: q = q + .011 * np.stack([A.noise(q, (28, 28, 28), 60 + i)[0] for i in range(3)], 1)
        q = q * pull; some = q[np.random.default_rng(5).choice(len(q), min(len(q), 5000), replace=False)]; near = cKDTree(some).query_ball_point(some, .05 if bolt else .058); free = np.ones(len(some), bool); s = []
        for j in range(len(some)):
            if free[j]: s.append(some[j]); free[near[j]] = False
        s = np.array(s); d, i = cKDTree(s).query(q, k=2, workers=2); n_ = s[i[:, 0]] - s[i[:, 1]]; wall = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(n_ * pull, axis=1))
        a, b = np.sort(i, 1).T.astype(np.int64); dice = ((a * 73856093 ^ b * 19349663) * 2654435761 % 1000003) / 1000003; fat = np.clip((.0026 if bolt else .0032) * (1 + (.8 if bolt else .55) * A.noise(q / pull, (12, 12, 12), 64)[0]), .0008 if bolt else .0012, .007)
        along = np.abs(n_[:, 0]) < .55 * np.linalg.norm(n_, axis=1); out[~H.part(sh, "mirrors") & (dice > np.where(along | (not bolt), .22, .8)) & (wall < fat)] = 0; return out
    if kind == "honeycomb":         # a net of hexagons on the unrolled body, its lines growing towards the tail
        size = .042; v = np.abs(sh.iy - sh.c) * H.RES; v = np.where(sh.fin, z, v); r, c = np.sqrt(3) * size, size * 3; best = np.full((2, len(p)), np.inf)
        for ox, ov in ((0, 0), (r / 2, c / 2)):
            for sx in (0, 1, 2):
                for sv in (0, 1):
                    dx, dv = x - ox - (np.floor((x - ox) / r) + sx - .5 + .5) * r, v - ov - (np.floor((v - ov) / c) + sv) * c; e = np.maximum(np.abs(dx), np.abs(dx) * .5 + np.abs(dv) * np.sqrt(3) / 2)          # 0 in the middle, r/2 on the edge
                    best = np.sort(np.vstack([best, e]), 0)[:2]
        back = np.clip((front - x) / (front - p[:, 0].min()), 0, 1); out[~off & (np.abs(best[1] - best[0]) < .0032 + .0062 * back)] = 0; out[sh.fin & (np.abs(best[1] - best[0]) < .0094)] = 0; return out
    if kind == "chevrons":          # V's pointing forward, their arms running over the shoulders and down the sides
        v = np.abs(sh.iy - sh.c) * H.RES; s = front - x - .8 * v; at = .015; bands = []
        for i in range(6): w = (.085, .07, .056, .044, .032, .022)[i]; bands.append((at, at + w, i % n)); at += w + .045
        for a, b, k in bands: out[~off & (s > a) & (s < b)] = k
        return out
    if kind == "slash":             # one broad slash, leaning back, sill to shoulder, and a narrower one behind it
        c = .006; gx, gz = ((x + .5) / c).astype(int), (z / c).astype(int); flank = np.zeros((int(1.1 / c), int(.2 / c) + 2), bool)
        g = side & (gx >= 0) & (gx < flank.shape[0]) & (gz >= 0) & (gz < flank.shape[1]); flank[gx[g], gz[g]] = True          # the side seen square on: holes are wheels and intakes
        u, w = np.mgrid[:flank.shape[0], :flank.shape[1]] * c; t = u - .5 + 1.25 * w; at = lambda d: flank[(t - d > -.045) & (t - d < .13) & (w > .02) & (w < .17)].mean() - .5 * abs(d)
        d = max(np.arange(-.2, .2, .01), key=at); s = x + 1.25 * z - (d if at(d) > at(0) + .04 else 0)          # moved only for a clearly better place
        near = ~off & sh.outer & (y > .8 * W)                                                   # rolls over the shoulder and ends on a line along the car: following the flank's edge frayed it
        for a, b, k in ((.01, .13, 0), (-.045, -.015, min(1, n - 1))): out[near & (s > a) & (s < b) & (np.abs(x) < .4)] = k
        return out
    size, h = .062, .062 * np.sqrt(3) / 2; r = np.floor(z / h); f = z / h - r; u = x / size + .5 * (r % 2); c = np.floor(u); g = u - c          # a lattice of triangles
    up = np.abs(g - .5) < .5 * (1 - f); c2 = np.where(up, c, np.where(g < .5, c - .5, c + .5)); key = (r * 73856093 + np.round(c2 * 2) * 19349663).astype(np.int64)
    dice = (np.abs(key * 2654435761) % 1000003) / 1000003; back = np.clip((.30 - x) / .62, 0, 1)
    gap = np.where(up, np.minimum(.5 * (1 - f) - np.abs(g - .5), f * .5), np.minimum(.5 * f - np.abs(np.where(g < .5, g, 1 - g)), (1 - f) * .5)) > .035          # a thin joint between neighbours
    on = side & (sh.n[:, 1] > .6) & (x < .24) & gap & (dice < .12 + .6 * back); out[on] = (key[on] // 7 % n); return out


def camo(p, colours, angular=False):
    """(tones, index into them per body texel): the body colour, one between, the camouflage colour(s) and a darker one, in
    overlapping patches cut from smooth 3-D noise, so they cross panel joints and nothing stretches."""
    c = [np.array(A.rgb(x), float) for x in colours]; dark = c[-1].mean() < 60; mid = c[0] * .72 if dark else c[0] * .5 + c[1] * .5
    tones = [c[0], mid, *c[1:]] + ([] if dark else [c[-1] * .6])
    if len(c) > 2: tones = [c[0]] + sorted(c[1:], key=lambda t: -t.mean())                            # three or more named: those, and no others
    share = {3: (.34, .30), 4: (.34, .32, .2), 5: (.3, .3, .3, .2)}[len(tones)]
    p = p.astype(np.float32)
    if angular == "digital": p = np.round(p / .011) * .011                                            # little squares, each one tone
    elif angular: seeds = p[np.random.default_rng(3).choice(len(p), 2200)]; p = seeds[cKDTree(seeds).query(p, workers=2)[1]]          # straight-edged cells, each one tone
    else:                                                                                            # wavy edges
        w = np.stack([A.noise(p, (80, 80, 80), 90 + i)[0] for i in range(3)], 1); p = p + .006 * w
    out = np.zeros(len(p), int)
    for i, s in enumerate(share, 1): n = A.noise(p, (24, 38, 38), 40 + i)[0]; out[n > np.quantile(n[::50], 1 - s)] = i
    return [[int(x) for x in np.clip(t, 0, 255)] for t in tones], out


def draw(lb, pal, lines, items, X, islands, rest, log=print, clear=None):
    """Labels with the geometry in. A colour the rest of the brief does not mention is cleared first: any of it is klein's own try.
    clear: texels a net or a bolt stays off, the race numbers."""
    sh = H.Sheet(X, islands); val = lb[sh.ok].copy(); pal = np.asarray(pal, np.uint8); lines = np.asarray(lines, bool); T = A.T
    def index(name):
        nonlocal pal, lines
        d = np.linalg.norm(T.lab(pal[None])[0] - T.lab(np.array([[A.rgb(name)]], np.uint8))[0, 0], axis=1) + H.tinted(pal, A.rgb(name)); j = int(d.argmin())
        if d[j] > 45: pal = np.vstack([pal, A.rgb(name)]).astype(np.uint8); lines = np.append(lines, False); j = len(pal) - 1
        return j
    parts, body_words = H.named(rest); keep = {index(c) for c in re.findall(A._C, body_words, re.I)}          # red mirrors are no reason for klein's red endplates
    loose = {index(c) for c, _ in parts} - keep; out = lb.copy(); drawn = set()
    for it in sorted(items, key=lambda i: i["kind"] != "camo"):                                    # other graphics lie over the camouflage
        if it["kind"] == "camo":
            on = " , ".join(c for c in re.split(r",|;| and | with ", rest) if not re.search("|".join(H.PARTS.values()), c, re.I)); names = [c.lower() for c in re.findall(A._C, on, re.I)]
            body = names[0] if names else it["colours"][0]; stay = {index(c) for c in names[1:]} - {index(body)}          # a part's colour is put back after
            unseen = (islands > 0) & ~sh.ok; tones, w = camo(np.vstack([sh.p, A.flat(unseen)]), [body] + [c for c in it["colours"] if c != body] if len({body, *it["colours"]}) > 1 else [body, "dark " + body], it.get("angular")); m = (val >= 0) & ~np.isin(val, list(stay))
            at = len(pal); pal = np.vstack([pal, tones]).astype(np.uint8); lines = np.append(lines, [False] * len(tones)); val[m] = at + w[:len(val)][m]
            free = unseen & (out >= 0) & ~np.isin(out, list(stay)); out[free] = at + w[len(val):][free[unseen]]; drawn |= set(range(at, at + len(tones))); log(f"camo: {len(tones)} tones, {m.mean():.0%} of the body"); continue
        ks = [index(c) for c in it["colours"]]
        base = ks[0] if it["kind"] == "split" else int(np.bincount(val[(val >= 0) & ~np.isin(val, [k for k in ks if k not in keep])]).argmax())
        for k in [*ks, *loose]:
            if k not in keep and k != base: val[val == k] = base; out[out == k] = base
        w = where(it["kind"], sh, len(ks), it); m = w >= 0
        if it["kind"] == "split": m &= np.isin(val, ks + [base])                                 # other named colours stay on top
        if clear is not None and it["kind"] in ("veins", "honeycomb", "lightning", "lines"): m &= ~clear[sh.ok]
        val[m] = np.asarray(ks)[w[m]]; log(f"{it['kind']}: {' and '.join(it['colours'])}, {m.mean():.0%} of the body")
        if it["kind"] in ("triangles", "slash", "tiger", "veins", "honeycomb", "lightning", "lines", "flames") or it["kind"] == "split" and len(ks) > 2: drawn |= set(ks)          # long bands are better smoothed over the panel joints, small shapes would melt
    out[sh.ok] = val
    if drawn:          # texels no camera saw take the shape beside them on their panel: body-coloured specks in a flame's solid front
        d, j = ndi.distance_transform_edt(~sh.ok, return_indices=True); near = (d > 0) & (d < 40) & (islands > 0) & (islands[j[0], j[1]] == islands); near[near] = np.isin(out[j[0][near], j[1][near]], sorted(drawn)); out[near] = out[j[0][near], j[1][near]]
    return out, pal, lines, sorted(drawn)
