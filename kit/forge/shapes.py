"""Tidy klein's shapes. The body is unwrapped onto one flat sheet (x along the car, v around it from sill over the roof to
the other sill), where a slash is one shape however many panels it crosses. There ragged edges become straight ones,
loose blobs go, and art on one side of a symmetric design is put on both. Then parts the brief names are painted."""
import re
import numpy as np, cv2
from scipy import ndimage as ndi
from . import art as A, transfer as T

RES = .0007                                                       # car lengths per sheet pixel, about a texel
CAMO = re.compile(r"camo\w*|splatter|marbl\w*|flames?|organic|brush ?strokes?|grunge|leopard|tiger|zebra|scales?|geometric|triangles?|chevrons?", re.I)
CURVY = re.compile(r"swoosh\w*|swirl\w*|curv\w*|wav(?:e|es|y)|flowing", re.I)
PARTS = {"mirrors": r"(?:wing |door |side )?mirrors?", "endplates": r"(?:rear )?(?:wing )?end ?plates?", "sills": r"(?:lower |side )*(?:sills?|skirts?|rockers?)",
         "nose tip": r"nose tip|tip of the nose", "roof": r"roof", "wing": r"rear wing",
         "fenders": r"(?:front |rear )?(?:cycle |wheel )?(?:wings|fenders|mudguards|arches)"}


def facing(X, islands, edge=5):
    """A.normals, with the texels along a panel's edge facing as the panel does just inside: there the difference to the next
    panel reads as any direction, and a rule for surfaces facing sideways left a body-coloured strip at every joint."""
    n = A.normals(X); f = islands.astype(np.float32); k = np.ones((edge, edge), np.uint8)
    inner = (islands > 0) & (cv2.erode(f, k) == f) & (cv2.dilate(f, k) == f) & np.any(n, -1); rim = (islands > 0) & ~inner
    if not inner.any(): return n
    iy, ix = ndi.distance_transform_edt(~inner, return_distances=False, return_indices=True)[:, rim]; same = islands[iy, ix] == islands[rim]
    n[rim] = np.where(same[:, None], n[iy, ix], n[rim]); return n


class Sheet:
    """Body texels and where they land on the unwrapped sheet."""
    def __init__(self, X, islands):
        self.ok = np.isfinite(X[..., 0]) & (islands > 0); p = X[self.ok]; self.p = p; self.n = np.abs(facing(X, np.where(self.ok, islands, 0))[self.ok]); self.isl = islands[self.ok]
        W, top = np.percentile(np.abs(p[:, 1]), 98), np.percentile(p[:, 2], 90); z0 = np.percentile(p[:, 2], 1); H = top - z0
        ay, az = np.abs(p[:, 1]) / W, np.maximum(p[:, 2] - z0, 0) / H; r = np.maximum(np.maximum(ay, az), 1e-3)
        v = np.where(az >= ay, W * ay / r, W + H * (1 - az / r))                       # 0 on the centre line, W + H at the sill
        self.x0, self.half = np.percentile(p[:, 0], 99.8), W + H; self.c = int(self.half / RES) + 2
        self.shape = (2 * self.c + 1, int((self.x0 - np.percentile(p[:, 0], .2)) / RES) + 2)
        self.iy = np.clip(self.c + np.round(np.sign(p[:, 1]) * v / RES).astype(int), 0, self.shape[0] - 1)
        self.ix = np.clip(np.round((self.x0 - p[:, 0]) / RES).astype(int), 0, self.shape[1] - 1)
        # the fin stands on the centre line and folds onto it: not on the sheet. Inner walls lie under the outer skin
        self.fin = (np.abs(p[:, 1]) < .025) & (self.n[:, 1] > .6)
        far = np.zeros(self.shape, np.float32); np.maximum.at(far, (self.iy[~self.fin], self.ix[~self.fin]), r[~self.fin].astype(np.float32))
        self.outer = ~self.fin & (r > cv2.dilate(far, np.ones((9, 9)))[self.iy, self.ix] - .08)

    def lay(self, val, K):
        """Colour per sheet pixel (the most common of the outer skin's texels there), gaps filled from beside them; and where paint is."""
        o = self.outer & (val >= 0); vt = np.stack([cv2.GaussianBlur(np.bincount(self.iy[o & (val == k)] * self.shape[1] + self.ix[o & (val == k)], None,
                                                    self.shape[0] * self.shape[1]).reshape(self.shape).astype(np.float32), (0, 0), 1.5) for k in range(K)])
        seen = vt.sum(0) > .05; ix = ndi.distance_transform_edt(~seen, return_distances=False, return_indices=True)
        return vt.argmax(0)[ix[0], ix[1]], seen


def part(sheet, name):
    """Texels (of the sheet's body texels) that make up a named part."""
    p, n = sheet.p, sheet.n; y = np.abs(p[:, 1]); W = np.percentile(y, 98); rear = np.percentile(p[:, 0], 1); front = sheet.x0; top = np.percentile(p[:, 2], 99.5)          # heights go by the car's own: a prototype is lower than a GT3
    if name == "sills": return (p[:, 2] < np.percentile(p[:, 2], 1) + .035) & (n[:, 1] > .3) & (y > .7 * W) & (p[:, 0] > rear + .2) & (p[:, 0] < front - .2)
    if name == "nose tip": return (p[:, 0] > front - .075) & (y < .3 * W)
    if name == "roof": return (y < .45 * W) & (n[:, 2] > .6) & (p[:, 2] > np.percentile(p[:, 2], 85)) & (np.abs(p[:, 0]) < .2)
    if name == "fenders":          # a Caterham's, that stand clear of a narrow body
        out = np.zeros(len(p), bool)
        for i in np.unique(sheet.isl):
            m = sheet.isl == i; q = p[m]
            if np.percentile(y[m], 5) > .5 * W and np.median(y[m]) > .7 * W and np.ptp(np.percentile(q[:, 0], (3, 97))) < .32 and np.ptp(np.percentile(y[m], (3, 97))) > .2 * W: out[m] = True
        return out if (y[~out] < .76 * W).mean() > .9 else np.zeros(len(p), bool)
    out = np.zeros(len(p), bool); order = np.argsort(sheet.isl, kind="stable"); ids, st = np.unique(sheet.isl[order], return_index=True)
    for i, idx in zip(ids, np.split(order, st[1:])):
        q = p[idx]; m = np.median(q, 0); e = np.percentile(q, 95, 0) - np.percentile(q, 5, 0); ny, nz = np.median(n[idx][:, 1]), np.median(n[idx][:, 2])
        if name == "mirrors" and .12 < m[0] < .34 and abs(m[1]) > .72 * W and m[2] > .52 * top and (e < (.1, .1, .1)).all(): out[idx] = True
        if name == "endplates":                        # upright, at the very back and outside: often one panel with the rear corner
            up = (q[:, 0] < rear + .1) & (np.abs(q[:, 1]) > .66 * W) & (q[:, 2] > .62 * top); up2 = up & (n[idx][:, 2] < .5)          # not the wing itself, which lies flat
            if up2.sum() > max(1000, .5 * up.sum()) and np.percentile(q[up2][:, 2], 95) > .85 * top and np.ptp(np.percentile(q[:, 1], (3, 97))) < W: out[idx] = up          # a panel from side to side is the wing
        if name == "wing" and m[0] < rear + .14 and abs(m[1]) < .6 * W and nz > .5 and m[2] > .35 * top and e[1] > 1.2 * W and e[0] < .16: out[idx] = True
    return out


def named(brief):
    """[(colour name, part)] from "orange mirrors and wing endplates, black lower sills", and the brief without them."""
    any_part = "|".join(PARTS.values()); hits = []; rest = brief
    for m in re.finditer(rf"\b{A._C} (?:\w+ )?((?:{any_part})(?:(?:,| and|, and) (?:{any_part}))*)\b", brief, re.I):
        for name, w in PARTS.items():
            if re.search(rf"\b(?:{w})\b", m[2], re.I): hits.append((m[1].lower(), name))
        rest = rest.replace(m[0], " ")
    return hits, rest


def straight(M, eps, curvy=False):
    """A shape's outline without its raggedness: straight runs and corners, or a smooth curve."""
    if curvy: return cv2.GaussianBlur(M.astype(np.float32), (0, 0), .012 / RES) > .5
    out = np.zeros(M.shape, np.uint8); cs, h = cv2.findContours(M.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    for c, hh in zip(cs, h[0] if h is not None else []):
        if cv2.contourArea(c) < ((.05 if hh[3] >= 0 else .02) / RES) ** 2: continue                    # small holes close up
        q = cv2.approxPolyDP(c, eps / RES, True)
        if len(q) > 2: cv2.fillPoly(out, [q], 0 if hh[3] >= 0 else 1)
    return out > 0


def snap(lb, pal, lines, brief, items=(), share=None, log=print):
    """Shades of one named colour become that one colour: klein shades a purple into four, each of which would be tidied
    into patches of its own. A fade's far colour goes too, as the fade itself brings it. share: how much of klein's pictures each shade fills, the most seen one wins. Colours nobody named stay."""
    names = [c.lower() for c in dict.fromkeys(re.findall(A._C, brief, re.I))]
    if not names: return lb, pal, lines
    lab = lambda c: T.lab(np.asarray(c, np.uint8).reshape(1, -1, 3))[0]; P, N = lab(pal), lab([A.rgb(c) for c in names]); size = np.bincount(lb[lb >= 0], minlength=len(pal)) if share is None else np.asarray(share); groups = {}
    far = {i["to"].lower(): (i.get("on") or names[0]).lower() for i in items if i["kind"] == "fade"}
    for k, p in enumerate(P):
        cp, cn = np.hypot(*p[1:]), np.hypot(N[:, 1], N[:, 2])
        if cp > 25:                                                                                      # a real colour: by hue
            dh = np.abs((np.degrees(np.arctan2(p[2], p[1]) - np.arctan2(N[:, 2], N[:, 1])) + 180) % 360 - 180); d = np.where(cn > 12, dh + .15 * np.abs(N[:, 0] - p[0]), 999); limit = 42
        else: d = np.where(cn <= 14, np.abs(N[:, 0] - p[0]), 999); limit = 38                             # black, grey, white: by lightness
        j = int(d.argmin())
        if d[j] < limit: groups.setdefault(far.get(names[j], names[j]), []).append(k)
    to = np.arange(len(pal))
    for name, ks in groups.items():
        near = [k for k in ks if np.linalg.norm(P[k] - lab(A.rgb(name))[0]) < 60] or ks; to[ks] = max(near, key=lambda k: size[k])
    pal = np.array(pal)
    for name, ks in groups.items():         # klein's "sand" is mustard and its "dark red" bright: far from the name, the name wins
        k = to[ks[0]]; off = np.linalg.norm(P[k] - lab(A.rgb(name))[0])
        bright = re.search(r"dark|deep", name) and P[k][0] > lab(A.rgb(name))[0][0] + 4          # asked for dark, came out lighter
        if off > 18 or bright: pal[k] = A.rgb(name); log(f"{name}: klein's shade was off by {off:.0f}, now the named colour")
    if (to == np.arange(len(pal))).all(): return lb, pal, lines
    keep = np.unique(to); new = np.searchsorted(keep, to); log(f"palette: {len(pal)} shades are {len(keep)} colours")
    return np.where(lb >= 0, new[np.maximum(lb, 0)], lb), np.asarray(pal)[keep], np.asarray(lines, bool)[keep]


def tinted(pal, c):
    """0, or 99 for the palette colours that can't stand in for c: a brown is no black, however dark, and black is no silver."""
    P, n = (T.lab(np.asarray(x, np.uint8).reshape(1, -1, 3))[0] for x in (pal, c)); chroma = np.hypot(P[:, 1], P[:, 2])
    return 99. * ((chroma > 12) | (np.abs(P[:, 0] - n[0, 0]) > 30)) if np.hypot(*n[0, 1:]) < 8 else np.zeros(len(P))


def paint_parts(lb, pal, lines, X, islands, brief, log=print, sh=None):
    """The parts the brief gives a colour of their own, every face of them."""
    hits, _ = named(brief)
    if not hits: return lb, pal, lines
    sh = sh or Sheet(X, islands); lb = lb.copy()
    for c, name in hits:
        m = part(sh, name)
        if name == "fenders" and not m.any(): m = part(sh, "wing")          # "white wings" on a car whose fenders are bodywork
        if not m.any(): log(f"{name}: not found on this car"); continue
        d = np.sqrt((((T.lab(np.asarray(pal, np.uint8)[None])[0] - T.lab(np.array([[A.rgb(c)]], np.uint8))[0, 0]) * T.W) ** 2).sum(-1)) + tinted(pal, A.rgb(c)); j = int(d.argmin())
        if d[j] > 38: pal = np.vstack([pal, A.rgb(c)]).astype(np.uint8); lines = np.append(lines, False); j = len(pal) - 1
        M = np.zeros(lb.shape, bool); M[sh.ok] = m
        if name in ("mirrors", "endplates"): M |= faces(M, X, islands)
        lb[M & (lb >= 0)] = j; log(f"{name}: {c}")
    return lb, pal, lines


def faces(M, X, islands):
    """Panels no camera placed on the car that are the same cut-out as a whole panel of the part: its other faces."""
    size = np.bincount(islands.ravel()); inside = np.bincount(islands[M], minlength=len(size)); lost = np.bincount(islands[np.isfinite(X[..., 0])], minlength=len(size)) < .1 * size
    box = ndi.find_objects(islands.astype(int)); dim = lambda i: np.array(sorted((s.stop - s.start) for s in box[i - 1])); out = np.zeros(M.shape, bool)
    whole = [i for i in np.nonzero(inside > .8 * size)[0] if i > 0 and size[i] > 1500]
    for i in np.nonzero(lost & (size > 1500))[0]:
        if i > 0 and any(abs(size[i] - size[w]) < .012 * size[w] and (np.abs(dim(i) - dim(w)) <= 3).all() for w in whole): out |= islands == i
    return out


def clean(lb, pal, lines, X, islands, brief, log=print):
    """Returns (labels, palette, lines); the palette grows if the brief names a part's colour klein never used."""
    sh = Sheet(X, islands); val = lb[sh.ok].copy(); base = int(np.bincount(lb[lb >= 0]).argmax()); K = len(pal); lines = np.asarray(lines, bool)
    hits, rest = named(brief); P = lambda: T.lab(np.asarray(pal, np.uint8)[None])[0]
    near = lambda c: np.sqrt((((P() - T.lab(np.array([[A.rgb(c)]], np.uint8))[0, 0]) * T.W) ** 2).sum(-1))
    names = lambda s: {int(near(c).argmin()) for c in re.findall(A._C, s, re.I) if near(c).min() < 38}          # a fade's far colour is not in the palette: turquoise is no white
    # colours of a deliberately loose pattern keep klein's edges
    loose = set().union(*[names(c) for c in re.split(r",|;| and one | with (?:a|an|one) ", rest) if CAMO.search(c)] or [set()])
    if CAMO.search(rest) and not loose - {base}: loose = set(range(K))
    parts = {n: part(sh, n) for n in ("mirrors", "endplates")}; free = ~sh.fin & ~np.any(list(parts.values()), 0)
    only = ({int(near(c).argmin()) for c, _ in hits} - names(rest)) - {base} - loose                  # colour asked for on parts only
    img, seen = sh.lay(np.where(free, val, -1), K); body = cv2.erode(seen.astype(np.uint8), np.ones((3, 3))) > 0; total = body.sum(); stay = np.zeros(sh.shape, bool)
    new = np.full(sh.shape, base); k3 = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r / RES) + 1,) * 2); drawn = []
    for k in range(K):
        if k == base or lines[k] or k in only: continue
        if k in loose:                       # a pattern keeps its edges, but a fleck far from the rest of it goes
            cc, n = ndi.label(img == k); a = np.bincount(cc.ravel(), body.ravel(), n + 1)[1:]; big = np.isin(cc, np.nonzero(a > .002 * total)[0] + 1)
            d = ndi.distance_transform_edt(~big) if big.any() else np.zeros(sh.shape); close = np.bincount(cc[(d < .05 / RES) & (cc > 0)], minlength=n + 1) > 0
            stay |= (big | close[cc]) & (cc > 0); continue
        M = cv2.morphologyEx(cv2.morphologyEx((img == k).astype(np.uint8), cv2.MORPH_CLOSE, k3(.012)), cv2.MORPH_OPEN, k3(.007))
        cc, n = ndi.label(M); both = M[::-1] > 0; keep = np.zeros(M.shape, bool); biggest = max((ndi.sum(body, cc, i) for i in range(1, n + 1)), default=0)
        for i, sl in enumerate(ndi.find_objects(cc), 1):
            c = cc[sl] == i; a = (c & body[sl]).sum(); full = cc == i; pts = np.argwhere(full); w, l = sorted(cv2.minAreaRect(pts[:, ::-1].astype(np.float32))[1])
            loner = a < .02 * total and a < .3 * biggest and l < 3.5 * max(w, 1)
            if loner: continue
            if not full[sh.c - 5:sh.c + 6].any() and (full & both).sum() < .5 * full.sum(): full = full | full[::-1]      # off centre and on one side only
            elif not full[sh.c - 5:sh.c + 6].any():                                                      # on both: exactly alike
                pair = full | (np.isin(cc, np.unique(cc[full[::-1] & (cc > 0)]))); b = cv2.GaussianBlur(pair.astype(np.float32), (0, 0), 6); full = b + b[::-1] > 1
            else:                                                                                        # over the centre line: the fuller half, mirrored; a small one-sided blot goes
                up, dn = (full[:sh.c] & body[:sh.c]).sum(), (full[sh.c + 1:] & body[sh.c + 1:]).sum()
                if min(up, dn) < .25 * max(up, dn) and a < .03 * total: continue
                full = full.copy(); full[sh.c + 1:] = full[:sh.c][::-1] if up >= dn else full[sh.c + 1:]; full[:sh.c] = full[sh.c + 1:][::-1]
            keep |= full
        S = straight(keep, .016, bool(CURVY.search(brief)))
        if (S & keep & body).sum() < .72 * max(((S | keep) & body).sum(), 1): S = keep                    # too much character lost
        drawn.append(((S & body).sum(), k, S))
    for _, k, S in sorted(drawn, key=lambda d: -d[0]): new[S] = k
    at = new[sh.iy, sh.ix]; edit = free & ~stay[sh.iy, sh.ix] & (val >= 0) & (~lines[np.maximum(val, 0)] | np.isin(val, list(only))); moved = (edit & (val != at) & sh.outer).sum() / max(sh.outer.sum(), 1)
    val[edit] = at[edit]; val[sh.fin & np.isin(val, list(only))] = base                             # the fin is not on the sheet
    wing = part(sh, "wing")                                                                         # one panel over the centre line: half painted reads as a mistake
    for m in list(parts.values()) + ([wing] if not (stay.any() or lines[np.maximum(val[wing], 0)].any()) else []):          # a part is one colour
        if m.any(): val[m] = np.bincount(np.maximum(val[m], 0)).argmax()
    out = lb.copy(); out[np.isin(out, list(only))] = base; out[sh.ok] = val; out, pal, lines = paint_parts(out, pal, lines, X, islands, brief, log, sh); log(f"shapes tidied, {moved:.0%} of the bodywork changed"); return out, pal, lines
