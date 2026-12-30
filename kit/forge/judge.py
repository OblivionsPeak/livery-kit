"""What the user turned liveries down for, measured on the paint: a race number nobody can read, artwork lost against its background, bare rear sides.
Used to pick a layout with the real artwork in place, and on the finished paint to decide whether it needs its one revision."""
import json, re
from functools import lru_cache
import cv2, numpy as np
from . import transfer as T, views as V

FILE = "numbers.npz"; EVERY = 2          # every second texel is plenty
EVEN = 12          # grey levels across a number place with nothing in it
NUMBER, ART, BARE, DARK, SMALL = .35, .5, .055, .65, .0065          # below: a fault. Set on the liveries judged in the sim up to 2026-12-23


def save(psd, local, log=print):
    """The template's own number locations -> one label per box. The sim draws the number there, light grey or white."""
    ls = [l for l in psd.descendants() if l.kind == "pixel" and re.search(r"\bnumbers?\b", l.name, re.I)]
    if not ls: return 0
    a = np.zeros((psd.size[1], psd.size[0]), np.uint8); im = np.asarray(ls[0].topil().convert("RGBA"))[..., 3]; y, x = max(ls[0].top, 0), max(ls[0].left, 0)
    im = im[y - ls[0].top:, x - ls[0].left:][:a.shape[0] - y, :a.shape[1] - x]; a[y:y + im.shape[0], x:x + im.shape[1]] = im > 20
    n, c, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))); np.savez_compressed(local / FILE, boxes=c.astype(np.uint8)); log(f"  race numbers: {n - 1} places"); return n - 1


def boxes(car, islands, X):
    """[mask] per race number on the bodywork (the pit board has one too). car.json "number_shift" moves one the template has in the wrong place."""
    f = V.R / f"cars/{car}/local" / FILE
    if not f.is_file(): return []
    c = np.load(f)["boxes"]; shift = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("number_shift", {}); ok = np.isfinite(X[..., 0]) & (islands > 0); out = []
    for i in range(1, c.max() + 1):
        dx, dy = shift.get(str(i), (0, 0)); m = np.roll(c == i, (dy, dx), (0, 1))
        if (m & ok).sum() > .5 * m.sum() > 150: out.append(m)
    return [m for m in out if not empty(m, seen(car))]


def dark(car):
    """Does this car wear its number in black? The Caterham does."""
    return json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("number_dark", False)


@lru_cache(4)
def seen(car):
    """[(screen y, screen x, texel y, texel x, picture)] per calibrated view: the grey car with the number the sim drew on it."""
    from .sweep import all_views
    out = []
    for v in (all_views(car).values() if (V.R / f"cars/{car}/local/views/views.json").is_file() else ()): ys, xs = np.nonzero(v["mask"]); out.append((ys, xs, *V.texel_index(v, ys, xs), v["grey"].mean(-1)))
    return out


def spread(m, views):
    """Grey levels across a number place in the view that shows it best, None if none does. Digits are no paint to a view, so the whole patch round its paint is read."""
    best, out = 400, None
    for ys, xs, ty, tx, g in views:
        k = m[ty, tx]
        if k.sum() <= best: continue
        best = k.sum(); a = np.zeros(g.shape, np.uint8); cv2.fillConvexPoly(a, cv2.convexHull(np.stack([xs[k], ys[k]], 1).astype(np.int32)), 1); out = float(np.ptp(np.percentile(g[a > 0], (4, 96))))
    return out


def empty(m, views):
    """A number place in the template that the sim leaves blank (the Temerario's nose). A long strip is the driver's name, which screenshots don't show."""
    ys, xs = np.nonzero(m); s = None if max(np.ptp(ys), np.ptp(xs)) > 2 * min(np.ptp(ys), np.ptp(xs)) else spread(m, views); return s is not None and s < EVEN


@lru_cache(4)
def places(car):
    """Where to look on this car: number boxes, the sides as the calibrated views show them (one texel per screen pixel), and what can be seen at all."""
    from .feature import visible
    from .space import xyz
    from .sweep import all_views
    isl = np.load(V.R / f"cars/{car}/islands.npz")["islands"]; X = xyz(car, isl, lambda *a: None); see = visible(car, isl) & np.isfinite(X[..., 0]) & (isl > 0); y = np.abs(X[..., 1]); wide = .6 * np.percentile(y[see], 98); s = np.s_[::EVERY, ::EVERY]
    at = [V.texel_index(w, *np.nonzero(w["mask"])) for w in all_views(car).values()]; ty, tx = np.concatenate([a[0] for a in at]), np.concatenate([a[1] for a in at]); k = see[ty, tx] & (y[ty, tx] > wide); ty, tx = ty[k][::3], tx[k][::3]; r = X[ty, tx, 0] < -.05          # by texels, hidden inner walls made a plain gold side look busy
    return {"dark": dark(car), "X": X[s], "numbers": [(m[s], float(np.median(X[..., 0][m & np.isfinite(X[..., 0])]))) for m in boxes(car, isl, X)], "see": see[s], "rear": (ty[r] // EVERY, tx[r] // EVERY), "side": (ty // EVERY, tx // EVERY)}


def busy(L, at, off):
    """0..1: how much a region (minus what is off) differs from its own main colour. Navy on blue is next to nothing, white on red a lot."""
    q = L[at][off[at] == 0]
    if not len(q): return 0.
    u, i, n = np.unique(np.round(q / 12).astype(int), axis=0, return_inverse=True, return_counts=True); main = np.median(q[i.ravel() == n.argmax()], 0)          # its own colour, not the rounded one
    return float(np.clip(np.linalg.norm(q - main, axis=1) / 50, 0, 1).mean())


def measure(car, rgb, figure=None, whole=False, marks=(), dark=False):
    """{number, art, rear, side: 0..1, faults: [..]}. marks: logos.placed(), judged too (dark: logos.survey). rgb: the paint with everything on it; figure: the artwork's own RGBA sheet;
    whole: it is a creature of thin limbs, which nearly all in black is a scribble (hornet, 2026-12-24). A black head still reads."""
    G = places(car); s = np.s_[::EVERY, ::EVERY]; L = T.lab(np.ascontiguousarray(rgb[s])); al = np.zeros(L.shape[:2], np.uint8) if figure is None else (figure[s][..., 3] > 100).astype(np.uint8); k = np.ones((3, 3), np.uint8)
    num = [(float(((L[m][:, 0] > 40 if G.get("dark") else L[m][:, 0] < 70) & (al[m] == 0)).mean()), x) for m, x in G["numbers"]]; main = [v for v, x in num if x > -.3] or [1.]          # the small one on a GT3's tail hardly counts
    out = {"number": min(main), "rear": busy(L, G["rear"], cv2.dilate(al, np.ones((13, 13), np.uint8))), "side": busy(L, G["side"], al), "art": None}
    if al.any():
        ring = (cv2.dilate(al, k, iterations=8) > 0) & (cv2.dilate(al, k, iterations=4) == 0) & G["see"]; own = (al > 0) & G["see"]          # past the outline round it
        if ring.any() and own.any(): out["art"] = float((np.linalg.norm(L[own][::3] - np.median(L[ring], 0), axis=1) > 25).mean())
    out["faults"] = [w for w, bad in (("number hard to read", out["number"] < NUMBER), ("artwork lost against its background", out["art"] is not None and out["art"] < ART), ("bare rear sides", out["rear"] < BARE)) if bad]
    if al.any():          # length by height, in car lengths
        p = G["X"][(al > 0) & G["see"] & (G["X"][..., 1] > 0)]; out["size"] = float(np.prod(np.ptp(np.percentile(p[:, ::2], (1, 99), axis=0), axis=0))) if len(p) else 0.
        if out["size"] < SMALL: out["faults"].append("artwork too small")
    if whole and al.any() and (L[al > 0][:, 0] < 22).mean() > DARK: out["faults"].append("drawing too dark to read")
    if marks:
        from . import logos
        out["logos"], out["hard"] = logos.survey(rgb, marks, dark)
        if out["hard"]: out["faults"].append("logos hard to read")
    return out


def grade(m):
    """One number to rank by: each fault costs more than any looks can make up."""
    return min(m["number"], .9) + min(m["rear"], .3) / .3 * .5 + (0 if m["art"] is None else min(m["art"], .85)) - 2 * (1 - m.get("logos", 1)) - len(m["faults"])
