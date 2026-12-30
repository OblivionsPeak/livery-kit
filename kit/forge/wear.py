"""Worn paint: chips along panel edges and on faces the wind hits, scratches running along the car, road dust low and
rearward. One colour sheet over everything and one spec sheet (bare metal shines, dust dulls)."""
import re
import numpy as np, cv2
from scipy import ndimage as ndi
from . import art as A, themes

WANT = re.compile(r",?\s*(?:\b(?:with|and) )*(?:some )?(?P<bare>\b(?:bare|raw|exposed) (?:metal|steel)\b(?: (?:is )?(?:shining|showing|peeking|coming|poking|visible|gleaming)(?: through)?)|\bpatina\b)|,?\s*(?:\b(?:with|and) )*(?:an? )?(?:(?P<s>slightly|lightly|light|subtly|subtle|heavily|heavy|badly|very) )?\b(?:battle[- ]?worn|worn|weathered|battered|scratched|chipped|distressed)\b(?: and (?:worn|weathered|battered|scratched|chipped|distressed)\b)?(?: (?:paint(?:work)?|finish|look|effect|edges))?", re.I)
STEEL, SPEC = (158, 160, 163), (225, 95, 255)


def plan(brief):
    """(brief without the wear, 0 none .. 1 heavy)."""
    brief, amount = themes.plan(brief)[0], 0.0
    while m := WANT.search(brief):
        s = (m["s"] or "").lower(); amount = max(amount, .3 if s[:5] in ("sligh", "light", "subtl") else 1.0 if m["bare"] or s in ("heavily", "heavy", "badly", "very") else .6)
        brief = brief[:m.start()] + (", " if m[0].startswith(",") and brief[m.end():m.end() + 1] not in ("", ",", ".") else " ") + brief[m.end():]
        brief = re.sub(r"\s+([,.])", r"\1", re.sub(r"\s{2,}", " ", brief)).strip(" ,")
    return brief, amount


def speckle(shape, size, seed):
    """Even random field, about -2..2, with blobs `size` texels across."""
    f = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=shape).astype(np.float32), (0, 0), size); return f / f.std()


def sheets(X, islands, amount):
    """(RGBA colour sheet, RGBA spec sheet), the spec sheet holding only what the wear changes."""
    on = islands > 0; ok = on & np.isfinite(X[..., 0]); p = np.where(ok[..., None], X, 0); n = np.abs(A.normals(X)); S = islands.shape
    edge = np.zeros(S, bool); edge[1:] |= islands[1:] != islands[:-1]; edge[:, 1:] |= islands[:, 1:] != islands[:, :-1]; d = ndi.distance_transform_edt(~edge)
    x0, x1 = np.percentile(p[ok][:, 0], (1, 99)); z0, z1 = np.percentile(p[ok][:, 2], (1, 99)); low = np.clip(1 - (p[..., 2] - z0) / (z1 - z0) / .45, 0, 1) * ok; back = np.clip((x1 - p[..., 0]) / (x1 - x0), 0, 1) * ok
    f = .62 * speckle(S, 2.2, 1) + .55 * speckle(S, 6, 2) + .6 * speckle(S, 30, 3)
    press = 1.75 * np.exp(-d / 7) + .7 * n[..., 0] + .45 * low; level = 3.55 - 1.15 * amount
    chip = np.clip((f + press - level) / .12, 0, 1) * on; under = np.clip((f + press - level + .28) / .12, 0, 1) * on
    s = np.zeros(S, np.float32); q = p[ok]
    if len(q):
        v, _ = A.noise(q, (5, 900, 900), 11, 32); gate, _ = A.noise(q, 14, 12); s[ok] = np.clip((v - 2.35 + .3 * amount) / .12, 0, 1) * np.clip((gate - .5) / .4, 0, 1)
    dust = np.clip((low * (.35 + .65 * back) * 1.1 + .16 * speckle(S, 40, 4) * low), 0, 1) * .42 * amount * on
    metal = np.maximum(chip, s * .8 * min(1, amount * 1.3)); rim = under * (1 - metal) * .8          # primer shows between paint and metal
    out, al = np.zeros(S + (3,), np.float32), np.zeros(S, np.float32)
    for c, a in (((92, 80, 66), dust), ((48, 44, 42), rim), (STEEL, metal)):
        c = np.asarray(c, np.float32) + (speckle(S, 1.5, 5)[..., None] * 9 if c is STEEL else 0); k = a + al * (1 - a); out = (c * a[..., None] + out * (al * (1 - a))[..., None]) / np.maximum(k, 1e-4)[..., None]; al = k
    # spec: the dull film first, bare metal on top
    film = np.clip(dust * 1.6 + rim + .18 * amount * np.clip(speckle(S, 14, 6) * .5 + .5, 0, 1) * on, 0, 1); sa = metal + film * (1 - metal)
    sp = (np.array([0, 190, 255], np.float32) * (film * (1 - metal))[..., None] + np.array(SPEC, np.float32) * metal[..., None]) / np.maximum(sa, 1e-4)[..., None]
    pack = lambda c, a: np.dstack([c, a * 255]).clip(0, 255).astype(np.uint8)
    return pack(out, al), pack(sp, sa)
