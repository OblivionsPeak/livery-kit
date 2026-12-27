"""Art layer: fades and textures inside a livery colour. klein paints that colour flat (it can't draw a smooth fade, and
hard-edged shapes are what transfers well); this fills it in car space (space.py), so the art runs on across panels."""
import re
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from . import transfer as T

NAMES = {"black": (15, 15, 15), "white": (245, 245, 245), "grey": (128, 128, 128), "gray": (128, 128, 128), "silver": (190, 190, 195),
         "red": (200, 20, 25), "orange": (240, 110, 10), "yellow": (245, 210, 20), "gold": (200, 160, 50), "green": (30, 150, 60),
         "lime": (140, 220, 30), "blue": (30, 90, 200), "navy": (10, 25, 90), "cyan": (0, 180, 220), "purple": (110, 40, 150),
         "magenta": (210, 20, 130), "pink": (235, 80, 160), "brown": (110, 70, 40), "teal": (20, 140, 140), "sand": (205, 185, 145), "charcoal": (56, 57, 60),
         "burgundy": (95, 10, 32), "maroon": (100, 15, 25), "crimson": (170, 15, 40), "scarlet": (215, 30, 20), "copper": (184, 100, 52), "bronze": (150, 105, 50), "brass": (190, 155, 70),
         "turquoise": (30, 190, 185), "aqua": (60, 205, 215), "mint": (150, 225, 185), "emerald": (0, 130, 80), "olive": (92, 96, 45), "khaki": (165, 150, 105), "tan": (196, 160, 115), "beige": (222, 205, 172),
         "cream": (242, 232, 205), "ivory": (243, 238, 220), "champagne": (225, 205, 165), "amber": (245, 165, 20), "mustard": (205, 160, 30), "coral": (245, 115, 90), "peach": (250, 185, 145), "salmon": (240, 135, 115),
         "violet": (125, 60, 190), "lavender": (180, 160, 220), "lilac": (195, 160, 210), "indigo": (55, 35, 130), "plum": (95, 30, 85), "cobalt": (10, 70, 170), "gunmetal": (72, 77, 84), "graphite": (62, 64, 68),
         "anthracite": (45, 48, 52), "slate": (90, 102, 115), "titanium": (140, 138, 135), "platinum": (215, 215, 212),
         "forest green": (24, 72, 40), "racing green": (0, 66, 40), "british racing green": (0, 66, 40), "hunter green": (35, 80, 50), "army green": (78, 86, 48), "olive green": (92, 96, 45), "emerald green": (0, 130, 80), "mint green": (150, 225, 185),
         "lime green": (140, 220, 30), "navy blue": (10, 25, 90), "midnight blue": (15, 22, 60), "electric blue": (0, 110, 255), "baby blue": (150, 200, 235), "ice blue": (185, 222, 240), "cobalt blue": (10, 70, 170),
         "blood red": (125, 8, 12), "cherry red": (175, 10, 35), "ruby red": (155, 12, 50), "rose gold": (205, 140, 125)}
TEXTURES = {"carbon": r"carbon(?:[ -]?fib(?:re|er))?(?: weave)?", "shards": r"shards?|facets?|faceted|low[ -]poly|polygons?|polygonal",
            "topo": r"topo(?:graphic(?:al)?)?(?: map)?(?: lines?)?|contour lines?", "streaks": r"speed[ -]?(?:lines?|streaks?)|streaks?"}
_C = r"((?:(?:dark|light|deep|burnt|bright|hot|neon|royal|sky|matte|metallic|satin|chrome|charcoal) )*(?:%s))" % "|".join(sorted(NAMES, key=len, reverse=True)) + r"\b"
_C = r"\b" + _C
FADE = [re.compile(p, re.I) for p in (rf"{_C} (?:body|bodywork|base|car|paint)(?: colou?r)? (?:that )?(?:fading|fades|blending|blends) (?:in)?to {_C}", rf"(?:fade|fading|gradient)s? from {_C} (?:in)?to {_C}", rf"{_C}[ -](?:in)?to[ -]{_C} (?:colou?r )?(?:fade|gradient)",
                                      rf"{_C} (?:that )?(?:fades|fading|fade) (?:in)?to {_C}")]


def plan(brief):
    """(brief for klein, [art]): fades and textures come out of the wording, the colour they belong to stays in it.
    art = {"kind": "fade" | a TEXTURES name, "on": colour name or None for the body, "to": colour name (fades)}."""
    items = []
    for f in FADE:
        def one(m): items.append({"kind": "fade", "on": m[1].lower(), "to": m[2].lower()}); return f"solid {m[1]}" + (" body" if re.search(r"body|base|car |paint", m[0], re.I) else "")
        brief = f.sub(one, brief)
    for kind, words in TEXTURES.items():
        m = re.search(rf"\b(?:with (?:an? )?)?(?:{words})\b(?: (?:pattern|texture|effect|finish|design))?s?", brief, re.I)
        if not m: continue
        # the colour next to the word: "black carbon fibre bonnet", else the last one named before it
        near = re.findall(_C, brief[:m.start()], re.I); it = {"kind": kind, "on": near[-1].lower() if near else None}; start = m.start()
        own = re.search(rf"(?:\bwith )?(?:thin |fine |subtle )?{_C} $", brief[:start], re.I)
        if kind in ("topo", "streaks") and own and len(near) > 1:        # "black body with gold contour lines": gold is the lines' colour
            it = {"kind": kind, "on": near[-2].lower(), "to": near[-1].lower()}; start = own.start()
        items.append(it); brief = re.sub(r"\s+([,.])", r"\1", re.sub(r"\s{2,}", " ", brief[:start] + brief[m.end():])).strip()
    return brief, items


def unknown(brief):
    """Words that stand where a colour belongs and mean nothing here: what they colour would quietly not be drawn."""
    said = re.findall(r"(\w+) (?:body|bodywork|mirrors)\b|(?:fad|blend)(?:ing|es|s)? (?:in)?to ((?:(?:dark|light|deep|bright) )*\w+(?: \w+)?)", brief, re.I); skip = {"and", "with", "the", "wing", "door", "side", "car", "whole", "matte", "metallic", "camouflage", "camo"}
    return [w for w in (a or b for a, b in said) if w.lower() not in skip and not re.search(_C, w, re.I)]


def rgb(name):
    name = name.lower(); key = "charcoal" if "charcoal" in name else max((k for k in NAMES if name == k or name.endswith(" " + k)), key=len); c = np.array(NAMES[key], float); name = name.replace(key, "")
    if re.search(r"dark|deep|burnt", name): c *= .72
    if "royal" in name: c *= (.9, .72, .88)
    if re.search(r"bright|neon", name): c = np.minimum(c * 1.06 * 255 / c.max(), 255)          # the sim shows paint darker than it is
    if re.search(r"light|sky", name): c = c + (255 - c) * .45
    return [int(x) for x in c]


def bare(words, brief):
    """The brief gives the body one colour and nothing else to look at: next to artwork that reads as plain (the user on
    the gold stag, 2026-12-23). Asking for plain, solid, clean or simple keeps it so."""
    from .shapes import named
    hits, rest = named(words); trim = all(part in ("mirrors", "endplates", "sills") for _, part in hits)          # a white roof is something to look at
    return trim and len({c.lower() for c in re.findall(_C, rest, re.I)}) < 2 and not re.search(r"\b(?:plain|solid|clean|simple|minimal)\b", brief, re.I)


def quiet(c):
    """A close shade of a body colour for lines that show without competing: lighter, or darker on a light or strong body."""
    x = cv2.cvtColor(np.float32([[c]]) / 255, cv2.COLOR_RGB2LAB); strong = np.hypot(*x[0, 0, 1:]) >= 45 and x[0, 0, 0] > 30; up = x[0, 0, 0] < 62 and not strong
    x[0, 0, 0] += 19 if up else -15; x[0, 0, 1:] *= .85 if strong else 1.6          # lighter, a strong red turns salmon or neon
    return [int(v) for v in (cv2.cvtColor(x, cv2.COLOR_LAB2RGB)[0, 0].clip(0, 1) * 255).round()]


def etched(c):
    """The same for lines on chrome: reflections run from dark to bright, so a close shade gets lost in them (the user on the chrome stag, 2026-12-23)."""
    x = cv2.cvtColor(np.float32([[c]]) / 255, cv2.COLOR_RGB2LAB); red = abs(np.degrees(np.arctan2(x[0, 0, 2], x[0, 0, 1])) - 10) < 45; x[0, 0, 0] += 55 if x[0, 0, 0] < 62 else -50; x[0, 0, 1:] *= .4 if red else 1.5          # a light red is pink
    return [int(v) for v in (cv2.cvtColor(x, cv2.COLOR_LAB2RGB)[0, 0].clip(0, 1) * 255).round()]


def settle(items, pal, base):
    """Names -> palette colours: {"colour": index, "kind": .., "to": [r, g, b]}."""
    P = T.lab(np.asarray(pal, np.uint8)[None])[0]; out = []
    near = lambda c: np.sqrt((((P - T.lab(np.array([[c]], np.uint8))[0, 0]) * T.W) ** 2).sum(-1))
    for it in items:
        k = int(near(rgb(it["on"])).argmin()) if it.get("on") else base; r = {"colour": k, "kind": it["kind"]}
        if it.get("to"):
            fin = re.match(r"(?:\w+ )*?(matte|metallic|satin|chrome)\b", it["to"]); r.update({"finish": fin[1]} if fin and it["kind"] != "fade" else {})
            d = near(rgb(it["to"])); d[k] = np.inf; j = int(d.argmin()); r["to"] = [int(x) for x in (pal[j] if d[j] < 30 else rgb(it["to"]))]
        out.append(r)
    return out


def noise(p, freq, seed, n=24):
    """Smooth 3-D noise as a sum of random waves, about -2..2, with its gradient."""
    g = np.random.default_rng(seed); k = g.normal(size=(n, 3)) * np.asarray(freq); ph = g.uniform(0, 2 * np.pi, n); a = p @ k.T.astype(np.float32) + ph.astype(np.float32)
    s = np.sqrt(2 / n); return np.cos(a).sum(1) * s, -(np.sin(a) @ k.astype(np.float32)) * s


def normals(X):
    """Surface direction at every texel, 0 where it can't be told (panel edges)."""
    a, b = np.gradient(X, axis=0), np.gradient(X, axis=1); n = np.cross(a, b); l = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = np.isfinite(l) & (l > 1e-12) & (np.abs(a).max(-1, keepdims=True) < .01) & (np.abs(b).max(-1, keepdims=True) < .01)
    return np.where(ok, n / np.where(ok, l, 1), 0).astype(np.float32)


def tone(kind, p, texel, nrm=0.0):
    """0..1 per point: how far it goes from the colour to its second tone."""
    if kind == "shards":
        g = np.random.default_rng(7); lo, hi = p.min(0) - .1, p.max(0) + .1; size = .075; n = int(np.prod((hi - lo) / size))
        c = g.uniform(lo, hi, (max(n, 8), 3)); t = g.choice([0, .25, .55, 1], len(c)); return t[cKDTree(c).query(p, workers=-1)[1]]
    if kind == "topo":
        v, g = noise(p, 11, 3); f = v * 3.5      # even width needs the slope along the bodywork, not through it
        s = np.linalg.norm(g - (g * nrm).sum(-1, keepdims=True) * nrm if np.ndim(nrm) else g, axis=1); return np.clip(1.5 - np.abs(f - np.round(f)) / np.maximum(s * 3.5, 1e-3) / .0011, 0, 1)
    if kind == "streaks":
        v, _ = noise(p, (2.2, 60, 60), 5, 40); return np.clip((v - .75) / .08, 0, 1)
    if kind == "carbon":                    # a few mm across: too fine for car space to matter
        y, x = texel // 5; return np.where((x + y) % 4 < 2, .25, .75) + ((texel[0] + texel[1]) % 5 - 2) * .06
    raise ValueError(f"unknown texture '{kind}'")


def shine(c, finish):
    """Paint colour for a finish: metal mirrors its surroundings and reads much darker in the sim, so it starts brighter.
    Dark metallics are meant dark and stay."""
    if finish == "chrome": return mirror(c)
    c = [int(x) for x in c]; return [round(x * 250 / max(c)) for x in c] if finish == "metallic" and max(c) >= 150 else c


def mirror(c):
    """A chrome shows about an eighth of its paint colour's light in the sim (forest green at 115 read 41, the stag Porsche, 2026-12-23), so a dark
    colour is lifted until it reads as itself. Black and dark grey stay."""
    c = [int(x) for x in c]; top = max(c); to = 250 if top >= 150 else 200 if top - min(c) > 25 else top
    return [round(x * to / max(top, 1)) for x in c]


def clear(it, k, lb, pal, gap=14):
    """0..1 per texel of colour k: a pattern stops short of a shape in the pattern's own colour, or its lines run into the
    shape and fray its edge."""
    if not it.get("to"): return np.ones(lb.shape, np.float32)
    lab = lambda c: T.lab(np.asarray(c, np.uint8).reshape(1, -1, 3))[0]; same = np.linalg.norm(lab(pal) - lab(it["to"]), axis=1) < 30; same[k] = False
    shape = (lb >= 0) & same[np.maximum(lb, 0)]
    return np.clip(ndi.distance_transform_edt(~shape) - gap, 0, 1).astype(np.float32) if shape.any() else np.ones(lb.shape, np.float32)


def layer(items, m, colour, p, texel, nrm=0.0, keep=None):
    """RGB of a colour's texels. m: texels that have a car position; the others take the middle of the fade / no texture."""
    L = np.repeat(T.lab(np.array([[colour]], np.uint8))[0], len(m), 0).astype(np.float32)
    for it in sorted(items, key=lambda i: i["kind"] != "fade"):
        if it["kind"] == "fade":
            x = p[:, 0]; hi, lo = np.percentile(x, (94, 6)); t = np.full(len(m), .5, np.float32); u = np.clip((hi - x) / max(hi - lo, 1e-3), 0, 1); t[m] = u * u * (3 - 2 * u)
            L = L + (T.lab(np.array([[it["to"]]], np.uint8))[0] - L) * t[:, None]
        else:
            t = np.zeros(len(m), np.float32); t[m] = tone(it["kind"], p, texel[:, m], nrm) * (1 if keep is None else keep[it["kind"]][tuple(texel[:, m])]); amount = {"carbon": 16, "shards": 20, "topo": 26, "streaks": 22}[it["kind"]]
            if it.get("to"): L = L + (T.lab(np.array([[shine(it["to"], it.get("finish"))]], np.uint8))[0] - L) * t[:, None]; continue
            L[:, 0] += np.where(L[:, 0] < 55, amount, -amount) * t
    return cv2.cvtColor(L[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0] * 255          # in floats: 8-bit Lab bands a fade


def flat(m, res=.0007):
    """Stand-in positions for texels no camera saw, at the body's own scale: a pattern goes on there instead of stopping."""
    ys, xs = np.nonzero(m); return np.stack([xs * res, np.full(len(xs), 2.), ys * res], -1).astype(np.float32)


def past(im, islands, wide=24):
    """A full-sheet picture run on into the strips between panels, each from the panel nearest to it. The sim blends a little of the strip into every
    joint, and there the colour under the artwork drew a cream line across a bull's snout (Dallara, 2026-12-26). Panels stay as they are."""
    d, j = ndi.distance_transform_edt(islands == 0, return_indices=True); m = (d > 0) & (d <= wide); out = im.copy(); out[m] = im[j[0][m], j[1][m]]; return out


def write(items, lb, pal, X, folder, sheen=None):
    """One full-sheet picture per colour that carries art -> {colour: file}. Only where that colour is, plus a rim, as the
    recipe clips it to the (smoothed) shape. sheen: a dict to fill with {finish: (N,N) 0..1} for lines with a finish of their own."""
    out = {}; nrm = normals(X); un = (lb >= 0) & np.isnan(X[..., 0])
    if un.any() and not any(i["kind"] == "fade" for i in items): X = X.copy(); X[un] = flat(un)
    for k in sorted({i["colour"] for i in items}):
        ys, xs = np.nonzero(lb >= 0); ok = np.isfinite(X[ys, xs, 0]); mine = lb[ys, xs] == k
        if not (ok & mine).any(): continue
        # the fade's ends come from this colour's own extent; the rim beyond it just clamps
        im = np.zeros(lb.shape + (4,), np.uint8); im[..., :3] = pal[k]
        near = ndi.binary_dilation(lb == k, iterations=12)[ys, xs]; ys, xs, ok = ys[near], xs[near], ok[near]
        keep = {i["kind"]: clear(i, k, lb, pal) for i in items if i["colour"] == k}
        im[ys, xs, :3] = np.clip(layer([i for i in items if i["colour"] == k], ok, pal[k], X[ys, xs][ok], np.stack([ys, xs]), nrm[ys, xs][ok], keep), 0, 255); im[ys, xs, 3] = 255
        for i in items:
            if sheen is not None and i["colour"] == k and i.get("finish"):
                t = tone(i["kind"], X[ys, xs][ok], np.stack([ys, xs])[:, ok], nrm[ys, xs][ok]) * (lb[ys, xs][ok] == k) * keep[i["kind"]][ys[ok], xs[ok]]; sheen.setdefault(i["finish"], np.zeros(lb.shape, np.float32))[ys[ok], xs[ok]] = t
        gap = im[..., 3] == 0; d, j = ndi.distance_transform_edt(gap, return_indices=True); gap &= (d < 24) & (lb < 0); im[gap] = im[j[0][gap], j[1][gap]]          # panel edges: the sim samples a little beyond them
        f = folder / f"forge_art_c{k}.png"; Image.fromarray(im).save(f); out[k] = f
    return out
