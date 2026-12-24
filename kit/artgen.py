"""Art drawn in code (no AI). Every function returns an RGBA PIL image."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GOLD = (212, 175, 55); GOLD_D = (120, 92, 20); GOLD_L = (245, 222, 140)
SILVER = (192, 200, 208); SILVER_D = (96, 108, 122); SILVER_L = (236, 240, 244)
K = 4  # supersample


def vegvisir(size=900, colour=GOLD):
    n = size * K; im = Image.new("RGBA", (n, n), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = n / 2; R = n * 0.46; w = int(n * 0.016); col = tuple(colour) + (255,)
    def P(ang, r, off=0.0):
        a = math.radians(ang)
        return (c + r * math.sin(a) + off * math.cos(a), c - r * math.cos(a) + off * math.sin(a))
    def seg(ang, r0, o0, r1, o1):
        d.line([P(ang, r0, o0), P(ang, r1, o1)], fill=col, width=w)
        for r, o in ((r0, o0), (r1, o1)):
            x, y = P(ang, r, o); d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=col)
    def bar(ang, r, half): seg(ang, r, -half, r, half)
    def ring(ang, r, rad):
        x, y = P(ang, r); d.ellipse([x - rad, y - rad, x + rad, y + rad], outline=col, width=w)
    def fork(ang, r, spread, length):
        seg(ang, r, 0, r + length, -spread); seg(ang, r, 0, r + length, spread)
    def arc_cap(ang, r, rad, up=True):
        x, y = P(ang, r); rot = ang - 90
        st, en = (180, 360) if up else (0, 180)
        d.arc([x - rad, y - rad, x + rad, y + rad], st + rot, en + rot, fill=col, width=w)
    u = R / 10
    for i in range(8):
        a = i * 45
        seg(a, u * 1.1, 0, u * 9.2, 0)
        if i == 0:
            bar(a, u * 4, u * 1.2); bar(a, u * 5.2, u * 1.2); fork(a, u * 7.6, u * 1.7, u * 2.0); seg(a, u * 7.6, 0, u * 10, 0)
        elif i == 1:
            bar(a, u * 4.2, u * 1.3); arc_cap(a, u * 8.2, u * 1.5, True); bar(a, u * 6.0, u * 0.9)
        elif i == 2:
            bar(a, u * 3.6, u * 1.1); bar(a, u * 4.6, u * 1.1); bar(a, u * 5.6, u * 1.1); fork(a, u * 8.0, u * 1.5, u * 1.8)
        elif i == 3:
            ring(a, u * 5.0, u * 0.9); bar(a, u * 7.0, u * 1.4); bar(a, u * 9.2, u * 1.0)
        elif i == 4:
            bar(a, u * 4, u * 1.2); fork(a, u * 5.4, u * 1.4, -u * 1.4); fork(a, u * 8.0, u * 1.7, u * 2.0); seg(a, u * 8.0, 0, u * 10, 0)
        elif i == 5:
            bar(a, u * 4.4, u * 1.3); arc_cap(a, u * 7.4, u * 1.4, False); bar(a, u * 9.2, u * 1.2)
        elif i == 6:
            bar(a, u * 3.8, u * 1.1); bar(a, u * 5.0, u * 1.1); ring(a, u * 7.0, u * 0.9); bar(a, u * 9.2, u * 1.3)
        else:
            fork(a, u * 4.0, u * 1.3, u * 1.5); bar(a, u * 6.6, u * 1.3); fork(a, u * 8.2, u * 1.4, u * 1.6)
    d.ellipse([c - u * 1.2, c - u * 1.2, c + u * 1.2, c + u * 1.2], outline=col, width=w)
    return im.resize((size, size), Image.LANCZOS)


def knot_tile(period=160, height=96, repeats=4):
    """Two interlaced gold cords with dark keylines; tiles seamlessly in x."""
    wpx, hpx = period * repeats * K, height * K
    im = Image.new("RGBA", (wpx, hpx), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    A = hpx * 0.27; cy = hpx / 2; cord = hpx * 0.17; key = cord + 5 * K
    steps = 240 * repeats
    segs = []
    for s in range(steps):
        t0 = 2 * math.pi * s / (steps / repeats); t1 = 2 * math.pi * (s + 1) / (steps / repeats)
        x0 = wpx * s / steps; x1 = wpx * (s + 1) / steps
        for ph in (0.0, math.pi):
            segs.append((math.cos(t0 + ph), x0, cy + A * math.sin(t0 + ph), x1, cy + A * math.sin(t1 + ph)))
    segs.sort(key=lambda q: q[0])
    for z, x0, y0, x1, y1 in segs:
        d.line([(x0 - 2, y0), (x1 + 2, y1)], fill=(20, 16, 6, 255), width=int(key))
        d.line([(x0 - 2, y0), (x1 + 2, y1)], fill=GOLD + (255,), width=int(cord))
        d.line([(x0 - 2, y0 - cord * 0.22), (x1 + 2, y1 - cord * 0.22)], fill=GOLD_L + (255,), width=max(1, int(cord * 0.18)))
    for yb in (hpx * 0.045, hpx * 0.955):
        d.line([(0, yb), (wpx, yb)], fill=GOLD + (255,), width=int(hpx * 0.05))
    return im.resize((period * repeats, height), Image.LANCZOS)


def _feather(length, width, col, col_d, col_l):
    L, Wd = int(length * K), int(width * K)
    im = Image.new("RGBA", (L, Wd), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    prof = lambda t: (Wd / 2) * math.sin(math.pi * min(1, t * 1.15)) ** 0.6 * (1 - 0.25 * t)
    pts_top = [(L * t, Wd / 2 - prof(t)) for t in np.linspace(0, 1, 40)]
    pts_bot = [(L * t, Wd / 2 + prof(t)) for t in np.linspace(1, 0, 40)]
    d.polygon(pts_top + pts_bot, fill=col + (255,), outline=col_d + (255,))
    d.line(pts_top + pts_bot + [pts_top[0]], fill=col_d + (255,), width=3 * K)
    d.line([(0, Wd / 2), (L * 0.84, Wd / 2)], fill=col_d + (255,), width=2 * K)
    for t in np.linspace(0.12, 0.9, 11):
        x = L * t; hw = prof(t) * 0.8
        d.line([(x, Wd / 2), (x + L * 0.06, Wd / 2 - hw)], fill=col_l + (255,), width=K)
        d.line([(x, Wd / 2), (x + L * 0.06, Wd / 2 + hw)], fill=col_d + (200,), width=K)
    return im


def wing(w=1400, h=700):
    """Feathered wing. Root at the left, feathers sweep right and fan upward. Gold root, silver tips."""
    im = Image.new("RGBA", (w * K, h * K), (0, 0, 0, 0))
    root = (w * K * 0.06, h * K * 0.80)
    rows = [
        (11, (0.86, 0.50), 0.085, (2, 34), (SILVER, SILVER_D, SILVER_L)),
        (10, (0.62, 0.40), 0.075, (6, 38), (GOLD, GOLD_D, GOLD_L)),
        (8, (0.40, 0.26), 0.065, (10, 42), (GOLD_L, GOLD_D, (255, 244, 200))),
    ]
    for cnt, (l0, l1), wd, (a0, a1), cols in rows:
        for i in range(cnt):
            t = i / (cnt - 1)
            f = _feather(w * (l0 + (l1 - l0) * t), w * wd, *cols)
            pad = Image.new("RGBA", (f.width * 2, f.width * 2), (0, 0, 0, 0))
            pad.paste(f, (f.width, f.width - f.height // 2))
            pad = pad.rotate(a0 + (a1 - a0) * t, resample=Image.BICUBIC)
            rx = root[0] + w * K * 0.10 * t; ry = root[1] - h * K * 0.16 * t
            im.alpha_composite(pad, (int(rx - pad.width / 2), int(ry - pad.height / 2)))
    return im.resize((w, h), Image.LANCZOS)


def runes(text="ᚠᚢᚦᚨ", size=220, colour=GOLD):
    f = ImageFont.truetype(r"C:\Windows\Fonts\seguihis.ttf", size * 2)
    bb = f.getbbox(text); pad = 20; col = tuple(colour) + (255,)
    im = Image.new("RGBA", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), text, font=f, fill=col, stroke_width=3, stroke_fill=col)
    return im.resize((im.width // 2, im.height // 2), Image.LANCZOS)


def ribbon(w=300, h=82, field=(104, 44, 142), edge=(255, 255, 255), keyline=(197, 160, 89), edge_frac=0.085, border=4):
    """Service ribbon bar: coloured field, a stripe at each end, thin keyline. Defaults = Purple Heart."""
    k = 4
    im = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, w * k - 1, h * k - 1], radius=3 * k, fill=tuple(keyline) + (255,))
    b = border * k
    d.rectangle([b, b, w * k - 1 - b, h * k - 1 - b], fill=tuple(edge) + (255,))
    e = int(w * k * edge_frac)
    d.rectangle([b + e, b, w * k - 1 - b - e, h * k - 1 - b], fill=tuple(field) + (255,))
    return im


def lettering(lines, width=340, height=72, colour=GOLD, font=r"C:\Windows\Fonts\seguisb.ttf"):
    """lines = [[text, size, y, tracking], ...] centred in a width x height box."""
    k = 4; col = tuple(colour) + (255,)
    im = Image.new("RGBA", (width * k, height * k), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for txt, size, y, track in lines:
        f = ImageFont.truetype(font, size * k)
        wd = sum(d.textlength(c, font=f) for c in txt) + track * k * (len(txt) - 1)
        x = (im.width - wd) / 2
        for c in txt:
            d.text((x, y * k), c, font=f, fill=col); x += d.textlength(c, font=f) + track * k
    return im.resize((width, height), Image.LANCZOS)


CAMO = {   # colours listed most common first; weights are area shares
    "cadpat":   {"colours": [(92, 128, 46), (38, 62, 30), (132, 110, 72), (16, 18, 16)], "weights": [0.40, 0.30, 0.15, 0.15]},
    "marpat":   {"colours": [(84, 92, 56), (98, 76, 50), (164, 150, 112), (22, 22, 20)], "weights": [0.34, 0.30, 0.18, 0.18]},
    "ucp":      {"colours": [(146, 150, 138), (112, 120, 108), (186, 184, 166), (82, 88, 84)], "weights": [0.38, 0.27, 0.20, 0.15]},
    "desert":   {"colours": [(188, 164, 124), (150, 122, 86), (216, 200, 168), (104, 82, 60)], "weights": [0.40, 0.27, 0.20, 0.13]},
}


def digicam(w=1024, h=1024, cell=7, style="cadpat", colours=None, weights=None, seed=7):
    """Pixel ('digital') camouflage: blobs of square cells with a scatter of single cells at the edges."""
    import numpy as np
    from scipy import ndimage as ndi
    spec = CAMO.get(style, CAMO["cadpat"])
    colours = [tuple(c) for c in (colours or spec["colours"])]
    weights = list(weights or spec["weights"])[:len(colours)]
    gw, gh = -(-w // cell), -(-h // cell)
    rng = np.random.default_rng(seed)
    out = np.zeros((gh, gw), np.int32)
    cuts = np.cumsum(weights) / sum(weights)
    # each colour after the first gets its own blob field, so shapes overlap like the real thing
    for i in range(1, len(colours)):
        f = ndi.gaussian_filter(rng.standard_normal((gh, gw)), (2.2, 5.0)) * 3.0 + ndi.gaussian_filter(rng.standard_normal((gh, gw)), 0.7)
        share = weights[i] / sum(weights)
        out[f > np.quantile(f, 1 - share)] = i
    im = Image.fromarray(np.array(colours, np.uint8)[out]).resize((gw * cell, gh * cell), Image.NEAREST).crop((0, 0, w, h))
    return im.convert("RGBA")


def shards(w=2048, h=2048, angle=-14, count=90, seed=3, spread=14, colours=None, weights=None, min_len=140, max_len=620, max_width=34):
    """Jagged streaks: long pointed slivers, all running roughly one way. angle is in degrees, y down."""
    import math, random
    rnd = random.Random(seed)
    colours = [tuple(c) for c in (colours or [(214, 236, 24), (150, 152, 156), (240, 240, 240)])]
    weights = weights or [0.62, 0.26, 0.12][:len(colours)]
    k = 2
    im = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for _ in range(count):
        a = math.radians(angle + rnd.uniform(-spread, spread))
        ux, uy = math.cos(a), math.sin(a); nx, ny = -uy, ux
        L = rnd.uniform(min_len, max_len); wd = rnd.uniform(5, max_width) * (0.5 + L / max_len)
        x0, y0 = rnd.uniform(-0.1 * w, w), rnd.uniform(0, h)
        pt = lambda t, o: ((x0 + ux * L * t + nx * wd * o) * k, (y0 + uy * L * t + ny * wd * o) * k)
        m = rnd.uniform(0.25, 0.5)
        poly = [pt(0, 0), pt(m, -0.5), pt(1, rnd.uniform(-0.6, -0.2)), pt(rnd.uniform(0.72, 0.86), 0.05), pt(rnd.uniform(0.9, 1.05), 0.55), pt(m + 0.1, 0.5)]
        d.polygon(poly, fill=rnd.choices(colours, weights)[0] + (255,))
    return im.resize((w, h), Image.LANCZOS)


def weave(w=2048, h=2048, cell=5, dark=(24, 25, 27), light=(52, 54, 57)):
    """Carbon fibre twill: 2x2 weave with a soft highlight along each tow."""
    k = 2; y, x = np.mgrid[0:h * k, 0:w * k]; c = cell * k
    warp = ((x // c + y // c) % 4) < 2
    t = np.where(warp, (y % (c * 2)) / (c * 2), (x % (c * 2)) / (c * 2)); sheen = np.sin(np.pi * t) * np.where(warp, 1.0, 0.55)
    a = np.array(dark)[None, None] + (np.array(light) - np.array(dark))[None, None] * sheen[..., None]
    return Image.fromarray(a.astype(np.uint8)).resize((w, h), Image.LANCZOS).convert("RGBA")


def pinstripe(w=2048, h=2048, angle=62, pitch=9, dark=(26, 27, 29), light=(66, 68, 72), share=0.4):
    """Fine parallel lines. angle in degrees from horizontal, rising to the right."""
    k = 2; y, x = np.mgrid[0:h * k, 0:w * k] / k; a = math.radians(angle)
    f = ((x * math.sin(a) + y * math.cos(a)) / pitch) % 1.0
    m = np.clip((share / 2 - np.abs(f - 0.5)) * pitch + 0.5, 0, 1)[..., None]
    out = np.array(dark) * (1 - m) + np.array(light) * m
    return Image.fromarray(out.astype(np.uint8)).resize((w, h), Image.LANCZOS).convert("RGBA")


def brushed(w=2048, h=2048, colour=(200, 203, 207), depth=15, length=60, seed=5):
    """Brushed metal: fine grain running along x, with slow light and dark drifts."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed)
    g = ndi.gaussian_filter(rng.standard_normal((h, w)), (0.6, length)); g /= g.std()
    slow = ndi.gaussian_filter(rng.standard_normal((h // 8, w // 8)), (10, 26)); slow /= slow.std()
    slow = np.kron(slow, np.ones((8, 8)))[:h, :w]; slow = ndi.gaussian_filter(slow, 6)
    v = np.clip(g, -2, 2) * depth * 0.5 + np.clip(slow, -2, 2) * depth * 0.6
    a = np.clip(np.array(colour)[None, None] + v[..., None], 0, 255)
    return Image.fromarray(a.astype(np.uint8)).convert("RGBA")


def contours(w=2048, h=2048, colour=GOLD, spacing=0.34, width=2.0, scale=70, stretch=1.7, seed=11, coverage=0.75):
    """Flowing map-style contour lines on a transparent sheet, in loose patches. scale = size of the swirls in pixels."""
    from scipy import ndimage as ndi
    rng = np.random.default_rng(seed); k = 4
    def noise(sy, sx):
        n = ndi.gaussian_filter(rng.standard_normal((h // k, w // k)), (sy / k, sx / k), mode="wrap"); n = (n - n.mean()) / n.std()
        return np.asarray(Image.fromarray(n.astype(np.float32)).resize((w, h), Image.BICUBIC))
    f = noise(scale, scale * stretch) + 0.22 * noise(scale * 0.4, scale * 0.5 * stretch)
    gy, gx = np.gradient(f); g = np.hypot(gx, gy) + 1e-4
    d = np.abs((f / spacing + 0.5) % 1.0 - 0.5) * spacing / g         # distance to the nearest line, in pixels
    a = np.clip(width / 2 + 0.5 - d, 0, 1) * np.clip(g * 260, 0, 1)    # flat spots would give fat blobs: fade them
    patch = noise(scale * 1.6, scale * 2.2); cut = np.quantile(patch, 1 - coverage)
    a = a * np.clip((patch - cut) / 0.35, 0, 1)
    out = np.zeros((h, w, 4), np.uint8); out[..., :3] = colour; out[..., 3] = a * 255
    return Image.fromarray(out)


def seigaiha(w=2048, h=2048, colour=GOLD, radius=30, rings=3, width=2.0, rot=0):
    """Japanese overlapping wave-scale pattern, lines only, on a transparent sheet. rot in degrees."""
    k = 2; n = int(math.hypot(w, h)) + 4 * radius if rot else max(w, h)
    y, x = np.mgrid[0:n * k, 0:n * k] / k; r = float(radius); a = np.zeros(x.shape); done = np.zeros(x.shape, bool)
    base = np.floor(y / (r / 2)).astype(int)
    for j in range(3, -1, -1):                    # nearest (lowest) row of discs is in front
        row = base + j; cx0 = np.where(row % 2 == 0, 0.0, r); cx = np.round((x - cx0) / (2 * r)) * 2 * r + cx0
        d = np.hypot(x - cx, y - row * r / 2); hit = (d <= r) & ~done
        e = np.full(x.shape, 99.0)
        for q in range(rings): e = np.minimum(e, np.abs(d - (r - width / 2) * (1 - q / rings)))
        a = np.where(hit, np.clip(width / 2 + 0.5 - e, 0, 1), a); done |= hit
    out = np.zeros(x.shape + (4,), np.uint8); out[..., :3] = colour; out[..., 3] = a * 255
    im = Image.fromarray(out).resize((n, n), Image.LANCZOS)
    if rot: im = im.rotate(rot, resample=Image.BICUBIC)
    x0, y0 = (n - w) // 2, (n - h) // 2
    return im.crop((x0, y0, x0 + w, y0 + h))


GENERATORS = {"contours": contours, "seigaiha": seigaiha, "weave": weave, "pinstripe": pinstripe, "brushed": brushed, "vegvisir": vegvisir, "knot_tile": knot_tile, "wing": wing, "runes": runes, "ribbon": ribbon, "lettering": lettering, "digicam": digicam, "shards": shards}
