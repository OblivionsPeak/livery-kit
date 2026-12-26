"""Optional logos for a forge paint: borrow the logo placements of an existing livery of the same car (a "pack",
e.g. a team livery's sponsors). The parts of a logo that would vanish into the paint under them are recoloured
in the palette colour that reads best there (white text goes navy on light blue); no plates (the user rejected the
blue boxes in the sim, 2026-12-22)."""
import json, shutil
import numpy as np, cv2
from PIL import Image
from .. import liveries, livery
from . import views as V


def packs(car, prefix=("logos-", "opmo-")):
    """Liveries of this car, named logos-..., that place file-based logos: the packs a forge paint can borrow.
    shortcut: only `prefix` liveries count (the rest place story art, not sponsors); add a pack flag if others need it."""
    out = []
    for r in (d / "recipe.json" for d in liveries(V.R)):
        try: rec = json.loads(r.read_text(encoding="utf-8"))
        except (OSError, ValueError): continue
        if rec.get("car") != car or not r.parent.name.startswith(prefix): continue
        art = rec.get("art", {})
        if any(s.get("op") == "place" and "file" in art.get(s.get("art"), {}) for s in rec.get("steps", [])):
            out.append(r.parent.name)
    return out


def lum(rgb):
    """Relative luminance (WCAG), 0..1."""
    c = np.asarray(rgb, float) / 255; c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return float(np.dot(c, [.2126, .7152, .0722]))


def contrast(a, b):
    la, lb_ = sorted((lum(a), lum(b)), reverse=True)
    return (la + .05) / (lb_ + .05)


def logo_colour(img):
    a = np.asarray(img.convert("RGBA")).astype(float); m = a[..., 3] > 128
    return a[m][:, :3].mean(0) if m.any() else np.array([128, 128, 128.])


def footprint(lb, x, y, h, aspect, rot):
    """Label values under a placed logo (template px, centre anchor, rot in degrees CCW)."""
    w = h * aspect
    box = cv2.boxPoints(((x, y), (w, h), -rot)).astype(np.int32)
    m = np.zeros(lb.shape, np.uint8); cv2.fillPoly(m, [box], 1)
    v = lb[m > 0]
    return v[v >= 0]


def lum_px(rgb):
    c = rgb.astype(float) / 255; c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return c @ np.array([.2126, .7152, .0722])


def recolour(img, bgs, ink, min_ratio):
    """Logo pixels that would vanish into any of the background colours `bgs` take colour `ink`; the rest (a red H,
    a flag) keep theirs. Shape and alpha are untouched: no plate, no outline. Returns (image, changed share)."""
    a = np.asarray(img.convert("RGBA")).copy(); op = a[..., 3] > 0
    L = lum_px(a[..., :3])
    weak = np.zeros(op.shape, bool)
    for bg in bgs:
        lb_ = lum(bg); r = (np.maximum(L, lb_) + .05) / (np.minimum(L, lb_) + .05); weak |= r < min_ratio
    weak &= op
    a[weak, :3] = np.asarray(ink, np.uint8)
    return Image.fromarray(a), float(weak.sum() / max(op.sum(), 1))


DARK = V.R / "logo-library" / "dark"     # sponsors' own dark versions, named like the pack art they replace


def apply(livery_dir, pack, lb, pal, min_contrast=2.6, pixel_contrast=2.2, adapt=False, rgb=None, log=print):
    """rgb: the paint as it will be under the logos (default: the flat colours). Add the pack's logo steps to livery_dir/recipe.json (after the paint), copying their art; recolouring parts that would vanish."""
    src = livery(V.R, pack)
    if rgb is None: rgb = np.asarray(pal, np.uint8)[np.maximum(lb, 0)]
    rec_src = json.loads((src / "recipe.json").read_text(encoding="utf-8"))
    rp = livery_dir / "recipe.json"; rec = json.loads(rp.read_text(encoding="utf-8"))
    art_src = rec_src.get("art", {}); art = rec.setdefault("art", {})
    dst = livery_dir / "art/logos"; dst.mkdir(parents=True, exist_ok=True)
    steps, recoloured, darkened = [], 0, 0
    for s in rec_src.get("steps", []):
        a = art_src.get(s.get("art"), {}) if s.get("op") == "place" else {}
        if "file" not in a: continue
        f = src / a["file"]
        if not f.is_file(): log(f"logo art missing: {f}"); continue
        shutil.copy2(f, dst / f.name); art[s["art"]] = {"file": f"art/logos/{f.name}"}
        img = Image.open(f); aspect = img.width / img.height
        under = footprint(lb, s["x"], s.get("y", 0), s["height"], aspect, s.get("rot", 0))
        if len(under):
            cover = np.bincount(under, minlength=len(pal)) / len(under)
            bgs = [pal[k] for k, c in enumerate(cover) if c > .2]
            dark = DARK / f.name
            if dark.is_file() and score(rgb, np.asarray(Image.open(dark).convert("RGBA")), s) > score(rgb, np.asarray(img.convert("RGBA")), s) + .1:          # by a hair it went blue on black
                name = f"{s['art']}_dark"; shutil.copy2(dark, dst / f"{name}.png")
                art[name] = {"file": f"art/logos/{name}.png"}; s = {**s, "art": name}; img = Image.open(dark); darkened += 1
            if adapt and bgs:      # off: sponsors keep their own colours (recoloured logos were rejected in the sim, 2026-12-22)
                ink = max(pal, key=lambda c: min(contrast(c, b) for b in bgs))       # palette colour that reads on all of them
                if min(contrast(ink, b) for b in bgs) < min_contrast:
                    ink = (16, 16, 16) if max(lum(b) for b in bgs) > .18 else (245, 245, 245)
                out, share = recolour(img, bgs, ink, pixel_contrast)
                if share > .02:
                    name = f"{s['art']}_ink{recoloured}"; recoloured += 1
                    out.save(dst / f"{name}.png"); art[name] = {"file": f"art/logos/{name}.png"}
                    s = {**s, "art": name}
        steps.append(s)
    rec["steps"] = rec.get("steps", []) + steps
    for r in rec_src.get("spec_rules", []):
        if r.get("mask") == "art": rec.setdefault("spec_rules", []).append(r)
    rec["logos"] = pack
    rp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    log(f"logos from {pack}: {len(steps)} placed, {darkened} in the sponsor's dark version"
        + (f", {recoloured} recoloured" if recoloured else ""))
    return rec


def placed(pack, livery_dir=None):
    """[(name, RGBA, step)] for the logos a pack puts on the car; from a finished livery, the versions it really wears."""
    d = livery(V.R, pack) if livery_dir is None else livery_dir; rec = json.loads((d / "recipe.json").read_text(encoding="utf-8")); out = []
    for s in rec.get("steps", []):
        a = rec.get("art", {}).get(s.get("art"), {}) if s.get("op") == "place" else {}
        if "file" in a and (livery_dir is None or a["file"].startswith("art/logos/")) and (d / a["file"]).is_file(): out.append((s["art"], np.asarray(Image.open(d / a["file"]).convert("RGBA")), s))
    return out


def reads(rgb, img, s):
    """(kept, clutter), both 0..1. kept: the share of a logo's outline that stands out from the paint beside it. A shape that mostly borders on
    the logo's own other colours is a ground (iRacing's blue box): what stands on it reads anywhere. clutter: how much of the paint round it
    is not in the one main colour."""
    from scipy import ndimage as ndi
    from . import transfer as T
    k = s["height"] / img.shape[0]; w, h = max(int(img.shape[1] * k), 1), max(int(s["height"]), 1); r = int(np.hypot(w, h) / 2) + 8; x, y = s["x"], s.get("y", 0); x0, y0 = int(x) - r, int(y) - r
    M = cv2.getRotationMatrix2D((w / 2, h / 2), s.get("rot", 0), 1); M[:, 2] += [x - x0 - w / 2, y - y0 - h / 2]
    a = cv2.warpAffine(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), M, (2 * r, 2 * r)); at = [np.clip(np.arange(o, o + 2 * r), 0, n - 1) for o, n in ((y0, rgb.shape[0]), (x0, rgb.shape[1]))]
    ink = a[..., 3] > 20; free = ndi.binary_dilation(ink); edge = (a[..., 3] > 200) & ndi.binary_dilation(~ink, iterations=2)
    if edge.sum() < 30: return 1., 0.
    iy, ix = ndi.distance_transform_edt(free, return_distances=False, return_indices=True); c = T.lab(a[..., :3].copy()); b = T.lab(rgb[np.ix_(*at)].copy())[iy[edge], ix[edge]]
    far = lambda p, q: np.hypot(p[..., 0] - q[..., 0], CHROMA * np.linalg.norm(p[..., 1:] - q[..., 1:], axis=-1))
    ok = far(c[edge], b) >= APART; full = a[..., 3] > 200; g = np.zeros(full.shape, int); g[full] = 1 + np.unique(np.round(c[full] / [34, 40, 40]).astype(int), axis=0, return_inverse=True)[1].ravel(); lab = np.zeros(full.shape, int); n = 1
    for q in range(1, g.max() + 1): m, z = ndi.label(g == q); lab[m > 0] = m[m > 0] + n - 1; n += z          # shape by shape: TRACK is as white as the plate under it
    out = np.bincount(lab[edge], minlength=n); inner = np.zeros(n)
    for ax in (0, 1):
        i, j = (np.s_[2:], np.s_[:-2]) if ax == 0 else (np.s_[:, 2:], np.s_[:, :-2]); m = full[i] & full[j] & (far(c[i], c[j]) >= APART); inner += np.bincount(lab[i][m], minlength=n) + np.bincount(lab[j][m], minlength=n)
    ground = (inner > .8 * out)[lab[edge]]; main = np.median(b[far(b, np.median(b, 0)) < APART], 0) if (far(b, np.median(b, 0)) < APART).any() else np.median(b, 0)
    return float((ok | ground).mean()), float((far(b, main) >= APART).mean())


CHROMA, APART = .3, 27          # reads(): eyes read by light and dark more than by hue
KEPT, CLUTTER = .8, .4          # below / above: hard to read. Set on five Temerarios and a Porsche with the OpMo logos, 2026-12-26


def score(rgb, img, s):
    kept, clutter = reads(rgb, img, s); return kept - clutter / 2


def survey(rgb, marks, dark=False):
    """(0..1: how well the logos read, bigger ones counting more, [names of the hard ones]). dark: judge the version apply() would pick."""
    total, weight, bad = 0., 0., []
    for name, img, s in marks:
        d = DARK / f"{name}.png"; got = reads(rgb, img, s)
        if dark and d.is_file(): alt = reads(rgb, np.asarray(Image.open(d).convert("RGBA")), s); got = alt if alt[0] - alt[1] / 2 > got[0] - got[1] / 2 + .1 else got
        w = s["height"] ** 2 * img.shape[1] / img.shape[0]; total += w * max(got[0] - got[1] / 2, 0); weight += w
        if got[0] < KEPT or got[1] > CLUTTER: bad.append(name.removesuffix("_dark"))
    return (total / weight if weight else 1.), sorted(set(bad))


def beneath(L, rec, lb, pal):
    """The paint before logos: flat colours plus the fades and textures the recipe lays over them."""
    out = np.asarray(pal, np.float32)[np.maximum(lb, 0)]
    for s in rec.get("steps", []):
        if s.get("op") != "texture": continue
        a = np.asarray(Image.open(L / rec["art"][s["art"]]["file"]).convert("RGBA").resize(lb.shape[::-1], Image.LANCZOS)).astype(np.float32); k = a[..., 3:] / 255
        if "material" in s: k = k * (lb == int(s["material"][1:]))[..., None]
        out = out * (1 - k) + a[..., :3] * k
    return out.clip(0, 255).astype(np.uint8)


MOST = .09          # of the bodywork: a bigger shape is the design itself


def repaint(lb, pal, islands, rgb, marks):
    """Labels with the shape under each unreadable logo in the livery's own colour that logo reads best on, or None if nothing can be done.
    Shapes end at panel gaps, so a white wing turns red as a whole: no plate round the logo."""
    out = lb.copy(); area = (lb >= 0).sum(); flat = [np.full((*lb.shape, 3), c, np.uint8) for c in np.asarray(pal)]; done = []
    for name, img, s in marks:
        kept, clutter = reads(rgb, img, s)
        if kept >= KEPT and clutter <= CLUTTER: continue
        fit = [score(f, img, s) for f in flat]; to = int(np.argmax(fit)); isl = islands[int(s.get("y", 0)), int(s["x"])]
        if fit[to] < KEPT: continue
        w = s["height"] * img.shape[1] / img.shape[0]; foot = np.zeros(lb.shape, np.uint8); cv2.fillPoly(foot, [cv2.boxPoints(((s["x"], s.get("y", 0)), (w, s["height"]), -s.get("rot", 0))).astype(np.int32)], 1); foot = (foot > 0) & (islands == isl)
        for k in range(len(pal)):
            if k == to or fit[k] >= fit[to] - .05 and clutter <= CLUTTER: continue
            n, c, st, _ = cv2.connectedComponentsWithStats(((lb == k) & (islands == isl)).astype(np.uint8)); hit = np.bincount(c[foot], minlength=n); hit[0] = 0
            for i in np.nonzero(hit > .02 * foot.sum())[0]:
                if st[i, cv2.CC_STAT_AREA] <= MOST * area: out[c == i] = to; done.append(name.removesuffix("_dark"))
    return (out, sorted(set(done))) if done else (None, [])
