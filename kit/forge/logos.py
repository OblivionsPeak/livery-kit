"""Optional logos for a forge paint: borrow the logo placements of an existing livery of the same car (a "pack",
e.g. a team livery's sponsors). The parts of a logo that would vanish into the paint under them are recoloured
in the palette colour that reads best there (white text goes navy on light blue); no plates (the user rejected the
blue boxes in the sim, 2026-12-22)."""
import json, shutil
import numpy as np, cv2
from PIL import Image
from . import views as V


def packs(car, prefix=("logos-", "opmo-")):
    """Liveries of this car, named logos-..., that place file-based logos: the packs a forge paint can borrow.
    shortcut: only `prefix` liveries count (the rest place story art, not sponsors); add a pack flag if others need it."""
    out = []
    for r in sorted((V.R / "liveries").glob("*/recipe.json")):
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


def legible(img, bgs, ratio):
    """Share of the logo's opaque pixels that reach contrast `ratio` against every colour in bgs."""
    a = np.asarray(img.convert("RGBA")); op = a[..., 3] > 128
    if not op.any() or not bgs: return 1.0
    L = lum_px(a[..., :3][op]); ok = np.ones(L.shape, bool)
    for bg in bgs:
        lb_ = lum(bg); ok &= (np.maximum(L, lb_) + .05) / (np.minimum(L, lb_) + .05) >= ratio
    return float(ok.mean())


def apply(livery_dir, pack, lb, pal, min_contrast=2.6, pixel_contrast=2.2, adapt=False, log=print):
    """Add the pack's logo steps to livery_dir/recipe.json (after the paint), copying their art; recolouring parts that would vanish."""
    src = V.R / "liveries" / pack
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
            if dark.is_file() and legible(Image.open(dark), bgs, pixel_contrast) > legible(img, bgs, pixel_contrast):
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
