"""Car library tools: add a car from its iRacing template PSD, extract the template layers a
car needs on this computer, and make the calibration grid paint.

The library (cars/<id>/car.json + islands.npz) holds only measurements and is safe to share.
cars/<id>/local/ holds layers copied out of iRacing's template (logos, wireframe); it is made
on each computer from that person's own template download and is never shared.
"""
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi


def _norm(name):
    return name.strip().lower().replace("_", " ")


def _find(group, name):
    for l in group:
        if _norm(l.name) == _norm(name): return l
        if l.is_group():
            r = _find(l, name)
            if r is not None: return r
    return None


def _wire(psd, name="Wire"):
    """The wireframe layer's own name: "Wire" on most templates, "Wireframe" on the Temerario GT3."""
    l = _find(psd, name) or next((l for l in psd.descendants() if l.kind == "pixel" and _norm(l.name).startswith("wire")), None)
    return l and l.name


def _layer_png(psd, name):
    l = _find(psd, name)
    if l is None: return None
    l.visible = True
    c = Image.new("RGBA", psd.size, (0, 0, 0, 0)); im = l.topil()
    if im is not None: c.paste(im.convert("RGBA"), (l.bbox[0], l.bbox[1]))
    return c


def is_set_up(root, car_id):
    """This computer has the layers setup_car() copies out of the car's template."""
    d = Path(root) / "cars" / car_id; car = json.loads((d / "car.json").read_text(encoding="utf-8")); need = car.get("decal_layers", []) + [car.get("wire_layer", "Wire")]
    return all((d / "local" / ("Wire.png" if n == car.get("wire_layer", "Wire") else n.replace(" ", "_") + ".png")).is_file() for n in need)


def setup_car(root, car_id, psd_path, log=print):
    """Extract the template layers this car needs into cars/<id>/local/."""
    from psd_tools import PSDImage
    cdir = Path(root) / "cars" / car_id
    car = json.loads((cdir / "car.json").read_text(encoding="utf-8"))
    psd = PSDImage.open(psd_path)
    local = cdir / "local"; local.mkdir(exist_ok=True)
    for n in car.get("decal_layers", []) + [car.get("wire_layer", "Wire")]:
        im = _layer_png(psd, _wire(psd, n) or n if n == car.get("wire_layer", "Wire") else n)
        if im is None: raise SystemExit(f"Layer '{n}' not found in {psd_path}. Is this the right template?")
        out = "Wire.png" if n == car.get("wire_layer", "Wire") else n.replace(" ", "_") + ".png"
        im.save(local / out); log(f"  extracted {n}")
    from .forge import judge, layout
    layout.save(psd, local, log)
    judge.save(psd, local, log)
    log(f"{car['name']} is set up on this computer.")


# template layers that must stay on top of the paint, bottom to top; names vary between kits
DECAL_CANDIDATES = ("Pitboard", "Color Change", "Color Change Logos", "Car Decal")


def new_car(root, car_id, name, paint_folder, psd_path, decal_layers=DECAL_CANDIDATES, wire_layer="Wire", log=print):
    """Add a car to the library: panel islands from the wireframe, a starter car.json, calibration paint."""
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path); found = _wire(psd, wire_layer)
    if not found: raise SystemExit(f"No wireframe layer in {psd_path}. Is this the car's paint template from iRacing?")
    wire_layer = found; wire = _layer_png(psd, wire_layer)
    filled = ndi.binary_fill_holes(np.asarray(wire)[..., 3] > 30)
    lab, n = ndi.label(filled)
    rule = mirror(lab)
    if rule is None: raise SystemExit(f"Forge can't use {name}: the left and right sides of its template are not mirror images of each other (some oval cars). Nothing was added.")
    cdir = Path(root) / "cars" / car_id; cdir.mkdir(parents=True, exist_ok=True); np.savez_compressed(cdir / "islands.npz", islands=lab.astype(np.int32))
    present = [_find(psd, d).name for d in decal_layers if _find(psd, d) is not None]
    car = {"id": car_id, "name": name, "paint_folder": paint_folder, "size": psd.size[0], "template": Path(psd_path).name,
           "decal_layers": present, "wire_layer": wire_layer, "zones": {}, "mirrors": {"body": rule}, "notes": [
               "New car: the mirror rule was worked out from the template's panels."]}
    (cdir / "car.json").write_text(json.dumps(car, indent=2), encoding="utf-8")
    setup_car(root, car_id, psd_path, log)
    island_map(root, car_id); calibration(root, car_id)
    log(f"Added {name}: {n} panels found. Next: take its screenshots (Forge: Cars, Take screenshots).")


def mirror(lab):
    """The mirror rule of a new car, from its panels alone: {axis_sum, onto, pairs}. Left and right are the same outlines reflected across one
    horizontal line of the sheet. Within 1 px of the hand-measured line on all seven cars measured by hand (2026-12-24)."""
    N = len(lab); size = np.bincount(lab.ravel()); at = ndi.find_objects(lab); big = [int(i) for i in np.argsort(-size) if i and size[i] > 1500][:120]; votes = np.zeros(2 * N + 1)
    for k, a in enumerate(big):
        ya, xa = at[a - 1]
        for b in big[k:]:
            yb, xb = at[b - 1]
            if abs(xa.start - xb.start) + abs(xa.stop - xb.stop) > 12 or abs(size[a] - size[b]) > .08 * size[a] or abs((ya.stop - ya.start) - (yb.stop - yb.start)) > 10: continue
            if a == b:
                h = lab[at[a - 1]] == a
                if (h & h[::-1]).sum() < .9 * (h | h[::-1]).sum(): continue
            votes[round((ya.start + ya.stop + yb.start + yb.stop) / 2)] += size[a] * (1 if a == b else 2)
    votes = np.convolve(votes, np.ones(9), "same"); c = int(votes.argmax())
    rest = votes.copy(); rest[max(c - 40, 0):c + 40] = 0
    if votes[c] < max(.2 * size[1:].sum(), 2.5 * rest.max()): return None          # right on 13 cars: .29 (M4 GT3, many loose parts) to .83, at least 3.4 times the next best line
    def flipped(s):
        src = s - 1 - np.arange(N); ok = (src >= 0) & (src < N); t = np.zeros_like(lab); t[ok] = lab[src[ok]]; return t
    def fit(s):
        t = flipped(s); return np.mean([np.bincount(t[at[i - 1]][lab[at[i - 1]] == i]).max() / size[i] for i in big[:20]])
    s = max(range(c - 8, c + 9), key=fit); t = flipped(s); pairs = []
    for i in range(1, len(size)):
        if size[i] < 300: continue
        n = np.bincount(t[at[i - 1]][lab[at[i - 1]] == i]); n[0] = 0; j = int(n.argmax())
        if i <= j and n[j] > .8 * max(size[i], size[j]): pairs.append([i, j])
    return {"axis_sum": s, "onto": "upper", "pairs": pairs}


def island_map(root, car_id):
    """Numbered picture of the panels, for writing zones."""
    cdir = Path(root) / "cars" / car_id
    lab = np.load(cdir / "islands.npz")["islands"]; n = lab.max()
    rng = np.random.default_rng(3); cols = rng.integers(70, 255, (n + 1, 3)); cols[0] = (30, 28, 26)
    vis = Image.fromarray(cols[lab].astype(np.uint8)); d = ImageDraw.Draw(vis); f = ImageFont.truetype("arialbd.ttf", 30)
    sizes = ndi.sum(lab > 0, lab, range(1, n + 1))
    for i in np.argsort(-sizes)[:60]:
        cy, cx = ndi.center_of_mass(lab == (i + 1))
        d.text((cx - 20, cy - 15), str(i + 1), fill=(0, 0, 0), font=f, stroke_width=3, stroke_fill=(255, 255, 255))
    (cdir / "local").mkdir(exist_ok=True); vis.save(cdir / "local" / "island_map.png")


def grid(W=2048):
    """Labelled colour grid (16x16 cells, A1 = top-left). Corner triangle marks each cell's top-left."""
    Nc = 16; C = W // Nc; S = 2; k = C / 128
    img = Image.new("RGB", (W * S, W * S)); d = ImageDraw.Draw(img)
    font = ImageFont.truetype("arialbd.ttf", int(46 * S * k)); small = ImageFont.truetype("arialbd.ttf", int(15 * S * k))
    for r in range(Nc):
        for c in range(Nc):
            light = 0.72 if (r + c) % 2 == 0 else 0.42
            rgb = tuple(int(v * 255) for v in colorsys.hls_to_rgb((c * 0.61803) % 1.0, light, 0.85 if r % 2 == 0 else 0.55))
            x0, y0 = c * C * S, r * C * S; x1, y1 = x0 + C * S, y0 + C * S
            d.rectangle([x0, y0, x1, y1], fill=rgb)
            ink = (0, 0, 0) if light > 0.55 else (255, 255, 255)
            for a in (1, 2, 3):
                for b in (1, 2, 3):
                    t, u, L = a * C * S // 4, b * C * S // 4, int(7 * S * k)
                    d.line([x0 + t - L, y0 + u, x0 + t + L, y0 + u], fill=ink, width=S)
                    d.line([x0 + t, y0 + u - L, x0 + t, y0 + u + L], fill=ink, width=S)
            d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=ink, width=2 * S)
            T = int(26 * S * k)
            d.polygon([(x0, y0), (x0 + T, y0), (x0, y0 + T)], fill=(0, 0, 0))
            d.polygon([(x0 + 3 * S, y0 + 3 * S), (x0 + T - 9 * S, y0 + 3 * S), (x0 + 3 * S, y0 + T - 9 * S)], fill=(255, 255, 0))
            label = f"{chr(65 + c)}{r + 1}"
            bb = d.textbbox((0, 0), label, font=font); tw, th = bb[2] - bb[0], bb[3] - bb[1]
            d.text((x0 + (C * S - tw) // 2 - bb[0], y0 + (C * S - th) // 2 - bb[1] - int(4 * S * k)), label, font=font, fill=ink, stroke_width=S, stroke_fill=ink)
            d.rectangle([x0 + int(22 * S * k), y0 + int(98 * S * k), x1 - int(22 * S * k), y0 + int(103 * S * k)], fill=ink)
            d.text((x0 + int(30 * S * k), y0 + int(106 * S * k)), f"{c * C},{r * C}", font=small, fill=ink)
    return img.resize((W, W), Image.LANCZOS)


def calibration(root, car_id):
    """The grid as a paint for this car."""
    cdir = Path(root) / "cars" / car_id
    out = grid(json.loads((cdir / "car.json").read_text(encoding="utf-8")).get("size", 2048))
    local = cdir / "local"; local.mkdir(exist_ok=True)
    out.convert("RGBA").save(local / "calibration.tga", compression=None); out.save(local / "calibration_preview.png")
    return local / "calibration.tga"
