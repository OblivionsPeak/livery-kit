"""The shared livery generator.

A livery is a folder holding recipe.json (+ any art files it uses). A recipe names a car
from the car library and lists steps; this module runs the steps and writes the paint
and spec map. Nothing in here is specific to one car or one livery.

Coordinates are template pixels (0..size). Everything is drawn at 2x and scaled down.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

from . import artgen

import threading

S = 2  # supersample


class RecipeError(Exception):
    pass


def load_car(root, car_id):
    cdir = Path(root) / "cars" / car_id
    if not (cdir / "car.json").exists():
        raise RecipeError(f"Car '{car_id}' is not in the car library ({cdir}).")
    car = json.loads((cdir / "car.json").read_text(encoding="utf-8"))
    car["dir"] = cdir
    local = cdir / "local"
    missing = [n for n in car.get("decal_layers", []) if not (local / f"{_safe(n)}.png").exists()]
    if missing:
        raise RecipeError(
            f"{car['name']}: the template layers have not been extracted on this computer yet.\n"
            f"Download the iRacing paint template for this car and run 'Set up car' on its PSD.\n"
            f"Missing: {', '.join(missing)}")
    return car


def _safe(name):
    return name.replace(" ", "_")


class Build:
    def __init__(self, root, livery_dir, log=print):
        self.root = Path(root); self.dir = Path(livery_dir); self.log = log
        self.recipe = json.loads((self.dir / "recipe.json").read_text(encoding="utf-8"))
        self.car = load_car(self.root, self.recipe["car"])
        self.N = N = self.car.get("size", 2048)
        self.isl1 = np.load(self.car["dir"] / "islands.npz")["islands"]
        self.isl = np.repeat(np.repeat(self.isl1, S, 0), S, 1)
        yy, xx = np.mgrid[0:N * S, 0:N * S].astype(np.float32)
        self.X = xx / S; self.Y = yy / S
        mats = self.recipe["materials"]
        self.mat_names = list(mats)
        self.colours = np.array([mats[m]["colour"] for m in self.mat_names], np.uint8)
        self.specs = np.array([mats[m]["spec"] for m in self.mat_names], np.uint8)
        default = self.recipe.get("default_material", self.mat_names[0])
        self.mat = np.full((N * S, N * S), self.mat_names.index(default), np.uint8)
        self.art = Image.new("RGBA", (N * S, N * S), (0, 0, 0, 0))
        self.tex = None      # surface texture (carbon weave, brushed metal): under the art, ignored by the spec rules
        self.top = Image.new("RGBA", (N * S, N * S), (0, 0, 0, 0))   # art drawn over the template's decal layers
        self.vars = {}
        self.arts = {}

    # ------------------------------------------------------------ expressions
    def ns(self, extra=None):
        n = {"X": self.X, "Y": self.Y, "pi": np.pi, "sin": np.sin, "cos": np.cos, "clip": np.clip, "abs": np.abs,
             "sqrt": np.sqrt, "minimum": np.minimum, "maximum": np.maximum, "where": np.where, "interp": np.interp,
             "isl": lambda i: self.isl == i, "mat": lambda name: self.mat == self.midx(name),
             "island_center_y": self.island_center_y, "pixels": self.pixels,
             "cellx": lambda c: np.floor(self.X / c) * c + c / 2, "celly": lambda c: np.floor(self.Y / c) * c + c / 2}
        n.update(self.vars)
        if extra: n.update(extra)
        return n

    def pixels(self, cell, seed=1, wide=0, tall=0):
        """Blocky noise (about -2..2), one value per square cell: digital-camo edges and ghost patterns. wide/tall grow the blobs, in cells."""
        n = -(-self.N // cell); f = np.random.default_rng(seed).standard_normal((n, n))
        if wide or tall:
            f = ndi.gaussian_filter(f, (tall, wide)); f = f / f.std() + np.random.default_rng(seed + 1).standard_normal((n, n)) * .45
        f = (f / f.std()).astype(np.float32)
        return f[np.minimum(self.Y.astype(np.int32) // cell, n - 1), np.minimum(self.X.astype(np.int32) // cell, n - 1)]

    def ev(self, expr, extra=None):
        if isinstance(expr, (int, float)): return expr
        try:
            return eval(expr, {"__builtins__": {}}, self.ns(extra))
        except Exception as e:
            raise RecipeError(f"Could not evaluate '{expr}': {e}")

    def midx(self, name):
        if name not in self.mat_names: raise RecipeError(f"Unknown material '{name}'.")
        return self.mat_names.index(name)

    def colour(self, c):
        return tuple(self.colours[self.midx(c)].tolist()) if isinstance(c, str) else tuple(c)

    def island_center_y(self, island, smooth=40):
        """Per-column vertical centre of an island, smoothed; for stripes that follow a panel."""
        cols = np.arange(self.N)
        yc = np.array([np.where(self.isl1[:, x] == island)[0].mean() if (self.isl1[:, x] == island).any() else np.nan for x in cols])
        ok = ~np.isnan(yc); yc = np.interp(cols, cols[ok], yc[ok]); yc = ndi.gaussian_filter1d(yc, smooth)
        return np.repeat(yc, S)[None, :]

    def islands(self, items):
        """Island ids from a mix of numbers and zone names defined in the car's car.json."""
        out = []
        for it in (items if isinstance(items, list) else [items]):
            if isinstance(it, str):
                z = self.car.get("zones", {}).get(it)
                if z is None: raise RecipeError(f"{self.car['name']} has no zone called '{it}'.")
                out += z if isinstance(z, list) else [z]
            else:
                out.append(it)
        return out

    def mask(self, spec):
        """spec: {"islands": [..] | "all", "where": expr, "image": mask png}. Returns a bool array at 2x."""
        spec = spec or {}
        isls = spec.get("islands", "any")
        if isls == "any":
            m = np.ones(self.isl.shape, bool)
        elif isls == "all":
            m = self.isl > 0
        else:
            m = np.isin(self.isl, self.islands(isls))
        if spec.get("where"):
            m = m & self.ev(spec["where"])
        if spec.get("image"):    # a template-sized mask picture in the livery folder (white = inside)
            src = Image.open(self.dir / spec["image"]).convert("L")
            if src.size == (self.N * S, self.N * S):      # already at working resolution: keep its smooth edges
                m = m & (np.asarray(src) > 127)
            else:
                im = np.asarray(src.resize((self.N, self.N), Image.NEAREST)) > 127
                m = m & np.repeat(np.repeat(im, S, 0), S, 1)
        return m

    # ------------------------------------------------------------ art
    def get_art(self, name):
        if name in self.arts: return self.arts[name]
        defs = self.recipe.get("art", {})
        if name not in defs: raise RecipeError(f"Art '{name}' is not defined in the recipe.")
        d = defs[name]
        if "generator" in d:
            fn = artgen.GENERATORS.get(d["generator"])
            if fn is None: raise RecipeError(f"Unknown art generator '{d['generator']}'.")
            args = dict(d.get("args", {}))
            for k in ("colour", "field", "edge", "keyline"):
                if isinstance(args.get(k), str): args[k] = self.colour(args[k])
            key = hashlib.sha1(json.dumps([d["generator"], args], sort_keys=True).encode()).hexdigest()[:12]
            cache = self.dir / "_cache" / f"{name}-{key}.png"
            if cache.exists():
                img = Image.open(cache).convert("RGBA")
            else:
                self.log(f"  drawing {name} ...")
                img = fn(**args); cache.parent.mkdir(exist_ok=True); img.save(cache)
        else:
            img = Image.open(self.dir / d["file"]).convert("RGBA")
        if d.get("unsharp"):
            r, p, t = d["unsharp"]; img = img.filter(ImageFilter.UnsharpMask(radius=r, percent=p, threshold=t))
        if d.get("gradient"):
            img = _gradient_map(img, [(s[0], self.colour(s[1])) for s in d["gradient"]])
        if d.get("line_art"):
            la = d["line_art"]; img = _line_art(img, la.get("dark_below", 0.5), la.get("soft", 0.3), self.colour(la["colour"]))
        if d.get("trim"):
            img = img.crop(img.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox())
        if d.get("outline"):
            img = _outlined(img, d["outline"]["width"], self.colour(d["outline"]["colour"]))
        self.arts[name] = img
        return img

    def _stamp(self, img, x, y, height, clip, anchor="center", rot=0, flip_h=False, flip_v=False, opacity=1.0):
        hh = int(height * S); ww = int(img.width * hh / img.height)
        im = img.resize((ww, hh), Image.LANCZOS)
        if flip_v: im = im.transpose(Image.FLIP_TOP_BOTTOM)
        if flip_h: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        if rot: im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
        if opacity < 1: im.putalpha(im.getchannel("A").point(lambda v: int(v * opacity)))
        if anchor == "left": x0, y0 = int(x * S), int(y * S - im.height / 2)
        elif anchor == "topleft": x0, y0 = int(x * S), int(y * S)
        elif anchor == "bottomleft": x0, y0 = int(x * S), int(y * S - im.height)
        elif anchor == "bottom": x0, y0 = int(x * S - im.width / 2), int(y * S - im.height)
        else: x0, y0 = int(x * S - im.width / 2), int(y * S - im.height / 2)
        layer = Image.new("RGBA", self.art.size, (0, 0, 0, 0)); layer.paste(im, (x0, y0))
        cm = Image.fromarray((clip * 255).astype(np.uint8))
        layer.putalpha(Image.composite(layer.getchannel("A"), Image.new("L", self.art.size, 0), cm))
        self.art.alpha_composite(layer)

    def _solid(self, mask2x, colour, blur=0):
        g = np.zeros(mask2x.shape + (4,), np.uint8); g[..., :3] = colour; g[..., 3] = mask2x * 255
        im = Image.fromarray(g)
        if blur: im = im.filter(ImageFilter.GaussianBlur(blur))
        self.art.alpha_composite(im)

    # ------------------------------------------------------------ steps
    def op_var(self, o):
        self.vars[o["name"]] = self.ev(o["expr"])

    def op_fill(self, o):
        self.mat[self.mask(o)] = self.midx(o["material"])

    def op_ranges(self, o):
        """Colour by bands of a scalar field: steps = [[material, lo, hi], ...] (null = open-ended)."""
        d = self.ev(o["d"]); m = self.mask(o)
        for material, lo, hi in o["steps"]:
            sel = m.copy()
            if lo is not None: sel &= d >= lo
            if hi is not None: sel &= d < hi
            self.mat[sel] = self.midx(material)

    def op_poly(self, o):
        """Fill polygons with a material. points = [[x, y], ...] or a list of those.
        map = {"x": [scale, offset], "y": [scale, offset]} lets them be traced in another picture's pixels."""
        pts = o["points"]
        if not isinstance(pts[0][0], (list, tuple)): pts = [pts]
        (sx, ox), (sy, oy) = (o.get("map") or {}).get("x", (1, 0)), (o.get("map") or {}).get("y", (1, 0))
        im = Image.new("L", self.art.size, 0); d = ImageDraw.Draw(im)
        for p in pts: d.polygon([((x * sx + ox) * S, (y * sy + oy) * S) for x, y in p], fill=255)
        self.mat[(np.asarray(im) > 0) & self.mask(o)] = self.midx(o["material"])

    def op_texture(self, o):
        """Lay a full-sheet texture over a material without changing its finish."""
        img = self.get_art(o["art"]).resize(self.art.size, Image.LANCZOS); m = self.mask(o)
        if o.get("material"): m = m & (self.mat == self.midx(o["material"]))
        img.putalpha(Image.fromarray(np.where(m, np.asarray(img.getchannel("A")), 0).astype(np.uint8)))
        if self.tex is None: self.tex = Image.new("RGBA", self.art.size, (0, 0, 0, 0))
        self.tex.alpha_composite(img)

    def op_bleed(self, o):
        """Run each panel's paint a few pixels past its edge, so no seam shows where panels meet."""
        m = np.isin(self.isl, self.islands(o["islands"])) if "islands" in o else self.isl > 0
        rim = np.zeros_like(m)
        if o.get("inset"):      # also repaint the outermost pixels from further in (the two halves never match to the pixel)
            core = ndi.distance_transform_edt(m) > o["inset"] * S; rim = m & ~core; m = core
        d, (iy, ix) = ndi.distance_transform_edt(~m, return_indices=True)
        sel = ((self.isl == 0) | rim) & (d > 0) & (d <= o.get("width", 8) * S); iy, ix = iy[sel], ix[sel]
        self.mat[sel] = self.mat[iy, ix]
        for name in ("art", "tex"):
            im = getattr(self, name)
            if im is not None:
                A = np.asarray(im).copy(); A[sel] = A[iy, ix]; setattr(self, name, Image.fromarray(A))

    def op_mirror(self, o):
        """Copy one side onto the other: y' = axis_sum - y, only between paired islands."""
        if "use" in o:      # a named mirror rule from the car library
            rule = self.car.get("mirrors", {}).get(o["use"])
            if rule is None: raise RecipeError(f"{self.car['name']} has no mirror rule called '{o['use']}'.")
            o = {**rule, **o}
        rows = np.arange(self.N * S)
        src = np.clip(o["axis_sum"] * S - 1 - rows, 0, self.N * S - 1)
        islf = self.isl[src]
        ok = np.zeros(self.isl.shape, bool)
        for a, b in o["pairs"]:
            ok |= (self.isl == b) & (islf == a)
        ok &= self.Y < o["axis_sum"] / 2 if o.get("onto", "upper") == "upper" else self.Y >= o["axis_sum"] / 2
        what = o.get("what", ["materials", "art"])
        if "materials" in what:
            self.mat[ok] = self.mat[src][ok]
        if "art" in what:
            A = np.asarray(self.art).copy(); A[ok] = A[src][ok]; self.art = Image.fromarray(A)
            if self.tex is not None:
                A = np.asarray(self.tex).copy(); A[ok] = A[src][ok]; self.tex = Image.fromarray(A)

    def op_place(self, o):
        img = self.get_art(o["art"])
        x, y, h = o["x"], o.get("y"), o["height"]
        anchor = o.get("anchor", "center")
        ob = o.get("on_island_bottom")
        if ob:   # sit the art on a panel's bottom edge; optionally shrink it until its top clears the panel
            i = self.islands(ob["island"])[0]
            col = np.where(self.isl1[:, int(x)] == i)[0]
            if not len(col): return
            bot = float(col.max()) + ob.get("offset", 0)
            if "fit_top_margin" in ob:
                for _ in range(6):
                    half = h * img.width / img.height / 2
                    tops = [np.where(self.isl1[:, c] == i)[0].min() for c in range(int(x - half * 0.8), int(x + half * 0.8)) if (self.isl1[:, c] == i).any()]
                    room = bot - (max(tops) + ob["fit_top_margin"])
                    if h <= room: break
                    h = room
            y, anchor = bot, "bottom"
        clip = self.mask(o.get("clip"))
        if o.get("fade"): clip = clip * np.clip(self.ev(o["fade"]), 0, 1)      # 0..1 expression: melt the art away
        if o.get("over_decals"):      # e.g. a logo on a panel the template covers with carbon
            keep, self.art = self.art, self.top
            try: self._stamp(img, x, y, h, clip, anchor, o.get("rot", 0), o.get("flip_h", False), o.get("flip_v", False), o.get("opacity", 1.0))
            finally: self.top, self.art = self.art, keep
            return
        self._stamp(img, x, y, h, clip, anchor, o.get("rot", 0), o.get("flip_h", False), o.get("flip_v", False), o.get("opacity", 1.0))

    def op_band_along(self, o):
        """Stamp a tileable strip along the curve y = f(x)."""
        tile = self.get_art(o["art"]); N = self.N
        xs = np.arange(0, N, 0.5, dtype=np.float32)
        fy = self.ev(o["curve"], {"x": xs}); dfy = np.gradient(fy, xs)
        s = np.cumsum(np.sqrt(1 + dfy ** 2)) * 0.5
        cos = 1 / np.sqrt(1 + dfy ** 2)
        col = np.clip((self.X * 2).astype(np.int32), 0, len(xs) - 1)
        n = (self.Y - fy[col]) * cos[col]
        height = o["height"]; sc = tile.height / height
        t = np.asarray(tile).astype(np.float32)
        x0, x1 = o["x0"], o["x1"]
        inside = (np.abs(n) < height / 2) & (self.X >= x0) & (self.X <= x1) & self.mask(o.get("clip"))
        out = np.zeros((N * S, N * S, 4), np.uint8)
        idx = np.where(inside)
        uu = (s[col] * sc)[idx] % tile.width; vv = np.clip(((n + height / 2) * sc)[idx], 0, tile.height - 1)
        for c in range(4):
            out[idx[0], idx[1], c] = ndi.map_coordinates(t[..., c], [vv, uu], order=1, mode="grid-wrap")
        fade = np.clip(np.minimum(self.X - x0, x1 - self.X) / o.get("taper", 120), 0, 1)
        out[..., 3] = (out[..., 3] * fade).astype(np.uint8)
        self.art.alpha_composite(Image.fromarray(out))

    def op_keyline(self, o):
        """A line just inside a panel's edge. near_bottom limits it to the bottom edge; clip (a mask spec) to parts of it."""
        m = np.isin(self.isl1, self.islands(o["island"]))
        d = ndi.distance_transform_edt(m)
        k = np.repeat(np.repeat((d >= o.get("inset", 7)) & (d < o.get("inset", 7) + o.get("width", 4)), S, 0), S, 1)
        if "near_bottom" in o:
            bottom = np.full((self.N,), -1.0, np.float32)
            for x in range(self.N):
                c = np.where(m[:, x])[0]
                if len(c): bottom[x] = c.max()
            k &= self.Y > np.repeat(bottom, S)[None, :] - o["near_bottom"]
        if "clip" in o: k &= self.mask(o["clip"])
        self._solid(k, self.colour(o["colour"]))

    def op_arch_line(self, o):
        """A line following a wheel arch cut-out, optionally widening into a blade behind the wheel."""
        m = np.isin(self.isl1, self.islands(o["island"])); cx, cy = o["cx"], o["cy"]
        arch = np.zeros(m.shape, bool)
        ys = np.where(m.any(1))[0]
        for y in range(ys.min(), ys.max() + 1):
            row = np.where(m[y])[0]
            if len(row) > 1:
                gaps = np.diff(row); i = gaps.argmax()
                if gaps[i] > 60 and row[i] < cx < row[i + 1]: arch[y, row[i] + 1:row[i + 1]] = True
        dist = ndi.distance_transform_edt(~arch)
        ay, ax = np.mgrid[0:self.N, 0:self.N]
        theta = np.degrees(np.arctan2(ax - cx, cy - ay))        # 0 = straight up, + toward +x
        thin = o.get("thin", 4)
        thick = np.where(theta >= 0, thin + o.get("grow", 0) * np.clip(theta / o.get("grow_deg", 125), 0, 1), float(thin))
        off = o.get("offset", 9)
        blade = m & (dist >= off) & (dist < off + thick) & (theta > o.get("theta_min", -180)) & (theta < o.get("theta_max", 180))
        self._solid(np.repeat(np.repeat(blade, S, 0), S, 1), self.colour(o["colour"]), blur=o.get("blur", 0.8))

    OPS = {"var": op_var, "fill": op_fill, "ranges": op_ranges, "mirror": op_mirror, "place": op_place,
           "band_along": op_band_along, "keyline": op_keyline, "poly": op_poly, "texture": op_texture, "bleed": op_bleed, "arch_line": op_arch_line}

    # ------------------------------------------------------------ run
    def run(self):
        N = self.N
        for i, o in enumerate(self.recipe["steps"]):
            fn = self.OPS.get(o.get("op"))
            if fn is None: raise RecipeError(f"Step {i + 1}: unknown op '{o.get('op')}'.")
            try:
                fn(self, o)
            except RecipeError as e:
                raise RecipeError(f"Step {i + 1} ({o.get('op')}{', ' + o['note'] if o.get('note') else ''}): {e}")
        out = (self.dir / "_cache" / "draft") if getattr(self, "draft", False) else (self.dir / "out")
        out.mkdir(parents=True, exist_ok=True)
        # Optional subpixel coverage from Intelligent Transfer. Resolve against
        # current recipe materials so edits affect the edge highlights too.
        weights = self.recipe.get("edge_weights")
        if weights:
            with Image.open(self.dir / weights["file"]) as im:
                coverage = np.asarray(im.convert("RGB"))
            if coverage.shape != (N, N, 3) or len(weights["roles"]) != 3 or S != 1:
                raise RecipeError("Edge weights require three channels at native resolution.")
            ids = [self.midx(role) for role in weights["roles"]]
            edges = coverage.max(2) < 255
            mix = coverage[edges].astype(np.float32) / 255

        def material_image(values):
            pixels = values[self.mat]
            if weights:
                pixels[edges] = np.rint(mix @ values[ids]).clip(0, 255).astype(np.uint8)
            return Image.fromarray(pixels)

        base = material_image(self.colours).convert("RGBA")
        paint = base.copy()
        if self.tex is not None: paint.alpha_composite(self.tex)
        paint.alpha_composite(self.art)
        paint = paint.resize((N, N), Image.LANCZOS)
        local = self.car["dir"] / "local"
        decals = {}
        for n in self.car.get("decal_layers", []):
            decals[n] = Image.open(local / f"{_safe(n)}.png").convert("RGBA")
            for x0, y0, x1, y1 in self.recipe.get("hide_decals", []):      # template stickers this livery leaves off
                decals[n].paste((0, 0, 0, 0), (x0, y0, x1, y1))
            if self.recipe.get("template_decals", True):      # false: leave iRacing's template stickers off
                paint.alpha_composite(decals[n])
        paint.alpha_composite(self.top.resize((N, N), Image.LANCZOS))
        overlays = [Image.open(self.dir / f).convert("RGBA").resize((N, N), Image.LANCZOS) for f in self.recipe.get("overlays", [])]
        for ov in overlays:      # full-sheet sticker sets already in template space, e.g. league decals
            paint.alpha_composite(ov)
        paint.save(out / "car.tga", compression=None)
        paint.convert("RGB").save(out / "preview.png")
        art1 = self.art.resize((N, N), Image.LANCZOS)
        base.resize((N, N), Image.LANCZOS).save(out / "layer_01_base.png"); art1.save(out / "layer_02_art.png")

        # spec map: R metallic, G roughness, B clearcoat
        spec = np.asarray(material_image(self.specs).resize((N, N), Image.LANCZOS)).astype(np.float32)
        ar = np.asarray(art1).astype(np.float32)
        for r in self.recipe.get("spec_rules", []):
            if r["mask"] == "art":
                a = ar[..., 3] / 255.0
            elif r["mask"] == "art_gold":      # warm-coloured art only (gold lines, outlines)
                a = np.clip((ar[..., 0] - ar[..., 2] - 40) / 50, 0, 1) * (ar[..., 3] / 255.0)
            elif r["mask"] == "decal":
                a = np.asarray(decals[r["layer"]])[..., 3].astype(np.float32) / 255.0
            else:
                raise RecipeError(f"Unknown spec rule mask '{r['mask']}'.")
            if r.get("islands"): a = a * np.isin(self.isl1, self.islands(r["islands"]))
            val = self.specs[self.midx(r["spec"])] if isinstance(r["spec"], str) else r["spec"]
            spec = spec * (1 - a[..., None]) + np.array(val, np.float32) * a[..., None]
        for ov in overlays:      # stickers are non-metallic gloss unless the recipe says otherwise
            a = np.asarray(ov)[..., 3].astype(np.float32)[..., None] / 255.0
            spec = spec * (1 - a) + np.array(self.recipe.get("overlay_spec", [0, 60, 16]), np.float32) * a
        if self.recipe.get("spec_sheet"):      # hand-made spec picture, used wherever it is opaque (worn paint, bare metal)
            sh = np.asarray(Image.open(self.dir / self.recipe["spec_sheet"]).convert("RGBA").resize((N, N), Image.LANCZOS)).astype(np.float32)
            spec = spec * (1 - sh[..., 3:] / 255) + sh[..., :3] * sh[..., 3:] / 255
        Image.fromarray(spec.astype(np.uint8)).convert("RGBA").save(out / "car_spec.tga", compression=None)

        wire_p = local / "Wire.png"
        if wire_p.exists():
            w = np.asarray(Image.open(wire_p).convert("RGBA")).copy(); w[..., :3] = (255, 80, 80); w[..., 3] = (w[..., 3] * 0.4).astype(np.uint8)
            pv = paint.copy(); pv.alpha_composite(Image.fromarray(w)); pv.convert("RGB").save(out / "preview_wire.png")
        return out


def _gradient_map(img, stops):
    a = np.asarray(img.convert("RGBA")).astype(np.float32)
    L = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) / 255.0
    pos = [s[0] for s in stops]
    out = np.zeros(a.shape[:2] + (4,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(L, pos, [s[1][c] for s in stops])
    out[..., 3] = a[..., 3]
    return Image.fromarray(out.astype(np.uint8))


def _line_art(img, dark_below, soft, colour):
    """Keep only the dark linework of an image, recoloured."""
    c = np.asarray(img.convert("RGBA")).astype(np.float32)
    L = (0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]) / 255.0
    line = np.clip((dark_below - L) / soft, 0, 1) * (c[..., 3] / 255.0)
    out = np.zeros(c.shape, np.uint8); out[..., :3] = colour; out[..., 3] = (line * 255).astype(np.uint8)
    return Image.fromarray(out)


def _outlined(img, width, colour):
    pad = int(width * 2.5)
    big = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0, 0)); big.paste(img, (pad, pad))
    solid = big.getchannel("A").point(lambda v: 255 if v > 60 else 0)
    solid = Image.fromarray((ndi.binary_fill_holes(np.asarray(solid) > 0) * 255).astype(np.uint8))
    grown = solid.filter(ImageFilter.GaussianBlur(width * 0.6)).point(lambda v: 255 if v > 18 else 0).filter(ImageFilter.GaussianBlur(1.2))
    ring = Image.new("RGBA", big.size, tuple(colour) + (0,)); ring.putalpha(grown)
    ring.alpha_composite(big)
    return ring


_LOCK = threading.Lock()


def build(root, livery_dir, log=print, draft=False):
    """Full build writes <livery>/out. draft=True is a quick half-resolution pass into <livery>/_cache/draft."""
    global S
    with _LOCK:
        keep = S
        try:
            # Full-sheet transfers already match the native template. Avoid filtering the base again.
            if draft or json.loads((Path(livery_dir)/'recipe.json').read_text(encoding='utf8')).get('native_resolution'):
                S = 1
            b = Build(root, livery_dir, log); b.draft = draft
            if not draft: log(f"Building '{Path(livery_dir).name}' on {b.car['name']} ...")
            out = b.run()
            if not draft: log(f"Done: {out}")
            return out
        finally:
            S = keep
