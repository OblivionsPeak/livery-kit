"""Save a livery as a layered PSD: one named layer per recipe step, at full strength even where a later layer covers it."""
from pathlib import Path

import numpy as np
from PIL import Image

from . import engine


class LayeredBuild(engine.Build):
    """Runs the recipe as usual and, next to it, keeps what each step painted on its own sheet."""
    ART = ("place", "band_along", "keyline", "arch_line")

    def blank(self): return Image.new("RGBA", self.art.size, (0, 0, 0, 0))

    def through(self, o, img):
        """Put one layer through a mirror or bleed step without touching the real build."""
        keep = self.art, self.tex, self.mat
        self.art, self.tex, self.mat = img, None, self.mat.copy()
        try:
            self.OPS[o["op"]](self, {**o, "what": ["art"]} if o["op"] == "mirror" else o)
            return self.art
        finally:
            self.art, self.tex, self.mat = keep

    def solid(self, m, material):
        a = np.zeros(m.shape + (4,), np.uint8); a[m] = tuple(self.colours[self.midx(material)]) + (255,)
        return Image.fromarray(a)

    def layers(self):
        fills, tex, art, top = [], [], [], []
        for i, o in enumerate(self.recipe["steps"]):
            op = o["op"]; fn = self.OPS[op]; name = o.get("note") or f"{op} {i + 1}"; name = name[0].upper() + name[1:]
            if op in ("mirror", "bleed"):
                what = o.get("what", ["materials", "art"])
                for group, kind in ((fills, "materials"), (tex, "art"), (art, "art")):
                    if op == "bleed" or kind in what: group[:] = [(n, self.through(o, im)) for n, im in group]
                fn(self, o)
            elif op == "fill":
                fills.append((name, self.solid(np.broadcast_to(self.mask(o), self.mat.shape), o["material"]))); fn(self, o)
            elif op in ("ranges", "poly"):
                was = self.mat.copy(); fn(self, o)
                for k in np.unique(self.mat[self.mat != was]):
                    fills.append((f"{name} ({self.mat_names[k]})", self.solid((self.mat == k) & (self.mat != was), self.mat_names[k])))
            elif op == "texture":
                keep, self.tex = self.tex, None; fn(self, o); mine, self.tex = self.tex, keep
                if self.tex is None: self.tex = self.blank()
                self.tex.alpha_composite(mine); tex.append((name, mine))
            elif op in self.ART:
                over = bool(o.get("over_decals")); slot = "top" if over else "art"
                keep = getattr(self, slot); setattr(self, slot, self.blank()); fn(self, o); mine = getattr(self, slot)
                setattr(self, slot, keep); keep.alpha_composite(mine); (top if over else art).append((name, mine))
            else:
                fn(self, o)
        base = self.recipe.get("default_material", self.mat_names[0])
        small = lambda g: [(n, im.resize((self.N, self.N), Image.LANCZOS)) for n, im in g]
        marks = [(n, Image.open(self.car["dir"] / "local" / f"{engine._safe(n)}.png").convert("RGBA")) for n in self.car.get("decal_layers", [])]
        back = [("Everything else", Image.new("RGBA", (self.N, self.N), tuple(self.colours[self.midx(base)].tolist()) + (255,)))]
        return [("Background", back), ("Colours", small(fills)), ("Surface patterns", small(tex)), ("Patterns", small(art)), ("iRacing template marks", marks), ("Over the marks", small(top))]


def true_alpha(layer, alpha):
    """psd-tools stores an image's alpha as a layer mask over a solid box; turn it into ordinary transparency."""
    from psd_tools.constants import ChannelID
    rec, chans = layer._record, layer._channels
    for i, info in enumerate(rec.channel_info):
        if info.id == ChannelID.TRANSPARENCY_MASK:
            chans[i].set_data(alpha.tobytes(), alpha.width, alpha.height, 8); info.length = chans[i]._length
    for i in reversed([i for i, info in enumerate(rec.channel_info) if info.id == ChannelID.USER_LAYER_MASK]):
        del rec.channel_info[i]; del chans[i]
    rec.mask_data = None


def save(root, livery_dir, dest=None, log=print):
    from psd_tools import PSDImage
    dest = Path(dest or Path(livery_dir) / "out" / f"{Path(livery_dir).name}.psd"); dest.parent.mkdir(parents=True, exist_ok=True)
    with engine._LOCK:
        b = LayeredBuild(root, livery_dir, log); groups = b.layers()
    psd = PSDImage.new("RGB", (b.N, b.N)); flat = Image.new("RGBA", (b.N, b.N), (0, 0, 0, 255)); count = 0
    for gname, items in groups:
        made = []
        for name, im in items:
            box = im.getchannel("A").getbbox()
            if not box: continue
            flat.alpha_composite(im); part = im.crop(box); count += 1
            layer = psd.create_pixel_layer(part, name=name, top=box[1], left=box[0]); true_alpha(layer, part.getchannel("A")); made.append(layer)
        if made: psd.create_group(made, name=gname)
    psd.save(str(dest)); log(f"Saved {count} layers: {dest}")
    return dest, flat
