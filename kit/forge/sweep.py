"""View-by-view painting. The concept is one full-size picture of the car (the hero). It is wrapped onto the template
and mirrored; each further view is rendered with the paint so far and klein fills only what is still bare. The views
can't contradict each other, which a 2x2 grid of four did (two-tone, chevrons: worst view 46-57%, bench 2026-12-23),
so none of the grid path's votes, vetoes and repairs are needed."""
import hashlib, json, re
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
from . import views as V, transfer as T
from .register import register

KNOWN = .04        # smoothed screen px per texel above which a view's paint is final
MIN_BARE = .01     # share of a view's car pixels still bare below which klein isn't asked


# shortcut: only a plain centre stripe is drawn by code; twin or offset stripes go through klein until a brief needs them
STRIPE = re.compile(r"\b(centre|center|central)[ -]?(line )?stripe", re.I)


NEUTRAL = re.compile(r"\b(gr[ae]y|silver|slate|sand|cream|tan|stone|white)\b", re.I)
FINE = re.compile(r"pin ?stripe|keyline|outline|\bthin\b", re.I)


def hero_prompt(brief, ref, keep):
    return (f"Repaint the race car in image 1 with a professional motorsport livery: {brief}. "
            + ("Take the art direction and colours from image 2. " if ref else "") + keep)


def fill_prompt(brief, keep):
    # The brief stays in: without it klein invented colours (blue and brown on a yellow and black camo, 2026-12-23).
    return ("Image 1 is a race car whose motorsport livery is only partly painted. Finish the livery over the rest of the "
            f"bodywork: {brief}. Continue every stripe and shape seamlessly from the parts already painted, same colours, "
            f"same style and scale. {keep}")


def all_views(car):
    """Every calibrated view, overhead last: it mostly fills what the others leave."""
    views = {v: V.load(car, v) for v in V.order(car)}; k = V.overhead(car)
    if k: views[k] = views.pop(k, None) or V.load(car, k)
    return views


def width(view):
    return 1024 if view["grey"].shape[0] > view["grey"].shape[1] else 1600


def density(view, islands):
    """Screen px per texel, averaged within each panel over ~a shape's width: whole shapes stay with one view."""
    ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs); ins = (islands > 0).astype(np.float32)
    cnt = np.bincount(ty * V.N + tx, None, V.N * V.N).reshape(V.N, V.N).astype(np.float32) * ins
    return cv2.GaussianBlur(cnt, (0, 0), 12) / np.maximum(cv2.GaussianBlur(ins, (0, 0), 12), 1e-3) * ins


def inner(view, edge=5, seam=2, jump=12):
    """The view without its outline and panel borders: a few px of misalignment there puts backdrop or the panel
    behind onto the paint (white slivers on a black and green car)."""
    m = view["mask"]; uv = view["uv"].astype(np.float32); cut = np.zeros(m.shape, np.uint8)
    cut[:, 1:] |= np.abs(np.diff(uv, axis=1)).max(-1) > jump; cut[1:] |= np.abs(np.diff(uv, axis=0)).max(-1) > jump
    ok = (ndi.distance_transform_edt(m) > edge) & (cv2.dilate(cut, np.ones((2 * seam + 1,) * 2, np.uint8)) == 0)
    return dict(view, mask=ok, verified=view["verified"] & ok)


def prefill(view, lb, pal, bare, base, near=25):
    """The view with the paint so far; bare pixels start as body colour, or as the paint next to them. (Left grey, klein
    took grey for a livery colour; started from the nearest paint however far, side colours smeared over the roof.)"""
    ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs)
    px = np.full(view["mask"].shape, -1, np.int32); px[ys, xs] = lb[ty, tx]; px[bare] = -1
    if (px >= 0).any():
        d, i = ndi.distance_transform_edt(px < 0, return_indices=True); px = np.where(d < near, px[i[0], i[1]], base)
    out = view["grey"].astype(np.float32).copy(); m = view["mask"]
    out[m] = np.clip(pal[np.maximum(px, 0)] * np.clip(view["shade"], .2, 3)[..., None] * 1.05, 0, 255)[m]
    return out.astype(np.uint8)


def drop_strays(new, lb, D, view, base, touch=9):
    """klein reads the brief again in every view and drops fresh patches on empty panels. On a mostly plain car, a patch
    that touches nothing painted by an earlier view is not part of the design: back to body colour."""
    ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs); known = D[ty, tx] >= KNOWN
    old = np.zeros(view["mask"].shape, np.uint8); old[ys, xs] = known & (lb[ty, tx] != base)
    art = np.zeros_like(old); art[ys, xs] = known | ((new[ty, tx] >= 0) & (new[ty, tx] != base)); art[ys, xs] &= (old[ys, xs] > 0) | ~known
    comp, _ = ndi.label(cv2.morphologyEx(art, cv2.MORPH_CLOSE, np.ones((touch, touch), np.uint8)))
    keep = np.unique(comp[old > 0]); c = comp[ys, xs]; gone = ~known & (c > 0) & ~np.isin(c, keep)
    out = new.copy(); out[ty[gone], tx[gone]] = base
    return out


def put(lb, D, new, d, mirror, axis, islands=None):
    """Write a view's colours where no earlier view was sure, and mirror them. Where the view shows both sides, the
    half it sees better is copied whole: choosing texel by texel mixed two different halves into blots."""
    w = (D < KNOWN) & (d > D) & (new >= 0)
    if mirror is None: return np.where(w, new, lb), np.where(w, d, D)
    half = np.arange(len(lb))[:, None] < axis / 2; half = half if (d * w * half).sum() >= (d * w * ~half).sum() else ~half
    half = np.repeat(half, lb.shape[1], 1)
    for a, b in getattr(mirror, "twins", ()):            # twin panels lie anywhere on the sheet: each pair decides for itself
        A, B = islands == a, islands == b; first = (d * w)[A].sum() >= (d * w)[B].sum(); half[A] = first; half[B] = not first
    w &= half | ~(mirror(w.astype(np.int8), fill=0) > 0)
    lb = np.where(w, new, lb); D = np.where(w, d, D)
    use = mirror(w.astype(np.int8), fill=0) > 0
    return np.where(use, mirror(lb), lb), np.where(use, mirror(D, fill=0), D)


def centre_stripe(lb, D, islands, mirror, axis, base, lines):
    """A centre stripe is geometry: klein draws it up to 80 texels off centre and bent (bench 2026-12-23), so its colour
    and typical width come from the hero, and it is drawn straight over nose, roof and engine cover, pinstriped if the
    hero has a line colour. Other art on those panels stays."""
    y = np.arange(len(lb))[:, None] - (axis - 1) / 2
    twin = mirror(islands, fill=0); cm = (twin == islands) & (islands > 0)
    n = np.bincount(lb[cm & (lb >= 0)], minlength=len(lines)).astype(float); n[base] = 0; n[np.asarray(lines, bool)] = 0
    if n.max() < 2000: return lb, D
    k = int(n.argmax()); per = ((lb == k) & cm).sum(0); h = float(np.median(per[per > 20])) / 2
    lb, D = lb.copy(), D.copy()
    lb[cm & ((lb == k) | (lb < 0) | np.isin(lb, np.nonzero(lines)[0]))] = base
    lb[cm & (np.abs(y) <= h)] = k
    if np.any(lines): lb[cm & (np.abs(y) > h + 10) & (np.abs(y) <= h + 20)] = int(np.nonzero(lines)[0][0])
    D[cm] = 1.0
    return lb, D


def sweep(car, hero_png, brief, P, islands, seed=11, log=print):
    """Returns (labels, palette, share, tiles, views, structure)."""
    from .pipeline import KEEP, MIN_SCORE
    from .comfy import Comfy
    views = all_views(car); stripe = bool(STRIPE.search(brief))
    # nose, roof and engine cover mirror only for a centre stripe: mirrored, a diagonal slash became a bottle shape
    mirror = T.mirror_fn(car, islands, centre=stripe, twins=True)
    axis = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("mirrors", {}).get("body", {}).get("axis_sum", 0)
    lb = np.full((V.N, V.N), -1, np.int32); D = np.zeros((V.N, V.N), np.float32)
    tiles, score, pal, comfy, used = {}, {}, None, None, set()
    try:
        for i, (v, view) in enumerate(views.items()):
            w = width(view); view["detail"] = min(1.0, w / view["grey"].shape[1])
            if pal is None:
                raw = Image.open(hero_png).convert("RGB")
            else:
                ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs)
                bare = np.zeros(view["mask"].shape, bool); bare[ys, xs] = (D[ty, tx] < KNOWN) & (islands[ty, tx] > 0)
                ask = cv2.morphologyEx(bare.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
                if ask.sum() < MIN_BARE * view["mask"].sum(): log(f"view {i + 1}: already painted"); continue
                src = prefill(view, lb, pal, bare, base); mk = cv2.dilate(ask, np.ones((13, 13), np.uint8)) * 255
                # klein is not deterministic on the GPU: cached by its exact inputs, a rebuild gives the same paint
                h = hashlib.md5(src.tobytes() + mk.tobytes() + f"{fill_prompt(brief, KEEP)}|{seed}|{w}".encode()).hexdigest()[:12]
                f = P / f"step_{i}_{h}.png"; used.add(f)
                if not f.is_file():
                    if comfy is None: comfy = Comfy(log).__enter__()
                    s = Image.fromarray(src)
                    comfy.edit(fill_prompt(brief, KEEP), [s], seed, width=w, init=s, mask=Image.fromarray(mk)).save(f)
                raw = Image.open(f).convert("RGB")
            a, _, sc, _ = register(np.asarray(raw), view, flow=True, smooth=6.0); score[v] = sc
            if sc < MIN_SCORE:
                if pal is None: raise RuntimeError("klein redrew the car in this concept; pick another")
                log(f"view {i + 1}: klein redrew the car, not used"); continue
            tiles[v] = a; core = inner(view)
            if pal is None:                              # the hero fixes the colours: later views drifted to other golds
                pal, share = T.palette({v: a}, {v: core}, neutrals=bool(NEUTRAL.search(brief)),
                                       min_share=.004 if FINE.search(brief) else .012)
                lines = T.line_colours({v: a}, {v: core}, pal)
                if lines.any(): pal = T.true_line_colours({v: a}, {v: core}, pal, lines)
                log("palette: " + ", ".join(f"#{c[0]:02x}{c[1]:02x}{c[2]:02x} {s:.0%}" for c, s in zip(pal, share)))
            vt = T.votes({v: a}, {v: core}, pal, lines=lines)
            new = np.where((vt.sum(0) > .01) & (islands > 0), vt.argmax(0), -1)
            if len(tiles) == 1:
                n = np.bincount(new[new >= 0]); base = int(n.argmax()); plain = n[base] > .65 * n.sum()
            elif plain: new = drop_strays(new, lb, D, view, base)
            lb, D = put(lb, D, new, density(view, islands), mirror, axis, islands)
            if len(tiles) == 1 and mirror is not None and stripe:
                lb, D = centre_stripe(lb, D, islands, mirror, axis, base, lines)
            log(f"view {i + 1}: structure {sc:.2f}, {(D[islands > 0] >= KNOWN).mean():.0%} of the template painted")
    finally:
        if comfy is not None: comfy.__exit__(None, None, None)
    for old in P.glob("step_*.png"):
        if old not in used: old.unlink()
    vt = np.stack([(lb == k).astype(np.float32) for k in range(len(pal))])
    return T.labels(vt, islands, None, speck=1200, lines=lines), pal, share, lines, tiles, views, score
