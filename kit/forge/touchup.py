"""Touch-ups: point at a patch on the board, give it another colour. Works on the finished labels, so klein doesn't run
and nothing else on the car changes."""
import json, shutil
import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
from . import views as V, transfer as T

BOARD_W, GAP = 900, 12          # pipeline.board(): concept | gap | paint, one row per view, a gap under each


def state(L):
    """The build's palette and views, or None for a livery from before touch-ups."""
    f = L / "forge/state.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def locate(views, x, y):
    """Board pixel -> (view key, view x, view y) on the paint side; None off it."""
    x -= BOARD_W + GAP
    if not 0 <= x < BOARD_W: return None
    for v, view in views.items():
        h, w = view["mask"].shape; rh = int(h * BOARD_W / w)
        if 0 <= y < rh: return v, min(int(x * w / BOARD_W), w - 1), min(int(y * h / rh), h - 1)
        y -= rh + GAP
    return None


def region(lb, islands, view, vx, vy, whole_panel=False, mirror=None):
    """Texels of the patch (or whole panel) under a view pixel, and of its twin on the other side. None off the car."""
    if not view["mask"][vy, vx]: return None
    ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs)
    px = np.full(view["mask"].shape, -1, np.int32); px[ys, xs] = lb[ty, tx]; k = px[vy, vx]
    cy, cx = V.texel_index(view, np.array([vy]), np.array([vx]))
    if k < 0 or islands[cy[0], cx[0]] == 0: return None
    if whole_panel: m = islands == islands[cy[0], cx[0]]
    else:                                                       # one patch on screen may cross several panels
        comp, _ = ndi.label(px == k); hit = comp[ys, xs] == comp[vy, vx]
        parts = np.zeros(lb.shape, np.int32); n = 0
        for i in np.unique(islands[ty[hit], tx[hit]]):
            if i == 0: continue
            c, q = ndi.label((islands == i) & (lb == k)); parts[c > 0] = c[c > 0] + n; n += q
        # a piece joins if the click covers most of what this view shows of it: a sliver of mis-mapped pixels at a seam
        # tied a roof patch to a fender's camo (2026-12-23)
        p = parts[ty, tx]; share = np.bincount(p[hit], minlength=n + 1) / np.maximum(np.bincount(p, minlength=n + 1), 1)
        share[0] = 0; m = (share > .5)[parts]
    if mirror is not None: m = m | ((mirror(m.astype(np.int8), fill=0) > 0) & (whole_panel | (lb == k)))
    return m


def recolour(car, L, x, y, colour, whole_panel=False, both=True, log=print):
    """Board pixel (x, y) -> palette colour index, then rebuild. The previous labels are kept for undo()."""
    st = state(L); views = {v: V.load(car, v) for v in st["views"]}; at = locate(views, x, y)
    if at is None: raise RuntimeError("Click on the painted car, on the right-hand side.")
    islands = np.load(V.R / f"cars/{car}/islands.npz")["islands"]; f = L / "forge/labels.npy"; lb = np.load(f).astype(np.int32)
    m = region(lb, islands, views[at[0]], at[1], at[2], whole_panel, T.mirror_fn(car, islands, centre=False, twins=True) if both else None)
    if m is None: raise RuntimeError("That spot isn't paintable bodywork.")
    keep(L); lb[m] = colour; np.save(f, lb.astype(np.int8)); log(f"recoloured {int(m.sum())} texels")
    return rebuild(car, L, log)


def colour_at(car, L, x, y):
    """Palette colour under a board pixel, or None off the painted car."""
    views = {v: V.load(car, v) for v in state(L)["views"]}; at = locate(views, x, y)
    if at is None or not views[at[0]]["mask"][at[2], at[1]]: return None
    ty, tx = V.texel_index(views[at[0]], np.array([at[2]]), np.array([at[1]])); k = int(np.load(L / "forge/labels.npy")[ty[0], tx[0]])
    return k if k >= 0 else None


def set_art(car, L, colour, kind, to=None, log=print):
    """Fill a livery colour, everywhere on the car, with a fade (to = rgb) or a texture (art.TEXTURES); kind None = plain."""
    st = state(L); keep(L)
    st["art"] = [a for a in st.get("art", []) if a["colour"] != colour or (kind and (a["kind"] == "fade") != (kind == "fade"))]
    if kind: st["art"].append({"colour": colour, "kind": kind, **({"to": [int(c) for c in to]} if to is not None else {})})
    (L / "forge/state.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return rebuild(car, L, log)


def set_finish(car, L, colour, name, log=print):
    """Finish of a livery colour everywhere: one of pipeline.MATS."""
    st = state(L); keep(L); st.setdefault("finish", {})[str(colour)] = name
    (L / "forge/state.json").write_text(json.dumps(st, indent=1), encoding="utf-8"); return rebuild(car, L, log)


def set_worn(car, L, amount, log=print):
    """Worn paint over the whole car, 0 (fresh) to 1."""
    st = state(L); keep(L); st["worn"] = float(amount)
    (L / "forge/state.json").write_text(json.dumps(st, indent=1), encoding="utf-8"); return rebuild(car, L, log)


def set_figure(car, L, subject, log=print):
    """Artwork on both sides: another subject, the same one drawn again (subject unchanged), or None for no artwork."""
    st = state(L); keep(L); old = (st.get("figures") or [None])[0]; share = np.argsort(st["share"])[::-1][:2]
    st["figures"] = [{"subject": subject, "seed": old["seed"] + 1 if old and old["subject"] == subject else 1, "on": [st["palette"][k] for k in share]}] if subject else []
    (L / "forge/state.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    return rebuild(car, L, log)


def keep(L):
    """The livery as it is now, for undo()."""
    P = L / "forge"; n = len(list(P.glob("undo_*.npy")))
    shutil.copy2(P / "labels.npy", P / f"undo_{n:03d}.npy"); shutil.copy2(P / "state.json", P / f"undo_{n:03d}.json")


def undo(car, L, log=print):
    old = sorted((L / "forge").glob("undo_*.npy"))
    if not old: raise RuntimeError("Nothing to undo.")
    old[-1].replace(L / "forge/labels.npy"); st = old[-1].with_suffix(".json")
    if st.is_file(): st.replace(L / "forge/state.json")
    return rebuild(car, L, log)


def rebuild(car, L, log=print):
    from .pipeline import finish
    st = state(L); P = L / "forge"; views = {v: V.load(car, v) for v in st["views"]}
    tiles = {v: np.asarray(Image.open(P / f"tile_{i}.png").convert("RGB")) for i, v in enumerate(st["views"])}
    return finish(car, L, np.load(P / "labels.npy").astype(np.int32), st, tiles, views, log)
