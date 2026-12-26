"""Calibrated camera views of a car: load, render a template into a view, splat a view back onto the template."""
import json
from pathlib import Path
import numpy as np, cv2

R = Path(__file__).resolve().parents[2]
N = 2048
ORDER = ["auto3", "auto4", "auto2", "auto1"]                       # P217 capture: front 3/4, rear 3/4, front, top


def order(car):
    """View keys, big side views first. A views.json manifest (written by the capture flow) wins."""
    man = R / f"cars/{car}/local/views/views.json"
    if man.is_file():
        d = json.loads(man.read_text(encoding="utf-8"))
        items = d if isinstance(d, list) else (d.get("views") or [])
        rank = {"front 3/4": 0, "rear 3/4": 1, "side": 2, "front": 3, "rear": 4, "overhead": 5, "top": 5}
        items = sorted(items, key=lambda v: rank.get(str(v.get("label", "")).lower(), 6) if isinstance(v, dict) else 6)
        keys = [v["key"] if isinstance(v, dict) else v for v in items]
        keys = [k for k in keys if (R / f"cars/{car}/local/views/{k}.npz").is_file()]
        if keys: return keys
    vd = R / f"cars/{car}/local/views"
    if (vd / "auto1.npz").is_file(): return ORDER
    caps = sorted(p.stem for p in vd.glob("capture-*.npz") if not p.stem.endswith("_raw"))
    return caps


def overhead(car):
    """The top-down capture's key, or None."""
    man = R / f"cars/{car}/local/views/views.json"
    if man.is_file():
        d = json.loads(man.read_text(encoding="utf-8")); items = d if isinstance(d, list) else (d.get("views") or [])
        for v in items:
            if isinstance(v, dict) and str(v.get("label", "")).lower() in ("overhead", "top") and \
                    (R / f"cars/{car}/local/views/{v['key']}.npz").is_file():
                return v["key"]
    return "auto1" if (R / f"cars/{car}/local/views/auto1.npz").is_file() else None


def has_views(car):
    return len(order(car)) >= 2


def load(car, v, pad=40):
    d = np.load(R / f"cars/{car}/local/views/{v}.npz")
    mask = d["mask"] > 128
    ys, xs = np.nonzero(mask)
    x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x1, y1 = min(xs.max() + pad, mask.shape[1]), min(ys.max() + pad, mask.shape[0])
    s = (slice(y0, y1), slice(x0, x1))
    grey = cv2.cvtColor(cv2.imread(str(R / f"cars/{car}/local/views/{v}.png")), cv2.COLOR_BGR2RGB)[s]
    ver = d["verified"][s] > 128 if "verified" in d.files else mask[s]
    uv = np.clip(d["uv"][s], 0, N - 1)          # some captures run past the sheet (grid shifts)
    shade = d["shade"].astype(np.float32)[s]
    # Relative to the well-lit body (75th percentile = 1): klein paints a colour as it should look where the car is
    # lit, brighter than the sim's measured exposure allows (powder blue / 0.7 clips to white).
    lit = float(np.percentile(shade[mask[s]], 75)) if mask[s].any() else 1.0
    return dict(key=v, uv=uv, mask=mask[s], shade=shade / max(lit, 1e-3), grey=grey, verified=ver & mask[s])


def stray(mask):
    """Marked pixels well away from the car: a Windows notification that came up between two test paints counted as paint, and the saved picture
    then held the whole iRacing window (Temerario, 2026-12-25). A wing or mirror that hangs free stays: it is close by."""
    n, c, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((25, 25), np.uint8)))
    if n < 3: return np.zeros(mask.shape, bool)
    x, y, w, h = st[1 + np.bincount(c[mask], minlength=n)[1:].argmax(), :4]; gap = np.maximum.reduce([x - st[:, 0] - st[:, 2], st[:, 0] - x - w, y - st[:, 1] - st[:, 3], st[:, 1] - y - h])
    far = gap > max(.1 * max(w, h), 100); far[0] = False; return far[c]


def trim(npz, png, pad=40):
    """Cut a saved view down to what load() uses, the car itself: a capture is a picture of the whole iRacing window."""
    npz, png = Path(npz), Path(png)
    with np.load(npz) as f: d = dict(f)
    off = stray(d["mask"] > 128)
    for k in ("mask", "verified"):
        if k in d and off.any(): d[k] = np.where(off, 0, d[k]).astype(d[k].dtype)
    ys, xs = np.nonzero(d["mask"] > 128); h, w = d["mask"].shape
    s = (slice(max(ys.min() - pad, 0), min(ys.max() + pad, h)), slice(max(xs.min() - pad, 0), min(xs.max() + pad, w)))
    np.savez_compressed(npz, **{k: v[s] if v.shape[:2] == (h, w) else v for k, v in d.items()}); cv2.imwrite(str(png), cv2.imread(str(png))[s])


GRID = 4   # klein keeps a 2x2 grid; a 3x2 with a spare cell makes it invent extra cars and redraw the views


def load_all(car, limit=GRID):
    """The views the forge grid uses, best first (order()): with a side capture the overhead drops out."""
    return {v: load(car, v) for v in order(car)[:limit]}


def render(view, tex):
    """Template (N,N,3) -> this view, lit by the sim's own shading; background from the grey shot."""
    uv = view["uv"]
    col = cv2.remap(tex.astype(np.float32), uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
    lit = np.clip(col * np.clip(view["shade"], .2, 3)[..., None] * 1.05, 0, 255)
    out = view["grey"].astype(np.float32).copy()
    out[view["mask"]] = lit[view["mask"]]
    return out.astype(np.uint8)


def texel_index(view, ys, xs):
    uv = view["uv"]
    return (np.clip(uv[ys, xs, 1].round().astype(int), 0, N - 1), np.clip(uv[ys, xs, 0].round().astype(int), 0, N - 1))


def silhouette(img):
    """Car = anything not the pale showroom backdrop."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 2] < 190) | (hsv[..., 1] > 60)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def align(tile, view):
    """Klein shifts and rescales the car a little: affine ECC on silhouettes onto the grey shot.
    Returns the aligned tile and the silhouette IoU (below ~0.85 klein moved or replaced the view)."""
    a = silhouette(view["grey"]).astype(np.float32); b = silhouette(tile).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(cv2.GaussianBlur(a, (0, 0), 5), cv2.GaussianBlur(b, (0, 0), 5), warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), None, 5)
    except cv2.error:
        pass
    h, w = a.shape
    tile = cv2.warpAffine(tile, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    b = silhouette(tile) > 0; a = a > 0
    return tile, float((a & b).sum() / max((a | b).sum(), 1))


def grid_layout(views, cell):
    """2x2 (or 2xk) tiling of the grey shots, each fitted into a cell: {key: (x, y, w, h)}."""
    cw, ch = cell; place = {}
    for i, v in enumerate(views):
        g = views[v]["grey"]; s = min(cw / g.shape[1], ch / g.shape[0])
        w, h = int(g.shape[1] * s), int(g.shape[0] * s)
        place[v] = ((i % 2) * cw + (cw - w) // 2, (i // 2) * ch + (ch - h) // 2, w, h)
    return place


def grid_canvas(views, cell, bg=235):
    place = grid_layout(views, cell); rows = -(-len(views) // 2)
    canvas = np.full((rows * cell[1], 2 * cell[0], 3), bg, np.uint8)
    for v, (x, y, w, h) in place.items():
        canvas[y:y + h, x:x + w] = cv2.resize(views[v]["grey"], (w, h), interpolation=cv2.INTER_AREA)
    return canvas, place


def tiles_from_grid(out, views, cell):
    """Cut a generated grid back into per-view tiles, aligned onto each grey shot by structure: {key: (tile, score)}.
    score = edge-structure correlation with the real shot: ~0.5-0.8 kept, ~0 means klein replaced the view."""
    rows = -(-len(views) // 2)
    if out.shape[:2] != (rows * cell[1], 2 * cell[0]):
        out = cv2.resize(out, (2 * cell[0], rows * cell[1]), interpolation=cv2.INTER_CUBIC)
    res = {}
    for v, (x, y, w, h) in grid_layout(views, cell).items():
        g = views[v]["grey"]
        views[v]["detail"] = w / g.shape[1]          # generated pixels per screen pixel: how much klein really drew
        t = cv2.resize(out[y:y + h, x:x + w], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_CUBIC)
        from .register import register
        a, _, score, _ = register(t, views[v], flow=False)
        res[v] = (a, score)
    return res
