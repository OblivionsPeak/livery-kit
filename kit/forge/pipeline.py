"""Forge: brief (+ optional reference picture) -> klein concept, one full-size picture -> view-by-view paint (sweep.py) ->
paint template -> kit recipe -> build -> review board.
python -m kit.forge concept <car> <livery> "<brief>" [--ref image] [--seeds 1,2,3,4]
python -m kit.forge build <car> <livery> <hero.png>   (a grid_*.png from before 2026-12-23 still builds the old way)"""
import json, time
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from .. import livery as livery_dir
from . import views as V, transfer as T, art as A, feature as F, wear as W, geometry as Q, themes

CELL = (960, 540)
KEEP = ("Keep the views, the car's exact shape, camera angles, windows, lights, wheels, tyres and the plain background exactly the same. "
        "Paint only: crisp, clean, flat graphic shapes with sharp edges, solid colours, no chrome, no reflections painted into the design, "
        "no text, no numbers, no sponsor logos, nothing added to the car.")
MIN_SCORE = .3          # structure match below this: klein replaced the view (the P217 overhead, nearly always)


def top_prompt(brief):
    return ("Image 1 is the top-down view of a race car whose livery is only partly painted. Finish the livery over the "
            "whole top of the car - nose, roof, engine cover, fin, wing and sidepod tops - exactly in the design of image 2"
            f" ({brief}): continue every stripe and shape seamlessly, same colours. Keep the parts already painted. {KEEP}")


def top_pass(car, views, tiles, pal, islands, grid_img, brief, P, lines, seeds=(5, 6), log=print):
    """Second klein pass for the overhead, which the grid can't keep: render the paint so far into the calibrated top
    view and let klein finish it with the chosen concept as reference. A seed is used only if it keeps the paint the
    other views already decided (consistency where they saw well) - otherwise top surfaces stay as the fill left them."""
    key = V.overhead(car)
    if not key or key in tiles: return tiles, None
    view = V.load(car, key)
    vt = T.votes(tiles, views, pal, lines=lines)
    lb = T.labels(vt, islands, T.mirror_fn(car, islands), lines=lines)
    paint = pal[np.maximum(lb, 0)].astype(np.uint8)
    img = V.render(view, paint); Image.fromarray(img).save(P / "top_in.png")
    best = np.max(np.stack([view_density(views[v]) for v in tiles]), 0)
    ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs)
    sure = np.zeros(view["mask"].shape, bool); sure[ys, xs] = best[ty, tx] > .4       # well seen by the grid views
    sure &= view["verified"]
    Pl = T.lab(pal[None])[0]
    near = lambda im: np.sqrt((((T.lab(T.albedo(im, view))[..., None, :] - Pl) * T.W) ** 2).sum(-1)).argmin(-1)
    want = near(img)
    from .comfy import Comfy
    from .register import register
    w = 1024 if img.shape[0] > img.shape[1] else 1600
    # klein on the GPU is not deterministic for a fixed seed (same top_in, different top_5 between builds, 2026-12-23):
    # cache each raw output by its exact inputs so rebuilding the same concept gives the same paint
    import hashlib
    raw = {}
    for s in seeds:
        h = hashlib.md5(img.tobytes() + np.asarray(grid_img).tobytes() + f"{top_prompt(brief)}|{s}|{w}".encode()).hexdigest()[:12]
        raw[s] = P / f"top_raw_{s}_{h}.png"
    todo = [s for s in seeds if not raw[s].is_file()]
    if todo:
        for old in P.glob("top_raw_*.png"):
            if old not in raw.values(): old.unlink()
        with Comfy(log) as c:
            for s in todo:
                c.edit(top_prompt(brief), [Image.fromarray(img), grid_img], s, width=w).save(raw[s])
    best_seed = None
    if True:
        for s in seeds:
            out = np.asarray(Image.open(raw[s]).convert("RGB"))
            a, _, score, _ = register(out, view, flow=True, smooth=6.0)   # klein edited our own render: same structure, flow is safe
            view["detail"] = min(1.0, w / img.shape[1])
            keep = float((near(a) == want)[sure].mean()) if sure.any() else 0.0
            Image.fromarray(a).save(P / f"top_{s}.png")
            log(f"top view seed {s}: structure {score:.2f}, keeps the painted parts {keep:.0%}")
            if score >= MIN_SCORE and keep >= .8 and (best_seed is None or keep > best_seed[0]):
                best_seed = (keep, s, a)
    if best_seed is None:
        log("top view: no seed kept the paint; top surfaces left as filled"); return tiles, None
    views[key] = view; tiles = {**tiles, key: best_seed[2]}
    return tiles, key


def complete_prompt(brief):
    return ("A top-down view of a race car wearing exactly the livery shown on the car in image 1: "
            f"{brief}. Continue every stripe and shape seamlessly across the whole body. {KEEP}")


def concept(car, livery, brief, ref=None, seeds=(1, 2, 3, 4), log=print, faults=(), logos=None):
    """One full-size picture of the car per seed (hero_<seed>.png); build() paints the rest of the car from it."""
    from .comfy import Comfy
    from .sweep import hero_prompt, width
    from . import layout as Y
    L = livery_dir(V.R, livery, car); P = L / "forge"; P.mkdir(parents=True, exist_ok=True)
    key = V.order(car)[0]; view = V.load(car, key); refim = Image.open(ref) if ref else None
    (P / "brief.json").write_text(json.dumps({"car": car, "brief": brief, "reference": str(ref) if ref else None, "view": key}, indent=1), encoding="utf-8")
    for w in A.unknown(F.plan(brief)[0]): log(f"WARNING: no colour called '{w}' here; add it to art.NAMES or use another word")
    if said := themes.plan(brief)[1]: log(f"theme read as: {said}")
    if ref and Y.flat(*Q.plan(F.plan(W.plan(brief)[0])[0])): log("the brief says it all: drawn by Forge itself, reference picture not used"); ref = None          # klein's try at it would only be traced back worse
    if not ref and (outs := layouts(car, P, brief, seeds, view, log, faults, logos)): return outs
    outs = []; drawn = A.plan(Q.plan(F.plan(W.plan(brief)[0])[0])[0])[0]          # fades and textures are drawn by code, klein paints them as one flat colour
    with Comfy(log) as c:
        for s in seeds:
            t = time.time()
            im = c.edit(hero_prompt(drawn, ref, KEEP), [Image.fromarray(view["grey"])] + ([refim] if refim else []), s, width=width(view))
            f = P / f"hero_{s}.png"; im.save(f); outs.append(f)
            log(f"seed {s}: {time.time() - t:.0f}s")
    return outs


def layouts(car, P, brief, seeds, view, log=print, faults=(), logos=None):
    """The concept pictures of a brief that leaves the layout open: the car in its template's own patterns, one per seed, no model needed. [] if it doesn't."""
    from . import layout as Y, logos as G
    from .space import xyz
    words, subjects = F.plan(W.plan(brief)[0]); words, shapes_ = Q.plan(words); pats = Y.load(car)
    if name := Y.flat(words, shapes_):          # nothing in it for klein
        f = P / f"hero_{seeds[0]}.png"; Image.fromarray(V.render(view, np.full((V.N, V.N, 3), A.rgb(name), np.uint8))).save(f); b = json.loads((P / "brief.json").read_text(encoding="utf-8")); b.update(layouts={f.name: -1}, flat=A.rgb(name))
        (P / "brief.json").write_text(json.dumps(b, indent=1), encoding="utf-8"); log(f"{name} body, everything else drawn by Forge itself"); return [f]
    if pats is None or not Y.wanted(brief, words, shapes_): return []
    islands = np.load(V.R / f"cars/{car}/islands.npz")["islands"]; X = xyz(car, islands, log); cols = Y.colours(words, subjects); m = Y.NUMBER.search(brief); vs = {k: V.load(car, k) for k in V.order(car)}
    if m and int(m[1]) >= len(pats): raise ValueError(f"there is no layout {m[1]} for this car: 0 to {len(pats) - 1}")
    figs, sheets = [], []; run = F.big(brief) and F.flank(car, X, islands)
    for s in subjects:          # drawn before the layout is chosen: only then can it be chosen to suit the artwork
        g = {"subject": s, "seed": seeds[0], "on": [[int(c) for c in x] for x in cols[:2]], "faults": list(faults), **({"run": True} if run else {})}
        try: sheets.append(F.wrap(F.draw(s, g["on"], P, g["seed"], log, faults, run), car, X, islands, log=log, whole=F.whole(s), big=run)[0]); figs.append(g)
        except RuntimeError as e: log(f"artwork left out of the choice: {e}")
    order = [int(m[1])] if m else Y.rank(pats, islands, X, f"{brief}|{seeds[0]}", bool(subjects), grades(car, pats, islands, X, [A.shine(c, f) for c, f in zip(cols, map(finishes(A.plan(words)[0], np.array(cols, np.uint8), (3, 2, 1)).get, range(3)))], Y.lone(words), sheets, G.placed(logos) if logos else ()), Y.borrowed(words, subjects)); outs, used = [], {}
    for s, i in zip(seeds, order):
        lb, pal = Y.sheet(pats[i], islands, X, cols, vs, car, Y.lone(words)); f = P / f"hero_{s}.png"; Image.fromarray(V.render(view, pal[np.maximum(lb, 0)])).save(f); outs.append(f); used[f.name] = i
    b = json.loads((P / "brief.json").read_text(encoding="utf-8")); b["layouts"] = used; b.update({"figures": figs} if figs else {}); (P / "brief.json").write_text(json.dumps(b, indent=1), encoding="utf-8")
    log("layouts from the car's template: " + ", ".join(map(str, used.values())) + " (patterns and artwork are added in the build)"); return outs


def grades(car, pats, islands, X, cols, lone, sheets, marks=()):
    """judge.grade() per layout in these colours, or None where the template's number places are not set up."""
    from . import judge as J, layout as Y
    if not J.places(car)["numbers"] and not marks: return None
    fig = sheets[0] if sheets else None; out = []
    for p in pats:
        lb, pal = Y.sheet(p, islands, X, cols, lone=lone, rough=True); rgb = pal[np.maximum(lb, 0)]
        if fig is not None: a = fig[..., 3:] / 255; rgb = (rgb * (1 - a) + fig[..., :3] * a).astype(np.uint8)
        out.append(J.grade(J.measure(car, rgb, fig, marks=marks, dark=True)))
    return out


def alone(L):
    """Did Forge draw this one without klein?"""
    f = L / "forge/state.json"; return f.is_file() and json.loads(f.read_text(encoding="utf-8")).get("layout") == -1


def auto(car, livery, brief, log=print, seeds=(1, 2), logos=None):
    """Brief -> finished paint with nobody watching: one try, judged, and at most one revision. The better of the two is what comes back."""
    from . import judge as J, logos as G
    tries = []
    for n, s in enumerate(seeds):
        name = livery + ("" if n == 0 else "-rev"); L = build(car, name, concept(car, name, brief, seeds=(s,), log=log, faults=tries[-1][3] if tries else (), logos=logos)[0], log=log, logos=logos)
        f = L / "art/forge_figure0.png"; m = J.measure(car, np.asarray(Image.open(L / "out/car.tga").convert("RGB")), np.asarray(Image.open(f).convert("RGBA")) if f.is_file() else None, any(map(F.whole, F.plan(brief)[1])), G.placed(logos, L) if logos else ())
        m["faults"] += [r["kind"] for r in json.loads((L / "forge/inspect.json").read_text(encoding="utf-8")) if r["kind"] == "artwork missing"]; m["grade"] = J.grade(m); (L / "forge/judge.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        log(f"judged {name}: {m['grade']:.2f}, " + ("; ".join(m["faults"]) or "nothing wrong") + (f" ({', '.join(m['hard'])})" if m.get("hard") else "")); tries.append((m["grade"] - .1 * n, -n, L, m["faults"]))          # a revision has to be clearly better
        if not m["faults"] or alone(L) and not (F.plan(brief)[1] and any("artwork" in f for f in m["faults"])): break          # drawn by code alone, a second try is the same car
    return max(tries)[2]


def score_hero(car, png):
    """Cheap pre-build check: how much of the real car's structure klein kept (below MIN_SCORE it redrew the car)."""
    from .register import register
    return register(np.asarray(Image.open(png).convert("RGB")), V.load(car, V.order(car)[0]))[2]


def view_density(view):
    """Screen pixels landing per texel, smoothed: how squarely and closely this view sees each spot."""
    ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs)
    cnt = np.bincount(ty * V.N + tx, None, V.N * V.N).reshape(V.N, V.N).astype(np.float32)
    return cv2.GaussianBlur(cnt, (0, 0), 6)


# Off by default: klein inpainting the overhead invents patches that were never in the concept. Unseen texels
# take their mirror twin, then the nearest seen texel of the same panel, which reads cleaner.
def complete(car, views, tiles, missing, pal, islands, grid_img, brief, P, comfy, seed=7, log=print):
    """Views klein replaced (usually the overhead): render the paint so far into that view, grey where the kept views
    saw the surface poorly, and let klein inpaint only those parts with the concept as style reference."""
    vt = T.votes(tiles, views, pal)
    lb = T.labels(vt, islands, T.mirror_fn(car, islands))
    paint = pal[np.maximum(lb, 0)].astype(np.uint8)
    best = np.max(np.stack([view_density(views[v]) for v in tiles]), 0)
    for v in missing:
        view = views[v]; d = view_density(view)
        need = (d > 1.6 * best) & (islands > 0)
        ys, xs = np.nonzero(view["mask"]); ty, tx = V.texel_index(view, ys, xs)
        px = np.zeros(view["mask"].shape, bool); px[ys, xs] = need[ty, tx]
        px = cv2.morphologyEx(px.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        px = (cv2.dilate(px, np.ones((7, 7), np.uint8)) > 0) & view["mask"]
        if px.mean() < .002:
            continue
        img = V.render(view, paint); img[px] = view["grey"][px]
        Image.fromarray(img).save(P / f"complete_{v}_in.png")
        w = 1024 if img.shape[0] > img.shape[1] else 1600
        out = np.asarray(comfy.edit(complete_prompt(brief), [grid_img], seed, width=w, init=Image.fromarray(img),
                                    mask=Image.fromarray(px.astype(np.uint8) * 255), denoise=.9))
        from .register import register
        a, _, score, _ = register(out, view, flow=False)
        Image.fromarray(a).save(P / f"complete_{v}.png")
        log(f"completed {v}: {px.mean():.0%} of the view inpainted, structure match {score:.2f}")
        if score >= MIN_SCORE:
            tiles[v] = a
    return tiles


MATS = {"gloss": [0, 40, 16],       # spec: R metallic, G roughness, B clearcoat (16 = shiniest, 255 = none)
        "satin": [0, 110, 120], "matte": [0, 190, 255], "metallic": [200, 60, 16], "chrome": [255, 12, 16]}
# colour words a brief uses -> rough sRGB, to find which palette colour a finish word belongs to
NAMED = A.NAMES


def finishes(brief, pal, share=None):
    """Finish per palette colour from the brief ("matte black body, metallic gold stripe"): a finish word followed or
    preceded (within two words) by a colour word goes to the palette colour nearest that colour. Default gloss."""
    import re
    words = re.findall(r"[a-z]+", (brief or "").lower()); out = {}
    syn = {"glossy": "gloss", "flat": "matte", "matt": "matte", "satin": "satin", "metallic": "metallic", "metal": "metallic",
           "chrome": "chrome", "gloss": "gloss", "matte": "matte"}
    for i, w in enumerate(words):
        f = syn.get(w)
        if not f: continue
        after = words[i + 1:i + 4]
        if share is not None and any(x in ("body", "base", "bodywork") for x in after):
            out.setdefault(int(np.argmax(share)), f); continue          # "matte blue body": the body colour
        near = [x for x in words[i + 1:i + 3] + words[max(i - 2, 0):i][::-1] if x in NAMED]
        if not near: continue
        out.setdefault(_named_colour(near[0], pal), f)
    return out


def _named_colour(name, pal):
    """Palette index a colour word means: nearest hue (within 60 deg) among chromatic colours, neutral words by
    lightness among the low-chroma colours, else nearest in Lab."""
    P = T.lab(np.asarray(pal, np.uint8)[None])[0]; c = T.lab(np.asarray([[NAMED[name]]], np.uint8))[0, 0]
    chroma = np.hypot(P[:, 1], P[:, 2])
    if np.hypot(c[1], c[2]) < 12:
        cand = np.nonzero(chroma < 15)[0]
        if len(cand): return int(cand[np.argmin(np.abs(P[cand, 0] - c[0]))])
    else:
        hue = np.degrees(np.arctan2(P[:, 2], P[:, 1])); h0 = np.degrees(np.arctan2(c[2], c[1]))
        dh = np.where(chroma > 8, np.abs((hue - h0 + 180) % 360 - 180), 999)
        if dh.min() < 60: return int(np.argmin(dh))
    return int(np.argmin(((P - c) ** 2).sum(1)))


def build(car, livery, grid_png, log=print, fill_missing=False, reuse_complete=False, logos=None, top=True):
    from ..engine import Build
    L = livery_dir(V.R, livery, car); P = L / "forge"; P.mkdir(parents=True, exist_ok=True); (L / "art").mkdir(exist_ok=True)
    brief = json.loads((P / "brief.json").read_text(encoding="utf-8")) if (P / "brief.json").is_file() else {}
    if Path(grid_png).name.startswith("hero_"): return build_sweep(car, L, P, grid_png, brief, logos, log)
    views = V.load_all(car)
    grid_img = Image.open(grid_png).convert("RGB")
    got = V.tiles_from_grid(np.asarray(grid_img), views, CELL)
    tiles = {v: t for v, (t, s) in got.items() if s >= MIN_SCORE}
    missing = [v for v in views if v not in tiles]
    log("structure match: " + ", ".join(f"{v} {s:.2f}{'' if s >= MIN_SCORE else ' (replaced by klein)'}" for v, (_, s) in got.items()))
    if not tiles: raise RuntimeError("klein moved every view; try another seed")
    pal, share = T.palette(tiles, views)
    log("palette: " + ", ".join(f"#{c[0]:02x}{c[1]:02x}{c[2]:02x} {s:.0%}" for c, s in zip(pal, share)))
    islands = np.load(V.R / f"cars/{car}/islands.npz")["islands"]
    if missing and reuse_complete:       # tuning the transfer: reuse the last completion instead of regenerating
        for v in missing:
            f = P / f"complete_{v}.png"
            if f.is_file(): tiles[v] = np.asarray(Image.open(f).convert("RGB"))
    elif missing and fill_missing:
        from .comfy import Comfy
        with Comfy(log) as c:
            tiles = complete(car, views, tiles, missing, pal, islands, grid_img, brief.get("brief", ""), P, c, log=log)
    lines = T.line_colours(tiles, views, pal)
    if lines.any():
        fixed = T.true_line_colours(tiles, views, pal, lines)
        for a, b in zip(pal[lines], fixed[lines]):
            if (a != b).any(): log(f"line colour #{a[0]:02x}{a[1]:02x}{a[2]:02x} is really #{b[0]:02x}{b[1]:02x}{b[2]:02x}")
        pal = fixed
    tk = None
    if top:
        tiles, tk = top_pass(car, views, tiles, pal, islands, grid_img, brief.get("brief", ""), P, lines, log=log)
    if lines.any(): log("line colours: " + ", ".join(f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}" for c in pal[lines]))
    vt = T.votes(tiles, views, pal, lines=lines, fill_only=(tk,) if tk else ())
    more = T.thin_colours(vt, islands) & ~lines
    if more.any():
        lines = lines | more            # protected from speck clean-up only; boosting its votes flooded dark panels navy
        log("thin on the texture, kept as lines: " + ", ".join(f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}" for c in pal[more]))
    lb = T.labels(vt, islands, T.mirror_fn(car, islands), lines=lines)
    base = int(np.argmax([(lb == k).sum() for k in range(len(pal))]))
    lb = T.bandify(lb, islands, base, set(np.nonzero(lines)[0].tolist()))
    lb = T.drop_guesses(lb, islands, np.max(np.stack([view_density(views[v]) for v in tiles]), 0), base)
    grid = {v: t for v, t in tiles.items() if v != tk}            # the concept's own views, without the top pass
    gseen = np.max(np.stack([view_density(views[v]) for v in grid]), 0)
    gvt = T.votes(grid, views, pal, lines=lines)
    if top and tk:
        lb = T.grid_veto(lb, islands, car, base, gvt, gseen, log=log)
    line_set = set(np.nonzero(lines)[0].tolist())
    lb = T.centre_line(lb, islands, car, base, line_set)
    lb = T.keylines(lb, vt, islands, base, line_set, T.mirror_fn(car, islands))
    from . import inspect as I
    seen_by = dict(views); ok_ = V.overhead(car)
    if ok_ and ok_ not in seen_by: seen_by[ok_] = V.load(car, ok_)      # the overhead shows how top pieces join up
    lb, report = I.run(lb, car, islands, base, gvt, gseen, line_set, views=seen_by, log=log)
    np.save(P / "labels.npy", lb.astype(np.int8))
    write_recipe(car, L, lb, pal, share, islands, grid_png, brief, lines)
    if logos:                          # optional: borrow an existing livery's logo placements (logos.packs(car))
        from . import logos as G
        G.apply(L, logos, lb, pal, log=log)
    Build(V.R, L, log=lambda *a: None).run()
    ag = T.agreement(tiles, views, pal, np.asarray(Image.open(L / "out/car.tga").convert("RGB")))
    score = float(np.mean(list(ag.values())))
    log("paint matches concept: " + ", ".join(f"{v} {a:.0%}" for v, a in ag.items()) + f"  (mean {score:.0%})")
    drift = {v: a for v, a in ag.items() if a < .85}
    if drift: log("self-check: views drifting from the concept: " + ", ".join(f"{v} {a:.0%}" for v, a in drift.items()))
    report += [{"kind": "view drifts from concept", "view": v, "match": round(a, 3), "left": True} for v, a in drift.items()]
    (P / "inspect.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    (P / "score.json").write_text(json.dumps({"grid": str(grid_png), "agreement": ag, "mean": score,
                                             "structure": {v: s for v, (_, s) in got.items()}}, indent=1), encoding="utf-8")
    shown = {v: (tiles.get(v, got[v][0] if v in got else None), got[v][1] if v in got else 1.0) for v in views if v in tiles or v in got}
    b = board(car, L, shown, views)
    log(f"built {L / 'out/car.tga'}; board {b}")
    return L


def numbers(car, islands, log=print):
    """Where the sim draws the race numbers, with a little room: nets and bolts stay off."""
    from .judge import boxes
    from .space import xyz
    b = boxes(car, islands, xyz(car, islands, log)); return cv2.dilate(np.logical_or.reduce(b).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0 if b else None


def build_sweep(car, L, P, hero_png, brief, logos=None, log=print):
    """Paint from a single full-size concept picture, view by view (sweep.py)."""
    from .sweep import sweep
    islands = np.load(V.R / f"cars/{car}/islands.npz")["islands"]; words, worn = W.plan(brief.get("brief", "")); words, figures = F.plan(words); full = words; words, shapes_ = Q.plan(words)
    at = brief.get("layouts", {}).get(Path(hero_png).name)
    if at is not None:                  # the layout is a pattern out of the car's template: exact edges, nothing to read off a picture
        from . import layout as Y
        from .space import xyz
        views = {k: V.load(car, k) for k in V.order(car)}; structure = {k: 1.0 for k in views}
        lb, pal = Y.sheet(Y.load(car)[at], islands, xyz(car, islands, log), Y.colours(Y.NUMBER.sub("", words), figures), views, car, Y.lone(Y.NUMBER.sub("", words))) if at >= 0 else (np.where(islands > 0, 0, -1), np.array([brief["flat"]], np.uint8)); lines = np.zeros(len(pal), bool); at >= 0 and log(f"layout {at} from the car's template")
        tiles = {k: V.render(v, pal[np.maximum(lb, 0)]) for k, v in views.items()}; share = [float((lb == k).sum()) / max((lb >= 0).sum(), 1) for k in range(len(pal))]
    else: lb, pal, share, lines, tiles, views, structure = sweep(car, hero_png, A.plan(words)[0], P, islands, log=log)
    for old in [*P.glob("undo_*"), *P.glob("tile_*.png")]: old.unlink()          # touch-ups belong to the paint they were made on
    from . import shapes
    from .space import xyz
    raw = (lb,); exact = []; drawn = None
    if at is not None: lb, pal, lines = shapes.paint_parts(lb, pal, lines, xyz(car, islands, log), islands, words, log); exact = list(range(len(pal)))
    else:
        was = pal; lb, pal, lines = shapes.snap(lb, pal, lines, full, A.plan(words)[1], share, log)
        drawn = [[[int(c) for c in p], [int(c) for c in pal[np.bincount(lb[raw[0] == k]).argmax()]]] for k, p in enumerate(was) if (raw[0] == k).any()]; raw = (lb, pal, lines, share)
        try: lb, pal, lines = shapes.clean(lb, pal, lines, xyz(car, islands, log), islands, words, log)
        except (RuntimeError, ValueError, cv2.error, np.linalg.LinAlgError) as e: lb, pal, lines, _ = raw; log(f"shapes left as klein drew them ({e})")
    if shapes_:
        lb, pal, lines, more = Q.draw(lb, pal, lines, shapes_, xyz(car, islands, log), islands, words, log, numbers(car, islands, log)); exact = sorted({*exact, *more})
        lb, pal, lines = shapes.paint_parts(lb, pal, lines, xyz(car, islands, log), islands, words, log)
    share = [float((lb == k).sum()) / max((lb >= 0).sum(), 1) for k in range(len(pal))]
    np.save(P / "labels.npy", lb.astype(np.int8)); np.save(P / "undo_000.npy", raw[0].astype(np.int8))      # "undo" goes back to klein's own edges
    for i, t in enumerate(tiles.values()): Image.fromarray(t).save(P / f"tile_{i}.png")
    st = {"hero": str(hero_png), "brief": brief, "logos": logos, "views": list(tiles), "palette": np.asarray(pal).tolist(),
          "share": [float(x) for x in share], "lines": [bool(x) for x in lines], "structure": structure, "worn": worn, "exact": exact, "layout": at, "drawn": drawn,
          "art": A.settle(A.plan(words)[1], pal, 0 if at is not None else int(np.bincount(lb[lb >= 0]).argmax())),
          "figures": (brief.get("figures") if at is not None else None) or [{"subject": s, "seed": 1, "on": [[int(c) for c in x] for x in pal[np.argsort(share)[::-1][:2]]]} for s in figures]}
    if at is not None and len(pal) > 1 and np.array_equal(pal[1], A.quiet(pal[0])):          # the close shade ends in the same colour as the body
        st["art"] += [{**a, "colour": 1} for a in st["art"] if a["kind"] == "fade" and a["colour"] == 0]
    if (at is None or not brief.get("figures")) and F.big(brief.get("brief", "")):
        for g in st["figures"]: g["run"] = F.flank(car, xyz(car, islands, log), islands)
    if figures and not shapes_ and not st["art"] and A.bare(words, brief.get("brief", "")):
        k = 0 if at is not None else int(np.bincount(lb[lb >= 0]).argmax()); st["art"] = [{"colour": k, "kind": "topo", "to": A.quiet(pal[k]), "quiet": True}]; log("nothing on the body beside the artwork: quiet contour lines added")
    said = finishes(A.plan(words)[0], pal, share)          # "metallic gold contour lines, gold mirrors": all the gold is metallic
    for a in st["art"]:
        if a.get("finish") and a.get("to"):
            d = np.linalg.norm(T.lab(np.asarray(pal, np.uint8)[None])[0] - T.lab(np.array([[a["to"]]], np.uint8))[0, 0], axis=1); k = int(d.argmin())
            if d[k] < 30 and k != a["colour"] and k not in said: st.setdefault("finish", {})[str(k)] = a["finish"]
    for f in ("state.json", "undo_000.json"): (P / f).write_text(json.dumps(st, indent=1), encoding="utf-8")
    finish(car, L, lb, st, tiles, views, log)
    if logos:          # judged on the finished paint: fades decide what a logo stands on
        from . import logos as G
        look = lambda: np.asarray(Image.open(L / "out/car.tga").convert("RGB")); was = look(); marks = G.placed(logos, L); lb2, names = G.repaint(lb, pal, islands, was, marks)
        if lb2 is not None:
            from . import layout as Y
            lb2 = Y.blend(lb2, islands, {k: V.load(car, k) for k in V.order(car)}, Y.twins(car, islands))          # hatches in a repainted hood go with it
            log("the shape under " + ", ".join(names) + " changes colour: the logo could not be read"); np.save(P / "labels.npy", lb2.astype(np.int8)); finish(car, L, lb2, st, tiles, views, log)
            if G.survey(look(), G.placed(logos, L))[0] <= G.survey(was, marks)[0]: log("no better: taken back"); np.save(P / "labels.npy", lb.astype(np.int8)); finish(car, L, lb, st, tiles, views, log)
    return L


def finish(car, L, lb, st, tiles, views, log=print):
    """Labels -> recipe, optional logos, paint, score and board. Shared by a build and a touch-up."""
    from ..engine import Build
    P = L / "forge"; pal = np.array(st["palette"], np.uint8); report = []; islands = np.load(V.R / f"cars/{car}/islands.npz")["islands"]
    drawn = []
    for g in st.get("figures") or []:
        from .space import xyz
        try: a, rim = F.wrap(F.draw(g["subject"], g["on"], P, g["seed"], log, g.get("faults", ()), g.get("run", False)), car, xyz(car, islands, log), islands, log=log, whole=F.whole(g["subject"]), big=g.get("run", False))
        except RuntimeError as e: log(f"artwork left out: {e}"); report.append({"kind": "artwork missing", "art": g["subject"], "left": True}); continue
        drawn.append((g["subject"], a)); body = int(np.bincount(lb[lb >= 0]).argmax()); c = F.ring(a, pal, body, [i["to"] for i in st.get("art") or [] if i["kind"] == "fade" and i["colour"] == body])
        if c is not None:
            log(f"outline round the artwork: #{c[0]:02x}{c[1]:02x}{c[2]:02x}")
            if c not in pal.tolist(): pal = np.vstack([pal, c]).astype(np.uint8); st = {**st, "share": [*st["share"], 0.], "lines": [*st["lines"], False]}
            body = pal.tolist().index(c); st = {**st, "exact": sorted({*st.get("exact", ()), body})}
        if g.get("run") and c is None: rim = F.needed(rim, a, lb, pal)
        lb = np.where((rim > 0) & (lb >= 0), body, lb)
    said = A.plan(F.plan(W.plan(st["brief"].get("brief", ""))[0])[0])[0]          # "metallic gold contour lines" is not about a palette colour
    write_recipe(car, L, lb, pal, st["share"], islands, st["hero"], {**st["brief"], "finish_words": said}, np.array(st["lines"], bool), {int(k): v for k, v in st.get("finish", {}).items()}, st.get("exact", ()))
    if (st.get("layout") if st.get("layout") is not None else -1) >= 0:
        from . import layout as Y
        from .space import xyz
        f = L / "recipe.json"; rec = json.loads(f.read_text(encoding="utf-8")); e = Y.edges(car, st["layout"], Y.load(car)[st["layout"]], lb, islands, xyz(car, islands, log), [rec["materials"][f"c{k}"]["colour"] for k in range(len(pal))])
        if e is not None:
            e = A.past(e, islands); Image.fromarray(e.repeat(2, 0).repeat(2, 1)).save(L / "art/forge_edges.png")          # at the engine's own size: enlarged by it, single pixels grew halos
            rec.setdefault("art", {})["edges"] = {"file": "art/forge_edges.png"}; rec["steps"].append({"op": "texture", "note": "soft edges", "art": "edges"}); f.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    sheen = {}; fin = {**finishes(said, pal, st["share"]), **{int(k): v for k, v in st.get("finish", {}).items()}}; metal = any(f in ("metallic", "chrome") for f in fin.values())
    if st.get("art"):
        from .space import xyz
        paint = np.array([A.mirror(c) if fin.get(k) == "chrome" else c for k, c in enumerate(pal.tolist())], np.uint8)
        lines_ = [{"finish": "gloss", **a, **({"to": A.etched(pal[a["colour"]])} if a.get("quiet") else {})} if fin.get(a["colour"]) == "chrome" and a["kind"] != "fade" and a.get("to") else a for a in st["art"]]          # lines as shiny as the mirror would vanish in it
        f = L / "recipe.json"; rec = json.loads(f.read_text(encoding="utf-8")); files = A.write(lines_, lb, paint, xyz(car, islands, log), L / "art", sheen)
        rec["art"] = {**rec.get("art", {}), **{f"forge_c{k}": {"file": f"art/{p.name}"} for k, p in files.items()}}
        rec["steps"] += [{"op": "texture", "note": f"art inside colour {k}", "art": f"forge_c{k}", "material": f"c{k}"} for k in files]
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8"); log("art: " + ", ".join(f"{a['kind']} in colour {a['colour']}" for a in st["art"]))
    if drawn:
        f = L / "recipe.json"; rec = json.loads(f.read_text(encoding="utf-8"))
        for n, (what, a) in enumerate(drawn):
            Image.fromarray(A.past(a, islands)).save(L / f"art/forge_figure{n}.png"); rec.setdefault("art", {})[f"figure{n}"] = {"file": f"art/forge_figure{n}.png"}
            rec["steps"].append({"op": "texture", "note": what, "art": f"figure{n}"})
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    from . import plates, logos as G
    from .space import xyz
    f = L / "recipe.json"; rec = json.loads(f.read_text(encoding="utf-8")); plate = plates.sheet(car, islands, xyz(car, islands, log), G.beneath(L, rec, lb, pal), [*pal.tolist(), *(a["to"] for a in st.get("art") or [] if a["kind"] == "fade")])
    if plate is not None:
        Image.fromarray(plate).save(L / "art/forge_plates.png"); rec.setdefault("art", {})["plates"] = {"file": "art/forge_plates.png"}; rec["steps"].append({"op": "texture", "note": "number panels", "art": "plates"})
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8"); log("panels under the race numbers: the paint hid them")
    if sheen or st.get("worn") or drawn or metal:
        f = L / "recipe.json"; rec = json.loads(f.read_text(encoding="utf-8")); sp = np.zeros(lb.shape + (4,), np.float32)
        for name, t in sheen.items(): sp[..., :3] = np.where(t[..., None] > 0, MATS[name], sp[..., :3]); sp[..., 3] = np.maximum(sp[..., 3], t)
        if metal:                       # panels never seen in our colour may take the finish without it: the 963's engine vents mirrored the sky blue
            from .space import xyz
            un = (lb >= 0) & np.isnan(xyz(car, islands, log)[..., 0]); sp[un] = [*MATS["gloss"], 1]
        for a in [a for _, a in drawn] + [plate] * (plate is not None): t = a[..., 3:].astype(np.float32) / 255; sp = np.dstack([np.where(t > 0, MATS["gloss"], sp[..., :3]), np.maximum(sp[..., 3:], t)])          # artwork is gloss, whatever it lies on
        if st.get("worn"):
            from .space import xyz
            col, w = W.sheets(xyz(car, islands, log), islands, st["worn"]); Image.fromarray(A.past(col, islands)).save(L / "art/forge_worn.png")
            rec.setdefault("art", {})["worn"] = {"file": "art/forge_worn.png"}; rec["steps"].append({"op": "texture", "note": "worn paint", "art": "worn"})
            a, b = w[..., 3:].astype(np.float32) / 255, sp[..., 3:]; k = a + b * (1 - a); sp = np.dstack([(w[..., :3] * a + sp[..., :3] * b * (1 - a)) / np.maximum(k, 1e-4), k])
        sp = A.past(sp, islands); Image.fromarray(np.dstack([sp[..., :3], sp[..., 3] * 255]).clip(0, 255).astype(np.uint8)).save(L / "art/forge_spec.png"); rec["spec_sheet"] = "art/forge_spec.png"
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8"); (sheen or st.get("worn")) and log("finish: " + ", ".join([f"{k} lines" for k in sheen] + ([f"worn {st['worn']:.0%}"] if st.get("worn") else [])))
    if st["logos"]:
        from . import logos as G
        G.apply(L, st["logos"], lb, pal, rgb=G.beneath(L, json.loads((L / "recipe.json").read_text(encoding="utf-8")), lb, pal), log=log)
    Build(V.R, L, log=lambda *a: None).run()
    # klein's pictures hold flat colours: art inside a colour is no mismatch
    ag = T.agreement(tiles, views, pal, np.asarray(Image.open(L / ("out/layer_01_base.png" if st.get("art") or st.get("figures") or st.get("worn") else "out/car.tga")).convert("RGB")), drawn=st.get("drawn"))
    log("paint matches concept: " + ", ".join(f"{v} {a:.0%}" for v, a in ag.items()) + f"  (mean {np.mean(list(ag.values())):.0%})")
    report += [{"kind": "view drifts from concept", "view": v, "match": round(a, 3), "left": True} for v, a in ag.items() if a < .85]
    (P / "inspect.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    (P / "score.json").write_text(json.dumps({"grid": st["hero"], "agreement": ag, "mean": float(np.mean(list(ag.values()))),
                                             "structure": st["structure"]}, indent=1), encoding="utf-8")
    log(f"built {L / 'out/car.tga'}; board {board(car, L, {v: (t, 1.0) for v, t in tiles.items()}, views)}")
    return L


def write_recipe(car, L, lb, pal, share, islands, grid_png, brief, lines=None, chosen=None, exact=()):
    K = len(pal); counts = [int((lb == k).sum()) for k in range(K)]; base = int(np.argmax(counts))
    fin = {**finishes(brief.get("finish_words", brief.get("brief", "")), pal, share), **(chosen or {})}
    masks = T.vector_masks(lb, K, islands, base, lines=set(np.nonzero(lines)[0].tolist()) if lines is not None else (), exact=exact)
    steps = []
    for k, m in masks.items():                       # biggest first: smaller shapes land on top
        if not m.any(): continue
        Image.fromarray(m.astype(np.uint8) * 255).save(L / f"art/forge_c{k}.png")
        steps.append({"op": "fill", "note": f"concept colour {k}", "material": f"c{k}", "image": f"art/forge_c{k}.png"})
    recipe = {"name": L.name, "car": car, "about": f"Forge build from {Path(grid_png).name}: {brief.get('brief', '')}",
              "template_decals": False,
              "materials": {f"c{k}": {"colour": A.shine(c, fin.get(k)), "spec": MATS[fin.get(k, "gloss")]} for k, c in enumerate(pal)},
              "default_material": f"c{base}", "steps": steps,
              "forge": {"grid": str(grid_png), "palette_share": [round(float(s), 4) for s in share]}}
    (L / "recipe.json").write_text(json.dumps(recipe, indent=1), encoding="utf-8")


def board(car, L, shown, views, width=900):
    paint = np.asarray(Image.open(L / "out/car.tga").convert("RGB"))
    rows = []
    for v, (t, s) in shown.items():
        r = V.render(views[v], paint)
        a = cv2.resize(t, (width, int(t.shape[0] * width / t.shape[1]))); b = cv2.resize(r, (width, a.shape[0]))
        rows.append(np.hstack([a, np.full((a.shape[0], 12, 3), 20, np.uint8), b]))
    img = np.vstack([np.vstack([r, np.full((12, r.shape[1], 3), 20, np.uint8)]) for r in rows])
    im = Image.fromarray(img); d = ImageDraw.Draw(im)
    f = ImageFont.truetype("arialbd.ttf", 22)
    d.text((10, 6), "CONCEPT", fill=(255, 200, 40), font=f); d.text((width + 22, 6), "PAINT ON THE CAR (calibrated render)", fill=(255, 200, 40), font=f)
    out = L / "forge/board.png"; im.save(out)
    return out
