"""Self-check of a forge build: measures the defects found by eye in sim screenshots (2026-12-22/23) and fixes
the ones that have a safe fix, so a build doesn't need a person to spot them.

Every non-base colour piece (connected texels of one colour, pinstripe colours excepted) is judged against the
concept's own grid views (`gvt`, votes from the 2x2 grid only, and `gseen`, how well those views saw each texel):
- one-sided: on a mirrored part of the car its twin is a different colour. The concept supports it -> mirror it
  across; it doesn't -> base.
- unsupported: well seen by the grid, which voted base for most of it -> base (blobs the top pass invented).
- ungrounded: traces back to nothing the concept showed (see grounded()) -> base.
- fragment: small and far from any bigger piece of its colour -> base (a speck).
Reported only: logos that don't read on the paint under them, views that drift from the concept.
A local 3B vision model (qwen2.5vl:3b) was tried as the judge and called a blobby render clean and a clean one
blobby; these checks are measured instead."""
import json
import numpy as np, cv2
from . import views as V
from . import transfer as T

N = T.N


def _mirror(car, islands):
    rule = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("mirrors", {}).get("body")
    if not rule: return None, None
    src = np.clip(rule["axis_sum"] - 1 - np.arange(N), 0, N - 1)
    return T.mirror_fn(car, islands), src


def pieces(lb, base, lines, islands):
    for k in range(int(lb.max()) + 1):
        if k == base or k in lines: continue
        for m in T.panel_pieces(lb == k, islands):
            yield k, m, int(m.sum())


def grounded(lb, car, islands, base, gvt, gseen, views, lines=(), seen_min=.3, support_min=.35, touch=1, contact=15,
             gap=400, min_area=300):
    """Piece ids (index into list(pieces())) that trace back to the concept: supported by the grid views, on the
    centre line beside a supported band of their colour (the stripe carried over roof and engine cover), or
    touching a grounded piece of their colour on screen in any calibrated view. The rest were invented: on the
    963 a crescent round the fin root, rings round the exhausts, a tail spot and a rear-body blob, all of them
    top-pass shapes the grid never showed (2026-12-23)."""
    ps = [(k, m, a) for k, m, a in pieces(lb, base, lines, islands)]
    rule = json.loads((V.R / f"cars/{car}/car.json").read_text(encoding="utf-8")).get("mirrors", {}).get("body")
    y0 = int((rule["axis_sum"] - 1) // 2) if rule else None
    idm = np.full(lb.shape, -1, np.int32)
    for i, (k, m, a) in enumerate(ps): idm[m] = i
    seed = set()
    for i, (k, m, a) in enumerate(ps):
        vk, vb = gvt[k][m].sum(), gvt[base][m].sum()
        if a >= min_area and (m & (gseen > seen_min)).sum() >= .3 * a and vk / max(vk + vb, 1e-6) >= support_min:
            seed.add(i)
    if y0 is not None:      # centre line: bands chained along the axis (breaks <= gap) to a grounded band of their colour
        on_axis = {i: np.nonzero(ps[i][1][y0])[0] for i in range(len(ps)) if ps[i][1][y0].any()}
        grew = True
        while grew:
            grew = False
            for i, xs in on_axis.items():
                if i in seed: continue
                if any(ps[j][0] == ps[i][0] and np.abs(xs[:, None] - on_axis[j][None]).min() <= gap
                       for j in seed & on_axis.keys()):
                    seed.add(i); grew = True
    # liveries are mirrored: a piece whose twin on the other side is grounded is grounded (the white slash on the
    # red 963 was voted on the side the side view showed, not the other, bench 2026-12-23)
    mirror, src = _mirror(car, islands)
    def mirror_grow(done):
        if mirror is None: return set()
        gm = np.zeros(lb.shape, bool)
        for i in done: gm |= ps[i][1]
        tw = mirror(gm.astype(np.int8), fill=0) > 0
        return {i for i, (k, m, a) in enumerate(ps) if i not in done and (m & tw).sum() > .5 * a
                and any(ps[j][0] == k for j in done)}
    links = {i: set() for i in range(len(ps))}
    ker = np.ones((2 * touch + 1, 2 * touch + 1), np.uint8)
    for v in views.values():
        ys, xs = np.nonzero(v["mask"]); ty, tx = V.texel_index(v, ys, xs)
        scr = np.full(v["mask"].shape, -1, np.int32); scr[ys, xs] = idm[ty, tx]
        for i in np.unique(scr[scr >= 0]):
            near = cv2.dilate((scr == i).astype(np.uint8), ker) > 0
            js, cnt = np.unique(scr[near & (scr >= 0) & (scr != i)], return_counts=True)
            for j, n in zip(js, cnt):     # a real seam shares a run of pixels; 1-9 px contacts are occlusion edges
                if ps[j][0] == ps[i][0] and n >= contact: links[int(i)].add(int(j)); links[int(j)].add(int(i))
    done, todo = set(seed), list(seed)
    while todo:
        while todo:
            for j in links[todo.pop()] - done: done.add(j); todo.append(j)
        more = mirror_grow(done); done |= more; todo = list(more)
    # a thin line (pinstripe, <= 20 texels wide) running along a grounded piece of another colour is part of its design
    gm = np.zeros(lb.shape, np.uint8)
    for i in done: gm[ps[i][1]] = 1
    near = cv2.dilate(gm, np.ones((25, 25), np.uint8)) > 0
    for i, (k, m, a) in enumerate(ps):
        if i in done or a < min_area: continue
        thick = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3).max()
        if thick <= 10 and (m & near).sum() > .8 * a: done.add(i)
    return ps, done


def check(lb, car, islands, base, gvt, gseen, lines=(), seen_min=.3, support_min=.35, frag_share=.03, frag_gap=40,
          min_area=300, views=None):
    """Findings as dicts {kind, colour, area, fix, mask}; fix in ('mirror', 'base', None)."""
    if views:
        ps, ok = grounded(lb, car, islands, base, gvt, gseen, views, lines, seen_min, support_min)
        bad = [dict(kind="ungrounded", colour=k, area=a, fix="base", mask=m) for i, (k, m, a) in enumerate(ps)
               if i not in ok and a >= min_area]
        if bad: return bad
    mirror, src = _mirror(car, islands)
    mirrored = mirror(np.ones(lb.shape, np.int8), fill=0) > 0 if mirror else np.zeros(lb.shape, bool)
    out = []
    biggest = {}
    for k, m, a in pieces(lb, base, lines, islands): biggest[k] = max(biggest.get(k, 0), a)
    for k, m, a in pieces(lb, base, lines, islands):
        if a < min_area: continue
        seen = m & (gseen > seen_min)
        vk, vb = gvt[k][m].sum(), gvt[base][m].sum()
        support = vk / max(vk + vb, 1e-6)
        if seen.sum() > .5 * a and gvt[base][seen].sum() > 2 * gvt[k][seen].sum():
            out.append(dict(kind="unsupported", colour=k, area=a, fix="base", mask=m, support=round(float(support), 2)))
            continue
        if mirror is not None and (m & mirrored).sum() > .5 * a:
            tw = lb[src]
            agree = float((tw[m & mirrored] == k).mean())
            if agree < .5:
                out.append(dict(kind="one-sided", colour=k, area=a, fix="mirror" if support >= support_min else "base",
                                mask=m, agree=round(agree, 2), support=round(float(support), 2)))
                continue
        if a < frag_share * biggest[k]:
            others = (lb == k) & ~m
            big = np.zeros(lb.shape, np.uint8)
            n, comp, st, _ = cv2.connectedComponentsWithStats(others.astype(np.uint8))
            for i in range(1, n):
                if st[i, cv2.CC_STAT_AREA] > a: big |= (comp == i).astype(np.uint8)
            d = cv2.distanceTransform(1 - big, cv2.DIST_L2, 5) if big.any() else np.full(lb.shape, 1e9, np.float32)
            if float(d[m].min()) > frag_gap:
                out.append(dict(kind="fragment", colour=k, area=a, fix="base", mask=m))
    return out


def fix(lb, findings, car, islands, base):
    out = lb.copy(); mirror, src = _mirror(car, islands)
    for f in findings:
        if f["fix"] == "base":
            out[f["mask"]] = base
        elif f["fix"] == "mirror" and src is not None:
            tw = np.zeros(lb.shape, bool); tw[src] = f["mask"]                 # the twin texels of the piece
            tw &= islands[src] > 0
            tw &= (mirror(np.ones(lb.shape, np.int8), fill=0) > 0) & (out >= 0)
            out[tw & (out == base)] = f["colour"]
    return out


def run(lb, car, islands, base, gvt, gseen, lines=(), rounds=3, views=None, log=print):
    """Check and fix until nothing fixable is left; returns (labels, report list without masks)."""
    report = []
    for r in range(rounds):
        found = [f for f in check(lb, car, islands, base, gvt, gseen, lines, views=views) if f["fix"]]
        if not found: break
        lb = fix(lb, found, car, islands, base)
        for f in found:
            report.append({k: v for k, v in f.items() if k != "mask"} | {"round": r + 1})
    left = check(lb, car, islands, base, gvt, gseen, lines, views=views)
    for f in left: report.append({k: v for k, v in f.items() if k != "mask"} | {"left": True})
    fixed = [f for f in report if not f.get("left")]
    if fixed:
        by = {}
        for f in fixed: by[f["kind"]] = by.get(f["kind"], 0) + f["area"]
        log("self-check fixed: " + ", ".join(f"{k} {v} texels" for k, v in by.items()))
    else:
        log("self-check: no defects found in the paint")
    if left: log(f"self-check: {len(left)} piece(s) still flagged, see inspect.json")
    return lb, report


def logos_report(rec, lb, pal, base, log=print):
    """Logos whose pixels mostly don't read on the paint under them (sponsor colours are never changed)."""
    from . import logos as G
    from PIL import Image
    bad = []
    for s in rec.get("steps", []):
        if s.get("op") != "place": continue
        a = rec.get("art", {}).get(s.get("art"), {})
        if "file" not in a: continue
        f = V.R / "liveries" / rec["name"] / a["file"]
        if not f.is_file(): continue
        img = Image.open(f)
        under = G.footprint(lb, s["x"], s.get("y", 0), s["height"], img.width / img.height, s.get("rot", 0))
        if not len(under): continue
        cover = np.bincount(under, minlength=len(pal)) / len(under)
        bgs = [pal[k] for k, c in enumerate(cover) if c > .2]
        if G.legible(img, bgs, 2.2) < .5: bad.append(s["art"])
    if bad:
        names = sorted(set(b.removesuffix("_dark") for b in bad))
        log("self-check: hard to read on this paint (no dark version in logo-library/dark): " + ", ".join(names))
    return sorted(set(bad))
