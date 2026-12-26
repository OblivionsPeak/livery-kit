"""Test bench: a fixed set of briefs on every calibrated car, built headless, scored by the self-check, laid out on
one contact sheet, so a change to forge is measured across cars and designs instead of one sim screenshot at a time.

    python -m kit.forge bench [--cars porsche963gtp,dallarap217] [--only 1,3] [--fresh]

Concepts are generated once per (car, brief) and cached in liveries/forge-bench-<car>-<n>/forge: the next bench
run rebuilds from the same concepts, so score changes come from the transfer, not from klein (which is not
deterministic on the GPU). --fresh makes new concepts. Writes bench/<stamp>/{report.json, report.md, sheet.png}."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .. import livery as livery_dir
from . import views as V

BRIEFS = [
    "deep red body with a white centre stripe and thin black pinstripes",
    "two-tone: black upper half, lime green lower half split by a sharp diagonal line",
    "white body with bold blue and red chevrons sweeping back from the nose",
    "matte black body with gold geometric triangles on the sides and a gold stripe over the roof",
    "silver body with a purple to orange colour fade along the sides",
    "yellow body with a black camouflage pattern of large angular shapes",
]
SEEDS = (11, 12)


def cars():
    return sorted(p.parent.parent.parent.name for p in (V.R / "cars").glob("*/local/views/views.json"))


def racing():
    """True while the sim runs: never generate on the GPU during a session."""
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq iRacingSim64DX11.exe"], capture_output=True, text=True).stdout
        return "iRacingSim64DX11.exe" in out
    except OSError:
        return False


def wait_for_gpu(log):
    if racing():
        log("iRacing is running: bench paused until it closes")
        while racing(): time.sleep(60)


def case(car, n, brief, fresh, log):
    from .pipeline import concept, build, score_hero, MIN_SCORE
    livery = f"forge-bench-{car}-{n}"; P = livery_dir(V.R, livery, car) / "forge"
    for seed in SEEDS:                                   # the next seed only if klein redrew the car
        grid = P / f"hero_{seed}.png"
        if fresh or not grid.is_file():
            wait_for_gpu(log); concept(car, livery, brief, None, (seed,), log=lambda *a: None)
        kept = score_hero(car, grid)
        if kept >= MIN_SCORE: break
    wait_for_gpu(log)
    t = time.time(); build(car, livery, grid, log=lambda *a: None)
    score = json.loads((P / "score.json").read_text(encoding="utf-8"))
    rep = json.loads((P / "inspect.json").read_text(encoding="utf-8")) if (P / "inspect.json").is_file() else []
    fixed = [r for r in rep if not r.get("left")]
    left = [r for r in rep if r.get("left")]
    return {"car": car, "n": n, "brief": brief, "grid": grid.name, "structure": round(kept, 3),
            "match": round(score["mean"], 3), "worst_view": round(min(score["agreement"].values()), 3),
            "fixed": {k: sum(r.get("area", 0) for r in fixed if r["kind"] == k) for k in {r["kind"] for r in fixed}},
            "flags": [r["kind"] for r in left], "seconds": round(time.time() - t), "board": str(P / "board.png")}


def sheet(results, out, w=420):
    """One tile per case: the paint's first two calibrated renders (right half of the board), with the scores."""
    rows = sorted({r["car"] for r in results}); cols = sorted({r["n"] for r in results})
    tiles = {}
    for r in results:
        b = Image.open(r["board"]).convert("RGB"); bw, bh = b.size
        t = b.crop((bw // 2, 0, bw, int(bh * .215))); t.thumbnail((w, 10 ** 4)); tiles[(r["car"], r["n"])] = (t, r)
    th = max(t.height for t, _ in tiles.values()) + 34
    S = Image.new("RGB", (w * len(cols), th * len(rows) + 30), (24, 24, 24)); d = ImageDraw.Draw(S)
    for j, n in enumerate(cols): d.text((j * w + 6, 8), f"{n}: {BRIEFS[n - 1][:60]}", fill=(255, 210, 80))
    for i, c in enumerate(rows):
        for j, n in enumerate(cols):
            if (c, n) not in tiles: continue
            t, r = tiles[(c, n)]; x, y = j * w, 30 + i * th
            S.paste(t, (x, y)); flags = ", ".join(sorted(set(r["flags"]))) or "clean"
            d.text((x + 6, y + t.height + 4), f"{c}  match {r['match']:.0%}  worst {r['worst_view']:.0%}", fill=(255, 255, 255))
            d.text((x + 6, y + t.height + 18), flags[:64], fill=(255, 140, 120) if r["flags"] else (140, 230, 140))
    S.save(out)


def run(car_list=None, only=None, fresh=False, log=print):
    car_list = car_list or cars(); only = only or range(1, len(BRIEFS) + 1)
    out = V.R / "bench" / time.strftime("%Y%m%d-%H%M%S"); out.mkdir(parents=True)
    results = []
    for car in car_list:
        for n in only:
            log(f"{car} #{n}: {BRIEFS[n - 1]}")
            try:
                r = case(car, n, BRIEFS[n - 1], fresh, log); results.append(r)
                log(f"  match {r['match']:.0%} (worst view {r['worst_view']:.0%}), fixed {r['fixed'] or '-'}, flags {r['flags'] or '-'}")
            except Exception as e:                      # one broken case must not stop the bench
                log(f"  FAILED: {type(e).__name__}: {e}"); results.append({"car": car, "n": n, "brief": BRIEFS[n - 1], "error": str(e)})
            (out / "report.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    ok = [r for r in results if "error" not in r]
    md = ["| car | # | match | worst view | self-check fixed | still flagged |", "|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r: md.append(f"| {r['car']} | {r['n']} | FAILED | | | {r['error'][:60]} |"); continue
        md.append(f"| {r['car']} | {r['n']} | {r['match']:.0%} | {r['worst_view']:.0%} | "
                  f"{', '.join(f'{k} {v}' for k, v in r['fixed'].items()) or '-'} | {', '.join(sorted(set(r['flags']))) or '-'} |")
    if ok: md.append(f"\nmean match {np.mean([r['match'] for r in ok]):.1%} over {len(ok)} builds; "
                     f"{sum(1 for r in ok if not r['flags'])} clean")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    if ok: sheet(ok, out / "sheet.png")
    log(f"bench: {out}")
    return out, results
