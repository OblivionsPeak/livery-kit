import sys
from .pipeline import auto, build, concept
a = sys.argv[1:]
if a and a[0] == "bench":
    from .bench import run
    run(a[a.index("--cars") + 1].split(",") if "--cars" in a else None,
        [int(x) for x in a[a.index("--only") + 1].split(",")] if "--only" in a else None, "--fresh" in a)
    sys.exit(0)
if not a or a[0] not in ("concept", "build", "auto"):
    print(__import__("kit.forge.pipeline", fromlist=["x"]).__doc__); sys.exit(1)
if a[0] == "concept":
    ref = a[a.index("--ref") + 1] if "--ref" in a else None
    seeds = tuple(int(s) for s in a[a.index("--seeds") + 1].split(",")) if "--seeds" in a else (1, 2, 3, 4)
    for f in concept(a[1], a[2], a[3], ref, seeds): print(f)
elif a[0] == "auto": print(auto(a[1], a[2], a[3]))
else:
    build(a[1], a[2], a[3], reuse_complete="--reuse" in a, logos=a[a.index("--logos") + 1] if "--logos" in a else None)
