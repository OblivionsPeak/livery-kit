"""Command line: python -m kit <command> ...   (the app window in app.py is the normal way in)"""
import json
import sys
from pathlib import Path

from . import cars, deploy, engine

from . import root as _root
ROOT = _root()


def main(argv):
    if not argv:
        print("commands: build <livery> | deploy <livery> | psd <livery> | calibrate <car> [deploy] | setup-car <car> <psd> | new-car <id> <name> <paint_folder> <psd> | list")
        return 1
    cmd, a = argv[0], argv[1:]
    try:
        if cmd == "list":
            for d in sorted((ROOT / "liveries").iterdir()) if (ROOT / "liveries").exists() else []:
                if (d / "recipe.json").exists(): print(d.name, "->", json.loads((d / "recipe.json").read_text(encoding="utf-8"))["car"])
        elif cmd == "build":
            engine.build(ROOT, ROOT / "liveries" / a[0])
        elif cmd == "deploy":
            d = ROOT / "liveries" / a[0]
            car = engine.load_car(ROOT, json.loads((d / "recipe.json").read_text(encoding="utf-8"))["car"])
            deploy.deploy_files(ROOT, car["paint_folder"], d / "out" / "car.tga", d / "out" / "car_spec.tga")
        elif cmd == "psd":
            from . import psd
            psd.save(ROOT, ROOT / "liveries" / a[0])
        elif cmd == "calibrate":
            p = cars.calibration(ROOT, a[0]); print("calibration paint:", p)
            if len(a) > 1 and a[1] == "deploy":
                car = json.loads((ROOT / "cars" / a[0] / "car.json").read_text(encoding="utf-8"))
                deploy.deploy_files(ROOT, car["paint_folder"], p)
        elif cmd == "setup-car":
            cars.setup_car(ROOT, a[0], a[1])
        elif cmd == "new-car":
            cars.new_car(ROOT, a[0], a[1], a[2], a[3])
        else:
            print("unknown command", cmd); return 1
    except engine.RecipeError as e:
        print("ERROR:", e); return 2
    except (OSError, IndexError, KeyError, ValueError) as e:
        print(f"ERROR: {type(e).__name__}: {e}"); return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
