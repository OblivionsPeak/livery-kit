"""Livery Kit: build iRacing liveries from a short recipe and a measured car map."""
import json
import re
import sys
from pathlib import Path

__version__ = "0.23.0"


def root():
    """Folder holding cars/ and liveries/: beside the EXE when packaged, else the project folder."""
    if getattr(sys, "frozen", False):
        here = Path(sys.executable).resolve().parent
        if here.name == "LiveryKit-Studio" and (here.parent / "cars").is_dir():
            return here.parent
        return here
    return Path(__file__).resolve().parent.parent


def _shelf(p):
    """A car's folder inside liveries/, as opposed to a livery."""
    return p.is_dir() and not p.name.startswith(".") and not any((p / n).exists() for n in ("recipe.json", "art", "forge"))


def car_folder(root, car):
    """liveries/<the car's normal name>."""
    try: name = json.loads((Path(root) / "cars" / car / "car.json").read_text(encoding="utf-8"))["name"]
    except (OSError, ValueError, KeyError): name = car
    return Path(root) / "liveries" / (re.sub(r'[<>:"/\\|?*]', "-", name).strip(" .") or car)


def livery_car(d):
    """The car id a livery is for, or None."""
    for f in ("recipe.json", "forge/brief.json"):
        try: car = json.loads((d / f).read_text(encoding="utf-8")).get("car")
        except (OSError, ValueError, AttributeError): continue
        if car: return car


def liveries(root, inside="recipe.json"):
    """Every livery folder that has the file `inside`, by name: in its car's folder, or straight in liveries/ as before version 1.2."""
    base = Path(root) / "liveries"
    if not base.is_dir(): return []
    found = [d for p in base.iterdir() if p.is_dir() and not p.name.startswith(".") for d in (p.iterdir() if _shelf(p) else [p])]
    return sorted((d for d in found if not d.name.startswith(".") and (d / inside).is_file()), key=lambda d: (d.name, str(d)))


def livery(root, name, car=None):
    """Folder of the livery `name`, wherever it is. car: this car's one; a new livery's place is in the car's folder."""
    base = Path(root) / "liveries"; old = base / name
    if car:
        d = car_folder(root, car) / name
        return old if not d.exists() and old.is_dir() and not _shelf(old) and livery_car(old) in (car, None) else d
    if old.is_dir(): return old
    return next((p / name for p in sorted(base.iterdir()) if _shelf(p) and (p / name).is_dir()), old) if base.is_dir() and name else old


def tidy(root):
    """Move liveries lying straight in liveries/ into their car's folder. Returns [(from, to)]; one in use or already there stays where it is."""
    base = Path(root) / "liveries"; moved = []
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        car = livery_car(d) if d.is_dir() and not d.name.startswith(".") else None
        if not car or not (Path(root) / "cars" / car / "car.json").is_file(): continue
        to = car_folder(root, car) / d.name
        if to.exists(): continue
        to.parent.mkdir(exist_ok=True)
        try: d.rename(to)
        except OSError: continue
        moved.append((d, to))
    return moved
