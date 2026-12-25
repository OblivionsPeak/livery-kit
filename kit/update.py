"""Newer Forge from GitHub: look at the start, one click to install. Only changed files are downloaded, and all are checked before any is replaced.
files.json (written by tools/export_public.py) lists every published file with its checksum; what is not on that list is the user's and is left alone."""
import hashlib, json, shutil, subprocess, sys, urllib.parse, urllib.request
from pathlib import Path

VERSION = "1.1.2"          # raise it for each release; export_public.py puts it in files.json, and the release is tagged v<VERSION>
URL = "https://raw.githubusercontent.com/OblivionsPeak/livery-kit/"
LIST = "files.json"


def digest(data):
    """Checksum that ignores the line endings git changes on Windows."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def get(path, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(URL + urllib.parse.quote(path), headers={"User-Agent": "livery-kit"}), timeout=timeout) as r: return r.read()


def number(v): return tuple(int(x) for x in v.split("."))


def newer(root):
    """The published list when it is newer than this copy, else None. A git folder is updated with git, not from here."""
    root = Path(root)
    if (root / ".git").exists() or not (root / LIST).is_file(): return None
    new = json.loads(get("main/" + LIST, 10)); old = json.loads((root / LIST).read_text(encoding="utf-8"))
    return new if number(new["version"]) > number(old["version"]) else None


def changed(root, new):
    """(files to fetch, cars left as they are because the user retook or changed something in them)."""
    root = Path(root).resolve(); old = json.loads((root / LIST).read_text(encoding="utf-8"))["files"]; want, mine = [], set()
    for name, sha in new["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or p == root: raise RuntimeError(f"The update names a file outside Forge's folder: {name}")
        have = digest(p.read_bytes()) if p.is_file() else None
        if have == sha: continue
        want.append(name)
        if name.startswith("cars/") and have and have != old.get(name): mine.add(name.split("/")[1])
    return [n for n in want if not (n.startswith("cars/") and n.split("/")[1] in mine)], sorted(mine)


def install(root, new, log=print):
    """Bring this folder to the published version. Any failure leaves it as it was."""
    root = Path(root).resolve(); names, mine = changed(root, new); box = root / ".update"; shutil.rmtree(box, ignore_errors=True); done = []
    for i, n in enumerate(names, 1):
        log(f"Downloading {i} of {len(names)}..."); data = get(f"v{new['version']}/{n}")
        if digest(data) != new["files"][n]: raise RuntimeError(f"{n} did not arrive whole. Nothing was changed; try again later.")
        if n.endswith(".bat"): data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")          # cmd misreads labels in files with bare line feeds
        p = box / "new" / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
    if "requirements.txt" in names:
        log("Updating the Python packages...")
        r = subprocess.run([str(Path(sys.executable).with_name("python.exe")), "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", str(box / "new/requirements.txt")], capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW)
        if r.returncode: raise RuntimeError("The Python packages did not install. Forge was not updated.\n" + r.stderr.strip()[-300:])
    log("Installing...")
    try:
        for n in names:
            p, keep = root / n, box / "old" / n; had = p.is_file()
            if had: keep.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, keep)
            done.append((p, keep if had else None)); p.parent.mkdir(parents=True, exist_ok=True); (box / "new" / n).replace(p)
        (box / LIST).write_text(json.dumps(new, indent=1), encoding="utf-8"); (box / LIST).replace(root / LIST)          # last: until then the update counts as not done
    except OSError as e:
        for p, keep in reversed(done):
            if keep: shutil.copy2(keep, p)
            else: p.unlink(missing_ok=True)
        raise RuntimeError(f"The update could not be installed and was undone: {e}")
    return mine
