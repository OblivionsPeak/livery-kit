"""What this computer still needs before Forge can run, and getting it.
python -m kit.setup            check only, changes nothing
python -m kit.setup --install  download what is missing (asks first): ComfyUI for Windows and the three FLUX.2 Klein files
python -m kit.setup --comfy <folder>   use a ComfyUI that is already on this computer"""
import hashlib, importlib, json, shutil, subprocess, sys, urllib.error, urllib.request
from pathlib import Path
from . import root
from .deploy import load_config, save_config
from .flux import comfy

HF = "https://huggingface.co/"
MODELS = [          # folder in ComfyUI/models, file, bytes, sha256, link
    ("diffusion_models", "flux-2-klein-4b.safetensors", 7751105712, "ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343",
     HF + "black-forest-labs/FLUX.2-klein-4B/resolve/main/flux-2-klein-4b.safetensors"),
    ("text_encoders", "qwen_3_4b.safetensors", 8044982048, "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a",
     HF + "Comfy-Org/flux2-klein-4B/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors"),
    ("vae", "flux2-vae.safetensors", 336211292, "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
     HF + "Comfy-Org/flux2-klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors")]
COMFY = ("ComfyUI_windows_portable_nvidia.7z", 1970315900, "ee186ed7678eba4ce4afde6c1d4c0ff8eff708043fa7bf926c2bdb28e7b59f1d",
         "https://github.com/Comfy-Org/ComfyUI/releases/download/v0.50.0/ComfyUI_windows_portable_nvidia.7z")
GB = 1e9
NEED = {"PIL": "pillow", "numpy": "numpy", "scipy": "scipy", "cv2": "opencv-python", "psd_tools": "psd-tools"}


def absent(home):
    """The model files that are not there, or not all there."""
    return [m for m in MODELS if not (f := home / "models" / m[0] / m[1]).is_file() or f.stat().st_size != m[2]]


def gpu():
    """(name, VRAM in GB) of the NVIDIA card, or None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        name, mb = out.splitlines()[0].rsplit(",", 1); return name.strip(), int(mb) / 1024
    except (OSError, subprocess.SubprocessError, IndexError, ValueError): return None


def memory():
    """Installed RAM in GB."""
    import ctypes
    class M(ctypes.Structure): _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(c, ctypes.c_ulonglong) for c in "abcdefg"]
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.a / 2 ** 30


def cars():
    """[(id, template set up here, number of camera views)]"""
    from . import cars as C
    from .forge import views
    return [(d.name, C.is_set_up(root(), d.name), len(views.order(d.name))) for d in sorted((root() / "cars").iterdir()) if (d / "car.json").is_file()]


def check():
    """Print the state of everything. True when Forge can run."""
    good = True
    def line(ok, text, fix="", must=True):
        nonlocal good
        good &= bool(ok) or not must; print(f"  {'ok  ' if ok else 'MISS' if must else 'note'}  {text}" + (f"\n        {fix}" if fix and not ok else ""))
    print("\nThis computer")
    line(sys.version_info >= (3, 12), f"Python {sys.version.split()[0]}", "Install Python 3.12 or newer from python.org.")
    gone = []
    for mod, pip in NEED.items():
        try: importlib.import_module(mod)
        except ImportError: gone.append(pip)
    line(not gone, "Python packages" + (f" (missing: {', '.join(gone)})" if gone else ""), "Run Setup.bat.")
    g = gpu(); line(g, f"NVIDIA graphics card: {g[0]}, {g[1]:.0f} GB" if g else "NVIDIA graphics card not found", "Forge draws with an NVIDIA card. Without one everything but the drawing works.")
    if g: line(g[1] >= 11.5, "12 GB of graphics memory or more", "Tested on 12 GB only. With less it may be slow or run out of memory.", must=False)
    line(memory() >= 30, f"{memory():.0f} GB of RAM", "Tested on 32 GB only. Close other programs before you start.", must=False)
    print("\nThe drawing model")
    try: home, py = comfy()
    except RuntimeError as e: line(False, str(e).split(". Run")[0], "Run Setup.bat to download it, or: python -m kit.setup --comfy <folder>"); home = None
    if home:
        f = home / "comfy_extras/nodes_flux.py"
        line(True, f"ComfyUI: {home}"); line(f.is_file() and "Flux2Scheduler" in f.read_text(encoding="utf-8", errors="replace"), "ComfyUI knows FLUX.2", "Update ComfyUI.")
        gone = {m[1] for m in absent(home)}
        for m in MODELS: line(m[1] not in gone, f"models/{m[0]}/{m[1]}  ({m[2] / GB:.1f} GB)", "Run Setup.bat, or download it from\n        " + m[4])
    print("\niRacing")
    cfg = load_config(root()); line(Path(cfg["paint_root"]).is_dir(), f"Paint folder {cfg['paint_root']}", "Forge: Cars, Paint folder.", must=False)
    line(str(cfg.get("customer_id", "")).isdigit(), "Customer ID", "Forge: Cars, type it at the top. It is the number in car_123456.tga.", must=False)
    print("\nCars")
    for c, tpl, n in cars(): line(tpl and n >= 4, f"{c:22} {'template set up' if tpl else 'template: no'}, {n} camera views", "Forge: Cars" + (", Set up from template" if not tpl else "") + (", Take screenshots" if n < 4 else ""), must=False)
    print("\n" + ("Ready." if good else "Not ready yet: see MISS above.")); return good


def fetch(url, dest, size, sha):
    """Download, carrying on where an earlier try stopped, and check it is the right file."""
    dest = Path(dest); part = dest.with_name(dest.name + ".part"); dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < size - (part.stat().st_size if part.is_file() else 0) + 2 * GB: raise SystemExit(f"Not enough free disk space for {dest.name} ({size / GB:.1f} GB).")
    have = part.stat().st_size if part.is_file() else 0
    if have < size:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "livery-kit", **({"Range": f"bytes={have}-"} if have else {})}), timeout=60) as r:
            if have and r.status != 206: have = 0          # the server starts over
            with part.open("ab" if have else "wb") as f:
                shown = -1
                while b := r.read(1 << 22):
                    f.write(b); have += len(b)
                    if (pc := have * 100 // size) != shown: shown = pc; print(f"\r  {dest.name}: {pc}%", end="", flush=True)
        print()
    with part.open("rb") as f: got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != sha:
        if have >= size: part.unlink()
        raise SystemExit(f"{dest.name} did not arrive whole. Run this again.")
    part.replace(dest)


def install(ask=input):
    try: home, _ = comfy()
    except RuntimeError: home = None
    jobs = absent(home) if home else MODELS; total = sum(m[2] for m in jobs) + (0 if home else COMFY[1])
    if not total: return print("ComfyUI and the model files are all here.")
    print(f"To download: {'' if home else 'ComfyUI for Windows, '}{', '.join(m[1] for m in jobs)}\n{total / GB:.1f} GB in all, into {home or root() / 'ComfyUI_windows_portable'}")
    if not home: print("Already have ComfyUI? Answer n, then run: python -m kit.setup --comfy <its folder>")
    if ask("Download now? [y/N] ").strip().lower() != "y": return print("Nothing downloaded.")
    if not home:
        z = root() / COMFY[0]
        if not z.is_file(): fetch(COMFY[3], z, COMFY[1], COMFY[2])
        print("  unpacking...")
        if subprocess.run([str(Path(__import__("os").environ["SystemRoot"]) / "System32/tar.exe"), "-xf", str(z), "-C", str(root())]).returncode: raise SystemExit(f"Could not unpack {z}. Unpack it here with 7-Zip, then run this again.")
        z.unlink(); home, _ = comfy()
    for d, name, size, sha, url in absent(home): fetch(url, home / "models" / d / name, size, sha)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--comfy"]:
        cfg = load_config(root()); cfg["comfy_home"] = str(Path(a[1]).resolve()); save_config(root(), cfg)
    elif a[:1] == ["--install"]:
        try: install()
        except (OSError, urllib.error.URLError) as e: print(f"\nDownload stopped: {e}\nRun this again: it carries on where it stopped.")
    sys.exit(0 if check() else 1)
