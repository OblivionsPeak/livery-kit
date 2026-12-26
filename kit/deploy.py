"""Copy a built livery (or a calibration paint) into the iRacing paint folder, backing up first."""
import json
import shutil
import subprocess
import time
from pathlib import Path


def load_config(root):
    p = Path(root) / "config.json"
    cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    cfg.setdefault("paint_root", str(Path.home() / "Documents" / "iRacing" / "paint"))
    return cfg


def save_config(root, cfg):
    (Path(root) / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


# One pending request per live paint slot. Keep these across Studio restarts.
import hashlib
import tempfile
import threading
import uuid
from functools import wraps

from . import livery

_export_lock = threading.RLock()


def _locked(fn):
    @wraps(fn)
    def call(*args, **kwargs):
        with _export_lock:
            return fn(*args, **kwargs)
    return call


@_locked
def deploy_files(root, paint_folder, paint_tga, spec_tga=None, log=print):
    cfg = load_config(root)
    cid = str(cfg.get("customer_id", "")).strip()
    if not cid.isdigit(): raise SystemExit("Set your iRacing customer ID first (config.json: customer_id).")
    dest = Path(cfg["paint_root"]) / paint_folder
    dest.mkdir(parents=True, exist_ok=True)
    bk = Path(root) / "backups" / paint_folder / time.strftime("%Y-%m-%d_%H%M%S")
    started = time.time_ns()
    names = [f"car_{cid}.tga"] + ([f"car_spec_{cid}.tga", f"car_spec_{cid}.mip"] if spec_tga else [])
    for n in names:
        if (dest / n).exists():
            bk.mkdir(parents=True, exist_ok=True)
            # a .mip spec map would be used in place of our .tga, so it is moved out (kept in the backup)
            (shutil.move if n.endswith(".mip") else shutil.copy2)(str(dest / n), str(bk / n))
    shutil.copy2(paint_tga, dest / f"car_{cid}.tga")
    if spec_tga: shutil.copy2(spec_tga, dest / f"car_spec_{cid}.tga")
    try:
        _queue_export(root, dest, cid, paint_tga, spec_tga, started, log)
    except OSError as exc:
        log(f'Automatic export unavailable. Use Get Trading Paints files. {exc}')
    log(f"Deployed to {dest}" + (f"\nPrevious paint saved in {bk}" if bk.exists() else ""))
    return dest


TP_EXE = "Trading Paints.exe"


def _quiet(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout


def trading_paints_running():
    """True if the Trading Paints downloader is open. It manages the same folder and can remove or replace a deployed paint."""
    try: return TP_EXE.lower() in _quiet("tasklist", "/FI", f"IMAGENAME eq {TP_EXE}", "/FO", "CSV", "/NH").lower()
    except (OSError, subprocess.SubprocessError): return False


def close_trading_paints():
    """Ask it to close, then end it if it only hid in the tray. True once it is gone."""
    try:
        for force in ([], ["/F"]):
            _quiet("taskkill", "/IM", TP_EXE, *force)
            for _ in range(6):
                if not trading_paints_running(): return True
                time.sleep(.3)
    except (OSError, subprocess.SubprocessError): pass
    return not trading_paints_running()


class NotReady(Exception):
    """The upload files can't be gathered yet; the message says what to do first."""


def _stamp(path):
    s = path.stat()
    return (s.st_size, s.st_mtime_ns, s.st_ino)


def _digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').digest()


def _request(root, live, cid):
    slot = hashlib.sha256((str(live.resolve()).lower() + '/' + cid).encode()).hexdigest()
    return Path(root) / '.tp-pending' / (slot + '.json')


def _project_id(root, project):
    """A livery as its place inside liveries/ ("Porsche 963 GTP/blue-sun"), or None for a folder that is not one."""
    try: rel = Path(project).resolve().relative_to((Path(root) / 'liveries').resolve())
    except ValueError: return None
    return rel.as_posix() if 1 <= len(rel.parts) <= 2 else None


def _queue_export(root, live, cid, paint, spec, started, log):
    job = _request(root, live, cid)
    job.unlink(missing_ok=True)
    if not spec:
        return
    project = Path(paint).resolve().parent.parent
    if not _project_id(root, project):
        return
    job.parent.mkdir(exist_ok=True)
    data = dict(project=_project_id(root, project), car=live.name, cid=cid, started=started,
                token=uuid.uuid4().hex, live=str(live.resolve()))
    tmp = job.with_suffix('.' + data['token'] + '.tmp')
    tmp.write_text(json.dumps(data), encoding='utf8')
    tmp.replace(job)
    log(f'{project.name} • Waiting for iRacing to generate the MIP. Load or refresh the car. Trading Paints files will export automatically.')


def _publish(dest, sources, validate):
    """Stage both files first. Preserve unrelated files and roll back a failed replacement."""
    names = ['1 - CAR PAINT.tga', '2 - SPEC MAP.mip']
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.tp-stage-') as tmp:
        stage = Path(tmp)
        for src, name in zip(sources, names):
            shutil.copy2(src, stage / name)
            if _digest(src) != _digest(stage / name):
                raise NotReady('Paint files changed while copying. Retry after loading the car.')
        validate()
        if not dest.exists():
            # Move the files together, leaving TemporaryDirectory its own empty parent.
            pair = stage / 'pair'
            pair.mkdir()
            for name in names:
                (stage / name).rename(pair / name)
            pair.rename(dest)
            return
        for name in names:
            if (dest / name).exists():
                shutil.copy2(dest / name, stage / ('old-' + name))
        replaced = []
        try:
            for name in names:
                (stage / name).replace(dest / name)
                replaced.append(name)
        except OSError:
            for name in replaced:
                old = stage / ('old-' + name)
                if old.exists():
                    old.replace(dest / name)
                else:
                    (dest / name).unlink(missing_ok=True)
            raise


@_locked
def trading_paints_files(root, paint_folder, livery_dir, expected=None, stable=None):
    cfg = load_config(root)
    cid = str(cfg.get('customer_id', '')).strip()
    if not cid.isdigit():
        raise NotReady('Enter your iRacing customer ID first.')
    project = Path(livery_dir)
    out = project / 'out'
    dest = out / 'trading-paints'
    live = Path(cfg['paint_root']) / paint_folder
    paint, spec, mip = (live / name for name in
                       (f'car_{cid}.tga', f'car_spec_{cid}.tga', f'car_spec_{cid}.mip'))
    recipe = project / 'recipe.json'
    built = [out / 'car.tga', out / 'car_spec.tga']
    if not all(p.is_file() for p in built + [recipe]):
        raise NotReady('Build this livery first.')
    if recipe.stat().st_mtime_ns > built[0].stat().st_mtime_ns:
        raise NotReady('The recipe changed. Rebuild and deploy it again.')
    if not paint.exists() or not spec.exists():
        raise NotReady('Deploy this livery to iRacing first.')
    request = _request(root, live, cid)
    raw = request.read_bytes() if request.exists() else None
    job = json.loads(raw) if raw else {}
    if expected and expected != job:
        raise NotReady('Deployment changed. Waiting for the current paint.')
    if (not mip.exists() or not mip.stat().st_size or
            mip.stat().st_mtime_ns < max(spec.stat().st_mtime_ns, job.get('started', 0))):
        raise NotReady('Waiting for the MIP. Load or refresh this car in iRacing.')
    paths = [paint, spec, mip, recipe] + built
    stamps = [_stamp(p) for p in paths]
    if stable and (stamps[2], stamps[0], stamps[1], *stamps[3:]) != stable:
        raise NotReady('Waiting for the changed files to settle.')
    if not expected:
        time.sleep(.35)
    if not all(_digest(a) == _digest(b) for a,b in zip(built, (paint, spec))):
        raise NotReady('The live paint or spec map differs from this build. Deploy again.')

    def validate():
        if (stamps != [_stamp(p) for p in paths] or
                raw != (request.read_bytes() if request.exists() else None)):
            raise NotReady('Files changed during export. Waiting for a stable pair.')

    _publish(dest, (paint, mip), validate)
    if Path(job.get('project', '')).name == project.name and request.read_bytes() == raw:
        request.unlink()
    return dest


class ExportWatcher:
    """Poll metadata only until the same nonempty MIP survives two polling intervals."""
    def __init__(self, root):
        self.root = Path(root)
        self.seen = {}
        self.errors = {}

    def poll(self, report):
        folder = self.root / '.tp-pending'
        jobs = set(folder.glob('*.json'))
        for key in (self.seen.keys() | self.errors.keys()) - jobs:
            self.seen.pop(key, None)
            self.errors.pop(key, None)
        if not jobs:
            return
        cfg = load_config(self.root)
        cid = str(cfg.get('customer_id', '')).strip()
        for path in jobs:
            try:
                job = json.loads(path.read_text(encoding='utf8'))
                live = Path(cfg['paint_root']) / job['car']
                project = livery(self.root, job['project'])
                if (not cid.isdigit() or job['cid'] != cid or path != _request(self.root, live, cid)
                        or live.resolve().parent != Path(cfg['paint_root']).resolve()
                        or str(live.resolve()) != job['live']
                        or not _project_id(self.root, project)):
                    continue
                mip = live / f'car_spec_{cid}.mip'
                if not mip.exists() or not mip.stat().st_size or mip.stat().st_mtime_ns < job['started']:
                    self.seen.pop(path, None)
                    continue
                state = (job['token'], _stamp(mip), *(_stamp(p) for p in (
                    live / f'car_{cid}.tga', live / f'car_spec_{cid}.tga',
                    project / 'recipe.json', project / 'out/car.tga', project / 'out/car_spec.tga')))
                last, count = self.seen.get(path, (None, 0))
                if state != last:
                    self.seen[path] = (state, 1)
                    continue
                if count < 2:
                    self.seen[path] = (state, count + 1)
                    continue
                dest = trading_paints_files(self.root, job['car'], project, job, state[1:])
                report(f'Trading Paints ready • {project.name}', str(dest))
            except (OSError, ValueError, KeyError, TypeError, NotReady) as exc:
                self.seen.pop(path, None)
                if self.errors.get(path) != str(exc):
                    self.errors[path] = str(exc)
                    report('Trading Paints export pending', str(exc))

