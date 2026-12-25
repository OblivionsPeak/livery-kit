"""F9 calibration for Livery Kit. Reuse the five-paint decoder and keep all earlier views."""
import sys, time, shutil, ctypes, winsound
from ctypes import wintypes
from pathlib import Path
import numpy as np, cv2
from PIL import ImageGrab, Image
sys.path.insert(0, str(Path(__file__).parent))
import decode_calib as dc

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
u32 = ctypes.windll.user32
ctypes.windll.shcore.SetProcessDpiAwareness(2)      # physical pixels for window rects and grabs
STATES = ["grey", "coarse2", "medium", "fine2", "calib"]   # calib: labelled grid, the same-camera answer key
VIEW_HELP = ["straight down on the car", "the front, a little above the bonnet", "front 3/4", "rear 3/4, the same side of the car as front 3/4", "the car straight from the side, whole car in frame"]
VK_F9, VK_F8, VK_CONTROL, VK_R = 0x78, 0x77, 0x11, 0x52
ANGLES = 4   # finishes by itself after this many angles; F8 finishes early
FIRST = 1    # ORDER position of the first angle; --view 3 captures only the third (--side = --view 5)
TRIES = 3    # goes at one angle when the camera moves during it

def grid_sheet():
    """(N,N,3) RGB labelled grid, the same for every car."""
    from kit.cars import grid
    return np.asarray(grid(dc.N))

def ensure_paints(cal):
    cal.mkdir(parents=True, exist_ok=True)
    if not all((cal / f"{n}.tga").exists() for n in STATES[1:]):
        dc.make_paints_v2(cal)
    N = dc.N
    if not (cal / "grey.tga").exists():
        Image.fromarray(np.dstack([np.full((N, N), v, np.uint8) for v in (150, 150, 155, 255)]), "RGBA").save(cal / "grey.tga", compression=None)
    if not (cal / "calib.tga").exists():   # the labelled grid is car-independent
        Image.fromarray(grid_sheet()).convert("RGBA").save(cal / "calib.tga", compression=None)
    if not (cal / "spec.tga").exists():   # matte, non-metallic: reflections would swamp the paint colours
        Image.fromarray(np.dstack([np.full((N, N), v, np.uint8) for v in (0, 200, 255, 255)]), "RGBA").save(cal / "spec.tga", compression=None)

def put(src, dst):
    shutil.copyfile(src, dst)   # copyfile gives a fresh timestamp, so iRacing sees the file as new

def iracing_window():
    h = u32.FindWindowW(None, "iRacing")
    if not h:
        sys.exit("iRacing window not found: open the iRacing app and the Paint Shop first")
    return h

def grab(hwnd):
    r = wintypes.RECT(); u32.GetWindowRect(hwnd, ctypes.byref(r))
    vx, vy = u32.GetSystemMetrics(76), u32.GetSystemMetrics(77)   # virtual-screen origin
    full = ImageGrab.grab(all_screens=True)
    return np.asarray(full.crop((r.left - vx, r.top - vy, r.right - vx, r.bottom - vy)).convert("RGB"))

def ctrl_r(hwnd):
    u32.SetForegroundWindow(hwnd); time.sleep(0.15)
    if u32.GetForegroundWindow()!=hwnd:
        raise RuntimeError("Bring iRacing to the front and try again.")
    for vk, up in ((VK_CONTROL, 0), (VK_R, 0), (VK_R, 2), (VK_CONTROL, 2)):
        u32.keybd_event(vk, 0, up, 0); time.sleep(0.03)

def small(img):
    return cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA).astype(np.float32)

def wait_reload(hwnd, before, expect_change, timeout=15):
    """Wait until the view has changed (when it should) and then holds still."""
    t0 = time.time(); prev = small(grab(hwnd)); still = 0; changed = not expect_change
    while time.time() - t0 < timeout:
        time.sleep(0.3)
        cur = small(grab(hwnd))
        # share of pixels that changed clearly, not the mean: a small car (top view) barely moves the window mean
        changed = changed or np.mean(np.abs(cur - before).max(-1) > 12) > 0.003
        still = still + 1 if np.abs(cur - prev).mean() < 0.4 else 0
        prev = cur
        if changed and still >= 3 and time.time() - t0 > 1.5:
            return True
    return False

class Moved(RuntimeError):
    """The camera moved between two paints of one angle."""


def shift(grey, shot, paint):
    """How far (px, typically) the car's own details moved between the grey shot and a later one. Judged inside the painted car only: the iRacing
    window around it never moves. A nudge before the last paint once spoiled 60% of a view without a word (BMW M4 GT4, 2026-12-25)."""
    m = (np.abs(paint.astype(int) - grey).sum(-1) > 40).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    if n < 2: return 0.0
    x, y, w, h = st[1 + st[1:, 4].argmax(), :4]; s = np.s_[max(y - 10, 0):y + h + 10, max(x - 10, 0):x + w + 10]
    sift = cv2.SIFT_create(6000); (ka, da), (kb, db) = [sift.detectAndCompute(cv2.cvtColor(i[s], cv2.COLOR_RGB2GRAY), None) for i in (grey, shot)]
    if da is None or db is None or len(da) < 2 or len(db) < 2: return 0.0
    d = [np.hypot(*np.subtract(kb[a.trainIdx].pt, ka[a.queryIdx].pt)) for a, b in cv2.BFMatcher().knnMatch(da, db, k=2) if a.distance < .75 * b.distance]
    return float(np.median(d)) if len(d) >= 20 else 0.0


def capture_angle(n, hwnd, paint, spec, mip, cal, out):
    d = out / f"{n}"; d.mkdir(parents=True, exist_ok=True)
    before = small(grab(hwnd)); shots = []
    for i, s in enumerate(STATES):
        put(cal / f"{s}.tga", paint)
        if s == "grey":
            put(cal / "spec.tga", spec)
            mip.unlink(missing_ok=True)   # iRacing prefers its cached .mip over the .tga
        ctrl_r(hwnd)
        ok = wait_reload(hwnd, before, expect_change=i > 0)
        if not ok:   # one retry: the keypress can be eaten while the window takes focus
            ctrl_r(hwnd); ok = wait_reload(hwnd, before, expect_change=True)
            if not ok:
                raise RuntimeError(f"No stable reload after {s}. Check the selected car and camera.")
        if u32.GetForegroundWindow()!=hwnd: raise RuntimeError("Paint Shop lost focus.")
        img = grab(hwnd); before = small(img); shots.append(img)
        if i and shift(shots[0], img, shots[1]) > 1.5: raise Moved(f"The camera moved before {s}.")
        Image.fromarray(img).save(d / f"{i}_{s}.png")
        print(f"  {s} captured")


def same_camera_score(uv, mask, grey, calib_shot, grid):
    """Share of decoded pixels whose predicted grid colour matches the grid shot (within 2 px, same lighting)."""
    obs = calib_shot.astype(np.float32) / np.maximum(grey.astype(np.float32), 8) * 150
    pred = cv2.remap(grid, uv[..., 0], uv[..., 1], cv2.INTER_NEAREST).astype(np.float32)
    valid = mask & (grey.mean(-1) > 40)
    e = np.full(mask.shape, 1e9, np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            e = np.minimum(e, np.abs(np.roll(pred, (dy, dx), (0, 1)) - obs).mean(-1))
    return float(np.mean(e[valid] < 45)) if valid.any() else 0.0

def finish(car, out, n_angles):
    views = R / f"cars/{car}/local/views"; views.mkdir(parents=True, exist_ok=True)
    grid = grid_sheet()[:, :, ::-1].copy()
    from kit.forge.views import trim
    saved = []
    for n in range(1, n_angles + 1):
        shots = [cv2.imread(str(out / f"{n}/{i}_{s}.png")) for i, s in enumerate(STATES)]
        if any(im is None for im in shots): raise ValueError("Incomplete capture")
        tries = [dc.decode_v2(*shots[:4], equalise=e, rounds=r) for e, r in ((True, 0), (False, 0), (False, 2))]   # keep whichever the answer key prefers
        scored = [(same_camera_score(t[0], t[1], shots[0], shots[4], grid), t) for t in tries]
        score, (uv, mask, shade, err) = max(scored, key=lambda s: s[0])
        np.savez_compressed(out / f"auto{n}_raw.npz", uv=uv, mask=(mask * 255).astype(np.uint8), shade=shade, err=err.astype(np.float16))
        # whole-cell fixes from the grid shot; the shift vote keeps neighbours on one cell (projected strokes stay unbroken)
        uv, good, _ = dc.refine_with_grid(uv, mask, shots[0], shots[4], grid, vote=21)
        score = same_camera_score(uv, mask, shots[0], shots[4], grid)
        verified = mask & good
        print(f"Angle {n}   {int(mask.sum())} pixels, grid match {score:.1%}",flush=True)
        if score < .45 or verified.sum()<500:
            print("Insufficient grid agreement. Retaining raw shots only.")
            continue
        # Upgrade the accepted baseline only when all original-mask checks pass.
        del tries,scored
        try:
            from refine_views import improve
            with np.load(R/'cars'/car/'islands.npz') as template:
                islands=template['islands']
            prior=dict(uv=uv,mask=mask.astype(np.uint8)*255,verified=verified.astype(np.uint8)*255)
            updated,report=improve(prior,[p[:,:,::-1] for p in shots],islands,grid[:,:,::-1].copy())
            if updated is not prior and report['trusted']>=500:
                uv=updated['uv']
                mask=updated['mask']>128
                verified=updated['verified']>128
                score=updated['score']
                print(f"Refined angle {n}   {int(mask.sum())} pixels, grid match {score:.1%}",flush=True)
        except Exception as exc:
            print(f"Using baseline camera map. Refinement skipped: {exc}",flush=True)
        key = f"capture-{out.name[-15:]}-{n}"
        target = views / key
        if target.with_suffix('.npz').exists():
            raise FileExistsError(key)
        np.savez_compressed(out/f"{key}.npz",uv=uv,mask=(mask*255).astype(np.uint8),
                            verified=(verified*255).astype(np.uint8),shade=shade,score=score)
        shutil.copyfile(out/f"{n}/0_grey.png",target.with_suffix('.png'))
        shutil.copyfile(out/f"{key}.npz",views/f"{key}.tmp")
        (views/f"{key}.tmp").rename(target.with_suffix('.npz'))
        trim(target.with_suffix('.npz'),target.with_suffix('.png'))
        saved.append(key)
    if saved:
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from kit import calibration as kc
        kc.record(R/'cars'/car,saved,FIRST,replace=ANGLES==1)
    return saved


import json
import threading


def paths(car):
    config=json.loads((R/'config.json').read_text(encoding='utf8'))
    cid=str(config.get('customer_id','')).strip()
    if not cid.isdigit():raise ValueError("Set the customer ID in Livery Kit first.")
    meta=R/'cars'/car/'car.json'
    if Path(car).name!=car or car in ('','.','..') or not meta.is_file():raise ValueError('Unsupported car')
    pf=json.loads(meta.read_text(encoding='utf8'))['paint_folder']   # may differ from the id (Caterham)
    if Path(pf).name!=pf or pf in ('','.','..'):raise ValueError("Check paint folder")
    folder=Path(config.get('paint_root',Path.home()/'Documents/iRacing/paint'))/pf
    return folder/f'car_{cid}.tga',folder/f'car_spec_{cid}.tga',folder/f'car_spec_{cid}.mip'


def restore(files,keep):
    for f in files:
        src=keep/f.name
        if src.exists():
            shutil.copy2(src,f)
        else:
            f.unlink(missing_ok=True)


def run(car):
    sys.path.insert(0,str(R))
    from kit.deploy import trading_paints_running
    if trading_paints_running():raise RuntimeError("Close Trading Paints before capture.")
    files=paths(car)
    cal=R/'calib'/car
    ensure_paints(cal)
    paint,spec,mip=files
    paint.parent.mkdir(parents=True,exist_ok=True)
    marker=cal/'studio-interrupted.json'
    if marker.exists():
        record=json.loads(marker.read_text())
        if record['paint']!=str(paint):raise ValueError('Earlier session used a different account.')
        keep=cal/record['session']/'original'
        if not keep.is_dir() or keep.resolve().parent.parent!=cal.resolve():
            raise RuntimeError('Inspect the prior backup before continuing.')
        if input("Interrupted capture. Restore the saved paint first? [y/N] ").lower()!='y':return
        restore(files,keep)
        marker.unlink()
        print('Backup restored. Reload the car.')
        return
    hwnd=iracing_window()
    out=cal/('studio_'+time.strftime('%Y%m%d-%H%M%S'))
    keep=out/'original'
    keep.mkdir(parents=True)
    lock=threading.RLock()
    armed=False
    def recover(*args):
        with lock:
            if armed and marker.exists():
                restore(files,keep)
                marker.unlink()
        return False
    handler=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.DWORD)(recover)
    kernel=ctypes.windll.kernel32
    if not kernel.SetConsoleCtrlHandler(handler,True):raise RuntimeError("Cannot register recovery.")
    n=0
    try:
        if not (u32.RegisterHotKey(None,1,0x4000,VK_F9) and u32.RegisterHotKey(None,2,0x4000,VK_F8)):
            raise RuntimeError("F9 or F8 already in use. Close other capture sessions.")
        print(f"Calibration Studio   |   {car}\nOpen this car in Paint Shop. {"Capture one angle: "+VIEW_HELP[FIRST-1] if ANGLES==1 else "Capture in this order: 1 overhead, 2 front, 3 front 3/4, 4 rear 3/4. Then run Capture side view.bat for the side-on view."}\nF9 = capture angle. Stay still through five paints. Move after the beep. F8 = finish early.\nStops after {ANGLES} angle{"s" if ANGLES>1 else ""}. Leave Trading Paints closed until restoration.",flush=True)
        msg=wintypes.MSG()
        while n<ANGLES and u32.GetMessageW(ctypes.byref(msg),None,0,0)>0:
            if msg.message!=0x0312:continue
            if msg.wParam==2:break
            if msg.wParam!=1:continue
            if u32.GetForegroundWindow()!=hwnd:
                print('Bring Paint Shop forward, then press F9.')
                continue
            if not n:
                if marker.exists():raise RuntimeError("Another capture session is in progress.")
                for f in files:
                    if f.exists():shutil.copy2(f,keep/f.name)
                with marker.open('x') as f:json.dump(dict(paint=str(paint),session=out.name),f)
                armed=True
            print(f'Capturing {n+1} of {ANGLES}',flush=True)
            for go in range(TRIES):
                try:
                    capture_angle(n+1,hwnd,*files,cal,out)
                    break
                except Moved as exc:
                    if go==TRIES-1:raise
                    winsound.Beep(330,400)
                    print(f'{exc} Hands off the mouse: taking this angle again.',flush=True)
                    time.sleep(1.5)
            n+=1
            stop=False
            while u32.PeekMessageW(ctypes.byref(msg),None,0x0312,0x0312,1):
                if msg.wParam==2:stop=True
            winsound.Beep(880,180)
            if stop:break
    finally:
        u32.UnregisterHotKey(None,1)
        u32.UnregisterHotKey(None,2)
        changed=armed and marker.exists()
        recover()
        kernel.SetConsoleCtrlHandler(handler,False)
        if changed:
            print('Original paint and finish restored.',flush=True)
            if u32.GetForegroundWindow()==hwnd:ctrl_r(hwnd)
    if n:
        print('Decoding. Keep this window open.',flush=True)
        saved=finish(car,out,n)
        print(f'Saved {len(saved)} of {n} views. Capture folder: {out}')
        winsound.Beep(1100,240)
        if len(saved)!=n:raise RuntimeError("Some angles need a new capture.")


if __name__=='__main__':
    try:
        args = sys.argv[1:]
        if '--side' in args: args.remove('--side'); args += ['--view', '5']
        if '--view' in args: i = args.index('--view'); ANGLES, FIRST = 1, int(args[i + 1]); del args[i:i + 2]
        if FIRST not in range(1, 6): raise ValueError('--view takes 1 to 5.')
        run(args[0])
    except (Exception,SystemExit) as exc:
        print(f'Capture stopped. {exc}')
        input('Press Enter to close.')
        sys.exit(1)

