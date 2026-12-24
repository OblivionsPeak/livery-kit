"""Register a generated view onto the real calibrated shot by structure (edges), not colour: klein repaints the car,
so colours change completely, but panel lines, lights, wheels and the outline stay. Affine ECC first, then a dense,
heavily smoothed optical flow for the few-pixel local drift that an affine can't fix."""
import numpy as np, cv2


def structure(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g).astype(np.float32)
    m = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    m = np.log1p(m); m = cv2.GaussianBlur(m, (0, 0), 1.2)
    return (m / max(m.max(), 1e-6) * 255).astype(np.uint8)


def ncc(a, b, m):
    a = a[m].astype(np.float32); b = b[m].astype(np.float32)
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-6))


def register(tile, view, flow=True, max_flow=18.0, smooth=10.0):
    """Returns (aligned tile, score before, score after, flow magnitude p95). Score = structure NCC inside the car."""
    sa = structure(view["grey"]); sb = structure(tile)
    region = cv2.dilate(view["mask"].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    s0 = ncc(sa, sb, region)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(cv2.GaussianBlur(sa, (0, 0), 3).astype(np.float32), cv2.GaussianBlur(sb, (0, 0), 3).astype(np.float32),
                                       warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6),
                                       region.astype(np.uint8), 5)
    except cv2.error:
        pass
    h, w = sa.shape
    tile = cv2.warpAffine(tile, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    p95 = 0.0
    if flow:
        sb = structure(tile)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        f = dis.calc(sa, sb, None)                                   # sa(x) ~ sb(x + f(x))
        for c in range(2):
            f[..., c] = cv2.GaussianBlur(cv2.medianBlur(f[..., c], 5), (0, 0), smooth)
        mag = np.hypot(f[..., 0], f[..., 1]); f *= np.minimum(1, max_flow / np.maximum(mag, 1e-6))[..., None]
        p95 = float(np.percentile(mag[view["mask"]], 95)) if view["mask"].any() else 0.0
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        tile = cv2.remap(tile, xs + f[..., 0], ys + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    s1 = ncc(sa, structure(tile), region)
    return tile, s0, s1, p95
