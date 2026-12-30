"""A number panel where the paint hides the race number: white on yellow, black on a navy stripe (user, 2026-12-30). Only there; a readable number gets none."""
import cv2, numpy as np
from . import judge as J, transfer as T

NEAR = 12          # Lab lightness: beside a panel, a number this close to unreadable gets one too, so the car's numbers match


def share(l, dark, near=0):
    """0..1: how much of a number's place it can be read on. l: lightness of the paint there."""
    return float((l > 40 + near if dark else l < 70 - near).mean())


def colour(pal, dark):
    """The livery's own darkest colour under a light number (lightest under a dark one), or near black/white when it has none."""
    pal = np.asarray(pal, np.uint8).reshape(-1, 3); l = T.lab(pal[None])[0, :, 0]; k = int(l.argmax() if dark else l.argmin())
    return pal[k].tolist() if (l[k] > 75 if dark else l[k] < 40) else [244, 244, 242] if dark else [22, 22, 24]


def panel(m, islands):
    """(H,W) 0..1: a rounded panel a little larger than a number's place, on its own part only."""
    yy, xx = np.mgrid[:islands.shape[0], :islands.shape[1]].astype(np.float32)
    ys, xs = np.nonzero(m); (cx, cy), (w, h), a = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32)); s = min(w, h); r = .3 * s; c, n = np.cos(np.radians(a)), np.sin(np.radians(a))
    u = np.abs((xx - cx) * c + (yy - cy) * n) - w / 2 - .2 * s + r; v = np.abs((yy - cy) * c - (xx - cx) * n) - h / 2 - .2 * s + r
    d = np.hypot(np.maximum(u, 0), np.maximum(v, 0)) + np.minimum(np.maximum(u, v), 0) - r; return np.clip(.5 - d, 0, 1) * (islands == np.bincount(islands[m]).argmax())


def sheet(car, islands, X, rgb, pal):
    """(H,W,4) with a rounded panel on each number that needs it, or None. rgb: the paint so far, artwork included."""
    dark = J.dark(car); bs = J.boxes(car, islands, X); ls = [T.lab(rgb[m][None].copy())[0, :, 0] for m in bs]
    if not any(share(l, dark) < J.NUMBER for l in ls): return None
    out = np.zeros((*islands.shape, 4), np.uint8); out[..., :3] = colour(pal, dark)
    for m, l in zip(bs, ls):
        if share(l, dark, NEAR) >= J.NUMBER: continue
        out[..., 3] = np.maximum(out[..., 3], (panel(m, islands) * 255).astype(np.uint8))
    return out
