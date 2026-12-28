"""Lettering and lines drawn as strokes instead of typed: spray paint, brush, marker.

A stroke is a list of points (x, y, width) in canvas pixels. Repeat a point to make a hard corner.
Draw every letter yourself; the unevenness is the reason to use this instead of a font.
"""
import cv2
import numpy as np
from scipy.interpolate import CubicSpline

from .inks import noise


def path(stroke, step=6):
    """Smooth between points, hard corner where a point is repeated."""
    pts = [np.float32(p) for p in stroke]
    parts = [[pts[0]]]
    for a, b in zip(pts, pts[1:]):
        if np.allclose(a, b):
            parts.append([b])
        else:
            parts[-1].append(b)
    out = []
    for s in parts:
        if len(s) < 2:
            continue
        s = np.array(s)
        length = np.hypot(*np.diff(s[:, :2], axis=0).T)
        d = np.r_[0, np.cumsum(np.sqrt(length))]
        t = np.linspace(0, d[-1], max(int(length.sum() / step), 4))
        out.append(CubicSpline(d, s, bc_type="natural")(t) if len(s) > 2 else np.stack([np.interp(t, d, s[:, i]) for i in range(3)], 1))
    return np.concatenate(out)


def move(strokes, x=0, y=0, size=1.0, rise=0.0):
    """Place strokes drawn in their own small box. rise tilts the baseline."""
    return [[(x + px * size, y + py * size - px * size * rise, w * size) for px, py, w in s] for s in strokes]


def lay(strokes, w, h, seed=1, drips=(), until=1.0, half=True):
    """(solid, mist), both 0 to 1. drips are (x, y, length, width). until below 1 draws only the first part, in writing order."""
    q = 2 if half else 1
    rnd = np.random.default_rng(seed)
    solid, mist = np.zeros((h // q, w // q), np.uint8), np.zeros((h // q, w // q), np.uint8)
    lines = [path(s) for s in strokes]
    left = int(sum(map(len, lines)) * until)
    dot = lambda x, y, d: cv2.circle(solid, (int(x / q * 16), int(y / q * 16)), max(1, int(d / 2 / q * 16)), 255, -1, cv2.LINE_AA, 4)
    for p in lines:
        wobble = 1 + np.convolve(rnd.normal(0, 1, len(p) + 40), np.ones(40) / 40, "valid")[:len(p)] * .16
        for (x, y, d), k in zip(p[:max(0, left)], wobble):
            dot(x, y, max(d * k, 6))
            cv2.circle(mist, (int(x / q), int(y / q)), int(d * .62 / q), 255, -1)
        left -= len(p)
    if until >= 1:
        for x, y, length, d in drips:
            n = max(2, int(length / 3))
            xs = x + np.cumsum(rnd.normal(0, .22, n))
            for i in range(n):
                t = i / n
                dot(xs[i], y + i * 3, d * (1 - .45 * t) + (d * .22 if t > .96 else 0))
    big = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    return big(solid), big(cv2.GaussianBlur(mist, (0, 0), 26 / q))


def spray(base, strokes, colour=(254, 249, 238), light=None, drips=(), seed=8, until=1.0):
    """Spray paint on a surface: solid middle, grainy skirt, mist, worn patches. base is RGB 0 to 255.
    light (0 to about 1.2, one channel) is the surface's own folds and shadows, so the paint sits in the scene."""
    h, w = base.shape[:2]
    solid, mist = lay(strokes, w, h, seed, drips, until)
    rnd = np.random.default_rng(seed)
    soft = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    fine = np.clip((soft(rnd.random((h, w), np.float32), 1.1) - .5) * 3.6 + .5, 0, 1)
    clump = np.clip((soft(rnd.random((h, w), np.float32), 2.2) - .5) * 7 + .5, 0, 1)
    grain, patches = fine * .6 + clump * .4, noise(h, w, 150, seed + 1, 3)
    wide = soft(solid, 17)
    a = np.clip((soft(solid, 5) - .40) * 2.6, 0, 1)
    a = np.maximum(a, np.clip((wide * 1.25 - grain * .95) * 2.2 + .12 * wide, 0, 1) * .92)
    a = np.maximum(a, mist * (.05 + .26 * fine) * (.5 + .9 * patches))
    a = a * (1 - .8 * np.clip((noise(h, w, 11, seed + 2, 3) * .6 + patches * .5 - .84) * 9, 0, 1))
    a = np.clip(a, 0, 1)[..., None]
    shade = 1 if light is None else np.clip(light, .62, 1.18)[..., None] ** .8
    return np.clip(base * (1 - a) + np.float32(colour) * shade * (.95 + .05 * fine[..., None]) * a, 0, 255).astype(np.uint8)
