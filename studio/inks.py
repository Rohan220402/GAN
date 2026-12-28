"""Print and paper effects for posters: cut-outs, screen printing, torn paper, wear.
Everything here is deterministic image processing on a real photo; nothing is generated."""
import math
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import skia

LINEAR = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
CUBIC = skia.SamplingOptions(skia.CubicResampler.Mitchell())


def rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) if isinstance(c, str) else tuple(int(v) for v in c)


def col(c, a=255):
    return skia.Color(*rgb(c), int(a))


@lru_cache(maxsize=24)
def noise(h, w, size, seed, octaves=4):
    """Cloudy noise from 0 to 1. size is the largest blob in pixels."""
    out, amp, total = np.zeros((h, w), np.float32), 1.0, 0.0
    rnd = np.random.default_rng(seed)
    for o in range(octaves):
        s = max(2.0, size / 2 ** o)
        g = rnd.random((int(h / s) + 3, int(w / s) + 3), np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        total += amp
        amp *= 0.55
    lo, hi = np.percentile(out[::7, ::7], (0.5, 99.5))
    return np.clip((out - lo) / (hi - lo), 0, 1)


def screen(h, w, cell, angle):
    """Halftone screen, 0 to 1, like the dot film used for screen printing."""
    a = math.radians(angle)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x * math.cos(a) + y * math.sin(a)) * 2 * math.pi / cell, (-x * math.sin(a) + y * math.cos(a)) * 2 * math.pi / cell
    return (np.cos(u) + np.cos(v)) / 4 + 0.5


# ---------- cut-out
class Cutter:
    """Finds the person or object in a photo with BiRefNet (MIT, weights cleared for paid work by its author). Runs on the CPU."""
    def __init__(self, model: Path):
        self.model, self.session, self.lock = model, None, threading.Lock()

    def mask(self, img: np.ndarray) -> np.ndarray:
        import onnxruntime as ort
        with self.lock:
            if self.session is None:
                o = ort.SessionOptions()
                o.enable_cpu_mem_arena = False  # give the memory back between photos
                self.session = ort.InferenceSession(str(self.model), o, providers=["CPUExecutionProvider"])
            x = cv2.resize(img, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            x = ((x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).astype(np.float32).transpose(2, 0, 1)[None]
            y = self.session.run(None, {self.session.get_inputs()[0].name: x})[0].squeeze()
        y = 1 / (1 + np.exp(-y.astype(np.float32)))
        m = cv2.resize(y, img.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        return np.clip((m - 0.3) / 0.45, 0, 1).astype(np.float32)


# ---------- tone and ink
def tone(img, punch=1.0, lo=2, hi=98, mask=None):
    """Greyscale with strong local contrast, stretched to full range inside the mask."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255 if img.ndim == 3 else img.astype(np.float32) / 255
    s = max(g.shape) / 26
    g = g + (g - cv2.GaussianBlur(g, (0, 0), s)) * 0.75 * punch + (g - cv2.GaussianBlur(g, (0, 0), s / 9)) * 0.9 * punch
    pick = g[mask > 0.6] if mask is not None and (mask > 0.6).any() else g
    a, b = np.percentile(pick, (lo, hi))
    return np.clip((g - a) / max(1e-3, b - a), 0, 1)


def curve(g, gamma=1.0, contrast=1.0):
    g = np.clip(g, 0, 1) ** gamma
    return np.clip((g - 0.5) * contrast + 0.5, 0, 1)


def inked(g, palette, cell=11, angle=22, dots=0.9, grain=0.10, seed=1):
    """Prints a greyscale image in a few flat inks. Between two inks the tone becomes halftone dots."""
    h, w = g.shape
    rnd = np.random.default_rng(seed)
    g = g + (cv2.resize(rnd.random((h // 2 + 1, w // 2 + 1), np.float32), (w, h)) - 0.5) * grain
    k = len(palette) - 1
    v = np.clip(g, 0, 0.9999) * k
    i = v.astype(np.int32)
    i = i + ((v - i) > 0.5 + (screen(h, w, cell, angle) - 0.5) * dots)
    return np.array([rgb(c) for c in palette], np.uint8)[np.clip(i, 0, k)]


def graded(img, palette, mask=None, keep=0.0, steps=5, crisp=0.55, gamma=1.0, punch=1.0, grit=0.10, seed=1, warm=1.35):
    """A photo pushed into a colour scheme but still a photo: smooth tones, a hint of flat steps, film grit.
    keep is how much of the photo's own colour survives, 0 to 1."""
    h, w = img.shape[:2]
    g = curve(tone(img, punch, mask=mask), gamma)
    rnd = np.random.default_rng(seed)
    fine = cv2.resize(rnd.normal(0, 1, (h // 2 + 1, w // 2 + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    clump = cv2.resize(rnd.normal(0, 1, (h // 5 + 1, w // 5 + 1)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    g = np.clip(g + (fine * 0.7 + clump * 0.5) * grit * (0.35 + 1.3 * np.sqrt(np.clip(g * (1 - g), 0, 1))), 0, 1)
    v = g * steps
    flat_ = np.floor(v) + np.clip((v - np.floor(v) - 0.5) / max(0.02, 1 - crisp) + 0.5, 0, 1)
    g = flat_ / steps
    stops = np.linspace(0, 1, len(palette))
    inks_ = np.array([rgb(c) for c in palette], np.float32)
    lut = np.stack([np.interp(np.linspace(0, 1, 1024), stops, inks_[:, i]) for i in range(3)], 1).astype(np.float32)
    out = lut[(g * 1023).astype(np.int32)]
    if keep:
        lab, own = (cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for x in (out, img))
        own[..., 1:] = np.clip(own[..., 1:] * warm, -80, 80)
        lab[..., 1:] = lab[..., 1:] * (1 - keep) + own[..., 1:] * keep
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255
    return out.astype(np.uint8)


def rgba(px, alpha):
    a = alpha if alpha.dtype == np.uint8 else (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    return np.dstack((px, a))


# ---------- paper
def scissors(mask, width, seed=1, facets=3.0):
    """The paper left around a figure cut out by hand: uneven width, slightly straight cuts."""
    solid = (mask > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(solid)
    for i in range(1, n):  # loose crumbs would become white blobs
        if stats[i, cv2.CC_STAT_AREA] < solid.size * 0.0008:
            solid[lab == i] = 0
    dist = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    h, w = solid.shape
    grown = (dist < width * (0.55 + 0.9 * noise(h, w, width * 9, seed, 3))).astype(np.uint8)
    contours, _ = cv2.findContours(grown, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = np.zeros((h, w), np.uint8)
    polys = [cv2.approxPolyDP(c, facets, True) for c in contours if cv2.contourArea(c) > width * width * 2]
    cv2.fillPoly(out, polys, 255, cv2.LINE_AA)
    return out


def torn(h, w, margin, seed=1, rough=1.0):
    """(sheet, lip): a sheet with torn edges, and the wider white fibre edge under its print."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    big, mid, fine = noise(h, w, margin * 7, seed, 2), noise(h, w, margin * 1.1, seed + 1, 4), noise(h, w, 9, seed + 2, 2)
    edge = margin * (0.55 + rough * (0.75 * (big - 0.5) + 0.55 * (mid - 0.5) + 0.10 * (fine - 0.5)))
    lip = margin * (0.10 + 0.42 * noise(h, w, margin * 2.2, seed + 3, 4) ** 2)
    soft = lambda e: np.clip((d - e) / 1.6 + 0.5, 0, 1)
    return soft(edge + lip), soft(edge)


def worn(h, w, amount, seed=1):
    """Where ink is missing: 0 is intact, 1 is bare paper. Fine flecks that gather in patches, plus scratches."""
    where = noise(h, w, max(h, w) / 5, seed, 3)
    b = noise(h, w, 15, seed + 1, 3)
    m = np.clip((b * 0.8 + where * 0.42 - (1.10 - amount * 0.55)) * 14, 0, 1)
    rnd = np.random.default_rng(seed)
    lines = np.zeros((h, w), np.uint8)
    for _ in range(int(160 * amount * h * w / 7.2e6)):
        p = rnd.uniform((0, 0), (w, h))
        a_, ln = rnd.normal(1.45, 0.25), rnd.uniform(40, 380)
        q = p + ln * np.array((math.cos(a_), math.sin(a_)))
        cv2.line(lines, tuple(map(int, p)), tuple(map(int, q)), int(rnd.integers(70, 210)), 1, cv2.LINE_AA)
    dust = (noise(h, w, 4, seed + 5, 1) > 0.996 - amount * 0.012).astype(np.float32)
    return np.clip(np.maximum(m, lines / 255 * (b > 0.42)) + dust * 0.7, 0, 1)


def finish(px, paper, seed=1, wear=0.18, grain=16, creases=2, fade=0.05, guard=None):
    """Last pass over the whole poster, so all layers look printed on the same sheet."""
    h, w = px.shape[:2]
    out = px.astype(np.float32)
    p = np.array(rgb(paper), np.float32)
    m = worn(h, w, wear, seed)[..., None]
    if guard is not None:  # faces and words lose far less ink than the background
        m = m * (1 - 0.8 * guard[..., None])
    out = out * (1 - m * 0.85) + p * m * 0.85
    out = out * (1 - fade) + p * fade * 0.9 + 4
    rnd = np.random.default_rng(seed)
    g = rnd.normal(0, 1, (h // 2 + 1, w // 2 + 1)).astype(np.float32)
    fine = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR) * 0.8 + cv2.resize(rnd.normal(0, 1, (h // 4 + 1, w // 4 + 1)).astype(np.float32), (w, h)) * 0.5
    out += (fine * grain)[..., None] * (0.55 + 0.45 * (1 - np.abs(out.mean(2, keepdims=True) / 127.5 - 1)))
    out *= (1 - 0.09 * noise(h, w, 900, seed + 9, 3))[..., None]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    for i in range(creases):  # folds: a light ridge beside a dark one
        a = rnd.normal(0, 0.012) + (math.pi / 2 if i % 2 else 0)
        c = (rnd.uniform(0.3, 0.7) * w, rnd.uniform(0.35, 0.65) * h)
        d = (y - c[1]) * math.cos(a) - (x - c[0]) * math.sin(a) + (noise(h, w, 60, seed + 20 + i, 2) - 0.5) * 7
        out += ((np.exp(-(d / 1.8) ** 2) * 46 - np.exp(-((d - 5) / 5) ** 2) * 26) * (0.25 + noise(h, w, 200, seed + 30 + i, 3)))[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------- canvas
def image(px, premul=False):
    px = np.ascontiguousarray(px if px.shape[2] == 4 else np.dstack((px, np.full(px.shape[:2], 255, np.uint8))))
    return skia.Image.fromarray(px, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType if premul else skia.kUnpremul_AlphaType).withDefaultMipmaps()


class Sheet:
    """A drawing surface with the few operations a collage needs."""
    def __init__(self, w, h, fill=None):
        self.w, self.h = w, h
        self.s = skia.Surface(w, h)
        self.c = self.s.getCanvas()
        if fill:
            self.c.drawColor(col(fill))

    def pixels(self, premul=False):
        px = np.zeros((self.h, self.w, 4), np.uint8)
        kind = skia.kPremul_AlphaType if premul else skia.kUnpremul_AlphaType
        self.s.readPixels(skia.ImageInfo.Make(self.w, self.h, skia.kRGBA_8888_ColorType, kind), px, self.w * 4, 0, 0)
        return px

    def put(self, px, cx, cy, width=None, turn=0.0, flip=False, shadow=0.0, alpha=1.0, blend=None, premul=False):
        """Glues a picture down with its middle at cx, cy."""
        im = px if isinstance(px, skia.Image) else image(px, premul)
        s = (width or im.width()) / im.width()
        c = self.c
        c.save()
        c.translate(cx, cy)
        c.rotate(turn)
        c.scale(-s if flip else s, s)
        x, y = -im.width() / 2, -im.height() / 2
        if shadow:
            f = skia.ImageFilters.DropShadowOnly(shadow * .5 / s, shadow * .7 / s, shadow * .55 / s, shadow * .55 / s, skia.Color(0, 0, 0, 150))
            c.drawImage(im, x, y, LINEAR, skia.Paint(ImageFilter=f))
        p = skia.Paint(AntiAlias=True, Alphaf=alpha)
        if blend:
            p.setBlendMode(blend)
        c.drawImage(im, x, y, CUBIC if s > 1.2 else LINEAR, p)
        c.restore()

    def fill(self, path, colour, alpha=255, stroke=0, blend=None):
        p = skia.Paint(AntiAlias=True, Color=col(colour, alpha))
        if stroke:
            p.setStyle(skia.Paint.kStroke_Style)
            p.setStrokeWidth(stroke)
            p.setStrokeJoin(skia.Paint.kRound_Join)
        if blend:
            p.setBlendMode(blend)
        self.c.drawPath(path, p)


def lit(img, floor=0.06, gain=1.15):
    """Fire, sparks or light shot on black: black becomes transparent."""
    f = img.astype(np.float32) / 255
    a = np.clip((f.max(2) - floor) / (1 - floor) * gain, 0, 1)
    return rgba((np.clip(f / np.maximum(a, 0.02)[..., None], 0, 1) * 255).astype(np.uint8), a)


def rain(w, h, n, seed=1, angle=0.16, colour="#ffffff", length=(120, 520), alpha=(40, 150), thick=(1.5, 5)):
    rnd = np.random.default_rng(seed)
    s = Sheet(w, h)
    for _ in range(n):
        x, y, d = rnd.uniform(-0.1, 1.1) * w, rnd.uniform(-0.1, 1) * h, rnd.random() ** 2
        ln = length[0] + (length[1] - length[0]) * d
        k = thick[0] + (thick[1] - thick[0]) * d
        s.fill(poly([(x, y), (x - ln * angle - k / 2, y + ln), (x - ln * angle + k / 2, y + ln)]), colour, alpha[0] + (alpha[1] - alpha[0]) * rnd.random())
    return s.pixels()


def poly(points, closed=True):
    p = skia.Path()
    p.addPoly([skia.Point(float(x), float(y)) for x, y in points], closed)
    return p


def rays(cx, cy, r, n, seed=1, fill=0.5, jitter=0.3):
    """Sunburst wedges."""
    rnd = np.random.default_rng(seed)
    p = skia.Path()
    step = 2 * math.pi / n
    for i in range(n):
        a = i * step + rnd.uniform(-1, 1) * step * jitter * 0.4
        b = a + step * fill * (1 + rnd.uniform(-1, 1) * jitter)
        p.addPoly([skia.Point(cx, cy), skia.Point(cx + math.cos(a) * r, cy + math.sin(a) * r), skia.Point(cx + math.cos(b) * r, cy + math.sin(b) * r)], True)
    return p


def splatter(cx, cy, r, n, seed=1, aim=None):
    """Ink thrown at the paper: many drops near the middle, stretched ones further out."""
    rnd = np.random.default_rng(seed)
    p = skia.Path()
    for _ in range(n):
        a = rnd.uniform(0, 2 * math.pi) if aim is None else rnd.normal(aim, 0.5)
        d = r * abs(rnd.normal(0, 0.55))
        size = r * 0.055 * rnd.pareto(2.4) * (1.1 - min(1, d / r / 1.6)) + r * 0.003
        size = min(size, r * 0.09)
        m = skia.Matrix()
        m.setRotate(math.degrees(a))
        m.postTranslate(cx + math.cos(a) * d, cy + math.sin(a) * d)
        blob = skia.Path()
        blob.addOval(skia.Rect.MakeXYWH(-size * (1 + 2 * d / r), -size, size * 2 * (1 + 1.4 * d / r), size * 2))
        blob.transform(m)
        p.addPath(blob)
    return p


def burst(cx, cy, rx, ry, points, seed=1, depth=0.3):
    rnd = np.random.default_rng(seed)
    pts = []
    for i in range(points * 2):
        a = i * math.pi / points + rnd.uniform(-.05, .05)
        k = (1 + rnd.uniform(-.1, .16)) if i % 2 == 0 else 1 - depth + rnd.uniform(-.05, .05)
        pts.append((cx + math.cos(a) * rx * k, cy + math.sin(a) * ry * k))
    return poly(pts)
