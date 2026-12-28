"""Collage posters, built as separate layers from real photos.

A Poster is a size plus a list of Layers. Positions and widths are shares of the
poster, not pixels, so the same poster can be flattened, exported layer by layer,
laid out at another size, or animated later. People in photos are only cut out and
printed in fewer inks: their faces are never redrawn.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import skia
from PIL import Image

from . import inks as K
from . import lettering


@dataclass
class Layer:
    name: str
    kind: str               # background, photo, title, text, element
    px: np.ndarray          # RGBA, not premultiplied
    x: float = 0.5          # middle, share of the width
    y: float = 0.5          # middle, share of the height
    width: float = 1.0      # share of the poster width
    turn: float = 0.0
    flip: bool = False
    shadow: float = 0.0     # share of the width
    alpha: float = 1.0
    multiply: bool = False


@dataclass
class Poster:
    w: int
    h: int
    layers: list[Layer] = field(default_factory=list)
    paper: str = "#efe6d2"
    wear: float = 0.18
    grain: float = 15
    creases: int = 2
    frame: float = 0.0      # torn edge, share of the width
    frame_paper: str = "#e9e0cc"
    seed: int = 1

    def add(self, name, kind, px, x=0.5, y=0.5, width=1.0, **kw):
        self.layers.append(Layer(name, kind, px, x, y, width, **kw))

    def flatten(self) -> np.ndarray:
        s = K.Sheet(self.w, self.h, self.paper)
        for l in self.layers:
            s.put(l.px, l.x * self.w, l.y * self.h, l.width * self.w, l.turn, l.flip, l.shadow * self.w, l.alpha,
                  skia.BlendMode.kMultiply if l.multiply else None)
        px = s.pixels()[..., :3]
        g = K.Sheet(self.w // 4, self.h // 4)
        for l in self.layers:
            if l.kind in ("photo", "title", "text"):
                g.put(l.px, l.x * g.w, l.y * g.h, l.width * g.w, l.turn, l.flip)
        guard = cv2.resize(g.pixels()[..., 3], (self.w, self.h)).astype(np.float32) / 255
        if self.frame:
            sheet, lip = K.torn(self.h, self.w, self.frame * self.w, self.seed)
            back = np.empty_like(px)
            back[:] = K.rgb(self.frame_paper)
            shade = cv2.GaussianBlur(lip, (0, 0), self.w / 170)[..., None]
            back = back * (1 - 0.35 * shade)
            white = np.array((250, 246, 236), np.float32) * (0.86 + 0.14 * K.noise(self.h, self.w, 14, 5, 3)[..., None])
            px = back * (1 - lip[..., None]) + white * lip[..., None] * (1 - sheet[..., None]) + px * sheet[..., None]
        return K.finish(px, self.paper, self.seed, self.wear, self.grain, self.creases, guard=guard)

    def export(self, folder: Path):
        """One PNG per layer plus layers.json, for animation or for finishing by hand."""
        folder.mkdir(parents=True, exist_ok=True)
        info = []
        for n, l in enumerate(self.layers):
            file = f"{n:02d}-{l.name}.png"
            Image.fromarray(l.px).save(folder / file, compress_level=3)
            info.append({k: getattr(l, k) for k in ("name", "kind", "x", "y", "width", "turn", "flip", "shadow", "alpha", "multiply")} | {"file": file})
        (folder / "layers.json").write_text(json.dumps({"width": self.w, "height": self.h, "layers": info}, indent=1, default=float), "utf-8")


# ---------- photos
@dataclass
class Photo:
    img: np.ndarray         # RGB
    mask: np.ndarray        # 0 to 1

    def crop(self, x0, y0, x1, y1):
        h, w = self.mask.shape
        a, b, c, d = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
        return Photo(self.img[b:d, a:c], self.mask[b:d, a:c])

    def tight(self):
        ys, xs = np.where(self.mask > 0.5)
        return Photo(self.img[ys.min():ys.max() + 1, xs.min():xs.max() + 1], self.mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1])

    def resize(self, w):
        s = w / self.img.shape[1]
        size = (int(w), int(self.img.shape[0] * s))
        how = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
        return Photo(cv2.resize(self.img, size, interpolation=how), np.clip(cv2.resize(self.mask, size, interpolation=how), 0, 1))


def cutout(photo: Photo, w, palette, rim=18, rim_colour="#f3ecdc", cell=10, angle=22, gamma=1.0, punch=1.0, dots=0.9, seed=1, open_bottom=True):
    """The person or object printed in a few inks, with the paper left around it by the scissors."""
    p = photo.resize(w)
    pad = int(rim * 2.2) + 4
    img = cv2.copyMakeBorder(p.img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    m = cv2.copyMakeBorder(p.mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    if photo.img.shape[1] * 1.3 < w:  # enlarged: smooth the jagged edge of a small photo
        m = np.clip((cv2.GaussianBlur(m, (0, 0), w / photo.img.shape[1] * 0.9) - 0.42) * 5, 0, 1)
    px = K.inked(K.curve(K.tone(img, punch, mask=m), gamma), palette, cell, angle, dots, seed=seed)
    a = m[..., None]
    out = (px * a + np.array(K.rgb(rim_colour), np.float32) * (1 - a)).astype(np.uint8)
    alpha = K.scissors(m, rim, seed) if rim else (m * 255).astype(np.uint8)
    if open_bottom:  # no paper edge where the photo itself ends
        out, alpha = out[:-pad], alpha[:-pad]
    return K.rgba(out, alpha)


def portrait(photo: Photo, w, palette, keep=0.0, rim=9, rim_colour="#f3ecdc", seed=1, open_bottom=True, **grade):
    """The person or object as a graded photo with a thin scissor edge. This is the main look."""
    p = photo.resize(w)
    pad = int(rim * 2.2) + 4
    px = K.graded(p.img, palette, p.mask, keep, seed=seed, **grade)
    px = cv2.copyMakeBorder(px, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    m = cv2.copyMakeBorder(p.mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    if not rim:
        return K.rgba(px, m)
    a = m[..., None]
    out = (px * a + np.array(K.rgb(rim_colour), np.float32) * (1 - a)).astype(np.uint8)
    alpha = K.scissors(m, rim, seed, 1.6)
    if open_bottom:
        out, alpha = out[:-pad], alpha[:-pad]
    return K.rgba(out, alpha)


def scene(img, w, h, palette, at=(0.5, 0.5), zoom=1.0, **grade):
    """A graded photo filling w by h."""
    s = max(w / img.shape[1], h / img.shape[0]) * zoom
    big = cv2.resize(img, (math.ceil(img.shape[1] * s), math.ceil(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    y, x = int((big.shape[0] - h) * at[1]), int((big.shape[1] - w) * at[0])
    return K.rgba(K.graded(big[y:y + h, x:x + w], palette, **grade), np.full((h, w), 255, np.uint8))


def backdrop(img, w, h, palette, cell=12, angle=40, gamma=1.0, blur=0.0, seed=1, dots=0.9, punch=0.8):
    """A photo filling the whole poster, pushed back into dark or light inks."""
    s = max(w / img.shape[1], h / img.shape[0])
    big = cv2.resize(img, (math.ceil(img.shape[1] * s), math.ceil(img.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
    y, x = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
    big = big[y:y + h, x:x + w]
    if blur:
        big = cv2.GaussianBlur(big, (0, 0), blur)
    return K.rgba(K.inked(K.curve(K.tone(big, punch), gamma), palette, cell, angle, dots, seed=seed), np.full((h, w), 255, np.uint8))


# ---------- titles
def _path(text, font, w, look="plain", rough=0.7, lean=0.0, tall=1.0):
    contours = lettering.outlines(lettering.clean(text), font, look, rough)
    xy = np.concatenate(contours)
    lo, hi = xy.min(0), xy.max(0)
    s = w / (hi[0] - lo[0] + lean * (hi[1] - lo[1]))
    path = skia.Path()
    for c in contours:
        q = (c - lo) * s
        q[:, 1] *= tall
        q[:, 0] += ((hi[1] - lo[1]) * s * tall - q[:, 1]) * lean / tall
        path.addPoly([skia.Point(float(x), float(y)) for x, y in q], True)
    b = path.computeTightBounds()
    return path, b.width(), b.height()


def _wear(px, amount, seed, colour=None):
    """Rubs ink off a layer: to transparent, or to a colour underneath."""
    m = K.worn(*px.shape[:2], amount, seed)
    if colour is None:
        px[..., 3] = (px[..., 3] * (1 - m)).astype(np.uint8)
    else:
        px[..., :3] = (px[..., :3] * (1 - m[..., None]) + np.array(K.rgb(colour)) * m[..., None]).astype(np.uint8)
    return px


def flat(text, font, w, colour, look="plain", rim=None, rim_w=0.0, lean=0.0, tall=1.0, wear=0.0, seed=1, rough=0.7):
    path, pw, ph = _path(text, font, w, look, rough, lean, tall)
    e = rim_w * w
    pad = int(e) + 4
    s = K.Sheet(int(pw) + 2 * pad, int(ph) + 2 * pad)
    s.c.translate(pad, pad)
    if rim:
        s.fill(path, rim, stroke=e * 2)
    s.fill(path, colour)
    px = s.pixels()
    return _wear(px, wear, seed) if wear else px


def shattered(text, font, w, fill, ink, lean=0.12, tall=1.0, pieces=26, spread=0.006, seed=1, wear=0.2, drop=0.012, line=0.0045):
    """Letters broken into shards that have slipped apart."""
    path, pw, ph = _path(text, font, w, "plain", 0.5, lean, tall)
    rnd = np.random.default_rng(seed)
    pad = int(w * 0.05)
    s = K.Sheet(int(pw) + 2 * pad, int(ph) + 2 * pad)
    s.c.translate(pad, pad)
    pts = rnd.uniform((0, 0), (pw, ph), (pieces, 2))
    wob = lambda q: q + np.column_stack([np.sin(q[:, 1] / 23 + q[:, 0] / 61 + k) + 0.6 * np.sin(q[:, 0] / 9 + q[:, 1] / 13 + 2 * k) for k in (0, 1.7)]) * w * 0.0028
    shards = []
    for i, p in enumerate(pts):
        cell = np.array([(-pad, -pad), (pw + pad, -pad), (pw + pad, ph + pad), (-pad, ph + pad)], float)
        for j, q in enumerate(pts):
            if i != j:
                cell = _clip(cell, (p + q) / 2, q - p)
        if len(cell) < 3:
            continue
        dense = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 9)), endpoint=False)[:, None] for a, b in zip(cell, np.roll(cell, -1, 0))])
        piece = skia.Op(path, K.poly(wob(dense)), skia.PathOp.kIntersect_PathOp)
        if piece is None or piece.isEmpty():
            continue
        m = skia.Matrix()
        m.setRotate(float(rnd.normal(0, 1.5)), float(p[0]), float(p[1]))
        away = (p - (pw / 2, ph / 2)) / w * 0.02 * w
        m.postTranslate(float(rnd.normal(0, spread) * w + away[0]), float(rnd.normal(0, spread) * w + away[1]))
        piece.transform(m)
        shards.append(piece)
    s.c.save()
    s.c.translate(drop * w, drop * w * 1.2)
    for p in shards:
        s.fill(p, ink, stroke=w * 0.024)
        s.fill(p, ink)
    s.c.restore()
    for p in shards:
        s.fill(p, ink, stroke=w * 0.021)
    layer = K.Sheet(s.w, s.h)
    layer.c.translate(pad, pad)
    for p in shards:
        layer.fill(p, fill)
        layer.c.save()
        layer.c.clipPath(p, True)
        layer.fill(p, ink, stroke=w * line)
        layer.c.restore()
    top = _wear(layer.pixels(), wear, seed, ink)
    s.c.resetMatrix()
    s.c.drawImage(K.image(top), 0, 0)
    return s.pixels()


def _clip(polygon, point, normal):
    side = (polygon - point) @ normal
    out = []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        if side[i] <= 0:
            out.append(polygon[i])
        if (side[i] < 0) != (side[j] < 0) and side[i] != side[j]:
            out.append(polygon[i] + (polygon[j] - polygon[i]) * side[i] / (side[i] - side[j]))
    return np.array(out) if out else np.zeros((0, 2))


def carved(text, font, w, fill, light, side, ink, depth=(0.03, 0.05), lean=0.0, tall=1.0, seed=1, wear=0.22, rim=0.007, cell=9):
    """Heavy block letters with hatched sides, like carved wood type."""
    path, pw, ph = _path(text, font, w, "plain", 0.9, lean, tall)
    dx, dy = depth[0] * w, depth[1] * w
    pad = int(w * 0.03 + abs(rim * w))
    W, H = int(pw + abs(dx)) + 2 * pad, int(ph + abs(dy)) + 2 * pad
    ox, oy = pad + max(0, -dx), pad + max(0, -dy)
    s = K.Sheet(W, H)
    s.c.translate(ox, oy)
    n = max(8, int(max(abs(dx), abs(dy)) / 1.5))

    def sweep(colour, stroke):
        for i in range(n, -1, -1):
            s.c.save()
            s.c.translate(dx * i / n, dy * i / n)
            s.fill(path, colour, stroke=stroke) if stroke else s.fill(path, colour)
            s.c.restore()
    sweep(ink, rim * 2 * w)
    sweep(side, 0)
    px = s.pixels()
    # hatching on the sides, heavier towards the bottom of each letter
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    wave = np.sin((x * 0.9 - y * 0.35) * 2 * math.pi / (w * 0.011) + K.noise(H, W, 50, seed, 2) * 5)
    is_side = np.abs(px[..., :3].astype(int) - np.array(K.rgb(side))).sum(2) < 12
    px[is_side & (wave > 0.35 - 0.8 * (K.noise(H, W, 130, seed + 2, 2) - 0.4)), :3] = K.rgb(ink)
    s2 = K.Sheet(W, H)
    s2.c.drawImage(K.image(px), 0, 0)
    s2.c.translate(ox, oy)
    s2.fill(path, ink, stroke=rim * 1.3 * w)
    face = K.Sheet(W, H)
    face.c.translate(ox, oy)
    face.fill(path, fill)
    f = face.pixels()
    g = np.clip(1.15 - (y - oy) / max(1, ph) * 0.9 + (K.noise(H, W, 120, seed + 4, 3) - 0.5) * 0.7, 0, 1)
    f[..., :3] = K.inked(g, [fill, light], cell, 30, 1.0, seed=seed)
    f = _wear(f, wear, seed + 7, ink)
    s2.c.resetMatrix()
    s2.c.drawImage(K.image(f), 0, 0)
    return s2.pixels()


# ---------- small elements
def paper(w, h, colour, seed=1, tear=0.05, edges=True):
    """A torn scrap of paper."""
    w, h = int(w), int(h)
    px = np.empty((h, w, 3), np.uint8)
    px[:] = K.rgb(colour)
    px = np.clip(px * (0.93 + 0.1 * K.noise(h, w, 60, seed, 4)[..., None]), 0, 255).astype(np.uint8)
    if not edges:
        return K.rgba(px, np.full((h, w), 255, np.uint8))
    sheet, lip = K.torn(h, w, max(14, tear * min(w, h) * 2), seed, 1.2)
    white = np.array((250, 247, 238), np.float32)
    px = (px * sheet[..., None] + white * (1 - sheet[..., None])).astype(np.uint8)
    return K.rgba(px, lip)


def onto(base, px, x, y, width, turn=0.0, flip=False):
    """Prints a layer onto a scrap, keeping the scrap's outline."""
    h, w = base.shape[:2]
    s = K.Sheet(w, h)
    s.c.drawImage(K.image(base), 0, 0)
    s.put(px, x * w, y * h, width * w, turn, flip)
    out = s.pixels()
    out[..., 3] = base[..., 3]
    return out


def barcode(w, h, ink="#111111", bg="#f3ecdc", seed=1):
    rnd = np.random.default_rng(seed)
    bars = np.repeat(rnd.random(74) > 0.48, 1)
    row = np.where(bars, 0, 1)
    row[:3] = row[-3:] = 1
    img = np.array([K.rgb(ink), K.rgb(bg)], np.uint8)[np.repeat(row[None], h, 0)]
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    img[-int(h * 0.12):] = K.rgb(bg)
    img[:int(h * 0.06)] = K.rgb(bg)
    return K.rgba(img, np.full((h, w), 255, np.uint8))


def drawn(w, h, draw):
    s = K.Sheet(int(w), int(h))
    draw(s)
    return s.pixels()


def column(lines, font, w, colour, align="left", gap=1.45, size=None):
    """A list set in one size, such as a track list or credits."""
    size = size or w / 14
    s = K.Sheet(int(w), int(len(lines) * size * gap + size))
    for i, t in enumerate(lines):
        if not t:
            continue
        path, pw, ph = _path(t, font, 1000, rough=0)
        ref = lettering.natural_width(t, font, "plain") * size
        m = skia.Matrix()
        m.setScale(ref / 1000, ref / 1000)
        path.transform(m)
        x = {"left": 0, "right": w - ref, "center": (w - ref) / 2}[align]
        path.offset(x, i * size * gap + size * 0.1)
        s.fill(path, colour)
    return s.pixels()
