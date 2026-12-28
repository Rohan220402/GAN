"""Hindi, Marathi and English titles, drawn from real letter outlines.

HarfBuzz does the shaping (joined letters, matras in the right place), so the
spelling is exactly what was typed. The outlines are then bent, roughened and
textured, which is what makes them look less like a font. The deformation is a
smooth field over the whole title rather than a jitter per letter: Devanagari
letters hang from one connected headline, and jitter would break it.
"""
import math
import re
import threading
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import skia
import uharfbuzz as hb

FONT_DIR = Path(__file__).parent / "fonts"
FONTS = {  # key: (label, file, variations)
    "anek": ("Blocky", "anek.ttf", {"wght": 800, "wdth": 100}),
    "poppins": ("Heavy", "poppins.ttf", {}),
    "modak": ("Bubble", "modak.ttf", {}),
    "baloo": ("Round", "baloo.ttf", {"wght": 800}),
    "yatra": ("Painted sign", "yatra.ttf", {}),
    "rozha": ("Fat serif", "rozha.ttf", {}),
    "kalam": ("Handwriting", "kalam.ttf", {}),
}
# used by the poster maker for small print and Latin display lines
EXTRA = {
    "khand": ("Khand", "khand.ttf", {}), "anton": ("Anton", "anton.ttf", {}), "marker": ("Marker", "marker.ttf", {}),
    "archivo": ("Archivo", "archivo.ttf", {}), "wetpaint": ("Wet paint", "wetpaint.ttf", {}), "unbounded": ("Unbounded", "unbounded.ttf", {"wght": 800}),
}
LOOKS = {"plain": "Plain", "wide": "Very wide", "arch": "Arched", "chunky": "Chunky 3D", "cracked": "Cracked"}
MAX_CHARS, MAX_LINES = 90, 4
DEVANAGARI = re.compile(r"[\u0900-\u097f\ua8e0-\ua8ff]")
_lock = threading.Lock()


class BadTitle(ValueError):
    """Message is shown to the user."""


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r", ""))
    lines = [re.sub(r"[ \t\u00a0]+", " ", l).strip() for l in text.split("\n")]
    text = "\n".join(l for l in lines if l)
    if len(text) > MAX_CHARS or text.count("\n") >= MAX_LINES:
        raise BadTitle(f"Titles can have up to {MAX_CHARS} letters on {MAX_LINES} lines.")
    return text


@lru_cache(maxsize=32)
def _font(key: str, wide: bool):
    label, file, axes = (FONTS | EXTRA)[key]
    face = hb.Face(hb.Blob.from_file_path(str(FONT_DIR / file)))
    font = hb.Font(face)
    font.scale = (1000, 1000)
    if axes:
        font.set_variations(axes | ({"wdth": 125} if wide and "wdth" in axes else {}))
    return font


def _runs(line: str):
    """Split into Devanagari and other stretches; spaces and punctuation stay with what precedes them."""
    runs, current = [], None
    for ch in line:
        kind = "Deva" if DEVANAGARI.match(ch) else "Latn" if ch.isalpha() else current or "Latn"
        if ch in "\u200c\u200d":
            kind = current or "Deva"
        if runs and kind == current:
            runs[-1][1] += ch
        else:
            runs.append([kind, ch])
        current = kind
    return runs


def shape(line: str, key: str, wide=False):
    """One line as a list of contours (N x 2 arrays, y down, 1000 units per em) and its advance width."""
    contours, pen_x = [], 0.0
    with _lock:
        font = _font(key, wide)
        for script, text in _runs(line):
            buf = hb.Buffer()
            buf.add_str(text)
            buf.direction, buf.script, buf.language = "ltr", script, "hi" if script == "Deva" else "en"
            hb.shape(font, buf)
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
                if info.codepoint == 0:
                    raise BadTitle(f"The {(FONTS | EXTRA)[key][0]} letters have no “{text[info.cluster]}”. Remove it or pick other letters.")
                contours += _outline(font, info.codepoint, pen_x + pos.x_offset, -pos.y_offset)
                pen_x += pos.x_advance
    return contours, pen_x


STEP = 14  # units between points; close enough that bending keeps curves smooth


def _outline(font, gid, dx, dy):
    out, cur = [], []

    def add(points):
        cur.extend((x + dx, dy - y) for x, y in points)

    def seg(ctrl):
        length = sum(math.dist(a, b) for a, b in zip(ctrl, ctrl[1:]))
        t = np.linspace(0, 1, max(2, int(length / STEP) + 1))[1:, None]
        p = [np.array(c, float) for c in ctrl]
        while len(p) > 1:
            p = [a * (1 - t) + b * t for a, b in zip(p, p[1:])]
        add(p[0])
        state[0] = ctrl[-1]

    state = [(0, 0), (0, 0)]

    def close():
        if cur:
            if state[0] != state[1]:
                seg([state[0], state[1]])
            out.append(np.array(cur))
            cur.clear()

    def move(x, y, _):
        close()
        state[0] = state[1] = (x, y)
        add([(x, y)])

    funcs = hb.DrawFuncs()
    funcs.set_move_to_func(move)
    funcs.set_line_to_func(lambda x, y, _: seg([state[0], (x, y)]))
    funcs.set_quadratic_to_func(lambda a, b, x, y, _: seg([state[0], (a, b), (x, y)]))
    funcs.set_cubic_to_func(lambda a, b, c, d, x, y, _: seg([state[0], (a, b), (c, d), (x, y)]))
    funcs.set_close_path_func(lambda _: close())
    font.draw_glyph(gid, funcs, None)
    close()
    return out


def _noise(xy, wavelength, rnd, waves=5):
    """Smooth pseudo-random field: a few sine waves in random directions."""
    total = np.zeros(len(xy))
    for _ in range(waves):
        a, phase, f = rnd.uniform(0, 2 * math.pi), rnd.uniform(0, 2 * math.pi), rnd.uniform(0.7, 1.4) / wavelength
        total += np.sin((xy[:, 0] * math.cos(a) + xy[:, 1] * math.sin(a)) * 2 * math.pi * f + phase)
    return total / math.sqrt(waves)


def outlines(text: str, key: str, look: str, rough: float = 1.0, variant: int = 0):
    """All contours of a title, laid out, bent and roughened, in units of 1000 per em."""
    placed, y = [], 0.0
    for n, line in enumerate(text.split("\n")):
        contours, width = shape(line, key, look == "wide")
        if not contours:
            continue
        pts = np.concatenate(contours)
        stretch = 1.45 if look == "wide" else 1.0
        mid = (pts[:, 0].min() + pts[:, 0].max()) / 2
        top, bottom = pts[:, 1].min(), pts[:, 1].max()
        y += -top if n == 0 else 110 - top
        placed += [np.column_stack(((c[:, 0] - mid) * stretch, c[:, 1] + y)) for c in contours]
        y += bottom
    if not placed:
        raise BadTitle("Type a title first.")
    sizes = np.cumsum([len(c) for c in placed])[:-1]
    xy = np.concatenate(placed)
    if look == "arch":
        half = max(np.abs(xy[:, 0]).max(), 1)
        spread = min(1.15, 0.45 + half / 5000)  # half the angle the title covers
        radius, base = half / spread, xy[:, 1].max()
        angle, r = xy[:, 0] / radius, radius + base - xy[:, 1]
        xy = np.column_stack((np.sin(angle) * r, radius + base - np.cos(angle) * r))
    if rough:
        rnd = np.random.default_rng(7)
        big = np.column_stack((_noise(xy, 1500, rnd), _noise(xy, 1300, rnd))) * 13
        rnd = np.random.default_rng(100 + variant)
        small = np.column_stack((_noise(xy, 190, rnd), _noise(xy, 190, rnd))) * 4.2
        xy = xy + (big + small) * rough
    return np.split(xy, sizes)


def _rgb(colour: str):
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", colour or ""):
        raise BadTitle("That colour isn't valid.")
    return [int(colour[i:i + 2], 16) for i in (1, 3, 5)]


def natural_width(text, key, look) -> float:
    """Ink width in em."""
    xy = np.concatenate(outlines(text, key, look, 0))
    return float(np.ptp(xy[:, 0])) / 1000


DEFAULT = {"text": "", "look": "chunky", "font": "poppins", "fill": "#ffc928", "edge": "#141414",
           "outline": 0.4, "grain": True, "size": 0, "x": 0.5, "y": 0, "turn": 0, "drawn": ""}


def tidy(spec: dict) -> dict:
    """Checked copy of a spec that came from the browser."""
    out = dict(DEFAULT)
    try:
        for k, v in (spec or {}).items():
            if k in DEFAULT:
                out[k] = type(DEFAULT[k])(v) if not isinstance(DEFAULT[k], int) or isinstance(DEFAULT[k], bool) else float(v)
    except (TypeError, ValueError) as e:
        raise BadTitle("That title setting isn't valid.") from e
    out["text"] = clean(out["text"])
    for k, lo, hi in (("size", 0, 1.2), ("x", 0, 1), ("y", 0, 1), ("turn", -45, 45), ("outline", 0, 1)):
        if not math.isfinite(out[k]):
            raise BadTitle("That title setting isn't valid.")
        out[k] = min(hi, max(lo, out[k]))
    if out["look"] not in LOOKS or out["font"] not in FONTS:
        raise BadTitle("That title style doesn't exist.")
    _rgb(out["fill"]), _rgb(out["edge"])
    if not re.fullmatch(r"[0-9a-f]{0,16}", out["drawn"]):
        raise BadTitle("That lettering no longer exists.")
    return out


def placed(spec: dict, width: int, height: int) -> dict:
    """Fills in size and position when the user hasn't chosen them: large, near the top."""
    spec = dict(spec)
    if not spec["size"]:
        probe = render(dict(spec, size=0.2, grain=False), 600)
        ratio = min(0.86 * 600 / probe.shape[1], 0.27 * (height / width) * 600 / probe.shape[0])
        spec["size"] = round(0.2 * ratio, 4)
        spec["y"] = 0
    if not spec["y"]:
        h = render(dict(spec, grain=False), 600).shape[0] / (600 * height / width)
        spec["y"] = round(0.045 + h / 2, 4)
    return spec


def compose(png: Path, spec: dict, out: Path):
    """Puts the title over a finished image."""
    from PIL import Image
    im = Image.open(png).convert("RGBA")
    base = skia.Image.fromarray(np.array(im), skia.kRGBA_8888_ColorType)
    surface = skia.Surface(im.width, im.height)
    c = surface.getCanvas()
    c.drawImage(base, 0, 0)
    px = np.ascontiguousarray(render(spec, im.width))
    layer = skia.Image.fromarray(px, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    c.translate(spec["x"] * im.width, spec["y"] * im.height)
    c.rotate(spec["turn"])
    c.drawImage(layer, -layer.width() / 2, -layer.height() / 2, skia.SamplingOptions(skia.FilterMode.kLinear))
    Image.fromarray(surface.toarray(colorType=skia.kRGBA_8888_ColorType)).convert("RGB").save(out, "PNG")


def scan(raw: bytes) -> bytes:
    """Turns a photo or scan of hand lettering into a clean cut-out: white ink on transparent."""
    import io
    from PIL import Image, ImageFilter, ImageOps
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw)))
        im.thumbnail((2000, 2000), Image.LANCZOS)
    except Exception as e:
        raise BadTitle("isn't a picture that can be read. Use JPG, PNG, WebP or HEIC") from e
    alpha = np.asarray(im.convert("RGBA"))[..., 3] if im.mode in ("RGBA", "LA", "PA", "P") else None
    if alpha is not None and (alpha < 10).mean() > 0.05:
        mask = alpha.astype(np.float32) / 255
    else:
        g = im.convert("L")
        # divide by the paper around each point, so shadows and yellow light disappear
        small = g.resize((max(1, g.width // 8), max(1, g.height // 8))).filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(24))
        paper = np.maximum(np.asarray(small.resize(g.size), np.float32), 30)
        ink = 1 - np.clip(np.asarray(g, np.float32) / paper, 0, 1)
        mask = np.clip((ink - 0.28) / 0.25, 0, 1)
    ys, xs = np.where(mask > 0.5)
    if len(ys) < 200 or (mask > 0.5).mean() > 0.8:
        raise BadTitle("has no clear lettering in it. Use dark ink on plain light paper")
    a = (mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(np.dstack((np.full((*a.shape, 3), 255, np.uint8), a))).save(out, "PNG")
    return out.getvalue()


def _drawn(spec, image_width, variant):
    from PIL import Image
    path = Path(spec["drawn_path"])
    if not path.exists():
        raise BadTitle("That lettering no longer exists.")
    a = Image.open(path).getchannel("A")
    w = max(8, round(spec["size"] * 4 * image_width))
    a = a.resize((w, max(1, round(a.height * w / a.width))), Image.LANCZOS)
    em = w / 4
    r = round(em * 0.085 * spec["outline"])
    pad = r + 3
    mask = np.zeros((a.height + 2 * pad, a.width + 2 * pad, 4), np.uint8)
    mask[pad:-pad, pad:-pad, 3] = np.asarray(a)
    im = skia.Image.fromarray(mask, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType)
    h, w = mask.shape[:2]
    surface = skia.Surface(w, h)
    c = surface.getCanvas()
    tint = lambda rgb: skia.ColorFilters.Blend(skia.Color(*_rgb(rgb)), skia.BlendMode.kSrcIn)
    if r:
        c.drawImage(im, 0, 0, skia.SamplingOptions(), skia.Paint(ImageFilter=skia.ImageFilters.Dilate(r, r), ColorFilter=tint(spec["edge"])))
    c.drawImage(im, 0, 0, skia.SamplingOptions(), skia.Paint(ColorFilter=tint(spec["fill"])))
    px = np.zeros((h, w, 4), np.uint8)
    surface.readPixels(skia.ImageInfo.Make(w, h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), px, w * 4, 0, 0)
    return _grain(px, em, variant) if spec.get("grain", True) else px


def render(spec: dict, image_width: int, variant: int = 0) -> np.ndarray:
    """One title as a tight premultiplied RGBA array. spec['size'] is the letter size as a share of the image width."""
    if spec.get("drawn"):
        return _drawn(spec, image_width, variant)
    text = clean(spec["text"])
    look, key = spec.get("look", "plain"), spec.get("font", "anek")
    if look not in LOOKS or key not in FONTS:
        raise BadTitle("That title style doesn't exist.")
    em = max(8.0, float(spec["size"]) * image_width)
    fill, edge = _rgb(spec["fill"]), _rgb(spec["edge"])
    outline = float(spec.get("outline", 0.5))  # 0 to 1
    contours = [c * (em / 1000) for c in outlines(text, key, look, 1.0, variant)]

    stroke = em * 0.17 * outline
    depth = em * 0.2 if look == "chunky" else 0
    pad = math.ceil(stroke / 2 + depth + em * 0.05 + 3)
    allp = np.concatenate(contours)
    lo, hi = allp.min(0), allp.max(0)
    w, h = (math.ceil(v) + 2 * pad for v in hi - lo)
    if w * h > 40_000_000:
        raise BadTitle("That title is too large.")
    path = skia.Path()
    for c in contours:
        path.addPoly([skia.Point(*map(float, p)) for p in c - lo + pad], True)

    surface = skia.Surface(w, h)
    canvas = surface.getCanvas()
    paint = lambda rgb, stroke_w=0: skia.Paint(
        AntiAlias=True, Color=skia.Color(*rgb), StrokeWidth=stroke_w, StrokeJoin=skia.Paint.kRound_Join,
        Style=skia.Paint.kStrokeAndFill_Style if stroke_w else skia.Paint.kFill_Style)
    if depth:
        side = [int(v * 0.52) for v in fill]
        steps = max(2, int(depth / max(1, em / 220)))
        for colour, sw in ((edge, max(stroke, em * 0.05)), (side, 0)):
            for i in range(steps, -1, -1):
                d = depth * i / steps
                canvas.save()
                canvas.translate(d * 0.75, d)
                canvas.drawPath(path, paint(colour, sw))
                canvas.restore()
    elif stroke:
        canvas.drawPath(path, paint(edge, stroke))
    if depth:  # ink line that separates the front face from its sides
        canvas.drawPath(path, paint(edge, em * 0.03))
    canvas.drawPath(path, paint(fill))
    if look == "cracked":
        _cracks(canvas, path, w, h, em, edge if stroke else None)
    # toarray() un-premultiplies; read the raw premultiplied pixels instead
    px = np.zeros((h, w, 4), np.uint8)
    surface.readPixels(skia.ImageInfo.Make(w, h, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), px, w * 4, 0, 0)
    if spec.get("grain", True):
        px = _grain(px, em, variant)
    return px


def _cracks(canvas, path, w, h, em, edge):
    rnd = np.random.default_rng(3)
    canvas.save()
    canvas.clipPath(path, True)
    paint = skia.Paint(AntiAlias=True, StrokeJoin=skia.Paint.kMiter_Join)
    if edge:
        paint.setColor(skia.Color(*edge))
    else:
        paint.setBlendMode(skia.BlendMode.kClear)

    def crack(x, y, angle, length, width):
        pts = [(x, y)]
        gone = 0
        while gone < length:
            step = em * rnd.uniform(0.05, 0.13)
            angle += rnd.uniform(-0.75, 0.75)
            x, y, gone = x + math.cos(angle) * step, y + math.sin(angle) * step, gone + step
            pts.append((x, y))
            if width > em * 0.012 and rnd.random() < 0.3:
                crack(x, y, angle + rnd.choice([-1, 1]) * rnd.uniform(0.6, 1.2), (length - gone) * 0.6, width * 0.6)
        # a wedge: wide where the crack starts, a hairline where it ends
        left, right = [], []
        for i, (a, b) in enumerate(pts):
            half = width * (1 - i / len(pts)) / 2 + 0.3
            n = angle + math.pi / 2
            left.append(skia.Point(a + math.cos(n) * half, b + math.sin(n) * half))
            right.append(skia.Point(a - math.cos(n) * half, b - math.sin(n) * half))
        shard = skia.Path()
        shard.addPoly(left + right[::-1], True)
        canvas.drawPath(shard, paint)

    for i in range(max(3, round(w / em * 2.4))):
        top = rnd.random() < 0.5
        crack(rnd.uniform(0, w), 0 if top else h, (1 if top else -1) * rnd.uniform(1.0, 2.1), h * rnd.uniform(0.5, 1.0), em * rnd.uniform(0.02, 0.045))
    canvas.restore()


def _grain(px, em, variant):
    """Printed-poster texture: soft mottling and small specks where the ink missed."""
    h, w = px.shape[:2]
    rnd = np.random.default_rng(20 + variant)
    cell = max(1, round(em / 260))
    fine = rnd.random((h // cell + 1, w // cell + 1), np.float32).repeat(cell, 0).repeat(cell, 1)[:h, :w]
    c2 = max(2, round(em / 14))
    small = rnd.random((h // c2 + 3, w // c2 + 3), np.float32)
    ys, xs = np.linspace(0, small.shape[0] - 1.001, h, dtype=np.float32), np.linspace(0, small.shape[1] - 1.001, w, dtype=np.float32)
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None]
    soft = ((small[y0][:, x0] * (1 - fx) + small[y0][:, x0 + 1] * fx) * (1 - fy)
            + (small[y0 + 1][:, x0] * (1 - fx) + small[y0 + 1][:, x0 + 1] * fx) * fy)
    shade = 1 - 0.13 * fine - 0.10 * soft
    speck = (fine > 0.985 - 0.07 * np.clip(soft - 0.55, 0, 1) * 2)
    shade = np.where(speck, shade * 0.72, shade)
    out = px.copy()
    out[..., :3] = (px[..., :3] * shade[..., None]).astype(np.uint8)
    return out
