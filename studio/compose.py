"""Photo-poster steps: made callable for any artist.

A recipe is a list of choices (photo, scene, light, powder, title). Every step works on float RGB
pictures from 0 to 1 on a 2400 x 3000 canvas, and never repaints the person: cut out, light and grain only."""
import cv2
import numpy as np
import skia

W, H = 2400, 3000
WHITE = skia.PathFillType.kWinding


# ---------- small tools
def blur(x, s):
    """Gaussian blur; wide ones run at an eighth of the size."""
    if s < 14:
        return cv2.GaussianBlur(x, (0, 0), s)
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s / 8), (w, h), interpolation=cv2.INTER_CUBIC)


def screen(a, b):
    return 1 - (1 - np.clip(a, 0, 1)) * (1 - np.clip(b, 0, 1))


def lay(under, over, alpha):
    a = alpha[..., None] if alpha.ndim == 2 else alpha
    return under * (1 - a) + over * a


def read(path):
    from PIL import Image, ImageOps
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), np.float32) / 255


def cover(img, box=None, flip=False, w=W, h=H, focus=(0.5, 0.5)):
    """Crop a scene photo (box = left, top, right, bottom from 0 to 1) and fill the canvas with it."""
    if box:
        ih, iw = img.shape[:2]
        img = img[int(box[1] * ih):int(box[3] * ih), int(box[0] * iw):int(box[2] * iw)]
    if flip:
        img = img[:, ::-1]
    ih, iw = img.shape[:2]
    k = max(w / iw, h / ih)
    img = cv2.resize(img, (int(np.ceil(iw * k)), int(np.ceil(ih * k))), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    y, x = int((img.shape[0] - h) * focus[1]), int((img.shape[1] - w) * focus[0])
    return np.clip(img[y:y + h, x:x + w], 0, 1)


# ---------- the person
def lift(photo, mask, choke=1):
    """Take the old backdrop's colour out of the soft edge, so no pale line follows the person."""
    m = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * choke + 1,) * 2)) if choke else mask
    m = np.clip((m - .04) / .92, 0, 1)
    known = (cv2.dilate(mask, np.ones((25, 25))) < .02).astype(np.float32)
    num = den = 0
    for s in (16, 60, 200):
        num, den = num + blur(photo * known[..., None], s) / s, den + blur(known, s) / s
    back = num / (den[..., None] + 1e-5)
    a = m[..., None]
    clean = np.clip((photo - (1 - a) * back) / np.maximum(a, .2), 0, 1)
    # the outermost pixels are half backdrop: give them the colour just inside the outline, so there is no dark or pale line
    inner = (m > .985).astype(np.float32)
    ext = blur(photo * inner[..., None], 3.5) / (blur(inner, 3.5)[..., None] + 1e-4)
    have = np.clip(blur(inner, 3.5) * 12, 0, 1)
    rim = np.clip((1 - m) * 1.6, 0, 1) * have
    return np.clip(lay(clean, ext, rim), 0, 1), m


def place(img, scale, x, y, w=W, h=H):
    return cv2.warpAffine(img, np.float32([[scale, 0, x], [0, scale, y]]), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)


def seat(scene, person, alpha, wrap=.35, reach=34, edge=.6):
    """Put the person in the scene: blown-out rims take the scene's colour and its light spills round the outline."""
    around = np.clip(blur(scene, reach), 0, 1)
    rim = np.clip(blur(1 - alpha, 9) * 2, 0, 1) * alpha
    hot = np.clip((person.min(-1) - .55) / .35, 0, 1) * rim
    lum = person.mean(-1, keepdims=True)
    tint = around / (around.max(-1, keepdims=True) + 1e-4) * lum
    person = lay(person, tint, hot * edge)
    out = lay(scene, person, alpha)
    return screen(out, around * (np.clip(blur(1 - alpha, reach), 0, 1) * alpha * wrap)[..., None])


# ---------- real powder, smoke or sparks shot on black
def plume(photo, black=.05, white=.75, gamma=.8):
    """How dense the powder is, read from a photo of it on black."""
    v = photo.max(-1)
    return np.clip((v - black) / (white - black), 0, 1) ** gamma


def powder(density, deep, body, light):
    """Colour a plume the way real powder looks: dark where thin, full colour in the middle, pale where it catches light."""
    d = density[..., None]
    deep, body, light = (np.asarray(c, np.float32) for c in (deep, body, light))
    lo, hi = np.clip(d * 2, 0, 1), np.clip(d * 2 - 1, 0, 1)
    return (deep * (1 - lo) + body * lo) * (1 - hi) + light * hi


# ---------- lettering
def face(font, axes=None):
    t = skia.Typeface.MakeFromFile(str(font))
    if axes:
        P = skia.FontArguments.VariationPosition
        t = t.makeClone(skia.FontArguments().setVariationDesignPosition(P(P.Coordinates([P.Coordinate(int.from_bytes(k.encode(), "big"), v) for k, v in axes.items()]))))
    return skia.Font(t, 1000)


def word(font, text, gap):
    """Set letters by eye: gap is the clear space between inks (one number or a list). A space is a word gap of 260."""
    path, x, i = skia.Path(), 0.0, 0
    path.setFillType(WHITE)
    for n, c in enumerate(text):
        if c == " ":
            x += 260
            continue
        g = font.getPath(font.unicharToGlyph(ord(c)))
        b, q = g.computeTightBounds(), skia.Path()
        g.offset(x - b.left(), 0, q)
        path = skia.Op(path, q, skia.kUnion_PathOp)
        x += b.width() + (gap[min(i, len(gap) - 1)] if isinstance(gap, (list, tuple)) else gap)
        i += 1
    return path


def fit(path, left, right, base):
    """Scale to exact margins and stand it on a baseline. Never stretched: width and height move together."""
    b = path.computeTightBounds()
    k = (right - left) / b.width()
    m, q = skia.Matrix(), skia.Path()
    m.setScale(k, k)
    m.postTranslate(left - b.left() * k, base)
    path.transform(m, q)
    return q


def draw(*paths, ss=2):
    s = skia.Surface(W * ss, H * ss)
    c = s.getCanvas()
    c.clear(0)
    c.scale(ss, ss)
    for p in paths:
        c.drawPath(p, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True))
    return cv2.resize(s.toarray()[..., 3], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def small(text, font, axes, size, x, y, right=False, track=0):
    """One line of small type, spaced by the font's own kerning."""
    f = face(font, axes)
    f.setSize(size)
    glyphs = f.textToGlyphs(text)
    adv = np.array(f.getWidths(glyphs)) + track
    at = np.r_[0, np.cumsum(adv)]
    x0 = x - (at[-1] - track) if right else x
    out = skia.Path()
    out.setFillType(WHITE)
    for g, dx in zip(glyphs, at):
        p = f.getPath(g)
        if p is not None:
            p.offset(float(x0 + dx), float(y))
            out.addPath(p)
    return out


# ---------- finish and self-check
def finish(img, grain=.034, bloom=.35, vignette=.3, seed=5, clean=None):
    """Bloom, film grain, darker corners. clean = lettering that should stay smooth."""
    img = screen(img, blur(np.clip(img - .6, 0, 1), 50) * bloom)
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.3) * grain
    if clean is not None:
        n = n * (1 - .85 * clean)
    img = img + n[..., None] * (.5 + .8 * np.sqrt(np.clip(img.mean(-1, keepdims=True), 0, 1)))
    r = np.hypot(np.linspace(-1, 1, W)[None] * .9, np.linspace(-1, 1, H)[:, None])
    return (np.clip(img * (1 - vignette * np.clip(r - .75, 0, 1))[..., None], 0, 1) * 255 + .5).astype(np.uint8)


def check(out, title, name, face_box, margins=(100, 2300)):
    """What a senior designer looks at first. Returns the list of problems, in plain words."""
    bad = []
    ys, xs = np.where(title > .5)
    nys, nxs = np.where(name > .5)
    x0, y0, x1, y1 = face_box
    if (title[y0:y1, x0:x1] > .3).any() or (name[y0:y1, x0:x1] > .3).any():
        bad.append("lettering touches the face")
    if (ys.max() - ys.min()) / H > .20:
        bad.append("title takes more than a fifth of the height")
    if (ys.max() - ys.min()) > (y1 - y0) * .8:
        bad.append("title is as big as the face, it will fight it")
    if (nys.max() - nys.min()) * 640 / H < 14:
        bad.append("artist name is too small to read on a phone")
    for v, edge in ((xs.min(), margins[0]), (xs.max() + 1, margins[1])):
        if abs(v - edge) > 4:
            bad.append(f"title misses the margin at {edge} by {abs(int(v) - edge)}px")
    g = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    for label, T in (("title", title), ("name", name)):
        ring = (cv2.dilate(T, np.ones((41, 41))) > .5) & (T < .05)
        a, b = np.median(g[T > .9]) ** 2.2, np.median(g[ring]) ** 2.2
        c = (max(a, b) + .05) / (min(a, b) + .05)
        if c < 3:
            bad.append(f"{label} contrast is only {c:.1f} to 1")
    return bad


# ---------- questions to answer before a poster is built; a person or the agent has to look, code can't
CONCEPT = (
    "Cover the title. Would a stranger name this artist's kind of music in one second?",
    "Is the idea the artist's attitude, and not one lyric or background fact turned into the whole picture?",
    "Was the photo picked for its attitude first, and its sharpness second?",
    "Could the colours be mistaken for a festival, a brand or another artist?",
    "Cover the title again. Is there still a designed poster, and not just an ordinary photo?",
    "Would a stranger say what this artist does, before any religion, party or festival? Judge colour, script and gesture together.",
    "Is every face in it, printed ones too, recognisable in one second?",
)


def concept_check(answers):
    """answers: seven True/False, in the order of CONCEPT (only the fourth must be False). Returns what fails."""
    good = (True, True, True, False, True, True, True)
    if len(answers) != len(good):
        raise ValueError("answer all seven concept questions")
    return [q for q, a, g in zip(CONCEPT, answers, good) if bool(a) != g]


# ---------- does it still look like a photograph?
PHOTO_FIRST = (
    "Choose the photo for attitude, size and light before anything else.",
    "Keep its own background and light if they can carry the poster; design round them with crop, grade and type.",
    "Cut the person out only if the new scene has the same light direction, camera height and lens. Never fake feet or a floor.",
    "Grade the whole picture at once, never the person apart from the background. Grain goes on last, over everything.",
)


def _fine(x):
    g = x.mean(-1) if x.ndim == 3 else x
    return g - cv2.GaussianBlur(g, (0, 0), 2)


def photo_check(photo_size, used_scale, out=None, source=None, alpha=None):
    """Plain-word fails. out and source are the same crop, 0 to 1; alpha is the cutout on the canvas, if there is one."""
    bad = []
    if used_scale > 1.5:
        bad.append(f"photo is enlarged {used_scale:.1f} times ({photo_size[0]} px wide); find a bigger one before printing")
    if out is not None and source is not None and alpha is None:
        contrast = (out.std() + 1e-6) / (source.std() + 1e-6)
        if _fine(out).std() < .8 * _fine(source).std() * min(contrast, 1):
            bad.append("smoother than the source photo")
    if out is not None and alpha is not None and even_outline(out, alpha) > .6:
        bad.append("even outline around the cutout")
    return bad


def even_outline(out, alpha):
    """Share of the cutout's edge that carries a line brighter than both the person just inside and the scene just outside."""
    g = cv2.GaussianBlur(out.mean(-1).astype(np.float32), (0, 0), 1.5)
    inside = cv2.distanceTransform((alpha > .5).astype(np.uint8), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform((alpha <= .5).astype(np.uint8), cv2.DIST_L2, 5)
    rim, deep = (inside > 1) & (inside < 10), (inside > 24) & (inside < 40)
    if not rim.any():
        return 0.0
    hits = total = 0
    for y in range(0, g.shape[0], 60):
        for x in range(0, g.shape[1], 60):
            s = np.s_[y:y + 60, x:x + 60]
            big = np.s_[max(0, y - 30):y + 90, max(0, x - 30):x + 90]
            if rim[s].sum() < 120 or deep[big].sum() < 120:
                continue
            total += 1
            hits += g[s][rim[s]].mean() > g[big][deep[big]].mean() + .025
    return hits / max(total, 1)


# ---------- step one and last step of every poster
def idea(term, means, page, source):
    """Step one, before any design: 'X means Y, so the page becomes Z'. Every part must be found, not guessed."""
    parts = dict(term=term, means=means, page=page, source=source)
    empty = [k for k, v in parts.items() if not str(v or "").strip()]
    if empty:
        raise ValueError("no poster yet, look this up first: " + ", ".join(empty))
    if not str(source).startswith(("http://", "https://")):
        raise ValueError("source must be a link, so the meaning can be checked")
    return f"{term} means {means}, so the page becomes {page}."


def fullness(img):
    """Share of the page's small tiles that hold real detail, measured at one size. A hint about plainness, not a mark for quality."""
    g = cv2.cvtColor(cv2.resize(img, (600, 750), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g = cv2.GaussianBlur(g, (0, 0), 1.5)  # paper grain is not detail
    tiles = np.stack([g[y:y + 25, x:x + 25] for y in range(0, 750, 25) for x in range(0, 600, 25)])
    return float((tiles.std(axis=(1, 2)) > .06).mean())


def side_by_side(poster, references, out):
    """Last step: one sheet with the poster first and the references after it. Returns True if it holds less than
    most of them do: then look hard at the sheet, it probably isn't finished."""
    files, w, h, cols = [poster, *references], 390, 490, 5
    imgs = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files]
    sheet = np.full((-(-len(files) // cols) * (h + 10), cols * (w + 10), 3), 34, np.uint8)
    for i, im in enumerate(imgs):
        s = min(w / im.shape[1], h / im.shape[0])
        t = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)[:h, :w]
        y, x = i // cols * (h + 10) + 5, i % cols * (w + 10) + 5
        sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    full = [fullness(im) for im in imgs]
    return full[0] < float(np.median(full[1:]))
