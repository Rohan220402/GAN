"""The "built from pieces" video: a picture is put together part by part, swaps with the real photo, is pulled
apart and snaps back. guides/BUILD_VIDEO.md says when and how.

plan() works out every time from the song it is given, so a new song gives a new cut. film() draws it.

A kit is a folder with kit.json. Every position is a share of the page, from 0 to 1:
  page      the finished picture, all parts together
  photo     the real photo in exactly the same crop
  backdrop  plain colour behind the first parts, [r, g, b]
  parts     in the order they arrive: {"name", "shape": [[x, y], ...]}, and if needed
            "image"  another picture to take it from, such as the head without hair
            "mask"   a black and white picture instead of a shape
            "from"   left, right, top or bottom: the side it flies in from
            "view"   which view the camera goes to when it arrives
            "scene"  true for the background: it sits behind everything
            "shadow" true for the figure's shadow on the ground: comes with the last part, gone while the parts are apart
  views     {"face": [x, y, zoom], ...}; "all" is the whole page
  swap_views  which of them the cuts to the photo use, in order; optional
  inset     [x, y, width, tilt] of the small photo print
  title     {"text", "font", "at": [x, y], "width", "colour": [r, g, b]}, optional.
            It shows on the whole page; "views": ["face"] adds close-ups that leave room for it
"""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import film

FLIGHT = 5          # frames a part is in the air
WHIP = 5            # frames of a fast camera move
SIDES = {"left": (-1, .1), "right": (1, .1), "top": (.15, -1), "bottom": (-.15, 1)}


# ---------- the timing, from the song
def _grid(times, weights, beat):
    """Where the beat sits: the shift that puts most of the loud hits on it."""
    turn = np.exp(2j * np.pi * times / beat)
    return float(np.angle((turn * weights).sum()) / (2 * np.pi) * beat) % beat


def _pick(hits, a, b, gap):
    """The loudest hits between a and b that are at least gap apart, in order."""
    out = []
    for t, w in sorted((h for h in hits if a <= h[0] <= b), key=lambda h: -h[1]):
        if all(abs(t - o) >= gap for o in out):
            out.append(t)
    return sorted(out)


def _spread(hits, count, a, b, tick, shift):
    """count moments between a and b: evenly spread, each moved to the best hit near it, or to the beat's own grid."""
    if count < 1:
        return []
    gap, out, last = (b - a) / count, [], a - 1
    for i in range(count):
        want = a + gap * (i + .5)
        near = [(w - abs(t - want) / gap, t) for t, w in hits if abs(t - want) <= .5 * gap and t > last + .09]
        t = max(near)[1] if near else shift + round((want - shift) / tick) * tick
        t = t if t > last + .09 else last + .1
        out.append(t)
        last = t
    return out


def _cuts(hits, a, b, gap, beat, shift):
    """The loudest hits, and where they leave more than 2.5 beats empty, the beat's own grid, so the picture never sits."""
    out = _pick(hits, a, b, gap)
    edges = [a, *out, b]
    for x, y in zip(edges, edges[1:]):
        while y - x > 2.5 * beat:
            x = shift + round((x + 1.5 * beat - shift) / beat) * beat
            if y - x > gap:
                out.append(x)
    return sorted(out)


def _quiet(song, drop, beat):
    """How long the song holds back before the drop: 1.5 to 4 beats."""
    level = np.array(song["level_every_half_second"]["all"])
    usual, i, seconds = np.median(level), int(drop / .5) - 1, 0.
    while i >= 0 and level[i] < .8 * usual:
        i, seconds = i - 1, seconds + .5
    return float(np.clip(seconds, 1.5 * beat, 4 * beat))


def plan(kit, song, drop=None, seconds=20., fps=30):
    """song is what songs.read() returns. drop is a second in the song; without it the best of the song's own drops is used.
    Returns plain data, so any time in it can be changed by hand before filming."""
    beat = 60 / song["tempo"]
    while beat > .75:       # a slow count is halved, so that a beat is always something you can cut on
        beat /= 2
    while beat < .33:
        beat *= 2
    bars = max(6, round(seconds / (4 * beat)))
    length = bars * 4 * beat
    if song["length"] < length + .1:
        raise ValueError(f"the song is {song['length']:.0f} s, too short for a {length:.0f} s clip: ask for fewer seconds")
    if drop is None:
        room = [d["time"] for d in song["drops"] if .5 * length <= d["time"] <= song["length"] - .5 * length]
        drop = room[0] if room else song["length"] / 2
    start = float(np.clip(drop - round(bars * .55) * 4 * beat, 0, song["length"] - length))
    D = drop - start
    if not .35 * length <= D <= .75 * length:
        raise ValueError("this drop is too close to the start or end of the song")
    hits = [(h["time"] - start, h["weight"]) for h in song["hits"] if 0 <= h["time"] - start < length]
    if len(hits) < 8:
        raise ValueError("almost no hits found in this part of the song, choose another part")
    shift = _grid(np.array([h[0] for h in hits]), np.array([h[1] for h in hits]), beat)
    snap = lambda t: min((abs(t - h[0]) - .15 * h[1], h[0]) for h in hits)[1]
    f = lambda t: int(round(t * fps))

    parts, views = kit["parts"], kit["views"]
    close = kit.get("swap_views") or [v for v in views if v != "all"] or ["all"]        # the framings used for the cuts
    apart = D - _quiet(song, D, beat)
    swaps = 5 if D > 7 else 3                                   # beats of photo swaps between the build and the drop
    built = snap(apart - swaps * beat)

    # 1. the build: the first part is there from frame one, the rest land one by one
    land = {parts[0]["name"]: -99}
    moving = [p for p in parts[1:] if not p.get("shadow")]
    when = _spread(hits, len(moving), .3 * beat, built - .5 * beat, beat / 4, shift)
    camera = [[0, parts[0].get("view", "all"), "cut"]]
    for p, t in zip(moving, when):
        land[p["name"]] = f(t)
        if p.get("view", camera[-1][1]) != camera[-1][1]:
            camera.append([f(t), p["view"], "whip"])
    land.update({p["name"]: max(land.values()) for p in parts if p.get("shadow")})
    if camera[-1][1] != "all":
        camera.append([f(built - .25 * beat), "all", "whip"])

    # 2. the print grows into the real photo, then hard cuts between paper and photo
    photo, cuts = [], _cuts(hits, built + .8 * beat, apart - .6 * beat, .75 * beat, beat, shift)
    back = cuts[0] if cuts else built + beat
    photo.append([f(built), f(back), "grow", "shrink"])
    turn = 0

    def swap(times, until):
        """Each hit gets the other world: paper close-up, photo in the same framing, next close-up."""
        nonlocal turn
        for a, b in zip(times, [*times[1:], until]):
            view = close[(turn // 2) % len(close)]
            camera.append([f(a), view, "cut"])
            if turn % 2:
                photo.append([f(a), f(b), "cut", "cut"])
            turn += 1
    swap(cuts[1:], apart)

    # 3. pulled apart while the song holds back, together again on the drop
    camera.append([f(apart), "all", "cut"])
    away = [[f(apart), f(D)]]

    # 4. the title, one letter per hit, then a wipe to the photo and back, then cuts again
    letters, t = [], D + beat
    title = (kit.get("title") or {}).get("text", "")
    count = len(title.replace(" ", ""))
    if count:
        letters = [f(x) for x in _spread(hits, count, D + .5 * beat, D + .5 * beat + min(count * beat / 3, 6 * beat), beat / 4, shift)]
        t = letters[-1] / fps + .6 * beat
    last = min(snap(length - 1.25 * beat), length - .55)
    late = _cuts(hits, t, last - .3, .9 * beat, beat, shift)
    if len(late) > 2:
        photo.append([f(late[0]), f(late[1]), "wipe", "wipe"])
        swap([x for x in late[2:] if x < last - .3], last)
    camera.append([f(last), camera[0][1], "cut"])                    # ends on the framing it began with

    n = f(length)
    photo = [p for p in photo if p[1] - p[0] >= 4]
    return {"start": round(start, 4), "fps": fps, "frames": n, "tempo": round(60 / beat, 2), "drop": f(D), "land": land, "camera": camera,
            "photo": photo, "apart": away, "letters": letters, "blow": [n - 12, n - 4]}


def moments(p):
    """Seconds in the clip where something lands: for film.measure and for people."""
    n = {c[0] for c in p["camera"][1:]} | {x for q in p["photo"] for x in q[:2]} | {a[1] for a in p["apart"]}
    return sorted(x / p["fps"] for x in n if 0 < x < p["frames"] - 14)


# ---------- the parts
def _read(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"can't read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _piece(rgb, alpha, name, z, side="top"):
    """Cropped to what it holds, with its own soft shadow."""
    H, W = alpha.shape
    ys, xs = np.where(alpha > .02)
    if not len(ys):
        raise ValueError(f"part '{name}' is empty")
    pad = W // 40
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad)
    a = alpha[y0:y1, x0:x1].astype(np.float32)
    colour = np.dstack([rgb[y0:y1, x0:x1].astype(np.float32) * a[..., None], a])     # already multiplied by its alpha
    return {"name": name, "z": z, "side": side, "at": (x0, y0), "rgba": colour, "shade": cv2.GaussianBlur(a, (0, 0), W / 110),
            "mid": (float(xs.mean()), float(ys.mean()))}


def paper(h, w, colour, seed=3):
    """A plain sheet with fine fibre and a slow change of light."""
    r = np.random.default_rng(seed)
    n = cv2.GaussianBlur(r.normal(0, 1, (h, w)).astype(np.float32), (0, 0), .8) * 3
    slow = cv2.resize(r.normal(0, 1, (6, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * 2.5
    fall = np.linspace(4, -8, h, dtype=np.float32)[:, None]
    return np.clip(np.float32(colour) + (n + slow + fall)[..., None], 0, 255)


def letters(text, font, width, colour, page_w):
    """Folded letters: a ridge along the middle of every stroke, flat faces lit from the top left, and a thick side."""
    import skia

    from . import lettering
    ss = 2
    f = skia.Font(skia.Typeface.MakeFromFile(str(lettering.FONT_DIR / f"{font}.ttf")), 400)
    x, glyphs = 0., []
    for ch in text:
        if ch == " ":
            x += 130
            continue
        path = f.getPath(f.unicharToGlyph(ord(ch)))
        b = path.computeTightBounds() if path is not None else None
        if b is None or b.isEmpty():
            raise ValueError(f"the font {font} has no letter '{ch}': choose another font")
        glyphs.append((path, x - b.left(), b))
        x += b.width() + 26
    k = width * page_w / max(x - 26, 1)
    top = min(b.top() for _, _, b in glyphs)
    out = []
    for i, (path, dx, b) in enumerate(glyphs):
        pad = int(30 * k) + 8
        w, h = int(b.width() * k) + 2 * pad, int(400 * k * 1.3) + 2 * pad
        s = skia.Surface(w * ss, h * ss)
        c = s.getCanvas()
        c.clear(0)
        c.translate(pad * ss, pad * ss)
        c.scale(k * ss, k * ss)
        c.translate(-b.left(), -top)
        c.drawPath(path, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True))
        a = s.toarray()[..., 3].astype(np.float32) / 255
        d = cv2.distanceTransform((a > .5).astype(np.uint8), cv2.DIST_L2, 5)
        d = cv2.GaussianBlur(d, (0, 0), 1.2)
        gx, gy = cv2.Sobel(d, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(d, cv2.CV_32F, 0, 1) / 8
        turn = np.round(np.arctan2(gy, gx) / (np.pi / 6)) * (np.pi / 6)              # curves become flat faces
        lit = 1 + .30 * (np.cos(turn) * .55 + np.sin(turn) * .83) * np.clip(np.hypot(gx, gy) * 1.6, 0, 1)
        grain = np.random.default_rng(i).normal(0, .018, a.shape).astype(np.float32)
        face = np.clip(np.float32(colour) * (lit + cv2.GaussianBlur(grain, (0, 0), 1) * 2)[..., None], 0, 255)
        side, depth = np.zeros_like(a), int(12 * k * ss)
        for q in range(1, depth + 1):
            side = np.maximum(side, np.roll(a, (q, q // 2), (0, 1)))
        rgb = np.float32(colour) * .45 * (1 - a[..., None]) + face * a[..., None]
        alpha = np.maximum(a, side)
        size = (w, h)
        out.append((cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), cv2.resize(alpha, size, interpolation=cv2.INTER_AREA), (dx + b.left()) * k - pad, -pad))
    return out


def shape(points, h, w):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.float32(points) * (w, h) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255


@lru_cache(maxsize=2)
def load(folder):
    """Reads a kit once per process. Later parts lie on top, scene parts behind everything."""
    folder = Path(folder)
    kit = json.loads((folder / "kit.json").read_text("utf-8"))
    page = _read(folder / kit["page"])
    H, W = page.shape[:2]
    fit = lambda img: img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    pieces = []
    for i, p in enumerate(kit["parts"]):
        src = fit(_read(folder / p["image"])) if p.get("image") else page
        a = fit(_read(folder / p["mask"]))[..., 0].astype(np.float32) / 255 if p.get("mask") else shape(p["shape"], H, W)
        a = cv2.GaussianBlur(a, (0, 0), .7)
        pieces.append(_piece(src, a, p["name"], i - (1000 if p.get("scene") else 0), p.get("from", ("top", "left", "right")[i % 3])) | {"shadow": bool(p.get("shadow"))})
    title = kit.get("title")
    signs = []
    if title:
        x, y = title["at"][0] * W, title["at"][1] * H
        for i, (rgb, a, dx, dy) in enumerate(letters(title["text"], title.get("font", "poppins"), title["width"], title["colour"], W)):
            full, fa = np.zeros((H, W, 3), np.float32), np.zeros((H, W), np.float32)
            x0, y0 = int(x + dx), int(y + dy)
            sx, sy = max(0, -x0), max(0, -y0)
            h, w = min(rgb.shape[0], H - y0) - sy, min(rgb.shape[1], W - x0) - sx
            full[y0 + sy:y0 + sy + h, x0 + sx:x0 + sx + w] = rgb[sy:sy + h, sx:sx + w]
            fa[y0 + sy:y0 + sy + h, x0 + sx:x0 + sx + w] = a[sy:sy + h, sx:sx + w]
            signs.append(_piece(full, fa, f"letter {i}", 2000 + i, "top"))
    return {"kit": kit, "page": page.astype(np.float32), "photo": fit(_read(folder / kit["photo"])).astype(np.float32),
            "sheet": paper(H, W, kit["backdrop"]), "pieces": sorted(pieces, key=lambda p: p["z"]), "letters": signs, "size": (W, H)}


# ---------- drawing one frame
def _out(u):
    return 1 - (1 - u) ** 3


def _camera(kit, p, t):
    """Centre and zoom at time t in frames. Every shot creeps a little; a whip arrives on its own frame."""
    views = {"all": [.5, .5, 1.]} | kit["views"]
    keys = p["camera"]
    i = max(j for j, k in enumerate(keys) if j == 0 or t >= k[0] - (WHIP if k[2] == "whip" else 0))

    def shot(j, t):
        a, v, _ = keys[j]
        x, y, z = views[v]
        way = 1 if j % 2 == 0 else -1
        run = np.clip((t - a) / p["fps"], -.2, 3)
        return np.array([x, y, z * (1.03 + way * .035 * run + (.0 if way > 0 else .06))])
    now = shot(i, t)
    a, _, how = keys[i]
    if how == "whip" and t < a and i:
        now = shot(i - 1, t) + (now - shot(i - 1, t)) * _out(np.clip((t - a + WHIP) / WHIP, 0, 1))
    for a, b in p["apart"]:                     # a step back to see all the parts, then in again with a small punch
        if a <= t < b + 7:
            back = _out(np.clip((t - a) / 6, 0, 1)) if t < b - 3 else np.clip((b - t) / 3, 0, 1)
            now[2] *= 1 - .16 * back + .07 * np.clip(1 - abs(t - b - 1) / 5, 0, 1)
    a, b = p["blow"]
    if t >= a:                                  # back to where the clip begins
        first = shot(0, 0)
        now = now + (first - now) * _out(np.clip((t - a) / (b - a), 0, 1))
    return now


def _matrix(cam, W, H, w, h):
    s = w / W * cam[2]
    half_x, half_y = w / s / 2, h / s / 2
    x = np.clip(cam[0] * W, half_x, W - half_x) if 2 * half_x <= W else W / 2
    y = np.clip(cam[1] * H, half_y, H - half_y) if 2 * half_y <= H else H / 2
    return np.float32([[s, 0, w / 2 - x * s], [0, s, h / 2 - y * s]])


def _move(piece, p, t, W, H, landed, first):
    """How far a part is from its place (x, y, turn) and how high it floats. None while it isn't in the picture."""
    seed = sum(map(ord, piece["name"]))
    dx, dy = SIDES[piece["side"]]
    if piece.get("shadow") and (t < landed or t >= p["blow"][0] or any(a <= t < b for a, b in p["apart"])):
        return None
    a, b = p["blow"]
    if t >= a and not first:
        u = np.clip((t - a) / (b - a), 0, 1) ** 1.6
        if u >= 1:
            return None
        vx, vy = piece["mid"][0] - W / 2, piece["mid"][1] - H * .45
        r = np.hypot(vx, vy) + 1
        return vx / r * 1.7 * W * u, vy / r * 1.5 * H * u, (40 if seed % 2 else -40) * u, 1.
    left = landed - t
    if left > FLIGHT:
        return None
    if left > 0:
        u = (left / FLIGHT) ** 1.5              # fast in, then dead stop
        return dx * .8 * W * u, dy * .55 * H * u, (28 if seed % 2 else -28) * u, u
    for a, b in p["apart"]:
        if a <= t < b:
            u = _out(np.clip((t - a) / 7, 0, 1)) * (1 + .35 * (t - a) / max(b - a, 1))
            u *= np.clip((b - t) / 3, 0, 1) ** .7
            k = .35 if piece["z"] < -500 else 1.
            vx, vy = piece["mid"][0] - W / 2, piece["mid"][1] - H * .55
            return vx * .5 * u * k, vy * .32 * u * k, ((seed * 7) % 17 - 8) * u * k, .8 * u
    return 0., 0., 0., 0.


def _lay(img, piece, cam, move):
    x, y, turn, lift = move
    h, w = img.shape[:2]
    px, py = piece["mid"]
    r = cv2.getRotationMatrix2D((px - piece["at"][0], py - piece["at"][1]), turn, 1 + .10 * lift)
    m = np.vstack([r, [0, 0, 1]]).astype(np.float32)
    m[0, 2] += piece["at"][0] + x
    m[1, 2] += piece["at"][1] + y
    m = cam @ m
    ph, pw = piece["shade"].shape
    c = m @ np.float32([[0, pw, pw, 0], [0, 0, ph, ph], [1, 1, 1, 1]])
    drop = (3 + 26 * lift) * cam[0, 0] * piece["scale"]
    x0, y0 = max(0, int(c[0].min())), max(0, int(c[1].min()))
    x1, y1 = min(w, int(c[0].max() + drop) + 2), min(h, int(c[1].max() + drop) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    m[0, 2] -= x0
    m[1, 2] -= y0
    size, area = (x1 - x0, y1 - y0), img[y0:y1, x0:x1]
    if piece["z"] > -500:
        s = m.copy()
        s[:, 2] += drop * .5, drop
        area *= 1 - (.30 + .1 * lift) * cv2.warpAffine(piece["shade"], s, size, flags=cv2.INTER_LINEAR)[..., None]
    q = cv2.warpAffine(piece["rgba"], m, size, flags=cv2.INTER_LINEAR)
    area *= 1 - q[..., 3:]
    area += q[..., :3]


def _print(img, photo, box, border, tilt):
    """The photo as a small print with a white edge. box is x, y, width in pixels of the frame."""
    x, y, w = box
    H, W = photo.shape[:2]
    s = w / W
    r = np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), tilt, s), [0, 0, 1]])
    r[0, 2] += x + w / 2 - W / 2
    r[1, 2] += y + w * H / W / 2 - H / 2
    b = border / max(s, 1e-3)
    big = cv2.copyMakeBorder(photo, *(int(b),) * 4, cv2.BORDER_CONSTANT, value=(244, 241, 236)) if b >= 1 else photo
    m = (r @ np.float32([[1, 0, -int(b)], [0, 1, -int(b)], [0, 0, 1]]))[:2].astype(np.float32)
    h, w = img.shape[:2]
    if s < .6:                                  # shrink properly first, or fine detail flickers
        k = max(s * 1.2, .05)
        big = cv2.resize(big, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        m[:, :2] /= k
    a = cv2.warpAffine(np.ones(big.shape[:2], np.float32), m, (w, h), flags=cv2.INTER_LINEAR)
    shade = cv2.GaussianBlur(np.roll(a, (5, 3), (0, 1)), (0, 0), 6)
    img *= 1 - .35 * (shade * (1 - a))[..., None]
    img *= 1 - a[..., None]
    img += cv2.warpAffine(big, m, (w, h), flags=cv2.INTER_LINEAR) * a[..., None]


def _draw(k, p, t, w, h):
    kit, (W, H) = k["kit"], k["size"]
    cam = _matrix(_camera(kit, p, t), W, H, w, h)
    still = cam.copy()
    img = cv2.warpAffine(k["sheet"], still, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    first = kit["parts"][0]["name"]
    todo = [(q, _move(q, p, t, W, H, p["land"][q["name"]], q["name"] == first)) for q in k["pieces"]]
    if all(m == (0., 0., 0., 0.) for _, m in todo):     # everything in place: the untouched picture itself
        img = cv2.warpAffine(k["page"], still, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        for q, m in todo:
            if m is not None:
                _lay(img, q | {"scale": W / 720}, cam, m)

    # the real photo
    full, edge = None, None
    ix, iy, iw, tilt = kit.get("inset", [.70, .03, .24, 3])
    ix, iy, iw = ix * w, iy * h, iw * w
    tilt = tilt + 1.2 * np.sin(2 * np.pi * 3 * t / p["frames"])
    box, border = (ix, iy, iw), w / 130
    for a, b, come, go in p["photo"]:
        lead = 6
        if come == "grow" and a - lead <= t < a:
            u = ((t - a + lead) / lead) ** 2.2
            box, border, tilt = tuple(np.array(box) * (1 - u) + np.array((0, 0, w)) * u), border * (1 - u), tilt * (1 - u)
        elif go == "shrink" and b <= t < b + lead:
            u = (1 - (t - b) / lead) ** 2.2
            box, border, tilt = tuple(np.array(box) * (1 - u) + np.array((0, 0, w)) * u), border * (1 - u), tilt * (1 - u)
        elif come == "wipe" and a - 3 <= t < a + 3:
            edge = ((t - a + 3) / 6, 1)
        elif go == "wipe" and b - 3 <= t < b + 3:
            edge = ((t - b + 3) / 6, -1)
        elif a <= t < b:
            full = True
    if full or edge:
        real = cv2.warpAffine(k["photo"], still, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if full:
            img = real
        else:                                   # a leaning white line drags the other picture in
            at = (np.arange(w)[None] + (np.arange(h)[:, None] / h - .5) * -.12 * w) - (edge[0] * 1.16 - .08) * w
            m = np.clip(.5 - at, 0, 1)[..., None].astype(np.float32)
            img = real * m + img * (1 - m) if edge[1] > 0 else img * m + real * (1 - m)
            line = np.clip(w / 300 + 1 - np.abs(at), 0, 1)[..., None].astype(np.float32)
            img = img * (1 - line) + 250 * line
    page, view = _matrix([.5, .5, 1.], W, H, w, h), max((c for c in p["camera"] if c[0] <= t), key=lambda c: c[0], default=p["camera"][0])[1]
    room = view in ["all", *(kit.get("title") or {}).get("views", [])]
    for q, land in zip(k["letters"] if room else [], p["letters"]):     # the title stays put while the pictures swap
        m = _move(q, p, t, W, H, land, False)
        if m is not None:
            _lay(img, q | {"scale": W / 720}, page, m)
    if not full:
        _print(img, k["photo"], box, border, tilt)
    return img


def _busy(p, t):
    """Is anything moving fast around this frame? Then it needs motion blur."""
    near = lambda x, before, after: x - before <= t <= x + after
    return (any(near(x, FLIGHT + 1, 0) for x in [*p["land"].values(), *p["letters"]])
            or any(near(c[0], WHIP + 1, 0) for c in p["camera"] if c[2] == "whip")
            or any(near(a, 0, 7) or near(b, 4, 2) for a, b in p["apart"]) or t >= p["blow"][0]
            or any((q[2] == "grow" and near(q[0], 7, 0)) or (q[3] == "shrink" and near(q[1], 0, 6)) for q in p["photo"]))


def frame(folder, p, n, w=1080, h=1920):
    """One finished frame. Fast moves are the average of 24 moments, as a real shutter would see them."""
    k = load(str(folder))
    if _busy(p, n):
        # never look across a cut: the frame a hit lands on stays sharp
        jumps = [c[0] for c in p["camera"] if c[2] == "cut"] + [x for q in p["photo"] for x in q[:2]] + list(p["land"].values()) + p["letters"]
        stop = min([1.] + [j - n for j in jumps if 0 < j - n < 1])
        img = np.mean([_draw(k, p, n + stop * .8 * i / 24, w, h) for i in range(24)], 0)
    else:
        img = _draw(k, p, n, w, h)
    return film.grain(np.clip(img, 0, 255), n, 2.5)


class Shot:
    """frame() with everything but the number filled in, so that several processes can draw."""
    def __init__(self, folder, p, w=1080, h=1920):
        self.a = (str(folder), p, w, h)

    def __call__(self, n):
        folder, p, w, h = self.a
        return frame(folder, p, n, w, h)


def check(folder, sheet=None):
    """Looks for what would show as a mistake: page that no part covers would pop in when the last part lands."""
    k = load(str(folder))
    W, H = k["size"]
    covered = np.zeros((H, W), np.float32)
    for q in k["pieces"]:
        x, y = q["at"]
        a = q["rgba"][..., 3]
        spot = covered[y:y + a.shape[0], x:x + a.shape[1]]
        np.maximum(spot, a, out=spot)
    out = {"size": [W, H], "parts": len(k["pieces"]), "uncovered": round(float((covered < .5).mean()), 4), "problems": []}
    if out["uncovered"] > .005:
        out["problems"].append(f"{out['uncovered']:.1%} of the page belongs to no part (pink on the sheet): it will pop in")
    if len(k["pieces"]) < 12:
        out["problems"].append("fewer than 12 parts: too little to build, cut hair, clothes and jewellery finer")
    if sheet:
        apart = {"frames": 100, "fps": 30, "land": {q["name"]: -99 for q in k["pieces"]}, "letters": [-99] * len(k["letters"]),
                 "camera": [[0, "all", "cut"]], "photo": [], "apart": [[0, 30]], "blow": [98, 99]}
        w, h = 540, 540 * H // W // 2 * 2
        hole = k["page"] * covered[..., None] + np.float32([255, 0, 200]) * (1 - covered[..., None])
        film.save_sheet([cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA) for x in (k["photo"], hole)] + [_draw(k, apart, 20, w, h)], sheet, 3)
    return out
