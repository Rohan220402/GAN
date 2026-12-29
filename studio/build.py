"""The "built from pieces" video: a picture is put together part by part, swaps with the real photo, is pulled
apart and snaps back. guides/BUILD_VIDEO.md says when and how.

plan() works out every time from the song it is given, so a new song gives a new cut. frame() draws it.

The parts are flat cards standing at different distances from a camera that is always moving, so they slide past
each other. That only works with WHOLE objects: the shirt goes on under the jacket, the face is complete under the glasses.

A kit is a folder with kit.json. Every position is a share of the page, from 0 to 1:
  photo     the real photo; its size is the page
  backdrop  plain colour behind the first parts, [r, g, b]
  parts     in the order they arrive, later ones nearer to the camera. Best, an object with a see-through background:
            {"name", "image": "x.png", "at": [x, y] of its middle, "width", "turn": degrees}
            Or a cut from a full picture: {"name", "shape": [[x, y], ...]} or "mask", from "image" or from the kit's "page".
            And if needed:
            "depth"  distance from the page in page widths, minus is behind; 0 to .34 for the figure, -1.1 to -.3 for the scene
            "from"   left, right, top or bottom: the side it flies in from
            "view"   which view the camera goes to when it arrives: a name, or [x, y, zoom]
            "scene"  true for the background. Make it a third wider than the page, or its edges show when the camera swings
            "shadow" true for the figure's shadow on the ground: comes with the last part, gone while the parts are apart
            "glint"  true for glasses: a band of light runs over the dark lenses
  views     {"face": [x, y, zoom, roll], ...}; "all" is the whole page
  swap_views  which of them the cuts to the photo use, in order; optional
  inset     [x, y, width, tilt] of the small photo print
  title     {"text", "font", "at": [x, y], "width", "colour": [r, g, b], "depth"}, optional.
            It shows on the whole page; "views": ["face"] adds close-ups that leave room for it
"""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import film

FLIGHT = 7          # frames from entering the picture to lying still
SETTLE = 2          # of those, the last slow ones that come after the hit
WHIP = 6            # frames of a fast camera move, fastest on the hit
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
    shiny = [p for p in parts if p.get("glint")]
    glints = [land[p["name"]] + 5 for p in shiny if land[p["name"]] >= 0]
    glints += [c[0] + 3 for c in camera if c[2] == "cut" and c[0] > f(built) and shiny and c[1] == shiny[0].get("view")]
    photo = [p for p in photo if p[1] - p[0] >= 4]
    return {"start": round(start, 4), "fps": fps, "frames": n, "tempo": round(60 / beat, 2), "drop": f(D), "land": land, "camera": camera,
            "photo": photo, "apart": away, "letters": letters, "glints": glints, "blow": [n - 12, n - 3]}


def moments(p):
    """Seconds in the clip where something lands: for film.measure and for people."""
    n = {c[0] for c in p["camera"][1:]} | {x for q in p["photo"] for x in q[:2]} | {a[1] for a in p["apart"]}
    return sorted(x / p["fps"] for x in n if 0 < x < p["frames"] - 14)


# ---------- the parts
def _read(path, flag=cv2.IMREAD_COLOR):
    img = cv2.imread(str(path), flag)
    if img is None:
        raise ValueError(f"can't read {path}")
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _piece(rgb, alpha, name, to_page, side="top"):
    """Cropped to what it holds, with half-size copies for when it is far away. to_page places its pixels on the page."""
    H, W = alpha.shape
    ys, xs = np.where(alpha > .02)
    if not len(ys):
        raise ValueError(f"part '{name}' is empty")
    pad = 4
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad)
    a = alpha[y0:y1, x0:x1].astype(np.float32)
    colour = np.dstack([rgb[y0:y1, x0:x1].astype(np.float32) * a[..., None], a])     # already multiplied by its alpha
    to_page = np.vstack([to_page, [0, 0, 1]]) @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.]])
    levels = [colour]
    while min(levels[-1].shape[:2]) > 24 and len(levels) < 5:
        levels.append(cv2.resize(levels[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    mid = (to_page @ [xs.mean() - x0, ys.mean() - y0, 1])[:2]
    h, w = a.shape
    corners = to_page @ np.float64([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]])
    return {"name": name, "side": side, "levels": levels, "corners": corners[:2].T, "mid": (float(mid[0]), float(mid[1])),
            "size": float(np.hypot(*np.ptp(corners[:2].T, axis=0)))}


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
    """Reads a kit once per process. Later parts lie on top and nearer to the camera, scene parts far behind."""
    folder = Path(folder)
    kit = json.loads((folder / "kit.json").read_text("utf-8"))
    photo = _read(folder / kit["photo"])
    page = _read(folder / kit["page"]) if kit.get("page") else None
    H, W = (photo if page is None else page).shape[:2]
    fit = lambda img: img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    pieces, scene, front = [], [p for p in kit["parts"] if p.get("scene")], [p for p in kit["parts"] if not p.get("scene")]
    for i, p in enumerate([*scene, *front]):
        side = p.get("from", ("top", "left", "right")[i % 3])
        if p.get("at"):                         # an object with its own see-through background
            src = _read(folder / p["image"], cv2.IMREAD_UNCHANGED)
            h, w = src.shape[:2]
            a = src[..., 3].astype(np.float32) / 255 if src.shape[2] == 4 else np.ones((h, w), np.float32)
            m = cv2.getRotationMatrix2D((w / 2, h / 2), p.get("turn", 0), p["width"] * W / w)
            m[:, 2] += p["at"][0] * W - w / 2, p["at"][1] * H - h / 2
            q = _piece(src[..., :3], a, p["name"], m, side)
        else:
            src = fit(_read(folder / p["image"])) if p.get("image") else page
            a = fit(_read(folder / p["mask"]))[..., 0].astype(np.float32) / 255 if p.get("mask") else shape(p["shape"], H, W)
            q = _piece(src, cv2.GaussianBlur(a, (0, 0), .7), p["name"], np.eye(3)[:2], side)
        far = -1.1 + .8 * i / max(len(scene) - 1, 1) if p.get("scene") else .34 * (i - len(scene)) / max(len(front) - 1, 1)
        pieces.append(q | {"shadow": bool(p.get("shadow")), "scene": bool(p.get("scene")), "z": p.get("depth", far), "glint": p.get("glint")})
    title, signs = kit.get("title"), []
    if title:
        x, y = title["at"][0] * W, title["at"][1] * H
        for i, (rgb, a, dx, dy) in enumerate(letters(title["text"], title.get("font", "poppins"), title["width"], title["colour"], W)):
            signs.append(_piece(rgb, a, f"letter {i}", np.float64([[1, 0, x + dx], [0, 1, y + dy]]), ("top", "right")[i % 3 == 2])
                         | {"shadow": False, "scene": False, "z": title.get("depth", -.12), "glint": None, "side_colour": tuple(np.float32(title["colour"]) * .42)})
    return {"kit": kit, "photo": fit(photo).astype(np.float32), "backdrop": np.float32(kit["backdrop"]), "pieces": sorted(pieces, key=lambda p: p["z"]),
            "letters": signs, "size": (W, H)}


# ---------- drawing one frame: flat parts standing at different distances, seen by a real camera
FAR = 2.2           # how far the camera is from the page, in page widths, when it sees the whole page


def _out(u):
    return 1 - (1 - u) ** 3


def _swing(u):
    """Slow, very fast, slow: 0 to 1, fastest in the middle."""
    u = np.clip(u, 0, 1)
    return u ** 3 / (u ** 3 + (1 - u) ** 3)


def _camera(kit, p, t):
    """x, y, zoom, roll, yaw, pitch at time t in frames. It never rests: every shot drifts sideways round the figure and creeps in or out."""
    views = {"all": [.5, .5, 1.]} | kit["views"]
    keys = p["camera"]
    begin = lambda k: k[0] - (WHIP - 2 if k[2] == "whip" else 0)
    i = max(j for j, k in enumerate(keys) if j == 0 or t >= begin(k))

    def shot(j, t):
        a, v, _ = keys[j]
        x, y, z, roll = [*(views[v] if isinstance(v, str) else v), 0][:4]
        way = 1 if j % 2 == 0 else -1
        run = np.clip((t - a) / p["fps"], -.3, 4)
        creep, sway = np.clip(1 - np.exp(-run), -.4, 1), np.cos(1.7 * run + .5)     # both have an end, so a long shot never drifts off the page
        return np.array([x, y, z * (1.03 + way * .10 * creep + (0 if way > 0 else .09)), roll + way * (1.2 - 1.6 * creep), way * 7 * sway, 1.5 * way])
    now = shot(i, t)
    a, _, how = keys[i]
    if how == "whip" and i and t < a + 2:       # fastest right on the hit
        now = shot(i - 1, t) + (now - shot(i - 1, t)) * _swing((t - a + WHIP - 2) / WHIP)
    for a, b in p["apart"]:                     # a step back, a swing round to one side and to the other, then a punch in as it closes
        if a <= t < b + 9:
            turns = max(1, round((b - a) / 14))
            u = np.clip((t - a) / (b - a), 0, 1) * turns
            side = -1 if int(u) % 2 else 1
            here = side * (2 * _out(min((u % 1) * 2.4, 1)) - 1) if u >= 1 else _out(min(u * 2.4, 1))
            open_ = np.clip((b - t) / 4, 0, 1) if t > b - 4 else _out(np.clip((t - a) / 8, 0, 1))
            now[4] = now[4] * (1 - open_) + 15 * here * open_
            now[5] += 4 * open_
            now[2] *= (1 - .17 * open_) * (1 + .20 * np.exp(-((t - b) / 2.2) ** 2))
    for j, a in enumerate(p["land"].values()):  # every landing knocks the camera a little
        if 0 <= a - 1 <= t < a + 12:
            hit = np.exp(-max(t - a, 0) / 2.6) * (1 if t >= a else .5)
            now[2] *= 1 + .035 * hit
            now[3] += (.9 if j % 2 else -.9) * hit
    begin = shot(0, 0) * [1, 1, .74, 1, 1, 1]
    if t < 7:                                   # the first frames rush in, so the clip is moving when it is first seen
        now = begin + (now - begin) * _out(t / 7)
    a, b = p["blow"]
    if t >= a:                                  # back to where the clip begins
        now = now + (begin - now) * _swing((t - a) / (b - a))
    return now


def _hold(cam, W, H, w, h):
    """The middle of the picture in page pixels: at the edges the photo has nothing to show, so the camera stops there."""
    s = w / W * cam[2]
    half_x, half_y = w / s / 2, h / s / 2
    x = np.clip(cam[0] * W, half_x, W - half_x) if 2 * half_x <= W else W / 2
    y = np.clip(cam[1] * H, half_y, H - half_y) if 2 * half_y <= H else H / 2
    return x, y, s


def _flat(cam, W, H, w, h):
    """The photo is flat, so it only gets the camera's place, zoom and roll."""
    x, y, s = _hold(cam, W, H, w, h)
    r = np.vstack([cv2.getRotationMatrix2D((x, y), 0, s), [0, 0, 1]])
    r[:2, 2] += w / 2 - x, h / 2 - y
    return r[:2].astype(np.float32)


def _turn(x, y, z):
    x, y, z = np.radians([x, y, z])
    a = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    b = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    c = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return c @ b @ a


def _lens(cam, W, H, w, h):
    """Turns points in page widths into screen pixels. Half of a zoom is the camera walking in, so near parts grow faster than far ones."""
    x, y, _ = _hold(cam, W, H, w, h)
    walk = cam[2] ** .5
    d, f = FAR / walk, FAR * w * cam[2] / walk
    look, at = _turn(cam[5], cam[4], cam[3]), np.array([(x - W / 2) / W, (y - H / 2) / W, 0])

    def see(points):
        q = (points - at) @ look.T
        deep = np.maximum(d - q[:, 2], .05)
        return np.stack([w / 2 + f * q[:, 0] / deep, h / 2 + f * q[:, 1] / deep], 1)
    return see


def _fly(piece, left):
    """left: frames until it lies still. It comes from nearer than its place, tumbling, on a curve; small parts turn over, big ones only lean."""
    seed = sum(map(ord, piece["name"]))
    dx, dy = SIDES[piece["side"]]
    u = left / FLIGHT
    small = np.clip(1.25 - piece["size"] / 1100, .18, 1)
    a, b = u ** 1.7, u ** 2.4                   # sideways and downward are not in step, so the path bends
    if abs(dx) > abs(dy):
        a, b = b, a
    way = 1 if seed % 2 else -1
    return dx * .85 * b, dy * .85 * a + .10 * dx * way * np.sin(np.pi * min(u, 1)), .45 * a, np.array([150 * (dy != 0) * way, 110 * way, 70 * -way]) * small * a


def _move(piece, p, t, W, H, landed, first):
    """How far a part is from its place: x, y, z in page widths, and its turns in degrees. None while it isn't in the picture."""
    seed = sum(map(ord, piece["name"]))
    still = (0., 0., 0., np.zeros(3))
    if piece["shadow"] and (t < landed or t >= p["blow"][0] or any(a <= t < b for a, b in p["apart"])):
        return None
    vx, vy = (piece["mid"][0] - W / 2) / W, (piece["mid"][1] - H * .5) / W
    a, b = p["blow"]
    if t >= a and not first:
        late = 3 if piece["scene"] else 0       # the figure bursts first, the scene falls away behind it
        u = np.clip((t - a - late) / (b - a - late), 0, 1) ** 1.5
        if u >= 1:
            return None
        if piece["scene"]:
            return 0., 2.6 * u * (1 if vy > -.2 else -1), 0., np.zeros(3)
        r = np.hypot(vx, vy) + .05
        return vx / r * 1.9 * u, vy / r * 1.9 * u, 1.1 * u, np.array([90, -120, 60]) * (1 if seed % 2 else -1) * u
    left = landed + SETTLE - t
    if left > FLIGHT:
        return None
    if left > 0:
        return _fly(piece, left)
    for a, b in p["apart"]:
        if a <= t < b + 1:
            late = seed % 3 * .7
            u = _out(np.clip((t - a - late) / 9, 0, 1)) * (1 + .25 * (t - a) / max(b - a, 1)) * np.clip((b + 1 - late - t) / 4, 0, 1) ** 1.6
            if piece["scene"]:
                return 0., 0., piece["z"] * .25 * u, np.zeros(3)
            return vx * .10 * u, vy * .10 * u, piece["z"] * .9 * u, np.array([seed % 7 - 3, seed % 11 - 5, seed % 5 - 2]) * 1.6 * u
    return still


def _corners(piece, move, W, H, back=0.):
    """The four corners in page widths. Every depth is scaled so that from straight ahead the parts still make the page."""
    x, y, z, turns = move
    k = (FAR - piece["z"]) / FAR
    c = (piece["corners"] - (W / 2, H / 2)) / W * k
    m = (np.array(piece["mid"]) - (W / 2, H / 2)) / W * k
    q = np.column_stack([c - m, np.full(4, -back)]) @ _turn(*turns).T
    return q + (m[0] + x, m[1] + y, piece["z"] + z)


def _warp(img, spots, tex, light=1., only=None, shade=None):
    """Lays a texture into four spots on the screen."""
    h, w = img.shape[:2]
    x0, y0 = max(0, int(np.floor(spots[:, 0].min()))), max(0, int(np.floor(spots[:, 1].min())))
    x1, y1 = min(w, int(np.ceil(spots[:, 0].max())) + 1), min(h, int(np.ceil(spots[:, 1].max())) + 1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    th, tw = tex.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), np.float32(spots - (x0, y0)))
    q = cv2.warpPerspective(tex, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    area = img[y0:y1, x0:x1]
    if shade is not None:
        area *= 1 - (q[..., 3] * shade * only[y0:y1, x0:x1])[..., None]
        return None
    area *= 1 - q[..., 3:]
    area += q[..., :3] * light
    return (slice(y0, y1), slice(x0, x1)), q[..., 3]


def _lay(img, seen, piece, move, see, W, H, t, plan):
    spots = see(_corners(piece, move, W, H))
    long = max(np.linalg.norm(spots[1] - spots[0]), np.linalg.norm(spots[2] - spots[1]))
    if long < 1:
        return
    tex = piece["levels"][0]
    i = int(np.clip(np.floor(np.log2(max(tex.shape[:2]) / long + 1e-6)), 0, len(piece["levels"]) - 1))
    tex = piece["levels"][i]
    lift, tilt = max(move[2], 0), np.radians(move[3])
    if not piece["scene"] and seen is not None:                 # its shadow falls on the parts behind it, never on the empty backdrop
        far = (.012 + .10 * min(lift, .5)) * img.shape[1]
        small = piece["levels"][min(i + 2, len(piece["levels"]) - 1)]
        blur = cv2.GaussianBlur(cv2.copyMakeBorder(small[..., 3], 12, 12, 12, 12, cv2.BORDER_CONSTANT), (0, 0), 2.2 + 3 * min(lift, .5))
        grow = 12 / np.array(small.shape[1::-1])
        a, b = spots[1] - spots[0], spots[3] - spots[0]
        wide = np.array([spots[0] - a * grow[0] - b * grow[1], spots[1] + a * grow[0] - b * grow[1], spots[2] + a * grow[0] + b * grow[1], spots[3] - a * grow[0] + b * grow[1]])
        _warp(img, wide + (far * .6, far), np.dstack([blur] * 4), only=seen, shade=.42)
    edge = piece.get("side_colour")
    thick = .030 if edge else .008
    if edge or tilt.any():                                      # the card's edge shows when it isn't facing us
        side = np.dstack([tex[..., 3:] * (np.float32(edge) if edge else np.float32([1, 1, 1]) * 0), tex[..., 3]]) if edge else tex * np.float32([.55, .55, .55, 1])
        for back in np.linspace(thick, thick / 4, 6 if edge else 3):
            _warp(img, see(_corners(piece, move, W, H, back)), side)
    facing = np.cos(tilt[0]) * np.cos(tilt[1])
    light = .72 + .28 * abs(facing) if facing > 0 else .5
    if piece["glint"]:                                          # a band of light runs across, for example over lenses
        for g in plan.get("glints", []):
            if 0 <= t - g < 9:
                th, tw = tex.shape[:2]
                yy, xx = np.mgrid[0:th, 0:tw].astype(np.float32)
                at = (t - g) / 9 * 1.5 - .25
                band = np.clip(1 - np.abs((xx + .5 * yy) / (tw + .5 * th) - at) / .055, 0, 1) ** .6 * tex[..., 3]
                dark = np.clip(1.6 - tex[..., :3].mean(2) / 70, 0, 1)   # lenses are dark, frames aren't
                tex = tex.copy()
                tex[..., :3] += ((250 - tex[..., :3]) * (band * dark * .85)[..., None])
    done = _warp(img, spots, tex, light)
    if done and seen is not None and not piece["scene"]:
        where, a = done
        np.maximum(seen[where], a, out=seen[where])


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
    cam = _camera(kit, p, t)
    see = _lens(cam, W, H, w, h)
    img = np.empty((h, w, 3), np.float32)
    img[:] = k["backdrop"]
    img += np.linspace(5, -9, h, dtype=np.float32)[:, None, None]
    seen, first = np.zeros((h, w), np.float32), kit["parts"][0]["name"]
    view = max((c for c in p["camera"] if c[0] <= t), key=lambda c: c[0], default=p["camera"][0])[1]
    room = view in ["all", *(kit.get("title") or {}).get("views", [])]
    title = [(q, _move(q, p, t, W, H, land, False)) for q, land in zip(k["letters"] if room else [], p["letters"])]
    title = [(q, m) for q, m in title if m is not None]

    # the real photo
    full, edge = None, None
    ix, iy, iw, tilt = kit.get("inset", [.70, .03, .24, 3])
    ix, iy, iw = ix * w, iy * h, iw * w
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
    if not full:
        todo = [(q, _move(q, p, t, W, H, p["land"][q["name"]], q["name"] == first)) for q in k["pieces"]]
        for q, m in todo:
            if m is not None:
                _lay(img, seen, q, m, see, W, H, t, p)
    if full or edge:
        real = cv2.warpAffine(k["photo"], _flat(cam, W, H, w, h), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        if full:
            img = real
        else:                                   # a leaning white line drags the other picture in
            at = (np.arange(w)[None] + (np.arange(h)[:, None] / h - .5) * -.12 * w) - (edge[0] * 1.16 - .08) * w
            m = np.clip(.5 - at, 0, 1)[..., None].astype(np.float32)
            img = real * m + img * (1 - m) if edge[1] > 0 else img * m + real * (1 - m)
            line = np.clip(w / 300 + 1 - np.abs(at), 0, 1)[..., None].astype(np.float32)
            img = img * (1 - line) + 250 * line
    for q, m in title:                          # the title stands in front while the pictures swap behind it
        _lay(img, None, q, m, see, W, H, t, p)
    if not full:
        _print(img, k["photo"], box, border, tilt)
    return img


def _samples(k, p, n, stop, w, h):
    """How many moments a frame needs: one for every few pixels that the fastest thing in it travels."""
    (W, H), far = k["size"], 0.
    a, b = (_lens(_camera(k["kit"], p, t), W, H, w, h) for t in (n, n + stop))
    first = k["kit"]["parts"][0]["name"]
    for q in [*k["pieces"], *k["letters"]]:
        land = p["land"].get(q["name"], -99)
        x, y = (_move(q, p, t, W, H, land, q["name"] == first) for t in (n, n + stop))
        if q["name"].startswith("letter ") and q["name"] not in p["land"]:
            land = p["letters"][int(q["name"].split()[1])]
            x, y = (_move(q, p, t, W, H, land, False) for t in (n, n + stop))
        if x is not None and y is not None:
            far = max(far, np.abs(np.clip(a(_corners(q, x, W, H)), -w, 2 * w) - np.clip(b(_corners(q, y, W, H)), -w, 2 * w)).max())
    if any((q[2] == "grow" and -7 <= n - q[0] <= 0) or (q[3] == "shrink" and 0 <= n - q[1] <= 6) for q in p["photo"]):
        far = max(far, 90)
    return int(np.clip(far / 5, 1, 28))


def frame(folder, p, n, w=1080, h=1920):
    """One finished frame. Fast moves are the average of many moments, as a real shutter would see them."""
    k = load(str(folder))
    # never look across a cut
    jumps = [c[0] for c in p["camera"] if c[2] == "cut"] + [x for q in p["photo"] for x in q[:2]]
    stop = min([1.] + [j - n for j in jumps if 0 < j - n < 1]) * .6
    count = _samples(k, p, n, stop, w, h)
    img = _draw(k, p, n, w, h)
    for i in range(1, count):
        img += _draw(k, p, n + stop * i / count, w, h)
    return film.grain(np.clip(img / count, 0, 255), n, 2.5)


class Shot:
    """frame() with everything but the number filled in, so that several processes can draw."""
    def __init__(self, folder, p, w=1080, h=1920):
        self.a = (str(folder), p, w, h)

    def __call__(self, n):
        folder, p, w, h = self.a
        return frame(folder, p, n, w, h)


def check(folder, sheet=None):
    """Looks for what would show as a mistake: holes in the finished picture, seen from straight ahead."""
    k = load(str(folder))
    W, H = k["size"]
    w, h = 540, 540 * H // W // 2 * 2
    still = {"frames": 100, "fps": 30, "land": {q["name"]: -99 for q in k["pieces"]}, "letters": [-99] * len(k["letters"]),
             "camera": [[0, "all", "cut"]], "photo": [], "apart": [[40, 70]], "blow": [98, 99], "glints": []}
    see, img, covered = _lens(np.array([.5, .5, 1., 0, 0, 0]), W, H, w, h), np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    img[:] = 255, 0, 200
    for q in k["pieces"]:
        if q["shadow"]:
            continue
        done = _warp(img, see(_corners(q, (0., 0., 0., np.zeros(3)), W, H)), q["levels"][0])
        if done:
            np.maximum(covered[done[0]], done[1], out=covered[done[0]])
    out = {"size": [W, H], "parts": len(k["pieces"]), "uncovered": round(float((covered[2:-2, 2:-2] < .5).mean()), 4), "problems": []}
    if out["uncovered"] > .005:
        out["problems"].append(f"{out['uncovered']:.1%} of the page belongs to no part (pink on the sheet): the backdrop shows through")
    if len(k["pieces"]) < 12:
        out["problems"].append("fewer than 12 parts: too little to build, cut hair, clothes and jewellery finer")
    if sheet:
        film.save_sheet([cv2.resize(k["photo"], (w, h), interpolation=cv2.INTER_AREA), img, _draw(k, still, 20, w, h), _draw(k, still, 52, w, h), _draw(k, still, 66, w, h)], sheet, 5)
    return out
