"""A test poster and a test clip made only from code, to prove an install works. Not an example of good work."""
import cv2
import numpy as np
from PIL import Image

from . import film, inks, poster, review, strokes

W, H = 1200, 1500
FRAMES = 60  # two seconds


def _street():
    """Dusk sky, a low sun and a wall."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (y / H)[..., None]
    img = np.float32([38, 44, 82]) * (1 - t) + np.float32([236, 128, 72]) * t
    sun = np.exp(-((x - 780) ** 2 + (y - 820) ** 2) / 2 / 190 ** 2)[..., None]
    img += sun * np.float32([90, 70, 20])
    wall = (y > 1010)[..., None]
    img = np.where(wall, np.float32([120, 84, 70]) * (.75 + .5 * inks.noise(H, W, 60, 3)[..., None]), img)
    return np.clip(img, 0, 255).astype(np.uint8)


def make():
    """(finished poster, the same poster without its sprayed word)."""
    p = poster.Poster(W, H, wear=.05, grain=8, creases=0)
    p.add("street", "background", poster.scene(_street(), W, H, ["#1c1f3c", "#7a4a50", "#f0a060", "#ffe9c4"]))
    p.add("title", "title", poster.flat("DEMO", "anton", 900, "#f7ead0", wear=.06), y=.27, width=.74)
    p.add("hindi", "text", poster.flat("डेमो", "khand", 300, "#1c1f3c"), y=.52, width=.2)
    plain = p.flatten()
    zigzag = [[(0, 60, 26), (90, 0, 30), (150, 90, 26), (240, 10, 30), (300, 100, 24), (420, 40, 12)]]
    return strokes.spray(plain, strokes.move(zigzag, 330, 1180, 1.25), drips=[(520, 1290, 90, 9)]), plain


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    done, plain = make()
    Image.fromarray(done).save(folder / "demo-poster.png")
    bright = cv2.resize(done, (720, 900), interpolation=cv2.INTER_AREA)
    dark = (cv2.resize(plain, (720, 900), interpolation=cv2.INTER_AREA) * .35).astype(np.uint8)
    keys = [(0, 1), (12, 0), (30, 0), (31, 1), (FRAMES, 1)]  # dims slowly, comes back in one frame at 1.0 s

    def frame(n):
        k = float(film.curve(keys, n)[0])
        return cv2.addWeighted(bright, k, dark, 1 - k, 0)

    film.render(frame, FRAMES, folder / "demo-clip.mp4")
    clip = film.measure(folder / "demo-clip.mp4", [30 / 30 + 1 / 30], folder / "demo-clip.review.jpg")
    page = review.poster(folder / "demo-poster.png", folder / "demo-poster.review.jpg")
    return {"poster": str(folder / "demo-poster.png"), "clip": str(folder / "demo-clip.mp4"), "poster_check": page, "clip_check": clip}
