"""Turns a function that draws one frame into a finished clip, and measures finished clips.

    def frame(n): return RGB picture, uint8, any even size
    render(frame, 480, "out.mp4", sound="mix.wav")
"""
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np


def ffmpeg():
    """The system's ffmpeg if there is one, otherwise the copy that came with the Python packages."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ---------- movement
def curve(keys, n):
    """keys: rows of (frame, value, ...). Long moves ease in and out, short ones start fast and settle."""
    k = np.array(keys, float)
    t = k[:, 0]
    i = int(np.clip(np.searchsorted(t, n, "right") - 1, 0, len(t) - 2))
    gap = t[i + 1] - t[i]
    u = np.clip((n - t[i]) / gap, 0, 1)
    u = u * u * (3 - 2 * u) if gap > 8 else 1 - (1 - u) ** 2
    return k[i, 1:] + (k[i + 1, 1:] - k[i, 1:]) * u


def hand(n, loop, amount=5.0, seed=1.0):
    """Hand-held drift and tremor in pixels that repeats exactly after loop frames."""
    a = 2 * np.pi * n / loop
    return amount * np.array([np.sin(a * 2 + seed) + .45 * np.sin(a * 5 + seed * 2) + .18 * np.sin(a * 13 + seed * 3),
                              np.cos(a * 3 + seed * 1.3) + .5 * np.sin(a * 7 + seed) + .16 * np.cos(a * 17 + seed)])


def camera(img, x, y, zoom, w, h):
    """The page seen by a camera centred on x, y. zoom 1 shows the page's full width. Never looks past the edge."""
    H, W = img.shape[:2]
    s = w / W * zoom
    half_w, half_h = w / s / 2, h / s / 2
    x = np.clip(x, half_w, W - half_w) if 2 * half_w <= W else W / 2
    y = np.clip(y, half_h, H - half_h) if 2 * half_h <= H else H / 2
    m = np.float32([[s, 0, w / 2 - x * s], [0, s, h / 2 - y * s]])
    if s < .95:
        img, m = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), np.float32([[1, 0, m[0, 2]], [0, 1, m[1, 2]]])
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def grain(img, n, amount=5.0):
    """Film grain, new every second frame."""
    h, w = img.shape[:2]
    g = np.random.default_rng(100 + n // 2).normal(0, 1, (h // 2 + 1, w // 2 + 1)).astype(np.float32)
    g = cv2.resize(cv2.GaussianBlur(g, (0, 0), .7), (w, h)) * amount
    return np.clip(img + (g * (1 - img.mean(2) / 330))[..., None], 0, 255).astype(np.uint8)


# ---------- writing
def render(frame, count, out, fps=30, sound=None, workers=1, crf=16):
    """frame must be a plain top-level function when workers is above 1."""
    first = frame(0)
    h, w = first.shape[:2]
    if h % 2 or w % 2:
        raise ValueError("width and height must be even")
    cmd = [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if sound:
        cmd += ["-i", str(sound), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "256k", "-t", f"{count / fps:.4f}"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-vf", "scale=out_color_matrix=bt709", "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                for img in pool.map(frame, range(count), chunksize=4):
                    p.stdin.write(img.tobytes())
        else:
            for n in range(count):
                p.stdin.write((first if n == 0 else frame(n)).tobytes())
    finally:
        p.stdin.close()
        code = p.wait()
    if code:
        raise RuntimeError("ffmpeg could not write the clip")


def add_sound(clip, song, start, out):
    """Puts part of a song under a finished clip without touching the picture. start is the second in the song."""
    seconds = measure(clip, hits=())["seconds"]
    fade = max(0, seconds - .03)
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-i", str(clip), "-ss", f"{start:.4f}", "-i", str(song), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-af", f"afade=t=in:d=0.01,afade=t=out:st={fade:.3f}:d=0.03", "-c:a", "aac", "-b:a", "256k",
                    "-t", f"{seconds:.4f}", "-movflags", "+faststart", str(out)], check=True)


def stills(frame, numbers, out, width=360, columns=6):
    """A sheet of single frames, to look at before filming everything."""
    cells = []
    for n in numbers:
        img = frame(n)
        img = cv2.resize(img, (width, width * img.shape[0] // img.shape[1]), interpolation=cv2.INTER_AREA)
        cells.append(cv2.putText(img.copy(), str(n), (6, 22), 0, .6, (255, 255, 0), 2))
    save_sheet(cells, out, columns)


def save_sheet(cells, out, columns=6):
    cells = list(cells)
    while len(cells) % columns:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[i:i + columns]) for i in range(0, len(cells), columns)]
    cv2.imwrite(str(out), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


# ---------- measuring a finished clip
def measure(clip, hits=(), sheet=None, poster=None):
    """hits: seconds in the clip where something should happen on screen."""
    c = cv2.VideoCapture(str(clip))
    if not c.isOpened():
        raise ValueError(f"can't open {clip}")
    fps = c.get(cv2.CAP_PROP_FPS)
    size = [int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    small = (270, max(2, 270 * size[1] // size[0]))
    frames = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(f, small, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    c.release()
    if len(frames) < 2:
        raise ValueError(f"{clip} has no frames to measure")
    grey = np.stack([f.mean(2) for f in frames]).astype(np.float32)
    step = np.abs(np.diff(grey, axis=0)).mean((1, 2))
    seam = float(np.abs(grey[-1] - grey[0]).mean())
    swings = _swings(grey.mean((1, 2)) / 255)
    per_second = max((sum(a <= b < a + fps for b in swings) for a in swings), default=0)
    out = {"size": size, "fps": round(fps, 3), "frames": len(frames), "seconds": round(len(frames) / fps, 3),
           "loop_step": round(seam, 2), "largest_normal_step": round(float(np.percentile(step, 95)), 2),
           "light_swings_per_second": per_second, "flashes_per_second": per_second / 2, "problems": []}
    if seam > max(3.0, 1.5 * float(np.percentile(step, 95))):
        out["problems"].append("the loop jumps: last and first frame don't meet")
    if per_second > 6:
        out["problems"].append("more than three flashes in one second")
    if poster is not None:
        p = cv2.cvtColor(cv2.imread(str(poster)), cv2.COLOR_BGR2RGB)
        p = cv2.resize(p, small, interpolation=cv2.INTER_AREA)
        out["first_frame_vs_poster"] = round(float(np.abs(frames[0].astype(int) - p).mean()), 2)
    if len(hits):
        out["hits"] = []
        for t in hits:
            n = int(round(t * fps))
            if not 1 <= n < len(frames):
                continue
            a, b = max(0, n - 2), min(len(step), n + 1)  # step[i] is the change that lands on frame i + 1
            near = step[a:b]
            base = float(np.median(step[max(0, n - 9):n + 8])) + .05
            at = a + int(near.argmax()) + 1
            row = {"time": round(float(t), 3), "off_ms": round((at / fps - t) * 1000), "strength": round(float(near.max()) / base, 1)}
            out["hits"].append(row)
            if row["strength"] < 1.35:
                out["problems"].append(f"nothing happens on the hit at {t:.2f} s")
    if sheet:
        pick = np.linspace(0, len(frames) - 1, 24).astype(int)
        save_sheet([cv2.putText(frames[i].copy(), f"{i / fps:.1f}s", (6, 22), 0, .6, (255, 255, 0), 2) for i in pick], sheet, 8)
    return out


def _swings(light, limit=.1):
    """Frames where the whole picture has got lighter or darker by over 10% of full brightness, in alternating directions."""
    out, low, high, way = [], light[0], light[0], 0
    for i, v in enumerate(light):
        low, high = min(low, v), max(high, v)
        if way <= 0 and v - low > limit:
            out.append(i)
            way, high, low = 1, v, v
        elif way >= 0 and high - v > limit:
            out.append(i)
            way, low, high = -1, v, v
    return out
