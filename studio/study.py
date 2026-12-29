"""Measures how someone else's finished video is made: shots, movement, and how tightly it follows its soundtrack.

Every sync number comes with what pure chance would give in the same song. A busy song has a hit near any moment,
so "80% on a hit" means nothing until you know that random cuts would score 35%."""
import cv2
import numpy as np

from . import film, songs

NEAR = .05      # seconds: closer than this looks and sounds like the same moment


def _score(times, hits, length):
    if not len(times) or not len(hits):
        return None
    share = lambda x: float((np.abs(np.asarray(x)[:, None] - hits[None]).min(1) <= NEAR).mean())
    return {"count": len(times), "on_a_hit": round(share(times), 2), "by_chance": round(share(np.linspace(0, length, 4000)), 2)}


def study(video, sheet=None):
    c = cv2.VideoCapture(str(video))
    if not c.isOpened():
        raise ValueError(f"can't open {video}")
    fps, small, size = c.get(cv2.CAP_PROP_FPS), [], None
    while True:
        ok, f = c.read()
        if not ok:
            break
        size = [f.shape[1], f.shape[0]]
        small.append(cv2.resize(f, (180, 180 * size[1] // size[0]), interpolation=cv2.INTER_AREA))
    if len(small) < 10:
        raise ValueError(f"{video} is too short to study")
    n, length = len(small), len(small) / fps
    step = np.r_[0, [np.abs(a.astype(np.int16) - b).mean() for a, b in zip(small[1:], small)]]
    # a cut is one frame that differs far more than both neighbours; a fast move takes several
    cuts = [k for k in range(2, n - 2) if step[k] > 12 and step[k] > 2.2 * max(step[k - 1], step[k + 1])]
    moves, k = [], 1
    while k < n:
        if step[k] > 14 and all(abs(k - x) > 1 for x in cuts):
            j = k
            while j + 1 < n and step[j + 1] > 9:
                j += 1
            if j - k < 16:
                moves.append((k, k + int(step[k:j + 1].argmax()), j))
            k = j
        k += 1
    shots = np.diff([0, *cuts, n]) / fps
    out = {"size": size, "fps": round(fps, 2), "seconds": round(length, 2), "cuts": [round(x / fps, 2) for x in cuts],
           "shot_lengths": [round(float(s), 2) for s in shots], "fast_moves": [round(m[1] / fps, 2) for m in moves],
           "fast_move_frames": float(np.median([m[2] - m[0] + 1 for m in moves])) if moves else None,
           "loop_step": round(float(np.abs(small[-1].astype(int) - small[0]).mean()), 1)}
    try:
        song = songs.read(str(video))
        hits = np.array([h["time"] for h in song["hits"] if h["weight"] > .3])
        out |= {"tempo": song["tempo"], "cut_sync": _score([x / fps for x in cuts], hits, length),
                "move_sync": _score([m[1] / fps for m in moves], hits, length)}
    except Exception as e:      # no sound track, or silence
        out["sound"] = f"could not be read ({type(e).__name__})"
    if sheet:
        film.save_sheet([cv2.putText(cv2.cvtColor(small[i], cv2.COLOR_BGR2RGB), f"{i / fps:.1f}", (5, 16), 0, .5, (255, 255, 0), 2)
                         for i in range(0, n, max(1, round(fps / 2)))], sheet, 10)
        out["sheet"] = str(sheet)
    return out
