"""Faces and cut-outs: is a photo good enough to build a poster on, and the mask of the person in it."""
import hashlib
import os
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import httpx
import numpy as np

HERE = Path(__file__).parent
CACHE = Path(os.environ.get("ART_CACHE") or Path.home() / ".cache" / "art-skill")
CUTTER = ("https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
          224_005_088, "4fab47adc4ff364be1713e97b7e66334")
_finder = threading.local()


# ---------- faces
def largest_face(img):
    """Box, five landmarks and score of the biggest face in an RGB picture, in pixels. None if there isn't one."""
    if not hasattr(_finder, "net"):
        _finder.net = cv2.FaceDetectorYN.create(str(HERE / "models" / "face.onnx"), "", (640, 640), 0.6, 0.3, 50)
    h, w = img.shape[:2]
    best = None
    for fill in (1.0, .45):  # a face filling the frame is only found when the picture is shrunk
        k = 640 * fill / max(h, w)
        small = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
        sheet = np.full((640, 640, 3), 127, np.uint8)
        sheet[:small.shape[0], :small.shape[1]] = small[..., ::-1]
        _, found = _finder.net.detect(sheet)
        for f in found if found is not None else []:
            f = f.copy()
            f[:14] /= k
            if best is None or f[2] * f[3] > best[2] * best[3] * 1.1:
                best = f
    return best


def turned(face):
    """0 is straight at the camera. Above 0.35 is a side view."""
    left, right, nose = face[4:6], face[6:8], face[8:10]
    return float(abs(nose[0] - (left[0] + right[0]) / 2) / max(1.0, float(np.hypot(*(right - left)))))


def photo_report(img, page_height=3000):
    """Numbers and plain-word problems for a photo that might carry a poster. Numbers can't see attitude: look as well."""
    f = largest_face(img)
    h, w = img.shape[:2]
    out = {"size": [w, h], "face": None, "problems": [], "warnings": []}
    if f is None:
        out["problems"].append("no face found")
        return out
    x, y, fw, fh = (int(v) for v in f[:4])
    side = turned(f)
    face = img[max(0, y):y + fh, max(0, x):x + fw]
    out["face"] = {"box": [x, y, fw, fh], "width_px": fw, "share_of_height": round(fh / h, 3), "turned": round(side, 2),
                   # how large the face can print on a 3000 px page before it goes soft
                   "page_share_clean": round(1.5 * fh / page_height, 3), "page_share_under_grain": round(2.2 * fh / page_height, 3)}
    if min(face.shape[:2]) < 8:
        out["problems"].append("the face is cut off by the edge of the photo")
        return out
    grey = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY)
    n = cv2.resize(grey, (240, max(1, int(240 * grey.shape[0] / grey.shape[1]))), interpolation=cv2.INTER_AREA if fw > 240 else cv2.INTER_CUBIC).astype(np.float32)
    n = (n - n.mean()) / (n.std() + 6) * 50
    if fw < 200:
        out["problems"].append(f"the face is only {fw} px wide (200 is the floor, 300 the aim)")
    elif fw < 300:
        out["warnings"].append(f"the face is {fw} px wide, 300 or more is the aim")
    if side > .35:
        out["problems"].append("the face is turned away; only fine if the side view is the idea and fills the page")
    if 2.2 * fh / page_height < .17:
        out["problems"].append("even under grain the face stays under 17% of the page")
    if cv2.Laplacian(cv2.GaussianBlur(n, (0, 0), 1), cv2.CV_32F).var() < 8:
        out["warnings"].append("the face looks out of focus")
    if np.median(np.abs(n - cv2.medianBlur(n, 3))) > 3.2:
        out["warnings"].append("the photo is grainy")
    if np.median(grey) < 30:
        out["warnings"].append("the face is very dark")
    return out


# ---------- cutting out
def cutter_model(say=print):
    """Path of the cut-out model. Downloads it once (224 MB) and checks it arrived whole."""
    url, size, md5 = CUTTER
    path = CACHE / "cutout.onnx"
    if path.exists() and path.stat().st_size == size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part, digest = path.with_suffix(".part"), hashlib.md5()
    say("Downloading the cut-out model, 224 MB, only this once")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r, part.open("wb") as f:
        r.raise_for_status()
        for block in r.iter_bytes(1 << 20):
            f.write(block)
            digest.update(block)
    if digest.hexdigest() != md5:
        part.unlink()
        raise RuntimeError("The cut-out model arrived damaged. Run it again.")
    part.replace(path)
    return path


@lru_cache(maxsize=1)
def _cutter():
    from .inks import Cutter
    return Cutter(cutter_model())


def mask(img):
    """0 to 1, the person or main object in an RGB picture."""
    return _cutter().mask(img)
