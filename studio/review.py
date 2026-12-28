"""What can be measured on a finished poster, plus one sheet that makes the rest easy to see.
Numbers find broken posters. They can't tell a good one from a great one: that is guides/REVIEW.md and your eyes."""
import cv2
import numpy as np

from . import compose, people


def load(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"can't read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def poster(path, sheet=None, references=()):
    img = load(path)
    h, w = img.shape[:2]
    face = people.largest_face(img)
    out = {"size": [w, h], "shape": round(w / h, 3), "face": None, "busy_tiles": round(compose.fullness(img), 2), "problems": [], "look_at": []}
    if min(w, h) < 1080:
        out["problems"].append("under 1080 px on the short side: too small to post or print")
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    black = float((cv2.GaussianBlur(grey, (0, 0), w / 300) < 12).mean())
    out["empty_black"] = round(black, 2)
    if black > .45:
        out["look_at"].append(f"{black:.0%} of the page is empty black")
    crops = []
    if face is None:
        out["look_at"].append("no face found: fine only if the idea hides it")
    else:
        x, y, fw, fh = (int(v) for v in face[:4])
        share = fh / h
        out["face"] = {"box": [x, y, fw, fh], "share_of_height": round(share, 3), "turned": round(people.turned(face), 2)}
        if share < .13:
            out["problems"].append(f"the face is {share:.0%} of the page height; liked posters sit at 17 to 47%")
        elif share < .17:
            out["look_at"].append(f"the face is {share:.0%} of the page height; fine only with several people in it")
        if people.turned(face) > .35:
            out["look_at"].append("the face is turned away")
        pad = int(max(fw, fh) * .35)
        crops.append(("face, close", img[max(0, y - pad):y + fh + pad, max(0, x - pad):x + fw + pad]))
    if sheet:
        _sheet(img, crops, references, sheet)
    if references:
        full = [compose.fullness(load(r)) for r in references]
        out["references_busy_tiles"] = [round(v, 2) for v in full]
        if out["busy_tiles"] < float(np.median(full)):
            out["look_at"].append("holds less detail than most of the references (ignore this for a quiet, cinematic poster)")
    return out


def _sheet(img, crops, references, out):
    """Whole page, phone size, 160 px wide, greyscale, the face up close, the four corners, then the references."""
    H = 1000
    fit = lambda a, h: cv2.resize(a, (max(1, a.shape[1] * h // a.shape[0]), h), interpolation=cv2.INTER_AREA if a.shape[0] > h else cv2.INTER_CUBIC)

    def panel(a, name):
        box = np.full((H + 44, a.shape[1] + 16, 3), 34, np.uint8)
        box[36:36 + a.shape[0], 8:8 + a.shape[1]] = a[:H]
        return cv2.putText(box, name, (8, 25), 0, .6, (235, 235, 235), 1, cv2.LINE_AA)

    h, w = img.shape[:2]
    tiny = cv2.resize(img, (160, 160 * h // w), interpolation=cv2.INTER_AREA)
    phone = cv2.resize(img, (390, 390 * h // w), interpolation=cv2.INTER_AREA)
    k = min(w, h) // 5
    corners = np.vstack([np.hstack([img[:k, :k], img[:k, -k:]]), np.hstack([img[-k:, :k], img[-k:, -k:]])])
    grey = np.repeat(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None], 3, 2)
    panels = [panel(fit(img, H), "whole page"), panel(phone, "phone"), panel(tiny, "160 px"), panel(fit(grey, 700), "light and dark")]
    panels += [panel(fit(c, 800), name) for name, c in crops] + [panel(fit(corners, 700), "corners")]
    panels += [panel(fit(load(r), 700), f"reference {i}") for i, r in enumerate(references, 1)]
    cv2.imwrite(str(out), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR))
