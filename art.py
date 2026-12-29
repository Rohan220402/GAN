#!/usr/bin/env python3
"""The tools behind the /art skill. Every command prints JSON or one plain line.

    python art.py check                          is this machine ready
    python art.py new "artist, title"            a working folder in work/
    python art.py lookup "artist" ["title"]      facts about an artist and a release (add --latest for the newest album)
    python art.py photo photo.jpg                is this photo good enough to build on
    python art.py cutout photo.jpg mask.png      the person's outline (first run downloads 224 MB)
    python art.py review poster.png              measure a finished poster and make a sheet to look at
    python art.py song song.mp3                  tempo, kicks, snares and the likely drops
    python art.py clip video.mp4                 loop, flashes, and whether moves land on the hits
    python art.py study video.mp4                 how someone else's video is cut and synced
    python art.py build kit/ song.mp3 out.mp4    a picture put together from parts, timed by this song
    python art.py sound clip.mp4 song.mp3 --start 41.2 out.mp4
    python art.py draw "prompt" out.png          scenes from the image model, if its server is running
    python art.py edit photo.png "order" out.png
    python art.py demo folder                    makes a test poster and clip, to prove the install works
    python art.py safe                           looks for private things in what git would upload
"""
import argparse
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def show(x):
    print(json.dumps(x, indent=1, ensure_ascii=False, default=float))


def check(_):
    bad = 0
    for name in ("numpy", "cv2", "PIL", "pillow_heif", "skia", "uharfbuzz", "onnxruntime", "scipy", "librosa", "httpx"):
        try:
            importlib.import_module(name)
        except Exception as e:
            bad += 1
            hint = " Install the system package libegl1." if "libEGL" in str(e) else " Run: pip install -r requirements.txt"
            print(f"MISSING  {name}: {e}.{hint}")
    if bad:
        return 1
    print("ok       Python packages")
    from studio import draw, film, people
    print("ok       video writer:", film.ffmpeg())
    have = (people.CACHE / "cutout.onnx").exists()
    print("ok       cut-out model" if have else "later    cut-out model: downloads itself (224 MB) the first time you cut someone out")
    try:
        h = draw.HttpEngine(draw.URL).health()
        print("ok       image model:", h["model"])
    except draw.EngineError:
        print("off      image model: only needed for drawn scenes and doodles, see guides/MODEL.md")
    return 0


def new(a):
    slug = re.sub(r"[^\w]+", "-", a.name.lower()).strip("-")
    folder = ROOT / "work" / slug
    for sub in ("sources", "roughs", "code", "layers"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    log = folder / "LOG.md"
    if not log.exists():
        log.write_text((ROOT / "guides" / "LOG_TEMPLATE.md").read_text("utf-8").replace("{name}", a.name), "utf-8")
    print(folder)


def lookup(a):
    from studio import lookup as L
    show(L.latest(a.artist) if a.latest else L.find(a.artist, a.title or ""))


def _photo(path):
    import io
    import numpy as np
    from PIL import Image
    from studio import photos
    return np.array(Image.open(io.BytesIO(photos.normalise(Path(path).read_bytes(), 8000, lossless=True))))


def photo(a):
    from studio import people
    for f in a.files:
        show({"file": f} | people.photo_report(_photo(f)))


def cutout(a):
    import numpy as np
    from PIL import Image
    from studio import people
    img = _photo(a.photo)
    m = people.mask(img)
    Image.fromarray((m * 255).astype(np.uint8)).save(a.out)
    look = Path(a.out).with_suffix(".check.jpg")  # a loud colour shows every mistake in the outline
    Image.fromarray((img * m[..., None] + np.float32([255, 0, 200]) * (1 - m[..., None])).astype(np.uint8)).save(look, quality=92)
    print(f"mask: {a.out}. Now look at {look}")


def review(a):
    from studio import review as R
    sheet = a.sheet or str(Path(a.poster).with_suffix("")) + ".review.jpg"
    out = R.poster(a.poster, sheet, a.refs or ())
    show(out | {"sheet": sheet})


def song(a):
    from studio import songs
    r = songs.read(a.song)
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), "utf-8")
    kinds = {k: sum(h["kind"] == k for h in r["hits"]) for k in ("kick", "bass", "kick+bass", "snare")}
    show({"seconds": r["length"], "tempo": r["tempo"], "hits": kinds, "drops": r["drops"]})


def clip(a):
    from studio import film
    hits = [float(t) for t in a.hits.split(",")] if a.hits else ()
    sheet = str(Path(a.video).with_suffix("")) + ".review.jpg"
    show(film.measure(a.video, hits, sheet, a.poster) | {"sheet": sheet})


def study(a):
    from studio import study as S
    show(S.study(a.video, a.sheet or str(Path(a.video).with_suffix("")) + ".study.jpg"))


def build(a):
    """Without out.mp4 it only checks the kit. A plan.json in the kit is used if it exists, so it can be edited by hand."""
    from studio import build as B, film, songs
    kit = Path(a.kit)
    show(B.check(kit, kit / "parts.review.jpg"))
    if not a.out:
        return
    saved = kit / "plan.json"
    if saved.exists() and not a.new_plan:
        plan = json.loads(saved.read_text("utf-8"))
        print(f"using {saved}; add --new-plan to time it again")
    else:
        plan = B.plan(json.loads((kit / "kit.json").read_text("utf-8")), songs.read(a.song), a.drop, a.seconds)
        saved.write_text(json.dumps(plan, indent=1), "utf-8")
    silent = Path(a.out).with_suffix(".silent.mp4")
    film.render(B.Shot(kit, plan, a.width, a.width * 16 // 9 // 2 * 2), plan["frames"], silent, plan["fps"], workers=a.workers)
    film.add_sound(silent, a.song, plan["start"], a.out)
    silent.unlink()
    sheet = str(Path(a.out).with_suffix("")) + ".review.jpg"
    show(film.measure(a.out, B.moments(plan), sheet) | {"song_from": plan["start"], "sheet": sheet})


def sound(a):
    from studio import film
    film.add_sound(a.clip, a.song, a.start, a.out)
    print(a.out)


def _engine(a):
    from studio import draw
    e = draw.HttpEngine(a.url or draw.URL)
    styles = e.health()["styles"] or ["none"]
    if a.style not in styles:
        sys.exit(f"The image model here has no '{a.style}' style, only: {', '.join(styles)}. See guides/MODEL.md.")
    return draw, e


def draw(a):
    D, e = _engine(a)
    refs = [Path(r).read_bytes() for r in a.refs or ()]
    r = e.generate(D.Request(a.prompt, "", a.width, a.height, a.seed, refs, a.style))
    Path(a.out).write_bytes(r.png)
    print(a.out)


def edit(a):
    D, e = _engine(a)
    r = e.edit(D.EditRequest(a.order, Path(a.photo).read_bytes(), None, .6, "", a.seed, [], a.style))
    Path(a.out).write_bytes(r.png)
    print(a.out)


def demo(a):
    from studio import demo as D
    show(D.run(Path(a.folder)))


# ---------- nothing private leaves this folder
SECRET = {
    "key or token": r"(?:gh[pousr]_|github_pat_|sk-|hf_|AKIA|AIza|xox[abp]-)[A-Za-z0-9_\-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY",
    "password": r"(?i)\b(?:password|secret|api[_-]?key)\b\s*[:=]\s*['\"][^'\"\s]{6,}",
    "email address": r"\b[\w.+-]+@(?!example\.)[\w-]+\.(?:com|in|org|net|io|co)\b",
    "personal folder": r"(?:[A-Z]:\\+Users\\+|/Users/|/home/)\w+",
}
MEDIA = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".gif", ".mp4", ".mov", ".webm", ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac",
         ".npy", ".npz", ".safetensors", ".pt", ".ckpt", ".zip", ".whl", ".psd"}


def safe(_):
    """Checks tracked and new files, and every version in the history."""
    git = lambda *x: subprocess.run(["git", "-C", str(ROOT), *x], check=True, capture_output=True).stdout
    found = []

    def look(name, data):
        path = Path(name)
        if path.suffix.lower() in MEDIA or path.parts[0] == "work" or path.name in ("styles.json", ".env"):
            found.append(f"{name}: this kind of file stays on your machine")
        if len(data) > 5_000_000:
            found.append(f"{name}: {len(data) / 1e6:.0f} MB")
        if b"\0" in data[:4000] or "LICENSE" in name or name.endswith("OFL.txt"):  # licences name their makers
            return
        text = data.decode("utf-8", "replace")
        for kind, pattern in SECRET.items():
            for m in re.finditer(pattern, text):
                if name != "art.py" and "git@" not in m[0]:
                    found.append(f"{name}: {kind} on line {text.count(chr(10), 0, m.start()) + 1}")

    for name in filter(None, git("ls-files", "-co", "--exclude-standard", "-z").decode().split("\0")):
        if (ROOT / name).exists():
            look(name, (ROOT / name).read_bytes())
    for row in git("rev-list", "--objects", "--all").decode().splitlines():
        oid, _, name = row.partition(" ")
        if name and git("cat-file", "-t", oid).strip() == b"blob":
            look(name, git("cat-file", "blob", oid))
    for line in sorted(set(found)):
        print(line)
    print("Clean: nothing private found in the files or the history." if not found else "Fix these before you push.")
    return 1 if found else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="do", required=True)

    def add(fn, *args):
        q = s.add_parser(fn.__name__)
        q.set_defaults(fn=fn)
        for names, kw in args:
            q.add_argument(*names.split(), **kw)
    f = lambda names, **kw: (names, kw)
    style = (f("--style", default="none", help="none, or a trained style installed here"), f("--seed", type=int, default=1), f("--url"))
    add(check)
    add(new, f("name"))
    add(lookup, f("artist"), f("title", nargs="?"), f("--latest", action="store_true"))
    add(photo, f("files", nargs="+"))
    add(cutout, f("photo"), f("out"))
    add(review, f("poster"), f("--refs", nargs="*"), f("--sheet"))
    add(song, f("song"), f("--out"))
    add(clip, f("video"), f("--poster"), f("--hits", help="seconds in the clip, such as 7.1,9.35"))
    add(study, f("video"), f("--sheet"))
    add(build, f("kit"), f("song", nargs="?"), f("out", nargs="?"), f("--drop", type=float, help="second in the song"),
        f("--seconds", type=float, default=20.0), f("--width", type=int, default=1080), f("--workers", type=int, default=4), f("--new-plan", action="store_true"))
    add(sound, f("clip"), f("song"), f("out"), f("--start", type=float, default=0.0))
    add(draw, f("prompt"), f("out"), f("--refs", nargs="*"), f("--width", type=int, default=896), f("--height", type=int, default=1120), *style)
    add(edit, f("photo"), f("order"), f("out"), *style)
    add(demo, f("folder"))
    add(safe)
    a = p.parse_args()
    try:
        sys.exit(a.fn(a) or 0)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"Stopped: {e}")


if __name__ == "__main__":
    main()
