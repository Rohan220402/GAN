# GAN

A skill for [Claude Code](https://claude.com/claude-code) that makes music posters, makes them move, and judges them honestly. You type `/art` and say what you want.

GAN is just the name of the project. There is no generative adversarial network in here.

```
/art poster <artist>, <title>
/art video poster.png song.mp3
/art check poster.png
```

## What we built

Three things that work together:

1. **A method**, in [`guides/`](guides). How to find an idea, choose a photo, build a title, cut a video to a song, and tell good from forgettable. Most rules exist because something without them got turned down.
2. **A toolbox**, in [`studio/`](studio). Code that cuts people out, prints and tears paper, sets Hindi and English lettering, draws spray paint, reads the hits in a song, films a poster and measures the result.
3. **An image model setup**, in [`model/`](model). Runs FLUX.2 klein 4B on your own graphics card and lets you train your own styles.

**The posters are not drawn by an image model.** They are built in code from real photos, and the person in the photo is never redrawn. Claude has the ideas, makes the choices and writes the script for each poster. The image model is optional, for backgrounds and drawn characters.

It is not a one-click generator. Good results take a few rounds and a person who says what's wrong.

## Install

You need [Claude Code](https://claude.com/claude-code), Git and Python 3.12 or newer (tested with 3.13 on Linux; Windows and Mac should work but are not tested yet).

```
git clone https://github.com/Rohan220402/GAN.git
cd GAN
python install.py
```

That makes a private Python environment in the folder and adds `/art` to Claude Code everywhere on your computer. Restart Claude Code if it was open. On Linux, first run `sudo apt install libegl1 libgl1`.

To see that it works: `.venv/bin/python art.py demo work/demo` (Windows: `.venv\Scripts\python art.py demo work\demo`). It makes a plain test poster and a two-second clip.

`python install.py --here-only` leaves your Claude settings alone; `/art` then works only when Claude Code is opened in this folder. `python install.py --remove` takes it out again.

## Use

**Make a poster.** Give a name, or a name with photos, a song and a mood. You get three small roughs with different ideas. Pick one, and only that one gets finished, at 2400 x 3000.

**Make a video.** Give a poster and a song file, and the part of the song you like if you have one. You get one clip that lands on the song's real hits and loops. A poster made here moves best, because its layers are saved.

**Evaluate.** Give any poster or video. You get the biggest problem first, the fixes, what to keep and a score out of 10.

Everything it makes goes into `work/`, which is never uploaded.

### The tools without Claude

| Command | Does |
|---|---|
| `art.py check` | Is this machine ready |
| `art.py new "name"` | A working folder with a log |
| `art.py lookup "artist" "title"` | Facts from Apple Music search and Wikipedia |
| `art.py photo photo.jpg` | Is this photo good enough to build on |
| `art.py cutout photo.jpg mask.png` | The person's outline |
| `art.py review poster.png` | Measurements and a sheet to look at |
| `art.py song song.mp3` | Tempo, hits and likely drops |
| `art.py clip video.mp4` | Loop, flashes, sync |
| `art.py study video.mp4` | How a finished video is cut and synced, next to what chance would give |
| `art.py build kit/ song.mp3 out.mp4` | A picture put together from flat parts, timed by that song. For previews, see `guides/BUILD_VIDEO.md` |
| `art.py sound clip.mp4 song.mp3 out.mp4 --start 41.2` | Puts the song under a clip |
| `art.py draw`, `art.py edit` | The image model |
| `art.py safe` | Looks for private things before you push |

Run them with the Python in `.venv`.

## What works straight away, and what doesn't

| | |
|---|---|
| Posters, videos, evaluation | Works after installing. The first cut-out downloads a 224 MB model. |
| Built-from-pieces videos | The cutting and timing work after installing. The folded-paper picture itself needs the image model below, or one you bring. |
| Plain image model | Needs Windows, an NVIDIA card with about 6 GB, and a 27 GB download. See [`guides/MODEL.md`](guides/MODEL.md). |
| Our own `doodle` and `poster` drawing styles | **Not included.** The trained files and the pictures behind them are private. You can train your own or add yours. |
| Example posters and videos | Not included, on purpose. |

Known limits: Claude can't hear a song or watch a video play. It measures the sound and looks at still frames, so a person has to judge how a clip feels. The numbers from `review` find broken posters, not boring ones.

## Update it

```
git pull
python install.py
```

The `/art` command points at this folder, so a pull is enough unless the packages changed.

To improve it, tell Claude what was wrong with a result. Lessons that hold for every artist go into `guides/`; anything about one artist stays in `work/`. Before a push, run `python art.py safe` and `python -m pytest`. The rules for changing this repository are in [`CLAUDE.md`](CLAUDE.md).

## What's in here

```
.claude/skills/art/   the /art command
guides/               the method, readable by people too
studio/               the toolbox
art.py                the commands
model/                image model server and training
tests/                checks for the toolbox
work/                 your own work, never uploaded
```

## Rights

Only use photos and songs you have the right to use if you are going to post the result. This code gives you no rights to anyone's face, photo, name or music.

The fonts in `studio/fonts/` are open fonts, each with its licence beside it. The face finder in `studio/models/` is YuNet by Shiqi Yu, with its licence beside it. The cut-out model is BiRefNet (MIT), downloaded when first used. FLUX.2 klein 4B is by Black Forest Labs (Apache 2.0), downloaded by the setup script.

There is no licence for the code in this repository yet, so others may read it but have no permission to reuse it.
