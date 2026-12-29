---
name: art
description: Make a music poster or cover, make a poster move or cut a video to a song, or give an honest evaluation of a poster or video. Use when someone types /art or asks for any of these.
argument-hint: poster ARTIST | video POSTER SONG | check FILE
---

# /art

The request: $ARGUMENTS

This file is in `<root>/.claude/skills/art/`. All paths below start at `<root>`.
Run the tools with `<root>/.venv/bin/python <root>/art.py` (Windows: `<root>\.venv\Scripts\python.exe`). If `.venv` is missing, run `python <root>/install.py` first.

## Choose the job

| They want | Read first | You deliver |
|---|---|---|
| A poster or cover, or only gave a name | `guides/POSTERS.md`, `guides/LETTERING.md` | Three roughs, then one finished poster |
| A video, loop or visualizer | `guides/VIDEOS.md` | One finished clip |
| A photo built from paper pieces, "like those papercraft reels" | `guides/BUILD_VIDEO.md`, then `guides/VIDEOS.md` | Paper picture, head test, figure, preview, clip. A yes before each next step |
| To learn how someone's video is made | `guides/BUILD_VIDEO.md`, last lines | Measured facts, with guesses marked as guesses |
| An evaluation, feedback, "is this good" | `guides/REVIEW.md` | A verdict with the biggest problem first |
| A drawn character, scene or background | `guides/MODEL.md` | A picture, if the image model is set up |

If the request is empty, ask what to make and for whom. If it is clear, start; look up what is missing yourself.

## Always

1. **Start with `art.py new "name"`.** It makes `work/<name>/` with a `LOG.md`. All sources, code and results stay there. `work/` is never uploaded.
2. **Three roughs, one pick, one finish.** For a new subject, show three small roughs that differ in idea and layout, with one line each. Wait for the pick. Finish only that one. Skip this only when the person has already chosen a direction or says to just make it.
3. **Facts come from a source, never from memory.** Not found means it stays off the page.
4. **The person in the photo stays real.** Cut out, crop, light, grain. No redrawn face or body, no lighter skin, no AI upscaling, nothing that shows them doing or backing something they didn't. The paper figure in `guides/BUILD_VIDEO.md` is the only exception.
5. **Look at your work** at full size, phone size, and up close on face, hands, edges and small text. Read the images yourself; numbers don't see ugly. Fix what you find before showing it.
6. **Show one result, weakest point first.** Say what you couldn't check. You can't hear music or watch playback: you measure sound and look at stills, so say that about any video.
7. **Say whose photo and song it is** and whether there is a licence. Without one it is for private testing, not for posting.
8. **When something already works, change only what was named.**

## Keep it getting better

After each verdict, write it in the work folder's `LOG.md`. If it teaches something true for every artist, add one plain line to the right guide, without names, and tell the person you did. Before any commit run `art.py safe`.
