# Making a video

## Before anything moves
- **Every movement comes from the poster's own idea.** A rain poster gives rain, water and storm light. If an effect would fit any poster, leave it out.
- **Never change anything inside an approved poster.** Light it, move the camera, move its layers. The clip starts or ends on it.
- People move as one flat piece and are relit. No warping, no face or body changes, no sliding shadow puppets.
- One place, one idea. Cutting between unrelated photos and stock clips looks cheap. So do slides, zoom transitions, falling words and spinning copies.
- Write the shot list with a reason for each shot before any code. Then show still frames before filming everything.

## Which kind

**Loud song.** About two seconds of near dark and near still. Then the biggest move of the clip in a single frame, on the drop. A few big hits, not many small ones. Things speed up on the way in, stop dead, and the scene reacts. Then hold: at least a second in which the finished poster can be read. End on the untouched poster and loop.

**Slow song.** Several shots with real depth between the layers, a new picture about every two seconds, each with one job. Light with an edge, coming from something in the scene, not a soft bright band. One nearly black shot before the brightest one. Last shot lands on the poster and drifts into the first.

**No song.** A street loop with real recorded sounds, each tied to something on screen and placed on its exact frame. Something that passes the lens can hide the restart.

**Built from pieces.** A photo remade as folded paper, put together part by part, swapping with the real photo on the beat. It has its own guide: `guides/BUILD_VIDEO.md`. There the rules above on spinning, flying parts and one place don't apply; everything on song, sync, flashes and the first frame does.

For all: **the first frame is the thumbnail.** It has to work as a still, with the artist recognisable.

## Song
- One finished video with the song in it. Never home-made music.
- For anything that will be posted, the file comes from the artist or label, or with their okay. Otherwise it is a private test: say so.

`art.py song song.mp3 --out hits.json` lists tempo, kicks, bass, snares and likely drops. Then:
1. Choose the part and the drop. A person's choice beats the tool's.
2. Find a length where the bars and the frames both come out whole, so picture and sound loop on one frame.
3. Put cuts and jumps on the **loudest real hits** in the list. Many are off the even beat, and an empty loud hit is what makes sync feel wrong.
4. The big jump lands on the hit's own frame and settles after. Nothing eases in late.
5. In the build, let light go down slowly, overlapping. Hold the face back so the drop reveals it. Don't spend the drop's best picture early.
6. After the drop change something on the beat, but vary it: cut, stop dead, push through, close-up. A drop can also start a build.
7. A long push is one smooth glide that only gets faster. Don't step it on the hits.

## Build
Get the layers from `Poster.export()`. Give each a depth: sky 0.1, person 1, street 1.6, title 2.2.

```python
from studio import film

def frame(n):                      # one RGB picture, uint8
    x, y, zoom = film.curve(PATH, n)
    img = film.camera(page, *(film.hand(n, 480) + (x, y)), zoom, 1080, 1350)
    return film.grain(img, n)

film.stills(frame, range(0, 480, 20), "stills.jpg")           # look first
film.render(frame, 480, "silent.mp4", workers=4)              # then film
```

Then `art.py sound silent.mp4 song.mp3 --start 41.2 final.mp4`. It adds the sound without encoding the picture again. Looping longer: join the silent picture first, add sound once.

- Paper and folds stay still. Grain changes every second frame.
- Keep the camera inside the page, and never cut small text in half.
- Too even looks made by a machine: identical lamps, a locked camera, everything in step. Give the camera a hand, lamps different strengths, one of them late.
- To hide a swap, point the light somewhere else and zoom in so the changed part is out of frame.
- Mix light in linear values, not on the finished picture. Skin never gets lighter than in the poster.
- Close-ups come from the original photo, not the poster, at 1.3 times or less.

## Check
`art.py clip final.mp4 --poster poster.png --hits 7.1,9.35` measures the finished file. The hits are seconds in the clip.
- Every main move within one frame of its hit, and no loud hit left empty.
- Last frame meets the first.
- **Never more than three flashes in a second.** This is a safety limit, not taste.
- Credits readable.

Then look at the stills sheet. You can't hear it or feel its pace, so say so and let a person judge that.

**If someone says it slaps, change only what they named.** Leave every other frame alone.
