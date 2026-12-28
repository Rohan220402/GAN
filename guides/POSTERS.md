# Making a poster

The standard is a designer with years of practice. Every element has a reason. If a viewer could say "anyone can make that", it isn't finished.

## 1. Brief
Do what the request says. Look up the rest: `art.py lookup "artist" "title"`, then sources you can link. Read what the songs and the title mean, what the artist looks like now, and what their own covers do.

Write the mood in **three words**. Everything later has to fit them.

## 2. Photo and idea, together
Search for photos right away and let them shape the idea. A photo picked to fit a finished idea is how weak posters start.

**First look for a photo that already holds the story**: a real place, one light, and a second thing that means something. It beats a sharper face on a plain wall, because nothing has to be pasted in.

Where to look: photos you were given, then free licences (Wikimedia Commons), then image search. Magazine shoots beat stage shots. Write down the address of everything you keep.

Run `art.py photo file.jpg`, on the untouched file. The limits:

| | Out | Aim |
|---|---|---|
| Face width in the photo | under 200 px | 300 px or more |
| Turned away (0 is straight on) | above 0.35, unless the side view is the idea | below 0.25 |
| Face height on the page | under 17% (14% with several people) | 25 to 45% |
| Enlargement | above 2.2 | up to 1.5 clean, up to 2.2 under grain or print |

Then look, at full size: is it surely this person, as fans know them now? Is there a stare or an attitude? Does the light shape the face at 160 px wide? Any text, watermark or painted-looking skin? Do clothes, hair or hands give the idea something to work with?

**Nothing passes?** Search with other words, change the idea to suit the best photo, ask for a photo. Never hide a weak photo behind effects.

**The idea is one sentence:** "X means Y, so the page becomes Z", best with a "but" in it, and with a source for the fact.
- **Swap test.** If another artist's name fits the sentence, drop it.
- One lyric or one background fact made into the whole picture isn't an idea. Neither is a photo with a big word on it.
- The strongest ideas do one physical thing to the photo, or let the person's own clothes or body become the thing.
- The place comes from the artist's world.
- If it needs a caption to be understood, change the picture.

## 3. Kind
- **Cinematic**, for slow, melodic, intimate music: one believable scene, one light, few things, a feeling before a joke.
- **Collage**, for hard, loud music: a dense print page, one big portrait, two to four smaller things, a title built as an object, one print treatment over all of it.
- **Street**, for rough and local music: real surfaces, hand-made marks, paint and paper.

These are starting points. Say in one line why the music asks for it.

## 4. Three roughs
Small and quick, about 600 px wide, next to each other on one sheet. They differ in **idea and layout**, not colour. One line each. One gets picked, only that one gets finished. When finishing, keep what got the reaction and fix only its known faults.

After a miss, go back to roughs. Don't polish a second guess.

## 5. Build
Write a script in `work/<name>/code/`, canvas 2400 x 3000.

| For | Use |
|---|---|
| Cutting someone out | `art.py cutout`, then look at the mask on the loud colour |
| Collage from layers, export for video | `studio/poster.py`: `Poster`, `Photo`, `portrait`, `cutout`, `scene`, `Poster.export()` |
| Ink, halftone, scissors edge, torn paper, wear, rain | `studio/inks.py` |
| Photo scenes: placing, edge light, smoke, grain | `studio/compose.py` |
| Hand-drawn strokes and spray | `studio/strokes.py` |
| Scenes, texture, characters | the image model, `guides/MODEL.md` |

Rules that save a round:
- One accent colour, shared by the title and something in the picture. Colour comes from one source; keep real blacks, don't tint the page.
- Look at colour, script and gesture together. Could it be read as a flag, a festival, a religion or a brand?
- A person never wears the colour of the letters behind them.
- A prop must share the angle and the light of the photo it goes into. If fixing the join is most of the work, change the photo or the idea.
- A person cut off by the photo's edge is placed with that edge off the page. A fade still shows as a straight line.
- Black on black looks like a sticker. Put a real, blurred place behind and light the edge from a lamp that is in the picture.
- No glow around people, no invented feet or floor, no relit cut-out in a stock scene.
- Two photos of one person: match head direction, then size, then outline, then colour. Eyes, cheek and ear come from one photo.
- A tear is one pull in one direction.
- Skin keeps its own warm range under a print treatment, or highlights turn chalky.
- Grain goes on last, over everything.
- No flat boxes laid over the picture, label logos, advisory marks or made-up facts. For test work of a real artist, a small "unofficial concept" line.
- Dark is fine. Horror by accident isn't.

## 6. Check
`art.py review poster.png --refs a.jpg b.jpg`, then open the sheet. Then `guides/REVIEW.md` on your own work, honestly. Expect three to six rounds.

- Shrink to 200 px. If the eye hits a light or the title before the face, change sizes before adding anything.
- Cover the title. Is it still a designed poster?
- A collage goes next to posters you admire. If it is among the plainest, it isn't done. A cinematic page is judged the other way: could anything be taken out?

Keep the untouched originals, the script, the layers and `LOG.md`. The layers are what a video is made from.
