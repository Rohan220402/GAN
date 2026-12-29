# The built-from-pieces video

A real photo is remade as folded paper. The paper person is put together piece by piece, swaps with the real photo on the beat, gets pulled apart, snaps back, and the clip loops. Learnt by measuring seven finished clips frame by frame, watching how one was modelled, and three tries of our own that were turned down.

**Use it when** the photo has things worth building: hair, layers of clothes, jewellery, a watch, shoes, a cap. A plain headshot has too few pieces. **It is a craft showpiece, not an idea:** it works for anyone, so it never replaces a poster with a concept.

## What the seven have in common
- 9:16, 30 frames a second, 16 to 28 seconds, one song, no captions. Most open on a bare face; one opens on a shoe, one on a shirt.
- Three acts: **build** (a third to two thirds of the clip), **swaps** between paper and photo, **pulled apart and back**. Then a loop.
- Backdrop during the build: one plain paper colour taken from the photo's own background. The real background arrives last, also in pieces.
- In six of seven the real photo sits in a corner as a small tilted print with a white edge, and moves away when it is in the way.
- The first piece is there on frame one or lands within a few frames. Then brows, nose, hair lock by lock, neck, chain, shirt, jacket, sleeves, logo, legs, shoes. **Small things get their own moment:** watch, ring, glasses, badge.
- A band of light runs over the glasses just after they land.
- A piece flies in within 3 to 6 frames with motion blur, turning a little, and stops dead. Never a slow float, never a bounce.
- The camera goes to where the next piece lands: one whip of 4 to 6 frames with a few degrees of roll, then a slow creep. Nearly every landing has its own view, and those without one still knock the camera a little.
- **It is 3D.** The parts are bent, thick pieces at different distances, so they slide past each other whenever the camera moves, and they tumble while they fly. Flat pictures sliding over each other look dead next to it.
- Swaps keep **the same framing**: paper face, cut, real face. That match is the whole trick.
- Three ways into the photo: the corner print grows to full screen in about 6 frames, a hard cut, or a leaning white line that wipes across in 6 frames.
- Pulled apart: the pieces spread mostly in depth, only a little outward, and the camera swings round to one side and then the other, 0.6 to 2 seconds. Then all of it is back within 4 frames, with a punch in.
- Four of seven have a title, made of the same folded paper in a colour from the clothes, landing letter by letter. It stays put while paper and photo swap behind it.
- The end blows everything off the screen in under half a second, back to the first piece or the empty sheet. Only two of seven meet their first frame exactly. Ours always do.

## Sync: what is tight and what isn't
Measured against the hits in each soundtrack, within 50 ms:

| | On a hit | Random moments would score |
|---|---|---|
| Hard cuts | 84% | 35% |
| Fastest frame of a camera whip | 50% | 34% |
| Single pieces landing in the build | 47% | 40% |

So: **cuts and the snap back carry the sync. The build is a steady patter, not one piece per drum.** Cuts sit 0.2 to 0.8 s apart in the swap part, never evenly. Pieces hang apart where the song holds back in about half the cases, and close on a hit in two thirds of them. `art.py build` always does both.

**Never copy times from another clip.** Every song gives its own: `art.py build` reads this song's tempo, hits and drop, and places everything from those.

## What is proven and what isn't
| | State |
|---|---|
| Timing from the song, swaps, checks (`art.py song`, `study`, `build`) | **Tested.** Used on finished clips |
| Flat cards at different distances (`art.py build` as a final look) | **Tested, turned down.** Reads as pasted frames. Use it for timing and rough previews only |
| A person built from basic shapes in 3D code | **Tested, turned down.** Solid from every side, but a generic game character |
| One white card sculpture, coloured in code | **Tested, turned down.** Clean edges, but the face was no longer the person |
| Finished paper picture on bent, thick pieces with real light | **Only seen in a maker's own Blender file.** We have not built one. Say so, and start with the head test |

So: **the picture carries the likeness, the pieces carry the 3D.** Lose either and it fails.

## How a piece is made (seen, not yet built by us)
- **Never model the person.** Cut the finished paper picture into about 40 pieces and lay each cut-out on its own mesh in Blender, which is free. No full head: a shallow bent shell, open at the back.
- **Mesh:** the outline joined across by long triangles, bent a little, with real thickness and a bright cut edge. About 30 points for a face. A fine grid only where it must curve smoothly: neck, badge, floor.
- **Head:** face, nose, brows, beard, glasses and each clump of hair are separate, each at its own distance, under one group so the head tilts as a whole. Do the same for torso, arms, legs and feet.
- **Nothing is hollow:** forehead under the hair, shirt under the jacket, cheek behind a hand.
- **Light:** one main lamp and real shadows. Our reading of the file: a piece in place glows with the picture's own painted light, a piece in the air is lit by the lamp, and the two blend as it lands. Fine paper grain as a bump.
- **Place:** wall and floor bend into each other like a photo studio, torn into a few big pieces.
- **Camera:** stay near the front. Start with at most 15 degrees to each side, a guess until the head test shows the real limit. Energy comes from the pieces, the tilt of the head and the zoom, not from circling round.

## Order of work: a yes at every step
Show one thing, wait for the answer, then go on. Never render a whole clip on a look nobody has approved.

1. **Song and photo.** `art.py song song.mp3` for tempo and drop; a person's choice beats the tool's. Photo cropped to 9:16, at least 800 pixels wide, bright, whole outfit.
2. **Paper picture. Show it.** The likeness is decided here. It must be the same face, clothes, colours and pose as the photo. If they like one, keep that exact picture for good; don't make a "better" one.
   - Fit it to the photo with one stretch-and-turn from a dozen matching points, so swaps don't jump.
   - Skin is measured on the photo, never by eye, and never lighter. Count the fingers.
   - Hidden parts come from edits of the same picture: "remove both arms, everything else stays exactly the same". Match them to the skin and folds around them.
   - Lettering comes from the photo or is left plain. Smooth every outline.
3. **Head alone. Show it.** 3 to 4 seconds: a small turn each way, comes apart, snaps back, beside the approved picture. If this fails, nothing later will save it.
4. **Whole figure as stills. Show them.** Front, a little from both sides, hands and face close up. Look for holes, floating parts, one part's pattern on another, and hands out of scale.
5. **Place**, then a small fast preview with the timing from `art.py build kit/ song.mp3 preview.mp4 --drop 56.1` (saved as `kit/plan.json`, change it by hand where you want). **Show it.** The tool does not drive Blender yet; carry the times over.
6. **Full render.** Put every frame of a few seconds next to a clip you admire, at the same size. Then check it like any other clip, `guides/VIDEOS.md`.

The kit for `art.py build` is explained at the top of `studio/build.py`. Run `art.py build kit/` on it first: pink on the sheet means a hole.

## Rules here
- **The one exception to "never redraw the person":** the paper figure is a redrawn person. It is only allowed because it is plainly paper and the real photo is on screen beside it. Never lighten skin. Under glasses goes plain card, never invented eyes. Get the person's okay before it is posted.
- Say that AI made the paper version when it is posted.
- Logos and badges on clothes are other people's. Leave them as they are in the photo or leave them off; never let the model invent one.
- To learn a new format from someone else's clip: `art.py study video.mp4`. It gives shots, moves and sync next to what chance would score. Their files never go into this repository.
