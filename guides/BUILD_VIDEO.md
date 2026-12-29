# The built-from-pieces video

A real photo is remade as folded paper. The paper person is put together piece by piece, swaps with the real photo on the beat, gets pulled apart, snaps back, and the clip loops. Learnt by measuring seven finished clips frame by frame, then making one.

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
- **It is 3D.** The parts are flat cards at different distances, so they slide past each other whenever the camera moves, and they tumble while they fly. Flat pictures sliding over each other look dead next to it.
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

## How the best ones are modelled
Seen in a maker's own Blender file. `studio/build.py` does not do this yet, it still moves flat cards.
- **Never model the person.** Lay the finished paper picture on about 40 separate pieces. The picture carries the likeness, the pieces carry the 3D.
- A piece is its outline joined across by long triangles, bent a little, with real thickness and a bright cut edge. A face needs about 30 points. No full head: a shallow shell.
- Nose, brows, beard and each clump of hair are pieces of their own, at their own distance, grouped under one head that can tilt.
- Everything hidden is whole underneath.
- In place, a piece shows the picture with its painted light. In the air it is lit by the real lamp and throws a shadow. Blend the two as it lands.
- Wall and floor bend into each other, torn into a few big pieces.
- Finished shots stay near the front. Movement comes from the pieces, the tilt of the head and the zoom, not from circling round.
- **Show the head alone first.** If that fails, nothing else will save it.

## Make one
1. **Song first.** `art.py song song.mp3`. Choose the drop. A person's choice beats the tool's.
2. **Photo.** Crop to 9:16, at least 800 pixels wide after the crop. Bright, colourful, whole outfit. Black clothes on a dark stage give nothing to fold.
3. **Paper version: sculpt in white, colour in code.** Asking for the photo "as paper" gives a photo with triangles on it, which people read as AI at once. What works:
   - **One white sculpture.** Ask for the same person in exactly this pose as "a sculpture folded from thick stiff plain white card, big flat facets, crisp creases, cut edges with visible thickness, everything in the same uncoloured white card, on a plain flat green background". No colour words and no cloth words: "jacket" brings cloth back.
   - **What lies underneath** comes from edits of that picture: "remove both arms, everything else stays exactly the same". The rest stays in place, so every layer is whole and lines up. The model makes the head on its own: bald, eyelids closed, a plain card face.
   - **Sharpness:** cut the good picture into tiles, have each redrawn at one megapixel, undo the few pixels each one shifts. Count the fingers.
   - **Fit it to the photo** with one stretch-and-turn found from a dozen matching points, so cuts between paper and photo don't jump.
   - **Colour by multiplying:** the white card gives light and shade, the photo gives the colour. Skin is measured on the photo, never by eye, and never lighter. A pattern on cloth is read off the photo, simplified to a few flat colours with straight-edged shapes, each with a thin light and dark edge, so it looks like glued card.
   - Small hard things (glasses, chain links, rings, cords) are cleaner drawn as shapes in code than cut out of a picture.
4. **Cut it into 30 to 45 whole objects.** The shirt is complete under the jacket, the leg complete under the hand. Edges are straight cuts: smooth every mask. Give each part its place in depth and its own camera view. The place around the person is four to eight parts too, each a third wider than the page and never a visible mirror image. The fields are explained at the top of `studio/build.py`.
5. `art.py build kit/` checks the kit. Look at the sheet: pink means a hole, and the pulled-apart view shows every bad edge.
6. `art.py build kit/ song.mp3 out.mp4 --drop 56.1`. The timing is saved as `kit/plan.json`. Change it by hand where you want something better, then run it again.
7. Put every frame of a few seconds next to every frame of a clip you admire, at the same size. That shows in a minute what one frame never does. Then check it like any other clip, `guides/VIDEOS.md`.

## Rules here
- **The one exception to "never redraw the person":** the paper figure is a redrawn person. It is only allowed because it is plainly paper and the real photo is on screen beside it. Never lighten skin. Under glasses or a hand goes a plain card face with closed lids, never a guess at the real one. Get the person's okay before it is posted.
- Say that AI made the paper version when it is posted.
- Logos and badges on clothes are other people's. Leave them as they are in the photo or leave them off; never let the model invent one.
- To learn a new format from someone else's clip: `art.py study video.mp4`. It gives shots, moves and sync next to what chance would score. Their files never go into this repository.
