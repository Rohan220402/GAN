# The built-from-pieces video

A real photo is remade as folded paper. The paper person is put together piece by piece, swaps with the real photo on the beat, gets pulled apart, snaps back, and the clip loops. Learnt by measuring seven finished clips frame by frame, then making one.

**Use it when** the photo has things worth building: hair, layers of clothes, jewellery, a watch, shoes, a cap. A plain headshot has too few pieces. **It is a craft showpiece, not an idea:** it works for anyone, so it never replaces a poster with a concept.

## What the seven have in common
- 9:16, 30 frames a second, 16 to 28 seconds, one song, no captions. Most open on a bare face; one opens on a shoe, one on a shirt.
- Three acts: **build** (a third to two thirds of the clip), **swaps** between paper and photo, **pulled apart and back**. Then a loop.
- Backdrop during the build: one plain paper colour taken from the photo's own background. The real background arrives last, also in pieces.
- In six of seven the real photo sits in a corner as a small tilted print with a white edge, and moves away when it is in the way.
- The first piece is there on frame one or lands within a few frames. Then brows, nose, hair lock by lock, neck, chain, shirt, jacket, sleeves, logo, legs, shoes. **Small things get their own moment:** watch, ring, glasses, badge.
- A piece flies in within 3 to 6 frames with motion blur, turning a little, and stops dead. Never a slow float, never a bounce.
- The camera goes to where the next piece lands: one whip of 4 to 6 frames, then a slow creep. It is almost never still and almost never slow in between.
- Swaps keep **the same framing**: paper face, cut, real face. That match is the whole trick.
- Three ways into the photo: the corner print grows to full screen in about 6 frames, a hard cut, or a leaning white line that wipes across in 6 frames.
- Pulled apart: every piece moves out from the middle and keeps drifting, the camera steps back, 0.6 to 2 seconds. Then all of it is back within 4 frames.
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

## Make one
1. **Song first.** `art.py song song.mp3`. Choose the drop. A person's choice beats the tool's.
2. **Photo.** Crop to 9:16, at least 800 pixels wide after the crop. Bright, colourful, whole outfit. Black clothes on a dark stage give nothing to fold.
3. **Paper version, in close-ups.** One picture of the whole photo comes out small and still looks like a photo. Cut the photo into overlapping tiles instead (head, each hand, chest, arms, legs, feet) and have the image model redraw each at about one megapixel. What worked: "Turn this into a low-poly origami sculpture. Every surface becomes flat triangular facets of folded coloured card, each facet one plain flat colour with its own light or shade, sharp straight creases, thin pale cut edges, fine paper grain. No cloth texture, no skin texture, nothing smooth or rounded. Keep exactly the same layout, framing, pose, shapes and colours", then one line on what is in the tile. Two or three seeds each. Clothes that still look like cloth: feed the model a paper version of the whole figure instead of the photo. Count the fingers in every result. Do the empty background the same way: sky, left, right, floor.
   - **Lay each tile on the photo and nudge its outlines onto the photo's** (optical flow on edges, heavily smoothed). Then a cut from paper to photo doesn't jump.
   - **Bring colours back to the photo, part by part:** skin, cloth and black each on their own. The model lightens dark skin nearly every time, so measure it against the photo; don't trust your eye.
   - Give the figure a contact shadow on the paper ground, as its own part marked `"shadow"`. Baked into the ground, it stays behind as a smudge when the pieces fly apart.
   - Anything that lands on top later (bracelet, rings, hair) needs clean skin or cloth painted under it, or a hole shows until it arrives.
   - Code alone can't do this look: triangles drawn over a photo look like a filter.
4. **Cut it into 15 to 40 pieces** by drawing shapes round real folds and seams. Write them in `kit.json`; the fields are explained at the top of `studio/build.py`.
5. `art.py build kit/` checks the kit. Look at the sheet: pink means a hole, and the pulled-apart view shows every bad edge.
6. `art.py build kit/ song.mp3 out.mp4 --drop 56.1`. The timing is saved as `kit/plan.json`. Change it by hand where you want something better, then run it again.
7. Check it like any other clip, `guides/VIDEOS.md`.

## Rules here
- **The one exception to "never redraw the person":** the paper figure is a redrawn person. It is only allowed because it is plainly paper and the real photo is on screen beside it. Never lighten skin, never invent a bare face from under glasses or a hand, and get the person's okay before it is posted.
- Say that AI made the paper version when it is posted.
- Logos and badges on clothes are other people's. Leave them as they are in the photo or leave them off; never let the model invent one.
- To learn a new format from someone else's clip: `art.py study video.mp4`. It gives shots, moves and sync next to what chance would score. Their files never go into this repository.
