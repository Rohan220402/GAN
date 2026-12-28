# Titles

## Place
There is no standard position. Decide for each poster from subject, pose and mood, and write the reason in one sentence: top, bottom, side, beside the head, behind, in front, or as a thing in the scene.

- Plan the title's space **before** placing the photo. If the person fills the frame, move or shrink them, or extend the scene.
- Keep the face clear.
- Size order: face, title, artist's name. Title under about a fifth of the height. The name is readable on a phone and doesn't have to sit with the title.
- No dead pocket beside or under a title, no big gap to the subject.
- Everything else is small, quiet and at the margins.

## Letters
- The type fits the three mood words with the photo hidden. Slow and expensive: strong thick and thin, tall or slanted. Hard and loud: heavy, very wide or very narrow. Loose: drawn, uneven.
- Look at the artist's own covers first. If they are quiet, be quiet.
- Skip the genre's first idea. Neon script for night-time R&B is everyone's first idea.
- One family per poster, two at most.
- **Never stretch a font to fill a space.** Use two lines, a naturally narrow or wide font, or a smaller size.
- **A typed font with a gradient isn't a title.** Main titles get work on the shapes (cut a stroke, draw a new one, join two letters, lock words at different sizes) and a material that comes from the scene: paint, metal, paper, a sign.
- Glowing outlines and thick 3D blocks look like a free font or a film poster.
- Keep the surface clean. No sandy grain, curls or drops without a reason.
- A person who stands in for a letter hides the word. Paint the letter too.
- Don't reuse the last artist's title object.

## Drawing your own
`studio/strokes.py` draws letters from strokes, each a list of `(x, y, width)`:

```python
from studio import strokes
name = [[(0, 0, 40), (10, 300, 44)], [(0, 0, 38), (160, 60, 42), (5, 150, 30)]]   # a P, in two strokes
page = strokes.spray(page, strokes.move(name, x=500, y=900, size=1.4), light=folds, drips=[(640, 1320, 120, 12)])
```

Uneven heights, one stroke that runs off as a tail. Paint goes on the surface first, then the folds, shadows and tears, so the scene touches the letters. Hard middle, soft grainy skirt, few drips. This suits street music. It isn't a default.

## Hindi and Marathi
`studio/lettering.py` shapes Devanagari properly, so joined letters and matras are right. Image models can't spell it: never let one write text.

- Use it only when it suits the artist. Usually English words written by sound, not translated.
- Check every matra against a source, then read the finished page letter by letter.

## Test
Read it at 160 px wide. Cover the face: does the lettering alone say the right world?
