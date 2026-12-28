"""The fixed test for every training round: same requests, same seeds, nothing picked or redone.

python rounds.py <lora-folder> <round-name> [strength] [doodle|poster]     writes samples/rounds/<round-name>/ and a sheet
"""
import base64
import io
import sys
import time
from pathlib import Path

from PIL import Image

import model

TESTS = {
    "1-rapper": "marker, Indian rapper with a shaved head and gold teeth, laughing, fur coat, stacked chains, one hand grabbing at the viewer, bright blue cloudy sky photo background",
    "2-girl": "marker, Indian girl with two long braids and big sunglasses, blowing a pink bubblegum, oversized football jersey, neon pink and blue Mumbai street photo background at night",
    "3-tiger": "marker, tiger in a tracksuit sitting on a throne made of speakers, gold chains, one paw on its chin, deep red smoky background",
    "4-car": "marker, old yellow and black Indian taxi jumping over a broken bridge, seen from below, dust and banknotes flying, purple sunset sky photo background",
    "5-duo": "marker, two Indian brothers back to back, one in a balaclava, one with dreadlocks, patched jackets, crossed arms, plain tan paper background",
    "6-digital": "digital, Indian boxer with a swollen eye grinning, red gloves up, flat orange background with halftone dots",
    "7-drive": "digital, couple driving a red convertible through a city at night, seen from the side, big moon, purple skyline",
    "8-object": "marker, boombox with a face and gold teeth, cables like arms holding a microphone, plain white background",
}

POSTERS = {
    "1-torn": "poster, Indian rapper in a denim jacket looking down at the camera, face split by a torn paper strip, black and white halftone photo, bright orange showing underneath, huge title",
    "2-glass": "poster, Indian woman singer with a nose ring seen through cracked glass, shards flying, hard red light, black background, huge title across the middle",
    "3-rain": "poster, man in a long coat on a wet Mumbai street at night seen from behind, taxi lights blurred by rain on a window, deep green and amber, small title at the bottom",
    "4-crowd": "poster, singer standing on a speaker above a huge crowd with hands up, seen from below, smoke and stage light, purple and black, huge white title behind the singer",
    "5-object": "poster, old harmonium burning on an empty road, no people, desert at dusk, long shadows, wide empty sky, small title",
    "6-collage": "poster, Indian drummer in the middle of a cut-out photo collage, tower blocks, power lines and birds, folded paper creases, yellow and teal, huge painted title",
    "7-duo": "poster, two Indian brothers in varsity jackets back to back, plain tan studio background, huge title behind their heads",
    "8-minimal": "poster, single white sneaker hanging from a power line, clear pale blue sky, lots of empty space, tiny text",
}


def main():
    lora, name, style = Path(sys.argv[1]), sys.argv[2], (sys.argv[4:] or ["doodle"])[0]
    strength = float(sys.argv[3]) if len(sys.argv) > 3 else model.STYLES[style][1]
    model.STYLES[style] = (lora, strength, *model.STYLES[style][2:])
    tests, size = (POSTERS, (896, 1120)) if style == "poster" else (TESTS, (1024, 1024))
    height = 700 * size[1] // size[0]
    out = Path(__file__).parent / "samples" / "rounds" / name
    out.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (4 * 700, 2 * height))
    for i, (key, prompt) in enumerate(tests.items()):
        start = time.time()
        png = base64.b64decode(model.draw(prompt, size, 100 + i, [], style, False))
        (out / f"{key}.png").write_bytes(png)
        sheet.paste(Image.open(io.BytesIO(png)).resize((700, height)), (i % 4 * 700, i // 4 * height))
        print(key, f"{time.time() - start:.0f}s", flush=True)
    sheet.save(out.parent / f"{name}.jpg", quality=92)


if __name__ == "__main__":
    main()
