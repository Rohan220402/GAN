# The image model

**What it is:** FLUX.2 klein 4B by Black Forest Labs (Apache 2.0), run on your own graphics card, plus code to train your own styles on top. Nothing goes to an outside service.

**What it is for:** scenes, backgrounds, smoke, texture, and drawn characters. **Not for real people in posters.** It redraws the whole picture, so a face shifts. Use the real photo, or paste the real person back on top.

**What isn't in this repository:** our trained styles and the pictures they were trained on. Without them only `none`, the plain model, works. `doodle` and `poster` answer with an error until you add style files.

| | Works after cloning | Needs more |
|---|---|---|
| Posters, videos, evaluation | yes | nothing |
| Plain image model, `--style none` | | Windows, an NVIDIA card with 6 GB, about 27 GB of downloads |
| `doodle` and `poster` styles | | the above and trained style files |

## Set up (Windows, NVIDIA)
```powershell
cd model
powershell -ExecutionPolicy Bypass -File setup.ps1
& "$HOME\gan-model\venv\Scripts\python.exe" server.py
```
Set `ART_MODEL_HOME` before setup to keep it somewhere else. The scripts are for Windows. The Python code should run on Linux with the same packages, but that hasn't been tried.

The server answers on `http://127.0.0.1:8500`, on this computer only. The model loads on the first request, which takes a few minutes, and leaves memory after three idle minutes.

## Add a trained style
1. Copy the style's folder, with its `pytorch_lora_weights.safetensors`, onto the machine by hand.
2. Copy `model/styles.example.json` to `model/styles.json` and fill in the folder, strength and the trigger words used in training. Git ignores both files.
3. Restart the server. `art.py check` lists what it found.

## Use
```
python art.py draw "empty night street after rain, one amber lamp, low angle" scene.png --style none
python art.py edit photo.png "make the sky a deep red dusk" out.png --style none
```

- Say only what is in the picture. With a trained style, start with its word (`marker,` or `digital,` for doodle, `poster,` for poster) and leave out style words such as "cartoon": they bring back a generic look.
- Order: who or what, with odd proportions; attitude and angle; loaded details; a loud background.
- `edit` takes an order, not a description.
- Naming something the person doesn't have adds it. "Keep their glasses" gives them glasses.
- Name the country for streets and vehicles, or they come out British or American.
- Never let it write. It can't spell in any script.
- Look at hands, sleeves and signs in every picture. Largest size is about 1024 x 1024.

## Train a style
Use only pictures you have the right to train on. Put them in `model/sets/<name>/` (ignored by git), each with an optional `.txt` caption, and choose your trigger words in `styles.json` first.

```powershell
.\start-training.ps1 -Name my-style -Images sets/my-style -Size 512 -Steps 1000
```
It keeps going when the window closes and resumes after a stop. `pause-training.ps1` stops it, `watch-heat.ps1` watches the card. `rounds.py` draws the same eight requests after every round, so rounds can be compared fairly.

## API
`GET /health` gives `status`, `model`, `tasks`, `styles`, `max_prompt_tokens`.

`POST /generate`: `prompt`, `width`, `height`, `seed`, `style`, and up to 4 `reference_images` (base64). `POST /edit`: `instruction`, `source_image`, `seed`, `style`, and up to 3 `reference_images`. Both answer `{"image_base64", "seed", "model"}`, or `{"error": "a sentence for a person"}` with a 4xx or 5xx status.

`negative_prompt`, `mask_image` and `strength` are accepted and ignored: this model has no such controls. Paste the original back over what must not change.
