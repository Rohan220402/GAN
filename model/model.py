"""Loads the image model and draws. Runs in its own process, because only ending a process gives all its memory back."""
import base64
import io

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline
from PIL import Image, ImageDraw, ImageFilter, ImageOps

import doodle
import styles

MAX_AREA = 1024 * 1024
REF_AREA = 768 * 768  # references cost memory like output pixels do
STYLES = styles.load()
CLEAN = "Remove the small signature, logo and label in the bottom corners. Keep everything else exactly the same."
pipe = None


class Problem(Exception):
    """An HTTP status and a sentence a person can read."""


def load():
    pipe = Flux2KleinPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(doodle.FAST / "scheduler"),
        transformer=doodle.load_transformer(doodle.FAST),
        vae=doodle.load_vae(),
        is_distilled=True,
        **doodle.load_text_parts(),
    )
    for name, (folder, *_) in STYLES.items():
        pipe.load_lora_weights(str(folder), adapter_name=name)
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    return pipe


def decode(b64):
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(base64.b64decode(b64, validate=True)))).convert("RGB")
    except Exception:
        raise Problem(400, "One of the pictures could not be read as an image.")
    size = doodle.fit_size(*img.size, REF_AREA)
    if min(size) < 64:  # the model refuses anything smaller
        raise Problem(400, "One of the pictures is too small or too narrow to use.")
    return ImageOps.fit(img, size, Image.LANCZOS)


def run(pipe, prompt, pictures, size, seed, style):
    if style in STYLES:
        pipe.set_adapters(style, STYLES[style][1])
        prompt = doodle.TRIGGER + prompt
    elif STYLES:
        pipe.set_adapters(list(STYLES), [0.0] * len(STYLES))
    return pipe(prompt=prompt, image=pictures or None, width=size[0], height=size[1], num_inference_steps=4,
                guidance_scale=1.0, generator=torch.Generator("cpu").manual_seed(seed)).images[0]


def clean_corners(pipe, image, seed):
    """The styles like to add fake signatures and advisory labels, always in the bottom corners."""
    small = image.resize(doodle.fit_size(*image.size, REF_AREA), Image.LANCZOS)
    fixed = run(pipe, CLEAN, [small], image.size, seed, "none")
    w, h = image.size
    mask = Image.new("L", image.size, 0)
    for x0, x1 in ((0, 0.24 * w), (0.76 * w, w)):
        ImageDraw.Draw(mask).rectangle((x0, 0.87 * h, x1, h), fill=255)
    return Image.composite(fixed, image, mask.filter(ImageFilter.GaussianBlur(w / 80)))


def draw(prompt, size, seed, pictures, style, clean):
    global pipe
    pictures = [decode(p) for p in pictures]
    size = doodle.fit_size(*(size or pictures[0].size), MAX_AREA)
    if clean and not prompt.lower().startswith(("marker", "digital", "poster", "redraw")):
        prompt = STYLES[style][2] + prompt
    if pipe is None:
        try:
            pipe = load()
        except Exception as e:
            raise Problem(503, f"The image model could not load: {e}")
    try:
        image = run(pipe, prompt, pictures, size, seed, style)
        if clean:
            image = clean_corners(pipe, image, seed)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise Problem(507, f"The graphics card ran out of memory at {size[0]}x{size[1]} with "
                           f"{len(pictures)} pictures given. Use a smaller size or fewer photos.")
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()
