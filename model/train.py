"""Train one style LoRA on one folder of pictures. Each picture may have a caption in a .txt with the same name.

python train.py --probe        # no images needed: measures GPU memory and speed
python train.py --images sets/doodle --name doodle

Run the same command again after a stop and it carries on from the last pause point.
"""
import argparse
import ctypes
import gc
import os
import random
import time
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from diffusers.training_utils import cast_training_params
from peft import LoraConfig, prepare_model_for_kbit_training
from peft.utils import get_peft_model_state_dict
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor

import doodle

TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"] + [
    f"single_transformer_blocks.{i}.attn.to_out" for i in range(24)
]

SHIFT = 3.0  # favour noisy steps, where body shape is decided. Generating at 1024 px shifts by about the same.


def find_images(folder):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})


def caption_for(path):
    txt = path.with_suffix(".txt")
    return doodle.TRIGGER + (txt.read_text("utf-8").strip() if txt.exists() else "")


def open_image(path, area):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    return ImageOps.fit(img, doodle.fit_size(*img.size, area), Image.LANCZOS)


@torch.no_grad()
def encode_images(vae, images):
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    out = []
    for img in images:
        pixels = (to_tensor(img)[None] * 2 - 1).to(vae.device, vae.dtype)
        latents = Flux2KleinPipeline._patchify_latents(vae.encode(pixels).latent_dist.mode())
        out.append(((latents - mean) / std).float().cpu())
    return out


@torch.no_grad()
def encode_captions(text_parts, captions):
    embeds = Flux2KleinPipeline._get_qwen3_prompt_embeds(prompt=captions[:1], **text_parts)
    out = [embeds.cpu()]
    for caption in captions[1:]:
        out.append(Flux2KleinPipeline._get_qwen3_prompt_embeds(prompt=[caption], **text_parts).cpu())
    return out


def save(transformer, folder):
    Flux2KleinPipeline.save_lora_weights(folder, transformer_lora_layers=get_peft_model_state_dict(transformer))
    print("saved", folder, flush=True)


def battery_low(limit=20):
    """True when Windows reports the laptop unplugged and at or under limit percent."""
    if not hasattr(ctypes, "windll"):
        return False
    status = (ctypes.c_ubyte * 12)()  # plugged in, flags, percent (255 = unknown), ...
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(status)) and status[0] == 0 and status[2] <= limit


def save_pause(path, step, names, params, opt):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"step": step, "params": dict(zip(names, params)), "opt": opt.state_dict()}, tmp)
    os.replace(tmp, path)  # a stop halfway through saving keeps the previous pause point


def load_pause(path, names, params, opt):
    state = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, p in zip(names, params, strict=True):
            p.copy_(state["params"][name])
    opt.load_state_dict(state["opt"])
    return state["step"]


def fit(transformer, latents, embeds, steps, out=None, rank=16, lr=1e-4, save_every=250, pause_every=50, rest=0.0):
    device = transformer.device
    transformer = prepare_model_for_kbit_training(transformer, use_gradient_checkpointing=False)
    transformer.requires_grad_(False)
    transformer.add_adapter(
        LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=TARGETS)
    )
    cast_training_params(transformer, dtype=torch.float32)
    transformer.enable_gradient_checkpointing()
    transformer.train()
    names, params = zip(*((n, p) for n, p in transformer.named_parameters() if p.requires_grad))
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    pause = out and out / "pause.pt"
    done = load_pause(pause, names, params, opt) if pause and pause.exists() else 0
    if done:
        print(f"resuming after step {done}", flush=True)
    losses, order, start = [], [], time.time()
    for step in range(done + 1, steps + 1):
        order = order or random.sample(range(len(latents)), len(latents))
        i = order.pop()
        x, emb = latents[i].to(device), embeds[i].to(device)
        noise = torch.randn_like(x)
        sigma = torch.sigmoid(torch.randn(1, device=device))  # flow matching, logit-normal timesteps
        sigma = SHIFT * sigma / (1 + (SHIFT - 1) * sigma)
        noisy = (1 - sigma) * x + sigma * noise
        with torch.autocast(device.type, torch.bfloat16):
            pred = transformer(
                hidden_states=Flux2KleinPipeline._pack_latents(noisy),
                timestep=sigma,
                guidance=None,
                encoder_hidden_states=emb,
                txt_ids=Flux2KleinPipeline._prepare_text_ids(emb).to(device),
                img_ids=Flux2KleinPipeline._prepare_latent_ids(x).to(device),
                return_dict=False,
            )[0]
        target = Flux2KleinPipeline._pack_latents(noise - x)
        loss = torch.nn.functional.mse_loss(pred.float(), target.float())
        if not torch.isfinite(loss):
            raise SystemExit(f"Loss became {loss.item()} at step {step}. Stopped; earlier saves are fine.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())  # waits for the card to finish, so the rest below is real idle time
        time.sleep(rest)
        if step % 25 == 0 or step == steps:
            recent = losses[-25:]
            print(f"step {step}/{steps}  loss {sum(recent) / len(recent):.4f}  "
                  f"{(time.time() - start) / (step - done):.1f}s/step", flush=True)
        if out and (step % save_every == 0 or step == steps):
            save(transformer, out / f"step-{step:05d}")
        if pause and (step % pause_every == 0 or step == steps):
            save_pause(pause, step, names, params, opt)
            if battery_low():
                print(f"battery low, waiting for the charger after step {step}", flush=True)
                while battery_low():
                    time.sleep(10)
                print("charger is back, carrying on", flush=True)
    return losses


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--size", type=int, default=768, help="lower this to 512 if the GPU runs out of memory")
    ap.add_argument("--name", default=time.strftime("doodle-%Y%m%d-%H%M"))
    ap.add_argument("--images", type=Path, default=Path(__file__).parent / "sets" / "doodle")
    ap.add_argument("--rest", type=float, default=0.0, help="seconds to idle after each step, to run cooler")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()

    paths = [] if args.probe else find_images(args.images)
    if not args.probe and not paths:
        raise SystemExit(f"No images in {args.images}")
    captions = [caption_for(p) for p in paths] or [doodle.TRIGGER]
    print(f"{len(paths)} images, {sum(p.with_suffix('.txt').exists() for p in paths)} with captions")

    # One model on the GPU at a time: together they do not fit in 6 GB.
    text = doodle.load_text_parts()
    embeds = encode_captions(text, captions)
    del text
    free()
    if args.probe:
        side = args.size // 16
        latents = [torch.randn(1, 128, side, side)]
    else:
        vae = doodle.load_vae().to("cuda")
        latents = encode_images(vae, (open_image(p, args.size**2) for p in paths))
        del vae
        free()
    print(f"text and image encoding peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    torch.cuda.reset_peak_memory_stats()
    fit(doodle.load_transformer(doodle.BASE).to("cuda"), latents, embeds,
        10 if args.probe else args.steps, None if args.probe else doodle.LORAS / args.name, rest=args.rest)
    print(f"training peak: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB allocated, "
          f"{torch.cuda.max_memory_reserved() / 1e9:.2f} GB reserved")


if __name__ == "__main__":
    main()
