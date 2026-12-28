"""Runs training and the API end to end on a tiny random model, on the CPU. python test_model.py"""
import base64
import io
import tempfile
from concurrent.futures import Future
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from fastapi.testclient import TestClient
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3Config, Qwen3ForCausalLM

import doodle
import model
import server
import train


def tiny():
    torch.manual_seed(0)
    transformer = Flux2Transformer2DModel(
        patch_size=1, in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=48, timestep_guidance_channels=256,
        axes_dims_rope=[4, 4, 4, 4], guidance_embeds=False)
    text_encoder = Qwen3ForCausalLM(Qwen3Config(
        intermediate_size=16, hidden_size=16, num_hidden_layers=28, num_attention_heads=2,
        num_key_value_heads=2, vocab_size=151936, max_position_embeddings=512))
    vae = AutoencoderKLFlux2(
        sample_size=32, in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",), block_out_channels=(4,), layers_per_block=1, latent_channels=1,
        norm_num_groups=1, use_quant_conv=False, use_post_quant_conv=False)
    tokenizer = Qwen2TokenizerFast.from_pretrained("hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration")
    return transformer, text_encoder, vae, tokenizer


w, h = doodle.fit_size(3000, 1500, 1024 * 1024)
assert w % 16 == h % 16 == 0 and w * h <= 1024 * 1024 and abs(w / h - 2) < 0.05
assert doodle.fit_size(512, 512, 1024 * 1024) == (512, 512)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    Image.new("RGBA", (80, 48), (255, 0, 0, 0)).save(tmp / "a.png")
    Image.new("RGB", (64, 64), "blue").save(tmp / "b.JPG")
    (tmp / "a.txt").write_text("a cat", "utf-8")
    paths = train.find_images(tmp)
    assert len(paths) == 2 and train.caption_for(paths[0]).endswith("a cat")
    assert train.open_image(paths[0], 32 * 32).getpixel((0, 0)) == (255, 255, 255)  # transparency becomes white

    transformer, text_encoder, vae, tokenizer = tiny()
    embeds = train.encode_captions(dict(text_encoder=text_encoder, tokenizer=tokenizer), ["a cat", "b"])
    latents = train.encode_images(vae, [train.open_image(p, 32 * 32) for p in paths])
    before = {n: p.clone() for n, p in transformer.named_parameters()}
    losses = train.fit(transformer, latents, embeds, 40, tmp / "run", lr=1e-2, save_every=20)
    assert sum(losses[-15:]) < sum(losses[:15]), losses
    after = dict(transformer.named_parameters())

    # Stopping at step 20 and running again must carry on, not start over.
    def rerun(steps):
        model, *_ = tiny()
        ran = train.fit(model, latents, embeds, steps, tmp / "paused", lr=1e-2, save_every=20, pause_every=10)
        return len(ran), {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}

    ran, first = rerun(20)
    again, same = rerun(20)
    assert (ran, again) == (20, 0) and all(torch.equal(first[n], same[n]) for n in first)
    assert rerun(30)[0] == 10
    assert torch.load(tmp / "paused" / "pause.pt", weights_only=True)["opt"]["state"][0]["step"] == 30
    assert all(torch.equal(p, after.get(n, after.get(n.replace(".weight", ".base_layer.weight"), p)))
               for n, p in before.items()), "base weights must stay frozen"

    class SameProcess:  # so the test can swap in the tiny model
        def submit(self, fn, *args):
            done = Future()
            done.set_result(fn(*args))
            return done

        def shutdown(self):
            model.pipe = None

    def broken():
        raise RuntimeError("no model files")

    model.STYLES = {"doodle": (None, 1.2, "marker, "), "poster": (None, 1.0, "poster, ")}
    server.installed = lambda: list(model.STYLES)
    server.ProcessPoolExecutor = lambda _: SameProcess()
    client = TestClient(server.app)
    model.load = broken
    assert client.get("/health").json()["status"] == "ready"
    r = client.post("/generate", json={"prompt": "x"})
    assert r.status_code == 503 and "no model files" in r.json()["error"]

    fresh, *_ = tiny()
    pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler(), vae=vae, text_encoder=text_encoder,
                              tokenizer=tokenizer, transformer=fresh, is_distilled=True)
    pipe.load_lora_weights(str(tmp / "run" / "step-00020"), adapter_name="poster")
    pipe.load_lora_weights(str(tmp / "run" / "step-00040"), adapter_name="doodle")
    model.load = lambda: pipe
    model.MAX_AREA = model.REF_AREA = 192 * 96
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "green").save(buf, "PNG")
    ref = base64.b64encode(buf.getvalue()).decode()

    def draw(**extra):
        r = client.post("/generate", json={"prompt": "a singer", "width": 512, "height": 256, "seed": 7, **extra})
        assert r.status_code == 200, r.text
        return r.json()["image_base64"]

    plain = draw()
    assert plain == draw(), "same seed must give the same image"
    size = Image.open(io.BytesIO(base64.b64decode(plain))).size
    assert size[0] > size[1]
    assert draw(reference_images=[ref]) != plain, "references must change the image"
    r = client.post("/edit", json={"instruction": "make it red", "source_image": ref, "mask_image": None, "seed": 7})
    assert r.status_code == 200 and set(r.json()) == {"image_base64", "seed", "model"}, r.text
    assert client.post("/edit", json={"instruction": "x", "source_image": "!!"}).status_code == 400
    assert "edit" in client.get("/health").json()["tasks"]
    assert len({plain, draw(style="poster"), draw(style="none")}) == 3, "each style must change the image"
    assert client.post("/generate", json={"prompt": "x", "style": "oil"}).status_code == 422
    trained = {n: p for n, p in transformer.named_parameters() if "lora_" in n}
    loaded = {n: p for n, p in pipe.transformer.named_parameters() if "lora_" in n and ".doodle." in n}
    assert len(trained) == len(loaded) == 12
    for (n, a), (m, b) in zip(sorted(trained.items()), sorted(loaded.items())):
        assert torch.allclose(a.float(), b.float(), atol=1e-4), f"{n} was lost between saving and loading"
    assert "error" in client.post("/generate", json={"prompt": "x", "reference_images": ["!!"]}).json()
    assert "error" in client.post("/generate", json={"prompt": ""}).json()
    server.stop_if_idle()
    assert server.worker, "must keep running right after use"
    server.IDLE_SECONDS = 0
    server.stop_if_idle()
    assert server.worker is None and model.pipe is None
    assert draw() == plain, "must load again by itself"
print("ok")
