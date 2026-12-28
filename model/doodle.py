"""Shared paths and model loading. The big files live in ~/gan-model, or in the folder named by ART_MODEL_HOME."""
import os
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, BitsAndBytesConfig, Flux2KleinPipeline, Flux2Transformer2DModel
from transformers import BitsAndBytesConfig as TextBnb
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

import styles

HOME = Path(os.environ.get("ART_MODEL_HOME") or Path.home() / "gan-model")
BASE = HOME / "klein-base-4b"  # undistilled: used for training
FAST = HOME / "klein-4b"  # distilled, 4 steps: used for generating
LORAS = HOME / "loras"
TRIGGER = styles.TRIGGER  # must be identical in training and generation

NF4 = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)


def load_text_parts():
    return dict(
        tokenizer=Qwen2TokenizerFast.from_pretrained(BASE / "tokenizer"),
        text_encoder=Qwen3ForCausalLM.from_pretrained(
            BASE / "text_encoder", quantization_config=TextBnb(**NF4), device_map={"": 0}
        ),
    )


def load_vae():
    return AutoencoderKLFlux2.from_pretrained(BASE / "vae", torch_dtype=torch.bfloat16)


def load_transformer(root):
    return Flux2Transformer2DModel.from_pretrained(
        root / "transformer", quantization_config=BitsAndBytesConfig(**NF4), torch_dtype=torch.bfloat16
    )


def fit_size(width, height, max_area, multiple=16):
    """Shrink to max_area if needed, keep the aspect ratio, snap to what the model accepts."""
    scale = min(1.0, (max_area / (width * height)) ** 0.5)
    return tuple(max(multiple, int(side * scale) // multiple * multiple) for side in (width, height))
