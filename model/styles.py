"""Which trained styles this machine has. The style files are private, so they are not in the repository.

styles.json (next to this file, ignored by git) names them. Copy styles.example.json to start.
"""
import json
from pathlib import Path

FILE = Path(__file__).parent / "styles.json"
_config = json.loads(FILE.read_text("utf-8")) if FILE.exists() else {}
TRIGGER = _config.get("trigger", "house style artwork. ")  # put in front of every prompt, exactly as in training


def load():
    """name: (folder, strength, word a prompt must start with). A style whose file is missing is left out."""
    out = {}
    for name, s in _config.get("styles", {}).items():
        folder = (FILE.parent / Path(s["folder"]).expanduser()).resolve()
        if (folder / "pytorch_lora_weights.safetensors").exists():
            out[name] = (folder, float(s["strength"]), s["starts_with"])
    return out
