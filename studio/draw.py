"""Talks to the image model server in model/, over the API in guides/MODEL.md. If it is down you get an error, never a dummy picture."""
import base64
import io
import os
from dataclasses import dataclass, field

import httpx
from PIL import Image

URL = os.environ.get("ART_MODEL_URL") or "http://127.0.0.1:8500"


class EngineError(RuntimeError):
    """Message is shown to the user."""


@dataclass
class Request:
    prompt: str
    negative: str
    width: int
    height: int
    seed: int
    references: list[bytes] = field(default_factory=list)
    style: str = "doodle"    # doodle, poster or none. Only sent to servers that know styles.


@dataclass
class EditRequest:
    instruction: str
    source: bytes            # PNG
    mask: bytes | None       # PNG, white may change
    strength: float
    negative: str
    seed: int
    references: list[bytes] = field(default_factory=list)
    style: str = "doodle"


@dataclass
class Result:
    png: bytes
    model: str
    placeholder: bool
    seed: int


class HttpEngine:
    def __init__(self, url: str, timeout: float = 1800):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _client(self, timeout):
        # trust_env=False: a system proxy must not intercept calls to this laptop
        return httpx.Client(timeout=timeout, trust_env=False)

    def health(self):
        try:
            with self._client(3) as c:
                r = c.get(self.url + "/health")
                r.raise_for_status()
                data = r.json()
            return {"status": data["status"], "model": str(data["model"]),
                    "tasks": [str(t) for t in data.get("tasks") or ["generate"]],
                    "styles": [str(t) for t in data.get("styles") or []],
                    "uses_references": bool(data.get("uses_references", False)),
                    "max_prompt_tokens": data.get("max_prompt_tokens"),
                    "placeholder": bool(data.get("placeholder", False))}
        except httpx.HTTPError as e:
            raise EngineError(f"The image model isn't answering at {self.url}. Start it, then try again.") from e
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise EngineError(f"Something answers at {self.url}, but it isn't the image model.") from e

    def generate(self, req: Request) -> Result:
        return self._draw("generate", {
            "prompt": req.prompt, "negative_prompt": req.negative, "width": req.width, "height": req.height,
            "seed": req.seed, "reference_images": [_b64(b) for b in req.references]}, req.seed, req.style)

    def edit(self, req: EditRequest) -> Result:
        return self._draw("edit", {
            "instruction": req.instruction, "source_image": _b64(req.source), "mask_image": _b64(req.mask) if req.mask else None,
            "strength": req.strength, "negative_prompt": req.negative, "seed": req.seed,
            "reference_images": [_b64(b) for b in req.references]}, req.seed, req.style)

    def _draw(self, task: str, body: dict, seed: int, style: str) -> Result:
        info = self.health()
        if info["status"] != "ready":
            raise EngineError("The image model is still loading. Try again in a minute.")
        if style in info["styles"]:
            body["style"] = style
        if task not in info["tasks"]:
            raise EngineError("The connected model can't change existing pictures yet, only draw new ones.")
        try:
            with self._client(httpx.Timeout(self.timeout, connect=5)) as c:
                r = c.post(f"{self.url}/{task}", json=body)
        except httpx.TimeoutException as e:
            raise EngineError("The image model took longer than 30 minutes, so this image was given up.") from e
        except httpx.HTTPError as e:
            raise EngineError("The image model stopped while drawing. Check its window for the reason.") from e
        try:
            data = r.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if r.status_code >= 400:
            raise EngineError(str(data.get("error") or f"The image model failed (error {r.status_code}).")[:500])
        try:
            im = Image.open(io.BytesIO(base64.b64decode(data["image_base64"])))
            im.load()
            out = io.BytesIO()
            im.convert("RGB").save(out, "PNG")
        except Exception as e:
            raise EngineError("The image model answered, but not with a readable image.") from e
        return Result(out.getvalue(), str(data.get("model") or info["model"]), info["placeholder"],
                      int(data.get("seed") or seed))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()
