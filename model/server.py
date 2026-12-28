"""Local image API on http://127.0.0.1:8500. python server.py

The model starts on the first request and is ended again after IDLE_SECONDS without one.
"""
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import styles

MAX_REFS = 4
IDLE_SECONDS = 180
Style = Literal["doodle", "poster", "none"]  # none: the plain model, which keeps photos real
worker = None
used = 0.0
lock = threading.Lock()


def work(*args):
    import model  # only the worker process pays for torch

    try:
        return model.draw(*args)
    except model.Problem as e:
        return e.args  # (status, sentence)


def ask(*args):
    global worker, used
    style = args[4]
    if style != "none" and style not in installed():
        raise HTTPException(422, f"The {style} style isn't installed here. Add it to model/styles.json, or use style none.")
    with lock:
        worker = worker or ProcessPoolExecutor(1)
        try:
            result = worker.submit(work, *args).result()
        except BrokenProcessPool:
            worker = None
            raise HTTPException(500, "The image model stopped in the middle of the picture. Try again.")
        finally:
            used = time.monotonic()
    if isinstance(result, tuple):
        raise HTTPException(*result)
    return result


def stop_if_idle():
    global worker
    with lock:
        if worker and time.monotonic() - used >= IDLE_SECONDS:
            worker.shutdown()
            worker = None


def watch():
    while True:
        time.sleep(15)
        stop_if_idle()


def installed():
    return list(styles.load())


app = FastAPI()


@app.exception_handler(HTTPException)
async def http_error(_, e):
    return JSONResponse({"error": e.detail}, e.status_code)


@app.exception_handler(RequestValidationError)
async def bad_input(_, e):
    first = e.errors()[0]
    return JSONResponse({"error": f"{first['loc'][-1]}: {first['msg']}"}, 422)


@app.exception_handler(Exception)
async def crashed(_, e):
    return JSONResponse({"error": f"The image model failed: {e}"}, 500)


class Job(BaseModel):
    style: Style = "doodle"
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = ""  # accepted but unused: the 4-step model has no negative prompt
    width: int = Field(1024, ge=256, le=4096)
    height: int = Field(1024, ge=256, le=4096)
    seed: int = Field(0, ge=0, lt=2**63)
    reference_images: list[str] = Field([], max_length=MAX_REFS)


class Edit(BaseModel):
    style: Style = "doodle"
    instruction: str = Field(min_length=1, max_length=4000)
    source_image: str
    mask_image: str | None = None  # unused: the caller pastes the original back outside the mask
    strength: float = Field(0.6, ge=0.1, le=1)  # unused: this model has no such control
    negative_prompt: str = ""  # unused, as in Job
    seed: int = Field(0, ge=0, lt=2**63)
    reference_images: list[str] = Field([], max_length=MAX_REFS - 1)


@app.get("/health")
def health():
    return {
        "status": "ready",  # also while the model is not started: the next request starts it, in about 2 minutes
        "model": "flux2-klein-4b" + (", with styles: " + ", ".join(installed()) if installed() else ", no trained styles"),
        "tasks": ["generate", "edit"],
        "styles": [*installed(), "none"],
        "uses_references": True,
        "max_prompt_tokens": 480,  # 512 minus trigger word and chat template
        "placeholder": False,
    }


def answer(image, job):
    return {"image_base64": image, "seed": job.seed, "model": f"klein-4b-{job.style}"}


@app.post("/generate")
def generate(job: Job):
    size = (job.width, job.height)
    return answer(ask(job.prompt, size, job.seed, job.reference_images, job.style, job.style != "none"), job)


@app.post("/edit")
def edit(job: Edit):
    # Corners stay as they are here: a label in the original picture may be real.
    return answer(ask(job.instruction, None, job.seed, [job.source_image, *job.reference_images], job.style, False), job)


if __name__ == "__main__":
    threading.Thread(target=watch, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=8500)
