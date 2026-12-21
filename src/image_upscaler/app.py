"""The local web app: one page to upload a picture, choose how to upscale it, compare and download."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict
from importlib import resources
from pathlib import PurePath
from typing import Annotated, Any, Awaitable, Callable

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field, ValidationError

from . import fal_esrgan, local_models
from .imaging import CONTENT_TYPES, ImageError, OutputFormat, SvgDetail, finish, read_upload
from .sizing import ENGINES, EngineName, Mode, Plan, PlanError, SizeRequest, plan

# Real-ESRGAN weights offered on fal; the first is the default. Names as fal's endpoint takes them.
FAL_WEIGHTS = {
    "RealESRGAN_x4plus": "General (photos and art) — tested",
    "RealESRGAN_x4plus_anime_6B": "Illustration / anime",
    "RealESRGAN_x2plus": "General, 2x-trained",
}
# What each fal model is good for, shown under the Model dropdown.
FAL_NOTES = {
    "RealESRGAN_x4plus": "General purpose for photos and artwork. Same model as This PC's Real-ESRGAN.",
    "RealESRGAN_x4plus_anime_6B": "For cartoons, anime and flat-colour illustrations: keeps lines clean and colours flat. Not for photos.",
    "RealESRGAN_x2plus": "General model trained for 2x; can look slightly more natural at 2x than the 4x model resized down.",
}
# The image travels to fal inside the request, so its upload limit is lower than this PC's.
FAL_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# Finished results kept in memory for viewing and download; the oldest goes first.
KEEP_RESULTS = 4

FalUpscaler = Callable[[httpx.AsyncClient, str, fal_esrgan.UpscaleRequest], Awaitable[fal_esrgan.Upscaled]]
# (image, model key, progress) -> (PNG, seconds); progress is told about each tile and may raise Cancelled.
LocalUpscaler = Callable[[bytes, str, local_models.Progress], tuple[bytes, float]]


class Job:
    """The local upscale in progress, for the page's progress bar and Cancel button. The GPU runs one job at
    a time, so one Job is enough."""

    def __init__(self) -> None:
        self.running = False
        self.done = 0
        self.total = 0
        self.cancel = threading.Event()

    def start(self, total: int) -> None:
        """A new run of `total` tiles across all its passes; a Cancel left over from before does not apply."""
        self.running, self.done, self.total = True, 0, total
        self.cancel.clear()

    def stop(self) -> None:
        """The run is over, finished or not."""
        self.running = False


class Options(BaseModel):
    """The choices sent by the page with each upscale."""

    engine: EngineName = "local"
    mode: Mode = "scale"
    scale: int = 2
    width_px: int | None = Field(default=None, gt=0)
    height_px: int | None = Field(default=None, gt=0)
    print_width_in: float | None = Field(default=None, gt=0)
    print_height_in: float | None = Field(default=None, gt=0)
    dpi: int = Field(default=300, gt=0, le=2400)
    local_model: str = local_models.DEFAULT_MODEL
    weights: str = fal_esrgan.DEFAULT_WEIGHTS
    face: bool = False
    output_format: OutputFormat = "png"
    svg_detail: SvgDetail = "illustration"

    def size_request(self) -> SizeRequest:
        """The sizing part, for the planner."""
        return SizeRequest(
            mode=self.mode,
            scale=self.scale,
            width_px=self.width_px,
            height_px=self.height_px,
            print_width_in=self.print_width_in,
            print_height_in=self.print_height_in,
            dpi=self.dpi,
        )


class PlanQuery(Options):
    """A plan preview for an image of this size (the page knows it before uploading)."""

    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)


def create_app(
    fal_key: str | None,
    fal_upscaler: FalUpscaler = fal_esrgan.upscale,
    local_upscaler: LocalUpscaler = local_models.upscale_png,
    allowed_hosts: list[str] | None = None,
) -> FastAPI:
    """The app. `fal_key` None turns the fal engine off; the upscalers are swapped in tests. Only requests
    addressed to this machine are served."""
    app = FastAPI(title="Image Upscaler", docs_url=None, redoc_url=None, openapi_url=None)
    # A web page elsewhere can't use this app through DNS tricks: only requests addressed to this machine pass.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts or ["127.0.0.1", "localhost"])
    results: OrderedDict[str, tuple[bytes, str, str]] = OrderedDict()
    job = app.state.job = Job()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        """The single page."""
        return resources.files("image_upscaler").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        """What the page offers for each engine, and whether each is ready."""
        return {
            "default_engine": "local",
            "engines": {
                "local": {
                    "label": f"This PC ({local_models.gpu_name() or 'CPU — slow'})",
                    "available": any(local_models.is_installed(m) for m in local_models.MODELS.values()),
                    "models": [
                        {"key": m.key, "label": m.label, "note": m.note, "installed": local_models.is_installed(m)}
                        for m in local_models.MODELS.values()
                    ],
                    "default_model": local_models.DEFAULT_MODEL,
                    "scales": list(ENGINES["local"].scale_choices),
                },
                "fal": {
                    "label": "fal.ai (cloud, paid)",
                    "available": fal_key is not None,
                    "reason": None if fal_key else "No fal key was read from 1Password at start-up.",
                    "models": [
                        {"key": k, "label": v, "note": FAL_NOTES[k], "installed": True} for k, v in FAL_WEIGHTS.items()
                    ],
                    "default_model": fal_esrgan.DEFAULT_WEIGHTS,
                    "scales": list(ENGINES["fal"].scale_choices),
                    "usd_per_second": fal_esrgan.USD_PER_SECOND,
                },
            },
        }

    @app.post("/api/plan")
    def preview(query: PlanQuery) -> dict[str, Any]:
        """The output a set of options would make for an image of this size, without running a model."""
        try:
            return asdict(plan(query.image_width, query.image_height, query.size_request(), ENGINES[query.engine]))
        except PlanError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.post("/api/upscale")
    async def run(file: Annotated[UploadFile, File()], options: Annotated[str, Form()]) -> dict[str, Any]:
        """Upscale the uploaded picture with the chosen options; the result is kept for viewing/download."""
        opts = _parse_options(options)
        raw = await file.read()
        try:
            source = read_upload(raw)
            the_plan = plan(source.width, source.height, opts.size_request(), ENGINES[opts.engine])
        except (ImageError, PlanError) as exc:
            raise HTTPException(422, str(exc)) from None
        started = time.monotonic()
        try:
            if opts.engine == "fal":
                model_png, model_seconds, cost = await _run_fal(opts, source, the_plan, len(raw))
            else:
                model_png, model_seconds, cost = await _run_local(opts, source.data, the_plan, source.width, source.height)
            # Resizing and tracing are CPU work: off the event loop, so the page stays responsive.
            data, width, height = await asyncio.to_thread(
                finish, model_png, the_plan, source, opts.output_format, opts.svg_detail
            )
        except local_models.Cancelled:
            raise HTTPException(409, "Cancelled.") from None
        except (fal_esrgan.UpscaleError, local_models.LocalModelError) as exc:
            raise HTTPException(502, f"The upscale failed: {exc}") from None
        except ImageError as exc:
            raise HTTPException(502, str(exc)) from None
        result_id = uuid.uuid4().hex
        name = f"{_safe_stem(file.filename)}_upscaled_{width}x{height}.{_extension(opts.output_format)}"
        results[result_id] = (data, CONTENT_TYPES[opts.output_format], name)
        while len(results) > KEEP_RESULTS:
            results.popitem(last=False)
        return {
            "id": result_id,
            "filename": name,
            "engine": opts.engine,
            "width": width,
            "height": height,
            "bytes": len(data),
            "source_width": source.width,
            "source_height": source.height,
            "model_scale": the_plan.model_scale,
            "passes": the_plan.passes,
            "resized_after": the_plan.resized_after,
            "dpi": the_plan.dpi,
            "effective_dpi": the_plan.effective_dpi,
            "warning": the_plan.warning,
            "model_seconds": None if model_seconds is None else round(model_seconds, 1),
            "estimated_cost_usd": cost,
            "total_seconds": round(time.monotonic() - started, 1),
        }

    async def _run_fal(opts: Options, source: Any, the_plan: Plan, upload_bytes: int) -> tuple[bytes, float | None, float | None]:
        """One upscale on fal at the plan's factor: the PNG, the model's seconds and the estimated cost."""
        if fal_key is None:
            raise HTTPException(409, "The fal engine is off: no fal key was read from 1Password at start-up.")
        if upload_bytes > FAL_MAX_UPLOAD_BYTES or len(source.data) > FAL_MAX_UPLOAD_BYTES:
            raise HTTPException(422, "fal takes pictures up to 25 MB; use This PC for larger files.")
        if opts.weights not in FAL_WEIGHTS:
            raise HTTPException(422, f"Unknown fal model: {opts.weights}")
        request = fal_esrgan.UpscaleRequest(
            image=source.data, mime=source.mime, scale=the_plan.model_scale, weights=opts.weights, face=opts.face
        )
        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as http:
            upscaled = await fal_upscaler(http, fal_key, request)
        return upscaled.data, upscaled.inference_s, upscaled.estimated_cost_usd

    async def _run_local(
        opts: Options, image: bytes, the_plan: Plan, source_w: int, source_h: int
    ) -> tuple[bytes, float, float]:
        """The plan's passes on this PC's GPU, off the event loop: the PNG, the model's seconds, and no cost."""
        if opts.local_model not in local_models.MODELS:
            raise HTTPException(422, f"Unknown local model: {opts.local_model}")
        # Each pass works on the previous one's 4x output, so later passes have 16x the tiles.
        sizes = [(source_w * 4**k, source_h * 4**k) for k in range(the_plan.passes)]
        counts = [local_models.tile_count(w, h) for w, h in sizes]
        job.start(sum(counts))
        seconds = 0.0
        try:
            for index in range(the_plan.passes):
                before = sum(counts[:index])

                def progress(done: int, _total: int, before: int = before) -> None:
                    """Count this tile toward the whole run, and stop here if the user cancelled."""
                    job.done = before + done
                    if job.cancel.is_set():
                        raise local_models.Cancelled

                image, took = await asyncio.to_thread(local_upscaler, image, opts.local_model, progress)
                seconds += took
        finally:
            job.stop()
        return image, seconds, 0.0

    @app.get("/api/progress")
    def progress_now() -> dict[str, Any]:
        """How far the local upscale has got, in tiles across all passes."""
        return {"running": job.running, "done": job.done, "total": job.total}

    @app.post("/api/cancel")
    def cancel(x_upscaler: Annotated[str | None, Header()] = None) -> dict[str, bool]:
        """Stop the local upscale after its current tile. The custom header means only this app's page (not a
        form on some other site) can send it."""
        if x_upscaler != "1":
            raise HTTPException(403, "Cancel comes from the app's page only.")
        if job.running:
            job.cancel.set()
        return {"cancelled": job.running}

    @app.get("/api/result/{result_id}")
    def result(result_id: str, download: bool = False) -> Response:
        """A finished result, inline for viewing or as a download."""
        found = results.get(result_id)
        if found is None:
            raise HTTPException(404, "That result is no longer kept; upscale again.")
        data, content_type, name = found
        disposition = "attachment" if download else "inline"
        headers = {"Content-Disposition": f'{disposition}; filename="{name}"', "X-Content-Type-Options": "nosniff"}
        if content_type == "image/svg+xml":
            # An SVG opened on its own could run script: this one is only shapes, and the policy keeps it that way.
            headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'"
        return Response(data, media_type=content_type, headers=headers)

    return app


def _parse_options(raw: str) -> Options:
    """The page's options JSON, or 422 with what was wrong."""
    try:
        return Options.model_validate(json.loads(raw))
    except (ValueError, ValidationError) as exc:
        raise HTTPException(422, f"Bad options: {exc}") from None


def _safe_stem(filename: str | None) -> str:
    """The upload's name without its extension, reduced to plain characters so it is safe in a header."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", PurePath(filename or "image").stem).strip("._")
    return stem[:80] or "image"


def _extension(fmt: OutputFormat) -> str:
    """The file extension for a format."""
    return {"png": "png", "jpeg": "jpg", "webp": "webp", "svg": "svg"}[fmt]
