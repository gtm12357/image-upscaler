"""Upscaling on this PC's GPU with open models, loaded through spandrel.

Each model's file is pinned by its SHA-256, read from the author's official release. Weights live outside the
repo (MODELS_DIR); `image-upscaler fetch-models` downloads and checks them. Inference runs in overlapping
tiles, so any image size fits in VRAM, and the tiles are blended with a feathered overlap so no seams show.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image

MODELS_DIR = Path(os.environ.get("IMAGE_UPSCALER_MODELS", Path.home() / ".local/share/image-upscaler/models"))
# Tile edge in input pixels, and the overlap blended between tiles. Large tiles suit a 32 GB GPU.
TILE = 512
OVERLAP = 32


@dataclass(frozen=True)
class LocalModel:
    """One downloadable model: where it comes from, what it is for, and its pinned checksum."""

    key: str
    label: str
    filename: str
    url: str
    sha256: str
    size: int
    licence: str
    note: str


MODELS: dict[str, LocalModel] = {
    m.key: m
    for m in (
        LocalModel(
            key="nomos2_hq_drct_l",
            label="Photo — faithful, best quality (DRCT-L)",
            filename="4xNomos2_hq_drct-l.safetensors",
            url="https://github.com/Phhofm/models/releases/download/4xNomos2_hq_drct-l/4xNomos2_hq_drct-l.safetensors",
            sha256="1a10632101bb2aca6151301dd811921f1c438ff55159fd579fb576c143477797",
            size=242543780,
            licence="CC BY 4.0 (author Philip Hofmann; listed as 'CC-BY-0.4')",
            note="The default. Best for good-quality photos straight from a camera or phone: the sharpest detail, faithful faces and skin, no invented content. Slowest (about 40 s for a 1-megapixel photo).",
        ),
        LocalModel(
            key="realwebphoto_v4_dat2",
            label="Photo — compressed / web copies (DAT2)",
            filename="4xRealWebPhoto_v4_dat2.safetensors",
            url="https://github.com/Phhofm/models/releases/download/4xRealWebPhoto_v4_dat2/4xRealWebPhoto_v4_dat2.safetensors",
            sha256="819047acf43073f63ea7289ed94d6991ba8446a3bdf38e274fadfcbaa2b7381d",
            size=139792588,
            licence="CC BY 4.0 (author Philip Hofmann)",
            note="Best for pictures that were compressed along the way: downloads, screenshots, social-media or texted photos, scans of prints. Also cleans up JPEG blocks, blur and noise, and read small text most accurately in testing. About 3x faster than the default.",
        ),
        LocalModel(
            key="realesrgan_x4plus",
            label="Real-ESRGAN x4plus (same model as fal)",
            filename="RealESRGAN_x4plus.pth",
            url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
            size=67040989,
            licence="BSD-3-Clause (xinntao/Real-ESRGAN)",
            note="Fastest (about a second). Good for quick previews, artwork and graphics; on photos it is smoother with less fine detail, and it misread more small text in testing.",
        ),
    )
}
DEFAULT_MODEL = "nomos2_hq_drct_l"
# Every model here is a 4x network; smaller factors are made by resizing its 4x output down.
NATIVE_SCALE = 4

_loaded: dict[str, object] = {}
_gpu_lock = threading.Lock()


# Called after each tile with (tiles done, tiles in this pass); it may raise Cancelled to stop the run.
Progress = Callable[[int, int], None]


class LocalModelError(RuntimeError):
    """A local model is missing, fails its checksum, or could not run; the message is for the UI."""


class Cancelled(Exception):
    """The user stopped the upscale."""


def tile_count(width: int, height: int) -> int:
    """How many tiles an image of this size is cut into (what the progress counts)."""
    step = TILE - OVERLAP
    return len(_starts(height, step)) * len(_starts(width, step))


def path_of(model: LocalModel) -> Path:
    """Where the model's file lives."""
    return MODELS_DIR / model.filename


def is_installed(model: LocalModel) -> bool:
    """True when the file is present with the expected size (the checksum is checked on first load)."""
    p = path_of(model)
    return p.is_file() and p.stat().st_size == model.size


def gpu_name() -> str | None:
    """The CUDA GPU's name, or None when there is none (the local engine then runs on the CPU, slowly)."""
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def upscale_png(image: bytes, model_key: str, progress: Progress | None = None) -> tuple[bytes, float]:
    """The image upscaled 4x by the local model as PNG bytes, and the seconds the model ran. One at a time:
    the GPU is shared, so a second request waits for the first. `progress` hears about each tile."""
    import time

    model = MODELS.get(model_key)
    if model is None:
        raise LocalModelError(f"Unknown local model: {model_key}")
    with _gpu_lock:
        descriptor = _load(model)
        source = Image.open(io.BytesIO(image))
        alpha = source.getchannel("A") if source.mode in ("RGBA", "LA") else None
        started = time.monotonic()
        rgb = _run_tiled(descriptor, source.convert("RGB"), progress)
        seconds = time.monotonic() - started
    if alpha is not None:
        # The model sees colour only: transparency is enlarged separately and put back.
        rgb.putalpha(alpha.resize(rgb.size, Image.Resampling.LANCZOS))
    out = io.BytesIO()
    rgb.save(out, "PNG")
    return out.getvalue(), seconds


def _load(model: LocalModel):
    """The model on the GPU (half precision when it supports it), loaded once and kept; checksum-verified."""
    if model.key in _loaded:
        return _loaded[model.key]
    import torch
    from spandrel import ModelLoader

    path = path_of(model)
    if not path.is_file():
        raise LocalModelError(f"{model.filename} is not downloaded. Run: uv run image-upscaler fetch-models")
    if _sha256(path) != model.sha256:
        raise LocalModelError(f"{model.filename} does not match its published checksum; delete it and fetch again.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    descriptor = ModelLoader(device=device).load_from_file(path).eval()
    if descriptor.scale != NATIVE_SCALE:
        raise LocalModelError(f"{model.filename} is a {descriptor.scale}x model; this app expects {NATIVE_SCALE}x.")
    if device == "cuda" and descriptor.supports_half:
        descriptor = descriptor.half()
    _loaded[model.key] = descriptor
    return descriptor


def _run_tiled(descriptor, image: Image.Image, progress: Progress | None = None) -> Image.Image:
    """Run the model over overlapping tiles and blend them with feathered weights, so the result has no seams
    and any size fits in memory. `progress` is told after each tile and may stop the run."""
    import numpy as np
    import torch

    scale = descriptor.scale
    device = next(descriptor.model.parameters()).device
    dtype = next(descriptor.model.parameters()).dtype
    src = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)  # C,H,W
    _, h, w = src.shape
    out = torch.zeros((3, h * scale, w * scale), dtype=torch.float32)
    weight = torch.zeros((1, h * scale, w * scale), dtype=torch.float32)
    step = TILE - OVERLAP
    total, done = tile_count(w, h), 0
    for top in _starts(h, step):
        for left in _starts(w, step):
            bottom, right = min(top + TILE, h), min(left + TILE, w)
            tile = src[:, top:bottom, left:right].unsqueeze(0).to(device=device, dtype=dtype)
            with torch.inference_mode():
                up = descriptor(tile)[0].float().cpu()
            mask = _feather(up.shape[1], up.shape[2], OVERLAP * scale, top > 0, left > 0, bottom < h, right < w)
            out[:, top * scale : bottom * scale, left * scale : right * scale] += up * mask
            weight[:, top * scale : bottom * scale, left * scale : right * scale] += mask
            done += 1
            if progress is not None:
                progress(done, total)
    result = (out / weight.clamp_min(1e-6)).clamp(0, 1)
    array = (result.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(array, "RGB")


def _starts(length: int, step: int) -> list[int]:
    """Tile start offsets covering `length`, the last tile flush with the edge."""
    if length <= TILE:
        return [0]
    starts = list(range(0, length - TILE, step))
    starts.append(length - TILE)
    return sorted(set(starts))


def _feather(h: int, w: int, ramp: int, top: bool, left: bool, bottom: bool, right: bool):
    """A weight mask that ramps up over `ramp` pixels on each side that overlaps a neighbour, flat elsewhere."""
    import torch

    def ramp_1d(n: int, start: bool, end: bool) -> torch.Tensor:
        """1 in the middle, a linear ramp at an overlapping start or end."""
        v = torch.ones(n)
        r = min(ramp, n // 2)
        if r > 0:
            edge = torch.linspace(1.0 / (r + 1), 1.0, r)
            if start:
                v[:r] = edge
            if end:
                v[-r:] = edge.flip(0)
        return v

    return (ramp_1d(h, top, bottom)[:, None] * ramp_1d(w, left, right)[None, :]).unsqueeze(0)


def _sha256(path: Path) -> str:
    """The file's SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_models() -> None:
    """Download every model not yet present from its official release, checking size and SHA-256."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for model in MODELS.values():
        path = path_of(model)
        if is_installed(model) and _sha256(path) == model.sha256:
            print(f"ok       {model.filename}")
            continue
        print(f"fetching {model.filename} ({model.size / 1e6:.0f} MB) from {model.url}")
        part = path.with_suffix(path.suffix + ".part")
        with httpx.stream("GET", model.url, follow_redirects=True, timeout=120) as response:
            response.raise_for_status()
            with part.open("wb") as f:
                for chunk in response.iter_bytes():
                    f.write(chunk)
        if _sha256(part) != model.sha256:
            part.unlink()
            raise SystemExit(f"{model.filename}: checksum mismatch; not installed.")
        part.replace(path)
        print(f"ok       {model.filename}")
