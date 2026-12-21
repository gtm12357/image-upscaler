"""Reading the uploaded picture and finishing the model's result: checks, orientation, the final resize and format."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageOps

from .sizing import LOCAL, Plan

OutputFormat = Literal["png", "jpeg", "webp", "svg"]
SvgDetail = Literal["logo", "illustration", "detailed"]
# The largest upload taken (a large camera JPEG fits). fal's own, smaller limit is checked by the app.
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ACCEPTED_FORMATS = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
CONTENT_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp", "svg": "image/svg+xml"}
# vtracer settings per SVG detail level: fewer colour layers and bigger speckle filter = simpler, smaller file.
SVG_PRESETS: dict[str, dict] = {
    "logo": {"color_precision": 4, "layer_difference": 32, "filter_speckle": 10},
    "illustration": {"color_precision": 6, "layer_difference": 16, "filter_speckle": 4},
    "detailed": {"color_precision": 8, "layer_difference": 8, "filter_speckle": 2},
}
# Tracing past this many pixels on the long side adds file size, not visible detail: an SVG scales anyway.
SVG_TRACE_MAX_SIDE = 4096
# Pillow's decompression-bomb limit, raised only as far as the largest image this tool makes (never off).
Image.MAX_IMAGE_PIXELS = LOCAL.max_pixels
warnings.simplefilter("error", Image.DecompressionBombWarning)


class ImageError(ValueError):
    """The file is not a picture this tool can take; the message is for the UI."""


@dataclass(frozen=True)
class Source:
    """The upload, upright, ready for the model."""

    data: bytes
    mime: str
    width: int
    height: int
    # The embedded colour profile (e.g. Display P3 from a phone), written into the result so colours don't shift.
    icc: bytes | None = None


def read_upload(data: bytes) -> Source:
    """The upload as a Source, turned upright when its EXIF says it was rotated; ImageError for anything else."""
    if not data:
        raise ImageError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageError(f"The file is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageError("The image has too many pixels.") from None
    except Exception:
        raise ImageError("That file is not a picture this tool can read (PNG, JPEG or WebP).") from None
    if image.format not in ACCEPTED_FORMATS:
        raise ImageError(f"{image.format} files are not taken; use PNG, JPEG or WebP.")
    icc = image.info.get("icc_profile") or None
    if _is_upright(image):
        return Source(data, ACCEPTED_FORMATS[image.format], image.width, image.height, icc)
    # Rotated by its EXIF: give the model the upright pixels, losslessly, so the result is upright too.
    upright = ImageOps.exif_transpose(image)
    return Source(_encode(upright, "png", icc=icc), "image/png", upright.width, upright.height, icc)


def finish(
    model_png: bytes, plan: Plan, source: Source, fmt: OutputFormat, svg_detail: SvgDetail = "illustration"
) -> tuple[bytes, int, int]:
    """The model's result checked to be this image at the plan's factor, resized to the plan's exact size when the plan
    says so, and encoded as `fmt` (with the plan's DPI stamped; SVG is traced into vector shapes). Returns the bytes
    and the final size."""
    try:
        result = Image.open(io.BytesIO(model_png))
        result.load()
    except Exception:
        raise ImageError("The model's result is not a readable image.") from None
    expected = (source.width * plan.model_scale, source.height * plan.model_scale)
    if abs(result.width - expected[0]) > 2 or abs(result.height - expected[1]) > 2:
        raise ImageError(
            f"The model returned {result.width}x{result.height}, not the {expected[0]}x{expected[1]} asked for."
        )
    size = (plan.output_width, plan.output_height)
    if result.size != size:
        result = result.resize(size, Image.Resampling.LANCZOS)
    if fmt == "svg":
        return vectorize(result, svg_detail), result.width, result.height
    return _encode(result, fmt, plan.dpi, source.icc), result.width, result.height


def vectorize(image: Image.Image, detail: SvgDetail) -> bytes:
    """The image traced into an SVG of coloured vector shapes (vtracer), drawn at the image's own size. Traced at
    most SVG_TRACE_MAX_SIDE on its long side; a viewBox scales the shapes back up to the full size."""
    import vtracer

    width, height = image.size
    trace = image.convert("RGBA")
    if max(width, height) > SVG_TRACE_MAX_SIDE:
        ratio = SVG_TRACE_MAX_SIDE / max(width, height)
        trace = trace.resize((max(1, round(width * ratio)), max(1, round(height * ratio))), Image.Resampling.LANCZOS)
    png = io.BytesIO()
    trace.save(png, "PNG")
    svg = vtracer.Config(**SVG_PRESETS[detail]).convert_bytes(png.getvalue(), format="png")
    opening = f'width="{trace.width}" height="{trace.height}"'
    if opening not in svg:
        raise ImageError("The vectorizer's output was not the SVG expected.")
    sized = f'width="{width}" height="{height}" viewBox="0 0 {trace.width} {trace.height}"'
    return svg.replace(opening, sized, 1).encode("utf-8")


def _is_upright(image: Image.Image) -> bool:
    """True when the EXIF orientation is absent or 'normal' (1), so the stored pixels are as shown."""
    return image.getexif().get(0x0112, 1) == 1


def _encode(image: Image.Image, fmt: OutputFormat, dpi: int | None = None, icc: bytes | None = None) -> bytes:
    """The image in `fmt`; JPEG drops transparency onto white. DPI and the colour profile are written when given."""
    out = io.BytesIO()
    options: dict = {"dpi": (dpi, dpi)} if dpi else {}
    if icc:
        options["icc_profile"] = icc
    if fmt == "jpeg":
        if image.mode in ("RGBA", "LA", "P"):
            image = _on_white(image)
        image.convert("RGB").save(out, "JPEG", quality=95, subsampling=0, **options)
    elif fmt == "webp":
        image.save(out, "WEBP", quality=95, method=4, **options)
    else:
        image.save(out, "PNG", optimize=False, **options)
    return out.getvalue()


def _on_white(image: Image.Image) -> Image.Image:
    """Transparency flattened onto white, for formats that have none."""
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(background, rgba)
