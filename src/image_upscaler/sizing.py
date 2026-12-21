"""Turn the size the user asks for into a plan: what the model makes, and the exact output size.

Upscaling models enlarge by a whole factor; any other target is reached by upscaling past it and resizing down
(never up), so every output pixel comes from the model's detail rather than from plain interpolation. Each
engine has its own factors: fal's Real-ESRGAN takes 2, 3 or 4; the local models are 4x networks, and past 4x
they run a second pass on their own output (16x).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Mode = Literal["scale", "width", "height", "print"]
EngineName = Literal["local", "fal"]


@dataclass(frozen=True)
class Engine:
    """What an engine can make: the whole factors its model produces, the largest output it may make, and
    the factors offered in the 'Scale factor' dropdown."""

    name: EngineName
    factors: tuple[int, ...]
    max_pixels: int
    scale_choices: tuple[int, ...]


# fal: past ~100 MP a PNG passes several hundred MB in one download.
FAL = Engine("fal", (2, 3, 4), 100_000_000, (2, 3, 4))
# This PC: memory is plentiful (the operator's call); 400 MP is about 23,000 x 17,000.
LOCAL = Engine("local", (4, 16), 400_000_000, (2, 3, 4, 6, 8))
ENGINES = {e.name: e for e in (LOCAL, FAL)}


class PlanError(ValueError):
    """The size asked for cannot or need not be made; the message says why, in words for the UI."""


@dataclass(frozen=True)
class SizeRequest:
    """The sizing the user chose in the UI. Only the fields its mode needs are read."""

    mode: Mode
    scale: int = 2
    width_px: int | None = None
    height_px: int | None = None
    print_width_in: float | None = None
    print_height_in: float | None = None
    dpi: int = 300


@dataclass(frozen=True)
class Plan:
    """What will be made: the model's total factor, its passes, the final size, the DPI to stamp (print only)
    and any warning."""

    model_scale: int
    output_width: int
    output_height: int
    passes: int = 1
    dpi: int | None = None
    effective_dpi: float | None = None
    warning: str | None = None
    # True when the model's output is resized down to reach the exact size asked for.
    resized_after: bool = False


def plan(width: int, height: int, size: SizeRequest, engine: Engine = LOCAL) -> Plan:
    """The plan for an image of `width` x `height` on `engine`, or PlanError."""
    if width < 1 or height < 1:
        raise PlanError("The image has no size.")
    if size.mode == "scale":
        if size.scale not in engine.scale_choices:
            raise PlanError(f"Scale must be one of {', '.join(f'{s}x' for s in engine.scale_choices)} here.")
        return _to_factor(width, height, float(size.scale), engine)
    if size.mode == "width":
        return _to_factor(width, height, _positive(size.width_px, "Enter the output width in pixels.") / width, engine)
    if size.mode == "height":
        return _to_factor(width, height, _positive(size.height_px, "Enter the output height in pixels.") / height, engine)
    if size.mode == "print":
        return _for_print(width, height, size, engine)
    raise PlanError(f"Unknown sizing mode: {size.mode!r}.")


def _to_factor(width: int, height: int, needed: float, engine: Engine, warn_short: str | None = None) -> Plan:
    """Reach `needed` times the original: the engine's smallest factor at or above it, then resize down. Past
    the engine's largest factor the output stops there and says so."""
    if needed <= 1:
        raise PlanError("The image is already that size or larger, so there is nothing to upscale.")
    at_or_above = [f for f in engine.factors if f >= needed - 1e-9]
    model_scale = at_or_above[0] if at_or_above else engine.factors[-1]
    _check_pixels(width, height, model_scale, engine)
    warning = None
    if needed > engine.factors[-1]:
        needed = engine.factors[-1]
        warning = warn_short or f"That size needs more than {engine.factors[-1]}x; the output stops at {engine.factors[-1]}x."
    out_w, out_h = max(1, round(width * needed)), max(1, round(height * needed))
    passes = 2 if model_scale > 4 else 1
    resized = (out_w, out_h) != (width * model_scale, height * model_scale)
    return Plan(model_scale, out_w, out_h, passes=passes, warning=warning, resized_after=resized)


def _for_print(width: int, height: int, size: SizeRequest, engine: Engine) -> Plan:
    """Enough pixels to fill a print of the given inches at the given DPI, keeping the image's shape (it fits
    inside the print area, never cropped). The DPI is stamped in the file."""
    print_w = _positive(size.print_width_in, "Enter the print width in inches.")
    print_h = _positive(size.print_height_in, "Enter the print height in inches.")
    dpi = int(_positive(size.dpi, "Enter a DPI."))
    needed = min(print_w * dpi / width, print_h * dpi / height)
    if needed <= 1:
        at_dpi = min(width / print_w, height / print_h)
        raise PlanError(f"The image already prints at {at_dpi:.0f} DPI at that size, so there is nothing to upscale.")
    top = engine.factors[-1]
    short = f"A {print_w:g} x {print_h:g} in print at {dpi} DPI needs {needed:.1f}x; this stops at {top}x."
    base = _to_factor(width, height, needed, engine, warn_short=short)
    effective = min(base.output_width / print_w, base.output_height / print_h)
    return Plan(
        base.model_scale,
        base.output_width,
        base.output_height,
        passes=base.passes,
        dpi=dpi,
        effective_dpi=round(effective, 1),
        warning=base.warning,
        resized_after=base.resized_after,
    )


def _positive(value: float | int | None, message: str) -> float:
    """A positive number, or PlanError with `message`."""
    if value is None or not math.isfinite(value) or value <= 0:
        raise PlanError(message)
    return float(value)


def _check_pixels(width: int, height: int, scale: int, engine: Engine) -> None:
    """PlanError when the model's output would pass the engine's pixel limit."""
    megapixels = width * scale * height * scale / 1e6
    if megapixels * 1e6 > engine.max_pixels:
        raise PlanError(
            f"That would be {megapixels:.0f} megapixels from the model; the limit here is "
            f"{engine.max_pixels / 1e6:.0f}. Use a smaller size or a smaller image."
        )
