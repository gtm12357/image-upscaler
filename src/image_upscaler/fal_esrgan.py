"""One Real-ESRGAN upscale through fal's queue (`fal-ai/esrgan`), and its file.

Ported from the AllMyMascots merch print prep, where this endpoint and `RealESRGAN_x4plus` at 2x were tested
(2026-12-04). The request is queued, its status polled, its result read, then the file fetched from fal's CDN.
fal is told to keep no request record (`X-Fal-Store-IO: 0`) and to expire the file after `CDN_LIFETIME_S`.
The key goes only to fal's queue host, whatever URLs fal's answers name, and never to the CDN. A request given
up after fal took it is cancelled at fal, best effort, so one still waiting for a runner never runs for nothing.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import re
from dataclasses import dataclass
from typing import Any

import httpx

MODEL_ENDPOINT = "fal-ai/esrgan"
QUEUE_HOST = "queue.fal.run"
SUBMIT_URL = f"https://{QUEUE_HOST}/{MODEL_ENDPOINT}"
# The weights the merch prep tested and shipped; the UI offers others fal lists for this endpoint.
DEFAULT_WEIGHTS = "RealESRGAN_x4plus"
# The longest fal may take to start the request on a runner before it answers 504: one cold start measured
# 29.6 s (2026-12-04), so 40 s leaves it room.
START_TIMEOUT_S = 40
# The whole upscale, from submit to the file in hand. A large 4x image takes longer than the merch prep's 2x.
TOTAL_TIMEOUT_S = 300
CANCEL_TIMEOUT_S = 2.0
# How long fal keeps the upscaled file on its CDN: the fetch follows the result at once.
CDN_LIFETIME_S = 120
# A 100-megapixel PNG can pass 300 MB; anything past this is not the file asked for.
MAX_RESULT_BYTES = 512 * 1024 * 1024
POLL_S = 0.5
# fal's price per compute second for this endpoint, read 2026-12-04. An estimate only: fal's bill decides.
USD_PER_SECOND = 0.000575
_CDN_DOMAIN = "fal.media"
# A host as DNS spells it: anything else (a backslash, a space) is not a host fal names.
_PLAIN_HOST = re.compile(r"[a-z0-9.-]+")


class UpscaleError(Exception):
    """The upscale could not be had. `status` is fal's HTTP status when it answered."""

    def __init__(self, message: str, status: int | None = None) -> None:
        """Keep the status beside the text, so the UI can say which kind of failure it was."""
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class UpscaleRequest:
    """What to ask fal for: the image and the model's own options."""

    image: bytes
    mime: str
    scale: int
    weights: str = DEFAULT_WEIGHTS
    face: bool = False


@dataclass(frozen=True)
class Upscaled:
    """The upscaled file's bytes, and how long fal says the model ran (None when it does not say)."""

    data: bytes
    inference_s: float | None

    @property
    def estimated_cost_usd(self) -> float | None:
        """The model time at fal's listed per-second price; None when fal gave no time."""
        return None if self.inference_s is None else round(self.inference_s * USD_PER_SECOND, 5)


async def upscale(http: httpx.AsyncClient, key: str, request: UpscaleRequest) -> Upscaled:
    """The image upscaled `request.scale` times as a PNG, or UpscaleError; never longer than TOTAL_TIMEOUT_S."""
    auth = {"Authorization": f"Key {key}"}
    body = {
        "image_url": f"data:{request.mime};base64,{base64.b64encode(request.image).decode()}",
        "scale": request.scale,
        "model": request.weights,
        "output_format": "png",
        "tile": 0,
        "face": request.face,
    }
    headers = auth | {
        "X-Fal-Store-IO": "0",
        "X-Fal-Request-Start-Timeout": str(START_TIMEOUT_S),
        "X-Fal-Object-Lifecycle-Preference": json.dumps({"expiration_duration_seconds": CDN_LIFETIME_S}),
    }
    # A cut or lost answer during this submit leaves no cancel_url: fal may then run it once, uncancelled.
    submitted = await _answer(http.post(SUBMIT_URL, json=body, headers=headers))
    try:
        async with asyncio.timeout(TOTAL_TIMEOUT_S):
            status_url = _on_queue(_field(submitted, "status_url"))
            result_url = _on_queue(_field(submitted, "response_url"))
            inference_s = await _completed(http, status_url, auth)
            result = await _answer(http.get(result_url, headers=auth))
            image_field = result.get("image")
            url = image_field.get("url") if isinstance(image_field, dict) else None
            return Upscaled(await _fetched(http, _on_cdn(url)), inference_s)
    except TimeoutError:
        await _cancel(http, submitted.get("cancel_url"), auth)
        raise UpscaleError(f"fal did not finish within {TOTAL_TIMEOUT_S} s") from None
    except (Exception, asyncio.CancelledError):
        # Any way out without the image: fal still holds the request, so ask it to drop it.
        await _cancel(http, submitted.get("cancel_url"), auth)
        raise


async def _cancel(http: httpx.AsyncClient, cancel_url: Any, auth: dict[str, str]) -> None:
    """Ask fal to cancel a request given up on; never an error of its own, never longer than CANCEL_TIMEOUT_S.
    Shielded, so a second cut does not stop a cancel already on its way; never sent off fal's queue host."""

    async def put(url: str) -> None:
        """The cancel itself, under its own limit."""
        async with asyncio.timeout(CANCEL_TIMEOUT_S):
            await http.put(url, headers=auth)

    try:
        await asyncio.shield(put(_on_queue(cancel_url)))
    except Exception:
        # Whatever the cancel raises stays here, so it never replaces the failure on its way to the caller.
        pass


async def _answer(request: Any) -> dict[str, Any]:
    """One request's JSON object, or UpscaleError naming the transport failure or the status. fal's own text
    can quote the request, which is the image: only the status is kept, never fal's words."""
    try:
        response: httpx.Response = await request
    except httpx.HTTPError as exc:
        raise UpscaleError(f"fal did not answer: {type(exc).__name__}") from None
    if response.status_code not in (200, 202):
        raise UpscaleError(f"fal answered HTTP {response.status_code}", response.status_code)
    try:
        answer = response.json()
    except ValueError:
        raise UpscaleError("fal's answer is not JSON") from None
    if not isinstance(answer, dict):
        raise UpscaleError("fal's answer is not an object")
    return answer


def _field(answer: dict[str, Any], name: str) -> str:
    """A string field of fal's answer, or UpscaleError."""
    value = answer.get(name)
    if not isinstance(value, str):
        raise UpscaleError(f"fal's queue answer has no {name}")
    return value


def _is_https_on(url: Any, matches: Any) -> bool:
    """An https URL on the standard port, with no user part, whose host `matches` accepts. Parsed by httpx,
    the parser that sends the request, so a URL that passes here is the URL asked."""
    try:
        parsed = httpx.URL(url)
        host = parsed.host
        return (
            parsed.scheme == "https"
            and parsed.port in (None, 443)
            and not parsed.userinfo
            and _PLAIN_HOST.fullmatch(host) is not None
            and bool(matches(host))
        )
    except (httpx.InvalidURL, TypeError, ValueError):
        return False


def _on_queue(url: Any) -> str:
    """A URL fal's answer named, asked WITH the key: only on fal's queue host."""
    if not _is_https_on(url, lambda host: host == QUEUE_HOST):
        raise UpscaleError("fal's answer names a URL off its queue host")
    return str(url)


def _on_cdn(url: Any) -> str:
    """The file's URL, fetched without the key: only on fal's CDN."""
    if not _is_https_on(url, lambda host: host == _CDN_DOMAIN or host.endswith(f".{_CDN_DOMAIN}")):
        raise UpscaleError("fal's result names a file off fal's CDN")
    return str(url)


async def _completed(http: httpx.AsyncClient, status_url: str, auth: dict[str, str]) -> float | None:
    """Wait for the request to complete; how long the model ran when fal says."""
    while True:
        answer = await _answer(http.get(status_url, headers=auth))
        state = answer.get("status")
        if state == "COMPLETED":
            metrics = answer.get("metrics")
            return _seconds(metrics.get("inference_time") if isinstance(metrics, dict) else None)
        if state not in ("IN_QUEUE", "IN_PROGRESS"):
            raise UpscaleError("fal's queue answered an unknown status")
        await asyncio.sleep(POLL_S)


def _seconds(value: Any) -> float | None:
    """fal's run time when it is a plain, finite, non-negative number of seconds; None for anything else."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    seconds = float(value)
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


async def _fetched(http: httpx.AsyncClient, url: str) -> bytes:
    """The file's bytes, read under MAX_RESULT_BYTES, uncompressed, and never through a redirect."""
    try:
        # Uncompressed only: the cap counts decoded bytes, so a small compressed body could unpack past it.
        async with http.stream(
            "GET", url, follow_redirects=False, headers={"accept-encoding": "identity"}
        ) as response:
            if response.status_code != 200:
                raise UpscaleError(f"fal's CDN answered HTTP {response.status_code}", response.status_code)
            encoding = response.headers.get("content-encoding", "identity").strip().lower()
            if encoding not in ("", "identity"):
                raise UpscaleError("fal's file is encoded: only identity is taken")
            declared = response.headers.get("content-length")
            if declared is not None and declared.isdigit() and int(declared) > MAX_RESULT_BYTES:
                raise UpscaleError("fal's file is over the size limit")
            data = bytearray()
            async for chunk in response.aiter_bytes():
                data.extend(chunk)
                if len(data) > MAX_RESULT_BYTES:
                    raise UpscaleError("fal's file is over the size limit")
    except httpx.HTTPError as exc:
        raise UpscaleError(f"fal's CDN did not answer: {type(exc).__name__}") from None
    return bytes(data)
