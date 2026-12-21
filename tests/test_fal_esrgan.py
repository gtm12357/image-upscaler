"""The fal client against a fake fal: the full queue round trip, and every way it must refuse."""

import io
import json

import httpx
import pytest
from PIL import Image

from image_upscaler import fal_esrgan
from image_upscaler.fal_esrgan import UpscaleError, UpscaleRequest

KEY = "test-key-123"
STATUS = "https://queue.fal.run/fal-ai/esrgan/requests/r1/status"
RESULT = "https://queue.fal.run/fal-ai/esrgan/requests/r1"
CANCEL = "https://queue.fal.run/fal-ai/esrgan/requests/r1/cancel"
CDN = "https://v3.fal.media/files/out.png"


def png(w: int = 4, h: int = 4) -> bytes:
    """A small real PNG."""
    out = io.BytesIO()
    Image.new("RGB", (w, h), (200, 50, 50)).save(out, "PNG")
    return out.getvalue()


class FakeFal:
    """A fake fal queue and CDN that records every request; fields override its answers."""

    def __init__(self, status_url=STATUS, result_url=RESULT, cdn_url=CDN, submit_status=200, statuses=None):
        """Set up the answers; `statuses` is the sequence the status URL returns."""
        self.requests: list[httpx.Request] = []
        self.status_url, self.result_url, self.cdn_url, self.submit_status = status_url, result_url, cdn_url, submit_status
        self.statuses = list(statuses or ["IN_QUEUE", "IN_PROGRESS", "COMPLETED"])

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Answer one request as fal would."""
        self.requests.append(request)
        url = str(request.url)
        if request.method == "POST":
            return httpx.Response(self.submit_status, json={
                "status_url": self.status_url, "response_url": self.result_url, "cancel_url": CANCEL})
        if request.method == "PUT":
            return httpx.Response(200, json={})
        if url == self.status_url:
            state = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return httpx.Response(200, json={"status": state, "metrics": {"inference_time": 2.0}})
        if url == self.result_url:
            return httpx.Response(200, json={"image": {"url": self.cdn_url}})
        return httpx.Response(200, content=png(8, 8))

    def sent_to(self, prefix: str) -> list[httpx.Request]:
        """The requests whose URL starts with `prefix`."""
        return [r for r in self.requests if str(r.url).startswith(prefix)]


async def run(fake: FakeFal):
    """One upscale through the fake."""
    fal_esrgan.POLL_S = 0
    async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as http:
        return await fal_esrgan.upscale(http, KEY, UpscaleRequest(image=png(), mime="image/png", scale=2))


async def test_round_trip_returns_the_file_and_the_model_time():
    """Positive control: submit, poll to COMPLETED, read the result, fetch the file."""
    fake = FakeFal()
    out = await run(fake)
    assert Image.open(io.BytesIO(out.data)).size == (8, 8)
    assert out.inference_s == 2.0 and out.estimated_cost_usd == round(2.0 * fal_esrgan.USD_PER_SECOND, 5)
    submit = fake.requests[0]
    body = json.loads(submit.content)
    assert body["scale"] == 2 and body["model"] == "RealESRGAN_x4plus" and body["image_url"].startswith("data:image/png;base64,")
    assert submit.headers["X-Fal-Store-IO"] == "0"


async def test_key_never_goes_to_the_cdn():
    """The key is sent to fal's queue host only; the file fetch carries no Authorization."""
    fake = FakeFal()
    await run(fake)
    assert all("authorization" not in r.headers for r in fake.sent_to("https://v3.fal.media"))
    assert all(r.headers.get("authorization") == f"Key {KEY}" for r in fake.sent_to("https://queue.fal.run"))


async def test_status_url_off_the_queue_host_is_refused_and_cancelled():
    """Negative control: fal naming another host is refused before the key goes there, and the request is cancelled."""
    fake = FakeFal(status_url="https://evil.example/status")
    with pytest.raises(UpscaleError, match="queue host"):
        await run(fake)
    assert not fake.sent_to("https://evil.example")
    assert [r for r in fake.requests if r.method == "PUT"], "the request should be cancelled at fal"


async def test_file_off_the_cdn_is_refused():
    """Negative control: a result file anywhere but fal's CDN is not fetched."""
    fake = FakeFal(cdn_url="https://attacker.example/out.png")
    with pytest.raises(UpscaleError, match="CDN"):
        await run(fake)
    assert not fake.sent_to("https://attacker.example")


async def test_submit_error_is_typed():
    """Negative control: fal refusing the submit is an UpscaleError carrying the status."""
    with pytest.raises(UpscaleError) as caught:
        await run(FakeFal(submit_status=401))
    assert caught.value.status == 401


async def test_unknown_status_is_refused():
    """Negative control: a status fal doesn't document ends the upscale rather than looping."""
    with pytest.raises(UpscaleError, match="unknown status"):
        await run(FakeFal(statuses=["FAILED"]))
