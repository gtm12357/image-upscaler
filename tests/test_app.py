"""The web app end to end, with fake engines in place of fal and the GPU: plan, upscale, view, download, refusals."""

import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from image_upscaler import fal_esrgan
from image_upscaler.app import create_app

calls: list = []


def image_bytes(w: int, h: int, fmt: str = "PNG") -> bytes:
    """A real image of the given size."""
    out = io.BytesIO()
    Image.new("RGB", (w, h), (30, 120, 200)).save(out, fmt)
    return out.getvalue()


def enlarge(data: bytes, factor: int) -> bytes:
    """The image enlarged `factor` times as PNG (what a model would return, without the detail)."""
    src = Image.open(io.BytesIO(data))
    out = io.BytesIO()
    src.resize((src.width * factor, src.height * factor)).save(out, "PNG")
    return out.getvalue()


async def fake_fal(http, key, request):
    """Stands in for fal: enlarges by the requested factor and records the call."""
    calls.append(("fal", request.scale))
    return fal_esrgan.Upscaled(enlarge(request.image, request.scale), 1.5)


def fake_local(image: bytes, model_key: str) -> tuple[bytes, float]:
    """Stands in for the GPU: a 4x model, recording each pass."""
    calls.append(("local", model_key))
    return enlarge(image, 4), 0.2


def client(fal_key: str | None = "k", host: str = "http://127.0.0.1") -> TestClient:
    """A client for the app with both fake engines."""
    calls.clear()
    return TestClient(create_app(fal_key, fal_upscaler=fake_fal, local_upscaler=fake_local), base_url=host)


def upscale(c: TestClient, data: bytes, **options):
    """POST one upscale."""
    return c.post("/api/upscale", files={"file": ("my photo.png", data, "image/png")}, data={"options": json.dumps(options)})


def test_page_and_config_load():
    """Positive control: the page and both engines' options are served."""
    c = client()
    assert "Image Upscaler" in c.get("/").text
    cfg = c.get("/api/config").json()
    assert cfg["default_engine"] == "local" and cfg["engines"]["fal"]["available"] is True


def test_plan_preview_does_not_run_a_model():
    """The preview for a print size comes back without touching either engine."""
    c = client()
    r = c.post("/api/plan", json={"engine": "fal", "mode": "print", "print_width_in": 12, "print_height_in": 16,
                                  "dpi": 300, "image_width": 1200, "image_height": 1600})
    assert r.status_code == 200 and (r.json()["output_width"], r.json()["dpi"]) == (3600, 300)
    assert calls == []


def test_local_width_upscale_resizes_exactly_and_downloads():
    """Local: 100x50 to 250 wide runs the 4x model once, then the result is exactly 250x125 and downloadable."""
    c = client()
    r = upscale(c, image_bytes(100, 50), engine="local", local_model="realesrgan_x4plus", mode="width", width_px=250,
                output_format="jpeg")
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["model_scale"], body["width"], body["height"], body["estimated_cost_usd"]) == (4, 250, 125, 0.0)
    assert calls == [("local", "realesrgan_x4plus")]
    got = c.get(f"/api/result/{body['id']}?download=1")
    assert got.headers["content-disposition"].startswith('attachment; filename="my_photo_upscaled_250x125.jpg"')
    assert Image.open(io.BytesIO(got.content)).size == (250, 125)


def test_local_8x_runs_two_passes():
    """Local 8x: two 4x passes, then resized down to exactly 8x."""
    c = client()
    body = upscale(c, image_bytes(20, 10), engine="local", mode="scale", scale=8).json()
    assert len(calls) == 2 and (body["passes"], body["width"], body["height"]) == (2, 160, 80)


def test_fal_upscale_uses_fals_factor():
    """fal: 100x50 to 250 wide asks fal for 3x."""
    c = client()
    body = upscale(c, image_bytes(100, 50), engine="fal", mode="width", width_px=250).json()
    assert calls == [("fal", 3)] and (body["width"], body["height"]) == (250, 125)


def test_print_upscale_stamps_dpi():
    """A print-size result carries the DPI in the file."""
    c = client()
    body = upscale(c, image_bytes(120, 160), engine="local", mode="print", print_width_in=1.2, print_height_in=1.6, dpi=300).json()
    img = Image.open(io.BytesIO(c.get(f"/api/result/{body['id']}").content))
    assert round(img.info["dpi"][0]) == 300


def test_fal_engine_off_without_a_key():
    """Negative control: with no fal key, fal requests are refused and nothing is sent."""
    c = client(fal_key=None)
    assert c.get("/api/config").json()["engines"]["fal"]["available"] is False
    r = upscale(c, image_bytes(10, 10), engine="fal", mode="scale", scale=2)
    assert r.status_code == 409 and calls == []


def test_not_an_image_is_refused_before_any_engine():
    """Negative control: a non-image upload never reaches a model."""
    c = client()
    r = upscale(c, b"definitely not an image", engine="local", mode="scale", scale=2)
    assert r.status_code == 422 and calls == []


def test_unknown_models_are_refused():
    """Negative control: only offered models run, on either engine."""
    c = client()
    assert upscale(c, image_bytes(10, 10), engine="fal", mode="scale", scale=2, weights="other").status_code == 422
    assert upscale(c, image_bytes(10, 10), engine="local", mode="scale", scale=2, local_model="other").status_code == 422
    assert calls == []


def test_foreign_host_is_refused():
    """Negative control: a request addressed to another host name (a DNS-rebinding page) is turned away."""
    assert client(host="http://evil.example").get("/api/config").status_code == 400


def test_svg_output_is_vector_shapes_at_the_right_size():
    """SVG: the result is vector paths sized to the output, served with a script-blocking policy."""
    c = client()
    body = upscale(c, image_bytes(40, 20), engine="local", mode="scale", scale=2, output_format="svg", svg_detail="logo").json()
    assert body["filename"].endswith(".svg") and (body["width"], body["height"]) == (80, 40)
    got = c.get(f"/api/result/{body['id']}")
    assert got.headers["content-type"].startswith("image/svg+xml")
    assert "default-src 'none'" in got.headers["content-security-policy"]
    svg = got.text
    assert "<path" in svg and 'width="80" height="40" viewBox=' in svg and "<script" not in svg


def test_unknown_svg_detail_is_refused():
    """Negative control: an SVG detail level that isn't offered is refused before any engine runs."""
    c = client()
    r = upscale(c, image_bytes(10, 10), engine="local", mode="scale", scale=2, output_format="svg", svg_detail="ultra")
    assert r.status_code == 422 and calls == []
