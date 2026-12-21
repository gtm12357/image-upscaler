"""The local engine's tiling and model checks. The GPU test runs only when the model file is downloaded."""

import io

import numpy as np
import pytest
from PIL import Image

from image_upscaler import local_models as lm


class Identity4x:
    """A stand-in model: nearest-neighbour 4x, so tiling can be checked exactly."""

    scale = 4

    class model:  # noqa: N801 - mimics spandrel's descriptor.model
        """Exposes parameters() for the device/dtype lookup."""

        @staticmethod
        def parameters():
            """One CPU float32 parameter."""
            import torch

            return iter([torch.zeros(1)])

    def __call__(self, tile):
        """Repeat each pixel 4x4."""
        return tile.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)


def test_tiled_output_matches_a_single_pass(monkeypatch):
    """Tiles with feathered overlaps reassemble exactly: no seams, no shifts."""
    monkeypatch.setattr(lm, "TILE", 64)
    monkeypatch.setattr(lm, "OVERLAP", 16)
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 255, (150, 210, 3), dtype=np.uint8), "RGB")
    out = np.asarray(lm._run_tiled(Identity4x(), img)).astype(int)
    expected = np.asarray(img.resize((840, 600), Image.Resampling.NEAREST)).astype(int)
    assert out.shape == expected.shape and np.abs(out - expected).max() <= 1


def test_tile_starts_cover_the_edge(monkeypatch):
    """The last tile is flush with the edge, so no strip is left out."""
    monkeypatch.setattr(lm, "TILE", 64)
    starts = lm._starts(150, 48)
    assert starts[0] == 0 and starts[-1] + 64 == 150


def test_unknown_model_is_refused():
    """Negative control: a model key not in the registry never loads anything."""
    with pytest.raises(lm.LocalModelError):
        lm.upscale_png(b"", "nope")


def test_checksum_mismatch_is_refused(tmp_path, monkeypatch):
    """Negative control: a file that is not the published one is not loaded."""
    monkeypatch.setattr(lm, "MODELS_DIR", tmp_path)
    model = lm.MODELS["realesrgan_x4plus"]
    (tmp_path / model.filename).write_bytes(b"not the model")
    lm._loaded.pop(model.key, None)
    with pytest.raises(lm.LocalModelError, match="checksum"):
        lm._load(model)


@pytest.mark.skipif(not lm.is_installed(lm.MODELS["realesrgan_x4plus"]), reason="model not downloaded")
def test_real_model_runs_on_this_machine():
    """Positive control on the real instrument: Real-ESRGAN loads (checksum verified) and makes a 4x PNG."""
    src = io.BytesIO()
    Image.new("RGB", (40, 30), (200, 100, 50)).save(src, "PNG")
    seen = []
    png, seconds = lm.upscale_png(src.getvalue(), "realesrgan_x4plus", lambda d, t: seen.append((d, t)))
    assert Image.open(io.BytesIO(png)).size == (160, 120) and seconds >= 0
    assert seen == [(1, 1)]


def test_tile_count():
    """One tile up to TILE pixels a side; past that, overlapping tiles with the last flush with the edge."""
    assert lm.tile_count(lm.TILE, lm.TILE) == 1
    assert lm.tile_count(1000, 1000) == 9  # starts 0, 480, 488 on each side
    assert lm.tile_count(1000, 300) == 3
