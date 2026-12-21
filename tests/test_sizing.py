"""The sizing planner: each mode's output size, each engine's factor, and the cases it must refuse."""

import pytest

from image_upscaler.sizing import FAL, LOCAL, PlanError, SizeRequest, plan


def test_fal_scale_mode_is_a_plain_multiple():
    """fal 2x of 1000x500 is 2000x1000, straight from the model with no resize."""
    p = plan(1000, 500, SizeRequest(mode="scale", scale=2), FAL)
    assert (p.model_scale, p.output_width, p.output_height, p.resized_after, p.passes) == (2, 2000, 1000, False, 1)


def test_local_2x_runs_the_4x_model_and_resizes_down():
    """The local models are 4x networks: 2x is made at 4x, then resized down (detail from the model)."""
    p = plan(1000, 500, SizeRequest(mode="scale", scale=2), LOCAL)
    assert (p.model_scale, p.output_width, p.output_height, p.resized_after) == (4, 2000, 1000, True)


def test_local_8x_takes_two_passes():
    """Past 4x the local engine runs a second pass (16x) and resizes to 8x."""
    p = plan(500, 400, SizeRequest(mode="scale", scale=8), LOCAL)
    assert (p.model_scale, p.passes, p.output_width, p.output_height) == (16, 2, 4000, 3200)


def test_scale_mode_refuses_an_unoffered_factor():
    """Negative control: 8x is not offered on fal, so it is refused rather than passed through."""
    with pytest.raises(PlanError):
        plan(1000, 500, SizeRequest(mode="scale", scale=8), FAL)


def test_width_mode_upscales_past_and_resizes_down():
    """2500 px wide from 1000 needs 2.5x: fal makes 3x, then it is resized to exactly 2500x1250."""
    p = plan(1000, 500, SizeRequest(mode="width", width_px=2500), FAL)
    assert (p.model_scale, p.output_width, p.output_height, p.resized_after) == (3, 2500, 1250, True)


def test_height_mode_keeps_the_shape():
    """A target height scales the width by the same factor."""
    p = plan(800, 1000, SizeRequest(mode="height", height_px=2000), FAL)
    assert (p.model_scale, p.output_width, p.output_height) == (2, 1600, 2000)


def test_target_not_larger_is_refused():
    """Negative control: asking for the same size or smaller is not an upscale."""
    with pytest.raises(PlanError, match="already"):
        plan(1000, 1000, SizeRequest(mode="width", width_px=900))


def test_fal_stops_at_4x_with_a_warning_but_local_goes_on():
    """10x: fal stops at 4x and says so; the local engine reaches it in two passes."""
    fal = plan(500, 500, SizeRequest(mode="width", width_px=5000), FAL)
    assert (fal.model_scale, fal.output_width) == (4, 2000) and fal.warning
    local = plan(500, 500, SizeRequest(mode="width", width_px=5000), LOCAL)
    assert (local.model_scale, local.passes, local.output_width, local.warning) == (16, 2, 5000, None)


def test_print_mode_fits_the_print_and_stamps_dpi():
    """A 1200x1600 image for a 12x16 in print at 300 DPI needs 3600x4800 at 300 DPI."""
    p = plan(1200, 1600, SizeRequest(mode="print", print_width_in=12, print_height_in=16, dpi=300), FAL)
    assert (p.model_scale, p.output_width, p.output_height, p.dpi, p.effective_dpi) == (3, 3600, 4800, 300, 300.0)


def test_print_mode_with_a_different_shape_fits_inside():
    """A square image on a 12x16 print is limited by the width: 3600x3600, nothing cropped."""
    p = plan(1000, 1000, SizeRequest(mode="print", print_width_in=12, print_height_in=16, dpi=300))
    assert (p.output_width, p.output_height) == (3600, 3600)


def test_print_mode_refuses_when_already_sharp_enough():
    """Negative control: an image already at 300 DPI for the print size needs no upscale."""
    with pytest.raises(PlanError, match="already prints"):
        plan(3600, 4800, SizeRequest(mode="print", print_width_in=12, print_height_in=16, dpi=300))


def test_output_pixel_limits_per_engine():
    """Negative control: 4x of 4000x4000 (256 MP) is past fal's limit but within this PC's; 16x of it is past both."""
    with pytest.raises(PlanError, match="megapixels"):
        plan(4000, 4000, SizeRequest(mode="scale", scale=4), FAL)
    assert plan(4000, 4000, SizeRequest(mode="scale", scale=4), LOCAL).output_width == 16000
    with pytest.raises(PlanError, match="megapixels"):
        plan(4000, 4000, SizeRequest(mode="scale", scale=8), LOCAL)
