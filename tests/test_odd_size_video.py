"""#2328: an odd frame size saved with sound failed in libx264 (yuv420p needs
even sides): fit_to_model's `align` crop left restore_to_source 925 wide."""

import av
import numpy
import pytest
import torch
from PIL import Image

from dw.media_types import AudioVideo
from dw.result import Result
from dw.tasks.fit import fit_to_model, restore_to_source
from dw.writers import encode_video, frames_for_encoding


def decoded(path):
    with av.open(str(path)) as container:
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    return numpy.stack(frames)


def test_the_round_trip_of_an_aligned_letterbox_saves_with_sound(tmp_path):
    source = AudioVideo(
        numpy.full((9, 544, 960, 3), 0.5, numpy.float32), None, None, fps=24
    )
    fitted = fit_to_model(source, 544, 960, 9, mode="letterbox", align=32)
    restored = restore_to_source(fitted["video"], fitted["fit"], fps="source")
    assert restored.frames.shape[1:3] == (544, 925)
    paired = AudioVideo(
        restored.frames,
        numpy.zeros((2, 18000), numpy.float32),
        48000,
        fps=restored.fps,
    )
    path = tmp_path / "restored.mp4"

    Result({"content_type": "video/mp4"}).save_audio_video(
        paired, str(path), "video/mp4"
    )

    assert decoded(path).shape == (9, 544, 926, 3)


def _frames(form, height, width):
    array = numpy.full((5, height, width, 3), 200, numpy.uint8)
    if form == "tensor":
        return torch.from_numpy(array)
    if form == "float":
        return array.astype(numpy.float32) / 255.0
    if form == "pil":
        return [Image.fromarray(frame) for frame in array]
    if form == "chunks":
        return iter(torch.from_numpy(array).split(2))
    return frames_for_encoding(array.astype(numpy.float32) / 255.0)


@pytest.mark.parametrize("form", ["tensor", "float", "pil", "chunks", "encoding"])
@pytest.mark.parametrize("size", [(33, 48), (48, 33), (33, 49)])
def test_every_frame_form_is_written_at_even_sides(tmp_path, form, size):
    height, width = size
    path = tmp_path / "odd.mp4"

    encode_video(_frames(form, height, width), fps=8, output_path=str(path))

    out = decoded(path)
    assert out.shape == (5, height + height % 2, width + width % 2, 3)
    assert abs(float(out.mean()) - 200) < 3
