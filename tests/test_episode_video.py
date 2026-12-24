"""Check sampling and camera order on decoded video, without launching a simulator."""
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch

from plugin.eval.common.video import EpisodeVideo


@pytest.mark.parametrize("stride, dt", [(6, 1 / 60), (2, 1 / 20)])
@pytest.mark.parametrize("tail", [0, 1])
@pytest.mark.parametrize("third_view", [False, True])
def test_preview_keeps_final_frame_once(tmp_path, stride, dt, tail, third_view):
    def read(keys, *, env_ids):
        assert env_ids == [0]
        levels = {"sensor/head_camera/rgb": 20, "sensor/left_camera/rgb": 65, "sensor/right_camera/rgb": 105}
        if third_view:
            levels["sensor/third_view_camera/rgb"] = 115
        return {key: torch.full((1, 32, 32, 3), levels[key] + 10 * step, dtype=torch.uint8) for key in keys}

    observation = SimpleNamespace(read_many=read)
    video = EpisodeVideo({"path": tmp_path, "every_n_steps": stride}, dt, 0, [0], third_view=third_view)
    last = 1 + 2 * stride + tail
    try:
        for step in range(1, last + 1):
            video.capture(observation, [0], step)
        video.capture(observation, [0], last, final=True)
    finally:
        video.close()

    path, = (tmp_path / "video").iterdir()
    assert path.name == "episode0.mp4"
    expected = [1, 1 + stride, 1 + 2 * stride]
    if tail:
        expected.append(last)
    with av.open(str(path)) as source:
        assert source.streams.video[0].average_rate == 10
        for frame, step in zip(source.decode(video=0), expected, strict=True):
            pixels = frame.to_ndarray(format="rgb24")
            assert pixels.shape == (64, 64, 3)
            # Allow for lossy YUV conversion.
            tiles = pixels.reshape(2, 32, 2, 32, 3).mean(axis=(1, 3, 4))
            overview = 115 + 10 * step if third_view else 0
            np.testing.assert_allclose(tiles, [[20 + 10 * step, 65 + 10 * step], [105 + 10 * step, overview]], atol=4)
