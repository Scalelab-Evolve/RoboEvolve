"""ALOHA camera previews without writing a training dataset."""

from fractions import Fraction
from pathlib import Path

import torch


class EpisodeVideo:
    keys = tuple(f"sensor/{view}_camera/rgb" for view in ("head", "left", "right", "third_view"))

    def __init__(self, data, dt, episode, envs, *, third_view=False):
        if not third_view:
            self.keys = self.keys[:3]
        self.path = Path(data["path"]) / "video"
        self.path.mkdir(parents=True, exist_ok=True)
        self.stride = data["every_n_steps"]
        self.rate = Fraction(1 / (dt * self.stride)).limit_denominator(10000)
        self.start = episode * len(envs)
        self.streams = []
        self.last_step = None

    def capture(self, observation, envs, step, *, final=False):
        if self.last_step == step or (not final and (step - 1) % self.stride):
            return
        import av

        rgb = observation.read_many(self.keys, env_ids=envs)
        head, left, right = (rgb[key] for key in self.keys[:3])
        overview = rgb[self.keys[3]] if len(self.keys) == 4 else torch.zeros_like(right)
        top = torch.cat((head, left), dim=2)
        bottom = torch.cat((right, overview), dim=2)
        frames = torch.cat((top, bottom), dim=1).cpu().numpy()
        if not self.streams:
            for i in range(len(envs)):
                path = self.path / f"episode{self.start + i}.mp4"
                container = av.open(str(path), "w")
                stream = container.add_stream("libx264", rate=self.rate)
                stream.height, stream.width = frames.shape[1:3]
                stream.pix_fmt = "yuv420p"
                stream.thread_count = 1
                stream.options = {"preset": "veryfast", "crf": "20", "tune": "zerolatency"}
                self.streams.append((container, stream))
        for (container, stream), pixels in zip(self.streams, frames, strict=True):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        self.last_step = step

    def close(self):
        for container, stream in self.streams:
            for packet in stream.encode():
                container.mux(packet)
            container.close()
