"""Stream CaP-Gym RGB observations to a per-episode MP4."""

from pathlib import Path

import numpy as np


class RolloutVideo:
    def __init__(self, path: Path, fps: float):
        self.path = path
        self.pending = path.with_name(f".{path.stem}.partial.mp4")
        self.fps = fps
        self.writer = None
        self.shape = None
        self.published = False

    def __enter__(self):
        return self

    def append(self, rgb: np.ndarray) -> None:
        if self.writer is None:
            from imageio_ffmpeg import write_frames

            height, width, _ = rgb.shape
            self.shape = rgb.shape
            self.writer = write_frames(
                str(self.pending), (width, height), fps=self.fps, codec="libx264",
                macro_block_size=2, ffmpeg_timeout=10,
                output_params=["-movflags", "+faststart", "-threads", "1"],
            )
            self.writer.send(None)
        if rgb.shape != self.shape:
            raise ValueError(f"rollout camera changed shape: {self.shape} -> {rgb.shape}")
        self.writer.send(np.ascontiguousarray(rgb, dtype=np.uint8))

    def finish(self) -> None:
        if self.published:
            return
        if self.writer is None:
            raise RuntimeError(f"no rollout video encoded for {self.path}")
        writer, self.writer = self.writer, None
        writer.close()
        if not self.pending.is_file() or self.pending.stat().st_size == 0:
            raise RuntimeError(f"no rollout video encoded for {self.path}")
        self.pending.replace(self.path)
        self.published = True

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.finish()
            elif self.writer is not None:
                self.writer.close()
        finally:
            self.pending.unlink(missing_ok=True)
