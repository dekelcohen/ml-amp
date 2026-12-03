import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from amp.robots.capgym.video import RolloutVideo


@unittest.skipUnless(importlib.util.find_spec("imageio_ffmpeg"), "CaP-X FFmpeg not installed")
class RolloutVideoTest(unittest.TestCase):
    def test_mp4_contains_all_frames_and_uses_control_rate(self):
        from imageio_ffmpeg import read_frames

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout_0.mp4"
            with RolloutVideo(path, fps=20) as video:
                video.append(np.full((32, 32, 3), 10, dtype=np.uint8))
                video.append(np.full((32, 32, 3), 240, dtype=np.uint8))
                self.assertFalse(path.exists())
                video.finish()
                self.assertTrue(path.is_file())
            with_frames = read_frames(str(path))
            try:
                meta = next(with_frames)
                frames = list(with_frames)
            finally:
                with_frames.close()
            self.assertEqual(meta["fps"], 20)
            self.assertEqual(len(frames), 2)
            self.assertLess(np.frombuffer(frames[0], dtype=np.uint8).mean(), 25)
            self.assertGreater(np.frombuffer(frames[1], dtype=np.uint8).mean(), 225)

    def test_failed_rollout_publishes_no_partial_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "changed shape"):
                with RolloutVideo(Path(tmp) / "rollout_0.mp4", fps=20) as video:
                    video.append(np.zeros((32, 32, 3), dtype=np.uint8))
                    video.append(np.zeros((16, 16, 3), dtype=np.uint8))
            self.assertEqual(list(Path(tmp).iterdir()), [])
