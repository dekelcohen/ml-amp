import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from amp.eval.task_bundle import publish


def event(kind, seq, **data):
    return {"kind": kind, "seq": seq, "data": data}


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class TaskBundleTest(unittest.TestCase):
    def test_expands_prompts_and_exports_only_sent_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = root / "episode"
            trace = ep / "trace"
            blobs = trace / "blobs"
            blobs.mkdir(parents=True)

            def put(data, ext):
                sha = hashlib.sha256(data).hexdigest()
                path = blobs / f"{sha}.{ext}"
                path.write_bytes(data)
                return {"ref": f"blobs/{path.name}", "sha256": sha}

            def image(data):
                return {"type": "image", "source": {"media_type": "image/jpeg",
                        "data_blob": {**put(data, "jpg"), "b64": True}}}

            sent, unsent = image(b"sent camera"), image(b"other camera")
            system = put(b'[{"type":"text","text":"System prompt"}]', "json")
            msg = {"role": "user", "content": [{"type": "text", "text": "Point here"}, sent]}
            requests = [
                event("agent.llm.request", 1, base=0, messages=[msg], system=system),
                event("agent.tool.call", 2, id="t1", input={"code": "show(image)"}),
                event("agent.tool.result", 3, id="t1", stdout="done", content=[unsent]),
                event("agent.llm.response", 4, content=[{"type": "text", "text": "Done"}]),
                event("agent.llm.request", 5, base=1, messages=[]),
                event("agent.llm.request", 6, base=0, messages=[]),
                event("agent.vdm.request", 7, content=[sent], call=1),
            ]
            (trace / "agent.jsonl").write_text("".join(json.dumps(e) + "\n" for e in requests))
            mark = event("harness.amp1_basic.checkpoint", 1, stage="inputs_ready")
            (trace / "kernel.untrusted.jsonl").write_text(json.dumps(mark) + "\n")
            video = root / "rollout_0.mp4"
            video.write_bytes(b"staged rollout")
            self.assertEqual(publish(root, ep, dict(task="cube_lifting", episode=0,
                                                   episode_id="abc", success=True), video), [])
            bundle, = (root / "tasks/cube_lifting").iterdir()
            self.assertRegex(bundle.name, r"^\d{8}T\d{6}\.\d{6}Z_success_ep0_abc$")
            self.assertEqual((bundle / video.name).read_bytes(), video.read_bytes())
            logged = read_lines(bundle / "model_calls.jsonl")
            self.assertEqual(logged[2]["data"]["messages"], [msg])
            self.assertEqual(logged[2]["data"]["system"], system)
            self.assertEqual((bundle / system["ref"]).read_bytes(),
                             (trace / system["ref"]).read_bytes())
            self.assertEqual([e["seq"] for e in read_lines(bundle / "tool_calls.jsonl")], [2, 3])
            self.assertEqual(read_lines(bundle / "tool_trace/kernel.untrusted.jsonl"), [mark])
            frame, = (bundle / "images").iterdir()
            self.assertEqual(frame.read_bytes(), b"sent camera")
            manifest = json.loads((bundle / "image_manifest.json").read_bytes())
            image_path = frame.relative_to(bundle).as_posix()
            self.assertEqual([r["images"] for r in manifest["requests"]],
                             [[image_path], [image_path], [], [image_path]])

    def test_unscored_interruption_keeps_bundle_without_video_or_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = root / "episode"
            ep.mkdir()
            warnings = publish(root, ep, dict(task="spill_wipe", episode=1,
                                              episode_id="abc", success=None), None)
            bundle, = (root / "tasks/spill_wipe").iterdir()
            self.assertIn("_unscored_ep1_", bundle.name)
            self.assertEqual(warnings, ["agent trace missing", "rollout video was not staged"])
            self.assertEqual(json.loads((bundle / "result.json").read_bytes())["bundle_warnings"],
                             warnings)

    def test_bundles_all_staged_camera_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep = root / "episode"
            ep.mkdir()
            videos = tuple(root / f"{camera}.mp4" for camera in ("head", "left", "right"))
            for video in videos:
                video.write_bytes(video.name.encode())
            warnings = publish(root, ep, {"task": "align_blocks", "episode": 0,
                                          "episode_id": "abc", "success": False}, videos)
            bundle, = (root / "tasks/align_blocks").iterdir()
            self.assertEqual(warnings, ["agent trace missing"])
            self.assertEqual({p.name: p.read_bytes() for p in bundle.glob("*.mp4")},
                             {p.name: p.read_bytes() for p in videos})
