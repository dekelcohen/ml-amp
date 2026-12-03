#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Local, human-facing rollouts alongside the canonical benchmark records."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from amp.agents.recording import BLOB_KEY
from amp.fs.safe_files import safe_copy, safe_read_bytes
from amp.trace.blobs import REF_RE

IMAGE_EXT = {"image/jpeg": "jpg", "image/jpg": "jpg", "image/png": "png",
             "image/webp": "webp", "image/gif": "gif"}


def _dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from _dicts(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _dicts(value)


def _model_calls(trace: Path, folder: Path) -> list[str]:
    problems = []
    frames: dict[str, str] = {}
    seen: set[str] = set()
    requests = []
    history: list[dict] = []
    system = tools = None
    try:
        lines = safe_read_bytes(trace / "agent.jsonl", trace.parent).splitlines()
    except FileNotFoundError:
        lines = []
        problems.append("agent trace missing")

    def frame(ref: str, source: dict, blob: dict) -> str | None:
        if ref not in frames:
            ext = IMAGE_EXT.get(source.get("media_type"))
            if not ext:
                return None
            data = safe_read_bytes(trace / ref, trace.parent)
            if ref.endswith(".gz"):
                data = gzip.decompress(data)
            if hashlib.sha256(data).hexdigest() != blob.get("sha256"):
                raise ValueError(f"image hash mismatch: {ref}")
            if not blob.get("b64"):
                data = base64.b64decode(data)
            name = f"images/{len(frames) + 1:04d}.{ext}"
            (folder / name).write_bytes(data)
            frames[ref] = name
        return frames[ref]

    def image_refs(content) -> list[str]:
        paths = []
        for block in _dicts(content):
            source = block.get("source")
            if block.get("type") != "image" or not isinstance(source, dict):
                continue
            blob = source.get(BLOB_KEY)
            if not isinstance(blob, dict):
                continue
            ref = blob.get("ref")
            if not isinstance(ref, str) or not REF_RE.fullmatch(ref):
                problems.append("invalid model input image reference")
                continue
            try:
                path = frame(ref, source, blob)
                if path is not None:
                    paths.append(path)
            except (OSError, ValueError) as e:
                problems.append(f"model input image {ref}: {e}")
        return paths

    def copy_blobs(event) -> None:
        for block in _dicts(event):
            ref = block.get("ref")
            if (not isinstance(ref, str) or not REF_RE.fullmatch(ref)
                    or ref in frames or ref in seen):
                continue
            seen.add(ref)
            dst = folder / ref
            dst.parent.mkdir(exist_ok=True)
            try:
                safe_copy(trace / ref, trace.parent, dst)
            except OSError as e:
                problems.append(f"trace blob {ref}: {e}")

    with (folder / "model_calls.jsonl").open("w", encoding="utf-8") as out, \
            (folder / "tool_calls.jsonl").open("w", encoding="utf-8") as tool_out:
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                problems.append("invalid line in agent trace")
                continue
            kind = event["kind"]
            if kind.startswith(("agent.tool.", "agent.official.cell", "agent.kernel.",
                                "agent.report")):
                tool_out.write(json.dumps(event) + "\n")
                continue
            if not kind.startswith(("agent.llm.", "agent.vdm.", "agent.run.")):
                continue
            data = event["data"]
            if kind == "agent.llm.request":
                history = history[:data["base"]] + data["messages"]
                system, tools = data.get("system", system), data.get("tools", tools)
                data.update(messages=history, recorded_base=data.pop("base"),
                            system=system, tools=tools)
                paths = list(dict.fromkeys(image_refs(history)))
            elif kind == "agent.vdm.request":
                paths = list(dict.fromkeys(image_refs(data["content"])))
            else:
                paths = None
            if paths is not None:
                requests.append({"kind": kind, "seq": event.get("seq"), "turn": data.get("turn"),
                                 "attempt": data.get("attempt"), "call": data.get("call"),
                                 "images": paths})
            out.write(json.dumps(event) + "\n")
            copy_blobs(event)
    for line in (folder / "tool_calls.jsonl").read_bytes().splitlines():
        copy_blobs(json.loads(line))
    for name in ("kernel.jsonl", "kernel.untrusted.jsonl", "server.jsonl", "gateway.jsonl"):
        dst = folder / "tool_trace" / name
        dst.parent.mkdir(exist_ok=True)
        try:
            safe_copy(trace / name, trace.parent, dst)
        except FileNotFoundError:
            continue
        except OSError as e:
            problems.append(f"tool trace {name}: {e}")
            continue
        for line in dst.read_bytes().splitlines():
            try:
                copy_blobs(json.loads(line))
            except ValueError:
                problems.append(f"invalid line in tool trace {name}")
    _write_json(folder / "image_manifest.json", {"blobs": frames, "requests": requests})
    return problems


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def publish(root: Path, ep_dir: Path, record: dict,
            video: Path | tuple[Path, ...] | None) -> list[str]:
    task, episode_id = record["task"], record["episode_id"]
    if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", part) for part in (task, episode_id)):
        raise ValueError("invalid task bundle path component")
    now = datetime.now(timezone.utc)
    success = record.get("success")
    outcome = "success" if success is True else "fail" if success is False else "unscored"
    parent = root / "tasks" / task
    parent.mkdir(parents=True, exist_ok=True)
    name = f"{now:%Y%m%dT%H%M%S.%fZ}_{outcome}_ep{record['episode']}_{episode_id}"
    with TemporaryDirectory(prefix=".bundle-", dir=parent) as tmp:
        folder = Path(tmp) / "episode"
        (folder / "images").mkdir(parents=True)
        problems = _model_calls(ep_dir / "trace", folder)
        videos = (video,) if isinstance(video, Path) else video or ()
        if not videos:
            problems.append("rollout video was not staged")
        for video_path in videos:
            try:
                safe_copy(video_path, root, folder / video_path.name)
            except OSError as e:
                problems.append(f"rollout video {video_path.name} unavailable: {e}")
        _write_json(folder / "result.json",
                    {**record, "bundled_at_utc": now.isoformat(), "bundle_warnings": problems})
        folder.rename(parent / name)
    return problems
