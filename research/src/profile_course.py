"""Profile the unmodified course runner on one visible CUDA device.

CUDA peaks are absolute PyTorch allocator bytes for logical cuda:0. A null
peak means no measurement was available. The sampler never initializes CUDA.
Disk deltas count regular files under output_dir, excluding links and counting
hard links once. Allocated bytes use st_blocks in 512-byte units. Deltas capture
net change at the boundary and can include logs and dataset staging files.
Parent rows include their children and some profiling overhead. Do not sum them.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import runpy
import stat
import sys
import time
from unittest.mock import patch


COURSE_DIR = Path(__file__).resolve().parents[2] / "spatial_pipeline"
GPU_SELECTOR = re.compile(
    r"[0-9]+|GPU-[a-fA-F0-9][a-fA-F0-9-]*|"
    r"MIG-(?:GPU-)?[a-fA-F0-9][a-fA-F0-9-]*(?:/[0-9]+/[0-9]+)?"
)


def disk_usage(root):
    apparent = allocated = 0
    seen = set()
    pending = [root] if root.exists() else []
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    pending.append(entry.path)
                elif stat.S_ISREG(info.st_mode):
                    key = (info.st_dev, info.st_ino)
                    if key not in seen:
                        seen.add(key)
                        apparent += info.st_size
                        allocated += info.st_blocks * 512
    return apparent, allocated


class Profiler:
    def __init__(self, output, stream):
        self.output = output
        self.stream = stream
        self.active = []
        self.cuda = None
        self.reset_peaks = None
        self.write_error = None

    def _disk(self, row):
        try:
            return disk_usage(self.output)
        except OSError as error:
            row["disk_measurement_error"] = str(error)
            return None

    def _initialized(self):
        return self.cuda is not None and self.cuda.is_initialized()

    def _capture_cuda(self, synchronize):
        if not self.active or not self._initialized():
            return
        if synchronize:
            try:
                self.cuda.synchronize(0)
            except Exception as error:
                for row in self.active:
                    row["cuda_measurement_error"] = f"synchronize: {error}"
        try:
            readings = {
                "cuda_peak_allocated_bytes": self.cuda.max_memory_allocated(0),
                "cuda_peak_reserved_bytes": self.cuda.max_memory_reserved(0),
            }
            for row in self.active:
                for key, value in readings.items():
                    row[key] = max(row[key] or 0, value)
        except Exception as error:
            for row in self.active:
                row["cuda_measurement_error"] = f"read peaks: {error}"

    def observe_reset(self, *args, **kwargs):
        # SAM 3.1 resets its own allocator peaks inside the tracking call.
        self._capture_cuda(synchronize=False)
        return self.reset_peaks(*args, **kwargs)

    def call(self, name, function, *args, clip=None, returns_exit_code=False, **kwargs):
        if clip is None and self.active:
            clip = self.active[-1]["clip"]
        row = {
            "stage": name,
            "depth": len(self.active),
            "clip": clip,
            "status": "completed",
            "cuda_initialized_at_start": self._initialized(),
            "cuda_peak_allocated_bytes": None,
            "cuda_peak_reserved_bytes": None,
            "disk_apparent_delta_bytes": None,
            "disk_allocated_delta_bytes": None,
        }
        before = self._disk(row)
        self._capture_cuda(synchronize=True)
        if row["cuda_initialized_at_start"]:
            try:
                if not self.active:
                    self.cuda.synchronize(0)
                self.reset_peaks(0)
            except Exception as error:
                row["cuda_measurement_error"] = f"start measurement: {error}"
        self.active.append(row)
        row["started_at"] = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        try:
            result = function(*args, **kwargs)
            if returns_exit_code:
                row["exit_code"] = result
                if result:
                    row["status"] = "failed"
            if name == "clip":
                row["resumed"] = result["resumed"]
            return result
        except BaseException as error:
            row["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            row["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            self._capture_cuda(synchronize=True)
            row["elapsed_seconds"] = time.perf_counter() - started
            row["finished_at"] = datetime.now(timezone.utc).isoformat()
            row["cuda_initialized_at_end"] = self._initialized()
            self.active.pop()
            after = self._disk(row)
            if before is not None and after is not None:
                row["disk_apparent_delta_bytes"] = after[0] - before[0]
                row["disk_allocated_delta_bytes"] = after[1] - before[1]
            try:
                self.stream.write(json.dumps(row) + "\n")
            except OSError as error:
                if self.write_error is None:
                    self.write_error = error
                    print(f"Cannot write course metrics: {error}", file=sys.stderr)


def run_course_entry(config_path, profiler):
    import torch
    from spatial_pipeline import course, pipeline

    profiler.cuda = torch.cuda
    profiler.reset_peaks = torch.cuda.reset_peak_memory_stats
    original_stage = pipeline._stage
    original_clip = course._process_clip

    def stage(function, *args):
        return profiler.call(function.__name__, original_stage, function, *args)

    def clip(config, source, clip_dir, *args):
        return profiler.call("clip", original_clip, config, source, clip_dir, *args, clip=clip_dir.name)

    def measure(function, name):
        def measured(*args, **kwargs):
            return profiler.call(name, function, *args, **kwargs)
        return measured

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(pipeline, "_stage", stage))
        hooks.enter_context(patch.object(torch.cuda, "reset_peak_memory_stats", profiler.observe_reset))
        hooks.enter_context(patch.object(course, "_process_clip", clip))
        for attribute, label in (
            ("video_duration", "video_duration"), ("_build_dataset", "dataset_build"),
            ("generate", "qa_generate"), ("write_sharegpt", "training_export"),
        ):
            hooks.enter_context(patch.object(course, attribute, measure(getattr(course, attribute), label)))
        course_main = runpy.run_path(str(COURSE_DIR / "run_pipeline.py"))["main"]
        return course_main(["--config", str(config_path)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path, help="Course pipeline YAML")
    parser.add_argument("--metrics", required=True, type=Path, help="New JSONL file outside output_dir and input_dir")
    args = parser.parse_args(argv)
    if not GPU_SELECTOR.fullmatch(os.environ.get("CUDA_VISIBLE_DEVICES", "")):
        parser.error("CUDA_VISIBLE_DEVICES must explicitly select one allocated GPU")

    config_path = args.config.expanduser().resolve()
    metrics_path = args.metrics.expanduser().absolute()
    sys.path.insert(0, str(COURSE_DIR / "src"))
    from spatial_pipeline.config import load_config

    config = load_config(config_path)
    if config.pipeline != "course":
        parser.error("--config must select pipeline: course")
    if any(metrics_path.resolve().is_relative_to(path) for path in (config.output_dir, config.input_dir)):
        parser.error("--metrics must be outside output_dir and input_dir")
    os.chdir(COURSE_DIR)
    with metrics_path.open("x", encoding="utf-8", buffering=1) as stream:
        profiler = Profiler(config.output_dir, stream)
        status = profiler.call("course_run", run_course_entry, config_path, profiler, returns_exit_code=True)
    return status or int(profiler.write_error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
