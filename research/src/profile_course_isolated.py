"""Profile whole course MP4s with one fresh Python process per cache miss.

The caller holds the instructor's output lock. Its ordinary course loop still
orders inputs, computes clip keys, handles cache hits and samples all tasks once.
Only complete, preverified 30 s MP4s are supported by this diagnostic wrapper.
"""

from functools import wraps
import logging
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import profile_course as profile


class BatchStop(BaseException):
    """Propagate a failed worker past the per-clip exception handler."""


def monitor():
    import torch
    from spatial_pipeline import course
    from spatial_pipeline.config import load_config

    # Invoked only by the lock-holding parent. CUDA lives in this worker.
    config_path, source, target, metrics = map(Path, sys.argv[2:])
    cfg = load_config(config_path)
    if cfg.pipeline != "course" or cfg.device != "cuda:0" or cfg.clip_duration_s != 30:
        raise ValueError("Expected the single-card 30 s course protocol")
    if (source.resolve().parent != cfg.input_dir or source.suffix.lower() != ".mp4"
            or course.video_duration(source) != 30 or target.is_symlink()):
        raise ValueError("Unsupported input or target")
    key = course._digest([course.file_sha256(source), 0.0, 30.0, course._perception_key(cfg)])[:24]
    if target != cfg.output_dir / "clips" / ("clip_" + key) or course._completed(target):
        raise ValueError("Wrong clip key or unexpected completed cache")
    if any(metrics.resolve().is_relative_to(p) for p in (cfg.input_dir, cfg.output_dir)):
        raise ValueError("Keep metrics outside the course directories")
    if torch.cuda.device_count() != 1:
        raise ValueError("Expected one visible GPU")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with metrics.open("x", encoding="utf-8", buffering=1) as stream:
        profiler = profile.Profiler(cfg.output_dir, stream)
        profiler.cuda = torch.cuda
        profiler.reset_peaks = torch.cuda.reset_peak_memory_stats
        from spatial_pipeline import pipeline
        stage = pipeline._stage

        def measure(function, *args):
            return profiler.call(function.__name__, stage, function, *args)

        with patch.object(pipeline, "_stage", measure), \
                patch.object(torch.cuda, "reset_peak_memory_stats", profiler.observe_reset):
            profiler.call("clip", course._process_clip, cfg, source, target, 0.0, 30.0, 30.0,
                          clip=target.name)
        if profiler.write_error is not None:
            raise profiler.write_error


def isolated(course, config_path, directory):
    original = course._process_clip

    @wraps(original)
    def run(cfg, source, target, start, end, duration):
        try:
            if course._completed(target) is not None:
                return original(cfg, source, target, start, end, duration)
            if (start, end, duration) != (0.0, 30.0, 30.0):
                raise ValueError("Only unsplit course clips are supported")
            metrics = directory / (target.name + ".jsonl")
            command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()),
                       "--worker", str(config_path), str(source), str(target), str(metrics)]
            subprocess.run(command, check=True)
            ready = course._completed(target)
            if ready is None or ready["video_sha256"] != course.file_sha256(source):
                raise ValueError("Worker returned an incomplete or different clip")
            return ready | {"resumed": False}
        except Exception as exc:
            raise BatchStop("Inspect the worker log before continuing") from exc
    return run


def main():
    if not profile.GPU_SELECTOR.fullmatch(os.environ.get("CUDA_VISIBLE_DEVICES", "")):
        raise SystemExit("Select one allocated GPU")
    sys.path.insert(0, str(profile.COURSE_DIR / "src"))
    if sys.argv[1:2] == ["--worker"]:
        return monitor()
    if len(sys.argv) != 5 or sys.argv[1] != "--config" or sys.argv[3] != "--metrics":
        raise SystemExit("Expected --config CONFIG --metrics NEW_FILE")
    from spatial_pipeline import course
    from spatial_pipeline.config import load_config

    config_path = Path(sys.argv[2]).resolve()
    cfg = load_config(config_path)
    receipts = Path(sys.argv[4]).resolve().with_suffix(".workers")
    if any(receipts.is_relative_to(p) for p in (cfg.input_dir, cfg.output_dir)):
        raise SystemExit("Keep worker logs outside both course directories")
    receipts.mkdir()
    with patch.object(course, "_process_clip", isolated(course, config_path, receipts)):
        return profile.main()


if __name__ == "__main__":
    raise SystemExit(main())
