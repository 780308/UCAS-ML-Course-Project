"""Run the existing course profiler with a CUDA cleanup gate between clips.

Use only on an allocated device. This wrapper keeps the instructor's input
order, cache lookup, perception calls and batch-wide sampling unchanged.
A guard failure propagates past the runner's per-clip Exception handler.
Completed artifacts remain available to its normal resume logic.
"""

import gc
import json
from functools import wraps
from pathlib import Path
import os
import sys
from unittest.mock import patch

import profile_course


class ResourceStop(BaseException):
    """Stop the batch without advancing to another input."""


def memory(cuda):
    cuda.synchronize(0)
    free, total = cuda.mem_get_info(0)
    return dict(allocated=cuda.memory_allocated(0), reserved=cuda.memory_reserved(0),
                free=free, total=total)


def guarded(process_clip, cuda, stream):
    @wraps(process_clip)
    def call(config, source, clip_dir, *args):
        try:
            result = process_clip(config, source, clip_dir, *args)
        except cuda.OutOfMemoryError as exc:
            raise ResourceStop("CUDA OOM, stop this batch for inspection") from exc
        except Exception as exc:
            raise ResourceStop("Clip processing failed, inspect before continuing") from exc
        if not result["resumed"] and cuda.is_initialized():
            try:
                before = memory(cuda)
                collected = gc.collect()
                after_gc = memory(cuda)
                cuda.empty_cache()
                after = memory(cuda)
                stream.write(json.dumps({
                    "clip": clip_dir.name, "before": before, "collected": collected,
                    "after_gc": after_gc, "after": after,
                }) + "\n")
            except Exception as exc:
                raise ResourceStop("Could not verify CUDA cleanup") from exc
            if after["allocated"] > 2**30 or after["free"] < 21 * 2**30:
                raise ResourceStop("Insufficient headroom after cleanup")
        return result
    return call


def main():
    if not profile_course.GPU_SELECTOR.fullmatch(os.environ.get("CUDA_VISIBLE_DEVICES", "")):
        raise SystemExit("Select exactly one allocated GPU")
    sys.path.insert(0, str(profile_course.COURSE_DIR / "src"))
    import torch
    from spatial_pipeline import course

    # Pair this private diagnostic log with the profiler's exclusive output.
    if len(sys.argv) != 5 or sys.argv[1] != "--config" or sys.argv[3] != "--metrics":
        raise SystemExit("Expected --config CONFIG --metrics NEW_FILE")
    from spatial_pipeline.config import load_config

    config = load_config(Path(sys.argv[2]).resolve())
    receipt = Path(sys.argv[4]).resolve().with_suffix(".cleanup.jsonl")
    if any(receipt.is_relative_to(p) for p in (config.input_dir, config.output_dir)):
        raise SystemExit("Keep cleanup evidence outside both course directories")
    with receipt.open("x", encoding="utf-8", buffering=1) as stream:
        checked = guarded(course._process_clip, torch.cuda, stream)
        with patch.object(course, "_process_clip", checked):
            return profile_course.main()


if __name__ == "__main__":
    raise SystemExit(main())
