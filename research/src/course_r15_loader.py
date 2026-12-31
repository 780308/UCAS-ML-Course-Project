"""Trace the course's CPU SFT inputs on one generated video, before any model call."""

import argparse
import ast
import contextlib
import functools
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace


TEACHER = "6d4537e3f816eb92e941a938a8d62a515fa4deb1"
YAML_SHA = "1735d13931a688f82a432c6ad82799bf11cd5cf93af8c7279a579946383b4404"
EVAL_SHA = "7e30b1959f36321c1b3c16411d9ca6ae0c7897437285554ecc9d551bbb536e10"
WIDTH, HEIGHT, FRAMES, FPS = 1280, 720, 450, 15
INDICES = [0, 64, 128, 192, 256, 320, 384, 449]
MARKERS = ["R15ShortAlpha", "R15ShortBravo", "R15LongCharlie"]
ANSWERS = ["R15AnswerApple", "R15AnswerBanana", "R15AnswerCherry"]
TAIL = "R15TruncationTail"
IGNORE = -100
QWEN_TURN_END = "<|im_end|>"
TOKEN_METADATA_HOOKS = ("_get_qwen_video_grid_metadata", "_get_video_token_metadata", "_get_mm_token_metadata")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def configure_cpu(cache):
    os.umask(0o077)
    # Set before importing any training or Hugging Face runtime modules.
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(cache),
        HF_HUB_CACHE=str(cache / "hub"),
        HF_DATASETS_CACHE=str(cache / "datasets"),
        TRANSFORMERS_CACHE=str(cache / "transformers"),
        XDG_CACHE_HOME=str(cache / "xdg"),
        TMPDIR=str(cache.parent),
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    sys.dont_write_bytecode = True


def require_cpu():
    import torch

    torch.set_num_threads(2)
    require(torch.cuda.device_count() == 0, "CPU-only execution is required.")


def synthetic_rows():
    questions = [
        "Which synthetic code belongs here?",
        "Which synthetic code belongs to the second prompt on this very same video? Reply once.",
        "pulse" + " pulse" * 8191 + " " + TAIL,
    ]
    return [
        {
            "messages": [
                {"role": "user", "content": f"<video>\n{marker} {question}"},
                {"role": "assistant", "content": answer},
            ],
            "videos": ["videos/numbered.mp4"],
        }
        for marker, question, answer in zip(MARKERS, questions, ANSWERS, strict=True)
    ]


def make_fixture(folder):
    import av
    import numpy as np

    folder.mkdir()
    (folder / "videos").mkdir()
    path = folder / "videos/numbered.mp4"
    image = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    bg = (37, 81, 162)
    with av.open(str(path), "w") as container:
        stream = container.add_stream(
            "libx264", rate=FPS, options={"preset": "veryfast", "crf": "16", "threads": "2", "bf": "2"}
        )
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        for index in range(FRAMES):
            image[:] = bg
            # Black/white markers at two distant rows encode index and its inverse.
            for bit in range(9):
                x = 100 + bit * 120
                white = (index >> bit) & 1
                image[120:220, x-40:x+40] = 240 if white else 16
                image[500:600, x-40:x+40] = 16 if white else 240
            image[300:425, 32+2*index:96+2*index] = (190, 112, 39)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    write_json(folder / "train.json", synthetic_rows())
    write_json(folder / "dataset_info.json", {
        "spatial_qa": {
            "file_name": "train.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "videos": "videos"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
        },
    })
    return path


def frame_id(rgb):
    h, w = rgb.shape[:2]
    index = 0
    for bit in range(9):
        x = round((100 + bit * 120) / WIDTH * w)
        a, b = (float(rgb[round(y / HEIGHT * h), x].mean()) for y in (170, 550))
        if min(a, b) >= 80 or max(a, b) <= 170:
            return None
        index |= int(a > b) << bit
    return index if index < FRAMES else None


def rgb_receipt(image):
    import numpy as np

    rgb = np.asarray(image)
    if rgb.ndim == 3 and rgb.shape[0] == 3 and rgb.shape[-1] != 3:
        rgb = np.moveaxis(rgb, 0, -1)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        return None
    return {
        "id": frame_id(rgb), "size": [rgb.shape[1], rgb.shape[0]],
        "rgb_sha256": sha(rgb.tobytes()), "layout": "HWC RGB uint8",
    }


def clock_entry(frame):
    return {
        "pts": frame.pts,
        "time_base": str(frame.time_base) if frame.time_base is not None else None,
        "seconds": frame.time,
        "corrupt": bool(frame.is_corrupt),
    }


def reference_clock(path):
    import av

    clock, resized = [], []
    # This independently validates presentation order by reading the pixel markers.
    size = (684, 384)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        require(
            (stream.frames, stream.average_rate, stream.duration * stream.time_base, stream.width, stream.height)
            == (FRAMES, FPS, 30, WIDTH, HEIGHT),
            "Generated stream does not have the registered movie header.",
        )
        for index, frame in enumerate(container.decode(stream)):
            entry = clock_entry(frame)
            image = frame.to_image()
            pixels = rgb_receipt(image)
            require(pixels["id"] == index and not entry["corrupt"], f"Invalid frame marker at {index}.")
            clock.append({**entry, **pixels})
            if index in INDICES:
                resized.append(rgb_receipt(image.resize(size)))
    require(len(clock) == FRAMES, "Decoded frame count differs from the header.")
    for index, entry in enumerate(clock):
        require(
            math.isclose(entry["seconds"] - clock[0]["seconds"], index / FPS, abs_tol=1e-6, rel_tol=0),
            f"Unexpected presentation time at frame {index}.",
        )
    return clock, resized


def teacher_function(path, name):
    """Load the unchanged function without importing its unused model/PEFT code."""
    import av
    import numpy as np
    import torch

    source = path.read_bytes()
    require(sha(source) == EVAL_SHA, "Teacher eval.py checksum mismatch.")
    namespace = {"av": av, "np": np, "torch": torch, "math": math, "FRAMES": 8, "MAX_PIXELS": 263424}
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def tensor_receipt(value):
    import torch

    value = value.detach().cpu().contiguous()
    return {
        "shape": list(value.shape), "dtype": str(value.dtype),
        "sha256": sha(value.reshape(-1).view(torch.uint8).numpy().tobytes()),
    }


def receipt(value):
    import numpy as np
    import torch

    if isinstance(value, torch.Tensor):
        record = tensor_receipt(value)
        if value.numel() <= 32:
            record["values"] = value.tolist()
        return record
    if isinstance(value, np.ndarray):
        return receipt(torch.as_tensor(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): receipt(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [receipt(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "to_dict"):
        return receipt(value.to_dict())
    return {"unobserved_type": type(value).__name__}


def media_receipt(media):
    import numpy as np
    import torch
    from PIL import Image

    if isinstance(media, Image.Image):
        return rgb_receipt(media)
    if isinstance(media, (torch.Tensor, np.ndarray)):
        if media.ndim == 3:
            return rgb_receipt(media)
        if media.ndim in (4, 5):
            return [media_receipt(item) for item in media]
    if isinstance(media, (tuple, list)):
        return [media_receipt(item) for item in media]
    return {"unobserved_type": type(media).__name__}


def find_marker(value):
    if isinstance(value, str):
        return next((marker for marker in MARKERS if marker in value), None)
    if isinstance(value, Mapping):
        value = value.values()
    elif not isinstance(value, (tuple, list)):
        return None
    for item in value:
        marker = find_marker(item)
        if marker:
            return marker
    return None


class Observer:
    """Inherit hooks through fork and log each process to its own file."""

    def __init__(self, directory):
        self.directory = directory
        self.phase = "prepare"
        self.row = None
        self.sample_indices = set(INDICES)
        self.retained_pixels = None
        self.undo = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for owner, name, original, defined_here in reversed(self.undo):
            if defined_here:
                setattr(owner, name, original)
            else:
                delattr(owner, name)

    @contextlib.contextmanager
    def example(self, marker):
        previous = self.row
        self.row = marker or previous
        try:
            yield
        finally:
            self.row = previous

    def log(self, event, **data):
        entry = {"phase": self.phase, "row": self.row, "event": event, **data}
        with (self.directory / f"trace-{os.getpid()}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, allow_nan=False) + "\n")

    def patch(self, owner, name, hook):
        if not hasattr(owner, name):
            return False
        original = getattr(owner, name)
        self.undo.append((owner, name, vars(owner).get(name), name in vars(owner)))

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            return hook(original, args, kwargs)

        # Native video sampler helpers may be declared static methods.
        if isinstance(inspect.getattr_static(owner, name), staticmethod):
            wrapped = staticmethod(wrapped)
        setattr(owner, name, wrapped)
        return True

    def video_processor(self, name, call, args, kwargs):
        processor = args[0]
        media = kwargs.get("videos", args[1] if len(args) > 1 else None)
        before = media_receipt(media)
        output = call(*args, **kwargs)
        if "pixel_values_videos" in output:
            if self.phase == "teacher_eval":
                self.retained_pixels = output["pixel_values_videos"]
            attrs = ("patch_size", "temporal_patch_size", "merge_size", "do_sample_frames", "size")
            self.log(
                name, media=before,
                kwargs=receipt({k: v for k, v in kwargs.items() if k not in {"images", "videos"}}),
                processor=receipt({k: getattr(processor, k, None) for k in attrs}),
                source=identify(type(processor)), output=receipt(output),
            )
        return output

    def preprocess_video(self, call, args, kwargs):
        result = call(*args, **kwargs)
        if "video_grid_thw" in result:
            media = kwargs.get("videos", args[1] if len(args) > 1 else None)
            self.log("video_preprocess", media=media_receipt(media), output=receipt(result))
        return result

    def plugin(self, name, call, args, kwargs):
        with self.example(find_marker(args[1:]) or find_marker(kwargs)):
            result = call(*args, **kwargs)
            if name == "_regularize_videos" and isinstance(result, Mapping):
                info = {k: v for k, v in result.items() if k != "videos"}
                self.log(name, media=media_receipt(result.get("videos")), info=receipt(info))
            elif name in ("get_mm_inputs", "_get_mm_inputs", "_get_video_sample_indices", *TOKEN_METADATA_HOOKS):
                self.log(name, output=receipt(result))
                if name == "_get_video_sample_indices":
                    self.sample_indices = set(INDICES) | {int(index) for index in result}
            elif name == "process_messages":
                self.log(name, rendered=receipt(result))
            return result

    def encode(self, call, args, kwargs):
        with self.example(find_marker(args[1:]) or find_marker(kwargs)):
            result = call(*args, **kwargs)
            self.log("sft_encode", lengths=[len(items) for items in result])
            return result

    def template(self, call, args, kwargs):
        result = call(*args, **kwargs)
        self.log("encode_multiturn", token_counts=[[len(src), len(tgt)] for src, tgt in result])
        return result

    def open_video(self, known, call, args, kwargs):
        obj = call(*args, **kwargs)
        path = args[0] if args else kwargs.get("file")
        if isinstance(path, (str, Path)) and Path(path).resolve() == known:
            return ObservedContainer(obj, self)
        return obj


class ObservedContainer:
    def __init__(self, container, observer):
        self.container = container
        self.observer = observer
        self.index = 0

    def __getattr__(self, attr):
        return getattr(self.container, attr)

    @property
    def streams(self):
        streams = self.container.streams
        for stream in streams.video:
            self.observer.log(
                "av_video_header", frames=stream.frames, width=stream.width, height=stream.height,
                average_rate=str(stream.average_rate), time_base=str(stream.time_base),
                duration_seconds=float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None else None,
            )
        return streams

    def __enter__(self):
        self.container.__enter__()
        return self

    def __exit__(self, *args):
        return self.container.__exit__(*args)

    def decode(self, *args, **kwargs):
        decoded = []
        try:
            for frame in self.container.decode(*args, **kwargs):
                decoded.append(self.record(frame))
                yield frame
        finally:
            self.observer.log("av_decode", frames=decoded)

    def demux(self, *args, **kwargs):
        for packet in self.container.demux(*args, **kwargs):
            yield ObservedPacket(packet, self)

    def record(self, frame):
        entry = {"ordinal": self.index, **clock_entry(frame)}
        if self.index in self.observer.sample_indices:
            entry["pixels"] = rgb_receipt(frame.to_image())
        self.index += 1
        return entry


class ObservedPacket:
    def __init__(self, packet, container):
        self.packet = packet
        self.container = container

    def __getattr__(self, attr):
        return getattr(self.packet, attr)

    def decode(self):
        frames = self.packet.decode()
        if frames:
            self.container.observer.log("av_packet_decode", frames=[self.container.record(frame) for frame in frames])
        return frames


def identify(obj):
    path = Path(inspect.getsourcefile(obj) or inspect.getfile(obj)).resolve()
    return {"symbol": f"{obj.__module__}.{obj.__qualname__}", "file": str(path), "sha256": file_sha(path)}


def events(folder):
    return [
        json.loads(line)
        for file in sorted(folder.glob("trace-*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
    ]


def rgb_frames(item):
    if isinstance(item, list):
        return [frame for child in item for frame in rgb_frames(child)]
    if isinstance(item, dict) and "rgb_sha256" in item:
        return [item]
    return []


def teacher_eval(processor, video, eval_path, folder, resized):
    folder.mkdir()
    native = processor.video_processor
    with Observer(folder) as trace:
        trace.phase = "teacher_eval"
        trace.patch(type(native), "__call__", functools.partial(trace.video_processor, "processor_video"))
        pixels, grid, seconds = teacher_function(eval_path, "prepare_video")(processor, video)
    [event] = [event for event in events(folder) if event["event"] == "processor_video"]
    require(rgb_frames(event["media"]) == resized, "Teacher processor-entry RGB differs from the independent fixture receipt.")
    return (trace.retained_pixels, pixels), {
        "processor_input": resized, "grid_thw": grid.tolist(), "seconds_per_grid": seconds,
        "pixels": tensor_receipt(pixels), "processor_call": event,
    }


def model_files(model):
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    require(
        config.get("model_type") == "qwen2_5_vl"
        and config.get("architectures") == ["Qwen2_5_VLForConditionalGeneration"]
        and text.get("hidden_size") == 2048 and text.get("num_hidden_layers") == 36,
        "The mounted model config does not satisfy the teacher's 3B identity check.",
    )
    files = {
        entry.name: file_sha(entry)
        for entry in model.iterdir()
        if entry.is_file() and (
            re.fullmatch(r"(.*config.*\.json|tokenizer.*|vocab\.json|merges\.txt|chat_template.*|added_tokens\.json|special_tokens_map\.json)", entry.name)
            and not entry.name.endswith(".safetensors")
        )
    }
    require(any("processor" in name for name in files), "Mounted processor configuration is missing.")
    require(any(name.startswith("tokenizer") for name in files), "Mounted tokenizer configuration is missing.")
    return files


def apply_training_observation(trace, processor, template, sft_processor, video):
    import av

    trace.patch(av, "open", functools.partial(trace.open_video, video))
    classes = set()
    for kind in ("video_processor", "image_processor"):
        obj = getattr(processor, kind, None)
        if obj is None or type(obj) in classes:
            continue
        classes.add(type(obj))
        trace.patch(type(obj), "__call__", functools.partial(trace.video_processor, kind))
        if kind == "video_processor":
            trace.patch(type(obj), "_preprocess", trace.preprocess_video)
    plugin = type(template.mm_plugin)
    for name in (
        "_get_video_sample_indices", "_regularize_videos", "process_messages", "_get_mm_inputs",
        "get_mm_inputs", *TOKEN_METADATA_HOOKS,
    ):
        trace.patch(plugin, name, functools.partial(trace.plugin, name))
    trace.patch(type(template), "encode_multiturn", trace.template)
    require(trace.patch(sft_processor, "_encode_data_example", trace.encode), "Missing native SFT example encoder hook.")


def environment_receipt():
    import av
    import av.container.core

    names = ("llamafactory", "datasets", "torch", "torchvision", "transformers", "Pillow", "av", "numpy", "accelerate", "peft")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "cli": shutil.which("llamafactory-cli"), "versions": versions,
        "av": {
            "package": av.__file__, "libraries": av.library_versions,
            "container_backend_sha256": file_sha(Path(av.container.core.__file__)),
        },
    }


def token_report(tokenizer, ids, labels, attention, video_token):
    require(len(ids) == len(labels) == len(attention), "Feature has inconsistent text, labels and attention lengths.")
    decode = functools.partial(tokenizer.decode, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    attended_positions = [i for i, used in enumerate(attention) if used]
    attended = [ids[i] for i in attended_positions]
    active = [i for i, label in enumerate(labels) if label != IGNORE]
    active_text = decode([labels[i] for i in active])
    rendered = decode(attended)
    marker = find_marker(rendered)
    video_id = tokenizer.convert_tokens_to_ids(video_token)
    positions = [i for i, token in enumerate(ids) if token == video_id]
    return {
        "row": marker, "sequence_length": len(ids), "attended": len(attended),
        "ignored": len(labels) - len(active), "pad_positions": [i for i, used in enumerate(attention) if not used],
        "supervised": active, "supervised_prompt_marker": find_marker(active_text),
        "supervised_text": active_text,
        "supervised_answer_complete": (
            marker is not None
            and active_text in (
                ANSWERS[MARKERS.index(marker)] + QWEN_TURN_END,
                ANSWERS[MARKERS.index(marker)] + QWEN_TURN_END + "\n",
            )
            and QWEN_TURN_END in tokenizer.get_vocab()
            and sum(labels[i] == tokenizer.convert_tokens_to_ids(QWEN_TURN_END) for i in active) == 1
        ),
        "supervision_is_attended_suffix": bool(active) and active == attended_positions[-len(active):],
        "supervised_ids_match_inputs": all(labels[i] == ids[i] for i in active),
        "pad_labels_ignored": all(label == IGNORE for label, used in zip(labels, attention, strict=True) if not used),
        "video_token": video_token, "video_token_count": len(positions),
        "video_token_range": [positions[0], positions[-1]] if positions else None,
        "video_tokens_are_one_attended_run": bool(positions)
        and len(positions) == positions[-1] - positions[0] + 1 and all(attention[i] for i in positions),
        "video_labels_ignored": all(labels[i] == IGNORE for i in positions),
        "long_tail_present": TAIL in rendered,
        "input_ids_sha256": sha(json.dumps(ids).encode()), "labels_sha256": sha(json.dumps(labels).encode()),
        "attended_input_sha256": sha(json.dumps(attended).encode()),
        "attended_labels_sha256": sha(json.dumps([labels[i] for i in attended_positions]).encode()),
    }


def compare_pixels(actual, reference):
    import torch

    native, bf16 = reference
    if actual is None:
        return {"status": "unobserved", "reason": "Collator did not expose pixel_values_videos."}
    if actual.shape != native.shape:
        return {"status": "mismatched_shape", "train": tensor_receipt(actual), "eval": tensor_receipt(native)}
    raw_error = (actual.float() - native.float()).abs()
    converted = actual.to(bf16.dtype)
    aligned_error = (converted.float() - bf16.float()).abs()
    return {
        "status": "matched_bf16" if torch.equal(converted, bf16) else "mismatched_bf16",
        "raw_equal_including_dtype": actual.dtype == native.dtype and torch.equal(actual, native),
        "raw_values_equal": torch.equal(actual, native),
        "raw_max_abs_difference": float(raw_error.max()),
        "bf16_max_abs_difference": float(aligned_error.max()),
        "bf16_different_values": int(torch.count_nonzero(aligned_error)),
        "native_train": tensor_receipt(actual), "native_eval": tensor_receipt(native),
        "aligned_train": tensor_receipt(converted), "bf16_eval": tensor_receipt(bf16),
    }


def batch_report(batch, tokenizer, video_token):
    ids = batch["input_ids"].tolist()
    labels = batch["labels"].tolist()
    masks = batch["attention_mask"].tolist()
    require(all(all(value in (0, 1) for value in row) for row in masks), "Unexpected attention mask layout.")
    return {
        "values": receipt(batch),
        "rows": [
            token_report(tokenizer, i, l, a, video_token) for i, l, a in zip(ids, labels, masks, strict=True)
        ],
    }


def one_value(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return value[0]
    return None


def attempt(args):
    import torch
    import torchvision
    import yaml
    from llamafactory.data import SFTDataCollatorWith4DAttentionMask, get_dataset, get_template_and_fix_tokenizer
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.hparams.parser import _parse_train_args
    from llamafactory.model import load_tokenizer
    from transformers import AutoProcessor, set_seed

    require_cpu()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    fixture = args.out / "fixture"
    video = fixture / "videos/numbered.mp4"
    working = args.out / args.attempt
    override = {
        "model_name_or_path": str(args.model_dir), "dataset_dir": str(fixture), "media_dir": str(fixture),
        "output_dir": str(working / "unused-training-output"), "use_cpu": True, "bf16": False,
    }
    model_args, data_args, training_args, _, _ = _parse_train_args({**config, **override})
    # Carry the course runtime values that matter for input construction. The
    # distributed/precision checks of get_train_args target the real trainer.
    model_args.compute_dtype = torch.bfloat16
    model_args.model_max_length = data_args.cutoff_len
    model_args.block_diag_attn = data_args.neat_packing
    set_seed(training_args.seed)
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    processor = tokenizer_module.get("processor")
    require(processor is not None, "The native tokenizer loader did not load a multimedia processor.")
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    video_token = getattr(template.mm_plugin, "video_token", None)
    require(video_token and video_token in tokenizer.get_vocab(), "Template did not expose a Qwen video token.")
    pixel_processor = getattr(processor, "video_processor", None) or getattr(processor, "image_processor", None)
    merge_size = getattr(pixel_processor, "merge_size", None)
    require(torchvision.__version__, "Cannot identify torchvision runtime.")
    write_json(working / "runtime.json", {
        **environment_receipt(), "course_yaml": config, "probe_overrides": override,
        "active_input_arguments": {
            "cutoff_len": data_args.cutoff_len, "video_fps": model_args.video_fps,
            "video_maxlen": model_args.video_maxlen, "video_max_pixels": model_args.video_max_pixels,
            "preprocessing_num_workers": data_args.preprocessing_num_workers,
            "preprocessing_batch_size": data_args.preprocessing_batch_size,
            "dataloader_num_workers": training_args.dataloader_num_workers,
            "train_on_prompt": data_args.train_on_prompt, "packing": data_args.packing,
            "seed": training_args.seed, "data_seed": training_args.data_seed,
        },
        "runtime_types": [
            identify(obj) for obj in (
                _parse_train_args, load_tokenizer, get_dataset, SupervisedDatasetProcessor,
                get_template_and_fix_tokenizer, type(template), type(template.mm_plugin),
                SFTDataCollatorWith4DAttentionMask, type(tokenizer), type(processor),
            )
        ],
        "tokenizer": {"padding_side": tokenizer.padding_side, "pad_token_id": tokenizer.pad_token_id},
        "processor": receipt({
            k: getattr(processor, k, None)
            for k in ("video_fps", "video_max_pixels", "video_min_pixels", "video_maxlen", "model_input_names")
        }),
        "mounted_metadata_sha256": model_files(args.model_dir),
        "image_identity_operator_supplied": args.image_id,
        "limitations": [
            "CPU parsing overrides BF16 validation only. The collator uses the course BF16 compute dtype.",
            "Model-free collation omits model-dependent RoPE and any model-conditioned feature handling.",
            "A sequential fixture loader is used, independent of Trainer shuffle and Accelerate batch preparation.",
            "The datasets library may reduce parallelism to the size of this three-row fixture.",
        ],
    })

    reference = None
    reference_report = None
    reference_error = None
    _, resized = reference_clock(video)
    try:
        eval_processor = AutoProcessor.from_pretrained(args.model_dir, use_fast=True, local_files_only=True)
        reference, reference_report = teacher_eval(eval_processor, video, args.eval, working / "eval", resized)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError, TypeError) as error:
        reference_error = f"{type(error).__name__}: {error}"

    with contextlib.ExitStack() as stack:
        observer = None
        if args.attempt.startswith("trace-"):
            observer = stack.enter_context(Observer(working))
            apply_training_observation(observer, processor, template, SupervisedDatasetProcessor, video)
            observer.phase = "sft_dataset"
        dataset_module = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
        dataset = dataset_module["train_dataset"]
        unpadded = [
            token_report(tokenizer, row["input_ids"], row["labels"], row["attention_mask"], video_token)
            for row in dataset
        ]
        collator = SFTDataCollatorWith4DAttentionMask(
            template=template, model=None, pad_to_multiple_of=8,
            label_pad_token_id=IGNORE if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id,
            block_diag_attn=model_args.block_diag_attn, attn_implementation="flash_attention_2",
            compute_dtype=model_args.compute_dtype, **tokenizer_module,
        )
        if observer:
            observer.phase = "sft_collator"

            def observe_collator(call, positional, keyword):
                features = positional[1]
                marker_list = [find_marker(tokenizer.decode(row["input_ids"])) for row in features]
                with observer.example("+".join(marker for marker in marker_list if marker)):
                    result = call(*positional, **keyword)
                    observer.log("collator_output", batch=batch_report(result, tokenizer, video_token))
                    return result

            observer.patch(type(collator), "__call__", observe_collator)

        # This preserves the configured collator-worker count for the fixture.
        workers = training_args.dataloader_num_workers
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=training_args.per_device_train_batch_size,
            drop_last=training_args.dataloader_drop_last, num_workers=workers, shuffle=False,
            multiprocessing_context="fork" if workers else None, collate_fn=collator,
            generator=torch.Generator().manual_seed(training_args.data_seed),
        )
        reports, comparisons = [], []
        for batch in loader:
            reports.append(batch_report(batch, tokenizer, video_token))
            comparisons.append({
                "row": reports[-1]["rows"][0]["row"],
                "pixels": compare_pixels(batch.get("pixel_values_videos"), reference) if reference else None,
                "grid_thw": one_value(batch.get("video_grid_thw")),
                "video_merge_size": merge_size,
                "seconds_per_grid": one_value(batch.get("second_per_grid_ts")),
            })
        if observer:
            observer.phase = "mixed_padding_diagnostic"
        mixed = batch_report(collator([dataset[0], dataset[1]]), tokenizer, video_token) if len(dataset) >= 2 else None
    write_json(working / "attempt.json", {
        "dataset": unpadded, "batches": reports, "mixed_padding_diagnostic": mixed,
        "teacher_eval": reference_report, "teacher_eval_error": reference_error, "comparisons": comparisons,
    })


def recorded_selection(items, clock, resized):
    selected = []
    for item in items:
        if item["event"] not in ("video_processor", "image_processor"):
            continue
        frames = rgb_frames(item["media"])
        ids = [frame["id"] for frame in frames]
        pts = [clock[index]["seconds"] - clock[0]["seconds"] for index in ids if index is not None]
        if not frames or None in ids:
            status = "unobserved"
        elif ids != INDICES:
            status = "mismatched_frame_ids"
        elif frames != resized:
            status = "mismatched_resized_rgb"
        else:
            status = "matched"
        processor = item.get("processor", {})
        kwargs = item.get("kwargs", {})
        output = item.get("output", {})
        grid_value = output.get("video_grid_thw", {}).get("values", [])
        grid = grid_value[0] if len(grid_value) == 1 else None
        patch = kwargs.get("temporal_patch_size", processor.get("temporal_patch_size"))
        slots = grid[0] * patch if grid and isinstance(patch, int) else None
        selected.append({
            "status": status, "ids": ids, "relative_seconds_by_marker": pts, "frames": frames,
            "input_frame_count": len(frames), "grid_thw": grid, "temporal_patch_size": patch,
            "merge_size": kwargs.get("merge_size", processor.get("merge_size")),
            "effective_output_frame_slots": slots,
            "frame_slot_delta": slots - len(frames) if slots is not None else None,
            "requested_resampling": kwargs.get("do_sample_frames", processor.get("do_sample_frames")),
        })
    return selected


def decoder_check(items, clock, selected_ids):
    decoded = [frame for item in items if item["event"] in ("av_decode", "av_packet_decode") for frame in item["frames"]]
    if not decoded:
        return {"status": "unobserved", "raw_selected": "unobserved", "decoded_observations": 0}
    raw_rgb = {}
    times = {}
    status = "matched"
    for frame in decoded:
        index = frame["ordinal"]
        if not 0 <= index < len(clock) or frame["seconds"] is None or frame["corrupt"]:
            status = "mismatched"
            continue
        original = clock[index]
        times[index] = frame["seconds"] - clock[0]["seconds"]
        if not math.isclose(frame["seconds"], original["seconds"], rel_tol=0, abs_tol=1e-6):
            status = "mismatched"
        if "pixels" in frame:
            raw_rgb[index] = raw_rgb.get(index, True) and all(
                frame["pixels"][key] == original[key] for key in ("id", "size", "rgb_sha256")
            )
    if status == "matched" and not all(index in times for index in selected_ids):
        status = "unobserved"
    raw_status = "unobserved"
    if any(not raw_rgb.get(index, True) for index in selected_ids):
        raw_status = "mismatched"
    elif selected_ids and all(index in raw_rgb for index in selected_ids):
        raw_status = "matched"
    return {
        "status": status, "raw_selected": raw_status, "decoded_observations": len(decoded),
        "selected_video_seconds": [times.get(index) for index in selected_ids],
    }


def grid_token_count(grid, merge_size):
    if (
        not isinstance(grid, (list, tuple)) or len(grid) != 3
        or any(type(value) is not int or value <= 0 for value in grid)
        or type(merge_size) is not int or merge_size <= 0
        or any(value % merge_size for value in grid[1:])
    ):
        return None
    return math.prod(grid) // merge_size**2


def placeholder_check(report, expected_count):
    return bool(
        expected_count is not None and report and report.get("video_token_count") == expected_count
        and report.get("video_tokens_are_one_attended_run") is True
        and report.get("video_labels_ignored") is True
    )


def metadata_check(items, clock, grid, merge_size, feature):
    headers = [item for item in items if item["event"] == "av_video_header"]
    observed = [
        item["output"].get("video_grid_thw", {}).get("values")
        for item in items if item["event"] in TOKEN_METADATA_HOOKS and isinstance(item["output"], dict)
    ]
    expected_header = {
        "frames": len(clock), "width": WIDTH, "height": HEIGHT, "average_rate": str(FPS),
        "duration_seconds": FRAMES / FPS, "time_base": clock[0].get("time_base") if clock else None,
    }
    accepted_branch = any(
        item["event"] == "_get_mm_token_metadata" and isinstance(item["output"], dict)
        for item in items
    )
    header_match = bool(headers and clock) and all(
        all(item.get(key) == value for key, value in expected_header.items()) for item in headers
    )
    tokens = grid_token_count(grid, merge_size)
    grid_match = tokens is not None and bool(observed) and all(value == [grid] for value in observed)
    token_match = placeholder_check(feature, tokens)
    status = "unobserved"
    if headers and observed and accepted_branch:
        status = "metadata_only_verified" if header_match and grid_match and token_match else "mismatched"
    return {
        "status": status, "headers": len(headers), "native_token_metadata_branch": accepted_branch,
        "header_matches_fixture": header_match, "native_video_grids": observed,
        "grid_matches_collator": grid_match, "feature_tokens_match_grid": token_match,
    }


def observe_stage(relevant, clock, resized, grid, merge_size, feature, *, dataset_phase):
    selections = recorded_selection(relevant, clock, resized)
    ids = [index for call in selections for index in call["ids"] if index is not None]
    decoder = decoder_check(relevant, clock, list(dict.fromkeys(ids)))
    stage = {"decoder": decoder, "processor": selections, "events": dict(Counter(item["event"] for item in relevant))}
    if dataset_phase and not selections and not decoder["decoded_observations"]:
        stage["metadata"] = metadata_check(relevant, clock, grid, merge_size, feature)
        stage["status"] = stage["metadata"]["status"]
    else:
        stage["decode_matches"] = decoder["status"] == decoder["raw_selected"] == "matched"
        stage["processor_input_matches"] = bool(selections) and all(call["status"] == "matched" for call in selections)
        stage["processor_slots_match"] = bool(selections) and all(
            call["ids"] == INDICES and call["input_frame_count"] == len(INDICES)
            and call["effective_output_frame_slots"] == len(INDICES)
            and call["grid_thw"] == grid and call["merge_size"] == merge_size
            for call in selections
        )
        stage["status"] = (
            "pixels_verified" if all(stage[key] for key in ("decode_matches", "processor_input_matches", "processor_slots_match"))
            else "pixels_unresolved"
        )
    return stage


def supervision_check(report):
    return bool(report) and all(
        report.get(key) is True for key in (
            "supervised_answer_complete", "supervision_is_attended_suffix", "supervised_ids_match_inputs",
            "pad_labels_ignored", "video_labels_ignored",
        )
    )


def summarize_attempts(out, clock, resized):
    attempts = {name: json.loads((out / name / "attempt.json").read_text(encoding="utf-8"))
                for name in ("bare-1", "trace-1", "bare-2", "trace-2")}
    bare = attempts["bare-1"]
    stable = {
        name: {key: result[key] == bare[key] for key in ("dataset", "batches", "mixed_padding_diagnostic", "comparisons")}
        for name, result in attempts.items()
    }
    rows, blockers = [], []
    if not all(all(result.values()) for result in stable.values()):
        blockers.append("Instrumented and bare attempts differ at a recorded output boundary.")
    for name, result in attempts.items():
        if [row.get("row") for row in result["dataset"]] != MARKERS:
            blockers.append(f"{name}: dataset must retain all three fixture rows in the registered order.")
        if [[row.get("row") for row in batch["rows"]] for batch in result["batches"]] != [[marker] for marker in MARKERS]:
            blockers.append(f"{name}: collator must produce three single-row batches in the registered order.")
        if [comparison.get("row") for comparison in result["comparisons"]] != MARKERS:
            blockers.append(f"{name}: comparison receipts must cover each of the three rows exactly once in order.")
    evaluator = bare["teacher_eval"]
    if evaluator is None:
        blockers.append(f"Teacher processor boundary unavailable: {bare['teacher_eval_error']}")
    cutoff = 4096
    feature_map = {row["row"]: row for row in bare["dataset"]}
    comparison_map = {row["row"]: row for row in bare["comparisons"]}
    batch_map = {row["row"]: row for batch in bare["batches"] for row in batch["rows"]}
    trace_1, trace_2 = [events(out / name) for name in ("trace-1", "trace-2")]
    for index, marker in enumerate(MARKERS):
        feature, batch = feature_map.get(marker), batch_map.get(marker)
        comparison = comparison_map.get(marker, {})
        grid = comparison.get("grid_thw")
        merge_size = comparison.get("video_merge_size")
        expected_tokens = grid_token_count(grid, merge_size)
        row = {
            "row": marker, "stages": {}, "feature": feature, "batch": batch,
            "comparison": comparison, "expected_video_tokens": expected_tokens,
        }
        for phase in ("sft_dataset", "sft_collator"):
            stage = []
            for trace in (trace_1, trace_2):
                relevant = [item for item in trace if item["phase"] == phase and item["row"] == marker]
                stage.append(observe_stage(relevant, clock, resized, grid, merge_size, feature,
                                           dataset_phase=phase == "sft_dataset"))
            row["stages"][phase] = stage[0]
            row["stages"][phase]["repeated_equal"] = stage[0] == stage[1]
            if not row["stages"][phase]["repeated_equal"]:
                blockers.append(f"{marker} {phase}: repeated boundary observations differ.")
            if phase == "sft_dataset" and stage[0]["status"] not in ("pixels_verified", "metadata_only_verified"):
                blockers.append(f"{marker} {phase}: metadata-only or decoded-pixel evidence is unresolved.")
        pixels_matched = False
        row["grid_status"] = row["time_status"] = "unobserved"
        if evaluator and comparison:
            seconds = comparison.get("seconds_per_grid")
            expected = evaluator["grid_thw"]
            eval_merge = evaluator["processor_call"]["processor"].get("merge_size")
            if grid is not None and merge_size is not None:
                row["grid_status"] = "matched" if grid == expected and merge_size == eval_merge else "mismatched"
            row["time_status"] = "unobserved" if seconds is None else (
                "matched" if isinstance(seconds, (int, float)) and math.isclose(
                    seconds, evaluator["seconds_per_grid"], abs_tol=1e-6, rel_tol=0
                ) else "mismatched"
            )
            pixels = comparison.get("pixels") or {}
            pixels_matched = (
                pixels.get("status") == "matched_bf16"
                and pixels.get("native_train", {}).get("shape") == evaluator["pixels"]["shape"]
                and pixels.get("aligned_train") == pixels.get("bf16_eval") == evaluator["pixels"]
            )
        collator = row["stages"]["sft_collator"]
        boundaries = {
            "decode_and_raw_rgb": collator["decode_matches"], "processor_entry_rgb": collator["processor_input_matches"],
            "processor_slots_and_merge": collator["processor_slots_match"],
            "grid_and_merge": row["grid_status"] == "matched", "seconds_per_grid": row["time_status"] == "matched",
            "pixels_bf16": pixels_matched,
            "visual_placeholders": placeholder_check(feature, expected_tokens) and placeholder_check(batch, expected_tokens),
            "supervision": supervision_check(feature) and supervision_check(batch) and all(
                feature.get(key) is not None and feature.get(key) == batch.get(key)
                for key in ("attended_input_sha256", "attended_labels_sha256")
            ),
        }
        row["collator_checks"] = boundaries
        row["first_open_collator_boundary"] = next((name for name, matched in boundaries.items() if not matched), None)
        if row["first_open_collator_boundary"]:
            open_checks = ", ".join(name for name, matched in boundaries.items() if not matched)
            blockers.append(f"{marker} sft_collator: open boundaries {open_checks}.")
        if index == 2:
            relevant = [item for item in trace_1 if item["row"] == marker and item["event"] == "encode_multiturn"]
            row["pre_truncation_token_counts"] = [item["token_counts"] for item in relevant]
            if (
                not any(sum(sum(pair) for pair in item["token_counts"]) > cutoff for item in relevant)
                or not batch or batch.get("long_tail_present") is not False or batch.get("attended") != cutoff
            ):
                blockers.append(f"{marker}: native truncation at the registered cutoff is unresolved.")
        rows.append(row)
    short = [row["comparison"].get("pixels") for row in rows[:2]]
    repeated_video_equal = bool(all(short) and short[0].get("native_train") is not None
                                and short[0].get("native_train") == short[1].get("native_train"))
    if not repeated_video_equal:
        blockers.append("Repeated video pixels across the two different short prompts are unresolved or unequal.")
    mixed = bare["mixed_padding_diagnostic"]
    if not mixed or [row.get("row") for row in mixed["rows"]] != MARKERS[:2] or not any(
        row.get("pad_positions") for row in mixed["rows"]
    ) or not all(
        supervision_check(row) and placeholder_check(row, rows[i]["expected_video_tokens"])
        for i, row in enumerate(mixed["rows"])
    ):
        blockers.append("Unequal-length mixed padding diagnostic did not establish ignored pad labels.")
    return {
        "scope": "synthetic CPU SFT preprocessing and model-free collator", "replay_equal": stable,
        "rows": rows, "same_video_across_two_prompts": repeated_video_equal, "blockers": blockers,
        "status": "measured_with_open_boundaries" if blockers else "verified_for_fixture_through_model_free_collator",
        "unverified": ["model-dependent RoPE and position IDs", "Trainer batch preparation and device casting",
                       "final authorized inventory", "checkpoint weight identity and full training"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("self-test", "formal"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--eval", required=True, type=Path, help="Pinned teacher eval/eval.py")
    parser.add_argument("--config", type=Path, help="Pinned teacher train/train.yaml")
    parser.add_argument("--model-dir", type=Path, help="Existing local mount with actual checkpoint metadata")
    parser.add_argument("--image-id", help="Course image tag and immutable identity, if available")
    parser.add_argument("--attempt", choices=("bare-1", "trace-1", "bare-2", "trace-2"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.eval = args.eval.resolve(strict=True)
    require(file_sha(args.eval) == EVAL_SHA, "Teacher eval.py checksum mismatch.")
    if args.mode == "formal":
        require(args.config and args.model_dir and args.image_id, "Formal mode requires --config, --model-dir and --image-id.")
        require(importlib.util.find_spec("llamafactory") is not None, "Actual LLaMA-Factory is unavailable. No formal run.")
        require(importlib.util.find_spec("datasets") is not None, "Actual Hugging Face datasets is unavailable. No formal run.")
        args.config = args.config.resolve(strict=True)
        args.model_dir = args.model_dir.resolve(strict=True)
        require(file_sha(args.config) == YAML_SHA, "Teacher train.yaml checksum mismatch.")
        model_files(args.model_dir)
    if args.attempt:
        require(args.mode == "formal", "Individual attempts are reserved for the formal subprocess.")
        configure_cpu(args.out / args.attempt / "cache")
        attempt(args)
        return 0

    started = time.monotonic()
    configure_cpu(args.out / "cache")
    args.out.mkdir(mode=0o700)
    require_cpu()
    media = make_fixture(args.out / "fixture")
    clock, resized = reference_clock(media)
    write_json(args.out / "fixture-receipt.json", {
        "teacher_revision": TEACHER, "probe_sha256": file_sha(Path(__file__)),
        "video_sha256": file_sha(media), "train_json_sha256": file_sha(media.parents[1] / "train.json"),
        "expected_ids": INDICES, "clock": clock, "expected_processor_rgb": resized,
        "environment": environment_receipt(),
    })
    if args.mode == "self-test":
        import torch
        from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

        # This uses the locally installed Transformers class with default values.
        processor = SimpleNamespace(video_processor=Qwen2VLVideoProcessor())
        first, report = teacher_eval(processor, media, args.eval, args.out / "eval-first", resized)
        second, repeated = teacher_eval(processor, media, args.eval, args.out / "eval-repeat", resized)
        require(report == repeated and all(torch.equal(a, b) for a, b in zip(first, second, strict=True)),
                "Local teacher prepare_video did not repeat exactly.")
        write_json(args.out / "self-test.json", {
            "scope": "local teacher evaluation proxy with stock Transformers video processor",
            "formal_sft_executed": False, "teacher_eval": report, "repeat_equal": True,
            "elapsed_seconds": time.monotonic() - started,
        })
        return 0

    for name in ("bare-1", "trace-1", "bare-2", "trace-2"):
        working = args.out / name
        working.mkdir()
        command = [
            sys.executable, str(Path(__file__).resolve()), "formal", "--out", str(args.out), "--eval", str(args.eval),
            "--config", str(args.config), "--model-dir", str(args.model_dir), "--image-id", args.image_id, "--attempt", name,
        ]
        with (working / "run.log").open("x", encoding="utf-8") as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            write_json(args.out / "failure.json", {"attempt": name, "returncode": completed.returncode, "log": f"{name}/run.log"})
            raise RuntimeError(f"Native formal attempt {name} exited {completed.returncode}. See its run.log.")
    summary = summarize_attempts(args.out, clock, resized)
    summary["elapsed_seconds"] = time.monotonic() - started
    write_json(args.out / "formal-summary.json", summary)
    print(summary["status"], flush=True)
    return 2 if summary["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
