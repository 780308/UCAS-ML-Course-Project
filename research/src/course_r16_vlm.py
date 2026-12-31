"""Prepare or execute a frozen r16 verifier batch on one assigned RTX 4090."""

import argparse
from copy import deepcopy
from datetime import datetime
import gc
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from itertools import groupby
import json
from math import prod
import os
from pathlib import Path
import re
import resource
import sys
from time import monotonic

from PIL import Image, ImageDraw


MAX_INPUT = 3584
MAX_NEW = 512
MIN_STRESS_INPUT = 3500
MODEL_TYPES = {"7b": "qwen2_5_vl", "8b": "qwen3_vl"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_keys(pairs):
    data = {}
    for key, value in pairs:
        require(key not in data, "Duplicate JSON key")
        data[key] = value
    return data


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def digest(data):
    return sha256(data).hexdigest()


def read_requests(path):
    requests = read_json(path)
    require(isinstance(requests, list), "Expected an ordered request list")
    seen = set()
    for request in requests:
        require(
            isinstance(request, dict)
            and set(request) == {"id", "images", "prompt"}
            and isinstance(request["id"], str)
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", request["id"])
            and isinstance(request["prompt"], str)
            and request["prompt"].strip()
            and isinstance(request["images"], list)
            and request["images"]
            and all(isinstance(p, str) and Path(p).is_absolute() for p in request["images"]),
            "Malformed request",
        )
        require(request["id"] not in seen, "Duplicate request ID")
        seen.add(request["id"])
    return requests


def open_images(paths):
    images, hashes = [], []
    for path in paths:
        content = Path(path).read_bytes()
        with Image.open(BytesIO(content)) as image:
            require(image.format == "PNG" and image.n_frames == 1, "Expected a still PNG")
            images.append(image.convert("RGB"))
        hashes.append(digest(content))
    return images, hashes


def render(processor, system, prompt, count):
    history = [{"role": "system", "content": system}] if system else []
    history.append(
        {
            "role": "user",
            "content": [{"type": "image"} for _ in range(count)]
            + [{"type": "text", "text": prompt}],
        }
    )
    template = processor.apply_chat_template(
        history, tokenize=False, add_generation_prompt=True
    )
    require(
        isinstance(template, str) and template.count(processor.image_token) == count,
        "Unexpected template image placeholders",
    )
    return template


def grid_summary(processor, inputs, images):
    grids = inputs.image_grid_thw.tolist()
    require(
        len(grids) == len(images) and all(len(grid) == 3 for grid in grids),
        "Unexpected image count or grid rank",
    )
    merge = processor.image_processor.merge_size
    patch = processor.image_processor.patch_size
    require(
        all(t == 1 and h > 0 and w > 0 and h % merge == w % merge == 0 for t, h, w in grids),
        "Invalid still-image grid",
    )
    visual = [prod(grid) // merge**2 for grid in grids]
    require(
        inputs.pixel_values.shape[0] == sum(prod(grid) for grid in grids),
        "Visual patches do not match image grids",
    )
    ids = inputs.input_ids.tolist()
    require(len(ids) == 1 and bool(ids[0]), "Expected exactly one untiled sequence")
    actual = [len(list(run)) for is_image, run in groupby(
        ids[0], key=lambda token: token == processor.image_token_id
    ) if is_image]
    require(actual == visual, "Image placeholders do not match grids in order")
    require(inputs.attention_mask.tolist() == [[1] * len(ids[0])], "Unexpected padding")
    return {
        "input_tokens": len(ids[0]),
        "text_and_special_tokens": len(ids[0]) - sum(visual),
        "visual_tokens": sum(visual),
        "visual_tokens_per_image": visual,
        "image_grid_thw": grids,
        "source_image_wh": [list(image.size) for image in images],
        "processed_image_wh": [[w * patch, h * patch] for _, h, w in grids],
        "fits": len(ids[0]) <= MAX_INPUT,
    }


def encode(processor, system, prompt, images):
    template = render(processor, system, prompt, len(images))
    inputs = processor(
        text=[template],
        images=images,
        padding=False,
        truncation=False,
        return_tensors="pt",
    )
    return inputs, grid_summary(processor, inputs, images)


def synthetic_images(side):
    results = []
    for number in range(3):
        image = Image.new("RGB", (side, side), (240, 240, 240))
        draw = ImageDraw.Draw(image)
        low, mid, high = side // 5, side // 2, 4 * side // 5
        if number == 0:
            draw.ellipse((low, low, high, high), fill="red")
        elif number == 1:
            draw.rectangle((low, low, high, high), fill="blue")
        else:
            draw.polygon([(low, high), (mid, low), (high, high)], fill="green")
        results.append(image)
    return results


def stress_prompt(processor, system, base, images):
    _, summary = encode(processor, system, base, images)
    text = render(processor, system, base, len(images))
    options = {"add_special_tokens": False, "truncation": False}
    baseline = len(processor.tokenizer(text, **options).input_ids)
    adjustment = summary["input_tokens"] - baseline
    minimum, maximum = 0, MAX_INPUT
    while minimum < maximum:
        middle = (minimum + maximum + 1) // 2
        candidate = base + " marker" * middle
        text = render(processor, system, candidate, len(images))
        width = len(processor.tokenizer(text, **options).input_ids) + adjustment
        if width <= MAX_INPUT:
            minimum = middle
        else:
            maximum = middle - 1
    prompt = base + " marker" * minimum
    _, summary = encode(processor, system, prompt, images)
    require(
        MIN_STRESS_INPUT <= summary["input_tokens"] <= MAX_INPUT,
        "Synthetic prompt did not reach the required input pressure",
    )
    return prompt


def smoke_requests(out, processor, system):
    factor = processor.image_processor.patch_size * processor.image_processor.merge_size
    requests = []
    for key, side, prompt in (
        ("instruction", 12 * factor, 'What color is the circle in the first image? Reply only with JSON of the form {"color":"name"}.'),
        ("stress", 34 * factor, "Describe the colored shapes in the images in detail."),
    ):
        images = synthetic_images(side)
        if key == "stress":
            prompt = stress_prompt(processor, system, prompt, images)
        paths = []
        for index, image in enumerate(images):
            path = out / f"{key}-{index}.png"
            with path.open("xb") as stream:
                image.save(stream, format="PNG")
            paths.append(str(path))
        requests.append({"id": key, "prompt": prompt, "images": paths})
    write_json(out / "synthetic_requests.json", requests)
    return requests


def prepare(processor, system, request):
    images, hashes = open_images(request["images"])
    inputs, summary = encode(processor, system, request["prompt"], images)
    summary.update(
        id=request["id"],
        image_sha256=hashes,
        system_sha256=digest(system.encode("utf-8")),
        prompt_sha256=digest(request["prompt"].encode("utf-8")),
    )
    return inputs, summary


def check_smoke(rows):
    indexed = {row["id"]: row for row in rows}
    instruction = indexed["instruction"]
    text = instruction["text"].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    answer = json.loads(fenced[1] if fenced else text, object_pairs_hook=unique_keys)
    require(
        instruction["finish"] == "stop" and answer == {"color": "red"},
        "Synthetic visual instruction failed",
    )
    stress = indexed["stress"]
    require(
        MIN_STRESS_INPUT <= stress["input_tokens"] <= MAX_INPUT
        and stress["new_tokens"] == MAX_NEW,
        "Synthetic generation did not reach the required length",
    )


def generation_config(model, force_full):
    config = deepcopy(model.generation_config)
    config.do_sample = False
    config.max_new_tokens = MAX_NEW
    config.min_new_tokens = MAX_NEW if force_full else 0
    config.num_beams = 1
    config.repetition_penalty = 1.0
    config.temperature = None
    config.top_p = None
    config.top_k = None
    config.min_p = None
    config.use_cache = True
    config.return_dict_in_generate = False
    return config


def gpu_requests(args, processor, requests, ledger, out, metrics):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration

    require(
        bool(os.environ.get("CUDA_VISIBLE_DEVICES"))
        and torch.cuda.device_count() == 1
        and "RTX 4090" in torch.cuda.get_device_name(0),
        "Expected one assigned RTX 4090",
    )
    require(torch.cuda.is_bf16_supported(), "GPU BF16 support is required")
    device = torch.device("cuda:0")
    model_class = {"7b": Qwen2_5_VLForConditionalGeneration, "8b": Qwen3VLForConditionalGeneration}
    model, inputs, output = None, None, None
    metrics["device"] = torch.cuda.get_device_name(device)
    metrics["logical_device"] = str(device)
    metrics["start_free_bytes"], metrics["device_total_bytes"] = torch.cuda.mem_get_info(device)
    metrics["requested_precision"] = "bfloat16"
    metrics["requested_attention"] = "sdpa"
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(0)
    try:
        started = monotonic()
        model = model_class[args.family].from_pretrained(
            args.model_dir,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_safetensors=True,
        )
        metrics["host_load_seconds"] = round(monotonic() - started, 3)
        started = monotonic()
        model.to(device).eval()
        torch.cuda.synchronize(device)
        metrics["transfer_seconds"] = round(monotonic() - started, 3)
        metrics["precision"] = str(model.dtype)
        metrics["attention"] = model.config._attn_implementation
        require(
            model.dtype == torch.bfloat16 and model.config._attn_implementation == "sdpa",
            "Resolved inference backend differs from the planned backend",
        )
        print("Model ready", args.family, round(metrics["host_load_seconds"] + metrics["transfer_seconds"], 2), flush=True)
        rows = []
        with (out / "responses.jsonl").open("x", buffering=1, encoding="utf-8") as stream, torch.inference_mode():
            for request, expected in zip(requests, ledger, strict=True):
                started = monotonic()
                inputs, summary = prepare(processor, args.system, request)
                require(summary == expected, "Request changed after preflight")
                require(summary["fits"], "Entire group exceeds the input budget")
                inputs = inputs.to(device)
                width = summary["input_tokens"]
                force_full = args.smoke and request["id"] == "stress"
                config = generation_config(model, force_full)
                output = model.generate(**inputs, generation_config=config)
                input_ids = inputs.input_ids[0]
                require(
                    output.ndim == 2 and output.shape[0] == 1
                    and torch.equal(output[0, :width], input_ids),
                    "Generation prefix did not match the prepared input",
                )
                tokens = output[0, width:]
                count = int(tokens.numel())
                require(0 < count <= MAX_NEW, "Generated token count outside budget")
                eos_ids = config.eos_token_id
                if isinstance(eos_ids, int):
                    eos_ids = [eos_ids]
                finish = "stop" if int(tokens[-1].item()) in (eos_ids or []) else "length"
                row = {
                    "id": request["id"],
                    "text": processor.batch_decode(
                        tokens.unsqueeze(0),
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )[0],
                    "new_tokens": count,
                    "input_tokens": width,
                    "visual_tokens": summary["visual_tokens"],
                    "seconds": round(monotonic() - started, 3),
                    "finish": finish,
                }
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
                print("Completed", row["id"], row["input_tokens"], row["new_tokens"], row["seconds"], flush=True)
                del input_ids, tokens
                inputs, output = None, None
        return rows
    finally:
        metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        metrics["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        model, inputs, output = None, None, None
        gc.collect()
        torch.cuda.empty_cache()
        metrics["end_free_bytes_in_process"] = torch.cuda.mem_get_info(device)[0]


def receipt(out):
    names = sorted(path.name for path in out.iterdir() if path.is_file())
    with (out / "SHA256SUMS").open("x", encoding="utf-8") as stream:
        for name in names:
            stream.write(f"{digest((out / name).read_bytes())}  {name}\n")


def run(args):
    from transformers import AutoProcessor

    started = monotonic()
    out = args.out.absolute()
    config_path = args.model_dir / "config.json"
    config = read_json(config_path)
    require(config["model_type"] == MODEL_TYPES[args.family], "Wrong checkpoint family")
    requests = None if args.smoke else read_requests(args.requests)
    out.mkdir(mode=0o700, exist_ok=False)
    metrics = {
        "family": args.family,
        "model_dir": str(args.model_dir.resolve()),
        "model_type": config["model_type"],
        "config_sha256": digest(config_path.read_bytes()),
        "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "Pillow", "safetensors")},
        "prepare_only": args.prepare_only,
        "smoke": args.smoke,
        "max_input_tokens": MAX_INPUT,
        "max_new_tokens": MAX_NEW,
        "started_at": datetime.now().astimezone().isoformat(),
    }
    try:
        processor = AutoProcessor.from_pretrained(
            args.model_dir, local_files_only=True, trust_remote_code=False, use_fast=False
        )
        vision = config["vision_config"]
        require(
            processor.image_processor.patch_size == vision["patch_size"]
            and processor.image_processor.merge_size == vision["spatial_merge_size"]
            and processor.image_token_id == config["image_token_id"],
            "Processor grid differs from the checkpoint",
        )
        metrics["processor"] = type(processor).__name__
        metrics["image_processor"] = type(processor.image_processor).__name__
        metrics["image_processor_size"] = processor.image_processor.size
        metrics["tokenizer"] = type(processor.tokenizer).__name__
        if requests is None:
            requests = smoke_requests(out, processor, args.system)
        ledger = [prepare(processor, args.system, request)[1] for request in requests]
        write_json(out / "requests.json", ledger)
        metrics["requests"] = len(ledger)
        metrics["fits"] = sum(row["fits"] for row in ledger)
        if not args.prepare_only:
            require(all(row["fits"] for row in ledger), "Entire group exceeds the input budget")
            rows = gpu_requests(args, processor, requests, ledger, out, metrics) if requests else []
            write_json(out / "results.json", rows)
            if args.smoke:
                check_smoke(rows)
        metrics["status"] = "complete"
    except Exception as exc:
        metrics["status"] = "failed"
        metrics["failure"] = type(exc).__name__
        raise
    finally:
        metrics["ended_at"] = datetime.now().astimezone().isoformat()
        metrics["wall_seconds"] = round(monotonic() - started, 3)
        metrics["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out / "metrics.json", metrics)
        receipt(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=MODEL_TYPES, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", default="")
    parser.add_argument("--prepare-only", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--requests", type=Path)
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.prepare_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    run(args)


if __name__ == "__main__":
    main()
