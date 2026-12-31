"""Lock the two native verifier preflights and check their returned receipts.

Run both VLM backends with --prepare-only on the same request list and system
instruction. Call match() once to freeze whole groups that fit both backends.
Use only the emitted requests.json for inference. Verify request.sha256 before
launch. Call verify() before interpreting any returned text. All three API
functions return Python dictionaries. The command line prints aggregate counts.
The enclosing run should pin request.sha256 in its control ledger.
"""

import argparse
from hashlib import file_digest
import json
from math import isfinite, prod
import os
from pathlib import Path
import re

from course_r16_vlm import (
    MAX_INPUT,
    MAX_NEW,
    MODEL_TYPES,
    digest,
    open_images,
    read_json,
    read_requests,
    require,
    unique_keys,
    write_json,
)


MAX_GROUPS = 6
FAMILIES = ("7b", "8b")
PREP_FILES = {"metrics.json", "requests.json"}
INFER_FILES = PREP_FILES | {"results.json", "responses.jsonl"}
MODEL_FIELDS = (
    "model_dir",
    "model_type",
    "config_sha256",
    "versions",
    "processor",
    "image_processor",
    "image_processor_size",
    "tokenizer",
)


def safe_path(value):
    path = Path(value)
    require(
        path.is_absolute()
        and path == path.resolve(strict=True)
        and not any(c in str(path) for c in ("\n", "\r", "\\", "\x00")),
        "Expected a canonical absolute path",
    )
    return path


def file_sha(path):
    require(path.is_file() and not path.is_symlink(), "Expected a regular file")
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def parse_receipt(path):
    result = {}
    require(path.is_file() and not path.is_symlink(), "Expected a regular receipt")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
        require(match and match[2] not in result, "Malformed or duplicate receipt entry")
        result[match[2]] = match[1]
    return result


def checked_vlm(folder, family, prepare):
    folder = safe_path(folder)
    files = PREP_FILES if prepare else INFER_FILES
    sums = parse_receipt(folder / "SHA256SUMS")
    require(set(sums) == files, "Unexpected VLM receipt inventory")
    require(
        all(file_sha(folder / name) == sums[name] for name in files),
        "VLM artifact digest mismatch",
    )
    metrics = read_json(folder / "metrics.json")
    rows = read_json(folder / "requests.json")
    require(
        isinstance(rows, list)
        and len(rows) <= MAX_GROUPS
        and metrics["requests"] == len(rows)
        and metrics["max_input_tokens"] == MAX_INPUT
        and metrics["max_new_tokens"] == MAX_NEW
        and metrics["status"] == "complete"
        and metrics["prepare_only"] is prepare
        and metrics["smoke"] is False
        and metrics["family"] == family
        and metrics["model_type"] == MODEL_TYPES[family],
        "Incompatible VLM receipt",
    )
    require(
        metrics["fits"] == sum(row["fits"] is True for row in rows),
        "Unexpected fitted request count",
    )
    model = {key: metrics[key] for key in MODEL_FIELDS}
    require(
        re.fullmatch(r"[a-f0-9]{64}", model["config_sha256"]),
        "Invalid model config digest",
    )
    return rows, model, metrics


def image_evidence(request, root):
    paths = [safe_path(p) for p in request["images"]]
    require(
        all(path.is_relative_to(root) and path.is_file() for path in paths),
        "Image path outside the frozen asset root",
    )
    images, hashes = open_images(paths)
    pixels = [
        digest(f"RGB {image.width} {image.height}\n".encode() + image.tobytes())
        for image in images
    ]
    return paths, hashes, pixels, [list(image.size) for image in images]


def validate_row(row, request, hashes, sizes):
    require(
        row["id"] == request["id"]
        and row["prompt_sha256"] == digest(request["prompt"].encode("utf-8"))
        and row["image_sha256"] == hashes
        and row["source_image_wh"] == sizes
        and bool(re.fullmatch(r"[a-f0-9]{64}", row["system_sha256"])),
        "Request differs from native preflight",
    )
    visual = row["visual_tokens_per_image"]
    merge = 2
    width = row["input_tokens"]
    grids = row["image_grid_thw"]
    require(
        type(width) is int
        and width > 0
        and row["fits"] is (width <= MAX_INPUT)
        and len(visual) == len(grids) == len(hashes)
        and all(
            isinstance(grid, list) and len(grid) == 3 and grid[0] == 1
            and all(type(v) is int and v > 0 for v in grid)
            and grid[1] % merge == grid[2] % merge == 0
            and type(count) is int and count == prod(grid) // merge**2
            for grid, count in zip(grids, visual, strict=True)
        )
        and 0 < sum(visual) == row["visual_tokens"] < width
        and row["text_and_special_tokens"] == width - sum(visual),
        "Inconsistent input budget receipt",
    )


def pair_plan(requests_path, prep, root):
    require(root.is_dir(), "Expected a frozen asset directory")
    requests = read_requests(requests_path)
    require(len(requests) <= MAX_GROUPS, "Too many registered groups")
    ledgers, models = {}, {}
    for family in FAMILIES:
        ledgers[family], models[family], _ = checked_vlm(prep[family], family, True)
        require(
            [row["id"] for row in ledgers[family]] == [request["id"] for request in requests],
            "Ordered group universe differs across preflights",
        )
    systems = set()
    assets, groups, common = set(), [], []
    for index, request in enumerate(requests):
        paths, hashes, pixels, sizes = image_evidence(request, root)
        assets.update(paths)
        rows = {family: ledgers[family][index] for family in FAMILIES}
        for row in rows.values():
            validate_row(row, request, hashes, sizes)
            systems.add(row["system_sha256"])
        fits = all(row["fits"] for row in rows.values())
        if fits:
            common.append(request)
        groups.append({
            "id": request["id"],
            "included": fits,
            "status": "included" if fits else "whole_group_over_budget",
            "image_rgb_sha256": pixels,
            "preflight": rows,
        })
    require(len(systems) <= 1, "The verifier system instructions differ")
    return {
        "schema_version": 1,
        "original_requests": str(requests_path),
        "asset_root": str(root),
        "prepare_outputs": {family: str(folder) for family, folder in prep.items()},
        "models": models,
        "groups": groups,
        "included_count": len(common),
        "excluded_count": len(requests) - len(common),
        "max_group_requests": MAX_GROUPS,
    }, common, assets


def lock_files(out, requests_path, preps, assets):
    files = {out / "paired.json", out / "requests.json", requests_path} | assets
    for folder in preps.values():
        files |= {folder / name for name in PREP_FILES | {"SHA256SUMS"}}
    return files


def match(requests_path, prep7, prep8, out_dir, *, asset_root=None):
    """Write a new pair directory even when every registered group is blocked."""
    requests_path = safe_path(Path(requests_path).absolute())
    preps = {family: safe_path(Path(path).absolute())
             for family, path in zip(FAMILIES, (prep7, prep8), strict=True)}
    out = Path(out_dir).absolute()
    require(out == out.resolve(), "Expected a canonical output path")
    root = safe_path(Path(asset_root).absolute()) if asset_root else requests_path.parent
    paired, common, assets = pair_plan(requests_path, preps, root)
    out.mkdir(mode=0o700, exist_ok=False)
    write_json(out / "paired.json", paired)
    write_json(out / "requests.json", common)
    entries = {
        str(safe_path(path)): file_sha(path)
        for path in sorted(lock_files(out, requests_path, preps, assets))
    }
    with (out / "request.sha256").open("x", encoding="utf-8") as stream:
        for path, value in entries.items():
            stream.write(f"{value}  {path}\n")
    return paired


def verify_lock(out_dir):
    """Rebuild the exact common subset and validate the path-bound lock."""
    out = safe_path(Path(out_dir).absolute())
    lock = parse_receipt(out / "request.sha256")
    require(
        all(
            str(path) in lock and file_sha(path) == lock[str(path)]
            for path in (out / "paired.json", out / "requests.json")
        ),
        "The locked request body or pair ledger changed",
    )
    paired = read_json(out / "paired.json")
    requests_path = safe_path(paired["original_requests"])
    root = safe_path(paired["asset_root"])
    preps = {family: safe_path(paired["prepare_outputs"][family]) for family in FAMILIES}
    rebuilt, common, assets = pair_plan(requests_path, preps, root)
    expected = lock_files(out, requests_path, preps, assets)
    require(
        set(lock) == {str(path) for path in expected}
        and all(file_sha(path) == lock[str(path)] for path in expected)
        and paired == rebuilt
        and read_requests(out / "requests.json") == common,
        "Frozen pair receipt changed",
    )
    return paired


def verify(out_dir, infer7, infer8):
    """Return both ordered model result lists after all alignment checks."""
    paired = verify_lock(out_dir)
    included = [group for group in paired["groups"] if group["included"]]
    require(bool(included), "No scheduled common request")
    outputs = {}
    for family, path in zip(FAMILIES, (infer7, infer8), strict=True):
        folder = safe_path(Path(path).absolute())
        prepared, model, metrics = checked_vlm(folder, family, False)
        expected = [group["preflight"][family] for group in included]
        require(
            expected == prepared
            and paired["models"][family] == model
            and metrics["precision"] == "torch.bfloat16"
            and metrics["attention"] == "sdpa"
            and metrics["logical_device"] == "cuda:0"
            and "RTX 4090" in metrics["device"],
            "Inference ledger or backend differs from frozen preflight",
        )
        rows = read_json(folder / "results.json")
        require(
            isinstance(rows, list) and len(rows) == len(expected),
            "Incomplete inference ledger",
        )
        journal = [
            json.loads(line, object_pairs_hook=unique_keys)
            for line in (folder / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        require(journal == rows, "Inference journal differs from finished results")
        for row, source in zip(rows, expected, strict=True):
            count = row["new_tokens"]
            require(
                row["id"] == source["id"]
                and row["input_tokens"] == source["input_tokens"]
                and row["visual_tokens"] == source["visual_tokens"]
                and isinstance(row["text"], str)
                and type(count) is int
                and 0 < count <= MAX_NEW
                and type(row["seconds"]) in (int, float)
                and isfinite(row["seconds"]) and row["seconds"] >= 0
                and (row["finish"] == "stop" or (row["finish"] == "length" and count == MAX_NEW)),
                "Invalid or misaligned inference response",
            )
        outputs[family] = rows
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("lock")
    for name in ("requests", "prep7", "prep8", "out"):
        lock.add_argument(f"--{name}", type=Path, required=True)
    lock.add_argument("--asset-root", type=Path)
    check_lock = commands.add_parser("verify-lock")
    check_lock.add_argument("--pair", type=Path, required=True)
    check = commands.add_parser("check")
    for name in ("pair", "infer7", "infer8"):
        check.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.command == "lock":
        rows = match(args.requests, args.prep7, args.prep8, args.out, asset_root=args.asset_root)
    elif args.command == "verify-lock":
        rows = verify_lock(args.pair)
    else:
        rows = verify(args.pair, args.infer7, args.infer8)
        print(json.dumps({family: len(results) for family, results in rows.items()}))
        return
    print(json.dumps({key: rows[key] for key in ("included_count", "excluded_count")}))


if __name__ == "__main__":
    main()
