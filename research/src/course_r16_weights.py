"""Offline structural and byte-level checks for the registered 8B snapshot."""

import argparse
import hashlib
import json
from collections import Counter
from math import prod
from pathlib import Path

from course_r16_vlm import read_json, require, unique_keys

REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
SHARDS = {
    "model-00001-of-00004.safetensors": (
        4902275944,
        "d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa",
    ),
    "model-00002-of-00004.safetensors": (
        4915962496,
        "8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5",
    ),
    "model-00003-of-00004.safetensors": (
        4999831048,
        "83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192",
    ),
    "model-00004-of-00004.safetensors": (
        2716270024,
        "0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5",
    ),
}
# The repository represents small, non-LFS files with Git blob IDs.
BLOBS = {
    "README.md": "06fb2c8220b4fb51ccca87dd694ef9d240c36745",
    "chat_template.json": "1081bacf1af7c7c6de4a585ce02cd0fd34e382da",
    "config.json": "0e2df614c5fe1ad2b6b540c8625bebf2d7ec43ca",
    "generation_config.json": "e116347d7ef42621c7a5957f82c015c38d939c1f",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "model.safetensors.index.json": "5857ec62530eb589b1876034dd5386f1d98131a6",
    "preprocessor_config.json": "2ea84a437d448ff71b08df68fdd949d5cc4ebb64",
    "tokenizer.json": "c6cc1014128b19d1fc46b1d30a23e3b1d35db421",
    "tokenizer_config.json": "d3d3763207692c78780f4bf42d4dadf49a5c8012",
    "video_preprocessor_config.json": "3ba673a5ad7d4d13f54155ecd38b2a94a6dac8fe",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}


def parse_header(path, file_bytes, expected_names, headers_only=False):
    require(path.is_file() and not path.is_symlink(), "Indirect shard")
    length = path.stat().st_size
    require(
        8 <= length <= file_bytes and (headers_only or length == file_bytes),
        "Shard length",
    )
    with path.open("rb") as stream:
        header = int.from_bytes(stream.read(8), "little")
        require(1 <= header <= min(length - 8, 1024**2), "Header length")
        data = json.loads(stream.read(header), object_pairs_hook=unique_keys)
    data.pop("__metadata__", None)
    require(set(data) == expected_names, "Index mismatch")
    cursor = 0
    for item in sorted(data.values(), key=lambda row: row["data_offsets"][0]):
        start, end = item["data_offsets"]
        shape = item["shape"]
        require(
            item["dtype"] == "BF16"
            and type(start) is int
            and type(end) is int
            and isinstance(shape, list)
            and all(type(n) is int and n > 0 for n in shape)
            and start == cursor
            and end - start == 2 * prod(shape),
            "Tensor layout",
        )
        cursor = end
    require(8 + header + cursor == file_bytes, "Payload size")
    return {name: tuple(value["shape"]) for name, value in data.items()}


def check(model, prefixes=None):
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    require(model.is_dir() and model.resolve() == model, "Model root")
    for name, expected in BLOBS.items():
        path = model / name
        require(path.is_file() and not path.is_symlink(), "Missing model asset")
        raw = path.read_bytes()
        require(
            hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == expected,
            "Git blob mismatch",
        )
    index = read_json(model / "model.safetensors.index.json")
    mapping = index["weight_map"]
    require(set(mapping.values()) == set(SHARDS), "Wrong shard set")
    shapes = {}
    verified = 0
    for name, (size, expected) in SHARDS.items():
        path = model / name if prefixes is None else prefixes / (name + ".part")
        if prefixes is None:
            require(
                path.is_file()
                and not path.is_symlink()
                and path.stat().st_size == size,
                "Incomplete shard",
            )
            with path.open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                    "Shard digest",
                )
            verified += 1
        shapes.update(
            parse_header(
                path,
                size,
                {k for k, v in mapping.items() if v == name},
                prefixes is not None,
            )
        )
    total = sum(prod(shape) for shape in shapes.values())
    require(total * 2 == index["metadata"]["total_size"], "Index total")
    config = Qwen3VLConfig.from_pretrained(str(model), local_files_only=True)
    with torch.device("meta"):
        net = Qwen3VLForConditionalGeneration(config)
    require(
        {k: tuple(t.shape) for k, t in net.state_dict().items()} == shapes,
        "Installed model structure differs",
    )
    return dict(
        revision=REVISION,
        git_blobs=len(BLOBS),
        tensors=len(shapes),
        parameters=total,
        bf16_bytes=2 * total,
        expected_file_bytes=sum(s for s, _ in SHARDS.values()),
        tensors_per_shard=[Counter(mapping.values())[k] for k in SHARDS],
        native_meta_shapes_match=True,
        header_only=prefixes is not None,
        verified_shards=verified,
        complete=verified == 4,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument(
        "--prefixes", type=Path, help="Check headers only on sequential .part files"
    )
    args = cli.parse_args()
    print(json.dumps(check(args.model, args.prefixes), indent=2))
