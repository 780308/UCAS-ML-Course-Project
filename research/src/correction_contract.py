"""Matched viewer-relative inputs, training projections and paired evaluation checks."""

import json
import re
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "answer_correction.json"
POLICY = json.loads(CONFIG.read_text(encoding="utf-8"))
GROUPS = POLICY["development_exclusions"]
TASK = "viewer_relative_position"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode("utf-8")).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def nonempty(value):
    return isinstance(value, str) and bool(value.strip()) and value == value.strip()


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text).casefold() if c.isalnum())


def question(item):
    return item["stem"] + "".join(
        f"\n{letter}. {choice}" for letter, choice in zip("ABCD", item["options"])
    )


def validate_inputs(items):
    """Check the complete preselection inventory, including subsequently excluded rows."""
    require(type(items) is list and items, "Empty inventory")
    seen, versions, splits, sources = set(), set(), {}, {}
    routes, prompts = {}, set()
    blocked = [normalized(s) for s in GROUPS["groups"] + GROUPS["catalogue_ids"]]
    for item in items:
        text_keys = ("version", "id", "route", "source", "scene", "stem")
        keys = {
            *text_keys,
            "split",
            "task",
            "source_sha256",
            "video_sha256",
            "options",
            "times_ms",
            "samples",
        }
        require(isinstance(item, dict) and set(item) == keys, "Unexpected input schema")
        require(all(nonempty(item[k]) for k in text_keys), "Missing input metadata")
        require(item["id"] not in seen, "Duplicate item ID")
        seen.add(item["id"])
        versions.add(item["version"])
        require(item["task"] == TASK, "Wrong task")
        split = item["split"]
        require(split in ("train", "holdout"), "Unknown split")
        identities = [normalized(item[k]) for k in ("source", "route", "scene")]
        require(
            all(identities) and not any(b in i for b in blocked for i in identities),
            "Development source or missing identity",
        )
        require(
            routes.setdefault(identities[1], item["route"]) == item["route"],
            "Use one canonical spelling per route",
        )
        original, clip = item["source_sha256"], item["video_sha256"]
        for value in (original, clip):
            require(is_hash(value) and value not in GROUPS["known_sha256"], "Blocked or invalid media")
        require(sources.setdefault(identities[0], original) == original, "Inconsistent source")
        # Match digests across original and derived media, including across fields.
        for key in [("identity", i) for i in identities] + [("bytes", original), ("bytes", clip)]:
            require(splits.setdefault(key, split) == split, "Cross-split reuse")
        times, options = item["times_ms"], item["options"]
        require(
            isinstance(times, list)
            and len(times) in (1, 2)
            and all(type(t) is int and t >= 0 for t in times)
            and times == sorted(set(times)),
            "Invalid requested times",
        )
        expected = (
            {"Left", "Right"}
            if len(times) == 1
            else {f"{a} then {b}" for a in ("Left", "Right") for b in ("Left", "Right")}
        )
        require(
            isinstance(options, list)
            and len(options) == len(expected)
            and all(nonempty(o) for o in options)
            and set(options) == expected,
            "Invalid ordered choices",
        )
        require(
            not any(tag in question(item) for tag in ("<image>", "<video>", "<audio>")),
            "Unexpected media placeholder",
        )
        signature = (clip, item["stem"])
        require(signature not in prompts, "Duplicate prompt on the same video")
        prompts.add(signature)
        samples = item["samples"]
        require(isinstance(samples, list) and samples, "Missing sampling evidence")
        pts = []
        for frame in samples:
            require(
                isinstance(frame, dict)
                and set(frame) == {"time_ms", "rgb_sha256"}
                and type(frame["time_ms"]) is int
                and frame["time_ms"] >= 0
                and is_hash(frame["rgb_sha256"]),
                "Invalid sample",
            )
            pts.append(frame["time_ms"])
            key = ("frame", frame["rgb_sha256"])
            require(splits.setdefault(key, split) == split, "Cross-split frame reuse")
        require(pts == sorted(set(pts)) and set(times) <= set(pts), "Missing or reordered evidence")
    require(len(versions) == 1, "Mixed input versions")
    require({i["split"] for i in items} == {"train", "holdout"}, "Missing split")
    return digest(items)


def training_pair(items, frozen_digest, judgments, judgment_sha256):
    """Require a decision for each frozen training ID. Return rows in frozen order."""
    require(validate_inputs(items) == frozen_digest, "Input freeze mismatch")
    require(digest(judgments) == judgment_sha256, "Decision freeze mismatch")
    train = [i for i in items if i["split"] == "train"]
    require(
        isinstance(judgments, dict) and set(judgments) == {i["id"] for i in train},
        "Judgment coverage mismatch",
    )
    counts, rows, changed = Counter(), [], []
    for item in train:
        j = judgments[item["id"]]
        require(
            isinstance(j, dict)
            and set(j) == {"input_sha256", "initial", "final", "verdict", "lock_sha256"}
            and j["input_sha256"] == digest(item),
            "Stale judgment",
        )
        verdict = j["verdict"]
        require(verdict in ("K", "C", "X", "U"), "Unknown review state")
        counts[verdict] += 1
        if verdict in ("X", "U"):
            continue
        letters = list("ABCD"[: len(item["options"])])
        require(
            j["initial"] in letters and j["final"] in letters and is_hash(j["lock_sha256"]),
            "Missing lock or invalid choice",
        )
        require((j["initial"] != j["final"]) == (verdict == "C"), "Verdict mismatch")
        if verdict == "C":
            changed.append(item["id"])
        rows.append((item, j["initial"], j["final"]))
    require(rows, "No jointly eligible training rows")
    return rows, changed, dict(counts)


def project(rows, column):
    """Project one arm to the instructor's ShareGPT shape, without review metadata."""
    require(column in ("B", "C"), "Only B and C have training data")
    return [
        {
            "messages": [
                {"role": "user", "content": "<video>" + question(item)},
                {"role": "assistant", "content": initial if column == "B" else final},
            ],
            "videos": [f"videos/{item['video_sha256']}.mp4"],
        }
        for item, initial, final in rows
    ]


def verify_pair(rows, changed, arms):
    """Compare each arm with the frozen source, including common-mode drift."""
    require(rows and set(arms) == {"B", "C"}, "Missing arm")
    for arm in arms:
        require(arms[arm] == project(rows, arm), "Training projection drift")
    actual = [row[0]["id"] for row, b, c in zip(rows, arms["B"], arms["C"], strict=True) if b != c]
    require(actual == changed, "Changed IDs do not match reviewed corrections")
    return bool(actual)


def control_digest(plan):
    """Remove only the arm-specific supervised choice before comparing controls."""
    trace = [
        [{k: v for k, v in e.items() if k != "supervised_choice"} for e in batch] for batch in plan["trace"]
    ]
    return digest({**plan, "trace": trace})


def check_execution(rows, plans, planned_sha256):
    """Check each supervised choice and both execution traces against the frozen plan."""
    require(rows and set(plans) == {"B", "C"}, "Missing execution plan")
    keys = {
        "base_sha256",
        "initial_state_sha256",
        "runtime_sha256",
        "resolved_config_sha256",
        "sampler_sha256",
        "optimizer_sha256",
        "seed",
        "steps",
        "trace",
    }
    for arm, plan in plans.items():
        require(isinstance(plan, dict) and set(plan) == keys, "Incomplete execution evidence")
        require(all(is_hash(plan[k]) for k in keys if k.endswith("_sha256")), "Invalid execution digest")
        require(
            type(plan["seed"]) is int and type(plan["steps"]) is int and plan["steps"] > 0,
            "Bad budget or seed",
        )
        expected = {
            item["id"]: (digest(item), initial if arm == "B" else final) for item, initial, final in rows
        }
        trace = plan["trace"]
        require(isinstance(trace, list) and len(trace) == plan["steps"], "Optimizer step mismatch")
        consumed = set()
        for batch in trace:
            require(isinstance(batch, list) and batch, "Empty optimizer step")
            for exposure in batch:
                require(
                    isinstance(exposure, dict)
                    and set(exposure)
                    == {
                        "id",
                        "input_sha256",
                        "prefix_sha256",
                        "loss_mask_sha256",
                        "answer_tokens",
                        "supervised_choice",
                    },
                    "Invalid exposure schema",
                )
                ident = exposure["id"]
                require(
                    nonempty(ident)
                    and ident in expected
                    and (exposure["input_sha256"], exposure["supervised_choice"]) == expected[ident]
                    and is_hash(exposure["prefix_sha256"])
                    and is_hash(exposure["loss_mask_sha256"])
                    and type(exposure["answer_tokens"]) is int
                    and exposure["answer_tokens"] > 0,
                    "Wrong item or missing supervision",
                )
                consumed.add(ident)
        require(consumed == set(expected), "Eligible training items missing from exposure trace")
        require(control_digest(plan) == planned_sha256, "Execution drift from the frozen plan")
    if not any(initial != final for _, initial, final in rows):
        return None
    return plans["B"]["base_sha256"]


def evaluate(
    items, frozen_digest, references, runs, checkpoints, decoding_sha256, *, base_sha256, gold_sha256
):
    """Bind prediction envelopes to the same held-out input manifest before scoring."""
    from paired_score import score

    require(validate_inputs(items) == frozen_digest, "Input freeze mismatch")
    require(is_hash(base_sha256), "Correction effect unidentifiable without a matched intervention")
    require(digest(references) == gold_sha256, "Gold freeze mismatch")
    held = [i for i in items if i["split"] == "holdout"]
    require(set(references) == {i["id"] for i in held}, "Gold coverage mismatch")
    gold = []
    for item in held:
        ref = references[item["id"]]
        require(
            isinstance(ref, dict)
            and set(ref) == {"input_sha256", "answer", "locks"}
            and ref["input_sha256"] == digest(item),
            "Gold input mismatch",
        )
        locks = ref["locks"]
        require(
            isinstance(locks, list)
            and len(locks) == 2
            and all(is_hash(v) for v in locks)
            and locks[0] != locks[1],
            "Two distinct reference receipts required",
        )
        gold.append(
            {
                "id": item["id"],
                "route": item["route"],
                "choices": len(item["options"]),
                "input_sha256": digest(item),
                "answer": ref["answer"],
            }
        )
    require(
        set(runs) == set(checkpoints) == {"A", "B", "C"}
        and is_hash(decoding_sha256)
        and all(is_hash(c) for c in checkpoints.values()),
        "Missing evaluation controls",
    )
    require(checkpoints["A"] == base_sha256, "A must be the unmodified training base")
    predictions = {}
    for arm, run in runs.items():
        require(
            isinstance(run, dict)
            and set(run) == {"arm", "model_sha256", "holdout_sha256", "decoding_sha256", "predictions"}
            and run["arm"] == arm
            and run["model_sha256"] == checkpoints[arm]
            and run["holdout_sha256"] == digest(held)
            and run["decoding_sha256"] == decoding_sha256,
            "Evaluation run mismatch",
        )
        predictions[arm] = run["predictions"]
    return score(gold, predictions)
