"""Check a frozen private roster and its instructor export without printing raw data."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from course_r16_counts import evidence, validate
from course_r19_release import validate_numeric, precision_holds
from course_r19_optimization import optimize
from course_r19_union import capacity, optimize as augmented
from course_r19_supply import draw, unit, verify_rows


def read(path):
    return path.read_bytes()


def load(path):
    return json.loads(read(path))


def recount(ledger, freeze, dataset):
    """Run after verifying the private upstream receipts and eligibility decisions."""
    facts = {f["id"]: f for f in ledger["facts"]}
    questions = {r["id"]: r for r in ledger["candidates"]}
    if len(facts) != len(ledger["facts"]) or len(questions) != len(ledger["candidates"]):
        raise ValueError("Duplicate parent")
    for k, q in questions.items():
        validate(q)
        f = facts[k]
        if (evidence(q)[:2] != (f["timed"], f["unit"])
                or ledger["clips"][q["video_path"]]["slot"] != f["source"]):
            raise ValueError("Unbound evidence")
    m = load(freeze / "membership.json")
    args = (facts, ledger["levels"], questions, set(map(tuple, m["blocked"])),
            set(map(tuple, m["groups"])), set(m["support"]))
    if "reserve" in m:
        approved = set(m["reserve"])
        keys = augmented(*args, approved)
        base = capacity(*args, set())
        if (capacity(*args, approved) != m["joint_max"] or base != m["baseline_max"]
                or set(keys) & approved != set(m["used"])
                or len(m["used"]) < max(0, 1000 - base)):
            raise ValueError("Incorrect supplemental budget")
    else:
        keys = optimize(*args)
    if keys != m["ids"] or draw(keys, facts) != load(freeze / "draw.json"):
        raise ValueError("Selection or panel drift")
    validate_numeric([questions[k] for k in keys])
    if precision_holds(facts, ledger["levels"], questions, set(map(tuple, m["blocked"])),
                       set(map(tuple, m["groups"]))):
        raise ValueError("Missed numeric hold")
    manifest = load(dataset / "manifest.json")
    verify_rows([questions[k] for k in keys], load(dataset / "train.json"), manifest)
    if {str(p.relative_to(dataset)) for p in (dataset / "videos").rglob("*")} != set(manifest["video_sha256"]):
        raise ValueError("Unexpected media")
    for v, digest in manifest["video_sha256"].items():
        file = dataset / v
        if file.resolve() != file or sha256(read(file)).hexdigest() != digest:
            raise ValueError("Broken media")
        if ledger["clips"][v]["tree"]["video.mp4"] != digest:
            raise ValueError("Media drift")
    return dict(samples=len(keys), videos=manifest["unique_videos"],
                evidence_units=len({unit(facts[k]) for k in keys}),
                time_pass=sum(facts[k]["timed"] for k in keys),
                tasks=Counter(facts[k]["task"] for k in keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("ledger", "freeze", "dataset"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(recount(load(args.ledger), args.freeze, args.dataset.resolve()), indent=2))
