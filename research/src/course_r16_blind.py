"""Prepare private, answer-free review folders and enforce ordered evidence locks."""

import hmac
import re
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from course_r15_reference import digest, require
from course_r16_additive import EVAL
from course_r16_counts import ARMS, canonical, validate
from course_r16_pairs import decode
from course_r16_vlm import read_json, write_json


def bindings(sources):
    require(
        all(
            re.fullmatch("[a-f0-9]{64}", record["sha256"])
            and name == f"videos/{record['sha256']}.mp4"
            for name, record in sources.items()
        ),
        "Source digest does not match the query",
    )


def review_order(selected, sources, secret):
    """Keep differences and one common control per source first. Hide priorities."""
    require(
        set(selected) == set(ARMS) and isinstance(secret, bytes) and len(secret) >= 16,
        "Bad study key",
    )
    bindings(sources)
    records, counts = {}, {}

    def sort_key(k):
        return hmac.new(secret, k.encode(), sha256).hexdigest()

    for arm in ARMS:
        seen = set()
        for row in selected[arm]:
            validate(row)
            key = row["id"]
            require(
                row["video_path"] in sources and key not in seen,
                "Unknown or duplicated review record",
            )
            require(
                key not in records or canonical(row) == canonical(records[key]),
                "Conflicting review record",
            )
            seen.add(key)
            records[key] = row
            counts[key] = counts.get(key, 0) + 1
    controls = set()
    for source in sources:
        common = [
            k
            for k, v in records.items()
            if v["video_path"] == source and counts[k] == len(ARMS)
        ]
        if common:
            controls.add(min(common, key=sort_key))
    queue = sorted(
        records,
        key=lambda k: (counts[k] == len(ARMS) and k not in controls, sort_key(k)),
    )
    result = {sort_key("alias/" + k)[:16]: records[k] for k in queue}
    require(len(result) == len(queue), "Alias collision")
    return result


def required(row, stage):
    require(stage in {"eight", "film"}, "Wrong stage")
    if stage == "eight":
        return list(EVAL)
    frames = row["metadata"]["frame_ids"]
    if row["task"] == "T4":
        return list(range(450))
    return list(range(frames[0], frames[-1] + 1))


def commitment(study, sources):
    return sha256(
        canonical([list(study.items()), {s: v["sha256"] for s, v in sources.items()}])
    ).hexdigest()


def inventory(folder):
    require(folder.is_dir() and folder.resolve() == folder, "Indirect review folder")
    files = {}
    for f in sorted(folder.rglob("*")):
        require(not f.is_symlink() and (f.is_file() or f.is_dir()), "Review path")
        if f.is_file():
            files[f.relative_to(folder).as_posix()] = digest(f)
    return sha256(canonical(files)).hexdigest()


def ready(study, sources, stage, dest, previous=None):
    """Make only this stage visible. Keep the private study map outside the folder."""
    bindings(sources)
    require(study and stage in {"eight", "film"}, "Empty study or wrong stage")
    require(dest.is_absolute() and dest.resolve() == dest, "Bad destination")
    if stage == "film":
        require(previous is not None, "Eight-frame lock required")
        check(study, sources, "eight", *previous)
    else:
        require(previous is None, "Out-of-order access")
    info = []
    needed = {}
    names = {}
    for alias, row in study.items():
        s = row["video_path"]
        frames = required(row, stage)
        needed.setdefault(s, set()).update(frames)
        names.setdefault(s, sha256(("media/" + alias).encode()).hexdigest()[:16])
        info.append(
            dict(
                alias=alias,
                question=row["question"],
                frames=frames,
                fps=15,
                folder=names[s],
            )
        )
    require(len(set(names.values())) == len(needed), "Media alias collision")
    dest.mkdir(mode=0o700)
    for s, ids in needed.items():
        src = Path(sources[s]["path"])
        require(
            src.resolve() == src
            and src.is_file()
            and digest(src) == sources[s]["sha256"],
            "Source changed",
        )
        folder = dest / names[s]
        folder.mkdir(mode=0o700)
        images = decode(src, ids)
        require(set(images) == ids, "Missing image")
        for i, image in images.items():
            if stage == "eight":
                image = image.resize((684, 384))
            with (folder / f"{i:03}.png").open("xb") as stream:
                image.save(stream, format="PNG", compress_level=1)
        del images
        require(digest(src) == sources[s]["sha256"], "Source drift")
    write_json(dest / "review.json", info)
    for item in sorted(dest.rglob("*"), reverse=True):
        item.chmod(0o400 if item.is_file() else 0o500)
    dest.chmod(0o500)
    return inventory(dest)


def validate_returns(study, stage, answers):
    require(
        isinstance(answers, list) and [r["alias"] for r in answers] == list(study),
        "Need one ordered response per item",
    )
    for item in answers:
        key = item["alias"]
        require(
            set(item)
            == {"alias", "status", "judgment", "observations", "reviewed_frames"},
            "Review fields",
        )
        require(
            item["status"] in {"judged", "uncertain", "unreviewed"},
            "Unknown review state",
        )
        frames = item["reviewed_frames"]
        require(
            isinstance(frames, list)
            and all(type(t) is int for t in frames)
            and sorted(set(frames)) == frames
            and set(frames) <= set(required(study[key], stage)),
            "Invalid frame record",
        )
        require(
            isinstance(item["observations"], str) and item["observations"].strip(),
            "Missing evidence or reason",
        )
        if item["status"] == "uncertain":
            require(frames == required(study[key], stage), "Incomplete coverage")
        if item["status"] == "judged":
            require(
                frames == required(study[key], stage)
                and isinstance(item["judgment"], str)
                and item["judgment"].strip(),
                "Incomplete coverage",
            )
        else:
            require(item["judgment"] is None, "Cannot force a choice")
            if item["status"] == "unreviewed":
                require(not frames, "Claimed review without inspection")


def lock(study, sources, stage, folder, expected, answers, private, prior=None):
    """Store the original review and return the hash for a separate trusted ledger."""
    require(
        stage in {"eight", "film"} and (prior is None) == (stage == "eight"),
        "Stage chain",
    )
    require(
        not private.resolve().is_relative_to(folder.resolve()),
        "Do not expose judgments",
    )
    require(inventory(folder) == expected, "Changed blind input")
    if stage == "film":
        check(study, sources, "eight", *prior)
    validate_returns(study, stage, answers)
    write_json(
        private,
        dict(
            stage=stage,
            at=datetime.now().astimezone().isoformat(),
            source=commitment(study, sources),
            materials=expected,
            prior=prior[2] if prior else None,
            answers=answers,
        ),
    )
    private.chmod(0o400)
    return folder, private, digest(private)


def check(study, sources, stage, folder, record, pin):
    require(digest(record) == pin, "Review receipt changed")
    evidence = read_json(record)
    require(
        evidence["stage"] == stage
        and evidence["source"] == commitment(study, sources)
        and evidence["materials"] == inventory(folder),
        "Wrong study or stage",
    )
    validate_returns(study, stage, evidence["answers"])
    return evidence


def paired(study, sources, first, second):
    """Provide a verified pair only after both complete review logs are pinned."""
    before = check(study, sources, "eight", *first)
    after = check(study, sources, "film", *second)
    require(
        before["prior"] is None
        and after["prior"] == first[2]
        and datetime.fromisoformat(before["at"]) <= datetime.fromisoformat(after["at"]),
        "Lock order",
    )
    return before["answers"], after["answers"]
