"""Separate a verified development pilot from its private inspection inventory.

Use only with outputs of the authenticated production ledger. No automatic
registration or training export is created for the inspection population.
"""

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from course_r16_counts import TASKS, canonical, validate
from course_r16_pairs import decode
from course_r16_vlm import read_json, write_json
from course_r17_export import (
    CLOCK,
    DATASET,
    SCOPE,
    VIDEO,
    _verify_dataset,
    export_pilot,
    select_pilot,
)
from course_r17_ledger import Ledger
from course_r17_production import GRADES, SEED, _review_rows, clean_m0
from course_r17_release import require
from spatial_pipeline.qa.dataset import file_sha256

NOTICE = """# Private inspection material

This directory is for review on the controlled lab host. It is not a course
submission. Mechanical grades assess data risks. They never grant approval.
The inspection pool includes uncertain, unreviewed and quarantined cases.
Use only the sibling pilot for structural rehearsal. Its K records reflect
training-side AI evidence, without human certification, split clearance for
formal use, or a verified formal loader. Keep all files private.
"""


def _pin(path):
    require(
        path.is_file() and not path.is_symlink() and path.resolve() == path,
        "Missing or indirect file",
    )
    return file_sha256(path)


def _validate(book):
    require(isinstance(book, Ledger), "A verified production ledger is required")
    raw = book.production
    facts = _review_rows(raw, book.structural)
    entries = book.inventory.entries
    parents = [e for e in entries if e.kind == "parent"]
    lookup = {v["id"]: v for v in raw["candidates"]}
    require(
        [e.ident for e in parents] == list(lookup)
        and len(lookup) == len(raw["candidates"]) == len(facts)
        and len(entries) == len({e.ident for e in entries})
        and set(book.ratings) == {e.ident for e in entries},
        "Inventory membership or order drift",
    )
    facts = {e["id"]: e for e in facts}
    used = set()
    for e in entries:
        require(
            e.parent in lookup and e.rating == book.ratings[e.ident],
            "Stale entry or parent",
        )
        ref = facts[e.parent]
        row = json.loads(e.payload)
        validate(row)
        require(
            row["id"] == e.ident
            and e.task == row["task"]
            and e.payload == canonical(row)
            and all(
                getattr(e, k) == ref[k]
                for k in ("grade", "screen_grade", "unit", "group", "task", "slot")
            ),
            "Canonical record or mechanical mapping changed",
        )
        if e.kind == "parent":
            require(
                e.parent == e.ident and e.payload == canonical(lookup[e.parent]),
                "Parent changed",
            )
        else:
            require(
                e.kind in ("W1", "W2")
                and e.parent != e.ident
                and {k: v for k, v in row.items() if k not in ("id", "question")}
                == {
                    k: v
                    for k, v in lookup[e.parent].items()
                    if k not in ("id", "question")
                },
                "A wording child changed semantic fields",
            )
        if e.disposition == "strict":
            require(
                e.rating == "K" and e.task != "T1" and e.parent not in used,
                "Duplicate, uncalibrated or non-K strict entry",
            )
            if e.task == "T3":
                require(
                    book.motion[e.ident]["status"] == "confirmed",
                    "Motion identity unresolved",
                )
            used.add(e.parent)
    require(
        book.pilot == select_pilot(book.inventory, limit=999)
        and book.summary["pilot"] == len(book.pilot)
        and book.summary["strict_all"] == len(used)
        and book.summary["parent_counts"]["rows"] == len(parents),
        "Pilot or inventory counts changed",
    )
    source_slot = {
        v["video_path"]: raw["candidate_slots"][v["id"]] for v in raw["candidates"]
    }
    for s in raw["slots"]:
        if s["status"] in ("completed", "zero"):
            require(
                s["video"] not in source_slot or source_slot[s["video"]] == s["slot"],
                "Wrong slot",
            )
            source_slot[s["video"]] = s["slot"]
    replay = clean_m0([(source_slot[v["video_path"]], v) for v in raw["raw"]])
    require(
        all(canonical(replay[k]) == canonical(raw[k]) for k in replay), "Raw flow drift"
    )
    return parents


def _stat(records):
    totals = {}
    for t in TASKS:
        sub = [r for r in records if r["task"] == t]
        labels = Counter(r["answer"] for r in sub)
        sources = Counter(r["video_path"] for r in sub)
        denom = len(sub)
        totals[t] = {
            "rows": denom,
            "answer_counts": dict(labels),
            "distinct_videos": len(sources),
            "maximum_rows_from_one_video": max(sources.values(), default=0),
            "largest_source_share": max(sources.values()) / denom if denom else None,
            "source_HHI": sum((n / denom) ** 2 for n in sources.values())
            if denom
            else None,
        }
    return totals


def _members(folder):
    files = sorted(folder.rglob("*"))
    require(
        all(
            not p.is_symlink()
            and (p.is_dir() or (p.is_file() and p.stat().st_nlink == 1))
            and (p.stat().st_mode & 0o077) == 0
            for p in files
        ),
        "Shared or indirect package member",
    )
    return {
        p.relative_to(folder).as_posix(): _pin(p)
        for p in files
        if p.is_file() and p != folder / "SHA256SUMS"
    }


def verify(folder, book, *, decode_media=True):
    """Independently reopen file membership, lineage, media and the pilot order."""
    folder = Path(folder)
    require(
        folder.is_absolute()
        and folder.resolve() == folder
        and (folder.stat().st_mode & 0o077) == 0,
        "Not a private direct path",
    )
    parents = _validate(book)
    paths = _members(folder)
    manifest = folder / "SHA256SUMS"
    require(
        _pin(manifest)
        and manifest.read_text()
        == "".join(f"{pin}  {name}\n" for name, pin in paths.items()),
        "Package file tree changed",
    )
    graded = folder / "inspection"
    pilot = folder / "r17-development-pilot"
    retained = folder / "retained"
    require(
        set(folder.iterdir()) == {manifest, graded, pilot, retained}
        and {p.name for p in retained.iterdir()}
        == {
            "production.json",
            "flow.json",
            "evidence.json",
            "strict.json",
            "answer_distribution.json",
        }
        and {p.name for p in pilot.iterdir()}
        == (
            {
                "inventory.json",
                "ids.json",
                "canonical.json",
                "dataset",
                "verification.json",
            }
            if book.pilot
            else {"inventory.json"}
        ),
        "Extra or missing review material",
    )
    require(
        {p.name for p in graded.iterdir()}
        == {"qa_pairs.json", "index.json", "videos", "README.md"},
        "The inspection pool may not have a training registration",
    )
    require(
        (graded / "README.md").read_text() == NOTICE
        and canonical(read_json(graded / "qa_pairs.json"))
        == canonical(book.production["candidates"])
        and canonical(read_json(graded / "index.json"))
        == canonical([e.summary() for e in parents]),
        "Inspection bytes changed",
    )
    expected = {r["video_path"] for r in book.production["candidates"]}
    require(
        {p.relative_to(graded).as_posix() for p in (graded / "videos").iterdir()}
        == expected,
        "Inspection coverage mismatch",
    )
    for key in expected:
        check = VIDEO.fullmatch(key)
        require(
            check and _pin(graded / key) == check[1], "Inspection media hash mismatch"
        )
        if decode_media:
            decode(graded / key, set(), clock=CLOCK)
    registry = read_json(pilot / "inventory.json")
    parent_grades = Counter(e.grade for e in parents)
    target = {
        "schema": "r17-development-inventory-v2",
        "scope": SCOPE,
        "status": "selected_strict_pilot" if book.pilot else "empty_strict_inventory",
        "selection_seed": SEED,
        "counts": {
            "graded_parents": len(parents),
            "strict_variants": len(book.inventory.strict),
            "strict_units": len({e.unit for e in book.inventory.strict}),
            "selected": len(book.pilot),
        },
        "parent_grades": {g: parent_grades[g] for g in GRADES},
        "dispositions": dict(Counter(e.disposition for e in book.inventory.entries)),
        "graded_inventory": [e.summary() for e in book.inventory.entries],
        "strict_inventory": [e.ident for e in book.inventory.strict],
        "selected_ids": book.pilot,
    }
    require(
        canonical(registry) == canonical(target),
        "Strict book mismatch",
    )
    selected = {e.ident: json.loads(e.payload) for e in book.inventory.strict}
    if book.pilot:
        rows = [selected[k] for k in book.pilot]
        require(
            canonical(read_json(pilot / "canonical.json")) == canonical(rows)
            and read_json(pilot / "ids.json") == book.pilot,
            "Pilot order changed",
        )
        # An unkeyed manifest alone cannot authorize edited training rows.
        media = _verify_dataset(pilot / "dataset", rows, _pin(pilot / "canonical.json"))
        samples = len(rows)
        expected_check = {
            "scope": SCOPE,
            "registry": DATASET,
            "samples": samples,
            "loader": "unverified",
            "preflight_stdout": (
                f"{DATASET}: {samples} samples, {len(media)} unique videos\n"
                f"Preflight OK: {samples} examples, ffmpeg= True"
            ),
            "media": media,
            "file_sha256": {
                name: _pin(pilot / name)
                for name in (
                    "canonical.json",
                    "ids.json",
                    "inventory.json",
                    "dataset/train.json",
                    "dataset/dataset_info.json",
                    "dataset/manifest.json",
                )
            },
        }
        require(
            canonical(read_json(pilot / "verification.json"))
            == canonical(expected_check),
            "Verification record mismatch",
        )
    else:
        require(
            not (pilot / "dataset").exists(), "An empty pilot must not be registered"
        )
    require(
        canonical(read_json(retained / "flow.json")) == canonical(book.summary)
        and canonical(read_json(retained / "evidence.json"))
        == canonical(
            {
                "audit": book.audit,
                "pre_confirmation": book.primitive,
                "final": book.ratings,
                "points": book.motion,
                "held_groups": sorted(book.held),
                "structural": book.structural,
            }
        )
        and canonical(read_json(retained / "production.json"))
        == canonical(book.production)
        and canonical(read_json(retained / "strict.json"))
        == canonical(list(selected.values()))
        and canonical(read_json(retained / "answer_distribution.json"))
        == canonical(
            {
                "raw": _stat(book.production["raw"]),
                "graded": _stat(book.production["candidates"]),
                "strict": _stat(list(selected.values())),
            }
        ),
        "Retained evidence mismatch",
    )
    return {
        "files": len(paths),
        "inspection": len(parents),
        "videos": len(expected),
        "strict_count": len(selected),
        "pilot": len(book.pilot),
        "digest": _pin(manifest),
    }


def package(destination, book, sources):
    """Write once to a fresh version, leaving the authenticated old sources intact."""
    destination = Path(destination)
    require(
        destination.is_absolute()
        and destination.resolve() == destination
        and re.fullmatch(r"reviewed-b[0-9]{2}-v[0-9]+", destination.name) is not None
        and destination.parent.is_dir()
        and destination.parent.stat().st_mode & 0o077 == 0
        and not destination.exists()
        and not destination.is_symlink(),
        "Choose a fresh private review version",
    )
    parents = _validate(book)
    with TemporaryDirectory(prefix=".review-", dir=destination.parent) as scratch:
        ready = Path(scratch) / "result"
        graded = ready / "inspection"
        kept = ready / "retained"
        (graded / "videos").mkdir(mode=0o700, parents=True)
        kept.mkdir(mode=0o700)
        (graded / "README.md").write_text(NOTICE)
        write_json(graded / "qa_pairs.json", book.production["candidates"])
        write_json(graded / "index.json", [e.summary() for e in parents])
        seen = {v["video_path"] for v in book.production["candidates"]}
        for rel in sorted(seen):
            check = VIDEO.fullmatch(rel)
            require(check and rel in sources, "Missing or invalid candidate source")
            src = Path(sources[rel])
            require(_pin(src) == check[1], "Conflicting source bytes")
            shutil.copyfile(src, graded / rel)
            require(
                _pin(graded / rel) == _pin(src) == check[1],
                "Media changed while copying",
            )
        write_json(kept / "production.json", book.production)
        write_json(kept / "flow.json", book.summary)
        write_json(
            kept / "evidence.json",
            {
                "audit": book.audit,
                "pre_confirmation": book.primitive,
                "final": book.ratings,
                "points": book.motion,
                "held_groups": sorted(book.held),
                "structural": book.structural,
            },
        )
        strict = [json.loads(e.payload) for e in book.inventory.strict]
        write_json(kept / "strict.json", strict)
        write_json(
            kept / "answer_distribution.json",
            {
                "raw": _stat(book.production["raw"]),
                "graded": _stat(book.production["candidates"]),
                "strict": _stat(strict),
            },
        )
        export_pilot(
            ready / "r17-development-pilot", book.inventory, book.pilot, sources
        )
        paths = _members(ready)
        (ready / "SHA256SUMS").write_text(
            "".join(f"{v}  {k}\n" for k, v in paths.items())
        )
        info = verify(ready, book, decode_media=True)
        destination.mkdir(mode=0o700)
        try:
            ready.rename(destination)
        except OSError:
            destination.rmdir()
            raise
    require(
        verify(destination, book, decode_media=False) == info, "Moved artifact drift"
    )
    return info
