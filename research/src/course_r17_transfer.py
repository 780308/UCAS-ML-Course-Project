"""Read-only transfer checks for the teacher code and a future full-size dataset.

Supply trusted pins from an independently approved original selection. The
checker never extracts an archive or touches the proposed target directories.
It cannot establish permission, visual evidence or actual loader behavior.
"""

import argparse
import json
import re
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import course_r17_handoff as base
from spatial_pipeline.qa.dataset import file_sha256, portable_path, validate_record


def target_paths(code_dir, work_dir, run_name, model_dir=None):
    """Check target directories lexically, including both containment directions."""
    code = base._absolute(code_dir, "Code directory")
    work = base._absolute(work_dir, "Work directory")
    base._require(
        isinstance(run_name, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name),
        "Expected a single portable run name",
    )
    paths = [
        code / "train",
        code / "eval",
        work / base.TRAIN_ROOT,
        work / "val100",
        work / run_name,
    ]
    if model_dir is not None:
        paths.append(base._absolute(model_dir, "Model directory"))
    base._require(
        not any(
            a.is_relative_to(b) or b.is_relative_to(a)
            for a, b in combinations(paths, 2)
        ),
        "Proposed staging paths overlap",
    )
    return tuple(paths)


def _pinned(item):
    base._require(
        isinstance(item, (list, tuple)) and len(item) == 2,
        "Expected a frozen path and digest",
    )
    p = Path(item[0])
    expected = item[1]
    base._require(
        isinstance(expected, str)
        and base.SHA256.fullmatch(expected)
        and p.is_absolute()
        and p.is_file()
        and p.resolve() == p
        and 0 < p.stat().st_size <= base.MAX_JSON_BYTES,
        "Expected a direct, bounded, authenticated input",
    )
    raw = p.read_bytes()
    base._require(
        sha256(raw).hexdigest() == expected, "Independent source pin mismatch"
    )
    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=base._json_object,
            parse_constant=base._nonfinite,
        )
    except (ValueError, RecursionError) as error:
        raise base.HandoffError("Invalid frozen JSON") from error
    base._require(isinstance(value, list), "Expected an ordered array")
    return p, value


def _media_pins(records):
    pins = {}
    for entry in records:
        base._require(
            isinstance(entry, (tuple, list)) and len(entry) == 2,
            "A media pin must contain a direct path and a SHA-256",
        )
        path, digest = Path(entry[0]), entry[1]
        base._require(
            path.is_absolute()
            and path not in pins
            and isinstance(digest, str)
            and base.SHA256.fullmatch(digest),
            "Unexpected or duplicated media pin",
        )
        pins[path] = digest
    return pins


def _authenticate(sources, ordered_ids, media_pins):
    _, allowed = _pinned(ordered_ids)
    base._require(
        len(allowed) == base.SAMPLES
        and all(base._text(x) for x in allowed)
        and len(set(allowed)) == base.SAMPLES,
        "Expected 1,000 unique ordered selected IDs",
    )
    ids = set(allowed)
    media = {}
    missing = set()
    selection = []
    receipts = []
    seen = set()
    for item in sources:
        origin, rows = _pinned(item)
        base._require(origin not in seen, "Repeated canonical source")
        seen.add(origin)
        selected = 0
        for row in rows:
            try:
                validate_record(row)
            except (ValueError, TypeError, KeyError) as error:
                raise base.HandoffError(
                    "Invalid instructor canonical record or answer domain"
                ) from error
            if row["id"] not in ids:
                continue
            src = origin.parent / portable_path(row["video_path"])
            if src not in media:
                base._require(
                    src.resolve() == src
                    and src.is_file()
                    and src.suffix.lower() == ".mp4",
                    "Invalid canonical media",
                )
                media[src] = file_sha256(src)
                named = re.fullmatch(r"([0-9a-f]{64})[.]mp4", src.name, re.IGNORECASE)
                if named:
                    base._require(
                        named[1].lower() == media[src],
                        "Media differs from the digest in the frozen canonical path",
                    )
                if src in media_pins:
                    base._require(
                        media_pins[src] == media[src],
                        "Current media differs from the independently frozen digest",
                    )
                elif not named:
                    missing.add(src)
            selection.append(row | {"video_path": f"videos/{media[src]}.mp4"})
            selected += 1
        receipts.append(
            {
                "canonical_file": origin.name,
                "canonical_sha256": item[1],
                "selected_samples": selected,
            }
        )
    base._require(
        [r["id"] for r in selection] == allowed,
        "The frozen export order differs from canonical traversal",
    )
    base._require(media_pins.keys() <= media.keys(), "Media pin outside the selection")
    return selection, receipts, len(missing)


def verify_transfer(
    train_zip,
    code_zip,
    *,
    sources=(),
    ordered_ids=None,
    media_pins=(),
    code_dir="/gemini/code",
    work_dir="/gemini/code/course_work",
    run_name="run01",
    model_dir=None,
):
    """Verify an approved selection if available. Otherwise inspect archive structure only."""
    target_paths(code_dir, work_dir, run_name, model_dir)
    base._require(
        isinstance(sources, (list, tuple))
        and bool(sources) == (ordered_ids is not None),
        "Both ordered IDs and ordered sources are needed for binding",
    )
    base._require(not media_pins or sources, "Media pins require ordered sources")
    rows, receipts, missing = (
        _authenticate(sources, ordered_ids, _media_pins(media_pins))
        if sources
        else (None, None, None)
    )
    outcome = base.verify_handoff(
        train_zip,
        code_zip,
        code_dir=code_dir,
        work_dir=work_dir,
        run_name=run_name,
        model_dir=model_dir,
        reviewed_rows=rows,
    )
    if rows is not None:
        with base._read_archive(train_zip, "Training archive") as (archive, stream):
            report = outcome["training"]
            base._require(
                base._archive_hash(stream) == report["archive_sha256"],
                "Archive changed during checks",
            )
            entry = archive.getinfo(f"{base.TRAIN_ROOT}/manifest.json")
            manifest, digest = base._json_member(archive, entry, "Manifest")
            base._require(
                digest == report["manifest_sha256"] and manifest["sources"] == receipts,
                "Original canonical source receipts differ",
            )
    else:
        outcome["pending_checks"].append(
            "Original canonical hashes, legal answer domains and source media"
        )
    outcome["original_receipts_and_domains_checked"] = rows is not None
    outcome["all_selected_media_pinned"] = missing == 0
    outcome["unbound_selected_media"] = missing
    if missing:
        outcome["pending_checks"].append(
            "Supply independent original SHA-256 values for selected generic media paths"
        )
    outcome["pending_checks"].append(
        "Resolve actual mounted paths and verify independent approval of source pins"
    )
    return outcome


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, required=True)
    parser.add_argument("--code-zip", type=Path, required=True)
    parser.add_argument("--code-dir", default="/gemini/code")
    parser.add_argument("--work-dir", default="/gemini/code/course_work")
    parser.add_argument("--run-name", default="run01")
    parser.add_argument("--model-dir")
    parser.add_argument(
        "--source",
        dest="sources",
        nargs=2,
        metavar=("PATH", "SHA256"),
        action="append",
        default=[],
    )
    parser.add_argument("--ordered-ids", nargs=2, metavar=("PATH", "SHA256"))
    parser.add_argument(
        "--media",
        dest="media_pins",
        nargs=2,
        metavar=("PATH", "SHA256"),
        action="append",
        default=[],
    )
    parser.add_argument(
        "--require-source-binding",
        action="store_true",
        help="require verified canonical receipts, ordered row binding and pinned media",
    )
    args = vars(parser.parse_args(argv))
    require_source_binding = args.pop("require_source_binding")
    try:
        result = verify_transfer(**args)
        if require_source_binding:
            base._require(
                result["original_receipts_and_domains_checked"] is True
                and result["training"]["ordered_canonical_binding_checked"] is True
                and result["all_selected_media_pinned"] is True,
                "Source binding is incomplete. Check the ordered source and ID pins "
                "and the pins for selected media with generic paths.",
            )
    except base.HandoffError as error:
        parser.exit(2, f"{error}\n")
    except (ValueError, OSError) as error:
        message = (
            "Cannot verify the frozen source inputs."
            if require_source_binding
            else str(error)
        )
        parser.exit(2, f"{message}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
