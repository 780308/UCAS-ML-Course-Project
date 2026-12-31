"""Bind post-lock technical evidence to ordered canonical rows and both readers.

Paths, item maps, reader decisions and all non-aggregate outputs are private.
An external operator authenticates the correspondence to the verified cache tree.
"""

from hashlib import sha256
from pathlib import Path
import re

from course_r16_counts import canonical
from course_r16_vlm import read_json
from course_r17_export import make_repair
from course_r17_ratings import (
    INAPPLICABLE,
    OPTIONS,
    TechnicalLock,
    technical_finding,
    verified_technical,
    verified_reviews,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def hash_file(path):
    require(path.is_file() and not path.is_symlink(), "Missing or indirect file")
    with path.open("rb") as stream:
        from hashlib import file_digest

        return file_digest(stream, "sha256").hexdigest()


def row_pins(canonical_rows, aliases, parents, repairs):
    """Disallow unapproved wording or more than one child per original."""
    rows = {v["id"]: v for v in canonical_rows}
    require(len(rows) == len(canonical_rows) == len(aliases), "Assignment mismatch")
    require(
        set(rows) == {v["id"] for v in aliases.values()}
        and all(canonical(rows[r["id"]]) == canonical(r) for r in aliases.values()),
        "Row substitution",
    )
    witnesses = {r.row["id"]: r for r in repairs}
    require(
        len(witnesses) == len(repairs) == len({r.parent_id for r in repairs})
        and set(witnesses) == set(parents)
        and set(witnesses) <= set(rows),
        "Missing or reused parent",
    )
    result = {}
    for alias, row in aliases.items():
        ident = row["id"]
        child = witnesses.get(ident)
        parent = parents.get(ident)
        if child is not None:
            require(
                child.parent_id == parent["id"] and child.parent_id not in rows,
                "Invalid parent binding",
            )
            expected = make_repair(
                parent, child.kind, role=child.role, attribute=child.attribute
            )
            require(
                expected == child and canonical(expected.row) == canonical(row),
                "Unapproved wording change",
            )
        result[alias] = sha256(canonical([row, parent])).hexdigest()
    return result


def evidence_map(directory, pins, rows, external):
    """Check the physical evidence bytes and item scopes against the issuance ledger."""
    require(
        isinstance(directory, Path)
        and directory.resolve() == directory
        and directory.is_dir(),
        "Evidence path",
    )
    index = read_json(directory / "index.json")
    require(
        index["operators"] == pins
        and list(index["items"]) == list(rows)
        and set(rows) == set(external),
        "Inconsistent technical index",
    )
    require(
        {p.name for p in directory.iterdir()} == {"index.json", *rows},
        "Unregistered evidence",
    )
    for alias, row in rows.items():
        require(re.fullmatch("[0-9a-f]{16}", alias), "Invalid alias")
        folder = directory / alias
        require(folder.is_dir() and not folder.is_symlink(), "Wrong evidence location")
        files = {p.name: hash_file(p) for p in sorted(folder.iterdir())}
        digest = sha256(canonical(files)).hexdigest()
        require(
            index["items"][alias]
            == dict(task=row["task"], files=files, evidence_sha256=digest)
            and digest == external[alias],
            "Technical evidence changed or swapped",
        )
        summary = read_json(folder / "summary.json")
        require(
            summary["canonical_geometry_and_format_reproduced"] is True
            and summary["task"] == row["task"]
            and summary["geometry_frame_ids"] == row["metadata"]["frame_ids"]
            and summary["geometry_timestamps_s"] == row["metadata"]["timestamps_s"]
            and list(summary["role_to_track"].values())
            == row["metadata"]["object_ids"],
            "Inconsistent task, frame, geometry or roles",
        )
        require(
            set(files) == {"summary.json", *(p["file"] for p in summary["panels"])}
            and len(files) > 1
            and all(
                k == "summary.json" or re.fullmatch(r"(?:frames-[0-9]{2}|path)\.png", k)
                for k in files
            ),
            "Unexpected evidence files",
        )
    return index["items"]


def verified_response(form, token, aliases, index):
    """Accept only a reader's own affirmative checks or explicit abstention."""
    require(
        isinstance(form, dict)
        and set(form) == {"reviewed", "token", "items"}
        and form["token"] == token
        and form["reviewed"] is True
        and list(form["items"]) == list(aliases),
        "Missing token, order, coverage or response",
    )
    results = {}
    for alias, row in aliases.items():
        task = row["task"]
        answer = form["items"][alias]
        require(
            set(answer)
            == {"seen", "note", "judgment", "checks", "wording_only", "repair"}
            and isinstance(answer["note"], str)
            and answer["note"].strip()
            and type(answer["wording_only"]) is bool,
            "Missing technical observation",
        )
        required = sorted(p for p in index[alias]["files"] if p.endswith(".png"))
        require(required and sorted(answer["seen"]) == required, "Unreviewed panels")
        value = answer["judgment"]
        status = (
            "uncertain"
            if value is None
            else "inapplicable"
            if value in INAPPLICABLE[task]
            else "judged"
        )
        require(
            not (status == "judged" and task == "T1"), "No independent metric anchor"
        )
        if answer["wording_only"]:
            suggestion = answer["repair"]
            require(
                value == "Inapplicable: ambiguous referent"
                and task in ("T2", "T3")
                and isinstance(suggestion, dict)
                and suggestion.get("kind") in ("W1", "W2")
                and set(suggestion) == (
                    {"kind", "answer", "evidence"}
                    | ({"role", "attribute"} if suggestion["kind"] == "W2" else set())
                )
                and suggestion.get("answer") in OPTIONS[task]
                and answer["checks"] == {
                    "affirmative_defect": True, "covers_required_scope": True
                }
                and isinstance(suggestion.get("evidence"), str)
                and suggestion["evidence"].strip()
                and (task == "T3" or suggestion["kind"] == "W2"),
                "Unsubstantiated wording repair",
            )
            make_repair(
                row, suggestion["kind"], role=suggestion.get("role"),
                attribute=suggestion.get("attribute"),
            )
        else:
            require(answer["repair"] is None, "Undeclared repair")
        event = dict(
            status=status,
            judgment=value,
            evidence_sha256=index[alias]["evidence_sha256"],
            checks=answer["checks"],
        )
        technical_finding(row, event)
        results[row["id"]] = event
    return results


def verify_locked(sources, primary, secondary, tech, index):
    """Recompute context and verify the per-ID evidence lock, not just hash syntax."""
    require(
        secondary is not None and isinstance(tech, TechnicalLock),
        "Two readers and a technical receipt required",
    )
    context, at, observed, other = verified_reviews(sources, primary, secondary)
    require(set(observed) == set(other), "Incomplete independent confirmation")
    by_id = {v["id"]: v for v in primary.study.values()}
    result = verified_technical(by_id, tech, context, at)
    record = read_json(tech.record)
    require(
        set(result) == set(by_id) and set(index) == set(primary.study),
        "Incomplete technical review",
    )
    for alias, row in primary.study.items():
        require(
            record["items"][row["id"]]["evidence_sha256"]
            == index[alias]["evidence_sha256"],
            "Technical receipt bound to another item",
        )
    return result
