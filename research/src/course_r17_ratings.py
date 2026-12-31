"""Reconcile locked blind reviews without exporting answers or observations.

Assignment, material and receipt pins come from a separate trusted ledger.
A digest verifies integrity. Reader identity, isolation and the provenance of
technical evidence depend on the operator's independent access and audit logs.
"""

import json
import re
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_EVEN, Decimal
from hashlib import sha256
from pathlib import Path

from course_r15_reference import require
from course_r16_blind import bindings, commitment, paired, validate_returns
from course_r16_counts import ARMS, canonical, evidence, validate
from course_r16_vlm import unique_keys

OPTIONS = {
    "T2": {"front-left", "front-right", "back-left", "back-right"},
    "T3": {"forward", "backward", "left", "right"},
    "T4": {"straight", "left turn", "right turn", "u-turn"},
}
INAPPLICABLE = {
    "T1": ("Inapplicable: ambiguous referent", "Inapplicable: no visible surfaces"),
    "T2": ("Inapplicable: ambiguous referent", "Inapplicable: degenerate reference"),
    "T3": (
        "Inapplicable: ambiguous referent",
        "Inapplicable: stationary object",
        "Inapplicable: deformation only",
        "Inapplicable: no legal direction",
    ),
    "T4": (
        "Inapplicable: rotation in place",
        "Inapplicable: no travel",
        "Inapplicable: no legal path option",
    ),
}
VISUAL_CHECKS = {
    "T1": ("distinct_surfaces", "visible_scale", "query_time"),
    "T2": ("distinct_roles", "stable_quadrant", "query_time"),
    "T3": (
        "physical_identity",
        "fixed_landmark",
        "whole_object_translation",
        "initial_camera_frame",
        "interval_attribution",
    ),
    "T4": ("travel_not_rotation", "path_coverage"),
}
TECHNICAL_CHECKS = {
    "T1": ("distinct_surfaces",),
    "T2": ("stable_quadrant", "nondegenerate_baseline"),
    "T3": (
        *VISUAL_CHECKS["T3"],
        "continuous_identity",
        "visible_change",
        "static_controls_checked",
        "no_competing_trajectories",
    ),
    "T4": (*VISUAL_CHECKS["T4"], "initial_final_headings", "intervening_turns"),
}
HEX = re.compile(r"[0-9a-f]{64}")
ALIAS = re.compile(r"[0-9a-f]{16}")
READER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
METERS = re.compile(r"(?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,8})?")
Lock = tuple[Path, Path, str]


@dataclass(frozen=True)
class ReviewPair:
    reader: str
    study: dict
    assignment: str
    eight: Lock
    film: Lock
    materials: tuple[str, str]


@dataclass(frozen=True)
class TechnicalLock:
    record: Path
    pin: str


@dataclass(frozen=True)
class RatingPack:
    sources: dict
    primary: ReviewPair
    independent: ReviewPair | None = None
    technical: TechnicalLock | None = None


@dataclass(frozen=True)
class Finding:
    state: str
    judgment: str | None = None
    reason: str | None = None


def matched(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def exact_answer(row, answer):
    if row["task"] != "T1":
        return isinstance(answer, str) and answer in OPTIONS[row["task"]]
    return matched(METERS, answer) and (
        Decimal(answer).as_tuple().exponent
        == Decimal(row["answer"]).as_tuple().exponent
    )


def assignment_pin(role, reader, study, sources):
    """Pin the role, reader identity and ordered private alias map before issue."""
    require(
        role in ("primary", "independent") and matched(READER, reader),
        "Reader assignment",
    )
    require(isinstance(study, dict) and study, "Empty review assignment")
    bindings(sources)
    seen = set()
    for alias, row in study.items():
        validate(row)
        require(matched(ALIAS, alias), "Invalid review alias")
        require(
            row["id"] not in seen and row["video_path"] in sources, "Invalid review row"
        )
        require(
            (row["task"] == "T1" and matched(METERS, row["answer"]))
            or (row["task"] != "T1" and exact_answer(row, row["answer"])),
            "Invalid canonical answer format",
        )
        seen.add(row["id"])
    return sha256(
        canonical(
            ["r17-rating-assignment-v1", role, reader, commitment(study, sources)]
        )
    ).hexdigest()


def visual_observation(note, checks):
    """Encode the reader's original note and checks in the r16 text field."""
    require(
        isinstance(note, str) and note.strip() and isinstance(checks, dict),
        "Visual evidence",
    )
    return canonical({"note": note, "checks": checks}).decode()


def boolean_checks(checks, names, details=(), *, allow_missing=False):
    fields = set(names) | set(details)
    require(
        isinstance(checks, dict)
        and checks.keys() <= fields
        and (allow_missing or checks.keys() == fields)
        and all(name not in checks or type(checks[name]) is bool for name in names),
        "Evidence check fields",
    )
    return checks.keys() == fields and all(checks[name] for name in names)


def frame_pair(frames):
    return (
        isinstance(frames, list)
        and len(frames) == 2
        and all(type(i) is int for i in frames)
    )


def motion_endpoints(row):
    query = row["metadata"]["frame_ids"]
    return evidence(row)[2][1], [query[0], query[-1]]


def dual_localization(localizations, expected):
    if not isinstance(localizations, list) or len(localizations) != 2:
        return False
    for frame, result in zip(expected, localizations, strict=True):
        if (
            not isinstance(result, dict)
            or result.keys() != {"frame", "point", "uniquely_identified", "clue"}
            or type(result["frame"]) is not int
            or result["frame"] != frame
            or result["uniquely_identified"] is not True
            or not isinstance(result["clue"], str)
            or not result["clue"].strip()
        ):
            return False
        point = result["point"]
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(
                type(coord) not in (int, float) or not 0 <= coord <= 1
                for coord in point
            )
        ):
            return False
    return True


def motion_visual_checks(row, stage, checks):
    passed = boolean_checks(
        checks,
        VISUAL_CHECKS["T3"],
        ("endpoints", "localizations", "timing_evidence", "outside_interval_excluded"),
        allow_missing=True,
    )
    expected = motion_endpoints(row)[0 if stage == "eight" else 1]
    declared = checks.get("endpoints")
    why = checks.get("timing_evidence")
    excludes_outside = checks.get("outside_interval_excluded")
    low_coverage = stage == "eight" and len(evidence(row)[2][0]) < 2
    # The two localizations establish identity at the sampled frames. The
    # timing account must additionally explain what belongs to the question window.
    return (
        passed
        and None not in expected
        and frame_pair(declared)
        and declared == expected
        and dual_localization(checks.get("localizations"), expected)
        and isinstance(why, str)
        and bool(why.strip())
        and type(excludes_outside) is bool
        and (not low_coverage or excludes_outside)
        and why.strip().casefold()
        not in {result["clue"].strip().casefold() for result in checks["localizations"]}
    )


def visual_finding(row, stage, item):
    status, judgment = item["status"], item["judgment"]
    if status == "unreviewed":
        return Finding("P", reason="visual_stage_unreviewed")
    if status == "uncertain":
        return Finding("U", reason="visual_stage_uncertain")
    task = row["task"]
    if judgment in INAPPLICABLE[task]:
        return Finding("X", judgment)
    require(exact_answer(row, judgment), "Invalid exact visual judgment")
    try:
        notes = json.loads(item["observations"], object_pairs_hook=unique_keys)
    except (ValueError, TypeError) as error:
        raise ValueError(
            "A legal judgment requires structured visual evidence"
        ) from error
    require(
        isinstance(notes, dict)
        and set(notes) == {"note", "checks"}
        and isinstance(notes["note"], str)
        and notes["note"].strip(),
        "Structured visual evidence fields",
    )
    checks = notes["checks"]
    passed = (
        motion_visual_checks(row, stage, checks)
        if task == "T3"
        else boolean_checks(checks, VISUAL_CHECKS[task])
    )
    if not passed:
        return Finding("U", judgment, "visual_checks_incomplete")
    return Finding("A", judgment)


def validate_visual(study, stage, answers):
    """Run before sealing a reader's original return with the r16 controls."""
    require(stage in ("eight", "film"), "Visual stage")
    validate_returns(study, stage, answers)
    return {
        study[item["alias"]]["id"]: visual_finding(study[item["alias"]], stage, item)
        for item in answers
    }


def locked_json(path, pin):
    require(
        isinstance(path, Path) and path.is_absolute() and path.resolve() == path,
        "Indirect receipt path",
    )
    require(path.is_file() and matched(HEX, pin), "Missing receipt or receipt pin")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == pin, "Receipt does not match its external pin")
    return json.loads(data, object_pairs_hook=unique_keys)


def timestamp(value):
    require(isinstance(value, str), "Receipt timestamp")
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() is not None, "Receipt timestamp must specify a timezone")
    return parsed


def verified_pair(sources, role, review):
    require(isinstance(review, ReviewPair), "A complete pinned review pair is required")
    require(
        assignment_pin(role, review.reader, review.study, sources) == review.assignment,
        "Review does not match the external reader and assignment pin",
    )
    require(
        all(
            isinstance(lock, tuple) and len(lock) == 3
            for lock in (review.eight, review.film)
        )
        and isinstance(review.materials, tuple)
        and len(review.materials) == 2
        and all(matched(HEX, pin) for pin in review.materials),
        "A complete pair of external stage and material pins is required",
    )
    receipt8, receipt_film = [
        locked_json(lock[1], lock[2]) for lock in (review.eight, review.film)
    ]
    require(
        all(
            isinstance(record, dict)
            and set(record)
            == {"stage", "at", "source", "materials", "prior", "answers"}
            for record in (receipt8, receipt_film)
        ),
        "Blind receipt schema",
    )
    require(
        (receipt8["materials"], receipt_film["materials"]) == review.materials,
        "Blind materials do not match their external pins",
    )
    timestamp(receipt8["at"])
    film_at = timestamp(receipt_film["at"])
    first, second = paired(review.study, sources, review.eight, review.film)
    require(
        first == receipt8["answers"] and second == receipt_film["answers"],
        "Blind receipt changed during verification",
    )
    first = validate_visual(review.study, "eight", first)
    second = validate_visual(review.study, "film", second)
    context = {
        "assignment": review.assignment,
        "eight": review.eight[2],
        "film": review.film[2],
    }
    return context, film_at, {ident: (first[ident], second[ident]) for ident in first}


def verified_reviews(sources, primary, independent):
    start, at, readings = verified_pair(sources, "primary", primary)
    context = {"primary": start, "independent": None}
    if independent is None:
        return context, at, readings, {}
    require(
        isinstance(independent, ReviewPair)
        and primary.reader.casefold() != independent.reader.casefold(),
        "Independent reader identity",
    )
    audit, audit_at, audited = verified_pair(sources, "independent", independent)
    require(
        primary.study.keys().isdisjoint(independent.study),
        "Independent reader aliases overlap",
    )
    original = {row["id"]: canonical(row) for row in primary.study.values()}
    require(
        all(
            original.get(row["id"]) == canonical(row)
            for row in independent.study.values()
        ),
        "Independent study must be an unchanged subset",
    )
    context["independent"] = audit
    return context, max(at, audit_at), readings, audited


def post_lock_context(sources, primary, independent=None):
    """Verify committed visual reviews before exposing technical material."""
    context, _, _, _ = verified_reviews(sources, primary, independent)
    return context


def approved_scale(scale, judgment):
    if scale is None:
        return False
    required = {"method", "evidence_sha256", "lower_m", "upper_m"}
    require(isinstance(scale, dict) and set(scale) == required, "Scale evidence fields")
    require(
        scale["method"] in ("measured_reference", "independently_calibrated_scene")
        and matched(HEX, scale["evidence_sha256"])
        and all(matched(METERS, scale[field]) for field in ("lower_m", "upper_m")),
        "Independent scale and uncertainty evidence required",
    )
    lower, upper, answer = map(Decimal, (scale["lower_m"], scale["upper_m"], judgment))
    require(lower <= upper, "Scale uncertainty range is reversed")
    resolution = Decimal(1).scaleb(answer.as_tuple().exponent)
    return (
        lower.quantize(resolution, rounding=ROUND_HALF_EVEN)
        == answer
        == upper.quantize(resolution, rounding=ROUND_HALF_EVEN)
    )


def technical_checks(row, judgment, checks):
    task = row["task"]
    query_frame = row["metadata"]["frame_ids"][0]
    flags = TECHNICAL_CHECKS[task]
    if task == "T1":
        passed = boolean_checks(checks, flags, ("query_frame", "independent_scale"))
        scale = approved_scale(checks["independent_scale"], judgment)
        return (
            passed
            and type(checks["query_frame"]) is int
            and checks["query_frame"] == query_frame
            and scale
        )
    if task == "T2":
        passed = boolean_checks(checks, flags, ("query_frame", "ordered_roles"))
        return (
            passed
            and type(checks["query_frame"]) is int
            and checks["query_frame"] == query_frame
            and checks["ordered_roles"] == row["metadata"]["object_ids"]
        )
    if task == "T3":
        passed = boolean_checks(
            checks, flags, ("eight_endpoints", "film_endpoints"), allow_missing=True
        )
        eighth, film = motion_endpoints(row)
        return (
            passed
            and None not in eighth
            and frame_pair(checks["eight_endpoints"])
            and frame_pair(checks["film_endpoints"])
            and checks["eight_endpoints"] == eighth
            and checks["film_endpoints"] == film
        )
    return boolean_checks(checks, flags)


def technical_finding(row, entry):
    require(
        isinstance(entry, dict)
        and set(entry) == {"status", "judgment", "evidence_sha256", "checks"}
        and matched(HEX, entry["evidence_sha256"]),
        "Technical evidence entry",
    )
    status, judgment, checks = entry["status"], entry["judgment"], entry["checks"]
    if status == "uncertain":
        require(
            judgment is None and checks == {},
            "An uncertain technical finding requires abstention",
        )
        return Finding("U", reason="technical_uncertainty")
    if status == "inapplicable":
        require(
            judgment in INAPPLICABLE[row["task"]],
            "Invalid technical applicability finding",
        )
        if boolean_checks(checks, ("affirmative_defect", "covers_required_scope")):
            return Finding("X", judgment)
    else:
        require(
            status == "judged" and exact_answer(row, judgment),
            "Invalid exact technical judgment",
        )
        if technical_checks(row, judgment, checks):
            return Finding("A", judgment)
    return Finding("U", judgment, "technical_checks_incomplete")


def verified_technical(rows, technical, context, at):
    if technical is None:
        return {}
    require(
        isinstance(technical, TechnicalLock), "A pinned technical receipt is required"
    )
    record = locked_json(technical.record, technical.pin)
    require(
        isinstance(record, dict)
        and set(record) == {"at", "context", "auditor", "items"}
        and matched(READER, record["auditor"])
        and isinstance(record["items"], dict),
        "Technical receipt schema",
    )
    require(
        record["context"] == context,
        "Technical receipt is associated with another visual lock chain",
    )
    require(
        timestamp(record["at"]) > at, "Technical evidence must follow all visual locks"
    )
    require(
        record["items"].keys() <= rows.keys(),
        "Technical evidence refers to an unassigned row",
    )
    return {
        ident: technical_finding(rows[ident], item)
        for ident, item in record["items"].items()
    }


def compare_views(views):
    eight, film = views
    if any(view.state == "P" for view in views):
        return Finding("P", reason="visual_review_incomplete")
    decisive = {view.judgment for view in views if view.state in ("A", "X")}
    if len(decisive) > 1:
        return Finding("U", reason="visual_disagreement")
    # A decisive defect can be visible in just one view. It still needs technical corroboration.
    if any(view.state == "X" for view in views):
        return next(view for view in views if view.state == "X")
    if eight.state == film.state == "A":
        return eight
    return Finding("U", reason="visual_uncertainty")


def primary_grade(visual, technical, answer):
    if visual.state in ("P", "U"):
        return visual
    if technical is None:
        return Finding("P", reason="technical_review_missing")
    if technical.state == "U":
        return technical
    if visual.judgment != technical.judgment:
        return Finding("U", reason="visual_technical_disagreement")
    if visual.state == "X":
        return Finding("X", reason="affirmative_defect_confirmed")
    if visual.judgment != answer:
        return Finding("C", reason="alternative_supported")
    return Finding("K", reason="primary_support")


def strict_grade(primary, evidence, independent):
    if primary.state not in ("K", "C", "X"):
        return primary
    if independent is None:
        return (
            Finding("P", reason="independent_review_missing")
            if primary.state == "K"
            else primary
        )
    audit = compare_views(independent)
    if audit.state == "P":
        return Finding("P", reason="independent_review_incomplete")
    if any(
        view.state in ("A", "X") and view.judgment != evidence.judgment
        for view in independent
    ):
        return Finding("U", reason="independent_disagreement")
    if primary.state != "K":
        return primary
    if audit.state != "A" or audit.judgment != evidence.judgment:
        return Finding("U", reason="independent_support_uncertain")
    return Finding("K", reason="independent_support_confirmed")


def discrepancy_codes(primary, independent, technical):
    values = [
        {view.judgment for view in group or () if view.judgment is not None}
        for group in (primary, independent)
    ]
    codes = [
        f"{role}_views_differ"
        for role, judgments in zip(("primary", "independent"), values, strict=True)
        if len(judgments) > 1
    ]
    if all(values) and values[0] != values[1]:
        codes.append("readers_differ")
    if technical is not None and technical.judgment is not None:
        codes.extend(
            f"{role}_technical_differ"
            for role, judgments in zip(("primary", "independent"), values, strict=True)
            if judgments - {technical.judgment}
        )
    return codes


def reconcile(sources, primary, independent=None, technical=None):
    """Return private QA-ID grades and discrepancy codes, with no review text.

    Primary K is provisional. Strict K requires a separately assigned reader
    to lock the same legal answer in both views. New-binding verification is
    an additional adoption gate outside this answer support reconciliation.
    """
    context, at, readings, audited = verified_reviews(sources, primary, independent)
    rows = {row["id"]: row for row in primary.study.values()}
    technical_findings = verified_technical(rows, technical, context, at)
    result = {}
    for ident, row in rows.items():
        views = readings[ident]
        audit = audited.get(ident)
        diagnosis = technical_findings.get(ident)
        visual = compare_views(views)
        initial = primary_grade(visual, diagnosis, row["answer"])
        strict = strict_grade(initial, visual, audit)
        result[ident] = {
            "primary": initial.state,
            "primary_reason": initial.reason,
            "strict": strict.state,
            "strict_reason": strict.reason,
            "discrepancies": discrepancy_codes(views, audit, diagnosis),
        }
    return result


def strict_ratings(selected, packs):
    """Score a selected production list or method-arm union from pinned packs.

    Only identical canonical records can share a rating across arms. A reviewed
    subset may omit selected rows. Omitted rows receive P under their own IDs.
    """
    if isinstance(selected, dict):
        require(set(selected) == set(ARMS), "Expected the registered selected arms")
        collections = [selected[arm] for arm in ARMS]
    else:
        collections = [selected]
    selected_rows = {}
    for rows in collections:
        require(isinstance(rows, (list, tuple)), "Expected selected canonical rows")
        seen = set()
        for row in rows:
            validate(row)
            ident, payload = row["id"], canonical(row)
            require(ident not in seen, "Duplicate ID in a selection")
            require(
                selected_rows.get(ident, payload) == payload,
                "The same selected ID differs across arms",
            )
            seen.add(ident)
            selected_rows[ident] = payload
    require(isinstance(packs, (list, tuple)), "Expected pinned rating packs")
    result = dict.fromkeys(selected_rows, "P")
    rated = set()
    aliases = set()
    for pack in packs:
        require(isinstance(pack, RatingPack), "Expected a pinned rating pack")
        require(isinstance(pack.primary, ReviewPair), "Expected a primary review pair")
        study = pack.primary.study
        for row in study.values():
            require(
                selected_rows.get(row["id"]) == canonical(row),
                "Review row differs from its selected canonical record or is unselected",
            )
        pack_aliases = set(study)
        if pack.independent is not None:
            require(
                isinstance(pack.independent, ReviewPair),
                "Expected an independent review pair",
            )
            pack_aliases.update(pack.independent.study)
        require(aliases.isdisjoint(pack_aliases), "Rating pack aliases overlap")
        grades = reconcile(pack.sources, pack.primary, pack.independent, pack.technical)
        require(rated.isdisjoint(grades), "Rating packs overlap on selected IDs")
        result.update({ident: item["strict"] for ident, item in grades.items()})
        rated.update(grades)
        aliases.update(pack_aliases)
    return result
