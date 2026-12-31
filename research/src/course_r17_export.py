"""Freeze a private development pilot from checked production and review inputs.

The caller authenticates source trees, source eligibility, review locks and
wording evidence. This module binds reviewed bytes to the production or repair
record and verifies an offline teacher export of the selected strict subset.
"""

from collections import Counter, defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from string import Formatter
import subprocess
import sys
from tempfile import TemporaryDirectory

from course_evidence import group_rows
from course_r16_counts import RATINGS, TASKS, canonical, evidence, meaning, validate
from course_r16_pairs import decode
from course_r16_vlm import unique_keys
from course_r17_production import GRADES, SEED, _review_rows, clean_m0, normalize_question
from spatial_pipeline.qa.dataset import file_sha256
from spatial_pipeline.qa.templates import QUESTIONS


DATASET = "spatial_qa_dev"
SCOPE = "private_training_side_development"
VIDEO = re.compile(r"videos/([0-9a-f]{64})\.mp4")
DEVELOPMENT_DIRECTORY = re.compile(r"r17-development-pilot(?:-[a-z0-9]+)*")
FORMAL_DIRECTORY_TOKENS = {"1000", "train1000", "formal", "full", "fullsize"}
REPAIR_ROLES = {"T1": "ab", "T2": "abc", "T3": "a"}
# A syntactic filter is only a first check. Every proposed attribute and its
# visible, distinguishing evidence must separately be approved before issuance.
ATTRIBUTE_LEXICON = frozenset(
    "white ivory cream beige tan brown black gray grey silver gold golden red "
    "maroon pink orange yellow green blue purple violet cyan turquoise dark "
    "light bright navy lavender teal olive magenta pink metallic multicolored "
    "striped spotted checkered patterned plain plaid floral dotted translucent "
    "transparent reflective matte shiny wooden glass metal plastic fabric "
    "denim leather round curved square rectangular circular oval cylindrical "
    "striped hooded sleeveless short-sleeved long-sleeved polka-dot".split()
)
CLOCK = (450, 1280, 720)
REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Repair:
    parent_id: str
    kind: str
    row: dict
    role: str | None = None
    attribute: str | None = None


@dataclass(frozen=True)
class RepairApproval:
    """Reference to an externally authenticated, independent pre-issue decision."""

    parent_id: str
    child_id: str
    parent_digest: str
    child_digest: str
    diagnosis: str
    unchanged_answer: str
    only_wording: bool
    reviewed_before_issue: bool
    approval_receipt: str


def approved_child(parent, child, approval):
    """Require the exact approved variant, even if its fresh reviews agree."""
    return (
        isinstance(approval, RepairApproval)
        and approval.parent_id == parent["id"]
        and approval.child_id == child["id"]
        and approval.parent_digest == sha256(canonical(parent)).hexdigest()
        and approval.child_digest == sha256(canonical(child)).hexdigest()
        and approval.diagnosis == "Inapplicable: ambiguous referent"
        and approval.unchanged_answer == parent["answer"] == child["answer"]
        and approval.only_wording is True
        and approval.reviewed_before_issue is True
        and isinstance(approval.approval_receipt, str)
        and re.fullmatch(r"[0-9a-f]{64}", approval.approval_receipt) is not None
    )


def make_repair(parent, kind, *, role=None, attribute=None):
    """Build a child by inserting wording into one original instructor referent."""
    validate(parent)
    task = parent["task"]
    if kind == "W1":
        if task != "T3" or role is not None or attribute is not None:
            raise ValueError("W1 requires an unmodified T3 referent")
        frame = evidence(parent)[2][2]
        if frame is None:
            raise ValueError("W1 requires an in-window proxy frame")
        target = "a"
    elif kind == "W2":
        if (
            task not in REPAIR_ROLES or role not in tuple(REPAIR_ROLES[task])
            or not isinstance(attribute, str)
            or not attribute.isascii()
            or any(token not in ATTRIBUTE_LEXICON for token in attribute.lower().split(" "))
        ):
            raise ValueError("W2 requires one original role and a literal attribute phrase")
        target = role
    else:
        raise ValueError("Unknown repair version")

    original = parent["question"]
    pattern = []
    roles = tuple(REPAIR_ROLES[task])
    found_role = False
    for literal, field, _, _ in Formatter().parse(QUESTIONS[task]):
        pattern.append(re.escape(literal))
        if field in roles:
            if found_role and original.count(literal) != 1:
                raise ValueError("Ambiguous role boundaries in instructor question")
            pattern.append(f"(?P<{field}>.+?)")
            found_role = True
        elif field is not None:
            pattern.append(r"[0-9]+\.[0-9]{2}")
    match = re.fullmatch("".join(pattern), original)
    if match is None:
        raise ValueError("Repair requires the original instructor question template")
    start, end = match.span(target)
    if kind == "W1":
        question = original[:end] + f" (shown at {frame / 15:.2f} seconds)" + original[end:]
    else:
        question = original[:start] + attribute + " " + original[start:]
    child = deepcopy(parent)
    pin = sha256(canonical(["r17-wording-v1", parent, kind, question])).hexdigest()
    child.update(id=f"{parent['id']}-{kind.lower()}-{pin}", question=question)
    validate(child)
    return Repair(parent["id"], kind, child, role, attribute)


@dataclass(frozen=True)
class Entry:
    ident: str
    parent: str
    kind: str
    slot: int
    task: str
    group: str
    unit: str
    grade: str
    screen_grade: str
    rating: str
    payload: bytes
    disposition: str
    raw_quarantine_ordinals: tuple[int, ...] = ()

    def summary(self):
        return {
            "id": self.ident, "parent_id": self.parent, "kind": self.kind,
            "slot": self.slot, "task": self.task, "group": self.group, "unit": self.unit,
            "grade": self.grade, "screen_grade": self.screen_grade,
            "strict_rating": self.rating, "disposition": self.disposition,
            "canonical_row_sha256": sha256(self.payload).hexdigest(),
            "raw_quarantine_ordinals": list(self.raw_quarantine_ordinals),
        }


@dataclass(frozen=True)
class Inventory:
    entries: tuple[Entry, ...]

    @property
    def strict(self):
        return tuple(entry for entry in self.entries if entry.disposition == "strict")


def _index_rows(rows):
    indexed = {}
    for row in rows:
        validate(row)
        if row["id"] in indexed or VIDEO.fullmatch(row["video_path"]) is None:
            raise ValueError("Repeated canonical QA ID or invalid production video path")
        indexed[row["id"]] = row
    return indexed


def _quarantined_raw(production, parents, facts):
    raw, quarantine = production.get("raw"), production.get("quarantine")
    if not isinstance(raw, (list, tuple)) or not isinstance(quarantine, (list, tuple)):
        raise ValueError("Repair inventory requires the checked raw rows and quarantine ordinals")
    video_slots = {row["video_path"]: facts[ident]["slot"] for ident, row in parents.items()}
    slot_videos = {slot: video for video, slot in video_slots.items()}
    result = {}
    for receipt in quarantine:
        ordinal, slot = receipt["ordinal"], receipt["slot"]
        if (
            type(ordinal) is not int or not 1 <= ordinal <= len(raw) or ordinal in result
            or type(slot) is not int or slot < 1
        ):
            raise ValueError("Invalid or repeated production quarantine ordinal or slot")
        row = raw[ordinal - 1]
        validate(row)
        video = row["video_path"]
        if (
            row["id"] != receipt["id"] or row["task"] != receipt["task"]
            or VIDEO.fullmatch(video) is None or row["id"] in parents
            or video_slots.setdefault(video, slot) != slot or slot_videos.setdefault(slot, video) != video
        ):
            raise ValueError("Production quarantine receipt differs from its raw row or source slot")
        result[ordinal] = row
    if any(row["video_path"] not in video_slots for row in raw):
        raise ValueError("Checked raw rows contain a video with no production slot binding")
    replay = clean_m0((video_slots[row["video_path"]], row) for row in raw)
    if canonical(replay["quarantine"]) != canonical(list(quarantine)):
        raise ValueError("Production quarantine is incomplete or differs from its raw replay")
    checked_parents = {row["id"]: row for row in replay["candidates"]}
    if canonical(checked_parents) != canonical(parents):
        raise ValueError("Screened parents differ from the checked raw replay")
    return result


def _text_key(row):
    return row["video_path"], normalize_question(row["question"])


def _evidence_bucket(row):
    return row["video_path"], row["task"], tuple(sorted(row["metadata"]["object_ids"]))


def _raw_repair_conflicts(variants, parents, quarantined):
    by_id, by_text = defaultdict(set), defaultdict(set)
    for ordinal, row in quarantined.items():
        by_id[row["id"]].add(ordinal)
        by_text[_text_key(row)].add(ordinal)
    collisions = {}
    for ident, (_, kind, row) in variants.items():
        if kind != "parent":
            matches = by_id[ident] | by_text[_text_key(row)]
            if matches:
                collisions[ident] = tuple(sorted(matches))
    if not collisions:
        return {}, set()

    hit_rows = {ordinal for matches in collisions.values() for ordinal in matches}
    hit_buckets = {_evidence_bucket(quarantined[ordinal]) for ordinal in hit_rows}
    related = {variants[ident][0] for ident in collisions}
    related.update(
        ident for ident, row in parents.items()
        if row["task"] == "T4" and _evidence_bucket(row) in hit_buckets
    )

    # Use ephemeral IDs so duplicate quarantined QA IDs stay distinct by ordinal.
    members = {}
    parent_aliases = {}
    hit_aliases = set()
    for ident, row in parents.items():
        if row["task"] != "T4" and _evidence_bucket(row) in hit_buckets:
            alias = f"parent:{ident}"
            parent_aliases[alias] = ident
            members[alias] = row | {"id": alias}
    for ordinal, row in quarantined.items():
        if row["task"] != "T4" and _evidence_bucket(row) in hit_buckets:
            alias = f"raw:{ordinal}"
            members[alias] = row | {"id": alias}
            if ordinal in hit_rows:
                hit_aliases.add(alias)
    for _, component in group_rows(members.values()):
        aliases = {member["id"] for member in component}
        if aliases & hit_aliases:
            related.update(parent_aliases[alias] for alias in aliases if alias in parent_aliases)
    return collisions, related


def build_inventory(
    production, structural, reviewed_rows, ratings, *, repairs=(),
    withheld_groups=(), withheld_slots=(), approvals=(),
):
    """Reconcile all grades and strict K from exact, separately authenticated rows.

    Use a checked production replay and corresponding r12 structural records.
    The ratings must cover exactly the supplied canonical selected review rows.
    Remaining parents or children receive P. Repairs require the checked raw
    replay and its quarantine ordinals. Holds apply to all variants.
    """
    parents = _index_rows(production["candidates"])
    facts = {row["id"]: row for row in _review_rows(production, structural)}
    slots = {row["slot"] for row in facts.values()}
    groups = {ident: (row["slot"], row["task"], row["group"]) for ident, row in facts.items()}
    withheld_slots = set(withheld_slots)
    withheld_groups = set(withheld_groups)
    if (
        any(type(slot) is not int or slot < 1 for slot in slots | withheld_slots)
        or withheld_groups - set(groups.values())
    ):
        raise ValueError("Invalid frozen slot or withheld evidence group")

    variants = {ident: (ident, "parent", row) for ident, row in parents.items()}
    repaired = set()
    for repair in repairs:
        if not isinstance(repair, Repair) or repair.parent_id not in parents or repair.parent_id in repaired:
            raise ValueError("One versioned repair per known original parent is allowed")
        expected = make_repair(
            parents[repair.parent_id], repair.kind, role=repair.role, attribute=repair.attribute,
        )
        ident = expected.row["id"]
        if canonical(repair.row) != canonical(expected.row) or ident in variants:
            raise ValueError("Repair differs from its bound parent or permitted wording change")
        variants[ident] = (repair.parent_id, repair.kind, expected.row)
        repaired.add(repair.parent_id)

    selected = _index_rows(reviewed_rows)
    if not isinstance(ratings, dict) or selected.keys() != ratings.keys() or any(
        state not in RATINGS for state in ratings.values()
    ):
        raise ValueError("Strict ratings must correspond exactly to the reviewed canonical IDs")
    if any(ident not in variants or canonical(row) != canonical(variants[ident][2])
           for ident, row in selected.items()):
        raise ValueError("Reviewed bytes differ from the bound canonical record")

    quarantine = _quarantined_raw(production, parents, facts) if repaired else {}
    raw_collisions, raw_related = _raw_repair_conflicts(variants, parents, quarantine)
    raw_groups = {groups[ident] for ident in raw_related}
    text_groups = defaultdict(list)
    for ident, (_, _, row) in variants.items():
        text_groups[_text_key(row)].append(ident)
    conflicts, duplicates = set(), set()
    for members in text_groups.values():
        if len({meaning(variants[ident][2]) for ident in members}) > 1:
            conflicts.update(members)
        else:
            duplicates.update(members[1:])
    related = {groups[variants[ident][0]] for ident in conflicts}

    authorized = {proof.child_id: proof for proof in approvals}
    if len(authorized) != len(approvals) or any(
        ident not in variants or ident in parents
        or not approved_child(parents[variants[ident][0]], variants[ident][2], proof)
        for ident, proof in authorized.items()
    ):
        raise ValueError("Unbound or repeated repair approval")

    entries = []
    for ident, (parent, kind, row) in variants.items():
        fact = facts[parent]
        slot = fact["slot"]
        group = groups[parent]
        rating = ratings.get(ident, "P")
        if slot in withheld_slots or group in withheld_groups:
            disposition = "withheld"
        elif ident in raw_collisions:
            disposition = "raw_quarantine_collision"
        elif group in raw_groups:
            disposition = "raw_quarantine_group"
        elif ident in conflicts:
            disposition = "question_conflict"
        elif group in related:
            disposition = "conflicting_group"
        elif ident in duplicates:
            disposition = "question_duplicate"
        elif rating != "K":
            disposition = "graded"
        elif kind != "parent" and ratings.get(parent) == "K":
            disposition = "parent_already_strict"
        elif kind != "parent" and (ratings.get(parent) != "X" or ident not in authorized):
            disposition = "repair_not_authorized"
        else:
            disposition = "strict"
        entries.append(Entry(
            ident, parent, kind, slot, row["task"], fact["group"], fact["unit"], fact["grade"],
            fact["screen_grade"], rating, canonical(row), disposition, raw_collisions.get(ident, ()),
        ))
    return Inventory(tuple(entries))


def select_pilot(inventory, *, limit):
    """Cycle tasks and registered source slots, taking one QA per evidence unit."""
    if type(limit) is not int or not 1 <= limit < 1000:
        raise ValueError("A development pilot cap must be a positive integer below 1,000")
    representatives = {}
    for entry in sorted(inventory.strict, key=lambda item: (
        sha256(canonical([SEED, "r17-development-pilot", item.ident])).digest(), item.ident,
    )):
        representatives.setdefault(entry.unit, entry)
    slots = sorted({entry.slot for entry in representatives.values()})
    if not slots:
        return []
    queues = defaultdict(deque)
    for entry in representatives.values():
        queues[entry.task, entry.slot].append(entry)
    rotation = {}
    for offset, task in enumerate(TASKS):
        start = offset % len(slots)
        ordered = slots[start:] + slots[:start]
        rotation[task] = deque(slot for slot in ordered if (task, slot) in queues)

    chosen = []
    count = min(limit, len(representatives))
    while len(chosen) < count:
        for task in TASKS:
            active = rotation[task]
            if active:
                slot = active.popleft()
                queue = queues[task, slot]
                chosen.append(queue.popleft().ident)
                if queue:
                    active.append(slot)
            if len(chosen) == count:
                break
    return chosen


def _write(path, value):
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as output:
        os.fchmod(output.fileno(), 0o600)
        output.write(payload)


def _regular(path):
    if not path.is_absolute() or path.resolve() != path or not path.is_file():
        raise ValueError("Expected a direct regular file")


def _json(path):
    _regular(path)
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def _check(actual, expected, label):
    if canonical(actual) != canonical(expected):
        raise ValueError(f"Teacher package differs from the frozen {label}")


def _verify_dataset(dataset, rows, canonical_pin):
    videos = {row["video_path"]: VIDEO.fullmatch(row["video_path"])[1] for row in rows}
    media = dataset / "videos"
    if (
        dataset.resolve() != dataset or media.resolve() != media or not media.is_dir()
        or {path.name for path in dataset.iterdir()} != {"videos", "train.json", "dataset_info.json", "manifest.json"}
        or {path.relative_to(dataset).as_posix() for path in media.iterdir()} != videos.keys()
    ):
        raise ValueError("Unexpected paths in the teacher package")
    _check(_json(dataset / "dataset_info.json"), {DATASET: {
        "file_name": "train.json", "formatting": "sharegpt",
        "columns": {"messages": "messages", "videos": "videos"},
        "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"},
    }}, "registry")
    _check(_json(dataset / "train.json"), [{
        "messages": [
            {"role": "user", "content": "<video>" + row["question"]},
            {"role": "assistant", "content": row["answer"]},
        ],
        "videos": [row["video_path"]],
    } for row in rows], "ordered ShareGPT rows")
    _check(_json(dataset / "manifest.json"), {
        "dataset_name": DATASET, "samples": len(rows), "unique_videos": len(videos),
        "task_distribution": dict(Counter(row["task"] for row in rows)),
        "selected_qa_ids": [row["id"] for row in rows],
        "sources": [{
            "canonical_file": "canonical.json", "canonical_sha256": canonical_pin,
            "selected_samples": len(rows),
        }],
        "video_sha256": videos,
    }, "data manifest")

    verified = {}
    for relative, pin in videos.items():
        video = dataset / relative
        _regular(video)
        if file_sha256(video) != pin:
            raise ValueError("Exported media differ from the authenticated digest")
        decode(video, set(), clock=CLOCK)
        verified[relative] = {"sha256": pin, "decoded_frames": CLOCK[0]}
    return verified


def _run(command, staging):
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env.update(
        CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1", TMPDIR=str(staging),
        PATH=str(Path(sys.executable).parent) + os.pathsep + os.defpath,
    )
    result = subprocess.run(
        command, cwd=REPO / "spatial_pipeline", env=env, umask=0o077, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=180,
    )
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed with exit {result.returncode}: {result.stderr.strip()}")
    return result.stdout.strip()


def _assemble(staging, output, rows, ids, sources):
    inputs = staging / "canonical-input"
    inputs.mkdir(mode=0o700)
    (inputs / "videos").mkdir(mode=0o700)
    originals = {}
    for relative in dict.fromkeys(row["video_path"] for row in rows):
        if relative not in sources:
            raise ValueError("A selected video is missing from the authenticated sources")
        source = Path(sources[relative])
        _regular(source)
        pin = VIDEO.fullmatch(relative)[1]
        target = inputs / relative
        shutil.copyfile(source, target)
        target.chmod(0o600)
        if file_sha256(target) != pin:
            raise ValueError("Source media differ from the authenticated digest")
        originals[relative] = source

    _write(output / "canonical.json", rows)
    _write(output / "ids.json", ids)
    canonical_input = inputs / "canonical.json"
    shutil.copyfile(output / "canonical.json", canonical_input)
    pin = file_sha256(canonical_input)
    dataset = output / "dataset"
    exporter = Path(sys.executable).parent / "spatial-qa-export"
    _run([
        str(exporter), "--canonical", str(canonical_input), "--ids", str(output / "ids.json"),
        "--output", str(dataset), "--dataset-name", DATASET,
    ], staging)
    _check(_json(output / "canonical.json"), rows, "canonical records")
    _check(_json(output / "ids.json"), ids, "selection IDs")
    if file_sha256(output / "canonical.json") != pin or file_sha256(canonical_input) != pin:
        raise ValueError("Selected canonical bytes changed during export")
    media = _verify_dataset(dataset, rows, pin)
    for relative, source in originals.items():
        _regular(source)
        if file_sha256(source) != media[relative]["sha256"]:
            raise ValueError("Source media changed during export")
    preflight = _run([
        sys.executable, "-I", "-B", str(REPO / "gemini_demo/scripts/preflight.py"),
        "--data", str(dataset), "--dataset", DATASET,
    ], staging)
    expected = (
        f"{DATASET}: {len(rows)} samples, {len(media)} unique videos\n"
        f"Preflight OK: {len(rows)} examples, ffmpeg= True"
    )
    if preflight != expected:
        raise ValueError("Teacher preflight failed to confirm the nonempty package")
    verified_files = [
        "canonical.json", "ids.json", "inventory.json", "dataset/train.json",
        "dataset/dataset_info.json", "dataset/manifest.json",
    ]
    _write(output / "verification.json", {
        "scope": SCOPE, "registry": DATASET, "samples": len(rows), "preflight_stdout": preflight,
        "loader": "unverified", "media": media,
        "file_sha256": {relative: file_sha256(output / relative) for relative in verified_files},
    })


def export_pilot(destination, inventory, selected_ids, sources):
    """Write the strict inventory and, when nonempty, a fresh verified teacher package."""
    destination = Path(destination)
    parent = destination.parent
    name = destination.name
    if DEVELOPMENT_DIRECTORY.fullmatch(name) is None or FORMAL_DIRECTORY_TOKENS.intersection(name.split("-")):
        raise ValueError("Use the r17-development-pilot directory name with an optional development suffix")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Development export destination already exists")
    if (
        not destination.is_absolute() or parent.resolve() != parent or not parent.is_dir()
        or parent.stat().st_mode & 0o077
    ):
        raise ValueError("Development export requires a fresh path under a private directory")
    if not isinstance(selected_ids, (tuple, list)) or any(
        not isinstance(ident, str) or not ident for ident in selected_ids
    ):
        raise ValueError("Expected the ordered list of selected canonical IDs")
    ids = list(selected_ids)
    strict = {entry.ident: entry for entry in inventory.strict}
    if (not ids and strict) or (ids and ids != select_pilot(inventory, limit=len(ids))):
        raise ValueError("Selection differs from the deterministic strict pilot order")

    dispositions = Counter(entry.disposition for entry in inventory.entries)
    grades = Counter(entry.grade for entry in inventory.entries if entry.kind == "parent")
    record = {
        "schema": "r17-development-inventory-v2", "selection_seed": SEED,
        "scope": SCOPE, "status": "selected_strict_pilot" if ids else "empty_strict_inventory",
        "counts": {
            "graded_parents": sum(grades.values()), "strict_variants": len(strict),
            "strict_units": len({entry.unit for entry in strict.values()}),
            "selected": len(ids),
        },
        "parent_grades": {grade: grades[grade] for grade in GRADES}, "dispositions": dict(dispositions),
        "graded_inventory": [entry.summary() for entry in inventory.entries],
        "strict_inventory": list(strict), "selected_ids": ids,
    }

    with TemporaryDirectory(prefix=".r17-development-", dir=parent) as temporary:
        staging = Path(temporary)
        output = staging / "result"
        output.mkdir(mode=0o700)
        _write(output / "inventory.json", record)
        if ids:
            _assemble(staging, output, [json.loads(strict[ident].payload) for ident in ids], ids, sources)
        destination.mkdir(mode=0o700)
        try:
            output.rename(destination)
        except OSError:
            destination.rmdir()
            raise
    return record
