"""Replay the instructor QA and freeze answer-independent production review plans.

Callers supply each frozen slot's own cache tree from a separately authenticated
worker receipt. Raw rows, cleaning decisions, and plans are private.
"""

from collections import Counter, defaultdict, deque
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import re
from unicodedata import normalize

from course_r16_counts import canonical, evidence, meaning, reservoir, validate
from spatial_pipeline.qa import generate as teacher
from spatial_pipeline.qa.config import TASKS, QAConfig
from spatial_pipeline.qa.dataset import file_sha256


SEED = 42
GRADES = ("A", "B", "C")
SCREEN_GRADES = {"pass": "A", "risk": "B", "unknown": "B", "outside": "C"}
INPUT_STATUSES = {"authenticated", "failed", "unstarted", "pending", "excluded"}
REGISTERED_SLOTS = 62
BATCH_SIZE = 5
STOCK_CAP = 2000


def _position_order(slots):
    if any(type(slot) is not int or slot < 1 for slot in slots) or slots != sorted(set(slots)):
        raise ValueError("Supply distinct positive slots in frozen order")


def _verify_tree(root, expected):
    if root.is_symlink() or not root.is_dir() or not isinstance(expected, dict):
        raise ValueError("A cache root and independently pinned tree are required")
    if not {"metadata.json", "video.mp4"} <= expected.keys():
        raise ValueError("The cache receipt omits the canonical metadata or video")
    actual = {}
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Cache tree contains a symlink or special file")
        if path.is_file():
            actual[path.relative_to(root).as_posix()] = file_sha256(path)
    if actual != expected:
        raise ValueError("Cache bytes differ from the authenticated tree")


def _run_teacher(clip, config):
    samples = teacher.Samples(config)
    reliable = teacher.static_questions(clip, samples)
    teacher.motion_questions(clip, samples, reliable)
    teacher.camera_question(clip, samples)
    return samples


def _native_counts(samples):
    return {
        task: {
            "valid": samples.valid[task],
            "selected": len(samples.records[task]),
            "rejected": sum(samples.rejections[task].values()),
            "rejection_reasons": dict(+samples.rejections[task]),
            "unavailable_contexts": dict(samples.unavailable[task]),
        }
        for task in TASKS
    }


def _replay(position, config, seen, registered_video=None):
    root, tree = Path(position["root"]), position["tree"]
    if registered_video is not None and (
        not isinstance(tree, dict) or tree.get("video.mp4") != registered_video
    ):
        raise ValueError("The authenticated cache does not match this registered slot")
    _verify_tree(root, tree)
    clip = teacher.load_clip(root / "metadata.json", root / "video.mp4")
    if clip.video_digest != tree["video.mp4"] or clip.metadata_digest != tree["metadata.json"]:
        raise ValueError("Cache bytes changed while loading the clip")
    if clip.video_digest in seen:
        raise ValueError("Video was already admitted in another production slot")
    paths = {frame.depth for frame in clip.frames.values()}
    paths.update(obs.mask for track in clip.tracks for obs in track.observations)
    if any(path.relative_to(root).as_posix() not in tree for path in paths):
        raise ValueError("Metadata references geometry outside the authenticated cache")

    count_config = replace(config, max_samples_per_task=dict.fromkeys(TASKS, 0))
    counted = _native_counts(_run_teacher(clip, count_config))
    total = sum(values["valid"] for values in counted.values())
    cap = max(1, total)
    replay_config = replace(config, max_samples_per_task=dict.fromkeys(TASKS, cap))
    second_pass = _run_teacher(clip, replay_config)
    native = _native_counts(second_pass)
    if any(stats["selected"] for stats in counted.values()) or native != {
        task: stats | {"selected": stats["valid"]} for task, stats in counted.items()
    }:
        raise ValueError("Teacher counts changed or replay discarded valid rows")
    rows = [
        row for task in TASKS
        for row in sorted(second_pass.records[task], key=lambda row: row["id"])
    ]
    if Counter(row["task"] for row in rows) != Counter({task: native[task]["valid"] for task in TASKS}):
        raise ValueError("Teacher row tasks differ from the native counts")
    video = f"videos/{clip.video_digest}{clip.video.suffix.lower()}"
    for row in rows:
        validate(row)
        if row["video_path"] != video:
            raise ValueError("Teacher QA refers to a different video")
    stock = None
    if registered_video is not None:
        # Full pools have kept native encounter order within each task. The
        # teacher reservoir uses separate counters and random streams per task.
        encountered = [row for task in TASKS for row in second_pass.records[task]]
        selected = reservoir(encountered, STOCK_CAP)
        selected_counts = Counter(row["task"] for row in selected)
        stock = {
            "native": {
                task: native[task] | {"selected": selected_counts[task]} for task in TASKS
            },
            "selected_sha256": sha256(canonical(selected)).hexdigest(),
        }
        if canonical(stock["native"]) != canonical(position.get("native")):
            raise ValueError("Worker QA task counts differ from the stock teacher replay")
        if stock["selected_sha256"] != position.get("stock_selected_sha256"):
            raise ValueError("Worker selected rows differ from the stock teacher reservoir")
    _verify_tree(root, tree)
    return rows, native, total, cap, video, clip.video_digest, stock


def normalize_question(question):
    """Normalize Unicode, case and whitespace while preserving punctuation."""
    return " ".join(normalize("NFKC", question).casefold().split())


def clean_m0(entries):
    """Keep the first equivalent same-video question in frozen teacher order.

    Entries are (slot, canonical_row) pairs. A collision is assessed using the
    entire input before any row is selected. Every member of a conflicting ID or
    text cluster is quarantined, including members earlier in the input.
    """
    entries = list(entries)
    payloads, claims = defaultdict(set), defaultdict(set)
    indexed = []
    for slot, row in entries:
        validate(row)
        ident = row["id"]
        question = (row["video_path"], normalize_question(row["question"]))
        payloads[ident].add(canonical(row))
        claims[question].add(meaning(row))
        indexed.append((slot, row, ident, question))

    candidates, candidate_slots, duplicates, quarantine = [], {}, [], []
    first = {}
    for ordinal, (slot, row, ident, question) in enumerate(indexed, 1):
        reasons = []
        if len(payloads[ident]) > 1:
            reasons.append("id_conflict")
        meanings = claims[question]
        if len({claim[2] for claim in meanings}) > 1:
            reasons.append("answer_conflict")
        if len({claim[:2] for claim in meanings}) > 1:
            reasons.append("role_conflict")
        record = {"id": ident, "slot": slot, "task": row["task"], "ordinal": ordinal}
        if reasons:
            quarantine.append(record | {"reasons": reasons})
        elif question in first:
            duplicates.append(record | {"kept_id": first[question]})
        else:
            first[question] = ident
            candidates.append(row)
            candidate_slots[ident] = slot
    return {
        "candidates": candidates, "candidate_slots": candidate_slots,
        "duplicates": duplicates, "quarantine": quarantine,
    }


def generate_m0(positions, config=None):
    """Run two CPU teacher passes per authenticated cache and clean their union.

    Each position has slot and status. Authenticated positions also supply root
    and tree. Other positions can supply an operator reason. Tree authentication
    and teacher generation failures remain distinguishable from verified zero.
    The function reads caches and returns in-memory data without writing files.
    """
    return _generate_m0(positions, config)


def _generate_m0(positions, config, registry=None):
    positions = list(positions)
    slots = [entry["slot"] for entry in positions]
    _position_order(slots)
    if any(entry["status"] not in INPUT_STATUSES for entry in positions):
        raise ValueError("Invalid production input status")
    stock_config = QAConfig()
    config = stock_config if config is None else config
    if not isinstance(config, QAConfig) or canonical(asdict(replace(
        config, max_samples_per_task=stock_config.max_samples_per_task
    ))) != canonical(asdict(stock_config)):
        raise ValueError("Production M0 requires the stock teacher QA config apart from the sample cap")

    entries, states, seen = [], {}, set()
    for position in positions:
        slot, status = position["slot"], position["status"]
        state = {"slot": slot, "status": status, "native": None, "cap_per_task": None}
        states[slot] = state
        if status != "authenticated":
            state["reason"] = position.get("reason")
            continue
        try:
            rows, native, total, cap, video, digest, stock = _replay(
                position, config, seen, None if registry is None else registry[slot],
            )
        except Exception as error:
            state.update(status="failed", error_type=type(error).__name__, reason=str(error))
            continue
        seen.add(digest)
        state.update(
            status="completed" if total else "zero",
            native=native, cap_per_task=cap, native_valid_total=total, video=video,
        )
        if stock is not None:
            state["stock"] = stock
        entries.extend((slot, row) for row in rows)

    clean = clean_m0(entries)
    flow = {
        (slot, task): {"raw": 0, "candidates": 0, "duplicates": 0, "quarantined": 0}
        for slot in slots for task in TASKS
    }
    for slot, row in entries:
        flow[slot, row["task"]]["raw"] += 1
    for row in clean["candidates"]:
        flow[clean["candidate_slots"][row["id"]], row["task"]]["candidates"] += 1
    for kind, field in (("duplicates", "duplicates"), ("quarantine", "quarantined")):
        for row in clean[kind]:
            flow[row["slot"], row["task"]][field] += 1
    for slot in slots:
        states[slot]["tasks"] = {task: flow[slot, task] for task in TASKS}

    return {
        "config_before_cap_override": asdict(config),
        "slots": list(states.values()),
        "raw": [row for _, row in entries],
        **clean,
    }


def _registration(registry, slots):
    ledger = list(registry)
    by_slot = {row["slot"]: row["video_sha256"] for row in ledger}
    registered_slots = [row["slot"] for row in ledger]
    _position_order(registered_slots)
    if registered_slots != list(range(1, REGISTERED_SLOTS + 1)) or any(
        not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        for digest in by_slot.values()
    ) or len(set(by_slot.values())) != REGISTERED_SLOTS:
        raise ValueError("Expected the ordered registry of 62 distinct video SHA-256 values")
    _position_order(slots)
    first = slots[0] if slots else 0
    if not slots or (first - 1) % BATCH_SIZE or slots != list(
        range(first, min(first + BATCH_SIZE, REGISTERED_SLOTS + 1))
    ):
        raise ValueError("Expected one complete registered batch in frozen order")
    return by_slot, sha256(canonical(list(by_slot.items()))).hexdigest()


def checked_replay(registry, positions, config=None):
    """Replay one registered batch using independently authenticated inputs.

    The frozen registry contains slot and video_sha256 for positions 1 through
    62. In addition to its tree receipt, each authenticated position supplies
    the worker manifest's tasks as native and the canonical QA list digest as
    stock_selected_sha256. A mismatch records a failed position with no rows.

    The caller authenticates and pins the ledger and worker artifacts first.
    For example, after those independent checks:

        position = {
            "slot": 1, "status": "authenticated", "root": clip_root,
            "tree": pinned_tree, "native": worker_manifest["tasks"],
            "stock_selected_sha256": sha256(canonical(worker_rows)).hexdigest(),
        }
        result = checked_replay(registry, [position, *other_frozen_positions])
        plan = checked_batch(registry, result, screened_candidates)
    """
    positions = list(positions)
    by_slot, pin = _registration(registry, [position["slot"] for position in positions])
    return _generate_m0(positions, config, by_slot) | {"registry_sha256": pin}


def _priority(domain, identifier):
    return sha256(canonical([SEED, domain, identifier])).digest(), identifier


def _review_rows(production, structural):
    candidates = {row["id"]: row for row in production["candidates"]}
    slots = production["candidate_slots"]
    source_slots, slot_sources = {}, {}
    seen = set()
    rows = []
    for facts in structural:
        ident, task = facts["id"], facts["task"]
        if ident in seen or ident not in candidates or ident not in slots:
            raise ValueError("Unexpected or repeated screened parent")
        row, slot = candidates[ident], slots[ident]
        video = row["video_path"]
        if source_slots.setdefault(video, slot) != slot or slot_sources.setdefault(slot, video) != video:
            raise ValueError("Screened sources must map one-to-one to production slots")
        timed, unit, _ = evidence(row)
        if (
            facts["clip"] != video or task != row["task"]
            or facts["timed"] is not timed or facts["unit"] != unit
            or facts["grade"] not in (("pass", "risk", "unknown") if timed else ("outside",))
            or not isinstance(facts["group"], str) or not facts["group"].strip()
        ):
            raise ValueError("Screening disagrees with the candidate or evidence unit")
        seen.add(ident)
        rows.append({
            "id": ident, "slot": slot, "task": task, "unit": unit,
            "group": facts["group"], "timed": timed,
            "grade": SCREEN_GRADES[facts["grade"]], "screen_grade": facts["grade"],
        })
    if seen != candidates.keys() or seen != slots.keys() or len(candidates) != len(production["candidates"]):
        raise ValueError("Every eligible parent requires exactly one screen row")
    return rows


def _group(row):
    return row["slot"], row["task"], row["group"]


def _summarize(rows):
    units = Counter(row["unit"] for row in rows)
    groups = Counter(_group(row) for row in rows)
    grades = Counter(row["grade"] for row in rows)
    screen = Counter(row["screen_grade"] for row in rows)
    return {
        "candidate_rows": len(rows),
        "units": len(units),
        "semantic_groups": len(groups),
        "unit_reused_rows": len(rows) - len(units),
        "semantic_reused_rows": len(rows) - len(groups),
        "grades": {grade: grades[grade] for grade in GRADES},
        "screen_grades": {grade: screen[grade] for grade in SCREEN_GRADES},
    }


def _select_audit(representatives):
    ordered = {
        task: sorted(
            (row for row in representatives if row["task"] == task),
            key=lambda row: _priority("random-unit", row["unit"]),
        )
        for task in TASKS
    }
    random_draws = [
        [ordered[task][index] for task in TASKS if index < len(ordered[task])]
        for index in range(2)
    ]
    risk_pool = {
        task: [row for row in ordered[task][2:] if row["grade"] in ("B", "C")]
        for task in TASKS
    }
    risk = [
        min(risk_pool[task], key=lambda row: _priority("risk-unit", row["unit"]))
        for task in TASKS if risk_pool[task]
    ]
    tasks = {
        task: {
            "units": len(ordered[task]),
            "empty": not ordered[task],
            "random_deficit": max(0, 2 - len(ordered[task])),
            "eligible_risk_after_random": len(risk_pool[task]),
            "risk_deficit": int(not risk_pool[task]),
        }
        for task in TASKS
    }
    return {"rounds": random_draws, "risk": risk, "tasks": tasks}


def _extra_queue(rows, audit, slots):
    used = {row["id"] for round_rows in audit["rounds"] for row in round_rows}
    used.update(row["id"] for row in audit["risk"])
    used_units = Counter(row["unit"] for row in rows if row["id"] in used)
    used_groups = Counter(_group(row) for row in rows if row["id"] in used)
    extras = [row for row in rows if row["id"] not in used]
    pending = defaultdict(list)
    for row in extras:
        pending[row["grade"], row["task"], row["slot"]].append(row)
    queue = []
    for grade in GRADES:
        rotation = {
            task: deque(slot for slot in slots if pending[grade, task, slot])
            for task in TASKS
        }
        while any(rotation.values()):
            for task in TASKS:
                active = rotation[task]
                if not active:
                    continue
                slot = active.popleft()
                candidates = pending[grade, task, slot]
                row = min(
                    candidates,
                    key=lambda item: (
                        used_units[item["unit"]], used_groups[_group(item)],
                        item["unit_size"], item["semantic_group_size"],
                        _priority("extra-parent", item["id"]),
                    ),
                )
                candidates.remove(row)
                queue.append(row)
                used_units[row["unit"]] += 1
                used_groups[_group(row)] += 1
                if candidates:
                    active.append(slot)
    return [queue[start:start + 8] for start in range(0, len(queue), 8)]


def freeze_plans(production, structural):
    """Build local representatives, random audit, risk audit and extra packs.

    Random rounds draw one unit per task from the batch without replacement.
    The grade-blind representative is fixed before drawing. Extra packs cover
    all remaining parents, preferring grades A, B, then C. Within a grade,
    task and slot rotate and lower evidence reuse is preferred within a stratum.
    This function reads only identifiers, structural facts and count receipts.
    """
    slots = [state["slot"] for state in production["slots"]]
    _position_order(slots)
    if not 1 <= len(slots) <= 5:
        raise ValueError("Freeze review for a batch of one to five slots")
    rows = _review_rows(production, structural)
    completed = {state["slot"] for state in production["slots"] if state["status"] == "completed"}
    if any(row["slot"] not in completed for row in rows):
        raise ValueError("Only successful slots can contribute reviewed candidates")

    units = Counter(row["unit"] for row in rows)
    groups = Counter(_group(row) for row in rows)
    representatives = {}
    for row in sorted(rows, key=lambda row: _priority("representative", row["id"])):
        row.update(unit_size=units[row["unit"]], semantic_group_size=groups[_group(row)])
        representatives.setdefault(row["unit"], row)

    audit = _select_audit(list(representatives.values()))
    flow = []
    for state in production["slots"]:
        slot = state["slot"]
        for task in TASKS:
            subset = [row for row in rows if row["slot"] == slot and row["task"] == task]
            native = state["native"]
            strata = {
                "slot": slot, "task": task, "status": state["status"], "empty": not subset,
                "native_valid": None if native is None else native[task]["valid"],
                **state["tasks"][task], **_summarize(subset),
            }
            if strata["candidates"] != strata["candidate_rows"]:
                raise ValueError("Slot/task flow differs from screened candidates")
            flow.append(strata)
    plan = {
        "seed": SEED,
        "slots": slots,
        "representatives": list(representatives.values()),
        "audit": audit,
        "extra_packs": _extra_queue(rows, audit, slots),
        "strata": flow,
        "totals": _summarize(rows),
    }
    return plan | {"sha256": sha256(canonical(plan)).hexdigest()}


def checked_batch(registry, production, structural):
    """Freeze a completed registered batch from a checked_replay result."""
    states = production["slots"]
    by_slot, pin = _registration(registry, [state["slot"] for state in states])
    if production.get("registry_sha256") != pin:
        raise ValueError("Replay and audit must use the same pinned production registry")
    if any(state["status"] == "pending" for state in states):
        raise ValueError("Every slot must have a resolved status before audit freeze")

    expected_raw = Counter()
    authorized_sources = {}
    for state in states:
        slot, status = state["slot"], state["status"]
        if status in {"failed", "unstarted", "excluded"}:
            if state["native"] is not None or any(
                any(counts.values()) for counts in state["tasks"].values()
            ):
                raise ValueError("An unavailable slot cannot contribute native or candidate counts")
            continue
        if status not in {"completed", "zero"}:
            raise ValueError("Invalid resolved production status")
        video = f"videos/{by_slot[slot]}.mp4"
        native, stock = state["native"], state.get("stock")
        if state.get("video") != video or stock is None or native is None:
            raise ValueError("A successful slot requires registered media and a stock replay receipt")
        total = sum(native[task]["valid"] for task in TASKS)
        if (
            state["native_valid_total"] != total
            or state["cap_per_task"] != max(1, total)
            or status != ("completed" if total else "zero")
        ):
            raise ValueError("Full replay counts disagree with the resolved slot status")
        for task in TASKS:
            valid = native[task]["valid"]
            if (
                native[task]["selected"] != valid or state["tasks"][task]["raw"] != valid
                or stock["native"][task] != native[task] | {"selected": min(valid, STOCK_CAP)}
            ):
                raise ValueError("Production and stock replay counts disagree")
            expected_raw[video, task] = valid
        if status == "completed":
            authorized_sources[video] = slot

    if Counter((row["video_path"], row["task"]) for row in production["raw"]) != expected_raw:
        raise ValueError("Raw rows differ from registered full replay counts")
    if any(
        row["video_path"] not in authorized_sources
        or production["candidate_slots"].get(row["id"]) != authorized_sources[row["video_path"]]
        for row in production["candidates"]
    ):
        raise ValueError("A candidate video is assigned to the wrong registered slot")
    plan = freeze_plans(production, structural)
    plan.pop("sha256")
    plan["registry_sha256"] = pin
    return plan | {"sha256": sha256(canonical(plan)).hexdigest()}
