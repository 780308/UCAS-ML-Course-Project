"""Portable r15 scoring and generation snapshot for admitted in-memory inputs.

Policy reproduces the development diagnostic. TransferPolicy adds prospective
safeguards and accepts only caller-verified positive evidence keys. This module
does not attest the source, independent review, model return or training release.
It starts after those checks and never reads the private experiment registry.
"""

import inspect
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from spatial_pipeline.qa import generate as qa
from spatial_pipeline.qa.config import TASKS, QAConfig
from spatial_pipeline.qa.source import load_clip, phrase


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest

        return file_digest(stream, "sha256").hexdigest()


def replace(s, a, b):
    require(s.count(a) == 1, "Pinned operator changed")
    return s.replace(a, b)


SYSTEM = """Inspect visual evidence independently. Output one JSON object and nothing else.
The text describes a physical object in a real street scene. The detector may include printed
images, reflections, parts, merged people or several equally plausible complete objects.
A stationary real object can still be valid. Do not infer identity from the number or outline.
Check actual clothing/material attributes literally. Abstain if the distinction cannot be seen."""


REQUEST = """Image 1 is the unmarked discovery scene. Image 2 shows numbered proposals at discovery.
Image 3 shows only the requested candidate, in the raw crop and outlined at discovery, then in
chronological nearby observations. Magenta identifies the mask boundary. Inspect the same region
over time for occlusion, deformation, depth ordering and attachment to a surface. Assess only
candidate {label} for the description "{phrase}". Report competitors as "none" only when the
scene and panel show no other plausible physical referent. If another fits use "present".
Use these exact JSON fields. For each field select one value. Include concise, specific visual evidence.
candidate_id: "{label}"
entity_type: "intact" | "depiction" | "part" | "merged" | "unknown"
phrase_match: "yes" | "no" | "unknown"
identity_consistency: "yes" | "no" | "unknown"
competitors: "none" | "present" | "unknown"
evidence: a short English string
decision: "retain" for a complete physical object with all attributes and consistent identity,
"reject" for definite incompatibility, otherwise "abstain".
Classify this candidate even if competitors are present. Uniqueness is checked separately."""


ENUM = {
    "entity_type": {"intact", "depiction", "part", "merged", "unknown"},
    "phrase_match": {"yes", "no", "unknown"},
    "identity_consistency": {"yes", "no", "unknown"},
    "competitors": {"none", "present", "unknown"},
    "decision": {"retain", "reject", "abstain"},
}


def unique_keys(items):
    row = dict(items)
    require(len(row) == len(items), "Duplicate response key")
    return row


def parse(text, label):
    # Permit only a single JSON object, optionally inside one complete Markdown fence.
    text = text.strip()
    if text.startswith("\x60\x60\x60json\n") and text.endswith("\n\x60\x60\x60"):
        text = text[8:-4]
    try:
        row = json.loads(text, object_pairs_hook=unique_keys)
        require(
            isinstance(row, dict) and set(row) == {*ENUM, "candidate_id", "evidence"},
            "Schema",
        )
        require(row["candidate_id"] == label, "Wrong candidate")
        require(all(row[k] in v for k, v in ENUM.items()), "Unknown value")
        require(
            isinstance(row["evidence"], str) and len(row["evidence"].strip()) >= 8,
            "Missing support",
        )
    except (TypeError, ValueError):
        return {"verdict": "abstain", "reason": "malformed"}
    kind, compatible = row["entity_type"], row["phrase_match"]
    consistent = row["identity_consistency"] == "yes"
    if (
        row["decision"] == "retain"
        and kind == "intact"
        and compatible == "yes"
        and consistent
    ):
        return dict(row, verdict="compatible", reason="physical_match")
    if (
        row["decision"] == "reject"
        and (kind == "depiction" or (kind == "intact" and compatible == "no"))
        and consistent
        and compatible != "yes"
    ):
        return dict(row, verdict="incompatible", reason="explicit_negative")
    return dict(row, verdict="abstain", reason="incomplete_or_conflicting")


def bind(group, judgments):
    if group["missing"] or not group["candidates"]:
        return None, "missing_anchor"
    states = {k: judgments[k] for k in group["candidates"]}
    if any(v["verdict"] == "abstain" for v in states.values()):
        return None, "unresolved"
    fits = [k for k, v in states.items() if v["verdict"] == "compatible"]
    if len(fits) != 1:
        return None, "multiple" if fits else "none"
    key = fits[0]
    if states[key]["competitors"] != "none" or not group["candidates"][key]["context"]:
        return None, "competition_or_context"
    if any(not c["context"] for c in group["candidates"].values()):
        return None, "unverified_rival"
    return key, "bound"


PIN = "f5762bc9de61b1e3215a5af005089cadbf3a6b3bc748dd3160f4b95e07e78a34"


PERSON = {"person", "man", "woman", "pedestrian", "boy", "girl", "child", "people"}


CATEGORIES = (
    "building",
    "sign",
    "truck",
    "bus",
    "car",
    "bicycle",
    "motorcycle",
    "chair",
    "bench",
    "bin",
    "lamp",
    "tree",
    "boat",
    "pole",
)


def key(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def category(text):
    tokens = set(re.findall("[a-z]+", text.lower()))
    if tokens & PERSON:
        return "person"
    if "trash" in tokens and "can" in tokens:
        return "bin"
    return next((x for x in CATEGORIES if x in tokens), None)


def competing(phrase, track):
    labels = [
        track.instance_prompt or track.appearance or track.category,
        track.category,
    ]
    label = category(phrase)
    return any(
        t
        and (
            t.casefold().strip() == phrase.casefold().strip()
            or (label and category(t) == label)
        )
        for t in labels
    )


def admits(target, visible, frames, allowed, negatives, seen):
    if target.object_id not in allowed:
        return False
    phrase = allowed[target.object_id]
    if not set(frames) <= seen[target.object_id]:
        return False
    for t, rivals in visible.items():
        if not frames[0] <= t <= frames[-1]:
            continue
        for other in rivals:
            if other.object_id == target.object_id or not competing(phrase, other):
                continue
            if t not in negatives.get((phrase, other.object_id), set()):
                return False
    return True


class Policy:
    def __init__(self, clip, log, roster, judgments, bindings):
        require(
            roster["video"] == clip.video_digest
            and roster["metadata"] == clip.metadata_digest,
            "Cross-source binding",
        )
        self.allowed, self.negatives, self.seen = {}, {}, {}
        self.visible = defaultdict(list)
        tracks = {t.object_id: t for t in clip.tracks}
        from types import SimpleNamespace

        for r in log["tracks"]:
            name = r["object_id"]
            t = tracks.get(
                name,
                SimpleNamespace(
                    object_id=name,
                    category=r["semantic_concept"],
                    instance_prompt=r["instance_prompt"],
                    appearance="",
                ),
            )
            for o in r["observations"]:
                self.visible[o["frame_id"]].append(t)
        for p, g in roster["groups"].items():
            bound = bindings[p][0]
            for alias, c in g["candidates"].items():
                name = c["id"]
                require(
                    name not in self.seen
                    and g["anchor"] in c["seen"]
                    and re.fullmatch(r"sam31_[0-9]{2}_[0-9]+", name),
                    "Invalid anchor mapping",
                )
                self.seen[name] = set(c["seen"])
                if bound == alias:
                    require(
                        not g["missing"]
                        and c["context"]
                        and judgments[alias]["verdict"] == "compatible",
                        "Unproven binding",
                    )
                    self.allowed[name] = g["phrase"]
                if c["context"] and judgments[alias]["verdict"] == "incompatible":
                    # Only an explicitly reviewed observation can clear this phrase collision.
                    self.negatives[g["phrase"], name] = set(c["seen"])

    def eligible(self, track, frames):
        return admits(
            track, self.visible, frames, self.allowed, self.negatives, self.seen
        )

    def names(self, tracks, frame):
        return {
            t.object_id: self.allowed[t.object_id]
            for t in tracks
            if self.eligible(t, [frame])
        }

    def reference(self, track, competitors, frames):
        require(
            {v.object_id for v in competitors}
            <= {
                o.object_id
                for t, row in self.visible.items()
                if frames[0] <= t <= frames[-1]
                for o in row
            },
            "Missing geometry rival",
        )
        if not self.eligible(track, frames):
            raise qa.RejectedCandidate("ambiguous_object_reference")
        return self.allowed[track.object_id]


def functions(policy):
    # Change only the call signatures at the two reference sites of the pinned source.
    require(digest(Path(qa.__file__)) == PIN, "Instructor generator changed")
    env = dict(vars(qa), m2_static=policy.names, m2_motion=policy.reference)
    static = replace(
        inspect.getsource(qa.static_questions),
        "eligible_references(tracks)",
        "m2_static(tracks,frame_id)",
    )
    motion = replace(
        inspect.getsource(qa.motion_questions),
        "reference(track, list(competitors.values()))",
        "m2_motion(track,list(competitors.values()),frame_ids)",
    )
    exec(compile(static + "\n" + motion, "<isolated-M2>", "exec"), env)  # noqa: S102 - only the two SHA-pinned teacher functions
    return env["static_questions"], env["motion_questions"]


class Ledger(qa.Samples):
    def __init__(self, config):
        super().__init__(config)
        self.raw = []
        self.full = qa.Samples(QAConfig(max_samples_per_task=dict.fromkeys(TASKS, 1)))

    def accept(self, task, *args, **kwargs):
        # Obtain the exact teacher record before reservoir sampling, even when it loses.
        self.full.records[task].clear()
        self.full.accept(task, *args, **kwargs)
        self.raw.append(self.full.records[task][0])
        super().accept(task, *args, **kwargs)


def run_arm(inputs, cap=2000):
    ledger = Ledger(QAConfig(max_samples_per_task=dict.fromkeys(TASKS, cap), seed=0))
    videos = {}
    for clip, policy in inputs:
        require(clip.video_digest not in videos, "Duplicate clip")
        videos[clip.video_digest] = clip.video
        static, motion = (
            functions(policy) if policy else (qa.static_questions, qa.motion_questions)
        )
        reliable = static(clip, ledger)
        motion(clip, ledger, reliable)
        qa.camera_question(clip, ledger)
    selected = [
        r for task in TASKS for r in sorted(ledger.records[task], key=lambda r: r["id"])
    ]
    require(
        len(ledger.raw)
        == len({r["id"] for r in ledger.raw})
        == sum(ledger.valid.values())
        and all(len(ledger.records[t]) == min(ledger.valid[t], cap) for t in TASKS),
        "Reservoir accounting",
    )
    return ledger.raw, selected, videos, asdict(ledger.config)


def dedup(rows):
    answers, result, ids = {}, [], set()
    for r in rows:
        require(r["id"] not in ids, "Repeated ID")
        ids.add(r["id"])
        k = (r["video_path"], r["question"])
        if k in answers:
            require(answers[k] == r["answer"], "Conflicting duplicate")
        else:
            result.append(r)
            answers[k] = r["answer"]
    return result


GROUPS = (
    (
        "person persons people human adult child boy girl lady pedestrian woman man male female "
        "gentleman walker cyclist rider worker driver jogger runner tourist men women children pedestrians"
    ),
    "building buildings shop tower facade storefront house store office hotel structure",
    "sign signs signboard signpost billboard placard poster banner",
    "car cars vehicle sedan hatchback suv automobile truck van taxi bus pickup minivan lorry",
    "bike bicycle cyclist motorcycle motorbike scooter moped rider",
    "bin trash rubbish garbage dumpster dustbin wastebasket",
    "bench chair seat seating",
    "lamp streetlight light pole post",
    "tree trees palm",
    "boat ship yacht ferry",
)


TERMS = tuple(frozenset(g.split()) for g in GROUPS)


MODIFIERS = frozenset(
    [
        "dark",
        "light",
        "red",
        "black",
        "blue",
        "yellow",
        "grey",
        "gray",
        "white",
        "green",
        "purple",
        "orange",
        "brown",
        "navy",
        "silver",
        "gold",
        "pink",
        "small",
        "large",
        "tall",
        "short",
        "compact",
        "long",
        "thin",
        "wide",
        "young",
        "old",
        "elderly",
        "street",
        "traffic",
        "city",
        "parked",
        "moving",
        "metal",
        "wooden",
        "plastic",
        "glass",
    ]
)


PLACEHOLDER = re.compile(
    r"\b(?:no (?:visual |clear |specific |useful )?evidence|insufficient (?:visual )?evidence|"
    r"(?:do not|don t) know|"
    r"(?:cannot|can t|unable to) (?:determine|see|tell|verify|confirm|identify)|"
    r"unknown|unclear|uncertain|unsure|not sure|not visible|not enough (?:evidence|information))\b",
    flags=re.IGNORECASE,
)


def families(label):
    # Resolve only a narrow noun phrase. A noun following "by" may describe a landmark.
    head = re.split(
        r"\s+(?:by|near|in|at|on|with|wearing|beside|behind|under|next to|carrying)\s+",
        phrase(label),
        1,
    )[0]
    words = head.split()
    if words[-2:] == ["trash", "can"]:
        words[-2:] = ["bin"]
    if not words or any(w not in MODIFIERS for w in words[:-1]):
        return set()
    return {i for i, tokens in enumerate(TERMS) if words[-1] in tokens}


def conflict(left, right):
    a, b = families(left), families(right)
    return not a or not b or bool(a & b)


def incomplete(row):
    evidence = row.get("evidence")
    if not isinstance(evidence, str):
        return True
    words = re.findall(r"[a-z]+", evidence.casefold())
    return len(set(words)) < 3 or bool(PLACEHOLDER.search(" ".join(words)))


def support_key(clip, candidate, row):
    """Tie a later independent evidence check to this exact source, view and response."""
    return key([clip.video_digest, clip.metadata_digest, candidate, row])


def shown(observed, anchor):
    times = sorted(
        t
        for t in observed
        if t != anchor
        and (abs(t - anchor) == 6 or (t % 15 == 0 and abs(t - anchor) <= 60))
    )
    return sorted([anchor, *times]), (
        len(times) >= 2
        and (anchor == 0 or any(t < anchor for t in times))
        and (anchor >= 435 or any(t > anchor for t in times))
    )


def suppression(log, visible):
    """Deleted masks carry no reliable time range. Keep the entire class unresolved."""
    records = log["concept_passes"]
    require(isinstance(log.get("duplicate_tracks"), list), "Missing suppression ledger")
    by_id = {k: v["instance_prompt"] for k, v in visible.items()}
    deleted = {}
    for item in log["duplicate_tracks"]:
        k, kept = item["suppressed_object_id"], item["kept_object_id"]
        require(
            k not in by_id
            and k not in deleted
            and kept in visible
            and item["suppressed_concept"] != by_id[kept],
            "Invalid suppression",
        )
        deleted[k] = item["suppressed_concept"]
    counts = Counter()
    for k, label in {**by_id, **deleted}.items():
        match = re.fullmatch(r"sam31_(\d{2})_b?\d{5,}", k)
        require(match and 1 <= int(match[1]) <= len(records), "Unlisted track")
        n = int(match[1])
        require(records[n - 1]["concept"] == label, "Mismatched pass")
        counts[n] += 1
    require(
        all(
            counts[n] == p["tracks_before_deduplication"]
            for n, p in enumerate(records, 1)
        ),
        "Lost track",
    )
    return deleted


class TransferPolicy(Policy):
    """Conservative eligibility for a later, separately frozen comparison."""

    def __init__(
        self, clip, log, roster, judgments, bindings, *, confirmed=frozenset()
    ):
        require(
            type(confirmed) in (set, frozenset)
            and all(
                isinstance(k, str) and re.fullmatch("[0-9a-f]{64}", k)
                for k in confirmed
            ),
            "Only independently confirmed keys are accepted",
        )
        groups = roster["groups"]
        require(
            len(groups) == len(log["concept_passes"]) and 0 < len(groups) <= 8,
            "Concept count",
        )
        candidates = {x for g in groups.values() for x in g["candidates"]}
        require(
            set(judgments) == candidates and set(bindings) == set(groups),
            "Incomplete audit",
        )
        require(
            len(candidates) == sum(len(g["candidates"]) for g in groups.values()),
            "Alias reused",
        )
        visible = {r["object_id"]: r for r in log["tracks"]}
        require(len(visible) == len(log["tracks"]), "Duplicate tracker ID")
        deleted = suppression(log, visible)
        self.missing = list(deleted.values())
        unresolved_groups = set()
        require(
            len({t.object_id for t in clip.tracks}) == len(clip.tracks),
            "Duplicate geometry ID",
        )
        for t in clip.tracks:
            require(
                t.object_id in visible
                and t.instance_prompt == phrase(visible[t.object_id]["instance_prompt"])
                and t.category == phrase(visible[t.object_id]["semantic_concept"]),
                "Unmatched geometry concept",
            )
        for source in visible.values():
            require(
                source["instance_prompt"] == source["semantic_concept"],
                "Tracker label mismatch",
            )
            frames = [o["frame_id"] for o in source["observations"]]
            require(
                frames
                and len(frames) == len(set(frames))
                and all(type(t) is int and 0 <= t < 450 and t % 3 == 0 for t in frames),
                "Tracker time",
            )
        for n, record in enumerate(log["concept_passes"], 1):
            k = f"P{n}"
            group = groups[k]
            anchor = record["discovery_frame_id"]
            require(
                record["concept"] == group["phrase"] and anchor == group["anchor"],
                "Wrong discovery prompt",
            )
            hit_ids = {f"sam31_{n:02d}_{i:05d}" for i in record["anchor_native_ids"]}
            require(
                len(hit_ids) == len(record["anchor_native_ids"])
                and hit_ids <= visible.keys() | deleted.keys()
                and len(group["candidates"]) == len(hit_ids & visible.keys())
                and {r["id"] for r in group["candidates"].values()}
                == hit_ids & visible.keys()
                and group["missing"] == len(hit_ids - visible.keys()),
                "Incomplete discovery hits",
            )
            if group["missing"]:
                self.missing.append(record["concept"])
            require(
                tuple(bindings[k]) == bind(group, judgments), "Inconsistent binding"
            )
            for alias, c in group["candidates"].items():
                source = visible[c["id"]]
                observed = {s["frame_id"] for s in source["observations"]}
                expected, context = shown(observed, anchor)
                require(
                    source["instance_prompt"] == group["phrase"]
                    and source["semantic_concept"] == group["phrase"]
                    and c["seen"] == expected
                    and c["context"] is context
                    and anchor in observed,
                    "Unsupported view",
                )
                row = judgments[alias]
                raw = {a: b for a, b in row.items() if a not in ("reason", "verdict")}
                require(
                    alias == k + "-" + c["label"]
                    and parse(json.dumps(raw), c["label"]) == row,
                    "Unreplayable candidate",
                )
                if incomplete(row) or support_key(clip, c, row) not in confirmed:
                    unresolved_groups.add(k)
        super().__init__(clip, log, roster, judgments, bindings)
        self.allowed = {k: phrase(v) for k, v in self.allowed.items()}
        self.negatives = {(phrase(p), k): v for (p, k), v in self.negatives.items()}
        repeated = Counter(self.allowed.values())
        for k, g in groups.items():
            unresolved = k in unresolved_groups
            for c in g["candidates"].values():
                object_id = c["id"]
                if unresolved:
                    self.negatives.pop((phrase(g["phrase"]), object_id), None)
                if object_id in self.allowed:
                    name = self.allowed[object_id]
                    if (
                        unresolved
                        or not families(name)
                        or repeated[name] != 1
                        or any(conflict(name, v) for v in self.missing)
                    ):
                        self.allowed.pop(object_id)

    def eligible(self, track, frames):
        name = self.allowed.get(track.object_id)
        if (
            not name
            or name != track.instance_prompt
            or not frames
            or list(frames) != sorted(set(frames))
            or any(type(t) is not int or t < 0 or t >= 450 or t % 15 for t in frames)
            or not super().eligible(track, frames)
        ):
            return False
        for frame, rivals in self.visible.items():
            if not frames[0] <= frame <= frames[-1]:
                continue
            for other in rivals:
                if other.object_id == track.object_id:
                    continue
                labels = (
                    other.instance_prompt or other.appearance or other.category,
                    other.category,
                )
                if any(
                    conflict(name, label) for label in labels
                ) and frame not in self.negatives.get((name, other.object_id), set()):
                    return False
        return True


def checked_tree(root, expected):
    """Check every file before and after both arms against the caller's frozen manifest."""
    root = Path(root)
    require(
        root.is_absolute() and root.resolve() == root and root.is_dir(),
        "Indirect cache",
    )
    actual = {}
    for item in root.rglob("*"):
        require(
            not item.is_symlink() and (item.is_file() or item.is_dir()),
            "Linked or special asset",
        )
        if item.is_file():
            actual[item.relative_to(root).as_posix()] = digest(item)
    require(
        {"tracking.json", "metadata.json", "video.mp4"} <= actual.keys()
        and actual == expected,
        "Perception cache drift",
    )
    return root


def shared_batch(admitted, *, cap=2000):
    """Replay the two arms on one cache per pre-approved source.

    Callers authenticate ordered sources and positive independent review keys
    upstream. Each entry has root, tree, roster, judgments and confirmed fields.
    The two return values contain valid rows, selected rows, media and configuration
    in that order. This function never launches perception or changes saved labels.
    """
    require(type(cap) is int and cap > 0, "Invalid global cap")
    batch = list(admitted)
    require(batch, "No admitted source")
    clips, controls, seen = [], [], set()
    for entry in batch:
        root = checked_tree(entry["root"], entry["tree"])
        item = load_clip(root / "metadata.json", root / "video.mp4")
        require(item.video_digest not in seen, "Duplicate source")
        seen.add(item.video_digest)
        roster, decisions = entry["roster"], entry["judgments"]
        choices = {k: bind(group, decisions) for k, group in roster["groups"].items()}
        trace = json.loads((root / "tracking.json").read_text(encoding="utf-8"))
        policy = TransferPolicy(
            item, trace, roster, decisions, choices, confirmed=entry["confirmed"]
        )
        clips.append((item, policy))
        controls.append((root, dict(entry["tree"])))
    baseline = run_arm([(item, None) for item, _ in clips], cap)
    treatment = run_arm(clips, cap)
    require(baseline[2:] == treatment[2:], "Unmatched media or task settings")
    for left, right in zip(baseline[:2], treatment[:2], strict=True):
        dedup(left)
        dedup(right)
        by_id = {r["id"]: key(r) for r in left}
        require(
            all(key(row) == by_id[row["id"]] for row in right if row["id"] in by_id),
            "Common row drift",
        )
    for root, expected in controls:
        checked_tree(root, expected)
    return baseline, treatment
