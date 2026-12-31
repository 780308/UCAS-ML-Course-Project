"""Frozen, additive reference proposals. No perception, adjudication or label edits."""

import json
import re
from collections import defaultdict
from hashlib import sha256

from course_r15_reference import (
    conflict,
    families,
    functions,
    incomplete,
    require,
    run_arm,
    suppression,
    unique_keys,
)
from spatial_pipeline.qa import generate as qa
from spatial_pipeline.qa.config import TASKS, QAConfig
from spatial_pipeline.qa.source import phrase

EVAL = (0, 64, 128, 192, 256, 320, 384, 449)


def rank(label, frames):
    payload = json.dumps([label, list(frames)], separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def endpoints(frames):
    if len(frames) == 1:
        return [min(EVAL, key=lambda x: (abs(x - frames[0]), x))]
    inside = [x for x in EVAL if frames[0] <= x <= frames[-1]]
    if len(inside) >= 2:
        return [inside[0], inside[-1]]
    left = [x for x in EVAL if x < frames[0]]
    right = [x for x in EVAL if x > frames[-1]]
    return [left[-1] if left else None, right[0] if right else None]


def anchor_index(log):
    """Only forward anchor matches may be positives. Keep all rivals."""
    result = {}
    for t in log["tracks"]:
        k, at = t["object_id"], t["discovery_frame_id"]
        code = re.fullmatch(r"sam31_([0-9]{2})_([0-9]+)", k)
        if code and any(x["frame_id"] == at for x in t["observations"]):
            index, native = map(int, code.groups())
            require(0 < index <= len(log["concept_passes"]), "Unknown discovery pass")
            info = log["concept_passes"][index - 1]
            listed = info.get("anchor_native_ids")
            require(
                type(at) is int
                and 0 <= at < 450
                and at % 3 == 0
                and type(info.get("discovery_frame_id")) is int
                and info["discovery_frame_id"] == at
                and info["concept"] == t["instance_prompt"]
                and isinstance(listed, list)
                and all(type(i) is int for i in listed)
                and listed.count(native) == 1
                and type(t.get("native_track_id")) is int
                and t.get("native_track_id") == native,
                "Discovery anchor disagrees with the forward tracking pass",
            )
            name = phrase(t["instance_prompt"])
            if name:
                result[k] = (name, at)
    return result


class Shadow:
    """Relax the two teacher reference checks without changing the geometry."""

    def __init__(self, anchor):
        self.anchor = anchor
        self.enabled = {}
        self.motion = set()

    def names(self, tracks, frame):
        names = qa.eligible_references(tracks)
        self.enabled[frame] = set(names)
        for t in tracks:
            if t.object_id in self.anchor:
                names.setdefault(t.object_id, self.anchor[t.object_id][0])
        return names

    def reference(self, track, visible, frames):
        try:
            return qa.reference(track, visible)
        except qa.RejectedCandidate:
            k = track.object_id
            if k not in self.anchor:
                raise
            self.motion.add((k, tuple(frames)))
            return self.anchor[k][0]


class Proposals(qa.Samples):
    def __init__(self, policy):
        super().__init__(QAConfig(max_samples_per_task=dict.fromkeys(TASKS, 1)))
        self.policy = policy
        self.groups = defaultdict(list)

    def accept(self, task, clip, answer, frame_ids, object_ids, evidence, **kwargs):
        frames = tuple(frame_ids)
        if task == "T3":
            missing = [o for o in object_ids if (o, frames) in self.policy.motion]
        else:
            missing = [o for o in object_ids if o not in self.policy.enabled[frames[0]]]
        if len(missing) != 1:
            return
        target = missing[0]
        label = self.policy.anchor[target][0]
        # The same words cannot designate two different roles in one proposal.
        labels = [kwargs[k].casefold() for k in "abc" if k in kwargs]
        if len(labels) != len(set(labels)):
            return
        self.records[task].clear()
        super().accept(task, clip, answer, frame_ids, object_ids, evidence, **kwargs)
        self.groups[label, frames].append((target, self.records[task][0]))


def enumerate_rows(clip, log):
    lookup = {t["object_id"]: t for t in log["tracks"]}
    require(len(lookup) == len(log["tracks"]), "Repeated tracker identity")
    suppression(log, lookup)
    for obj in clip.tracks:
        track = lookup.get(obj.object_id)
        require(
            track
            and obj.instance_prompt == phrase(track["instance_prompt"])
            and obj.category == phrase(track["semantic_concept"])
            and {o.frame_id for o in obj.observations}
            <= {o["frame_id"] for o in track["observations"]},
            "Geometry and track identity disagree",
        )
    base, selected, _, _ = run_arm([(clip, None)])
    anchor = anchor_index(log)
    policy = Shadow(anchor)
    ledger = Proposals(policy)
    static, motion = functions(policy)
    reliable = static(clip, ledger)
    motion(clip, ledger, reliable)
    groups = ledger.groups
    result = dict(
        baseline=base,
        opportunities=len(groups),
        opportunities_rows=sum(map(len, groups.values())),
        group=None,
    )
    if not groups:
        return result, selected
    label, frames = min(groups, key=lambda pair: rank(*pair))
    proposed = groups[label, frames]
    original_ids = {q["id"] for q in base}
    require(all(q["id"] not in original_ids for _, q in proposed), "Existing row")
    group = roster(log, label, frames, set(k for k, _ in proposed))
    group["rows"] = proposed
    result["group"] = group
    return result, selected


def roster(log, label, frames, viable):
    """Do not sample alternatives. A deleted or unknown competing class blocks release."""
    tracks = {t["object_id"]: t for t in log["tracks"]}
    require(len(tracks) == len(log["tracks"]), "Duplicate tracks")
    anchor = anchor_index(log)
    origins = {v[1] for v in anchor.values() if v[0] == label}
    require(len(origins) == 1, "Ambiguous discovery time")
    (at,) = origins
    require(viable and all(anchor[k] == (label, at) for k in viable), "Wrong target")
    deleted = suppression(log, tracks)
    reasons = []
    if not families(label):
        reasons.append("unknown_target_class")
    if any(conflict(label, v) for v in deleted.values()):
        reasons.append("suppressed_rival")
    fixed = endpoints(frames)
    if None in fixed:
        reasons.append("missing_endpoint")
    support = {at, *range(frames[0], frames[-1] + 1, 3)}
    # Include both nearby scheduled instants for temporal evidence, where available.
    support.update(i for i in (at - 3, at + 3) if 0 <= i <= 447)
    support.update(i for i in fixed if i is not None and i % 3 == 0)
    candidates = {}
    for key, t in sorted(tracks.items()):
        words = [t["instance_prompt"], t["semantic_concept"]]
        seen = sorted(support & {o["frame_id"] for o in t["observations"]})
        if not seen or not any(conflict(label, name) for name in words):
            continue
        if not all(families(word) for word in words):
            reasons.append("unknown_rival_class")
        candidates[f"C{len(candidates) + 1:02d}"] = dict(
            track=key,
            times=seen,
            eligible=key in viable,
        )
    require(viable <= {v["track"] for v in candidates.values()}, "Lost candidate")
    for c in candidates.values():
        if c["eligible"] and (
            not set(frames) <= set(c["times"]) or at not in c["times"]
        ):
            reasons.append("missing_target_view")
    return dict(
        phrase=label,
        anchor=at,
        frames=list(frames),
        fixed=fixed,
        candidates=candidates,
        blocked=sorted(set(reasons)),
    )


def prompt(group):
    views = {k: c["times"] for k, c in group["candidates"].items()}
    locations = (
        'Add "ends" with one [frame, ID, x, y, "same", evidence] per unmarked '
        "reference image in order. Give the center as integer coordinates from 0 "
        "to 1000 relative to each individual frame, measured from top left. "
        "Describe the common feature and surrounding landmark separately for each. "
        'Only report "same" for a uniquely visible instance of the chosen ID. '
        "If either cannot be localized, abstain with an empty ends list."
        if len(group["frames"]) > 1
        else ""
    )
    return f"""Inspect these images of one street scene. The original description is
{json.dumps(group["phrase"])}. Compare every numbered region against this SAME description.
Image 1 shows the original discovery scene at frame {group["anchor"]}.
Image 2 shows unmarked reference views at frames {group["fixed"]}.
Image 3 shows chronological candidate crops labelled by ID and frame. Magenta outlines
are mask boundaries. Candidate frames: {json.dumps(views, separators=(",", ":"))}.
Look for real physical instances versus depictions, reflections and incomplete regions.
Check literal attributes, scene attachment, identity across all listed frames and plausible
unmarked rivals. Select exactly one physical instance only when all alternatives have a
visible contradiction. Otherwise abstain. Never infer from the numbering or border.
Return ONLY one JSON object with keys "selected" (an ID or null), "other" ("none",
"present" or "unknown" for unnumbered rivals) and "items" (one array per ID in order).
Each array is [ID, type, match, same, frames, evidence]. Type is physical, depiction,
reflection, part, merged or unknown. Match and same are yes, no or unknown. Frames is
the list of frame numbers checked. Give specific English evidence for each match or
contradiction, including distinguishing features at the listed times.
{locations}
Use double-quoted strings. Be concise."""


def specific(evidence):
    """Reject stock affirmations. Independent inspection still checks the actual claim."""
    if incomplete({"evidence": evidence}):
        return False
    generic = set(
        "a an the it is are was were looks look seems very good fine yes clear "
        "clearly same in both as at to this that and or no has can see i object "
        "image frame target candidate unique visible match matches consistent "
        "across all times there here one two feature features".split()
    )
    words = set(re.findall("[a-z]+", evidence.casefold()))
    return len(words - generic) >= 3


def localized(group, data, selected):
    if len(group["frames"]) == 1:
        return True
    ends = data["ends"]
    if not isinstance(ends, list) or len(ends) != 2 or None in group["fixed"]:
        return False
    for when, record in zip(group["fixed"], ends, strict=True):
        if not isinstance(record, list) or len(record) != 6:
            return False
        t, identity, x, y, verdict, evidence = record
        if (
            type(t) is not int
            or t != when
            or identity != selected
            or verdict != "same"
            or not specific(evidence)
            or any(type(v) is not int or not 0 <= v <= 1000 for v in (x, y))
        ):
            return False
    return True


def decide(group, text, *, truncated=False):
    """Interpret an untrusted decision as a proposal, never an independent confirmation."""

    def decline(reason):
        return dict(proposal=None, reason=reason)

    if group["blocked"]:
        return decline(group["blocked"][0])
    if truncated:
        return decline("truncated")
    try:
        raw = text.strip()
        if raw.startswith("```json\n") and raw.endswith("\n```"):
            raw = raw[8:-4]
        data = json.loads(raw, object_pairs_hook=unique_keys)
        fields = {"selected", "other", "items"}
        if len(group["frames"]) > 1:
            fields.add("ends")
        if not isinstance(data, dict) or set(data) != fields:
            return decline("schema")
        if data["other"] != "none":
            return decline("unresolved_other")
        items, candidates = data["items"], group["candidates"]
        if not isinstance(items, list) or len(items) != len(candidates):
            return decline("incomplete_roster")
        matches = []
        for key, item in zip(candidates, items, strict=True):
            if not isinstance(item, list) or len(item) != 6:
                return decline("schema")
            name, kind, match, same, cited, evidence = item
            if (
                name != key
                or not isinstance(cited, list)
                or not all(type(i) is int for i in cited)
            ):
                return decline("wrong_candidate_or_times")
            if cited != candidates[key]["times"] or not specific(evidence):
                return decline("inadequate_evidence")
            if same != "yes":
                return decline("identity")
            if kind == "physical" and match == "yes":
                matches.append(key)
            elif kind not in {"depiction", "reflection", "physical"} or match != "no":
                return decline("unresolved_rival")
        if len(matches) != 1 or data["selected"] != matches[0]:
            return decline("no_unique_match")
        if not localized(group, data, matches[0]):
            return decline("missing_endpoint_evidence")
        choice = candidates[matches[0]]
        if not choice["eligible"] or len(choice["times"]) < 2:
            return decline("not_recoverable")
        return dict(proposal=choice["track"], reason="proposed")
    except (KeyError, ValueError, TypeError, AttributeError):
        return decline("schema")


def additions(group, decision):
    target = decision["proposal"]
    if target is None:
        return []
    require(
        not group["blocked"]
        and any(
            c["track"] == target and c["eligible"] for c in group["candidates"].values()
        ),
        "Unapproved extension",
    )
    return [q for k, q in group["rows"] if k == target]
