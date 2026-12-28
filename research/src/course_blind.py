"""Freeze the course pilot's blind queues, build the offline kit, and verify both locks."""

import argparse
from base64 import b64encode
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import html
import json
from math import isfinite
import os
from pathlib import Path
from random import Random
import re
from secrets import token_hex
from string import Formatter
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from course_evidence import INDICES, TOL, review_plan


BATCHES = {"representatives": "Representative review", "additional": "Additional review"}
BATCH_SIZES = {"representatives": 23, "additional": 26}
DISPLAY_ORDER_SEED = 2026122802
CHOICES = {
    "T1": (),
    "T2": ("front-left", "front-right", "back-left", "back-right"),
    "T3": ("forward", "backward", "left", "right"),
    "T4": ("straight", "left turn", "right turn", "u-turn"),
}
DISPOSITIONS = {
    "insufficient_evidence": "Insufficient evidence",
    "no_correct_option": "No correct option",
    "unable_to_determine": "Unable to determine",
}
REVIEWER_PROFILE_NOTICE = (
    "Each reviewer should use a separate browser profile. A shared profile can reopen "
    "another reviewer's draft or sealed sheet."
)
# Question grammar and response values come from the verified teacher revision
# 6d4537e, spatial_pipeline/src/spatial_pipeline/qa/templates.py and its QA schema.
TEMPLATES = {
    "T1": ("At {time:.2f} seconds, what is the closest distance in meters between "
           "the visible surfaces of the {a} and the {b}?"),
    "T2": ("At {time:.2f} seconds, if I stand by the {a} and face the {b}, is the {c} "
           "to my front-left, front-right, back-left, or back-right?"),
    "T3": ("From {start:.2f} to {end:.2f} seconds, which way does the {a} move in the scene "
           "using the camera's viewpoint at the start of that interval: forward, backward, left, or right?"),
    "T4": ("What best describes the camera's overall path through the clip: "
           "straight, left turn, right turn, or u-turn?"),
}
NUMERIC = re.compile(r"[0-9]+(?:\.[0-9]+)?")
MOMENT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z")
ANONYMOUS = re.compile(r"[0-9a-f]{16}")
DIGEST = re.compile(r"[0-9a-f]{64}")
REVIEWER_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
EXPOSURE = {"no", "unsure", "yes"}
RECEIPT_FILES = ("review-plan.json", "private-keys.json", "blind-items.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def canonical_bytes(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(data):
    return sha256(data).hexdigest()


def file_digest(path):
    return digest(path.read_bytes())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def write_new_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def canonical_projection(path):
    """Keep the source prompt and grouping inputs only."""
    return [{
        "id": row["id"], "task": row["task"], "video_path": row["video_path"],
        "question": row["question"],
        "metadata": {key: row["metadata"][key] for key in ("object_ids", "timestamps_s")},
    } for row in read_json(path)]


def check_template(row):
    parts = []
    for literal, field, spec, _ in Formatter().parse(TEMPLATES[row["task"]]):
        parts.append(re.escape(literal))
        if field:
            parts.append(r"[0-9]+\.[0-9]{2}" if spec else r"[^\r\n<>]+?")
    require(re.fullmatch("".join(parts), row["question"]) is not None,
            "A question differs from the teacher template")


def image_path(previous, ordinal, index):
    return previous / "sampled" / str(ordinal) / f"{index:03d}.png"


def png_digest(path, size, pixel_digest):
    import struct
    from PIL import Image

    data = path.read_bytes()
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), "A source image is not a PNG")
    position = 8
    tags = []
    while position < len(data):
        require(position + 12 <= len(data), "Truncated PNG chunk")
        length, tag = struct.unpack_from("!I4s", data, position)
        tags.append(tag)
        position += length + 12
    require(position == len(data) and tags[:1] == [b"IHDR"] and tags[-1:] == [b"IEND"]
            and set(tags) == {b"IHDR", b"IDAT", b"IEND"}, "Unexpected PNG metadata or trailer")
    with Image.open(path) as frame:
        frame.verify()
    with Image.open(path) as frame:
        require(frame.mode == "RGB" and list(frame.size) == size
                and digest(frame.tobytes()) == pixel_digest, "Source PNG differs from RGB verification ledger")
    return digest(data)


def verified_media(previous):
    clips = {}
    for entry in read_json(previous / "verification.json")["checks"]:
        pts = entry["pts"]
        samples = pts["samples"]
        seconds = [sample["seconds"] for sample in samples]
        ordinal = entry["ordinal"]
        require(type(ordinal) is int and ordinal > 0 and entry["selected"] is True
                and pts["frames"] == 450 and [sample["index"] for sample in samples] == list(INDICES)
                and all(isfinite(value) for value in seconds)
                and pts["origin"] == 0 == seconds[0] and seconds[-1] == pts["last"]
                and all(a < b for a, b in zip(seconds, seconds[1:])),
                "Unexpected source sampling ledger")
        require(entry["media"] not in clips and all(x["ordinal"] != ordinal for x in clips.values()),
                "Duplicate sampling media")
        clips[entry["media"]] = {"ordinal": ordinal, "frames": [{
            "index": sample["index"],
            "seconds": sample["seconds"],
            "png_sha256": png_digest(image_path(previous, ordinal, sample["index"]),
                                     pts["size"], sample["rgb_sha256"]),
        } for sample in samples]}
    return clips


def compute_coverage(groups, clips):
    coverage = {}
    for group in groups:
        task = group["task"]
        frames = clips[group["video"]]["frames"]
        for member in group["members"]:
            inside = [f["index"] for f in frames
                      if member["start"] - TOL <= f["seconds"] <= member["end"] + TOL]
            gap = min(abs(f["seconds"] - member["start"]) for f in frames)
            require(inside == member["samples"] and abs(gap - member["gap"]) < 1e-12,
                    "Actual frame ledger and previous timing rule disagree")
            if task in ("T1", "T2"):
                passed = gap <= 0.5 + TOL
            elif task == "T3":
                passed = len(inside) >= 2
            else:
                passed = True
            qa_id = member["id"]
            is_rep = qa_id == group["representative"]
            require(qa_id not in coverage and (not is_rep or passed == group["time_pass"]),
                    "Invalid reconstructed group membership or representative timing")
            coverage[qa_id] = {"task": task, "in_window_indices": inside,
                               "nearest_frame_gap_s": gap, "time_pass": passed,
                               "question_times_s": ([member["start"]] if task in ("T1", "T2")
                                                    else [member["start"], member["end"]]),
                               "group_representative": group["representative"],
                               "is_representative": is_rep}
    return coverage


def anonymize(used):
    value = token_hex(8)
    while value in used:
        value = token_hex(8)
    used.add(value)
    return value


def shuffle_additional(qa_ids, coverage, rows):
    """Use a fixed independent seed and refuse adjacent rows from the same group."""
    order = list(qa_ids)
    random = Random(DISPLAY_ORDER_SEED)
    for attempt in range(1, 10001):
        random.shuffle(order)
        if all(coverage[a]["group_representative"] != coverage[b]["group_representative"]
               and rows[a]["question"] != rows[b]["question"] for a, b in zip(order, order[1:])):
            return order, attempt
    raise ValueError("Could not find a seeded additional order without adjacent repeats")


def freeze_selection(canonical, previous):
    """Reconcile every row and preserve the older queue without using initial labels."""
    prior_seal = read_json(previous / "review-seal.json")
    reread_hashes = {name: file_digest(previous / name) for name in RECEIPT_FILES}
    require(all(prior_seal["files"][name] == value for name, value in reread_hashes.items()),
            "A permitted input differs from its previous seal")
    frozen = read_json(previous / "review-plan.json")
    canonical_sha = file_digest(canonical)
    require(canonical_sha == frozen["canonical"], "Canonical input differs from the prior freeze")
    rows = canonical_projection(canonical)
    by_id = {row["id"]: row for row in rows}
    groups = review_plan(rows)
    # Round-trip tuples to the JSON representation used by the previous ledger.
    require(json.loads(canonical_bytes(groups)) == frozen["groups"],
            "The previous group plan cannot be reproduced")
    clips = verified_media(previous)
    require(set(clips) == {row["video_path"] for row in rows}, "Sampling ledger media disagreement")
    coverage = compute_coverage(groups, clips)
    require(set(coverage) == set(by_id), "Rows missing from the time screen")

    blind = read_json(previous / "blind-items.json")
    keys = read_json(previous / "private-keys.json")
    by_rep = {group["representative"]: group for group in groups}
    kept = {}
    for item in blind:
        anonymous = item["item"]
        require(ANONYMOUS.fullmatch(anonymous), "Malformed previous anonymous ID")
        key = keys[anonymous]
        qa_id = key["representative"]
        group = by_rep[qa_id]
        require(qa_id not in kept and key["ordinal"] == clips[group["video"]]["ordinal"]
                and item["question"] == by_id[qa_id]["question"]
                and key["members"] == [m["id"] for m in group["members"]],
                "The previous anonymous queue cannot be reproduced")
        kept[qa_id] = anonymous
    require(set(kept) == set(by_rep) and set(kept.values()) == set(keys)
            and len(kept) == len(keys) == len(blind), "Incomplete previous anonymous queue")

    extra = sorted((qa_id for qa_id, check in coverage.items()
                    if check["time_pass"] and not check["is_representative"]),
                   key=lambda qa_id: (by_id[qa_id]["task"], qa_id))
    counts = {
        "canonical": Counter(row["task"] for row in rows),
        "time_pass": Counter(row["task"] for row in coverage.values() if row["time_pass"]),
        "representatives": Counter(by_id[qa_id]["task"] for qa_id in kept),
        "representatives_time_pass": Counter(coverage[i]["task"] for i in kept if coverage[i]["time_pass"]),
        "additional": Counter(by_id[qa_id]["task"] for qa_id in extra),
    }
    counts = {label: {task: values[task] for task in CHOICES} for label, values in counts.items()}
    require(list(counts["canonical"].values()) == [69, 22, 77, 2]
            and list(counts["representatives"].values()) == [9, 2, 10, 2],
            "Unexpected canonical or representative counts")
    require(list(counts["additional"].values()) == [10, 4, 12, 0],
            f"Additional T1–T4 counts disagree with the PC report: {counts['additional']}")

    extra, shuffle_attempts = shuffle_additional(extra, coverage, by_id)
    used = set(keys)
    batch_ids = {"representatives": kept,
                 "additional": {qa_id: anonymize(used) for qa_id in extra}}
    aliases = {media: anonymize(used) for media in clips}
    batches = {}
    for batch, questions in batch_ids.items():
        batches[batch] = []
        for qa_id, anonymous in questions.items():
            row = by_id[qa_id]
            check_template(row)
            batches[batch].append({"item": anonymous, "canonical_id": qa_id,
                                   "clip": aliases[row["video_path"]],
                                   "task": row["task"], "question": row["question"]})
    return {
        "schema": 1, "created_at": utc_now(),
        "source_sha256": {"canonical": canonical_sha, "review_seal": file_digest(previous / "review-seal.json"),
                          "verification": file_digest(previous / "verification.json"), **reread_hashes},
        "counts": counts, "coverage": coverage, "batches": batches,
        "additional_order": {"seed": DISPLAY_ORDER_SEED, "shuffle_attempts": shuffle_attempts},
        "clips": {aliases[media]: clip for media, clip in clips.items()},
    }


def additional_sight_order(frozen):
    """Project the private handoff for an independent visual judgment."""
    representatives = {item["canonical_id"]: item["item"]
                       for item in frozen["batches"]["representatives"]}
    entries = []
    for item in frozen["batches"]["additional"]:
        row = frozen["coverage"][item["canonical_id"]]
        entries.append({
            "item": item["item"], "task": item["task"], "question": item["question"],
            "clip_ordinal": frozen["clips"][item["clip"]]["ordinal"],
            "representative_item": representatives[row["group_representative"]],
            "question_times_s": row["question_times_s"],
        })
    return entries


def public_packet(frozen, batch):
    """Project only the schema consumed by the review pages."""
    items = []
    for source in frozen["batches"][batch]:
        clip = source["clip"]
        frames = frozen["clips"][clip]["frames"]
        items.append({
            "item": source["item"], "task": source["task"], "question": source["question"],
            "frames": [{"image": f"frames/{clip}/{i}.png", "seconds": f"{frame['seconds']:.6f}"}
                       for i, frame in enumerate(frames, start=1)],
        })
    packet = {"schema": 1, "batch": batch, "items": items,
              "choices": {task: list(labels) for task, labels in CHOICES.items()},
              "dispositions": DISPOSITIONS}
    frame_digests = {
        f"frames/{clip}/{i}.png": frame["png_sha256"]
        for clip in sorted({item["clip"] for item in frozen["batches"][batch]})
        for i, frame in enumerate(frozen["clips"][clip]["frames"], start=1)
    }
    media_and_form = {"packet": packet, "frame_sha256": frame_digests,
                      "form_sha256": digest(canonical_bytes([CSS, BODY, SCRIPT, REVIEWER_PROFILE_NOTICE]))}
    return {**packet, "packet_sha256": digest(canonical_bytes(media_and_form))}


def validate_time(value):
    require(isinstance(value, str) and MOMENT.fullmatch(value), "Invalid UTC timestamp")
    return datetime.fromisoformat(value)


def validate_response(response, task, sealed_at):
    require(isinstance(response, dict)
            and response.keys() == {"item", "disposition", "value", "answered_at"},
            "Unexpected response fields")
    answered_at = validate_time(response["answered_at"])
    require(answered_at <= sealed_at, "A response is dated after its seal")
    disposition, value = response["disposition"], response["value"]
    if disposition == "answered":
        require(isinstance(value, str), "Missing response value")
        if task == "T1":
            require(len(value) <= 64 and NUMERIC.fullmatch(value), "Invalid distance in meters")
        else:
            require(value in CHOICES[task], "Invalid categorical response")
    else:
        require(isinstance(disposition, str) and disposition in DISPOSITIONS and value is None,
                "Unknown disposition or a disposition carrying a value")


def validate_lock(lock, expected, batch):
    fields = {"schema", "kind", "batch", "packet_sha256", "reviewer", "sealed_at", "responses", "sha256"}
    require(isinstance(lock, dict) and lock.keys() == fields, "Unexpected lock fields")
    require(type(lock["schema"]) is int and lock["schema"] == 1 and lock["kind"] == "lock"
            and lock["batch"] == batch and lock["packet_sha256"] == expected["packet_sha256"],
            "Lock belongs to a different packet or batch")
    reviewer = lock["reviewer"]
    require(isinstance(reviewer, dict) and reviewer.keys() == {"code", "prior_exposure"}
            and isinstance(reviewer["code"], str) and REVIEWER_CODE.fullmatch(reviewer["code"])
            and isinstance(reviewer["prior_exposure"], str) and reviewer["prior_exposure"] in EXPOSURE,
            "Missing or invalid reviewer code or prior exposure")
    sealed_at = validate_time(lock["sealed_at"])
    responses = lock["responses"]
    require(isinstance(responses, list) and len(responses) == len(expected["items"]),
            "A whole-sheet lock must contain every response")
    for response, wanted in zip(responses, expected["items"], strict=True):
        require(isinstance(response, dict) and response.get("item") == wanted["item"],
                "Response IDs must match the entire frozen queue in order")
        validate_response(response, wanted["task"], sealed_at)
    actual = digest(canonical_bytes({key: value for key, value in lock.items() if key != "sha256"}))
    require(lock["sha256"] == actual, "Lock digest mismatch")
    return {"batch": batch, "responses": len(responses), "reviewer": reviewer,
            "sealed_at": lock["sealed_at"], "packet_sha256": lock["packet_sha256"], "sha256": actual}


def verify_locks(receipt, paths):
    """Validate both complete locks before returning any receipt summary."""
    require(receipt["schema"] == 1 and receipt["batches"].keys() == BATCHES.keys(),
            "Invalid packet receipt")
    ids = set()
    packets = set()
    for batch, expected in receipt["batches"].items():
        fingerprint = expected["packet_sha256"]
        require(len(expected["items"]) == BATCH_SIZES[batch] and DIGEST.fullmatch(fingerprint)
                and fingerprint not in packets, "Incomplete or invalid registered packet")
        packets.add(fingerprint)
        for item in expected["items"]:
            require(ANONYMOUS.fullmatch(item["item"]) and item["item"] not in ids
                    and item["task"] in CHOICES, "Invalid or duplicate registered anonymous ID")
            ids.add(item["item"])
    return [validate_lock(read_json(paths[batch]), receipt["batches"][batch], batch)
            for batch in BATCHES]


CSS = """
:root {
  color-scheme: light;
  --ink: #172a31; --muted: #435e64; --paper: #faf8f2; --card: #ffffff;
  --border: #d9e2de; --accent: #146357; --dark: #103d37; --pale: #e5f3ed;
  --radius: 15px;
  font: 16px/1.5 system-ui, sans-serif; color: var(--ink); background: var(--paper);
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body { margin: 0; }
a { color: var(--accent); }
button, input, select { font: inherit; color: inherit; }
button, .button { border: 1px solid var(--border); border-radius: 9px; padding: .5rem .8rem;
  color: var(--dark); background: white; cursor: pointer; text-decoration: none; }
button:hover:not(:disabled), .button:hover { background: var(--pale); }
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible {
  outline: 3px solid #327c71; outline-offset: 3px; }
button:disabled { opacity: .58; cursor: default; }
.primary { background: var(--accent); color: white; border-color: var(--accent); }
.primary:hover:not(:disabled) { background: var(--dark); }
main, .bar > div { width: min(100% - 2rem, 1440px); margin-inline: auto; }
.bar { border-bottom: 1px solid var(--border); background: white; }
.bar > div { display: flex; justify-content: space-between; align-items: center; padding-block: .8rem; gap: .8rem; }
.brand { font-weight: 750; color: var(--dark); text-decoration: none; }
.bar-actions, .nav, .footer-actions { display: flex; align-items: center; gap: .55rem; flex-wrap: wrap; }
h1, h2, p { margin-top: 0; }
h1 { font-size: clamp(1.8rem, 4vw, 3rem); line-height: 1.1; letter-spacing: -.035em; margin-bottom: .45rem; }
h2 { font-size: 1.13rem; margin-bottom: .65rem; }
.intro { padding-top: 1.5rem; }
.intro p, .muted, summary { color: var(--muted); }
.intro p { margin-bottom: .75rem; }
.progress-line { display: flex; align-items: center; gap: .7rem; max-width: 42rem; }
progress { flex: 1; accent-color: var(--accent); min-width: 5rem; }
#progress-text { font-variant-numeric: tabular-nums; font-size: .9rem; font-weight: 650; }
#notice { margin: .6rem 0; min-height: 1.4em; }
#notice[data-error="yes"], .error { color: #972f28; }
details { margin: .5rem 0 1rem; }
details p { margin: .45rem 0; }
summary { cursor: pointer; }
.layout { display: grid; grid-template-columns: minmax(9rem, 12rem) minmax(0, 1fr); gap: 1rem; align-items: start; }
.panel { border: 1px solid var(--border); border-radius: var(--radius); background: var(--card); padding: 1rem; }
aside h2 { margin: 0 0 .5rem; }
#queue { list-style: none; display: grid; grid-template-columns: 1fr 1fr; gap: .25rem; padding: 0; margin: 0; }
#queue button { width: 100%; padding: .28rem .35rem; text-align: left; font-variant-numeric: tabular-nums; }
#queue button[aria-current="step"] { border-color: var(--accent); background: var(--pale); font-weight: 750; }
.item-head { display: flex; justify-content: space-between; align-items: start; gap: .5rem; }
#item-label { font-weight: 720; font-size: .88rem; color: var(--dark); text-transform: uppercase; }
#anon { font: .84rem ui-monospace, monospace; color: var(--muted); text-transform: none; font-weight: 400; }
#question { font-size: 1.32rem; font-weight: 670; max-width: 62ch; line-height: 1.35; margin: .65rem 0 .9rem; }
#frames { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .5rem; margin: .8rem 0 1rem; }
.frame { display: block; overflow: hidden; padding: 0; background: #edf4ef; text-align: left; }
.frame img { width: 100%; display: block; aspect-ratio: 684 / 384; object-fit: contain; background: #102420; }
.frame span { display: block; padding: .26rem .42rem; white-space: nowrap; font-size: .78rem; color: var(--dark); }
fieldset { min-width: 0; margin: .75rem 0 0; border: 0; padding: 0; }
legend { padding: 0; margin-bottom: .3rem; font-weight: 700; }
.choices { display: flex; gap: .4rem; flex-wrap: wrap; }
.choice { display: flex; align-items: center; gap: .35rem; border: 1px solid var(--border);
  border-radius: 8px; padding: .45rem .6rem; }
.choice:has(input:checked) { border-color: var(--accent); background: var(--pale); }
input[type="radio"] { accent-color: var(--accent); margin: 0; }
input[type="text"], select { display: block; width: min(100%, 20rem); background: white;
  border: 1px solid #8da19a; border-radius: 8px; padding: .4rem .55rem; }
#meters-wrap { margin-top: .55rem; display: block; }
#meters-help, #meters-error { font-size: .88rem; margin: .28rem 0 0; }
.lock-panel { margin-block: .8rem 1.6rem; }
.lock-grid { display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; margin: .65rem 0 .8rem; }
.lock-grid label { display: grid; align-content: start; gap: .25rem; }
#lock-summary { overflow-wrap: anywhere; }
dialog { max-width: min(96vw, 920px); width: 920px; border-radius: var(--radius);
  border: 1px solid var(--border); background: var(--card); }
dialog::backdrop { background: #0c211ee0; }
dialog img { width: 100%; max-height: 72vh; display: block; object-fit: contain; background: #102420; }
.dialog-head { display: flex; justify-content: space-between; align-items: center; gap: .6rem; margin-bottom: .55rem; }
.start { max-width: 55rem; margin: 2.6rem auto; }
.start-links { display: grid; grid-template-columns: 1fr 1fr; gap: .8rem; margin: 1.1rem 0; }
.start-links a { padding: 1rem; display: block; }
.start-links strong, .start-links span { display: block; }
.start-links strong { font-size: 1.22rem; margin-bottom: .18rem; }
@media (max-width: 890px) {
  #frames { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 660px) {
  .layout, .lock-grid { grid-template-columns: 1fr; }
  #queue { grid-template-columns: repeat(auto-fit, minmax(2.7rem, 1fr)); }
  main, .bar > div { width: calc(100% - 1rem); }
  .bar > div, .item-head { align-items: start; flex-direction: column; }
  h1 { font-size: 1.9rem; }
  .start-links { grid-template-columns: 1fr; }
}
"""


BODY = """
<header class="bar"><div>
  <a class="brand" href="index.html">Spatial QA review</a>
  <div class="bar-actions">
    <a class="button" id="other-batch" href="index.html">Other sheet</a>
    <button type="button" id="download-draft">Save draft file</button>
    <button type="button" id="choose-file">Open saved file</button>
    <input type="file" id="import-file" accept=".json,application/json" hidden>
  </div>
</div></header>
<main>
  <section class="intro">
    <h1 id="title">Review sheet</h1>
    <p>Use the sampled RGB frames to answer each original question independently.</p>
    <div class="progress-line"><progress id="progress" aria-label="Review progress" value="0"></progress>
      <span id="progress-text"></span></div>
    <p id="notice" role="status"></p>
    <details>
      <summary>How to record uncertain judgments</summary>
      <p><strong>Insufficient evidence</strong> means the sampled frames omit something needed.</p>
      <p><strong>No correct option</strong> means the visible evidence rules out the offered answers or the premise.</p>
      <p><strong>Unable to determine</strong> means you cannot make a confident judgment from what you can see.</p>
    </details>
  </section>
  <div class="layout">
    <aside class="panel"><h2>Questions</h2><ol id="queue"></ol></aside>
    <div>
      <article class="panel" aria-labelledby="question">
        <header class="item-head">
          <div id="item-label"><span id="position"></span> <span id="anon"></span></div>
          <nav class="nav" aria-label="Question navigation">
            <button type="button" id="previous">Previous</button>
            <button type="button" id="next">Next</button>
            <button type="button" id="next-unanswered">Next unanswered</button>
          </nav>
        </header>
        <h2 id="question" tabindex="-1"></h2>
        <div id="frames" aria-label="Eight sampled frames in chronological order"></div>
        <fieldset id="answer-field"><legend>Your judgment</legend>
          <div class="choices" id="answers"></div>
          <label id="meters-wrap" hidden>Distance in meters
            <input type="text" id="meters" autocomplete="off" inputmode="decimal" maxlength="64"
              aria-describedby="meters-help meters-error">
          </label>
          <p id="meters-help" class="muted" hidden>Enter a nonnegative decimal in meters. Use a period as the decimal point.</p>
          <p id="meters-error" class="error" hidden>Enter a valid distance to complete this judgment.</p>
        </fieldset>
      </article>
      <section class="panel lock-panel" aria-labelledby="lock-heading">
        <h2 id="lock-heading">Seal this sheet</h2>
        <p class="muted">Complete every question and both reviewer fields. Sealing ends editing and creates the file to return.</p>
        <div class="lock-grid">
          <label>Reviewer code
            <input type="text" id="reviewer-code" maxlength="32" autocomplete="off" placeholder="An anonymous code">
            <small class="muted">Use letters, digits, hyphens or underscores. Begin with a letter or digit.</small>
          </label>
          <label>Did you see any earlier answers or judgments for these questions?
            <select id="exposure">
              <option value="">Select a response</option><option value="no">No</option>
              <option value="unsure">Unsure</option><option value="yes">Yes</option>
            </select>
          </label>
        </div>
        <p id="lock-summary" hidden></p>
        <div class="footer-actions">
          <button type="button" class="primary" id="seal" disabled>Seal and save lock</button>
          <button type="button" id="save-lock" hidden>Download lock again</button>
        </div>
      </section>
    </div>
  </div>
</main>
<dialog id="viewer" aria-label="Enlarged sampled frame">
  <div class="dialog-head">
    <span id="viewer-time"></span>
    <div class="nav">
      <button type="button" id="frame-previous" aria-label="Previous frame">←</button>
      <button type="button" id="frame-next" aria-label="Next frame">→</button>
      <button type="button" id="close-viewer">Close</button>
    </div>
  </div>
  <img id="viewer-image" alt="">
</dialog>
<noscript><p>Enable JavaScript in a current desktop browser to use this offline review.</p></noscript>
"""


SCRIPT = r"""
"use strict";
const data = JSON.parse(document.getElementById("packet").textContent);
const ids = new Map(data.items.map((item) => [item.item, item]));
const decimal = /^[0-9]+(?:\.[0-9]+)?$/;
const code = /^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$/;
const moment = /^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$/;
const storageKey = "spatial-qa-review/" + data.packet_sha256;
const el = (id) => document.getElementById(id);
const batchName = data.batch === "representatives" ? "Representative review" : "Additional review";
const nextSheet = data.batch === "representatives" ? "additional" : "representatives";
el("title").textContent = batchName;
el("other-batch").href = nextSheet + ".html";
el("other-batch").textContent = data.batch === "representatives" ? "Additional sheet" : "Representative sheet";

let position = 0;
let responses = new Map();
let lock = null;
let sealing = false;
let framePosition = 0;

function note(text, error = false) {
  el("notice").textContent = text;
  el("notice").dataset.error = error ? "yes" : "no";
}
function requireState(condition, message) {
  if (!condition) throw new Error(message);
}
function fields(object, names) {
  const required = names.split(",");
  return object !== null && typeof object === "object" && !Array.isArray(object)
    && Object.keys(object).length === required.length
    && required.every((key) => Object.hasOwn(object, key));
}
function canonical(object) {
  if (Array.isArray(object)) return "[" + object.map(canonical).join(",") + "]";
  if (object !== null && typeof object === "object") {
    return "{" + Object.keys(object).sort().map((key) => JSON.stringify(key) + ":" + canonical(object[key])).join(",") + "}";
  }
  return JSON.stringify(object);
}
async function fingerprint(object) {
  requireState(typeof globalThis.crypto?.subtle?.digest === "function",
    "This browser could not seal the sheet. Open the extracted pages in a current desktop browser.");
  const bytes = await globalThis.crypto.subtle.digest("SHA-256", new TextEncoder().encode(canonical(object)));
  return Array.from(new Uint8Array(bytes), (value) => value.toString(16).padStart(2, "0")).join("");
}
function validMoment(value) {
  if (typeof value !== "string" || !moment.test(value)) return false;
  const instant = new Date(value);
  return Number.isFinite(instant.getTime()) && instant.toISOString() === value;
}
function validDecimal(value) {
  return typeof value === "string" && value.length <= 64 && decimal.test(value)
    && !/[\r\n]/.test(value);
}
function validReviewer(reviewer, final) {
  return fields(reviewer, "code,prior_exposure") && typeof reviewer.code === "string"
    && (final ? (code.test(reviewer.code) && !/[\r\n]/.test(reviewer.code)) : reviewer.code.length <= 32)
    && (["no", "unsure", "yes", ...(final ? [] : [""])]).includes(reviewer.prior_exposure);
}
function validResponse(response) {
  if (!fields(response, "answered_at,disposition,item,value") || !ids.has(response.item)
      || !validMoment(response.answered_at)) return false;
  const task = ids.get(response.item).task;
  if (response.disposition === "answered") {
    return task === "T1" ? validDecimal(response.value) : data.choices[task].includes(response.value);
  }
  return Object.hasOwn(data.dispositions, response.disposition) && response.value === null;
}
function reviewer() {
  return {code: el("reviewer-code").value, prior_exposure: el("exposure").value};
}
function answeredRows() {
  return data.items.map((item) => responses.get(item.item)).filter(Boolean);
}
function draft() {
  return {schema: 1, kind: "draft", batch: data.batch, packet_sha256: data.packet_sha256,
    reviewer: reviewer(), position, responses: answeredRows()};
}
function storeLocal() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(lock ?? draft()));
    return true;
  } catch (error) {
    return false;
  }
}
async function validateFile(object) {
  requireState(object?.schema === 1 && object.batch === data.batch && object.packet_sha256 === data.packet_sha256,
    "This file belongs to a different review sheet or version.");
  const final = object.kind === "lock";
  const names = final ? "batch,kind,packet_sha256,responses,reviewer,schema,sealed_at,sha256"
    : "batch,kind,packet_sha256,position,responses,reviewer,schema";
  requireState(fields(object, names) && (final || object.kind === "draft")
    && validReviewer(object.reviewer, final) && Array.isArray(object.responses), "Invalid review file fields.");
  requireState(object.responses.every(validResponse)
    && new Set(object.responses.map((row) => row.item)).size === object.responses.length,
    "The review file has an invalid or repeated judgment.");
  if (final) {
    requireState(validMoment(object.sealed_at) && object.responses.length === data.items.length
      && object.responses.every((row, index) => row.item === data.items[index].item && row.answered_at <= object.sealed_at),
      "The lock must contain every judgment in the frozen order.");
    const {sha256, ...payload} = object;
    requireState(await fingerprint(payload) === sha256, "The lock digest does not match its contents.");
  } else {
    requireState(Number.isInteger(object.position) && object.position >= 0 && object.position < data.items.length,
      "The draft has an invalid question position.");
  }
}
function restore(object) {
  lock = object.kind === "lock" ? object : null;
  position = object.position ?? 0;
  responses = new Map(object.responses.map((row) => [row.item, row]));
  el("reviewer-code").value = object.reviewer.code;
  el("exposure").value = object.reviewer.prior_exposure;
  render();
}
function download(object) {
  const blob = new Blob([JSON.stringify(object, null, 2) + "\n"], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "course02-" + data.batch + "-" + object.kind + ".json";
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function updateStatus() {
  const complete = responses.size;
  el("progress").max = data.items.length;
  el("progress").value = complete;
  el("progress-text").textContent = complete + " / " + data.items.length + " complete";
  el("previous").disabled = position === 0;
  el("next").disabled = position + 1 === data.items.length;
  el("next-unanswered").disabled = complete === data.items.length;
  el("seal").disabled = lock !== null || sealing || complete !== data.items.length || !validReviewer(reviewer(), true);
  el("seal").hidden = lock !== null;
  el("download-draft").disabled = lock !== null || sealing;
  el("choose-file").disabled = lock !== null || sealing;
  el("reviewer-code").disabled = lock !== null || sealing;
  el("exposure").disabled = lock !== null || sealing;
  el("answer-field").disabled = lock !== null || sealing;
  el("save-lock").hidden = lock === null;
  el("lock-summary").hidden = lock === null;
  if (lock) {
    el("lock-summary").textContent = "Sealed " + lock.sealed_at + " · SHA-256 " + lock.sha256;
  }
  for (const [index, entry] of data.items.entries()) {
    const button = el("queue").children[index].firstChild;
    const done = responses.has(entry.item);
    button.textContent = (index + 1) + (done ? " ✓" : "");
    button.setAttribute("aria-label", "Question " + (index + 1) + (done ? ", complete" : ", incomplete"));
    if (index === position) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  }
}
function addChoice(disposition, value, name, selected) {
  const label = document.createElement("label");
  label.className = "choice";
  const radio = document.createElement("input");
  radio.type = "radio";
  radio.name = "judgment";
  radio.dataset.disposition = disposition;
  radio.value = value;
  radio.checked = selected?.disposition === disposition && (disposition !== "answered"
    || value === "numeric" || value === selected.value);
  label.append(radio, document.createTextNode(name));
  el("answers").append(label);
}
function render() {
  const item = data.items[position];
  const selected = responses.get(item.item);
  el("position").textContent = "Question " + (position + 1) + " · " + item.task;
  el("anon").textContent = item.item;
  el("question").textContent = item.question;
  el("frames").replaceChildren();
  for (const [index, frame] of item.frames.entries()) {
    const button = document.createElement("button");
    button.className = "frame";
    button.type = "button";
    button.setAttribute("aria-label", "Enlarge frame " + (index + 1) + " at " + frame.seconds + " seconds");
    const image = document.createElement("img");
    image.src = frame.image;
    image.alt = "";
    const caption = document.createElement("span");
    caption.textContent = frame.seconds + " s";
    button.append(image, caption);
    button.addEventListener("click", () => {
      framePosition = index;
      showFrame();
      el("viewer").showModal();
    });
    el("frames").append(button);
  }
  el("answers").replaceChildren();
  if (item.task === "T1") addChoice("answered", "numeric", "Provide a distance", selected);
  else for (const value of data.choices[item.task]) addChoice("answered", value, value, selected);
  for (const [value, label] of Object.entries(data.dispositions)) addChoice(value, "", label, selected);
  el("meters").value = item.task === "T1" && selected?.disposition === "answered" ? selected.value : "";
  const showNumeric = item.task === "T1" && selected?.disposition === "answered";
  el("meters-wrap").hidden = el("meters-help").hidden = !showNumeric;
  el("meters-error").hidden = true;
  updateStatus();
}
function move(index) {
  if (index < 0 || index >= data.items.length || index === position) return;
  position = index;
  render();
  if (!lock) storeLocal();
  el("question").focus({preventScroll: true});
}
function showFrame() {
  const frame = data.items[position].frames[framePosition];
  el("viewer-image").src = frame.image;
  el("viewer-image").alt = "Sampled frame " + (framePosition + 1);
  el("viewer-time").textContent = "Frame " + (framePosition + 1) + " · " + frame.seconds + " s";
  el("frame-previous").disabled = framePosition === 0;
  el("frame-next").disabled = framePosition === data.items[position].frames.length - 1;
}
function capture() {
  if (lock || sealing) return;
  const item = data.items[position];
  const control = el("answers").querySelector("input:checked");
  if (!control) return;
  const disposition = control.dataset.disposition;
  const numeric = item.task === "T1" && disposition === "answered";
  el("meters-wrap").hidden = el("meters-help").hidden = !numeric;
  const value = disposition === "answered" ? (numeric ? el("meters").value : control.value) : null;
  const response = {item: item.item, disposition, value, answered_at: new Date().toISOString()};
  if (validResponse(response)) {
    const former = responses.get(item.item);
    if (former?.disposition !== disposition || former.value !== value) responses.set(item.item, response);
    el("meters-error").hidden = true;
  } else {
    responses.delete(item.item);
    el("meters-error").hidden = !numeric || value === "";
  }
  updateStatus();
  if (!storeLocal()) note("Local autosave is unavailable. Use Save draft file to keep your work.");
}
for (const [index, item] of data.items.entries()) {
  const li = document.createElement("li");
  const button = document.createElement("button");
  button.type = "button";
  button.addEventListener("click", () => move(index));
  li.append(button);
  el("queue").append(li);
}
el("answers").addEventListener("change", (event) => {
  capture();
  if (event.target.value === "numeric") el("meters").focus();
});
el("meters").addEventListener("input", capture);
el("previous").addEventListener("click", () => move(position - 1));
el("next").addEventListener("click", () => move(position + 1));
el("next-unanswered").addEventListener("click", () => {
  for (let offset = 1; offset <= data.items.length; offset += 1) {
    const index = (position + offset) % data.items.length;
    if (!responses.has(data.items[index].item)) {
      move(index);
      break;
    }
  }
});
el("frame-previous").addEventListener("click", () => { framePosition -= 1; showFrame(); });
el("frame-next").addEventListener("click", () => { framePosition += 1; showFrame(); });
el("close-viewer").addEventListener("click", () => el("viewer").close());
el("viewer").addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft") { event.preventDefault(); el("frame-previous").click(); }
  if (event.key === "ArrowRight") { event.preventDefault(); el("frame-next").click(); }
});
for (const id of ["reviewer-code", "exposure"]) {
  el(id).addEventListener("input", () => {
    updateStatus();
    if (!storeLocal()) note("Local autosave is unavailable. Use Save draft file to keep your work.");
  });
}
el("download-draft").addEventListener("click", () => {
  download(draft());
  note("Draft file downloaded. Use Open saved file to resume from a portable copy.");
});
el("choose-file").addEventListener("click", () => el("import-file").click());
el("import-file").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file || lock || sealing) return;
  try {
    requireState(file.size <= 1024 * 1024, "This is not a review file of the expected size.");
    const object = JSON.parse(await file.text());
    await validateFile(object);
    if (responses.size && !confirm("Replace this sheet's current draft with the saved file?")) return;
    restore(object);
    storeLocal();
    note(object.kind === "lock" ? "Sealed review opened." : "Saved draft restored.");
  } catch (error) {
    note(error.message, true);
  }
});
el("seal").addEventListener("click", async () => {
  if (el("seal").disabled || !confirm("Seal this complete sheet? Its judgments will become read-only.")) return;
  sealing = true;
  updateStatus();
  try {
    const sealedAt = new Date().toISOString();
    const payload = {schema: 1, kind: "lock", batch: data.batch, packet_sha256: data.packet_sha256,
      reviewer: reviewer(), sealed_at: sealedAt, responses: answeredRows()};
    requireState(payload.responses.every((row) => row.answered_at <= sealedAt),
      "The local clock is earlier than a judgment timestamp. Check the clock before sealing.");
    const sha256 = await fingerprint(payload);
    lock = {...payload, sha256};
    storeLocal();
    download(lock);
    note("Sheet sealed. Keep the lock file to return with the other completed sheet.");
  } catch (error) {
    note(error.message, true);
  } finally {
    sealing = false;
    updateStatus();
  }
});
el("save-lock").addEventListener("click", () => download(lock));

async function init() {
  render();
  let saved = null;
  try {
    saved = localStorage.getItem(storageKey);
  } catch (error) {
    note("Local autosave is unavailable. Use Save draft file to keep your work.");
  }
  if (saved) {
    try {
      const object = JSON.parse(saved);
      await validateFile(object);
      restore(object);
      note(object.kind === "lock" ? "This sheet is sealed. Download its lock below." : "Local draft restored.");
    } catch (error) {
      note("The browser copy could not be restored. Open a saved file if you have one.", true);
    }
  } else if (el("notice").textContent === "") {
    note("Drafts are saved in this browser profile. Save a draft file for a portable copy.");
  }
}
init();
"""


def csp_hash(content):
    return "'sha256-" + b64encode(sha256(content.encode("utf-8")).digest()).decode("ascii") + "'"


def html_document(title, body, before_body="", script=""):
    script_source = csp_hash(script) if script else "'none'"
    policy = ("default-src 'none'; img-src 'self' file:; connect-src 'none'; "
              "form-action 'none'; base-uri 'none'; object-src 'none'; "
              f"style-src {csp_hash(CSS)}; script-src {script_source}")
    scripts = f"{before_body}<script>{script}</script>" if script else ""
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n'
            f'<title>{html.escape(title)} | Spatial QA</title><style>{CSS}</style></head>\n'
            f'<body>{body}{scripts}</body></html>\n')


def review_page(packet):
    embedded = canonical_bytes(packet).decode("utf-8").replace("<", r"\u003c")
    data = f'<script id="packet" type="application/json">{embedded}</script>'
    return html_document(BATCHES[packet["batch"]], BODY, data, SCRIPT)


def home_page(packets):
    links = "\n".join(
        f'<a class="button" href="{batch}.html"><strong>{BATCHES[batch]}</strong>'
        f'<span>{len(packet["items"])} questions</span></a>'
        for batch, packet in packets.items()
    )
    return html_document("Spatial QA review", f"""
<header class="bar"><div><span class="brand">Spatial QA review</span></div></header>
<main><section class="start panel">
  <h1>Offline spatial QA review</h1>
  <p>Complete and seal both sheets. Each sheet saves its own draft and produces a separate lock file.</p>
  <p>{html.escape(REVIEWER_PROFILE_NOTICE)}</p>
  <div class="start-links">{links}</div>
  <ol>
    <li>Extract the entire ZIP into one folder and open <strong>index.html</strong> in your browser.</li>
    <li>Inspect each question's eight sampled frames. Select a judgment for each item.</li>
    <li>Save a draft file before moving to another browser or device. Open that file from its own sheet to resume.</li>
    <li>Enter an anonymous reviewer code, report any prior answer exposure and seal each completed sheet.</li>
  </ol>
  <p>Return the two downloaded lock files. Keep copies of both files until receipt is confirmed.</p>
</section></main>
""")


def build_package(frozen, previous, output):
    packets = {batch: public_packet(frozen, batch) for batch in BATCHES}
    packet_items = [item["item"] for packet in packets.values() for item in packet["items"]]
    require(all(len(packet["items"]) == BATCH_SIZES[batch] for batch, packet in packets.items())
            and all(ANONYMOUS.fullmatch(item) for item in packet_items)
            and len(set(packet_items)) == sum(BATCH_SIZES.values()), "Invalid frozen batch sizes or anonymous IDs")
    members = {"index.html": home_page(packets).encode("utf-8")}
    for batch, packet in packets.items():
        members[f"{batch}.html"] = review_page(packet).encode("utf-8")
    for clip, entry in frozen["clips"].items():
        require(ANONYMOUS.fullmatch(clip) and [frame["index"] for frame in entry["frames"]] == list(INDICES),
                "Invalid frozen frame sequence")
        for i, frame in enumerate(entry["frames"], start=1):
            blob = image_path(previous, entry["ordinal"], frame["index"]).read_bytes()
            require(digest(blob) == frame["png_sha256"], "A frozen PNG changed before packaging")
            members[f"frames/{clip}/{i}.png"] = blob
    references = {frame["image"] for packet in packets.values() for item in packet["items"] for frame in item["frames"]}
    require(references == set(members) - {"index.html", *(f"{batch}.html" for batch in BATCHES)},
            "PNG inventory differs from public frame references")
    with ZipFile(output, "x") as package:
        for name, blob in members.items():
            member = ZipInfo(name)
            member.compress_type = ZIP_STORED if name.endswith(".png") else ZIP_DEFLATED
            member.external_attr = 0o600 << 16
            package.writestr(member, blob)
    with ZipFile(output) as package:
        require(len(package.namelist()) == len(members) and set(package.namelist()) == set(members)
                and all(package.read(name) == blob for name, blob in members.items()),
                "Written packet differs from the reviewed inventory")
    return {
        "schema": 1, "archive_sha256": file_digest(output),
        "batches": {
            batch: {"packet_sha256": packet["packet_sha256"],
                    "items": [{"item": item["item"], "task": item["task"]} for item in packet["items"]]}
            for batch, packet in packets.items()
        },
    }


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze = subparsers.add_parser("freeze", help="Freeze timings and anonymous queues from the prior run.")
    freeze.add_argument("--canonical", type=Path, required=True)
    freeze.add_argument("--previous", type=Path, required=True)
    freeze.add_argument("--selection", type=Path, required=True)
    freeze.add_argument("--sight-order", type=Path, required=True)
    build = subparsers.add_parser("build", help="Build the private offline ZIP and register both versions.")
    build.add_argument("--selection", type=Path, required=True)
    build.add_argument("--previous", type=Path, required=True)
    build.add_argument("--zip", type=Path, required=True)
    build.add_argument("--receipt", type=Path, required=True)
    verify = subparsers.add_parser("verify-locks", help="Verify both locks against the registered packet versions.")
    verify.add_argument("--receipt", type=Path, required=True)
    verify.add_argument("--receipt-sha256", required=True, help="Receipt SHA-256 recorded at packet registration.")
    for batch in BATCHES:
        verify.add_argument("--" + batch, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            require(args.selection != args.sight_order and not (args.selection.exists() or args.sight_order.exists()),
                    "Freeze outputs must be new and separate files")
            frozen = freeze_selection(args.canonical, args.previous)
            write_new_json(args.selection, frozen)
            write_new_json(args.sight_order, additional_sight_order(frozen))
            result = frozen["counts"]
        elif args.command == "build":
            require(args.zip != args.receipt and not (args.zip.exists() or args.receipt.exists()),
                    "Build outputs must be new and separate files")
            receipt = build_package(read_json(args.selection), args.previous, args.zip)
            write_new_json(args.receipt, receipt)
            result = {"archive_sha256": receipt["archive_sha256"], "receipt_sha256": file_digest(args.receipt),
                      "packets": {batch: entry["packet_sha256"] for batch, entry in receipt["batches"].items()}}
        else:
            receipt_bytes = args.receipt.read_bytes()
            require(DIGEST.fullmatch(args.receipt_sha256) and digest(receipt_bytes) == args.receipt_sha256,
                    "Private receipt differs from its preregistered SHA-256")
            receipt = json.loads(receipt_bytes, object_pairs_hook=unique_keys)
            results = verify_locks(receipt, {batch: getattr(args, batch) for batch in BATCHES})
            result = {"verified": results,
                      "same_reported_reviewer_code": results[0]["reviewer"]["code"] == results[1]["reviewer"]["code"],
                      "prior_exposure_is_self_reported": True}
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
