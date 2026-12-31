"""Prepare matched panels and merge locked proposals from admitted course caches.

Callers authenticate source eligibility and the stock run before using this module.
No final support judgment, training label edit or perception launch occurs here.
"""

from collections import Counter
from fractions import Fraction

import av
import numpy as np
from course_r15_reference import checked_tree, digest, require
from course_r16_additive import EVAL, additions, decide, enumerate_rows, prompt
from course_r16_counts import bundle, canonical
from course_r16_vlm import read_json, write_json
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps
from spatial_pipeline.qa.source import load_clip, load_mask


def decode(path, wanted, clock=(450, 1280, 720)):
    """Use presentation order and verify all timestamps, including unused frames."""
    n, w, h = clock
    require(wanted <= set(range(n)), "Frame outside clip")
    result = {}
    with av.open(str(path)) as stream:
        video = stream.streams.video[0]
        video.thread_count = 2
        require(
            (video.frames, video.width, video.height) == clock
            and video.average_rate == 15
            and video.time_base == Fraction(1, 15360)
            and video.duration == n * 1024,
            "Unexpected video grid",
        )
        count = 0
        for i, frame in enumerate(stream.decode(video)):
            require(
                not frame.is_corrupt
                and frame.pts is not None
                and (frame.width, frame.height) == (w, h),
                "Corrupt source frame",
            )
            if i == 0:
                first = frame.pts
            require(frame.pts - first == 1024 * i, "Wrong presentation time")
            if i in wanted:
                result[i] = frame.to_image().convert("RGB")
            count += 1
    require(count == n and set(result) == wanted, "Incomplete decode")
    return result


def tile(rgb, mask):
    require(mask.shape == (rgb.height, rgb.width) and mask.any(), "Invalid mask")
    region = Image.fromarray(mask.astype(np.uint8) * 255)
    x, y, r, b = region.getbbox()
    border = max(6, round(max(r - x, b - y) * 0.32))
    bounds = (
        max(0, x - border),
        max(0, y - border),
        min(rgb.width, r + border),
        min(rgb.height, b + border),
    )
    crop = rgb.crop(bounds)
    local = region.crop(bounds)
    thick = 2 * max(1, round(max(crop.size) / 120)) + 1
    outline = ImageChops.subtract(local.filter(ImageFilter.MaxFilter(thick)), local)
    crop.paste((255, 0, 255), mask=outline)
    return ImageOps.pad(crop, (168, 136), color=(28, 28, 28))


def panels(root, tree, tracking, group, folder, *, clock=(450, 1280, 720)):
    """Return complete group images. Never remove a candidate or a scheduled view."""
    require(not group["blocked"] and None not in group["fixed"], "Blocked group")
    items = [
        (k, c["track"], t) for k, c in group["candidates"].items() for t in c["times"]
    ]
    # 129 or more fixed cells plus both context panels exceed even the coarser
    # 32-pixel processor grid. Exclude the complete group before allocating it.
    if len(items) > 128:
        return None
    require(items and len(items) == len(set(items)), "Missing or duplicated views")
    locations = {}
    for track in tracking["tracks"]:
        for obs in track["observations"]:
            key = (track["object_id"], obs["frame_id"])
            require(key not in locations, "Duplicate observation")
            locations[key] = obs["mask_path"]
    need = {group["anchor"], *group["fixed"], *(t for _, _, t in items)}
    frames = decode(root / "video.mp4", need, clock)
    scene = frames[group["anchor"]].resize((896, 504))
    context = Image.new("RGB", (684, len(group["fixed"]) * 384))
    for i, t in enumerate(group["fixed"]):
        require(t in EVAL, "Non-evaluation image")
        context.paste(frames[t].resize((684, 384)), (0, 384 * i))
    cols = min(6, len(items))
    sheet = Image.new(
        "RGB", (cols * 168, 160 * ((len(items) + cols - 1) // cols)), (20, 20, 20)
    )
    draw = ImageDraw.Draw(sheet)
    for i, (alias, oid, t) in enumerate(items):
        rel = locations[oid, t]
        require(
            rel in tree
            and (root / rel).resolve().is_relative_to(root)
            and digest(root / rel) == tree[rel],
            "Unverified mask",
        )
        masked = tile(frames[t], load_mask(root / rel))
        x, y = (i % cols) * 168, (i // cols) * 160
        draw.text(
            (x + 4, y + 2),
            f"{alias}  frame {t}",
            font=ImageFont.load_default(size=16),
            fill="white",
        )
        sheet.paste(masked, (x, y + 24))
    paths = []
    folder.mkdir(mode=0o700)
    for i, im in enumerate([scene, context, sheet], 1):
        file = folder / f"panel{i}.png"
        with file.open("xb") as out:
            im.save(out, format="PNG")
        paths.append(str(file))
    return paths


def prepare(entries, out, *, clock=(450, 1280, 720)):
    """Use the stock, single-clip selected rows for an exact replay check."""
    entries = list(entries)
    slots = [e["slot"] for e in entries]
    require(
        slots
        and slots == sorted(set(slots))
        and all(type(s) is int and 1 <= s <= 6 for s in slots),
        "Slot order",
    )
    require(out.is_absolute() and out.resolve() == out, "Indirect output")
    out.mkdir(mode=0o700)
    cases, requests, seen = [], [], set()
    for e in entries:
        root = checked_tree(e["root"], e["tree"])
        clip = load_clip(root / "metadata.json", root / "video.mp4")
        require(clip.video_digest not in seen, "Repeated source")
        seen.add(clip.video_digest)
        trace = read_json(root / "tracking.json")
        case, selected = enumerate_rows(clip, trace)
        require(canonical(selected) == canonical(e["selected"]), "Teacher replay drift")
        by_task = Counter(row["task"] for row in case["baseline"])
        require(
            {k: v for k, v in e["valid"].items() if v} == dict(by_task),
            "Teacher valid count drift",
        )
        slot = e["slot"]
        ident = f"G{slot:02}"
        case.update(
            slot=slot, id=ident, source=f"videos/{clip.video_digest}.mp4", request=False
        )
        g = case["group"]
        if g and not g["blocked"]:
            images = panels(root, e["tree"], trace, g, out / ident, clock=clock)
            if images is None:
                g["blocked"].append("panel_overflow")
            else:
                requests.append(dict(id=ident, images=images, prompt=prompt(g)))
                case["request"] = True
        checked_tree(root, e["tree"])
        cases.append(case)
    write_json(out / "cases.json", cases)
    write_json(out / "requests.json", requests)
    with (out / "freeze.sha256").open("x") as lock:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.name != "freeze.sha256":
                lock.write(f"{digest(p)}  {p}\n")
    return cases, requests


def _proposals(cases, common_ids, verified, *, cap=2000):
    """Consume only responses returned by the paired verifier or an empty lock."""
    eligible = [c["id"] for c in cases if c["request"]]
    require(
        common_ids == [ident for ident in eligible if ident in common_ids]
        and len(common_ids) <= 6,
        "Unregistered or reordered group",
    )
    require(
        set(verified) == {"7b", "8b"}
        and all([v["id"] for v in rows] == common_ids for rows in verified.values()),
        "Unpaired model output",
    )
    inputs, log = [], []
    for case in cases:
        group, ident = case["group"], case["id"]
        entry = dict(slot=case["slot"], baseline=case["baseline"])
        for arm, family in (("M1", "7b"), ("M2", "8b")):
            if ident in common_ids:
                require(group and not group["blocked"], "Unadmitted group")
                result = verified[family][common_ids.index(ident)]
                outcome = decide(
                    group, result["text"], truncated=result["finish"] != "stop"
                )
                rows = additions(group, outcome)
            else:
                why = (
                    "no_opportunity"
                    if not group
                    else group["blocked"][0]
                    if group["blocked"]
                    else "paired_overflow"
                )
                outcome, rows = dict(proposal=None, reason=why), []
            log.append(dict(slot=case["slot"], arm=arm, rows=len(rows), **outcome))
            entry[arm] = rows
        inputs.append(entry)
    return bundle(inputs, cap=cap), log


def authorized_groups(materials, locked, pins, smoke_models, *, system=""):
    """Bind the frozen case map and both processor ledgers before either real call."""
    from course_r16_match import (
        MODEL_FIELDS,
        file_sha,
        parse_receipt,
        safe_path,
        verify_lock,
    )
    from course_r16_vlm import digest as byte_digest

    materials = safe_path(materials)
    locked = safe_path(locked)
    first, second = materials / "freeze.sha256", locked / "request.sha256"
    require(pins == (file_sha(first), file_sha(second)), "External pins do not match")
    roster = parse_receipt(first)
    expected = {
        str(f): file_sha(f) for f in materials.rglob("*") if f.is_file() and f != first
    }
    require(
        roster == expected
        and {str(materials / n) for n in ("cases.json", "requests.json")}
        <= roster.keys(),
        "Material drift",
    )
    paired = verify_lock(locked)
    cases = read_json(materials / "cases.json")
    require(
        paired["original_requests"] == str(materials / "requests.json")
        and [g["id"] for g in paired["groups"]]
        == [c["id"] for c in cases if c["request"]],
        "Wrong study",
    )
    for family in ("7b", "8b"):
        require(
            paired["models"][family]
            == {k: smoke_models[family][k] for k in MODEL_FIELDS},
            "Wrong smoke backend",
        )
        for group in paired["groups"]:
            require(
                group["preflight"][family]["system_sha256"]
                == byte_digest(system.encode()),
                "System drift",
            )
    return cases, [g["id"] for g in paired["groups"] if g["included"]]


def locked_proposals(
    materials, locked, pins, smoke_models, inference=None, *, system=""
):
    """Only an authenticated, empty common list can skip the paired model returns."""
    from course_r16_match import verify

    cases, common = authorized_groups(
        materials, locked, pins, smoke_models, system=system
    )
    if common:
        require(
            inference is not None and len(inference) == 2, "Two completed arms required"
        )
        replies = verify(locked, *inference)
    else:
        require(inference is None, "Unexpected inference")
        replies = {"7b": [], "8b": []}
    require(
        (cases, common)
        == authorized_groups(materials, locked, pins, smoke_models, system=system),
        "Pair drift",
    )
    return _proposals(cases, common, replies)
