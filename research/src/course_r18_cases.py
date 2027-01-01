"""Build real r18 B1 model comparisons from development caches."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
from time import monotonic

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Keep the two read-only JSON and path validators local to this publication.
def strict(data, fields=None):
    """Reject ambiguous JSON, discarding nonstructural fields at the parser boundary."""

    def keep(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Repeated JSON key")
        if fields is not None:
            return {k: v for k, v in pairs if k in fields}
        return values

    def invalid(_):
        raise ValueError("Non-finite number")

    return json.loads(data, object_pairs_hook=keep, parse_constant=invalid)


def safe(root, key, *, directory=False):
    """Accept only canonical relative paths without a link in any component."""
    if (
        not isinstance(key, str)
        or not key
        or "\\" in key
        or "\x00" in key
        or any(x in ("", ".", "..") for x in key.split("/"))
        or not root.is_absolute()
        or root.resolve(strict=True) != root
    ):
        raise OSError("Unsafe location")
    path = root / key
    if path.resolve(strict=True) != path or not (
        path.is_dir() if directory else path.is_file()
    ):
        raise OSError("Untrusted asset path")
    return path


SEED = 18
VIEW = (768, 432)
NATIVE = (1280, 720)
TASKS = (
    "category",
    "physical_entity",
    "within_frame",
    "cross_frame",
    "appearance",
)
OPTIONS = (
    "PERSON, VEHICLE, BICYCLE, BOAT, ANIMAL, BUILDING, TREE_OR_PLANT, "
    "SIGN, STREET_FIXTURE, SCULPTURE, OTHER, UNKNOWN"
)
CATEGORY_WORDS = (
    ("PERSON", r"people|person|persons|man|woman|men|women|boy|girl|pedestrian|rider"),
    ("BOAT", r"boat|boats|ship|vessel|ferry"),
    ("BICYCLE", r"bicycle|bicycles|bike|bikes|cycle"),
    ("VEHICLE", r"car|cars|taxi|van|truck|suv|bus|motorcycle|scooter|motorbike|vehicle"),
    ("ANIMAL", r"dog|animal|cat|bird|horse"),
    ("BUILDING", r"building|shop|house|facade|store|temple"),
    ("TREE_OR_PLANT", r"tree|flower|bush|plant|palm"),
    ("SIGN", r"sign|billboard|banner|poster"),
    ("STREET_FIXTURE", r"lamp|bench|post|bin|pole|bollard|barrier"),
    ("SCULPTURE", r"statue|sculpture|monument"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked(root, key, expected):
    path = safe(root, key)
    require(digest(path) == expected, "Source digest mismatch")
    return path


def load(path):
    return strict(path.read_bytes())


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=True, allow_nan=False, indent=2)
        stream.write("\n")
    path.chmod(0o400)


def order_key(*items):
    return sha256(repr((SEED, *items)).encode("ascii")).hexdigest()


def receipt(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        checksum, filename = line.split("  ", 1)
        require(len(checksum) == 64 and filename not in entries, "Ambiguous receipt")
        entries[filename] = checksum
    return entries


def read_pinned(receipts, target):
    expected = {entry[str(target)] for entry in receipts if str(target) in entry}
    require(len(expected) == 1 and digest(target) in expected, "Unpinned source record")
    return load(target)


@dataclass(frozen=True)
class Source:
    name: str
    root: Path
    tree: dict
    proof: Path
    p6: frozenset = frozenset()
    r14_source_lock: Path | None = None


def sources(runs):
    development = runs / "20261230-course-04-r14-01"
    historical = runs / "20261228-course-02"
    old = runs / "20261231-course-04-r16-02"
    source_lock = safe(development, "locks/source.json")
    r14 = load(checked(development, "work/source.json", load(source_lock)["hashes"]["work/source.json"]))
    root = Path(r14["root"])
    require(root.parent == historical / "course-output/clips", "Unexpected r14 source")
    order = load(safe(historical, "freeze.json"))["order"]
    matched = [row for row in order if row["clip_dir"] == root.name]
    require(len(matched) == 1 and len(order) == 20, "Missing 02A source ordering")
    marker = load(safe(historical, "rounds/20/approved.json"))
    proof = checked(historical, marker["attempt"] + "/verified.json", marker["verified"])
    trees = load(proof)["trees"]
    require(len(trees) == 20, "Unexpected 02A cache proof")
    tree = trees[matched[0]["ordinal"] - 1]
    require(tree["video.mp4"] == matched[0]["sha256"], "Misbound r14 video")
    p6 = {
        c["track"] for c in r14["candidates"].values() if c["group"] == "P6"
    }
    require(len(p6) == 11, "Unexpected P6 structural roster")
    yield Source("r14", root, tree, proof, frozenset(p6), source_lock)

    schedule_path = safe(old, "stock/schedule.json")
    plan = read_pinned([receipt(safe(old, "locks/roster.sha256"))], schedule_path)
    require(len(plan["positions"]) == 6, "Unexpected method roster")
    for slot in range(1, 6):
        folder = old / f"stock/slot-{slot:02d}"
        records = [
            receipt(safe(old, f"stock/slot-{slot:02d}-outer.sha256")),
            receipt(safe(folder, "accepted.sha256")),
        ]
        accepted = read_pinned(records, safe(folder, "accepted.json"))
        require(accepted["scope"] == "method" and accepted["slot"] == slot,
                "Wrong method attendance")
        proof = Path(accepted["attempt"]) / "verified.json"
        require(proof.parent.parent == folder / "rounds/1", "Wrong method proof")
        trees = read_pinned(records, proof)["trees"]
        require(len(trees) == 1, "Not a one-clip receipt")
        tree = trees[0]
        root = Path(accepted["clip"])
        require(
            root.parent == folder / "course-output/clips"
            and tree["video.mp4"] == plan["positions"][slot - 1]["sha256"],
            "Wrong method cache",
        )
        yield Source(f"method-{slot:02d}", root, tree, proof)


def candidate_category(concept):
    """Use the cached concept solely for proposing co-visible alternatives."""
    for name, expression in CATEGORY_WORDS:
        if re.search(rf"\b(?:{expression})\b", concept.casefold()):
            return name
    return concept.casefold().strip()


@dataclass(frozen=True)
class Region:
    track: str
    frame: int
    group: str
    box: tuple[int, int, int, int]
    mask: str


def plausible(box):
    x0, y0, x1, y1 = box
    return 0 <= x0 <= x1 - 16 <= NATIVE[0] - 16 and y1 <= NATIVE[1] and 0 <= y0 <= y1 - 16 and x1 <= NATIVE[0]


def rectangle_iou(left, right):
    w = min(left[2], right[2]) - max(left[0], right[0])
    h = min(left[3], right[3]) - max(left[1], right[1])
    hit = max(w, 0) * max(h, 0)
    total = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (right[3] - right[1])
    return hit / (total - hit)


class Regions:
    def __init__(self, source):
        self.source = source
        self.frames = defaultdict(list)
        self.tracks = {}
        self.anchors = {}
        listing = load(checked(source.root, "tracking.json", source.tree["tracking.json"]))
        require(
            tuple(x["frame_id"] for x in listing["frames"]) == tuple(range(0, 450, 3)),
            "Unexpected display frames in tracking cache",
        )
        origin = listing["frames"][0]["timestamp_s"]
        for i, row in enumerate(listing["frames"]):
            require(row["tracking_index"] == i and math.isclose(
                row["timestamp_s"] - origin, i / 5, rel_tol=0, abs_tol=1e-7
            ), "Wrong 5 Hz clock")
        for row in listing["tracks"]:
            track = row["object_id"]
            require(track not in self.tracks, "Repeated track")
            semantic = candidate_category(row["semantic_concept"])
            anchor = row["discovery_frame_id"]
            self.anchors[track] = anchor if isinstance(anchor, int) else 0
            frames = {}
            for item in row["observations"]:
                frame = item["frame_id"]
                require(frame in range(0, 450, 3) and frame not in frames,
                        "Misplaced or duplicate observation")
                require(item["tracking_index"] == frame // 3 and math.isclose(
                    item["timestamp_s"] - origin, frame / 15, rel_tol=0, abs_tol=1e-7
                ), "Observation tracking clock mismatch")
                box = tuple(int(x) for x in item["box_xyxy"])
                if not plausible(box):
                    continue
                mask = item["mask_path"]
                require(mask in source.tree and mask.startswith("masks/"),
                        "Unverified mask reference")
                region = Region(track, frame, semantic, box, mask)
                frames[frame] = region
                self.frames[frame].append(region)
            self.tracks[track] = frames

    @lru_cache(maxsize=20000)
    def validate(self, region):
        path = checked(self.source.root, region.mask, self.source.tree[region.mask])
        with Image.open(path) as image:
            require(image.format == "PNG" and image.size == NATIVE, "Wrong mask format")
            binary = image.convert("L").point(lambda value: 255 if value else 0)
            box = binary.getbbox()
            area = binary.histogram()[255]
        if box is None or not plausible(box) or area < 128:
            return None
        return Region(region.track, region.frame, region.group, box, region.mask)

    def moments(self, track, p6_anchor=False):
        anchor = self.anchors[track]
        for region in sorted(self.tracks[track].values(), key=lambda r: (abs(r.frame - anchor), r.frame)):
            if p6_anchor and region.frame != anchor:
                continue
            valid = self.validate(region)
            if valid:
                yield valid

    def rivals(self, target, task):
        other = [
            r for r in self.frames[target.frame]
            if r.track != target.track and r.group == target.group
            and rectangle_iou(r.box, target.box) <= .25
        ]
        results = []
        for raw in sorted(other, key=lambda r: order_key(task, self.source.name, target.track, r.track)):
            rival = self.validate(raw)
            if rival and rectangle_iou(rival.box, target.box) <= .25 and all(
                rectangle_iou(rival.box, x.box) <= .25 for x in results
            ):
                results.append(rival)
            if len(results) == 2:
                break
        return tuple(results)


@dataclass(frozen=True)
class Proposal:
    task: str
    source: Source
    target: Region
    alternatives: tuple[Region, ...] = ()
    later: Region | None = None
    stratum: str = ""


def propose(index, track, task):
    source = index.source
    if task == "physical_entity" and source.p6 and track not in source.p6:
        return None
    for initial in index.moments(track, p6_anchor=(task == "physical_entity" and bool(source.p6))):
        if task == "category":
            return Proposal(task, source, initial)
        if task == "physical_entity":
            if not source.p6 and initial.group != "PERSON":
                return None
            return Proposal(task, source, initial, stratum="p6" if source.p6 else "human_like")
        if task in {"within_frame", "appearance"}:
            others = index.rivals(initial, task)
            if others:
                return Proposal(task, source, initial, others)
        if task == "cross_frame":
            alternatives = index.tracks[track]
            for frame in sorted(
                (f for f in alternatives if 30 <= f - initial.frame <= 120),
                key=lambda f: (abs(f - initial.frame - 60), f)
            ):
                later = index.validate(alternatives[frame])
                if later:
                    rivals = index.rivals(later, task)
                    if rivals:
                        return Proposal(task, source, initial, rivals, later)
    return None


def choose(indexes):
    used = set()
    inventory = {}
    selected = []
    for task in TASKS:
        result = []
        if task == "physical_entity":
            plans = (([x for x in indexes if x.source.p6], 4),
                     ([x for x in indexes if not x.source.p6], 4))
        else:
            plans = ((indexes, 8),)
        seen = set()

        def take(indexes_for_draw, budget):
            names = {
                x.source.name: [x, iter(sorted(
                    x.tracks, key=lambda t: ((x.source.name, t) in used, order_key(task, x.source.name, t))
                ))] for x in indexes_for_draw
            }
            first = len(result)
            while names and len(result) - first < budget:
                for name in sorted(names, key=lambda n: order_key(task, n)):
                    if len(result) - first >= budget:
                        break
                    index, tracks = names[name]
                    for track in tracks:
                        key = (name, track)
                        if key in seen:
                            continue
                        proposal = propose(index, track, task)
                        if proposal:
                            result.append(proposal)
                            seen.add(key)
                            break
                    else:
                        names.pop(name)

        for block, cap in plans:
            take(block, cap)
        if task == "physical_entity" and 4 < len(result) < 8:
            take([x for x in indexes if x.source.p6], 8 - len(result))
        inventory[task] = len(result)
        selected.extend(result)
        used.update(seen)
    return selected, inventory


def label_candidates(proposal):
    target = proposal.later or proposal.target
    if proposal.task == "appearance":
        ranked = sorted(proposal.alternatives, key=lambda r: order_key("appearance", r.track))
        return [("TARGET", target), *zip("AB", ranked)]
    if proposal.task in {"cross_frame", "within_frame"}:
        ranked = sorted((target, *proposal.alternatives), key=lambda r: order_key(
            proposal.task, proposal.source.name, proposal.target.track, r.track, r.frame
        ))
        return list(zip("ABC", ranked))
    return [("TARGET", target)]


def get_video(source, needed):
    video = checked(source.root, "video.mp4", source.tree["video.mp4"])
    result = {}
    with av.open(str(video)) as container:
        (stream,) = container.streams.video
        require(stream.average_rate == 15, "Wrong source rate")
        stream.thread_count = 2
        for index, frame in enumerate(container.decode(stream)):
            require(
                frame.pts is not None and frame.pts * frame.time_base * 15 == index
                and (frame.width, frame.height) == NATIVE
                and not frame.is_corrupt,
                "Unexpected decoded frame",
            )
            if index in needed:
                result[index] = (frame.to_image(), frame.pts, str(frame.time_base))
        require(index == 449 and result.keys() == needed, "Incomplete source decode")
    return result


def scene(rgb, marks):
    image = rgb.resize(VIEW, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    for letter, region in marks:
        x0, y0, x1, y1 = [round(v * .6) for v in region.box]
        draw.rectangle((x0, y0, x1, y1), outline="black", width=4)
        draw.rectangle((x0, y0, x1, y1), outline="#ffe000", width=2)
        x = min(x0, VIEW[0] - 81)
        y = y0 - 25 if y0 >= 25 else min(y1 + 1, VIEW[1] - 24)
        length = int(draw.textlength(letter, font=font)) + 8
        draw.rectangle((x, y, x + length, y + 24), fill="black")
        draw.text((x + 4, y + 2), letter, fill="#ffe000", font=font)
    return image


def crop(rgb, region, tight):
    x0, y0, x1, y1 = region.box
    width, height = x1 - x0, y1 - y0
    if tight:
        # A cropped central area forces a within-image appearance match, without reproducing the box outline.
        dx, dy = width // 10, height // 10
        x0, y0, x1, y1 = x0 + dx, y0 + dy, x1 - dx, y1 - dy
    else:
        dx, dy = max(width // 5, 12), max(height // 5, 12)
        x0, y0, x1, y1 = max(0, x0 - dx), max(0, y0 - dy), min(NATIVE[0], x1 + dx), min(NATIVE[1], y1 + dy)
    image = rgb.crop((x0, y0, x1, y1))
    factor = min(480 / max(image.size), 3)
    return image.resize(tuple(max(1, round(a * factor)) for a in image.size), Image.Resampling.LANCZOS)


def question(proposal, labels):
    task = proposal.task
    if task == "category":
        body = (
            "The first image marks TARGET. The second shows a detail of the same region. "
            "Which category best describes the visually indicated subject, including depicted people or objects "
            f"if present? Choose one of {OPTIONS}. Choose UNKNOWN when the subject cannot be identified."
        )
    elif task == "physical_entity":
        body = (
            "The first image marks TARGET. The second shows a detail of the same region. "
            "Is the visually indicated subject physically present as a three-dimensional object, "
            "or a flat depiction such as a wall painting, panel image, or print? Choose REAL, DEPICTION, "
            "NEITHER when the region does not depict a distinct subject, or UNKNOWN when the evidence is insufficient."
        )
    elif task in {"within_frame", "cross_frame"}:
        letters = ", ".join(letter for letter, _ in labels)
        if task == "within_frame":
            context = (
                "Which lettered candidate in the first image matches the subject "
                "in the unmarked detail shown in the second image?"
            )
        else:
            context = (
                "The first image marks TARGET. The second image was captured later in the same video. "
                "Which lettered candidate in the second image is the same physical object or person as TARGET?"
            )
        body = f"{context} Choose {letters}, NONE if the subject is clearly absent from the candidates, or UNKNOWN."
    else:
        body = (
            "Describe the intrinsic visible appearance of TARGET in the first image so that a reader can distinguish "
            "it from the other marked candidates. The second image shows a detail of TARGET. Give a phrase of "
            "at most 18 words. Use only visible details such as colors, shapes, or clothing. "
            "A screen position or a reference to a letter is insufficient. Answer UNKNOWN if the clues do not distinguish it."
        )
    return body + ' Return only a JSON object with the key "answer" and a text value.'


def image_pair(proposal, mark_list, frames):
    rgb = frames[proposal.target.frame][0]
    if proposal.task == "cross_frame":
        return (scene(rgb, [("TARGET", proposal.target)]),
                scene(frames[proposal.later.frame][0], mark_list))
    return scene(rgb, mark_list), crop(rgb, proposal.target, proposal.task == "within_frame")


def inventory_for_output(proposals, indices):
    needed = defaultdict(set)
    for p in proposals:
        needed[p.source.name].add(p.target.frame)
        if p.later:
            needed[p.source.name].add(p.later.frame)
    return {x.source.name: get_video(x.source, needed[x.source.name]) for x in indices if x.source.name in needed}


def write_cases(output, proposals, frames, inventory):
    inputs = output / "blind-input"
    inputs.mkdir(mode=0o700)
    rows, requests, private = [], [], []
    allocations = defaultdict(Counter)
    for number, case in enumerate(proposals, 1):
        case_id = f"C{number:03d}"
        names = []
        labels = label_candidates(case)
        source_frames = frames[case.source.name]
        images = image_pair(case, labels, source_frames)
        for i, image in enumerate(images, 1):
            name = f"{case_id}-{i}.png"
            image.save(inputs / name, format="PNG", compress_level=3)
            (inputs / name).chmod(0o400)
            names.append(name)
        prompt = question(case, labels)
        permitted = [label for label, _ in labels]
        rows.append(dict(id=case_id, task=case.task, prompt=prompt, images=names,
                         letters=permitted if case.task in {"cross_frame", "within_frame", "appearance"} else []))
        requests.append(dict(id=case_id, prompt=prompt, images=[str(inputs / nm) for nm in names]))
        source_frame_numbers = [case.target.frame, (case.later or case.target).frame]
        private.append(dict(
            id=case_id, task=case.task, source=case.source.name,
            video_sha256=case.source.tree["video.mp4"], proof_sha256=digest(case.source.proof),
            track=case.target.track, target_mask=case.source.tree[case.target.mask],
            stratum=case.stratum, letter_hypotheses={label: r.track for label, r in labels},
            frames=[dict(frame=i, pts=source_frames[i][1], time_base=source_frames[i][2],
                         rgb_sha256=sha256(source_frames[i][0].tobytes()).hexdigest())
                    for i in source_frame_numbers],
            candidate_masks={letter: case.source.tree[r.mask] for letter, r in labels},
            candidate_boxes={letter: list(r.box) for letter, r in labels},
            image_sha256=[digest(inputs / name) for name in names],
        ))
        allocations[case.task][case.source.name] += 1
    dump(inputs / "index.json", rows)
    dump(output / "requests.json", requests)
    pilot = [next((r for r, v in zip(requests, rows, strict=True) if v["task"] == task), None)
             for task in ("category", "physical_entity")]
    require(all(pilot), "Insufficient real cases for the model pilot")
    dump(output / "pilot.json", pilot)
    dump(output / "remaining.json", [r for r in requests if r not in pilot])
    dump(output / "provenance.json", private)
    dump(output / "counts.json", dict(tasks=inventory, allocation=allocations,
                                    unique_video_tracks=len({(r["source"], r["track"]) for r in private}),
                                    p6_cases=sum(r["stratum"] == "p6" for r in private)))
    files = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with (output / "SHA256SUMS").open("x", encoding="utf-8") as stream:
        for path in files:
            stream.write(f"{digest(path)}  {path.relative_to(output)}\n")
    (output / "SHA256SUMS").chmod(0o400)
    inputs.chmod(0o500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only case builder")
    require(args.runs.resolve(strict=True) == args.runs, "Use a canonical runs path")
    require(args.out.parent.resolve(strict=True) == args.out.parent, "Use a canonical output location")
    protocol = args.out.parent
    pins = receipt(safe(protocol, "protocol.sha256"))
    require(set(pins) == {"protocol.md", "frozen.time"}, "Missing study registration")
    for name, expected in pins.items():
        checked(protocol, name, expected)
    started = monotonic()
    indices = [Regions(source) for source in sources(args.runs)]
    require(len({x.source.tree["video.mp4"] for x in indices}) == len(indices), "Duplicate source")
    selections, inventory = choose(indices)
    frames = inventory_for_output(selections, indices)
    args.out.mkdir(mode=0o700)
    dump(args.out / "source_proofs.json", [
        dict(source=x.source.name, proof_sha256=digest(x.source.proof),
             video_sha256=x.source.tree["video.mp4"],
             tracking_sha256=x.source.tree["tracking.json"],
             r14_lock_sha256=digest(x.source.r14_source_lock) if x.source.r14_source_lock else None)
        for x in indices
    ])
    dump(args.out / "build.json", dict(finished=datetime.now().astimezone().isoformat(),
                                     seconds=round(monotonic()-started, 3),
                                     protocol_sha256=pins["protocol.md"], code_sha256=digest(Path(__file__))))
    write_cases(args.out, selections, frames, inventory)
    print(json.dumps(inventory))


if __name__ == "__main__":
    main()
