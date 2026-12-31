"""Build stage-local display sheets and check the reader's explicit coverage.

Registered pixel inputs remain unchanged. The display index contains no labels,
object identifiers, membership information, diagnostics or past judgments.
"""

from collections import defaultdict
from hashlib import sha256
import re

from PIL import Image

from course_r16_blind import required
from course_r16_counts import EVAL_FRAMES
from course_r16_vlm import read_json, write_json
from course_r17_ratings import INAPPLICABLE, validate_visual, visual_observation


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ranges(ids):
    """Group consecutive frames without filling any gap."""
    result = []
    for i in sorted(ids):
        if not result or result[-1][-1] + 1 != i:
            result.append([])
        result[-1].append(i)
    return result


def prepare_display(study, stage, originals, destination):
    """Use unique ordered source-local frame sets and keep exact native files accessible."""
    require(stage in {"eight", "film"} and study, "Stage or study")
    native = read_json(originals / "review.json")
    require([r["alias"] for r in native] == list(study), "Not the assigned review")
    destination.mkdir(mode=0o700)
    frames = defaultdict(set)
    endpoints = defaultdict(set)
    paths = {}
    views = {}
    movies = {}
    forms = []
    for index, item in enumerate(native, 1):
        row = study[item["alias"]]
        ids = required(row, stage)
        require(
            set(item) == {"alias", "question", "folder", "frames", "fps"}
            and item["question"] == row["question"]
            and item["fps"] == 15
            and re.fullmatch(r"[a-f0-9]{16}", item["folder"])
            and item["frames"] == ids,
            "Unexpected information in display source",
        )
        source = row["video_path"]
        key = views.setdefault(source, f"V{len(views) + 1}")
        require(
            paths.setdefault(key, item["folder"]) == item["folder"]
            and len(set(paths.values())) == len(paths),
            "Anonymous video collision",
        )
        forms.append(
            dict(
                key=f"Q{index:03d}",
                video=key,
                question=item["question"],
                frames=ids
                if len(ids) <= 8
                else dict(first=ids[0], last=ids[-1], step=1),
            )
        )
        frames[key].update(ids)
        if stage == "film":
            if row["task"] in ("T1", "T2", "T3"):
                endpoints[key].update([ids[0], ids[-1]])
            if row["task"] == "T4":
                movies[key] = True
    pages = []
    files = {}
    for key, ids in frames.items():
        directory = originals / paths[key]
        require(not directory.is_symlink(), "Indirect media")
        native_size = (684, 384) if stage == "eight" else (1280, 720)
        for i in sorted(ids):
            image = directory / f"{i:03d}.png"
            require(image.is_file() and not image.is_symlink(), "Missing image")
            files[key + "-" + str(i)] = {
                "path": "native/" + paths[key] + "/" + image.name,
                "sha256": sha256(image.read_bytes()).hexdigest(),
            }
        if stage == "eight":
            require(sorted(ids) == list(EVAL_FRAMES), "Eight fixed frames required")
            groups = [sorted(ids)]
            columns, rows, shape = 2, 2, (684, 384)
        elif key in movies and not endpoints[key]:
            groups = ranges(ids)
            columns, rows, shape = 5, 5, (320, 180)
        else:
            groups = [g for g in ranges(ids) if len(g) > 1]
            columns, rows, shape = 4, 4, (448, 252)
        for group in groups:
            for start in range(0, len(group), columns * rows):
                part = group[start : start + columns * rows]
                width, height = shape
                page = Image.new(
                    "RGB",
                    (
                        min(len(part), columns) * width,
                        ((len(part) + columns - 1) // columns) * height,
                    ),
                )
                for k, i in enumerate(part):
                    with Image.open(directory / f"{i:03d}.png") as frame:
                        require(
                            frame.mode == "RGB" and frame.size == native_size,
                            "Unexpected media space",
                        )
                        tile = (
                            frame
                            if native_size == shape
                            else frame.resize(shape, Image.Resampling.LANCZOS)
                        )
                        page.paste(
                            tile, ((k % columns) * width, (k // columns) * height)
                        )
                ref = f"P{len(pages) + 1:03d}"
                path = destination / (ref + ".png")
                page.save(path, format="PNG", compress_level=1)
                files[ref] = dict(
                    path="display/" + path.name,
                    sha256=sha256(path.read_bytes()).hexdigest(),
                )
                pages.append(
                    dict(
                        id=ref,
                        video=key,
                        frames=part,
                        columns=min(columns, len(part)),
                        size=list(shape),
                        native=native_size == shape,
                    )
                )
        for i in sorted(endpoints[key]):
            ref = key + "-" + str(i)
            with Image.open(directory / f"{i:03d}.png") as frame:
                require(
                    frame.mode == "RGB" and frame.size == native_size,
                    "Query resolution",
                )
            pages.append(
                dict(
                    id=ref,
                    video=key,
                    frames=[i],
                    columns=1,
                    size=list(native_size),
                    native=True,
                )
            )
        covered = {i for page in pages if page["video"] == key for i in page["frames"]}
        require(covered == ids, "Incomplete film display")
    info = dict(stage=stage, fps=15, items=forms, pages=pages)
    write_json(destination / "index.json", info)
    write_json(destination / "files.json", files)
    for f in destination.iterdir():
        f.chmod(0o400)
    destination.chmod(0o500)
    return info


def validate_delivery(study, stage, info, files, events):
    """Require registered pages and complete source coverage before accepting a return."""
    require(stage == info["stage"] and len(info["items"]) == len(study), "Stage drift")
    delivered = set()
    require(
        events and events[0]["action"] == "info",
        "Reader did not request the stage instructions",
    )
    for event in events:
        require(
            event["action"] in {"info", "page"} and event["stage"] == stage,
            "Unregistered access",
        )
        if event["action"] == "page":
            ident = event["id"]
            require(
                ident in files and files[ident]["sha256"] == event["sha256"],
                "Page mismatch",
            )
            delivered.add(ident)
    require(
        delivered.issuperset(page["id"] for page in info["pages"]),
        "Unseen required image",
    )
    for item, row in zip(info["items"], study.values(), strict=True):
        covered = {
            i
            for page in info["pages"]
            if page["video"] == item["video"]
            for i in page["frames"]
        }
        require(
            item["question"] == row["question"]
            and covered.issuperset(required(row, stage)),
            "Missing frame or question",
        )
    return True


def translated(study, stage, info, files, events, raw):
    """Link an original, individually attested reader return to the private aliases."""
    validate_delivery(study, stage, info, files, events)
    require(
        isinstance(raw, dict)
        and set(raw) == {"viewed", "items"}
        and raw["viewed"] is True,
        "Explicit review attestation required",
    )
    items = raw["items"]
    require(isinstance(items, list) and len(items) == len(study), "Missing return")
    answers = []
    for (alias, row), form, item in zip(
        study.items(), info["items"], items, strict=True
    ):
        require(
            isinstance(item, list) and len(item) == 4 and item[0] == form["key"],
            "Return order",
        )
        _, judgment, note, checks = item
        require(
            isinstance(note, str) and note.strip() and isinstance(checks, dict),
            "Missing observation",
        )
        if judgment is None or judgment in INAPPLICABLE[row["task"]]:
            require(not checks, "Unexpected check flags")
            observation = note
        else:
            observation = visual_observation(note, checks)
        answers.append(
            dict(
                alias=alias,
                status="uncertain" if judgment is None else "judged",
                observations=observation,
                judgment=judgment,
                reviewed_frames=required(row, stage),
            )
        )
    validate_visual(study, stage, answers)
    return answers


def require_film_access(study, answers, issued_ids):
    """Never render film for a reader with a pending eight-image observation."""
    require(
        set(issued_ids) == {r["id"] for r in study.values()}
        and len(issued_ids) == len(study),
        "Incomplete assigned source set",
    )
    validate_visual(study, "eight", answers)
    require(
        all(
            a["status"] != "unreviewed" and a["reviewed_frames"] == list(EVAL_FRAMES)
            for a in answers
        ),
        "Finish all unmarked images before film",
    )
