"""Display isolation, native endpoints and full coverage in the blind reader."""

from copy import deepcopy
import os

from PIL import Image
import pytest

from course_r16_blind import required
from course_r16_vlm import read_json, write_json
from course_r17_access import prepare_display, translated, require_film_access
from test_course_r17_production import row


def example():
    return {
        "a" * 16: row("one", task="T3", frames=[0, 15, 30, 45]),
        "b" * 16: row("two", task="T2", frames=[0]),
    }


def images(tmp, stage, study, pattern=False):
    native = tmp / "native"
    folder = native / ("c" * 16)
    folder.mkdir(parents=True)
    info = [
        dict(
            alias=a,
            folder=folder.name,
            question=r["question"],
            frames=required(r, stage),
            fps=15,
        )
        for a, r in study.items()
    ]
    write_json(native / "review.json", info)
    for i in {idx for item in info for idx in item["frames"]}:
        size = (684, 384) if stage == "eight" else (1280, 720)
        if pattern:
            import numpy as np

            image = Image.fromarray(
                np.random.default_rng(i).integers(
                    0, 256, size=(*size[::-1], 3), dtype=np.uint8
                )
            )
        else:
            image = Image.new("RGB", size, (i % 256, 7, 51))
        image.save(folder / f"{i:03d}.png", compress_level=1)
    for p in native.rglob("*"):
        p.chmod(0o500 if p.is_dir() else 0o400)
    native.chmod(0o500)
    return native


def test_all_frames_and_exact_dual_endpoints(tmp_path):
    study = example()
    native = images(tmp_path, "film", study)
    info = prepare_display(study, "film", native, tmp_path / "display")
    pages = info["pages"]
    assert [p["id"] for p in pages if p["native"]] == ["V1-0", "V1-45"]
    assert [i for p in pages if not p["native"] for i in p["frames"]] == list(range(46))
    assert all(p["size"] == [448, 252] for p in pages if not p["native"])
    assert "one" not in str(info["pages"])


def test_eight_exact_delivery_and_pending_source_failure(tmp_path):
    study = example()
    native = images(tmp_path, "eight", study)
    out = tmp_path / "display"
    info = prepare_display(study, "eight", native, out)
    files = read_json(out / "files.json")
    assert len(info["pages"]) == 2
    for page in info["pages"]:
        with Image.open(out / (page["id"] + ".png")) as sheet:
            for j, i in enumerate(page["frames"]):
                x, y = (j % 2) * 684, (j // 2) * 384
                with Image.open(native / ("c" * 16) / f"{i:03d}.png") as original:
                    assert (
                        sheet.crop((x, y, x + 684, y + 384)).tobytes()
                        == original.tobytes()
                    )
    events = [dict(action="info", stage="eight")] + [
        dict(action="page", stage="eight", id=p["id"], sha256=files[p["id"]]["sha256"])
        for p in info["pages"]
    ]
    raw = dict(
        viewed=True,
        items=[
            ["Q001", None, "Target absent at second image.", {}],
            ["Q002", None, "Three roles not visible.", {}],
        ],
    )
    answers = translated(study, "eight", info, files, events, raw)
    assert all(a["status"] == "uncertain" for a in answers)
    require_film_access(study, answers, ["one", "two"])
    with pytest.raises(ValueError, match="Finish all"):
        partial = deepcopy(answers)
        partial[1].update(status="unreviewed", reviewed_frames=[])
        require_film_access(study, partial, ["one", "two"])
        (tmp_path / "film").mkdir()
    assert not (tmp_path / "film").exists()
    with pytest.raises(ValueError, match="Incomplete assigned"):
        require_film_access(study, answers, ["one"])
    with pytest.raises(ValueError, match="Unseen"):
        translated(study, "eight", info, files, events[:-1], raw)
    with pytest.raises(ValueError, match="attestation"):
        translated(study, "eight", info, files, events, raw | {"viewed": False})
    with pytest.raises(ValueError, match="Page mismatch"):
        translated(
            study,
            "eight",
            info,
            files,
            events + [dict(stage="eight", action="page", id="P001", sha256="fake")],
            raw,
        )


def test_forbid_label_and_unregistered_index(tmp_path):
    study = example()
    native = images(tmp_path, "eight", study)
    info = read_json(native / "review.json")
    info[0]["answer"] = "leak"
    os.chmod(native, 0o700)
    (native / "review.json").unlink()
    write_json(native / "review.json", info)
    with pytest.raises(ValueError, match="Unexpected information"):
        prepare_display(study, "eight", native, tmp_path / "display")
