"""End-to-end offline tests of the private inspection pool and development pilot."""

import json
import os
from dataclasses import replace

import pytest
from course_r17_ledger import produce
from course_r17_pool import package, verify
from course_r17_ratings import RatingPack
from test_course_r17_export import qa, video
from test_course_r17_ledger import fixture, registry
from test_course_r17_ratings import SyntheticReview, abstention


@pytest.fixture(autouse=True)
def private_mask():
    before = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(before)


def screened(tmp_path):
    path = tmp_path / "mock.mp4"
    rel = video(path)
    study = SyntheticReview(tmp_path, ["T2", "T4"])
    study.sources = {rel: {"path": str(path), "sha256": rel.split("/")[1][:-4]}}
    study.rows = {t: qa(t, t, video=rel) for t in ("T2", "T4")}
    book = registry()
    book[0]["video_sha256"] = study.sources[rel]["sha256"]
    first = study.pair(overrides={("eight", "T4"): abstention()})
    second = study.pair("independent")
    tech = study.technical(first, second)
    sealed = RatingPack(study.sources, first, second, tech)
    ledger = produce([fixture(list(study.rows.values()), book=book)], [sealed])
    return ledger, {rel: path}


def test_one_question_one_video_and_separate_review_material(tmp_path):
    ledger, sources = screened(tmp_path)
    dest = tmp_path / "reviewed-b01-v1"
    details = package(dest, ledger, sources)
    assert (
        details["pilot"] == details["strict_count"] == 1 and details["inspection"] == 2
    )
    assert verify(dest, ledger) == details
    pilot = dest / "r17-development-pilot"
    assert json.loads((pilot / "ids.json").read_text()) == ["T2"]
    assert len(json.loads((pilot / "dataset/train.json").read_text())) == 1
    assert not (dest / "inspection/train.json").exists()
    assert not any(p.is_symlink() or p.stat().st_mode & 0o077 for p in dest.rglob("*"))
    with pytest.raises(ValueError):
        package(dest, ledger, sources)
    extra = dest / "inspection/train.json"
    extra.write_text("[]")
    with pytest.raises(ValueError, match="file tree"):
        verify(dest, ledger)
    extra.unlink()
    (rel,) = sources
    (dest / "inspection" / rel).write_bytes(b"modified inspection copy")
    with pytest.raises(ValueError):
        verify(dest, ledger)
    assert sources[rel].stat().st_size > 1024


def test_zero_package_cannot_trigger_training_export(tmp_path):
    blank = produce([fixture([], missing="failed")], [])
    dest = tmp_path / "reviewed-b01-v1"
    assert package(dest, blank, {})["pilot"] == 0
    assert not any(dest.rglob("train.json"))
    assert verify(dest, blank)["videos"] == 0


def test_fail_closed_before_publication(tmp_path):
    ledger, sources = screened(tmp_path)
    dest = tmp_path / "reviewed-b01-v1"
    for other in (
        replace(ledger, pilot=[]),
        replace(ledger, ratings=dict.fromkeys(ledger.ratings, "K")),
    ):
        with pytest.raises(ValueError):
            package(dest, other, sources)
    with pytest.raises(ValueError):
        package(dest, ledger, {})
    assert not dest.exists()
    with pytest.raises(ValueError):
        package(tmp_path / "formal", ledger, sources)


def test_verify_against_original_book_even_after_rebuilding_local_checksum(tmp_path):
    from hashlib import sha256

    ledger, sources = screened(tmp_path)
    dest = tmp_path / "reviewed-b01-v2"
    package(dest, ledger, sources)
    pilot = dest / "r17-development-pilot"

    def rewrite_sums():
        pin = dest / "SHA256SUMS"
        pin.write_text(
            "".join(
                f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(dest).as_posix()}\n"
                for p in sorted(dest.rglob("*"))
                if p.is_file() and p != pin
            )
        )

    training = json.loads((pilot / "dataset/train.json").read_text())
    training[0]["messages"][1]["content"] = "synthetic replacement"
    for location, value in [
        (pilot / "dataset/train.json", training),
        (pilot / "verification.json", {"loader": "ready"}),
        (pilot / "ids.json", ["T4"]),
        (pilot / "inventory.json", {}),
        (dest / "retained/answer_distribution.json", {}),
    ]:
        saved = location.read_bytes()
        location.write_text(json.dumps(value))
        rewrite_sums()
        with pytest.raises(ValueError):
            verify(dest, ledger, decode_media=False)
        location.write_bytes(saved)
    (dest / "train.json").write_text("[]")
    rewrite_sums()
    with pytest.raises(ValueError, match="Extra"):
        verify(dest, ledger)
    (dest / "train.json").unlink()
    rewrite_sums()
    verify(dest, ledger)
    (tmp_path / "out-of-tree").hardlink_to(pilot / "inventory.json")
    with pytest.raises(ValueError, match="Shared"):
        verify(dest, ledger)
