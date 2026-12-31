"""Synthetic tests for sealed, phased review and private source affinity."""

import course_r16_blind as b
import pytest
from PIL import Image
from test_course_r16_counts import row


def fixture(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    path.write_text("generated")
    h = b.digest(path)
    name = f"videos/{h}.mp4"
    sources = {name: dict(path=str(path), sha256=h)}
    q = row(
        "question-id",
        "T3",
        video=name,
        question="Which way does the toy roll?",
        frames=[60, 75, 90, 105, 120],
        answer="backward",
    )
    selected = {k: [q] for k in b.ARMS}
    study = b.review_order(selected, sources, b"synthetic" * 3)
    alias = next(iter(study))
    monkeypatch.setattr(
        b,
        "decode",
        lambda path, frames: {
            i: Image.new("RGB", (20, 18), (i % 255, 0, 0)) for i in frames
        },
    )
    return study, sources, alias


def result(alias, stage):
    return [
        dict(
            alias=alias,
            status="uncertain",
            judgment=None,
            observations="Unclear after inspection",
            reviewed_frames=list(b.EVAL) if stage == "eight" else list(range(60, 121)),
        )
    ]


def test_locked_union(tmp_path, monkeypatch):
    study, sources, alias = fixture(tmp_path, monkeypatch)
    a, c = tmp_path / "eight", tmp_path / "film"
    with pytest.raises(ValueError, match="lock required"):
        b.ready(study, sources, "film", c)
    pin = b.ready(study, sources, "eight", a)
    visible = (a / "review.json").read_text()
    for tag in [
        "backward",
        "question-id",
        "M0",
        "M1",
        "M2",
        "metadata",
        "answer",
        "sha256",
        "video_path",
        "proposal",
        "track",
        "frames_s",
        "source",
    ]:
        assert tag not in visible
    assert len(list(a.rglob("*.png"))) == 8
    first = b.lock(
        study, sources, "eight", a, pin, result(alias, "eight"), tmp_path / "first"
    )
    checked = b.ready(study, sources, "film", c, first)
    assert len(list(c.rglob("*.png"))) == 61
    second = b.lock(
        study,
        sources,
        "film",
        c,
        checked,
        result(alias, "film"),
        tmp_path / "second",
        first,
    )
    assert b.paired(study, sources, first, second) == (
        result(alias, "eight"),
        result(alias, "film"),
    )
    with pytest.raises(ValueError):
        b.paired(study, sources, second, first)
    with pytest.raises(ValueError):
        b.paired(study, sources, first, (*second[:2], "f" * 64))
    with pytest.raises(FileExistsError):
        b.lock(study, sources, "eight", a, pin, result(alias, "eight"), first[1])
    for folder in (a, c):
        folder.chmod(0o700)
        for sub in folder.iterdir():
            if sub.is_dir():
                sub.chmod(0o700)


@pytest.mark.parametrize(
    "mistake",
    [
        "swapped",
        "source",
        "mask",
        "missing",
        "unknown",
        "overclaim",
        "leak",
        "partial",
        "tamper",
    ],
)
def test_decline_false_coverage_or_leak(tmp_path, monkeypatch, mistake):
    study, sources, alias = fixture(tmp_path, monkeypatch)
    folder = tmp_path / "input"
    if mistake == "source":
        next(iter(sources.values()))["sha256"] = "f" * 64
        with pytest.raises(ValueError, match="does not match"):
            b.ready(study, sources, "eight", folder)
        return
    pin = b.ready(study, sources, "eight", folder)
    answers = result(alias, "eight")
    dest = tmp_path / "locked"
    if mistake == "swapped":
        answers[0]["alias"] = "x"
    if mistake == "mask":
        answers[0]["proposal"] = "fake"
    if mistake == "missing":
        answers.clear()
    if mistake == "unknown":
        answers[0]["status"] = "k"
    if mistake == "overclaim":
        answers[0]["status"] = "unreviewed"
    if mistake == "leak":
        dest = folder / "reply.json"
    if mistake == "partial":
        answers[0]["reviewed_frames"].pop()
    if mistake == "tamper":
        pin = "0" * 64
    try:
        with pytest.raises(ValueError):
            b.lock(study, sources, "eight", folder, pin, answers, dest)
        assert not dest.exists()
    finally:
        folder.chmod(0o700)
        for sub in folder.iterdir():
            if sub.is_dir():
                sub.chmod(0o700)


def test_exact_original_coverage():
    assert b.required(row("1", "T1", frames=[15]), "film") == [15]
    assert b.required(row("2", "T2", frames=[45]), "film") == [45]
    assert b.required(row("3", "T4"), "film") == list(range(450))
