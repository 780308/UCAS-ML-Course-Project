from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image

import course_r18_cases as cases


def region(track, frame=30, box=(10, 10, 50, 50)):
    return cases.Region(track, frame, "PERSON", box, f"masks/{track}-{frame}.png")


def source(name, p6=False):
    return cases.Source(name, Path("/test"), {}, Path("/proof"), frozenset({"p6"}) if p6 else frozenset())


def test_category_gives_fixed_choice_and_abstention():
    assert cases.candidate_category("person with blue backpack") == "PERSON"
    assert cases.candidate_category("blue cargo bicycle") == "BICYCLE"
    assert cases.candidate_category("reddish storefront") == "reddish storefront"
    proposal = cases.Proposal("category", source("01"), region("secret-track"))
    assert "UNKNOWN" in cases.question(proposal, [])
    assert "secret-track" not in cases.question(proposal, [])


def test_deterministic_lexical_case_order_and_letter_hiding():
    proposal = cases.Proposal(
        "cross_frame", source("hidden-source"), region("secret", 30),
        (region("rival1", 90), region("rival2", 90)), region("secret", 90)
    )
    labels = cases.label_candidates(proposal)
    assert labels == cases.label_candidates(proposal)
    assert {label for label, _ in labels} == set("ABC")
    assert {r.track for _, r in labels} == {"secret", "rival1", "rival2"}
    assert cases.question(proposal, labels).endswith('the key "answer" and a text value.')
    assert all(name not in cases.question(proposal, labels) for name in
               ("secret", "hidden-source", "rival1", "rival2"))
    assert "NONE" in cases.question(proposal, labels)


def test_rival_boxes_distinguish_overlapped_from_separate():
    assert not cases.plausible((0, 0, 10, 100))
    assert not cases.plausible((0, 0, 50, 810))
    assert not cases.plausible((500, 80, 400, 120))
    assert cases.plausible((0, 0, 50, 100))
    assert cases.rectangle_iou((0, 0, 50, 50), (25, 0, 75, 50)) == pytest.approx(1 / 3)
    assert cases.rectangle_iou((0, 0, 50, 50), (50, 0, 75, 50)) == 0


def test_round_robin_case_ceiling_and_p6_balance(monkeypatch):
    class Index:
        def __init__(self, name, p6):
            self.source = source(name, p6)
            self.tracks = {f"{name}-T{i}": {} for i in range(12)}

    def propose(index, track, task):
        return cases.Proposal(
            task, index.source, region(track),
            stratum="p6" if index.source.p6 else "",
        )

    monkeypatch.setattr(cases, "propose", propose)
    cohort = [Index("r14", True), *(Index(f"m{i}", False) for i in range(1, 6))]
    table, inventory = cases.choose(cohort)
    repeat, repeated_inventory = cases.choose(list(reversed(cohort)))
    assert inventory == repeated_inventory == dict.fromkeys(cases.TASKS, 8)
    assert table == repeat
    assert len({(p.task, p.source.name, p.target.track) for p in table}) == 40
    p6 = [p for p in table if p.task == "physical_entity" and p.source.p6]
    assert len(p6) == 4
    category = [p for p in table if p.task == "category"]
    assert len({p.source.name for p in category}) == 6


def test_rendering_uses_second_frame_only_for_cross_frame():
    first = Image.new("RGB", cases.NATIVE, "red")
    second = Image.new("RGB", cases.NATIVE, "blue")
    frames = {30: (first, 30, "1/15"), 90: (second, 90, "1/15")}
    proposal = cases.Proposal(
        "cross_frame", source("01"), region("target", 30),
        (region("rival", 90, (80, 80, 150, 150)),), region("target", 90)
    )
    rendered = cases.image_pair(proposal, cases.label_candidates(proposal), frames)
    assert [i.size for i in rendered] == [cases.VIEW, cases.VIEW]
    assert [i.getpixel((740, 410)) for i in rendered] == [(255, 0, 0), (0, 0, 255)]
    assert [sha256(i.tobytes()).hexdigest() for i in rendered] == [
        sha256(i.tobytes()).hexdigest()
        for i in cases.image_pair(proposal, cases.label_candidates(proposal), frames)
    ]


def test_checksum_rejects_repeated_file_and_tampered_media(tmp_path):
    path = tmp_path / "asset"
    path.write_bytes(b"source")
    query = sha256(path.read_bytes()).hexdigest()
    assert cases.checked(tmp_path, "asset", query) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        cases.checked(tmp_path, "asset", query)
    manifest = tmp_path / "test.sha256"
    manifest.write_text(f"{query}  asset\n{query}  asset\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        cases.receipt(manifest)
