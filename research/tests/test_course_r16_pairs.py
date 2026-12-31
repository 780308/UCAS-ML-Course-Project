"""No media from the course are needed for the paired integration fixture."""

import json

import pytest
from course_r15_reference import digest
from course_r16_pairs import _proposals, decode, panels, prepare
from course_r16_vlm import read_json, read_requests
from PIL import Image
from test_course_r16_additive import fixture, vote

GRID = (16, 64, 64)


def example(folder):
    folder.mkdir()
    clip, log = fixture(folder)
    for n, track in enumerate(log["tracks"]):
        for obs in track["observations"]:
            obs["mask_path"] = (
                f"mask-P{1 if n < 2 else 2}-C{n % 2 + 1 if n < 2 else 1:02}.npy"
            )
    (folder / "tracking.json").write_text(json.dumps(log))
    return dict(
        root=folder,
        tree={f.name: digest(f) for f in folder.iterdir()},
        slot=1,
        selected=[],
        valid={},
    )


def test_paired_proposals_after_preparation(tmp_path):
    data = example(tmp_path / "source")
    out = tmp_path / "panels"
    cases, requests = prepare([data], out, clock=GRID)
    parsed = read_json(out / "cases.json")
    assert (
        len(cases) == len(requests) == 1
        and read_requests(out / "requests.json") == requests
    )
    assert cases[0]["group"]["phrase"] == "red car"
    request = requests[0]
    assert request["id"] == "G01"
    assert not {"question", "answer", "arm", "source"} & set(request)
    with Image.open(request["images"][1]) as panel:
        assert panel.size == (684, 384)
        expected = decode(data["root"] / "video.mp4", {0}, GRID)[0].resize((684, 384))
        assert panel.tobytes() == expected.tobytes()
    with Image.open(request["images"][2]) as sheet:
        n = sum(len(c["times"]) for c in cases[0]["group"]["candidates"].values())
        assert sheet.size == (168 * min(n, 6), 160 * ((n + 5) // 6))
    answer = vote(parsed[0]["group"])
    response = dict(id="G01", text=json.dumps(answer), finish="stop")
    responses = {"7b": [response], "8b": [dict(response, finish="length")]}
    batch, log = _proposals(parsed, ["G01"], responses)
    assert [r["reason"] for r in log] == ["proposed", "truncated"]
    assert [len(batch["selected"][k]) for k in ("M0", "M1", "M2")] == [0, 1, 0]
    assert log[0]["proposal"] == batch["selected"]["M1"][0]["metadata"]["object_ids"][0]
    with pytest.raises(ValueError, match="Unpaired"):
        _proposals(parsed, ["G01"], dict(responses, **{"8b": []}))
    with pytest.raises(ValueError, match="Unregistered"):
        _proposals(parsed, ["G02"], responses)
    both, log = _proposals(parsed, [], {"7b": [], "8b": []})
    assert all(d["reason"] == "paired_overflow" for d in log)
    assert not any(both["selected"].values())


@pytest.mark.parametrize(
    "error",
    [
        "tree",
        "replay",
        "valid",
        "wrong_clock",
        "bad_mask",
        "out_of_bounds",
        "duplicate",
    ],
)
def test_reject_drift(tmp_path, error):
    data = example(tmp_path / "source")
    grid = GRID
    if error == "tree":
        data["tree"].pop("tracking.json")
    if error == "replay":
        data["selected"].append({})
    if error == "valid":
        data["valid"] = {"T3": 1}
    if error == "wrong_clock":
        grid = (450, 1280, 720)
    if error in {"bad_mask", "duplicate"}:
        f = data["root"] / "tracking.json"
        raw = read_json(f)
        views = raw["tracks"][0]["observations"]
        if error == "bad_mask":
            views[0]["mask_path"] = "../forbidden.npy"
        else:
            views.append(views[0])
        f.write_text(json.dumps(raw))
        data["tree"][f.name] = digest(f)
    if error == "out_of_bounds":
        data["slot"] = 7
    with pytest.raises(ValueError):
        prepare([data], tmp_path / "panels", clock=grid)


def test_never_prune_competitors_to_fit(tmp_path):
    g = {
        "blocked": [],
        "fixed": [0, 64],
        "candidates": {"C01": {"track": "k", "times": list(range(129))}},
    }
    assert panels(None, None, None, g, tmp_path / "none") is None
    assert not (tmp_path / "none").exists()


@pytest.mark.parametrize(
    "fault",
    ["none", "one_arm", "missing", "over", "map", "substitution", "system", "tamper"],
)
def test_locks_are_the_only_authority(tmp_path, fault):
    from pathlib import Path

    from course_r16_match import match
    from course_r16_pairs import authorized_groups, locked_proposals
    from test_course_r16_match import item, native, reply

    inputs = example(tmp_path / "origin")
    assets = tmp_path / "panels"
    cases, requests = prepare([inputs], assets, clock=GRID)
    request = requests[0]
    files = [Path(x) for x in request["images"]]
    width = 3600 if fault == "over" else 1250
    row = item(
        dict(request, image_paths=files),
        width,
        system="test" if fault == "system" else "",
    )
    sizes = []
    for file in files:
        with Image.open(file) as im:
            sizes.append(list(im.size))
    row.update(
        source_image_wh=sizes,
        processed_image_wh=sizes,
        image_grid_thw=[[1, 2, 4]] * 3,
        visual_tokens_per_image=[2] * 3,
        visual_tokens=6,
        text_and_special_tokens=width - 6,
    )
    preps = [native(tmp_path / ("p" + arm), arm, [row]) for arm in ["7b", "8b"]]
    store = tmp_path / "store"
    plan = match(assets / "requests.json", *preps, store)
    pins = digest(assets / "freeze.sha256"), digest(store / "request.sha256")
    smoke = plan["models"]
    if fault == "map":
        (assets / "cases.json").write_text("[]")
    if fault == "tamper":
        pins = (pins[0], "0" * 64)
    if fault == "substitution":
        smoke["8b"]["model_dir"] = "/different"
    args = (assets, store, pins, smoke)
    if fault in {"map", "substitution", "system", "tamper"}:
        with pytest.raises(ValueError):
            authorized_groups(*args)
        return
    if fault == "over":
        batch, log = locked_proposals(*args)
        assert all(d["reason"] == "paired_overflow" for d in log)
        return
    assert authorized_groups(*args)[1] == ["G01"]
    if fault == "missing":
        with pytest.raises(ValueError, match="Two completed"):
            locked_proposals(*args)
        return
    vote_text = json.dumps(vote(cases[0]["group"]))
    responses = [dict(reply(row), text=vote_text)]
    inference = [
        native(tmp_path / ("i" + arm), arm, [row], replies=responses)
        for arm in ["7b", "8b"]
    ]
    if fault == "one_arm":
        with pytest.raises(ValueError):
            locked_proposals(*args, inference[:1])
    else:
        batch, log = locked_proposals(*args, inference)
        assert all(d["reason"] == "proposed" for d in log)
        assert [len(batch["selected"][k]) for k in ("M0", "M1", "M2")] == [0, 1, 1]
