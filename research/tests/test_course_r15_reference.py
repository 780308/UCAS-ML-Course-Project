"""Offline exercise of the portable paired generator. All evidence here is synthetic."""

import json
from types import SimpleNamespace

import av
import course_r15_reference as ref
import numpy as np
import pytest


def synthetic(root, *, rival=True, level=0):
    # The fixture tests admission and sampling only. No visual conclusions follow.
    video = root / "video.mp4"
    with av.open(str(video), "w") as out:
        s = out.add_stream("mpeg4", rate=15)
        s.width = s.height = 64
        s.pix_fmt = "yuv420p"
        s.thread_count = 1
        for i in range(16):
            frame = av.VideoFrame.from_ndarray(
                np.full((64, 64, 3), level * 20 + i * 8, np.uint8), format="rgb24"
            )
            out.mux(s.encode(frame))
        out.mux(s.encode())
    np.save(root / "depth.npy", np.full((64, 64), 5, np.float32))
    frames = [
        {
            "frame_id": i,
            "timestamp_s": i / 15,
            "intrinsics": [[64, 0, 32], [0, 64, 32], [0, 0, 1]],
            "T_world_from_camera": np.eye(4).tolist(),
            "depth_path": "depth.npy",
        }
        for i in [0, 15]
    ]
    groups, judgments, objs, tracks, observations, passes = {}, {}, [], [], [], []
    for n, (desc, count) in enumerate(
        [("red car", 2 if rival else 1), ("green bin", 1)], 1
    ):
        group = f"P{n}"
        hits = {}
        passes.append(
            {
                "concept": desc,
                "tracks_before_deduplication": count,
                "anchor_native_ids": list(range(count)),
                "discovery_frame_id": 0,
            }
        )
        for j in range(count):
            tag = f"C{j + 1:02d}"
            alias = f"{group}-{tag}"
            ident = f"sam31_{n:02d}_{j:05d}"
            times = [0, 6, 15]
            hits[alias] = {"id": ident, "label": tag, "seen": times, "context": True}
            tracks.append(
                {
                    "object_id": ident,
                    "instance_prompt": desc,
                    "semantic_concept": desc,
                    "observations": [{"frame_id": t} for t in times],
                }
            )
            ids = []
            m = np.zeros((64, 64), bool)
            start = len(objs) * 20
            m[12:28, start : start + 15] = True
            item = f"mask-{alias}.npy"
            np.save(root / item, m)
            for t in (0, 15):
                ids.append(f"{alias}-{t}")
                observations.append(
                    {
                        "observation_id": ids[-1],
                        "mask_path": item,
                        "frame_id": t,
                        "position_world": [start, 0, 5],
                    }
                )
            objs.append(
                {
                    "observation_ids": ids,
                    "object_id": ident,
                    "instance_prompt": desc,
                    "reference_eligible": count == 1,
                    "semantic_concept": desc,
                }
            )
            judgments[alias] = ref.parse(
                json.dumps(
                    {
                        "candidate_id": tag,
                        "entity_type": "intact" if not j else "depiction",
                        "phrase_match": "yes" if not j else "no",
                        "identity_consistency": "yes",
                        "competitors": "none",
                        "evidence": "complete example on pavement"
                        if not j
                        else "printed example on fixed wall",
                        "decision": "retain" if not j else "reject",
                    }
                ),
                tag,
            )
        groups[group] = {"candidates": hits, "phrase": desc, "anchor": 0, "missing": 0}
    meta = root / "metadata.json"
    meta.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pipeline": "object_rgb_sam31",
                "geometry": {
                    "camera_axes": "right/down/forward",
                    "depth": "z-depth",
                    "units": "model-estimated metres",
                },
                "frames": frames,
                "objects": objs,
                "observations": observations,
            }
        )
    )
    (root / "tracking.json").write_text(
        json.dumps(
            {
                "concept_passes": passes,
                "tracks": tracks,
                "duplicate_tracks": [],
            }
        )
    )
    clip = SimpleNamespace(
        video_digest=ref.digest(video), metadata_digest=ref.digest(meta)
    )
    roster = {
        "groups": groups,
        "video": clip.video_digest,
        "metadata": clip.metadata_digest,
    }
    confirmed = {
        ref.support_key(clip, c, judgments[alias])
        for g in groups.values()
        for alias, c in g["candidates"].items()
    }
    return {
        "root": root,
        "tree": {f.name: ref.digest(f) for f in root.iterdir()},
        "roster": roster,
        "judgments": judgments,
        "confirmed": confirmed,
    }


@pytest.mark.parametrize("rival", [True, False])
def test_identical_perception_multiple_reference_arms(tmp_path, rival):
    fixture = synthetic(tmp_path, rival=rival)
    m0, m2 = ref.shared_batch([fixture], cap=1)
    assert len(m0[0]) == (0 if rival else 2)
    assert len(m2[0]) == 2 and len(m2[1]) == 1
    assert {r["task"] for r in m2[0]} == {"T1"}
    assert len(m0[1]) == (0 if rival else 1)
    assert rival or m0 == m2
    fixture["confirmed"].clear()
    original, closed = ref.shared_batch([fixture], cap=1)
    assert original == m0 and not closed[0]
    with pytest.raises(ValueError, match="Duplicate source"):
        ref.shared_batch([fixture, fixture])


def test_refuse_drift_or_missing_negative(tmp_path):
    data = synthetic(tmp_path)
    roster = data["roster"]
    clip = SimpleNamespace(
        video_digest=roster["video"], metadata_digest=roster["metadata"]
    )
    c = roster["groups"]["P1"]["candidates"]["P1-C02"]
    data["confirmed"].remove(ref.support_key(clip, c, data["judgments"]["P1-C02"]))
    assert not ref.shared_batch([data])[1][0]
    (tmp_path / "depth.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="cache drift"):
        ref.shared_batch([data])


def test_refuse_changed_inputs_during_pair(tmp_path, monkeypatch):
    data = synthetic(tmp_path, rival=False)
    call = ref.run_arm

    def change(*args):
        result = call(*args)
        (tmp_path / "accidental").write_text("new")
        return result

    monkeypatch.setattr(ref, "run_arm", change)
    with pytest.raises(ValueError, match="cache drift"):
        ref.shared_batch([data])


def test_global_reservoir_with_zero_source(tmp_path):
    batch = []
    for slot in range(5):
        root = tmp_path / f"item-{slot}"
        root.mkdir()
        fixture = synthetic(root, rival=False, level=slot)
        if not slot:
            # Removing an object leaves one track. A single track cannot form a pair.
            m = json.loads((root / "metadata.json").read_text())
            m["objects"] = m["objects"][:1]
            m["observations"] = m["observations"][:2]
            (root / "metadata.json").write_text(json.dumps(m))
            t = json.loads((root / "tracking.json").read_text())
            t["tracks"] = t["tracks"][:1]
            t["concept_passes"] = t["concept_passes"][:1]
            (root / "tracking.json").write_text(json.dumps(t))
            fixture["tree"] = {f.name: ref.digest(f) for f in root.iterdir()}
            roster = fixture["roster"]
            roster["metadata"] = ref.digest(root / "metadata.json")
            del roster["groups"]["P2"]
            del fixture["judgments"]["P2-C01"]
            fixture["confirmed"] = set()
        batch.append(fixture)
    first, second = ref.shared_batch(batch, cap=3)
    assert first == second
    assert len(first[2]) == 5
    assert len(first[0]) == 8
    assert len(first[1]) == 3
    assert ref.shared_batch(batch, cap=3) == (first, second)
