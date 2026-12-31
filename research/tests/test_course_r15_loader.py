"""Focused checks for the synthetic loader probe's measurements."""

import json
from copy import deepcopy

import numpy as np
import pytest
import torch

from course_r15_loader import (
    HEIGHT,
    INDICES,
    MARKERS,
    QWEN_TURN_END,
    WIDTH,
    Observer,
    compare_pixels,
    decoder_check,
    find_marker,
    frame_id,
    grid_token_count,
    recorded_selection,
    summarize_attempts,
    synthetic_rows,
    token_report,
)


def test_frame_marker_requires_both_rows():
    rgb = np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)
    original = 384
    for bit in range(9):
        x = 100 + bit * 120
        white = (original >> bit) & 1
        rgb[170, x] = 240 if white else 16
        rgb[550, x] = 16 if white else 240
    assert frame_id(rgb) == original
    rgb[170, 100] = 128
    assert frame_id(rgb) is None


def test_sharegpt_exercises_repeated_media_and_long_prompt():
    rows = synthetic_rows()
    assert [find_marker(row) for row in rows] == MARKERS
    assert len({tuple(row["videos"]) for row in rows}) == 1
    assert rows[-1]["messages"][0]["content"].split().count("pulse") == 8192


def test_raw_dtype_and_bf16_alignment_are_reported_independently():
    f32 = torch.tensor([[1.003, -2.002]], dtype=torch.float32)
    bf16 = f32.bfloat16()
    report = compare_pixels(bf16, (f32, bf16))
    assert report["status"] == "matched_bf16"
    assert report["raw_max_abs_difference"] > 0
    assert report["bf16_max_abs_difference"] == 0
    assert compare_pixels(-bf16, (f32, bf16))["status"] == "mismatched_bf16"
    assert compare_pixels(bf16.T, (f32, bf16))["status"] == "mismatched_shape"


def test_frame_selection_and_decode_distinguish_missing_and_divergent():
    clock = [{"seconds": i / 15, "id": i, "size": [1280, 720], "rgb_sha256": str(i)} for i in range(450)]
    resized = [{"id": i, "size": [684, 384], "rgb_sha256": str(-i)} for i in INDICES]
    assert recorded_selection([], clock, resized) == []
    [right] = recorded_selection([{
        "event": "video_processor", "media": [resized], "processor": {"temporal_patch_size": 2},
        "output": {"video_grid_thw": {"values": [[4, 28, 48]]}},
    }], clock, resized)
    assert right["status"] == "matched" and right["frame_slot_delta"] == 0
    [wrong] = recorded_selection([{"event": "video_processor", "media": [resized[1:]]}], clock, resized)
    assert wrong["status"] == "mismatched_frame_ids"
    [wrong] = recorded_selection([{"event": "video_processor", "media": [resized[:-1] + [clock[449]]]}], clock, resized)
    assert wrong["status"] == "mismatched_resized_rgb"
    item = {"event": "av_decode", "frames": [{"ordinal": 0, "corrupt": False, "seconds": 0, "pixels": clock[0]}]}
    assert decoder_check([item], clock, [0])["raw_selected"] == "matched"
    assert decoder_check([item], clock, [0, 1])["status"] == "unobserved"
    item["frames"][0]["seconds"] = 1
    assert decoder_check([item], clock, [0])["status"] == "mismatched"


def test_observer_restores_inherited_static_method(tmp_path):
    class Base:
        @staticmethod
        def sample(value):
            return value + 1

    class Child(Base):
        pass

    with Observer(tmp_path) as observer:
        observer.patch(Child, "sample", lambda call, args, kwargs: 2 * call(*args, **kwargs))
        assert Child().sample(value=2) == 6
        assert Base.sample(2) == 3
    assert Child().sample(2) == 3
    assert "sample" not in vars(Child)
    with Observer(tmp_path) as observer:
        observer.patch(Base, "sample", lambda call, args, kwargs: 2 * call(*args, **kwargs))
        assert Base().sample(2) == 6
    assert isinstance(vars(Base)["sample"], staticmethod)
    assert Base().sample(2) == 3


def test_supervision_requires_the_complete_answer_and_a_single_turn_end():
    class Tokenizer:
        vocab = ["R15ShortAlpha", "<|video_pad|>", "R15AnswerApple", QWEN_TURN_END, "\n", " extra"]

        def get_vocab(self):
            return {token: i for i, token in enumerate(self.vocab)}

        def convert_tokens_to_ids(self, token):
            return self.vocab.index(token)

        def decode(self, ids, **kwargs):
            return "".join(self.vocab[i] for i in ids)

    tokenizer = Tokenizer()
    ids = [0, 1, 2, 3, 4]
    report = token_report(tokenizer, ids, [-100, -100, 2, 3, 4], [1] * len(ids), "<|video_pad|>")
    assert report["supervised_answer_complete"] and report["supervision_is_attended_suffix"]
    for invalid in ([2], [2, 3, 5], [2, 3, 3]):
        ids = [0, 1, *invalid]
        report = token_report(tokenizer, ids, [-100, -100, *invalid], [1] * len(ids), "<|video_pad|>")
        assert not report["supervised_answer_complete"]
    ids = [0, 1, 2, 5, 3]
    report = token_report(tokenizer, ids, [-100, -100, 2, -100, 3], [1] * len(ids), "<|video_pad|>")
    assert report["supervised_answer_complete"] and not report["supervision_is_attended_suffix"]


@pytest.fixture
def synthetic_receipts():
    grid = [4, 28, 48]
    clock = [
        {"id": i, "seconds": i / 15, "time_base": "1/15360", "size": [1280, 720], "rgb_sha256": str(i)}
        for i in range(450)
    ]
    resized = [{"id": i, "size": [684, 384], "rgb_sha256": str(-i)} for i in INDICES]
    rows, comparisons, trace = [], [], []
    shape = [5376, 1176]
    tensor = {"shape": shape, "dtype": "torch.bfloat16", "sha256": "fixture"}
    assert grid_token_count(grid, 2) == 1344
    assert grid_token_count([4, 27, 48], 2) is None
    for index, marker in enumerate(MARKERS):
        rows.append({
            "row": marker, "attended": 4096 if index == 2 else 1400, "long_tail_present": False,
            "pad_positions": [] if index else [1400], "attended_input_sha256": marker,
            "attended_labels_sha256": marker, "video_token_count": 1344, "video_tokens_are_one_attended_run": True,
            "video_labels_ignored": True, "pad_labels_ignored": True, "supervised_answer_complete": True,
            "supervision_is_attended_suffix": True, "supervised_ids_match_inputs": True,
        })
        comparisons.append({
            "row": marker, "grid_thw": grid, "video_merge_size": 2, "seconds_per_grid": 7.5,
            "pixels": {"status": "matched_bf16", "native_train": tensor, "aligned_train": tensor, "bf16_eval": tensor},
        })
        stage = {"phase": "sft_dataset", "row": marker}
        trace.extend([
            {**stage, "event": "av_video_header", "frames": 450, "width": 1280, "height": 720,
             "average_rate": "15", "time_base": "1/15360", "duration_seconds": 30.0},
            {**stage, "event": "_get_mm_token_metadata", "output": {"video_grid_thw": {"values": [grid]}}},
            {**stage, "event": "encode_multiturn", "token_counts": [[8192 if index == 2 else 1398, 2]]},
        ])
        stage = {"phase": "sft_collator", "row": marker}
        trace.extend([
            {**stage, "event": "av_decode", "frames": [
                {"ordinal": i, "corrupt": False, "seconds": clock[i]["seconds"], "pixels": clock[i]}
                for i in INDICES
            ]},
            {**stage, "event": "video_processor", "media": [resized],
             "processor": {"temporal_patch_size": 2, "merge_size": 2},
             "output": {"video_grid_thw": {"values": [grid]}}},
        ])
    attempt = {
        "dataset": rows, "batches": [{"rows": [row]} for row in rows],
        "mixed_padding_diagnostic": {"rows": rows[:2]}, "comparisons": comparisons,
        "teacher_eval": {"grid_thw": grid, "seconds_per_grid": 7.5, "pixels": tensor,
                         "processor_call": {"processor": {"merge_size": 2}}},
    }
    return attempt, trace, clock, resized


def summarize_synthetic_receipts(tmp_path, attempt, trace, clock, resized):
    for name in ("bare-1", "trace-1", "bare-2", "trace-2"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "attempt.json").write_text(json.dumps(attempt), encoding="utf-8")
        if name.startswith("trace-"):
            (folder / "trace-1.jsonl").write_text("\n".join(json.dumps(row) for row in trace), encoding="utf-8")
    return summarize_attempts(tmp_path, clock, resized)


def test_metadata_only_dataset_and_real_collator_are_independent_gates(tmp_path, synthetic_receipts):
    report = summarize_synthetic_receipts(tmp_path, *synthetic_receipts)
    assert report["blockers"] == []
    assert all(row["stages"]["sft_dataset"]["status"] == "metadata_only_verified" for row in report["rows"])
    assert all(row["stages"]["sft_collator"]["status"] == "pixels_verified" for row in report["rows"])
    assert all(row["first_open_collator_boundary"] is None for row in report["rows"])


@pytest.mark.parametrize("fault, boundary", [
    ("one_visual_token", "visual_placeholders"), ("four_frame_slots", "processor_slots_and_merge"),
    ("missing_third_comparison", "must cover each of the three rows"),
    ("metadata_grid_mismatch", "metadata-only or decoded-pixel evidence is unresolved"),
    ("metadata_only_collator", "decode_and_raw_rgb"),
])
def test_matching_replays_do_not_clear_missing_or_incompatible_evidence(tmp_path, synthetic_receipts, fault, boundary):
    attempt, trace, clock, resized = deepcopy(synthetic_receipts)
    if fault == "one_visual_token":
        attempt["dataset"][0]["video_token_count"] = 1
    elif fault == "four_frame_slots":
        for item in trace:
            if item["event"] == "video_processor":
                item["processor"]["temporal_patch_size"] = 1
    elif fault == "missing_third_comparison":
        attempt["comparisons"].pop()
    elif fault == "metadata_grid_mismatch":
        trace[1]["output"] = {"video_grid_thw": {"values": [[2, 28, 48]]}}
    elif fault == "metadata_only_collator":
        trace = [item for item in trace if item["phase"] != "sft_collator"]
    report = summarize_synthetic_receipts(tmp_path, attempt, trace, clock, resized)
    assert all(all(checks.values()) for checks in report["replay_equal"].values())
    assert report["status"] == "measured_with_open_boundaries"
    assert any(boundary in blocker for blocker in report["blockers"])
