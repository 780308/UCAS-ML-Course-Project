"""Exercise the repair against stock SAM3.1 CPU state management."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from course_r15_repair import COND, NONCOND, install
from spatial_pipeline.modules import sam31
from test_course_r15_sam import Model, Predictor, make_bucket, tracker_class


ANCHOR, BIRTH, REMOVE, NEXT = 3, 2, 1, 0
REMOVED_ID, SURVIVOR_ID = 7, 42


@pytest.fixture
def tracker(tracker_class):
    from sam3.model.video_tracking_multiplex_demo import VideoTrackingMultiplexDemo

    class SmallTracker(tracker_class):
        def __init__(self):
            super().__init__()
            self.is_dynamic_model = True
            self.low_res_mask_size = self.input_mask_size = self.image_size = 2
            self.add_all_frames_to_correct_as_cond = False
            self.non_overlap_masks_for_output = False
            self.fill_hole_area = 0

        _get_orig_video_res_output = VideoTrackingMultiplexDemo._get_orig_video_res_output

        def _run_single_frame_inference(self, inference_state, frame_idx, **kwargs):
            new_indices = kwargs.get("new_obj_idxs", [])
            if new_indices:
                inference_state["multiplex_state"].add_objects(
                    new_indices, object_ids=kwargs["new_obj_ids"]
                )
            ids = inference_state["obj_ids"]
            masks = torch.ones(len(ids), 1, 2, 2)
            return {
                "maskmem_features": torch.ones(1, 1),
                "maskmem_pos_enc": [torch.ones(1, 1, 1, 1)],
                "obj_ptr": torch.ones(1, 1),
                "object_score_logits": torch.arange(len(ids), dtype=torch.float32)[:, None] + 1,
                "pred_masks": masks,
                "local_obj_id_to_idx": inference_state["obj_id_to_idx"].copy(),
                "conditioning_objects": set(new_indices),
            }, masks

        def _run_memory_encoder(self, inference_state, *args, **kwargs):
            return torch.ones(1, 1), [torch.ones(1, 1, 1, 1)], None, None

    return SmallTracker()


def anchor_bucket():
    from sam3.model.multiplex_utils import MultiplexState

    state = make_bucket([REMOVED_ID], {ANCHOR: REMOVED_ID})
    state.update(
        device=torch.device("cpu"),
        storage_device=torch.device("cpu"),
        video_height=4,
        video_width=6,
        first_ann_frame_idx=ANCHOR,
        multiplex_state=MultiplexState(
            [[0, -1]], torch.device("cpu"), torch.float32, 2, object_ids=[REMOVED_ID]
        ),
    )
    return state


class RepairModel(Model):
    def __init__(self, tracker, variant, failure):
        super().__init__(tracker)
        self.variant = variant
        self.failure = failure

    def _run_single_frame_inference(self, inference_state, frame_idx, reverse):
        result = super()._run_single_frame_inference(inference_state, frame_idx, reverse)
        if not reverse:
            return result
        states = inference_state["sam2_inference_states"]
        state = states[0]
        tracker = self.tracker.model
        if frame_idx == BIRTH:
            tracker.add_new_masks(
                state, BIRTH, [SURVIVOR_ID], torch.tensor([[[True, False], [False, False]]]),
                add_mask_to_memory=True,
            )
            tracker.propagate_in_video_preflight(state, run_mem_encoder=True)
            self.birth_mask = state["mask_inputs_per_obj"][1][BIRTH]
            key = COND if tracker.add_all_frames_to_correct_as_cond else NONCOND
            self.birth_output = state["output_dict"][key][BIRTH]
            self.birth_logits = self.birth_output["pred_masks"][1:2].clone()
            if self.variant == "empty_mask":
                with torch.inference_mode():
                    self.birth_mask.zero_()
            elif self.variant == "mismatched_identity":
                self.birth_output["local_obj_id_to_idx"] = {REMOVED_ID: 1, SURVIVOR_ID: 0}
            elif self.variant == "missing_memory":
                self.birth_output["maskmem_features"] = None
            elif self.variant == "mismatched_removed_conditioner":
                state["output_dict"][COND][ANCHOR]["conditioning_objects"] = {1}
            elif self.variant == "wrong_region":
                with torch.inference_mode():
                    survivor_row = self.birth_output["pred_masks"][1:2]
                    survivor_row.copy_(survivor_row.flip((-1, -2)))
        elif frame_idx == REMOVE:
            if self.failure is not None:
                def fail_get_pos_enc(*args, **kwargs):
                    raise self.failure

                tracker._get_maskmem_pos_enc = fail_get_pos_enc
            if self.variant in {"changed_mask", "changed_score"}:
                stock_view = tracker._add_output_per_object

                def change_promoted_row(inference_state, frame_idx, current_out, storage_key):
                    if frame_idx == BIRTH and storage_key == COND:
                        key = "pred_masks" if self.variant == "changed_mask" else "object_score_logits"
                        current_out[key].add_(1)
                    return stock_view(inference_state, frame_idx, current_out, storage_key)

                tracker._add_output_per_object = change_promoted_row
            self._tracker_remove_objects(states, {REMOVED_ID})
            self.after_removal = state
            assert state["obj_ids"] == [SURVIVOR_ID]
        return result


class RepairPredictor(Predictor):
    def __init__(self, tracker, variant, failure):
        super().__init__(tracker, lambda: [anchor_bucket()])
        self.model = RepairModel(tracker, variant, failure)
        tracker.add_all_frames_to_correct_as_cond = variant == "surviving_condition"

    def handle_stream_request(self, request):
        state = self._all_inference_states[request["session_id"]]["state"]
        reverse = request["propagation_direction"] == "backward"
        frames = (BIRTH, REMOVE, NEXT) if reverse else (ANCHOR,)
        for frame in frames:
            outputs = self.model._run_single_frame_inference(state, frame, reverse)
            yield {
                "frame_index": frame,
                "outputs": {
                    "out_obj_ids": np.array([obj_id for _, ids, *_ in outputs for obj_id in ids])
                },
            }


def replay(predictor, frames, concepts, masks_dir):
    session = {"session_id": predictor.handle_request({"type": "start_session"})["session_id"]}
    prompt = dict(session, type="add_prompt", frame_index=ANCHOR, text="fixture")
    prop = dict(session, type="propagate_in_video", start_frame_index=ANCHOR)
    try:
        predictor.handle_request(prompt)
        list(predictor.handle_stream_request(dict(prop, propagation_direction="forward")))
        predictor.handle_request(dict(session, type="reset_session"))
        predictor.handle_request(prompt)
        return list(predictor.handle_stream_request(dict(prop, propagation_direction="backward")))
    finally:
        predictor.handle_request(dict(session, type="close_session"))


@pytest.fixture
def trial(tmp_path, monkeypatch, tracker):
    monkeypatch.setattr(sam31, "track_concepts", replay)
    path = tmp_path / "trace.jsonl"

    def run(*, repair=True, variant=None, failure=None):
        predictor = RepairPredictor(tracker, variant, failure)
        frames = SimpleNamespace(frames=[SimpleNamespace(frame_id=i * 3) for i in range(4)])
        stop = install(path, repair=repair)
        try:
            responses = sam31.track_concepts(predictor, frames, (), tmp_path)
            return predictor.model, responses
        finally:
            stop()
            assert sam31.track_concepts is replay

    def rows(event):
        return [
            row for line in path.read_text().splitlines()
            if (row := json.loads(line))["event"] == event
        ]

    return run, rows


def test_promotes_existing_nonempty_birth_and_preserves_identity(trial):
    run, rows = trial
    model, results = run()
    state = model.after_removal
    assert [result["frame_index"] for result in results] == [BIRTH, REMOVE, NEXT]
    assert results[-1]["outputs"]["out_obj_ids"].tolist() == [SURVIVOR_ID]
    assert state["output_dict"][COND][BIRTH] is model.birth_output
    assert state["mask_inputs_per_obj"][0][BIRTH] is model.birth_mask
    assert ANCHOR not in state["mask_inputs_per_obj"][0]
    assert state["first_ann_frame_idx"] == BIRTH
    assert state["consolidated_frame_inds"][COND] == {BIRTH}
    assert BIRTH not in state["consolidated_frame_inds"][NONCOND]
    assert BIRTH not in state["output_dict_per_obj"][0][NONCOND]
    assert torch.equal(state["output_dict_per_obj"][0][COND][BIRTH]["pred_masks"], model.birth_logits)

    before, = rows("repair.promotion.before")
    promoted, = rows("repair.promotion.after")
    survived, = rows("repair.removal.after")
    assert before["state"]["conditioning_keys"] == [ANCHOR]
    assert before["removed_conditioning_index"] == ANCHOR
    assert before["frame_index"] == REMOVE and before["birth_index"] == BIRTH
    assert before["removed_object_index"] == 0
    assert before["first_conditioning_index_before"] == ANCHOR
    assert before["stored_conditioning_object_index"] == 1
    assert before["mask_input_foreground_pixels"] > before["predicted_foreground_pixels"] == 1
    assert before["input_mask_hw"] == [4, 6] and before["stored_mask_hw"] == [2, 2]
    assert before["birth_mask_support_matches"] is True
    assert promoted["state"]["conditioning_keys"] == [BIRTH, ANCHOR]
    assert survived["state"]["object_ids"] == [SURVIVOR_ID]
    assert survived["state"]["conditioning_keys"] == [BIRTH]
    assert survived["first_conditioning_index_after"] == BIRTH
    assert survived["survivor_values_unchanged"] is True
    assert not rows("tracker_propagation.error")


def test_control_still_raises_original_no_points_error(trial):
    run, rows = trial
    with pytest.raises(RuntimeError, match="No points are provided"):
        run(repair=False)
    assert rows("tracker_propagation.error")[0]["frame_index"] == NEXT
    assert not rows("repair.enabled")


@pytest.mark.parametrize(
    ("variant", "reason"),
    [
        ("empty_mask", "empty_survivor_mask"),
        ("mismatched_identity", "missing_id_aligned_encoded_output"),
        ("missing_memory", "missing_id_aligned_encoded_output"),
        ("mismatched_removed_conditioner", "inconsistent_removed_conditioner_identity"),
        ("wrong_region", "birth_mask_spatial_mismatch"),
    ],
)
def test_incomplete_evidence_leaves_original_removal_and_error(trial, variant, reason):
    run, rows = trial
    with pytest.raises(RuntimeError, match="No points are provided"):
        run(variant=variant)
    assert rows("repair.declined")[0]["reason"] == reason
    assert not rows("repair.promotion.before")


def test_existing_surviving_conditioner_requires_no_intervention(trial):
    run, rows = trial
    model, results = run(variant="surviving_condition")
    assert results[-1]["outputs"]["out_obj_ids"].tolist() == [SURVIVOR_ID]
    assert set(model.after_removal["output_dict"][COND]) == {BIRTH}
    assert not rows("repair.promotion.before")
    assert not rows("repair.declined")


def test_unrelated_stock_removal_exception_is_preserved(trial):
    run, rows = trial
    failure = LookupError("unrelated fixture failure")
    with pytest.raises(LookupError) as caught:
        run(failure=failure)
    assert caught.value is failure
    assert rows("repair.promotion.after")
    assert not rows("repair.removal.after")
    assert rows("remove_objects.error")[0]["error_message"] == str(failure)


@pytest.mark.parametrize("variant", ["changed_mask", "changed_score"])
def test_changed_survivor_values_abort_after_stock_removal(trial, variant):
    run, rows = trial
    with pytest.raises(RuntimeError, match="did not preserve the promoted survivor state"):
        run(variant=variant)
    bad_removal, = rows("repair.invalid_removal")
    assert bad_removal["survivor_values_unchanged"] is False
    assert bad_removal["state"]["object_ids"] == [SURVIVOR_ID]
    assert not rows("repair.removal.after")
