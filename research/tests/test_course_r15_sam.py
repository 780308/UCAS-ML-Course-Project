"""CPU checks for transparent SAM tracing with minimal tracker states."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from course_r15_sam import COND, SAM_REVISION, _sam_revision, install
from spatial_pipeline.modules import sam31


NONCOND = "non_cond_frame_outputs"


@pytest.fixture(scope="module")
def tracker_class():
    from sam3.model.video_tracking_multiplex_demo import Sam3VideoTrackingMultiplexDemo
    from torch import nn

    class CPUTracker(Sam3VideoTrackingMultiplexDemo):
        def __init__(self):
            nn.Module.__init__(self)
            self.always_start_from_first_ann_frame = False
            self.clear_non_cond_mem_around_input = False
            self.use_memory_selection = False

        def _get_orig_video_res_output(self, state, any_res_masks):
            return any_res_masks, any_res_masks

    return CPUTracker


def make_bucket(object_ids, conditions):
    import torch
    from sam3.model.multiplex_utils import MultiplexState

    index_by_id = {obj_id: index for index, obj_id in enumerate(object_ids)}

    def output(frame):
        return {
            "maskmem_features": torch.zeros(1, 1),
            "maskmem_pos_enc": [torch.zeros(1, 1, 1, 1)],
            "obj_ptr": torch.zeros(1, 1),
            "pred_masks": torch.zeros(len(object_ids), 1, 1, 1),
            "object_score_logits": torch.zeros(len(object_ids), 1),
            "local_obj_id_to_idx": index_by_id.copy(),
            "conditioning_objects": {index_by_id[conditions[frame]]},
        }

    def per_object():
        return {index: {COND: {}, NONCOND: {}} for index in index_by_id.values()}

    return dict(
        obj_ids=list(object_ids),
        obj_id_to_idx=index_by_id,
        obj_idx_to_id=dict(enumerate(object_ids)),
        point_inputs_per_obj={index: {} for index in index_by_id.values()},
        mask_inputs_per_obj={
            index: {frame: object() for frame, owner in conditions.items() if owner == obj_id}
            for obj_id, index in index_by_id.items()
        },
        output_dict={COND: {frame: output(frame) for frame in conditions}, NONCOND: {}},
        output_dict_per_obj=per_object(),
        temp_output_dict_per_obj=per_object(),
        consolidated_frame_inds={COND: set(conditions), NONCOND: set()},
        multiplex_state=MultiplexState(
            [list(range(len(object_ids)))], torch.device("cpu"), torch.float32, len(object_ids),
            object_ids=list(object_ids),
        ) if object_ids else None,
        frames_already_tracked={},
        num_frames=4,
        constants={},
    )


class Model:
    def __init__(self, tracker):
        self.tracker = SimpleNamespace(model=tracker)

    def reset_state(self, inference_state):
        inference_state["sam2_inference_states"].clear()

    def _run_single_frame_inference(self, inference_state, frame_idx, reverse):
        return self._propogate_tracker_one_frame_local_gpu(
            inference_state["sam2_inference_states"], frame_idx, reverse
        )

    def _propogate_tracker_one_frame_local_gpu(self, inference_states, frame_idx, reverse):
        return [
            result
            for state in inference_states if state["obj_ids"]
            for result in self.tracker.model.propagate_in_video(
                state, start_frame_idx=frame_idx, max_frame_num_to_track=0,
                reverse=reverse, tqdm_disable=True, run_mem_encoder=False,
            )
        ]

    def _tracker_remove_objects(self, tracker_states_local, obj_ids):
        old_states = tracker_states_local.copy()
        tracker_states_local.clear()
        for state in old_states:
            remaining, _ = self.tracker.model.remove_objects(
                state, obj_ids, strict=False, need_output=False
            )
            if remaining:
                tracker_states_local.append(state)


class Predictor:
    def __init__(self, tracker, bucket_factory, *, remove=False, error=None):
        self.model = Model(tracker)
        self.bucket_factory = bucket_factory
        self.remove = remove
        self.error = error
        self._all_inference_states = {}

    def handle_request(self, request):
        kind = request["type"]
        if kind == "start_session":
            self._all_inference_states["session"] = {"state": {"sam2_inference_states": []}}
            return {"session_id": "session"}
        state = self._all_inference_states[request["session_id"]]["state"]
        if kind in {"add_prompt", "reset_session"}:
            self.model.reset_state(state)
        if kind == "add_prompt":
            state["sam2_inference_states"].extend(self.bucket_factory())
            return {"frame_index": request["frame_index"], "outputs": {"out_obj_ids": np.array([1])}}
        if kind == "close_session":
            del self._all_inference_states[request["session_id"]]
        return {"is_success": True}

    def handle_stream_request(self, request):
        state = self._all_inference_states[request["session_id"]]["state"]
        reverse = request["propagation_direction"] == "backward"
        if reverse and self.remove:
            self.model._tracker_remove_objects(state["sam2_inference_states"], {1})
        if reverse and self.error:
            raise self.error
        frame = 1 if reverse else 2
        outputs = self.model._run_single_frame_inference(state, frame, reverse)
        yield {
            "frame_index": frame,
            "outputs": {"out_obj_ids": np.array([obj_id for _, ids, *_ in outputs for obj_id in ids])},
        }


def replay(predictor, frames, concepts, masks_dir):
    session = {"session_id": predictor.handle_request({"type": "start_session"})["session_id"]}
    prompt = dict(session, type="add_prompt", frame_index=2, text="fixture text")
    propagate = dict(session, type="propagate_in_video", start_frame_index=2)
    try:
        predictor.handle_request(prompt)
        forward = list(predictor.handle_stream_request(dict(propagate, propagation_direction="forward")))
        predictor.handle_request(dict(session, type="reset_session"))
        predictor.handle_request(prompt)
        backward = list(predictor.handle_stream_request(dict(propagate, propagation_direction="backward")))
        return forward, backward
    finally:
        predictor.handle_request(dict(session, type="close_session"))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(sam31, "track_concepts", replay)
    path = tmp_path / "trace.jsonl"
    stop = install(path)
    frames = SimpleNamespace(frames=[SimpleNamespace(frame_id=i * 7) for i in range(4)])

    def execute(predictor):
        return sam31.track_concepts(predictor, frames, (), tmp_path)

    def rows(event=None, **match):
        return [
            row
            for line in path.read_text().splitlines()
            if ((row := json.loads(line))["event"] == event or event is None)
            and all(row[key] == value for key, value in match.items())
        ]

    yield execute, rows, path
    stop()


def test_empty_inference_state_is_left_to_upstream_boundary(run, tracker_class):
    execute, rows, _ = run
    tracker = tracker_class()
    predictor = Predictor(tracker, lambda: [make_bucket([], {}), make_bucket([1], {1: 1, 2: 1})])
    forward, backward = execute(predictor)
    assert [row["frame_index"] for row in forward + backward] == [2, 1]
    forward_event = rows("local_propagation.before", direction="forward")[0]
    empty, conditioned = forward_event["buckets"]
    assert empty["object_ids"] == [] and empty["conditioning_keys"] == []
    assert forward_event["empty_buckets"] == [empty["bucket"]]
    assert rows("tracker_propagation.before", direction="forward")[0]["state"] == conditioned
    assert len(rows("tracker_propagation.before", direction="forward")) == 1
    assert "propagate_in_video" not in vars(tracker)
    assert "handle_stream_request" not in vars(predictor)


def test_removal_of_last_conditioner_leaves_live_ids_and_original_error(run, tracker_class):
    execute, rows, _ = run
    predictor = Predictor(tracker_class(), lambda: [make_bucket([1, 2], {2: 1})], remove=True)
    with pytest.raises(RuntimeError, match="No points are provided"):
        execute(predictor)
    before = rows("remove_objects.before")[0]
    after = rows("remove_objects.after")[0]
    assert before["state"]["conditioning_keys"] == [2]
    assert after["state"]["conditioning_keys"] == []
    assert after["state"]["object_ids"] == [2]
    assert after["state"]["bucket"] == before["state"]["bucket"]
    error = rows("tracker_propagation.error")[0]
    assert error["state"] == after["state"]
    assert error["direction"] == "backward" and error["reverse"] is True
    assert (error["anchor_index"], error["frame_index"]) == (2, 1)
    assert (error["anchor_source_frame_id"], error["source_frame_id"]) == (14, 7)
    assert not rows("propagation.yield", direction="backward")
    clear = rows("clear_frame_input.after")[0]
    assert clear["conditioning_frame_index"] == 2
    assert clear["state"]["object_ids"] == [1, 2]


def test_surviving_conditioner_preserves_propagation_and_reset_trace(run, tracker_class):
    execute, rows, _ = run
    predictor = Predictor(tracker_class(), lambda: [make_bucket([1, 2], {2: 1, 1: 2})], remove=True)
    _, backward = execute(predictor)
    assert backward[0]["outputs"]["out_obj_ids"].tolist() == [2]
    assert rows("remove_objects.after")[0]["state"]["conditioning_keys"] == [1]
    assert rows("reset_state.before", phase="reset_session")[0]["buckets"][0]["conditioning_keys"] == [1, 2]
    assert rows("reset_state.after", phase="reset_session")[0]["buckets"] == []
    prompts = rows("request.after", phase="add_prompt")
    assert [event["direction"] for event in prompts] == ["forward", "backward"]
    assert [event["prompt_text"] for event in prompts] == ["fixture text"] * 2
    assert rows("propagation.after", direction="backward")[0]["frames_yielded"] == 1
    assert not rows("tracker_propagation.error")


def test_unrelated_exception_and_file_guards(run, tracker_class):
    execute, rows, path = run
    error = ValueError("Unrelated fixture error")
    predictor = Predictor(tracker_class(), lambda: [make_bucket([1], {2: 1})], error=error)
    with pytest.raises(ValueError) as raised:
        execute(predictor)
    assert raised.value is error
    assert rows("propagation.error")[0]["error_message"] == str(error)
    assert rows("propagation.error")[0]["error_type"] == "ValueError"
    assert not rows("propagation.after", direction="backward")
    assert path.stat().st_mode & 0o777 == 0o600
    assert _sam_revision() == SAM_REVISION
    assert [row["sequence"] for row in rows()] == list(range(1, len(rows()) + 1))
    with pytest.raises(RuntimeError, match="already installed"):
        install(path)
    with pytest.raises(ValueError, match="Repair"):
        install(path, repair=True)
