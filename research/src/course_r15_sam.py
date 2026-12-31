"""Process-local diagnostics for the pinned SAM 3.1 Object Multiplex tracker."""

from contextlib import ExitStack, contextmanager
from functools import partial, wraps
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns


SAM_REVISION = "931158ed160467ef343b345a2e7d6a413d61ac45"
COND = "cond_frame_outputs"


def _sam_revision():
    metadata = distribution("sam3").read_text("direct_url.json")
    return json.loads(metadata or "{}").get("vcs_info", {}).get("commit_id")


def _patch(stack, target, name, hook):
    original = getattr(target, name)
    attributes = vars(target)
    if name in attributes:
        stack.callback(setattr, target, name, attributes[name])
    else:
        stack.callback(delattr, target, name)
    setattr(target, name, wraps(original)(partial(hook, original)))


def _frame_keys(mapping):
    return sorted(int(key) for key in mapping) if mapping is not None else None


def _ids(values):
    return [int(value) for value in values] if values is not None else None


def _public_ids(response):
    outputs = response.get("outputs")
    return _ids(outputs.get("out_obj_ids")) if outputs is not None else None


class _Trace:
    def __init__(self, write, frames):
        self.write = write
        self.source_frame_ids = [int(frame.frame_id) for frame in frames.frames]
        self.bucket_numbers = {}
        self.next_bucket = 1
        self.prompt_call = 0
        self.anchor = None
        self.direction = None
        self.next_direction = "forward"
        self.phase = None
        self.actual_frame = None
        self.last_inference_frame = None

    def source_id(self, index):
        if index is not None and 0 <= index < len(self.source_frame_ids):
            return self.source_frame_ids[index]
        return None

    def emit(self, event, *, frame=None, **details):
        if frame is None:
            frame = self.actual_frame
        if frame is not None:
            frame = int(frame)
        self.write(
            event,
            phase=self.phase,
            direction=self.direction,
            prompt_call=self.prompt_call or None,
            anchor_index=self.anchor,
            anchor_source_frame_id=self.source_id(self.anchor),
            frame_index=frame,
            source_frame_id=self.source_id(frame),
            last_inference_frame_index=self.last_inference_frame,
            **details,
        )

    @contextmanager
    def span(self, event, snapshot):
        self.emit(f"{event}.before", **snapshot())
        completed = False
        try:
            yield
            completed = True
        finally:
            if completed:
                self.emit(f"{event}.after", **snapshot())
            else:
                error = sys.exception()
                try:
                    self.emit(
                        f"{event}.error",
                        error_type=type(error).__name__,
                        error_message=str(error),
                        **snapshot(),
                    )
                except OSError as trace_error:
                    error.add_note(f"SAM trace write failed: {trace_error}")

    def bucket(self, state):
        handle = id(state)
        if handle not in self.bucket_numbers:
            self.bucket_numbers[handle] = self.next_bucket
            self.next_bucket += 1
        return {
            "bucket": self.bucket_numbers[handle],
            "object_ids": _ids(state.get("obj_ids")),
            "conditioning_keys": _frame_keys(state.get("output_dict", {}).get(COND)),
            "consolidated_conditioning_keys": _frame_keys(
                state.get("consolidated_frame_inds", {}).get(COND)
            ),
        }

    def buckets(self, states):
        return [self.bucket(state) for state in states]

    def session(self, state):
        return self.buckets(state.get("sam2_inference_states", ())) if state is not None else None

    def instrument(self, stack, predictor):
        model = predictor.model
        tracker = model.tracker.model
        _patch(stack, predictor, "handle_request", partial(self.request, predictor))
        _patch(stack, predictor, "handle_stream_request", partial(self.stream, predictor))
        _patch(stack, model, "reset_state", self.reset_state)
        _patch(stack, model, "_run_single_frame_inference", self.inference)
        _patch(stack, model, "_propogate_tracker_one_frame_local_gpu", self.local_frame)
        _patch(stack, model, "_tracker_remove_objects", self.remove_buckets)
        _patch(stack, tracker, "remove_objects", self.remove_objects)
        _patch(stack, tracker, "clear_all_points_in_frame", self.clear_frame_input)
        _patch(stack, tracker, "propagate_in_video", self.tracker_stream)

    def session_state(self, predictor, session_id):
        entry = predictor._all_inference_states.get(session_id)
        return self.session(entry["state"]) if entry is not None else None

    def request(self, predictor, original, request):
        kind = request.get("type")
        session_id = request.get("session_id")
        details = {}
        frame = request.get("frame_index")
        if kind == "add_prompt":
            self.prompt_call += 1
            self.anchor = int(frame) if frame is not None else None
            self.direction = self.next_direction
            details["prompt_text"] = request.get("text")
        elif kind == "reset_session":
            details["next_direction"] = self.next_direction
        elif kind == "remove_object":
            details["removed_object_ids"] = [int(request["obj_id"])]

        phase, self.phase = self.phase, kind
        try:
            with self.span(
                "request",
                lambda: dict(
                    frame=frame,
                    buckets=self.session_state(predictor, session_id),
                    **details,
                ),
            ):
                result = original(request)
                if kind == "start_session":
                    session_id = result["session_id"]
                elif kind in ("add_prompt", "remove_object"):
                    frame = result.get("frame_index", frame)
                    details["output_object_ids"] = _public_ids(result)
                return result
        finally:
            self.phase = phase

    def stream(self, predictor, original, request):
        phase, self.phase = self.phase, "propagation"
        self.direction = request.get("propagation_direction", "both")
        start = request.get("start_frame_index")
        if start is not None:
            self.anchor = int(start)
        self.last_inference_frame = None
        session_id = request.get("session_id")
        produced = 0
        try:
            with self.span(
                "propagation",
                lambda: dict(
                    frames_yielded=produced,
                    buckets=self.session_state(predictor, session_id),
                ),
            ):
                for result in original(request):
                    produced += 1
                    self.emit(
                        "propagation.yield",
                        frame=result["frame_index"],
                        output_object_ids=_public_ids(result),
                    )
                    yield result
            self.next_direction = (
                "backward" if self.direction == "forward" and self.anchor else "forward"
            )
        finally:
            self.phase = phase

    def reset_state(self, original, inference_state):
        with self.span(
            "reset_state",
            lambda: dict(buckets=self.session(inference_state), next_direction=self.next_direction),
        ):
            result = original(inference_state)
            self.bucket_numbers.clear()
            return result

    def inference(self, original, inference_state, frame_idx, reverse, *args, **kwargs):
        self.last_inference_frame = int(frame_idx)
        frame, self.actual_frame = self.actual_frame, self.last_inference_frame
        try:
            with self.span(
                "frame_inference",
                lambda: dict(reverse=bool(reverse), buckets=self.session(inference_state)),
            ):
                return original(inference_state, frame_idx, reverse, *args, **kwargs)
        finally:
            self.actual_frame = frame

    def local_frame(self, original, inference_states, frame_idx, reverse, *args, **kwargs):
        def snapshot():
            buckets = self.buckets(inference_states)
            return {
                "frame": frame_idx,
                "reverse": bool(reverse),
                "buckets": buckets,
                # SAM3 skips precisely these buckets before calling the inner generator.
                "empty_buckets": [
                    state["bucket"] for state in buckets if state["object_ids"] == []
                ],
            }

        with self.span("local_propagation", snapshot):
            return original(inference_states, frame_idx, reverse, *args, **kwargs)

    def remove_buckets(self, original, tracker_states_local, obj_ids):
        before = {id(state) for state in tracker_states_local}
        with self.span(
            "remove_buckets",
            lambda: dict(
                removed_object_ids=_ids(obj_ids),
                buckets=self.buckets(tracker_states_local),
            ),
        ):
            result = original(tracker_states_local, obj_ids)
        for handle in before.difference(id(state) for state in tracker_states_local):
            self.bucket_numbers.pop(handle, None)
        return result

    def remove_objects(self, original, inference_state, obj_ids, *args, **kwargs):
        def snapshot():
            # Do not consume an iterator merely to log its contents.
            removed = _ids(obj_ids) if isinstance(obj_ids, (list, tuple, set)) else None
            return {"state": self.bucket(inference_state), "removed_object_ids": removed}

        with self.span("remove_objects", snapshot):
            return original(inference_state, obj_ids, *args, **kwargs)

    def clear_frame_input(self, original, inference_state, frame_idx, obj_id, *args, **kwargs):
        with self.span(
            "clear_frame_input",
            lambda: dict(
                conditioning_frame_index=int(frame_idx),
                conditioning_source_frame_id=self.source_id(int(frame_idx)),
                removed_object_ids=[int(obj_id)],
                state=self.bucket(inference_state),
            ),
        ):
            return original(inference_state, frame_idx, obj_id, *args, **kwargs)

    def tracker_stream(
        self, original, inference_state, start_frame_idx, max_frame_num_to_track, reverse,
        *args, **kwargs,
    ):
        with self.span(
            "tracker_propagation",
            lambda: dict(
                frame=start_frame_idx, reverse=bool(reverse), state=self.bucket(inference_state)
            ),
        ):
            yield from original(
                inference_state, start_frame_idx, max_frame_num_to_track, reverse, *args, **kwargs
            )


def install(path: str | Path, repair: bool = False):
    """Trace the next teacher tracking call(s) in this process to a new private JSONL file.

    Call before running the teacher worker. The returned callable uninstalls the hook
    and closes the line-buffered trace if the process will continue after the replay.
    """
    if repair:
        raise ValueError("Repair is not enabled for the diagnostic replay")
    if _sam_revision() != SAM_REVISION:
        raise RuntimeError(f"SAM trace requires the installed SAM3 revision {SAM_REVISION}")

    from spatial_pipeline.modules import sam31

    original = sam31.track_concepts
    if getattr(original, "__course_r15_sam_trace__", False):
        raise RuntimeError("SAM trace is already installed in this process")

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    stream = os.fdopen(fd, "w", encoding="utf-8", buffering=1)
    sequence = 0
    tracking_call = 0

    def write(event, **details):
        nonlocal sequence
        sequence += 1
        stream.write(
            json.dumps(
                dict(
                    event=event,
                    sequence=sequence,
                    monotonic_ns=monotonic_ns(),
                    tracking_call=tracking_call or None,
                    **details,
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )

    @wraps(original)
    def track(predictor, frames, concepts, masks_dir):
        nonlocal tracking_call
        tracking_call += 1
        trace = _Trace(write, frames)
        with ExitStack() as stack:
            trace.instrument(stack, predictor)
            with trace.span("track_concepts", lambda: {}):
                return original(predictor, frames, concepts, masks_dir)

    def uninstall():
        if sam31.track_concepts is track:
            sam31.track_concepts = original
        stream.close()

    try:
        write("installed", sam_revision=SAM_REVISION, repair=repair)
    except OSError:
        stream.close()
        raise
    track.__course_r15_sam_trace__ = True
    sam31.track_concepts = track
    return uninstall
