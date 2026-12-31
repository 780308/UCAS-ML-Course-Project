"""Preserve a born track's mask-backed memory across a SAM3.1 removal."""

from functools import wraps
from pathlib import Path
from weakref import ref

from course_r15_sam import COND, _patch, _Trace, install as install_trace


NONCOND = "non_cond_frame_outputs"


class _Repair:
    def __init__(self, trace):
        self.trace = trace
        self.births = {}

    def instrument(self, stack, predictor):
        tracker = predictor.model.tracker.model
        _patch(stack, tracker, "add_new_masks", self.add_masks)
        _patch(stack, tracker, "remove_objects", self.remove_objects)
        self.trace.emit("repair.enabled", method="promote_survivor_birth_output")

    def in_backward_frame(self):
        return (
            self.trace.phase == "propagation"
            and self.trace.direction == "backward"
            and self.trace.actual_frame is not None
        )

    def add_masks(
        self, original, inference_state, frame_idx, obj_ids, masks,
        add_mask_to_memory=False, reconditioning=False,
    ):
        if self.in_backward_frame() and not reconditioning:
            before = set(inference_state["obj_ids"])
        else:
            before = None
        result = original(
            inference_state, frame_idx, obj_ids, masks,
            add_mask_to_memory=add_mask_to_memory, reconditioning=reconditioning,
        )
        if before is not None:
            born = set(inference_state["obj_ids"]).difference(before)
            if born:
                import torch

                bucket = self.trace.bucket(inference_state)["bucket"]
                for obj_id in born:
                    index = inference_state["obj_id_to_idx"][obj_id]
                    mask_input = inference_state["mask_inputs_per_obj"][index].get(frame_idx)
                    temporary = inference_state["temp_output_dict_per_obj"][index][NONCOND]
                    video_logits = temporary.get(frame_idx, {}).get("pred_masks_video_res")
                    if (
                        isinstance(mask_input, torch.Tensor)
                        and isinstance(video_logits, torch.Tensor)
                        and video_logits.is_floating_point()
                        and video_logits.shape == mask_input.shape
                    ):
                        self.births[bucket, obj_id] = (int(frame_idx), ref(mask_input), video_logits.dtype)
        return result

    def remove_objects(self, original, inference_state, obj_ids, *args, **kwargs):
        if not self.in_backward_frame() or not isinstance(obj_ids, (list, tuple, set)):
            return original(inference_state, obj_ids, *args, **kwargs)
        ids = inference_state["obj_ids"]
        output = inference_state["output_dict"]
        if len(ids) != 2 or len(obj_ids) != 1 or len(output[COND]) != 1:
            return original(inference_state, obj_ids, *args, **kwargs)
        removed = next(iter(obj_ids))
        if removed not in ids:
            return original(inference_state, obj_ids, *args, **kwargs)

        old_condition = next(iter(output[COND]))
        survivor = next(obj_id for obj_id in ids if obj_id != removed)
        index = inference_state["obj_id_to_idx"]
        mask_inputs = inference_state["mask_inputs_per_obj"]
        point_inputs = inference_state["point_inputs_per_obj"]

        def has_input(obj_id, frame):
            return frame in mask_inputs[index[obj_id]] or frame in point_inputs[index[obj_id]]

        if not has_input(removed, old_condition) or has_input(survivor, old_condition):
            return original(inference_state, obj_ids, *args, **kwargs)

        trace = self.trace
        before = trace.bucket(inference_state)
        birth_record = self.births.get((before["bucket"], survivor))
        birth = birth_record[0] if birth_record is not None else None
        first_condition = inference_state["first_ann_frame_idx"]
        details = dict(
            removed_object_id=int(removed),
            removed_object_index=int(index[removed]),
            survivor_object_id=int(survivor),
            removed_conditioning_index=int(old_condition),
            first_conditioning_index_before=int(first_condition) if first_condition is not None else None,
            birth_index=birth,
            birth_source_frame_id=trace.source_id(birth),
        )
        candidate, reason = self.candidate(
            inference_state, birth_record, old_condition, removed, survivor,
        )
        if reason is not None:
            trace.emit("repair.declined", state=before, reason=reason, **details)
            return original(inference_state, obj_ids, *args, **kwargs)
        born_output, input_mask, survivor_mask, survivor_score, positive_pixels, input_pixels = candidate
        details.update(
            mask_input_foreground_pixels=input_pixels,
            predicted_foreground_pixels=positive_pixels,
            stored_conditioning_object_index=int(index[survivor]),
            birth_mask_support_matches=True,
            input_mask_hw=list(input_mask.shape[-2:]),
            stored_mask_hw=list(survivor_mask.shape[-2:]),
        )
        consolidated = inference_state["consolidated_frame_inds"]
        if not (
            consolidated[COND] == {old_condition}
            and birth in consolidated[NONCOND]
            and birth not in consolidated[COND]
        ):
            trace.emit("repair.declined", state=before, reason="consolidated_keys", **details)
            return original(inference_state, obj_ids, *args, **kwargs)

        input_copy = input_mask.clone()
        mask_copy = survivor_mask.clone()
        score_copy = survivor_score.clone()
        trace.emit("repair.promotion.before", state=before, **details)
        # Preserve the encoded memory and its views. Stock removal slices their tensors
        # and remaps the surviving native ID to its new row.
        _move_to_conditioning(output, birth)
        for per_object in inference_state["output_dict_per_obj"].values():
            _move_to_conditioning(per_object, birth)
        consolidated[NONCOND].remove(birth)
        consolidated[COND].add(birth)
        trace.emit("repair.promotion.after", state=trace.bucket(inference_state), **details)

        result = original(inference_state, obj_ids, *args, **kwargs)
        survivor_view = inference_state["output_dict_per_obj"].get(0, {}).get(COND, {}).get(birth, {})
        same_values = (
            _same_tensor(input_copy, input_mask)
            and _same_tensor(mask_copy, born_output.get("pred_masks"))
            and _same_tensor(score_copy, born_output.get("object_score_logits"))
            and _same_tensor(mask_copy, survivor_view.get("pred_masks"))
            and _same_tensor(score_copy, survivor_view.get("object_score_logits"))
        )
        if not (
            inference_state["obj_ids"] == [survivor]
            and inference_state["obj_id_to_idx"] == {survivor: 0}
            and inference_state["obj_idx_to_id"] == {0: survivor}
            and inference_state["multiplex_state"].object_ids == [survivor]
            and output[COND].keys() == {birth}
            and consolidated[COND] == {birth}
            and birth not in output[NONCOND]
            and birth not in consolidated[NONCOND]
            and output[COND][birth] is born_output
            and born_output["local_obj_id_to_idx"] == {survivor: 0}
            and born_output["conditioning_objects"] == {0}
            and birth in inference_state["output_dict_per_obj"][0][COND]
            and inference_state["mask_inputs_per_obj"][0].get(birth) is input_mask
            and old_condition not in inference_state["mask_inputs_per_obj"][0]
            and old_condition not in inference_state["point_inputs_per_obj"][0]
            and same_values
        ):
            trace.emit(
                "repair.invalid_removal", state=trace.bucket(inference_state),
                survivor_values_unchanged=same_values, **details,
            )
            raise RuntimeError("SAM removal did not preserve the promoted survivor state")
        if inference_state["first_ann_frame_idx"] not in output[COND]:
            inference_state["first_ann_frame_idx"] = birth
        trace.emit(
            "repair.removal.after", state=trace.bucket(inference_state),
            first_conditioning_index_after=int(inference_state["first_ann_frame_idx"]),
            survivor_values_unchanged=same_values, **details,
        )
        return result

    def candidate(self, state, birth_record, old_condition, removed, survivor):
        frame = self.trace.actual_frame
        if birth_record is None or not frame < birth_record[0] < old_condition:
            return None, "survivor_birth_not_observed_in_reverse_order"
        birth, birth_mask_ref, video_logits_dtype = birth_record

        import torch
        from sam3.model.video_tracking_multiplex import NO_OBJ_SCORE

        index = state["obj_id_to_idx"]
        survivor_index = index[survivor]
        old_output = state["output_dict"][COND][old_condition]
        old_index = old_output.get("local_obj_id_to_idx", {}).get(removed)
        if not (
            index == {obj_id: i for i, obj_id in enumerate(state["obj_ids"])}
            and state["obj_idx_to_id"] == dict(enumerate(state["obj_ids"]))
            and state["multiplex_state"].object_ids == state["obj_ids"]
            and old_index == index[removed]
            and old_output.get("conditioning_objects") == {old_index}
        ):
            return None, "inconsistent_removed_conditioner_identity"
        mask_input = state["mask_inputs_per_obj"][survivor_index].get(birth)
        if (
            not isinstance(mask_input, torch.Tensor)
            or mask_input is not birth_mask_ref()
            or mask_input.dtype != torch.bool
            or mask_input.ndim != 4
            or mask_input.shape[:2] != (1, 1)
            or mask_input.shape[-2:] != (state["video_height"], state["video_width"])
            or birth in state["point_inputs_per_obj"][survivor_index]
            or birth in state["point_inputs_per_obj"][index[removed]]
            or birth in state["mask_inputs_per_obj"][index[removed]]
        ):
            return None, "missing_exclusive_survivor_mask_input"

        output = state["output_dict"][NONCOND].get(birth)
        if (
            output is None
            or output.get("local_obj_id_to_idx") != index
            or output.get("conditioning_objects") != {survivor_index}
            or output.get("maskmem_features") is None
            or not output.get("maskmem_pos_enc")
            or output.get("obj_ptr") is None
        ):
            return None, "missing_id_aligned_encoded_output"

        per_object = state["output_dict_per_obj"]
        if any(
            birth not in per_object[obj_index][NONCOND] or birth in per_object[obj_index][COND]
            for obj_index in index.values()
        ) or any(
            birth in temporary[COND] or birth in temporary[NONCOND]
            for temporary in state["temp_output_dict_per_obj"].values()
        ):
            return None, "inconsistent_per_object_views"

        pred_masks = output.get("pred_masks")
        scores = output.get("object_score_logits")
        stored = per_object[survivor_index][NONCOND][birth]
        if (
            not isinstance(pred_masks, torch.Tensor)
            or pred_masks.ndim != 4
            or pred_masks.shape[:2] != (len(index), 1)
            or not isinstance(scores, torch.Tensor)
            or scores.shape != (len(index), 1)
            or not isinstance(stored.get("pred_masks"), torch.Tensor)
            or not isinstance(stored.get("object_score_logits"), torch.Tensor)
        ):
            return None, "missing_survivor_output_rows"
        survivor_row = pred_masks[survivor_index:survivor_index + 1]
        survivor_score = scores[survivor_index:survivor_index + 1]
        if not (
            _same_tensor(survivor_row, stored["pred_masks"])
            and _same_tensor(survivor_score, stored["object_score_logits"])
        ):
            return None, "survivor_output_view_mismatch"

        input_pixels = int(torch.count_nonzero(mask_input).item())
        positive_pixels = int(torch.count_nonzero(survivor_row > 0).item())
        if not input_pixels or not positive_pixels:
            return None, "empty_survivor_mask"

        # SAM writes signed NO_OBJ_SCORE values on the video grid in add_new_masks.
        # Preflight uses bilinear interpolation with antialiasing for that temporary
        # video-resolution row, then casts to the consolidated mask's dtype.
        video_logits = torch.where(mask_input, -NO_OBJ_SCORE, NO_OBJ_SCORE).to(video_logits_dtype)
        if video_logits.shape[-2:] != survivor_row.shape[-2:]:
            video_logits = torch.nn.functional.interpolate(
                video_logits, size=survivor_row.shape[-2:], mode="bilinear",
                align_corners=False, antialias=True,
            )
        expected = video_logits.to(device=survivor_row.device, dtype=survivor_row.dtype) > 0
        if not torch.equal(expected, survivor_row > 0):
            return None, "birth_mask_spatial_mismatch"
        return (output, mask_input, survivor_row, survivor_score, positive_pixels, input_pixels), None


def _move_to_conditioning(views, frame):
    views[COND][frame] = views[NONCOND].pop(frame)


def _same_tensor(expected, actual):
    import torch

    return (
        isinstance(actual, torch.Tensor)
        and expected.dtype == actual.dtype
        and expected.device == actual.device
        and torch.equal(expected, actual)
    )


def install(path: str | Path, repair: bool = True):
    """Install the frozen trace and optionally repair one narrow removal pattern."""
    stop_trace = install_trace(path, repair=False)
    if not repair:
        return stop_trace

    from spatial_pipeline.modules import sam31

    traced_track = sam31.track_concepts

    @wraps(traced_track)
    def track(predictor, frames, concepts, masks_dir):
        instrument = _Trace.instrument

        def instrument_with_repair(trace, stack, active_predictor):
            instrument(trace, stack, active_predictor)
            _Repair(trace).instrument(stack, active_predictor)

        _Trace.instrument = instrument_with_repair
        try:
            return traced_track(predictor, frames, concepts, masks_dir)
        finally:
            _Trace.instrument = instrument

    def uninstall():
        if sam31.track_concepts is track:
            sam31.track_concepts = traced_track
        stop_trace()

    sam31.track_concepts = track
    return uninstall
