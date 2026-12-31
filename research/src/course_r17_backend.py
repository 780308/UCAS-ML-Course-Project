"""Enforce deterministic decoding for both verifier families under Transformers 4.57.6."""
from unittest.mock import patch


def greedy(model, inputs, config, ledger, case_id):
    """Record the resolved mode inside generate, before any tokens can be produced."""
    from transformers.generation.configuration_utils import GenerationMode
    from transformers.generation.utils import GenerationMixin

    if any(getattr(type(model), key, None) is not getattr(GenerationMixin, key)
           for key in ("generate", "_prepare_generation_config", "_sample")):
        raise ValueError("Unexpected generation backend")
    resolver = model._prepare_generation_config
    records = []

    def checked(*args, **kwargs):
        effective, rest = resolver(*args, **kwargs)
        mode = effective.get_generation_mode()
        if (
            records
            or mode is not GenerationMode.GREEDY_SEARCH
            or effective.do_sample is not False
            or effective.num_beams != 1
            or effective.max_new_tokens != 512
            or effective.min_new_tokens != config.min_new_tokens
            or effective.repetition_penalty != 1.0
        ):
            raise ValueError("Unexpected resolved generation mode or budget")
        records.append(dict(id=case_id, mode=mode.value, do_sample=effective.do_sample,
                            beams=effective.num_beams, minimum=effective.min_new_tokens,
                            maximum=effective.max_new_tokens))
        return effective, rest

    with patch.object(model, "_prepare_generation_config", new=checked):
        output = model.generate(
            **inputs, generation_config=config, use_model_defaults=False, do_sample=False
        )
    if len(records) != 1:
        raise ValueError("No authenticated generation dispatch")
    ledger.extend(records)
    return output


def check_dispatch(metrics, requests, smoke):
    expected = [dict(id=row["id"], mode="greedy_search", do_sample=False, beams=1,
                     minimum=512 if smoke and row["id"] == "stress" else 0,
                     maximum=512) for row in requests]
    if (
        not requests
        or metrics.get("smoke") is not smoke
        or metrics.get("prepare_only") is not False
        or metrics.get("effective_generation") != expected
        or any(r["do_sample"] is not False for r in metrics["effective_generation"])
    ):
        raise ValueError("Missing or incorrect greedy dispatch receipts")


def worker_source(registered):
    """Return an adapted private program without modifying the historical source."""
    target = "output = model.generate(**inputs, generation_config=config)"
    if registered.count(target) != 1:
        raise ValueError("Unknown generation site")
    return registered.replace(
        target,
        'from course_r17_backend import greedy\n'
        '                output = greedy(model, inputs, config, '
        'metrics.setdefault("effective_generation", []), request["id"])'
    )
