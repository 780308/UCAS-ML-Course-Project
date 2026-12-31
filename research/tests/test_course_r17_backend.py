"""Test checkpoint defaults and dispatch evidence on synthetic configurations."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from transformers import GenerationConfig
from transformers.generation.utils import GenerationMixin
from course_r16_vlm import generation_config
from course_r17_backend import check_dispatch, greedy, worker_source


@pytest.mark.parametrize("version,original", [("4.37.0", False), ("4.56.0", True)])
@pytest.mark.parametrize("stress", [True, False])
def test_native_resolver(monkeypatch, version, original, stress):
    class Backend(GenerationMixin):
        generation_config = GenerationConfig(
            do_sample=True, transformers_version=version, eos_token_id=[7, 8]
        )
    model = Backend()
    requested = generation_config(model, stress)
    assert requested.do_sample is False
    assert model._prepare_generation_config(requested, None)[0].do_sample is original

    def dispatch(self, generation_config, use_model_defaults, do_sample):
        assert use_model_defaults is False and do_sample is False
        resolved, _ = self._prepare_generation_config(
            generation_config, use_model_defaults, do_sample=do_sample)
        assert resolved.eos_token_id == [7, 8]
        return resolved.get_generation_mode().value

    monkeypatch.setattr(GenerationMixin, "generate", dispatch)
    log = []
    ident = "stress" if stress else "instruction"
    assert greedy(model, {}, requested, log, ident) == "greedy_search"
    assert model.generation_config.do_sample is True
    assert "_prepare_generation_config" not in vars(model)
    info = dict(smoke=True, prepare_only=False, effective_generation=log)
    check_dispatch(info, [{"id": ident}], True)
    with pytest.raises(ValueError):
        check_dispatch({}, [{"id": ident}], True)
    log[0]["do_sample"] = True
    with pytest.raises(ValueError):
        check_dispatch(info, [{"id": ident}], True)


def test_fail_closed(monkeypatch):
    model = GenerationMixin()
    config = GenerationConfig(do_sample=True, transformers_version="4.56.0")
    model.generation_config = config
    def invalid(self, **kwargs):
        return self._prepare_generation_config(config)
    monkeypatch.setattr(GenerationMixin, "generate", invalid)
    with pytest.raises(ValueError, match="Unexpected resolved"):
        greedy(model, {}, config, [], "test")
    monkeypatch.setattr(GenerationMixin, "generate", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="dispatch"):
        greedy(model, {}, config, [], "test")
    with pytest.raises(ValueError, match="backend"):
        greedy(SimpleNamespace(generate=lambda: None), {}, config, [], "test")


def test_single_insertion():
    src = (Path(__file__).parents[1]/"src/course_r16_vlm.py").read_text()
    compile(worker_source(src), "<memory>", "exec")
    with pytest.raises(ValueError):
        worker_source(src + src)
