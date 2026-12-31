"""CPU checks for the r16 request, grid and generation boundaries."""

import json
from types import SimpleNamespace

from PIL import Image
import pytest

from course_r16_vlm import (
    MAX_INPUT,
    MAX_NEW,
    check_smoke,
    generation_config,
    grid_summary,
    open_images,
    read_requests,
    render,
)


class Array:
    def __init__(self, data):
        self.data = data

    def tolist(self):
        return self.data


@pytest.fixture
def processor():
    return SimpleNamespace(
        image_token="<|image_pad|>",
        image_token_id=9,
        image_processor=SimpleNamespace(patch_size=14, merge_size=2),
    )


@pytest.fixture
def inputs():
    return SimpleNamespace(
        image_grid_thw=Array([[1, 2, 4], [1, 2, 2]]),
        pixel_values=SimpleNamespace(shape=[12, 1]),
        input_ids=Array([[0, 9, 9, 0, 9, 0]]),
        attention_mask=Array([[1] * 6]),
    )


def test_read_requests_preserves_order_and_hashes_png(tmp_path):
    image = tmp_path / "test.png"
    Image.new("RGB", (8, 7), "red").save(image)
    path = tmp_path / "requests.json"
    raw = [
        {"id": key, "images": [str(image)], "prompt": "Inspect the image."}
        for key in ("b", "a")
    ]
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert read_requests(path) == raw
    images, hashes = open_images(raw[0]["images"])
    assert images[0].size == (8, 7)
    assert images[0].getpixel((3, 3)) == (255, 0, 0)
    assert len(hashes[0]) == 64


def test_request_rejects_duplicate_id_and_key(tmp_path):
    path = tmp_path / "requests.json"
    row = {"id": "same", "images": ["/example/test.png"], "prompt": "Test."}
    path.write_text(json.dumps([row, row]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate request ID"):
        read_requests(path)
    path.write_text('{"id":"a","id":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        read_requests(path)


def test_render_rejects_missing_or_extra_image_placeholders(processor):
    processor.apply_chat_template = lambda *a, **k: "prefix<|image_pad|>suffix"
    assert render(processor, "", "Question", 1) == "prefix<|image_pad|>suffix"
    with pytest.raises(ValueError, match="Unexpected template image"):
        render(processor, "", "Question", 2)


def test_grid_metadata_uses_order_and_native_patch_sizes(processor, inputs):
    images = [Image.new("RGB", (56, 28)), Image.new("RGB", (26, 29))]
    result = grid_summary(processor, inputs, images)
    assert result["source_image_wh"] == [[56, 28], [26, 29]]
    assert result["processed_image_wh"] == [[56, 28], [28, 28]]
    assert result["visual_tokens_per_image"] == [2, 1]
    assert result["fits"]
    inputs.input_ids = Array([[0, 9, 0, 9, 9, 0]])
    with pytest.raises(ValueError, match="grids in order"):
        grid_summary(processor, inputs, images)


def test_token_width_preserved_at_and_above_limit(processor, inputs):
    images = [Image.new("RGB", (56, 28)), Image.new("RGB", (28, 28))]
    for width in (MAX_INPUT, MAX_INPUT + 1):
        inputs.input_ids = Array([[0, 9, 9, 0, 9] + [0] * (width - 5)])
        inputs.attention_mask = Array([[1] * width])
        summary = grid_summary(processor, inputs, images)
        assert summary["input_tokens"] == width
        assert summary["fits"] == (width == MAX_INPUT)


def test_generation_only_forces_length_in_synthetic_stress():
    model = SimpleNamespace(generation_config=SimpleNamespace(do_sample=True))
    assert generation_config(model, False).min_new_tokens == 0
    stress = generation_config(model, True)
    assert stress.min_new_tokens == stress.max_new_tokens == MAX_NEW
    assert stress.num_beams == 1 and not stress.do_sample
    assert model.generation_config.do_sample is True


def test_smoke_requires_visual_correctness_and_length():
    rows = [
        {"id": "instruction", "text": '```json\n{"color":"red"}\n```', "finish": "stop"},
        {"id": "stress", "input_tokens": 3550, "new_tokens": MAX_NEW},
    ]
    check_smoke(rows)
    rows[1]["new_tokens"] -= 1
    with pytest.raises(ValueError, match="required length"):
        check_smoke(rows)
    rows[0]["text"] = '{"color":"green"}'
    with pytest.raises(ValueError, match="Synthetic visual instruction failed"):
        check_smoke(rows)
