"""Create and verify exact, private RGB derivatives and unmarked review sheets."""

from contextlib import ExitStack
from fractions import Fraction
from hashlib import sha256

import av
from PIL import Image, ImageDraw

from course_r16_counts import EVAL_FRAMES
from course_r18_geometry import CROPS, SHORT_FRAMES
from spatial_pipeline.qa.dataset import file_sha256

RATE = 15
SOURCE_FRAMES = 450
REVIEW_SIZE = (684, 384)


def decoded(container):
    if len(container.streams.video) != 1:
        raise ValueError("Expected exactly one video stream")
    stream = container.streams.video[0]
    if stream.average_rate != RATE:
        raise ValueError("Unexpected derivative or parent frame rate")
    stream.thread_count = 1
    for index, frame in enumerate(container.decode(stream)):
        if (
            frame.pts is None or frame.pts * frame.time_base != Fraction(index, RATE)
            or frame.is_corrupt
        ):
            raise ValueError("Unexpected display-clock position or corrupt decoded frame")
        yield index, frame


def crop_stream(stack, path, shape):
    if path.exists():
        raise FileExistsError(path)
    container = stack.enter_context(av.open(str(path), mode="w"))
    stream = container.add_stream("libx264rgb", rate=RATE)
    stream.width, stream.height = shape
    stream.pix_fmt = "rgb24"
    stream.thread_count = 1
    stream.options = {"crf": "0", "preset": "ultrafast"}
    return container, stream


def verify_crop(path, expected, shape):
    hashes = []
    with av.open(str(path)) as container:
        if container.streams.audio:
            raise ValueError("Expected an RGB-only derivative")
        for _, frame in decoded(container):
            if (frame.width, frame.height) != shape:
                raise ValueError("Derivative raster size changed")
            hashes.append(sha256(frame.to_ndarray(format="rgb24")).hexdigest())
    if hashes != expected:
        raise ValueError("Derivative failed full decoded RGB verification")
    return {
        "decoded_frames": len(hashes),
        "file_sha256": file_sha256(path),
        "ordered_rgb_sha256": sha256("".join(hashes).encode()).hexdigest(),
    }


def build_media(parent, out, *, required_shape=(1280, 720)):
    anchors = dict(fixed_30s=EVAL_FRAMES)
    for index, (first, _) in enumerate(CROPS, 1):
        anchors[f"b5_{index}"] = tuple(first + value for value in SHORT_FRAMES)
    requested = set().union(*anchors.values())
    images = {}
    crop_paths = [out / f"view-{index}.mp4" for index in range(1, len(CROPS) + 1)]
    hashes = [[] for _ in CROPS]
    count = 0
    with ExitStack() as stack:
        source = stack.enter_context(av.open(str(parent)))
        streams = [crop_stream(stack, path, required_shape) for path in crop_paths]
        for index, frame in decoded(source):
            count += 1
            if (frame.width, frame.height) != required_shape:
                raise ValueError("Parent raster changed")
            crop_index = next((i for i, (a, b) in enumerate(CROPS) if a <= index <= b), None)
            if crop_index is None and index not in requested:
                continue
            pixels = frame.to_ndarray(format="rgb24")
            if index in requested:
                images[index] = pixels
            if crop_index is not None:
                container, stream = streams[crop_index]
                copy = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                copy.pts = index - CROPS[crop_index][0]
                copy.time_base = Fraction(1, RATE)
                container.mux(stream.encode(copy))
                hashes[crop_index].append(sha256(pixels).hexdigest())
        if count != SOURCE_FRAMES or images.keys() != requested:
            raise ValueError("Parent does not cover the 450-frame review plan")
        for container, stream in streams:
            container.mux(stream.encode())

    checked = [
        verify_crop(path, expected, required_shape)
        for path, expected in zip(crop_paths, hashes, strict=True)
    ]
    sheets = {}
    for name, parent_ids in anchors.items():
        origin = 0 if name == "fixed_30s" else parent_ids[0]
        local_ids = [index - origin for index in parent_ids]
        sheets[name] = review_sheets(out, name, parent_ids, local_ids, images)
    return crop_paths, images, sheets, checked


def review_sheets(out, name, parent_ids, local_ids, images):
    width, height = REVIEW_SIZE
    gap = 8
    label = 22
    paths = []
    for start in (0, 4):
        page = Image.new("RGB", (2 * width + gap, 2 * (height + label) + gap), "#171717")
        draw = ImageDraw.Draw(page)
        for offset, index in enumerate(range(start, start + 4)):
            x = offset % 2 * (width + gap)
            y = offset // 2 * (height + label + gap)
            rgb = Image.fromarray(images[parent_ids[index]])
            page.paste(rgb.resize(REVIEW_SIZE, Image.Resampling.LANCZOS), (x, y))
            draw.text((x + 6, y + height + 4), f"{local_ids[index] / RATE:.3f} s", fill="white")
        path = out / f"{name}-images-{start // 4 + 1}.png"
        with path.open("xb") as output:
            page.save(output, format="PNG", compress_level=3)
        paths.append(str(path))
    return paths
