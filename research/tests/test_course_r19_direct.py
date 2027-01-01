"""Clock and support controls for the direct supplemental checks."""

import numpy as np
from course_r19_direct import bracket, directions


def motion(first, last):
    meta = dict(frame_ids=list(range(first, last+1, 15)), object_ids=["one"])
    return dict(task="T3", metadata=meta, video_path="synthetic")


def test_interruption_must_be_strictly_outside():
    points = set(range(0, 450, 3))
    item = motion(165, 210)
    assert bracket(item, "interrupted", points - {129})
    assert not bracket(item, "interrupted", points)
    for t in (165, 168, 192, 210):
        assert not bracket(item, "interrupted", points - {129, t})
    assert not bracket(motion(135, 180), "interrupted", points - {129})


def test_right_boundary_must_not_hide_an_earlier_loss():
    points = set(range(0, 450, 3))
    item = motion(360, 405)
    assert bracket(item, "boundary", points)
    assert not bracket(item, "boundary", points-{447})
    assert not bracket(item, "boundary", points-{321})
    assert not bracket(item, "interrupted", points-{321})
    assert not bracket(motion(330, 375), "boundary", points)


def test_independent_cores_and_original_direction():
    masks = np.zeros((3, 80, 80), dtype=bool)
    depth = np.ones((80, 80))
    for i, (x, y, z) in enumerate([(8, 8, 1), (8, 34, 4), (50, 8, 2)]):
        masks[i, y:y+16, x:x+16] = True
        depth[y:y+16, x:x+16] = z
    inv = np.array([[0.02, 0., -0.31], [0., 0.02, -0.31], [0., 0., 1.]])
    assert directions(masks, depth, inv, "front-right")
    assert not directions(masks, depth, inv, "front-left")
    masks[2] |= masks[0]
    assert not directions(masks, depth, inv, "front-right")


def test_no_frame_zero_bracket_and_invalid_status():
    assert not bracket(motion(0, 45), "interrupted", set(range(0, 450, 3)))
    assert not bracket(motion(150, 210), "unknown", set())
