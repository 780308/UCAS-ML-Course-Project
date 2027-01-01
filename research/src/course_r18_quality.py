"""Deterministic, answer-preserving QC and redundancy cuts for unmodified M0 records."""

from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.geometry import (
    RejectedCandidate, surface_distance, surface_points,
)
from spatial_pipeline.qa.source import load_mask


def distance_probe(depth, masks, inverse, config=None):
    """Check sensitivity of the teacher minimum separation without changing the label."""
    config = config or QAConfig()
    if len(masks) != 2 or np.any(masks[0] & masks[1]):
        return {"stable": False, "reason": "overlapping_support"}
    distances = []
    for radius in range(3):
        trees = []
        for mask in masks:
            keep = mask
            if radius:
                keep = binary_erosion(mask, structure=np.ones((3, 3)), iterations=radius)
                data = depth[keep]
                z = data[np.isfinite(data) & (data > 0)]
                if not len(z):
                    return {"stable": False, "reason": "empty_after_erosion"}
                low, high = np.percentile(z, [1, 99])
                keep &= (depth >= low) & (depth <= high)
                if keep.sum() < len(data) * config.min_valid_depth_fraction:
                    return {"stable": False, "reason": "insufficient_trimmed_support"}
            try:
                points = surface_points(depth, keep, inverse, config)
            except RejectedCandidate:
                return {"stable": False, "reason": "insufficient_depth"}
            trees.append(cKDTree(points))
        distances.append(float(surface_distance(*trees)[0]))
    if not all(np.isfinite(d) and d > 0 for d in distances):
        return {"stable": False, "reason": "nonpositive_distance"}
    drift = max(abs(d - distances[0]) / distances[0] for d in distances[1:])
    return {"stable": drift <= 0.15, "distances": distances, "change": drift,
            "reason": "ok" if drift <= 0.15 else "unstable_minimum"}


def check_distance(clip, row):
    meta = row["metadata"]
    index, = meta["frame_ids"]
    frame = clip.frames[index]
    masks = {t.object_id: ob.mask for t, ob in clip.visible[index]}
    return distance_probe(np.load(frame.depth, mmap_mode="r", allow_pickle=False),
                          [load_mask(masks[k]) for k in meta["object_ids"]],
                          frame.inverse_intrinsics)


def overlap(a, b):
    """Positive-length overlap covering at least half the shorter time window."""
    if min(a[1]-a[0], b[1]-b[0]) <= 0:
        raise ValueError("Nonpositive motion window")
    return 2 * (min(a[1], b[1])-max(a[0], b[0])) >= min(a[1]-a[0], b[1]-b[0])


def reason(row):
    if row["held"]:
        return "held"
    if row["prior"] in ("U", "C", "X"):
        return "prior_unresolved_or_defect"
    if not row["timed"]:
        return "outside"
    if row["unknown"]:
        return "unknown"
    if set(row["risk"]) - {"edge"}:
        return "geometric_or_mask_risk"
    if row["task"] == "T1" and not row["distance"].get("stable", False):
        return "distance_unstable"
    if row["task"] == "T3" and row["pair"] != "continuous":
        return "unconfirmed_span"
    return "eligible"


def rank(prefix, item):
    return sha256((prefix + item["id"]).encode()).hexdigest()


def choose(rows, limit=1):
    """Consume screened, deduplicated records. This function cannot grant Silver."""
    if limit not in (1, 2, 3) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid cap or duplicate ID")
    accepted = []
    states = {}
    used = Counter()
    windows = defaultdict(list)
    semantics = set()
    for r in sorted(rows, key=lambda r: ("edge" in r["risk"], rank("r18-c|", r))):
        key = r["id"]
        tag = reason(r)
        if tag != "eligible":
            states[key] = tag
            continue
        role = (r["source"], r["task"], tuple(r["roles"]))
        query = (*role, tuple(r["interval"]))
        unit = (r["source"], r["task"], r["unit"])
        if query in semantics:
            states[key] = "same_semantics"
        elif used[unit] >= limit:
            states[key] = "reused_unit"
        elif r["task"] == "T3" and any(overlap(r["interval"], x) for x in windows[role]):
            states[key] = "similar_motion"
        else:
            semantics.add(query)
            used[unit] += 1
            windows[role].append(r["interval"])
            accepted.append(key)
            states[key] = "pending_audit"
    return accepted, states


def first_draw(rows):
    selected, states = choose(rows)
    pool = set(selected)
    ordered = sorted(rows, key=lambda r: rank("r18-w1|",r))
    main = [r["id"] for r in ordered if r["id"] in pool][:4]
    edge = [r["id"] for r in ordered if r["id"] in pool - set(main)
            and "edge" in r["risk"]][:2]
    shadow = [r["id"] for r in ordered if states[r["id"]] in
              ("outside", "geometric_or_mask_risk", "distance_unstable", "unconfirmed_span")][:2]
    return {"general": main, "edge": edge, "shadow": shadow}
