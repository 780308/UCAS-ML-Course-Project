"""Outer checks for frozen study identity and the six registered r16 positions.

These wrappers were added after the synthetic walkthrough. Store the returned
pins outside the review folder before allowing a reader to see any materials.
"""

from hashlib import sha256

from course_r15_reference import require
from course_r16_blind import commitment, lock, ready
from course_r16_counts import canonical, position_index, score


def prepare_review(study, sources, stage, folder, previous=None):
    before = commitment(study, sources)
    images = ready(study, sources, stage, folder, previous)
    require(commitment(study, sources) == before, "Study changed during rendering")
    return before, images


def seal_review(study, sources, stage, folder, pins, answers, private, prior=None):
    original, images = pins
    require(commitment(study, sources) == original, "Review assignment changed")
    return lock(study, sources, stage, folder, images, answers, private, prior)


def registration_pin(registry):
    """Hash a complete private list of slot, source and provisional block."""
    require(
        [p["slot"] for p in registry] == list(range(1, 7))
        and len(position_index(registry)) == 6
        and len({p["block"] for p in registry}) == 5,
        "Expected six original positions in five blocks",
    )
    return sha256(canonical(registry)).hexdigest()


def registered_score(registry, pin, completed, selected, ratings):
    """Keep unfinished positions in the denominator, including trailing ones."""
    require(registration_pin(registry) == pin, "Changed allocation")
    slots = {p["slot"]: p["source"] for p in registry}
    require(
        all(
            type(slot) is int and slot in slots and slots[slot] == source
            for slot, source in completed.items()
        ),
        "Wrong completed source",
    )
    positions = [{**p, "source": completed.get(p["slot"])} for p in registry]
    return score(selected, ratings, positions)
