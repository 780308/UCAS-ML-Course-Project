"""Paired capability scores for two frozen annotation proposals."""

from collections import Counter
from math import comb
import json

CATEGORY = frozenset("PERSON VEHICLE BICYCLE BOAT ANIMAL BUILDING TREE_OR_PLANT SIGN STREET_FIXTURE SCULPTURE OTHER".split())
PHYSICAL = frozenset({"REAL","DEPICTION","NEITHER"})
BIND = {"within_frame","cross_frame"}
DESCRIPTION = {"unique","nonunique","false","rival","invalid","abstain"}


def choices(case):
    if case["task"] == "category":
        return CATEGORY
    if case["task"] == "physical_entity":
        return PHYSICAL
    if case["task"] in BIND:
        return frozenset([*case["letters"], "NONE"])
    if case["task"] != "appearance":
        raise ValueError("Unknown task")
    return None


def _pairs(entries):
    record = dict(entries)
    if len(record) != len(entries):
        raise ValueError("Duplicate field")
    return record


def raw_answer(case, text):
    try:
        obj = json.loads(text, object_pairs_hook=_pairs)
    except (ValueError,TypeError):
        return None
    if (not isinstance(obj,dict) or set(obj) != {"answer"}
            or not isinstance(obj["answer"],str) or not obj["answer"].strip()):
        return None
    answer = obj["answer"].strip()
    allowed = choices(case)
    if answer.upper() == "UNKNOWN":
        return "UNKNOWN"
    if allowed is None:
        return answer if len(answer.split()) <= 18 else None
    return answer.upper() if answer.upper() in allowed else None


def classify(case, refs, texts, description=None):
    """Description judgments are from a separate reader after both reference locks."""
    if len(refs) != 2 or len(texts) != 2 or any(not isinstance(v,str) or not v.strip() for v in refs):
        raise ValueError("Incomplete pair")
    answers = [raw_answer(case,t) for t in texts]
    allowed = choices(case)
    task = case["task"]
    valid = all(r.strip().upper()!="UNKNOWN" for r in refs)
    if allowed is not None:
        refs = [r.strip().upper() for r in refs]
        if any(a not in allowed | {"UNKNOWN"} for a in refs):
            raise ValueError("Invalid reference option")
        valid &= refs[0] == refs[1]
    elif valid:
        if not isinstance(description,dict) or type(description.get("reference")) is not bool:
            raise ValueError("Missing blinded description adjudication")
        valid = description["reference"]
    scores = []
    for i, text in enumerate(answers):
        if text is None:
            tag = "invalid"
        elif text == "UNKNOWN":
            tag = "abstain"
        elif not valid:
            tag = "unresolved"
        elif allowed is None:
            tag = description["findings"][i]
            if tag not in DESCRIPTION - {"invalid","abstain"}:
                raise ValueError("Invalid description judgment")
        else:
            tag = "correct" if text == refs[0] else "incorrect"
        severe = valid and (tag == "rival" or (tag == "incorrect" and (
            (task in BIND and text != "NONE") or
            (task == "physical_entity" and text == "REAL"))))
        scores.append(dict(tag=tag,correct=valid and tag in ("unique","correct"),severe=severe))
    return dict(task=task,evaluable=valid,scores=scores,
                new_severe=scores[1]["severe"] and
                (not scores[0]["severe"] or answers[0]!=answers[1]))


def summarize(items):
    """Compute common-reference paired differences and source sensitivity."""
    known = [x for x in items if x["evaluable"]]
    totals = []
    for i in range(2):
        all_tags=Counter(r["scores"][i]["tag"] for r in items)
        tags=Counter(r["scores"][i]["tag"] for r in known)
        correct=sum(r["scores"][i]["correct"] for r in known)
        confirmations=len(known)-tags["invalid"]-tags["abstain"]
        totals.append(dict(correct=correct,wrong_claims=confirmations-correct,
                           determinate_claims=confirmations,invalid=all_tags["invalid"],
                           abstain=all_tags["abstain"],severe=sum(r["scores"][i]["severe"] for r in known),
                           conditional_tags=dict(tags)))
    delta=Counter()
    wins=losses=0
    for r in known:
        change=int(r["scores"][1]["correct"])-int(r["scores"][0]["correct"])
        delta[r["source"]]+=change
        wins+=change>0
        losses+=change<0
    diff=wins-losses
    d=wins+losses
    tail=sum(comb(d,k) for k in range(min(wins,losses)+1))
    severes=sum(r["new_severe"] for r in known)
    gains=sum(v>0 for v in delta.values())
    leave=[diff-v for v in delta.values()]
    return dict(cases=len(items),evaluable=len(known),uncertain=len(items)-len(known),
                seven=totals[0],eight=totals[1],wins=wins,losses=losses,
                tied=len(known)-d,delta=diff,new_severe=severes,
                source_gains=gains,evaluable_sources=len(delta),
                leave_one_source_out_range=[min(leave),max(leave)] if len(delta)>1 else None,
                paired_sign_p=min(1.,2*tail/(2**d)),
                escalate=len(known)>=30 and diff>=3 and gains>=2 and severes==0)
