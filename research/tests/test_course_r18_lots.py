import pytest
from course_r18_lots import assign, counts, final_draw, group, lot_draw


def sample(n=8):
    return [dict(id=str(i), source=i//4, unit=str(i), group=str(i//2),
                 task="T3", lot="A", held=False, prior="P", risk=[])
            for i in range(n)]


def test_controls_and_tiers():
    rows = sample()
    rows[1]["prior"] = "U"
    rows[4]["prior"] = "K"
    states = {r["id"]: "pending_audit" for r in rows}
    states["7"] = "outside"
    judged = {"2": "X", "5": "K", "6": "P"}
    denied = assign(rows, states, judged)
    assert counts(denied) == dict(Gold=2, Silver=0, Rejected=2, Pending=4)
    assert not any(x["release_candidate"] for x in denied.values())
    approved = assign(rows, states, judged, passed_lots=["A"])
    assert counts(approved) == dict(Gold=2, Silver=1, Rejected=2, Pending=3)
    assert approved["0"]["decision"] == "P"
    assert approved["1"]["tier"] == approved["6"]["tier"] == approved["7"]["tier"] == "Pending"
    assert approved["3"]["decision"] == "P" and approved["3"]["held"]
    assert group(rows[2]) == group(rows[3])
    with pytest.raises(ValueError):
        assign(rows, states, {"1": "K"})
    with pytest.raises(ValueError):
        assign(rows, states, {"99": "K"})
    with pytest.raises(ValueError):
        assign(rows, states, {"5": "defective"})


def test_small_lot():
    rows = sample()
    a = lot_draw(rows)
    target = next(r for r in rows if r["id"] not in a["general"] + a["targeted"])
    target["risk"] = ["edge"]
    b = lot_draw(rows[::-1])
    assert a["general"] == b["general"] and b["targeted"][0] == target["id"]
    assert not set(b["general"]) & set(b["targeted"])
    assert lot_draw([]) == dict(general=[], targeted=[])
    rows[-1]["held"] = True
    with pytest.raises(ValueError):
        lot_draw(rows)


def test_freeze():
    rows = sample(1000)
    for r in rows:
        r.update(tier="Silver", decision="P", automatic=True, lot_accepted=True)
    draw = final_draw(rows)
    assert final_draw(rows[::-1]) == draw
    assert len(draw["random"]) == 60 and len(draw["risk"]) == 20
    assert len(set(draw["random"] + draw["risk"])) == 80
    with pytest.raises(ValueError):
        final_draw(rows[:-1])
    for change in (dict(id="0"), dict(unit="0", source=0), dict(decision="U"),
                   dict(tier="Pending"), dict(lot_accepted=False), dict(automatic=False),
                   dict(held=True), dict(tier="Gold")):
        with pytest.raises(ValueError):
            final_draw(rows[:-1] + [rows[-1] | change])
