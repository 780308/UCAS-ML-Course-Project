import pytest
from course_r18_accounting import COUNTS, REASONS, TASKS, check_row, crosscheck


def mock():
    grid, pos, losses = [], [], []
    for n in range(1, 16):
        state = {1: "completed", 2: "isolated", 3: "failed"}.get(n, "zero")
        for t in (*TASKS, "All"):
            base = {"position": f"P{n:02}", "task": t, "status": state}
            item = dict(base, **dict.fromkeys(COUNTS, "" if n == 3 else 0))
            why = dict(base, **dict.fromkeys(REASONS, "" if n == 3 else 0))
            if n in (1, 2) and t in ("T3", "All"):
                item.update(raw=1, units=1, evidence_groups=1, time_pass=1)
                if n == 1:
                    item.update(K=1, reviewed=1, prior_reviewed=1, Gold=1, preaudit=1,
                                screened_before_lot=1)
                    why.update(pending_audit=1)
                else:
                    item.update(P=1, Rejected=1)
                    why.update(isolated=1)
            if t == "All":
                pos.append(item)
            else:
                grid.append(item)
                losses.append(why)
    return grid, pos, losses


def test_recount_and_separate_missing():
    res = crosscheck(*mock(), end=15)
    assert res["all"]["T3"]["Gold"] == res["losses"]["isolated"] == 1
    assert res["positions"]["zero"] == 12 and res["positions"]["failed"] == 1
    assert res["all"]["All"]["raw"] == 2


@pytest.mark.parametrize("index,field,value", [
    (2, "K", 0), (2, "Gold", 2), (2, "reviewed", 0), (2, "preaudit", 2),
    (6, "preaudit", 1), (6, "Rejected", 0), (8, "raw", 0), (12, "raw", -1),
])
def test_invalid_row(index, field, value):
    row = mock()[0][index]
    row[field] = value
    with pytest.raises(ValueError):
        check_row(row)


def test_reject_displacement_and_loss():
    g, p, losses = mock()
    with pytest.raises(ValueError):
        crosscheck(g, p, losses[1:] + [losses[0]], end=15)
    losses[2]["unknown"] = 1
    with pytest.raises(ValueError):
        crosscheck(g, p, losses, end=15)
