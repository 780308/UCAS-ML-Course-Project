import pytest
from course_r18_recovery import recover


def test_unchanged_priority_and_held_units():
    rows = [dict(id=str(i), unit=str(i//2), task="T3", grade="pass" if i%2 else "risk")
            for i in range(8)]
    diag = [dict(id=r["id"]) for r in rows]
    held = {"1","0"}
    pending = {str(i) for i in range(8)} - {"2"}
    result = recover(rows, diag, held, pending)
    assert set(result[0]) == {"5","7"}
    assert result == recover(rows[::-1], diag[::-1], held, pending)
    assert result[1]["motion_A"]["reviewed"] == 1
    assert result[1]["motion_A"]["held"] == 1
    assert result[1]["motion_B"]["eligible"] == 0
    with pytest.raises(ValueError):
        recover(rows + rows[:1], diag, held, pending)


def test_edge_alone():
    r = [dict(task="T2", timed=True, grade="risk", id=str(i), unit=str(i)) for i in range(3)]
    d = [dict(id=str(i), risk=["edge"] + ["more"]*(i==2), unknown=["x"]*(i==1))
         for i in range(3)]
    assert recover(r,d,[],["0","1","2"])[0] == ["0"]
