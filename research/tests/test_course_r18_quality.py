import numpy as np
import pytest
from course_r18_quality import choose, first_draw, overlap, distance_probe, reason


def row(n, **kw):
    return dict(dict(id=str(n),source="s",task="T3",roles=["a"],unit=str(n),
                     interval=[15*n,15*n+45],prior="P",held=False,timed=True,
                     unknown=[],risk=[],pair="continuous"),**kw)


def test_limits():
    assert overlap([0,60],[30,90])
    assert not overlap([0,60],[31,91])
    assert not overlap([0,60],[60,90])
    with pytest.raises(ValueError):
        overlap([60,60],[0,90])
    assert len(choose([row(1),row(2)])[0]) == 1
    assert len(choose([row(1),row(5,unit="1")])[0]) == 1
    assert len(choose([row(1),row(5,unit="1")],2)[0]) == 2
    assert len(choose([row(1),row(2,roles=["b"])])[0]) == 2
    assert len(choose([row(1),row(2,source="r")])[0]) == 2
    with pytest.raises(ValueError):
        choose([row(1),row(1)])


def test_bars_and_shadow():
    for facts in [dict(pair="boundary"),dict(held=True),dict(unknown=["gap"]),
                  dict(risk=["small_mask"]),dict(prior="U"),dict(task="T1",distance={})]:
        assert reason(row(1,**facts)) != "eligible"
    rows = [row(n*4,risk=["edge"] if n%2 else []) for n in range(12)]
    rows.extend(row(n,timed=False) for n in (61,62,63))
    a = first_draw(rows)
    assert a == first_draw(list(reversed(rows)))
    assert list(map(len,a.values())) == [4,2,2]
    assert len(set(sum(a.values(),[]))) == 8


def test_distance_is_not_a_scale_certificate():
    depth = np.full((80,100),4.)
    mask = np.zeros_like(depth,dtype=bool)
    mask[5:35,8:29] = True
    other = np.zeros_like(mask)
    other[10:40,63:93] = True
    assert distance_probe(depth, [mask,other], np.eye(3))["stable"]
    assert not distance_probe(depth, [mask,mask], np.eye(3))["stable"]
    mask[11,62] = True
    assert not distance_probe(depth, [mask,other], np.eye(3))["stable"]
    depth[:]=np.nan
    assert not distance_probe(depth, [mask,other], np.eye(3))["stable"]
