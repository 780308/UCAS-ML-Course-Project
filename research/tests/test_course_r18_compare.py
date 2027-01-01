import pytest
from course_r18_compare import classify, raw_answer, summarize

C={"task":"within_frame","letters":["A","B","C"]}
D={"task":"appearance"}
def answer(x):
    return '{"answer":"'+x+'"}'


def test_no_defaults():
    for x in ['{"answer":"A","answer":"A"}', 'answer A', '[]', '{"answer":1}',answer('Z')]:
        assert raw_answer(C,x) is None
    row=classify(C,['A','B'],[answer('A'),answer('B')])
    assert not row['evaluable'] and not row['new_severe']
    assert not classify(C,['UNKNOWN','UNKNOWN'],[answer('A')]*2)['evaluable']
    with pytest.raises(ValueError):
        classify(D,['red','blue'],[answer('red')]*2)


def test_decision():
    def one(old,new):
        return classify(C,['B','B'],[answer(old),answer(new)])
    win=one('UNKNOWN','B')
    assert not summarize([dict(win,source=i%2) for i in range(29)])['escalate']
    base=[dict(win,source=i%2) for i in range(30)]
    assert summarize(base)['escalate']
    assert not summarize([dict(win,source=1)]*31)['escalate']
    assert not summarize(base+[dict(one('A','C'), source=1)])['escalate']
    x=summarize([dict(one('A','B'),source=1),dict(one('B','UNKNOWN'),source=1)])
    assert (x['wins'],x['losses'],x['delta'],x['new_severe'])==(1,1,0,0)
    assert x['paired_sign_p']==1
    assert x['seven']['wrong_claims']==1


def test_appearance():
    row=classify(D,['dark coat','black coat'],[answer('gray'),answer('dark coat')],
                 {'reference':True,'findings':['false','unique']})
    assert row['scores'][1]['correct'] and not row['scores'][0]['correct']
    assert raw_answer(D,answer('a '*19)) is None
