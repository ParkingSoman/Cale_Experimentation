"""Additional behavior checks on disposable Seatbelt copies only. No change to gauntlet grades."""

import shutil
from pathlib import Path
import tempfile
from gauntlet import hidden, clean
from tree_run import OUT, save, load

PRE = """
import json,sys,random
from pathlib import Path
sys.path.insert(0,'.')
checks=[]
def case(f):
    try:
        f()
    except BaseException as exc:
        checks.append([f.__name__,False,type(exc).__name__+' '+str(exc)[:140]])
    else:
        checks.append([f.__name__,True,''])
"""
SHEETS = """
from sheetcore import Sheet, CycleError, FormulaError
@case
def rectangle():
    s=Sheet()
    s.batch_update({'C2':'=SuM(Z1:AB2)','D2':'=avg(Z1:AB2)','E2':'=min(Z1:AB2)','F2':'=MAX(Z1:AB2)','z1':-3,'aa2':9,'ab2':6})
    assert [s.get_value(x+'2') for x in 'CDEF']==[12,2,-3,9]
@case
def order():
    s=Sheet()
    s.batch_update({'D3':'=(A1+B1+C1)*-2.5','C1':'=B1 + (+A1)','B1':'=a1*2','a1':2})
    assert s.get_value('d3')==-30
    s.set_cell('a1',3)
    assert s.get_value('d3')==-45
@case
def range_cycle():
    s=Sheet()
    s.batch_update({'A1':5,'B1':'=SUM(A1:A3)','C1':'=B1*3'})
    old=json.loads(s.to_json())
    try:s.batch_update({'D1':9,'A3':'=C1+1'})
    except CycleError:pass
    else:raise AssertionError('no CycleError')
    assert old==json.loads(s.to_json()) and s.get_value('C1')==15
@case
def indirect_rollback():
    s=Sheet()
    s.batch_update({'B9':'=12/A9','A9':2})
    for bad in [{'A9':0,'A1':7},{'A9':4,'A1':'=2+)'}]:
        try:s.batch_update(bad)
        except FormulaError:pass
        else:raise AssertionError('no FormulaError')
        assert s.get_value('A1') is None and s.get_value('A9')==2 and s.get_value('B9')==6
@case
def roundtrip():
    s=Sheet()
    s.batch_update({'D1':'Title','A1':5,'B1':'=A1+1','C1':'=SUM(A1:B1)'})
    t=Sheet.from_json(s.to_json())
    t.set_cell('A1',3)
    assert t.get_value('C1')==7 and t.get_value('D1')=='Title'
"""
CLEAR = """
@case
def clear_range():
    s=Sheet()
    s.batch_update({'a1':2,'a2':6,'b1':'=SUM(A1:A2)','c1':'=B1*2'})
    s.clear_cell('A2')
    t=Sheet.from_json(s.to_json())
    assert t.get_value('A2') is None and t.get_value('c1')==4
    t.set_cell('a2',7)
    assert t.get_value('c1')==18
"""
TASKS = """
from taskflow.runner import TaskRunner,TaskSpec
from taskflow.graph import topo_order
from taskflow.cache import LRUCache
from taskflow.backoff import compute_backoff
@case
def frontier():
    rng=random.Random(22)
    for _ in range(30):
        nodes=list('pqrsabcde')
        rng.shuffle(nodes)
        dependencies={k:[x for x in nodes[:j] if rng.random()<.27] for j,k in enumerate(nodes)}
        solved=[]
        while len(solved)<len(nodes):
            solved.append(min(k for k in nodes if k not in solved and set(dependencies[k])<=set(solved)))
        assert topo_order(dependencies)==solved
@case
def recency():
    q=LRUCache(2)
    q.put('x',0)
    q.put('y',1)
    assert q.get('x')==0
    q.put('z',3)
    assert q.get('y') is None
    q.put('x',5)
    q.put('a',1)
    assert q.get('z') is None and q.get('x')==5
@case
def delays():
    for base in [.25,.6,2]:
        assert [compute_backoff(j,base,3.75) for j in range(1,9)]==[min(3.75,base*2**(j-1)) for j in range(1,9)]
@case
def retry_and_reload():
    count=[0]
    def flaky(_):
        count[0]+=1
        if count[0]<3:raise ValueError()
        return 17
    def broken(_):raise RuntimeError()
    r=TaskRunner()
    r.run([TaskSpec('aa',flaky,max_retries=2),TaskSpec('bb',broken,max_retries=1)])
    assert r.failed_ids=={'bb'} and r.completed=={'aa'}
    r.save(Path('extra.json'))
    q=TaskRunner()
    q.load(Path('extra.json'))
    assert q.attempts=={'aa':3,'bb':2} and q.completed=={'aa'}
"""
PEEK = """
@case
def peek_recency():
    q=LRUCache(2)
    q.put('x',0)
    q.put('y',1)
    assert q.peek('x')==0 and q.peek('unknown') is None
    q.put('z',5)
    assert q.peek('x') is None and q.peek('y')==1
"""


def main():
    rows = {}
    for label in ("parent", "single256"):
        for task, first, extra in (("G2", SHEETS, CLEAR), ("G3", TASKS, PEEK)):
            for f in (OUT / label / "seed73").glob(task + "*/result.json"):
                for part in ("original", "work"):
                    src = Path(load(f)["artifact"]) / part
                    key = f"{label}/{task}/{part}"
                    if not src.is_dir():
                        rows[key] = None
                        continue
                    with tempfile.TemporaryDirectory() as td:
                        clean(src)
                        folder = Path(td) / "check"
                        shutil.copytree(src, folder)
                        ok, res = hidden(
                            folder,
                            PRE
                            + first
                            + (extra if part == "work" else "")
                            + "\nprint(json.dumps(checks))",
                        )
                        rows[key] = res
                        print(
                            key,
                            sum(q[1] for q in res),
                            len(res),
                            [q for q in res if not q[1]],
                        )
    save(OUT / "codecheck.json", rows)


if __name__ == "__main__":
    main()
