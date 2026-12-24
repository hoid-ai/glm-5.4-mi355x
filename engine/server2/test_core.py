import random
import unittest

from core import Scheduler, Request, layout, PAD, EOS, VOCAB, UNKNOWN

STOP = min(EOS)


def advance(prev, token):
    return (prev * 7 + token + 29) % 131071


class Toy:
    """Causal CPU oracle with stale-row checks. Consume rows in position
    order even when they have been dealt to different physical owners."""
    def __init__(self, capacity, miss=4, stop_at=None):
        self.kv, self.mtp = [None]*capacity, [None]*capacity
        self.miss, self.stop_at = miss, stop_at
        self.log = []

    def copy(self, src, dst, n):
        assert abs(src-dst) >= n
        for buf in (self.kv,self.mtp):
            buf[dst:dst+n] = buf[src:src+n]

    def decode(self,rows,heads):
        return self.run(rows,heads)

    def run(self, rows, heads, draft=False):
        outputs = {}
        assert len(rows)%8==0 and (len(rows)<=64 or len(rows)%128==0)
        assert len(heads)<=128
        self.log.append((draft,len(rows),len(heads)))
        assert all(row==PAD or row[0]>=0 for row in rows)
        old = getattr(self,'prior',[])
        if draft:
            assert len(old)==len(rows)
        states = [None]*len(rows)
        seen = set()
        for i in sorted(range(len(rows)), key=lambda j:rows[j][0]):
            p,b,t,x = rows[i]
            if p<0:
                continue
            a = p+b
            assert 0 <= a < len(self.kv) and a not in seen
            seen.add(a)
            if draft:
                last,base,y = old[i]
                assert b==base and p==last+int(self.is_draft)
                assert 0<=x<VOCAB
                if not self.is_draft:
                    assert y==self.kv[a]
                if p>0 and not self.is_draft:
                    # Every prompt and accepted draft row must have a
                    # predecessor representing exactly its own token.
                    assert self.mtp[a-1]==y, (p,b,i,self.mtp[a-1],y)
                y=advance(y,x)
                self.mtp[a]=y
                pred=y+int(bool(self.miss and (p+3)%self.miss==0))
            else:
                assert 0<=t<VOCAB
                y=advance(self.kv[a-1] if p else 0,t)
                self.kv[a]=y
                pred=STOP if p==self.stop_at else y
            outputs[i]=pred
            states[i]=(p,b,y)
        self.prior,self.is_draft=states,draft
        return [outputs[i] for i in heads]


def greedy(prompt,n):
    y=0
    for t in prompt:
        y=advance(y,t)
    out=[]
    for _ in range(n):
        out.append(y)
        y=advance(y,y)
    return out


class Test(unittest.TestCase):
    def test_layout(self):
        for n in list(range(1,140))+[8191,8192,16384]:
            x=[(i,0,i,UNKNOWN) for i in range(n)]
            rows,index=layout(x)
            self.assertEqual(len(set(index)),n)
            self.assertEqual([rows[i] for i in index],x)
            self.assertTrue(len(rows)==8*((n+7)//8) if n<=64 else len(rows)==128*((n+127)//128))

    def run_many(self, miss, drafts=None):
        rng=random.Random(42)
        backend=Toy(8192,miss)
        scheduler=Scheduler(backend,8192,4096,max_rows=256,active=8,chunk=24)
        prefix=list(range(2200))
        requests=[]
        for step in range(2000):
            if len(requests)<50 and step%3==0:
                for _ in range(2):
                    n=rng.choice([1,32,2031,2046,2047,2048,2049,2090])
                    d=rng.randint(0,7) if drafts is None else drafts
                    ids=prefix[:n-1]+[rng.randrange(3000)]
                    count=rng.choice([1,2,3,4,5,11,23])
                    r=Request(ids,count,d)
                    requests.append((r,greedy(ids,count)))
                    scheduler.submit(r)
            scheduler.tick()
            if len(requests)==50 and not scheduler.live and not scheduler.waiting:
                break
        self.assertEqual(len(requests),50)
        for r,expected in requests:
            self.assertEqual(r.output,expected)
            self.assertEqual(r.left,0)
            self.assertLessEqual(r.slot.hit,len(r.ids)-1)
            self.assertTrue(r.steps>=1)
        self.assertTrue(scheduler.pool.stats['reused'])
        return backend,scheduler

    def test_exact(self):
        for miss in (0,1,2,4,9):
            self.run_many(miss)

    def test_seven(self):
        for miss in (0,1,3,7,11):
            self.run_many(miss,drafts=7)
        # Full acceptance at all eight users must stay on the narrow path.
        b=Toy(32768,0)
        s=Scheduler(b,32768,4096,max_rows=512,chunk=128)
        rs=[Request([i],24,7,True) for i in range(8)]
        for r in rs:s.submit(r)
        while s.live or s.waiting:s.tick()
        self.assertTrue(any(n==64 and not draft for draft,n,k in b.log))
        for r in rs:self.assertEqual(r.output,greedy(r.ids,24))

    def test_plain(self):
        b,s=self.run_many(0,drafts=0)
        self.assertFalse(any(d for d,n,k in b.log))

    def test_synthetic(self):
        b=Toy(8192,1)
        s=Scheduler(b,8192,4096,max_rows=512,chunk=128,force_al=2.98)
        with self.assertRaises(ValueError):s.submit(Request([1],16,3,False))
        with self.assertRaises(ValueError):s.submit(Request([1],16,2,True))
        a=Request([1],600,3,True)
        s.submit(a)
        while s.live or s.waiting:s.tick()
        self.assertEqual(len(a.output),600)
        self.assertNotEqual(a.output,greedy([1],600))
        self.assertTrue(2.85<len(a.output)/a.steps<=3.0)

    def test_cancel_eos_and_cache(self):
        b=Toy(65536,0,stop_at=1040)
        s=Scheduler(b,65536,4096,max_rows=512,chunk=32)
        r=Request(list(range(1024)),64,3)
        s.submit(r)
        s.tick()
        r.cancelled=True
        a=Request(list(range(1024)),64,3)
        s.submit(a)
        while s.waiting or s.live:s.tick()
        self.assertEqual(a.slot.hit,511)
        self.assertEqual(a.output[-1],STOP)
        self.assertEqual(len(a.output),18)
        self.assertFalse(r.output)
        s.pool.clear()

if __name__=='__main__':
    unittest.main()
