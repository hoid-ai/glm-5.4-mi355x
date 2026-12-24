from kvpool import Pool
import random, unittest


class Test(unittest.TestCase):
    def test_fork(self):
        calls = []
        p = Pool(8192, 4096, lambda *args: calls.append(args))
        prefix = list(range(3200))
        a = p.acquire(prefix, 4096)
        p.mark(a, prefix, 3100)
        b = p.acquire(prefix, 4096)
        self.assertEqual(calls, [(0,4096,3100)])
        self.assertEqual(b.hit, 3100)
        self.assertIsNone(p.acquire([0], 100))
        with self.assertRaises(RuntimeError): p.clear()
        p.release(b, [], 0)
        p.release(a, prefix, 3200)
        b = p.acquire(prefix[:1000], 1024)
        self.assertEqual(b.hit, 999)
        self.assertIn(a, p.slots)
        p.release(b, [], 0)
        b = p.acquire(prefix, 4096)
        self.assertEqual(b.base, 0)
        self.assertEqual(b.hit, 3199)
        p.release(b, [], 0)
        p.clear()

    def test_errors(self):
        p = Pool(32, 31, None, align=8)
        with self.assertRaises(ValueError): p.acquire([], 16)
        with self.assertRaises(ValueError): p.acquire([1], 32)
        a = p.acquire([1], 20)
        with self.assertRaises(ValueError): p.mark(a, [1], 2)
        p.release(a, [1], 1)
        with self.assertRaises(RuntimeError): p.release(a, [], 0)

    def test_random(self):
        rng = random.Random(190)
        for cap in (54,127,509):
            data = [None]*cap
            def copy(src,dst,n):
                assert abs(src-dst) >= n and min(src,dst)>=0 and max(src,dst)+n<=cap
                data[dst:dst+n] = data[src:src+n]
            p = Pool(cap, cap, copy, align=8, max_active=4)
            active = {}
            for _ in range(6000):
                n = rng.randint(1,cap)
                seed = rng.choice(p.slots).kept if p.slots else []
                ids = seed[:rng.randint(0,len(seed))][:n]
                ids += [rng.randrange(3) for _ in range(n-len(ids))]
                drafts, reuse = rng.choice([True,False]),rng.choice([True,True,False])
                s = p.acquire(ids,n,drafts,reuse)
                if s is not None:
                    self.assertTrue(0<=s.hit<n and s.base%8==0)
                    self.assertEqual(ids[:s.hit], data[s.base:s.base+s.hit])
                    self.assertTrue(reuse or not s.hit)
                    self.assertTrue(not drafts or s.mtp>=s.hit)
                    data[s.base:s.base+n] = ids
                    p.mark(s,ids,rng.randint(0,n))
                    active[s] = (ids,s.base)
                else:
                    self.assertTrue(active)
                if active and (s is None or rng.random()<.35):
                    x = rng.choice(list(active))
                    v,base = active.pop(x)
                    end = rng.randint(0,len(v))
                    p.release(x,v[:end],min(end,x.mtp))
                self.assertEqual(set(p.active()),set(active))
                last = 0
                for x in sorted(p.slots,key=lambda x:x.base):
                    self.assertTrue(x.base>=last and x.base+x.size<=cap)
                    self.assertEqual(data[x.base:x.base+len(x.kept)],x.kept)
                    if x in active:self.assertEqual(active[x],(x.kept,x.base))
                    last=x.base+x.size
            print("capacity", cap, p.stats)


if __name__=='__main__':
    unittest.main()
