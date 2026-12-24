"""Measured automatic depth for one natural greedy writer. Unknown timings stay staged D7."""
from bisect import bisect_right

DEPTHS=(3,5,6,7)
def bucket(last):
    return bisect_right((2048,4096,16384,65536),last)

def costs(s):
    # Microseconds for each complete target + draft step. Bucket-major.
    if s is None:
        return None
    ns=tuple(None if v=='x' else int(v) for v in s.split(','))
    if len(ns)!=20 or any(u is not None and not (0<u<=10000000) for u in ns):
        raise ValueError('E2_DEPTH_US needs 20 positive usec values or x')
    if not any(ns):
        return None
    return tuple(ns[i:i+4] for i in range(0,20,4))

# How often at least 0 to 7 drafts were accepted, from 2206 steps of 18
# development requests at up to seven drafts. This is only a starting estimate.
# Live acceptance updates it. The AgentX table used fixed drafts, not this planner.
# Shorter sampling cannot disprove longer
# acceptances, so update conditional counts only for observed proposals.
PRIOR=(2206,1969,1660,1434,1243,1116,996,896)
class Planner:
    def __init__(self):
        self.yes=[0.]*7
        self.seen=[0.]*7
        self.depth=7
        self.hold=0

    def observe(self,attempts,committed):
        if attempts not in DEPTHS:
            return
        if not 1<=committed<=attempts+1:
            raise ValueError('bad acceptance')
        for j in range(7):
            self.yes[j]=self.yes[j]*.94+(j<committed-1)
            self.seen[j]=self.seen[j]*.94+(j<min(attempts,committed))
        self.hold=max(0,self.hold-1)

    def expected(self):
        n=p=1.
        result={}
        for j in range(7):
            p*=(self.yes[j]+4.*PRIOR[j+1]/PRIOR[j])/(4.+self.seen[j])
            n+=p
            if j+1 in DEPTHS:
                result[j+1]=n
        return result

    def choose(self,cost,pos):
        # The widths differ. At a bucket edge, each arm uses its own last
        # position to match the device path selector.
        time={d:cost[bucket(pos+d)][i] for i,d in enumerate(DEPTHS)}
        if time[7] is None:
            self.depth=7
            self.hold=0
            return 7
        n=self.expected()
        rates={d:n[d]/t for d,t in time.items() if t is not None}
        best=max(rates,key=rates.get)
        if self.depth not in rates or (
            not self.hold and rates[best]>1.04*rates[self.depth]):
            self.depth=best
            self.hold=6
        return self.depth


def pair_costs(s):
    if not s:return None
    ns=tuple(None if v=='x' else int(v) for v in s.split(','))
    if len(ns)!=10 or any(v is not None and not 0<v<=10000000 for v in ns):
        raise ValueError("E2_PAIR_US needs ten positive times or x")
    return ns if any(ns) else None
