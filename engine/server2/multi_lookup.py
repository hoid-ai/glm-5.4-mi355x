"""Spend unused eight-row groups on same-prompt verification without removing other writers."""
from e2_lookup import array,candidate

def budget(value):
    rows=int(value or 0)
    if rows not in (0,24,32,40,48,56,64):raise ValueError('invalid multiwriter lookup row cap')
    return rows

def grant(widths,cap,n):
    # Every writer keeps up to eight original rows. Extra groups are
    # divided evenly among viable matches. Narrower matches saturate first.
    free=cap//8-n
    chosen={}
    while free>0:
        progress=False
        for r,width in widths.items():
            k=chosen.get(r,7)
            if width>=k+8:
                chosen[r]=k+8
                free-=1
                progress=True
                if not free:break
        if not progress:break
    return chosen

def trim(group,cap):
    wide={r:len(r.proposal) for r in group if len(r.proposal)>7}
    if not wide:return
    chosen=grant(wide,cap,len(group))
    for r in wide:del r.proposal[chosen.get(r,7):]

def allocate(group,cap):
    n=len(group);limit=cap-8*(n-1)-1
    if limit<15:return {}
    options={}
    for r in group:
        if len(r.output)<32 or r.left<16:continue
        if not hasattr(r,'_lookup_prompt'):
            r._lookup_prompt=array('I',r.ids).tobytes()
        guess=candidate(r._lookup_prompt,r.output,limit,r.left)
        if guess:options[r]=guess
    grants=grant({r:len(v) for r,v in options.items()},cap,n)
    return {r:options[r][:k] for r,k in grants.items()}
