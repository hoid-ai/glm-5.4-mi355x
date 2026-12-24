"""Greedy speculation from the prompt of this request. No cross-user state."""
from array import array
assert array('I').itemsize==4
def candidate(prompt, recent, limit, left, match=32):
    """Returns up to limit IDs for verification if a complete suffix occurs.
    Always use the latest prior occurrence. Do not skip forward or borrow external IDs.
    """
    if left<=8 or len(recent)<match:
        return []
    key=array('I',recent[-match:]).tobytes()
    j=prompt.rfind(key)
    while j>=0 and j%4:
        j=prompt.rfind(key,0,j+len(key)-1)
    if j<0:return []
    p=j+len(key)
    n=min(limit,left-1,(len(prompt)-p)//4)
    if n<8:return []
    # Existing narrow verifier buckets. Avoid paying for many padding rows.
    n=min(n,(n+1)//8*8-1)
    if n<8:return []
    return array('I',prompt[p:p+4*n]).tolist()
