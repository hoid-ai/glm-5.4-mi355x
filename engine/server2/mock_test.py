from core import Backend,PAD

def expect_error(fn,*args):
    try:fn(*args)
    except RuntimeError:return
    raise AssertionError('error not detected')

b=Backend('./mock.so','fake',4096,1024,4096,16)
b.copy(0,1024,1024)
expect_error(b.copy,1,512,513)
expect_error(b.copy,2048,4096,1)
expect_error(b.copy,-1,0,1)
rows=[(i,0,i,1) for i in range(16)]
expect_error(b.run,rows,[1],True)
expect_error(b.run,rows,[16])
expect_error(b.run,rows[:15],[1])
expect_error(b.run,[(0,0,154856,1)]+[PAD]*15,[0])
expect_error(b.run,rows[:8]*2,[1])
for k in range(1000):
    assert b.run(rows,[0,4,15])==[4*k+1,4*k+5,4*k+16]
    assert b.run(rows,[1],True)==[4*k+3]
    assert b.run([PAD]*15+[(16,0,1,2)],[15],True)==[4*k+18]
    assert b.run([PAD]*15+[(17,0,1,2)],[15],True)==[4*k+19]
expect_error(b.run,rows,[1],True)
expect_error(b.run,[PAD]*15+[(18,1,1,2)],[15],True)
print('PASS 4000 eight-thread calls, retained visibility, invalid input rejection')

# Warm the same eight workers, switch between paths, verify later calls still see valid tags.
assert b.lib.e2_last_path()==0
assert b.lib.e2_set_path(3)!=0
def drive(mode,n,path,first=0):
    assert b.lib.e2_set_path(mode)==0
    v=[(first+j,0,j,1)for j in range(n)]+[PAD]*(-n%8)
    out=b.decode(v,list(range(n)))
    assert b.lib.e2_last_path()==path and out==list(range(out[0],out[0]+n))
    # A prompt call on the same shape must leave decode history untouched.
    assert b.run(v,[0])==[out[0]+1] and b.lib.e2_last_path()==path
for i in range(6):
    drive(1,8,1)
    drive(2,8,2)
    drive(2,16,2)
    drive(2,17,1)
    drive(2,1,1,2048)
    drive(2,1,2,2047)
    drive(1,1,1)
expect_error(b.decode,rows,[0])
print("PASS 42 forced path and 42 prompt calls plus unsupported-shape fallback under fake GPU protocol")
