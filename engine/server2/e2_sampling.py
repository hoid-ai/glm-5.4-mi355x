"""Opt-in exact target sampling with deterministic greedy MTP proposals.

A fixed speculative prefix is valid only up to the first sampled mismatch.
The next token always comes from the actual target distribution. On a match
the draft is accepted, otherwise we emit the sampled non-draft and stop.
Unused random numbers stay reserved for those same output positions.
"""
import ctypes as C
import random


class Stream:
    def __init__(self, temperature, top_p, seed):
        self.temperature, self.top_p, self.seed = temperature, top_p, seed
        self.rng = random.Random(seed)
        self.pending = []

    def look(self, n):
        while len(self.pending) < n:
            self.pending.append(self.rng.random())
        return self.pending[:n]

    def commit(self, count):
        if not 1 <= count <= len(self.pending):
            raise RuntimeError("invalid sampling advance")
        del self.pending[:count]


def stream(sp, enabled, force):
    temp = sp.get('temperature', 1)
    if type(temp) not in (float, int) or not 0 <= temp <= 1.7976931348623157e308:
        raise ValueError('expected a finite nonnegative temperature')
    if temp == 0:
        return None
    if not enabled or force is not None:
        raise ValueError('greedy decoding requires temperature 0')
    top_p = sp.get('top_p', 1.)
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise ValueError('top_p must be in (0,1]')
    if 'seed' in sp and 'sampling_seed' in sp:
        raise ValueError('set just one sampling seed')
    seed = sp.get('sampling_seed', sp.get('seed'))
    if seed is None:
        seed = random.SystemRandom().getrandbits(63)
    if type(seed) is not int or not 0 <= seed < 1 << 63:
        raise ValueError('sampling_seed must be an integer in [0, 2^63)')
    if sp.get('top_k', -1) not in (-1, 0) or sp.get('min_p', 0) != 0:
        raise ValueError('only temperature and top_p filtering supported')
    return Stream(float(temp), float(top_p), seed)


def draw(backend, target, batches):
    """Pass every head in target order. Zero temperature preserves greedy rows."""
    temperatures, thresholds, uniforms = [], [], []
    for req, n in batches:
        s = req.sampling
        temperatures.extend([s.temperature if s else 0.] * n)
        thresholds.extend([s.top_p if s else 1.] * n)
        uniforms.extend(s.look(n) if s else [0.] * n)
    if len(temperatures) != len(target):
        raise RuntimeError('incorrect sampling order')
    return backend.sample(target, temperatures, thresholds, uniforms)


def sample(backend, target, temperatures, thresholds, uniforms):
    n = len(target)
    args = C.c_double * n
    out = (C.c_uint32 * n)(*target)
    f = backend.lib.e2_sample
    f.argtypes = [C.c_int] + [C.POINTER(C.c_double)] * 3 + [C.POINTER(C.c_uint32)]
    backend.check(f(n, args(*temperatures), args(*thresholds), args(*uniforms), out))
    return list(out)
