"""Single-thread scheduler over engine2. Draft verification always happens
on target outputs. Synthetic acceptance is opt-in and only for AgentX."""
import ctypes as C
import os
import queue
import random
from collections import deque, Counter
from dataclasses import dataclass, field

from kvpool import Pool
import e2_lookup
import multi_lookup
import e2_sampling
import e2_depth


EOS = {154820, 154827, 154829}  # GLM-5.4 stop token IDs
VOCAB = 154856  # tokenizer IDs. The model still projects all 154880 rows.
UNKNOWN = 0xffffffff
PAD = (-1, 0, 0, UNKNOWN)
# InferenceX 8db9153, golden_al_distribution/glm-5.4-mxfp8__mtp__native__default-default.yaml
# Seven proposals plus one target row per writer fit the 64-row narrow path at eight users.
GOLDEN = {1: 1.84, 2: 2.53, 3: 2.98, 4: 3.34, 5: 3.60, 6: 3.80, 7: 3.92}


class Row(C.Structure):
    _fields_ = [('pos', C.c_int32), ('base', C.c_int32),
                ('token', C.c_uint32), ('next', C.c_uint32)]


class Backend:
    sample = e2_sampling.sample

    def __init__(self, library, weights, capacity, max_n, context, threads):
        self.lib = lib = C.CDLL(os.path.abspath(library))
        i, u = C.c_int, C.c_uint32
        lib.e2_error.restype = C.c_char_p
        lib.e2_copy.argtypes = [i, i, i]
        lib.e2_init.argtypes = [C.c_char_p, i, i, i, i]
        lib.e2_set_path.argtypes = [i]
        lib.e2_last_path.argtypes = []
        lib.e2_verify_pair.argtypes = [C.POINTER(Row),i,C.POINTER(u)]
        if hasattr(lib,'e2_verify_fixed_pair'):
            lib.e2_verify_fixed_pair.argtypes = lib.e2_verify_pair.argtypes
        lib.e2_verify_n.argtypes = [i, C.POINTER(Row), i, C.POINTER(u)]
        if hasattr(lib,'e2_verify_fixed_n'):
            lib.e2_verify_fixed_n.argtypes = lib.e2_verify_n.argtypes
        for f in (lib.e2_step, lib.e2_decode, lib.e2_draft):
            f.argtypes = [C.POINTER(Row), i, C.POINTER(i), i, C.POINTER(u)]
        self.fast_read = os.environ.get("E2_FAST_READ") == "1"
        if self.fast_read:
            import numpy
            self.np = numpy
        self.chain_enabled = os.environ.get("E2_MTP_CHAIN") == "1"
        if self.chain_enabled:
            lib.e2_chain.argtypes = lib.e2_draft.argtypes + [i]
        self.check(lib.e2_init(os.fsencode(weights), capacity, max_n, context, threads))

    def check(self, status):
        if status:
            raise RuntimeError(self.lib.e2_error().decode(errors='replace'))

    def copy(self, src, dst, count):
        self.check(self.lib.e2_copy(src, dst, count))

    def read_batch(self, plan, count):
        """Same physical order as layout for >64 rows. Both calls are blocking."""
        np = self.np
        assert 64 < count <= 16384 and C.sizeof(Row) == 16
        waves = (count+127)//128
        # Row(pos, base, token, next). -1 has the same bits as UNKNOWN.
        raw = np.empty((waves*128, 4), dtype=np.int32)
        raw[count:] = (-1, 0, 0, -1)
        at = 0
        skip = []
        for r,n in plan.items():
            start = r.pos
            part = raw[at:at+n]
            part[:,0] = np.arange(start,start+n,dtype=np.int32)
            part[:,1] = r.slot.base
            ids = np.asarray(r.ids[start:start+n+1], dtype=np.int32)
            part[:,2] = ids[:-1]
            part[:,3] = ids[1:]
            if not r.drafts:
                skip.append((at,at+n))
            at += n

        def pack():
            # [wave, rank, lane, field] -> [rank, wave, lane, field]
            rows = raw.reshape(waves,8,16,4).transpose(1,0,2,3).copy(order='C')
            return (Row * len(raw)).from_buffer(rows)

        batch = pack()
        self.check(self.lib.e2_step(batch, len(batch), None, 0, None))
        if len(skip) != len(plan):
            if skip:
                for a,b in skip:
                    raw[a:b] = (-1, 0, 0, -1)
                batch = pack()
            self.check(self.lib.e2_draft(batch, len(batch), None, 0, None))

    def fold_rows(self, plan, last, count):
        """Pack ending and non-ending readers in the layout() deal order."""
        np = self.np
        assert 64 < count <= 16384 and C.sizeof(Row) == 16
        waves = (count+127)//128
        raw = np.empty((waves*128, 4), dtype=np.int32)
        raw[count:] = (-1, 0, 0, -1)
        at = 0
        heads = {}
        for r,n in plan.items():
            start = r.pos
            part = raw[at:at+n]
            part[:,0] = np.arange(start,start+n,dtype=np.int32)
            part[:,1] = r.slot.base
            ids = np.asarray(r.ids[start:start+n+1], dtype=np.int32)
            part[:,2] = ids[:n]
            part[:,3] = -1
            if r.drafts:
                part[:len(ids)-1,3] = ids[1:]
            at += n
            if r in last:
                i = at-1
                heads[r] = (i//16%8)*waves*16 + i//128*16 + i%16
        rows = raw.reshape(waves,8,16,4).transpose(1,0,2,3).copy(order='C').reshape(-1,4)
        return rows,heads

    def fold_run(self, rows, heads, draft=False):
        f = self.lib.e2_draft if draft else self.lib.e2_step
        n = len(heads)
        out = (C.c_uint32 * n)()
        batch = (Row * len(rows)).from_buffer(rows)
        self.check(f(batch, len(rows), (C.c_int * n)(*heads), n, out))
        return list(out)

    def chain(self, rows, heads, rounds):
        n = len(heads)
        out = (C.c_uint32 * (rounds*n))()
        self.check(self.lib.e2_chain((Row * len(rows))(*rows), len(rows),
                                    (C.c_int * n)(*heads), n, out, rounds))
        return list(out)

    def verify_fixed_pair(self, rows, counts):
        if not hasattr(self.lib, 'e2_verify_fixed_pair'):
            return None
        assert len(rows)==8 and len(counts)==2 and all(k in (2,3) for k in counts)
        code=1+(counts[0]-2)+2*(counts[1]-2)
        out=(C.c_uint32*16)()
        self.check(self.lib.e2_verify_fixed_pair((Row*8)(*rows),code,out))
        if not out[0]:return None
        return [(list(out[i+1:i+5]),list(out[i+5:i+8]),out[i]) for i in (0,8)]

    def verify_pair(self, rows, ignore0, ignore1):
        assert len(rows)==8
        out=(C.c_uint32*16)()
        self.check(self.lib.e2_verify_pair((Row*8)(*rows), int(ignore0)+2*int(ignore1), out))
        if not out[0]:
            return None
        return [(list(out[i+1:i+5]),list(out[i+5:i+8]),out[i]) for i in (0,8)]

    def verify_fixed_n(self, rows, count):
        if not hasattr(self.lib, 'e2_verify_fixed_n'):
            return None
        n=len(rows)
        out=(C.c_uint32 * (2*n))()
        self.check(self.lib.e2_verify_fixed_n(n,(Row*n)(*rows),count,out))
        return (list(out[1:n+1]),list(out[n+1:]),out[0]) if out[0] else None

    def verify_n(self, rows, ignore):
        n=len(rows)
        assert n in (4,6,7,8)
        out=(C.c_uint32 * (2*n))()
        self.check(self.lib.e2_verify_n(n,(Row*n)(*rows),int(ignore),out))
        return (list(out[1:n+1]),list(out[n+1:]),out[0]) if out[0] else None

    def decode(self, rows, heads):
        n = len(heads)
        out = (C.c_uint32 * n)()
        self.check(self.lib.e2_decode((Row * len(rows))(*rows), len(rows),
                                      (C.c_int * n)(*heads), n, out))
        return list(out)

    def run(self, rows, heads, draft=False):
        f = self.lib.e2_draft if draft else self.lib.e2_step
        n = len(heads)
        out = (C.c_uint32 * n)()
        self.check(f((Row * len(rows))(*rows), len(rows), (C.c_int * n)(*heads), n, out))
        return list(out)


def layout(tokens):
    """Deal 16 consecutive reader positions to each of eight GPUs in turn.
    For up to 64 verification rows deal individual rows round-robin."""
    n = len(tokens)
    if n < 1 or n > 16384:
        raise ValueError("invalid batch size")
    if n <= 64:
        s = (n + 7) // 8
        index = [(i % 8) * s + i // 8 for i in range(n)]
    else:
        s = 16 * ((n + 127) // 128)
        index = [(i // 16 % 8) * s + i // 128 * 16 + i % 16 for i in range(n)]
    rows = [PAD] * (s * 8)
    for j, row in zip(index, tokens):
        rows[j] = row
    return rows, index


@dataclass(eq=False)
class Request:
    ids: list
    left: int
    drafts: int
    ignore_eos: bool = False
    response: object = field(default_factory=queue.SimpleQueue)
    cancelled: bool = False
    output: list = field(default_factory=list)
    proposal: list = field(default_factory=list)
    slot: object = None
    pos: int = 0
    mtp: int = 0
    steps: int = 0
    sampling: object = None
    adaptive: bool = False
    planner: object = None
    from_lookup: bool = False


class Scheduler:
    def __init__(self, backend, capacity, context, max_rows=8192, active=8,
                 chunk=1024, reuse=True, force_al=None, seed=42):
        if not (1 <= context <= min(capacity, 262144) and 1 <= active <= 16):
            raise ValueError("invalid context or concurrency")
        if not (0 < chunk <= max_rows <= 16384 and max_rows % 128 == 0):
            raise ValueError("max_rows must be a multiple of 128, at least chunk")
        self.backend, self.max_rows, self.chunk = backend, max_rows, chunk
        self.pool = Pool(capacity, context, backend.copy, max_active=active)
        self.reuse, self.force_al = reuse, force_al
        self.fold_first = force_al is None and os.environ.get("E2_FOLD_FIRST") == "1"
        self.four = force_al is None and os.environ.get("E2_FOUR")=="1"
        self.fixed_fused = (force_al in (GOLDEN[3],GOLDEN[7])
                            and os.getenv("E2_FIXED_FUSED")=="1" and os.getenv("E2_FOUR")=="1")
        self.fixed_pair = (force_al==GOLDEN[3] and os.getenv("E2_FIXED_PAIR")=="1"
                           and os.getenv("E2_PAIR")=="1")
        self.pair = force_al is None and os.getenv("E2_PAIR")=="1"
        self.pair_costs = e2_depth.pair_costs(os.getenv('E2_PAIR_US')) if self.pair else None
        self.last_pair = ()
        self.costs = e2_depth.costs(os.getenv('E2_DEPTH_US')) if self.four else None
        self.rng = random.Random(seed)
        self.lookup = force_al is None and os.environ.get("E2_LOOKUP") == "1"
        self.multi=multi_lookup.budget(os.getenv("E2_MULTI_LOOKUP_ROWS")) if self.lookup else 0
        self.ordered = force_al is None and os.environ.get("E2_ORDERED_READ") == "1"
        self.waiting = deque()
        self.live = []
        self.stats = Counter()

    def submit(self, r):
        if not (r.ids and len(r.ids)+r.left <= self.pool.context and r.left >= 1):
            raise ValueError("prompt plus completion exceeds maximum context length")
        if type(r.drafts) is not int or not 0 <= r.drafts <= 7:
            raise ValueError("expected 0 to 7 drafts")
        if self.force_al is not None and (not r.ignore_eos or GOLDEN.get(r.drafts)!=self.force_al):
            raise ValueError("AgentX requires ignore_eos and the configured draft count")
        if r.sampling is not None and self.force_al is not None:
            raise ValueError("sampling cannot use synthetic acceptance")
        if self.costs and r.adaptive and r.drafts==7 and r.sampling is None:
            r.planner=e2_depth.Planner()
        self.waiting.append(r)

    def leave(self, r):
        kept = (r.ids+r.output)[:r.pos]
        self.pool.release(r.slot, kept, min(r.mtp, len(kept)))
        self.live.remove(r)

    def place(self):
        for r in list(self.live):
            if r.cancelled:
                self.leave(r)
        while self.waiting:
            r = self.waiting[0]
            if r.cancelled:
                self.waiting.popleft()
                continue
            # The scheduler never submits speculative rows beyond the output
            # budget. It does not need to reserve extra prompt IDs.
            s = self.pool.acquire(r.ids, len(r.ids)+r.left, drafts=bool(r.drafts), reuse=self.reuse)
            if s is None:
                return
            r.slot, s.req = s, r
            r.pos, r.mtp = s.hit, s.mtp
            self.live.append(self.waiting.popleft())

    def tick(self):
        self.place()
        if not self.live:
            return
        readers = [r for r in self.live if r.pos < len(r.ids)-1]
        writers = [r for r in self.live if r.pos >= len(r.ids)-1]
        if writers:
            self.write(writers)
        if readers:
            # Keep contiguous, cold, bulk reads together. Give every
            # active writer one verification step between prompt batches.
            # Cached and short reads retain the normal shared budget.
            if self.ordered and all(not r.slot.hit and len(r.ids) >= self.chunk for r in readers):
                self.read(readers[:1], self.max_rows)
            else:
                self.read(readers, self.chunk if writers else self.max_rows)

    def read(self, group, budget):
        # Equal share, then redistribute leftovers. The last prompt token
        # always goes through write(), which evaluates its target head.
        plan = {}
        pending = group
        while pending and budget:
            share = max(1, budget//len(pending))
            rest = []
            for r in pending:
                need = len(r.ids)-1-r.pos-plan.get(r,0)
                n = min(need, share, budget)
                if n:
                    plan[r] = plan.get(r,0)+n
                if need > n:
                    rest.append(r)
                budget -= n
            pending = rest
        count = sum(plan.values())
        if self.fold_first and budget:
            last = {}
            for r,n in plan.items():
                if budget and r.pos+n == len(r.ids)-1:
                    last[r] = None
                    plan[r] += 1
                    budget -= 1
            if last:
                return self.fold(plan, last)
        if count > 64 and getattr(self.backend, 'fast_read', False):
            self.backend.read_batch(plan, count)
        else:
            tokens, use_mtp = [], []
            for r,n in plan.items():
                for i in range(r.pos,r.pos+n):
                    tokens.append((i, r.slot.base, r.ids[i], r.ids[i+1]))
                    use_mtp.append(bool(r.drafts))
            rows,index = layout(tokens)
            self.backend.run(rows, [])
            if any(use_mtp):
                for use,j in zip(use_mtp,index):
                    if not use:
                        rows[j] = PAD
                self.backend.run(rows, [], draft=True)
        for r,n in plan.items():
            r.pos += n
            if r.drafts:
                r.mtp = r.pos
            self.pool.mark(r.slot, r.ids[:r.pos], r.mtp)
        self.stats['prefill_tokens'] += count
        self.stats['reads'] += 1

    def fold(self, plan, last):
        # Each finishing request has one extra row in plan. Score the
        # final prompt token now. The known target prediction fills its
        # next-token field for the same MTP pass as the rest of the prompt.
        count = sum(plan.values())
        fast = count > 64 and getattr(self.backend,'fast_read',False)
        if fast:
            rows,heads = self.backend.fold_rows(plan,last,count)
            run = self.backend.fold_run
        else:
            tokens = []
            for r,n in plan.items():
                assert not r.output and not r.proposal
                for i in range(r.pos, r.pos+n):
                    x = r.ids[i+1] if r.drafts and i+1 < len(r.ids) else UNKNOWN
                    tokens.append((i, r.slot.base, r.ids[i], x))
                if r in last:
                    last[r] = len(tokens)-1
            rows,ix = layout(tokens)
            heads = {r:ix[t] for r,t in last.items()}
            run = self.backend.run
        target = run(rows, list(heads.values()))
        if any(r.sampling is not None for r in heads):
            target = e2_sampling.draw(self.backend, target, ((r,1) for r in heads))
        finished, propose = set(), {}
        for r,t in zip(heads,target):
            if r.sampling is not None:
                r.sampling.commit(1)
            r.output.append(t)
            r.left -= 1
            r.steps += 1
            stop = not r.ignore_eos and t in EOS
            reason = 'stop' if stop else ('length' if r.left==0 else None)
            r.response.put(([t], r.steps, reason, r.slot.hit))
            if reason:
                finished.add(r)
            elif r.drafts:
                j = heads[r]
                if fast:
                    rows[j,3] = t
                else:
                    rows[j] = rows[j][:3]+(t,)
                if r.left > 1:
                    propose[r] = j
        if any(r.drafts for r in plan):
            if fast:
                rows[rows[:,3] == -1] = (-1,0,0,-1)
                draft_rows = rows
            else:
                draft_rows = [row if row[3] != UNKNOWN else PAD for row in rows]
            proposals = run(draft_rows, list(propose.values()), draft=True)
            for r,t in zip(propose,proposals):
                r.proposal.append(t)
        for r,n in plan.items():
            r.pos += n
            if r.drafts:
                r.mtp = r.pos - int(r in finished)
            if r in finished:
                self.leave(r)
            else:
                self.pool.mark(r.slot, r.ids[:r.pos], r.mtp)
        self.stats['reads'] += 1
        self.stats['prefill_tokens'] += count-len(last)
        self.stats['verified'] += len(last)
        self.stats['output_tokens'] += len(last)
        self.stats['folded'] += len(last)
        self.stats['folded_proposals'] += len(propose)

    def draw_count(self, n, left):
        count = int(self.force_al)
        count += self.rng.random() < self.force_al-count
        return min(count, n, left)

    def accept(self, r, predictions, fixed=None):
        if self.force_al and r.proposal:
            count = fixed if fixed is not None else self.draw_count(len(predictions), r.left)
            return r.proposal[:count-1]+[predictions[count-1]], False
        accepted = []
        for j,t in enumerate(predictions):
            accepted.append(t)
            if not r.ignore_eos and t in EOS:
                return accepted, True
            if j >= len(r.proposal) or t != r.proposal[j]:
                break
        return accepted, False

    def write(self, group):
        # More writers can arrive after speculative proposals are made.
        # Keep the usual per-writer bound in that case. All proposals
        # retained here will still be verified by the target model.
        multi=(self.multi and 2<=len(group)<=4 and len(group)==len(self.live)
               and all(r.output and r.drafts==7 and r.sampling is None for r in group))
        if self.multi and len(self.live)>1:
            # Suppress wider proposals if a new reader or different writer arrives.
            multi_lookup.trim(group,self.multi if multi else 0)
        elif self.lookup and len(group) > 1:
            for r in group:
                del r.proposal[7:]
        single=len(group)==1 and len(self.live)==1
        # A decrease can discard speculative suffixes. An increase must use
        # a staged transition step to fill every additional draft row.
        plan=None
        if single and (r:=group[0]).planner is not None and r.output and r.left>=14:
            plan=r.planner.choose(self.costs,r.pos)
            if not r.from_lookup:
                del r.proposal[plan:]
        duo=(self.pair and len(group)==2 and len(self.live)==2 and
             all(r.output and r.sampling is None and not r.from_lookup and r.left>=8
                 and r.pos+7<=128000 for r in group))
        if duo and self.pair_costs and all(r.planner is not None and r.left>=16 for r in group):
            # Compare total expected committed tokens per shared step.
            # A new pair starts with the nominal D7. No fixed-depth request
            # is ever rewritten. Use the last target row of each alternative.
            p=max(r.pos for r in group)
            c3=self.pair_costs[2*e2_depth.bucket(p+3)]
            c7=self.pair_costs[2*e2_depth.bucket(p+7)+1]
            key=tuple(group)
            if c3 and c7:
                ex=[r.planner.expected() for r in group]
                ratio=sum(t[3] for t in ex)*c7/(sum(t[7] for t in ex)*c3)
                if ratio>(1/1.04 if key==self.last_pair else 1.04):
                    plan=3
                    for r in group:del r.proposal[3:]
            self.last_pair=key if plan==3 else ()
        else:
            self.last_pair=()
        tokens, spans = [], {}
        for r in group:
            start = len(tokens)
            last = r.output[-1] if r.output else r.ids[-1]
            for i, token in enumerate(([last]+r.proposal)[:r.left]):
                tokens.append((r.pos+i,r.slot.base,token,UNKNOWN))
            spans[r] = slice(start,len(tokens))
        rows,index = layout(tokens)
        # Even one final prompt token keeps this whole call on e2_step.
        run = self.backend.decode if all(r.output for r in group) else self.backend.run
        fused = None
        fixed=None
        if self.fixed_fused and single:
            r=group[0]
            k=r.drafts
            if (k in (3,7) and r.ignore_eos and r.output and len(r.proposal)==k
                and r.left>=2*k+2 and r.pos+2*k+1<=128000
                and hasattr(self.backend,"verify_fixed_n")):
                # Draw once, even if a staged fallback is selected.
                fixed=self.draw_count(len(tokens),r.left)
                fused=self.backend.verify_fixed_n(tokens,fixed)
        if self.four and single:
            r=group[0]
            k=plan or r.drafts
            if (k in (3,5,6,7) and r.sampling is None and r.output and len(r.proposal)==k
                and not r.from_lookup and r.left>=2*k+2 and r.pos+2*k+1<=128000
                and hasattr(self.backend,"verify_n")):
                fused=self.backend.verify_n(tokens,r.ignore_eos)
        if fused:self.stats[f'fused_d{k}']+=1
        pair=None
        counts=None
        if (self.fixed_pair and len(group)==2 and len(self.live)==2 and hasattr(self.backend,'verify_fixed_pair')
            and all(r.output and len(r.proposal)==3 and r.drafts==3 and r.ignore_eos and
                    r.left>=8 and r.pos+7<=128000 for r in group)):
            # Match staged writer order and reuse the same pair on a refusal.
            draws=[self.draw_count(4,r.left) for r in group]
            counts=dict(zip(group,draws))
            pair=self.backend.verify_fixed_pair(tokens,draws)
        if (duo and all((plan or r.drafts)==3 and len(r.proposal)==3 for r in group)
                and hasattr(self.backend,'verify_pair')):
            pair=self.backend.verify_pair(tokens,group[0].ignore_eos,group[1].ignore_eos)
        if pair:
            self.stats['fused_pair']+=1
            target=pair[0][0]+pair[1][0]
            by_writer=dict(zip(group,pair))
        else:
            target = fused[0] if fused else run(rows,index)
        if any(r.sampling is not None for r in group):
            plans = ((r,s.stop-s.start) for r,s in spans.items())
            target = e2_sampling.draw(self.backend, target, plans)
        self.stats['writes'] += 1
        self.stats['verified'] += len(target)
        draft_rows = [PAD]*len(rows)
        todo = {}
        for r in group:
            was_drafted = bool(r.proposal)
            new, stop = self.accept(r,target[spans[r]],counts[r] if counts else fixed)
            if pair and len(new)!=by_writer[r][2]:
                raise RuntimeError("unexpected paired acceptance")
            if fused and len(new)!=fused[2]:
                raise RuntimeError("unexpected multi-row acceptance")
            if r.sampling is not None:
                r.sampling.commit(len(new))
            if r.planner and not r.from_lookup and not stop and len(new)<r.left:
                r.planner.observe(len(r.proposal),len(new))
            if plan:self.stats[f'depth_d{plan}']+=1
            r.from_lookup=False
            r.proposal.clear()
            r.output.extend(new)
            r.pos += len(new)
            r.left -= len(new)
            r.steps += 1
            self.stats['output_tokens'] += len(new)
            if was_drafted:
                self.stats['drafted_steps'] += 1
                self.stats['drafted_tokens'] += len(new)
            reason = 'stop' if stop else ('length' if r.left == 0 else None)
            r.response.put((new, r.steps, reason, r.slot.hit))
            if reason:
                self.leave(r)
            elif r.drafts:
                # Rejected target rows will be overwritten before they become
                # visible. The last accepted row seeds each subsequent draft.
                for j,t in zip(index[spans[r]],new):
                    draft_rows[j] = rows[j][:3]+(t,)
                todo[r] = j
        if not todo:
            return
        if multi and len(group)==len(todo):
            guesses=multi_lookup.allocate(group,self.multi)
            if guesses:
                # The cooperative kernel advanced both MTP caches already.
                # Otherwise keep all accepted rows in draft_rows. If any
                # conventional writers remain their first draft call
                # updates all histories, even rows without a draft head.
                self.stats['multi_batches']+=1
                for r,guess in guesses.items():
                    del todo[r]
                    r.mtp=r.pos
                    r.proposal.extend(guess)
                    r.from_lookup=True
                    self.stats['multi_steps']+=1
                    self.stats['multi_tokens']+=len(guess)
                if not todo:
                    if not pair:self.backend.run(draft_rows, [], draft=True)
                    return
        if pair:
            for r in todo:
                r.mtp=r.pos
                r.proposal.extend(by_writer[r][1])
            return
        if self.lookup and len(group)==1 and len(self.live)==1:
            r = group[0]
            if r.drafts==7 and r.sampling is None and r.left>=16 and len(r.output)>=32:
                if not hasattr(r, '_lookup_prompt'):
                    r._lookup_prompt = e2_lookup.array('I', r.ids).tobytes()
                guess = e2_lookup.candidate(r._lookup_prompt, r.output, 63, r.left)
                if guess:
                    # Preserve the full MTP history on all accepted rows.
                    # Only the uncommitted proposals come from the prompt.
                    if not fused:self.backend.run(draft_rows, [], draft=True)
                    r.mtp = r.pos
                    r.from_lookup=True
                    r.proposal.extend(guess)
                    self.stats['lookup_steps'] += 1
                    self.stats['lookup_tokens'] += len(guess)
                    return
        if fused:
            r=group[0]
            r.mtp = r.pos
            r.proposal.extend(fused[1])
            return
        # Preserve row index, owner and hidden state through all rounds.
        # First round fills accepted rows even for a 1-token remainder.
        if getattr(self.backend, 'chain_enabled', False) and len(rows) <= 64 and len(todo) <= 16:
            depths = {min(plan or r.drafts, r.left-1) for r in todo}
            if len(depths) == 1 and 2 <= (rounds := depths.pop()) <= 7:
                flat = self.backend.chain(draft_rows, list(todo.values()), rounds)
                for j, r in enumerate(todo):
                    r.mtp = r.pos
                    r.proposal.extend(flat[j::len(todo)])
                return
        depth = 0
        while todo:
            heads = {r:j for r,j in todo.items() if r.left>depth+1}
            predictions = self.backend.run(draft_rows, list(heads.values()), draft=True)
            if depth == 0:
                for r in todo:
                    r.mtp = r.pos
            active = {}
            new_rows = [PAD]*len(rows)
            for (r,j),t in zip(heads.items(),predictions):
                r.proposal.append(t)
                p = r.pos + depth
                if depth+1 < (plan or r.drafts) and depth+2 < r.left:
                    new_rows[j] = (p, r.slot.base, 0, t)
                    active[r] = j
            draft_rows, todo = new_rows, active
            depth += 1
