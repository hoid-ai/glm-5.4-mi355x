"""Contiguous KV cache for the single engine thread, in rows.

Each live request owns an immutable base and enough space to finish. Idle
requests retain valid prefixes. A branch copies the usable prefix into its
own range so the parent keeps its history. There are no GPU page tables.
"""
from dataclasses import dataclass, field
from collections import Counter


@dataclass(eq=False)
class Slot:
    base: int
    size: int
    hit: int = 0
    kept: list = field(default_factory=list)
    mtp: int = 0
    req: object = None
    used: int = 0
    busy: bool = True


def common(a, b):
    n = 0
    end = min(len(a), len(b))
    while n + 512 <= end and a[n:n+512] == b[n:n+512]:
        n += 512
    while n < end and a[n] == b[n]:
        n += 1
    return n


class Pool:
    def __init__(self, capacity, context, copy, align=512, max_active=8):
        if min(capacity, context, align, max_active) < 1:
            raise ValueError("cache dimensions must be positive")
        self.capacity = capacity
        self.context = context
        self.copy = copy
        self.align = align
        self.max_active = max_active
        self.slots = []
        self.clock = 0
        self.matches = {}
        self.stats = Counter()

    def active(self):
        return [s for s in self.slots if s.busy]

    def clear(self):
        if self.active():
            raise RuntimeError("cannot flush a live cache")
        self.slots.clear()
        self.matches.clear()

    def _round(self, n):
        return ((n + self.align - 1) // self.align) * self.align

    def _match(self, s, ids, drafts):
        # Draft row i includes token i+1. Recompute the last match even
        # without drafting, since the head needs the prompt's final row.
        n = max(0, common(s.kept, ids) - 1)
        return min(n, s.mtp) if drafts else n

    def acquire(self, ids, need, drafts=True, reuse=True):
        if not ids or need < len(ids) or need > min(self.capacity, self.context):
            raise ValueError("prompt and maximum output exceed the cache limit")
        if len(self.active()) >= self.max_active:
            return None
        slots = self.slots
        best = None
        hit = 0
        if reuse:
            for s in slots:
                if not s.kept or s.kept[0] != ids[0]:
                    continue
                n = self._match(s, ids, drafts)
                if n > hit or (n and n == hit and best.busy and not s.busy):
                    best, hit = s, n
        # Examine interval boundaries. A live range can never be moved or
        # evicted. Grow an idle continuation in place. Keep other branches
        # if a disjoint, equally reusable destination is available.
        candidates = {0}
        for s in slots:
            candidates.add(s.base + s.size)
        if best and not best.busy:
            candidates.add(best.base)
        span = self._round(need)
        for s in slots:
            if s.base >= span:
                candidates.add(s.base - span)
        candidates.add((self.capacity-need)//self.align*self.align)
        # Estimate how much of the victim would need to be read if
        # requested again, assuming retained prefixes in surviving slots.
        direct = (best is not None and not best.busy and
                  hit + 1024 >= len(best.kept) and need <= best.size)
        if direct:
            candidates = {best.base}
        redundant = {}
        # Each published prefix is an immutable list. Cache its exact
        # match with each other published prefix until either changes.
        matches = {}
        # Limit pairwise host work for very many small entries. Omitted
        # pairs merely cause the heuristic to overestimate eviction cost.
        pairs = not direct and len(slots) <= 48
        for i,s in enumerate(slots if pairs else ()):
            if not s.kept:
                continue
            redundant[s] = []
            for x in slots[:i]:
                if not x.kept or x.kept[0]!=s.kept[0] or (x.busy and s.busy):
                    continue
                key=(x,s)
                old=self.matches.get(key)
                length = old[2] if old and old[0] is x.kept and old[1] is s.kept else common(x.kept,s.kept)
                matches[key]=(x.kept,s.kept,length)
                redundant[s].append((x,length))
                redundant[x].append((s,length))
        if not direct:
            self.matches=matches
        for items in redundant.values():
            items.sort(key=lambda p:-p[1])
        choice = None
        for base in sorted(candidates):
            if base + need > self.capacity:
                continue
            size = min(self._round(need), self.capacity - base)
            victims = [s for s in slots if s.base < base + size and s.base + s.size > base]
            if any(s.busy for s in victims):
                continue
            grow = best is not None and best.base == base
            # A partially overlapping copy is never safe. Re-read instead.
            useful = hit if grow or (best not in victims and self.copy is not None) else 0
            branch = bool(best and hit + 1024 < len(best.kept))
            evicted = [s for s in victims if not (grow and s is best and not branch)]
            loss = 0
            for victim in evicted:
                common_len = next((n for s,n in redundant.get(victim,()) if s not in victims),0)
                if victim is best:common_len=max(common_len,useful)
                penalty = max(0, len(victim.kept)-common_len)
                age = self.clock-victim.used
                loss += penalty/(1+age/2)
            # A copy of 512 rows is cheaper than recomputing most rows
            # on a full model. Prefer in-place reuse when otherwise tied.
            cost = (-useful, loss + (0 if grow else useful/512), len(evicted), not grow, base)
            if choice is None or cost < choice[0]:
                choice = cost, base, size, victims, grow, useful
        if choice is None:
            self.stats["blocked"] += 1
            return None
        _, base, size, victims, grow, useful = choice
        # Invalidate every victim *before* asking the backend to write.
        # Even a failed copy can change the destination.
        self.slots = [s for s in slots if s not in victims]
        self.stats["evicted"] += len(victims) - int(grow)
        if useful and not grow:
            self.copy(best.base, base, useful)
            self.stats["copied"] += useful
            self.stats["copies"] += 1
        self.stats["reused"] += useful
        s = Slot(base, size, hit=useful)
        if useful:
            s.kept = best.kept[:useful]
            s.mtp = min(best.mtp, useful)
        self.slots.append(s)
        return s

    def mark(self, slot, kept, mtp):
        if slot not in self.slots or not slot.busy:
            raise RuntimeError("slot is not active")
        if not 0 <= mtp <= len(kept) <= slot.size:
            raise ValueError("invalid valid-prefix length")
        slot.kept = list(kept)
        slot.mtp = mtp

    def release(self, slot, kept, mtp):
        self.mark(slot, kept, mtp)
        self.clock += 1
        slot.req = None
        slot.busy = False
        slot.used = self.clock
        if kept:
            slot.size = min(slot.size, self._round(len(kept)))
        else:
            self.slots.remove(slot)
