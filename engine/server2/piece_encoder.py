"""Cache GLM prompt pieces between literal added tokens across chat turns."""
from collections import OrderedDict
import re
import threading


class PieceEncoder:
    def __init__(self, tokenizer, max_chars=200_000_000, max_entries=131_072):
        self.tokenizer = tokenizer
        added = tokenizer.get_added_tokens_decoder()
        if any(t.lstrip or t.rstrip or t.single_word or t.normalized
               for t in added.values()):
            raise AssertionError("an added token takes in its surroundings: pieces are not independent")
        self.ids = {t.content: i for i, t in added.items()}
        markers = sorted(self.ids, key=len, reverse=True)
        self.split = re.compile("(" + "|".join(map(re.escape, markers)) + ")") if markers else None
        self.max_chars = max_chars
        self.max_entries = max_entries
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.held = 0

    def clear(self):
        with self.lock:
            self.cache.clear()
            self.held = 0

    def _piece(self, text):
        with self.lock:
            if text in self.cache:
                self.cache.move_to_end(text)
                return self.cache[text]
        # Tokenization can be expensive. Concurrent misses may compute the
        # same answer, but only one thread charges the entry against the limit.
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if len(text) <= self.max_chars and self.max_entries > 0:
            with self.lock:
                if text not in self.cache:
                    self.cache[text] = ids
                    self.held += len(text)
                    while self.held > self.max_chars or len(self.cache) > self.max_entries:
                        self.held -= len(self.cache.popitem(last=False)[0])
        return ids

    def __call__(self, text):
        if not self.split:
            return self.tokenizer.encode(text, add_special_tokens=False).ids
        out = []
        for piece in self.split.split(text):
            if piece in self.ids:
                out.append(self.ids[piece])
            elif piece:
                out.extend(self._piece(piece))
        return out
