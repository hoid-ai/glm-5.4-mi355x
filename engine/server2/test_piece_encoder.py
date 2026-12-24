"""Run from server2 with WEIGHTS pointing to the GLM checkpoint."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import unittest

from piece_encoder import PieceEncoder


class PieceEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.getenv("WEIGHTS"):
            raise unittest.SkipTest("set WEIGHTS to the checkpoint directory")
        from tokenizers import Tokenizer
        cls.tk = Tokenizer.from_file(str(Path(os.environ["WEIGHTS"]) / "tokenizer.json"))

    def test_identity(self):
        enc = PieceEncoder(self.tk)
        examples = [
            "", "  x \t\n", "𝄞 e\u0301 👨‍👦 مرحبا जी 你好 Ελληνικά\r\n",
            "[gMASK]<sop><|user|>def f(x):\n    return x + 1\n<|assistant|>",
            '<tool_call>lookup<arg_key>q</arg_key><arg_value>冰</arg_value></tool_call>',
            "<|observation|><tool_response>{}</tool_response>\n<|assistant|><think>",
        ]
        for token in self.tk.get_added_tokens_decoder().values():
            examples.extend(["中" + token.content + "é", token.content * 2,
                             "\n " + token.content + "  ", token.content[:-1]])
        for text in examples:
            expected = self.tk.encode(text, add_special_tokens=False).ids
            self.assertEqual(enc(text), expected)
            enc(text).clear()
            self.assertEqual(enc(text), expected)

    def test_concurrent_eviction(self):
        enc = PieceEncoder(self.tk, max_chars=50, max_entries=3)
        texts = ["<|user|>共通<|assistant|>" + str(i) * i for i in range(64)]
        expected = [self.tk.encode(t, add_special_tokens=False).ids for t in texts]
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(enc, texts * 4)), expected * 4)
        self.assertLessEqual(enc.held, 50)
        self.assertEqual(enc.held, sum(map(len, enc.cache)))
        self.assertLessEqual(len(enc.cache), 3)
        enc.clear()
        self.assertFalse(enc.cache)
        self.assertEqual(enc.held, 0)

    def test_unsafe_added_tokens(self):
        from tokenizers import AddedToken, Tokenizer, models
        for flag in ("lstrip", "rstrip", "single_word", "normalized"):
            tk = Tokenizer(models.WordLevel({"x": 0}))
            tk.add_tokens([AddedToken("<special>", **{"normalized": False, flag: True})])
            with self.assertRaises(AssertionError):
                PieceEncoder(tk)


if __name__ == "__main__":
    unittest.main()
