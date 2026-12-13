"""Byte-pair encoding (BPE) tokenizer, from scratch, pure Python.

Intuition: imagine cutting words into Lego bricks. Frequent chunks
("the", "ing", " model") become single bricks; rare words are built from
smaller bricks. BPE learns which bricks to create by repeatedly merging
the most frequent neighboring pair.

Worked example: corpus "low lower lowest" -> merges learn "l"+"o"->"lo",
"lo"+"w"->"low", so "lowest" = ["low", "e", "s", "t"] before more merges.
"""
from __future__ import annotations
import json, re
from collections import Counter

SPECIAL = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>"]
_SPLIT = re.compile(r"\s+|\w+|[^\w\s]")   # keep whitespace as its own tokens

class BPETokenizer:
    def __init__(self):
        self.merges: list[tuple[str, str]] = []
        self.vocab: dict[str, int] = {}
        self._ranks: dict[tuple[str, str], int] = {}

    # -- training ---------------------------------------------------------
    def train(self, text: str, vocab_size: int = 512) -> "BPETokenizer":
        words = Counter(_SPLIT.findall(text))
        # Each word starts as single characters; </w> marks word end.
        splits = {w: list(w) + ["</w>"] for w in words}
        base = set(SPECIAL) | {"</w>"} | {c for w in words for c in w}
        merges = []
        while len(base) + len(merges) < vocab_size:
            pairs = Counter()
            for w, syms in splits.items():
                for a, b in zip(syms, syms[1:]):
                    pairs[(a, b)] += words[w]
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            merges.append(best)
            merged = best[0] + best[1]
            for w, syms in splits.items():
                out, i = [], 0
                while i < len(syms):
                    if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best:
                        out.append(merged); i += 2
                    else:
                        out.append(syms[i]); i += 1
                splits[w] = out
        self.merges = merges
        tokens = SPECIAL + ["</w>"] + sorted({c for w in words for c in w})
        tokens += [a + b for a, b in merges]
        self.vocab = {t: i for i, t in enumerate(dict.fromkeys(tokens))}
        self._ranks = {p: i for i, p in enumerate(merges)}
        return self

    # -- encode / decode ----------------------------------------------------
    def _encode_word(self, word: str) -> list[str]:
        syms = list(word) + ["</w>"]
        while len(syms) > 1:
            pairs = [(self._ranks.get((a, b), 10**9), i) for i, (a, b) in enumerate(zip(syms, syms[1:]))]
            rank, i = min(pairs)
            if rank == 10**9:
                break
            syms = syms[:i] + [syms[i] + syms[i + 1]] + syms[i + 2:]
        return syms

    def encode(self, text: str) -> list[int]:
        ids = []
        for chunk in _SPLIT.findall(text):
            if chunk in SPECIAL:
                ids.append(self.vocab[chunk]); continue
            for sym in self._encode_word(chunk):
                if sym in self.vocab:
                    ids.append(self.vocab[sym])
                else:  # unseen characters: fall back per character, skip unknown
                    ids += [self.vocab[c] for c in sym if c in self.vocab]
        return ids

    def decode(self, ids: list[int]) -> str:
        inv = {i: t for t, i in self.vocab.items()}
        text = "".join(inv.get(i, "") for i in ids)
        return text.replace("</w>", "")

    def __len__(self) -> int:
        return len(self.vocab)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"merges": self.merges, "vocab": self.vocab}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        tok = cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.vocab = data["vocab"]
        tok._ranks = {p: i for i, p in enumerate(tok.merges)}
        return tok

if __name__ == "__main__":
    corpus = "the model learns the tokens. the tokens teach the model. " * 20
    tok = BPETokenizer().train(corpus, vocab_size=200)
    ids = tok.encode("the model learns")
    print("vocab:", len(tok), "| ids:", ids, "| roundtrip:", repr(tok.decode(ids)))
