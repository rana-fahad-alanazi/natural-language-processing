from collections.abc import Sequence, Mapping
from typing import Type, Tuple, Dict
import collections
import numpy as np
import os
import sys
_cd_: str = os.path.abspath(os.path.dirname(__file__))
for _dir_ in [_cd_, os.path.join(_cd_, "..", "..")]:
    if _dir_ not in sys.path:
        sys.path.append(_dir_)
del _cd_
from lm import LM, StateType
from vocab import Vocab, START_TOKEN, END_TOKEN
NgramType: Type = Type["Ngram"]
class Ngram(LM):
    def __init__(self: NgramType, n: int, data: Sequence[Sequence[str]], smoothing: float = 1.0) -> None:
        self.n = n
        self.smoothing = smoothing
        self.vocab: Vocab = Vocab()
        self.ngram_counts: Dict[Tuple[int, ...], collections.Counter] = {}
        for line in data:
            val = [START_TOKEN] * (n - 1) + list(line) + [END_TOKEN]
            for tk in val:
                self.vocab.add(tk)
            for i in range(len(val) - n + 1):
                ctext = tuple(self.vocab.numberize(t) for t in val[i:i + n - 1])
                next = self.vocab.numberize(val[i + n - 1])
                if ctext not in self.ngram_counts:
                    self.ngram_counts[ctext] = collections.Counter()
                self.ngram_counts[ctext][next] += 1
        self.gram_2_logprobs: Dict[Tuple[int, ...], np.ndarray] = {}
        size = len(self.vocab)
        for c1, counter in self.ngram_counts.items():
            bsmoothing = 0.6
            total_count = sum(counter.values()) + size * bsmoothing
            logpbs = np.full(size, np.log(bsmoothing / total_count))  # Adjusted smoothing
            for token, count in counter.items():
                logpbs[token] = np.log((count + bsmoothing) / total_count)

            for tk, cnt in counter.items():
                logpbs[tk] = np.log((cnt + self.smoothing) / total_count)
            self.gram_2_logprobs[c1] = logpbs
    def start(self: NgramType) -> StateType:
        result = np.array([self.vocab.numberize(START_TOKEN)] * (self.n - 1))
        assert result.shape == (self.n - 1,), f"incorrect:( expected {(self.n - 1,)} but I got {result.shape}"
        return result
    def step(self: NgramType, q: StateType, w_idx: int) -> Tuple[StateType, Mapping[int, float]]:
        if not isinstance(q, np.ndarray):
            q = np.array(q) #luck in
        val = np.append(q, w_idx)[-self.n + 1:]
        assert val.shape == (self.n - 1,), f"mismatch:( expected {(self.n - 1,)} but I got {val.shape}"
        valpb = self.gram_2_logprobs.get(
            tuple(val),
            np.full(len(self.vocab), np.log(self.smoothing / (
                sum(self.ngram_counts.get(tuple(val), {}).values()) + len(self.vocab) * self.smoothing))))
        valpb[self.vocab.numberize(START_TOKEN)] = -np.inf
        valpb = valpb - np.logaddexp.reduce(valpb)
        return val, valpb



