# SYSTEM IMPORTS
from collections.abc import Sequence
from typing import Tuple
import numpy as np
import os
import sys
_cd_: str = os.path.abspath(os.path.dirname(__file__))
if _cd_ not in sys.path:
    sys.path.append(_cd_)
del _cd_
from data.charloader import load_chars_from_file
from models.ngram.ngram import Ngram
from vocab import START_TOKEN, END_TOKEN
def train_ngram(n: int = 5) -> Ngram:
    train_data: Sequence[Sequence[str]] = load_chars_from_file("./data/large")
    if not train_data:
        raise ValueError("empty!!!!!!!!")
    val = Ngram(n, train_data)
    return val
def dev_ngram(m: Ngram) -> Tuple[int, int]:
    dev_data: Sequence[Sequence[str]] = load_chars_from_file("./data/dev")
    corr: int = 0
    total: int = 0
    for val in dev_data:
        q = m.start()
        for ci, ca in zip([START_TOKEN] + val, val + [END_TOKEN]):
            q, p = m.step(q, m.vocab.numberize(ci))
            pred = m.vocab.denumberize(np.argmax(p))
            corr += int(pred == ca)
            total += 1
    acracy = corr / total
    print(f"the development accuracy: {corr}/{total} = {acracy:.4%} !")
    return corr, total
def test_ngram(m: Ngram) -> Tuple[int, int]:
    test_data: Sequence[Sequence[str]] = load_chars_from_file("./data/test")
    corr: int = 0
    total: int = 0
    for val in test_data:
        q = m.start()
        for ci, ca in zip([START_TOKEN] + val, val + [END_TOKEN]):
            q, p = m.step(q, m.vocab.numberize(ci))
            pred = m.vocab.denumberize(np.argmax(p))
            corr += int(pred == ca)
            total += 1
    accuracy = corr / total
    print(f"the test accuracy is {corr}/{total} = {accuracy:.4%} !")
    return corr, total
def main() -> None:
    model = train_ngram(5)
    val1 = len(model.ngram_counts)
    print(f"the number of the unique 5grams seen during the training is {val1}")
    num_correct, total = dev_ngram(model)
    val2 = num_correct / total
    print(f"the development accuracy is {num_correct}/{total} = {val2:.4%}!")
    test_ngram(model)
if __name__ == "__main__":
    main()
