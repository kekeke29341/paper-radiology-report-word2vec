"""Skip-gram with negative sampling (word2vec) in NumPy.

A compact reference implementation of Mikolov et al.'s skip-gram objective:

    log sigma(u_pos^T v_c) + sum_k log sigma(-u_neg_k^T v_c)

maximised over centre-context pairs drawn from the corpus with a random
window, with negatives sampled from the unigram^0.75 distribution.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass
class Vocabulary:
    tokens: list[str]
    token_to_id: dict[str, int]
    counts: np.ndarray

    @property
    def size(self) -> int:
        return len(self.tokens)


def build_vocabulary(sentences: list[list[str]], min_count: int = 1) -> Vocabulary:
    counter: Counter[str] = Counter(tok for sent in sentences for tok in sent)
    tokens = sorted(tok for tok, count in counter.items() if count >= min_count)
    token_to_id = {tok: i for i, tok in enumerate(tokens)}
    counts = np.array([counter[tok] for tok in tokens], dtype=np.float64)
    return Vocabulary(tokens=tokens, token_to_id=token_to_id, counts=counts)


class SkipGramNegativeSampling:
    def __init__(
        self,
        vocab: Vocabulary,
        *,
        dim: int = 24,
        window: int = 2,
        negative: int = 5,
        learning_rate: float = 0.05,
        epochs: int = 10,
        seed: int = 0,
    ):
        self.vocab = vocab
        self.dim = int(dim)
        self.window = int(window)
        self.negative = int(negative)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.seed = int(seed)
        self.W_in: np.ndarray | None = None
        self.W_out: np.ndarray | None = None
        self.loss_history_: list[float] = []

    def _init_weights(self, rng: np.random.Generator) -> None:
        bound = 0.5 / self.dim
        self.W_in = rng.uniform(-bound, bound, size=(self.vocab.size, self.dim))
        self.W_out = np.zeros((self.vocab.size, self.dim))

    def _noise_distribution(self) -> np.ndarray:
        weights = np.maximum(self.vocab.counts, 1.0) ** 0.75
        return weights / weights.sum()

    @staticmethod
    def _sigmoid(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + np.exp(-x))
        z = np.exp(x)
        return z / (1.0 + z)

    def fit(self, sentences: list[list[str]]) -> "SkipGramNegativeSampling":
        rng = np.random.default_rng(self.seed)
        self._init_weights(rng)
        noise = self._noise_distribution()
        encoded = [
            [self.vocab.token_to_id[t] for t in sent if t in self.vocab.token_to_id]
            for sent in sentences
        ]
        encoded = [s for s in encoded if len(s) >= 2]
        self.loss_history_ = []
        lr = self.learning_rate
        for _ in range(self.epochs):
            total_loss = 0.0
            n_pairs = 0
            for sent in encoded:
                for pos, centre in enumerate(sent):
                    win = int(rng.integers(1, self.window + 1))
                    lo = max(0, pos - win)
                    hi = min(len(sent), pos + win + 1)
                    for ctx_pos in range(lo, hi):
                        if ctx_pos == pos:
                            continue
                        context = sent[ctx_pos]
                        v = self.W_in[centre].copy()
                        pos_dot = float(self.W_out[context] @ v)
                        total_loss += float(np.logaddexp(0.0, -pos_dot))
                        g_pos = self._sigmoid(pos_dot) - 1.0
                        neg_ids = rng.choice(self.vocab.size, size=self.negative, p=noise)
                        neg_scores = self.W_out[neg_ids] @ v
                        total_loss += float(np.sum(np.logaddexp(0.0, neg_scores)))
                        g_neg = 1.0 / (1.0 + np.exp(-np.clip(neg_scores, -30, 30)))

                        grad_v = g_pos * self.W_out[context] + g_neg @ self.W_out[neg_ids]
                        self.W_out[context] -= lr * g_pos * v
                        grad_out_neg = lr * g_neg[:, None] * v[None, :]
                        np.add.at(self.W_out, neg_ids, -grad_out_neg)
                        self.W_in[centre] -= lr * grad_v
                        n_pairs += 1
            self.loss_history_.append(total_loss / max(n_pairs, 1))
        return self

    def vector(self, word: str) -> np.ndarray:
        if self.W_in is None:
            raise RuntimeError("fit() must be called before vector()")
        if word not in self.vocab.token_to_id:
            raise KeyError(word)
        return self.W_in[self.vocab.token_to_id[word]]

    def nearest_neighbors(self, word: str, topn: int = 5) -> list[tuple[str, float]]:
        if self.W_in is None:
            raise RuntimeError("fit() must be called before nearest_neighbors()")
        if word not in self.vocab.token_to_id:
            raise KeyError(word)
        matrix = self.W_in
        norms = np.linalg.norm(matrix, axis=1)
        norms[norms == 0] = 1.0
        unit = matrix / norms[:, None]
        query_id = self.vocab.token_to_id[word]
        sims = unit @ unit[query_id]
        sims[query_id] = -np.inf
        order = np.argsort(-sims)[:topn]
        return [(self.vocab.tokens[int(i)], float(sims[int(i)])) for i in order]
