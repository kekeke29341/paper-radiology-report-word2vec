import numpy as np
import pytest

from radword2vec.corpus import FINDINGS, generate_reports
from radword2vec.sgns import SkipGramNegativeSampling, build_vocabulary


def test_generate_reports_deterministic_and_nonempty():
    a = generate_reports(20, seed=0)
    b = generate_reports(20, seed=0)
    assert a == b
    assert all(len(sentence) >= 3 for sentence in a)
    flat = {tok for sentence in a for tok in sentence}
    assert "肺" in flat and "認める" in flat


def test_build_vocabulary_min_count():
    sentences = [["a", "b", "a"], ["a", "c"]]
    vocab = build_vocabulary(sentences, min_count=2)
    assert vocab.tokens == ["a"]
    assert vocab.token_to_id["a"] == 0
    full = build_vocabulary(sentences)
    assert set(full.tokens) == {"a", "b", "c"}


def test_sgns_training_reduces_loss_and_finds_similar_findings():
    reports = generate_reports(320, seed=0)
    vocab = build_vocabulary(reports)
    model = SkipGramNegativeSampling(
        vocab, dim=24, window=2, negative=5, learning_rate=0.05, epochs=6, seed=0
    ).fit(reports)
    assert model.loss_history_[-1] < model.loss_history_[0]
    neighbors = [tok for tok, _ in model.nearest_neighbors("結節", topn=3)]
    assert len(neighbors) == 3
    assert "結節" not in neighbors
    assert {"陰影", "腫瘤"} & set(neighbors)
    assert set(neighbors).issubset(set(vocab.tokens))


def test_sgns_is_deterministic_given_seed():
    reports = generate_reports(60, seed=1)
    vocab = build_vocabulary(reports)
    m1 = SkipGramNegativeSampling(vocab, dim=8, epochs=2, seed=3).fit(reports)
    m2 = SkipGramNegativeSampling(vocab, dim=8, epochs=2, seed=3).fit(reports)
    np.testing.assert_allclose(m1.W_in, m2.W_in)
    np.testing.assert_allclose(m1.W_out, m2.W_out)


def test_sgns_validation_errors():
    reports = generate_reports(10, seed=0)
    vocab = build_vocabulary(reports)
    model = SkipGramNegativeSampling(vocab)
    with pytest.raises(RuntimeError):
        model.vector("肺")
    with pytest.raises(RuntimeError):
        model.nearest_neighbors("肺")
    model.fit(reports[:5])
    with pytest.raises(KeyError):
        model.vector("存在しない語")
