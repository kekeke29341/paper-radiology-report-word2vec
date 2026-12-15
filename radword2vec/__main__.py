import time

from .corpus import generate_reports
from .sgns import SkipGramNegativeSampling, build_vocabulary


def main() -> None:
    reports = generate_reports(320, seed=0)
    vocab = build_vocabulary(reports)
    model = SkipGramNegativeSampling(
        vocab, dim=24, window=2, negative=5, learning_rate=0.05, epochs=6, seed=0
    )
    t0 = time.time()
    model.fit(reports)
    elapsed = time.time() - t0

    print("Skip-gram with negative sampling on synthetic radiology reports")
    print("(not the 2014 study code or data)\n")
    print(f"reports: {len(reports)}, vocabulary: {vocab.size}, dimension: {model.dim}")
    print(f"loss: {model.loss_history_[0]:.3f} -> {model.loss_history_[-1]:.3f} ({elapsed:.1f}s)")
    for word in ("結節", "腫瘤", "嚢胞", "認める", "認めない"):
        neighbours = ", ".join(f"{tok} ({sim:.2f})" for tok, sim in model.nearest_neighbors(word, 5))
        print(f"  {word}: {neighbours}")


if __name__ == "__main__":
    main()
