"""Synthetic Japanese radiology-report corpus (pre-tokenised, space separated).

The sentences are templates over a small radiology grammar: organ, finding,
modality/qualifier and whether the finding is affirmed, suspected or denied.
No real reports or patient data are used.  The aim is a small corpus in which
finding words such as 結節 / 腫瘤 / 嚢胞 share contexts, so that word vectors
can be inspected with nearest neighbours.
"""
from __future__ import annotations

import numpy as np

ORGANS = ("右 肺", "左 肺", "両 肺", "肝", "膵", "右 腎", "左 腎", "脾", "脳", "骨")
FINDINGS = ("結節", "腫瘤", "嚢胞", "陰影", "石灰化", "炎症")
SIZES = ("小", "数 mm", "1 cm 大", "多発")
STATEMENTS = (
    "を 認める",
    "を 疑う",
    "を 認めない",
    "が 考えられる",
)
EXTRAS = (
    "明らか な 異常 は 認めない",
    "異常 所見 なし",
    "経過 観察 と する",
)


def generate_reports(n_reports: int = 320, seed: int = 0) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    reports: list[list[str]] = []
    for _ in range(n_reports):
        if rng.random() < 0.12:
            sentence = EXTRAS[int(rng.integers(len(EXTRAS)))].split()
        else:
            organ = ORGANS[int(rng.integers(len(ORGANS)))]
            finding = FINDINGS[int(rng.integers(len(FINDINGS)))]
            statement = STATEMENTS[int(rng.integers(len(STATEMENTS)))]
            tokens = organ.split() + ["に"]
            if finding in ("結節", "腫瘤", "陰影") and rng.random() < 0.6:
                tokens += [SIZES[int(rng.integers(len(SIZES)))], "の"]
            tokens += [finding, "を"] if statement.startswith("を") else [finding]
            if statement.startswith("を"):
                tokens += statement.split()[1:]
            else:
                tokens += statement.split()
            sentence = tokens
        reports.append(sentence)
    return reports
