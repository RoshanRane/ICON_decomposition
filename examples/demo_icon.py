"""Demo of ICON on synthetic data (CPU, a few seconds).

A fake "layer" H (n x p) is built from the outcome y and two concepts c1, c2 only. Other concepts are correlated with
what H encodes but are never used by the "network" (c3, c4, and the decoy d, which correlates with y at r = 0.6),
or are pure noise (null1..null10). A cross-validated linear probe decodes every concept that is correlated with
y, c1 or c2 from H, whereas ICON allocates H's variance conditionally on all the other concepts and the outcome,
so the unused concepts receive (almost) no relevance.

Run:  python examples/demo_icon.py
"""
import os
import sys

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from icon.icon import ICON  # noqa: E402


def make_data(n=2000, p=256, seed=0):
    rng = np.random.default_rng(seed)
    mix = lambda a, b, r: r * a + np.sqrt(1 - r ** 2) * b  # unit-variance variable with correlation r to `a`
    y = rng.standard_normal(n)
    c1 = mix(y, rng.standard_normal(n), 0.5)         # shortcut candidate: correlated with the outcome, used by the layer
    c2 = rng.standard_normal(n)                      # independent concept, used by the layer
    c3 = mix(c1, rng.standard_normal(n), 0.6)        # correlated with c1, NOT used
    c4 = mix(c2, rng.standard_normal(n), 0.6)        # correlated with c2, NOT used
    c5 = rng.standard_normal(n)                      # independent, NOT used
    d = mix(y, rng.standard_normal(n), 0.6)          # decoy: correlated with the outcome, NOT used
    nulls = rng.standard_normal((n, 10))
    concepts = {"y": y, "c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "d": d,
                **{f"null{i + 1}": nulls[:, i] for i in range(10)}}
    roles = {"y": "outcome, used", "c1": "used (corr. with y)", "c2": "used", "c3": "unused (corr. with c1)",
             "c4": "unused (corr. with c2)", "c5": "unused", "d": "decoy, unused (r=0.6 with y)"}
    W = rng.standard_normal((3, p))                  # the layer reads y, c1, c2 through random loadings, plus noise
    H = np.stack([y, c1, c2], axis=1) @ W + 1.0 * rng.standard_normal((n, p))
    return H, concepts, roles


def run(seed=0):
    H, concepts, roles = make_data(seed=seed)
    names = list(concepts)
    C = np.stack([concepts[k] for k in names], axis=1)

    icon = ICON().fit(H, C)
    relevance = icon.compute_icon_relevance(names)  # {concept: share of Var(H), ..., 'unexplained': share}

    probe_r2 = {}
    for k in names:
        pred = cross_val_predict(RidgeCV(alphas=np.logspace(0, 4, 9)), H, concepts[k], cv=5)
        probe_r2[k] = 1 - np.sum((concepts[k] - pred) ** 2) / np.sum((concepts[k] - concepts[k].mean()) ** 2)
    return names, roles, relevance, probe_r2, icon


if __name__ == "__main__":
    names, roles, relevance, probe_r2, icon = run()
    print(f"ICON components kept: {icon.n_components_out}\n")
    print(f"{'concept':<9}{'role':<30}{'ICON share of Var(H)':>22}{'probe R2 (5-fold CV)':>22}")
    for k in names:
        print(f"{k:<9}{roles.get(k, 'null'):<30}{relevance[k]:>22.3f}{probe_r2[k]:>22.3f}")
    print(f"{'unexplained':<39}{relevance['unexplained']:>22.3f}")
    total = sum(relevance.values())
    print(f"\nshares + unexplained = {total:.6f}")

    assert abs(total - 1) < 1e-8, "ICON shares and 'unexplained' must sum to 1"
    unused = ["c3", "c4", "c5", "d"] + [f"null{i + 1}" for i in range(10)]
    assert max(relevance[k] for k in unused) < 0.02, "unused concepts should get ~no ICON relevance"
    assert probe_r2["d"] > 0.2, "the decoy should be decodable by the probe through its correlation with y"
    assert relevance["y"] + relevance["c1"] + relevance["c2"] > 0.5, "the concepts the layer reads should dominate"
    print("OK: the decoy d is decodable (probe R2 > 0.2) but receives < 0.02 of ICON's variance share.")
