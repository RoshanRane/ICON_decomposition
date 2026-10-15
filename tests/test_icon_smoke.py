"""Smoke tests for ICON (CPU, ~15 s). Run with `pytest tests/` or, without pytest, `python tests/test_icon_smoke.py`."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
import demo_icon  # noqa: E402
from icon.icon import ICON  # noqa: E402


def test_shares_sum_to_one_and_decoy_gets_no_relevance():
    for seed in (0, 1):
        names, _, relevance, probe_r2, icon = demo_icon.run(seed=seed)
        assert abs(sum(relevance.values()) - 1) < 1e-8
        assert 0 <= relevance["unexplained"] <= 1
        assert all(relevance[k] >= 0 for k in names)
        assert relevance["d"] < 0.02 and probe_r2["d"] > 0.2           # decodable by a probe, not used by the layer
        assert relevance["y"] + relevance["c1"] + relevance["c2"] > 0.5  # the concepts the layer reads dominate
        assert 1 <= icon.n_components_out <= 10


def test_deterministic():
    assert demo_icon.run(seed=0)[2] == demo_icon.run(seed=0)[2]


def test_fitted_shapes():
    H, concepts, _ = demo_icon.make_data(n=500, p=64, seed=0)
    C = np.stack(list(concepts.values()), axis=1)
    icon = ICON().fit(H, C)
    c = icon.n_components_out
    assert icon.x_weights_.shape == (64, c) and icon.y_weights_.shape == (C.shape[1], c)
    assert icon.total_effects_.shape == (C.shape[1], c)


def test_rejects_nan():
    H, concepts, _ = demo_icon.make_data(n=200, p=32, seed=0)
    C = np.stack(list(concepts.values()), axis=1)
    H[0, 0] = np.nan
    try:
        ICON().fit(H, C)
    except ValueError:
        return
    raise AssertionError("NaN input should raise ValueError")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
