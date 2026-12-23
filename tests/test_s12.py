"""Light checks for src/s12_utils.py (synthetic data)."""
import numpy as np
import pandas as pd

from src.s12_utils import CLUSTER_FEATURES, cramers_v, epsilon_squared, host_bootstrap_ari, order_by_size, cluster_pipeline, select_k


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = np.repeat([0, 1], n // 2)
    X = pd.DataFrame({c: np.exp(rng.normal(1 + 2 * g, 0.2)) for c in CLUSTER_FEATURES})
    X.loc[0, "bedrooms"] = np.nan
    return X, g


def test_bootstrap_recovers_clear_clusters():
    X, _ = _toy()
    lab = cluster_pipeline(2).fit_predict(X)
    b = host_bootstrap_ari(X, np.arange(len(X)) // 2, {2: lab}, n_boot=3)
    assert b.ari_all.min() > 0.95 and b.oob_share.between(0.2, 0.5).all()


def test_order_and_effect_sizes():
    assert order_by_size([5, 5, 5, 0, 0, 2]).tolist() == [1, 1, 1, 2, 2, 3]
    X, g = _toy()
    assert epsilon_squared(X["accommodates"], g) > 0.7 and abs(cramers_v(g, g) - 1) < 1e-9


def test_select_k_rule():
    t = pd.DataFrame({"k": [2, 3, 4, 5], "silhouette": [0.30, 0.295, 0.40, 0.29], "ari_mean": [0.9, 0.9, 0.5, 0.9],
                      "min_share": [0.2, 0.2, 0.2, 0.01], "above_null": [True] * 4})
    assert select_k(t) == 2 and select_k(t, min_k=3) == 3
    assert select_k(t.assign(above_null=False)) is None
