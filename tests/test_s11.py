"""Tests for src/s11_utils.py (run: python tests/test_s11.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))


def test_s11_threshold_is_cross_fitted():
    from src.s11_utils import crossfit_threshold, f1_threshold
    y = np.array([0, 0, 1, 1] * 2); s = np.array([.1, .2, .8, .9, .1, .2, .8, .9]); f = np.repeat([0, 1], 4)
    assert f1_threshold(y, s) == 0.8
    s2 = s.copy(); s2[4:] += 5                                  # fold 1 on another scale
    t = crossfit_threshold(y, s2, f)
    assert t.loc[0, "threshold"] == 5.8 and t.loc[0, "f1"] == 0  # fold 0 judged only by fold 1's threshold
    assert crossfit_threshold(y, s, f)["f1"].eq(1).all()


def test_s11_select_auc_and_best_step():
    from src.s11_utils import best_step_auc, select_auc
    rows = [{"config": c, "fold": k, "roc_auc": a + 0.01 * k, "pr_auc": 0.4}
            for c, a in [("simple", 0.7990), ("complex", 0.8)] for k in range(5)]
    tab, chosen, strict = select_auc(pd.DataFrame(rows), {"simple": 0, "complex": 1})
    assert chosen == "simple" and strict == "complex"
    cur = pd.DataFrame([{"config": "a", "step": s, "fold": k, "roc_auc": v} for s, v in [(1, .6), (2, .8), (3, .7)] for k in range(2)])
    assert set(best_step_auc(cur)["step"]) == {2}


def test_s11_host_helpers():
    from src.s11_utils import host_bootstrap, host_level_auc, host_subsample
    rng = np.random.default_rng(0); hosts = np.repeat(np.arange(200), 3); fold = hosts % 2
    y = (hosts % 5 == 0).astype(int); s = y + rng.normal(size=len(y))
    idx = host_subsample(hosts, 100, 1)
    assert 0 < len(idx) <= 100 and not set(hosts[idx]) & set(np.delete(hosts, idx))   # whole hosts only
    b = host_bootstrap(y, s, fold, hosts, n_boot=30)
    assert (b["ci_low"] <= b["roc_auc"]).all() and (b["roc_auc"] <= b["ci_high"]).all()
    assert abs(b.loc[1, "roc_auc"] - host_level_auc(y, s, fold, hosts)) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print("PASS", name)
