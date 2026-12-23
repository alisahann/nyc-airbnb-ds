"""Light checks for src/s14_utils.py (synthetic data)."""
import json

import numpy as np
import pandas as pd
import pytest

import src.s14_utils as u


def _preds(n=400, seed=0):
    rng = np.random.default_rng(seed)
    base = pd.DataFrame({"listing_id": range(n), "host_id": np.arange(n) // 2, "room_type": "a", "district": "b", "accommodates": 2.0})
    y = rng.normal(4.6, 0.7, n)
    price = base.assign(y=y, Dummy=4.6, XGBoost=y + rng.normal(0, .3, n), LightGBM=y + rng.normal(0, .3, n), CatBoost=y + rng.normal(0, .3, n))
    price["Ridge FE1"] = y + rng.normal(0, .5, n)
    lab = np.repeat(rng.integers(0, 2, n // 2), 2)
    f = lambda s: np.clip(0.3 + 0.4 * lab + rng.normal(0, s, n), 0, 1)
    sh = base.assign(y=lab, Dummy=0.5, XGBoost=f(.2), LightGBM=f(.2), CatBoost=f(.2)); sh["Logistic L2"] = f(.5)
    return {"price": price, "superhost": sh}


def _freeze():
    s = {t: {m: {"rounds": 10, "params": {}, "cv": c, "threshold": 0.5} for m, c in zip(u.BOOSTERS + [u.TASKS[t]["reference"]], [.44, .43, .45, .5])} for t in u.TASKS}
    return {"settings": s, "primary": {"price": "LightGBM", "superhost": "XGBoost"}, "secondary": {"price": ["XGBoost", "CatBoost"], "superhost": ["LightGBM", "CatBoost"]},
            "reference": {t: u.TASKS[t]["reference"] for t in u.TASKS}, "thresholds": {m: 0.5 for m in s["superhost"]}, "freeze_md5": "x"}


def test_evaluate_tables():
    r = u.evaluate(_preds(), _freeze(), n_boot=100)
    s = r["price"]["scores"]
    assert ((s["ci_low"] <= s["score"]) & (s["score"] <= s["ci_high"])).mean() > 0.9
    d = r["price"]["paired"].set_index(["comparison", "metric"]).loc[("LightGBM - Ridge FE1", "log_rmse")]
    assert d["difference"] < 0 and d["excludes_0"]
    auc = r["superhost"]["paired"].set_index(["comparison", "metric"]).loc[("XGBoost - Logistic L2", "roc_auc")]
    assert auc["difference"] > 0 and auc["excludes_0"]
    assert r["superhost"]["calibration"]["n"].sum() == 400


def test_bootstrap_with_unit_weights_equals_point_scores(monkeypatch):
    p, f = _preds(), _freeze()
    class One:                                               # every host drawn exactly once
        def integers(self, a, b, n): return np.arange(n)
    monkeypatch.setattr(u.np.random, "default_rng", lambda seed: One())
    for t in p:
        models = u.model_names(f, t); thr = f["thresholds"] if t == "superhost" else {}
        a, b = u.point_scores(p[t], t, models, thr).set_index("model"), u.bootstrap(p[t], t, models, thr, 1).set_index("model").drop(columns="draw")
        cols = [c for c in b if c != "medae_usd"]
        assert np.allclose(a[cols], b[cols])


def test_pick_primary_tie_rule():
    st = _freeze()["settings"]["price"]
    def t(x, l, c, task="price"):                            # warm-up rows and the other task must be ignored
        a = pd.DataFrame({"task": task, "model": u.BOOSTERS * 2, "round": [0] * 3 + [1] * 3, "total_s": [99.] * 3 + [x, l, c]})
        return pd.concat([a, a.assign(task="other", total_s=[0.1, 5, 7] * 2)])
    assert u.pick_primary(t(1.0, 1.04, 9), st, "price")[0] == "LightGBM"      # tied -> lower CV log-RMSE
    assert u.pick_primary(t(1.0, 1.06, 9), st, "price")[0] == "XGBoost"       # not tied -> fastest
    assert u.pick_primary(t(1.0, 1.04, 1.01, "superhost"), st, "superhost")[0] == "CatBoost"   # tied -> higher ROC-AUC


def test_files_are_write_once(tmp_path):
    p = tmp_path / "a.json"; u.write_once(p, "1")
    with pytest.raises(FileExistsError):
        u.write_once(p, "2")
    body = {"a": 1}; body["freeze_md5"] = u.obj_md5({"a": 1})
    good, bad = tmp_path / "g.json", tmp_path / "b.json"
    good.write_text(json.dumps(body)); bad.write_text(json.dumps(body | {"a": 2}))
    assert u.load_freeze(good, check_inputs=False)["a"] == 1
    with pytest.raises(ValueError):
        u.load_freeze(bad, check_inputs=False)


def test_score_once_refuses_second_run(tmp_path):
    (tmp_path / "SCORED.lock").write_text("x")
    with pytest.raises(RuntimeError):
        u.score_once({}, {}, {}, tmp_path, "test")
