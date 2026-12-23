"""S14 helpers (D33-D34, REVIEW #25): frozen models, speed measurement, freeze file, one-time scoring, final evaluation.

Order of use: Part A (training data only) times the boosters, writes the freeze file and rehearses everything on a
pseudo-test. Part B calls score_once() with the real test set exactly once; all later numbers come from the saved predictions.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from src.cv_utils import classification_metrics, regression_metrics
from src.preprocess import feature_spec, make_capacity_preprocessor, make_preprocessor, spec_columns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"
OUT_DIR = PROJECT_ROOT / "artifacts" / "s14"
SEED, THREADS, TIE, N_BOOT = 42, 4, 1.05, 2000
BOOSTERS = ["XGBoost", "LightGBM", "CatBoost"]
TASKS = {"price": {"reference": "Ridge FE1", "metric": "log_rmse", "lower_is_better": True},
         "superhost": {"reference": "Logistic L2", "metric": "roc_auc", "lower_is_better": False}}
CODE_FILES = ["src/s14_utils.py", "src/preprocess.py", "src/cv_utils.py", "src/split_utils.py", "src/data_utils.py"]
DATA_FILES = ["data/processed/ny_listings_enriched.pkl", "data/splits/train_test_split.csv",
              "data/splits/cv_folds_price.csv", "data/splits/cv_folds_superhost.csv"]


# ---------------------------------------------------------------- hashes and environment
def md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def obj_md5(obj) -> str:
    return hashlib.md5(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def input_hashes() -> dict:
    return {f: md5(PROJECT_ROOT / f) for f in DATA_FILES + CODE_FILES}


def versions() -> dict:
    v = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()}
    return v | {m: importlib.import_module(m).__version__ for m in ("sklearn", "numpy", "pandas", "xgboost", "lightgbm", "catboost")}


# ---------------------------------------------------------------- frozen settings and models
def frozen_settings(table_dir: Path = TABLE_DIR) -> dict:
    """Settings chosen in S9-S11, read from the saved result tables (never typed by hand)."""
    a = pd.read_csv(table_dir / "10_final_comparison.csv")
    b = pd.read_csv(table_dir / "11_final_comparison.csv").set_index("model")
    thr = pd.read_csv(table_dir / "11_thresholds.csv").set_index("model")["frozen threshold"]
    out = {"price": {}, "superhost": {}}
    for m in BOOSTERS:
        r = a[a["model"].str.startswith(m + " ") & ~a["model"].str.contains("native")]
        if len(r) != 1:
            raise ValueError(f"{m}: expected one S10 row, found {len(r)}")
        p = ast.literal_eval(r["params"].iloc[0])
        out["price"][m] = {"rounds": int(p.pop("n_estimators")), "params": p, "cv": float(r["log_rmse"].iloc[0])}
        cfg, rounds = b.loc[m, "config"].rsplit(", ", 1)
        out["superhost"][m] = {"rounds": int(rounds.split()[0]), "params": json.loads(cfg), "cv": float(b.loc[m, "ROC-AUC"]),
                               "threshold": float(thr[m])}
    ridge = a[a["model"].str.startswith("Ridge")].iloc[0]
    out["price"]["Ridge FE1"] = {"rounds": None, "params": {"alpha": 10 ** 1.75}, "cv": float(ridge["log_rmse"])}
    out["superhost"]["Logistic L2"] = {"rounds": None, "params": json.loads(b.loc["Logistic L2", "config"]),
                                       "cv": float(b.loc["Logistic L2", "ROC-AUC"]), "threshold": float(thr["Logistic L2"])}
    return out


def target(d: pd.DataFrame, task: str) -> pd.Series:
    return np.log1p(d["price"]) if task == "price" else d["host_is_superhost"].astype(int)


class FrozenModel:
    """Preprocessing + model with fixed settings: the same classes and arguments as in S9-S11."""

    def __init__(self, task: str, name: str, setting: dict, threads: int = THREADS):
        self.task, self.name, self.setting, self.threads = task, name, setting, threads
        self.spec = feature_spec(task, "primary")

    def _parts(self):
        n, p, t = self.setting["rounds"], self.setting["params"], self.threads
        clf = self.task == "superhost"
        if self.name == "Ridge FE1":
            return make_capacity_preprocessor("scaled", self.spec, "spline"), Ridge(**p)
        if self.name == "Logistic L2":
            return make_preprocessor("scaled", self.spec), LogisticRegression(max_iter=5000, **p)
        pre = make_preprocessor("tree", self.spec)
        if self.name == "XGBoost":
            import xgboost as xgb
            return pre, (xgb.XGBClassifier if clf else xgb.XGBRegressor)(n_estimators=n, tree_method="hist", n_jobs=t, random_state=SEED, **p)
        if self.name == "LightGBM":
            import lightgbm as lgb
            return pre, (lgb.LGBMClassifier if clf else lgb.LGBMRegressor)(n_estimators=n, subsample_freq=1, n_jobs=t, random_state=SEED,
                                                                          deterministic=True, force_row_wise=True, verbose=-1, **p)
        if self.name == "CatBoost":
            import catboost as cb
            extra = {} if clf else {"loss_function": "RMSE"}
            return pre, (cb.CatBoostClassifier if clf else cb.CatBoostRegressor)(iterations=n, bootstrap_type="Bernoulli", thread_count=t, random_seed=SEED,
                                                                                 verbose=0, allow_writing_files=False, **extra, **p)
        raise ValueError(self.name)

    def fit(self, d: pd.DataFrame):
        X, y = d[spec_columns(self.spec)], target(d, self.task)
        self.pre, self.model = self._parts()
        self.model.fit(np.asarray(self.pre.fit_transform(X, y), float), y.to_numpy())
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        X = np.asarray(self.pre.transform(d[spec_columns(self.spec)]), float)
        return self.model.predict_proba(X)[:, 1] if self.task == "superhost" else np.ravel(self.model.predict(X))


# ---------------------------------------------------------------- Part A: speed
def _sh(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def machine_state() -> dict:
    """Memory, swap and (macOS) power / thermal state."""
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    therm = [ln.strip() for ln in _sh("pmset", "-g", "therm").splitlines() if "CPU_Speed_Limit" in ln or "warning level" in ln]
    power = _sh("pmset", "-g", "batt").splitlines()
    return {"free_gb": round(vm.available / 1e9, 2), "swap_out_mb": round(sw.sout / 1e6, 1), "swap_used_gb": round(sw.used / 1e9, 2),
            "power": power[0] if power else "n/a", "thermal": "; ".join(therm) or "n/a"}


def time_models(d: pd.DataFrame, task: str, settings: dict, n_predict: int = 7403, rounds: int = 5, pause: float = 10.0) -> pd.DataFrame:
    """Seconds for preprocessing + fit on all rows of d + predict on one fixed sample of TRAINING rows.

    One unmeasured warm-up per model, then `rounds` measured rounds; the order rotates; every pool is limited to THREADS.
    """
    sample = d.sample(n_predict, random_state=SEED)
    rows = []
    with threadpool_limits(limits=THREADS):
        for r in range(rounds + 1):                                   # round 0 = warm-up
            order = BOOSTERS[r % 3:] + BOOSTERS[:r % 3]
            for pos, name in enumerate(order):
                time.sleep(pause)
                before = machine_state()
                t0 = time.perf_counter(); m = FrozenModel(task, name, settings[name]).fit(d)
                t1 = time.perf_counter(); m.predict(sample)
                t2 = time.perf_counter(); after = machine_state()
                rows.append({"task": task, "round": r, "position": pos, "model": name, "fit_s": t1 - t0, "predict_s": t2 - t1, "total_s": t2 - t0,
                             "free_gb": after["free_gb"], "swap_out_mb": after["swap_out_mb"] - before["swap_out_mb"],
                             "power": after["power"], "thermal": after["thermal"]})
    return pd.DataFrame(rows)


def pick_primary(times: pd.DataFrame, settings: dict, task: str) -> tuple:
    """D33: lowest median time; models within 5 % of it are tied -> better CV score, then fewer rounds."""
    med = times[(times["task"] == task) & (times["round"] > 0)].groupby("model")["total_s"].median()
    if set(med.index) != set(BOOSTERS):
        raise ValueError(f"{task}: timing is incomplete")
    tab = pd.DataFrame({"model": med.index, "median_s": med.to_numpy()})
    tab["ratio_to_fastest"] = tab["median_s"] / tab["median_s"].min()
    tab["tied"] = tab["ratio_to_fastest"] <= TIE
    tab["cv"] = [settings[m]["cv"] for m in tab["model"]]
    tab["rounds"] = [settings[m]["rounds"] for m in tab["model"]]
    sign = 1 if TASKS[task]["lower_is_better"] else -1
    tab["_cv"] = sign * tab["cv"]
    tab = tab.sort_values(["tied", "_cv", "rounds"], ascending=[False, True, True]).drop(columns="_cv").reset_index(drop=True)
    tab.insert(0, "role", ["primary"] + ["secondary"] * (len(tab) - 1))
    return tab["model"].iloc[0], tab


# ---------------------------------------------------------------- freeze file
def write_once(path: Path, text: str) -> None:
    """Create a read-only file; an existing file is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:                                        # 'x' raises FileExistsError
        f.write(text)
    os.chmod(path, 0o444)


def write_freeze(path: Path, settings: dict, primary: dict, timing: dict) -> dict:
    body = {"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "settings": settings, "primary": primary,
            "secondary": {t: [m for m in BOOSTERS if m != primary[t]] for t in TASKS},
            "reference": {t: TASKS[t]["reference"] for t in TASKS},
            "thresholds": {m: s["threshold"] for m, s in settings["superhost"].items()},
            "preprocessing": {"boosters": "make_preprocessor('tree')", "Ridge FE1": "make_capacity_preprocessor('scaled', 'spline')",
                              "Logistic L2": "make_preprocessor('scaled')", "features": {t: feature_spec(t, "primary") for t in TASKS}},
            "rules": {"tie": TIE, "threads": THREADS, "seed": SEED, "n_boot": N_BOOT, "tasks": TASKS,
                      "reading": ["the primary model does not change after the test set is opened",
                                  "better than the reference only if the paired 95% interval excludes 0",
                                  "30% better than Dummy is an aspiration, not pass/fail",
                                  "groups under 30 listings are not interpreted"]},
            "timing": timing, "versions": versions(), "inputs_md5": input_hashes()}
    body["freeze_md5"] = obj_md5(body)
    write_once(path, json.dumps(body, indent=1))
    return body


def load_freeze(path: Path, check_inputs: bool = True) -> dict:
    """Read the freeze file and refuse it if its content, the data or the code changed."""
    f = json.loads(Path(path).read_text())
    if obj_md5({k: v for k, v in f.items() if k != "freeze_md5"}) != f["freeze_md5"]:
        raise ValueError("freeze file was edited")
    if check_inputs:
        now = input_hashes()
        changed = [k for k, v in f["inputs_md5"].items() if now.get(k) != v]
        if changed:
            raise ValueError(f"changed since the freeze: {changed}")
    return f


# ---------------------------------------------------------------- scoring, exactly once
KEEP = ["listing_id", "host_id", "room_type", "district", "accommodates"]


def score_once(train: dict, holdout: dict, freeze: dict, out_dir: Path, label: str) -> dict:
    """Fit every frozen model on train[task], predict holdout[task] once and save read-only predictions.

    Refuses to run if a lock, predictions or a manifest already exist in out_dir. Prints no score.
    """
    out_dir = Path(out_dir)
    files = {t: out_dir / f"predictions_{t}.csv" for t in TASKS}
    lock, man = out_dir / "SCORED.lock", out_dir / "manifest.json"
    if any(p.exists() for p in [lock, man, *files.values()]):
        raise RuntimeError(f"{out_dir.name}: already scored - load the saved predictions instead")
    fitted = {}
    for t in TASKS:
        if set(train[t]["host_id"]) & set(holdout[t]["host_id"]):
            raise ValueError(f"{t}: a host is in both parts")
        with threadpool_limits(limits=THREADS):
            fitted[t] = {m: FrozenModel(t, m, s).fit(train[t]) for m, s in freeze["settings"][t].items()}
    write_once(lock, time.strftime("%Y-%m-%d %H:%M:%S"))              # from here on there is no second attempt
    info = {}
    for t in TASKS:
        h = holdout[t]
        out = h[KEEP].assign(y=target(h, t).to_numpy(), Dummy=float(target(train[t], t).median() if t == "price" else target(train[t], t).mean()))
        for m, f in fitted[t].items():
            out[m] = f.predict(h)
        write_once(files[t], out.to_csv(index=False))
        info[t] = {"n_train": len(train[t]), "n_holdout": len(h), "holdout_hosts": int(h["host_id"].nunique()),
                   "holdout_md5": hashlib.md5(pd.util.hash_pandas_object(out[["listing_id", "y"]], index=False).to_numpy().tobytes()).hexdigest(),
                   "predictions_md5": md5(files[t])}
    body = {"label": label, "scored_at": time.strftime("%Y-%m-%d %H:%M:%S"), "freeze_md5": freeze["freeze_md5"], "tasks": info, "versions": versions()}
    write_once(man, json.dumps(body, indent=1))
    return body


def load_predictions(out_dir: Path, freeze: dict) -> dict:
    """Saved predictions, only if they belong to this freeze file and were not changed."""
    man = json.loads((Path(out_dir) / "manifest.json").read_text())
    if man["freeze_md5"] != freeze["freeze_md5"]:
        raise ValueError("predictions belong to another freeze file")
    out = {}
    for t in TASKS:
        p = Path(out_dir) / f"predictions_{t}.csv"
        if md5(p) != man["tasks"][t]["predictions_md5"]:
            raise ValueError(f"{p.name} was changed after scoring")
        out[t] = pd.read_csv(p)
    return out


# ---------------------------------------------------------------- evaluation of saved predictions
def model_names(freeze: dict, task: str) -> list:
    return [freeze["primary"][task], *freeze["secondary"][task], freeze["reference"][task], "Dummy"]


def host_table(p: pd.DataFrame, models: list) -> pd.DataFrame:
    """One row per host: label (constant within a host) and mean score."""
    return p.groupby("host_id", sort=False).agg(y=("y", "max"), **{m: (m, "mean") for m in models}).round(12)   # equal scores stay equal


def point_scores(p: pd.DataFrame, task: str, models: list, thresholds: dict) -> pd.DataFrame:
    rows = []
    hosts = host_table(p, models) if task == "superhost" else None
    for m in models:
        if task == "price":
            r = regression_metrics(p["y"], p[m])
        else:
            r = classification_metrics(p["y"], p[m], thresholds.get(m, 1.1))
            r.pop("prevalence")
            r |= {"flagged": float((p[m] >= thresholds.get(m, 1.1)).mean()), "brier": float(brier_score_loss(p["y"], p[m])),
                  "host_roc_auc": float(roc_auc_score(hosts["y"], hosts[m]))}
        rows.append({"model": m, **r})
    return pd.DataFrame(rows)


def _weighted_median(sorted_values, w_sorted):
    c = np.cumsum(w_sorted)
    return sorted_values[np.searchsorted(c, c[-1] / 2)]


def bootstrap(p: pd.DataFrame, task: str, models: list, thresholds: dict, n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Resample hosts with all their listings; every model is scored on the SAME draws (long table: draw, model, metrics)."""
    rng = np.random.default_rng(seed)
    code, uniq = pd.factorize(p["host_id"])
    y, H = p["y"].to_numpy(float), len(uniq)
    P = {m: p[m].to_numpy(float) for m in models}
    rows = []
    if task == "price":
        usd = np.expm1(y)
        ae = {m: np.abs(np.expm1(P[m]) - usd) for m in models}
        order = {m: np.argsort(ae[m]) for m in models}
    else:
        ht = host_table(p, models).loc[uniq]
    for b in range(n_boot):
        k = np.bincount(rng.integers(0, H, H), minlength=H).astype(float)
        w = k[code]; W = w.sum()
        for m in models:
            if task == "price":
                sse = w @ (y - P[m]) ** 2
                o = order[m]
                rows.append({"draw": b, "model": m, "log_rmse": np.sqrt(sse / W), "mae_usd": w @ ae[m] / W,
                             "medae_usd": _weighted_median(ae[m][o], w[o]), "r2_log": 1 - sse / (w @ (y - w @ y / W) ** 2)})
            else:
                hit = P[m] >= thresholds.get(m, 1.1)
                tp, fl, pos = w @ (hit * y), w @ hit, w @ y
                rows.append({"draw": b, "model": m, "roc_auc": roc_auc_score(y, P[m], sample_weight=w),
                             "pr_auc": average_precision_score(y, P[m], sample_weight=w),
                             "recall": tp / pos, "precision": tp / fl if fl else 0.0, "f1": 2 * tp / (fl + pos), "flagged": fl / W,
                             "brier": w @ (P[m] - y) ** 2 / W, "host_roc_auc": roc_auc_score(ht["y"], ht[m], sample_weight=k)})
    return pd.DataFrame(rows)


def score_table(points: pd.DataFrame, boot: pd.DataFrame) -> pd.DataFrame:
    """Point score and 95 % percentile interval, long format."""
    rows = []
    for m, g in boot.groupby("model", sort=False):
        for c in [c for c in boot.columns if c not in ("draw", "model")]:
            lo, hi = np.percentile(g[c], [2.5, 97.5])
            rows.append({"model": m, "metric": c, "score": points.set_index("model").loc[m, c], "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def paired_table(points: pd.DataFrame, boot: pd.DataFrame, pairs: list, metrics: list) -> pd.DataFrame:
    """Paired difference (first minus second model) on the same host draws."""
    pt = points.set_index("model")
    rows = []
    for a, b in pairs:
        for c in metrics:
            wide = boot.pivot(index="draw", columns="model", values=c)
            lo, hi = np.percentile(wide[a] - wide[b], [2.5, 97.5])
            rows.append({"comparison": f"{a} - {b}", "metric": c, "difference": pt.loc[a, c] - pt.loc[b, c], "ci_low": lo, "ci_high": hi,
                         "excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def error_groups(p: pd.DataFrame, model: str, task: str, threshold: float | None = None) -> pd.DataFrame:
    """Descriptive scores of one model per group. 'true price level' is conditional on the outcome."""
    d = p.assign(guests=pd.cut(p["accommodates"], [0, 1, 2, 4, 6, 100], labels=["1", "2", "3-4", "5-6", "7+"]).astype(object).fillna("unknown"))
    views = {"room type": "room_type", "borough": "district", "guests": "guests"}
    if task == "price":
        d["level"] = pd.cut(np.expm1(d["y"]), [0, 50, 100, 200, 500, np.inf], labels=["1-50", "51-100", "101-200", "201-500", "over 500"]).astype(object)
        views["true price level (outcome-conditional)"] = "level"
    order = {"level": ["1-50", "51-100", "101-200", "201-500", "over 500"]}
    rows = []
    for view, col in views.items():
        parts = {g: s for g, s in d.groupby(col)}
        for g in [g for g in order.get(col, sorted(parts)) if g in parts]:
            s = parts[g]
            base = {"view": view, "group": g, "n": len(s), "interpret": len(s) >= 30}
            if task == "price":
                usd, pred = np.expm1(s["y"]), np.expm1(s[model])
                rows.append(base | {"median_true_usd": usd.median(), "median_pred_usd": pred.median(), "log_rmse": float(np.sqrt(((s["y"] - s[model]) ** 2).mean())),
                                    "mean_log_error": float((s[model] - s["y"]).mean()), "medae_usd": float((pred - usd).abs().median())})
            else:
                hit = s[model] >= threshold
                two = s["y"].nunique() == 2
                rows.append(base | {"superhost_share": s["y"].mean(), "mean_probability": s[model].mean(), "roc_auc": roc_auc_score(s["y"], s[model]) if two else np.nan,
                                    "recall": hit[s["y"] == 1].mean() if two else np.nan, "precision": s.loc[hit, "y"].mean() if hit.any() else np.nan})
    return pd.DataFrame(rows)


def calibration_deciles(p: pd.DataFrame, model: str) -> pd.DataFrame:
    """Predicted probability vs observed share in ten equal-size groups of the predicted probability."""
    q = pd.qcut(p[model].rank(method="first"), 10, labels=range(1, 11))
    return p.groupby(q, observed=True).agg(n=("y", "size"), mean_probability=(model, "mean"), observed_share=("y", "mean")).rename_axis("decile").reset_index()


def evaluate(preds: dict, freeze: dict, n_boot: int = N_BOOT) -> dict:
    """All final tables from saved predictions."""
    res = {}
    for t, p in preds.items():
        models, thr = model_names(freeze, t), freeze["thresholds"] if t == "superhost" else {}
        prim, ref = freeze["primary"][t], freeze["reference"][t]
        pts, bt = point_scores(p, t, models, thr), bootstrap(p, t, models, thr, n_boot)
        metrics = ["log_rmse", "mae_usd", "medae_usd"] if t == "price" else ["roc_auc", "pr_auc", "f1", "host_roc_auc"]
        pairs = [(m, ref) for m in models[:3]] + [(prim, m) for m in freeze["secondary"][t]]
        r = {"points": pts, "scores": score_table(pts, bt), "paired": paired_table(pts, bt, pairs, metrics),
             "groups": error_groups(p, prim, t, thr.get(prim))}
        main = TASKS[t]["metric"]
        r["cv_vs_holdout"] = pd.DataFrame([{"model": m, "metric": main, "cv": freeze["settings"][t][m]["cv"], "holdout": pts.set_index("model").loc[m, main]}
                                           for m in models[:-1]]).assign(difference=lambda x: x["holdout"] - x["cv"])
        if t == "price":
            w = bt.pivot(index="draw", columns="model", values="log_rmse")
            gain = lambda a, b: 100 * (1 - a / b)
            r["vs_dummy"] = pd.DataFrame([{"model": m, "improvement_pct": gain(*pts.set_index("model").loc[[m, "Dummy"], "log_rmse"]),
                                           "ci_low": np.percentile(gain(w[m], w["Dummy"]), 2.5), "ci_high": np.percentile(gain(w[m], w["Dummy"]), 97.5)} for m in models[:-1]])
        else:
            r["calibration"] = calibration_deciles(p, prim)
        res[t] = r
    return res
