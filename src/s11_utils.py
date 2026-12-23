"""Helpers for S11 (Superhost classification; plan approved in REVIEW #18).

- run_clf_search: cached config x fold search scored with ROC-AUC (primary, D6) and PR-AUC.
- select_auc: D20-style selection on ROC-AUC (practical margin 0.002, fixed before the first S11 fit).
- crossfit_threshold: F1 threshold chosen on four folds' out-of-fold scores, applied to the fifth.
- score_scale: per-fold score distribution (are scores of different fold models comparable?).
- host_level_auc / host_bootstrap: listing-weighted vs one-row-per-host ROC-AUC with host-bootstrap intervals.
"""
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.cv_utils import one_se_select, paired_comparison
from src.preprocess import QuantileClipper

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "artifacts" / "s11"
CODE_FILES = ["src/s11_utils.py", "src/cv_utils.py", "src/preprocess.py"]
AUC_MARGIN = 0.002                       # practical tolerance, not a statistical equivalence claim (REVIEW #18)


# ---------------------------------------------------------------- provenance
def code_md5() -> str:
    h = hashlib.md5()
    for f in CODE_FILES:
        h.update((PROJECT_ROOT / f).read_bytes())
    return h.hexdigest()


def fingerprint(X: pd.DataFrame, y, folds: list) -> dict:
    """Hashes of the exact inputs of a search: values, row order, target and fold assignment."""
    Xh = X.copy()
    for c in Xh.columns:                                       # amenity_list holds lists, which are unhashable
        if not pd.api.types.is_numeric_dtype(Xh[c]):
            Xh[c] = Xh[c].map(lambda v: "|".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v))
    fold_id = fold_labels(folds, len(y))
    md5 = lambda a: hashlib.md5(a.tobytes()).hexdigest()
    return {"X_md5": md5(pd.util.hash_pandas_object(Xh, index=False).to_numpy()),
            "y_md5": md5(np.asarray(y, float)), "folds_md5": md5(fold_id), "n_folds": len(folds)}


def fold_labels(folds: list, n: int) -> np.ndarray:
    fold_id = np.empty(n, int)
    for k, (_, va) in enumerate(folds):
        fold_id[va] = k
    return fold_id


# ---------------------------------------------------------------- cached search
def cfg_id(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


def scores_of(model, X) -> np.ndarray:
    """Ranking score of the positive class: probability if available, otherwise the decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return np.ravel(model.decision_function(X))


def rank_metrics(y, s) -> dict:
    return {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s))}


def run_clf_search(name: str, configs: list, fit_score, fp: dict, recompute="auto", n_jobs: int = 1,
                   cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Evaluate every config on every fold and return the long per-(config, fold[, step]) table.

    fit_score(cfg, fold) -> dict with 'yva' and either 'score' (one vector) or 'curve' (list of
    (step, vector) for epochs / boosting rounds), plus optional scalar extras.
    recompute: True = always run; 'auto' = reuse the cache only if data, folds, configs and code hashes
    are identical; False = require a valid cache. Loaded results are always announced as loaded.
    """
    if recompute not in (True, False, "auto"):
        raise ValueError("recompute must be True, False or 'auto'")
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv, man = cache_dir / f"{name}.csv", cache_dir / f"{name}.json"
    ids, code = [cfg_id(c) for c in configs], code_md5()
    if recompute is not True:
        m = json.loads(man.read_text()) if man.exists() and csv.exists() else None
        ok = m is not None and m["fingerprint"] == fp and m["configs"] == ids and m["code_md5"] == code
        if ok:
            print(f"[loaded] {name}: {len(ids)} configs computed {m['computed_at']} ({m['seconds_total']:.0f}s) - NOT a fresh run")
            return pd.read_csv(csv)
        if recompute is False:
            raise RuntimeError(f"no valid cache for {name}")

    def one(i, k):
        t = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = fit_score(configs[i], k)
        base = {"config": ids[i], "config_no": i, "fold": k, "seconds": round(time.perf_counter() - t, 3),
                "conv_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught)}
        extra = {a: b for a, b in res.items() if a not in ("yva", "score", "curve")}
        if "curve" in res:
            return [{**base, "step": s, **rank_metrics(res["yva"], v), **extra} for s, v in res["curve"]]
        return [{**base, **rank_metrics(res["yva"], res["score"]), **extra}]

    t0 = time.perf_counter()
    rows = Parallel(n_jobs=n_jobs)(delayed(one)(i, k) for i in range(len(configs)) for k in range(fp["n_folds"]))
    out, total = pd.DataFrame([r for rr in rows for r in rr]), time.perf_counter() - t0
    out.to_csv(csv, index=False)
    man.write_text(json.dumps({"name": name, "computed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds_total": total,
                               "n_jobs": n_jobs, "fingerprint": fp, "configs": ids, "code_md5": code,
                               "python": platform.python_version(), "machine": platform.machine(),
                               "sklearn": sklearn.__version__, "numpy": np.__version__}, indent=1))
    print(f"[run] {name}: {len(configs)} configs x {fp['n_folds']} folds in {total:.0f}s (n_jobs={n_jobs})")
    return out


def best_step_auc(curves: pd.DataFrame) -> pd.DataFrame:
    """Per config, the rows at the step with the highest CV-MEAN ROC-AUC (never chosen per fold)."""
    mean = curves.groupby(["config", "step"])["roc_auc"].mean().reset_index()
    pick = mean.loc[mean.groupby("config")["roc_auc"].idxmax(), ["config", "step"]]
    return curves.merge(pick, on=["config", "step"])


def select_auc(per_fold: pd.DataFrame, simplicity: dict, margin: float = AUC_MARGIN) -> tuple:
    """Selection table and (margin choice, strict choice). simplicity: {config: rank}, lower = simpler.

    Uses the approved one_se_select on 1 - ROC-AUC, so differences are 'ROC-AUC lost versus the best'.
    """
    long = per_fold.assign(auc_loss=1 - per_fold["roc_auc"])
    tab, chosen = one_se_select(long, "config", simplicity, metric="auc_loss", margin=margin)
    tab["roc_auc_mean"], tab["roc_auc_sd"] = 1 - tab["auc_loss_mean"], tab["auc_loss_sd"]
    tab["pr_auc_mean"] = tab["config"].map(per_fold.groupby("config")["pr_auc"].mean())
    strict = tab.loc[tab["selected"], "config"].iloc[0]
    return tab.drop(columns=["auc_loss_mean", "auc_loss_sd"]), chosen, strict


def oof_scores(make_model, cache: list, n: int) -> tuple:
    """Refit one chosen model on every cached fold. Returns (per_fold ROC/PR table, OOF score vector)."""
    oof, rows = np.full(n, np.nan), []
    for c in cache:
        t0 = time.perf_counter()
        s = scores_of(make_model().fit(c["Xtr"], c["ytr"].astype(int)), c["Xva"])
        oof[c["va"]] = s
        rows.append({"fold": c["fold"], **rank_metrics(c["yva"], s), "seconds": round(time.perf_counter() - t0, 2)})
    return pd.DataFrame(rows), oof


# ---------------------------------------------------------------- thresholds
def f1_threshold(y, s) -> float:
    """Score cut-off (predict positive if score >= cut-off) with the highest F1."""
    p, r, t = precision_recall_curve(y, s)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)[:-1]
    return float(t[int(np.argmax(f1))])


def crossfit_threshold(y, oof, fold_id) -> pd.DataFrame:
    """Per fold: threshold from the OTHER folds' OOF scores, then precision / recall / F1 on this fold."""
    y, oof, fold_id = np.asarray(y, int), np.asarray(oof, float), np.asarray(fold_id)
    rows = []
    for k in np.unique(fold_id):
        va = fold_id == k
        thr = f1_threshold(y[~va], oof[~va])
        pred = (oof[va] >= thr).astype(int)
        p, r, f, _ = precision_recall_fscore_support(y[va], pred, average="binary", zero_division=0)
        rows.append({"fold": int(k), "threshold": thr, "precision": p, "recall": r, "f1": f, "flagged_share": pred.mean()})
    return pd.DataFrame(rows)


def score_scale(oof, fold_id) -> pd.DataFrame:
    """Mean, SD and quantiles of the OOF scores per fold (scale-stability check, REVIEW #18)."""
    return pd.DataFrame({"fold": fold_id, "score": oof}).groupby("fold")["score"].describe(percentiles=[.5, .8, .9])


# ---------------------------------------------------------------- listing vs host unit
def host_level_auc(y, oof, fold_id, hosts) -> float:
    """Mean per-fold ROC-AUC with one row per host (mean score; the label is constant within a host)."""
    d = pd.DataFrame({"y": np.asarray(y, int), "s": oof, "fold": fold_id, "host": hosts})
    g = d.groupby(["fold", "host"], sort=False).agg(y=("y", "max"), s=("s", "mean")).reset_index()
    return float(np.mean([roc_auc_score(f["y"], f["s"]) for _, f in g.groupby("fold")]))


def host_bootstrap(y, oof, fold_id, hosts, n_boot: int = 200, seed: int = 42) -> pd.DataFrame:
    """95% percentile intervals from resampling HOSTS within folds; the fitted models stay fixed."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"y": np.asarray(y, int), "s": oof, "fold": fold_id, "host": hosts})
    g = d.groupby(["fold", "host"], sort=False).agg(y=("y", "max"), s=("s", "mean")).reset_index()
    parts = []
    for k, f in d.groupby("fold"):
        code, uniq = pd.factorize(f["host"])
        parts.append((f["y"].to_numpy(), f["s"].to_numpy(), code, len(uniq), g[g["fold"] == k].set_index("host").loc[uniq]))
    draws = []
    for _ in range(n_boot):
        a, b = [], []
        for yy, ss, code, m, hh in parts:
            w = np.bincount(rng.integers(0, m, m), minlength=m).astype(float)
            a.append(roc_auc_score(yy, ss, sample_weight=w[code]))
            b.append(roc_auc_score(hh["y"], hh["s"], sample_weight=w))
        draws.append((np.mean(a), np.mean(b)))
    lo, hi = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    point = (np.mean([roc_auc_score(p[0], p[1]) for p in parts]), host_level_auc(y, oof, fold_id, hosts))
    return pd.DataFrame({"unit": ["listing", "host"], "roc_auc": point, "ci_low": lo, "ci_high": hi})


# ---------------------------------------------------------------- samples and feature space
def host_subsample(hosts, n_rows: int, seed: int) -> np.ndarray:
    """Positions of whole hosts in random order, never more than n_rows. Use on a FIT part only."""
    hosts = np.asarray(hosts)
    code, uniq = pd.factorize(hosts)
    order = np.random.default_rng(seed).permutation(len(uniq))
    sizes = np.bincount(code)[order]
    return np.where(np.isin(code, order[np.cumsum(sizes) <= n_rows]))[0]


KNN_COMPACT = {"geo": ["latitude", "longitude", "host_tenure_days"], "count": ["accommodates", "bedrooms", "host_ny_listings"],
               "cat": ["room_type", "district"]}


def make_knn_compact(clip: tuple = (0.01, 0.99)) -> ColumnTransformer:
    """Small distance space for KNN: location, tenure, capacity, portfolio size, room type and borough."""
    med = lambda: SimpleImputer(strategy="median")
    return ColumnTransformer([
        ("geo", Pipeline([("impute", med()), ("scale", StandardScaler())]), KNN_COMPACT["geo"]),
        ("count", Pipeline([("impute", med()), ("clip", QuantileClipper(*clip)),
                            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                            ("scale", StandardScaler())]), KNN_COMPACT["count"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), KNN_COMPACT["cat"])],
        remainder="drop", sparse_threshold=0.0)


def compare_to(per_fold: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Paired ROC-AUC difference to a reference model (positive = better than the reference)."""
    a, b = per_fold.sort_values("fold")["roc_auc"], ref.sort_values("fold")["roc_auc"]
    c = paired_comparison(a.to_numpy(), b.to_numpy())
    return {"diff_vs_logistic": c["mean_diff"], "se_diff": c["se_diff"]}
