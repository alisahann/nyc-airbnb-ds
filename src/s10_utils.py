"""S10 helpers (D22): cached hyperparameter searches with a manifest, host-grouped subsamples,
validation-curve selection (MLP epochs, boosting rounds) and a compact KNN feature space.

Every search writes one row per (config, fold) to artifacts/s10/<name>.csv and a manifest
artifacts/s10/<name>.json (versions, repo commit, data/fold hashes, seed, configs, timing).
RECOMPUTE=True runs the full search; False loads the cache and refuses it unless the manifest matches
the current data, folds, configs and code hash (REVIEW #14); "auto" (development only) loads a valid
cache and recomputes anything missing or stale. The committed notebook is a RECOMPUTE=True run.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.cv_utils import regression_metrics
from src.preprocess import QuantileClipper

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "artifacts" / "s10"
CODE_FILES = ["src/s10_utils.py", "src/cv_utils.py", "src/preprocess.py"]


# ---------------------------------------------------------------- provenance
def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_fingerprint(X: pd.DataFrame, y: pd.Series, folds: list) -> dict:
    """Hashes of the exact inputs of a search (row order, values, fold assignment)."""
    fold_id = np.empty(len(y), int)
    for k, (_, va) in enumerate(folds):
        fold_id[va] = k
    Xh = X.copy()
    for c in Xh.columns:                                       # list-valued columns (amenity_list) are unhashable
        if Xh[c].dtype == object or str(Xh[c].dtype) in ("str", "string"):
            Xh[c] = Xh[c].map(lambda v: "|".join(map(str, v)) if isinstance(v, (list, tuple, np.ndarray)) else str(v))
    xh = hashlib.md5(pd.util.hash_pandas_object(Xh, index=False).to_numpy().tobytes()).hexdigest()
    yh = hashlib.md5(np.asarray(y, float).tobytes()).hexdigest()
    fh = hashlib.md5(fold_id.tobytes()).hexdigest()
    return {"X_md5": xh, "y_md5": yh, "folds_md5": fh, "n_rows": int(len(y)), "n_cols": int(X.shape[1]),
            "n_folds": len(folds)}


def environment() -> dict:
    import importlib
    vers = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system(),
            "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    for lib in ("lightgbm", "xgboost", "catboost"):
        try:
            vers[lib] = importlib.import_module(lib).__version__
        except Exception:
            pass
    h = hashlib.md5()
    for f in CODE_FILES:                                    # Mac project folder is not a git repo -> code hash
        h.update((PROJECT_ROOT / f).read_bytes())
    vers["code_md5"] = h.hexdigest()
    vers["code_hash"] = {"algorithm": "md5 (accidental-change detection, not security)", "files": CODE_FILES}
    try:
        vers["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                                            capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        vers["git_commit"] = None
    return vers


# ---------------------------------------------------------------- cached search
def cfg_id(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


def run_search(name: str, configs: list, fit_predict, fingerprint: dict, recompute: bool,
               n_jobs: int = 1, seed: int = 42, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Run (or load) a search. fit_predict(cfg, fold) -> dict with 'yva', 'pred' (or 'scores' list of
    dicts for curves) plus optional extras. Returns the long per-(config, fold) table."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv, man = cache_dir / f"{name}.csv", cache_dir / f"{name}.json"
    ids = [cfg_id(c) for c in configs]
    if recompute not in (True, False, "auto"):
        raise ValueError("recompute must be True, False or 'auto'")
    if recompute is not True:
        problem = None
        if not (csv.exists() and man.exists()):
            problem = "no cache"
        else:
            m = json.loads(man.read_text())
            bad = [k for k in fingerprint if m["fingerprint"].get(k) != fingerprint[k]]
            if bad or m["configs"] != ids:
                problem = f"cache does not match current inputs ({bad or 'configs'})"
            elif m["env"].get("code_md5") != environment()["code_md5"]:
                problem = "code changed since the cache was written"            # REVIEW #16: auto validates code too
        if problem and recompute is False:
            raise ValueError(f"{name}: {problem}; run with RECOMPUTE=True or 'auto'")
        if problem:
            print(f"[auto] {name}: {problem} -> recomputing")
    if recompute is not True and not problem:
        out = pd.read_csv(csv)
        print(f"[cache] {name}: {out['config'].nunique()} configs loaded (computed {m['computed_at']} "
              f"on {m['env']['system']} {m['env']['machine']}, python {m['env']['python']}, "
              f"{m['seconds_total']:.0f}s) - NOT a fresh run")
        return out
    t0 = time.perf_counter()
    tasks = [(i, k) for i in range(len(configs)) for k in range(fingerprint["n_folds"])]

    def one(i, k):
        t = time.perf_counter()
        res = fit_predict(configs[i], k)
        sec = time.perf_counter() - t
        base = {"config": ids[i], "config_no": i, "fold": k, "seconds": round(sec, 3)}
        extras = {kk: vv for kk, vv in res.items() if kk not in ("yva", "pred", "curve", "curve_rmse")}
        if "curve_rmse" in res:                                # list of (step, log_rmse) recorded by the library
            return [{**base, "step": st, "log_rmse": v, **extras} for st, v in res["curve_rmse"]]
        if "curve" in res:                                     # list of (step, pred) on the validation fold
            return [{**base, "step": s, **regression_metrics(res["yva"], p), **extras} for s, p in res["curve"]]
        return [{**base, **regression_metrics(res["yva"], res["pred"]), **extras}]

    rows = Parallel(n_jobs=n_jobs)(delayed(one)(i, k) for i, k in tasks)
    out = pd.DataFrame([r for rr in rows for r in rr])
    total = time.perf_counter() - t0
    out.to_csv(csv, index=False)
    man.write_text(json.dumps({"name": name, "computed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "seconds_total": total, "n_jobs": n_jobs, "seed": seed,
                               "fingerprint": {k: v for k, v in fingerprint.items()}, "configs": ids,
                               "env": environment()}, indent=1))
    print(f"[run] {name}: {len(configs)} configs x {fingerprint['n_folds']} folds in {total:.0f}s (n_jobs={n_jobs})")
    return out


def best_step(curves: pd.DataFrame, metric: str = "log_rmse") -> pd.DataFrame:
    """For curve searches: per config, the step with the lowest CV-mean metric (D22: epochs / rounds are
    chosen by the CV-mean validation curve, never per fold). Returns the per-fold rows at that step."""
    mean = curves.groupby(["config", "step"])[metric].mean().reset_index()
    pick = mean.loc[mean.groupby("config")[metric].idxmin(), ["config", "step"]]
    return curves.merge(pick, on=["config", "step"])


# ---------------------------------------------------------------- subsamples
def grouped_subsample(groups: np.ndarray, n_rows: int, seed: int = 42) -> np.ndarray:
    """Positions of whole groups (hosts), drawn in random order until n_rows is reached (never more).
    Used on the outer FIT part only (REVIEW #14)."""
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    sizes = pd.Series(groups).value_counts()
    keep, total = [], 0
    for g in uniq:
        s = int(sizes[g])
        if total + s > n_rows:
            continue
        keep.append(g); total += s
        if total == n_rows:
            break
    return np.where(np.isin(groups, keep))[0]


# ---------------------------------------------------------------- compact KNN space (D22)
KNN_COMPACT = {"geo": ["latitude", "longitude"], "count": ["accommodates", "bedrooms"],
               "cat": ["room_type", "district"]}


def make_knn_compact_preprocessor(clip: tuple = (0.01, 0.99)) -> ColumnTransformer:
    """lat/lon standardized; accommodates/bedrooms median-imputed, clipped, log1p, standardized;
    room_type + district one-hot (0/1, unscaled, as in the 'scaled' family). No neighbourhood /
    property_type dummies (REVIEW #14)."""
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    return ColumnTransformer([
        ("geo", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), KNN_COMPACT["geo"]),
        ("count", Pipeline([("impute", SimpleImputer(strategy="median")), ("clip", QuantileClipper(*clip)),
                            ("log1p", log1p), ("scale", StandardScaler())]), KNN_COMPACT["count"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), KNN_COMPACT["cat"]),
    ], remainder="drop", sparse_threshold=0.0)
