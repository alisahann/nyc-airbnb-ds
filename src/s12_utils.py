"""Helpers for S12 (unsupervised learning): features, stability, null reference, selection of k (D29, REVIEW #21).

All functions work on the training part only. Clusters are descriptive and never enter a supervised model.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.preprocess import QuantileClipper

LOG_FEATURES = ["accommodates", "bedrooms", "minimum_nights_capped", "host_ny_listings"]
PLAIN_FEATURES = ["n_amenities", "host_tenure_days"]
CLUSTER_FEATURES = LOG_FEATURES + PLAIN_FEATURES
# selection rule, fixed before the first clustering fit (operational heuristics, not statistical standards)
MIN_ARI, MIN_SHARE, SIL_TOL = 0.80, 0.05, 0.01


def make_cluster_preprocessor(log_cols=LOG_FEATURES, plain_cols=PLAIN_FEATURES, dummies=()) -> ColumnTransformer:
    """Median imputation -> 1/99% clipping -> (log1p) -> standardization, the numeric steps of D16.

    dummies: optional categorical columns added as unscaled 0/1 columns (sensitivity check only).
    """
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    parts = [("log", Pipeline([("impute", SimpleImputer(strategy="median")), ("clip", QuantileClipper()),
                               ("log1p", log1p), ("scale", StandardScaler())]), list(log_cols)),
             ("plain", Pipeline([("impute", SimpleImputer(strategy="median")), ("clip", QuantileClipper()),
                                 ("scale", StandardScaler())]), list(plain_cols))]
    if dummies:
        parts.append(("dummies", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(dummies)))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=False)


def cluster_pipeline(k: int, seed: int = 42, n_init: int = 20, **prep) -> Pipeline:
    """Preprocessing and K-Means in one object, so both are refitted together (e.g. in a bootstrap sample)."""
    return make_pipeline(make_cluster_preprocessor(**prep), KMeans(n_clusters=k, n_init=n_init, random_state=seed))


def order_by_size(labels) -> np.ndarray:
    """Rename labels so that 1 is the largest cluster (K-Means label numbers are arbitrary)."""
    labels = np.asarray(labels)
    order = pd.Series(labels).value_counts(sort=False).sort_index().sort_values(ascending=False, kind="stable").index
    return pd.Series(labels).map({old: i + 1 for i, old in enumerate(order)}).to_numpy()


def host_bootstrap_ari(X: pd.DataFrame, hosts, reference: dict, n_boot: int = 20, seed: int = 42, n_init: int = 5) -> pd.DataFrame:
    """Resample whole hosts, refit preprocessing + K-Means, label ALL rows, compare with the full-data labels.

    reference: {k: labels on all rows}. ari_all uses all rows; ari_oob only rows of hosts that were not drawn.
    """
    hosts = np.asarray(hosts)
    codes, uniques = pd.factorize(hosts)
    rows_of = pd.Series(np.arange(len(hosts))).groupby(codes).apply(np.asarray).to_list()
    rng, out = np.random.default_rng(seed), []
    for b in range(n_boot):
        drawn = rng.integers(0, len(uniques), len(uniques))
        rows = np.concatenate([rows_of[h] for h in drawn])
        oob = ~np.isin(codes, drawn)
        for k, ref in reference.items():
            lab = cluster_pipeline(k, seed=seed + b, n_init=n_init).fit(X.iloc[rows]).predict(X)
            out.append({"boot": b, "k": k, "ari_all": adjusted_rand_score(ref, lab),
                        "ari_oob": adjusted_rand_score(np.asarray(ref)[oob], lab[oob]), "oob_share": oob.mean()})
    return pd.DataFrame(out)


def permuted_null(Z: np.ndarray, ks, rows, n_rep: int = 20, seed: int = 42, n_init: int = 5) -> pd.DataFrame:
    """Heuristic null: permute every column independently (marginals kept, dependence destroyed), refit K-Means.

    The silhouette is computed on the fixed row subset `rows` to keep the runtime low.
    """
    rng, out = np.random.default_rng(seed), []
    for r in range(n_rep):
        P = np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])
        for k in ks:
            km = KMeans(n_clusters=k, n_init=n_init, random_state=seed + r).fit(P)
            out.append({"rep": r, "k": k, "silhouette": silhouette_score(P[rows], km.labels_[rows]), "inertia": km.inertia_})
    return pd.DataFrame(out)


def select_k(table: pd.DataFrame, min_k: int = 2):
    """Predeclared rule. table columns: k, silhouette, ari_mean, min_share, above_null. Returns k or None."""
    ok = table[(table.k >= min_k) & (table.ari_mean >= MIN_ARI) & (table.min_share >= MIN_SHARE) & table.above_null]
    if ok.empty:
        return None
    return int(ok.loc[ok.silhouette >= ok.silhouette.max() - SIL_TOL, "k"].min())


def epsilon_squared(values, groups) -> float:
    """Rank-based effect size of a Kruskal-Wallis comparison (0 = no difference, 1 = complete separation)."""
    d = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(groups)}).dropna()
    parts = [g.v.to_numpy() for _, g in d.groupby("g")]
    return float((kruskal(*parts).statistic - len(parts) + 1) / (len(d) - len(parts)))


def cramers_v(a, b) -> float:
    """Association between two categorical variables (0 to 1)."""
    t = pd.crosstab(np.asarray(a), np.asarray(b))
    return float(np.sqrt(chi2_contingency(t, correction=False).statistic / (t.to_numpy().sum() * (min(t.shape) - 1))))
