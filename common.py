"""Shared model helpers: features, estimators, metrics, chronological evaluation."""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from src.config import PROCESSED, TRAIN_END, VAL_YEARS, TEST_YEARS

warnings.filterwarnings("ignore")
SEED = 42

# Context (water / climate / economy) columns, ALWAYS used lagged by one year.
CONTEXT_SOURCES = {
    "t2m_celsius": "temperature (C)", "tp": "rainfall (tp, ERA5)", "swvl1": "soil moisture (swvl1)",
    "pev": "potential evaporation (pev)", "agri_withdrawal_bcm": "agricultural water withdrawal (BCM)",
    "trwr_per_capita_m3": "renewable water per capita (m3)", "water_stress_pct": "water stress (%)",
    "gdp_per_capita_usd": "GDP per capita (USD)",
}
CONTEXT_COLS = list(CONTEXT_SOURCES)


def load_master() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "annual_master.csv")


def add_lagged_context(df: pd.DataFrame, master: pd.DataFrame, year_col: str = "year") -> pd.DataFrame:
    """Attach context values of year t-1 (never year t) -> available at prediction time."""
    ctx = master[["year"] + CONTEXT_COLS].copy()
    ctx["year"] = ctx["year"] + 1  # value observed in year t-1 is joined to row year t
    ctx = ctx.rename(columns={c: f"{c}_lag1" for c in CONTEXT_COLS})
    out = df.merge(ctx, left_on=year_col, right_on="year", how="left", suffixes=("", "_ctx"))
    if "year_ctx" in out:
        out = out.drop(columns="year_ctx")
    return out


def lag_cols() -> list[str]:
    return [f"{c}_lag1" for c in CONTEXT_COLS]


# ------------------------------------------------------------------ estimators
def make_estimator(name: str):
    if name == "ridge":
        return Ridge(alpha=10.0)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=120, min_samples_leaf=3, max_features=0.5,
                                     random_state=SEED, n_jobs=-1)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(max_iter=120, learning_rate=0.08, max_depth=3,
                                             l2_regularization=1.0, random_state=SEED)
    if name == "xgboost":
        return XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=3, subsample=0.8,
                            colsample_bytree=0.8, reg_lambda=2.0, random_state=SEED, n_jobs=2,
                            verbosity=0)
    raise ValueError(name)


ALGORITHMS = ["ridge", "random_forest", "hist_gradient_boosting", "xgboost"]


def make_pipeline(algo: str, numeric: list[str], categorical: list[str]) -> Pipeline:
    scale = StandardScaler() if algo == "ridge" else "passthrough"
    tf = []
    if numeric:
        tf.append(("num", scale, numeric))
    if categorical:
        tf.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return Pipeline([("prep", ColumnTransformer(tf)), ("model", make_estimator(algo))])


# ------------------------------------------------------------------ metrics
def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    out = {"n": int(len(y_true)), "MAE": float(np.mean(np.abs(err))),
           "RMSE": float(np.sqrt(np.mean(err ** 2))),
           "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 and len(y_true) >= 5 else None}  # R2 undefined/unstable for n<5
    if np.all(y_true > 0):   # MAPE only when targets are strictly positive
        out["MAPE_pct"] = float(np.mean(np.abs(err) / y_true) * 100)
    else:
        out["MAPE_pct"] = None
    return out


def log_rmse(y_true, y_pred) -> float:
    """Scale-free error used for model SELECTION across crops of very different size."""
    return float(np.sqrt(np.mean((np.log(np.asarray(y_pred)) - np.log(np.asarray(y_true))) ** 2)))


def split_masks(years: pd.Series):
    tr = years <= TRAIN_END
    va = (years >= VAL_YEARS[0]) & (years <= VAL_YEARS[1])
    te = (years >= TEST_YEARS[0]) & (years <= TEST_YEARS[1])
    return tr, va, te


# --------------------------------------------------------------- growth-target fit/predict
class GrowthModel:
    """Predicts log(y_t / y_{t-1}) then converts to the level. Persistence == growth 0."""

    def __init__(self, algo, numeric, categorical, base_col):
        self.algo, self.numeric, self.categorical, self.base_col = algo, numeric, categorical, base_col
        self.pipe = make_pipeline(algo, numeric, categorical)

    @property
    def features(self):
        return self.numeric + self.categorical

    def fit(self, df: pd.DataFrame, target_col: str):
        g = np.log(df[target_col]) - np.log(df[self.base_col])
        self.pipe.fit(df[self.features], g)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        g = self.pipe.predict(df[self.features])
        return df[self.base_col].to_numpy() * np.exp(g)


def walk_forward(df, target_col, make, years, year_col="year", min_train=10):
    """Expanding-window one-step-ahead: for each year Y fit on years < Y, predict Y."""
    preds = []
    for y in years:
        tr, te = df[df[year_col] < y], df[df[year_col] == y]
        if len(tr) < min_train or te.empty:
            continue
        m = make().fit(tr, target_col)
        p = te[[year_col]].copy()
        p["actual"], p["pred"] = te[target_col].to_numpy(), m.predict(te)
        p["row"] = te.index
        preds.append(p)
    return pd.concat(preds) if preds else pd.DataFrame()
