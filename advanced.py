"""Advanced analysis on the existing project data (2000-2023). No new data, no retraining of the declared models.

Three additions, each written to be honest about what 24 annual points can support:

* ``crop_clusters`` / ``water_efficiency_ranking``: unsupervised grouping of the crops on land productivity, scale,
  stability and growth, plus a water-efficiency proxy ranking. The datasets hold no per-crop water use, so the ranking
  allocates national agricultural withdrawal by harvested-area share and says so out loud (see ``CAVEAT_NO_CROP_WATER``).
* ``water_gap_projection``: the physical water gap (total withdrawal minus renewable resources) projected to 2030 with a
  linear trend, an AR(1) and a random-walk-with-drift baseline, each with prediction intervals and backtested against
  persistence. Withdrawal is official only for 2000 and 2010-2017, so two fits are reported.
* ``detect_year_anomalies``: robust z-scores on year-over-year changes plus an Isolation Forest, with a per-year
  explanation of which indicators moved.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.database.datastore import load_table

RANDOM_STATE = 42
RECENT_YEARS = 5          # window for "current" crop levels
TARGET_YEAR = 2030

CAVEAT_NO_CROP_WATER = (
    "The project data hold no per-crop water use. Water is therefore allocated to each crop in proportion to its share of "
    "harvested area (national agricultural withdrawal x area share). Under that assumption the water-productivity ranking "
    "has the same ordering as land productivity (kg per feddan): it is a transparent proxy, not a measured water footprint. "
    "A real footprint needs crop water requirements (for example FAO CROPWAT), which are not in this data."
)

PROXY_WARNING = (
    "Read the ranking as output per feddan, not as a water footprint. Sugar cane and sugar beet top the list because they "
    "produce the most kg per feddan, while in reality they are among the thirstiest crops; the data cannot show water "
    "requirement per feddan, so a high position here does NOT mean a crop is water-efficient."
)

CAVEAT_FEW_POINTS = (
    "24 annual observations (and only 9 years with official withdrawal) cannot pin down a 2030 value. The intervals below "
    "are the honest output, not the point forecast."
)


# ------------------------------------------------------------------ 1. crops
def crop_profile(recent_years: int = RECENT_YEARS, min_years: int = 8) -> pd.DataFrame:
    """One row per crop: recent yield/area/production, yield stability, growth, official-data share, water proxy."""
    agri = load_table("agriculture")
    last = int(agri["year"].max())
    recent = agri[agri["year"] > last - recent_years]
    master = load_table("annual_master")
    recent_master = master[master["year"] > last - recent_years]
    agri_withdrawal = float(recent_master["agri_withdrawal_bcm"].mean())

    rows = []
    for crop, g in agri.groupby("crop"):
        g = g.sort_values("year")
        r = recent[recent["crop"] == crop]
        if r.empty or len(g) < min_years:
            continue
        y_full = g["yield_kg_per_feddan"].astype(float)
        y_recent = r["yield_kg_per_feddan"].astype(float)
        if not np.isfinite(y_recent.mean()) or y_recent.mean() <= 0:
            continue
        years = g["year"].astype(float).to_numpy()
        growth = float(np.polyfit(years, np.log(y_full.clip(lower=1e-9)), 1)[0] * 100)
        rows.append({
            "crop": crop,
            "n_years": int(len(g)),
            "yield_kg_feddan": float(y_recent.mean()),
            "area_feddan": float(r["area_feddan"].mean()),
            "production_ton": float(r["production_ton"].mean()),
            "yield_cv_pct": float(y_full.std() / y_full.mean() * 100) if y_full.mean() else np.nan,
            "growth_pct_per_year": growth,
            "official_share_pct": float((g["production_flag"] == "A").mean() * 100),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    total_area = df["area_feddan"].sum()
    df["area_share_pct"] = df["area_feddan"] / total_area * 100
    df["production_share_pct"] = df["production_ton"] / df["production_ton"].sum() * 100
    df["allocated_water_bcm"] = agri_withdrawal * df["area_share_pct"] / 100
    # kg of output per 1000 m3 of allocated water (1 bcm = 1e9 m3, 1 ton = 1000 kg)
    df["water_productivity_kg_1000m3"] = (df["production_ton"] * 1000) / (df["allocated_water_bcm"] * 1e9) * 1000
    df["water_productivity_kg_1000m3"] = df["water_productivity_kg_1000m3"].replace([np.inf, -np.inf], np.nan)
    df["efficiency_rank"] = df["water_productivity_kg_1000m3"].rank(ascending=False, method="min").astype("Int64")
    return df.sort_values("water_productivity_kg_1000m3", ascending=False).reset_index(drop=True)


_CLUSTER_FEATURES = ("log_yield", "log_area", "yield_cv_pct", "growth_pct_per_year")


def _cluster_name(high_yield: bool, large_area: bool, stable: bool) -> str:
    productivity = "High-productivity" if high_yield else "Low-productivity"
    scale = "large area" if large_area else "small area"
    stability = "stable" if stable else "volatile"
    return f"{productivity}, {scale}, {stability}"


def crop_clusters(n_clusters: int = 4, random_state: int = RANDOM_STATE) -> dict:
    """KMeans over crop productivity, scale, stability and growth. Returns table, cluster profiles and a quality score."""
    df = crop_profile()
    if df.empty:
        return {"table": df, "profiles": pd.DataFrame(), "silhouette": None, "caveat": CAVEAT_NO_CROP_WATER}
    work = df.copy()
    work["log_yield"] = np.log(work["yield_kg_feddan"].clip(lower=1e-6))
    work["log_area"] = np.log(work["area_feddan"].clip(lower=1.0))
    work = work.dropna(subset=list(_CLUSTER_FEATURES))
    X = StandardScaler().fit_transform(work[list(_CLUSTER_FEATURES)])
    k = max(2, min(int(n_clusters), len(work) - 1))
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    work["cluster"] = km.labels_
    silhouette = float(silhouette_score(X, work["cluster"])) if k > 1 and len(work) > k else None

    med_yield = float(work["log_yield"].median())
    med_area = float(work["log_area"].median())
    med_cv = float(work["yield_cv_pct"].median())
    profiles, names = [], {}
    for c, g in work.groupby("cluster"):
        high_yield = bool(g["log_yield"].mean() >= med_yield)
        large_area = bool(g["log_area"].mean() >= med_area)
        stable = bool(g["yield_cv_pct"].mean() <= med_cv)
        names[int(c)] = _cluster_name(high_yield, large_area, stable)
        profiles.append({
            "cluster": int(c), "group": names[int(c)], "n_crops": int(len(g)),
            "median_yield_kg_feddan": float(g["yield_kg_feddan"].median()),
            "median_area_feddan": float(g["area_feddan"].median()),
            "median_area_share_pct": float(g["area_share_pct"].median()),
            "mean_growth_pct_per_year": float(g["growth_pct_per_year"].mean()),
            "mean_yield_cv_pct": float(g["yield_cv_pct"].mean()),
            "total_area_share_pct": float(g["area_share_pct"].sum()),
            "examples": "; ".join(
                (c if len(c) <= 16 else c[:15].rstrip() + ".")
                for c in g.sort_values("area_feddan", ascending=False)["crop"].head(2)
            ),
        })
    work["cluster_name"] = work["cluster"].map(names)
    profiles_df = pd.DataFrame(profiles).sort_values("total_area_share_pct", ascending=False).reset_index(drop=True)
    return {"table": work.sort_values(["cluster", "area_feddan"], ascending=[True, False]).reset_index(drop=True),
            "profiles": profiles_df, "silhouette": silhouette, "caveat": CAVEAT_NO_CROP_WATER,
            "proxy_warning": PROXY_WARNING,
            "note": ("Clusters are exploratory: they group crops by what the data measure (yield, area, stability, growth), "
                     "not by measured water use.")}


def water_efficiency_ranking(top: int = 10, cluster: int | None = None,
                             min_area_share_pct: float = 0.0) -> pd.DataFrame:
    """Crops ranked by the water-productivity proxy (kg per 1000 m3 of area-allocated water)."""
    df = crop_profile()
    if df.empty:
        return df
    out = df[df["area_share_pct"] >= float(min_area_share_pct or 0.0)]
    if cluster is not None:
        clustered = crop_clusters()["table"]
        keep = set(clustered.loc[clustered["cluster"] == int(cluster), "crop"])
        out = out[out["crop"].isin(keep)]
    cols = ["crop", "efficiency_rank", "water_productivity_kg_1000m3", "yield_kg_feddan", "area_share_pct",
            "production_share_pct", "growth_pct_per_year", "yield_cv_pct", "official_share_pct"]
    return out.sort_values("water_productivity_kg_1000m3", ascending=False).head(int(top))[cols].reset_index(drop=True)


# ------------------------------------------------------------------ 2. 2030 projection
def water_gap_series() -> pd.DataFrame:
    """Physical water gap by year: total withdrawal minus total renewable freshwater resources (both in bcm)."""
    m = load_table("annual_master").sort_values("year")
    out = pd.DataFrame({
        "year": m["year"].astype(int),
        "withdrawal_bcm": m["total_withdrawal_bcm"].astype(float),
        "renewable_bcm": m["trwr_bcm"].astype(float),
        "official": m["water_withdrawal_official"].astype(bool),
    })
    out["gap_bcm"] = out["withdrawal_bcm"] - out["renewable_bcm"]
    return out.reset_index(drop=True)


def _ols_forecast(years, values, target_year: int, alpha: float = 0.05) -> dict:
    """Linear trend with prediction and mean-response intervals (t distribution, n-2 dof)."""
    x = np.asarray(years, float)
    y = np.asarray(values, float)
    n = len(x)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    dof = max(n - 2, 1)
    s = float(np.sqrt((resid ** 2).sum() / dof))
    xbar = float(x.mean())
    sxx = float(((x - xbar) ** 2).sum())
    x0 = float(target_year)
    tcrit = float(stats.t.ppf(1 - alpha / 2, dof))
    se_mean = s * np.sqrt(1 / n + (x0 - xbar) ** 2 / sxx) if sxx > 0 else np.nan
    se_pred = s * np.sqrt(1 + 1 / n + (x0 - xbar) ** 2 / sxx) if sxx > 0 else np.nan
    point = float(intercept + slope * x0)
    return {"model": "linear trend", "fit_on": f"{int(x.min())}-{int(x.max())} ({n} years)",
            "forecast": point, "slope_per_year": float(slope), "resid_sd": s,
            "low95": point - tcrit * se_pred, "high95": point + tcrit * se_pred,
            "low80": point - tcrit * 0.5 * se_pred, "high80": point + tcrit * 0.5 * se_pred,
            "ci95_mean_low": point - tcrit * se_mean, "ci95_mean_high": point + tcrit * se_mean}


def _ar1_forecast(years, values, target_year: int, alpha: float = 0.05) -> dict:
    """AR(1) on the series, rolled forward to the target year with a residual-based interval."""
    x = np.asarray(years, float)
    y = np.asarray(values, float)
    prev, nxt = y[:-1], y[1:]
    phi, c = np.polyfit(prev, nxt, 1)
    resid = nxt - (c + phi * prev)
    dof = max(len(nxt) - 2, 1)
    sigma = float(np.sqrt((resid ** 2).sum() / dof))
    steps = max(int(target_year - x.max()), 1)
    value = float(y[-1])
    for _ in range(steps):
        value = c + phi * value
    var = sigma ** 2 * sum(phi ** (2 * k) for k in range(steps))
    tcrit = float(stats.t.ppf(1 - alpha / 2, dof))
    half = tcrit * float(np.sqrt(var))
    return {"model": "AR(1)", "fit_on": f"{int(x.min())}-{int(x.max())} ({len(y)} years)",
            "forecast": value, "slope_per_year": None, "resid_sd": sigma, "phi": float(phi),
            "low95": value - half, "high95": value + half,
            "low80": value - 0.5 * half, "high80": value + 0.5 * half,
            "ci95_mean_low": np.nan, "ci95_mean_high": np.nan}


def _drift_forecast(years, values, target_year: int, alpha: float = 0.05) -> dict:
    """Random walk with drift: the naive baseline any smarter model has to beat."""
    x = np.asarray(years, float)
    y = np.asarray(values, float)
    diffs = np.diff(y)
    drift = float(diffs.mean())
    sigma = float(diffs.std(ddof=1))
    steps = max(int(target_year - x.max()), 1)
    point = float(y[-1] + drift * steps)
    tcrit = float(stats.t.ppf(1 - alpha / 2, max(len(diffs) - 1, 1)))
    half = tcrit * sigma * float(np.sqrt(steps))
    return {"model": "random walk with drift", "fit_on": f"{int(x.min())}-{int(x.max())} ({len(y)} years)",
            "forecast": point, "slope_per_year": drift, "resid_sd": sigma,
            "low95": point - half, "high95": point + half,
            "low80": point - 0.5 * half, "high80": point + 0.5 * half,
            "ci95_mean_low": np.nan, "ci95_mean_high": np.nan}


def _backtest(series: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """Honest comparison: one-step-ahead rolling MAE and an h-step holdout, trend/AR(1)/drift vs persistence."""
    y = series["gap_bcm"].to_numpy(float)
    years = series["year"].to_numpy(int)
    n = len(y)
    rows = []
    # rolling one-step-ahead over the last 8 years
    one_step = {"linear trend": [], "AR(1)": [], "random walk with drift": [], "persistence": []}
    for i in range(n - 8, n):
        hist_y, hist_v = years[:i], y[:i]
        actual = y[i]
        one_step["persistence"].append(abs(hist_v[-1] - actual))
        one_step["linear trend"].append(abs(_ols_forecast(hist_y, hist_v, years[i])["forecast"] - actual))
        one_step["AR(1)"].append(abs(_ar1_forecast(hist_y, hist_v, years[i])["forecast"] - actual))
        one_step["random walk with drift"].append(abs(_drift_forecast(hist_y, hist_v, years[i])["forecast"] - actual))
    # h-step holdout: fit on everything before the last `horizon` years
    cut = n - horizon
    hold_y, hold_v = years[:cut], y[:cut]
    actuals = y[cut:]
    hold = {
        "persistence": np.mean(np.abs(hold_v[-1] - actuals)),
        "linear trend": np.mean(np.abs(_ols_forecast(hold_y, hold_v, years[-1])["forecast"] - actuals[-1])),
        "AR(1)": np.mean(np.abs(_ar1_forecast(hold_y, hold_v, years[-1])["forecast"] - actuals[-1])),
        "random walk with drift": np.mean(np.abs(_drift_forecast(hold_y, hold_v, years[-1])["forecast"] - actuals[-1])),
    }
    for model in one_step:
        rows.append({"model": model, "one_step_MAE_bcm": float(np.mean(one_step[model])),
                     f"holdout_MAE_last_year_bcm": float(hold[model])})
    out = pd.DataFrame(rows).rename(columns={"holdout_MAE_last_year_bcm": f"{horizon}yr_holdout_MAE_bcm"})
    return out.sort_values("one_step_MAE_bcm").reset_index(drop=True)


def water_gap_projection(target_year: int = TARGET_YEAR, alpha: float = 0.05) -> dict:
    """Project the physical water gap to `target_year` with intervals, backtested, plus its caveats."""
    series = water_gap_series()
    official = series[series["official"]]
    all_years = series

    primary = _ols_forecast(official["year"], official["gap_bcm"], target_year, alpha)
    primary["fit_on"] = f"official years only ({len(official)} years: 2000 and 2010-2017)"
    models = [primary,
              _ols_forecast(all_years["year"], all_years["gap_bcm"], target_year, alpha),
              _ar1_forecast(all_years["year"], all_years["gap_bcm"], target_year, alpha),
              _drift_forecast(all_years["year"], all_years["gap_bcm"], target_year, alpha)]
    models_df = pd.DataFrame(models)
    backtest = _backtest(all_years)
    renewable = float(series["renewable_bcm"].iloc[-1])
    last = series.iloc[-1]
    return {
        "target_year": int(target_year),
        "series": series,
        "models": models_df,
        "primary": primary,
        "backtest": backtest,
        "renewable_bcm": renewable,
        "last_year": int(last["year"]),
        "last_gap_bcm": float(last["gap_bcm"]),
        "projected_withdrawal_bcm": float(primary["forecast"] + renewable),
        "constant_renewable": bool(series["renewable_bcm"].nunique() == 1),
        "caveats": [
            CAVEAT_FEW_POINTS,
            ("Total withdrawal is official only in 2000 and 2010-2017; elsewhere it is imputed or carried forward, so a trend "
             "fitted to all years partly describes the imputation. The official-years fit is therefore the primary one, and the "
             "all-years fits are shown as a sensitivity."),
            (f"Renewable resources are constant in the data ({renewable:.1f} bcm), so the projected gap moves only with the "
             "withdrawal side. That is a data limitation, not a finding that supply is stable."
             if bool(series["renewable_bcm"].nunique() == 1) else
             "Renewable resources also vary in the data and are projected by the same withdrawal trend."),
            ("The gap is a physical balance (withdrawal - renewable resources), which differs from the SDG 6.4.2 water-stress "
             "indicator in the app (that one subtracts environmental flow requirements)."),
        ],
    }


# ------------------------------------------------------------------ 3. anomalies
ANOMALY_COLUMNS = {
    "total_withdrawal_bcm": "total water withdrawal (bcm)",
    "water_stress_pct": "water stress (%)",
    "agri_withdrawal_bcm": "agricultural withdrawal (bcm)",
    "total_twh": "total electricity generation (TWh)",
    "gdp_growth_pct": "GDP growth (%)",
    "inflation_pct": "inflation (%)",
    "food_production_index": "food production index",
    "t2m_celsius": "mean temperature (C)",
    "tp": "precipitation (m)",
}

CAVEAT_ANOMALIES = (
    "With 24 annual points an outlier is a shortlist for inspection, not proof of a shock: Isolation Forest and robust "
    "z-scores are heuristics here. Years are judged on their year-over-year change, so a level that is high but steady "
    "does not count as an anomaly."
)


def detect_year_anomalies(contamination: float = 0.15, z_threshold: float = 2.5,
                          random_state: int = RANDOM_STATE) -> dict:
    """Flag unusual years on year-over-year changes (robust z-scores + Isolation Forest) and explain each one."""
    m = load_table("annual_master").sort_values("year").reset_index(drop=True)
    cols = [c for c in ANOMALY_COLUMNS if c in m.columns]
    changes = m[cols].astype(float).diff().iloc[1:]
    years = m["year"].astype(int).iloc[1:].to_numpy()
    levels = m[cols].astype(float).iloc[1:]

    median = changes.median()
    mad = (changes - median).abs().median() * 1.4826
    z = (changes - median) / mad.replace(0, np.nan)
    z = z.fillna(0.0)
    z.index = pd.Index(years, name="year")
    changes.index = pd.Index(years, name="year")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(changes.fillna(changes.median()))
    forest = IsolationForest(n_estimators=300, contamination=float(contamination), random_state=random_state)
    forest.fit(scaled)
    label = forest.predict(scaled)
    score = forest.decision_function(scaled)

    rows = []
    official_water = m["water_withdrawal_official"].astype(bool).to_numpy()
    water_cols = {"total_withdrawal_bcm", "water_stress_pct", "agri_withdrawal_bcm"}
    for i, year in enumerate(years):
        zrow = z.iloc[i]
        extremes = zrow[zrow.abs() >= float(z_threshold)].sort_values(key=np.abs, ascending=False)
        # a shortlist, not a verdict: several extreme moves, or the forest plus two of them
        flagged = bool(len(extremes) >= 3 or (label[i] == -1 and len(extremes) >= 2))
        top = []
        for col in extremes.index[:3]:
            change = float(changes.iloc[i][col])
            top.append({"indicator": col, "label": ANOMALY_COLUMNS.get(col, col),
                        "change": change, "robust_z": float(zrow[col]),
                        "level": float(levels.iloc[i][col])})
        if top:
            explanation = "; ".join(
                f"{t['label']} moved {t['change']:+.3g} (robust z {t['robust_z']:+.1f})" for t in top)
        else:
            explanation = "no single indicator moved more than the robust threshold"
        note = ""
        if any(t["indicator"] in water_cols for t in top):
            # the year-over-year change is measured against a year whose withdrawal may be imputed
            prev_official = bool(official_water[i]) if i < len(official_water) else True
            this_official = bool(official_water[i + 1]) if i + 1 < len(official_water) else True
            if not (prev_official and this_official):
                note = ("One of these years has imputed/carried-forward withdrawal, so part of this jump may come from the "
                        "data build rather than from a real shock. Check the official-years flag before calling it a drought.")
        rows.append({"year": int(year), "flagged": flagged, "isolation_forest": bool(label[i] == -1),
                     "anomaly_score": float(score[i]), "n_extreme": int(len(extremes)),
                     "max_abs_z": float(zrow.abs().max()) if len(zrow) else 0.0,
                     "drivers": top, "explanation": explanation, "data_flag_note": note})
    table = pd.DataFrame(rows)
    flagged_years = table[table["flagged"]].sort_values("anomaly_score").reset_index(drop=True)
    return {"table": table, "flagged": flagged_years, "columns": cols, "labels": ANOMALY_COLUMNS,
            "z": z, "changes": changes, "years": years, "caveat": CAVEAT_ANOMALIES,
            "contamination": float(contamination), "z_threshold": float(z_threshold)}
