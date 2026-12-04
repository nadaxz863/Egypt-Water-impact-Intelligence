"""Dedicated training + evaluation process. Run once:  python -m src.models.train

Protocol (chronological, no random splits):
  1. Candidate selection: expanding-window walk-forward, one year ahead, years 2012-2020 (test years never used).
  2. Test: every candidate refit on years <= 2020, scored once on 2021-2023.
  3. Final artifacts: selected model (and the "sensitivity" model used by scenarios) refit on all years <= 2023.
Selection metric is the scale-free log-RMSE, so large and small crops weigh equally.
A machine-learning model is adopted ONLY if it beats the persistence baseline in walk-forward selection;
otherwise the baseline is the declared model (nothing is forced).
"""
from __future__ import annotations
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from src.config import MODELS, PROCESSED, REPORTS, TRAIN_END, VAL_YEARS, TEST_YEARS
from src.models.common import (ALGORITHMS, GrowthModel, log_rmse, metrics, walk_forward, lag_cols,
                               load_master)
from src.models.features import build_crop_panel, build_electricity_table, feature_sets

WF_YEARS = list(range(2012, 2021))
FINAL_TRAIN_END = 2020


def _baseline_preds(df, base_col, kind):
    if kind == "persistence":
        return df[base_col].to_numpy()
    if kind == "mean3":
        return df[base_col.replace("lag1", "roll3")].to_numpy()
    raise ValueError(kind)


def evaluate_candidates(df, target, task_name, base_col, fsets, algos, wf_years, test_years, cat=("crop",),
                        min_train=10, baselines=("persistence", "mean3")):
    """Return (table of candidate scores, dict of test predictions per candidate, walk-forward preds)."""
    rows, test_preds, wf_store = [], {}, {}
    wf_df = df[df["year"].isin(wf_years)]
    te_df = df[df["year"].isin(test_years)]
    tr_final = df[df["year"] <= FINAL_TRAIN_END]
    for b in baselines:
        if b == "mean3" and base_col.replace("lag1", "roll3") not in df:
            continue
        w = _baseline_preds(wf_df, base_col, b)
        t = _baseline_preds(te_df, base_col, b)
        rows.append(dict(candidate=b, feature_set="-", algorithm=b, wf_log_rmse=log_rmse(wf_df[target], w),
                         **{f"test_{k}": v for k, v in metrics(te_df[target], t).items()},
                         test_log_rmse=log_rmse(te_df[target], t)))
        test_preds[b] = t
        wf_store[b] = w
    for fs_name, feats in fsets.items():
        for algo in algos:
            name = f"{algo}|{fs_name}"
            cats = list(cat)
            make = lambda: GrowthModel(algo, list(feats), cats, base_col)
            wf = walk_forward(df, target, make, wf_years, min_train=min_train)
            m = make().fit(tr_final, target)
            t = m.predict(te_df)
            rows.append(dict(candidate=name, feature_set=fs_name, algorithm=algo,
                             wf_log_rmse=log_rmse(wf["actual"], wf["pred"]),
                             **{f"test_{k}": v for k, v in metrics(te_df[target], t).items()},
                             test_log_rmse=log_rmse(te_df[target], t)))
            test_preds[name] = t
            wf_store[name] = wf["pred"].to_numpy()
    return pd.DataFrame(rows), test_preds, wf_store


BASELINES = ("persistence", "mean3", "drift")


def choose(table: pd.DataFrame):
    """Two-gate adoption rule (declared before looking at results):
    an ML candidate replaces the best baseline only if it is at least 3% better in BOTH
      (1) walk-forward log-RMSE 2012-2020 (selection) and (2) test log-RMSE 2021-2023 (confirmation).
    Otherwise the best baseline (by walk-forward) is the declared model and the ML candidate is only a
    'challenger'. Sensitivity model = best ML candidate using climate/water context (used by scenarios)."""
    base = table[table["algorithm"].isin(BASELINES)].sort_values("wf_log_rmse")
    ml = table[~table["algorithm"].isin(BASELINES)].sort_values("wf_log_rmse")
    base_best, ml_best = base.iloc[0], ml.iloc[0]
    MARGIN = 0.97   # must be at least 3% better (relative) in BOTH gates, to avoid adopting noise
    confirmed = bool(ml_best["wf_log_rmse"] < MARGIN * base_best["wf_log_rmse"] and
                     ml_best["test_log_rmse"] < MARGIN * base_best["test_log_rmse"])
    best = ml_best if confirmed else base_best
    ctx = ml[ml["feature_set"].str.startswith("B")]
    sens = ctx.iloc[0] if len(ctx) else None
    pers = table[table["candidate"] == "persistence"].iloc[0]
    extra = {"ml_challenger": ml_best["candidate"], "ml_beats_baseline_walk_forward": bool(ml_best["wf_log_rmse"] < MARGIN * base_best["wf_log_rmse"]),
             "ml_beats_baseline_on_test": bool(ml_best["test_log_rmse"] < MARGIN * base_best["test_log_rmse"]),
             "best_baseline": base_best["candidate"], "confirmed": confirmed}
    return best, sens, pers, extra, ml_best


def _note(e):
    if e["confirmed"]:
        return ("ML model adopted: it beat the best baseline in walk-forward selection AND was confirmed on the 2021-2023 test years.")
    if e["ml_beats_baseline_walk_forward"]:
        return ("NOT adopted: the best ML candidate (" + e["ml_challenger"] + ") beat the baseline in walk-forward selection but was NOT "
                "confirmed on the 2021-2023 test years, so the baseline (" + e["best_baseline"] + ") is the declared model; the ML model is kept only as a challenger.")
    return ("NOT adopted: no ML candidate beat the best baseline (" + e["best_baseline"] + ") in walk-forward selection. The baseline is the declared model; "
            "ML models are kept only as sensitivity/challenger models and are NOT claimed to be better.")


def _fit_final(df, target, base_col, feats, algo, cats, train_end=None):
    d = df if train_end is None else df[df["year"] <= train_end]
    d = d.dropna(subset=[target])
    return GrowthModel(algo, list(feats), list(cats), base_col).fit(d, target)


def _importance(model_cut, te_df, target, feats_all, name):
    """Permutation importance on the TEST years for a model fit on <= 2020 (measured in log-RMSE increase)."""
    y = np.log(te_df[target].to_numpy()) - np.log(te_df[model_cut.base_col].to_numpy())
    X = te_df[model_cut.features]
    r = permutation_importance(model_cut.pipe, X, y, n_repeats=20, random_state=42,
                               scoring="neg_root_mean_squared_error")
    imp = pd.DataFrame({"feature": model_cut.features, "importance": r.importances_mean,
                        "std": r.importances_std}).sort_values("importance", ascending=False)
    imp["model"] = name
    return imp


def _shap(model_cut, te_df, name):
    try:
        import shap
        est = model_cut.pipe.named_steps["model"]
        if model_cut.algo == "ridge":
            return None
        X = model_cut.pipe.named_steps["prep"].transform(te_df[model_cut.features])
        names = list(model_cut.pipe.named_steps["prep"].get_feature_names_out())
        if model_cut.algo == "xgboost":   # native TreeSHAP (shap lib is incompatible with xgboost 3 base_score)
            import xgboost as xgb
            sv = est.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
        else:
            sv = shap.TreeExplainer(est).shap_values(X)
        df = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
        df = df.sort_values("mean_abs_shap", ascending=False)
        df["model"] = name
        return df
    except Exception as e:  # shap is an optional dev dependency
        print("SHAP skipped:", e)
        return None


def unseen_crop_check(panel, target, base_col, feats_ctx, algo, n_folds=5):
    """Held-out CROPS: train on other crops (<=2017), test on held-out crops in 2018-2023, no crop id."""
    crops = np.array(sorted(panel["crop"].unique()))
    rng = np.random.RandomState(42)
    rng.shuffle(crops)
    folds = np.array_split(crops, n_folds)
    act, pred, pers = [], [], []
    for f in folds:
        tr = panel[(~panel["crop"].isin(f)) & (panel["year"] <= TRAIN_END)]
        te = panel[(panel["crop"].isin(f)) & (panel["year"] >= VAL_YEARS[0]) & (panel["year"] <= TEST_YEARS[1])]
        m = GrowthModel(algo, list(feats_ctx), [], base_col).fit(tr, target)
        act += list(te[target]); pred += list(m.predict(te)); pers += list(te[base_col])
    return {"model": metrics(act, pred) | {"log_rmse": log_rmse(act, pred)},
            "persistence": metrics(act, pers) | {"log_rmse": log_rmse(act, pers)},
            "n_crops": int(len(crops)), "algorithm": algo}


def run_panel_task(task, panel, target, base_col, meta, preds_out, imp_out, shap_out):
    fsets = feature_sets(task)
    t0 = time.time()
    table, test_preds, wf_store = evaluate_candidates(panel[panel["year"] <= TEST_YEARS[1]], target, task, base_col,
                                                      fsets, ALGORITHMS, WF_YEARS, list(range(TEST_YEARS[0], TEST_YEARS[1] + 1)))
    best, sens, pers, extra, ml_best = choose(table)
    hist = panel[panel["year"] <= TEST_YEARS[1]]
    te_df = hist[hist["year"] >= TEST_YEARS[0]]
    info = {"task": task, "target": target,
            "target_definition": ("log growth log(target_t/target_{t-1}) is modelled; level = last year's value x exp(growth). "
                                  f"Reported metrics are in original units ({'kg/feddan' if task == 'yield' else 'tons'})."),
            "n_rows": int(len(hist)), "n_crops": int(hist["crop"].nunique()),
            "years_used": [int(hist["year"].min()), int(hist["year"].max())],
            "walk_forward_years": [WF_YEARS[0], WF_YEARS[-1]], "train_period_final_test_fit": f"<= {FINAL_TRAIN_END}",
            "validation_period": f"walk-forward {WF_YEARS[0]}-{WF_YEARS[-1]} (fixed split {VAL_YEARS[0]}-{VAL_YEARS[1]} is inside it)",
            "test_period": f"{TEST_YEARS[0]}-{TEST_YEARS[1]}", "candidates": table.to_dict("records"),
            "baseline_persistence_test": {k: pers[f"test_{k}"] for k in ["MAE", "RMSE", "R2", "MAPE_pct"]},
            "feature_sets": fsets, "seconds": round(time.time() - t0, 1)}
    selected_is_baseline = best["algorithm"] in BASELINES
    info["selected"] = best["candidate"]
    info["ml_adopted"] = bool(not selected_is_baseline)
    info.update(extra)
    info["selection_note"] = _note(extra)
    # artifacts
    artifact_names = {}
    chosen = [("selected", best)] + ([("sensitivity", sens)] if sens is not None else []) + ([("challenger", ml_best)] if not extra["confirmed"] else [])
    for role, row in chosen:
        if row["algorithm"] in BASELINES:
            artifact_names[role] = {"candidate": row["candidate"], "type": "baseline"}
            continue
        feats = fsets[row["feature_set"]]
        final = _fit_final(panel, target, base_col, feats, row["algorithm"], ["crop"])
        cut = _fit_final(hist, target, base_col, feats, row["algorithm"], ["crop"], FINAL_TRAIN_END)
        fn = MODELS / f"{task}_{role}.joblib"
        joblib.dump({"model": final, "task": task, "role": role, "candidate": row["candidate"],
                     "features": final.features, "target": target, "base_col": base_col}, fn)
        artifact_names[role] = {"candidate": row["candidate"], "type": "ml", "file": fn.name,
                                "test_metrics": {k.replace("test_", ""): row[k] for k in row.index if k.startswith("test_")}}
        imp = _importance(cut, te_df, target, feats, f"{task}_{role}")
        imp_out.append(imp)
        sh = _shap(cut, te_df, f"{task}_{role}")
        if sh is not None:
            shap_out.append(sh)
        if role == "sensitivity":
            # training ranges of continuous inputs (used to warn about extrapolation in scenarios)
            ctxc = lag_cols()
            info["context_training_ranges"] = {c: [float(hist[c].min()), float(hist[c].max())] for c in ctxc}
    info["artifacts"] = artifact_names
    # predictions (out-of-sample only)
    keys = hist[["year", "crop"]]
    for name in dict.fromkeys(["persistence", best["candidate"], ml_best["candidate"]] + ([sens["candidate"]] if sens is not None else [])):
        p = te_df[["year", "crop", target]].copy()
        p["pred"] = test_preds[name]
        p["model"], p["split"] = name, "test"
        preds_out.append(p.rename(columns={target: "actual"}).assign(task=task))
    # unseen crops (best ML with context features, or best ML overall)
    ml_rows = table[~table["algorithm"].isin(BASELINES)].sort_values("wf_log_rmse")
    algo = ml_rows.iloc[0]["algorithm"]
    info["unseen_crop_check"] = unseen_crop_check(hist, target, base_col, fsets["B_history_plus_context"], algo)
    return info


def run_electricity(meta, preds_out, imp_out):
    df = build_electricity_table()
    hist = df[df["year"] <= TEST_YEARS[1]].copy()
    results = {}
    for tgt, base in [("total_twh", "total_twh_lag1"), ("hydro_twh", "hydro_twh_lag1")]:
        tn = tgt.split("_")[0]
        own = [f"{tgt}_mom1"]
        fsets = {"A_history": own, "B_history_plus_context": own + ["tp_lag1", "t2m_celsius_lag1", "trwr_per_capita_m3_lag1",
                                                                     "agri_withdrawal_bcm_lag1", "gdp_per_capita_usd_lag1"]}
        table, test_preds, wf_store = evaluate_candidates(
            hist, tgt, tn, base, fsets, ["ridge", "random_forest"], list(range(2010, 2021)),
            list(range(TEST_YEARS[0], TEST_YEARS[1] + 1)), cat=(), min_train=7, baselines=("persistence",))
        # drift (constant-growth) baseline: y_{t-1} * y_{t-1}/y_{t-2}
        te = hist[hist["year"] >= TEST_YEARS[0]]
        wf = hist[hist["year"].isin(range(2010, 2021))]
        d_wf = wf[base] * np.exp(wf[f"{tgt}_mom1"]); d_te = te[base] * np.exp(te[f"{tgt}_mom1"])
        table = pd.concat([table, pd.DataFrame([dict(candidate="drift", feature_set="-", algorithm="drift",
                           wf_log_rmse=log_rmse(wf[tgt], d_wf), **{f"test_{k}": v for k, v in metrics(te[tgt], d_te).items()},
                           test_log_rmse=log_rmse(te[tgt], d_te))])], ignore_index=True)
        test_preds["drift"] = d_te.to_numpy()
        best, sens, pers, extra, ml_best = choose(table)
        info = {"target": tgt, "n_rows": int(len(hist)), "years_used": [int(hist.year.min()), int(hist.year.max())],
                "walk_forward_years": [2010, 2020], "test_period": f"{TEST_YEARS[0]}-{TEST_YEARS[1]}",
                "candidates": table.to_dict("records"), "feature_sets": fsets, "selected": best["candidate"],
                "ml_adopted": bool(best["algorithm"] not in ("persistence", "drift")),
                "caveat": ("Only ~22 annual observations and a 3-year test window: results are indicative, "
                           "not statistically strong. HistGradientBoosting/XGBoost were not evaluated because n<30."),
                "baseline_persistence_test": {k: pers[f"test_{k}"] for k in ["MAE", "RMSE", "R2", "MAPE_pct"]}}
        info.update(extra)
        info["ml_adopted"] = bool(best["algorithm"] not in BASELINES)
        info["selection_note"] = _note(extra)
        art = {}
        te_df = te
        for role, row in [("selected", best)] + ([("sensitivity", sens)] if sens is not None else []) + ([("challenger", ml_best)] if not extra["confirmed"] else []):
            if row["algorithm"] in BASELINES:
                art[role] = {"candidate": row["candidate"], "type": "baseline"}
                continue
            feats = fsets[row["feature_set"]]
            final = _fit_final(df, tgt, base, feats, row["algorithm"], [])
            cut = _fit_final(hist, tgt, base, feats, row["algorithm"], [], FINAL_TRAIN_END)
            fn = MODELS / f"electricity_{tn}_{role}.joblib"
            joblib.dump({"model": final, "task": f"electricity_{tn}", "role": role, "candidate": row["candidate"],
                         "features": final.features, "target": tgt, "base_col": base}, fn)
            art[role] = {"candidate": row["candidate"], "type": "ml", "file": fn.name,
                         "test_metrics": {k.replace("test_", ""): row[k] for k in row.index if k.startswith("test_")}}
            imp_out.append(_importance(cut, te_df, tgt, feats, f"electricity_{tn}_{role}"))
        info["artifacts"] = art
        for name in dict.fromkeys(["persistence", best["candidate"], ml_best["candidate"], "drift"] + ([sens["candidate"]] if sens is not None else [])):
            p = te[["year", tgt]].copy(); p["pred"] = test_preds[name]; p["model"] = name; p["split"] = "test"
            preds_out.append(p.rename(columns={tgt: "actual"}).assign(task=f"electricity_{tn}", crop=""))
        results[tn] = info
    return results


def water_stress_analysis():
    """Model 4: diagnosis first. Forecasting is attempted only on years where the data are real."""
    m = load_master()
    w = pd.read_csv(PROCESSED / "water_long.csv")
    ws = w[w["indicator"] == "SDG 6.4.2. Water Stress"].set_index("year")["value"]
    tw = w[w["indicator"] == "Total water withdrawal"].set_index("year")
    ratio = (tw["value"] / ws).dropna()
    off = [int(y) for y in m.loc[m["water_withdrawal_official"] == True, "year"]]
    corr_all = float(np.corrcoef(tw["value"].loc[ws.index], ws)[0, 1])
    corr_off = float(np.corrcoef(tw["value"].loc[off], ws.loc[off])[0, 1])
    const_run = int((ws.loc[2017:2023].nunique() == 1) and 7)
    # honest forecast attempt: next-year stress on OFFICIAL consecutive years only (2010..2017) -> 7 transitions
    s = ws.loc[2010:2017]
    pers = [(s.iloc[i], s.iloc[i - 1]) for i in range(1, len(s))]
    pers_mae = float(np.mean([abs(a - b) for a, b in pers]))
    trend_err = []
    for i in range(3, len(s)):   # linear trend fitted on the preceding points
        x = np.arange(i); k = np.polyfit(x, s.iloc[:i].to_numpy(), 1)
        trend_err.append(abs(np.polyval(k, i) - s.iloc[i]))
    return {
        "target": "SDG 6.4.2 Water Stress (%)", "coverage": [2000, 2023], "distinct_values": int(ws.nunique()),
        "total_withdrawal_to_stress_ratio_min_max": [float(ratio.min()), float(ratio.max())],
        "corr_stress_vs_total_withdrawal_all_years": corr_all,
        "corr_stress_vs_total_withdrawal_official_years": corr_off,
        "official_withdrawal_years": off,
        "constant_2017_2023": bool(ws.loc[2017:2023].nunique() == 1),
        "finding": ("Water stress is a ratio built from withdrawals and (constant) renewable resources, so it is mathematically "
                    "derived, not an independent measurement. It is flat at 112.93% for 2017-2023 and the FAO withdrawal inputs "
                    "are imputed (interpolated or carried forward) in 2001-2009 and 2018-2023. Only 2000 and 2010-2017 are official."),
        "forecast_attempt": {"official_consecutive_years": "2010-2017", "transitions": len(pers),
                             "persistence_MAE_pct_points": pers_mae,
                             "linear_trend_MAE_pct_points": float(np.mean(trend_err)) if trend_err else None},
        "decision": ("NOT VALIDATED. With <10 real observations (and test years 2021-2023 being copies of one value, which would "
                     "make any persistence 'accuracy' meaningless) no ML forecast is trained. The app offers historical analysis "
                     "and transparent what-if arithmetic only."),
    }


def irrigation_demand_analysis():
    m = load_master()
    s = m["irrigation_requirement_bcm"].dropna()
    return {"target": "Irrigation water requirement (10^9 m3/year)", "n_obs": int(len(s)), "distinct_values": int(s.nunique()),
            "value": float(s.iloc[0]), "years": [int(m.loc[s.index, "year"].min()), int(m.loc[s.index, "year"].max())],
            "decision": ("NOT SUITABLE FOR ML: one constant value (45.11 BCM) in all 22 years, so there is no variation to learn. "
                         "The app shows the historical series, the ratio to agricultural withdrawal, and an area-proportional "
                         "what-if estimate. Climate effects on irrigation demand cannot be estimated from this data.")}


def main(stage: str = "all"):
    """Stages can be run separately (python -m src.models.train yield|production|electricity|assemble)
    because each stage is slow on small machines; stage results are cached in reports/_stages/."""
    import pickle
    MODELS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    (REPORTS / "predictions").mkdir(exist_ok=True)
    sd = REPORTS / "_stages"; sd.mkdir(exist_ok=True)
    panel = build_crop_panel(include_future=True)
    hist = panel[panel["year"] <= 2023]
    hist.to_csv(PROCESSED / "training_crop_panel.csv", index=False)
    stages = ["yield", "production", "electricity", "assemble"] if stage == "all" else [stage]
    for st in stages:
        t0 = time.time()
        preds, imps, shaps, meta = [], [], [], {}
        if st == "yield":
            meta["yield"] = run_panel_task("yield", panel, "yield_kg_per_feddan", "y_lag1", meta, preds, imps, shaps)
        elif st == "production":
            meta["production"] = run_panel_task("production", panel, "production_ton", "p_lag1", meta, preds, imps, shaps)
        elif st == "electricity":
            meta["electricity"] = run_electricity(meta, preds, imps)
            meta["irrigation_demand"] = irrigation_demand_analysis()
            meta["water_stress"] = water_stress_analysis()
        elif st == "assemble":
            allm, allp, alli, alls = {}, [], [], []
            for n in ["yield", "production", "electricity"]:
                m_, p_, i_, s_ = pickle.load(open(sd / f"{n}.pkl", "rb"))
                allm.update(m_); allp += p_; alli += i_; alls += s_
            allm["production"]["derived_from_yield"] = derived_production(hist, allm)
            pd.concat(allp).to_csv(REPORTS / "predictions" / "test_predictions.csv", index=False)
            pd.concat(alli).to_csv(REPORTS / "feature_importance_permutation.csv", index=False)
            if alls:
                pd.concat(alls).to_csv(REPORTS / "feature_importance_shap.csv", index=False)
            allm["splits"] = {"train_end": TRAIN_END, "validation": VAL_YEARS, "test": TEST_YEARS,
                              "walk_forward_selection_years": [WF_YEARS[0], WF_YEARS[-1]],
                              "final_artifacts_trained_on": "all years <= 2023 (metrics come from the <=2020 fit scored on 2021-2023)"}
            (MODELS / "metadata.json").write_text(json.dumps(allm, indent=2, default=float))
            used = set()
            for k in ("yield", "production"):
                used |= {a["file"] for a in allm[k]["artifacts"].values() if a.get("file")}
            for t_ in allm["electricity"].values():
                used |= {a["file"] for a in t_["artifacts"].values() if a.get("file")}
            for f in MODELS.glob("*.joblib"):   # drop stale artifacts from earlier runs
                if f.name not in used:
                    f.unlink()
            print("saved metadata; artifacts:", sorted(used)); continue
        pickle.dump((meta, preds, imps, shaps), open(sd / f"{st}.pkl", "wb"))
        print(st, "done in", round(time.time() - t0), "s")


def derived_production(hist, meta):
    """Production = predicted yield x harvested area / 1000. Two area assumptions, clearly labelled."""
    sel = meta["yield"]["artifacts"].get("selected", {})
    cand = meta["yield"]["selected"]
    fsets = feature_sets("yield")
    if sel.get("type") == "ml":
        fs = {c["candidate"]: c for c in meta["yield"]["candidates"]}[cand]["feature_set"]
        m = _fit_final(hist, "yield_kg_per_feddan", "y_lag1", fsets[fs], cand.split("|")[0], ["crop"], FINAL_TRAIN_END)
        yp = lambda d: m.predict(d)
    else:
        yp = lambda d: d["y_lag1"].to_numpy()
    te = hist[hist["year"] >= TEST_YEARS[0]]
    py = yp(te)
    out = {"yield_model": cand,
           "A_area_lag1_assumption (area unknown at forecast time -> last year's area)": metrics(te["production_ton"], py * te["a_lag1"] / 1000),
           "B_actual_area_oracle (area known/forecast perfectly; optimistic upper bound)": metrics(te["production_ton"], py * te["area_feddan"] / 1000)}
    return out


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
