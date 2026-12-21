from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

EEG_MARKER = "frontal_theta_parietal_alpha_rel"
PHYSIOLOGY = [EEG_MARKER, "pupil_mean", "fixation_rate_hz", "saccade_rate_hz", "gaze_dispersion_3d"]
FEATURE_SETS = {"age_only": ["age"], "physiology_only": PHYSIOLOGY, "multimodal_fusion": ["age"] + PHYSIOLOGY}
TARGET, GROUP = "score", "participant_id"
N_SPLITS = 5
TREE_PARAMS = dict(max_depth=3, min_samples_leaf=5, random_state=0)
MIN_NON_MISSING = 10  #has to be the same across files, if with less -> is not used


def make_model(name: str, numeric: list[str]) -> Pipeline:
    """Pipeline: [impute -> scale] on numeric features, task indicator passed through, then the regressor."""
    
    regressor = {"linear_regression": LinearRegression(), "decision_tree": DecisionTreeRegressor(**TREE_PARAMS),
                    "mean_baseline": DummyRegressor(strategy="mean"), "task_mean_baseline": LinearRegression()}[name]
    transformers = [("task", "passthrough", ["is_task6"])] if name != "mean_baseline" else []
    if numeric and name not in ("mean_baseline", "task_mean_baseline"):
        transformers.append(("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                                ("scale", StandardScaler())]), numeric))
    pre = ColumnTransformer(transformers, remainder="drop") if transformers else "passthrough"
    return Pipeline([("pre", pre), ("model", regressor)])


def prepare(table: pd.DataFrame) -> pd.DataFrame:
    d = table.dropna(subset=[TARGET]).reset_index(drop=True).copy()
    d["is_task6"] = (d["task_id"] == 6).astype(float)
    return d


def _metrics(y, pred):
    return {"mae": mean_absolute_error(y, pred), "rmse": float(np.sqrt(mean_squared_error(y, pred)))}


def cross_validate_all(table: pd.DataFrame, n_splits: int = N_SPLITS):
    d = prepare(table)
    y, groups = d[TARGET], d[GROUP]
    n_splits = min(n_splits, groups.nunique())
    cv = GroupKFold(n_splits=n_splits)
    for tr, te in cv.split(d, y, groups):  # explicit leakage guard
        assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[te])), "participant in both train and test"

    runs = [("mean_baseline", "none", [])] + [("task_mean_baseline", "task_only", [])]
    for fs_name, cols in FEATURE_SETS.items():
        cols = [c for c in cols if c in d.columns and d[c].notna().sum() >= MIN_NON_MISSING]
        if not cols:
            print(f"Skipping feature set '{fs_name}': no feature has {MIN_NON_MISSING}+ observed rows (run the EEG/eye extraction first).")
            continue
        for model in ("linear_regression", "decision_tree"):
            runs.append((model, fs_name, cols))

    rows, preds = [], d[["participant_id", "task_id", "age", TARGET]].copy()
    for model, fs_name, cols in runs:
        pipe = make_model(model, cols)
        X = d[cols + ["is_task6"]]
        pred = cross_val_predict(pipe, X, y, cv=cv, groups=groups)
        label = f"{model}|{fs_name}"
        preds[label] = pred
        per_fold = [_metrics(y.iloc[te], pred[te]) for _, te in cv.split(d, y, groups)]
        row = {"model": model, "feature_set": fs_name, "n_features": len(cols), "n_rows": len(d),
                "n_participants": groups.nunique(), "n_splits": n_splits, **_metrics(y, pred),
                "mae_fold_sd": np.std([m["mae"] for m in per_fold], ddof=1), "rmse_fold_sd": np.std([m["rmse"] for m in per_fold], ddof=1)}
        for task, g in d.groupby("task_id"):
            m = _metrics(g[TARGET], pred[g.index])
            row[f"mae_task{task}"], row[f"rmse_task{task}"] = m["mae"], m["rmse"]
        rows.append(row)
    res = pd.DataFrame(rows)
    base = res.loc[res["model"] == "mean_baseline"].iloc[0]
    res["mae_vs_mean_baseline_pct"] = 100 * (res["mae"] - base["mae"]) / base["mae"]
    res["rmse_vs_mean_baseline_pct"] = 100 * (res["rmse"] - base["rmse"]) / base["rmse"]
    return res, preds


def fit_and_save_model(table: pd.DataFrame, res: pd.DataFrame, out_dir) -> Path:
    """Fit the best non-baseline model of the CV comparison (lowest MAE) on ALL rows and save it with joblib.
    The model is saved only so that the result can be reloaded and checked (tests/test_modeling.py).A small input table is saved next to it."""
    
    out = Path(out_dir)
    candidates = res[~res["model"].isin(["mean_baseline", "task_mean_baseline"])]
    best = candidates.sort_values("mae").iloc[0]
    d = prepare(table)
    cols = [c for c in FEATURE_SETS[best["feature_set"]] if c in d.columns and d[c].notna().sum() >= MIN_NON_MISSING]
    pipe = make_model(best["model"], cols).fit(d[cols + ["is_task6"]], d[TARGET])
    joblib.dump({"pipeline": pipe, "features": cols + ["is_task6"], "model": best["model"],
                    "feature_set": best["feature_set"], "cv_mae": float(best["mae"]), "n_rows": len(d)}, out / "model.joblib")
    d[["participant_id", "task_id"] + cols + ["is_task6", TARGET]].to_csv(out / "model_test_features.csv", index=False)
    return out / "model.joblib"


def run(multimodal_csv="data/processed/multimodal_features.csv", output_dir="results"):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(multimodal_csv)
    res, preds = cross_validate_all(table)
    res.round(3).to_csv(out / "model_comparison.csv", index=False)
    preds.round(3).to_csv(out / "oof_predictions.csv", index=False)  # input for the subgroup error analysis
    print(res[["model", "feature_set", "n_rows", "mae", "rmse", "mae_vs_mean_baseline_pct"]].round(2).to_string(index=False))
    print(f"Saved model to {fit_and_save_model(table, res, out)}")
    return res


if __name__ == "__main__":
    run()
