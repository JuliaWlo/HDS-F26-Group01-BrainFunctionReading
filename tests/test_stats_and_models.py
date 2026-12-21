import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from src import correlations, fusion, modeling, subgroup_analysis


def _table(n=30, seed=0, tasks=(5, 6)):
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(1, n + 1):
        age = int(rng.integers(20, 68))
        for t in tasks:
            rows.append({"participant_id": pid, "task_id": t, "age": age, "gender": "F",
                        "score": 90 - 0.3 * age - 10 * (t == 6) + rng.normal(0, 8),
                        "frontal_theta_parietal_alpha_rel": rng.normal(3, 1), "pupil_mean": rng.normal(5, .5),
                        "fixation_rate_hz": rng.normal(1, .2), "saccade_rate_hz": rng.normal(1, .2),
                        "gaze_dispersion_3d": rng.normal(100, 10)})
    return pd.DataFrame(rows)


def test_benjamini_hochberg_known_example():
    q = correlations.benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(q, [0.02, 0.04, 0.04, 0.02])
    assert np.isnan(correlations.benjamini_hochberg([np.nan, 0.01])[0])


def test_pearson_ci_matches_scipy_and_fisher():
    rng = np.random.default_rng(1)
    x = rng.normal(size=40); y = 0.5 * x + rng.normal(size=40)
    res = correlations.pearson_ci(x, y)
    r, p = stats.pearsonr(x, y)
    z, se = np.arctanh(r), 1 / np.sqrt(37)
    assert np.isclose(res["r"], r) and np.isclose(res["p"], p)
    assert np.isclose(res["ci_low"], np.tanh(z - 1.959964 * se), atol=1e-4)
    assert res["ci_low"] < r < res["ci_high"]


def test_paper_reference_values():
    assert correlations.PAPER_AGE_VS_SCORE == {5: -0.40, 6: -0.14}


def test_fusion_one_row_per_participant_and_task_and_missing_eye_threshold():
    trials = []
    for pid, age in ((1, 30), (2, 50)):
        for t in (5, 6):
            for a in (1, 2, 3):
                trials.append({"record_id": f"{pid}_{t}_{a}", "participant_id": pid, "age": age, "gender": "M",
                                "task_id": t, "attempt": a, "score": 50 + a})
    manifest = pd.DataFrame(trials)
    eeg = pd.DataFrame({"record_id": manifest["record_id"], **{c: 1.0 for c in fusion.EEG_FEATURES}})
    eye = pd.DataFrame({"record_id": manifest["record_id"], **{c: 2.0 for c in fusion.EYE_FEATURES}})
    eye.loc[eye["record_id"] == "1_5_1", "eye_missing_pct"] = 80.0
    eye.loc[eye["record_id"] == "1_5_1", "pupil_mean"] = 999.0
    table = fusion.build_multimodal_table(manifest, eeg, eye)
    assert len(table) == 4 and not table.duplicated(["participant_id", "task_id"]).any()
    assert (table.groupby("participant_id")["age"].nunique() == 1).all()
    row = table[(table.participant_id == 1) & (table.task_id == 5)].iloc[0]
    assert row["score"] == 52 and row["n_trials"] == 3 and row["n_trials_eye"] == 2 and row["pupil_mean"] == 2.0


def test_cross_validation_is_grouped_and_no_better_than_baseline_on_noise():
    table = _table()
    res, preds = modeling.cross_validate_all(table)
    assert {"mean_baseline", "task_mean_baseline"} <= set(res["model"])
    assert (res["n_rows"] == 60).all() and len(preds) == 60
    noise = res[res["feature_set"] == "physiology_only"]
    base = res.loc[res["model"] == "mean_baseline", "mae"].iloc[0]
    assert (noise["mae"] > 0.9 * base).all() # random features must not "predict" the score (no leakage)
    assert res.loc[(res["model"] == "linear_regression") & (res["feature_set"] == "age_only"), "mae"].iloc[0] < base


def test_pipeline_contains_imputer_and_scaler_fitted_inside_cv():
    pipe = modeling.make_model("linear_regression", ["age", "pupil_mean"])
    steps = pipe.named_steps["pre"].named_transformers_ if hasattr(pipe.named_steps["pre"], "named_transformers_") else None
    flat = str(pipe)
    assert "SimpleImputer" in flat and "StandardScaler" in flat


def test_saved_model_can_be_reloaded_and_reproduces_its_predictions():
    table = _table()
    with tempfile.TemporaryDirectory() as tmp:
        res, _ = modeling.cross_validate_all(table)
        path = modeling.fit_and_save_model(table, res, tmp)
        bundle = joblib.load(path)
        x = pd.read_csv(Path(tmp) / "model_test_features.csv")
        pred = bundle["pipeline"].predict(x[bundle["features"]])
    assert len(pred) == 60 and np.isfinite(pred).all()
    assert np.corrcoef(pred, x["score"])[0, 1] > 0.5


def test_subgroup_median_split_and_error_table():
    manifest = pd.DataFrame([{"record_id": f"{p}_5_1", "participant_id": p, "age": a, "gender": "F", "task_id": 5, "score": 70}
                            for p, a in zip(range(1, 8), (20, 25, 30, 33, 40, 50, 60))])
    feats = pd.DataFrame({"record_id": manifest["record_id"], subgroup_analysis.EEG_MARKER: 1.0})
    table, cut = subgroup_analysis.add_age_group(subgroup_analysis.build_participant_table(manifest, feats))
    assert cut == 33 and (table["age_group"].str.startswith("younger").sum() == 4)       # <= median is "younger"
    with tempfile.TemporaryDirectory() as tmp:
        oof, pt = Path(tmp) / "oof.csv", Path(tmp) / "pt.csv"
        table.to_csv(pt, index=False)
        pd.DataFrame({"participant_id": table["participant_id"], "task_id": 5, "age": table["age"], "score": 70.0,
                    "linear_regression|age_only": 70.0 + np.where(table["age"] <= 33, 2.0, -4.0)}).to_csv(oof, index=False)
        err = subgroup_analysis.error_by_subgroup(oof, pt)
    both = err[err["task"] == "both"].set_index("age_group")
    assert both.loc[table.loc[0, "age_group"], "mae"] == 2.0 and both.loc[table.loc[0, "age_group"], "bias"] == 2.0
    assert sorted(both["mae"]) == [2.0, 4.0]
