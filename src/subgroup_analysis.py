"""Subgroup and bias analysis (age groups).

Works only with tables already in the repository (manifest.csv and eeg_features.csv), so it does not depend on the eye-gaze, fusion or modelling code.
Experience cannot be used as a subgroup: PerformanceScores.csv has no per-participant experience column.
"""
import numpy as np
import pandas as pd
from scipy import stats

TASK_NAMES = {5: "Match board 2", 6: "Match board 3"}
EEG_MARKER = "frontal_theta_parietal_alpha_rel"


def build_participant_table(manifest, features, marker=EEG_MARKER):
    """One row per participant and task: attempts are averaged, so that each participant counts once."""
    trials = manifest[["record_id", "participant_id", "age", "gender", "task_id", "score"]].copy()
    trials = trials.merge(features[["record_id", marker]], on="record_id", how="left")
    table = (
        trials.groupby(["participant_id", "task_id"], as_index=False)
        .agg(age=("age", "first"), gender=("gender", "first"),
            score=("score", "mean"), marker=(marker, "mean"), n_trials=("record_id", "count"))
    )
    return table


def add_age_group(table):
    """Median split on participant ages (each participant counted once)."""
    ages = table.drop_duplicates("participant_id")["age"]
    cut = float(ages.median())
    out = table.copy()
    out["age_group"] = np.where(out["age"] <= cut, f"younger (<= {cut:g} y)", f"older (> {cut:g} y)")
    return out, cut


def describe_groups(table, group_col="age_group"):
    rows = []
    for (task, grp), d in table.groupby(["task_id", group_col]):
        rows.append({
            "task": TASK_NAMES.get(task, task), "group": grp, "n_participants": d["participant_id"].nunique(),
            "age_mean": d["age"].mean(), "score_mean": d["score"].mean(), "score_sd": d["score"].std(ddof=1),
            "marker_mean": d["marker"].mean(), "marker_sd": d["marker"].std(ddof=1),
            "n_with_marker": int(d["marker"].notna().sum()),
        })
    return pd.DataFrame(rows).round(3)


def compare_groups(table, group_col="age_group", variables=("score", "marker")):
    """Mann-Whitney U (robust for small n) and Cohen's d between the two groups, per task."""
    rows = []
    for task, d in table.groupby("task_id"):
        g1, g2 = sorted(d[group_col].unique())
        for v in variables:
            a, b = d.loc[d[group_col] == g1, v].dropna(), d.loc[d[group_col] == g2, v].dropna()
            if len(a) < 3 or len(b) < 3:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            rows.append({"task": TASK_NAMES.get(task, task), "variable": v, "group_1": g1, "n_1": len(a),
                         "group_2": g2, "n_2": len(b), "mean_1": a.mean(), "mean_2": b.mean(),
                         "cohens_d": (a.mean() - b.mean()) / sp if sp > 0 else np.nan, "mannwhitney_p": p})
    return pd.DataFrame(rows).round(3)


def corr_with_ci(x, y):
    """Pearson r with 95% CI (Fisher z) plus Spearman rho."""
    m = x.notna() & y.notna()
    x, y, n = x[m], y[m], int(m.sum())
    if n < 4:
        return {"n": n, "pearson_r": np.nan, "ci_low": np.nan, "ci_high": np.nan, "pearson_p": np.nan,
                "spearman_rho": np.nan, "spearman_p": np.nan}
    r, p = stats.pearsonr(x, y)
    rho, ps = stats.spearmanr(x, y)
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return {"n": n, "pearson_r": r, "ci_low": np.tanh(z - 1.96 * se), "ci_high": np.tanh(z + 1.96 * se),
            "pearson_p": p, "spearman_rho": rho, "spearman_p": ps}


def subgroup_correlations(table, group_col="age_group"):
    """Correlations (age vs score, marker vs score) for all participants and within each age group."""
    rows = []
    for task, d in table.groupby("task_id"):
        subsets = [("all", d)] + [(g, dg) for g, dg in d.groupby(group_col)]
        for name, dg in subsets:
            for xv, yv in [("age", "score"), ("marker", "score"), ("age", "marker")]:
                rows.append({"task": TASK_NAMES.get(task, task), "subset": name, "x": xv, "y": yv,
                             **corr_with_ci(dg[xv], dg[yv])})
    return pd.DataFrame(rows).round(3)


def error_by_subgroup(oof_csv, participant_table_csv):
    """Prediction error of every model per age group, from the out-of-fold predictions of src/modeling.py.

    oof_csv: oof_predictions.csv (columns participant_id, task_id, score and one 'model|feature_set' column per model).
    participant_table_csv: participant_level_table.csv (gives the age group of each participant).
    Signed error = prediction - true score (> 0: overestimation). Reported for both tasks together and for each task."""
    
    oof = pd.read_csv(oof_csv)
    groups = pd.read_csv(participant_table_csv)[["participant_id", "task_id", "age_group"]].drop_duplicates()
    d = oof.merge(groups, on=["participant_id", "task_id"], how="left")
    rows = []
    for col in [c for c in d.columns if "|" in c]:
        model, feature_set = col.split("|")
        d["err"] = d[col] - d["score"]
        for task_label, dt in [("both", d)] + [(TASK_NAMES.get(t, t), g) for t, g in d.groupby("task_id")]:
            for grp, dg in dt.groupby("age_group"):
                rows.append(    {"model": model, "feature_set": feature_set, "task": task_label, "age_group": grp,
                                "n_rows": len(dg), "n_participants": dg["participant_id"].nunique(),
                                "mae": dg["err"].abs().mean(), "rmse": float(np.sqrt((dg["err"] ** 2).mean())),
                                "bias": dg["err"].mean()})
    return pd.DataFrame(rows).round(3)


def run_errors(oof_csv, participant_table_csv, out_dir="results"):
    """Needs modeling.run() to have written the out-of-fold predictions. Writes error_by_age_group.csv."""
    from pathlib import Path
    out = Path(out_dir)
    errors = error_by_subgroup(oof_csv, participant_table_csv)
    errors.to_csv(out / "error_by_age_group.csv", index=False)
    print(errors[errors["task"] == "both"][["model", "feature_set", "age_group", "n_participants", "mae", "rmse", "bias"]].to_string(index=False))
    return errors


def plot_groups(table, path, group_col="age_group"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for j, (task, d) in enumerate(table.groupby("task_id")):
        for i, (v, lab) in enumerate([("score", "Performance score (0-100)"), ("marker", "Frontal theta / parietal alpha")]):
            ax = axes[i, j]
            groups = sorted(d[group_col].unique())
            data = [d.loc[d[group_col] == g, v].dropna() for g in groups]
            ax.boxplot(data, showfliers=False)
            for k, vals in enumerate(data, start=1):
                ax.scatter(np.random.default_rng(0).normal(k, 0.05, len(vals)), vals, alpha=0.7, s=18)
            ax.set_xticks(range(1, len(groups) + 1))
            ax.set_xticklabels([f"{g}\n(n={len(x)})" for g, x in zip(groups, data)], fontsize=8)
            ax.set_ylabel(lab)
            ax.set_title(TASK_NAMES.get(task, task))
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(manifest_path="data/processed/manifest.csv", features_path="data/processed/eeg_features.csv",
        out_dir="results"):
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest, features = pd.read_csv(manifest_path), pd.read_csv(features_path)
    table, cut = add_age_group(build_participant_table(manifest, features))
    desc, comp, corr = describe_groups(table), compare_groups(table), subgroup_correlations(table)
    table.to_csv(out / "participant_level_table.csv", index=False)
    desc.to_csv(out / "group_descriptives.csv", index=False)
    comp.to_csv(out / "group_comparison.csv", index=False)
    corr.to_csv(out / "subgroup_correlations.csv", index=False)
    plot_groups(table, out / "age_groups.png")
    return table, cut, desc, comp, corr


if __name__ == "__main__":
    run()
