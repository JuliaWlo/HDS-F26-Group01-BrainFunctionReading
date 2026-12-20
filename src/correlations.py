from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

EEG_MARKER = "frontal_theta_parietal_alpha_rel"
EYE_MARKER = "pupil_mean"
TASK_NAMES = {5: "Match board 2", 6: "Match board 3"}
# Values quoted in the README for the paper (age vs performance). The paper's other coefficients involve SURG-TLX
# or source-space networks that this dataset/analysis cannot reproduce, so no other reference value is invented here
PAPER_AGE_VS_SCORE = {5: -0.40, 6: -0.14}
PRIMARY_PAIRS = [("age", "score"), (EEG_MARKER, "score"), (EEG_MARKER, "age"), (EYE_MARKER, "score"), (EYE_MARKER, "age")]


def pearson_ci(x, y, alpha=0.05):
    #Pearson r, p-value and Fisher-z confidence interval on pairwise-complete data
    d = pd.concat([pd.Series(x).reset_index(drop=True), pd.Series(y).reset_index(drop=True)], axis=1).dropna()
    n = len(d)
    if n < 4 or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
        return dict(n=n, r=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan, rho=np.nan, rho_p=np.nan)
    r, p = stats.pearsonr(d.iloc[:, 0], d.iloc[:, 1])
    rho, rho_p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    crit = stats.norm.ppf(1 - alpha / 2)
    return dict(n=n, r=r, ci_low=np.tanh(z - crit * se), ci_high=np.tanh(z + crit * se), p=p, rho=rho, rho_p=rho_p)


def benjamini_hochberg(p):
    """BH-adjusted p-values (q-values); NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * pv.size / (np.arange(pv.size) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def primary_correlations(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task, d in table.groupby("task_id"):
        for x, y in PRIMARY_PAIRS:
            if x in d.columns and y in d.columns:
                rows.append({"task": TASK_NAMES.get(task, task), "task_id": task, "x": x, "y": y, **pearson_ci(d[x], d[y])})
    res = pd.DataFrame(rows)
    res["q_fdr_primary"] = benjamini_hochberg(res["p"].to_numpy())  # across all primary tests
    res["paper_r"] = [PAPER_AGE_VS_SCORE.get(t) if (x, y) == ("age", "score") else np.nan
                      for t, x, y in zip(res["task_id"], res["x"], res["y"])]
    res["paper_r_inside_our_ci"] = [(lo <= pr <= hi) if pd.notna(pr) and pd.notna(lo) else np.nan
                                    for pr, lo, hi in zip(res["paper_r"], res["ci_low"], res["ci_high"])]
    return res.drop(columns="task_id")


def paper_comparison(primary: pd.DataFrame) -> pd.DataFrame:
    """Direct comparison table for the one coefficient that can be reproduced: age vs performance."""
    d = primary[(primary["x"] == "age") & (primary["y"] == "score")]
    out = d[["task", "n", "r", "ci_low", "ci_high", "p", "rho", "paper_r", "paper_r_inside_our_ci"]].copy()
    out["same_sign_as_paper"] = np.sign(out["r"]) == np.sign(out["paper_r"])
    out["difference_to_paper"] = out["r"] - out["paper_r"]
    return out.rename(columns={"r": "our_pearson_r"})


def correlation_matrix(d: pd.DataFrame, cols: list[str]):
    """Pairwise Pearson r and BH-FDR q-values across all pairs of one task."""
    r = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    p = pd.DataFrame(np.nan, index=cols, columns=cols)
    for a, b in combinations(cols, 2):
        res = pearson_ci(d[a], d[b])
        r.loc[a, b] = r.loc[b, a] = res["r"]
        p.loc[a, b] = p.loc[b, a] = res["p"]
    pairs = list(combinations(cols, 2))
    q_flat = benjamini_hochberg(np.array([p.loc[a, b] for a, b in pairs]))
    q = pd.DataFrame(np.nan, index=cols, columns=cols)
    for (a, b), qv in zip(pairs, q_flat):
        q.loc[a, b] = q.loc[b, a] = qv
    return r, q


def heatmaps(table: pd.DataFrame, out_path: Path, alpha: float = 0.05):
    cols = [c for c in ["age", "score", EEG_MARKER, "frontal_theta_rel", "parietal_alpha_rel", "global_beta_rel",
                        "pupil_mean", "pupil_std", "fixation_rate_hz", "saccade_rate_hz", "gaze_dispersion_3d"]
            if c in table.columns and table[c].notna().sum() >= 4]
    tasks = sorted(table["task_id"].unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(9 * len(tasks), 7), squeeze=False,
                             gridspec_kw={"wspace": 0.9})
    for ax, task in zip(axes[0], tasks):
        r, q = correlation_matrix(table[table["task_id"] == task], cols)
        im = ax.imshow(r.to_numpy(dtype=float), cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(cols)), cols, fontsize=8)
        for i in range(len(cols)):
            for j in range(len(cols)):
                if i != j and pd.notna(r.iat[i, j]):
                    star = "*" if q.iat[i, j] < alpha else ""
                    ax.text(j, i, f"{r.iat[i, j]:.2f}{star}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{TASK_NAMES.get(task, task)} (exploratory; * = FDR q < {alpha})")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Pearson r")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def scatter_plots(table: pd.DataFrame, primary: pd.DataFrame, out_path: Path):
    tasks = sorted(table["task_id"].unique())
    fig, axes = plt.subplots(len(tasks), len(PRIMARY_PAIRS), figsize=(4 * len(PRIMARY_PAIRS), 3.6 * len(tasks)), squeeze=False)
    for i, task in enumerate(tasks):
        d = table[table["task_id"] == task]
        for j, (x, y) in enumerate(PRIMARY_PAIRS):
            ax = axes[i, j]
            if x not in d.columns:
                ax.set_axis_off(); continue
            dd = d[[x, y]].dropna()
            ax.scatter(dd[x], dd[y], s=18, alpha=0.8)
            if len(dd) > 2 and dd[x].nunique() > 1:
                slope, intercept = np.polyfit(dd[x], dd[y], 1)
                xs = np.linspace(dd[x].min(), dd[x].max(), 50)
                ax.plot(xs, slope * xs + intercept, color="red", lw=1)
            row = primary[(primary["task"] == TASK_NAMES.get(task, task)) & (primary["x"] == x) & (primary["y"] == y)]
            if len(row):
                rr = row.iloc[0]
                ax.set_title(f"{TASK_NAMES.get(task, task)}\nr={rr['r']:.2f} [{rr['ci_low']:.2f}, {rr['ci_high']:.2f}], n={int(rr['n'])}", fontsize=8)
            ax.set_xlabel(x, fontsize=8); ax.set_ylabel(y, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(multimodal_csv="data/processed/multimodal_features.csv", output_dir="results"):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(multimodal_csv)
    primary = primary_correlations(table)
    primary.round(4).to_csv(out / "t11_primary_correlations.csv", index=False)
    paper_comparison(primary).round(4).to_csv(out / "t11_paper_comparison.csv", index=False)
    scatter_plots(table, primary, out / "t11_scatter_plots.png")
    heatmaps(table, out / "t11_fdr_heatmaps.png")
    print(primary[["task", "x", "y", "n", "r", "ci_low", "ci_high", "p", "q_fdr_primary"]].round(3).to_string(index=False))
    return primary


if __name__ == "__main__":
    run()
