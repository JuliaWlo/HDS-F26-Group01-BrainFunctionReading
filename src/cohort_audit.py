from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd

TASK_NAMES = {5: "Match board 2", 6: "Match board 3"}


def run_cohort_audit(manifest_path="data/processed/manifest.csv", out_dir="results"):    
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(manifest_path)
    df["has_eeg"] = df["eeg_duration_s"].notna()
    df["has_eye"] = df["eye_duration_s"].notna()
    df["has_both"] = df["has_eeg"] & df["has_eye"]

    participants = df.drop_duplicates("participant_id")
    trials_per_pid = df.groupby("participant_id").size()

    summary = pd.DataFrame([{
        "n_participants": df["participant_id"].nunique(),
        "n_total_trials": len(df),
        "trials_per_participant_mean": round(trials_per_pid.mean(), 2),
        "trials_per_participant_median": float(trials_per_pid.median()),
        "trials_per_participant_min": int(trials_per_pid.min()),
        "trials_per_participant_max": int(trials_per_pid.max()),
        "age_mean": round(participants["age"].mean(), 2),
        "age_std": round(participants["age"].std(), 2),
        "age_median": float(participants["age"].median()),
        "age_min": int(participants["age"].min()),
        "age_max": int(participants["age"].max()),
        "n_female": int((participants["gender"] == "F").sum()),
        "n_male": int((participants["gender"] == "M").sum()),
        "trials_with_eeg": int(df["has_eeg"].sum()),
        "trials_with_eye": int(df["has_eye"].sum()),
        "paired_eeg_and_eye": int(df["has_both"].sum()),
        "missing_eeg": int((~df["has_eeg"]).sum()),
        "missing_eye": int((~df["has_eye"]).sum()),
        "unpaired_trials": int((~df["has_both"]).sum()),
    }])
    summary.to_csv(out / "cohort_summary.csv", index=False)

    by_p = (df.groupby("participant_id")
                .agg(age=("age", "first"), gender=("gender", "first"), n_trials=("record_id", "count"),
                    n_eeg=("has_eeg", "sum"), n_eye=("has_eye", "sum"), n_both=("has_both", "sum"),
                    n_task5=("task_id", lambda s: int((s == 5).sum())),
                    n_task6=("task_id", lambda s: int((s == 6).sum())))
                .reset_index())
    by_p.to_csv(out / "cohort_by_participant.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(participants["age"], bins=range(20, 71, 5), edgecolor="black")
    axes[0].axvline(participants["age"].median(), color="red", ls="--", label="median")
    axes[0].set(title="Age distribution (one value per participant)", xlabel="Age (years)", ylabel="Participants")
    axes[0].legend()

    by_p.sort_values("participant_id").set_index("participant_id")[["n_task5", "n_task6"]].rename(
        columns={"n_task5": TASK_NAMES[5], "n_task6": TASK_NAMES[6]}).plot(
        kind="bar", stacked=True, ax=axes[1])
    axes[1].set(title="Trials per participant", xlabel="Participant ID", ylabel="Trials")

    axes[2].bar(["EEG", "Eye-gaze", "Both"], [summary.at[0, "trials_with_eeg"],
                summary.at[0, "trials_with_eye"], summary.at[0, "paired_eeg_and_eye"]],
                color=["#4c72b0", "#dd8452", "#55a868"])
    axes[2].axhline(len(df), color="grey", ls=":", label=f"all trials ({len(df)})")
    axes[2].set(title="Trials with data available", ylabel="Trials")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "cohort_plots.png", dpi=150)
    plt.close(fig)
    print(summary.T.to_string(header=False))
    return summary


if __name__ == "__main__":
    run_cohort_audit()
