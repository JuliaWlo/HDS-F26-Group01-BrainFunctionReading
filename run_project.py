import argparse
from pathlib import Path
from src.pipeline import build_eeg_features, make_figures
from src import subgroup_analysis


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run end-to-end EEG preprocessing, feature extraction, and QC plotting."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/manifest.csv"),
        help="Path to the manifest CSV file (default: data/processed/manifest.csv).",
    )
    parser.add_argument(
        "--edf-dir",
        type=Path,
        default=Path("data/raw/EEG"),
        help="Directory containing raw .edf recordings (default: data/raw/EEG).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory to write eeg_features.csv and figures/ (default: data/processed).",
    )
    parser.add_argument(
        "--participants",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of participant IDs to filter (e.g. --participants 10 11).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of trials to process.",
    )
    parser.add_argument(
        "--from-features",
        action="store_true",
        help="Skip EEG extraction (no raw data needed) and reuse data/processed/eeg_features.csv.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.from_features:
        feature_csv = Path("data/processed/eeg_features.csv")
    else:
        feature_csv = args.output_dir / "eeg_features.csv"
        df_features = build_eeg_features(
            manifest_path=args.manifest,
            edf_dir=args.edf_dir,
            output_csv=feature_csv,
            participants=args.participants,
            limit=args.limit,
        )
        make_figures(features_df=df_features, figures_dir=args.output_dir / "figures")

    # subgroup analysis needs only the manifest and the feature table
    subgroup_analysis.run(args.manifest, feature_csv, args.output_dir)


if __name__ == "__main__":
    main()
