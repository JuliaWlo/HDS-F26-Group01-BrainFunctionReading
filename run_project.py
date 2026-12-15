import argparse
from pathlib import Path
from src.pipeline import build_eeg_features, make_figures


def parse_args() -> argparse.Namespace:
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    feature_csv = args.output_dir / "eeg_features.csv"

    df_features = build_eeg_features(
        manifest_path=args.manifest,
        edf_dir=args.edf_dir,
        output_csv=feature_csv,
        participants=args.participants,
        limit=args.limit
    )

    make_figures(features_df=df_features, figures_dir=args.output_dir / "figures")


if __name__ == "__main__":
    main()