# HDS-F26-Group01-BrainFunctionReading

## Group members
- Julia Wlodarska
- Mariana Pal

## Project topic and research question

**Topic:** Brain function reading in robot-assisted surgery: age, performance and cognitive workload.

We reproduce part of the analysis of Shadpour et al. (2023), *Developing cognitive workload and performance evaluation models using functional brain network analysis*, npj Aging 9, 22 ([paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10558559), [doi:10.1038/s41514-023-00119-z](https://doi.org/10.1038/s41514-023-00119-z)), using the open PhysioNet dataset described below. We focus on two da Vinci simulator tasks: **Match board 2** (task ID 5) and **Match board 3** (task ID 6).

**Research question:** To what extent do participant age, task performance and physiological markers of cognitive workload correlate during simulated robot-assisted surgical tasks?

The paper (26 participants) reports a negative but non-significant correlation between age and performance (r = -0.40, p = 0.06 in Match board 2; r = -0.14, p = 0.5 in Match board 3) and a positive correlation between age and subjective workload (SURG-TLX; r = 0.38, p = 0.08 and r = 0.54, p = 0.01), and builds EEG-based models (spectral and functional-brain-network features, GLMM-LASSO) of performance and workload. The released dataset contains no SURG-TLX ratings, so we cannot reproduce the questionnaire side of the study. Instead, we ask whether the relationships can be observed with physiological signals alone, and we split the question into four parts:

1. **Age and performance:** is older age associated with a lower performance score in each task, and is the size of the association comparable to the paper (age vs performance, r = -0.40 in Match board 2 and r = -0.14 in Match board 3)?
2. **Workload markers:** do an EEG marker (frontal theta / parietal alpha power ratio) and eye-gaze markers (e.g. pupil diameter) change with age and with performance? These markers act as a proxy for the SURG-TLX workload score.
3. **Prediction:** can performance be predicted from age, from physiological features or from both, evaluated without data leakage (cross-validation grouped by participant) and compared with a mean-only baseline?
4. **Subgroups and bias:** are the associations and the prediction errors similar in younger and older participants (median split by age)?

## Dataset overview

- **Title:** Electroencephalogram and eye-gaze datasets for robot-assisted surgery performance evaluation
- **Source / URL:** [PhysioNet (v1.0.0)](https://physionet.org/content/eeg-eye-gaze-data/1.0.0/)
- **Access type:** Open access (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)
- **Records:** participants performing 27 robotic surgery tasks (da Vinci simulator), comprising 1,636 EEG recordings and 1,559 eye-gaze tracking files.
- **Our subset (Match board 2 and 3):** 25 participants (the paper reports 26), 207 trials, of which 197 have EEG (186 usable after quality control), 173 have eye-gaze data and 163 have both. Ages 20-67 (mean 35.5, median 33).

### Modalities and signal specifications
- **EEG modalities:** EEG acquired via AntNeuro headset (`.edf` format) at 500 Hz. Each file has 124 EEG channels plus EOG channels (4, or 2 bipolar ones in 25 files); channels are selected by name because their order differs between files. The paper excludes 8 channels (F8, POz, AF4, AF8, F6, FC3, M1, M2), leaving 116.
- **Eye-Gaze tracking:** Binocular gaze tracking collected with Tobii eyeglasses (`.csv` format) at 50 Hz.

### Annotations and labels
- **Performance scores:** Task performance score (scale: 0-100) per try/task, along with participant demographics (age, gender, dominant hand) in `PerformanceScores.csv`.
- **Task structure:** 27 tasks spanning 6 da Vinci Skills Simulator modules.
- **Eye movement categories:** Fixation (1), Saccade (2), Eye not found / unknown (0 or 3).
- **Experience levels:** the dataset page describes robot-assisted surgery (RAS) experience from novice (0 h) to expert (>1000 h), but `PerformanceScores.csv` has no experience column, so experience cannot be used in our analysis. There is also no SURG-TLX questionnaire.

### Data access
Raw data are not stored in this repository. Full download instructions, licence and citations are in `data/README.md`. Download `PerformanceScores.csv` and `Table1.csv` from the PhysioNet page into `data/raw/`, then run:

```bash
python src/download.py   # downloads the EEG/eye files listed in data/processed/manifest.csv into data/raw/EEG and data/raw/EYE
```

## Repository structure

```
notebooks/        01_signal_reading, 02_manifest_cohort, 03_eeg_preprocessing (exploration and justification)
src/              download.py, eeg_preprocessing.py, eeg_features.py, eye_preprocessing.py, eye_features.py,
                  pipeline.py, cohort_audit.py, fusion.py, correlations.py, modeling.py, subgroup_analysis.py
tests/            unit tests on synthetic data (python -m tests.run_tests, or pytest tests/)
data/README.md    how to get the raw data, licence, citations
data/processed/   manifest.csv, download_log.csv, eeg_features.csv, eye_features.csv (derived tables, no raw signals)
results/          all tables (including multimodal_features.csv) and figures regenerated by run_project.py
```

## Methods

1. **Cohort manifest** (notebook 1, section 6; audit in notebook 2): trials of tasks 5 and 6 joined with participant metadata and header-only EDF checks (sampling rate, channels, units).
2. **EEG preprocessing** (`src/eeg_preprocessing.py`): removal of EOG and the 8 channels excluded in the paper, detection of near-flat and extreme-amplitude/saturated channels (median `std > 500 µV` at 1–40 Hz; 11 recordings with no remaining active channels are skipped and logged in `data/processed/eeg_processing_errors.csv`), notch 60/120/180/240 Hz; zero-phase Butterworth band-pass 0.2-249 Hz (order 2 forward-backward, about 24 dB/octave), common average reference excluding flat/bad channels. No ocular-artefact correction is applied (see "Differences from the paper").
3. **Spectral features** (`src/eeg_features.py`): 5 s non-overlapping windows, automatic rejection of windows with amplitude bursts, Welch PSD, band power by trapezoidal integration (theta 4-8, alpha 8-12, beta 13-35 Hz), relative power with respect to 4-35 Hz (own choice: 1-4 Hz delta would dominate the total), frontal and parietal averages and the frontal-theta / parietal-alpha ratio.
4. **Statistics**: one row per participant and task (attempts averaged), Pearson correlation with 95 % CI (Fisher z) and Spearman as sensitivity analysis.
5. **Eye-gaze features** (`src/eye_preprocessing.py`, `src/eye_features.py`): the 50 Hz Tobii files (20 columns, header optional) are read by position. Samples with `eye_movement_type` 0 or 3 (and samples without a 3D gaze point) are invalid and set to NaN; the pupil diameter of a sample is the mean of both eyes (one eye if the other is missing). The eye log is cut to the EEG duration when it is longer (it is never padded); the duration difference is saved as `eeg_eye_duration_diff_s` because the two devices have no documented synchronisation. Per trial: mean and SD of pupil diameter, fixation rate and saccade rate (number of Tobii-classified fixation / saccade events per second), mean distance of the 3D gaze points from their centroid (`gaze_dispersion_3d`) and the percentage of invalid samples (`eye_missing_pct`) -> `eye_features.csv`. Trials without an eye file (34) are skipped.
6. **Multimodal fusion** (`src/fusion.py`): EEG and eye features are merged with age and performance and averaged to **one row per participant and task** (`multimodal_features.csv`), so age is not duplicated. The score is the mean over all trials of that participant and task (as in the subgroup analysis); `n_trials_eeg` and `n_trials_eye` give the number of trials behind each feature mean. Trials with more than 50 % invalid eye samples are not used for the eye means (own threshold).
7. **Pre-specified correlations** (`src/correlations.py`): one EEG marker (frontal theta / parietal alpha relative-power ratio, used as a proxy for cognitive load since frontal theta tends to rise and parietal alpha to fall under higher working-memory demand) and one ocular marker (mean pupil diameter) are fixed as constants in `src/correlations.py`; the paper itself does not use this ratio. Per task: marker vs age, marker vs score and age vs score (10 tests, Benjamini-Hochberg FDR), Pearson r with Fisher 95 % CI, Spearman as sensitivity check, scatter plots, and exploratory FDR-corrected correlation heatmaps. Age vs score is compared directly with the paper (r = -0.40 / -0.14).
8. **Leak-free models** (`src/modeling.py`): scikit-learn `Pipeline` (median imputation, `StandardScaler`, model) evaluated with `GroupKFold` (5 folds) grouped by `participant_id`, so imputation, scaling and model are fitted on training participants only. Linear Regression and a shallow Decision Tree (max depth 3, min 5 samples per leaf) with three feature sets (age only, physiology only, age + physiology), always with a task indicator, against a training-mean baseline (and a task-mean baseline as stricter reference). MAE and RMSE on out-of-fold predictions; out-of-fold predictions are saved for the subgroup error analysis.
9. **Subgroup analysis** (`src/subgroup_analysis.py`): median split by age, n per subgroup, group comparison (Mann-Whitney, Cohen's d), within-group correlations and, once the models exist, error per subgroup.

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate   (Python >= 3.12, see requirements.txt)
pip install -r requirements.txt
python src/download.py                              # raw data (needs internet access to PhysioNet; ~370 files)
python run_project.py --output-dir results          # features, fusion, correlations, models, subgroup analysis, model.joblib
python -m tests.run_tests                           # unit tests + reproduction test (about 20 s, no raw data needed)
```

Run every command from the repository root. The notebooks additionally need `pip install neurokit2 jupyter` (notebook 1 only).

Without raw data, the tables and figures can be regenerated from the derived tables in `data/processed/`:

```bash
python run_project.py --from-features --output-dir results
```
Note: `--from-features` regenerates all analysis tables, models and downstream figures from the precomputed tables in `data/processed/`. It does not regenerate the raw-signal QC figures or apply `--limit` / `--participants`.

With Docker:

```bash
docker build -t hds-eeg .
docker run --rm -v "$(pwd)/results:/app/results" hds-eeg   # from the derived tables copied into the image
docker run --rm -v "$(pwd)/data:/app/data" -v "$(pwd)/results:/app/results" hds-eeg --output-dir results   # from raw data in ./data/raw
docker run --rm --entrypoint python hds-eeg -m tests.run_tests                                           # tests inside the container
```

The main result (age vs performance, r = -0.39 / -0.16 versus the paper's -0.40 / -0.14, and the model comparison table) is in `results/paper_comparison.csv` and `results/model_comparison.csv`.

## Results

All tables and figures are in `results/`. We use 25 participants and 207 trials (197 with EEG; EEG features exist for 186 of 197 recordings after quality control, 173 with eye-gaze, 163 with both), with one row per participant and task (attempts averaged).

**Age and performance.** Older participants scored lower in both tasks, but the association is weak and not significant: r = -0.39 (p = 0.053) in Match board 2 and r = -0.16 (p = 0.44) in Match board 3. This is very close to the paper (-0.40 and -0.14), and both paper values lie inside our 95% confidence intervals. Match board 3 was harder (mean score 61 vs 75).

**Workload markers.** The EEG marker (frontal theta / parietal alpha) was not related to age (r = -0.01 and -0.06, n = 23 / 22) or performance (r = 0.16 and -0.19, all p >= 0.39). Pupil diameter was not related to performance (r = -0.11 and -0.13), but pupils were smaller in older participants (r = -0.49 and -0.52, p about 0.01). After correcting for the 10 tests this is only borderline (q = 0.08).

**Prediction.** Mean absolute error (MAE, score points) with cross-validation grouped by participant:

| Model | MAE |
|---|---|
| Mean baseline | 11.9 |
| Task only | 10.2 |
| Age only (linear regression / tree) | 9.9 / 10.8 |
| Physiology only (linear regression / tree) | 12.8 / 12.5 |
| Age + physiology (linear regression / tree) | 11.2 / 12.1 |

Only age helped, and only a little. Physiology did not beat the mean baseline, and adding it to age made the predictions worse. The SD of the MAE across folds is 2.7–5.3 points, so small differences between models are within cross-validation noise.

**Age groups.** Younger participants (<= 33 years, n = 13) scored higher than older ones (n = 12) in Match board 2 (79 vs 71, d = -0.66, p = 0.14), but hardly in Match board 3 (62 vs 60, p = 0.72). The EEG marker did not differ clearly between the groups, and none of the 18 within-group correlations reached significance (all p >= 0.19; the largest marker-score association was r = 0.40, p = 0.23 in younger participants in Match board 2, n = 11). The age-only model made similar errors in both groups (MAE 10.1 younger, 9.6 older), whereas the physiology-only linear regression model had larger errors in older than in younger participants (MAE 15.5 vs 10.4).

**Conclusion.** In our small sample only age is related to performance, in the same direction and size as the paper, but it is not significant. The EEG and eye-gaze markers did not help to explain or predict performance, so we cannot show that they work as a proxy for cognitive workload here. Pupil size mainly reflects age. This is not proof of no effect, because n = 25 is small.

## Differences from the paper

- The paper corrects artefacts with blind source separation and topographical PCA (ASA software) plus visual inspection. We explored ICA (MNE-Python) but did not use it: it gave mixing-matrix instability warnings, the number of components that worked varied between recordings and ocular components were not identified consistently. The final pipeline has no ICA, and artefacts are handled only by an automatic window-rejection rule (std > 3x the channel median in more than 10 % of active channels). This rule can miss blinks that affect only a few frontal channels, which may inflate frontal theta.
- The surface Laplacian is not applied.
- Artefacts were inspected visually in the paper; we use automatic rules (5 s windows, std > 3x median, > 10 % of channels, near-flat channel rule, median std > 500 µV at 1–40 Hz). These thresholds are our own choices.
- The paper uses 1 s Kaiser windows with 50 % overlap and we use Welch with 2 s Hann segments.
- No gamma band, no SURG-TLX (EEG ratio as proxy), 25 instead of 26 participants.

## Explicit deviations

1. **Physiological markers instead of SURG-TLX.** The dataset contains no SURG-TLX ratings, so the EEG workload index (frontal theta / parietal alpha) and eye-gaze markers (pupil diameter, fixation and saccade rates, gaze dispersion) stand in for subjective workload. Correlations with age and performance therefore cannot be compared with the paper's SURG-TLX results; only age vs performance is compared directly.
2. **Open-source Python preprocessing (ICA explored, not used).** The paper cleaned the EEG with ASA (blind source separation, topographical PCA, visual inspection); we use MNE-Python and scikit-learn with automatic rules (see above for what was and was not applied).
3. **Sensor-space spectral baselines instead of source-space functional brain networks and GLMM-LASSO.** We model performance from channel-level band power and eye-gaze features with Linear Regression and a shallow Decision Tree, grouped cross-validation and a mean baseline, not from functional-network metrics with generalised linear mixed models and LASSO. Our prediction errors are not comparable with the paper's R2.
4. Eye-gaze features are not part of the paper's models; they are an addition of this project.

## Limitations

- Small sample (n = 25): a correlation needs |r| >= 0.40 to reach p < 0.05, so non-significant results are not evidence of no association.
- EDF headers declare mV and are converted once to µV (equivalent to ×1e6 / `get_data(units="uV")`), which yields realistic amplitudes in normal recordings (e.g. `1_5_3.edf`: ~67 µV std at 1–40 Hz). However, a subset of sessions (e.g. `9_5_1.edf`: ~124,500 µV std even at 1–40 Hz) exhibits extreme amplitudes consistent with floating/saturated electrodes or header scaling issues. To prevent these from distorting the analysis, channels with median `std > 500 µV` (at 1–40 Hz) are automatically excluded, which drops 11 completely corrupted recordings (logged in `eeg_processing_errors.csv`). Even so, absolute powers (µV²) are not interpreted, and only relative powers and ratios are used.
- EEG features exist for 186 of 197 recordings after quality control; among those, 4 have fewer than 40 active channels, 5 have no valid frontal channels, and 7 have no valid parietal channels.
- Many central/parietal channels near the reference are nearly flat, so the parietal average is mostly right-sided.
- Blinks that are not caught by the window rule may bias frontal theta (the numerator of our workload proxy).
- Eye and EEG recordings have no documented synchronisation and often differ in length, so eye features are computed over the whole (EEG-trimmed) eye log, not over matching windows.
- Only 163 of 207 trials have both modalities, and participant 24 has no eye-gaze data at all, so physiology-based models rely on imputation (inside the cross-validation) for some participant-task rows.
- With 25 participants and about 50 participant-task rows, the error scores are noisy. Differences of a few points of MAE between models are likely just normal variation across folds.
- The 10 pre-specified tests are adjusted to control for false positives. The heatmaps are only for exploring the data, not for drawing conclusions.
- Age and experience are confounded in the original study and experience is not available here.

## Licence and citation

Code: see `LICENSE`. Data: CC BY-NC-SA 4.0 (PhysioNet).