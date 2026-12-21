import tempfile
from pathlib import Path

import numpy as np

from src.eye_features import _count_events, extract_eye_trial_features, load_and_extract_eye_features
from src.eye_preprocessing import EYE_FS_HZ, load_eye_csv, preprocess_eye_df
from tests.synthetic import make_eye_df


def test_invalid_codes_0_and_3_are_masked():
    codes = np.ones(200)
    codes[10:20] = 0
    codes[30:35] = 3
    prep = preprocess_eye_df(make_eye_df(200, codes=codes))
    assert prep["valid"].sum() == 185
    assert np.isnan(prep["pupil"][10:20]).all() and np.isnan(prep["pupil"][30:35]).all()
    assert prep["missing_pct"] == 7.5


def test_event_counting_invalid_samples_break_runs():
    code = np.array([1, 1, 0, 1, 2, 2, 1, 1, 0, 2])
    assert _count_events(code, 1) == 3
    assert _count_events(code, 2) == 2


def test_rates_and_pupil():
    codes = np.ones(500)
    codes[100:150] = 2 # one saccade
    codes[300:310] = 3 # one blink that splits a fixation
    f = extract_eye_trial_features(make_eye_df(500, codes=codes))
    assert f["eye_duration_s"] == 10.0
    assert f["saccade_rate_hz"] == 1 / 10
    assert f["fixation_rate_hz"] == 3 / 10 # fixation, then after the saccade, then after the blink
    assert 5.0 < f["pupil_mean"] < 5.2 # mean of both eyes (5.0 and 5.2)


def test_eye_log_is_cut_to_eeg_duration_but_never_padded():
    df = make_eye_df(500) # 10 s
    longer = preprocess_eye_df(df, eeg_duration_s=6.0)
    assert longer["n_samples"] == 300 and longer["duration_diff_s"] == 6.0 - 10.0
    shorter = preprocess_eye_df(df, eeg_duration_s=12.0)
    assert shorter["n_samples"] == 500 and shorter["duration_diff_s"] == 2.0


def test_csv_with_and_without_header():
    df = make_eye_df(60)
    with tempfile.TemporaryDirectory() as tmp:
        with_h, without_h = Path(tmp) / "h.csv", Path(tmp) / "n.csv"
        df.to_csv(with_h, index=False)
        df.to_csv(without_h, index=False, header=False)
        a, b = load_eye_csv(with_h), load_eye_csv(without_h)
        feats = load_and_extract_eye_features(without_h, fs=EYE_FS_HZ)
    assert a.shape == b.shape == (60, 20) and np.allclose(a.to_numpy(), b.to_numpy())
    assert feats["n_eye_samples"] == 60


def test_too_few_valid_samples_gives_nan_features():
    f = extract_eye_trial_features(make_eye_df(8))
    assert np.isnan(f["pupil_mean"]) and np.isnan(f["fixation_rate_hz"])
