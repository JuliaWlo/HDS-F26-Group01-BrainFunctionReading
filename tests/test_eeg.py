import tempfile
from pathlib import Path

import numpy as np

from src.eeg_features import BANDS, compute_band_powers, extract_trial_features, segment_and_reject
from src.eeg_preprocessing import EXCLUDED_CHANNELS, preprocess_eeg
from tests.synthetic import FLAT, FS, make_edf


def test_preprocess_removes_eog_and_the_8_excluded_channels():
    with tempfile.TemporaryDirectory() as tmp:
        data, fs, names, flat = preprocess_eeg(make_edf(Path(tmp) / "a.edf"))
    assert fs == 500.0
    assert data.shape[0] == 116 and len(names) == 116 # 124 EEG - 8 excluded
    assert not set(EXCLUDED_CHANNELS) & set(names) # regression: 'POz' must be removed (case-insensitive match)
    assert not any("EOG" in n for n in names)
    assert all(n == n.upper() for n in names)


def test_preprocess_bipolar_eog_variant():
    with tempfile.TemporaryDirectory() as tmp:
        data, _, names, _ = preprocess_eeg(make_edf(Path(tmp) / "b.edf", bipolar_eog=True))
    assert data.shape[0] == 116


def test_units_are_converted_to_microvolts():
    # the synthetic file stores 20 uV sinusoids as mV: after reading, the std of a frontal channel must be ~14-15 uV (20/sqrt(2) + noise)
    with tempfile.TemporaryDirectory() as tmp:
        data, _, names, _ = preprocess_eeg(make_edf(Path(tmp) / "c.edf"))
    std = data[names.index("FZ")].std()
    assert 8 < std < 25, std


def test_flat_channels_are_detected():
    with tempfile.TemporaryDirectory() as tmp:
        _, _, _, flat = preprocess_eeg(make_edf(Path(tmp) / "d.edf"))
    assert {f.upper() for f in FLAT} <= set(flat)


def test_burst_window_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        data, fs, names, flat = preprocess_eeg(make_edf(Path(tmp) / "e.edf", duration_s=40, burst_window=3))
    windows, active, qc = segment_and_reject(data, fs, names, flat)
    assert qc["n_windows_total"] == 8
    assert qc["n_windows_rejected"] >= 1
    assert qc["pct_windows_rejected"] == round(100 * qc["n_windows_rejected"] / 8, 2)
    assert windows.shape[0] == qc["n_windows_kept"]


def test_band_power_of_a_pure_sinusoid():
    t = np.arange(0, 5 * FS) / FS
    amp = 10.0
    windows = np.tile((amp * np.sin(2 * np.pi * 10 * t))[None, None, :], (3, 2, 1)) # 3 windows, 2 channels, 10 Hz
    bp = compute_band_powers(windows, FS)
    assert np.allclose(bp["alpha_abs"], amp ** 2 / 2, rtol=0.15) 
    # power of a sinusoid = A^2 / 2
    assert (bp["alpha_abs"] > 20 * bp["theta_abs"]).all()
    assert (bp["alpha_rel"] > 0.8).all()
    assert set(f"{b}_{k}" for b in BANDS for k in ("abs", "rel")) <= set(bp)


def test_trial_features_frontal_theta_and_parietal_alpha():
    with tempfile.TemporaryDirectory() as tmp:
        data, fs, names, flat = preprocess_eeg(make_edf(Path(tmp) / "f.edf"))
    f = extract_trial_features(data, fs, names, flat)
    assert f["n_frontal_valid"] == 12 and f["n_parietal_valid"] >= 3
    assert f["frontal_theta_rel"] > f["parietal_theta_rel"]
    assert f["parietal_alpha_rel"] > f["frontal_alpha_rel"]
    assert np.isfinite(f["frontal_theta_parietal_alpha_rel"]) and f["frontal_theta_parietal_alpha_rel"] > 0
