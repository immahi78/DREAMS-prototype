import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from dreamsproto import simulate as sim, calibrate as cal, detect, difference as dif


def test_calibration_recovers_flat_and_has_positive_variance():
    c = sim.make_calibration(128, 1)
    raw, _ = sim.render({"n": 128, "x": [], "y": [], "mag": []}, c, 3.0, 2, reference=True)
    img, var = cal.calibrate(raw, c["dark"], c["flat"])
    assert np.all(var > 0) and abs(np.median(img) - sim.GAIN_SKY * 1.07) < 40


def test_matched_filter_snr_is_calibrated_on_noise():
    rng = np.random.default_rng(0)
    img = rng.normal(0, 5, (200, 200)); var = np.full_like(img, 25.0)
    snr, _ = detect.match_filter_snr(img, var, 3.0)
    assert 0.9 < snr[20:-20, 20:-20].std() < 1.1


def test_matched_filter_recovers_injected_flux():
    k = sim.gaussian_psf_stamp(3.0); img = np.zeros((101, 101)); img[38:63, 38:63] += 1000 * k
    var = np.full_like(img, 4.0)
    _, flux = detect.match_filter_snr(img, var, 3.0)
    assert abs(flux[50, 50] - 1000) < 20


def test_seeing_match_variance_decreases():
    img = np.random.default_rng(1).normal(0, 3, (100, 100)); var = np.full_like(img, 9.0)
    _, v2 = dif.match_seeing(img, var, 2.6, 3.3)
    assert v2.mean() < var.mean()
