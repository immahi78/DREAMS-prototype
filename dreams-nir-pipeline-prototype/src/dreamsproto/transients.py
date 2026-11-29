"""Candidate extraction with per-candidate quality features and flags."""
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter
from .detect import match_filter_snr, find_peaks
from .simulate import gaussian_psf_stamp


def candidates(diff, dvar, fwhm, hotmask, bright_mask, thresh=5.0):
    snr, flux = match_filter_snr(diff, dvar, fwhm)
    xs, ys = find_peaks(snr, thresh)
    k = gaussian_psf_stamp(fwhm)
    peak_frac_expected = k.max()
    rows = []
    for x, y in zip(xs, ys):
        f = flux[y, x]
        # sharpness: how much of the flux sits in the single brightest pixel, relative to a real PSF
        pk = diff[y, x]
        sharp = (pk / max(f, 1e-9)) / peak_frac_expected
        near_hot = hotmask[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3].any()
        near_bright = bright_mask[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5].any()
        rows.append(dict(x=int(x), y=int(y), snr=float(snr[y, x]), flux=float(f),
                         flux_err=float(1 / np.sqrt(max((snr[y, x] / max(f, 1e-9)) ** 2, 1e-12)) if f > 0 else np.nan),
                         sharpness=float(sharp), near_hot_pixel=bool(near_hot), near_bright_star=bool(near_bright)))
    df = pd.DataFrame(rows)
    if len(df):
        # hard rejects: instrument artefacts. Soft caution: near a bright star (subtraction residuals possible), kept but marked.
        df["flag"] = np.select([df.sharpness > 1.6, df.near_hot_pixel],
                               ["cosmic-ray-like (too sharp)", "hot pixel"], default="")
        df["caution"] = np.where(df.near_bright_star, "near bright star: check subtraction residual", "")
    return df


def bright_star_mask(ref_img, fwhm, level=2500.0):
    """Pixels where the reference is bright: subtraction residuals (seeing/transparency mismatch) concentrate here."""
    from scipy.ndimage import binary_dilation
    return binary_dilation(ref_img > level, iterations=int(2 * fwhm))
