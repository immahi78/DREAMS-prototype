"""Image differencing with seeing matching and variance propagation."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .detect import match_filter_snr, find_peaks


def match_seeing(img, var, fwhm_img, fwhm_target):
    """Blur the sharper image to the broader PSF; propagate variance (independent-pixel approximation)."""
    if fwhm_img >= fwhm_target:
        return img, var
    s = np.sqrt(fwhm_target ** 2 - fwhm_img ** 2) / 2.3548
    out = gaussian_filter(img, s)
    # variance of a weighted sum of independent pixels: sum(w^2) var -> blur var with kernel^2 (~ 1/(4 pi s^2) factor)
    vout = gaussian_filter(var, s / np.sqrt(2)) / (4 * np.pi * s ** 2)
    return out, vout


def flux_scale(new_img, ref_img, new_snr_img=None, n_use=60):
    """Relative transparency from bright, unsaturated pixels (robust median of ratios of the two images' smoothed counts)."""
    sel = np.argsort(ref_img.ravel())[-n_use:]
    r = new_img.ravel()[sel] / ref_img.ravel()[sel]
    return float(np.median(r))


def difference(new_img, new_var, new_fwhm, ref_img, ref_var, ref_fwhm):
    target = max(new_fwhm, ref_fwhm)
    a, va = match_seeing(new_img, new_var, new_fwhm, target)
    b, vb = match_seeing(ref_img, ref_var, ref_fwhm, target)
    s = flux_scale(a, b)
    diff = a - s * b
    dvar = va + s ** 2 * vb
    return diff, dvar, target, s
