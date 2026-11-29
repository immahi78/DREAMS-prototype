"""Matched-filter detection that uses the propagated variance map."""
import numpy as np
from scipy.ndimage import convolve, maximum_filter
from .simulate import gaussian_psf_stamp


def match_filter_snr(img, var, fwhm):
    """SNR of a point source at every pixel: (psf . img / var) / sqrt(psf^2 . 1/var)."""
    k = gaussian_psf_stamp(fwhm)
    w = 1.0 / var
    num = convolve(img * w, k[::-1, ::-1], mode="constant")
    den = np.sqrt(convolve(w, (k ** 2)[::-1, ::-1], mode="constant"))
    return num / den, num / (den ** 2)       # snr, flux estimate


def find_peaks(snr, thresh, size=7):
    mx = maximum_filter(snr, size=size)
    ys, xs = np.where((snr == mx) & (snr > thresh))
    return xs, ys
