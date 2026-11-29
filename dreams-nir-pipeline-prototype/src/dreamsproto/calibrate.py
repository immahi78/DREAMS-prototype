"""Calibration with variance propagation: every pixel carries a variance, from the start."""
import numpy as np
from .simulate import READ_NOISE


def master_dark(darks):
    stack = np.stack(darks)
    return np.median(stack, 0), np.var(stack, 0, ddof=1) / len(darks)


def master_flat(flats):
    stack = np.stack(flats)
    m = np.median(stack, 0)
    return m / m.mean()


def calibrate(raw, dark, flat, dark_var=None):
    """(raw - dark) / flat, plus a variance image.

    variance(e-) = Poisson part (counts) + read noise^2 (+ dark master error), then divided by flat^2.
    """
    img = (raw - dark) / flat
    var = (np.clip(raw, 0, None) + READ_NOISE ** 2 + (0 if dark_var is None else dark_var)) / flat ** 2
    return img, var


def bad_pixel_mask(dark, k=6.0):
    """Hot pixels: dark well above the robust dark level."""
    med = np.median(dark)
    mad = 1.4826 * np.median(np.abs(dark - med))
    return dark > med + k * mad
