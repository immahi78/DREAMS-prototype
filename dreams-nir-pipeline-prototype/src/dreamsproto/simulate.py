"""Simulated near-infrared (J-band-like) wide-field images with realistic instrument effects.

EVERYTHING IS SIMULATED. This is not DREAMS data and not DREAMS hardware parameters.
Effects: sky background gradient, read noise, dark current with hot pixels, flat-field
(vignetting + dust donuts), seeing that changes from epoch to epoch, cosmic-ray-like hits,
and injected transients that appear only in the new epoch.
"""
import numpy as np

ZP_AMP = 20000.0      # electrons for an m = 18 star
READ_NOISE = 12.0     # e-
DARK_LEVEL = 40.0     # e-/exposure mean dark
GAIN_SKY = 250.0      # mean sky e-/pix


def flux_from_mag(m):
    return ZP_AMP * 10 ** (-0.4 * (np.asarray(m) - 18.0))


def gaussian_psf_stamp(fwhm, half=12):
    s = fwhm / 2.3548
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    k = np.exp(-(x ** 2 + y ** 2) / (2 * s ** 2))
    return k / k.sum()


def make_sky_truth(n=384, n_stars=450, seed=0):
    rng = np.random.default_rng(seed)
    mags = 12 + 8.5 * rng.power(2.2, n_stars) ** 0.9 * 1.0
    mags = np.clip(mags, 12, 21.5)
    xy = rng.uniform(15, n - 15, (n_stars, 2))
    return dict(n=n, x=xy[:, 0], y=xy[:, 1], mag=mags)


def make_calibration(n=384, seed=0):
    rng = np.random.default_rng(seed + 100)
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
    flat = 1 - 0.25 * r ** 2                       # vignetting
    for _ in range(6):                             # dust donuts
        cx, cy = rng.uniform(40, n - 40, 2)
        d = np.hypot(xx - cx, yy - cy)
        flat -= 0.08 * np.exp(-((d - 7) ** 2) / 8)
    flat = flat / flat.mean()
    hot = np.zeros((n, n), bool)
    hot.flat[rng.choice(n * n, 120, replace=False)] = True
    dark = DARK_LEVEL * (1 + 0.1 * rng.normal(size=(n, n)))
    dark[hot] += rng.uniform(800, 3000, hot.sum())
    return dict(flat=flat, dark=dark, hot=hot)


def render(sky, cal, fwhm, seed, transients=None, n_cr=12, transparency=1.0, reference=False):
    """Raw frame (e-) = Poisson((sky*flat + stars*flat*trans) + dark) + read noise + cosmic rays."""
    rng = np.random.default_rng(seed)
    n = sky["n"]
    psf = gaussian_psf_stamp(fwhm)
    h = psf.shape[0] // 2
    scene = np.zeros((n, n))

    def add(x, y, flux):
        xi, yi = int(round(x)), int(round(y))
        if h <= xi < n - h and h <= yi < n - h:
            scene[yi - h:yi + h + 1, xi - h:xi + h + 1] += flux * psf

    for x, y, m in zip(sky["x"], sky["y"], sky["mag"]):
        add(x, y, flux_from_mag(m) * transparency)
    if transients is not None:
        for x, y, m in zip(transients["x"], transients["y"], transients["mag"]):
            add(x, y, flux_from_mag(m) * transparency)
    yy, xx = np.mgrid[0:n, 0:n]
    skybg = GAIN_SKY * (1 + 0.15 * (xx / n) + 0.10 * (yy / n))
    signal = (skybg + scene) * cal["flat"] + cal["dark"]
    raw = rng.poisson(np.clip(signal, 0, None)).astype(float) + rng.normal(0, READ_NOISE, (n, n))
    cr = np.zeros((n, n), bool)
    if not reference:
        for _ in range(n_cr):
            x, y = rng.integers(10, n - 10, 2)
            raw[y, x] += rng.uniform(4000, 15000)
            cr[y, x] = True
    return raw, cr


def make_transients(n, mags, seed=0, margin=25):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(margin, n - margin, (len(mags), 2))
    return dict(x=xy[:, 0], y=xy[:, 1], mag=np.asarray(mags, float))
