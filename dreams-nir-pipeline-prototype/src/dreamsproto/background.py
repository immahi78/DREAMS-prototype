import numpy as np
from scipy.ndimage import zoom, median_filter


def sky_background(img, mask=None, box=32):
    """Mesh median background, bilinearly upsampled. Robust to stars because of the median."""
    n = img.shape[0]
    nb = n // box
    work = img.copy()
    if mask is not None:
        work[mask] = np.nan
    mesh = np.empty((nb, nb))
    for i in range(nb):
        for j in range(nb):
            blk = work[i * box:(i + 1) * box, j * box:(j + 1) * box]
            mesh[i, j] = np.nanmedian(blk)
    mesh = median_filter(mesh, size=3, mode="nearest")
    return zoom(mesh, n / nb, order=1)
