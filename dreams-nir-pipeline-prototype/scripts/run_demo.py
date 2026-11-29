"""Simulate epochs, run the pipeline, score against the truth, make figures and tables."""
import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from dreamsproto import simulate as sim, calibrate as cal, background as bg, detect, difference as dif, transients as tr

N = 384
SEED = 7


def pipeline_frame(raw, dark, flat, dvar, hot):
    img, var = cal.calibrate(raw, dark, flat, dvar)
    img[hot] = np.nan
    b = bg.sky_background(img, mask=None)
    img = img - b
    var = np.where(np.isfinite(img), var, np.inf)
    img = np.nan_to_num(img, nan=0.0)
    return img, var


def main():
    sky = sim.make_sky_truth(N, 450, SEED)
    truth_cal = sim.make_calibration(N, SEED)
    darks = [np.random.default_rng(i).poisson(truth_cal["dark"]).astype(float) + np.random.default_rng(i + 9).normal(0, sim.READ_NOISE, (N, N)) for i in range(9)]
    flats = [np.random.default_rng(50 + i).poisson(30000 * truth_cal["flat"]).astype(float) for i in range(9)]
    dark, dvar = cal.master_dark(darks); flat = cal.master_flat(flats)
    hot = cal.bad_pixel_mask(dark)

    # reference: median of 5 epochs, no transients, no cosmic rays
    ref_fwhm = 2.6
    refs, refv = [], []
    for e in range(5):
        raw, _ = sim.render(sky, truth_cal, ref_fwhm, SEED + e, reference=True)
        im, va = pipeline_frame(raw, dark, flat, dvar, hot); refs.append(im); refv.append(va)
    ref = np.median(refs, 0); refvar = np.mean(refv, 0) * (np.pi / 2) / 5     # variance of a median of 5 (approx)

    # new epoch: worse seeing, lower transparency, 40 injected transients, cosmic rays
    mags = np.linspace(15.5, 21.5, 40)
    tra = sim.make_transients(N, mags, SEED)
    new_fwhm = 3.3
    raw, cr = sim.render(sky, truth_cal, new_fwhm, SEED + 99, transients=tra, n_cr=14, transparency=0.92)
    new, newvar = pipeline_frame(raw, dark, flat, dvar, hot)
    diff, dvarr, fw, scale = dif.difference(new, newvar, new_fwhm, ref, refvar, ref_fwhm)
    dvarr = np.where(np.isfinite(dvarr), dvarr, 1e12)

    bright = tr.bright_star_mask(ref, fw)
    cand = tr.candidates(diff, dvarr, fw, hot, bright, thresh=5.0)

    # truth association
    def is_true(df):
        t = np.zeros(len(df), int) - 1
        for i, (x, y) in enumerate(zip(df.x, df.y)):
            d = np.hypot(tra["x"] - x, tra["y"] - y); j = np.argmin(d)
            if d[j] < 3: t[i] = j
        return t
    cand["true_id"] = is_true(cand)
    cand["is_transient"] = cand.true_id >= 0
    cand["is_cosmic_ray"] = [any(np.hypot(*(np.array(np.where(cr)).T[:, ::-1] - [x, y]).T) < 3) for x, y in zip(cand.x, cand.y)]

    # --- NAIVE: fixed threshold on diff image in counts, global sigma, no flags, no variance weighting
    g = 1.4826 * np.median(np.abs(diff - np.median(diff)))
    px = np.where(diff > 5 * g)
    from scipy.ndimage import label
    lab, nlab = label(diff > 5 * g)
    naive_hits = np.array([[np.mean(np.where(lab == l)[1]), np.mean(np.where(lab == l)[0])] for l in range(1, nlab + 1)]) if nlab else np.zeros((0, 2))
    def naive_stats():
        found = set(); fp = 0
        for x, y in naive_hits:
            d = np.hypot(tra["x"] - x, tra["y"] - y)
            if d.min() < 3: found.add(int(d.argmin()))
            else: fp += 1
        return found, fp
    nf, nfp = naive_stats()

    aware = cand[cand.flag == ""]
    af = set(aware[aware.is_transient].true_id)
    afp = int((~aware.is_transient).sum())
    rawfp = int((~cand.is_transient).sum())
    # completeness by magnitude bins
    bins = [15, 17, 18.5, 19.5, 20.5, 21.6]
    comp = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        idx = np.where((mags >= lo) & (mags < hi))[0]
        comp.append((f"{lo}-{hi}", len(idx), sum(i in af for i in idx), sum(i in nf for i in idx)))
    lines = ["PROTOTYPE RESULTS ON SIMULATED NIR IMAGES (NOT DREAMS DATA)", "",
             f"image {N}x{N}, 450 stars, 40 injected transients (m=15.5-21.5), 14 cosmic-ray hits, 120 hot pixels",
             f"new epoch seeing {new_fwhm} px vs reference {ref_fwhm} px, transparency 0.92 (recovered scale {scale:.3f})", "",
             "Method                                   found/40   false candidates",
             f"naive (global sigma, counts, no flags)   {len(nf):>5}      {nfp}",
             f"variance-aware SNR, all candidates       {len(set(cand[cand.is_transient].true_id)):>5}      {rawfp}",
             f"variance-aware SNR + quality flags       {len(af):>5}      {afp}", "",
             "Completeness by injected magnitude (n, aware+flags found, naive found)"]
    lines += [f"  m {b}: n={n}, aware={a}, naive={nv}" for b, n, a, nv in comp]
    lines += ["", "False candidates by flag (all variance-aware candidates):", cand[~cand.is_transient].flag.replace("", "unflagged").value_counts().to_string()]
    txt = "\n".join(lines); print(txt)
    (ROOT / "outputs" / "results.txt").write_text(txt + "\n")
    cand.to_csv(ROOT / "outputs" / "candidates.csv", index=False)

    # FITS products with variance extension
    hdu = fits.HDUList([fits.PrimaryHDU(diff.astype("float32")), fits.ImageHDU(dvarr.astype("float32"), name="VAR")])
    hdu[0].header["COMMENT"] = "SIMULATED difference image - not DREAMS data"
    hdu.writeto(ROOT / "outputs" / "difference_sim.fits", overwrite=True)

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    for a, m, t in zip(ax, [new, ref, diff], ["New epoch (calibrated, sky-subtracted)", "Reference (median of 5)", "Difference with candidates"]):
        a.imshow(m, origin="lower", vmin=-50, vmax=400, cmap="gray"); a.set_title(t); a.axis("off")
    ok = cand[cand.flag == ""]; bad = cand[cand.flag != ""]
    ax[2].scatter(ok.x, ok.y, s=90, facecolors="none", edgecolors="lime", label="accepted")
    ax[2].scatter(bad.x, bad.y, s=90, facecolors="none", edgecolors="red", label="flagged")
    ax[2].scatter(tra["x"], tra["y"], marker="+", c="cyan", s=40, label="injected truth"); ax[2].legend(loc="upper right", fontsize=7)
    plt.tight_layout(); plt.savefig(ROOT / "docs" / "figures" / "pipeline.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(np.arange(len(comp)) - 0.2, [c[2] / max(c[1], 1) for c in comp], 0.4, label="variance-aware + flags")
    ax.bar(np.arange(len(comp)) + 0.2, [c[3] / max(c[1], 1) for c in comp], 0.4, label="naive")
    ax.set_xticks(range(len(comp))); ax.set_xticklabels([c[0] for c in comp]); ax.set_xlabel("injected magnitude"); ax.set_ylabel("completeness"); ax.legend()
    plt.tight_layout(); plt.savefig(ROOT / "docs" / "figures" / "completeness.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
