# DREAMS-style NIR transient pipeline prototype: uncertainty-aware reduction and differencing (simulated)

> **All images are SIMULATED.** This is **not DREAMS data**, uses no DREAMS hardware parameters, is **not
> based on or affiliated with the DREAMS project**, and does not use the `mirar` pipeline. It is a small
> learning prototype built after reading the public description of the ANU RSAA project
> "Data reduction pipeline for transient astronomy" (adapting the open-source WINTER pipeline `mirar` to
> the DREAMS wide-field near-infrared survey telescope).

Author: Maheen Anwar (BSc Hons Astrophysics, MSc GIS, University of Karachi).
Related: [IAVAL demo](https://github.com/immahi78/IAVAL-DEMO/tree/main/iaval-demo), where the same idea
(carry measurement uncertainty and instrument state through to the decision) is applied to survey catalogues.

## Question
In a wide-field infrared transient pipeline, how much does it help to carry a **variance image** from
calibration through background subtraction, seeing matching and differencing, so that detection is a
per-pixel signal-to-noise cut rather than a fixed threshold in counts, and to reject instrument artefacts
with simple quality flags?

## What it does (`src/dreamsproto/`)
| Stage | Module | Detail |
|---|---|---|
| Simulate | `simulate.py` | Stars, sky gradient, read noise, dark current with hot pixels, flat field (vignetting and dust), different seeing and transparency per epoch, cosmic-ray-like hits, injected transients (m = 15.5 to 21.5) |
| Calibrate | `calibrate.py` | Master dark/flat, `(raw - dark) / flat`, variance image (Poisson + read noise + master-dark error, divided by flat^2), hot-pixel mask |
| Background | `background.py` | Mesh median background, bilinear upsampling |
| Difference | `difference.py` | Blur the sharper image to match seeing, fit flux scale, subtract, propagate variance |
| Detect | `detect.py` | Matched filter using the variance map: SNR and flux per pixel |
| Candidates | `transients.py` | Peaks above 5 sigma with sharpness (cosmic-ray test), hot-pixel and bright-star features; hard rejects and a soft caution |

## Results (simulation, one seed; `outputs/results.txt`)
384 x 384 pixel frame, 450 stars, 40 injected transients, 14 cosmic-ray hits, 120 hot pixels. New epoch has
worse seeing (3.3 vs 2.6 px) and 0.92 transparency (recovered scale 0.920).

| Method | Injected transients found (of 40) | False candidates |
|---|---|---|
| Naive: global sigma threshold on the difference in counts, no flags | 35 | 224 |
| Variance-aware SNR, all candidates | 40 | 12 (all cosmic-ray hits) |
| Variance-aware SNR + sharpness and hot-pixel flags | 39 | 0 |

The naive method finds only 2 of the 7 faintest transients (m = 20.5 to 21.5), against 7 of 7 for the variance-aware method. One transient is lost to the hot-pixel flag.

![pipeline](docs/figures/pipeline.png)

## Run
```bash
pip install -r requirements.txt
python scripts/run_demo.py        # writes outputs/ and docs/figures/
python -m pytest -q tests
```
Outputs: `outputs/candidates.csv`, `outputs/difference_sim.fits` (difference image plus `VAR` extension),
`outputs/results.txt`.

## Limitations (please read)
- Simulated, idealised data: Gaussian PSFs, white noise, perfectly registered images (no astrometric solution or resampling), a single filter and a single new epoch.
- Differencing is simple Gaussian seeing-matching, not an optimal method such as ZOGY or kernel-fitting (e.g. HOTPANTS-style). Variance propagation after blurring is an independent-pixel approximation, so correlated noise is ignored.
- Hot pixels are known from the dark; real detectors have more artefact types (persistence, cross-talk, satellite trails).
- The naive baseline is deliberately simple; a tuned conventional pipeline would do better than it.
- Not tested on real data and not compatible with `mirar`.

## Next steps
1. Port the stages as `mirar` processors and run on public WINTER or similar near-infrared data.
2. Real-bogus classifier trained on injected and real candidates, with calibrated probabilities.
3. Proper image subtraction (ZOGY or kernel-matched) with correlated-noise propagation.
4. Astrometric and photometric calibration against 2MASS or similar, and light-curve extraction.

## Licence
MIT
