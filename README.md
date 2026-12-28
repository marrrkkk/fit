# fit

Fit is a CPU-only JPEG controller from Subscale. It predicts which resolution and chroma settings to use, then checks the encoded bytes against a hard limit. The output is an ordinary JPEG. The two trained weight files total **88,068 bytes**. NumPy, Pillow and runtime buffers are separate.

## Install and compress

Use Python 3.10+ (tested on 3.12). From a clone run `python -m pip install .` or install directly from GitHub.

```sh
python -m pip install --upgrade "git+https://github.com/marrrkkk/fit.git"
fit-ui
```

Drop a still image into the local browser window, set a limit, click **Compress image**, compare **Original** and **JPEG**, then **Save JPEG**. The server listens only on this computer. Stop it with Ctrl+C. Preview accepts files up to 32 MiB and 32 megapixels. Format support depends on Pillow. Use images at least 32 pixels in each dimension.

### Command line

```sh
fit photo.jpg --max 500KB
fit photos/ compressed/ --max 500KB --background white
fit screenshot.png small.jpg --max 1MiB --min-quality 10
```

The folder command processes the top level only and appends .jpg to each filename to avoid collisions. The size limit applies per image. Failures are reported individually with a nonzero exit status. The single-photo command writes `photo-fit.jpg`. Fit refuses overwrites. KB and MB are decimal. KiB and MiB are binary. Exact limits such as `--bytes 150000` still work. For a transparent image, explicitly pass `--background white` or `--background black`. Fit can resize, strip metadata and change colors. Keep originals. Render PDF pages before encoding.

The wheel includes both models. Smart is the default for the CLI, browser and Python API. It can use optimized JPEG Huffman coding on flat graphics at tight limits. Swift uses the same networks with a more conservative initial quality estimate and earlier stopping. Select it with `--mode swift`. To reproduce the old Python search explicitly select guided. Earlier modes use the new weights unless you supply `--models archive/v04` in a clone. Balanced samples fewer rows for pixel statistics and can accept a feasible JPEG within 1% of the cap early. Fast allows 3.5% early stopping. Binary uses only the 52,458-byte scale model. A quality floor between 1 and 95 rejects encodes below the requested JPEG setting, potentially shrinking dimensions further or returning an error. It cannot guarantee readability.

```python
from fit import Encoder
from PIL import Image, ImageOps

encoder = Encoder("smart", min_quality=10)
with Image.open("photo.jpg") as source:
    jpeg = encoder.encode(ImageOps.exif_transpose(source).convert("RGB"), 500_000)
assert len(jpeg) <= 500_000
```

## Fit 0.5 results on unseen images

We retrained both networks from scratch on 146 real images and pages, including 68 screenshots. The three evaluations below used separate repositories and four byte budgets per image. Each measured output fit. Timings cover in-memory CPU encoding. SSIM measures decoded pixel similarity and does not establish readability.

### Final screenshot test

15 new screenshots from 11 repositories, 60 cases. Smart had the highest mean block SSIM. Swift had the lowest median latency and exceeded every tested non-neural policy on mean SSIM. Against the lookup table with the same speed settings, Swift took 17% less median time. This small test includes related app themes and terminal views.

| Policy | RGB block SSIM ↑ | PSNR dB ↑ | Median ms ↓ | p95 ms ↓ |
| --- | ---: | ---: | ---: | ---: |
| Native first | 0.93942 | 31.41 | 8.03 | 18.93 |
| Rate | 0.93816 | 32.65 | 12.04 | 27.09 |
| Pilot | 0.93785 | 32.78 | 14.10 | 25.97 |
| Lookup | 0.94622 | 32.92 | 8.82 | 21.26 |
| Lookup with Swift settings | 0.94578 | 32.82 | 9.10 | 22.34 |
| Fit 0.4 adaptive | 0.94455 | 32.87 | 10.49 | 25.81 |
| Fit 0.5 smart | **0.95179** | **33.16** | 8.40 | 16.73 |
| Fit 0.5 swift | 0.95140 | 33.07 | **7.59** | **15.30** |

### Earlier mixed-source tests in this release

| Policy | First 35 images, SSIM / median ms | Next 28 images, SSIM / median ms |
| --- | ---: | ---: |
| Native first | 0.89827 / 7.38 | 0.90264 / 9.70 |
| Rate | 0.90898 / 9.69 | 0.91258 / 12.10 |
| Pilot | 0.90440 / 12.14 | 0.90805 / 15.27 |
| Lookup | 0.92224 / 6.74 | 0.92227 / 11.22 |
| Lookup with Swift settings | — | 0.92184 / 9.95 |
| Fit 0.4 adaptive | 0.91002 / 11.00 | 0.91534 / 14.51 |
| Fit 0.5 smart | 0.92367 / 8.43 | 0.91675 / 11.17 |
| Fit 0.5 swift | — | 0.91660 / 10.26 |

Smart beat pilot, rate and 0.4 on both metrics on both sets. The stronger lookup was faster on the first set and had higher SSIM on the second. These are the original measurements before the dark-background fix. On the second set we found a severe failure on a weather terminal. After the fix the worst case rose from 0.31648 to 0.88866. This retest is a regression check. On the final set one screenshot triggered the fix, with a mean change across all 60 cases of −0.00027. The screenshot win does not establish that the fix itself generalizes.

See the [protocol](docs/benchmark.md), [initial results](results/unseen.txt), [follow-up](results/followup.txt), [final screenshots](results/terminal.txt) and [dark-background checks](results/dark.txt). The earlier sections below describe previous releases.

## Fit 0.4.0 regression results

All 148 adaptive JPEGs met their limits on 37 photos, screenshots and document images at four budgets each. Times measure encoding on CPU, excluding file loading and browser interaction.

| Policy | RGB block SSIM ↑ | PSNR dB ↑ | Median ms ↓ | p95 ms ↓ |
| --- | ---: | ---: | ---: | ---: |
| Native first | 0.90623 | 34.02 | 8.04 | 21.33 |
| Rate | 0.91591 | 34.86 | 11.67 | 26.48 |
| Pilot | 0.91968 | 35.06 | 14.07 | 29.32 |
| Fit balanced | 0.92269 | 35.36 | 10.66 | 22.10 |
| Fit adaptive | 0.92524 | 35.42 | 11.98 | 37.58 |

Adaptive averaged higher quality and took 15% less median time than pilot, the highest-quality deterministic policy tested. Pilot retained higher screenshot SSIM (0.93455 vs 0.93156) and lower p95 time. Choose balanced for lower latency. These images informed tuning. The grouped 95% interval for the average SSIM difference against pilot spans zero (−0.00013 to +0.01624). A fresh evaluation is needed to establish generalization.

See [per-case results](results/adaptive.csv) and [group comparisons](results/adaptive.txt). Follow the [holdout protocol](docs/benchmark.md#additional-holdout) with `--adaptive` on both holdout scripts to reproduce this comparison.

## 0.3.0 comparison on 37 additional images

| Policy | RGB block SSIM ↑ | PSNR dB ↑ | Median ms ↓ | p95 ms ↓ |
| --- | ---: | ---: | ---: | ---: |
| Native first | 0.90623 | 34.02 | 7.06 | 20.86 |
| Rate | 0.91591 | 34.86 | 10.51 | 24.47 |
| Pilot | 0.91968 | 35.06 | 13.38 | 26.74 |
| Balanced | 0.92269 | 35.36 | 10.48 | 23.46 |
| Guided | 0.92287 | 35.28 | 11.40 | 29.33 |

Balanced saved 22% median time against pilot, the highest-SSIM deterministic rule tested here. Its mean SSIM gain of 0.0030 was uncertain (95% grouped bootstrap −0.0063 to +0.0149). Photos improved on both metrics against pilot. Screenshots lost quality, and native-first was fastest. All 148 balanced cases fit. See [measurements](results/holdout.txt) and [protocol](docs/benchmark.md#additional-holdout). This run used different sources and hardware conditions from the earlier test below.

## Earlier CPU benchmark

We trained on 75 real source images and pages plus crops. The 47 held-out inputs comprised 24 Kodak photos, 13 software screenshots or previews and 10 document images. Each ran at four byte budgets. All 188 guided outputs met the requested limits.

| Guided search policy | RGB block SSIM ↑ | PSNR (dB) ↑ | Median ms ↓ | p95 ms ↓ |
| --- | ---: | ---: | ---: | ---: |
| Native resolution first | 0.90026 | 32.309 | **4.62** | **11.47** |
| Rate lookup | 0.90865 | 32.883 | 7.05 | 15.50 |
| Pilot lookup | 0.90926 | **32.991** | 8.29 | 17.18 |
| Fit | **0.91025** | 32.932 | 8.18 | 17.58 |

Fit led the best deterministic SSIM policy by about 0.001 on this sample. The 95% source bootstrap interval for the difference was +0.00016 to +0.00197. The difference is small. The pilot had slightly better PSNR and lower p95 latency than Fit. Native-first was fastest. The offline ten-candidate SSIM oracle reached 0.91153.

| Held-out group | Fit SSIM | Pilot SSIM | Fit median ms | Pilot median ms |
| --- | ---: | ---: | ---: | ---: |
| Photos | 0.86855 | 0.86646 | 7.73 | 7.36 |
| Screenshots | 0.94529 | 0.94558 | 8.32 | 10.03 |
| Documents | 0.96476 | 0.96477 | 9.51 | 11.44 |

In a repeat with six timed encodes per method in alternating order, Fit took 7.976 ms versus 8.000 ms for the pilot and was faster in 119 of 188 cases. Treat this as close to a timing tie on this machine.

Only photos showed a clear SSIM improvement. No category demonstrated a clear win on both metrics. This is a small test of machine similarity and in-memory compression. Human preference and document OCR were not evaluated here.

## Repository

- [Inference and CLI](src/fit) with [models](models)
- [Pinned public inputs and training labels](data) with source hashes, excluding original third-party images
- [Benchmark protocol and reproduction](docs/benchmark.md) with [training and measurement scripts](scripts)
- [Summary](results/summary.txt) and [per-case metrics](results/guided.csv)
- [Tests](tests) and [earlier numeric OCR experiments](experiments/digits)

Run `PYTHONPATH=src python -m unittest discover -s tests` for local tests. Run `sh scripts/reproduce.sh` from a clean checkout to retrain 0.5 and rerun both evaluations. See the protocol for dependencies. License for project code is MIT.
