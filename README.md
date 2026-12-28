# fit

Fit is a CPU-only JPEG controller from Subscale. It predicts which resolution and chroma settings to use, then checks the encoded bytes against a hard limit. The output is an ordinary JPEG. The two trained weight files total **83,044 bytes**. NumPy, Pillow and runtime buffers are separate.

## Install and compress

Use Python 3.10+ (tested on 3.12). From a clone run `python -m pip install .` or install directly from GitHub.

```sh
python -m pip install "git+https://github.com/marrrkkk/fit.git"
fit photo.jpg --max 500KB --mode balanced
fit screenshot.png small.jpg --max 1MiB --min-quality 10
```

The first command after installation writes `photo-fit.jpg`. Fit refuses overwrites. KB and MB are decimal. KiB and MiB are binary. Exact limits such as `--bytes 150000` still work. For a transparent image, explicitly pass `--background white` or `--background black`. Fit can resize, strip metadata and change colors. Keep originals. Render PDF pages before encoding.

The wheel includes both models. Guided remains the default. Balanced samples fewer rows for pixel statistics and can accept a feasible JPEG within 1% of the cap early. Fast allows 3.5% early stopping. Binary uses only the 51,658-byte scale model. A quality floor between 1 and 95 rejects encodes below the requested JPEG setting, potentially shrinking dimensions further or returning an error. It cannot guarantee readability.

```python
from fit import Encoder
from PIL import Image, ImageOps

encoder = Encoder("balanced", min_quality=10)
with Image.open("photo.jpg") as source:
    jpeg = encoder.encode(ImageOps.exif_transpose(source).convert("RGB"), 500_000)
assert len(jpeg) <= 500_000
```

## New comparison on 37 additional images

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

Run `PYTHONPATH=src python -m unittest discover -s tests` for local tests. Run `sh scripts/reproduce.sh` for a full training and benchmark pass with the cached compression labels. See the protocol for dependencies. License for project code is MIT.
