# fit

Fit is a CPU-only JPEG controller from Subscale. It predicts which resolution and chroma settings to use, then checks the encoded bytes against a hard limit. The output is an ordinary JPEG. The two trained weight files total **83,044 bytes**. NumPy, Pillow and runtime buffers are separate.

## Try it

From the repository root with Python 3.12, install NumPy and Pillow. Use a new output filename.

```sh
python -m pip install numpy Pillow
PYTHONPATH=src python -m fit input.jpg output.jpg --bytes 150000
```

In PowerShell, set `$env:PYTHONPATH = "src"` before running `python -m fit input.jpg output.jpg --bytes 150000`.

The default guided mode uses both networks. `--mode fast` can stop early when close to the target. `--mode binary` uses only the 51,658-byte configuration model. All modes can resize and strip metadata. Flatten transparent images first. Keep originals. PDFs must be rendered to page images before using Fit.

## CPU benchmark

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
