# Fit research and engineering handoff

**Start here if all you have is this repository.** This is Subscale's CPU-only JPEG compression project. The [reference commit](https://github.com/marrrkkk/fit/commit/881a7edeb71e2c30b3aa482a7f27320fb723866d) contains the tested RGB implementation, weights and measurements. No prior chat, private dataset, API key, GPU or external model service is needed.

## Update for 0.5.0

Use Smart by default or run `fit image.png --max 250KB --mode swift` for fewer encoding attempts. The two current weight files total 88,068 bytes. The 0.4 files in archive are for research only and excluded from the package. The CLI, local browser and Python API now default to Smart. The [protocol](docs/benchmark.md) describes training, frozen comparisons and controls. Run `sh scripts/reproduce.sh` in a fresh clone with the pinned dependencies and a C++ compiler. The old scripts/train.py and scripts/train_speed.py train historical weights and overwrite current files if run directly.

On the third evaluation Swift beat all tested deterministic policies on mean SSIM and median time. The new lookup baseline remained competitive on mixed data. Treat all three 0.5 sets as regression data from now on. Next validate on more near-black backgrounds, high-resolution sources and scanned forms. Report OCR or human judgments separately from RGB block SSIM.

## Update for 0.4.0

Run `fit-ui` for local preview or `fit images/ out/ --max 500KB` for a folder. Both default to adaptive. The weights are unchanged. Eight tests cover the package including batch output and the local HTTP endpoint.

The [first attempt](results/adaptive-first.txt) hurt other screens. The revised policy limits the automatic quality floor to native resolution and compares sampled RGB errors on selected sparse-color graphics. At 0.5 bpp on screen_newB0_1-0, SSIM rose from 0.4601 to 0.7881 versus balanced. See [regression results](results/adaptive.txt). Next use unseen applications, test the same safeguards on pilot and measure text readability and tail latency.

## Update for 0.3.0

Install with `python -m pip install .` and run `fit image.jpg --max 500KB --mode balanced`. The installed wheel bundles the same 83,044 bytes of weights. The original measurements below refer to the reference implementation. See [additional holdout](docs/benchmark.md#additional-holdout) for the new comparison and [the README](README.md) for usage. Six tests now run. The new loader defaults to installed weights or the source checkout, with an optional explicit override.

Balanced was faster than pilot and scored higher overall on the 37 additional inputs. The SSIM interval crosses zero. Treat both datasets as regression sets now. Next investigate color subsampling and very low JPEG quality in terminal screenshots. Keep the diagnostic quality floor opt-in until evaluated on new applications. Compare any floor against deterministic controls with the same floor. Retain the reference results and disclose changes to the sampling or search policy.

## 1. First ten minutes

Run from the repository root. Skip cloning if your coding environment already checked out the project. Commands assume a POSIX shell and Python 3.12.

```sh
git clone https://github.com/marrrkkk/fit.git
cd fit
git status --short
git rev-parse HEAD
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 Pillow==13.0.0
export PYTHONPATH=src
python -m unittest discover -s tests
tmp=$(mktemp -d)
python -m fit experiments/digits/example.png "$tmp/out.jpg" --bytes 3500
wc -c "$tmp/out.jpg" models/*.npz
python scripts/summary.py > "$tmp/summary.txt"
diff -u results/summary.txt "$tmp/summary.txt"
```

Verified from a clean export of the reference tree with installed dependencies. Four tests passed, the example gave a 3,480-byte JPEG, and the summary matched exactly. A different JPEG build may change the exact byte count. The output must stay within 3,500 bytes. The bundled example is a smoke test only. The summary reanalyzes saved measurements without rerunning the encoders.

PowerShell users can set `$env:PYTHONPATH = "src"` and use a fresh destination filename. The CLI refuses overwrites. Linux is the simplest environment for training and benchmarking.

## 2. Project constraints and behavior

- Keep training and deployment CPU-only, open source and feasible with zero paid compute. Preserve a fully offline inference path.
- Keep the sum of all weights and learned lookup data needed by a deployed mode **below 100,000 bytes**, including normalization. Measure serialized files. Report runtime dependencies, memory and package size separately. The archived digit weights do not ship with the RGB controller.
- Always verify actual encoded bytes. Return a clear failure if no feasible setting is found. Never return an oversized file or modify the source.
- The current product outputs a standard JPEG. It may resize, discard metadata and change color sampling. The CLI applies EXIF orientation, converts to RGB and rejects transparency and multiple frames. The Python API expects RGB with both dimensions at least 32. PDF inputs in the benchmark are rendered page images. Native PDF compression, alpha preservation, new codecs and OCR guarantees are outside the current implementation.

## 3. Find the right files

| Location | Purpose |
| --- | --- |
| [CLI](src/fit/__main__.py) and [API](src/fit/__init__.py) | Input checks, modes and output handling |
| [Model](src/fit/model.py) | Four 16-pixel image strips, four JPEG probes, pixel descriptors, NumPy inference, scale ranking and guided quality search |
| [Codec](src/fit/codec.py) | Shared Pillow encoder, Lanczos resizing, binary search and ten candidates |
| [Weights](models/) | fit.npz is 51,658 bytes. quality.npz adds 31,386. Combined 83,044 bytes. JSON files hold comparator parameters. |
| [Training](scripts/train.py) and [quality initialization](scripts/train_speed.py) | Four MLPs rank candidates. Three additional MLPs predict starting JPEG qualities. |
| [Source manifest](data/sources.json), [loader](scripts/data.py), [label generation](scripts/labels.py) | Public inputs, Git blob checks, crops and per-setting labels |
| [Baselines](scripts/baselines.py), [benchmark](scripts/benchmark.py), [guided](scripts/guided.py), [repeat timing](scripts/stability.py) | Comparator tuning, byte checks, timing and repeatability |
| [Metric](scripts/metric.cpp), [summary](scripts/summary.py), [results](results/) | Block SSIM and PSNR, paired analysis and saved CSVs |
| [Full protocol](docs/benchmark.md) and [tests](tests/) | Measurement details and regression coverage |
| [Digit experiments](experiments/digits/) | Earlier synthetic Tesseract experiments. Separate models, dependencies and objective. Do not mix those scores with RGB results. |

Default `--mode guided` ranks 100%, 83%, 67%, 50% and 36% scales at 4:2:0 or 4:4:4. It predicts an initial quality, brackets the byte limit and can fall back to binary search. `--mode fast` allows early return once a feasible encode uses at least 96.5% of the budget. `--mode binary` uses the smaller ranker alone with binary search. All use JPEG quality 1–95. A full-grid oracle scores each of the ten searched outputs against the source. It is a diagnostic ceiling over that candidate set.

## 4. Rebuild from GitHub alone

Use a disposable checkout or worktree. Reproduction rewrites tracked weights, baseline parameters and measurements. Save the reference commit before making changes. Keep separate result directories for new experiments.

```sh
python -m pip install -r requirements.txt
# Requires g++ and access to raw.githubusercontent.com for uncached inputs
sh scripts/reproduce.sh
# Alternatively regenerate all per-candidate labels too
REGENERATE=1 sh scripts/reproduce.sh
```

Run one of those two passes. Both download and prepare inputs, compile the evaluation metric, train both models, tune rules, run tests and regenerate measurements. The first reuses the repository's training and test labels. The second also re-encodes the full grid. Some earlier training fits reached their iteration limit. Record warnings, dependency versions, CPU and timing conditions. Exact retraining results may vary.

**Important dependency.** Git includes labels and published weights, but excludes original third-party assets and generated feature caches. Cached labels alone cannot retrain the ranker because it extracts features from images. If direct downloads are restricted, use an authorized GitHub file connector to fetch each manifest entry by repo, ref and path as base64. Decode the original bytes into a directory using the entry's ID as filename, without an extension. Set `FIT_INPUTS` to that directory before running the script. The loader verifies the recorded Git blob ID. If a file fails verification, remove the bad cache entry and retrieve the recorded version. Do not silently substitute a new source. Keep third-party originals out of commits. Verify redistribution rights before sharing any source assets.

To benchmark the shipped weights without retraining, use a scratch checkout and run the following after installing the requirements.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p .cache
g++ -O3 -fPIC -shared scripts/metric.cpp -o .cache/metric.so
python scripts/data.py
python scripts/benchmark.py
python scripts/benchmark.py --speed
python scripts/guided.py
python scripts/stability.py
python scripts/summary.py
```

## 5. Evidence to preserve

75 source images/pages plus two crops per source gave 225 training views and 900 constrained examples. The test has 47 images across 38 source groups, evaluated at 0.25, 0.5, 1 and 2 bits per pixel with a 1,250-byte floor. All 188 guided outputs met their caps. Inputs were limited to 960 pixels on the long side. No high-resolution throughput claim is justified.

| Guided comparison | RGB block SSIM | PSNR dB | Median ms | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Fit | 0.91025 | 32.932 | 8.184 | 17.579 |
| Pilot | 0.90926 | 32.991 | 8.293 | 17.178 |
| Rate | 0.90865 | 32.883 | 7.051 | 15.496 |
| Native first | 0.90026 | 32.309 | 4.619 | 11.473 |

- The best deterministic SSIM comparison is pilot. Fit's paired SSIM advantage was 0.00098, with a source bootstrap interval of 0.00016 to 0.00197. The oracle reached 0.91153. Pilot had slightly better PSNR and p95. Native first was fastest.
- Alternating-order repeat medians were 7.976 ms for Fit and 8.000 ms for pilot. Fit was faster on 119 of 188 cases. This tiny difference does not establish a durable speed advantage.
- Photos gained 0.00209 SSIM but took longer than pilot. Screenshots lost 0.00029 and documents lost 0.00001, with shorter medians. The latter groups have only nine and five independent source groups. No category clearly won both measures.
- Times cover decoded pixels to checked JPEG bytes on a shared AMD EPYC 9V74. Disk, source decoding, model startup and scoring are excluded. The metric is a uniform-channel 8×8 block SSIM variant. It cannot establish readability or human preference.
- Compare within each CSV. The same test images were reused for search refinements. Treat them as a regression set from now on. The current summary assumes fixed case counts and keys. Generalize those checks before adding a new test set, retaining checks for missing or duplicate cases.

## 6. Next experiment

1. **Freeze the comparison.** Keep the reference weights and measurements. Benchmark the shipped guided mode, pilot, rate and native first together. Record source group, cap, output size, chosen scale, subsampling, probes, quality attempts, retries and time spent on feature extraction, resizing and encoding. Confirm where time goes before optimizing.
2. **Reduce work.** Test fewer strip probes, a confidence-based bypass for obvious cases and better quality initialization separately. Retrain if the feature distribution changes. Give deterministic policies the same codec and search improvements. Keep an ablation that removes the learned decision.
3. **Measure screenshot and document losses.** Use per-case candidate labels to inspect missed choices by budget. Try a cheap text/edge or chroma feature. Check exact digit and word recovery on separately labeled documents as a secondary metric. Keep OCR outside production inference.
4. **Confirm independently.** Add new photo collections, screenshot apps and document sources. Include larger images. Split by source before crops and tuning. Freeze the comparison before viewing the new holdout. Repeat paired, randomized timings on the same idle CPU. Report quality, p50, p95, byte compliance, size, and uncertainty by group and overall.
5. **Ship the evidence.** Suggested decision rule for the next release is a positive paired quality difference and a repeatable latency reduction versus the strongest quality rule on the same workload. Also report tradeoffs against the fastest rule, individual categories and secondary metrics. Keep the current implementation available if the candidate regresses. Never select a favorable run or claim a win by changing the baseline.
6. Commit code, weights, tests, source manifests, reproducible commands, raw paired results and a short decision record. Update this handoff and README. Keep caches and private data out of Git.

## 7. Prompt for a new coding agent

> Continue Subscale Fit from this checkout. Read HANDOFF.md, README.md and docs/benchmark.md first. Verify the shipped weights and baseline results from the committed files. Preserve the current baseline and start with the profiling experiment in section 6. The goal is higher image quality and lower end-to-end CPU encoding latency than strong deterministic controls, with all deployed weights together below 100,000 bytes, zero paid compute and no oversized successful outputs. Use fresh source-separated evaluation for new performance claims. Run the tests, retain unfavorable results, document reproducible measurements and state whether the goal was actually met. Follow the user's current instructions for publishing changes.
