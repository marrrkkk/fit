# Fit handoff for the next release

**Goal — one CPU-only Fit mode should produce better JPEGs in less time than the strongest deterministic alternatives across photos, screenshots and documents.** Keep deployed learned data below 100,000 bytes, inference offline and training feasible without paid compute.

**Status — open.** [Fit 0.5.0](https://github.com/marrrkkk/fit/tree/6590dbe9a911437c8218ca91a724ca03c904d62d) won on a small screenshot test. Neither mixed-image evaluation showed a win on both measures against every control. Start by finding why the simpler lookup table sometimes wins. Preserve it as a competitor throughout development.

## 1. What would count as a win?

Use this proposed decision rule for the next experiment. Write it down with the split and the candidate before scoring.

1. **Pick one shipping mode.** Freeze its weights, settings, code, comparison methods, metrics and evaluation manifest. A learned router is fair if it only uses information available at inference and its time and size count. Never combine Smart's quality with Swift's latency.
2. **Beat both targets on the same inputs and byte caps.** Mean RGB block SSIM must exceed the highest mean SSIM of any tested non-neural policy. Median CPU encode time must be below the lowest median of any such policy. Different controls can set those two targets. Include native first, rate, pilot, lookup and lookup-swift, plus any stronger rule developed along the way. Track Fit 0.5 Smart and Swift separately as release baselines.
3. **Check generality.** Report the pooled result and repeat the comparison for photos, screenshots and documents separately. A pooled win only supports a claim about that mix. Claim success across all three categories only if each passes. Show results by budget, PSNR, p95 time and worst losses too. Use OCR or human review to assess readability before making text-quality claims.
4. **Check reliability.** Use paired source-group bootstrap intervals for both margins. Within each resample recompute the best control for each metric. For quality use Fit minus best control. For time use fastest control minus Fit. Require both 95% lower bounds above zero and confirm the direction in a separate randomized timing run before calling the win repeatable. Otherwise report the measured tradeoff or uncertainty. The existing summary estimates differences in **means**, including mean time. Extend it to estimate the median-time margin before applying this rule.
5. **Keep every case accountable.** Require a decodable JPEG within the exact cap on every feasible benchmark case. Record every failure. Do not remove difficult cases or average only successful outputs. For genuinely impossible requests return an explicit error. Preserve source files. Count every deployed weight, normalization value and learned fallback table together. Report package size, dependencies and runtime memory separately.

Here “deterministic” means non-neural rules, including tables tuned on training data. Fit itself is repeatable. Compare implementations under the same CPU, threads, codec, quality floor and timing boundary. Give the matched lookup control the same features, candidate options, resizing, search improvements and safeguards. Include their costs in both timings. An exhaustive search using reference-image scores is useful for diagnosing missed opportunities. Keep it separate from practical deployment comparisons.

## 2. Evidence to preserve

Each cell shows mean RGB block SSIM / median milliseconds. Compare methods within a column. These three runs used different sources and successive versions of the search. All are now regression sets.

| Method | [35 mixed images](results/unseen.txt) | [28 mixed images](results/followup.txt) | [15 screenshots](results/terminal.txt) |
| --- | ---: | ---: | ---: |
| Native first | 0.89827 / 7.38 | 0.90264 / 9.70 | 0.93942 / 8.03 |
| Rate | 0.90898 / 9.69 | 0.91258 / 12.10 | 0.93816 / 12.04 |
| Pilot | 0.90440 / 12.14 | 0.90805 / 15.27 | 0.93785 / 14.10 |
| Lookup | 0.92224 / 6.74 | 0.92227 / 11.22 | 0.94622 / 8.82 |
| Lookup-swift | — | 0.92184 / 9.95 | 0.94578 / 9.10 |
| Fit Smart | 0.92367 / 8.43 | 0.91675 / 11.17 | 0.95179 / 8.40 |
| Fit Swift | — | 0.91660 / 10.26 | 0.95140 / 7.59 |

- On the first set, Smart led lookup by 0.00143 SSIM but took 1.69 ms longer at the median. On the second, lookup led Smart by 0.00552 SSIM and native first was fastest. On the third, Swift beat all measured controls on both point estimates. The third run covered only 11 repository groups.
- The first two runs predate the dark-background safeguard. On a weather terminal at 0.25 bits per pixel, the fix raised Smart from 0.31648 to 0.88866 on retest. On the third set, only one image triggered it and the mean effect over 60 cases was −0.00027. Keep both outcomes in the [regression record](results/dark.txt).
- All runs used four budgets, a 1,250-byte minimum and images limited to 960 pixels on the long side. Timing starts with decoded RGB and loaded weights and ends with checked JPEG bytes. It excludes input decoding, model loading, disk I/O and scoring. These measurements cannot establish performance on full-resolution phone photos.

## 3. Start here from a fresh clone

Use Python 3.12 and a POSIX shell. Skip the first two lines in an existing checkout.

```sh
git clone https://github.com/marrrkkk/fit.git
cd fit
git status --short
git rev-parse HEAD
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests
tmp=$(mktemp -d)
python -m fit experiments/digits/example.png "$tmp/out.jpg" --max 3500 --mode swift
wc -c "$tmp/out.jpg" models/*.npz
for run in unseen followup terminal
do
    python scripts/holdout_summary.py --"$run" > "$tmp/$run.txt"
    diff -u "results/$run.txt" "$tmp/$run.txt"
done
```

Expect 11 tests at 0.5.0, an output of at most 3,500 bytes, 88,068 bytes of weights and matching summaries. These commands check saved results without downloading third-party inputs. Install with `python -m pip install .` to use `fit` and `fit-ui`. Smart is the default in the CLI, browser and Python API. Swift starts more conservatively and can stop earlier. See the [README](README.md) for batch use and transparency handling.

## 4. First engineering experiment

**Find out where the networks earn their cost.** Start on existing inputs. Keep the 0.5 checkout intact and use a separate branch or worktree for changes.

1. **Build one current comparison.** Extend [unseen.py](scripts/unseen.py) to run Smart, Swift and every control on all three regression sets with the current safeguard enabled. Write new files. The original first run omits both Swift variants, and the original summaries expect fixed method lists. Preserve the historical CSVs and validate complete, unique image × cap × method rows.
2. **Separate ranking from quality prediction.** Cross neural and lookup rankings with neural and lookup starting qualities in a two-by-two experiment. Hold JPEG options and stopping thresholds fixed. Record chosen scale, subsampling, optimized coding, first-attempt bytes, retries and final utilization. In a separate profiling pass time probes, features, inference, resizing and JPEG encoding. Identify the largest losses by source and budget.
3. **Improve the measured bottleneck.** If retries dominate, train a starting-quality predictor that penalizes overshoots and wasted bytes. If ranking dominates, inspect the loss against the best feasible candidate, especially low-budget colored text, dark terminals and scanned pages. If probes dominate, try fewer strips and retrain with the changed features. Test one change at a time. Compare a lookup-only path and count all parameters if combining approaches.
4. **Evaluate once on fresh sources.** Reserve new photo collections, applications and document families before training or tuning. Split before cropping, group related pages, reject duplicate blobs and review near-duplicates. Include light and dark UIs, fine colored text and scanned forms. Keep a separate full-resolution track. Freeze source IDs, group weights, budgets and hashes. No previously scored set qualifies as fresh, including the manifest named unseen.
5. **Measure and publish.** Retain 0.25, 0.5, 1 and 2 bits per pixel for continuity. Warm up each method, randomize order, take at least three timed repetitions per case and use per-case medians. Record CPU, library versions and thread limits. Publish manifests, raw paired rows, analysis, weights, tests, reproducible commands and a decision against section 1. If a result informs another change, move that set to development and reserve new sources for the next claim.

## 5. Rebuild and navigate

- [Inference](src/fit/model.py) implements strip features, predictions, candidate selection, byte search and the dark-background rule. [Codec](src/fit/codec.py) contains the original ten choices. Smart and Swift add two optimized native-resolution choices. The [API](src/fit/__init__.py), [CLI](src/fit/__main__.py) and [local UI](src/fit/ui.py) share the controller.
- [Deployed weights](models/) contain a 52,458-byte ranker and a 35,610-byte starting-quality ensemble. There are 11,931 additional bytes available under the strict limit. [Archived weights](archive/v04/) serve only the historical comparison.
- [Training](scripts/retrain.py) uses 146 inputs, including 68 screenshots, with three views and four budgets each. [Expansion](scripts/expand.py) adds the former holdout and 34 additional screenshots. The old standalone train.py and train_speed.py overwrite the current weights with historical models.
- [Protocol](docs/benchmark.md), [summary code](scripts/holdout_summary.py), [metric](scripts/metric.cpp) and [results](results/) document scoring and frozen runs. The [0.5 handoff snapshot](https://github.com/marrrkkk/fit/blob/6590dbe9a911437c8218ca91a724ca03c904d62d/HANDOFF.md) preserves earlier release notes.

Run `sh scripts/reproduce.sh` only in a disposable checkout with the pinned requirements, g++ and access to the manifest inputs. It overwrites weights and results. Set `REGENERATE=1` to regenerate the original labels as well. The matched lookup needs the generated `.cache/training.npz`. The historical first two runs disable the safeguard. After rebuilding, `python scripts/unseen.py --regression` and `python scripts/unseen.py --followup --regression` enable it and write separate CSVs.

Git excludes original third-party assets. The [loader](scripts/data.py) checks Git blob hashes. If raw downloads are unavailable, fetch the original bytes from each recorded repository, ref and path using an authorized GitHub connector. Save each under its manifest ID without an extension in a local directory and set `FIT_INPUTS` to that directory. Verify every hash. Keep originals and caches out of Git.

## 6. Prompt for the next coding agent

> Continue Subscale Fit from this checkout. Read HANDOFF.md and docs/benchmark.md. Run the section 3 checks, then implement the matched comparison and two-by-two experiment in section 4. Optimize one shipping mode to exceed the best deterministic quality and beat the fastest deterministic median on the same fresh workload. Keep CPU-only offline inference, zero paid compute, learned data below 100,000 bytes and strict byte caps. Preserve negative results and report exactly which section 1 criteria passed. Follow the user's current publishing instructions.
