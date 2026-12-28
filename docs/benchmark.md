# Real-image protocol

## Scope and data

The encoder writes ordinary lossy JPEG files. It can change dimensions and chroma subsampling. It strips metadata. It does not rewrite PDF containers. Evaluation uses RGB pixels after decoding and resizing to the original dimensions with Lanczos.

The [manifest](../data/sources.json) lists public source repositories, pinned references, Git blob hashes, zero-based page numbers and splits. The loader checks Git blob hashes. The original assets remain with their publishers under their own terms. They are not included or relicensed. Documents include rendered pages of papers, books, tables, forms and document images. Screenshot assets include app previews and composites. Photographs cover common image-processing examples for training and all 24 Kodak images for testing. The corpus is small and intentionally heterogeneous.

Each source is converted to RGB and limited to 960 pixels on the long side without upscaling, after rendering PDF pages at 1,050 pixels. Training adds two opposite 66% crops. The 75 original training images yield 225 views and 900 byte-constrained examples. Testing uses only 47 original views, one per image or page, at 0.25, 0.5, 1 and 2 bits per pixel with a minimum limit of 1,250 bytes. Training, validation and testing group screenshots by app and documents by source. Validation is a subset of training sources. Selection uses validation mean SSIM and the final model refits on all training examples. Test images do not contribute weights or thresholds.

## Measurements

Use the mean of local SSIM scores across RGB channels on non-overlapping 8×8 blocks with population moments, area-weighting partial blocks, C1=6.5025 and C2=58.5225. This is a block variant, not Gaussian-window SSIM. Secondary quality is mean per-image RGB PSNR in dB. Neither measures human preference, OCR accuracy or semantic retention. Each row of the label files contains image key, view, bits per pixel, cap and candidate tuples [quality, byte count, SSIM, PSNR]. Infeasible candidates have quality 0 and SSIM −1.

All policies share Pillow JPEG at qualities 1–95, 4:2:0 or 4:4:4, and 100%, 83%, 67%, 50% or 36% of each dimension. Every success is byte checked. The exhaustive reference picks the highest actual SSIM of ten candidates after a binary quality search per candidate. That reference bounds this grid, not all JPEG encodes. It is offline and has no reported latency. The network cannot beat this reference on the same candidates.

The binary run compares five deterministic policies. Native first tries full resolution at 4:2:0, dropping resolution on failure. Fixed uses a training-derived fallback order. Rate selects the order by bits per pixel. Pilot uses the size of a full quality-42 probe and a training-derived 12-bin lookup table. Tradeoff examines all ten scales and chroma combinations using a grid-tuned log-quality and resolution score. The strongest rule is the best measured rule for the stated metric, not a universal optimum.

The fast run adds guided interpolation with an early return at 96.5% budget utilization. Rate-fast uses training medians for initial quality and the same interpolation. The supplementary guided run keeps searching until the quality bracket closes or falls back to binary search after eight attempts. It uses identical search logic for the model, rate, native and pilot policies. We added this control after inspecting the first comparison. The three runs reuse one test set and are not independent replications.

Fit uses four sampled strips and JPEG probes, along with edge, color and brightness statistics. Four two-hidden-layer MLPs estimate relative candidate scores. Three more predict quality starting points. They share no test metadata. Some training runs reached the epoch cap. The model files include normalization and biases. The size limit applies to deployed weights. Runtime dependencies, images, encoder buffers and benchmark files are separate.

Timings start with a decoded RGB image in memory and end with JPEG bytes. They include probes, features, inference, resizing, retries and encoding. Model loading, input decoding, disk I/O and scoring are excluded. The shared AMD EPYC 9V74 CPU ran one warm-up and three measured repetitions per case in shuffled order. Aggregate medians and p95 use per-case medians. Background load can change results. Compare rows within the same run. Earlier binary timings overlapped some supporting computations. Group bootstrap intervals use 5,000 resamples of 38 groups, grouping pages by file and screenshots by app. These descriptive intervals do not account for multiple comparisons or training variability.

## Reproduction

Use Python 3.12, a C++ compiler and the pinned requirements from the project root. Run `sh scripts/reproduce.sh` to fetch verified inputs, rebuild weights from measured labels and rerun comparisons. Set `REGENERATE=1` to also regenerate all labels. Use a clean copy because this writes weights and results. To use a local cache set `FIT_INPUTS` to a directory with the original files named by manifest ID without extensions. Different JPEG, rasterizer and font versions may change the scores. To summarize the published CSV files without downloading images, run `python scripts/summary.py`.

After observing a close timing difference between Fit and the pilot, we repeated these two policies in shuffled case order, with one warm-up and six timed repetitions alternating which method went first. The script checks output lengths against the guided comparison. This estimates measurement repeatability on the same machine, not generalization across hardware.

## Additional holdout

The [manifest](../data/holdout.json) records 37 additional inputs, grouped into 26 units for 5,000 paired bootstrap resamples. These include 17 photos, 11 software screenshots or previews, and nine document images or rendered pages. Related screenshots share a group, pages share a document, and the two dog photos are grouped. Sources were checked for exact blob overlap against the original manifest. Content variants could remain. Most document pages come from a single manual.

The unchanged networks were used with four strips as before. Balanced computes pixel statistics on every fourth row of each strip. It keeps the four JPEG probes and can exit when a feasible output reaches 99% of the budget. Pilot, rate and native-first use the same 99% stopping policy. Guided uses its original bracket search. Each method runs once for warmup and three times in random order per case. We checked size and byte equality across repetitions. Times exclude file I/O, input decoding and model loading. Use the same machine for timing comparisons.

The mean SSIM difference against pilot on photos was +0.01354, on screenshots −0.01148 and on documents +0.00085. One terminal screenshot (screen_newB0_1, 0.5 bpp) fell to 0.460 SSIM at JPEG quality 5. After inspecting results we added an optional minimum JPEG quality. Setting it to 10 on this one case gave 0.788 SSIM, but PSNR declined from 19.66 to 19.43 dB. This diagnostic was excluded from the table. The floor defaults to 1. All results predate the optional floor, with the same default behavior.

Use the project requirements and build the metric as in scripts/reproduce.sh. Then run from the root with network access or FIT_INPUTS configured for the additional manifest.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1
mkdir -p .cache
g++ -O3 -fPIC -shared scripts/metric.cpp -o .cache/metric.so
python scripts/holdout.py
python scripts/holdout_summary.py > results/holdout.txt
```

The summary can also run against the committed CSV with just NumPy. The profile in results/profile.txt used the original inputs. To repeat it after preparing the original images run `PYTHONPATH=src python scripts/profile_fit.py`.
