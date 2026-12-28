# Experimental protocol

The task is selecting one of five JPEG scales for exact digit-string recovery after compression to an upload limit. The encoder tries JPEG quality 1–95 via binary search at the chosen scale. If no tried quality fits, try a smaller scale. This search is shared across policies. It never returns an oversized result. It can fail if no setting fits. The oracle checks all five scales using true OCR scores, with the same binary search at each. It is an upper bound only for these candidates.

## Data

3,600 seeded 512 × 224 grayscale images. Each contains five rows of three six-digit numbers with randomized positions, ink, font size, noise and background. Odd IDs also receive simulated shading and a randomly chosen blur, possibly zero. IDs 0–1999 tune rule constants and train MLPs. IDs 2000–2399 select the primary baseline and model configuration. IDs 2400–2999 use the same eight training font faces, IDs 3000–3599 use four other faces. Test fonts can share a family with training fonts. The layout stays fixed. Each image receives one randomly selected byte cap. Budget slices contain different images.

The metric is the proportion of 15 reference strings found anywhere in Tesseract's concatenated digits after upscaling to original dimensions. Missing separators, wrong positions and incidental matches can affect it. Tesseract uses English data with digits only and page segmentation mode 6. OCR is used offline for labels and evaluation only. Results say nothing definitive about human preference or recovery of words, faces or natural images.

## Selection

All policies use the same JPEG settings. Rule constants are grid searched on the training split. The previous prototype's winning constants are also retained unchanged. Fixed chooses a global scale. Pilot uses an estimated character height and a quality-30 probe. Threshold looks for a minimum quality at a given height. Tradeoff maximizes a weighted sum of the log of capped text height and the log of capped quality, each with one added before the logarithm. Contrast additionally scales quality by estimated contrast. Multi-scale baselines examine five scale searches. These implementations do not represent every possible hand-designed method.

Fit-1 uses a single quality-30 probe and 41 pixel and budget descriptors. Three ReLU networks share normalization and average their five scores. Validation compares three widths and three targets (absolute recovery, negative regret and negative square root of regret). Regret is the loss relative to the best candidate on that image. No labels, font IDs or generator parameters are inference features.

The primary test is the mean paired difference against the validation-selected rule. Intervals resample whole images with replacement 10,000 times and use percentile bounds. Secondary comparisons and slices are descriptive, without multiplicity correction. Intervals do not account for retraining, changes of OCR engine or other datasets.

## Files

Each JSONL row stores ID, cap, generation metadata (font index, size, noise, background, ink), original recovery count and five triples (JPEG quality, bytes, hits). A zero triple means infeasible. The CSV records per-image choices. Timing uses a seeded 180-image subset, one warmup and three shuffled in-memory runs. Includes feature extraction, resizing, encoding and size checks. Excludes source decoding, model loading, disk, and OCR. The stand-alone network mean excludes feature extraction. Shared virtual CPU load affects timings.

## Independent confirmation

The initial 1,200-image test showed a 0.406 percentage point lead over the validation winner, but the paired interval included zero. We initiated one additional 3,600-image comparison after seeing that result. All models, rule constants, the primary comparison and byte caps stayed fixed. IDs 50000–51799 draw from the same eight training faces, while IDs 51800–53599 use the same four reserved faces as the initial test. The images are new, but this is a replication within the same synthetic generator. Only selected JPEGs are OCR-scored in this run. The replication is reported separately. Run `python replicate.py` then `python summarize.py` with Tesseract installed, or run the summary alone with the included replication CSV. This follow-up is independent of training and the first test. No other follow-up tests were used to pick a favorable result.

## Inspect variant

We developed this model after seeing the fast model's confirmation result. It reuses the 2,000 training and 400 validation images and evaluates a separate 2,400 images starting at ID 60000. The first 1,200 use familiar faces and the rest use reserved faces. The six rule configurations remain unchanged. All images have the same 90-digit layout. Two features use the expected number of digit components and an approximate count of enclosed spaces, so transfer to different layouts is especially uncertain.

Inspect obtains all five scale candidates, decodes each feasible JPEG and extracts two-tone mask statistics, connected components, changes to the source foreground, edge counts and pixel differences. It predicts scores one candidate at a time with shared weights. Selection compares two hidden layer configurations and three targets on validation. The selected model averages three 95 → 24 → 12 → 1 networks with common input normalization. The absolute target is OCR recovery divided by 15. At least one fit reached the 110-epoch cap. Scores can vary across dependency versions.

The primary comparison is still the tradeoff rule. The new test and 10,000 paired image bootstrap resamples are independent of the earlier trials. The intervals are conditional on this training run and synthetic task. The timing comparison uses 150 random images from this last test with one warmup and three timed repetitions per method in shuffled order. Each timed output is checked against the file size in the test CSV.

### Reproduction

After preparing the fast experiment, run these commands from the repository root. The first three use the cached training labels. The fresh trial requires Tesseract and the same fonts.

```sh
python inspect_fit.py
python train_inspect.py
python trial.py
python inspect_results.py
python compare.py
```

For an audit using the published artifacts, skip directly to the final two commands. The summary requires no OCR data installation. The timing check uses fonts but no OCR.
