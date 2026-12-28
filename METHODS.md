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
