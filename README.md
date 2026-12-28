# fit

A CPU-only JPEG compression experiment from Subscale. Fit-1 selects the resize factor for a grayscale numeric document under a hard file-size cap. A conventional JPEG encoder searches for a quality setting and checks the output bytes. OCR is only used to produce training labels and measure results.

## Fit-1 fast model

The exported model is 21,686 bytes including normalization, with 4,119 learned parameters. The runtime uses Pillow and NumPy. Model size excludes dependencies and working memory.

| Method | First test, 1,200 images | Replication, 3,600 new images | Median CPU time |
| --- | ---: | ---: | ---: |
| Fixed resolution | 81.61% | 82.69% | 1.58 ms |
| Pilot rule | 82.53% | 83.68% | 2.32 ms |
| Best validation rule | 83.24% | 84.31% | 7.71 ms |
| Fit-1 fast | 83.65% | 84.17% | 2.89 ms |

Each percentage measures exact recovery of six-digit strings by Tesseract. The fast model matched the strongest rule closely and used about 37% of its median processing time. The initial lead did not replicate. On the larger test the paired difference was −0.14 percentage points (95% bootstrap interval −0.41 to +0.12). Against the cheaper pilot rule the model gained 0.49 points at an extra 0.56 ms. The exported encoder met all 4,800 byte limits.

[Validation](selection.txt) · [Initial test](results.txt) · [Replication](replication.txt) · [CPU timing](speed.txt) · [Size audit](audit.txt)

## Run

Use Python 3.12 and install NumPy and Pillow for inference. The input should be an 8-bit grayscale image. The CLI creates a new output file and will refuse to overwrite an existing one.

```sh
python -m pip install numpy Pillow
python core.py example.png 3500 output.jpg
```

Use the model in memory to avoid repeated startup costs.

```python
from PIL import Image
from core import compress, load

model = load("fit1.npz")
data = compress(Image.open("example.png"), 3500, model)
assert len(data) <= 3500
```

This research encoder can resize the image and discard metadata. It was trained on 512 × 224 numeric grids. It has no guarantee of readability or accuracy outside the experiment. Keep your originals.

## Reproduce on Linux

Install Python dependencies and DejaVu, Liberation (original) and Open Sans fonts. Check the font paths in generate.py. The reference environment used Python 3.12.16 and Tesseract 5.5.0 with English trained data. Font, JPEG and OCR versions can change the results.

```sh
python -m pip install -r requirements.txt
python -m unittest test_fit
sh reproduce.sh
```

The default script regenerates image features, retrains and evaluates using the saved OCR labels. To also regenerate labels install libtesseract.so.5 with English data and use `REGENERATE=1 sh reproduce.sh`. Retraining replaces the weights and result CSV. Use a clean checkout. See [the protocol](METHODS.md) for the splits, scoring, confidence intervals, timing and limitations.
