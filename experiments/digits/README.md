# fit

A CPU-only JPEG compression experiment from Subscale. Fit-1 selects the resize factor for a grayscale numeric document under a hard file-size cap. A conventional JPEG encoder searches for a quality setting and checks the output bytes. OCR is only used to produce training labels and measure results.

## Fit-1 Inspect

On 2,400 new synthetic images, Inspect recovered **30,552 of 36,000 six-digit strings**. The best of six deterministic rules recovered 30,360. The difference was +0.53 percentage points with a paired 95% bootstrap interval of +0.24 to +0.83. Inspect won on 290 images, tied on 1,888 and lost on 222. Every selected JPEG met its byte limit.

Inspect is a 37,046-byte ensemble with 7,851 parameters. It evaluates five compressed candidates using pixel statistics, connected components and estimated changes to character shapes. It includes features specific to this numeric layout. The test on reserved typefaces alone showed a smaller +0.37 point gain with an interval crossing zero. The benchmark measures machine readability on one synthetic layout. General-purpose image quality remains untested.

| Final test method | Recovery | Median CPU time |
| --- | ---: | ---: |
| Pilot rule | 84.16% | 2.59 ms |
| Strongest rule | 84.33% | 8.33 ms |
| Fit-1 fast | 84.38% | 3.17 ms |
| Fit-1 Inspect | 84.87% | 27.96 ms |

Inspect costs 3.36 times as much CPU wall time as the strongest rule in this implementation. Use it when a small increase in digit recovery warrants that cost. For speed, the fast model or pilot rule is preferable.

Use the inspection model with NumPy, Pillow and SciPy.

```python
from PIL import Image
from core import load
from inspect_fit import compress_inspected

model = load("inspect.npz")
data = compress_inspected(Image.open("example.png"), 3500, model)
assert len(data) <= 3500
```

[Detailed results](inspection.txt) · [Paired decisions](inspection.csv) · [Timings](compare.txt) · [Training and evaluation](METHODS.md)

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
