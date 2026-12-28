"""Subscale Fit, RGB JPEG compression under a byte limit."""
from pathlib import Path
from .model import load, compress, fast, balanced, adaptive, smart

__all__ = ['Encoder', 'load', 'compress', 'fast', 'balanced', 'adaptive', 'smart']


class Encoder:
    """Load once and reuse for a batch of RGB images."""
    def __init__(self, mode="smart", models=None, *, min_quality=1):
        if mode not in ("smart", "swift", "adaptive", "guided", "balanced", "fast", "binary"):
            raise ValueError("Unknown Fit mode")
        if models is None:
            try:
                from . import weights
                models = Path(weights.__file__).parent
            except ImportError:
                models = Path(__file__).resolve().parents[2] / "models"
        if not isinstance(min_quality, int) or not 1 <= min_quality <= 95:
            raise ValueError("min_quality must be between 1 and 95")
        self.minimum = min_quality
        self.mode = mode
        self.model = load(Path(models) / "fit.npz")
        if mode != "binary":
            self.quality = load(Path(models) / "quality.npz")

    def encode(self, image, max_bytes):
        if self.mode in ("smart", "swift"):
            return smart(image, max_bytes, self.model, self.quality,
                         minimum=self.minimum, swift=self.mode == "swift")
        if self.mode == "adaptive":
            return adaptive(image, max_bytes, self.model, self.quality, minimum=self.minimum)
        if self.mode == "binary":
            return compress(image, max_bytes, self.model, minimum=self.minimum)
        if self.mode == "balanced":
            return balanced(image, max_bytes, self.model, self.quality, minimum=self.minimum)
        return fast(image, max_bytes, self.model, self.quality, exact=self.mode == "guided", minimum=self.minimum)
