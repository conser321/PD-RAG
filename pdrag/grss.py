"""Representation Geometry-Guided Reasoning Strategy Selection (GRSS)."""

import torch

from .prompts import STOPS


def geometric_dispersion(vectors, alpha):
    """Appendix B.2. Center each EOS vector across features."""
    vectors = torch.as_tensor(vectors, dtype=torch.float64)
    if vectors.ndim != 2 or not len(vectors) or alpha <= 0:
        raise ValueError("GRSS requires a nonempty matrix and positive regularization")
    centered = vectors - vectors.mean(dim=1, keepdim=True)
    gram = centered @ centered.T
    regularized = gram + alpha * torch.eye(len(gram), dtype=gram.dtype, device=gram.device)
    sign, logdet = torch.linalg.slogdet(regularized)
    if sign.item() != 1 or not torch.isfinite(logdet):
        raise ValueError("GRSS Gram matrix is not finite and positive definite")
    return float(logdet / len(vectors))


class GRSS:
    def __init__(self, generator, model_scorer, config):
        self.generator = generator
        self.model_scorer = model_scorer
        self.config = config

    def score(self, prompt, *, energy=False, stops=STOPS):
        prompt_ids, samples = self.generator.samples(prompt, self.config, stops)
        size = self.config["sampling_batch_size"]
        features = torch.cat([
            self.model_scorer.sample_features(prompt_ids, samples[start:start + size], energy=energy)
            for start in range(0, len(samples), size)
        ])
        return float(features.mean()) if energy else geometric_dispersion(features, self.config["alpha"])
