import numpy as np


class NoiseGenerator:
    def __init__(self, config: dict | None = None):
        self.config = dict(config or {})

    def generate(self, num_samples: int, sample_rate: int, rng: np.random.Generator) -> np.ndarray:
        family = rng.choice(self.config.get("families", ["white"]))
        if family == "white":
            noise = rng.standard_normal(num_samples)
        elif family == "hum":
            frequency = rng.uniform(45, 65)
            phase = rng.uniform(0, 2 * np.pi)
            time = np.arange(num_samples) / sample_rate
            noise = np.cos(2 * np.pi * frequency * time + phase)
        elif family == "impulses":
            count = min(num_samples, 1 + rng.poisson(8 * num_samples / sample_rate))
            positions = rng.choice(num_samples, size=count, replace=False)
            noise = rng.normal(0, 0.01, num_samples)
            noise[positions] += rng.choice([-1, 1], size=count)
        else:
            raise ValueError(f"Неизвестное семейство шума: {family}")
        return noise.astype(np.float32, copy=False)
