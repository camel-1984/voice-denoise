from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from audio import (
    SAMPLE_RATE,
    STFTConfig,
    istft,
    mix_at_snr,
    read_audio,
    read_manifest,
    resolve_audio,
    stft,
    validate_audio,
)
from noise import NoiseGenerator


class SpectralPairs(Dataset):
    def __init__(self, paths, spectral_config, *, noise=None, snrs=(), seed=42):
        self.paths = paths
        self.spectral_config = spectral_config
        self.noise = noise
        self.snrs = snrs
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        noisy_path, clean_path = self.paths[index]
        clean = read_audio(clean_path)
        if self.noise is None:
            noisy = read_audio(noisy_path)
        else:
            noise = self.noise.generate(len(clean), SAMPLE_RATE, self.rng)
            noisy, clean = mix_at_snr(clean, noise, self.rng.choice(self.snrs))
        noisy_magnitude = stft(torch.from_numpy(noisy), self.spectral_config).abs()
        clean_magnitude = stft(torch.from_numpy(clean), self.spectral_config).abs()
        return noisy_magnitude, clean_magnitude


class Model:
    def _build(self):
        self.spectral_config = STFTConfig(**self.config["stft"])
        self.architecture = self.config["architecture"]
        if self.architecture == "cnn":
            first, second = self.config["cnn_channels"]
            self.network = nn.Sequential(
                nn.Conv2d(1, first, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(first, second, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(second, 1, 3, padding=1),
                nn.Sigmoid(),
            ).to(memory_format=torch.channels_last)
            return
        if self.architecture != "ffn":
            raise ValueError(f"Неизвестная архитектура: {self.architecture}")
        frequency_bins = self.spectral_config.n_fft // 2 + 1
        layers = []
        width = frequency_bins
        dropout = self.config.get("dropout", 0.0)
        for hidden_width in self.config["hidden_sizes"]:
            layers.extend([nn.Linear(width, hidden_width), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            width = hidden_width
        layers.extend([nn.Linear(width, frequency_bins), nn.Sigmoid()])
        self.network = nn.Sequential(*layers)

    def _mask(self, noisy_magnitude):
        features = noisy_magnitude.log1p()
        if self.architecture == "cnn":
            return self.network(features[None, None])[0, 0]
        return self.network(features)

    def _training_batches(self, noisy, clean, batch_size, shuffle):
        if self.architecture == "ffn" and self.config.get("shuffle_frames", True):
            indices = torch.randperm(len(noisy), generator=shuffle)
            for batch in indices.split(batch_size):
                yield noisy[batch], clean[batch], slice(None)
        else:
            context = 3 if self.architecture == "cnn" else 0
            for start in range(0, len(noisy), batch_size):
                end = min(start + batch_size, len(noisy))
                left = max(0, start - context)
                right = min(len(noisy), end + context)
                yield noisy[left:right], clean[start:end], slice(start - left, end - left)

    def _loss(self, noisy, clean, frames=slice(None)):
        mask = self._mask(noisy)
        return nn.functional.l1_loss((noisy[frames] * mask[frames]).log1p(), clean.log1p())

    def fit(self, train_files: list[Path], config: dict) -> None:
        self.config = {
            "seed": 42,
            "architecture": "ffn",
            "epochs": 10,
            "batch_size": 256,
            "learning_rate": 0.001,
            "hidden_sizes": [256, 128],
            "cnn_channels": [16, 16],
            "noise": {},
            "snrs": [-5, 0, 5, 10, 15],
            "stft": STFTConfig().to_dict(),
            **config,
        }
        seed = self.config["seed"]
        torch.manual_seed(seed)
        self._build()
        device = torch.device(self.config.get("device", "cpu"))
        self.network.to(device)

        train_pairs = SpectralPairs(
            [(None, path) for path in train_files],
            self.spectral_config,
            noise=NoiseGenerator(self.config["noise"]),
            snrs=self.config["snrs"],
            seed=seed,
        )
        manifest = Path(self.config["validation_manifest"])
        val_pairs = SpectralPairs(
            [
                (resolve_audio(manifest, row, "noisy"), resolve_audio(manifest, row, "clean"))
                for row in read_manifest(manifest)
            ],
            self.spectral_config,
        )
        shuffle = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_pairs, batch_size=None, shuffle=True, generator=shuffle)
        val_loader = DataLoader(val_pairs, batch_size=None)
        optimizers = {"adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop}
        optimizer = optimizers[self.config.get("optimizer", "adam")](
            self.network.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=self.config.get("weight_decay", 0.0),
        )
        batch_size = self.config["batch_size"]
        self.history = {"train_loss": [], "val_loss": []}
        best_loss = float("inf")

        for epoch in range(self.config["epochs"]):
            self.network.train()
            train_error, train_frames = torch.zeros((), device=device), 0
            for noisy, clean in train_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                for noisy_batch, clean_batch, frames in self._training_batches(
                    noisy, clean, batch_size, shuffle
                ):
                    optimizer.zero_grad()
                    loss = self._loss(noisy_batch, clean_batch, frames)
                    loss.backward()
                    optimizer.step()
                    train_error += loss.detach() * len(clean_batch)
                    train_frames += len(clean_batch)

            self.network.eval()
            val_error, val_frames = torch.zeros((), device=device), 0
            with torch.inference_mode():
                for noisy, clean in val_loader:
                    val_error += self._loss(noisy.to(device), clean.to(device)) * len(noisy)
                    val_frames += len(noisy)

            train_loss = train_error.item() / train_frames
            val_loss = val_error.item() / val_frames
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            print(f"Эпоха {epoch + 1}: train {train_loss:.4f}, val {val_loss:.4f}")
            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = {
                    name: tensor.clone() for name, tensor in self.network.state_dict().items()
                }

        self.network.cpu()
        self.network.load_state_dict(best_weights)

    @torch.inference_mode()
    def denoise(self, waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Ожидается частота дискретизации {SAMPLE_RATE} Гц")
        waveform = validate_audio(waveform)
        spectrum = stft(torch.from_numpy(waveform), self.spectral_config)
        mask = self._mask(spectrum.abs())
        enhanced = istft(spectrum * mask, len(waveform), self.spectral_config)
        return enhanced.clamp(-1, 1).numpy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "weights": self.network.state_dict(),
                "config": self.config,
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "Model":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.config = checkpoint["config"]
        model.history = checkpoint["history"]
        model._build()
        model.network.load_state_dict(checkpoint["weights"])
        model.network.eval()
        return model
