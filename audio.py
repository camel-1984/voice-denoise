import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class STFTConfig:
    n_fft: int = 512
    hop_length: int = 128

    def to_dict(self):
        return asdict(self)


def stft(signal, config):
    return torch.stft(
        signal,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        window=torch.hann_window(config.n_fft, dtype=signal.dtype, device=signal.device),
        pad_mode="constant",
        return_complex=True,
    ).T


def istft(frames, length, config):
    return torch.istft(
        frames.T,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        window=torch.hann_window(config.n_fft, dtype=frames.real.dtype, device=frames.device),
        length=length,
    )


def validate_audio(signal):
    samples = np.asarray(signal, dtype=np.float32)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Ожидается непустой одномерный сигнал без NaN и Inf")
    return samples


def read_audio(path):
    samples, rate = sf.read(path, dtype="float32")
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: ожидается mono WAV {SAMPLE_RATE} Гц")
    return validate_audio(samples)


def mix_at_snr(speech, noise, snr_db):
    speech = speech.astype(np.float64)
    active = np.abs(speech) >= np.max(np.abs(speech)) / 100
    signal_power = np.mean(speech[active] ** 2)
    noise_power = np.mean(noise[active].astype(np.float64) ** 2)
    if min(signal_power, noise_power) <= 0:
        raise ValueError("Для смешивания нужна ненулевая мощность речи и шума")
    noise_gain = np.sqrt(signal_power / (noise_power * np.power(10.0, snr_db / 10.0)))
    mixture = speech + noise_gain * noise
    joint_peak = max(np.max(np.abs(mixture)), np.max(np.abs(speech)))
    gain = min(1.0, 0.98 / joint_peak)
    return (mixture * gain).astype(np.float32), (speech * gain).astype(np.float32)


def read_manifest(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_audio(manifest, row, field):
    root = manifest.resolve().parent
    path = (root / Path(row[field])).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Путь {field} должен вести к файлу внутри каталога манифеста")
    return path
