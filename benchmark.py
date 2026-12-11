import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pystoi import stoi

from audio import SAMPLE_RATE, mix_at_snr, read_audio, read_manifest, resolve_audio
from model import Model
from noise import NoiseGenerator

SNRS = [-5, 0, 5, 10, 15]
NOISE_FAMILIES = ["white", "hum", "impulses"]
CONFIGS = Path(__file__).parent / "configs"


def sample_by_speaker(manifest, count, seed):
    by_speaker = defaultdict(list)
    for row in read_manifest(manifest):
        if row["duration_s"] >= 1:
            by_speaker[row["speaker_id"]].append(row)
    rng = random.Random(seed)
    sample = []
    for _, rows in sorted(by_speaker.items()):
        rows.sort(key=lambda row: row["id"])
        sample.extend(rng.sample(rows, count))
    return sample


def prepare_validation(source, sample, output):
    for field in ("clean", "noisy"):
        (output / field).mkdir(parents=True, exist_ok=True)
    generator = NoiseGenerator({"families": NOISE_FAMILIES})
    seeds = iter(np.random.SeedSequence(2026).spawn(len(sample) * len(SNRS)))
    pairs = []
    for row in sample:
        clean = read_audio(resolve_audio(source, row, "clean"))
        for index, snr_db in enumerate(SNRS):
            rng = np.random.default_rng(next(seeds))
            background = generator.generate(len(clean), SAMPLE_RATE, rng)
            mixture, reference = mix_at_snr(clean, background, snr_db)
            ident = f"{row['id']}_s{index:02d}"
            pair = {"id": ident, "snr_db": snr_db}
            for field, waveform in (("clean", reference), ("noisy", mixture)):
                relative = f"{field}/{ident}.wav"
                sf.write(output / relative, waveform, SAMPLE_RATE, subtype="FLOAT")
                pair[field] = relative
            pairs.append(pair)
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in pairs), encoding="utf-8")
    return manifest


def si_sdr(clean, prediction):
    target = clean - clean.mean()
    estimate = prediction - prediction.mean()
    target_energy = np.dot(target, target)
    if target_energy < 1e-12:
        raise ValueError("SI-SDR требует ненулевой энергии эталона")
    projection = np.dot(estimate, target) / target_energy * target
    error = estimate - projection
    ratio = np.dot(projection, projection) / max(float(np.dot(error, error)), 1e-20)
    return float(np.clip(10 * np.log10(max(float(ratio), 1e-20)), -80, 80))


def evaluate(manifest, models):
    scores = {name: [] for name in ("noisy", *models)}
    for row in read_manifest(manifest):
        clean = read_audio(resolve_audio(manifest, row, "clean")).astype(np.float64)
        noisy = read_audio(resolve_audio(manifest, row, "noisy"))
        outputs = {"noisy": noisy, **{name: model.denoise(noisy) for name, model in models.items()}}
        for name, output in outputs.items():
            output = output.astype(np.float64)
            scores[name].append((si_sdr(clean, output), float(stoi(clean, output, SAMPLE_RATE))))
    summaries = {}
    baseline = float(np.mean(scores["noisy"], axis=0)[0])
    for name, values in scores.items():
        sdr, intelligibility = np.mean(values, axis=0)
        summaries[name] = {
            "files": len(values),
            "si_sdr_db": round(float(sdr), 6),
            "si_sdr_improvement_db": round(float(sdr - baseline), 6),
            "stoi": round(float(intelligibility), 6),
        }
    return summaries


def main():
    parser = argparse.ArgumentParser(description="Сравнить четыре конфигурации FFN и CNN")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("artifacts"))
    parser.add_argument("--test", type=Path, help="Манифест теста с полями noisy и clean")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    train_manifest, val_manifest = (args.data / f"{name}.jsonl" for name in ("train", "val"))
    train = sample_by_speaker(train_manifest, count=8, seed=2026)
    val = sample_by_speaker(val_manifest, count=24, seed=2027)
    train_speakers = {row["speaker_id"] for row in train}
    val_speakers = {row["speaker_id"] for row in val}
    if train_speakers & val_speakers:
        parser.error("Дикторы пересекаются между train и validation")
    train_paths = [resolve_audio(train_manifest, row, "clean") for row in train]
    val_pairs = prepare_validation(val_manifest, val, args.work / "validation")

    models = {}
    for path in sorted(CONFIGS.glob("*.json")):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        cfg["validation_manifest"] = str(val_pairs)
        checkpoint = args.work / f"{path.stem}.pt"
        if not args.score_only:
            print(f"Обучение {path.stem}", flush=True)
            model = Model()
            model.fit(train_paths, cfg)
            model.save(checkpoint)
        models[path.stem] = Model.load(checkpoint)

    validation = evaluate(val_pairs, models)
    for name, model in models.items():
        validation[name]["parameters"] = sum(p.numel() for p in model.network.parameters())
        validation[name]["loss"] = model.history
    selected = {
        arch: max(
            (name for name, model in models.items() if model.architecture == arch),
            key=lambda name: validation[name]["si_sdr_db"],
        )
        for arch in ("ffn", "cnn")
    }
    result = {
        "split": {
            "train_files": len(train),
            "train_speakers": len(train_speakers),
            "validation_source_files": len(val),
            "validation_speakers": len(val_speakers),
            "validation_pairs": validation["noisy"]["files"],
        },
        "selection": selected,
        "validation": validation,
    }
    if args.test:
        test = evaluate(args.test, {arch: models[name] for arch, name in selected.items()})
        result["test"] = test
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    (args.work / "benchmark.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
