import argparse
from pathlib import Path

import soundfile as sf
import torch

from audio import SAMPLE_RATE, read_audio
from model import Model


def main():
    parser = argparse.ArgumentParser(description="Очистить один монофонический WAV 16 кГц")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/ffn.pt"))
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Укажите отдельный путь для результата")

    torch.set_num_threads(2)
    waveform = read_audio(args.input)
    enhanced = Model.load(args.checkpoint).denoise(waveform)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.output, enhanced, SAMPLE_RATE, subtype="FLOAT")


if __name__ == "__main__":
    main()
