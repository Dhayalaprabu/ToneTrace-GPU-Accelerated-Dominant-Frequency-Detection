"""Generate a repeatable audio batch, verify real GPU output and archive evidence."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
import wave
import zipfile

import numpy as np

RATE, LENGTH = 16000, 4096
ROOT = Path(__file__).resolve().parent


def generate(count, seed, work):
    rng = np.random.default_rng(seed)
    phase = 2 * np.pi * np.arange(LENGTH) / LENGTH
    window = (1 - np.cos(phase)) / 2
    expected, reference = [], []
    with (work / "clips.f32").open("wb") as stream:
        for index in range(count):
            primary = int(rng.integers(50, 700))
            secondary = int(rng.integers(800, 1400))
            signal = (0.65 * np.sin(primary * phase + rng.uniform(0, 2*np.pi))
                      + 0.23 * np.sin(secondary * phase + rng.uniform(0, 2*np.pi))
                      + rng.normal(0, 0.025, LENGTH)).astype("<f4")
            stream.write(signal.tobytes())
            expected.append(primary)
            magnitude = np.abs(np.fft.rfft(signal * window))
            reference.append(1 + np.argmax(magnitude[1:]))
            if index == 0:
                with wave.open(str(work / "first_input.wav"), "wb") as wav:
                    wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    wav.writeframes((np.clip(signal, -1, 1)*32767).astype("<i2").tobytes())
                first_spectrum = magnitude
    if expected != reference:
        raise ValueError("Generated primary frequencies disagree with the CPU reference.")
    return expected, reference, first_spectrum


def verify(work, expected, reference, first_spectrum):
    with (work / "gpu_peaks.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected):
        raise ValueError("GPU output batch length mismatch.")
    for i, row in enumerate(rows):
        if (int(row["clip"]) != i or int(row["peak_bin"]) != reference[i]
                or not np.isclose(float(row["frequency_hz"]), expected[i]*RATE/LENGTH)):
            raise ValueError(f"Peak frequency mismatch for clip {i}.")
    with (work / "first_gpu_spectrum.csv").open() as f:
        spectrum = list(csv.DictReader(f))
    if [int(r["bin"]) for r in spectrum] != list(range(len(first_spectrum))):
        raise ValueError("First spectrum is incomplete.")
    np.testing.assert_allclose([float(r["magnitude"]) for r in spectrum],
                               first_spectrum, rtol=2e-4, atol=1e-3)
    (work / "verification.txt").write_text(
        f"PASS: all {len(rows)} GPU-derived peaks matched the injected tone and NumPy reference.\n"
        f"PASS: first clip matched across {len(first_spectrum)} magnitude bins "
        "(rtol 0.0002, atol 0.001).\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=512, choices=None)
    parser.add_argument("--seed", type=int, default=409)
    parser.add_argument("--output", type=Path, default=Path("ToneTrace-Execution-Proof.zip"))
    args = parser.parse_args()
    if not 1 <= args.count <= 4096 or args.seed < 0:
        parser.error("Use count 1–4096 and a nonnegative seed.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp).resolve()
        expected, reference, first = generate(args.count, args.seed, work)
        cmd = [str(ROOT / "tone_trace"), str(work / "clips.f32"), str(work), str(args.count)]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
        print(result.stdout, end="")
        verify(work, expected, reference, first)
        (work / "execution_log.txt").write_text(
            f"Command: tone_trace clips.f32 . {args.count}\nDataset seed: {args.seed}\n"
            f"Rate: {RATE} Hz, samples per clip: {LENGTH}\n" + result.stdout)
        with zipfile.ZipFile(work / "proof.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("execution_log.txt", "verification.txt", "first_input.wav",
                         "gpu_peaks.csv", "first_gpu_spectrum.csv"):
                z.write(work / name, name)
        (work / "proof.zip").replace(args.output)
    print(f"Verified {args.count} signals. Saved {args.output}")


if __name__ == "__main__":
    main()
