# ToneTrace
## Finding the dominant frequency in 512 noisy audio clips with CUDA and cuFFT

ToneTrace answers a simple question for every recording in a batch: which frequency carries the strongest tone? The default workload covers 512 mono signals with 4,096 samples each at 16 kHz (2,097,152 samples in total). Each synthetic clip mixes two distinct tones at different amplitudes with random phase and white noise. The seeded generator records the stronger tone as ground truth. Frequencies fall on FFT bins, so the expected answer is unambiguous.

### Run on a GPU

Use Linux with an NVIDIA GPU, a compatible driver, CUDA Toolkit 12 or later with cuFFT and nvcc, a supported C++17 host compiler, GNU Make and Python 3 with NumPy. From the project directory:

```bash
python3 -m pip install -r requirements.txt
make build
python3 run.py --count 512 --seed 409 --output ToneTrace-Execution-Proof.zip
```

Alternatively, run `make run` for the default batch. To use the included notebook, upload ToneTrace-Colab.ipynb to Colab, select an NVIDIA GPU runtime and run all cells. The notebook embeds the same source and downloads the proof archive after verification. It also works as a self-contained copy of the implementation.

### Processing and validation

1. Python writes little-endian float32 mono samples to a temporary batch file. Each consecutive 4,096 samples form one clip.
2. A CUDA kernel applies a periodic Hann window to each clip. A batched real-to-complex cuFFT produces 2,049 frequency bins per clip.
3. The host finds the largest non-DC magnitude in each GPU spectrum. Multiplying the bin by 16,000 / 4,096 gives the frequency in Hz. The bin spacing is 3.90625 Hz.
4. Python checks every peak against both the injected tone and an independent NumPy FFT. It also compares the first complete magnitude spectrum with the CPU reference.

For an existing batch in the same binary format, run `./tone_trace INPUT.f32 OUTPUT_DIR COUNT`. The program accepts 1–4,096 clips and checks the input byte count. The standalone program writes GPU-derived CSVs. The Python runner adds the synthetic test dataset, verification, log and proof archive.

### Evidence and interpretation

The archive contains execution_log.txt (device and workload), gpu_peaks.csv (one row per clip), verification.txt, first_input.wav (playable PCM copy) and first_gpu_spectrum.csv (GPU magnitudes for the same clip). The strongest nonzero bin in that spectrum should correspond to the stronger audible tone. Results describe frequency detection for these generated clips. The project does not measure CPU/GPU speedup.

### Short project description

ToneTrace uses CUDA and cuFFT to identify the dominant frequency in a batch of noisy audio clips. A custom CUDA kernel windows the signals before a batched Fourier transform converts them into frequency spectra. I chose synthetic signals because the frequency of the stronger tone is known in advance, which makes each output testable. The program checks its detections against the generated tones and a NumPy reference, then saves a sample recording, spectra and an execution log for review.
