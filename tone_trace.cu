#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kSamples = 4096;
constexpr int kRate = 16000;
constexpr int kBins = kSamples / 2 + 1;

void Check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void CheckFft(cufftResult status) {
  if (status != CUFFT_SUCCESS) {
    throw std::runtime_error("cuFFT error " + std::to_string(status));
  }
}

// Periodic Hann window, applied independently to each signal in the batch.
__global__ void ApplyWindow(float* data, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    float phase = 6.28318530718f * (i % kSamples) / kSamples;
    data[i] *= 0.5f * (1.0f - cosf(phase));
  }
}

void Analyze(const char* input_path, const char* output_dir, int count) {
  int total = count * kSamples;
  size_t input_bytes = static_cast<size_t>(total) * sizeof(float);
  std::ifstream input(input_path, std::ios::binary);
  if (!input || std::filesystem::file_size(input_path) != input_bytes) {
    throw std::runtime_error("Input size must equal count * 4096 float32 samples.");
  }
  std::vector<float> audio(total);
  input.exceptions(std::ios::badbit | std::ios::failbit);
  input.read(reinterpret_cast<char*>(audio.data()), input_bytes);

  cudaDeviceProp device{};
  Check(cudaGetDeviceProperties(&device, 0));
  std::cout << "GPU: " << device.name << '\n';
  std::vector<cufftComplex> spectra(static_cast<size_t>(count) * kBins);
  size_t spectrum_bytes = spectra.size() * sizeof(cufftComplex);
  float* samples;
  cufftComplex* output;
  Check(cudaMalloc(&samples, input_bytes));
  Check(cudaMalloc(&output, spectrum_bytes));
  Check(cudaMemcpy(samples, audio.data(), input_bytes, cudaMemcpyHostToDevice));

  cufftHandle plan;
  CheckFft(cufftPlan1d(&plan, kSamples, CUFFT_R2C, count));
  ApplyWindow<<<(total + 255) / 256, 256>>>(samples, total);
  Check(cudaGetLastError());
  CheckFft(cufftExecR2C(plan, samples, output));
  Check(cudaMemcpy(spectra.data(), output, spectrum_bytes, cudaMemcpyDeviceToHost));
  CheckFft(cufftDestroy(plan));
  Check(cudaFree(output));
  Check(cudaFree(samples));

  std::filesystem::path dir(output_dir);
  std::filesystem::create_directories(dir);
  std::ofstream peaks(dir / "gpu_peaks.csv"), sample(dir / "first_gpu_spectrum.csv");
  peaks.exceptions(std::ios::badbit | std::ios::failbit);
  sample.exceptions(std::ios::badbit | std::ios::failbit);
  peaks << "clip,peak_bin,frequency_hz\n";
  sample << "bin,frequency_hz,magnitude\n";
  for (int clip = 0; clip < count; ++clip) {
    float largest = -1.0f;
    int peak = 1;
    for (int bin = 0; bin < kBins; ++bin) {
      auto value = spectra[clip * kBins + bin];
      float magnitude = std::hypot(value.x, value.y);
      if (clip == 0) sample << bin << ',' << bin * (double(kRate) / kSamples) << ',' << magnitude << '\n';
      if (bin > 0 && magnitude > largest) {
        largest = magnitude;
        peak = bin;
      }
    }
    peaks.precision(12);
    peaks << clip << ',' << peak << ',' << peak * (double(kRate) / kSamples) << '\n';
  }
  peaks.close();
  sample.close();
  std::cout << "Processed " << count << " clips, " << total << " samples.\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::runtime_error("Usage: tone_trace INPUT.f32 OUTPUT_DIR COUNT");
    size_t end;
    int count = std::stoi(argv[3], &end);
    if (end != std::string(argv[3]).size() || count < 1 || count > 4096) {
      throw std::runtime_error("COUNT must be an integer from 1 through 4096.");
    }
    Analyze(argv[1], argv[2], count);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
