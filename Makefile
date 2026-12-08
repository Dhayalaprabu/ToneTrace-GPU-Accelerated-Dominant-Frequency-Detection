NVCC ?= nvcc
ARCH ?= -arch=native
.PHONY: build run clean
build: tone_trace

tone_trace: tone_trace.cu
	$(NVCC) -std=c++17 -O2 $(ARCH) $< -lcufft -o $@

run: build
	python3 run.py --count 512

clean:
	rm -f tone_trace
