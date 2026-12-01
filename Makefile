CXX ?= g++
ICPX ?= icpx
SYCL_TARGET ?= bmg-g31-a0

.PHONY: verifier esimd clean

verifier: ir/libsimt_verifier.so

ir/libsimt_verifier.so: ir/simt_verifier.cpp ir/simt_isa.hpp
	$(CXX) -O3 -std=c++20 -shared -fPIC -fopenmp -fno-fast-math -ffp-contract=off \
		-Iir ir/simt_verifier.cpp -o ir/libsimt_verifier.so

esimd: cpp/simt_rollout_engine

cpp/simt_rollout_engine: cpp/simt_rollout_engine.cpp cpp/simd_model_io.hpp ir/simt_isa.hpp
	$(ICPX) -O3 -std=c++20 -fsycl -fsycl-targets=intel_gpu_$(SYCL_TARGET) \
		-Iir -Icpp cpp/simt_rollout_engine.cpp -o cpp/simt_rollout_engine

clean:
	rm -f ir/libsimt_verifier.so cpp/simt_rollout_engine
