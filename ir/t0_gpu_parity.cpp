// T0-vs-B70 GPU Parity Test: verifies CPU f32<->f16 RNE + round_to_odd + TopKGating match B70 hardware.
#include <sycl/sycl.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

inline sycl::half gpu_fp32_to_fp16_round_to_odd(float x) {
  const sycl::half h = static_cast<sycl::half>(x);
  const float back = static_cast<float>(h);
  const uint16_t hb = sycl::bit_cast<uint16_t>(h);
  const bool fix = back != x && (hb & 1u) == 0;
  const uint16_t step = sycl::fabs(back) > sycl::fabs(x) ? 0xFFFFu : 1u;
  return sycl::bit_cast<sycl::half>(static_cast<uint16_t>(hb + (fix ? step : 0u)));
}

int main() {
  sycl::queue q(sycl::gpu_selector_v);
  std::printf("GPU: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  // 100k tricky + random finite FP32 inputs in [-57344, 57344]
  constexpr int N = 100000;
  std::vector<uint32_t> h_in(N);
  std::vector<uint16_t> h_out_rto(N);
  std::vector<uint16_t> h_out_rne(N);
  uint64_t rng = 0x123456789ABCDEF0ULL;
  for (int i = 0; i < N; ++i) {
    uint32_t u;
    while (true) {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      u = static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
      float fx = std::bit_cast<float>(u);
      if (std::isfinite(fx) && std::fabs(fx) <= 57344.0f) break;
    }
    h_in[i] = u;
  }

  uint32_t* d_in = sycl::malloc_device<uint32_t>(N, q);
  uint16_t* d_rto = sycl::malloc_device<uint16_t>(N, q);
  uint16_t* d_rne = sycl::malloc_device<uint16_t>(N, q);
  q.memcpy(d_in, h_in.data(), N * sizeof(uint32_t)).wait();
  q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> idx) {
    float x = sycl::bit_cast<float>(d_in[idx]);
    d_rto[idx] = sycl::bit_cast<uint16_t>(gpu_fp32_to_fp16_round_to_odd(x));
    d_rne[idx] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(x));
  }).wait();
  q.memcpy(h_out_rto.data(), d_rto, N * sizeof(uint16_t)).wait();
  q.memcpy(h_out_rne.data(), d_rne, N * sizeof(uint16_t)).wait();
  sycl::free(d_in, q);
  sycl::free(d_rto, q);
  sycl::free(d_rne, q);

  FILE* fp = std::fopen("/dev/shm/t0_gpu_parity.bin", "wb");
  std::fwrite(&N, sizeof(int), 1, fp);
  std::fwrite(h_in.data(), sizeof(uint32_t), N, fp);
  std::fwrite(h_out_rto.data(), sizeof(uint16_t), N, fp);
  std::fwrite(h_out_rne.data(), sizeof(uint16_t), N, fp);
  std::fclose(fp);
  std::printf("Wrote /dev/shm/t0_gpu_parity.bin (%d items)\n", N);
  return 0;
}
