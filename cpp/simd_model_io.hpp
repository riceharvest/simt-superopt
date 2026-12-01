// 256-vocab model_int8.bin loader + ESIMD dpas VNNI packer for B70 SIMD Superoptimizer (~7.60 MB L2-resident).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace simdb70 {

#pragma pack(push, 1)
struct BinHeader {
  char magic[8];
  uint32_t version;
  uint32_t vocab_size;
  uint32_t d_model;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t d_head;
  uint32_t d_ff;
  uint32_t n_blocks;
  uint32_t n_layers;
  uint32_t n_registers;
  uint32_t max_seq_len;
  float rope_theta;
  float eps;
  uint32_t n_tensors;
};
#pragma pack(pop)
static_assert(sizeof(BinHeader) == 64, "BinHeader must be 64 bytes");

inline float fp16_to_fp32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) f = sign;
    else {
      exp = 1;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x03FFu;
      f = sign | ((exp + 112) << 23) | (mant << 13);
    }
  } else if (exp == 31) f = sign | 0x7F800000u | (mant << 13);
  else f = sign | ((exp + 112) << 23) | (mant << 13);
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}

inline size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

inline void pack_vnni_weight(const int8_t *W, int N, int K, int8_t *out) {
  const int NT = N / 16, KB = K / 32;
  for (int nt = 0; nt < NT; ++nt)
    for (int kb = 0; kb < KB; ++kb) {
      int8_t *dst = out + ((size_t)nt * KB + kb) * 512;
      for (int dd = 0; dd < 8; ++dd)
        for (int n = 0; n < 16; ++n) {
          const int8_t *src = W + (size_t)(nt * 16 + n) * K + kb * 32 + dd * 4;
          int8_t *p = dst + dd * 64 + n * 4;
          p[0] = src[0]; p[1] = src[1]; p[2] = src[2]; p[3] = src[3];
        }
    }
}

struct HostWeights {
  BinHeader hdr{};
  std::vector<int8_t> int8_slab;
  size_t off_emb_vnni = 0;
  size_t off_qkv_vnni[20]{}, off_o_vnni[20]{}, off_gu_vnni[20]{}, off_d_vnni[20]{};
  std::vector<float> fp32_slab;
  size_t off_emb_scale = 0, off_registers = 0, off_vr_gate = 0, off_final_norm = 0, off_rope_cos = 0, off_rope_sin = 0;
  size_t off_attn_norm[20]{}, off_q_norm[20]{}, off_k_norm[20]{}, off_mlp_norm[20]{};
  size_t off_qkv_scale[20]{}, off_o_scale[20]{}, off_gu_scale[20]{}, off_d_scale[20]{};
};

inline HostWeights load_model_int8(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("Cannot open " + path);
  size_t fsz = (size_t)f.tellg();
  f.seekg(0);
  std::vector<uint8_t> raw(fsz);
  f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize)fsz);

  HostWeights hw;
  std::memcpy(&hw.hdr, raw.data(), sizeof(BinHeader));
  if (std::memcmp(hw.hdr.magic, "B70INT8\0", 8) != 0) throw std::runtime_error("Bad magic");
  if (hw.hdr.vocab_size != 256 || hw.hdr.d_model != 256 || (hw.hdr.n_blocks != 10 && hw.hdr.n_blocks != 20) || hw.hdr.n_layers != 20)
    throw std::runtime_error("Expected vocab_size=256 d_model=256 n_blocks in {10,20} n_layers=20");

  size_t cur = sizeof(BinHeader);
  auto read_i8 = [&](size_t n) -> const int8_t * {
    cur = align64(cur);
    const int8_t *p = reinterpret_cast<const int8_t *>(raw.data() + cur);
    cur += n;
    return p;
  };
  auto read_f16 = [&](size_t n, std::vector<float> &dst) {
    cur = align64(cur);
    const uint16_t *p = reinterpret_cast<const uint16_t *>(raw.data() + cur);
    cur += n * 2;
    dst.resize(n);
    for (size_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(p[i]);
  };
  auto alloc_i8 = [&](size_t n) -> size_t {
    size_t off = align64(hw.int8_slab.size());
    hw.int8_slab.resize(off + n, 0);
    return off;
  };
  auto alloc_f32 = [&](const std::vector<float> &v) -> size_t {
    size_t off = ((hw.fp32_slab.size() + 15u) & ~size_t(15u));
    hw.fp32_slab.resize(off + v.size(), 0.0f);
    std::memcpy(hw.fp32_slab.data() + off, v.data(), v.size() * sizeof(float));
    return off;
  };

  const int V = 256, D = 256, QKV = 384, FF = 768;
  std::vector<float> tmp;

  const int8_t *emb_raw = read_i8((size_t)V * D);
  hw.off_emb_vnni = alloc_i8((size_t)V * D);
  pack_vnni_weight(emb_raw, V, D, hw.int8_slab.data() + hw.off_emb_vnni);

  read_f16(V, tmp); for (float &s : tmp) s = std::max(s, 1e-8f); hw.off_emb_scale = alloc_f32(tmp);
  read_f16(4 * D, tmp); hw.off_registers = alloc_f32(tmp);
  read_f16(19 * 64, tmp); for (float &v : tmp) v = 1.0f / (1.0f + std::exp(-v)); hw.off_vr_gate = alloc_f32(tmp);
  read_f16(D, tmp); hw.off_final_norm = alloc_f32(tmp);

  std::vector<float> rcos(512 * 16), rsin(512 * 16);
  for (int j = 0; j < 16; ++j) {
    double inv = 1.0 / std::pow((double)hw.hdr.rope_theta, (double)j / 16.0);
    for (int t = 0; t < 512; ++t) {
      rcos[t * 16 + j] = (float)std::cos((double)t * inv);
      rsin[t * 16 + j] = (float)std::sin((double)t * inv);
    }
  }
  hw.off_rope_cos = alloc_f32(rcos);
  hw.off_rope_sin = alloc_f32(rsin);

  std::vector<int8_t> cat_qkv((size_t)QKV * D), cat_gu((size_t)(2 * FF) * D);
  std::vector<float> cat_qkv_s(QKV), cat_gu_s(2 * FF);

  for (int b = 0; b < (int)hw.hdr.n_blocks; ++b) {
    read_f16(D, tmp); hw.off_attn_norm[b] = alloc_f32(tmp);
    read_f16(32, tmp); hw.off_q_norm[b] = alloc_f32(tmp);
    read_f16(32, tmp); hw.off_k_norm[b] = alloc_f32(tmp);
    read_f16(D, tmp); hw.off_mlp_norm[b] = alloc_f32(tmp);

    const int8_t *wq = read_i8((size_t)256 * D); read_f16(256, tmp);
    std::memcpy(cat_qkv.data(), wq, 256 * D);
    for (int i = 0; i < 256; ++i) cat_qkv_s[i] = std::max(tmp[i], 1e-8f);
    const int8_t *wk = read_i8((size_t)64 * D); read_f16(64, tmp);
    std::memcpy(cat_qkv.data() + 256 * D, wk, 64 * D);
    for (int i = 0; i < 64; ++i) cat_qkv_s[256 + i] = std::max(tmp[i], 1e-8f);
    const int8_t *wv = read_i8((size_t)64 * D); read_f16(64, tmp);
    std::memcpy(cat_qkv.data() + 320 * D, wv, 64 * D);
    for (int i = 0; i < 64; ++i) cat_qkv_s[320 + i] = std::max(tmp[i], 1e-8f);
    hw.off_qkv_vnni[b] = alloc_i8((size_t)QKV * D);
    pack_vnni_weight(cat_qkv.data(), QKV, D, hw.int8_slab.data() + hw.off_qkv_vnni[b]);
    hw.off_qkv_scale[b] = alloc_f32(cat_qkv_s);

    const int8_t *wo = read_i8((size_t)D * D); read_f16(D, tmp);
    for (float &s : tmp) s = std::max(s, 1e-8f);
    hw.off_o_vnni[b] = alloc_i8((size_t)D * D);
    pack_vnni_weight(wo, D, D, hw.int8_slab.data() + hw.off_o_vnni[b]);
    hw.off_o_scale[b] = alloc_f32(tmp);

    const int8_t *wg = read_i8((size_t)FF * D); read_f16(FF, tmp);
    std::memcpy(cat_gu.data(), wg, FF * D);
    for (int i = 0; i < FF; ++i) cat_gu_s[i] = std::max(tmp[i], 1e-8f);
    const int8_t *wu = read_i8((size_t)FF * D); read_f16(FF, tmp);
    std::memcpy(cat_gu.data() + FF * D, wu, FF * D);
    for (int i = 0; i < FF; ++i) cat_gu_s[FF + i] = std::max(tmp[i], 1e-8f);
    hw.off_gu_vnni[b] = alloc_i8((size_t)(2 * FF) * D);
    pack_vnni_weight(cat_gu.data(), 2 * FF, D, hw.int8_slab.data() + hw.off_gu_vnni[b]);
    hw.off_gu_scale[b] = alloc_f32(cat_gu_s);

    const int8_t *wd = read_i8((size_t)D * FF); read_f16(D, tmp);
    for (float &s : tmp) s = std::max(s, 1e-8f);
    hw.off_d_vnni[b] = alloc_i8((size_t)D * FF);
    pack_vnni_weight(wd, D, FF, hw.int8_slab.data() + hw.off_d_vnni[b]);
    hw.off_d_scale[b] = alloc_f32(tmp);
  }
  return hw;
}

}  // namespace simdb70
