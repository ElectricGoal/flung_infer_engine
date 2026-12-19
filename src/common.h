#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "rt/check.h"

constexpr int D = 3584;       // d_model
constexpr int NH = 56;        // heads
constexpr int HD = 64;        // head dim
constexpr int FF = 9600;      // swiglu hidden
constexpr int BLK = 128;      // tokens per block (= GEMM M)
constexpr int GROUP = 128;    // quant group along K
constexpr int VCHUNK = 128;   // vocab chunk of the per-row max keys the head writes for the sampler
constexpr float LN_EPS = 1e-6f;

// Packed linear (layout: see PLAN.md "Engine weight format").
struct QLinear {
  int N = 0, K = 0, bits = 0;
  bool acc16 = false;          // fp16 accumulation within each 64-k tile
  const uint8_t* w = nullptr;  // fragment-packed codes / fp16
  const half* s = nullptr;     // [K/128, N]
  const half* m = nullptr;     // [K/128, N]
  // W4A4 linears of ref/svdq.py (gemm_a4.cu): abits 4, quant groups of 64
  int abits = 0, rank = 0;            // rank: multiple of 64, 0 = no low-rank branch
  const float* inv_smooth = nullptr;  // [K]
  const uint8_t *down = nullptr, *up = nullptr;  // fp16 fragments, [rank padded to 128, K] and [N, rank]
  const void* S = nullptr;      // scales and 4-bit zeros in fragment order (pack_scales_a4), instead of s and m
  const uint32_t* Z = nullptr;
  // OrbitQuant linears (gemm_orbit.cu): abits 4 or 8, rotation of the input, one scale and offset per weight row
  bool orbit = false;
  uint4 lut = {};               // abits 8: int8 codebook entry of each 4-bit weight code (16 bytes)
  const float2* wc = nullptr;   // [N] {sw, cw}
  const int* perm = nullptr;    // [K] input permutation, nullptr: the producer already writes x in permuted order
  const float* sign = nullptr;  // [K] +-1
  const int* perm2 = nullptr;   // [K] second RPBH round (not in the paper), nullptr: one round
  const float* sign2 = nullptr;
  int hlog = 0;                 // Hadamard block = 2^hlog
  float step = 0.f;             // activation grid step in units of the token's rms; 0: absmax per token
};

struct OrbitScratch {
  uint32_t* a;  // abits 4: [K/64][8][32][4] int4, abits 8: [K/64][8][2][32][4] int8 activations in mma fragment order
  float2* x;    // [128] {sx, cx}
};

struct A4Scratch {
  uint32_t* a;  // [K/64][8][32][4] int4 activations in mma fragment order
  float* sa;    // [K/64][8][8][4] group scales
  half* sm;     // [K/1024 rounded up][8][32][8] scale * code sum, fragment order
  int* t;       // [128, 128] V x in fixed point, zero between uses
  half2* vx;    // [8][8][32][4] V x, fragment order
};

// Per-forward parameters read by kernels from device memory, so one captured graph serves every step.
struct FwdParams {
  int n;            // valid tokens in this block (<= 128); rows >= n are padding
  int past;         // KV entries already cached (cache index of row 0)
  int pos0;         // RoPE position of row 0
  int kv_len;       // past + n
  const half* mod;  // [L, 6, D] modulation rows for this step
};

// KV cache per layer: [NH][cap][64] fp16, or e4m3 followed by int8 exponents [NH][cap]: one power-of-two scale per
// (head, token) row of K and of V, chosen so the row's absmax lands in (224, 448].
inline size_t kv_layer_bytes(int cap, bool fp8) {
  return static_cast<size_t>(NH) * cap * (fp8 ? HD + 1 : 2 * HD);
}

// gemm.cu: C[split][128][N] (fp32) = A[128][K] (fp16) * W^T, K range split in `splits` parts.
void gemm(const half* A, const QLinear& W, float* C, int splits, cudaStream_t st);
// gemm_a8.cu (W4A8): quant_act makes per-group (128) int8 A (s8-fragment k order), group scales sa and group sums ag
// laid out [K/128][128]; gemm_a8 then computes the same C as gemm() for 4-bit W on int8 tensor cores.
void quant_act(const half* x, int K, int8_t* a, float* sa, int* ag, cudaStream_t st);
void gemm_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, float* C, int splits, cudaStream_t st);
// head.cu: W8A8 output head on quant_act output; also writes ckey[128][N/VCHUNK], each row's max key (max_key in
// mma.cuh) of logits + bias per vocab chunk.
void head_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, const float* bias, float* C,
             unsigned long long* ckey, cudaStream_t st);
// gemm_a4.cu (W4A4 + low rank): quantizes x itself. pack_scales_a4 makes QLinear::S [N/32][K/64][64 B], Z [N/32][K/64][16 B].
void pack_scales_a4(const half* s, const half* m, void* S, uint32_t* Z, int N, int K, cudaStream_t st);
void gemm_a4(const half* x, const QLinear& W, const A4Scratch& b, float* C, int splits, cudaStream_t st);
// the same with x = LN(h) + modulation (stats: residual() in ops.cu); _glu: u [128][N/2] = SwiGLU of the output, for a W
// whose columns pair_glu() has reordered in place (w, S, Z, up)
void gemm_a4_ln(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                const A4Scratch& b, float* C, int splits, cudaStream_t st);
void pair_glu(const QLinear& W);
// gemm_orbit.cu (OrbitQuant W4A4): rotates and quantizes x itself; _ln: x = LN(h) + modulation; _glu: u [128][N/2] = SwiGLU,
// gate and up columns paired per 32 by the converter.
void orbit_linear(const half* x, const QLinear& W, const OrbitScratch& b, float* C, int splits, cudaStream_t st);
// the two halves of orbit_linear: x rotated and quantized once into b, then GEMMs of any W with the same K and rotation.
// rows: only the first `rows` rows are prepared / computed / written (the rest of C keeps old values)
void orbit_prep(const half* x, const QLinear& W, const OrbitScratch& b, cudaStream_t st, int rows = BLK);
void orbit_gemm(const QLinear& W, const OrbitScratch& b, void* C, int splits, bool glu, cudaStream_t st, int rows = BLK);
void orbit_linear_glu(const half* x, const QLinear& W, const OrbitScratch& b, half* u, cudaStream_t st);
void orbit_linear_ln(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                     const OrbitScratch& b, float* C, int splits, cudaStream_t st);
void orbit_linear_ln_glu(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                         const OrbitScratch& b, half* u, cudaStream_t st);
void gemm_a4_ln_glu(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                    const A4Scratch& b, half* u, cudaStream_t st);
