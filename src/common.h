#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x); \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

constexpr int D = 3584;       // d_model
constexpr int NH = 56;        // heads
constexpr int HD = 64;        // head dim
constexpr int FF = 9600;      // swiglu hidden
constexpr int BLK = 128;      // tokens per block (= GEMM M)
constexpr int GROUP = 128;    // quant group along K
constexpr float LN_EPS = 1e-6f;

// Packed linear (layout: see PLAN.md "Engine weight format").
struct QLinear {
  int N = 0, K = 0, bits = 0;
  bool acc16 = false;          // fp16 accumulation within each 64-k tile
  const uint8_t* w = nullptr;  // fragment-packed codes / fp16
  const half* s = nullptr;     // [K/128, N]
  const half* m = nullptr;     // [K/128, N]
};

// Per-forward parameters read by kernels from device memory, so one captured graph serves every step.
struct FwdParams {
  int n;            // valid tokens in this block (<= 128); rows >= n are padding
  int past;         // KV entries already cached (cache index of row 0)
  int pos0;         // RoPE position of row 0
  int kv_len;       // past + n
  const half* mod;  // [L, 6, D] modulation rows for this step
};

// gemm.cu: C[split][128][N] (fp32) = A[128][K] (fp16) * W^T, K range split in `splits` parts.
void gemm(const half* A, const QLinear& W, float* C, int splits, cudaStream_t st);
// gemm_a8.cu (W4A8): quant_act makes per-row int8 A (s8-fragment k order), row scales sa and per-group sums ag
// [128][K/128]; gemm_a8 then computes the same C as gemm() for 4-bit W on int8 tensor cores.
void quant_act(const half* x, int K, int8_t* a, float* sa, int* ag, cudaStream_t st);
void gemm_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, float* C, int splits, cudaStream_t st);
