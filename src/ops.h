#pragma once
#include "common.h"

// attn.cu
void attention(const half* Q, const void* Kc, const void* Vc, half* O, int cap, bool fp8, const FwdParams* p,
               cudaStream_t st);
// ops.cu
void ln_mod(const float* h, half* out, const FwdParams* p, int layer, int which, cudaStream_t st);
void final_ln(const float* h, half* out, cudaStream_t st);
void residual(float* h, const float* C, int splits, const FwdParams* p, int layer, int which, const float* bias,
              cudaStream_t st);
void swiglu(const float* C, int splits, half* u, cudaStream_t st);
void qkv_post(const float* C, int splits, const float* qn, const float* kn, const float2* rope, half* Q, void* Kc,
              void* Vc, int cap, int fp8, const FwdParams* p, cudaStream_t st);  // fp8: 0 off, 1 scaled, 2 unscaled
void clean_embed(const int* ids, const half* E, half* xin, const FwdParams* p, cudaStream_t st);
// sampler.cu
void noise(float* z, unsigned long long seed, unsigned draw, cudaStream_t st);
void backtrack(float* x, const float* z, const float* hint, half* xin, float a, float sd, int n, cudaStream_t st);
void arrival(float* x, const float* x0, const float* z, float tn, cudaStream_t st);
void clean_estimate(const float* logits, const float* bias, int V, float temperature, float top_p, int* argmax,
                    int* kidx, float* kw, int* kcnt, int cap, const half* E, float* x0, cudaStream_t st);
