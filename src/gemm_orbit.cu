// OrbitQuant linear (arXiv 2607.02461) on integer tensor cores at M = 128, in the form integer GEMMs can run:
//   x' = Pi x online (permutation, Rademacher signs, Walsh-Hadamard per block of h = largest power of two dividing K),
//   W' = W Pi^T offline (tools/convert.py --orbit), so W' x' = W x.
// One scale per token and one per weight row, int32 accumulation over the whole K, the scales applied once at the end.
// No groups, no low-rank branch, no smoothing: the GEMM reads the 4-bit codes and nothing else per weight.
//
// abits 4 (int4 x uint4 mma): weights on the midrise grid (u - 15/2) sw, u in [0, 16); activations a in [-8, 8), value (a + 1/2) sx:
//   y[r, n] = sx[r] sw[n] (sum_k a u + cx[r] + cw[n]),  cx = -15/2 sum_k a (prep), cw = 1/2 sum_k u - 15/4 K (converter).
// abits 8 (int8 x int8 mma): the 4-bit weight code indexes a 16-entry int8 codebook (the paper's Lloyd-Max levels for N(0, 1),
//   scaled to int8; a byte permute per 4 codes), activations a in [-127, 127] with sx = absmax / 127:  y = sx sw sum_k a lut[u].
// Token scales: step > 0 is the paper's fixed grid, sx = rms * step; step = 0 is absmax (sx = max |x'| / 7.5 for int4).
#include <cstdlib>
#include <stdexcept>
#include "common.h"
#include "mma.cuh"
#include "ops.h"

namespace {

constexpr int G4 = 64;  // k of one mma step
constexpr int MF = BLK / 16;
constexpr int WN = 32, NF = WN / 8;
constexpr int MW = 4, WARPS = MF / MW;
constexpr int MIN_BLOCKS = 6;
constexpr int PT = 256;  // prep threads: one block per row

__device__ __forceinline__ void imma_acc(int (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < PT / 32; i++) t += red[i];
  return t;
}

struct SrcHalf {  // x [128][K] fp16
  const half* x;
  int K;
  __device__ __forceinline__ float load(int r, int k) const { return __half2float(x[static_cast<size_t>(r) * K + k]); }
};
struct SrcLnMod {  // (1 + scale) * LN(h) + shift, as ln_mod(); stats from residual()
  const float* h;
  const float2* stats;
  const FwdParams* p;
  int layer, which;
  __device__ __forceinline__ float load(int r, int k) const {
    const half* mod = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which) * D + k;
    const float2 st = stats[r];
    return (1.f + __half2float(mod[D])) * ((h[static_cast<size_t>(r) * D + k] - st.x) * st.y) + __half2float(mod[0]);
  }
};

// One block per row: gather by perm (nullptr: already in permuted order) with the signs into shared memory, Hadamard per block of
// 2^hlog in place, then int4 codes j = floor(x' / sx) in the m16n8k64 A-fragment order of gemm_a4.cu, and X[r] = {sx, cx}.
__device__ __forceinline__ float block_max(float v, float* red) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < PT / 32; i++) t = fmaxf(t, red[i]);
  return t;
}

constexpr int R2 = 38;  // second-round gather: K <= 38 * 256 = 9728

// int codes of the transformed row s (values 1/hs too large) with token scale sx, in the A-fragment order of the GEMM below
template <int AB>
__device__ __forceinline__ void pack_row(const float* s, int K, float sx, float hs, int r, uint32_t* __restrict__ a,
                                         float2* __restrict__ X, float* red) {
  const float inv = sx > 0.f ? hs / sx : 0.f;
  const int mf = r >> 4, rr = r & 15;
  int sum = 0;
  for (int c = threadIdx.x; c < K / 8; c += PT) {  // 8 consecutive k
    const int g = c >> 3, w = c & 7;
    if (AB == 4) {  // one word, lowest k in the lowest nibble, in the m16n8k64 A-fragment order of gemm_a4.cu
      uint32_t word = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int q = max(-8, min(7, __float2int_rd(s[c * 8 + i] * inv)));
        sum += q, word |= static_cast<uint32_t>(q & 15) << (4 * i);
      }
      a[((g * MF + mf) * 32 + (rr & 7) * 4 + (w & 3)) * 4 + (w >> 2) * 2 + (rr >> 3)] = word;
    } else {  // two words (k + 0..3, k + 4..7) of the m16n8k32 A fragments that pair with the 4-bit weight packing: [K/64][MF][2][32][4]
      uint32_t word[2] = {0, 0};
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int q = max(-127, min(127, __float2int_rn(s[c * 8 + i] * inv)));
        word[i >> 2] |= static_cast<uint32_t>(q & 255) << (8 * (i & 3));
      }
      uint32_t* p = a + ((((g * MF + mf) * 2 + (w >> 2)) * 32 + (rr & 7) * 4 + (w & 3)) * 4) + (rr >> 3);
      p[0] = word[0], p[2] = word[1];
    }
  }
  if (AB == 4) {
    const float tot = block_sum(static_cast<float>(sum), red);  // |sum| <= 8 K: exact in fp32
    if (threadIdx.x == 0) X[r] = make_float2(sx, -7.5f * tot);
  } else if (threadIdx.x == 0) {
    X[r] = make_float2(sx, 0.f);
  }
}

template <int AB, class Src>
__global__ void __launch_bounds__(PT) orbit_prep_kernel(Src src, const int* __restrict__ perm, const float* __restrict__ sign,
                                                       const int* __restrict__ perm2, const float* __restrict__ sign2, int K, int hlog,
                                                       float step, uint32_t* __restrict__ a, float2* __restrict__ X) {
  extern __shared__ float s[];
  __shared__ float red[PT / 32];
  const int r = blockIdx.x;
  float ss = 0.f;
  for (int i = threadIdx.x; i < K; i += PT) {
    const float v = src.load(r, perm ? perm[i] : i) * sign[i];
    s[i] = v, ss += v * v;
  }
  auto fwht = [&] {  // unnormalized: values come out sqrt(h) too large
    for (int st = 1; st < (1 << hlog); st <<= 1) {
      __syncthreads();
      for (int j = threadIdx.x; j < K / 2; j += PT) {
        const int lo = ((j & ~(st - 1)) << 1) | (j & (st - 1)), hi = lo + st;
        const float x = s[lo], y = s[hi];
        s[lo] = x + y, s[hi] = x - y;
      }
    }
  };
  fwht();
  float hs = rsqrtf(static_cast<float>(1 << hlog));  // undoes the unnormalized transform(s)
  if (perm2) {  // second round: gather through registers (K <= PT * R2), then the block transform again
    float v[R2];
    __syncthreads();  // the last stage of the first round
#pragma unroll
    for (int u = 0; u < R2; u++) {
      const int i = threadIdx.x + u * PT;
      if (i < K) v[u] = s[perm2[i]] * sign2[i];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < R2; u++) {
      const int i = threadIdx.x + u * PT;
      if (i < K) s[i] = v[u];
    }
    fwht();
    hs *= hs;
  }
  float sx;
  if (step > 0.f) {
    sx = sqrtf(block_sum(ss, red) / K) * step;  // block_sum syncs: the last stage is visible
  } else {
    float m = 0.f;
    __syncthreads();
    for (int i = threadIdx.x; i < K; i += PT) m = fmaxf(m, fabsf(s[i]));
    sx = block_max(m, red) * hs / (AB == 4 ? 7.5f : 127.f);
  }
  pack_row<AB>(s, K, sx, hs, r, a, X, red);
}

// The same transform with the butterflies in registers (same pairs, same order, so the same values): warp w takes the
// Hadamard blocks w, w + 8, ..., lane l holds E = h / 32 consecutive values of a block; strides below E in registers, the
// rest by warp shuffles. No barrier per stage. Shared memory only for the second round's gather and for packing.
template <int E>
__device__ __forceinline__ void fwht_reg(float (&v)[E], int lane) {
#pragma unroll
  for (int st = 1; st < E; st <<= 1)
#pragma unroll
    for (int i = 0; i < E; i++)
      if (!(i & st)) {
        const float x = v[i], y = v[i + st];
        v[i] = x + y, v[i + st] = x - y;
      }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const bool hi = lane & m;
#pragma unroll
    for (int i = 0; i < E; i++) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], m);
      v[i] = hi ? o - v[i] : v[i] + o;
    }
  }
}

template <int AB, int E, class Src>
__global__ void __launch_bounds__(PT) orbit_prep_reg_kernel(Src src, const int* __restrict__ perm, const float* __restrict__ sign,
                                                           const int* __restrict__ perm2, const float* __restrict__ sign2, int K,
                                                           float step, uint32_t* __restrict__ a, float2* __restrict__ X) {
  constexpr int H = 32 * E, NW = PT / 32, MB = E == 4 ? 10 : 1;  // MB: blocks per warp in the second round (75 / 8, 7 / 8)
  extern __shared__ float s[];
  __shared__ float red[NW];
  const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NB = K / H;
  float ss = 0.f, mx = 0.f;
  for (int b = warp; b < NB; b += NW) {
    float v[E];
    const int i0 = b * H + lane * E;
#pragma unroll
    for (int e = 0; e < E; e++) {
      v[e] = src.load(r, perm ? perm[i0 + e] : i0 + e) * sign[i0 + e];
      ss += v[e] * v[e];
    }
    fwht_reg<E>(v, lane);
#pragma unroll
    for (int e = 0; e < E; e++) s[i0 + e] = v[e], mx = fmaxf(mx, fabsf(v[e]));
  }
  float hs = rsqrtf(static_cast<float>(H));
  if (perm2) {
    float v[MB][E];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < MB; j++) {
      const int i0 = (warp + j * NW) * H + lane * E;
      if (warp + j * NW < NB)
#pragma unroll
        for (int e = 0; e < E; e++) v[j][e] = s[perm2[i0 + e]] * sign2[i0 + e];
    }
    __syncthreads();
    mx = 0.f;
#pragma unroll
    for (int j = 0; j < MB; j++) {
      const int i0 = (warp + j * NW) * H + lane * E;
      if (warp + j * NW < NB) {
        fwht_reg<E>(v[j], lane);
#pragma unroll
        for (int e = 0; e < E; e++) s[i0 + e] = v[j][e], mx = fmaxf(mx, fabsf(v[j][e]));
      }
    }
    hs *= hs;
  }
  const float sx = step > 0.f ? sqrtf(block_sum(ss, red) / K) * step : block_max(mx, red) * hs / (AB == 4 ? 7.5f : 127.f);
  pack_row<AB>(s, K, sx, hs, r, a, X, red);
}

// prmt in its default mode: bit 3 of a selector nibble replicates the sign of the selected byte (__byte_perm drops that bit)
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}

// 8 codes of 4 bits -> 8 int8 codebook entries (lo: codes 0..3, hi: 4..7). t0 t1: entries 0..7, t2 t3: entries 8..15.
__device__ __forceinline__ void lut8(uint32_t x, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t& lo, uint32_t& hi) {
  const uint32_t sel = x & 0x77777777u;
  const uint32_t m = ((x >> 3) & 0x11111111u) * 9u;  // selector 9 where bit 3 is set: byte 1 (0x80) sign-replicated = 0xff
  const uint32_t m0 = prmt(0x8000u, 0u, m), m1 = prmt(0x8000u, 0u, m >> 16);
  lo = (prmt(t0, t1, sel) & ~m0) | (prmt(t2, t3, sel) & m0);
  hi = (prmt(t0, t1, sel >> 16) & ~m1) | (prmt(t2, t3, sel >> 16) & m1);
}

__device__ __forceinline__ void imma8_acc(int (&c)[4], const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// C: [splits][128][N] fp32, or with GLU (one split; converter pairs gate and up columns per 32) silu(gate) * up as [128][N/2] fp16
template <int AB, bool GLU>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLOCKS)
    orbit_gemm_kernel(const uint4* __restrict__ A, const float2* __restrict__ X, const uint4* __restrict__ W,
                      const float2* __restrict__ Wc, uint4 lut, void* __restrict__ C, int N, int K, int per, int mfl) {
  // mfl: m16 fragments that hold rows in use (MF: all 128 rows); the others are neither computed nor written
  const int lane = threadIdx.x & 31, m0 = (threadIdx.x >> 5) * MW, g = lane >> 2, tq = lane & 3, nb = blockIdx.x, KG = K / G4;
  if (m0 >= mfl) return;
  const int k0 = blockIdx.y * per, last = min(KG, k0 + per) - 1;
  int acc[MW][NF][4];
#pragma unroll
  for (int mf = 0; mf < MW; mf++)
#pragma unroll
    for (int nf = 0; nf < NF; nf++)
#pragma unroll
      for (int i = 0; i < 4; i++) acc[mf][nf][i] = 0;
  const int AS = AB / 4;  // activation uint4 per lane, group and m16 fragment
  const uint4 *w = W + static_cast<size_t>(nb) * KG * 64 + ((k0 >> 1) * 32 + lane) * 4, *a = A + (k0 * MF + m0) * AS * 32 + lane;
  for (int k = k0; k <= last; k += 2, w += 128, a += 2 * MF * AS * 32) {
#pragma unroll
    for (int e = 0; e < 2; e++) {  // two groups share one 64-byte lane entry of the packing
      const uint4 q0 = w[e * 2], q1 = w[e * 2 + 1];
      const uint32_t q[4][2] = {{q0.x, q0.y}, {q0.z, q0.w}, {q1.x, q1.y}, {q1.z, q1.w}};
      if (AB == 4) {
#pragma unroll
        for (int mf = 0; mf < MW; mf++) {
          if (m0 + mf >= mfl) continue;
          const uint4 am = a[(e * MF + mf) * 32];
#pragma unroll
          for (int nf = 0; nf < NF; nf++) imma_acc(acc[mf][nf], am, q[nf][0], q[nf][1]);
        }
      } else {
#pragma unroll
        for (int h = 0; h < 2; h++) {  // k + 0..31 and k + 32..63 of the group
          uint32_t b[NF][2];
#pragma unroll
          for (int nf = 0; nf < NF; nf++) lut8(q[nf][h], lut.x, lut.y, lut.z, lut.w, b[nf][0], b[nf][1]);
#pragma unroll
          for (int mf = 0; mf < MW; mf++) {
            if (m0 + mf >= mfl) continue;
            const uint4 am = a[((e * MF + mf) * 2 + h) * 32];
#pragma unroll
            for (int nf = 0; nf < NF; nf++) imma8_acc(acc[mf][nf], am, b[nf][0], b[nf][1]);
          }
        }
      }
    }
  }
  const bool first = blockIdx.y == 0;  // the offsets cx + cw go into one split only
  float y[MW][NF][4];
#pragma unroll
  for (int mf = 0; mf < MW; mf++) {
    const int r0 = (m0 + mf) * 16 + g;
    const float2 x0 = X[r0], x1 = X[r0 + 8];
#pragma unroll
    for (int nf = 0; nf < NF; nf++) {
      const int col = nb * WN + nf * 8 + tq * 2;
      const float2 w0 = Wc[col], w1 = Wc[col + 1];
      const int* c = acc[mf][nf];
      y[mf][nf][0] = x0.x * w0.x * (static_cast<float>(c[0]) + (first ? x0.y + w0.y : 0.f));
      y[mf][nf][1] = x0.x * w1.x * (static_cast<float>(c[1]) + (first ? x0.y + w1.y : 0.f));
      y[mf][nf][2] = x1.x * w0.x * (static_cast<float>(c[2]) + (first ? x1.y + w0.y : 0.f));
      y[mf][nf][3] = x1.x * w1.x * (static_cast<float>(c[3]) + (first ? x1.y + w1.y : 0.f));
    }
  }
  if (GLU) {
    auto act = [](float a, float b) { return __float2half(fmaxf(-65504.f, fminf(65504.f, a / (1.f + __expf(-a)) * b))); };
#pragma unroll
    for (int mf = 0; mf < MW; mf++)
#pragma unroll
      for (int nf = 0; nf < 2; nf++) {
        const float *ga = y[mf][nf], *up = y[mf][nf + 2];
        half2* out = static_cast<half2*>(C) + (static_cast<size_t>((m0 + mf) * 16 + g) * (N / 2) + nb * 16 + nf * 8) / 2 + tq;
        out[0] = __halves2half2(act(ga[0], up[0]), act(ga[1], up[1]));
        out[8 * (N / 4)] = __halves2half2(act(ga[2], up[2]), act(ga[3], up[3]));
      }
    return;
  }
  float* Cout = static_cast<float*>(C) + static_cast<size_t>(blockIdx.y) * BLK * N + nb * WN;
#pragma unroll
  for (int mf = 0; mf < MW; mf++)
#pragma unroll
    for (int nf = 0; nf < NF; nf++) {
      const int row = (m0 + mf) * 16 + g, col = nf * 8 + tq * 2;
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row) * N + col) = make_float2(y[mf][nf][0], y[mf][nf][1]);
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row + 8) * N + col) = make_float2(y[mf][nf][2], y[mf][nf][3]);
    }
}

template <int AB, class Src>
void prep_ab(Src src, const QLinear& W, const OrbitScratch& b, cudaStream_t st, int rows = BLK) {
  if (W.perm2 && W.K > R2 * PT) throw std::runtime_error("orbit: K too large for the second rotation round");
  static const bool smem = getenv("FLUNG_ORBIT_SMEM_PREP") != nullptr;  // the older shared-memory transform (A/B timing)
  const size_t sm = W.K * sizeof(float);
  if (!smem && W.hlog == 9 && W.K <= 8 * 512)
    orbit_prep_reg_kernel<AB, 16><<<rows, PT, sm, st>>>(src, W.perm, W.sign, W.perm2, W.sign2, W.K, W.step, b.a, b.x);
  else if (!smem && W.hlog == 7 && W.K <= 80 * 128)
    orbit_prep_reg_kernel<AB, 4><<<rows, PT, sm, st>>>(src, W.perm, W.sign, W.perm2, W.sign2, W.K, W.step, b.a, b.x);
  else
    orbit_prep_kernel<AB><<<rows, PT, sm, st>>>(src, W.perm, W.sign, W.perm2, W.sign2, W.K, W.hlog, W.step, b.a, b.x);
  CK(cudaGetLastError());
}
template <int AB, bool GLU>
void gemm_ab(const QLinear& W, const OrbitScratch& b, void* C, int splits, cudaStream_t st, int rows = BLK) {
  const int per = (W.K / 128 + splits - 1) / splits * 2;  // groups per split, even
  orbit_gemm_kernel<AB, GLU><<<dim3(W.N / WN, splits), WARPS * 32, 0, st>>>(
      reinterpret_cast<const uint4*>(b.a), b.x, reinterpret_cast<const uint4*>(W.w), W.wc, W.lut, C, W.N, W.K, per, (rows + 15) / 16);
  CK(cudaGetLastError());
}
template <int AB, bool GLU, class Src>
void run_ab(Src src, const QLinear& W, const OrbitScratch& b, void* C, int splits, cudaStream_t st) {
  prep_ab<AB>(src, W, b, st);
  gemm_ab<AB, GLU>(W, b, C, splits, st);
}
template <bool GLU, class Src>
void run(Src src, const QLinear& W, const OrbitScratch& b, void* C, int splits, cudaStream_t st) {
  if (W.abits == 8) run_ab<8, GLU>(src, W, b, C, splits, st);
  else run_ab<4, GLU>(src, W, b, C, splits, st);
}

}  // namespace

void orbit_linear(const half* x, const QLinear& W, const OrbitScratch& b, float* C, int splits, cudaStream_t st) {
  run<false>(SrcHalf{x, W.K}, W, b, C, splits, st);
}
void orbit_prep(const half* x, const QLinear& W, const OrbitScratch& b, cudaStream_t st, int rows) {
  if (W.abits == 8) prep_ab<8>(SrcHalf{x, W.K}, W, b, st, rows);
  else prep_ab<4>(SrcHalf{x, W.K}, W, b, st, rows);
}
void orbit_gemm(const QLinear& W, const OrbitScratch& b, void* C, int splits, bool glu, cudaStream_t st, int rows) {
  if (W.abits == 8) glu ? gemm_ab<8, true>(W, b, C, 1, st, rows) : gemm_ab<8, false>(W, b, C, splits, st, rows);
  else glu ? gemm_ab<4, true>(W, b, C, 1, st, rows) : gemm_ab<4, false>(W, b, C, splits, st, rows);
}
void orbit_linear_glu(const half* x, const QLinear& W, const OrbitScratch& b, half* u, cudaStream_t st) {
  run<true>(SrcHalf{x, W.K}, W, b, u, 1, st);
}
void orbit_linear_ln(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                     const OrbitScratch& b, float* C, int splits, cudaStream_t st) {
  run<false>(SrcLnMod{h, stats, p, layer, which}, W, b, C, splits, st);
}
void orbit_linear_ln_glu(const float* h, const float2* stats, const FwdParams* p, int layer, int which, const QLinear& W,
                         const OrbitScratch& b, half* u, cudaStream_t st) {
  run<true>(SrcLnMod{h, stats, p, layer, which}, W, b, u, 1, st);
}
