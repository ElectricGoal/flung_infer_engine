// W4A8 GEMM at M = 128: per-token int8 activations x int4 weight codes on int8 tensor cores
// (mma.m16n8k32.s8.u8 -> s32, 2x the fp16-accumulate rate on GeForce Ada).
// Weight codes come straight from the W4 fragment packing (tools/convert.py pack_frags); the k order of
// the s8 fragment differs from the fp16 one, so quant_act writes activations in the matching order.
// y[r, n] = sa[r] * sum_g ( s[g, n] * sum_{k in g} a[r, k] q[n, k] + m[g, n] * sum_{k in g} a[r, k] )
#include "common.h"
#include "mma.cuh"
#include "ops.h"

namespace {

constexpr int BM = 128, BN = 128, BK = 128, STAGES = 3, THREADS = 256, WARPS_N = 4;
constexpr int A_STAGE = BM * BK, B_STAGE = (BN / 32) * (BK / 32) * 512, S_STAGE = BN * 2 * 2;
constexpr int STAGE = A_STAGE + B_STAGE + S_STAGE;
static_assert(BK == GROUP);

// physical k offset (within 32) -> logical position kappa of the s8 fragment (kappa = 4*tq + j (+16))
__device__ __forceinline__ int kappa_of(int p) {
  const int ks = p >> 4, r = p & 15, tq = (r & 7) >> 1, j = ((r >> 3) << 1) | (r & 1);
  return ks * 16 + tq * 4 + j;
}

// One block per row: sa = absmax/127, a = round(x/sa) in kappa order, Ag = per-128-group sums of a.
__global__ void quant_act_kernel(const half* __restrict__ x, int K, int8_t* __restrict__ a, float* __restrict__ sa,
                                 int* __restrict__ ag) {
  __shared__ float red[32];
  __shared__ int gs[FF / GROUP + 1];
  const int r = blockIdx.x, tid = threadIdx.x;
  const half* xr = x + static_cast<size_t>(r) * K;
  float mx = 0.f;
  for (int k = tid; k < K; k += blockDim.x) mx = fmaxf(mx, fabsf(__half2float(xr[k])));
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((tid & 31) == 0) red[tid >> 5] = mx;
  for (int g = tid; g < K / GROUP; g += blockDim.x) gs[g] = 0;
  __syncthreads();
  mx = 0.f;
  for (int i = 0; i < static_cast<int>(blockDim.x) / 32; i++) mx = fmaxf(mx, red[i]);
  const float s = mx > 0.f ? mx / 127.f : 1.f, inv = 1.f / s;
  for (int k = tid; k < K; k += blockDim.x) {
    const int q = max(-127, min(127, __float2int_rn(__half2float(xr[k]) * inv)));
    a[static_cast<size_t>(r) * K + (k & ~31) + kappa_of(k & 31)] = static_cast<int8_t>(q);
    atomicAdd(&gs[k / GROUP], q);
  }
  __syncthreads();
  for (int g = tid; g < K / GROUP; g += blockDim.x) ag[r * (K / GROUP) + g] = gs[g];
  if (tid == 0) sa[r] = s;
}

__device__ __forceinline__ void imma16832(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(THREADS, 1)
    gemm_a8_kernel(const int8_t* __restrict__ A, const float* __restrict__ sa, const int* __restrict__ Ag,
                   const uint8_t* __restrict__ W, const half* __restrict__ S, const half* __restrict__ Mn,
                   float* __restrict__ C, int N, int K, int kt_per_split) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N, g = lane >> 2, tq = lane & 3;
  const int nb0 = blockIdx.x * (BN / 32);
  const int KT = K / BK, KB = K / 32, G = K / GROUP;
  const int kt0 = blockIdx.y * kt_per_split, kt1 = min(KT, kt0 + kt_per_split), nkt = kt1 - kt0;
  float* Cout = C + static_cast<size_t>(blockIdx.y) * BM * N;

  auto load_stage = [&](int stage, int kt) {
    uint8_t* base = smem + stage * STAGE;
#pragma unroll
    for (int i = 0; i < BM * BK / 16 / THREADS; i++) {  // A: 128 rows x 8 chunks of 16 B, swizzled
      const int idx = tid + i * THREADS, r = idx >> 3, c = idx & 7;
      cp_async16(base + r * BK + ((c ^ (r & 7)) << 4), A + static_cast<size_t>(r) * K + kt * BK + c * 16);
    }
    uint8_t* sb = base + A_STAGE;  // B: per nb, 4 consecutive 512 B units
#pragma unroll
    for (int i = 0; i < B_STAGE / 16 / THREADS; i++) {
      const int idx = tid + i * THREADS, j = idx >> 7, c = idx & 127;
      cp_async16(sb + j * 2048 + c * 16, W + (static_cast<size_t>(nb0 + j) * KB + 4 * kt) * 512 + c * 16);
    }
    half* ss = reinterpret_cast<half*>(sb + B_STAGE);
    if (tid < BN / 8) cp_async16(ss + tid * 8, S + static_cast<size_t>(kt) * N + nb0 * 32 + tid * 8);
    else if (tid < BN / 4) cp_async16(ss + BN + (tid - BN / 8) * 8, Mn + static_cast<size_t>(kt) * N + nb0 * 32 + (tid - BN / 8) * 8);
  };

  float acc[4][4][4] = {};
#pragma unroll
  for (int s = 0; s < STAGES - 1; s++) {
    if (s < nkt) load_stage(s, kt0 + s);
    cp_commit();
  }
  for (int it = 0; it < nkt; it++) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (it + STAGES - 1 < nkt) load_stage((it + STAGES - 1) % STAGES, kt0 + it + STAGES - 1);
    cp_commit();
    const int kt = kt0 + it;
    const uint8_t* base = smem + (it % STAGES) * STAGE;
    const uint8_t* sb = base + A_STAGE + wn * 2048;
    int iacc[4][4][4] = {};
#pragma unroll
    for (int u = 0; u < 4; u++) {  // k32 steps; unit u holds frags (ks, nf) = this step's (b0, b1)
      const uint4 wv = *reinterpret_cast<const uint4*>(sb + u * 512 + lane * 16);
      const uint32_t wd[4] = {wv.x, wv.y, wv.z, wv.w};
      uint32_t R[8];
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const uint32_t t = wd[w] & 0x0F0F0F0Fu, v = (wd[w] >> 4) & 0x0F0F0F0Fu;
        R[2 * w] = __byte_perm(t, v, 0x6420);      // frag 2w: b0 b1 b2 b3
        R[2 * w + 1] = __byte_perm(t, v, 0x7531);  // frag 2w+1
      }
#pragma unroll
      for (int mf = 0; mf < 4; mf++) {
        const int r = wm * 64 + mf * 16 + (lane & 15), c = u * 2 + (lane >> 4);
        uint32_t a[4];
        ldmatrix_x4(a, base + r * BK + ((c ^ (r & 7)) << 4));
#pragma unroll
        for (int nf = 0; nf < 4; nf++) imma16832(iacc[mf][nf], a, R[nf], R[4 + nf]);
      }
    }
    // fold this group: acc += s * I + m * Ag
    const half* ss = reinterpret_cast<const half*>(base + A_STAGE + B_STAGE);
#pragma unroll
    for (int mf = 0; mf < 4; mf++) {
      const int r0 = wm * 64 + mf * 16 + g;
      const float ag0 = static_cast<float>(__ldg(Ag + r0 * G + kt)), ag1 = static_cast<float>(__ldg(Ag + (r0 + 8) * G + kt));
#pragma unroll
      for (int nf = 0; nf < 4; nf++) {
        const int c = wn * 32 + nf * 8 + tq * 2;
        const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(ss + c));
        const float2 m2 = __half22float2(*reinterpret_cast<const half2*>(ss + BN + c));
        acc[mf][nf][0] += s2.x * static_cast<float>(iacc[mf][nf][0]) + m2.x * ag0;
        acc[mf][nf][1] += s2.y * static_cast<float>(iacc[mf][nf][1]) + m2.y * ag0;
        acc[mf][nf][2] += s2.x * static_cast<float>(iacc[mf][nf][2]) + m2.x * ag1;
        acc[mf][nf][3] += s2.y * static_cast<float>(iacc[mf][nf][3]) + m2.y * ag1;
      }
    }
  }
  cp_wait<0>();
#pragma unroll
  for (int mf = 0; mf < 4; mf++) {
    const int row = wm * 64 + mf * 16 + g;
    const float s0 = sa[row], s1 = sa[row + 8];
#pragma unroll
    for (int nf = 0; nf < 4; nf++) {
      const int col = nb0 * 32 + wn * 32 + nf * 8 + tq * 2;
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row) * N + col) = make_float2(acc[mf][nf][0] * s0, acc[mf][nf][1] * s0);
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row + 8) * N + col) = make_float2(acc[mf][nf][2] * s1, acc[mf][nf][3] * s1);
    }
  }
}

}  // namespace

void quant_act(const half* x, int K, int8_t* a, float* sa, int* ag, cudaStream_t st) {
  quant_act_kernel<<<BLK, 256, 0, st>>>(x, K, a, sa, ag);
  CK(cudaGetLastError());
}

void gemm_a8(const int8_t* A, const float* sa, const int* ag, const QLinear& W, float* C, int splits, cudaStream_t st) {
  if (W.bits != 4 || W.N % BN || W.K % BK) {
    fprintf(stderr, "gemm_a8: needs 4-bit weights, N%%128 == 0, K%%128 == 0 (N=%d K=%d bits=%d)\n", W.N, W.K, W.bits);
    exit(1);
  }
  static bool init = false;
  if (!init) {
    CK(cudaFuncSetAttribute(gemm_a8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, STAGE * STAGES));
    init = true;
  }
  const int KT = W.K / BK, per = (KT + splits - 1) / splits;
  gemm_a8_kernel<<<dim3(W.N / BN, splits), THREADS, STAGE * STAGES, st>>>(A, sa, ag, W.w, W.s, W.m, C, W.N, W.K, per);
  CK(cudaGetLastError());
}
