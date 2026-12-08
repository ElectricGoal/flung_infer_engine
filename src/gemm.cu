// Weight-only quantized GEMM at M = 128 on tensor cores (mma.m16n8k16, fp16 x fp16 -> fp32).
// Weights arrive pre-packed per B fragment (tools/convert.py pack_frags), dequantized in registers.
#include <cstdint>

#include "common.h"

namespace {

constexpr int BM = 128, BN = 128, BK = 64, THREADS = 256;
constexpr int WARPS_N = 4;  // 2 x 4 warps, warp tile 64 x 32

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t h2u(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ half2 u2h(uint32_t u) { return *reinterpret_cast<half2*>(&u); }

// (1024 + q) as fp16 -> q*s + m
__device__ __forceinline__ uint32_t deq(uint32_t magic_q, half2 s, half2 m) {
  const half2 k1024 = u2h(0x64006400u);
  return h2u(__hfma2(__hsub2(u2h(magic_q), k1024), s, m));
}

// Bytes of one 32x32 unit per lane: 4-bit -> 16, 8-bit -> 32, 16-bit -> 64.
template <int BITS>
struct Cfg {
  static constexpr int LANE_BYTES = BITS * 4;
  static constexpr int UNIT_BYTES = 32 * LANE_BYTES;
  static constexpr int B_STAGE = (BN / 32) * (BK / 32) * UNIT_BYTES;
  static constexpr int A_STAGE = BM * BK * 2;
  static constexpr int S_STAGE = BITS < 16 ? BN * 2 * 2 : 0;
  static constexpr int STAGE = A_STAGE + B_STAGE + S_STAGE;
  static constexpr int STAGES = BITS == 16 ? 3 : 4;  // 99 KB smem limit on sm_89
};

// B fragments (b01, b23) for 8 frags f = ks*4 + nf of one unit, from this lane's words.
template <int BITS>
__device__ __forceinline__ void decode_unit(const uint32_t* wds, const half2* s2, const half2* m2,
                                            uint32_t (&b)[8][2]) {
  if constexpr (BITS == 16) {
#pragma unroll
    for (int f = 0; f < 8; f++) b[f][0] = wds[2 * f], b[f][1] = wds[2 * f + 1];
  } else if constexpr (BITS == 8) {
#pragma unroll
    for (int f = 0; f < 8; f++) {
      const int nf = f & 3;
      b[f][0] = deq(__byte_perm(wds[f], 0x64646464u, 0x4140), s2[nf], m2[nf]);
      b[f][1] = deq(__byte_perm(wds[f], 0x64646464u, 0x4342), s2[nf], m2[nf]);
    }
  } else {
#pragma unroll
    for (int w = 0; w < 4; w++) {
      const uint32_t x = wds[w];
      const int fa = 2 * w, fb = 2 * w + 1;
      const uint32_t M = 0x000f000fu, MAGIC = 0x64006400u;
      b[fa][0] = deq((x & M) | MAGIC, s2[fa & 3], m2[fa & 3]);
      b[fa][1] = deq(((x >> 4) & M) | MAGIC, s2[fa & 3], m2[fa & 3]);
      b[fb][0] = deq(((x >> 8) & M) | MAGIC, s2[fb & 3], m2[fb & 3]);
      b[fb][1] = deq(((x >> 12) & M) | MAGIC, s2[fb & 3], m2[fb & 3]);
    }
  }
}

template <int BITS>
__global__ void __launch_bounds__(THREADS, 1)
    gemm_kernel(const half* __restrict__ A, const uint8_t* __restrict__ W, const half* __restrict__ S,
                const half* __restrict__ Mn, float* __restrict__ C, int N, int K, int kt_per_split) {
  using G = Cfg<BITS>;
  constexpr int STAGES = G::STAGES;
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / WARPS_N, wn = warp % WARPS_N;
  const int nb0 = blockIdx.x * (BN / 32);  // first 32-col unit of this block
  const int KT = K / BK, KB = K / 32;
  const int kt0 = blockIdx.y * kt_per_split, kt1 = min(KT, kt0 + kt_per_split);
  const int nkt = kt1 - kt0;
  float* Cout = C + static_cast<size_t>(blockIdx.y) * BM * N;

  auto load_stage = [&](int stage, int kt) {
    uint8_t* base = smem + stage * G::STAGE;
    // A: 128 rows x 64 halfs, 16B chunk c of row r stored at c ^ (r & 7)
    half* sa = reinterpret_cast<half*>(base);
#pragma unroll
    for (int i = 0; i < BM * BK / 8 / THREADS; i++) {
      const int idx = tid + i * THREADS, r = idx >> 3, c = idx & 7;
      cp_async16(sa + r * BK + ((c ^ (r & 7)) << 3), A + static_cast<size_t>(r) * K + kt * BK + c * 8);
    }
    // B: units (nb, kb) for nb in block, kb = 2*kt, 2*kt+1 (contiguous in global per nb)
    uint8_t* sb = base + G::A_STAGE;
    constexpr int CH_PER_NB = 2 * G::UNIT_BYTES / 16;
    for (int idx = tid; idx < (BN / 32) * CH_PER_NB; idx += THREADS) {
      const int j = idx / CH_PER_NB, c = idx % CH_PER_NB;
      const uint8_t* src = W + (static_cast<size_t>(nb0 + j) * KB + 2 * kt) * G::UNIT_BYTES + c * 16;
      cp_async16(sb + j * 2 * G::UNIT_BYTES + c * 16, src);
    }
    if constexpr (BITS < 16) {
      half* ss = reinterpret_cast<half*>(sb + G::B_STAGE);
      const int g = kt * BK / GROUP;
      if (tid < BN / 8) cp_async16(ss + tid * 8, S + static_cast<size_t>(g) * N + nb0 * 32 + tid * 8);
      else if (tid < BN / 4) cp_async16(ss + BN + (tid - BN / 8) * 8, Mn + static_cast<size_t>(g) * N + nb0 * 32 + (tid - BN / 8) * 8);
    }
  };

  float acc[4][4][4] = {};  // [mf][nf][4]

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

    const uint8_t* base = smem + (it % STAGES) * G::STAGE;
    const half* sa = reinterpret_cast<const half*>(base);
    const uint8_t* sb = base + G::A_STAGE + wn * 2 * G::UNIT_BYTES;
    half2 s2[4], m2[4];
    if constexpr (BITS < 16) {
      const half* ss = reinterpret_cast<const half*>(base + G::A_STAGE + G::B_STAGE);
#pragma unroll
      for (int nf = 0; nf < 4; nf++) {
        const int col = wn * 32 + nf * 8 + (lane >> 2);
        s2[nf] = __half2half2(ss[col]);
        m2[nf] = __half2half2(ss[BN + col]);
      }
    }
#pragma unroll
    for (int u = 0; u < 2; u++) {  // two 32-k units per tile
      uint32_t wds[BITS];
      const uint4* src = reinterpret_cast<const uint4*>(sb + u * G::UNIT_BYTES + lane * G::LANE_BYTES);
#pragma unroll
      for (int i = 0; i < BITS / 4; i++) reinterpret_cast<uint4*>(wds)[i] = src[i];
      uint32_t b[8][2];
      decode_unit<BITS>(wds, s2, m2, b);
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const int kchunk = u * 4 + ks * 2 + (lane >> 4);  // 16B chunk within the 64-wide row
#pragma unroll
        for (int mf = 0; mf < 4; mf++) {
          const int r = wm * 64 + mf * 16 + (lane & 15);
          uint32_t a[4];
          ldmatrix_x4(a, sa + r * BK + ((kchunk ^ (r & 7)) << 3));
#pragma unroll
          for (int nf = 0; nf < 4; nf++) mma16816(acc[mf][nf], a, b[ks * 4 + nf][0], b[ks * 4 + nf][1]);
        }
      }
    }
  }
  cp_wait<0>();

  const int g = lane >> 2, tq = lane & 3;
#pragma unroll
  for (int mf = 0; mf < 4; mf++)
#pragma unroll
    for (int nf = 0; nf < 4; nf++) {
      const int row = wm * 64 + mf * 16 + g, col = nb0 * 32 + wn * 32 + nf * 8 + tq * 2;
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row) * N + col) = make_float2(acc[mf][nf][0], acc[mf][nf][1]);
      *reinterpret_cast<float2*>(Cout + static_cast<size_t>(row + 8) * N + col) = make_float2(acc[mf][nf][2], acc[mf][nf][3]);
    }
}

template <int BITS>
void launch(const half* A, const QLinear& W, float* C, int splits, cudaStream_t st) {
  constexpr int smem = Cfg<BITS>::STAGE * Cfg<BITS>::STAGES;
  static bool init = false;
  if (!init) {
    CK(cudaFuncSetAttribute(gemm_kernel<BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    init = true;
  }
  const int KT = W.K / BK;
  const int per = (KT + splits - 1) / splits;
  dim3 grid(W.N / BN, splits);
  gemm_kernel<BITS><<<grid, THREADS, smem, st>>>(A, W.w, W.s, W.m, C, W.N, W.K, per);
  CK(cudaGetLastError());
}

}  // namespace

void gemm(const half* A, const QLinear& W, float* C, int splits, cudaStream_t st) {
  if (W.N % BN || W.K % GROUP) {
    fprintf(stderr, "gemm: unsupported shape N=%d K=%d\n", W.N, W.K);
    exit(1);
  }
  switch (W.bits) {
    case 4: launch<4>(A, W, C, splits, st); break;
    case 8: launch<8>(A, W, C, splits, st); break;
    case 16: launch<16>(A, W, C, splits, st); break;
    default: fprintf(stderr, "gemm: bits=%d\n", W.bits); exit(1);
  }
}
