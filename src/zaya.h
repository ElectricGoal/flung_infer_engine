// ZAYA1.5-8B-Diffusion: CCA attention + top-1 MoE, with single-forward self-speculative decoding (draft heads).
// Kernels in zaya_kernels.cu, the model and the decoding loop in zaya_engine.cu. Linears reuse gemm_orbit.cu (Orbit W4A4)
// and gemm.cu (int8 head); the engine file is the FLUNGENG v1 format written by tools/convert_zaya.py.
#pragma once
#include <string>
#include <vector>

#include "common.h"
#include "weights.h"

namespace zaya {

constexpr int ZD = 2048, NQ = 8, NKV = 2, HDZ = 128, QK = (NQ + NKV) * HDZ, QKV = QK + 2 * HDZ, ROT = 64;
constexpr int RH = 256, NE = 16, FFZ = 2048, MAXM = 128, CANVAS = 16;

// Per-row metadata of one forward, uploaded once per pass. Conv/delayed-value sources (prev1 = the token before, prev2 = two
// before): >= 0 a row of this pass, -1 / -2 the newest / older committed token of the layer state. Keys visible to row r:
// cache index j < lim[r], or lo[r] <= j < hi[r] (the canvas block, bidirectional).
struct RowMeta {
  int n;
  int ids[MAXM], pos[MAXM], slot[MAXM], prev1[MAXM], prev2[MAXM], lim[MAXM], lo[MAXM], hi[MAXM];
};

struct LayerW {
  const float *ln1, *ln2, *dw, *dw_b, *g, *g_b, *temp, *res1, *res2;
  const float *rdown, *down_b, *eda, *rnorm, *fc1_t, *fc1_b, *fc2_t, *fc2_b, *out_t, *rbias;
  QLinear qkv, o, gate_up[NE], down[NE];
};

void embed_rows(const RowMeta* m, int M, const int8_t* Eq, const float* Es, const float* bias, const float* scale, float* h,
                cudaStream_t st);
// out[i] = rmsnorm(h[map ? map[i] : i]) * w, fp16
void rmsnorm_rows(const float* h, const int* map, int M, const float* w, float eps, half* out, cudaStream_t st);
// C: [128][QKV] qkv projection; state: [2][QKV] of this layer; writes Q [M][NQ*HDZ], K/V cache rows, and keeps C's rows in xq.
// rope: [position][ROT / 2] {cos, sin}
void cca(const float* C, const float* state, const RowMeta* m, int M, const LayerW& w, const float2* rope, half* Q, half* Kc, half* Vc,
         int cap, float* xq, float* G, cudaStream_t st);  // G: [128][QK] scratch
void attention_zaya(const half* Q, const half* Kc, const half* Vc, int cap, const RowMeta* m, int M, half* O, cudaStream_t st);
// C[0] += C[1..splits) for the first M rows (gemm.cu split-K partial sums of [128][N])
void sum_splits(float* C, int splits, int M, int N, cudaStream_t st);
// h = (y + hb) * hs + (h + rb) * rs, rs4 = [hb, hs, rb, rs]
void residual_scale(float* h, const float* y, const float* rs4, int M, cudaStream_t st);
// router of one layer on x (post-attention norm output); rs: router state [M][RH] in/out (EDA), replaced by this layer's
// down projection (+ EDA); writes expert (-1 = skip) and prob
void router(const half* x, int M, const LayerW& w, bool eda, float* rs, int* expert, float* prob, float eps, cudaStream_t st);
// MoE combine: U[r] = Ue[expert r][r]; h = residual scale of (prob * Ce[expert r][r]); expert -1 (skip) gives 0
void select_rows(const half* Ue, const int* expert, int M, half* U, cudaStream_t st);
void moe_residual(float* h, const float* Ce, const int* expert, const float* prob, const float* rs4, int M, cudaStream_t st);
// state[l] := (src0, src1) for every layer, sources coded like RowMeta::prev1 (xq rows or the old state)
void commit_state(float* state, const float* xq, int L, int src0, int src1, cudaStream_t st);
void argmax_rows(const float* logits, int V, int M, int* out, cudaStream_t st);
// one draft step: z = base[row] + w1[prev] @ w2, key = max over v of (z, lowest v); prev = prev_tok, or the result of keys[step-1]
// toks: sampled drafts (prev = toks[step - 1] instead of the argmax key); z_out: the logits times zscale (calibrated draft logits)
void draft_step(const float* base, int V, const half* w1, const int8_t* w2q, const float* w2s, int prev_tok, unsigned long long* keys, int step,
                cudaStream_t st, const int* toks = nullptr, float* z_out = nullptr, float zscale = 1.f);
// sampling (temperature > 0): uniforms come from the host RNG, one per row
struct Uniforms {
  float u[32];
};
void softmax_topp(const float* logits, int V, int M, float temperature, float top_p, float* probs, cudaStream_t st);
void sample_rows(const float* w, int V, int M, const Uniforms& u, int* out, cudaStream_t st);
// r[i] = sum_x max(c[i] Mb[i](x) - Ms[i](x), 0) for rows i < n; res (n = 1): that residual row itself
void residual_mass(const float* Mb, const float* Ms, int V, int n, const Uniforms& c, float* r, float* res, cudaStream_t st);
void pick(const float* rows, int V, const int* toks, int n, float* out, cudaStream_t st);  // out[i] = rows[i][toks[i]]
struct Cfg {
  int max_new = 2048;
  float temperature = 0.f, top_p = 1.f;  // temperature 0: greedy
  unsigned long long seed = 1973;
  bool spec = true;
  int drafts = 7;
};

struct Result {
  std::vector<int> ids;
  int forwards = 0, accepted = 0;
  double prefill_ms = 0, decode_ms = 0;
};

class Engine {
 public:
  Engine(const std::string& path, int ctx);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  Result generate(const std::vector<int>& prompt, const Cfg& cfg);
  // teacher forcing: logits of every position of ids (no speculation), to compare with the Python reference
  std::vector<float> score(const std::vector<int>& ids, int last);
  double vram_used_mb() const;
  double weights_mb() const { return w_.bytes() / 1e6; }
  int vocab() const { return V_; }

 private:
  void forward(const RowMeta& m, int nhead, const int* head_rows, int ncanvas, const int* canvas_rows);
  int L_ = 0, V_ = 0, cap_ = 0;
  float eps_ = 1e-5f, theta_ = 5e6f;
  std::vector<int> eos_;
  Weights w_;
  std::vector<LayerW> lw_;
  QLinear head_, dout_;
  const int8_t* eq_ = nullptr;
  const float *es_ = nullptr, *in_scale_ = nullptr, *in_bias_ = nullptr, *final_norm_ = nullptr;
  const half* w1_ = nullptr;
  const int8_t* w2q_ = nullptr;
  const float* w2s_ = nullptr;
  float2* rope_ = nullptr;
  cudaStream_t st_ = nullptr;
  // device buffers
  RowMeta* meta_ = nullptr;
  int* map_ = nullptr;
  float *h_ = nullptr, *C_ = nullptr, *G_ = nullptr, *state_ = nullptr, *xq_ = nullptr, *rs_ = nullptr, *prob_ = nullptr;
  float *logits_ = nullptr, *dlogits_ = nullptr, *Ce_ = nullptr, *probs_ = nullptr, *dz_ = nullptr, *dprobs_ = nullptr, *tmp_ = nullptr,
        *small_ = nullptr;
  half *x_ = nullptr, *X_ = nullptr, *U_ = nullptr, *Ue_ = nullptr, *Q_ = nullptr, *O_ = nullptr, *Kc_ = nullptr, *Vc_ = nullptr;
  int *expert_ = nullptr, *amax_ = nullptr, *dtok_ = nullptr;
  unsigned long long* keys_ = nullptr;
  OrbitScratch ob_{};
  RowMeta* hmeta_ = nullptr;  // pinned
  int* hexp_ = nullptr;       // pinned
};

}  // namespace zaya
