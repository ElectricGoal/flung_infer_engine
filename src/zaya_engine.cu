// ZAYA1.5-8B-Diffusion: the model as a sequence of kernel calls, and the decoding loops (plain autoregressive, and the
// single-forward self-speculative pass of vLLM's single_forward: 1 + K causal verify rows and 16 mask rows per forward).
// The routed experts are chosen on the device and read back once per layer (host sync). The expert input is rotated and
// quantized once; each expert that has tokens runs its GEMMs over all rows, and each row keeps its own expert's output.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>

#include "zaya.h"

namespace zaya {
namespace {
constexpr int ATTN_SPLITS = 4;  // K splits of the int8 attention GEMMs (N = 1536 / 2048 is only 12 / 16 column tiles)
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
template <class T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CK(cudaMalloc(&p, n * sizeof(T)));
  CK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}
}  // namespace

Engine::Engine(const std::string& path, int ctx) : w_(path, [](const std::string&) { return true; }) {
  const Json& cfg = w_.config();
  if (!cfg.has("model") || cfg["model"].str != "zaya") throw std::runtime_error("not a ZAYA engine file");
  if (cfg["d_model"].i() != ZD || cfg["n_heads"].i() != NQ || cfg["n_kv_heads"].i() != NKV || cfg["head_dim"].i() != HDZ ||
      cfg["n_experts"].i() != NE || cfg["rotary_dim"].i() != ROT || cfg["block_size"].i() != CANVAS)
    throw std::runtime_error("unsupported ZAYA dims");
  L_ = static_cast<int>(cfg["depth"].i());
  V_ = static_cast<int>(cfg["vocab_size"].i());
  eps_ = static_cast<float>(cfg["rms_eps"].num);
  theta_ = static_cast<float>(cfg["rope_theta"].num);
  for (const Json& e : cfg["eos"].arr) eos_.push_back(static_cast<int>(e.num));
  eq_ = w_.as<int8_t>("embed.q");
  es_ = w_.as<float>("embed.s");
  in_scale_ = w_.as<float>("in_scale");
  in_bias_ = w_.as<float>("in_bias");
  final_norm_ = w_.as<float>("final_norm");
  head_ = w_.linear("head");
  dout_ = w_.linear("draft.out");
  head_.acc16 = dout_.acc16 = getenv("ZAYA_HEAD_ACC32") == nullptr;  // fp16 accumulation per 64-k tile, as FLUNG's head
  w1_ = w_.as<half>("draft.w1");
  w2q_ = w_.as<int8_t>("draft.w2q");
  w2s_ = w_.as<float>("draft.w2s");
  for (int l = 0; l < L_; l++) {
    const std::string p = "layers." + std::to_string(l) + ".";
    LayerW w;
    auto f = [&](const char* n) { return w_.as<float>(p + n); };
    w.ln1 = f("ln1"), w.ln2 = f("ln2"), w.dw = f("conv.dw"), w.dw_b = f("conv.dw_b"), w.g = f("conv.g"), w.g_b = f("conv.g_b");
    w.temp = f("temp"), w.res1 = f("res1"), w.res2 = f("res2");
    w.rdown = f("router.down"), w.down_b = f("router.down_b"), w.eda = f("router.eda"), w.rnorm = f("router.norm");
    w.fc1_t = f("router.fc1_t"), w.fc1_b = f("router.fc1_b"), w.fc2_t = f("router.fc2_t"), w.fc2_b = f("router.fc2_b");
    w.out_t = f("router.out_t"), w.rbias = f("router.bias");
    w.qkv = w_.linear(p + "qkv");
    w.o = w_.linear(p + "o");
    for (int e = 0; e < NE; e++) {
      w.gate_up[e] = w_.linear(p + "e" + std::to_string(e) + ".gate_up");
      w.down[e] = w_.linear(p + "e" + std::to_string(e) + ".down");
    }
    if (!w.gate_up[0].orbit || !w.down[0].orbit || w.qkv.orbit != w.o.orbit) throw std::runtime_error("unsupported ZAYA linears");
    w.qkv.acc16 = w.o.acc16 = getenv("ZAYA_ATTN_ACC32") == nullptr;  // int8 attention: fp16 accumulation per 64-k tile
    lw_.push_back(w);
  }
  cap_ = (ctx + 2 * CANVAS + 63) / 64 * 64;
  {  // RoPE as transformers computes it: inv_freq and position * inv_freq in fp32, cos / sin of that (here in double)
    std::vector<float2> rope(static_cast<size_t>(cap_ + 2 * CANVAS) * (ROT / 2));
    for (int p = 0; p < cap_ + 2 * CANVAS; p++)
      for (int j = 0; j < ROT / 2; j++) {
        const float inv = static_cast<float>(1.0 / std::pow(static_cast<double>(theta_), (2.0 * j) / ROT));
        const double a = static_cast<double>(static_cast<float>(p) * inv);
        rope[static_cast<size_t>(p) * (ROT / 2) + j] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
      }
    rope_ = dalloc<float2>(rope.size());
    CK(cudaMemcpy(rope_, rope.data(), rope.size() * sizeof(float2), cudaMemcpyHostToDevice));
  }
  CK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
  meta_ = dalloc<RowMeta>(1);
  map_ = dalloc<int>(2 * MAXM);
  h_ = dalloc<float>(MAXM * ZD);
  C_ = dalloc<float>(ATTN_SPLITS * MAXM * ZD);
  state_ = dalloc<float>(static_cast<size_t>(L_) * 2 * QKV);
  xq_ = dalloc<float>(static_cast<size_t>(L_) * MAXM * QKV);
  rs_ = dalloc<float>(MAXM * RH);
  G_ = dalloc<float>(MAXM * QK);
  prob_ = dalloc<float>(MAXM);
  logits_ = dalloc<float>(static_cast<size_t>(MAXM) * V_);
  dlogits_ = dalloc<float>(static_cast<size_t>(MAXM) * V_);
  Ce_ = dalloc<float>(static_cast<size_t>(NE) * MAXM * ZD);
  Ue_ = dalloc<half>(static_cast<size_t>(NE) * MAXM * FFZ);
  x_ = dalloc<half>(MAXM * ZD);
  X_ = dalloc<half>(MAXM * ZD);
  U_ = dalloc<half>(MAXM * FFZ);
  Q_ = dalloc<half>(MAXM * NQ * HDZ);
  O_ = dalloc<half>(MAXM * NQ * HDZ);
  Kc_ = dalloc<half>(static_cast<size_t>(L_) * NKV * cap_ * HDZ);
  Vc_ = dalloc<half>(static_cast<size_t>(L_) * NKV * cap_ * HDZ);
  expert_ = dalloc<int>(MAXM);
  amax_ = dalloc<int>(MAXM);
  keys_ = dalloc<unsigned long long>(16);
  probs_ = dalloc<float>(static_cast<size_t>(CANVAS) * V_);
  dz_ = dalloc<float>(static_cast<size_t>(CANVAS) * V_);
  dprobs_ = dalloc<float>(static_cast<size_t>(CANVAS) * V_);
  tmp_ = dalloc<float>(V_);
  small_ = dalloc<float>(64);
  dtok_ = dalloc<int>(CANVAS);
  ob_.a = dalloc<uint32_t>(ZD * 128 / 4);  // int8 activations at K = 2048 (int4 needs half)
  ob_.x = dalloc<float2>(MAXM);
  CK(cudaMallocHost(&hmeta_, sizeof(RowMeta) + 2 * MAXM * sizeof(int)));
  CK(cudaMallocHost(&hexp_, MAXM * sizeof(int) + 16 * sizeof(unsigned long long)));
}

Engine::~Engine() {
  for (void* p : std::initializer_list<void*>{meta_, map_, h_, C_, state_, xq_, rs_, prob_, logits_, dlogits_, x_, X_, U_, Q_, O_,
                                              Kc_, Vc_, expert_, amax_, keys_, ob_.a, ob_.x, Ce_, Ue_, probs_, dz_, dprobs_, tmp_, small_, dtok_, rope_})
    cudaFree(p);
  cudaFreeHost(hmeta_);
  cudaFreeHost(hexp_);
  cudaStreamDestroy(st_);
}

double Engine::vram_used_mb() const {
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  return (tot - fr) / 1e6;
}

// One forward over m.n rows. Final norm + tied head on head_rows (-> logits_ rows 0..), + draft output layer on
// canvas_rows (-> dlogits_ rows 0..).
void Engine::forward(const RowMeta& m, int nhead, const int* head_rows, int ncanvas, const int* canvas_rows) {
  const int M = m.n;
  if (M < 1 || M > MAXM || nhead + ncanvas > 2 * MAXM) throw std::runtime_error("bad row count");
  memcpy(hmeta_, &m, sizeof(RowMeta));
  int* maps = reinterpret_cast<int*>(hmeta_ + 1);
  std::copy(head_rows, head_rows + nhead, maps);
  std::copy(canvas_rows, canvas_rows + ncanvas, maps + MAXM);
  CK(cudaMemcpyAsync(meta_, hmeta_, sizeof(RowMeta), cudaMemcpyHostToDevice, st_));
  CK(cudaMemcpyAsync(map_, maps, 2 * MAXM * sizeof(int), cudaMemcpyHostToDevice, st_));
  static const bool prof = getenv("ZAYA_PROFILE") != nullptr;  // host-timed sections with a sync after each (slower)
  static double tsec[10] = {};
  static int tn = 0;
  auto tick = [&](int i, Clock::time_point& t) {
    if (!prof) return;
    CK(cudaStreamSynchronize(st_));
    tsec[i] += ms_since(t);
    t = Clock::now();
  };
  auto tp = Clock::now();
  embed_rows(meta_, M, eq_, es_, in_bias_, in_scale_, h_, st_);
  const size_t kvl = static_cast<size_t>(NKV) * cap_ * HDZ;
  for (int l = 0; l < L_; l++) {
    const LayerW& w = lw_[l];
    rmsnorm_rows(h_, nullptr, M, w.ln1, eps_, x_, st_);
    if (w.qkv.orbit) {
      orbit_prep(x_, w.qkv, ob_, st_, M);
      orbit_gemm(w.qkv, ob_, C_, 1, false, st_, M);
    } else {
      gemm(x_, w.qkv, C_, ATTN_SPLITS, st_);
      sum_splits(C_, ATTN_SPLITS, M, QKV, st_);
    }
    tick(5, tp);
    cca(C_, state_ + static_cast<size_t>(l) * 2 * QKV, meta_, M, w, rope_, Q_, Kc_ + l * kvl, Vc_ + l * kvl, cap_,
        xq_ + static_cast<size_t>(l) * MAXM * QKV, G_, st_);
    tick(6, tp);
    attention_zaya(Q_, Kc_ + l * kvl, Vc_ + l * kvl, cap_, meta_, M, O_, st_);
    tick(7, tp);
    if (w.o.orbit) {
      orbit_prep(O_, w.o, ob_, st_, M);
      orbit_gemm(w.o, ob_, C_, 1, false, st_, M);
    } else {
      gemm(O_, w.o, C_, ATTN_SPLITS, st_);
      sum_splits(C_, ATTN_SPLITS, M, ZD, st_);
    }
    residual_scale(h_, C_, w.res1, M, st_);
    tick(0, tp);
    rmsnorm_rows(h_, nullptr, M, w.ln2, eps_, x_, st_);
    router(x_, M, w, l > 0, rs_, expert_, prob_, eps_, st_);
    tick(8, tp);
    CK(cudaMemcpyAsync(hexp_, expert_, M * sizeof(int), cudaMemcpyDeviceToHost, st_));
    orbit_prep(x_, w.gate_up[0], ob_, st_, M);  // every expert of a layer shares the rotation of its input
    CK(cudaStreamSynchronize(st_));
    tick(1, tp);
    bool used[NE] = {};
    for (int r = 0; r < M; r++)
      if (hexp_[r] >= 0) used[hexp_[r]] = true;
    for (int e = 0; e < NE; e++)
      if (used[e]) orbit_gemm(w.gate_up[e], ob_, Ue_ + static_cast<size_t>(e) * MAXM * FFZ, 1, true, st_, M);
    select_rows(Ue_, expert_, M, U_, st_);
    orbit_prep(U_, w.down[0], ob_, st_, M);
    for (int e = 0; e < NE; e++)
      if (used[e]) orbit_gemm(w.down[e], ob_, Ce_ + static_cast<size_t>(e) * MAXM * ZD, 1, false, st_, M);
    moe_residual(h_, Ce_, expert_, prob_, w.res2, M, st_);
    tick(2, tp);
  }
  if (nhead) {
    rmsnorm_rows(h_, map_, nhead, final_norm_, eps_, x_, st_);
    if (head_.orbit) {
      orbit_prep(x_, head_, ob_, st_, nhead);
      orbit_gemm(head_, ob_, logits_, 1, false, st_, nhead);
    } else {
      gemm(x_, head_, logits_, 1, st_);
    }
    tick(3, tp);
  }
  if (ncanvas) {
    rmsnorm_rows(h_, map_ + MAXM, ncanvas, final_norm_, eps_, X_, st_);
    if (dout_.orbit) {
      orbit_prep(X_, dout_, ob_, st_, ncanvas);
      orbit_gemm(dout_, ob_, dlogits_, 1, false, st_, ncanvas);
    } else {
      gemm(X_, dout_, dlogits_, 1, st_);
    }
    tick(4, tp);
  }
  if (prof && ++tn % 4 == 0)
    fprintf(stderr, "profile, ms per forward over %d: qkv %.2f, cca %.2f, attention %.2f, o+residual %.2f, norm+router %.2f, "
            "expert prep+sync %.2f, experts %.2f, head %.2f, draft head %.2f\n", tn, tsec[5] / tn, tsec[6] / tn, tsec[7] / tn,
            tsec[0] / tn, tsec[8] / tn, tsec[1] / tn, tsec[2] / tn, tsec[3] / tn, tsec[4] / tn);
}

namespace {
// rows [n0, n0 + n) of a causal run at positions pos0.. continuing the committed sequence (state = its last two tokens)
void causal_rows(RowMeta& m, const int* ids, int n, int pos0) {
  for (int i = 0; i < n; i++) {
    const int r = m.n + i;
    m.ids[r] = ids[i], m.pos[r] = pos0 + i, m.slot[r] = pos0 + i, m.lim[r] = pos0 + i + 1, m.lo[r] = m.hi[r] = 0;
    m.prev1[r] = i >= 1 ? r - 1 : -1;
    m.prev2[r] = i >= 2 ? r - 2 : (i == 1 ? -1 : -2);
  }
  m.n += n;
}
// 16 mask rows after anchor row `anchor` (position A): positions A+1.., cache slots slot0.., they see keys 0..A and each other
void canvas_rows(RowMeta& m, int anchor, int mask_id, int slot0) {
  const int A = m.pos[anchor];
  for (int j = 0; j < CANVAS; j++) {
    const int r = m.n + j;
    m.ids[r] = mask_id, m.pos[r] = A + 1 + j, m.slot[r] = slot0 + j, m.lim[r] = A + 1, m.lo[r] = slot0, m.hi[r] = slot0 + CANVAS;
    m.prev1[r] = j == 0 ? anchor : r - 1;
    m.prev2[r] = j == 0 ? m.prev1[anchor] : (j == 1 ? anchor : r - 2);
  }
  m.n += CANVAS;
}
}  // namespace

std::vector<float> Engine::score(const std::vector<int>& ids, int) {
  const int n = static_cast<int>(ids.size());
  if (n > MAXM) throw std::runtime_error("score: at most 128 tokens");
  CK(cudaMemsetAsync(state_, 0, sizeof(float) * L_ * 2 * QKV, st_));
  RowMeta m{};
  causal_rows(m, ids.data(), n, 0);
  std::vector<int> hr(n);
  for (int i = 0; i < n; i++) hr[i] = i;
  forward(m, n, hr.data(), 0, nullptr);
  std::vector<float> out(static_cast<size_t>(n) * V_);
  CK(cudaMemcpyAsync(out.data(), logits_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, st_));
  CK(cudaStreamSynchronize(st_));
  return out;
}

Result Engine::generate(const std::vector<int>& prompt, const Cfg& cfg) {
  const int len = static_cast<int>(prompt.size()), K = cfg.spec ? cfg.drafts : 0;
  if (len < 1 || K < 0 || K > CANVAS - 1 || len + cfg.max_new + K + 2 * CANVAS > cap_)
    throw std::runtime_error("prompt empty or too long for the context, or bad draft count");
  const int mask_id = static_cast<int>(w_.config()["mask_token_id"].i());
  const float dscale = 1.f / static_cast<float>(w_.config()["draft_temperature_scale"].num);
  const bool greedy = !(cfg.temperature > 0.f);
  std::mt19937_64 rng(cfg.seed);
  auto unif = [&] { return 1.f - std::uniform_real_distribution<float>(0.f, 1.f)(rng); };  // (0, 1]
  auto is_eos = [&](int t) { return std::find(eos_.begin(), eos_.end(), t) != eos_.end(); };
  auto fetch = [&](const void* src, size_t bytes) {
    CK(cudaMemcpyAsync(hexp_, src, bytes, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    return hexp_;
  };
  // one token from logits row `row` (greedy: argmax; else temperature + top-p)
  auto sample_target = [&](int row) {
    if (greedy) {
      argmax_rows(logits_ + static_cast<size_t>(row) * V_, V_, 1, amax_, st_);
    } else {
      softmax_topp(logits_ + static_cast<size_t>(row) * V_, V_, 1, cfg.temperature, cfg.top_p, probs_, st_);
      Uniforms u{};
      u.u[0] = unif();
      sample_rows(probs_, V_, 1, u, amax_, st_);
    }
    return fetch(amax_, sizeof(int))[0];
  };
  Result res;
  CK(cudaMemsetAsync(state_, 0, sizeof(float) * L_ * 2 * QKV, st_));
  auto t0 = Clock::now();
  // prefill in chunks; the last one also carries the canvas when speculating
  const int chunk = MAXM - CANVAS;
  RowMeta m{};
  int last = 0;
  for (int s = 0; s < len; s += chunk) {
    const int n = std::min(chunk, len - s);
    const bool fin = s + n == len;
    m = RowMeta{};
    causal_rows(m, prompt.data() + s, n, s);
    if (fin && K) canvas_rows(m, n - 1, mask_id, len);
    last = n - 1;
    std::vector<int> cr(CANVAS);
    for (int j = 0; j < CANVAS; j++) cr[j] = n + j;
    forward(m, fin ? 1 : 0, &last, fin && K ? CANVAS : 0, cr.data());
    commit_state(state_, xq_, L_, n >= 2 ? n - 2 : -1, n - 1, st_);
  }
  int t = sample_target(0), A = len, a = 0;
  res.prefill_ms = ms_since(t0);
  t0 = Clock::now();
  res.ids.push_back(t);
  std::vector<int> d(K);
  // K drafts from canvas rows acc+1+i (clamped), Markov chain from t; sampled drafts keep their distributions in dprobs_
  double draft_ms = 0;
  auto draft = [&](int acc) {
    const auto td = Clock::now();
    CK(cudaMemsetAsync(keys_, 0, K * sizeof(unsigned long long), st_));
    for (int i = 0; i < K; i++) {
      const float* base = dlogits_ + static_cast<size_t>(std::min(acc + 1 + i, CANVAS - 1)) * V_;
      if (greedy) {
        draft_step(base, V_, w1_, w2q_, w2s_, t, keys_, i, st_);
        continue;
      }
      float* z = dz_ + static_cast<size_t>(i) * V_;
      draft_step(base, V_, w1_, w2q_, w2s_, t, keys_, i, st_, dtok_, z, dscale);
      softmax_topp(z, V_, 1, cfg.temperature, 1.f, dprobs_ + static_cast<size_t>(i) * V_, st_);
      Uniforms u{};
      u.u[0] = unif();
      sample_rows(dprobs_ + static_cast<size_t>(i) * V_, V_, 1, u, dtok_ + i, st_);
    }
    if (greedy) {
      const auto* k = reinterpret_cast<const unsigned long long*>(fetch(keys_, K * sizeof(unsigned long long)));
      for (int i = 0; i < K; i++) d[i] = static_cast<int>(0xffffffffu - static_cast<uint32_t>(k[i]));
    } else {
      const int* k = fetch(dtok_, K * sizeof(int));
      std::copy(k, k + K, d.begin());
    }
    draft_ms += ms_since(td);
  };
  // block verification (Sun et al. 2024, vLLM's "block" rejection sampler): accepted count tau, and the token after them
  auto verify_sampled = [&](int& tau) {
    softmax_topp(logits_, V_, K + 1, cfg.temperature, cfg.top_p, probs_, st_);
    pick(probs_, V_, dtok_, K, small_, st_);
    pick(dprobs_, V_, dtok_, K, small_ + 16, st_);
    std::vector<float> pv(K);
    {
      const float* f = reinterpret_cast<const float*>(fetch(small_, 32 * sizeof(float)));
      float prev = 1.f;
      for (int i = 0; i < K; i++) pv[i] = prev = std::min(1.f, prev * f[i] / f[16 + i]);
    }
    std::vector<float> r(K, 0.f);
    if (K > 1) {
      Uniforms c{};
      for (int i = 0; i + 1 < K; i++) c.u[i] = pv[i];
      residual_mass(probs_ + V_, dprobs_ + V_, V_, K - 1, c, small_, nullptr, st_);
      const float* f = reinterpret_cast<const float*>(fetch(small_, (K - 1) * sizeof(float)));
      for (int i = 1; i < K; i++) r[i] = f[i - 1];
    }
    tau = 0;
    for (int i = 0; i < K; i++) {
      float h = pv[i];
      if (i < K - 1) {
        const float den = r[i + 1] + 1.f - pv[i];
        h = den > 0.f ? r[i + 1] / den : 1.f;
      }
      if (unif() <= h) tau = i + 1;
    }
    Uniforms u{};
    u.u[0] = unif();
    const float* row = probs_ + static_cast<size_t>(tau) * V_;
    if (tau < K) {
      Uniforms c{};
      c.u[0] = tau ? pv[tau - 1] : 1.f;
      residual_mass(row, dprobs_ + static_cast<size_t>(tau) * V_, V_, 1, c, small_, tmp_, st_);
      if (reinterpret_cast<const float*>(fetch(small_, sizeof(float)))[0] > 0.f) row = tmp_;
    }
    sample_rows(row, V_, 1, u, amax_, st_);
    return fetch(amax_, sizeof(int))[0];
  };
  if (K) draft(0);
  while (!is_eos(t) && static_cast<int>(res.ids.size()) < cfg.max_new) {
    m = RowMeta{};
    std::vector<int> v(1 + K);
    v[0] = t;
    std::copy(d.begin(), d.end(), v.begin() + 1);
    causal_rows(m, v.data(), 1 + K, A);
    std::vector<int> hr(1 + K), cr(CANVAS);
    for (int i = 0; i <= K; i++) hr[i] = i;
    if (K) {
      canvas_rows(m, 0, mask_id, A + K + 1);
      for (int j = 0; j < CANVAS; j++) cr[j] = K + 1 + j;
    }
    forward(m, 1 + K, hr.data(), K ? CANVAS : 0, cr.data());
    res.forwards++;
    int next;
    if (greedy) {
      argmax_rows(logits_, V_, 1 + K, amax_, st_);
      const int* g = fetch(amax_, (1 + K) * sizeof(int));
      for (a = 0; a < K && g[a] == d[a]; a++) {
      }
      next = g[a];
    } else if (K) {
      next = verify_sampled(a);
    } else {
      a = 0;
      next = sample_target(0);
    }
    commit_state(state_, xq_, L_, a >= 1 ? a - 1 : -1, a, st_);
    bool stop = false;
    for (int i = 0; i < a && !stop; i++) {
      res.ids.push_back(d[i]);
      stop = is_eos(d[i]) || static_cast<int>(res.ids.size()) >= cfg.max_new;
    }
    res.accepted += a;
    if (stop) break;
    t = next;
    res.ids.push_back(t);
    A += a + 1;
    if (K && !is_eos(t)) draft(a);
  }
  CK(cudaStreamSynchronize(st_));
  res.decode_ms = ms_since(t0);
  if (getenv("ZAYA_PROFILE")) fprintf(stderr, "drafting %.2f ms per forward\n", draft_ms / std::max(1, res.forwards));
  return res;
}

}  // namespace zaya
