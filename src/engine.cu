// Engine: weight loading, the 34-block forward (captured as CUDA graphs), and the sampler loop of
// generation_flung.py (prefill on the 128 grid, SDE backtrack, self-conditioning, early stop, clean re-run).
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

#include "json.h"
#include "ops.h"

namespace {

constexpr int SPLIT_QKV = 2, SPLIT_PROJ = 4, SPLIT_MLP0 = 1, SPLIT_MLP2 = 5, SPLIT_SCP = 4;
constexpr int NUCLEUS_CAP = 16384;
constexpr int ROPE_MAX = 16384 + 2 * BLK;

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

template <typename T>
T* dalloc(size_t n) {
  void* p = nullptr;
  CK(cudaMalloc(&p, n * sizeof(T)));
  CK(cudaMemset(p, 0, n * sizeof(T)));
  return static_cast<T*>(p);
}

}  // namespace

Engine::Engine(const std::string& path, int ctx, int steps, bool acc16, bool kv_fp8, bool a8)
    : steps_(steps), kv_fp8_(kv_fp8), a8_(a8) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[8];
  uint32_t ver = 0, hlen = 0;
  if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "FLUNGENG", 8) != 0 || fread(&ver, 4, 1, f) != 1 ||
      fread(&hlen, 4, 1, f) != 1 || ver != 1)
    throw std::runtime_error("not a v1 flung engine file: " + path);
  std::string hs(hlen, '\0');
  if (fread(hs.data(), 1, hlen, f) != hlen) throw std::runtime_error("truncated header");
  const Json h = Json::parse(hs);
  const size_t data_start = (16 + hlen + 4095) / 4096 * 4096;
  const Json& cfg = h["config"];
  L_ = static_cast<int>(cfg["depth"].i());
  V_ = static_cast<int>(cfg["vocab_size"].i());
  if (cfg["d_model"].i() != D || cfg["n_heads"].i() != NH) throw std::runtime_error("unsupported model dims");
  const std::string tab = "s" + std::to_string(steps);
  if (!h["tensors"].has("mod." + tab)) throw std::runtime_error("no modulation table for steps=" + std::to_string(steps));

  // load every tensor except other step tables into one device buffer
  std::map<std::string, size_t> dev_off;
  size_t total = 0;
  for (const auto& [name, e] : h["tensors"].obj) {
    if ((name.rfind("mod.s", 0) == 0 || name.rfind("sched.", 0) == 0) && name != "mod." + tab) continue;
    dev_off[name] = total;
    total += (e["nbytes"].i() + 255) / 256 * 256;
  }
  CK(cudaMalloc(&wbuf_, total));
  weights_bytes_ = total;
  constexpr size_t CHUNK = 64 << 20;
  void* pinned = nullptr;
  CK(cudaMallocHost(&pinned, CHUNK));
  for (const auto& [name, off] : dev_off) {
    const Json& e = h["tensors"][name];
    size_t n = e["nbytes"].i(), src = data_start + e["offset"].i();
    for (size_t done = 0; done < n; done += CHUNK) {
      const size_t m = std::min(CHUNK, n - done);
      if (fseeko(f, static_cast<off_t>(src + done), SEEK_SET) != 0 || fread(pinned, 1, m, f) != m)
        throw std::runtime_error("read failed: " + name);
      CK(cudaMemcpy(static_cast<uint8_t*>(wbuf_) + off + done, pinned, m, cudaMemcpyHostToDevice));
    }
  }
  CK(cudaFreeHost(pinned));
  {  // schedule (host)
    const Json& e = h["tensors"]["sched." + tab];
    sched_.resize(e["nbytes"].i() / 8);
    if (fseeko(f, static_cast<off_t>(data_start + e["offset"].i()), SEEK_SET) != 0 ||
        fread(sched_.data(), 8, sched_.size(), f) != sched_.size())
      throw std::runtime_error("read failed: sched");
  }
  fclose(f);

  auto ptr = [&](const std::string& n) -> const void* {
    auto it = dev_off.find(n);
    if (it == dev_off.end()) throw std::runtime_error("missing tensor " + n);
    return static_cast<uint8_t*>(wbuf_) + it->second;
  };
  auto lin = [&](const std::string& n) {
    const Json& m = h["linears"][n];
    QLinear q;
    q.N = static_cast<int>(m["N"].i()), q.K = static_cast<int>(m["K"].i()), q.bits = static_cast<int>(m["bits"].i());
    q.w = static_cast<const uint8_t*>(ptr(n + ".qweight"));
    if (q.bits < 16) q.s = static_cast<const half*>(ptr(n + ".scale")), q.m = static_cast<const half*>(ptr(n + ".min"));
    return q;
  };
  embed_ = static_cast<const half*>(ptr("embed"));
  scp_ = lin("self_cond_proj");
  scp_bias_ = static_cast<const float*>(ptr("self_cond_proj.bias"));
  head_ = lin("output_head.proj");
  head_.acc16 = acc16 && getenv("FLUNG_HEAD_ACC32") == nullptr;
  head_bias_ = static_cast<const float*>(ptr("output_head.bias"));
  mod_ = static_cast<const half*>(ptr("mod." + tab));
  mod_clean_ = static_cast<const half*>(ptr("mod.clean"));
  for (int l = 0; l < L_; l++) {
    const std::string b = "blocks." + std::to_string(l) + ".";
    qkv_.push_back(lin(b + "attn.qkv"));
    proj_.push_back(lin(b + "attn.proj"));
    mlp0_.push_back(lin(b + "mlp.0"));
    mlp2_.push_back(lin(b + "mlp.2"));
    for (auto* v : {&qkv_, &proj_, &mlp0_, &mlp2_}) v->back().acc16 = acc16;
    qn_.push_back(static_cast<const float*>(ptr(b + "q_norm")));
    kn_.push_back(static_cast<const float*>(ptr(b + "k_norm")));
  }

  // state
  cap_ = (ctx + 2 * BLK + 63) / 64 * 64;  // + room for the padded first chunk and the block being denoised
  xin_ = dalloc<half>(BLK * 2 * D);
  act_ = dalloc<half>(BLK * D);
  u_ = dalloc<half>(BLK * FF);
  q_ = dalloc<half>(BLK * D);
  o_ = dalloc<half>(BLK * D);
  if (const char* m = getenv("FLUNG_A8_MASK")) a8_mask_ = atoi(m);
  kv_unscaled_ = getenv("FLUNG_KV_UNSCALED") != nullptr;  // A/B against the per-row fp8 KV scales
  if (a8_) qa_ = dalloc<int8_t>(BLK * FF), sa_ = dalloc<float>(BLK), ag_ = dalloc<int>(BLK * (FF / GROUP));
  const size_t kv_bytes = L_ * kv_layer_bytes(cap_, kv_fp8_);
  kc_ = dalloc<uint8_t>(kv_bytes);
  vc_ = dalloc<uint8_t>(kv_bytes);
  h_ = dalloc<float>(BLK * D);
  const size_t csz = std::max({SPLIT_QKV * 3 * D, SPLIT_PROJ * D, SPLIT_MLP0 * 2 * FF, SPLIT_MLP2 * D, SPLIT_SCP * D});
  c_ = dalloc<float>(BLK * csz);
  logits_ = dalloc<float>(static_cast<size_t>(BLK) * V_);
  x_ = dalloc<float>(BLK * D);
  x0_ = dalloc<float>(BLK * D);
  z_ = dalloc<float>(BLK * D);
  kcap_ = getenv("FLUNG_NUCLEUS_CAP") ? std::max(1, atoi(getenv("FLUNG_NUCLEUS_CAP"))) : NUCLEUS_CAP;  // test hook
  kidx_ = dalloc<int>(static_cast<size_t>(BLK) * kcap_);
  kw_ = dalloc<float>(static_cast<size_t>(BLK) * kcap_);
  kcnt_ = dalloc<int>(BLK);
  argmax_ = dalloc<int>(BLK);
  ids_dev_ = dalloc<int>(BLK);
  params_ = dalloc<FwdParams>(1);
  CK(cudaMallocHost(&params_host_, sizeof(FwdParams)));
  {  // RoPE table exactly as _rope(): angle in float64, cos/sin rounded to fp32
    std::vector<float2> rope(static_cast<size_t>(ROPE_MAX) * (HD / 2));
    for (int p = 0; p < ROPE_MAX; p++)
      for (int i = 0; i < HD / 2; i++) {
        const double omega = 1.0 / std::pow(10000.0, (2.0 * i) / HD);
        const double a = static_cast<double>(static_cast<float>(p)) * omega;
        rope[static_cast<size_t>(p) * (HD / 2) + i] = make_float2(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
      }
    rope_ = dalloc<float2>(rope.size());
    CK(cudaMemcpy(rope_, rope.data(), rope.size() * sizeof(float2), cudaMemcpyHostToDevice));
  }
  CK(cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking));
}

Engine::~Engine() {
  if (prof_n_) {
    double tot = 0;
    for (auto& [k, v] : prof_ms_) tot += v;
    fprintf(stderr, "profile over %d denoise forwards (ungraphed), per forward:\n", prof_n_);
    for (auto& [k, v] : prof_ms_) fprintf(stderr, "  %-12s %7.3f ms  %5.1f%%\n", k.c_str(), v / prof_n_, 100 * v / tot);
    fprintf(stderr, "  %-12s %7.3f ms\n", "total", tot / prof_n_);
  }
  for (auto g : graph_)
    if (g) cudaGraphExecDestroy(g);
  for (void* p : std::initializer_list<void*>{wbuf_, xin_, act_, u_, q_, o_, qa_, sa_, ag_, kc_, vc_, h_, c_, logits_, x_, x0_, z_, kidx_,
                                              kw_, kcnt_, argmax_, ids_dev_, rope_, params_})
    cudaFree(p);
  cudaFreeHost(params_host_);
  cudaStreamDestroy(st_);
}

double Engine::vram_used_mb() const {
  size_t fr = 0, tot = 0;
  CK(cudaMemGetInfo(&fr, &tot));
  return (tot - fr) / 1e6;
}

void Engine::forward(bool head, FILE* dump) {
  auto dump_h = [&](const float* buf, size_t count) {  // debug only: never inside a captured graph
    if (!dump) return;
    std::vector<float> host(count);
    CK(cudaMemcpyAsync(host.data(), buf, count * sizeof(float), cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    fwrite(host.data(), sizeof(float), count, dump);
  };
  const size_t lstride = kv_layer_bytes(cap_, kv_fp8_);  // bytes
  auto mark = [&](const char* name) {  // FLUNG_PROFILE: events between ops (never inside a captured graph)
    if (!prof_) return;
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e, st_));
    prof_->push_back({name, e});
  };
  mark("start");
  gemm(xin_, scp_, c_, SPLIT_SCP, st_);
  residual(h_, c_, SPLIT_SCP, params_, 0, 0, scp_bias_, st_);
  mark("input_proj");
  dump_h(h_, BLK * D);
  for (int l = 0; l < L_; l++) {
    uint8_t* kc = kc_ + l * lstride;
    uint8_t* vc = vc_ + l * lstride;
    ln_mod(h_, act_, params_, l, 0, st_);
    mark("ln_mod");
    lin(act_, qkv_[l], SPLIT_QKV, 0);
    mark("gemm_qkv");
    qkv_post(c_, SPLIT_QKV, qn_[l], kn_[l], rope_, q_, kc, vc, cap_, kv_fp8_ ? (kv_unscaled_ ? 2 : 1) : 0, params_, st_);
    mark("qknorm_rope");
    attention(q_, kc, vc, o_, cap_, kv_fp8_, params_, st_);
    mark("attention");
    lin(o_, proj_[l], SPLIT_PROJ, 1);
    mark("gemm_proj");
    residual(h_, c_, SPLIT_PROJ, params_, l, 0, nullptr, st_);
    mark("residual");
    ln_mod(h_, act_, params_, l, 1, st_);
    mark("ln_mod");
    lin(act_, mlp0_[l], SPLIT_MLP0, 2);
    mark("gemm_mlp0");
    swiglu(c_, SPLIT_MLP0, u_, st_);
    mark("swiglu");
    lin(u_, mlp2_[l], SPLIT_MLP2, 3);
    mark("gemm_mlp2");
    residual(h_, c_, SPLIT_MLP2, params_, l, 1, nullptr, st_);
    mark("residual");
    dump_h(h_, BLK * D);
  }
  if (head) {
    final_ln(h_, act_, st_);
    mark("final_ln");
    gemm(act_, head_, logits_, 1, st_);
    mark("gemm_head");
    dump_h(logits_, static_cast<size_t>(BLK) * V_);
  }
}

// Trunk linear into c_: fp16-dequant GEMM, or W4A8 (per-token int8 activations) when a8_.
void Engine::lin(const half* A, const QLinear& W, int splits, int op) {
  if (!a8_ || W.bits != 4 || !(a8_mask_ >> op & 1)) return gemm(A, W, c_, splits, st_);
  quant_act(A, W.K, qa_, sa_, ag_, st_);
  gemm_a8(qa_, sa_, ag_, W, c_, splits, st_);
}

void Engine::run_graph(bool head) {
  static const bool profile = getenv("FLUNG_PROFILE") != nullptr;
  if (profile && head) {  // ungraphed forward with per-op events; accumulate into prof_ms_
    std::vector<std::pair<const char*, cudaEvent_t>> marks;
    prof_ = &marks;
    forward(head);
    prof_ = nullptr;
    CK(cudaStreamSynchronize(st_));
    for (size_t i = 1; i < marks.size(); i++) {
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second));
      prof_ms_[marks[i].first] += ms;
    }
    for (auto& m : marks) CK(cudaEventDestroy(m.second));
    prof_n_++;
    return;
  }
  cudaGraphExec_t& g = graph_[head];
  if (!g) {
    cudaGraph_t graph;
    CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
    forward(head);
    CK(cudaStreamEndCapture(st_, &graph));
    CK(cudaGraphInstantiate(&g, graph, 0));
    CK(cudaGraphDestroy(graph));
  }
  CK(cudaGraphLaunch(g, st_));
}

void Engine::set_params(int n, int past, int pos0, const half* mod) {
  CK(cudaStreamSynchronize(st_));  // params_host_ may still be in flight
  *params_host_ = FwdParams{n, past, pos0, past + n, mod};
  CK(cudaMemcpyAsync(params_, params_host_, sizeof(FwdParams), cudaMemcpyHostToDevice, st_));
}

void Engine::clean_pass(const int* ids_host, int n, int past, int pos0, const char* tag) {
  set_params(n, past, pos0, mod_clean_);
  CK(cudaMemcpyAsync(ids_dev_, ids_host, n * sizeof(int), cudaMemcpyHostToDevice, st_));
  clean_embed(ids_dev_, embed_, xin_, params_, st_);
  run_forward(false, tag);
}

// Parity: FLUNG_DUMP=file FLUNG_DUMP_AT=prefill0|lastprefill|b0s0 dumps h_in, h_00..h_33, logits of that pass.
void Engine::run_forward(bool head, const char* tag) {
  static const char* path = getenv("FLUNG_DUMP");
  static const char* at = getenv("FLUNG_DUMP_AT");
  static bool done = false;
  if (path && !done && strcmp(at ? at : "prefill0", tag) == 0) {
    FILE* f = fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string("cannot write ") + path);
    forward(true, f);
    fclose(f);
    done = true;
    return;
  }
  run_graph(head);
}

namespace {
void read_exact(FILE* f, void* dst, size_t bytes, const char* what) {
  if (fread(dst, 1, bytes, f) != bytes) throw std::runtime_error(std::string("short read: ") + what);
}
}  // namespace

void Engine::draw_noise(float* dst, int n, const GenConfig& cfg, unsigned& draw, FILE* noise_f) {
  if (noise_f) {
    std::vector<float> buf(static_cast<size_t>(BLK) * D, 0.f);
    if (fread(buf.data(), sizeof(float), static_cast<size_t>(n) * D, noise_f) != static_cast<size_t>(n) * D)
      throw std::runtime_error("noise file exhausted at draw " + std::to_string(draw));
    CK(cudaMemcpyAsync(dst, buf.data(), buf.size() * sizeof(float), cudaMemcpyHostToDevice, st_));
    CK(cudaStreamSynchronize(st_));
  } else {
    noise(dst, cfg.seed, draw, st_);
  }
  draw++;
}

std::vector<int> Engine::sample_block(int n, int past, int pos0, const GenConfig& cfg, unsigned& draw, int& nfe,
                                      GenResult& res, Io& io) {
  const size_t nd = static_cast<size_t>(n) * D;
  std::vector<float> hbuf;
  int forced_steps = 0;
  std::vector<int> forced_ids(n);
  if (io.force) {  // teacher forcing: [nsteps, n, ids[n]] then per step x_in[n*D], hint[n*D]
    int hdr[2];
    read_exact(io.force, hdr, sizeof(hdr), "force header");
    if (hdr[1] != n) throw std::runtime_error("force file block size mismatch");
    forced_steps = hdr[0];
    read_exact(io.force, forced_ids.data(), n * sizeof(int), "force ids");
    hbuf.assign(static_cast<size_t>(BLK) * D, 0.f);
  } else {
    draw_noise(x_, n, cfg, draw, io.noise);
  }
  CK(cudaMemsetAsync(x0_, 0, sizeof(float) * BLK * D, st_));  // hint = 0
  std::vector<int> ids(n), prev;
  std::vector<int> cnt(BLK);
  int unchanged = 0;
  const int nsteps = io.force ? forced_steps : cfg.steps;
  for (int i = 0; i < nsteps; i++) {
    const double* sc = &sched_[i * 5];  // t, s, t_next, a, std
    if (io.force) {
      read_exact(io.force, hbuf.data(), nd * sizeof(float), "force x_in");
      CK(cudaMemcpyAsync(x_, hbuf.data(), hbuf.size() * sizeof(float), cudaMemcpyHostToDevice, st_));
      CK(cudaStreamSynchronize(st_));
      read_exact(io.force, hbuf.data(), nd * sizeof(float), "force hint");
      CK(cudaMemcpyAsync(x0_, hbuf.data(), hbuf.size() * sizeof(float), cudaMemcpyHostToDevice, st_));
      backtrack(x_, z_, x0_, xin_, 1.f, 0.f, n, st_);  // just packs [x | hint]; z_ is finite (zeroed)
    } else {
      draw_noise(z_, n, cfg, draw, io.noise);
      backtrack(x_, z_, x0_, xin_, static_cast<float>(sc[3]), static_cast<float>(sc[4]), n, st_);
    }
    set_params(n, past, pos0, mod_ + static_cast<size_t>(i) * L_ * 6 * D);
    if (io.steps) {
      CK(cudaStreamSynchronize(st_));
      std::vector<float> xin(nd);
      CK(cudaMemcpy(xin.data(), x_, nd * sizeof(float), cudaMemcpyDeviceToHost));
      const int hdr[3] = {res.blocks, i, n};
      fwrite(hdr, sizeof(int), 3, io.steps);
      fwrite(xin.data(), sizeof(float), nd, io.steps);
    }
    run_forward(true, res.blocks == 0 && i == 0 ? "b0s0" : "denoise");
    static const bool profile = getenv("FLUNG_PROFILE") != nullptr;
    cudaEvent_t e0, e1;
    if (profile) {
      CK(cudaEventCreate(&e0));
      CK(cudaEventCreate(&e1));
      CK(cudaEventRecord(e0, st_));
    }
    clean_estimate(logits_, head_bias_, V_, cfg.temperature, cfg.top_p, argmax_, kidx_, kw_, kcnt_, kcap_, embed_, x0_, st_);
    if (profile) {
      float ms = 0;
      CK(cudaEventRecord(e1, st_));
      CK(cudaEventSynchronize(e1));
      CK(cudaEventElapsedTime(&ms, e0, e1));
      prof_ms_["sampler"] += ms;
      CK(cudaEventDestroy(e0));
      CK(cudaEventDestroy(e1));
    }
    CK(cudaMemcpyAsync(ids.data(), argmax_, n * sizeof(int), cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(cnt.data(), kcnt_, BLK * sizeof(int), cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    if (io.steps) {
      std::vector<float> x0(nd);
      CK(cudaMemcpy(x0.data(), x0_, nd * sizeof(float), cudaMemcpyDeviceToHost));
      fwrite(ids.data(), sizeof(int), n, io.steps);
      fwrite(x0.data(), sizeof(float), nd, io.steps);
    }
    nfe++;
    for (int r = 0; r < n; r++) {
      res.max_nucleus = std::max(res.max_nucleus, cnt[r]);
      res.nucleus_overflow += cnt[r] > kcap_;
    }
    if (io.force) continue;
    if (!prev.empty()) unchanged = ids == prev ? unchanged + 1 : 0;
    if (i == cfg.steps - 1) return ids;
    prev = ids;
    draw_noise(z_, n, cfg, draw, io.noise);  // drawn before an early stop too (RNG stream)
    arrival(x_, x0_, z_, static_cast<float>(sc[2]), st_);
    if (cfg.stable_stop && unchanged >= cfg.stable_stop) return ids;
  }
  return io.force ? forced_ids : ids;
}

GenResult Engine::generate(const std::vector<int>& prompt, const GenConfig& cfg) {
  if (cfg.steps != steps_) throw std::runtime_error("engine loaded for steps=" + std::to_string(steps_));
  GenResult res;
  const int len = static_cast<int>(prompt.size());
  const int pad = (BLK - len % BLK) % BLK;
  const int budget = std::min(cfg.max_new_tokens, cap_ - 2 * BLK - len);
  if (len == 0 || budget <= 0) throw std::runtime_error("prompt empty or longer than the context capacity");
  Io io;
  auto open = [](const std::string& path, const char* mode) {
    FILE* f = path.empty() ? nullptr : fopen(path.c_str(), mode);
    if (!path.empty() && !f) throw std::runtime_error("cannot open " + path);
    return f;
  };
  io.noise = open(cfg.noise_file, "rb");
  io.force = open(cfg.force_file, "rb");
  io.steps = open(cfg.step_dump, "wb");

  auto t0 = Clock::now();
  int past = 0;
  for (int start = 0; start < len;) {
    const int end = std::min(len, start + BLK - (pad + start) % BLK);
    clean_pass(prompt.data() + start, end - start, past, pad + start, end == len ? "lastprefill" : start == 0 ? "prefill0" : "prefill");
    past += end - start;
    start = end;
  }
  CK(cudaStreamSynchronize(st_));
  res.prefill_ms = ms_since(t0);

  t0 = Clock::now();
  unsigned draw = 0;
  int produced = 0;
  while (produced < budget) {
    const int n = std::min(BLK, budget - produced);
    std::vector<int> ids = sample_block(n, past, pad + past, cfg, draw, res.forwards, res, io);
    res.ids.insert(res.ids.end(), ids.begin(), ids.end());
    res.blocks++;
    produced += n;
    if (std::find(ids.begin(), ids.end(), cfg.end_id) != ids.end() || produced >= budget) break;
    clean_pass(ids.data(), n, past, pad + past, "commit");
    past += n;
  }
  CK(cudaStreamSynchronize(st_));
  res.decode_ms = ms_since(t0);
  for (FILE* f : {io.noise, io.force, io.steps})
    if (f) fclose(f);
  auto e = std::find(res.ids.begin(), res.ids.end(), cfg.end_id);
  res.reply.assign(res.ids.begin(), e);
  return res;
}
