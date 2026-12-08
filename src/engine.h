#pragma once
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

struct GenConfig {
  int steps = 64, stable_stop = 4, max_new_tokens = 2048;
  float temperature = 0.3f, top_p = 0.9f;
  unsigned long long seed = 1973;
  int end_id = 151645;              // <|im_end|>
  std::string noise_file;           // replay: raw fp32 draws in RNG order, each [n, 3584]
  std::string force_file;           // parity: teacher forcing (tools/golden_to_raw.py force.raw)
  std::string step_dump;            // parity: per step [block, step, n], x_in, argmax, x0
};

struct GenResult {
  std::vector<int> ids, reply;
  int blocks = 0, forwards = 0, nucleus_overflow = 0;
  double prefill_ms = 0, decode_ms = 0;
  int max_nucleus = 0;
};

class Engine {
 public:
  Engine(const std::string& path, int ctx, int steps, bool acc16 = false, bool kv_fp8 = false,
         bool a8 = false);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  GenResult generate(const std::vector<int>& prompt, const GenConfig& cfg);
  double vram_used_mb() const;
  double weights_mb() const { return weights_bytes_ / 1e6; }
  int vocab() const { return V_; }

 private:
  void forward(bool head, FILE* dump = nullptr);
  void run_graph(bool head);
  void set_params(int n, int past, int pos0, const half* mod);
  struct Io {
    FILE *noise = nullptr, *force = nullptr, *steps = nullptr;
  };
  void clean_pass(const int* ids_host, int n, int past, int pos0, const char* tag);
  void run_forward(bool head, const char* tag);
  std::vector<int> sample_block(int n, int past, int pos0, const GenConfig& cfg, unsigned& draw, int& nfe,
                                GenResult& res, Io& io);
  void draw_noise(float* dst, int n, const GenConfig& cfg, unsigned& draw, FILE* noise_f);

  int L_ = 0, V_ = 0, cap_ = 0, steps_ = 0;
  size_t weights_bytes_ = 0;
  void* wbuf_ = nullptr;
  QLinear scp_, head_;
  std::vector<QLinear> qkv_, proj_, mlp0_, mlp2_;
  std::vector<const float*> qn_, kn_;
  const float *scp_bias_ = nullptr, *head_bias_ = nullptr;
  const half *embed_ = nullptr, *mod_ = nullptr, *mod_clean_ = nullptr;
  std::vector<double> sched_;  // [steps][t, s, t_next, a, std]

  // activations / state
  half *xin_, *act_, *u_, *q_, *o_;
  uint8_t *kc_, *vc_;  // [L][NH][cap][64] fp16 or e4m3
  bool kv_fp8_ = false, a8_ = false, kv_unscaled_ = false;
  int8_t* qa_ = nullptr;  // W4A8 scratch: int8 activations, row scales, group sums
  float* sa_ = nullptr;
  int* ag_ = nullptr;
  // bit per trunk op (qkv 1, proj 2, mlp0 4, mlp2 8) that runs W4A8; env FLUNG_A8_MASK. mlp2 off by default: its
  // SwiGLU input has outlier channels that per-token int8 crushes (prefill layer-5 cos 0.985 -> 0.9997).
  int a8_mask_ = 7;
  void lin(const half* A, const QLinear& W, int splits, int op);
  float *h_, *c_, *logits_, *x_, *x0_, *z_, *kw_;
  int *kidx_, *kcnt_, *argmax_, *ids_dev_;
  float2* rope_;
  FwdParams* params_;
  FwdParams* params_host_;
  int kcap_ = 0;
  cudaStream_t st_;
  cudaGraphExec_t graph_[2] = {nullptr, nullptr};
  std::vector<std::pair<const char*, cudaEvent_t>>* prof_ = nullptr;
  std::map<std::string, double> prof_ms_;
  int prof_n_ = 0;
};
