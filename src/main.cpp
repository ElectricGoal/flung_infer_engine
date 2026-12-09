// flung_engine ENGINE_FILE [--steps 64] [--stable-stop 4] [--temperature 0.3] [--top-p 0.9] [--seed 1973]
//              [--max-new 2048] [--ctx 4096] [--end-id 151645] [--noise FILE] [--force FILE] [--step-dump FILE]
//              [--acc32]  (GEMMs accumulate in fp32; default fp16 per 64-k tile, ~1.3x faster, parity-neutral)
//              [--kv-fp8] (e4m3 KV cache: half the memory)
//              [--no-a8|--a16] (default W4A8: W4 trunk linears on int8 tensor cores with per-token int8
//              activations; this turns it off. --a8 is accepted as a no-op)
// Reads one prompt per stdin line as space/comma separated token ids; writes one JSON line per prompt.
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include "engine.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s ENGINE_FILE [options] < ids\n", argv[0]);
    return 2;
  }
  GenConfig cfg;
  int ctx = 4096;
  bool acc16 = true, kv_fp8 = false, a8 = true;
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--acc16") { acc16 = true; continue; }
    if (a == "--acc32") { acc16 = false; continue; }
    if (a == "--kv-fp8") { kv_fp8 = true; continue; }
    if (a == "--a8") { a8 = true; continue; }  // default; kept for old scripts
    if (a == "--no-a8" || a == "--a16") { a8 = false; continue; }
    if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
    const char* v = argv[++i];
    if (a == "--steps") cfg.steps = atoi(v);
    else if (a == "--stable-stop") cfg.stable_stop = atoi(v);
    else if (a == "--temperature") cfg.temperature = static_cast<float>(atof(v));
    else if (a == "--top-p") cfg.top_p = static_cast<float>(atof(v));
    else if (a == "--seed") cfg.seed = strtoull(v, nullptr, 10);
    else if (a == "--max-new") cfg.max_new_tokens = atoi(v);
    else if (a == "--ctx") ctx = atoi(v);
    else if (a == "--end-id") cfg.end_id = atoi(v);
    else if (a == "--noise") cfg.noise_file = v;
    else if (a == "--force") cfg.force_file = v;
    else if (a == "--step-dump") cfg.step_dump = v;
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (ctx < 256 || ctx > 16384 || cfg.steps < 2 || cfg.stable_stop < 0 || cfg.stable_stop > cfg.steps ||
      !(cfg.temperature > 0) || !(cfg.top_p > 0 && cfg.top_p <= 1) || cfg.max_new_tokens < 1) {
    fprintf(stderr, "invalid settings\n");
    return 2;
  }
  try {
    Engine eng(argv[1], ctx, cfg.steps, acc16, kv_fp8, a8);
    fprintf(stderr, "loaded: weights %.0f MB, VRAM used %.0f MB, a8 %s\n", eng.weights_mb(), eng.vram_used_mb(),
            a8 ? "on" : "off");
    std::string line;
    while (std::getline(std::cin, line)) {
      for (char& c : line) if (c == ',') c = ' ';
      std::istringstream ss(line);
      std::vector<int> ids;
      for (int x; ss >> x;) {
        if (x < 0 || x >= eng.vocab()) throw std::runtime_error("token id out of range");
        ids.push_back(x);
      }
      if (ids.empty()) continue;
      const GenResult r = eng.generate(ids, cfg);
      const int nfwd = r.forwards + r.blocks;  // + clean re-runs (approx: last block has none)
      printf("{\"ids\": [");
      for (size_t i = 0; i < r.ids.size(); i++) printf("%s%d", i ? ", " : "", r.ids[i]);
      printf("], \"n_tokens\": %zu, \"blocks\": %d, \"nfe_per_block\": %.3f, \"prompt_tokens\": %zu, "
             "\"prefill_ms\": %.1f, \"decode_ms\": %.1f, \"ms_per_forward\": %.2f, \"tok_s\": %.2f, "
             "\"peak_vram_mb\": %.0f, \"max_nucleus\": %d, \"nucleus_overflow\": %d, \"seed\": %llu, \"steps\": %d, \"a8\": %s}\n",
             r.reply.size(), r.blocks, double(r.forwards) / r.blocks, ids.size(), r.prefill_ms, r.decode_ms,
             r.decode_ms / nfwd, r.reply.size() / (r.decode_ms / 1e3), eng.vram_used_mb(), r.max_nucleus,
             r.nucleus_overflow, cfg.seed, cfg.steps, a8 ? "true" : "false");
      fflush(stdout);
    }
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
