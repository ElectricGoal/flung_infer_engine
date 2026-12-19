// zaya_engine ENGINE_FILE [--ar] [--drafts 7] [--max-new 2048] [--ctx 4096] [--temperature 0] [--top-p 1] [--seed 1973] [--score OUT.f32]
// Reads one prompt per stdin line (token ids, space or comma separated), writes one JSON line per prompt.
// --ar: plain autoregressive decoding (one token per forward); default: single-forward self-speculative decoding.
// --temperature 0 (default) is greedy; above 0, temperature + top-p sampling with block verification of the drafts.
// --score OUT: teacher forcing instead of generation, fp32 logits of every position appended to OUT ([n][vocab] per line).
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

#include "zaya.h"

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s ENGINE_FILE [options] < ids\n", argv[0]);
    return 2;
  }
  zaya::Cfg cfg;
  int ctx = 4096;
  std::string score;
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--ar") { cfg.spec = false; continue; }
    if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
    const char* v = argv[++i];
    if (a == "--drafts") cfg.drafts = atoi(v);
    else if (a == "--max-new") cfg.max_new = atoi(v);
    else if (a == "--ctx") ctx = atoi(v);
    else if (a == "--score") score = v;
    else if (a == "--temperature") cfg.temperature = static_cast<float>(atof(v));
    else if (a == "--top-p") cfg.top_p = static_cast<float>(atof(v));
    else if (a == "--seed") cfg.seed = strtoull(v, nullptr, 10);
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (ctx < 256 || ctx > 65536 || cfg.max_new < 1 || cfg.drafts < 1 || cfg.drafts > 15 || cfg.temperature < 0 ||
      !(cfg.top_p > 0 && cfg.top_p <= 1)) {
    fprintf(stderr, "invalid settings\n");
    return 2;
  }
  try {
    zaya::Engine eng(argv[1], ctx);
    fprintf(stderr, "loaded: weights %.0f MB, VRAM used %.0f MB\n", eng.weights_mb(), eng.vram_used_mb());
    FILE* sf = score.empty() ? nullptr : fopen(score.c_str(), "wb");
    if (!score.empty() && !sf) throw std::runtime_error("cannot write " + score);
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
      if (sf) {
        const std::vector<float> lg = eng.score(ids, 0);
        fwrite(lg.data(), sizeof(float), lg.size(), sf);
        printf("{\"scored\": %zu}\n", ids.size());
        fflush(stdout);
        continue;
      }
      const zaya::Result r = eng.generate(ids, cfg);
      printf("{\"ids\": [");
      for (size_t i = 0; i < r.ids.size(); i++) printf("%s%d", i ? ", " : "", r.ids[i]);
      const double dec = static_cast<double>(r.ids.size()) - 1;  // the first token comes from the prefill
      printf("], \"n_tokens\": %zu, \"forwards\": %d, \"tokens_per_forward\": %.3f, \"accepted\": %d, \"prompt_tokens\": %zu, "
             "\"prefill_ms\": %.1f, \"decode_ms\": %.1f, \"ms_per_forward\": %.2f, \"tok_s\": %.2f, \"peak_vram_mb\": %.0f, "
             "\"spec\": %s, \"drafts\": %d, \"temperature\": %g, \"top_p\": %g, \"seed\": %llu}\n",
             r.ids.size(), r.forwards, r.forwards ? dec / r.forwards : 0.0, r.accepted, ids.size(), r.prefill_ms, r.decode_ms,
             r.forwards ? r.decode_ms / r.forwards : 0.0, dec / (r.decode_ms / 1e3), eng.vram_used_mb(), cfg.spec ? "true" : "false",
             cfg.spec ? cfg.drafts : 0, cfg.temperature, cfg.top_p, cfg.seed);
      fflush(stdout);
    }
    if (sf) fclose(sf);
  } catch (const std::exception& e) {
    fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
