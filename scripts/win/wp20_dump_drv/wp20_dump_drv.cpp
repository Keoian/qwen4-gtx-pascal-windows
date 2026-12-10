// wp20_dump_drv.cpp - WP20: the per-layer capture of the greedy collapse's engine side.
// WP18's driver, plus the engine's own dump callback (engine.hpp's public `dump` member): setting it
// makes verify() run every window EAGERLY (no graph) and enqueue()'s dd() points hand the host every
// stage tensor per layer - R0 (embed), then per layer l: hc_mixed, mixer_out, ffn_mixed, ffn_out,
// R_pending, inj_ffn; and result_norm (the head's input). No engine source is edited.
//
// Dump file format (OUTDIR/<name>.dumpbin, little-endian, tagged records):
//   tag=1 (window header): i32 tag, i32 window, i32 token, i32 pos_before, i32 pos_after, i32
//       first_gen   (first_gen = the reference continuation token this window's logits predict, -1
//       when none; written after the window ran)
//   tag=2 (tensor):        i32 tag, i32 window, i32 layer (-1: not per layer), i32 T, i32 n,
//       u32 name_len, char name[name_len], f32 data[T*n]
// Also writes <name>.drv.lgr (the same LGR1 teacher-forced top-64+LSE format as wp18_drv, EAGER
// logits now) and <name>.drv.greedy (free greedy, NGEN tokens) so this run doubles as an eager-vs-WP18
// graph-mode logit comparison.
//
// Usage: wp20_dump_drv.exe MODEL.gguf MANIFEST OUTDIR CONTDIR [NWINDOWS]
//   NWINDOWS (default 4): the teacher-forced windows after the prompt's last token - window 0 is the
//   last prompt token itself, window j>=1 feeds cont[j-1]. The continuation comes from CONTDIR/<name>.txt.
// ASCII only.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "engine.hpp"
#include "env.hpp"
#include "ref_tokens.hpp"

namespace {

constexpr int TOPK = 64;
const std::vector<int> EOS{248044, 248046};   // sfnx.cpp's EOS set

void die(const std::string& what) {
    std::fprintf(stderr, "wp20_dump_drv: %s\n", what.c_str());
    std::exit(1);
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open " + path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) die("cannot write " + path);
    f.write(data.data(), (std::streamsize) data.size());
    if (!f) die("write failed: " + path);
}

void append_file(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f) die("cannot append " + path);
    f.write(data.data(), (std::streamsize) data.size());
    if (!f) die("append failed: " + path);
}

std::vector<std::pair<std::string, std::string>> read_manifest(const std::string& path) {
    std::vector<std::pair<std::string, std::string>> out;
    std::ifstream f(path);
    if (!f) die("cannot open " + path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        size_t sp = line.find_first_of(" \t");
        if (sp == std::string::npos) die("manifest line wants 'name prompt.bin': " + line);
        out.emplace_back(line.substr(0, sp), line.substr(sp + 1));
    }
    if (out.empty()) die("manifest " + path + " is empty");
    return out;
}

std::vector<int> read_cont(const std::string& path) {
    std::vector<int> ids;
    std::ifstream f(path);
    if (!f) return ids;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        ids.push_back(std::atoi(line.c_str()));
    }
    return ids;
}

struct Step {
    int32_t tok = 0;
    float lse = 0;
    std::vector<int32_t> id;
    std::vector<float> v;
};

Step measure_row(const std::vector<float>& row, int32_t tok) {
    const int n_vocab = (int) row.size();
    float mx = -INFINITY;
    for (float x : row) mx = std::max(mx, x);
    double s = 0;
    for (float x : row) s += std::exp((double) x - mx);
    Step st;
    st.tok = tok;
    st.lse = (float)(mx + std::log(s));
    std::vector<int> idx((size_t) n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) {
        return row[a] > row[b] || (row[a] == row[b] && a < b);
    });
    st.id.resize(TOPK);
    st.v.resize(TOPK);
    for (int k = 0; k < TOPK; ++k) {
        st.id[k] = idx[k];
        st.v[k] = row[idx[k]];
    }
    return st;
}

void write_lgr(const std::string& path, const std::vector<int>& prompt, const std::vector<Step>& steps) {
    std::string b;
    const uint32_t k = TOPK;
    const int32_t np = (int32_t) prompt.size(), ns = (int32_t) steps.size();
    b.append("LGR1", 4);
    b.append((const char*) &k, 4);
    b.append((const char*) &np, 4);
    for (int t : prompt) {
        const int32_t v = t;
        b.append((const char*) &v, 4);
    }
    b.append((const char*) &ns, 4);
    for (const Step& st : steps) {
        b.append((const char*) &st.tok, 4);
        b.append((const char*) &st.lse, 4);
        for (int j = 0; j < TOPK; ++j) {
            b.append((const char*) &st.id[j], 4);
            b.append((const char*) &st.v[j], 4);
        }
    }
    write_file(path, b);
}

int env_ctx(int need) {
    const char* c = std::getenv("FNX_MAX_CTX");
    return std::max(c ? std::atoi(c) : 0, need);
}

bool is_eos(int t) {
    for (int e : EOS)
        if (t == e) return true;
    return false;
}

// the dump record helpers
void put_i32(std::string& b, int32_t v) { b.append((const char*) &v, 4); }
void put_u32(std::string& b, uint32_t v) { b.append((const char*) &v, 4); }

}   // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 5) die("usage: wp20_dump_drv.exe MODEL.gguf MANIFEST OUTDIR CONTDIR [NWINDOWS]");
        const std::string model_path = argv[1];
        const auto manifest = read_manifest(argv[2]);
        const std::string out_dir = argv[3];
        const std::string cont_dir = argv[4];
        const int nwin = argc > 5 ? std::atoi(argv[5]) : 4;

        fnx::Model m(model_path.c_str());
        const int vocab = m.cards[fnx::NCARD - 1].v1;
        std::printf("model loaded: vocab %d, manifest %zu prompts, NWINDOWS %d\n", vocab, manifest.size(), nwin);
        std::fflush(stdout);

        for (const auto& it : manifest) {
            const std::string& name = it.first;
            const std::vector<int> prompt = ref_tokens(it.second.c_str());
            const std::vector<int> cont = read_cont(cont_dir + "/" + name + ".txt");
            if (cont.empty()) die(name + ": no continuation " + cont_dir + "/" + name + ".txt");
            const std::string dump_path = out_dir + "/" + name + ".dumpbin";
            {   // a fresh dump file per prompt
                std::ofstream f(dump_path, std::ios::binary | std::ios::trunc);
                if (!f) die("cannot create " + dump_path);
            }

            const auto t0 = std::chrono::steady_clock::now();
            // the engine: the dump callback set BEFORE any window so every window runs eagerly and captured.
            // The engine is scoped: it must be DESTROYED before the pf0 engine is made (the second
            // Engine's expert pools do not fit beside the first one's - VRAM is 8 GB).
            int cur_window = -1;
            {
                fnx::Engine e(m, env_ctx((int) prompt.size() + 1024), 1);
                e.dump = [&](const std::string& tname, int layer, int T, int n, const std::vector<float>& h) {
                    std::string b;
                    put_i32(b, 2);                       // tag: tensor
                    put_i32(b, cur_window);
                    put_i32(b, layer);
                    put_i32(b, T);
                    put_i32(b, n);
                    put_i32(b, 0);                      // n_dims: the engine's tensors are T x n row-major
                    put_i32(b, 1); put_i32(b, 1); put_i32(b, 1); put_i32(b, 1);   // ne[0..3]
                    put_u32(b, (uint32_t) tname.size());
                    b.append(tname);
                    b.append((const char*) h.data(), h.size() * sizeof(float));
                    append_file(dump_path, b);
                };
                std::vector<Step> steps;
                if (prompt.size() < 2) die(name + ": prompts of one token are not handled");
                e.prefill(std::vector<int>(prompt.begin(), prompt.end() - 1));
                for (int w = 0; w < nwin; ++w) {
                    const std::vector<int> tok = (w == 0) ? std::vector<int>{prompt.back()} : std::vector<int>{cont[(size_t) (w - 1)]};
                    const int32_t first_gen = (w < (int) cont.size()) ? (w == 0 ? cont[0] : cont[(size_t) w]) : -1;
                    cur_window = w;
                    const int pos_before = e.pos();
                    std::vector<int> o = e.window(tok);
                    // the window header: pos_before = the position the window's token was fed at; e.pos() after
                    {
                        std::string b;
                        put_i32(b, 1);                   // tag: window header
                        put_i32(b, w);
                        put_i32(b, tok[0]);
                        put_i32(b, pos_before);
                        put_i32(b, e.pos());
                        put_i32(b, first_gen);
                        append_file(dump_path, b);
                    }
                    if (w == 0 || w + 1 < (int) cont.size())
                        steps.push_back(measure_row(e.last_logits(1), first_gen < 0 ? 0 : first_gen));
                    std::printf("%s: window %d token %d pos %d -> %d (%.2f s)\n", name.c_str(), w, tok[0], e.pos(), o[0],
                                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    std::fflush(stdout);
                    if (is_eos(o[0])) break;
                }
                cur_window = -1;
                e.dump = nullptr;
                if (!steps.empty()) write_lgr(out_dir + "/" + name + ".drv.lgr", prompt, steps);
            }   // ~Engine here, before the pf0 engine is made

            // the pf0 pass: the WHOLE prompt through MAXT-row windows (the pure window path, no
            // batched prefill), every window's layers dumped to <name>.pf0dump. Window indices are
            // offset by 1000 to tell the two passes apart in one reading. Comparing a pf0 window's
            // row at position P against the c0 pass's window-0 row at the same position localizes
            // where the window path's state diverges from the batch path's (wp20_cmp.py posdump).
            {
                const std::string pf0_path = out_dir + "/" + name + ".pf0dump";
                {
                    std::ofstream f(pf0_path, std::ios::binary | std::ios::trunc);
                    if (!f) die("cannot create " + pf0_path);
                }
                fnx::Engine e3(m, env_ctx((int) prompt.size() + 1024), 1);
                e3.dump = [&](const std::string& tname, int layer, int T, int n, const std::vector<float>& h) {
                    std::string b;
                    put_i32(b, 2);
                    put_i32(b, cur_window);
                    put_i32(b, layer);
                    put_i32(b, T);
                    put_i32(b, n);
                    put_i32(b, 0);
                    put_i32(b, 1); put_i32(b, 1); put_i32(b, 1); put_i32(b, 1);
                    put_u32(b, (uint32_t) tname.size());
                    b.append(tname);
                    b.append((const char*) h.data(), h.size() * sizeof(float));
                    append_file(pf0_path, b);
                };
                for (size_t i = 0; i < prompt.size(); i += fnx::MAXT) {
                    const std::vector<int> chunk(prompt.begin() + i, prompt.begin() + std::min(prompt.size(), i + fnx::MAXT));
                    cur_window = 1000 + (int) (i / fnx::MAXT);
                    const int pos_before = e3.pos();
                    const int32_t first_gen = (i + chunk.size() < prompt.size()) ? prompt[i + chunk.size()]
                                          : (!cont.empty() ? cont[0] : -1);
                    e3.window(chunk);
                    std::string b;
                    put_i32(b, 1);
                    put_i32(b, cur_window);
                    put_i32(b, chunk[0]);
                    put_i32(b, pos_before);
                    put_i32(b, e3.pos());
                    put_i32(b, first_gen);
                    append_file(pf0_path, b);
                    std::printf("%s: pf0 window %d rows %zu..%zu dumped (%.1f s)\n", name.c_str(), cur_window, i,
                                i + chunk.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    std::fflush(stdout);
                }
                cur_window = -1;
                e3.dump = nullptr;
            }

            // the free greedy pass (a fresh engine, graph mode as production runs it) on the same prompt
            std::vector<int> gen;
            {
                fnx::Engine e2(m, env_ctx((int) prompt.size() + 1024), 1);
                e2.prefill(std::vector<int>(prompt.begin(), prompt.end() - 1));
                std::vector<int> o = e2.window({prompt.back()});
                gen.push_back(o[0]);
                while ((int) gen.size() < 64 && !is_eos(gen.back())) {
                    o = e2.window({gen.back()});
                    gen.push_back(o[0]);
                }
                std::string ids;
                for (int t : gen) ids += std::to_string(t) + "\n";
                write_file(out_dir + "/" + name + ".drv.greedy", ids);
            }
            std::printf("%s: done (%.1f s)\n", name.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "wp20_dump_drv: %s\n", e.what());
        return 1;
    }
}