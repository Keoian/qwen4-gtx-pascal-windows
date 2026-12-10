// wp18_drv.cpp - WP18: the engine half of the FP32-path quality gate. One process per config
// (the FNX_* flags are static-once), looping the manifest: per prompt a teacher-forced top-64+LSE
// dump in the lab's .lgr format (the same measures fnx_run.cpp's run_logits writes, on the same
// engine objects split_fnx_run.exe links) and a free greedy run.
//
// The numbers are fnx_run's by construction: this main links the build's split_fnx_run objects
// (minus fnx_run.cpp.obj, whose main it replaces) - see scripts/win/wp18_build_drv.ps1.
//
// Per prompt, mirroring fnx_run.cpp's run_logits + the gen mode, on serve's path shapes:
//   teacher-forced: Engine(m, env_ctx(n+1024), 1); e.prefill(ids[0..n-2]); e.window({ids.back()})
//     is step 0 (the logits after the prompt); then e.window({cont[j]}) for j in 0..ns-2 gives
//     step j+1. The continuation comes from CONTDIR/<name>.txt (ids, one a line) - the reference's
//     own greedy tokens, so every config is measured along the same trajectory (the lab's exact
//     mode teacher-forces on one fixed continuation too).
//   greedy: a fresh Engine, the same prefill + window of the last prompt token, then one token a
//     window; stop at the serve EOS ids (248044, 248046 - sfnx.cpp) or NGEN.
//
// Usage: wp18_drv.exe MODEL.gguf MANIFEST OUTDIR CONTDIR [NGEN]
//   writes OUTDIR/<name>.drv.lgr and OUTDIR/<name>.drv.greedy per manifest entry.
//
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
    std::fprintf(stderr, "wp18_drv: %s\n", what.c_str());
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

// the manifest: "name prompt.bin" lines (# comments, blank lines ignored)
std::vector<std::pair<std::string, std::string>> read_manifest(const std::string& path) {
    std::vector<std::pair<std::string, std::string>> out;
    std::ifstream f(path);
    if (!f) die("cannot open manifest " + path);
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

// the continuation's ids, one a line (CONTDIR/<name>.txt)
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

// fnx_run.cpp's put_rows measure of one logits row: lse over the whole vocabulary + the top-64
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

int env_ctx(int need) {   // fnx_run.cpp's env_ctx
    const char* c = std::getenv("FNX_MAX_CTX");
    return std::max(c ? std::atoi(c) : 0, need);
}

bool is_eos(int t) {
    for (int e : EOS)
        if (t == e) return true;
    return false;
}

}   // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 5) die("usage: wp18_drv.exe MODEL.gguf MANIFEST OUTDIR CONTDIR [NGEN]");
        const std::string model_path = argv[1];
        const auto manifest = read_manifest(argv[2]);
        const std::string out_dir = argv[3];
        const std::string cont_dir = argv[4];
        const int ngen = argc > 5 ? std::atoi(argv[5]) : 64;

        fnx::Model m(model_path.c_str());
        const int vocab = m.cards[fnx::NCARD - 1].v1;
        std::printf("model loaded: vocab %d, manifest %zu prompts, NGEN %d\n", vocab, manifest.size(), ngen);
        std::fflush(stdout);

        for (const auto& it : manifest) {
            const std::string& name = it.first;
            const std::vector<int> prompt = ref_tokens(it.second.c_str());   // ref_tokens.hpp: global scope
            const std::vector<int> cont = read_cont(cont_dir + "/" + name + ".txt");
            if (cont.empty()) die(name + ": no continuation " + cont_dir + "/" + name + ".txt");
            const int ns = (int) std::min(cont.size(), (size_t) ngen);   // the steps compared

            // the teacher-forced pass: the prompt through the prompt path, then cont[0..ns-2] a
            // window at a time; step 0 is the window of the last prompt token (run_logits' shape)
            const auto t0 = std::chrono::steady_clock::now();
            {
                fnx::Engine e(m, env_ctx((int) prompt.size() + 1024), 1);
                if (prompt.size() < 2) die(name + ": prompts of one token are not handled");
                e.prefill(std::vector<int>(prompt.begin(), prompt.end() - 1));
                e.window({prompt.back()});
                std::vector<Step> steps;
                steps.push_back(measure_row(e.last_logits(1), cont[0]));
                for (int j = 0; j + 1 < ns; ++j) {
                    e.window({cont[j]});
                    steps.push_back(measure_row(e.last_logits(1), cont[j + 1]));
                }
                write_lgr(out_dir + "/" + name + ".drv.lgr", prompt, steps);
            }
            const double tf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            // the greedy pass: a fresh engine, the same prefill, then one token a window
            const auto t1 = std::chrono::steady_clock::now();
            std::vector<int> gen;
            {
                fnx::Engine e(m, env_ctx((int) prompt.size() + 1024), 1);
                e.prefill(std::vector<int>(prompt.begin(), prompt.end() - 1));
                std::vector<int> o = e.window({prompt.back()});
                gen.push_back(o[0]);
                while ((int) gen.size() < ngen && !is_eos(gen.back())) {
                    o = e.window({gen.back()});
                    gen.push_back(o[0]);
                }
                std::string ids;
                for (int t : gen) ids += std::to_string(t) + "\n";
                write_file(out_dir + "/" + name + ".drv.greedy", ids);
            }
            const double gr_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            std::printf("%s: prompt %zu tokens, %d steps teacher-forced (%.1f s), %zu greedy tokens (%.1f s)\n",
                        name.c_str(), prompt.size(), ns, tf_s, gen.size(), gr_s);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "wp18_drv: %s\n", e.what());
        return 1;
    }
}