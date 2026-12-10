// wp18_refllama.cpp - WP18: the fp32 reference for the FP32-path quality gate.
// Runs the same Qwen4-35B-A3B-UD-Q2_K_XL GGUF on the CPU through the pinned llama.cpp
// (3cf0325, which carries qwen4exp) and dumps, per prompt:
//   - a greedy continuation (ids + detokenized text), and
//   - the lab's teacher-forced top-64+LSE dump in the .lgr format fnx_run.cpp writes
//     (LGR1: k, np, prompt ids, ns, then per step {tok i32, lse f32, k x (id i32, logit f32)},
//     top-64 by logit desc then id asc; lse = log-sum-exp over the whole vocabulary).
// llama.cpp's CPU backend dequantizes the file's weights and accumulates in fp32: an
// independent, higher-precision reference than the engine's fp16-chain expert kernels.
//
// Usage:
//   wp18_refllama tok MODEL SRCDIR OUTDIR
//       tokenize every *.txt in SRCDIR (utf-8, no special tokens) with the model's vocabulary:
//       OUTDIR/name.bin (the ref-format prompt file) + OUTDIR/name.ids (comma-separated, for
//       the serve request lines); prints the counts
//   wp18_refllama run MODEL MANIFEST NGEN OUTDIR [THREADS]
//       manifest lines: "name prompt.bin". Per prompt: a fresh context; greedy up to NGEN
//       (stop after an end-of-generation token) -> OUTDIR/name.greedy (ids, one a line) and
//       OUTDIR/name.text (detokenized); then a teacher-forced pass on those very tokens
//       (step 0 = the logits after the prompt, step i fed cont[0..i-1]) -> OUTDIR/name.lgr
//   wp18_refllama logref MODEL MANIFEST CONTDIR OUTDIR [THREADS]
//       as run, but the continuation comes from CONTDIR/name.txt (ids, one a line)
//   wp18_refllama detok MODEL SRCDIR OUTDIR
//       every SRCDIR/name.greedy (ids, one a line or comma-separated) rendered to
//       OUTDIR/name.text - one model load for all of them
//
// ASCII only. Built by scripts/win/wp18_build_refllama.ps1 (out-of-source; the llama.cpp
// checkout stays read-only).
#define NOMINMAX   // windows.h's min/max macros would break std::min/std::max below
#include <llama.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>
#include <windows.h>   // the *.txt walk in cmd_tok (FindFirstFileA)

namespace {

constexpr int TOPK = 64;

void die(const std::string& what) {
    std::fprintf(stderr, "wp18_refllama: %s\n", what.c_str());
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

// the ref-format prompt file (ref_tokens.hpp): nl u32, "tokens", nd u32 = 1, ne i64, ne x f32
std::vector<int> read_ref_bin(const std::string& path) {
    std::string b = read_file(path);
    if (b.size() < 4 + 4 + 1 + 4 + 8) die(path + ": too short");
    size_t o = 0;
    uint32_t nl = 0, nd = 0;
    int64_t ne = 0;
    memcpy(&nl, b.data() + o, 4); o += 4;
    if (nl != 6 || b.compare(o, 6, "tokens") != 0) die(path + ": not a ref prompt file");
    o += 6;
    memcpy(&nd, b.data() + o, 4); o += 4;
    if (nd != 1) die(path + ": tokens record is not one-dimensional");
    memcpy(&ne, b.data() + o, 8); o += 8;
    if (ne < 1 || (size_t)(o + 4 * ne) != b.size()) die(path + ": bad token count or short file");
    std::vector<int> ids((size_t) ne);
    for (int64_t i = 0; i < ne; ++i) {
        float x = 0;
        memcpy(&x, b.data() + o + 4 * i, 4);
        if (!(x >= 0.f && x < 16777216.f) || x != (float)(int) x) die(path + ": a value is not a token id");
        ids[(size_t) i] = (int) x;
    }
    return ids;
}

void write_ref_bin(const std::string& path, const std::vector<int>& ids) {
    std::string b;
    const uint32_t nl = 6, nd = 1;
    const int64_t ne = (int64_t) ids.size();
    b.append((const char*) &nl, 4);
    b.append("tokens", 6);
    b.append((const char*) &nd, 4);
    b.append((const char*) &ne, 8);
    for (int t : ids) {
        const float x = (float) t;
        b.append((const char*) &x, 4);
    }
    write_file(path, b);
}

struct Manifest {
    std::vector<std::pair<std::string, std::string>> items;   // name, prompt .bin
};

Manifest read_manifest(const std::string& path) {
    Manifest m;
    std::ifstream f(path);
    if (!f) die("cannot open manifest " + path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        size_t sp = line.find_first_of(" \t");
        if (sp == std::string::npos) die("manifest line wants 'name prompt.bin': " + line);
        m.items.emplace_back(line.substr(0, sp), line.substr(sp + 1));
    }
    if (m.items.empty()) die("manifest " + path + " is empty");
    return m;
}

// one decode call: n tokens at positions p0..p0+n-1, sequence 0, logits where want[i] != 0.
// llama_batch_init(n, 0, 1) allocates per-token arrays: seq_id[i] is token i's own one-element
// array of sequence ids (hence seq_id[i][0], not seq_id[0][i]), and n_seq_id[i] counts them.
// The requested rows are then llama_get_logits_ith 0..count-1, in batch order.
void decode_rows(llama_context* ctx, const llama_token* toks, int n, int p0, const int* want) {
    llama_batch b = llama_batch_init(n, 0, 1);
    if (!b.token) die("llama_batch_init failed");
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = p0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = want[i] ? 1 : 0;
    }
    if (llama_decode(ctx, b) != 0) die("llama_decode failed");
    llama_batch_free(b);
}

int argmax_top1(const float* logits, int n_vocab) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < n_vocab; ++i)
        if (logits[i] > bv) {   // strict: the smallest id wins a tie, as the .lgr top-1 does
            bv = logits[i];
            best = i;
        }
    return best;
}

struct Step {
    int32_t tok = 0;
    float lse = 0;
    std::vector<int32_t> id;
    std::vector<float> v;
};

// the lab's put_rows measure of one logits row: lse over the whole vocabulary + the top-64
Step measure_row(const float* logits, int n_vocab, int32_t tok) {
    float mx = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, logits[i]);
    double s = 0;
    for (int i = 0; i < n_vocab; ++i) s += std::exp((double) logits[i] - mx);
    Step st;
    st.tok = tok;
    st.lse = (float)(mx + std::log(s));
    std::vector<int> idx((size_t) n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) {
        return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    });
    st.id.resize(TOPK);
    st.v.resize(TOPK);
    for (int k = 0; k < TOPK; ++k) {
        st.id[k] = idx[k];
        st.v[k] = logits[idx[k]];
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

std::string detok(const llama_vocab* vocab, const std::vector<int>& toks) {
    std::string out;
    char buf[512];
    for (int t : toks) {
        const int32_t n = llama_token_to_piece(vocab, t, buf, sizeof buf, false, 0);
        if (n > 0) out.append(buf, (size_t) n);
    }
    return out;
}

struct CtxGuard {
    llama_context* ctx = nullptr;
    ~CtxGuard() { if (ctx) llama_free(ctx); }
};

// feed n tokens at positions p0.., asking the logits of token `logits_at` alone
void feed(llama_context* ctx, const std::vector<int>& toks, int p0, int logits_at) {
    const int n = (int) toks.size();
    std::vector<int> want((size_t) n, 0);
    if (logits_at >= 0) want[(size_t) logits_at] = 1;
    decode_rows(ctx, toks.data(), n, p0, want.data());
}

llama_model* load_model(const std::string& path) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // the reference is the CPU backend, as the lab's q8_exact.sh tradition has it
    // The GGUF declares tokenizer.ggml.pre = "qwen4", which the pinned llama.cpp (3cf0325) does not
    // know; this repo's own tooling loads the vocabulary as "qwen35" instead (engine-q35/
    // qwen4_vocab_gguf.py and serve_qwen4.py: Qwen4 keeps the Qwen3.5 series' BPE vocabulary).
    // Same mapping here, through the loader's kv_overrides - no file is touched.
    llama_model_kv_override ov[2] = {};
    ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
    snprintf(ov[0].key, sizeof ov[0].key, "%s", "tokenizer.ggml.pre");
    snprintf(ov[0].val_str, sizeof ov[0].val_str, "%s", "qwen35");
    ov[1].key[0] = '\0';
    mp.kv_overrides = ov;
    llama_model* model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) die("llama_model_load_from_file failed: " + path);
    return model;
}

int cmd_tok(int argc, char** argv) {
    if (argc < 5) die("tok needs MODEL SRCDIR OUTDIR");
    llama_model* model = load_model(argv[2]);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    // every *.txt in SRCDIR, in name order
    std::vector<std::string> names;
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((std::string(argv[3]) + "\\*.txt").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) die("no *.txt in " + std::string(argv[3]));
    do {
        if (fd.cFileName[0] == '.') continue;
        names.emplace_back(fd.cFileName);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    std::sort(names.begin(), names.end());
    for (const std::string& fn : names) {
        const std::string stem = fn.substr(0, fn.size() - 4);
        const std::string text = read_file(std::string(argv[3]) + "/" + fn);
        std::vector<llama_token> toks((size_t) text.size() * 2 + 16);
        const int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(),
                                         (int32_t) toks.size(), false, false);
        if (n < 0) die(stem + ": llama_tokenize failed (" + std::to_string(n) + ")");
        std::vector<int> ids((size_t) n);
        for (int32_t i = 0; i < n; ++i) ids[(size_t) i] = toks[(size_t) i];
        write_ref_bin(std::string(argv[4]) + "/" + stem + ".bin", ids);
        std::string csv;
        for (size_t i = 0; i < ids.size(); ++i) csv += std::to_string(ids[i]) + (i + 1 < ids.size() ? "," : "");
        write_file(std::string(argv[4]) + "/" + stem + ".ids", csv);
        std::printf("%s: %zu tokens\n", stem.c_str(), ids.size());
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

// one prompt's two passes, each on a fresh context. cont_from_own: greedy first, then
// teacher-force it; else the continuation is read from cont_dir/name.txt.
void run_prompt(llama_model* model, const llama_vocab* vocab, const std::string& name, const std::string& prompt_path,
                const std::string& out_dir, int ngen, int threads, const std::string* cont_dir) {
    const std::vector<int> prompt = read_ref_bin(prompt_path);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) std::max(prompt.size() + (size_t) ngen + 16, (size_t) 256);
    cp.n_batch = (uint32_t) std::max(prompt.size(), (size_t) 8);
    cp.n_threads = threads;

    std::vector<int> cont;
    std::string text;
    if (cont_dir) {
        std::ifstream f(*cont_dir + "/" + name + ".txt");
        if (!f) die(name + ": no continuation file " + *cont_dir + "/" + name + ".txt");
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            cont.push_back(std::atoi(line.c_str()));
        }
    } else {
        {   // greedy: feed the whole prompt, take the last row's argmax, then one token a step
            CtxGuard g;
            g.ctx = llama_init_from_model(model, cp);
            if (!g.ctx) die(name + ": llama_init_from_model failed");
            feed(g.ctx, prompt, 0, (int) prompt.size() - 1);
            // get_logits_ith takes the batch token index (llama-context.cpp:879): the last prompt
            // token's row is the one that predicts the first generated token
            int cur = argmax_top1(llama_get_logits_ith(g.ctx, (int) prompt.size() - 1), n_vocab);
            if (!llama_vocab_is_eog(vocab, cur)) cont.push_back(cur);
            std::vector<int> one(1);
            int p = (int) prompt.size();
            while ((int) cont.size() < ngen && !cont.empty() && !llama_vocab_is_eog(vocab, cont.back())) {
                one[0] = cont.back();
                feed(g.ctx, one, p, 0);
                cont.push_back(argmax_top1(llama_get_logits_ith(g.ctx, 0), n_vocab));
                ++p;
            }
        }
        text = detok(vocab, cont);
    }

    {   // the teacher-forced pass on a fresh context: step 0 after the prompt, then cont[0..ns-2] fed
        CtxGuard g2;
        g2.ctx = llama_init_from_model(model, cp);
        if (!g2.ctx) die(name + ": second context failed");
        feed(g2.ctx, prompt, 0, (int) prompt.size() - 1);
        std::vector<Step> steps;
        steps.push_back(measure_row(llama_get_logits_ith(g2.ctx, (int) prompt.size() - 1), n_vocab, cont.empty() ? 0 : cont[0]));
        std::vector<int> one(1);
        for (size_t i = 0; i + 1 < cont.size(); ++i) {
            one[0] = cont[i];
            feed(g2.ctx, one, (int) prompt.size() + (int) i, 0);
            steps.push_back(measure_row(llama_get_logits_ith(g2.ctx, 0), n_vocab, cont[i + 1]));
        }
        write_lgr(out_dir + "/" + name + ".lgr", prompt, steps);
    }
    if (!cont_dir) {
        std::string ids;
        for (int t : cont) ids += std::to_string(t) + "\n";
        write_file(out_dir + "/" + name + ".greedy", ids);
        write_file(out_dir + "/" + name + ".text", text);
    }
    std::printf("%s: prompt %zu tokens, %zu continuation tokens, steps to %s.lgr\n", name.c_str(), prompt.size(),
                cont.size(), out_dir.c_str());
    std::fflush(stdout);
}

// detok MODEL SRCDIR OUTDIR: every <name>.greedy in SRCDIR (ids, one a line or comma-separated)
// rendered to OUTDIR/<name>.text with the model's vocabulary pieces - one model load for all.
int cmd_detok(int argc, char** argv) {
    if (argc < 5) die("detok needs MODEL SRCDIR OUTDIR");
    llama_model* model = load_model(argv[2]);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    std::vector<std::string> names;
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((std::string(argv[3]) + "\\*.greedy").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) die("no *.greedy in " + std::string(argv[3]));
    do {
        if (fd.cFileName[0] != '.') names.emplace_back(fd.cFileName);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    std::sort(names.begin(), names.end());
    for (const std::string& fn : names) {
        const std::string stem = fn.substr(0, fn.size() - 7);
        const std::string b = read_file(std::string(argv[3]) + "/" + fn);
        std::vector<int> ids;
        size_t i = 0;
        while (i < b.size()) {
            size_t j = i;
            while (j < b.size() && b[j] != '\n' && b[j] != ',' && b[j] != ' ' && b[j] != '\r') ++j;
            if (j > i) ids.push_back(std::atoi(b.substr(i, j - i).c_str()));
            i = j + 1;
        }
        write_file(std::string(argv[4]) + "/" + stem + ".text", detok(vocab, ids));
        std::printf("%s: %zu tokens\n", stem.c_str(), ids.size());
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

int cmd_run(int argc, char** argv, bool logref_mode) {
    if (argc < (logref_mode ? 6 : 5))
        die(logref_mode ? "logref needs MODEL MANIFEST CONTDIR OUTDIR [THREADS]" : "run needs MODEL MANIFEST NGEN OUTDIR [THREADS]");
    const std::string model_path = argv[2];
    const Manifest man = read_manifest(argv[3]);
    int ngen = 64;
    std::string cont_dir;
    std::string out_dir;
    int threads = 6;
    if (logref_mode) {
        cont_dir = argv[4];
        out_dir = argv[5];
        if (argc > 6) threads = std::atoi(argv[6]);
    } else {
        ngen = std::atoi(argv[4]);
        out_dir = argv[5];
        if (argc > 6) threads = std::atoi(argv[6]);
    }
    llama_model* model = load_model(model_path);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::printf("model loaded: vocab %d, threads %d, %s\n", n_vocab, threads, logref_mode ? "logref" : "run");
    std::fflush(stdout);
    for (const auto& it : man.items)
        run_prompt(model, vocab, it.first, it.second, out_dir, ngen, threads, logref_mode ? &cont_dir : nullptr);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

}   // namespace

int main(int argc, char** argv) {
    if (argc < 2) die("usage: see the file header");
    const std::string cmd = argv[1];
    try {
        if (cmd == "tok") return cmd_tok(argc, argv);
        if (cmd == "detok") return cmd_detok(argc, argv);
        if (cmd == "run") return cmd_run(argc, argv, false);
        if (cmd == "logref") return cmd_run(argc, argv, true);
    } catch (const std::exception& e) {
        die(std::string("exception: ") + e.what());
    }
    die("unknown command " + cmd);
}