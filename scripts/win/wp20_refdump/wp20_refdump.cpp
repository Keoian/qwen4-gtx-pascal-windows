// wp20_refdump.cpp - WP20: the per-layer capture of the greedy collapse's REFERENCE side.
// The pinned llama.cpp (third_party, read-only) exposes the scheduler's eval callback through
// llama_context_params.cb_eval - no patch of llama.cpp is needed. The callback is set at context
// creation; during each llama_decode the scheduler asks (ask=true) for every node whether the user
// wants to observe it, then, after the node's range computed and synced, passes it for observation
// (ggml-backend.cpp:1809-1831). qwen4exp names its graph tensors via cb() ("name-<layer>"), and
// those names map onto the engine's dump stages one-to-one (logs/wp20-rootcause.md's table):
//   model.input_embed / hc_init  <-> engine R0
//   hc_mixed#1 (attn-side mix)   <-> engine hc_mixed (l)
//   hc_mixed#2 (ffn-side mix)    <-> engine ffn_mixed (l)
//   linear_attn_out (GDN layers) / attn_output (attn layers) <-> engine mixer_out (l)
//   ffn_out                     <-> engine ffn_out (l)
//   l_last                      <-> engine R_pending (l)
//   hc_inject#2 (ffn side)      <-> engine inj_ffn (l)
//   result_norm / result_output <-> engine result_norm / the head logits
//
// Usage: wp20_refdump.exe MODEL MANIFEST OUTDIR CONTDIR [NWINDOWS] [THREADS]
//   Per prompt: decode 0 = the whole prompt batch (its last row is engine window 0's token at the
//   last position); decode j>=1 = cont[j-1] alone (engine window j). Each decode's matched tensors
//   go to OUTDIR/<name>.refdump in wp20_dump_drv's dumpbin format (tag=1 window headers, tag=2
//   tensors with n_dims + ne[0..3] + the raw floats; the token dim is last, so each token's data is
//   one contiguous block). Env WP20_REF_NAMES=prefix,prefix,... overrides the dump list.
// ASCII only.
#define NOMINMAX
#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void die(const std::string& what) {
    std::fprintf(stderr, "wp20_refdump: %s\n", what.c_str());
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

// ---------------------------------------------------------------- the dump side

struct DumpState {
    std::string path;
    int window = -1;
    std::vector<std::string> prefixes;
    std::vector<int> seen;   // per prefix: how many tensors with that name this window already wrote
};

bool name_matches(const DumpState& s, const char* name) {
    for (size_t i = 0; i < s.prefixes.size(); ++i) {
        const std::string& p = s.prefixes[i];
        const size_t n = std::strlen(name);
        if (p.size() <= n && std::strncmp(name, p.data(), p.size()) == 0 &&
            (n == p.size() || name[p.size()] == '-'))
            return true;
    }
    return false;
}

void put_i32(std::string& b, int32_t v) { b.append((const char*) &v, 4); }

bool dump_cb(ggml_tensor* t, bool ask, void* ud) {
    DumpState& s = *static_cast<DumpState*>(ud);
    const char* name = t->name ? t->name : "";
    if (ask) return name_matches(s, name);
    // observation: the node's range computed and synced - the data is valid (CPU backend)
    const int nd = ggml_n_dims(t);
    int64_t ne[4] = {1, 1, 1, 1};
    for (int i = 0; i < nd && i < 4; ++i) ne[i] = t->ne[i];
    const int64_t total = ggml_nelements(t);
    // the token dim is last: T = ne[nd-1]; every token's data is one contiguous block
    const int64_t T = nd > 0 ? ne[nd - 1] : 1;
    // occurrence suffix for names that repeat within the window (hc_mixed, hc_inject, hc_combine)
    std::string fname = name;
    for (size_t i = 0; i < s.prefixes.size(); ++i) {
        const std::string& p = s.prefixes[i];
        if (p.size() <= std::strlen(name) && std::strncmp(name, p.data(), p.size()) == 0 &&
            (std::strlen(name) == p.size() || name[p.size()] == '-')) {
            if ((int) s.seen.size() <= (int) i) s.seen.resize(i + 1, 0);
            ++s.seen[i];
            if (s.seen[i] > 1) fname += "#" + std::to_string(s.seen[i]);
            break;
        }
    }
    std::string b;
    put_i32(b, 2);                       // tag: tensor
    put_i32(b, s.window);
    put_i32(b, -1);                      // layer: the comparator reads it from the name's suffix
    put_i32(b, (int32_t) T);
    put_i32(b, (int32_t) (total / (T ? T : 1)));
    put_i32(b, nd);                      // n_dims
    for (int i = 0; i < 4; ++i) put_i32(b, (int32_t) ne[i]);
    put_i32(b, (int32_t) fname.size());  // name_len (u32 on read; the engine's format's twin)
    b.append(fname);
    const float* data = (const float*) ggml_get_data(t);
    if (!data) {
        std::fprintf(stderr, "wp20_refdump: tensor %s has no host data (window %d) - skipped\n", name, s.window);
        return true;
    }
    b.append((const char*) data, (size_t) total * sizeof(float));
    append_file(s.path, b);
    return true;
}

std::vector<std::string> default_names() {
    return {"model.input_embed", "hc_init", "hc_mixed", "hc_inject", "hc_combine",
            "linear_attn_out", "attn_output", "attn_gated", "ffn_out", "l_last",
            "result_norm", "result_output", "state_predelta", "conv_state_at",
            "beta", "alpha", "conv_output_silu", "q_conv", "k_conv", "v_conv"};
}

// one decode call: n tokens at positions p0..p0+n-1, sequence 0 (wp18_refllama's decode_rows)
void decode_rows(llama_context* ctx, const llama_token* toks, int n, int p0) {
    llama_batch b = llama_batch_init(n, 0, 1);
    if (!b.token) die("llama_batch_init failed");
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = p0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = 1;
    }
    if (llama_decode(ctx, b) != 0) die("llama_decode failed");
    llama_batch_free(b);
}

llama_model* load_model(const std::string& path) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // the CPU backend, as WP18's reference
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

}   // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 5) die("usage: wp20_refdump.exe MODEL MANIFEST OUTDIR CONTDIR [NWINDOWS] [THREADS]");
        const std::string model_path = argv[1];
        const auto manifest = read_manifest(argv[2]);
        const std::string out_dir = argv[3];
        const std::string cont_dir = argv[4];
        const int nwin = argc > 5 ? std::atoi(argv[5]) : 4;
        int threads = argc > 6 ? std::atoi(argv[6]) : 6;

        DumpState st;
        if (const char* e = std::getenv("WP20_REF_NAMES")) {
            std::string s = e;
            size_t i = 0;
            while (i < s.size()) {
                size_t j = s.find(',', i);
                if (j == std::string::npos) j = s.size();
                if (j > i) st.prefixes.emplace_back(s, i, j - i);
                i = j + 1;
            }
        }
        if (st.prefixes.empty()) st.prefixes = default_names();

        llama_model* model = load_model(model_path);
        const llama_vocab* vocab = llama_model_get_vocab(model);
        (void) vocab;

        for (const auto& it : manifest) {
            const std::string& name = it.first;
            const std::vector<int> prompt = read_ref_bin(it.second);
            const std::vector<int> cont = read_cont(cont_dir + "/" + name + ".txt");
            if (cont.empty()) die(name + ": no continuation " + cont_dir + "/" + name + ".txt");
            const int nw = std::min(nwin, (int) cont.size() + 1);
            st.path = out_dir + "/" + name + ".refdump";
            {
                std::ofstream f(st.path, std::ios::binary | std::ios::trunc);
                if (!f) die("cannot create " + st.path);
            }

            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = (uint32_t) std::max(prompt.size() + (size_t) nw + 16, (size_t) 256);
            cp.n_batch = (uint32_t) std::max(prompt.size(), (size_t) 8);
            cp.n_threads = threads;
            cp.cb_eval = dump_cb;
            cp.cb_eval_user_data = &st;
            llama_context* ctx = llama_init_from_model(model, cp);
            if (!ctx) die(name + ": llama_init_from_model failed");

            const auto t0 = std::chrono::steady_clock::now();
            // window 0: the whole prompt batch (its last row is the engine's window-0 token)
            st.window = 0;
            st.seen.clear();
            {
                std::string b;
                put_i32(b, 1); put_i32(b, 0); put_i32(b, prompt.back());
                put_i32(b, 0); put_i32(b, (int32_t) prompt.size());
                put_i32(b, cont.empty() ? -1 : cont[0]);
                append_file(st.path, b);
            }
            decode_rows(ctx, prompt.data(), (int) prompt.size(), 0);
            std::printf("%s: window 0 (prompt %zu tokens) dumped (%.1f s)\n", name.c_str(), prompt.size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            std::fflush(stdout);
            // windows 1..nw-1: cont[0..nw-2], one a decode
            for (int w = 1; w < nw; ++w) {
                st.window = w;
                st.seen.clear();
                {
                    std::string b;
                    put_i32(b, 1); put_i32(b, w); put_i32(b, cont[(size_t) (w - 1)]);
                    put_i32(b, (int32_t) (prompt.size() + w - 1)); put_i32(b, (int32_t) (prompt.size() + w));
                    put_i32(b, w < (int) cont.size() ? cont[(size_t) w] : -1);
                    append_file(st.path, b);
                }
                const int one = cont[(size_t) (w - 1)];
                decode_rows(ctx, &one, 1, (int) prompt.size() + w - 1);
                std::printf("%s: window %d (token %d) dumped (%.1f s)\n", name.c_str(), w, one,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                std::fflush(stdout);
            }
            llama_free(ctx);
        }
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "wp20_refdump: %s\n", e.what());
        return 1;
    }
}