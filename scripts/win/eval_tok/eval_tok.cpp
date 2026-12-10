// eval_tok.cpp - WP21: the repo's permanent tokenizer for the Qwen4-35B-A3B GGUF (the eval gate's
// text <-> ids half; before WP21 the repo had no tokenizer at all, which is why the decode collapse
// went unnoticed - WP18's report).
//
// The vocabulary is the GGUF's own tokenizer metadata, read through the pinned llama.cpp
// (third_party, 3cf0325) with the same kv_override the reference uses: tokenizer.ggml.pre
// "qwen4" -> "qwen35" (the repo's mapping, engine-q35/qwen4_vocab_gguf.py). Identical library +
// identical override => identical ids and pieces as wp18_refllama's tok/detok, by construction;
// the `verify` command proves it against the cached artifacts instead of trusting that.
//
// Usage:
//   eval_tok enc MODEL SRCDIR OUTDIR
//       every SRCDIR/*.txt (utf-8, no special tokens, same flags as wp18_refllama tok) ->
//       OUTDIR/<stem>.ids (csv) + OUTDIR/<stem>.bin (the ref-format prompt file)
//   eval_tok dec MODEL SRCDIR OUTDIR
//       every SRCDIR file whose name ends in .bin (ref-format), .ids, .greedy or .drv.greedy
//       (ids: csv or one a line) -> OUTDIR/<stem>.text, the concatenation of the pieces
//       (suffix stripped longest-first, so <name>.drv.greedy -> <name>.text)
//   eval_tok verify MODEL REFDIR
//       the gate's tokenizer checks against an eval_ref-style cache (REFDIR = prompts/ ref/ cont/):
//         1. round-trip: every prompts/<name>.bin's ids -> detok -> text -> enc -> ids2 == ids
//            (prompts listed in REFDIR/no_roundtrip.txt are exempt: their ids are synthetic and
//            are not the tokenization of any text - warmup_degen's 100,200,300)
//         2. prompts/<name>.bin's ids == prompts/<name>.ids (WP18's tokenization, same text)
//         3. ref/<name>.lgr's embedded prompt == prompts/<name>.bin's ids (cache consistency)
//         4. detok(ref/<name>.greedy) == ref/<name>.text (dec matches the reference's rendering)
//         5. cont/<name>.txt's ids == ref/<name>.greedy's ids (the drv's input is the ref's output)
//       exit 0 only when every check on every prompt passes.
//
// ASCII only. Built by scripts/win/eval_build_tok.ps1 (out-of-source CMake; the llama.cpp
// checkout stays read-only; CPU-only, GGML_CUDA off - no GPU needed).
#define NOMINMAX
#include <llama.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <windows.h>   // the *.txt / prompts walk (FindFirstFileA)

namespace {

void die(const std::string& what) {
    std::fprintf(stderr, "eval_tok: %s\n", what.c_str());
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
    if (f.fail()) die("write failed: " + path);
}

// the ref-format prompt file (ref_tokens.hpp / wp18_refllama.cpp): nl u32, "tokens", nd u32 = 1,
// ne i64, ne x f32
std::vector<int> read_ref_bin(const std::string& path) {
    const std::string b = read_file(path);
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

// ids from any of the cache's textual forms: csv, one a line, or a mix
std::vector<int> parse_ids(const std::string& b) {
    std::vector<int> ids;
    size_t i = 0;
    while (i < b.size()) {
        size_t j = i;
        while (j < b.size() && b[j] != '\n' && b[j] != ',' && b[j] != ' ' && b[j] != '\r' && b[j] != '\t') ++j;
        if (j > i) ids.push_back(std::atoi(b.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return ids;
}

llama_model* load_model(const std::string& path) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;   // the tokenizer never touches the GPU
    // the GGUF declares tokenizer.ggml.pre = "qwen4", which the pinned llama.cpp (3cf0325) does not
    // know; the repo's own tooling loads the vocabulary as "qwen35" (engine-q35/qwen4_vocab_gguf.py,
    // wp18_refllama.cpp). Same mapping here, through the loader's kv_overrides - no file is touched.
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

std::vector<int> encode(const llama_vocab* vocab, const std::string& text) {
    std::vector<llama_token> toks((size_t) text.size() * 2 + 16);
    const int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(),
                                     (int32_t) toks.size(), false, false);
    if (n < 0) die("llama_tokenize failed (" + std::to_string(n) + ")");
    std::vector<int> ids((size_t) n);
    for (int32_t i = 0; i < n; ++i) ids[(size_t) i] = toks[(size_t) i];
    return ids;
}

std::string decode(const llama_vocab* vocab, const std::vector<int>& toks) {
    std::string out;
    char buf[512];
    for (int t : toks) {
        const int32_t n = llama_token_to_piece(vocab, t, buf, sizeof buf, false, 0);
        if (n > 0) out.append(buf, (size_t) n);
    }
    return out;
}

std::string ids_csv(const std::vector<int>& ids) {
    std::string csv;
    for (size_t i = 0; i < ids.size(); ++i) csv += std::to_string(ids[i]) + (i + 1 < ids.size() ? "," : "");
    return csv;
}

// every file in DIR whose name ends with `suffix`, in name order
std::vector<std::string> list_ending(const std::string& dir, const std::string& suffix) {
    std::vector<std::string> out;
    WIN32_FIND_DATAA fd;
    const std::string pat = dir + "\\*" + suffix;
    HANDLE h = FindFirstFileA(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return out;
    do {
        if (fd.cFileName[0] != '.') out.push_back(fd.cFileName);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    std::sort(out.begin(), out.end());
    return out;
}

int cmd_enc(int argc, char** argv) {
    if (argc < 5) die("enc needs MODEL SRCDIR OUTDIR");
    llama_model* model = load_model(argv[2]);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const std::vector<std::string> names = list_ending(argv[3], ".txt");
    if (names.empty()) die("no *.txt in " + std::string(argv[3]));
    for (const std::string& fn : names) {
        const std::string stem = fn.substr(0, fn.size() - 4);
        const std::vector<int> ids = encode(vocab, read_file(std::string(argv[3]) + "/" + fn));
        write_ref_bin(std::string(argv[4]) + "/" + stem + ".bin", ids);
        write_file(std::string(argv[4]) + "/" + stem + ".ids", ids_csv(ids));
        std::printf("%s: %zu tokens\n", stem.c_str(), ids.size());
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

// the suffixes dec accepts, longest first (so <name>.drv.greedy strips to <name>)
const char* DEC_SUFFIXES[] = {".drv.greedy", ".greedy", ".ids", ".bin"};

std::string strip_suffix(const std::string& fn) {
    for (const char* s : DEC_SUFFIXES) {
        const size_t n = strlen(s);
        if (fn.size() > n && fn.compare(fn.size() - n, n, s) == 0) return fn.substr(0, fn.size() - n);
    }
    return std::string();
}

int cmd_dec(int argc, char** argv) {
    if (argc < 5) die("dec needs MODEL SRCDIR OUTDIR");
    llama_model* model = load_model(argv[2]);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    int n = 0;
    for (const char* suf : DEC_SUFFIXES) {
        for (const std::string& fn : list_ending(argv[3], suf)) {
            // ".greedy" would also match the ".drv.greedy" files (already handled above): skip them
            if (suf == std::string(".greedy") && fn.size() > 11 && fn.compare(fn.size() - 11, 11, ".drv.greedy") == 0) continue;
            const std::string stem = strip_suffix(fn);
            if (stem.empty()) continue;
            std::vector<int> ids;
            if (suf == std::string(".bin")) {
                ids = read_ref_bin(std::string(argv[3]) + "/" + fn);
            } else {
                ids = parse_ids(read_file(std::string(argv[3]) + "/" + fn));
                if (ids.empty()) { std::fprintf(stderr, "%s: no ids found\n", fn.c_str()); continue; }
            }
            write_file(std::string(argv[4]) + "/" + stem + ".text", decode(vocab, ids));
            ++n;
        }
    }
    if (n == 0) die("no decodable files (.bin/.ids/.greedy/.drv.greedy) in " + std::string(argv[3]));
    std::printf("decoded %d file(s)\n", n);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

// the .lgr's embedded prompt ids (LGR1: magic, k u32, np i32, np x i32) - just enough to check
// the cache's internal consistency, not to measure anything
std::vector<int> lgr_prompt(const std::string& path) {
    const std::string b = read_file(path);
    if (b.size() < 12 || b.compare(0, 4, "LGR1") != 0) die(path + ": not an LGR1 file");
    int32_t np = 0;
    memcpy(&np, b.data() + 8, 4);
    if (np < 0 || (size_t)(12 + 4 * (size_t) np) > b.size()) die(path + ": bad prompt count");
    std::vector<int> ids((size_t) np);
    for (int32_t i = 0; i < np; ++i) memcpy(&ids[(size_t) i], b.data() + 12 + 4 * (size_t) i, 4);
    return ids;
}

int cmd_verify(int argc, char** argv) {
    if (argc < 4) die("verify needs MODEL REFDIR");
    const std::string ref = argv[3];
    // prompts whose ids are not a tokenization of any text (e.g. warmup_degen's synthetic 100,200,300):
    // the round-trip check does not apply to them; everything else must still hold
    std::vector<std::string> no_rt;
    {
        std::ifstream f(ref + "/no_roundtrip.txt");
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            no_rt.push_back(line);
        }
    }
    auto listed = [&](const std::string& stem) {
        return std::find(no_rt.begin(), no_rt.end(), stem) != no_rt.end();
    };
    llama_model* model = load_model(argv[2]);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    int fails = 0, checks = 0;
    auto check = [&](bool ok, const std::string& what) {
        ++checks;
        if (!ok) { ++fails; std::fprintf(stderr, "VERIFY FAIL: %s\n", what.c_str()); }
    };
    for (const std::string& fn : list_ending(ref + "/prompts", ".bin")) {
        const std::string stem = fn.substr(0, fn.size() - 4);
        const std::vector<int> ids = read_ref_bin(ref + "/prompts/" + fn);
        const std::string text = decode(vocab, ids);
        // 1. round-trip: ids -> text -> ids (not for prompts listed in no_roundtrip.txt)
        if (listed(stem)) {
            std::printf("%s: %zu tokens - round-trip SKIPPED (no_roundtrip.txt)\n", stem.c_str(), ids.size());
        } else {
            const std::vector<int> ids2 = encode(vocab, text);
            check(ids == ids2, stem + ": round-trip detok->enc changed the ids (" + std::to_string(ids.size()) +
                                     " vs " + std::to_string(ids2.size()) + " tokens)");
        }
        // 2. the cached csv (WP18's tokenization) is the same ids
        const std::string csv_path = ref + "/prompts/" + stem + ".ids";
        std::ifstream cf(csv_path);
        if (!cf) {
            check(false, stem + ": no cached " + stem + ".ids");
        } else {
            check(parse_ids(read_file(csv_path)) == ids, stem + ": .ids differs from .bin");
        }
        // 3. the reference .lgr was measured on this very prompt
        const std::string lgr_path = ref + "/ref/" + stem + ".lgr";
        std::ifstream lf(lgr_path);
        if (!lf) {
            check(false, stem + ": no cached ref/" + stem + ".lgr");
        } else {
            check(lgr_prompt(lgr_path) == ids, stem + ": ref/" + stem + ".lgr holds another prompt");
        }
        // 4. dec reproduces the reference's own rendering of its greedy continuation
        const std::string gr = ref + "/ref/" + stem + ".greedy", gt = ref + "/ref/" + stem + ".text";
        std::ifstream gf(gr);
        if (!gf) {
            check(false, stem + ": no cached ref/" + stem + ".greedy");
        } else {
            std::ifstream tf(gt);
            if (!tf) check(false, stem + ": no cached ref/" + stem + ".text");
            else {
                const std::string want((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
                check(decode(vocab, parse_ids(read_file(gr))) == want, stem + ": dec(ref greedy) != ref .text");
            }
        }
        // 5. the drv's continuation input is the reference's own output
        const std::string ct = ref + "/cont/" + stem + ".txt";
        std::ifstream tf2(ct);
        if (!tf2) {
            check(false, stem + ": no cached cont/" + stem + ".txt");
        } else {
            std::ifstream gf2(gr);
            if (gf2) check(parse_ids(read_file(ct)) == parse_ids(read_file(gr)), stem + ": cont differs from ref greedy");
        }
        std::printf("%s: %zu tokens, %zu bytes of text\n", stem.c_str(), ids.size(), text.size());
    }
    llama_model_free(model);
    llama_backend_free();
    std::printf("verify: %d checks, %d failure(s)\n", checks, fails);
    return fails ? 1 : 0;
}

}   // namespace

int main(int argc, char** argv) {
    if (argc < 2) die("usage: see the file header");
    const std::string cmd = argv[1];
    try {
        if (cmd == "enc") return cmd_enc(argc, argv);
        if (cmd == "dec") return cmd_dec(argc, argv);
        if (cmd == "verify") return cmd_verify(argc, argv);
    } catch (const std::exception& e) {
        die(std::string("exception: ") + e.what());
    }
    die("unknown command " + cmd);
}