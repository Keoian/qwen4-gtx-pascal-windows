// cpu_exact_test.cpp: FNX_CPU_EXACT's arithmetic (src/cpu_experts.cpp), no GPU.
//   cpu_exact_test [N]        1. the oracle (binary16 on the integers) on known answers, its rounding against F16C on N million floats;
//                             2. the kernels' fp16 FMA (fma16z, in its rounding mode) against the oracle on N million random triples
//                                (as the kernels see them, any finite values, sums aimed at midpoints), on every first and every
//                                third operand, on the zeros' signs;
//                             3. the exact kernels (every gate|up and down type, 1-4 lanes, 1-3 tokens) against the card's steps done
//                                with the oracle, bit for bit, directly and through the pool
//   cpu_exact_test bench NTOK THREADS REPS
//                             one expert half (640 x 2560 gate|up, 2560 x 320 down), Q4_K / IQ4_NL, random blocks: the fp32 path and
//                             the exact one
//   cpu_exact_test real GU.bin DN.bin NTOK THREADS REPS
//                             the same on one card's half of a real expert (tune/sample_expert.py writes the two files; the types by
//                             their sizes): a model's scales are closer together than random ones, so its decode is the model's
// The card's side of the claim (its HFMA2 and row kernels against these steps) needs a GPU: tools/cpu_exact_gpu_test.cu.
#include "cpu_experts.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <immintrin.h>

using namespace fnx::cpux;

namespace {
std::mt19937_64 rng(20261123);
int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float bitsf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
bool h_nan(uint16_t h) { return (h & 0x7c00) == 0x7c00 && (h & 1023); }
bool same16(uint16_t a, uint16_t b) { return a == b || (h_nan(a) && h_nan(b)); }
bool same32(float a, float b) { return fbits(a) == fbits(b) || (std::isnan(a) && std::isnan(b)); }
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("f16c")))
uint16_t hw16(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }
#else
// MSVC has no F16C intrinsics at all (no /arch level exposes them): the software float -> half
// (nearest, ties to even — model.cpp's f32_to_f16 — with NaN staying NaN and Inf staying Inf), so
// the oracle check below becomes oracle against an independent software conversion instead of
// against the hardware instruction
uint16_t hw16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u, ex = (u >> 23) & 0xffu;
    if (ex == 255) return (uint16_t) (s | ((u & 0x7fffffu) ? 0x7e00u : 0x7c00u));
    const int e = (int) ex - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {   // subnormal or zero in f16
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u && ((m & ((1u << (shift - 1)) - 1)) || (h & 1u))) ++h;
        return (uint16_t) (s | h);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00u);   // overflow to infinity
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u && ((m & 0xfffu) || (h & 1u))) ++h;   // nearest, ties to even
    return (uint16_t) (s | h);
}
#endif

// a finite half: mostly in `lo..hi` binades (exponent fields), sometimes anything finite (subnormals, zeros, both signs)
uint16_t rnd_half(int lo, int hi, bool sign = true) {
    uint16_t h;
    if (rng() % 8 == 0) {
        do h = (uint16_t) rng(); while ((h & 0x7c00) == 0x7c00);
    } else h = (uint16_t) (((lo + rng() % (hi - lo + 1)) << 10) | (rng() & 1023));
    if (sign && (rng() & 1)) h |= 0x8000;
    else if (!sign) h &= 0x7fff;
    return h;
}

void test_oracle(long n) {
    // known answers
    const uint16_t one = 0x3c00, two = 0x4000;
    CHECK(f16_fma_ref(one, one, one) == two, "1*1+1");
    CHECK(f16_fma_ref(0x3e00, 0x3956, 0x0001) == 0x3c01, "1.5 * 0.6669921875 + 2^-24 = 1.0009765625 (0x3c01), not 1.0: got %04x",
          f16_fma_ref(0x3e00, 0x3956, 0x0001));
    CHECK(hw16(f16_to_f32(0x3e00) * f16_to_f32(0x3956) + f16_to_f32(0x0001)) == 0x3c00,
          "the same case through fp32 and one rounding to fp16 gives 1.0 (double rounding): the case the exact path is for");
    CHECK(f16_fma_ref(0x7bff, two, 0) == 0x7c00, "65504*2 -> inf");
    CHECK(f16_fma_ref(0x0001, one, 0x0001) == 0x0002, "subnormal sum");
    CHECK(f16_fma_ref(0x0000, one, 0x8000) == 0x0000, "+0 + -0 = +0");
    CHECK(f16_fma_ref(0x8000, one, 0x8000) == 0x8000, "-0 + -0 = -0");
    CHECK(f16_fma_ref(one, one, 0xbc00) == 0x0000, "1 - 1 = +0");
    CHECK(f16_fma_ref(0x3555, 0x3555, 0) == hw16(f16_to_f32(0x3555) * f16_to_f32(0x3555)), "a product rounded once");
    CHECK(h_nan(f16_fma_ref(0x7c00, 0, one)), "inf * 0");
    CHECK(h_nan(f16_fma_ref(0x7c00, one, 0xfc00)), "inf - inf");
    CHECK(f16_fma_ref(0x7c00, one, 0x7c00) == 0x7c00, "inf + inf");
    // the oracle's rounding (the fma's too) against the hardware's float -> half on random floats and on every half's neighbourhood
    long bad = 0;
    for (long i = 0; i < n; ++i) {
        uint32_t u = (uint32_t) rng();
        if (i & 1) u = (u & 0x80000000u) | ((uint32_t) (100 + rng() % 46) << 23) | (u & 0x7fffffu);   // the binades fp16 covers
        const float f = bitsf(u);
        if (!same16(f16_from_f32_ref(f), hw16(f))) ++bad;
    }
    for (uint32_t h = 0; h < 0x7c00; ++h) {
        const uint32_t c = fbits(f16_to_f32((uint16_t) h));
        for (int d = -4; d <= 4; ++d) {   // the half itself, the floats around it, and around the midpoints above it
            const float f1 = bitsf(c + d), f2 = bitsf(c + (1u << 12) + d);
            if (!same16(f16_from_f32_ref(f1), hw16(f1)) || !same16(f16_from_f32_ref(f2), hw16(f2))) ++bad;
        }
    }
    CHECK(bad == 0, "oracle rounding differs from F16C in %ld cases", bad);
    if (!bad) std::printf("oracle: known answers, and its rounding against F16C on %ld random floats and around every half\n", n);
}

void test_fma16z(long n) {
    if (!have_simd()) {
        std::printf("fma16z: no AVX2 here, skipped\n");
        return;
    }
    long bad = 0, naive = 0, cases = 0, inf_cases = 0, inf_bad = 0;
    alignas(32) float w[8], x[8], c[8], out[8];
    uint16_t hw[8], hx[8], hc[8];
    auto fin = [](uint16_t h) { return (h & 0x7c00) != 0x7c00; };
    auto run = [&] {
        fma16z_x8(w, x, c, out);
        for (int i = 0; i < 8; ++i) {
            const uint16_t ref = f16_fma_ref(hw[i], hx[i], hc[i]);
            const bool same = same16(hw16(out[i]), ref) && same32(out[i], f16_to_f32(ref));
            if (!fin(hw[i]) || !fin(hx[i]) || !fin(hc[i])) {   // an infinite or NaN operand: the oracle's bits or NaN (never a finite value or an infinity of its own)
                ++inf_cases;
                if (!same && out[i] == out[i]) ++inf_bad;
                continue;
            }
            if (!same) ++bad;
            if (!same16(hw16(w[i] * x[i] + c[i]), ref)) ++naive;   // fp32 then fp16: wrong where it double-rounds
            ++cases;
        }
    };
    for (long i = 0; i < n / 8; ++i) {
        const int mode = (int) (i % 4);   // 0, 1: weights x activations as the kernels see them; 2, 3: any finite values
        for (int k = 0; k < 8; ++k) {
            hw[k] = mode >= 2 ? rnd_half(1, 30) : rnd_half(5, 13);
            hx[k] = mode >= 2 ? rnd_half(1, 30) : rnd_half(8, 18);
            hc[k] = mode == 0 ? rnd_half(1, 16) : rnd_half(1, 30);
            const float p = f16_to_f32(hw[k]) * f16_to_f32(hx[k]);
            if (mode == 1 && (rng() & 1)) {   // c near -w*x: cancellation, sums in the subnormal range
                hc[k] = hw16(-p);
                hc[k] = (uint16_t) (hc[k] + (int) (rng() % 5) - 2);
                if ((hc[k] & 0x7c00) == 0x7c00) hc[k] = 0;
            }
            if (mode == 3) {   // aim the sum at a midpoint (or just beside one): c = the fp16 value nearest (a random midpoint - w*x)
                const uint16_t m = rnd_half(1, 30);
                const float mid = bitsf(fbits(f16_to_f32(m)) + (1u << 12));
                hc[k] = hw16(mid - p);
                hc[k] = (uint16_t) (hc[k] + (int) (rng() % 3) - 1);
                if ((hc[k] & 0x7c00) == 0x7c00) hc[k] = 0;
            }
            w[k] = f16_to_f32(hw[k]), x[k] = f16_to_f32(hx[k]), c[k] = f16_to_f32(hc[k]);
        }
        run();
    }
    for (uint32_t a = 0; a < 65536; ++a) {   // every first operand (infinities and NaN included)
        for (int k = 0; k < 8; ++k) {
            hw[k] = (uint16_t) a;
            hx[k] = rnd_half(1, 30);
            hc[k] = rnd_half(1, 30);
            w[k] = f16_to_f32(hw[k]), x[k] = f16_to_f32(hx[k]), c[k] = f16_to_f32(hc[k]);
        }
        run();
    }
    for (uint32_t a = 0; a < 65536; ++a) {   // every third operand against small products: sums in every binade, the subnormal ones too; and against zeros
        for (int k = 0; k < 8; ++k) {
            hw[k] = k < 6 ? rnd_half(1, 12) : (uint16_t) ((rng() & 1) << 15), hx[k] = k == 7 ? (uint16_t) ((rng() & 1) << 15) : rnd_half(1, 12), hc[k] = (uint16_t) a;
            w[k] = f16_to_f32(hw[k]), x[k] = f16_to_f32(hx[k]), c[k] = f16_to_f32(hc[k]);
        }
        run();
    }
    for (int a = 0; a < 16; ++a) {   // the zeros' signs: every combination of a zero product and a zero addend
        for (int k = 0; k < 8; ++k) {
            hw[k] = (uint16_t) ((a & 1) << 15), hx[k] = (uint16_t) (((a >> 1) & 1) << 15 | (k & 1 ? 0x3c00 : 0)), hc[k] = (uint16_t) (((a >> 2) & 1) << 15);
            if (a & 8) std::swap(hw[k], hx[k]);
            w[k] = f16_to_f32(hw[k]), x[k] = f16_to_f32(hx[k]), c[k] = f16_to_f32(hc[k]);
        }
        run();
    }
    CHECK(bad == 0, "fma16z differs from the oracle in %ld of %ld cases", bad, cases);
    CHECK(inf_bad == 0, "fma16z: %ld of %ld cases with an infinite or NaN operand are neither the oracle's bits nor NaN", inf_bad, inf_cases);
    CHECK(naive > 0, "no case where fp32-then-fp16 is wrong: the test does not reach the midpoints");
    if (!bad && !inf_bad)
        std::printf("fma16z: %ld cases bit for bit the oracle's (fp32-then-fp16 would have differed in %ld of them); %ld more with an infinite or NaN operand: "
                    "the oracle's bits or NaN\n", cases, naive, inf_cases);
}

// random blocks: every byte random, the fp16 fields in the ranges given (exponent fields)
void fill_row(uint32_t type, int n, uint8_t* p, int lo, int hi) {
    const size_t rb = row_bytes(type, n);
    for (size_t i = 0; i < rb; ++i) p[i] = (uint8_t) rng();
    auto put = [&](size_t off, uint16_t v) { std::memcpy(p + off, &v, 2); };
    switch (type) {
        case T_IQ4_NL: for (int b = 0; b < n / 32; ++b) put((size_t) b * 18, rnd_half(lo, hi, false)); break;
        case T_Q5_1: for (int b = 0; b < n / 32; ++b) put((size_t) b * 24, rnd_half(lo, hi, false)), put((size_t) b * 24 + 2, (uint16_t) (rnd_half(lo, hi, false) | 0x8000)); break;
        case T_Q8_0: for (int b = 0; b < n / 32; ++b) put((size_t) b * 34, rnd_half(lo, hi, false)); break;
        case T_Q4_K: for (int b = 0; b < n / 256; ++b) put((size_t) b * 144, rnd_half(lo, hi, false)), put((size_t) b * 144 + 2, rnd_half(lo, hi, false)); break;
        case T_Q5_K: for (int b = 0; b < n / 256; ++b) put((size_t) b * 176, rnd_half(lo, hi, false)), put((size_t) b * 176 + 2, rnd_half(lo, hi, false)); break;
        case T_Q6_KH: for (int b = 0; b < n / 128; ++b) put((size_t) b * 106 + 104, rnd_half(lo, hi, false)); break;
        default: break;
    }
}

void test_kernels(bool through_pool) {
    const int N = 2560, R = 48;   // R rows of each kind (not a multiple of 16: the kernels' tails)
    long rows = 0, bad = 0;
    const uint64_t ref0 = exact_ref_runs();
    Pool pool(3, {});
    for (uint32_t gt : {T_Q4_K, T_Q5_K})
        for (uint32_t dt : {T_IQ4_NL, T_Q5_1, T_Q8_0, T_Q5_K, T_Q6_KH})
            for (int lanes : {1, 2, 4})
                for (int nt : {1, 3})
                    for (int range = 0; range < 2; ++range) {   // 0: scales and values as in a model; 1: wide (ties, subnormals, overflow)
                        // a card's FF: Flash-Next's 320, Qwen4-35B's 256 for its K-quant down rows (whole super-blocks)
                        const int ffs = dt == T_Q5_K || dt == T_Q6_KH ? 256 : 320;
                        const int slo = range ? 1 : 3, shi = range ? 20 : 8;
                        std::vector<uint8_t> gu((size_t) 2 * ffs * row_bytes(gt, N)), dn((size_t) N * row_bytes(dt, ffs));
                        for (int j = 0; j < 2 * ffs; ++j) fill_row(gt, N, gu.data() + (size_t) j * row_bytes(gt, N), slo, shi);
                        for (int i = 0; i < N; ++i) fill_row(dt, ffs, dn.data() + (size_t) i * row_bytes(dt, ffs), slo, shi);
                        std::vector<uint16_t> x16((size_t) nt * N), h16((size_t) nt * ffs);
                        for (auto& v : x16) v = range ? rnd_half(1, 22) : rnd_half(9, 17);
                        for (auto& v : h16) v = range ? rnd_half(1, 22) : rnd_half(6, 16);
                        std::vector<float> x(x16.size()), h(h16.size()), gout((size_t) nt * 2 * ffs, -1.f), out((size_t) nt * N, -1.f);
                        f16_to_f32(x16.data(), x.data(), x.size());
                        f16_to_f32(h16.data(), h.data(), h.size());
                        Work w;
                        w.gu_type = gt, w.dn_type = dt, w.ffs = ffs, w.N = N, w.x = x.data(), w.x_stride = N, w.out_stride = N;
                        w.exact = true, w.gu_lanes = lanes;
                        Expert e;
                        e.gu = gu.data(), e.dn = dn.data(), e.n = nt, e.h = h.data(), e.out = out.data(), e.gu_out = gout.data();
                        for (int k = 0; k < nt; ++k) e.rows[k] = k;
                        w.ex = &e, w.m = 1;
                        if (through_pool) {
                            pool.run_gu(w);
                            pool.run_down(w);
                        } else {
                            gu_chunk(w, e, 0, R);
                            gu_chunk(w, e, ffs - R, ffs);
                            down_chunk(w, e, 0, R);
                            down_chunk(w, e, N - R, N);
                        }
                        auto gcheck = [&](int part, int j) {
                            for (int k = 0; k < nt; ++k) {
                                const float ref = gu_row_card_ref(gt, gu.data() + (size_t) (part * ffs + j) * row_bytes(gt, N), N, x16.data() + (size_t) k * N, lanes);
                                const float got = gout[(size_t) k * 2 * ffs + (size_t) part * ffs + j];
                                ++rows;
                                if (!same32(got, ref)) {
                                    if (++bad <= 5) std::printf("  gate|up %s lanes %d part %d row %d token %d: %.9g, the card's steps %.9g\n", type_name(gt), lanes, part, j, k, got, ref);
                                }
                            }
                        };
                        auto dcheck = [&](int i) {
                            for (int k = 0; k < nt; ++k) {
                                const float ref = dn_row_card_ref(dt, dn.data() + (size_t) i * row_bytes(dt, ffs), ffs, h16.data() + (size_t) k * ffs);
                                const float got = out[(size_t) k * N + i];
                                ++rows;
                                if (!same32(got, ref)) {
                                    if (++bad <= 5) std::printf("  down %s row %d token %d: %.9g, the card's steps %.9g\n", type_name(dt), i, k, got, ref);
                                }
                            }
                        };
                        for (int part = 0; part < 2; ++part)
                            for (int j = 0; j < R; ++j) gcheck(part, j), gcheck(part, ffs - R + j);
                        for (int i = 0; i < R; ++i) dcheck(i), dcheck(N - R + i);
                    }
    const long refs = (long) (exact_ref_runs() - ref0);
    CHECK(bad == 0, "exact kernels%s: %ld of %ld row sums differ from the card's steps", through_pool ? " (pool)" : "", bad, rows);
    CHECK(refs > 0, "exact kernels%s: no run left fp16's range: the oracle's path was not reached", through_pool ? " (pool)" : "");
    if (!bad) std::printf("exact kernels%s: %ld row sums bit for bit the card's steps (Q4_K/Q5_K gate|up with 1, 2, 4 lanes; IQ4_NL/Q5_1/Q8_0/Q5_K/Q6_K-half down; 1 and 3 tokens); "
                "%ld runs past fp16's range by the oracle\n", through_pool ? ", through the pool" : "", rows, refs);
}

// FNX_ROWS_F32 (WP13): the IQ3 references (cpu_experts.cpp) — the card's IQ3_XXS gate|up / IQ3_S / IQ4_XS
// down rows in both arithmetics. What is checked here (the bit-cross-check against the card itself is
// cpu_exact_gpu_test.cu, which needs a GPU and is not a ctest member):
//   1. the contract's premise: exact_ok excludes the three types (the mirror claims no exactness it cannot
//      deliver — the AVX2 IQ3 kernels are 4a's work), so FNX_ROWS_F32 cannot desync the exact path;
//   2. both regimes run, are finite and deterministic, and differ (the flag is not wired to nothing);
//   3. the decode's values: the reference against ggml's dequantize (decode_row — the CPU fp32 path's
//      reader) times x in fp32 — the same values in a different order and rounding, so a small relative
//      difference; a wrong grid index, sign bit or scale would be O(1).
void test_iq3_refs() {
    CHECK(!exact_ok(T_IQ3_XXS, T_IQ3_S), "exact_ok must not claim IQ3_XXS gu / IQ3_S down");
    CHECK(!exact_ok(T_IQ3_XXS, T_IQ4_XS), "exact_ok must not claim IQ3_XXS gu / IQ4_XS down");
    CHECK(!exact_ok(T_IQ3_XXS, T_Q4_K) && !exact_ok(T_IQ3_XXS, T_Q5_K), "exact_ok must not claim IQ3_XXS gu");
    CHECK(!exact_ok(T_Q4_K, T_IQ3_S) && !exact_ok(T_Q4_K, T_IQ4_XS) && !exact_ok(T_Q5_K, T_IQ3_S) && !exact_ok(T_Q5_K, T_IQ4_XS),
          "exact_ok must not claim IQ3 down");
    std::mt19937_64 rng(20261209);
    // a valid row: every byte random, each 256-value block's d a finite non-zero fp16 in [2^-10, 2^-4]
    // (the decode's scale; a zero/subnormal d would make the decode check meaningless). The d range keeps
    // IQ4_XS's decoded weights (kvalues x dd, dd = d*(ls-32)) below ~250, so with the x below the card's
    // fp16 chains stay finite — the fp16 regime's inf/NaN behaviour (opposite-sign chains folding to a
    // NaN) is the covered types' wide-range test's business, not this decode check's.
    auto fill = [&](uint32_t ty, std::vector<uint8_t>& v) {
        const size_t bb = ty == T_IQ3_XXS ? 98 : ty == T_IQ3_S ? 110 : 136;
        for (size_t b = 0; b < v.size() / bb; ++b) {
            uint8_t* p = v.data() + b * bb;
            for (size_t i = 0; i < bb; ++i) p[i] = (uint8_t) rng();
            const uint16_t dh = (uint16_t) (((5 + rng() % 7) << 10) | (rng() & 1023u));
            std::memcpy(p, &dh, 2);
        }
    };
    long n_checked = 0;
    for (uint32_t ty : {T_IQ3_XXS, T_IQ3_S, T_IQ4_XS}) {
        const bool gu = ty == T_IQ3_XXS;
        const int n = gu ? 2048 : 512;   // this model's gu row (N) and down row (ffs a card)
        const int lanes_max = gu ? 8 : 2;
        std::vector<uint8_t> row(size_t(16) * n / 256 * (ty == T_IQ3_XXS ? 98 : ty == T_IQ3_S ? 110 : 136));
        fill(ty, row);
        std::vector<uint16_t> x16(size_t(4) * n);
        // model-like activations: normal-mode halves 2^-9 .. ~1, both signs. NOT rnd_half: its one-in-eight
        // fully random mode reaches +-65504, and a 62 x 65504 product overflows the card's fp16 chains —
        // opposite-sign infinities folding to a NaN in `half_f(lo) + half_f(hi)` is the covered types'
        // wide-range test's business (its same32 tolerates NaN == NaN), not this decode check's.
        for (auto& v : x16) v = (uint16_t) (((6 + rng() % 9) << 10) | (rng() & 1023u)) | ((rng() & 1u) << 15);
        std::vector<float> xf(x16.size()), dec(n);
        f16_to_f32(x16.data(), xf.data(), xf.size());
        decode_row(ty, row.data(), n, dec.data());
        const float ggml = dot(dec.data(), xf.data(), n);
        double abs_sum = 0;   // the scale a wrong decode (a wrong sign bit, grid index or scale) shows up at
        for (int i = 0; i < n; ++i) abs_sum += std::fabs((double) dec[i] * xf[i]);
        for (int lanes : {1, 2, 4, 8}) {
            if (lanes > lanes_max) continue;
            float a = gu ? gu_row_card_ref(ty, row.data(), n, x16.data(), lanes, true)
                         : dn_row_card_ref(ty, row.data(), n, x16.data(), lanes, true);
            const float a2 = gu ? gu_row_card_ref(ty, row.data(), n, x16.data(), lanes, true)
                                : dn_row_card_ref(ty, row.data(), n, x16.data(), lanes, true);
            const float b = gu ? gu_row_card_ref(ty, row.data(), n, x16.data(), lanes, false)
                               : dn_row_card_ref(ty, row.data(), n, x16.data(), lanes, false);
            CHECK(std::isfinite(a) && std::isfinite(b), "%s lanes %d: a regime not finite (%.9g / %.9g)", type_name(ty), lanes, a, b);
            CHECK(same32(a, a2), "%s lanes %d: not deterministic", type_name(ty), lanes);
            CHECK(!same32(a, b), "%s lanes %d: the regimes give the same bits — the flag would be a no-op", type_name(ty), lanes);
            // the decode's values: the fp32 regime against ggml's dequantize times x — the same values in
            // a different order and rounding (the fp32 accumulation's ~1e-4 of the term scale; IQ4_XS's card
            // weights carry finish_s' two fp16 roundings, ~1e-3 of it, cancelling over the row). A wrong
            // grid index, sign bit or scale deviates at the term scale itself — 1% separates them.
            const double rel = std::fabs((double) a - ggml) / std::fmax(1e-30, abs_sum);
            CHECK(rel <= 0.01, "%s lanes %d: %.9g against ggml's %.9g (%.3e of the term scale > 1e-2): the decode or the chain is wrong",
                  type_name(ty), lanes, a, ggml, rel);
            ++n_checked;
        }
    }
    std::printf("iq3 refs: %ld row sums (IQ3_XXS gu 1/2/4/8 lanes, IQ3_S/IQ4_XS down 1/2) in both regimes: finite, deterministic, "
                "regimes differ, and the fp32 regime within 1%% of ggml's dequantize's term scale; exact_ok excludes the three types\n", n_checked);
}

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int bench(int nt, int threads, int reps) {
    const int N = 2560, ffs = 320;
    const uint32_t gt = T_Q4_K, dt = T_IQ4_NL;
    std::vector<uint8_t> gu((size_t) 2 * ffs * row_bytes(gt, N)), dn((size_t) N * row_bytes(dt, ffs));
    for (int j = 0; j < 2 * ffs; ++j) fill_row(gt, N, gu.data() + (size_t) j * row_bytes(gt, N), 3, 8);
    for (int i = 0; i < N; ++i) fill_row(dt, ffs, dn.data() + (size_t) i * row_bytes(dt, ffs), 3, 8);
    std::vector<uint16_t> x16((size_t) nt * N);
    for (auto& v : x16) v = rnd_half(9, 17);
    std::vector<uint16_t> h16((size_t) nt * ffs);
    for (auto& v : h16) v = rnd_half(6, 16);
    std::vector<float> x(x16.size()), h(h16.size()), gout((size_t) nt * 2 * ffs), out((size_t) nt * N);
    f16_to_f32(x16.data(), x.data(), x.size());
    f16_to_f32(h16.data(), h.data(), h.size());
    Pool pool(threads - 1, {});
    for (int exact = 0; exact < 2; ++exact) {
        Work w;
        w.gu_type = gt, w.dn_type = dt, w.ffs = ffs, w.N = N, w.x = x.data(), w.x_stride = N, w.out_stride = N, w.exact = exact != 0;
        Expert e;
        e.gu = gu.data(), e.dn = dn.data(), e.n = nt, e.h = h.data(), e.out = out.data(), e.gu_out = gout.data();
        for (int k = 0; k < nt; ++k) e.rows[k] = k;
        w.ex = &e, w.m = 1;
        double best = 1e30, bg = 1e30;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_ms();
            pool.run_gu(w);
            const double t1 = now_ms();
            pool.run_down(w);
            const double t2 = now_ms();
            best = std::min(best, t2 - t0), bg = std::min(bg, t1 - t0);
        }
        std::printf("%-6s one expert half, %d token(s), %d thread(s): %.1f us (gate|up %.1f, down %.1f)\n", exact ? "exact" : "fp32", nt, threads, best * 1e3,
                    bg * 1e3, (best - bg) * 1e3);
    }
    return 0;
}
// one card's half of a real expert: Gaussian rows; for the exact path h from the gate|up sums (a SwiGLU of this CPU's: only the sizes
// of h's values matter to the time)
int real(const char* fgu, const char* fdn, int nt, int threads, int reps) {
    const int N = 2560, ffs = 320;
    auto size_of = [](const char* f) {
        FILE* h = std::fopen(f, "rb");
        if (!h) return -1L;
        std::fseek(h, 0, SEEK_END);
        const long n = std::ftell(h);
        std::fclose(h);
        return n;
    };
    const long sg = size_of(fgu), sd = size_of(fdn);
    uint32_t gt = 0, dt = 0;
    for (uint32_t ty : {T_Q4_K, T_Q5_K})
        if (sg == (long) (2 * ffs * row_bytes(ty, N))) gt = ty;
    for (uint32_t ty : {T_IQ4_NL, T_Q5_1, T_Q8_0})
        if (sd == (long) (N * row_bytes(ty, ffs))) dt = ty;
    if (!gt || !dt) return std::printf("%s (%ld bytes) / %s (%ld bytes): not 640 x 2560 gate|up rows of Q4_K or Q5_K and 2560 x 320 down rows of IQ4_NL, Q5_1 or Q8_0\n", fgu, sg, fdn, sd), 1;
    std::vector<uint8_t> gu((size_t) sg), dn((size_t) sd);
    FILE* f = std::fopen(fgu, "rb");
    if (!f || std::fread(gu.data(), 1, gu.size(), f) != gu.size()) return std::printf("cannot read %s\n", fgu), 1;
    std::fclose(f);
    f = std::fopen(fdn, "rb");
    if (!f || std::fread(dn.data(), 1, dn.size(), f) != dn.size()) return std::printf("cannot read %s\n", fdn), 1;
    std::fclose(f);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> x16((size_t) nt * N);
    for (auto& v : x16) v = hw16(nd(rng));
    std::vector<float> x(x16.size()), h((size_t) nt * ffs), gout((size_t) nt * 2 * ffs), out((size_t) nt * N);
    f16_to_f32(x16.data(), x.data(), x.size());
    Pool pool(threads - 1, {});
    for (int exact = 0; exact < 2; ++exact) {
        Work w;
        w.gu_type = gt, w.dn_type = dt, w.ffs = ffs, w.N = N, w.x = x.data(), w.x_stride = N, w.out_stride = N, w.exact = exact != 0;
        Expert e;
        e.gu = gu.data(), e.dn = dn.data(), e.n = nt, e.h = h.data(), e.out = out.data(), e.gu_out = gout.data();
        for (int k = 0; k < nt; ++k) e.rows[k] = k;
        w.ex = &e, w.m = 1;
        double best = 1e30, bg = 1e30;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_ms();
            pool.run_gu(w);
            const double t1 = now_ms();
            if (exact)
                for (int k = 0; k < nt; ++k)
                    for (int i = 0; i < ffs; ++i) {
                        const float g = gout[(size_t) k * 2 * ffs + i];
                        h[(size_t) k * ffs + i] = f16_to_f32(hw16(g / (1.0f + std::exp(-g)) * gout[(size_t) k * 2 * ffs + ffs + i]));
                    }
            const double t1b = now_ms();
            pool.run_down(w);
            const double t2 = now_ms();
            if (t2 - t1b + t1 - t0 < best) best = t2 - t1b + t1 - t0, bg = t1 - t0;
        }
        std::printf("%-6s a real expert half (%s / %s), %d token(s), %d thread(s): %.1f us (gate|up %.1f, down %.1f)\n", exact ? "exact" : "fp32", type_name(gt),
                    type_name(dt), nt, threads, best * 1e3, bg * 1e3, (best - bg) * 1e3);
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc >= 6 && std::string(argv[1]) == "real") return real(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]), argc > 6 ? std::atoi(argv[6]) : 10);
    if (argc >= 2 && std::string(argv[1]) == "bench")
        return bench(argc > 2 ? std::atoi(argv[2]) : 1, argc > 3 ? std::atoi(argv[3]) : 1, argc > 4 ? std::atoi(argv[4]) : 20);
    const long n = (argc > 1 ? std::atol(argv[1]) : 8) * 1000000L;
    std::printf("AVX2+FMA+F16C: %s\n", have_simd() ? "yes" : "no (the exact kernels run the oracle's steps)");
    test_oracle(n);
    test_fma16z(n);
    test_kernels(false);
    test_kernels(true);
    test_iq3_refs();
    std::printf(fails ? "cpu_exact_test: %d FAILED\n" : "cpu_exact_test: all passed\n", fails);
    return fails ? 1 : 0;
}
