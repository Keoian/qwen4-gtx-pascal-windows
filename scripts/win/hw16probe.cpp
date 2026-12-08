// probe: does MSVC define __x86_64__? and which float bits does my software hw16 get wrong
// vs the engine's oracle (linked from the built cpu_experts.cpp.obj)?
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifdef __x86_64__
#pragma message("__x86_64__ IS defined")
#define PROBE_X86_64 1
#else
#pragma message("__x86_64__ is NOT defined")
#endif
#ifdef _M_X64
#pragma message("_M_X64 IS defined")
#endif

namespace fnx::cpux {
uint16_t f16_from_f32_ref(float f);   // the oracle (cpu_experts.cpp)
}

// the test's software hw16 (cpu_exact_test.cpp's MSVC branch), verbatim
static uint16_t hw16(float f) {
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
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u && ((m & 0xfffu) || (h & 1u))) ++h;   // nearest, ties to even
    return (uint16_t) (s | h);
}
static bool h_nan(uint16_t h) { return (h & 0x7c00) == 0x7c00 && (h & 1023); }
static bool same16(uint16_t a, uint16_t b) { return a == b || (h_nan(a) && h_nan(b)); }

int main() {
    long bad = 0, shown = 0;
    // the test's first loop's shape: fully random bits, and the binades fp16 covers
    for (long i = 0; i < 4000000; ++i) {
        uint32_t u = (uint32_t) (i * 2654435761u + 12345u);
        if (i & 1) u = (u & 0x80000000u) | ((uint32_t) (100 + (u >> 8) % 46) << 23) | (u & 0x7fffffu);
        float f;
        std::memcpy(&f, &u, 4);
        if (!same16(fnx::cpux::f16_from_f32_ref(f), hw16(f))) {
            if (++bad <= 10 && shown < 10) {
                ++shown;
                uint16_t a = fnx::cpux::f16_from_f32_ref(f), b = hw16(f);
                printf("MISMATCH u=%08x f=%g oracle=%04x hw16=%04x (e=%d)\n", u, (double) f, a, b, (int) ((u >> 23) & 255) - 127);
            }
            ++bad;
        }
    }
    printf("bad=%ld of 4000000\n", bad);
    return 0;
}
