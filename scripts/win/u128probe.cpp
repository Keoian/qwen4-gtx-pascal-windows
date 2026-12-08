// u128 cast probe: what does MSVC accept for (unsigned) u128 and (q & 1) in bool context?
#include <cstdint>
#include <cstdio>

struct u128 {
    uint64_t lo = 0, hi = 0;
    u128() {}
    u128(uint64_t l, uint64_t h = 0) : lo(l), hi(h) {}
    u128 operator<<(unsigned s) const {
        if (s == 0) return *this;
        if (s >= 128) return u128();
        if (s >= 64) return u128(lo << (s - 64));
        return u128(lo << s, (hi << s) | (lo >> (64 - s)));
    }
    u128 operator>>(unsigned s) const {
        if (s == 0) return *this;
        if (s >= 128) return u128();
        if (s >= 64) return u128(hi >> (s - 64));
        return u128((lo >> s) | (hi << (64 - s)), hi >> s);
    }
    u128 operator+(const u128& o) const { return u128(lo + o.lo, hi + o.hi + (lo + o.lo < lo ? 1u : 0u)); }
    u128 operator-(const u128& o) const { return u128(lo - o.lo, hi - o.hi - (lo < o.lo ? 1u : 0u)); }
    u128& operator++() { *this = *this + u128(1); return *this; }
    bool operator==(const u128& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const u128& o) const { return !(*this == o); }
    bool operator>(const u128& o) const { return hi != o.hi ? hi > o.hi : lo > o.lo; }
    bool operator<(const u128& o) const { return o > *this; }
    u128 operator&(const u128& o) const { return u128(lo & o.lo, hi & o.hi); }
    explicit operator uint64_t() const { return lo; }
    explicit operator bool() const { return (lo | hi) != 0; }
};

int main() {
    u128 q(1500);
    u128 mag(7);
    // the exact shapes cpu_experts.cpp uses:
    bool a = (mag == 0);
    u128 r = mag >> 2;
    if ((r & 1)) a = !a;                       // & result in bool context
    unsigned x = (unsigned) (q - 1024);        // C-style cast u128 -> unsigned
    unsigned y = (unsigned) q;
    uint64_t z = (uint64_t) q;
    printf("%d %u %u %llu\n", a, x, y, (unsigned long long) z);
    return 0;
}