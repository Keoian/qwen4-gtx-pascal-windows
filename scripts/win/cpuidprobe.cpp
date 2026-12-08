// cpuid probe: what does MSVC's __cpuidex report on this box, and which bit fails?
#include <intrin.h>
#include <cstdio>

int main() {
    int info[4];
    __cpuidex(info, 0, 0);
    printf("leaf0: max=%d ebx=%.4s ecx=%.4s edx=%.4s\n", info[0], (char*)&info[1], (char*)&info[2], (char*)&info[3]);
    __cpuidex(info, 1, 0);
    printf("leaf1: eax=%08x ecx=%08x edx=%08x\n", info[0], info[2], info[3]);
    printf("  fma(ecx bit12)=%d f16c(ecx bit29)=%d\n", (info[2] >> 12) & 1, (info[2] >> 29) & 1);
    if (info[0] >= 7) {
        __cpuidex(info, 7, 0);
        printf("leaf7: ebx=%08x ecx=%08x\n", info[1], info[2]);
        printf("  avx2(ebx bit5)=%d\n", (info[1] >> 5) & 1);
    }
    return 0;
}