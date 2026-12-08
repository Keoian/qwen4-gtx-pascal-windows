// do MSVC's vector F16C conversions compile AND run under /arch:AVX2?
#include <immintrin.h>
#include <cstdio>

int main() {
    const float f = 1.5f;
    // float -> half (vector, RNE) -> float (vector): the rn16s replacement shape
    __m128i h = _mm_cvtps_ph(_mm_set1_ps(f), _MM_FROUND_TO_NEAREST_INT);
    float back = _mm_cvtss_f32(_mm_cvtph_ps(h));
    printf("rn16s shape: 1.5 -> half 0x%04x -> %f\n", (unsigned) _mm_extract_epi16(h, 0), (double) back);
    // half_s replacement shape: broadcast a half, convert, lane 0
    __m128i hv = _mm_set1_epi16((short) 0x3c00);
    printf("half_s shape: 0x3c00 -> %f\n", (double) _mm_cvtss_f32(_mm_cvtph_ps(hv)));
    // the ymm forms rn16 uses
    __m256 v = _mm256_set1_ps(3.25f);
    __m256 rt = _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    printf("rn16 shape: 3.25 -> %f\n", (double) _mm_cvtss_f32(_mm256_castps256_ps128(rt)));
    // a value that exercises rounding: 1.0000001 (not representable in fp16)
    __m128i h2 = _mm_cvtps_ph(_mm_set1_ps(1.0000001f), _MM_FROUND_TO_NEAREST_INT);
    printf("rounding: 1.0000001 -> half 0x%04x -> %f\n", (unsigned) _mm_extract_epi16(h2, 0),
           (double) _mm_cvtss_f32(_mm_cvtph_ps(h2)));
    return 0;
}
