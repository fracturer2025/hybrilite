#include "hl_internal.h"
#include <math.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

int hl_vec_normalize(const float *src, float *dst, uint32_t dim) {
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        double v = (double)src[i];
        sum_sq += v * v;
    }
    if (sum_sq <= 1e-24) {
        memset(dst, 0, (size_t)dim * sizeof(float));
        return 0;
    }
    float inv_norm = (float)(1.0 / sqrt(sum_sq));
    for (uint32_t i = 0; i < dim; i++) {
        dst[i] = src[i] * inv_norm;
    }
    return 1;
}

void hl_vec_quantize_i8(const float *unit_src, int8_t *dst_i8, float *out_scale, uint32_t dim) {
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < dim; i++) {
        float a = fabsf(unit_src[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= 1e-12f) {
        memset(dst_i8, 0, dim);
        *out_scale = 0.0f;
        return;
    }
    float scale = max_abs / 127.0f;
    float inv_scale = 127.0f / max_abs;
    for (uint32_t i = 0; i < dim; i++) {
        float q = unit_src[i] * inv_scale;
        int qi = (int)(q >= 0.0f ? (q + 0.5f) : (q - 0.5f));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        dst_i8[i] = (int8_t)qi;
    }
    *out_scale = scale;
}

void hl_vec_dequantize_i8(const int8_t *src_i8, float scale, float *dst, uint32_t dim) {
    for (uint32_t i = 0; i < dim; i++) {
        dst[i] = (float)src_i8[i] * scale;
    }
}

float hl_dot_f32(const float *a, const float *b, uint32_t dim) {
    uint32_t i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(va, vb, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#endif
    }
    __m128 low = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);
    for (; i < dim; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        acc = vmlaq_f32(acc, va, vb);
    }
    float tmp[4];
    vst1q_f32(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < dim; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < dim; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

float hl_dot_f32_i8(const float *a, const int8_t *b, float b_scale, uint32_t dim) {
    if (b_scale == 0.0f) return 0.0f;
    uint32_t i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m128i qb = _mm_loadl_epi64((const __m128i *)(b + i));
        __m256i ib = _mm256_cvtepi8_epi32(qb);
        __m256 fb = _mm256_cvtepi32_ps(ib);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(va, fb, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, fb));
#endif
    }
    __m128 low = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);
    for (; i < dim; i++) {
        sum += a[i] * (float)b[i];
    }
    return sum * b_scale;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i] * (float)b[i];
        s1 += a[i + 1] * (float)b[i + 1];
        s2 += a[i + 2] * (float)b[i + 2];
        s3 += a[i + 3] * (float)b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < dim; i++) {
        sum += a[i] * (float)b[i];
    }
    return sum * b_scale;
#endif
}
