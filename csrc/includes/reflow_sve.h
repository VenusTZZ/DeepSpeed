// SPDX-License-Identifier: Apache-2.0
// DeepSpeed Team

#pragma once

#include <arm_sve.h>
#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace reflow_sve {
// Distribute ranges independently of each OpenMP worker's active vector length.
constexpr size_t block_size = 1024;

inline svfloat32_t load(svbool_t pg, const float* src) { return svld1_f32(pg, src); }

template <typename Half>
inline svfloat32_t load(svbool_t pg, const Half* src)
{
    // Widen the raw 16-bit lanes before conversion so the FP32 predicate also masks the tail.
    auto bits = svld1uh_u32(pg, reinterpret_cast<const uint16_t*>(src));
    if constexpr (std::is_same_v<Half, c10::BFloat16>) {
        return svreinterpret_f32_u32(svlsl_n_u32_x(pg, bits, 16));
    } else {
        static_assert(std::is_same_v<Half, c10::Half>);
        return svcvt_f32_f16_x(pg, svreinterpret_f16_u32(bits));
    }
}

inline void store(svbool_t pg, float* dst, svfloat32_t value) { svst1_f32(pg, dst, value); }

template <typename Half>
inline void store(svbool_t pg, Half* dst, svfloat32_t value)
{
    svuint32_t result;
    if constexpr (std::is_same_v<Half, c10::BFloat16>) {
        // Match NEON round-to-nearest-even and canonical NaNs without requiring FEAT_BF16.
        auto bits = svreinterpret_u32_f32(value);
        auto lsb = svand_n_u32_x(pg, svlsr_n_u32_x(pg, bits, 16), 1);
        auto bias = svadd_n_u32_x(pg, lsb, 0x7fff);
        auto rounded = svlsr_n_u32_x(pg, svadd_u32_x(pg, bits, bias), 16);
        auto nan = svcmpgt_n_u32(pg, svand_n_u32_x(pg, bits, 0x7fffffff), 0x7f800000);
        result = svsel_u32(nan, svdup_u32(0x7fc0), rounded);
    } else {
        static_assert(std::is_same_v<Half, c10::Half>);
        result = svreinterpret_u32_f16(svcvt_f16_f32_x(pg, value));
    }
    svst1h_u32(pg, reinterpret_cast<uint16_t*>(dst), result);
}

template <typename F>
inline void for_range(size_t begin, size_t end, F update)
{
    // SVE vector length is per thread. Each worker predicates its own final vector.
    for (size_t i = begin; i < end; i += svcntw()) update(i, svwhilelt_b32(i, end));
}

template <bool ready, typename Half, typename State>
inline void adam(size_t begin,
                 size_t end,
                 float* params,
                 const Half* grads,
                 State* m,
                 State* v,
                 Half* output,
                 float scale,
                 float beta1,
                 float beta2,
                 float step_size,
                 float bias2,
                 float eps,
                 float decay,
                 bool adamw)
{
    for_range(begin, end, [&](size_t i, svbool_t pg) {
        auto p = load(pg, params + i);
        auto g = svmul_n_f32_x(pg, load(pg, grads + i), scale);
        if (!adamw && decay != 0) g = svmla_n_f32_x(pg, g, p, decay);
        // CPUAdam rounds the gradient products before the fused moment updates.
        auto first = svmla_n_f32_x(pg, svmul_n_f32_x(pg, g, 1 - beta1), load(pg, m + i), beta1);
        auto square = svmul_f32_x(pg, g, g);
        auto second =
            svmla_n_f32_x(pg, svmul_n_f32_x(pg, square, 1 - beta2), load(pg, v + i), beta2);
        auto denom = svmla_n_f32_x(pg, svdup_f32(eps), svsqrt_f32_x(pg, second), bias2);
        if (adamw && decay != 0) p = svmla_n_f32_x(pg, p, p, decay);
        p = svmla_n_f32_x(pg, p, svdiv_f32_x(pg, first, denom), step_size);
        if constexpr (ready) {
            store(pg, output + i, p);
        } else {
            store(pg, params + i, p);
            store(pg, m + i, first);
            store(pg, v + i, second);
        }
    });
}

template <bool ready, typename Half, typename State>
inline void lion(size_t begin,
                 size_t end,
                 float* params,
                 const Half* grads,
                 State* m,
                 Half* output,
                 float scale,
                 float beta1,
                 float beta2,
                 float lr,
                 float weight_decay)
{
    const float after_decay = 1 - lr * weight_decay;
    for_range(begin, end, [&](size_t i, svbool_t pg) {
        auto p = load(pg, params + i);
        auto g = svmul_n_f32_x(pg, load(pg, grads + i), scale);
        auto old = load(pg, m + i);
        auto direction = svmla_n_f32_x(pg, svmul_n_f32_x(pg, g, 1 - beta1), old, beta1);
        // Preserve the sign of zero, as in CPULion's -copysign(lr, direction).
        auto sign = svand_n_u32_x(pg, svreinterpret_u32_f32(direction), 0x80000000);
        auto delta =
            svreinterpret_f32_u32(sveor_u32_x(pg, sign, svreinterpret_u32_f32(svdup_f32(-lr))));
        p = weight_decay > 0 ? svmla_n_f32_x(pg, delta, p, after_decay) : svadd_f32_x(pg, p, delta);
        if constexpr (ready) {
            store(pg, output + i, p);
        } else {
            auto next = svmla_n_f32_x(pg, svmul_n_f32_x(pg, g, 1 - beta2), old, beta2);
            store(pg, params + i, p);
            store(pg, m + i, next);
        }
    });
}

template <typename Half>
inline void accumulate(size_t begin, size_t end, Half* dst, const Half* src)
{
    for_range(begin, end, [&](size_t i, svbool_t pg) {
        store(pg, dst + i, svadd_f32_x(pg, load(pg, dst + i), load(pg, src + i)));
    });
}
}  // namespace reflow_sve
