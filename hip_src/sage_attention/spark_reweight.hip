// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Spark-H3's global virtual-query reweighting, RDNA port.  Each key block is
// summarized around the mean target-video query (AK, AV, log-mass).  Unrouted
// blocks are then accumulated for every real query row into the same
// online-softmax carrier Sol's exact INT8 kernel consumes.
//
// Differences from the CUDA source this mirrors (sage_attention/spark_reweight.cu):
//   * HIP's INT8 carriers are stored in natural order, so the CUDA perm_d /
//     perm_key_inv shuffles in the quantization kernel are identity here; see
//     sol_common.h.  rksb keeps the CUDA layout (per key row, (scale, bias)),
//     and the bias is the log-mass in log2 units, which is exactly what
//     quant_k_rows already writes for key_bias.
//   * __nv_bfloat16 -> __bf16, cudaStream_t -> hipStream_t, __shfl_*_sync ->
//     __shfl_* (wave32, see the static_assert in sage_common.h).
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_common.h"

namespace {
using namespace comfy::hip_backend::sol;

constexpr int HD = kHeadDim, BLK = kBlock;

__device__ __forceinline__ float anchor_to_f32(float x) { return x; }
__device__ __forceinline__ float anchor_to_f32(__bf16 x) { return static_cast<float>(x); }
__device__ __forceinline__ void store_anchor(float* out, float x) { *out = x; }
__device__ __forceinline__ void store_anchor(__bf16* out, float x) {
    *out = static_cast<__bf16>(x);
}

// permutation is (B, H, video_tokens); rows past video_tokens are the packed
// prefix (text / audio / reference) and are never reblocked.
__device__ __forceinline__ int source_token(
    int t, const void* __restrict__ permutation, int index64,
    int video_tokens, int bh) {
    if (!permutation || t >= video_tokens) return t;
    const int64_t off = (int64_t)bh * video_tokens + t;
    return index64 ? (int)((const int64_t*)permutation)[off]
                   : ((const int32_t*)permutation)[off];
}

template <typename A>
__global__ void spark_anchor_from_blocks_kernel(
    const float* __restrict__ qmean, A* __restrict__ anchor,
    int video_tokens, int NPAD) {
    const int bh = blockIdx.x, d = threadIdx.x;
    float sum = 0.f;
    const int blocks = (video_tokens + BLK - 1) / BLK;
    for (int qb = 0; qb < blocks; ++qb) {
        const int len = imin(BLK, video_tokens - qb * BLK);
        sum = fmaf(qmean[((int64_t)bh * NPAD + qb) * HD + d], (float)len, sum);
    }
    store_anchor(anchor + (int64_t)bh * HD + d, sum / (float)video_tokens);
}

template <typename E, typename A>
__global__ void spark_anchor_kernel(const E* __restrict__ q,
                                    A* __restrict__ anchor,
                                    int T, int H, int video_tokens) {
    const int bh = blockIdx.x, b = bh / H, h = bh % H, d = threadIdx.x;
    float sum = 0.f;
    for (int t = 0; t < video_tokens; ++t)
        sum += to_float(q[((int64_t)b * T + t) * H * HD + h * HD + d]);
    store_anchor(anchor + (int64_t)bh * HD + d, sum / (float)video_tokens);
}

// Weighted K/V summary plus the block's total attention mass in log2 units.
// The sixty-four weights are materialized once per block (lane 0) rather than
// once per output channel.
template <typename E, typename A>
__global__ void spark_summary_kernel(
    const E* __restrict__ k, const E* __restrict__ v,
    const A* __restrict__ anchor,
    __bf16* __restrict__ ak, __bf16* __restrict__ av,
    float* __restrict__ lm, int T, int H, int NTB, float scale_log2,
    const void* __restrict__ permutation, int index64, int video_tokens) {
    __shared__ float scores[BLK];
    __shared__ float reduce[HD];
    __shared__ float smax, sden;
    const int kb = blockIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t0 = kb * BLK, len = imin(BLK, T - t0);
    const A* a = anchor + (int64_t)bh * HD;

    for (int i = warp; i < len; i += 4) {
        float dot = 0.f;
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh);
        const E* row = k + ((int64_t)b * T + src_t) * H * HD + h * HD;
#pragma unroll
        for (int d = lane; d < HD; d += 32)
            dot = fmaf(anchor_to_f32(a[d]), to_float(row[d]), dot);
#pragma unroll
        for (int off = 16; off; off >>= 1)
            dot += __shfl_down(dot, off, 32);
        if (lane == 0) scores[i] = dot * scale_log2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = kNeg;
        for (int i = 0; i < len; ++i) m = fmaxf(m, scores[i]);
        float den = 0.f;
        for (int i = 0; i < len; ++i) {
            const float w = exp2f(scores[i] - m);
            scores[i] = w;
            den += w;
        }
        smax = m;
        sden = den;
    }
    __syncthreads();

    const int d = threadIdx.x;
    float sk = 0.f, sv = 0.f;
    for (int i = 0; i < len; ++i) {
        const float w = scores[i];
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh);
        const int64_t off = ((int64_t)b * T + src_t) * H * HD + h * HD + d;
        sk = fmaf(w, to_float(k[off]), sk);
        sv = fmaf(w, to_float(v[off]), sv);
    }
    sk /= sden;
    sv /= sden;
    const int64_t out = ((int64_t)bh * NTB + kb) * HD + d;
    ak[out] = static_cast<__bf16>(sk);
    av[out] = static_cast<__bf16>(sv);
    reduce[d] = anchor_to_f32(a[d]) * sk;
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] += reduce[d + width];
        __syncthreads();
    }
    if (d == 0)
        lm[(int64_t)bh * NTB + kb] =
            smax + log2f(sden) - reduce[0] * scale_log2;
}

// Query-granularity tail: every real query row attends the weighted summaries of
// the blocks this row did not route exactly.  `bits` is the route bitmask
// (B, H, NQ, ceil(NTB/32)); bits set = routed exactly, so they are skipped here
// and merged by Sol's exact kernel instead.
template <typename E>
__global__ void spark_tail_kernel(
    const E* __restrict__ q, const uint32_t* __restrict__ bits,
    const __bf16* __restrict__ ak,
    const __bf16* __restrict__ av,
    const float* __restrict__ lm, const float* __restrict__ vsc,
    __bf16* __restrict__ row_o, float* __restrict__ row_m,
    float* __restrict__ row_l,
    int T, int H, int NQ, int NTB, float scale_log2) {
    const int qb = blockIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int W = (NTB + 31) >> 5;
    const uint32_t* my_bits = bits + ((int64_t)bh * NQ + qb) * W;
    const int d0 = lane * 4;

    for (int ri = warp; ri < BLK; ri += 4) {
        const int t = qb * BLK + ri;
        if (t >= T) continue;
        const E* qrow = q + ((int64_t)b * T + t) * H * HD + h * HD;
        float qv[4], oval[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 4; ++j) qv[j] = to_float(qrow[d0 + j]);
        float m = kNeg, l = 0.f;
        for (int kb = 0; kb < NTB; ++kb) {
            if (my_bits[kb >> 5] & (1u << (kb & 31))) continue;
            const int64_t base = ((int64_t)bh * NTB + kb) * HD;
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                dot = fmaf(qv[j], static_cast<float>(ak[base + d0 + j]), dot);
#pragma unroll
            for (int off = 16; off; off >>= 1)
                dot += __shfl_down(dot, off, 32);
            const float score = __shfl(dot, 0, 32) * scale_log2 +
                                lm[(int64_t)bh * NTB + kb];
            const float mn = fmaxf(m, score);
            const float alpha = m <= kNeg ? 0.f : exp2f(m - mn);
            const float beta = exp2f(score - mn);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                oval[j] = oval[j] * alpha + beta * static_cast<float>(av[base + d0 + j]);
            l = l * alpha + beta;
            m = mn;
        }
        const int64_t out = ((int64_t)b * T + t) * H * HD + h * HD + d0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float scaled = l > 0.f ? oval[j] * (255.f / vsc[(int64_t)bh * HD + d0 + j]) : 0.f;
            row_o[out + j] = static_cast<__bf16>(scaled);
        }
        if (lane == 0) {
            const int64_t s = ((int64_t)b * T + t) * H + h;
            row_m[s] = m;
            row_l[s] = l * 255.f;
        }
    }
}

template <typename E, typename A>
__global__ void spark_summary_quant_kernel(
    const E* __restrict__ k, const E* __restrict__ v,
    const A* __restrict__ anchor,
    __bf16* __restrict__ ak, __bf16* __restrict__ av,
    float* __restrict__ lm, const float* __restrict__ kmean,
    const float* __restrict__ vsc,
    int8_t* __restrict__ rki, float2* __restrict__ rksb,
    int8_t* __restrict__ rv,
    int T, int H, int NTB, int RTP, float scale_log2,
    const void* __restrict__ permutation, int index64, int video_tokens) {
    __shared__ float scores[BLK];
    __shared__ float reduce[HD];
    __shared__ float smax, sden, slm;
    const int kb = blockIdx.x, bh = blockIdx.y, b = bh / H, h = bh % H;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int t0 = kb * BLK, len = imin(BLK, T - t0);
    const A* a = anchor + (int64_t)bh * HD;

    for (int i = warp; i < len; i += 4) {
        float dot = 0.f;
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh);
        const E* row = k + ((int64_t)b * T + src_t) * H * HD + h * HD;
#pragma unroll
        for (int d = lane; d < HD; d += 32)
            dot = fmaf(anchor_to_f32(a[d]), to_float(row[d]), dot);
#pragma unroll
        for (int off = 16; off; off >>= 1)
            dot += __shfl_down(dot, off, 32);
        if (lane == 0) scores[i] = dot * scale_log2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = kNeg;
        for (int i = 0; i < len; ++i) m = fmaxf(m, scores[i]);
        float den = 0.f;
        for (int i = 0; i < len; ++i) {
            const float w = exp2f(scores[i] - m);
            scores[i] = w;
            den += w;
        }
        smax = m;
        sden = den;
    }
    __syncthreads();

    const int d = threadIdx.x;
    float sk = 0.f, sv = 0.f;
    for (int i = 0; i < len; ++i) {
        const float w = scores[i];
        const int src_t = source_token(t0 + i, permutation, index64, video_tokens, bh);
        const int64_t off = ((int64_t)b * T + src_t) * H * HD + h * HD + d;
        sk = fmaf(w, to_float(k[off]), sk);
        sv = fmaf(w, to_float(v[off]), sv);
    }
    sk /= sden;
    sv /= sden;
    const __bf16 sk_bf = static_cast<__bf16>(sk);
    const __bf16 sv_bf = static_cast<__bf16>(sv);
    reduce[d] = anchor_to_f32(a[d]) * sk;
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] += reduce[d + width];
        __syncthreads();
    }
    if (d == 0) slm = smax + log2f(sden) - reduce[0] * scale_log2;
    __syncthreads();

    const float x = static_cast<float>(sk_bf) - kmean[(int64_t)bh * HD + d];
    reduce[d] = fabsf(x);
    __syncthreads();
    for (int width = HD / 2; width; width >>= 1) {
        if (d < width) reduce[d] = fmaxf(reduce[d], reduce[d + width]);
        __syncthreads();
    }
    const float kscale = fmaxf(reduce[0] / 127.f, 1e-8f);
    // Natural order: no perm_d / perm_key_inv on this backend.
    const int physical = kb;
    rki[((int64_t)bh * RTP + physical) * HD + d] = q8(x, 1.f / kscale);
    // Block-major: a key block's 128 channels are contiguous, so the tail kernel's
    // per-block read is one coalesced 128-byte line instead of 128 strided ones.
    rv[((int64_t)bh * RTP + physical) * HD + d] =
        q8(static_cast<float>(sv_bf), 1.f / vsc[(int64_t)bh * HD + d]);
    if (d == 0)
        rksb[(int64_t)bh * RTP + physical] = make_float2(kscale, slm);
}

// Weighted summaries quantized from workspace INT8 carriers (kiP/ksb/vTi), using
// this step's exact anchor. Because kiP is already centered by kmean_used, both
// softmax weights and the log-mass bias are shift-invariant, and rki lands in the
// exact same kmean_used coordinate frame as kiP; vTi is already scaled by 1/vsc.
__global__ __launch_bounds__(HD) void spark_summary_quant_from_int8_kernel(
    const int8_t* __restrict__ ki, const float2* __restrict__ ksb,
    const int8_t* __restrict__ vT, const float* __restrict__ anchor,
    int8_t* __restrict__ rki, float2* __restrict__ rksb, int8_t* __restrict__ rv,
    int T, int Tp, int NTB, int RTP, float scale_log2) {
    __shared__ float sw[BLK];
    __shared__ float sksc[BLK];
    __shared__ float sred[HD];
    __shared__ float smax_s, sden_s;
    const int kb = blockIdx.x, bh = blockIdx.y, tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int t0 = kb * BLK, len = imin(BLK, T - t0);
    const float* a = anchor + static_cast<int64_t>(bh) * HD;

    if (tid < len) sksc[tid] = ksb[static_cast<int64_t>(bh) * Tp + t0 + tid].x;
    __syncthreads();

    for (int i = warp; i < len; i += 4) {
        const int8_t* krow = ki + (static_cast<int64_t>(bh) * Tp + t0 + i) * HD;
        float dot = 0.f;
#pragma unroll
        for (int d = lane; d < HD; d += 32) {
            dot = fmaf(a[d], static_cast<float>(krow[d]), dot);
        }
#pragma unroll
        for (int off = 16; off; off >>= 1) dot += __shfl_down(dot, off, 32);
        if (lane == 0) sw[i] = dot * sksc[i] * scale_log2;
    }
    __syncthreads();
    if (tid == 0) {
        float m = kNeg;
        for (int i = 0; i < len; ++i) m = fmaxf(m, sw[i]);
        float den = 0.f;
        for (int i = 0; i < len; ++i) {
            const float w = exp2f(sw[i] - m);
            sw[i] = w;
            den += w;
        }
        smax_s = m;
        sden_s = den;
    }
    __syncthreads();

    const int d = tid;
    float sk_c = 0.f;
    for (int i = 0; i < len; ++i) {
        const float kval =
            static_cast<float>(ki[(static_cast<int64_t>(bh) * Tp + t0 + i) * HD + d]) * sksc[i];
        sk_c = fmaf(sw[i], kval, sk_c);
    }
    sk_c /= sden_s;
    const float a_sk = block_sum128(a[d] * sk_c, sred);
    const float slm = smax_s + log2f(sden_s) - a_sk * scale_log2;
    const float kscale = fmaxf(block_max128(fabsf(sk_c), sred) / 127.f, 1e-8f);
    rki[(static_cast<int64_t>(bh) * RTP + kb) * HD + d] = q8(sk_c, 1.f / kscale);
    if (d == 0) rksb[static_cast<int64_t>(bh) * RTP + kb] = make_float2(kscale, slm);

    const int8_t* vptr = vT + (static_cast<int64_t>(bh) * HD + d) * Tp + t0;
    float sv_q = 0.f;
#pragma unroll
    for (int c0 = 0; c0 < BLK; c0 += 16) {
        __attribute__((aligned(16))) int8_t col[16];
        *reinterpret_cast<uint4*>(col) = *reinterpret_cast<const uint4*>(vptr + c0);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = c0 + j;
            if (i < len) sv_q = fmaf(sw[i], static_cast<float>(col[j]), sv_q);
        }
    }
    rv[(static_cast<int64_t>(bh) * RTP + kb) * HD + d] = q8(sv_q / sden_s, 1.f);
}

template <typename E>
void launch_reweight_typed(const void* q, const void* k, const void* v,
                           const void* bits, const void* vsc,
                           void* anchor, void* ak, void* av, void* lm,
                           void* row_o, void* row_m, void* row_l,
                           int B, int T, int H, int video_tokens, int NQ, int NTB,
                           float scale_log2, hipStream_t stream) {
    spark_anchor_kernel<E, float><<<B * H, HD, 0, stream>>>(
        (const E*)q, (float*)anchor, T, H, video_tokens);
    spark_summary_kernel<E, float><<<dim3(NTB, B * H), HD, 0, stream>>>(
        (const E*)k, (const E*)v, (const float*)anchor,
        (__bf16*)ak, (__bf16*)av, (float*)lm,
        T, H, NTB, scale_log2, nullptr, 0, 0);
    spark_tail_kernel<E><<<dim3(NQ, B * H), 128, 0, stream>>>(
        (const E*)q, (const uint32_t*)bits, (const __bf16*)ak,
        (const __bf16*)av, (const float*)lm, (const float*)vsc,
        (__bf16*)row_o, (float*)row_m, (float*)row_l,
        T, H, NQ, NTB, scale_log2);
}

}  // namespace

extern "C" void launch_spark_reweight(
    const void* q, const void* k, const void* v,
    const void* bits, const void* vsc,
    void* anchor, void* ak, void* av, void* lm,
    void* row_o, void* row_m, void* row_l,
    int B, int T, int H, int video_tokens, int NQ, int NTB,
    float scale_log2, int elem, hipStream_t stream) {
    if (video_tokens <= 0 || video_tokens > T)
        throw std::runtime_error("spark_reweight: video_tokens must lie in (0, T]");
    if (elem == kSolFp16)
        launch_reweight_typed<__half>(q, k, v, bits, vsc, anchor, ak, av, lm,
                                      row_o, row_m, row_l, B, T, H, video_tokens,
                                      NQ, NTB, scale_log2, stream);
    else
        launch_reweight_typed<__bf16>(q, k, v, bits, vsc, anchor, ak, av, lm,
                                      row_o, row_m, row_l, B, T, H, video_tokens,
                                      NQ, NTB, scale_log2, stream);
    sol_check(hipGetLastError(), "spark_reweight: kernel launch failed");
}

// Weighted summaries quantized straight into the layout Sol's exact kernel
// consumes (rki/rksb/rv), with the log-mass in rksb.y exactly where
// quant_k_rows puts key_bias.
extern "C" void launch_spark_reweight_tokens(
    const void* qmean, const void* k, const void* v,
    const void* kmean, const void* vsc,
    void* anchor, void* ak, void* av, void* lm,
    void* rki, void* rksb, void* rv,
    int B, int T, int H, int video_tokens, int NQ, int NTB, int NPAD, int RTP,
    const void* permutation, int permutation_index64,
    int anchor_bf16,
    float scale_log2, int elem, hipStream_t stream) {
    if (video_tokens <= 0 || video_tokens > T)
        throw std::runtime_error("spark_reweight_tokens: video_tokens must lie in (0, T]");
    if (elem == kSolFp16 && anchor_bf16) {
        spark_anchor_from_blocks_kernel<__bf16><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (__bf16*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__half, __bf16><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __half*)k, (const __half*)v, (const __bf16*)anchor,
            (__bf16*)ak, (__bf16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens);
    } else if (elem == kSolFp16) {
        spark_anchor_from_blocks_kernel<float><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (float*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__half, float><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __half*)k, (const __half*)v, (const float*)anchor,
            (__bf16*)ak, (__bf16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens);
    } else if (anchor_bf16) {
        spark_anchor_from_blocks_kernel<__bf16><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (__bf16*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__bf16, __bf16><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __bf16*)k, (const __bf16*)v, (const __bf16*)anchor,
            (__bf16*)ak, (__bf16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens);
    } else {
        spark_anchor_from_blocks_kernel<float><<<B * H, HD, 0, stream>>>(
            (const float*)qmean, (float*)anchor, video_tokens, NPAD);
        spark_summary_quant_kernel<__bf16, float><<<dim3(NTB, B * H), HD, 0, stream>>>(
            (const __bf16*)k, (const __bf16*)v, (const float*)anchor,
            (__bf16*)ak, (__bf16*)av, (float*)lm,
            (const float*)kmean, (const float*)vsc,
            (int8_t*)rki, (float2*)rksb, (int8_t*)rv,
            T, H, NTB, RTP, scale_log2, permutation, permutation_index64, video_tokens);
    }
    sol_check(hipGetLastError(), "spark_reweight_tokens: kernel launch failed");
}

extern "C" void launch_spark_anchor_from_qmean(
    const void* qmean, void* anchor, int B, int H, int video_tokens, int NQ,
    hipStream_t stream) {
    if (video_tokens <= 0)
        throw std::runtime_error("spark_anchor_from_qmean: video_tokens must be positive");
    spark_anchor_from_blocks_kernel<float><<<B * H, HD, 0, stream>>>(
        static_cast<const float*>(qmean), static_cast<float*>(anchor), video_tokens, NQ);
    sol_check(hipGetLastError(), "spark_anchor_from_qmean: kernel launch failed");
}

extern "C" void launch_spark_summary_from_int8(
    const void* ki, const void* ksb, const void* vT, const void* anchor,
    void* rki, void* rksb, void* rv,
    int B, int T, int Tp, int H, int NTB, int RTP, float scale_log2,
    hipStream_t stream) {
    spark_summary_quant_from_int8_kernel<<<dim3(NTB, B * H), HD, 0, stream>>>(
        static_cast<const int8_t*>(ki), static_cast<const float2*>(ksb),
        static_cast<const int8_t*>(vT), static_cast<const float*>(anchor),
        static_cast<int8_t*>(rki), static_cast<float2*>(rksb), static_cast<int8_t*>(rv),
        T, Tp, NTB, RTP, scale_log2);
    sol_check(hipGetLastError(), "spark_summary_from_int8: kernel launch failed");
}
