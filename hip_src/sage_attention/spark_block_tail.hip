// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Spark-H3's block-granularity tail, RDNA port of sage_attention/spark_block_tail.cu.
//
// The CUDA kernel runs an INT8 WMMA tile pipeline; the quantities it consumes are
// already produced here, so the same maths is expressed per warp against the
// carriers Sol's exact kernel consumes:
//   score_kb = dot(cen8, rki[kb]) * cens * scale_log2 * rksb[kb].x + rksb[kb].y
//   o[d]     = 255 * sum_kb p_kb * rv[kb][d]      (rv = av / vsc, block-major)
//   l        = 255 * sum_kb p_kb
// No block-length factor: the log-mass in rksb.y already carries log2(len), so a
// centroid's probability is the whole block's mass. Route's pooled tail multiplies
// l by len instead because its scores carry no log-mass; doing both double counts.
//   m        = max_kb score_kb
// o and l are in the units route emits (route's epilogue multiplies o_acc by
// 255/vsc and l by 255), so the exact kernel merges them unchanged. Blocks that
// the route list already holds are skipped; len is the block's live token count,
// the same sLen factor route applies per centroid.
#include <hip/hip_runtime.h>

#include <cstdint>

#include "sol_common.h"

namespace {
using namespace comfy::hip_backend::sol;

constexpr int HD = kHeadDim, BLK = kBlock;
constexpr int WARPS = 4, WORDS = 256;  // up to 8192 key blocks (524k tokens) of routing mask

__global__ void spark_block_tail_kernel(
    const int8_t* __restrict__ cen, const float* __restrict__ cs,
    const int8_t* __restrict__ rki, const float2* __restrict__ rksb,
    const int8_t* __restrict__ rv,
    const uint16_t* __restrict__ blk_idx, const int32_t* __restrict__ blk_cnt,
    const int32_t* __restrict__ blen,
    __bf16* __restrict__ o_part, float* __restrict__ m_part, float* __restrict__ l_part,
    int T, int NQ, int NTB, int RTP, float scale_log2) {
    __shared__ uint32_t routed[WORDS];
    __shared__ float sm[WARPS], sl[WARPS];
    __shared__ float so[WARPS][HD];

    const int qb = blockIdx.x, bh = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t qs = (int64_t)bh * NQ + qb;

    for (int i = tid; i < WORDS; i += blockDim.x) routed[i] = 0u;
    __syncthreads();
    const int cnt = blk_cnt[qs];
    const uint16_t* my = blk_idx + qs * NTB;
    for (int i = tid; i < cnt; i += blockDim.x) {
        const int b = my[i];
        atomicOr(&routed[b >> 5], 1u << (b & 31));
    }
    __syncthreads();

    const float qsc = cs[qs] * scale_log2;
    const int d0 = lane * 4;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = static_cast<float>(cen[qs * HD + d0 + j]);

    // Each warp owns every fourth unrouted block; its four-channel slice of o is
    // the lane's channels, so the merge stays a shared-memory exchange.
    float m = kNeg, l = 0.f, ov[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kb = warp; kb < NTB; kb += WARPS) {
        if (routed[kb >> 5] & (1u << (kb & 31))) continue;
        const int64_t base = ((int64_t)bh * RTP + kb) * HD;
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            dot = fmaf(qv[j], static_cast<float>(rki[base + d0 + j]), dot);
#pragma unroll
        for (int off = 16; off; off >>= 1) dot += __shfl_down(dot, off, 32);
        const float2 sb = rksb[(int64_t)bh * RTP + kb];
        const float score = __shfl(dot, 0, 32) * qsc * sb.x + sb.y;
        const float mn = fmaxf(m, score);
        const float alpha = m <= kNeg ? 0.f : exp2f(m - mn);
        const float beta = exp2f(score - mn);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            ov[j] = ov[j] * alpha +
                beta * static_cast<float>(rv[base + d0 + j]);
        l = l * alpha + beta;
        m = mn;
    }

    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) so[warp][d0 + j] = ov[j];
    __syncthreads();

    if (tid < 32) {
        float gm = kNeg;
        for (int w = 0; w < WARPS; ++w) gm = fmaxf(gm, sm[w]);
        const int dd = tid * 4;
        float go[4] = {0.f, 0.f, 0.f, 0.f};
        float gl = 0.f;
        for (int w = 0; w < WARPS; ++w) {
            const float a = sm[w] <= kNeg ? 0.f : exp2f(sm[w] - gm);
            gl += sl[w] * a;
#pragma unroll
            for (int j = 0; j < 4; ++j) go[j] += so[w][dd + j] * a;
        }
        if (gm > kNeg) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
                o_part[qs * HD + dd + j] = static_cast<__bf16>(255.f * go[j]);
            if (tid == 0) {
                m_part[qs] = gm;
                l_part[qs] = 255.f * gl;
            }
        } else if (tid == 0) {
            m_part[qs] = kNeg;
            l_part[qs] = 0.f;
        }
    }
}

}  // namespace

using comfy::hip_backend::sol::sol_check;

void launch_spark_block_tail(const void* cen, const void* cs, const void* rki,
                             const void* rksb, const void* rv, const void* blk_idx,
                             const void* blk_cnt, const void* blen, void* o_part, void* m_part,
                             void* l_part, int B, int T, int H, int NQ, int NTB, int RTP,
                             float scale_log2, hipStream_t stream) {
    (void)H;
    dim3 grid(NQ, B * H);
    spark_block_tail_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const int8_t*>(cen), static_cast<const float*>(cs),
        static_cast<const int8_t*>(rki), static_cast<const float2*>(rksb),
        static_cast<const int8_t*>(rv), static_cast<const uint16_t*>(blk_idx),
        static_cast<const int32_t*>(blk_cnt), static_cast<const int32_t*>(blen),
        static_cast<__bf16*>(o_part), static_cast<float*>(m_part), static_cast<float*>(l_part),
        T, NQ, NTB, RTP, scale_log2);
    sol_check(hipGetLastError(), "spark_block_tail: kernel launch failed");
}
