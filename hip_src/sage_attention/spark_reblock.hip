// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Spark-Reblock gather, RDNA port of sage_attention/spark_reblock.cu.  Rows of
// the video span are reordered per head so that tokens with similar attention
// preferences land in the same 64-token block; the packed prefix (text / audio /
// reference rows) keeps its order.  16-byte vectorized copy, one thread per
// vector.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_common.h"

namespace {
constexpr int VEC_BYTES = 16;

template <typename E, typename I>
__global__ void spark_reblock_bthd_kernel(
    const E* __restrict__ input, const I* __restrict__ permutation,
    E* __restrict__ output, int T, int H, int D, int video_tokens, int rows)
{
    const int vecs_per_row = D * (int)sizeof(E) / VEC_BYTES;
    const int64_t linear = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)rows * vecs_per_row;
    if (linear >= total) return;
    const int row = (int)(linear / vecs_per_row);
    const int vec = (int)(linear - (int64_t)row * vecs_per_row);
    const int b = row / (T * H);
    const int rem = row - b * T * H;
    const int t = rem / H;
    const int h = rem - t * H;
    int src_t = t;
    if (t < video_tokens)
        src_t = (int)permutation[((int64_t)b * H + h) * video_tokens + t];

    const int elems_per_vec = VEC_BYTES / (int)sizeof(E);
    const int d = vec * elems_per_vec;
    const int64_t src = (((int64_t)b * T + src_t) * H + h) * D + d;
    const int64_t dst = (((int64_t)b * T + t) * H + h) * D + d;
    *reinterpret_cast<uint4*>(output + dst) =
        *reinterpret_cast<const uint4*>(input + src);
}

template <typename E, typename I>
void launch_typed(const void* input, const void* permutation, void* output,
                  int B, int T, int H, int D, int video_tokens,
                  hipStream_t stream) {
    constexpr int THREADS = 128;
    const int vecs = D * (int)sizeof(E) / VEC_BYTES;
    const int rows = B * T * H;
    dim3 grid((int)(((int64_t)rows * vecs + THREADS - 1) / THREADS));
    spark_reblock_bthd_kernel<E, I><<<grid, THREADS, 0, stream>>>(
        (const E*)input, (const I*)permutation, (E*)output,
        T, H, D, video_tokens, rows);
}

}  // namespace

extern "C" void launch_spark_reblock_bthd(
    const void* input, const void* permutation, void* output,
    int B, int T, int H, int D, int elem, int index64, int video_tokens,
    hipStream_t stream)
{
    if (D <= 0 || ((int64_t)D * 2) % VEC_BYTES)
        throw std::runtime_error("spark_reblock_bthd: D*sizeof(element) must be 16-byte aligned");
    if (video_tokens < 0 || video_tokens > T)
        throw std::runtime_error("spark_reblock_bthd: video_tokens must lie in [0, T]");
    if (elem == comfy::hip_backend::sol::kSolFp16) {
        if (index64)
            launch_typed<__half, int64_t>(input, permutation, output, B, T, H, D, video_tokens, stream);
        else
            launch_typed<__half, int32_t>(input, permutation, output, B, T, H, D, video_tokens, stream);
    } else {
        if (index64)
            launch_typed<__bf16, int64_t>(input, permutation, output, B, T, H, D, video_tokens, stream);
        else
            launch_typed<__bf16, int32_t>(input, permutation, output, B, T, H, D, video_tokens, stream);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("spark_reblock_bthd: kernel launch failed: ") +
                                 hipGetErrorString(err));
}
