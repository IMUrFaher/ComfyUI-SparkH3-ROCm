// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Sol-Attn (arXiv 2607.24027) orchestration over one caller-allocated workspace:
//   preprocess  quantize Q/K/V, pool K/V per block, routing threshold
//   vtranspose  INT8 V^T for the exact stage's PV operand
//   route       choose the routed blocks; approximate tail from the centroids
//   token       token_aug > 0 only: list the top unrouted tokens per centroid and
//               replace route's pooled tail for the blocks they came from
//   exact       walk each routed list, then the token list, resuming the softmax
// Entry paths: `launch_sol_attn` (post-rope q/k/v) or the chunked producer
// (`sol_producer_begin/chunk`, then `launch_sol_attn_core`). Tensors are
// (B, T, H, 128) bf16 or fp16 (the chunked producer takes bf16 only) and the
// kernels need WMMA, so gfx11 and gfx12 only. On the q/k/v path k and v may be
// longer than q (seq_len queries, key_len keys): the query-side stages take one,
// the key-side stages the other.
//
// The workspace carve-up matches the CUDA backend's sol_attn.cu slot for slot, so
// the Python layer reads the same plan. What the slots CONTAIN differs by the two
// permutations the CUDA layout applies and this one does not; see sol_common.h.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "../launchers.h"
#include "sol_common.h"

// Sibling-TU launchers. C++ linkage on purpose: a drifted prototype fails to link
// instead of corrupting at runtime.
void launch_sol_preprocess(const void*, const void*, const void*, void*, void*, void*, void*,
                           void*, void*, void*, void*, void*, void*, void*, void*, void*,
                           const void*, const void*, int, int, int, int, int, int, int, int,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           int64_t, float, float, int, hipStream_t);
size_t sol_preprocess_scratch_bytes(int, int, int);
void launch_sol_producer(const void*, const void*, const void*, const void*, const void*,
                         const void*, void*, void*, void*, void*, void*, void*, void*, void*,
                         void*, void*, void*, void*, const void*, float, int, bool, int, int, int,
                         int, int, int, int, hipStream_t);
void launch_spark_producer(const void*, const void*, const void*, const void*, const void*,
                           const void*, const void*, void*, void*, void*, void*, void*, void*,
                           void*, void*, void*, void*, void*, void*, void*, void*, const void*,
                           float, int, bool, float, int, int, int, int, int, int, int,
                           hipStream_t);
void launch_sol_finish(void*, void*, void*, void*, const void*, const void*, void*, const void*,
                       int, int, int, int, int, int, float, float, hipStream_t);
void launch_sol_vtranspose(const void*, const void*, void*, void*, int, int, int, int, int64_t,
                           int64_t, int64_t, int, hipStream_t);
void launch_sol_route(const void*, const void*, const void*, const void*, const void*, const void*,
                      const void*, void*, void*, void*, void*, void*, void*, void*, const void*,
                      int, int, int, int, int, int, int, int, int, int, int, int, int, float, int,
                      hipStream_t);
void launch_sol_exact(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, int, void*, int, int,
                      int, int, int, int, float, int, const void*, const void*, const void*,
                      int, int, hipStream_t);
void launch_sol_token(const void*, const void*, const void*, void*, void*, void*, void*,
                      const void*, const void*, const void*, void*, void*, void*, void*, void*,
                      void*, void*, void*, void*, void*, void*, int, int, int, int, int, int, int,
                      int, int, float, hipStream_t);
int sol_token_splits(int, int, int);

namespace {

constexpr int HD = comfy::hip_backend::sol::kHeadDim;
constexpr int BLK = comfy::hip_backend::sol::kBlock;

inline size_t align16(size_t n) { return (n + 15u) & ~static_cast<size_t>(15u); }

// Workspace carve-up, a function of the shape and the token budget; exported by
// sol_attn_plan.
struct Plan {
    int Tp, NTB, NPAD, NQ;   // padded key tokens, key blocks (and padded), query blocks
    size_t qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx, tokCnt, tokRef, tokHist;
    size_t tokBits, tokTiles, tokTileCnt, gCen8, gCens, gRef, gBits;
    size_t tokPartO, tokPartM, tokPartL, scratch, total;

    Plan(int B, int T, int Tk, int H, int n_tok) {
        NTB = (Tk + BLK - 1) / BLK;
        Tp = NTB * BLK;
        NPAD = ((NTB + 63) / 64) * 64;  // route reads pooled keys in 64-block groups
        NQ = (T + BLK - 1) / BLK;
        const size_t bh = static_cast<size_t>(B) * H, tok = static_cast<size_t>(B) * T * H;
        size_t o = 0;
        auto take = [&](size_t bytes) {
            const size_t s = o;
            o = align16(o + bytes);
            return s;
        };
        qiP = take(tok * HD);
        qs = take(tok * sizeof(float));
        kiP = take(bh * Tp * HD);
        ksb = take(bh * Tp * 2 * sizeof(float));
        vTi = take(bh * HD * Tp);
        vsc = take(bh * HD * sizeof(float));
        kciP = take(bh * NPAD * HD);
        kcs = take(bh * NPAD * sizeof(float));
        vcT = take(bh * HD * NPAD * sizeof(uint16_t));
        thr = take(bh * NQ * sizeof(float));
        idx = take(bh * NQ * NTB * sizeof(uint16_t));  // the only T^2 term
        cnt = take(bh * NQ * sizeof(int32_t));
        cen8 = take(bh * NQ * HD);
        cens = take(bh * NQ * sizeof(float));
        // route -> exact handover: one (o, m, l) per (b, h, query block)
        oPart = take(bh * NQ * HD * sizeof(uint16_t));
        mPart = take(bh * NQ * sizeof(float));
        lPart = take(bh * NQ * sizeof(float));
        statsV = take(bh * HD * sizeof(float));         // producer vamax accumulator
        qmean = take(bh * NQ * HD * sizeof(float));   // f32 query-block means (coarse, token)
        // token routing (empty at n_tok 0)
        const size_t on = n_tok > 0 ? 1 : 0;
        const size_t NG = (NQ + comfy::hip_backend::sol::kTokGroup - 1) /
                          comfy::hip_backend::sol::kTokGroup;
        const size_t W = (NTB + 31) / 32;
        vRow = take(on * bh * Tp * HD);
        tokRef = take(on * bh * NQ * sizeof(float));   // per query block (route)
        tokBits = take(on * bh * NQ * W * sizeof(uint32_t));
        gCen8 = take(on * bh * NG * HD);               // per group
        gCens = take(on * bh * NG * sizeof(float));
        gRef = take(on * bh * NG * sizeof(float));
        gBits = take(on * bh * NG * W * sizeof(uint32_t));
        tokIdx = take(on * bh * NG * n_tok * sizeof(uint32_t));
        tokCnt = take(on * bh * NG * sizeof(int32_t));
        tokHist = take(on * bh * NG * comfy::hip_backend::sol::kTokHistBins * sizeof(uint32_t));
        const size_t groups = static_cast<size_t>((NG + 63) / 64) * bh;   // workgroups of 64 rows
        tokTiles = take(on * groups * NTB * sizeof(uint16_t));
        tokTileCnt = take(on * groups * sizeof(int32_t));
        const size_t parts =
            static_cast<size_t>(sol_token_splits(B, H, static_cast<int>(NG))) * bh * NG;
        tokPartO = take(on * parts * HD * sizeof(uint16_t));   // bf16 partial o
        tokPartM = take(on * parts * sizeof(float));
        tokPartL = take(on * parts * sizeof(float));
        scratch = take(sol_preprocess_scratch_bytes(B, H, NPAD));
        total = o;
    }
};

void validate_token_aug(int n_tok) {
    if (n_tok < 0 || n_tok > comfy::hip_backend::sol::kNTokMax || n_tok % BLK)
        throw std::runtime_error("sol_attn: token_aug must be a multiple of 64 up to " +
                                 std::to_string(comfy::hip_backend::sol::kNTokMax) + ", got " +
                                 std::to_string(n_tok));
}

void validate_shape(int batch, int seq_len, int key_len, int num_heads) {
    // a zero extent is a zero divisor in the Plan
    if (batch <= 0 || seq_len <= 0 || key_len <= 0 || num_heads <= 0)
        throw std::runtime_error(
            "sol_attn: batch, the query and key lengths and num_heads must be positive");
    if ((std::max(seq_len, key_len) + BLK - 1) / BLK > 65535)
        throw std::runtime_error("sol_attn: sequence too long for 16-bit block ids");
    // gridDim.y for every stage.
    if (static_cast<int64_t>(batch) * num_heads > 65535)
        throw std::runtime_error("sol_attn: batch * num_heads exceeds the 65535 grid limit");
}

// route + exact over a populated workspace. The hipGetLastError covers every stage
// launched before it; without it a rejected launch leaves route's handover values
// in `out`.
void run_route_exact(const Plan& p, char* w, const void* ext_threshold, void* out,
                     const void* blen, int tail, int batch, int seq_len, int key_len,
                     int num_heads, int sink_start, int sink_end, int sink_q_start,
                     int sink_q_end, int q_offset, float scale_log2, int elem, int n_tok,
                     hipStream_t stream) {
    // always-exact band, relative to the query block: the key blocks holding its
    // own tokens (query i is key q_offset + i) and the 64 tokens on either side
    const int diag_lo = q_offset / BLK - 1, diag_span = 2 + (q_offset % BLK != 0);
    // top-k mode: the caller supplies the per-query-block threshold
    const void* thr = ext_threshold ? ext_threshold : static_cast<const void*>(w + p.thr);
    // with token routing route also flags the unrouted blocks and leaves their tail
    // to the token stage
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc, thr,
                     w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     n_tok ? w + p.tokRef : nullptr, n_tok ? w + p.tokBits : nullptr, blen, tail,
                     batch, key_len, num_heads, p.NTB, p.NPAD, p.NQ, sink_start, sink_end,
                     sink_q_start, sink_q_end, diag_lo, diag_span, scale_log2, 1, stream);
    if (n_tok)
        launch_sol_token(w + p.qmean, w + p.tokRef, w + p.tokBits, w + p.gCen8, w + p.gCens,
                         w + p.gRef, w + p.gBits, w + p.kiP, w + p.ksb, w + p.vTi, w + p.tokTiles,
                         w + p.tokTileCnt, w + p.tokHist, w + p.tokIdx, w + p.tokCnt,
                         w + p.tokPartO, w + p.tokPartM, w + p.tokPartL, w + p.oPart, w + p.mPart,
                         w + p.lPart, batch, p.Tp, num_heads, p.NQ, p.NTB, n_tok, tail,
                         sink_q_start, sink_q_end, scale_log2, stream);
    launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi, w + p.vsc, w + p.idx,
                     w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart, w + p.vRow, w + p.tokIdx,
                     w + p.tokCnt, n_tok, out, batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                     scale_log2, elem, nullptr, nullptr, nullptr, 0, 0, stream);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("sol_attn: kernel launch failed: ") +
                                 hipGetErrorString(err));
}

}  // namespace

using comfy::hip_backend::sol::sol_check;

// Plan dims and slot offsets, in the order sol_attn_plan_names lists them.
extern "C" const char* const sol_attn_plan_names[] = {
    "Tp",      "NTB",      "NPAD",       "NQ",       "qiP",      "qs",       "kiP",
    "ksb",     "vTi",      "vsc",        "kciP",     "kcs",      "vcT",      "thr",
    "cen8",    "cens",     "idx",        "cnt",      "oPart",    "mPart",    "lPart",
    "statsV",  "qmean",    "vRow",       "tokIdx",   "tokCnt",   "tokRef",   "tokHist",
    "tokBits", "tokTiles", "tokTileCnt", "gCen8",    "gCens",    "gRef",     "gBits",
    "tokPartO", "tokPartM", "tokPartL",  "scratch",  "total",    nullptr,
};

// Writes the values into out[0..count) and returns count; writes nothing if
// cap < count, so a caller with a fixed buffer can detect a grown Plan.
extern "C" int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok,
                             int64_t* out, int cap) {
    validate_shape(batch, seq_len, key_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, key_len, num_heads, n_tok);
    const int64_t v[] = {
        p.Tp, p.NTB, p.NPAD, p.NQ,
        static_cast<int64_t>(p.qiP), static_cast<int64_t>(p.qs), static_cast<int64_t>(p.kiP),
        static_cast<int64_t>(p.ksb), static_cast<int64_t>(p.vTi), static_cast<int64_t>(p.vsc),
        static_cast<int64_t>(p.kciP), static_cast<int64_t>(p.kcs), static_cast<int64_t>(p.vcT),
        static_cast<int64_t>(p.thr), static_cast<int64_t>(p.cen8), static_cast<int64_t>(p.cens),
        static_cast<int64_t>(p.idx), static_cast<int64_t>(p.cnt), static_cast<int64_t>(p.oPart),
        static_cast<int64_t>(p.mPart), static_cast<int64_t>(p.lPart),
        static_cast<int64_t>(p.statsV), static_cast<int64_t>(p.qmean),
        static_cast<int64_t>(p.vRow), static_cast<int64_t>(p.tokIdx),
        static_cast<int64_t>(p.tokCnt), static_cast<int64_t>(p.tokRef),
        static_cast<int64_t>(p.tokHist), static_cast<int64_t>(p.tokBits),
        static_cast<int64_t>(p.tokTiles), static_cast<int64_t>(p.tokTileCnt),
        static_cast<int64_t>(p.gCen8), static_cast<int64_t>(p.gCens),
        static_cast<int64_t>(p.gRef), static_cast<int64_t>(p.gBits),
        static_cast<int64_t>(p.tokPartO), static_cast<int64_t>(p.tokPartM),
        static_cast<int64_t>(p.tokPartL),
        static_cast<int64_t>(p.scratch), static_cast<int64_t>(p.total),
    };
    const int count = static_cast<int>(sizeof(v) / sizeof(v[0]));
    if (cap >= count)
        for (int i = 0; i < count; ++i) out[i] = v[i];
    return count;
}

// ---- chunked producer path ----
extern "C" void sol_producer_begin(void* workspace, int batch, int seq_len, int num_heads,
                                   int n_tok, hipStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const size_t bh = static_cast<size_t>(batch) * num_heads;
    // route reads vcT's pad columns; statsV is an atomicMax accumulator
    sol_check(hipMemsetAsync(w + p.vcT, 0, bh * HD * p.NPAD * sizeof(uint16_t), stream),
              "clearing the pooled V slot");
    sol_check(hipMemsetAsync(w + p.statsV, 0, bh * HD * sizeof(float), stream),
              "clearing the V absmax accumulator");
}

extern "C" void sol_producer_chunk(void* workspace, const void* qkv, const void* fab,
                                   const void* qw, const void* kw, const void* kmean,
                                   const void* vscale, const void* blen, float rope_eps,
                                   int rot_dim, bool split_half, int t0, int M, int batch,
                                   int seq_len,
                                   int num_heads, int n_tok, hipStream_t stream) {
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    launch_sol_producer(qkv, fab, qw, kw, kmean, vscale, w + p.qiP, w + p.qs, w + p.kiP,
                        w + p.ksb, w + p.vTi, n_tok ? w + p.vRow : nullptr, w + p.vcT,
                        w + p.scratch, w + p.cen8, w + p.cens,
                        w + p.qmean, w + p.statsV, blen, rope_eps, rot_dim, split_half, t0, M,
                        seq_len, p.Tp, num_heads, p.NPAD, p.NQ, stream);
}

// vscale: the [B*H, HD] f32 scale the producer quantized V with.
// kmean_next / vamax_out ([B*H, HD] f32) receive this step's statistics.
extern "C" void launch_sol_attn_core(void* workspace, void* out, const void* vscale,
                                     void* kmean_next, void* vamax_out, const void* blen, int tail,
                                     int batch, int seq_len, int num_heads, float tau, float scale,
                                     const void* ext_threshold, int sink_start, int sink_end,
                                     int sink_q_start, int sink_q_end, int n_tok,
                                     hipStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = static_cast<size_t>(batch) * num_heads * HD * sizeof(float);
    sol_check(hipMemcpyAsync(w + p.vsc, vscale, stats_bytes, hipMemcpyDeviceToDevice, stream),
              "staging the V scale");
    launch_sol_finish(w + p.scratch, w + p.kciP, w + p.kcs, w + p.thr, w + p.cen8, w + p.cens,
                      kmean_next, blen, batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ, tau,
                      scale_log2, stream);
    run_route_exact(p, w, ext_threshold, out, blen, tail, batch, seq_len, seq_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, 0, scale_log2,
                    comfy::hip_backend::sol::kSolBf16, n_tok, stream);
    sol_check(hipMemcpyAsync(vamax_out, w + p.statsV, stats_bytes, hipMemcpyDeviceToDevice, stream),
              "reading back the V absmax");
}

extern "C" void launch_sol_attn(const void* q, const void* k, const void* v, void* out,
                                void* workspace, int batch, int seq_len, int key_len,
                                int num_heads, int head_dim, int elem, float tau, float scale,
                                const void* key_bias,
                                const void* ext_threshold, const void* blen, int tail,
                                int sink_start, int sink_end, int sink_q_start, int sink_q_end,
                                int q_offset, int64_t qs_b, int64_t qs_t, int64_t qs_h,
                                int64_t ks_b,
                                int64_t ks_t, int64_t ks_h, int64_t vs_b, int64_t vs_t,
                                int64_t vs_h, int n_tok, hipStream_t stream) {
    if (head_dim != HD)
        throw std::runtime_error("sol_attn supports head_dim 128, got " + std::to_string(head_dim));
    validate_shape(batch, seq_len, key_len, num_heads);
    validate_token_aug(n_tok);

    const Plan p(batch, seq_len, key_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_sol_preprocess(q, k, v, w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.kciP,
                          w + p.kcs, w + p.vcT, w + p.thr, w + p.cen8, w + p.cens, w + p.vsc,
                          w + p.qmean, w + p.scratch, key_bias, blen, batch, seq_len, key_len,
                          p.Tp, num_heads, p.NTB, p.NPAD, p.NQ, qs_b, qs_t, qs_h, ks_b, ks_t,
                          ks_h, vs_b, vs_t, vs_h, tau, scale_log2, elem, stream);
    launch_sol_vtranspose(v, w + p.vsc, w + p.vTi, n_tok ? w + p.vRow : nullptr, batch, key_len,
                          p.Tp, num_heads, vs_b, vs_t, vs_h, elem, stream);
    run_route_exact(p, w, ext_threshold, out, blen, tail, batch, seq_len, key_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, q_offset, scale_log2, elem,
                    n_tok, stream);
}

// ---------------------------------------------------------------------------
// Spark-H3 stage entry points (RDNA port).
//
// The CUDA backend exposes one host function because its route selects the top-k
// in-kernel. Here the top-k threshold is computed in Python from the workspace's
// own pooled outputs (`_topk_threshold_from_workspace`, which replicates this
// route's integer score order), so the sequence is split in two:
//   stage1: preprocess (quantize + pool + centroids) + V^T + weighted summaries
//   stage2: route with that threshold + Spark's weighted tail + exact
// Between them the caller may still insert work (e.g. the reblock gather).
extern "C" void launch_spark_reweight_tokens(
    const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*,
    void*, void*, void*, int, int, int, int, int, int, int, int, const void*, int, int, float, int,
    hipStream_t);
extern "C" void launch_spark_anchor_from_qmean(
    const void*, void*, int, int, int, int, hipStream_t);
extern "C" void launch_spark_summary_from_int8(
    const void*, const void*, const void*, const void*, void*, void*, void*,
    int, int, int, int, int, int, float, hipStream_t);
void launch_spark_block_tail(const void*, const void*, const void*, const void*, const void*,
                             const void*, const void*, const void*, void*, void*, void*, int, int,
                             int, int, int, int, float, hipStream_t);

extern "C" void spark_hip_stage1(void* workspace, const void* q, const void* k, const void* v,
                                 void* anchor, void* ak, void* av, void* lm, void* rki,
                                 void* rksb, void* rv, int batch, int seq_len, int num_heads,
                                 int elem, int video_tokens, float scale, const void* blen,
                                 int64_t qs_b, int64_t qs_t, int64_t qs_h, int64_t ks_b,
                                 int64_t ks_t, int64_t ks_h, int64_t vs_b, int64_t vs_t,
                                 int64_t vs_h, hipStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t bh = static_cast<size_t>(batch) * num_heads;
    launch_sol_preprocess(q, k, v, w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.kciP,
                          w + p.kcs, w + p.vcT, w + p.thr, w + p.cen8, w + p.cens, w + p.vsc,
                          w + p.qmean, w + p.scratch, nullptr, blen, batch, seq_len, seq_len, p.Tp,
                          num_heads, p.NTB, p.NPAD, p.NQ, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h,
                          vs_b, vs_t, vs_h, 0.f, scale_log2, elem, stream);
    launch_sol_vtranspose(v, w + p.vsc, w + p.vTi, nullptr, batch, seq_len, p.Tp, num_heads,
                          vs_b, vs_t, vs_h, elem, stream);
    const void* kmean = reinterpret_cast<const float*>(w + p.scratch) + bh * p.NPAD * HD;
    launch_spark_reweight_tokens(w + p.qmean, k, v, kmean, w + p.vsc, anchor, ak, av, lm, rki,
                                 rksb, rv, batch, seq_len, num_heads, video_tokens, p.NQ, p.NTB,
                                 p.NPAD, p.NPAD, nullptr, 0, 0, scale_log2, elem, stream);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("spark_hip_stage1: launch failed: ") +
                                 hipGetErrorString(err));
}

// Loads the weighted tail into route's (o, m, l) carrier before exact merges its
// routed blocks into it. `tail_on = 0` skips the tail (all blocks routed).
extern "C" void spark_hip_stage2(void* workspace, void* out, const void* rki, const void* rksb,
                                 const void* rv, const void* threshold, const void* blen,
                                 int batch, int seq_len, int num_heads, int elem, float scale,
                                 int sink_s, int sink_e, int sink_qs, int sink_qe, int tail_mode,
                                 int local_blocks, hipStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                     threshold, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     nullptr, nullptr, blen, tail_mode == 1 ? 1 : 0, batch, seq_len, num_heads, p.NTB,
                     p.NPAD, p.NQ, sink_s, sink_e, sink_qs, sink_qe, -1, 2, scale_log2, local_blocks,
                     stream);
    // The routing mask inside the tail walk is 8192 blocks wide.
    const bool tail_query = tail_mode == 2 && p.NTB <= 8192;
    if (tail_mode == 1)
        launch_spark_block_tail(w + p.cen8, w + p.cens, rki, rksb, rv, w + p.idx, w + p.cnt, blen,
                                w + p.oPart, w + p.mPart, w + p.lPart, batch, seq_len, num_heads,
                                p.NQ, p.NTB, p.NPAD, scale_log2, stream);
    launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi, w + p.vsc, w + p.idx,
                     w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart, nullptr, nullptr, nullptr,
                     0, out, batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB, scale_log2, elem,
                     tail_query ? rki : nullptr, tail_query ? rksb : nullptr,
                     tail_query ? rv : nullptr, p.NPAD, tail_query ? 1 : 0, stream);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("spark_hip_stage2: launch failed: ") +
                                 hipGetErrorString(err));
}

// Chunked Spark-H3 producer: writes workspace INT8 carriers and (when anchor/rki/rksb/rv
// are non-null) computes weighted K/V block summaries directly from the staged bf16 tiles.
extern "C" void spark_hip_producer_chunk(
    void* workspace, const void* qkv, const void* fab, const void* qw, const void* kw,
    const void* kmean, const void* vscale, const void* anchor, void* rki, void* rksb, void* rv,
    const void* blen, float rope_eps, int rot_dim, bool split_half, float scale, int t0, int M,
    int batch, int seq_len, int num_heads, hipStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_spark_producer(qkv, fab, qw, kw, kmean, vscale, anchor, w + p.qiP, w + p.qs,
                          w + p.kiP, w + p.ksb, w + p.vTi, w + p.vcT, w + p.scratch, w + p.cen8,
                          w + p.cens, w + p.qmean, w + p.statsV, rki, rksb, rv, blen, rope_eps,
                          rot_dim, split_half, scale_log2, t0, M, seq_len, p.Tp, num_heads,
                          p.NPAD, p.NQ, stream);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("spark_hip_producer_chunk: launch failed: ") +
                                 hipGetErrorString(err));
}

// Finishes a chunked Spark-H3 workspace and executes stage 2 (route + tail + exact).
// compute_int8_summary=0 (prev_stats mode): rki/rksb/rv were populated during producer chunks.
// compute_int8_summary=1 (int8_summary mode): builds rki/rksb/rv from workspace kiP/ksb/vTi
// using this step's exact anchor_next.
extern "C" void spark_hip_chunked_stage2(
    void* workspace, void* out, const void* vscale, void* kmean_next, void* vamax_out,
    void* anchor_next, void* rki, void* rksb, void* rv, const void* threshold, const void* blen,
    int batch, int seq_len, int num_heads, int video_tokens, int elem, float scale, int sink_s,
    int sink_e, int sink_qs, int sink_qe, int tail_mode, int local_blocks,
    int compute_int8_summary, hipStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = static_cast<size_t>(batch) * num_heads * HD * sizeof(float);
    sol_check(hipMemcpyAsync(w + p.vsc, vscale, stats_bytes, hipMemcpyDeviceToDevice, stream),
              "staging the V scale");
    launch_sol_finish(w + p.scratch, w + p.kciP, w + p.kcs, w + p.thr, w + p.cen8, w + p.cens,
                      kmean_next, blen, batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ, 0.f,
                      scale_log2, stream);
    launch_spark_anchor_from_qmean(w + p.qmean, anchor_next, batch, num_heads, video_tokens, p.NQ,
                                   stream);
    if (compute_int8_summary) {
        launch_spark_summary_from_int8(w + p.kiP, w + p.ksb, w + p.vTi, anchor_next, rki, rksb, rv,
                                       batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, scale_log2,
                                       stream);
    }
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                     threshold, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     nullptr, nullptr, blen, tail_mode == 1 ? 1 : 0, batch, seq_len, num_heads,
                     p.NTB, p.NPAD, p.NQ, sink_s, sink_e, sink_qs, sink_qe, -1, 2, scale_log2,
                     local_blocks, stream);
    const bool tail_query = tail_mode == 2 && p.NTB <= 8192;
    if (tail_mode == 1)
        launch_spark_block_tail(w + p.cen8, w + p.cens, rki, rksb, rv, w + p.idx, w + p.cnt, blen,
                                w + p.oPart, w + p.mPart, w + p.lPart, batch, seq_len, num_heads,
                                p.NQ, p.NTB, p.NPAD, scale_log2, stream);
    launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi, w + p.vsc, w + p.idx,
                     w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart, nullptr, nullptr, nullptr,
                     0, out, batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB, scale_log2, elem,
                     tail_query ? rki : nullptr, tail_query ? rksb : nullptr,
                     tail_query ? rv : nullptr, p.NPAD, tail_query ? 1 : 0, stream);
    sol_check(hipMemcpyAsync(vamax_out, w + p.statsV, stats_bytes, hipMemcpyDeviceToDevice, stream),
              "reading back the V absmax");
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        throw std::runtime_error(std::string("spark_hip_chunked_stage2: launch failed: ") +
                                 hipGetErrorString(err));
}
