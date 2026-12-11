"""Python wrapper for the RDNA Spark-H3 path (work-in-progress harness).

Calls the freshly built HIP `_C` directly (the installed comfy_kitchen pyd is left
untouched) and reuses only the installed package's pure-python helpers:

  _dl              torch -> dlpack wrapper the native entry points expect
  _topk_threshold  replicas of the route kernel's integer score order, used to
                   turn Spark's density into the per-query-block threshold HIP's
                   route consumes

Pipeline: stage1 (preprocess + V^T + weighted summaries) -> threshold ->
stage2 (route -> weighted tail -> exact).
"""
from __future__ import annotations

import importlib.util
import pathlib
import weakref

import torch


# ---- self-contained Sol/Spark helpers (decoupled from comfy_kitchen._hip) ---
# Kept inline so SparkH3-ROCm works across comfy-kitchen 0.2.42, 0.2.43+, and
# any future refactor of comfy_kitchen.backends.hip private symbols.

_SOL_BLOCK = 64
_SOL_HD = 128
_SOL_VSCALE_MARGIN = 1.1   # clip headroom on last step's V absmax
_LOG2E = 1.4426950408889634
_TOPK_CHUNK = 256          # query blocks per score tile


def _dl(t: torch.Tensor):
    if t.requires_grad:
        t = t.detach()
    return t.__dlpack__(stream=-1)


def _sink_count(n: int, s0: int, s1: int) -> int:
    return max(0, min(s1, n) - min(s0, n))


def _topk_count(n: int, ratio: float) -> int:
    return max(0, min(n - 1, max(1, round(ratio * n))))


def _block_lengths(t: int, n: int, device, block_len=None) -> torch.Tensor:
    tail = t - (n - 1) * _SOL_BLOCK
    if block_len is not None:
        lengths = block_len.to(device=device, dtype=torch.float32).clamp(1, _SOL_BLOCK)
        if tail < _SOL_BLOCK:
            lengths = lengths.clone()
            lengths[-1] = lengths[-1].clamp(max=tail)
        return lengths
    lengths = torch.full((n,), float(_SOL_BLOCK), device=device)
    if tail < _SOL_BLOCK:
        lengths[-1] = float(tail)
    return lengths


_ROPE_FAB_CACHE = {}


def _packed_rope_fab(freqs: torch.Tensor, t: int, rot: int, split_half: bool = True) -> torch.Tensor:
    key = (id(freqs), t, rot, split_half)
    hit = _ROPE_FAB_CACHE.get(key)
    if hit is not None and hit[0]() is freqs:
        return hit[1]
    f = freqs.reshape(-1, rot // 2, 2, 2)
    if f.shape[0] != t:
        raise ValueError(f"spark_attn_chunked: rope_freqs covers {f.shape[0]} tokens, T={t}")
    fab = torch.empty(t, rot, 2, device=freqs.device, dtype=torch.float32)
    first, second = (
        (slice(0, rot // 2), slice(rot // 2, rot))
        if split_half
        else (slice(0, rot, 2), slice(1, rot, 2))
    )
    fab[:, first, 0] = f[:, :, 0, 0]
    fab[:, first, 1] = f[:, :, 0, 1]
    fab[:, second, 0] = f[:, :, 1, 1]
    fab[:, second, 1] = f[:, :, 1, 0]
    _ROPE_FAB_CACHE.clear()
    _ROPE_FAB_CACHE[key] = (weakref.ref(freqs), fab)
    return fab


def _ws_ksums(ws: torch.Tensor, p: dict, bh: int) -> torch.Tensor:
    d = p.get("HD", _SOL_HD)
    return (
        ws[p["scratch"]:p["scratch"] + bh * p["NPAD"] * d * 4]
        .view(torch.float32)
        .view(bh, p["NPAD"], d)[:, :p["NTB"]]
    )


def _block_means(x: torch.Tensor, lengths=None, valid=None) -> torch.Tensor:
    b, t, h, d = x.shape
    full = (t // 64) * 64
    if lengths is None:
        m = x[:, :full].view(b, -1, 64, h, d).sum(2, dtype=torch.float32) / 64.0
        if full != t:
            tail = x[:, full:].sum(1, keepdim=True, dtype=torch.float32) / (t - full)
            m = torch.cat([m, tail], dim=1)
    else:
        if valid is not None:
            x = x * valid.view(1, -1, 1, 1).to(x.dtype)
        m = x[:, :full].view(b, -1, 64, h, d).sum(2, dtype=torch.float32)
        if full != t:
            m = torch.cat([m, x[:, full:].sum(1, keepdim=True, dtype=torch.float32)], dim=1)
        m = m / lengths.view(1, -1, 1, 1)
    return m.permute(0, 2, 1, 3).reshape(b * h, -1, d)


def _topk_from_pooled(c8, csc, kc, topk_ratio, log2s, sinks, chunk=None):
    n = kc.shape[1]
    ksc = (kc.abs().amax(-1, True) / 127.0).clamp_min(1e-12)
    k8 = torch.round(kc / ksc).clamp_(-127, 127)
    k8t = k8.transpose(1, 2).contiguous()
    qsc = (csc * log2s).unsqueeze(-1)
    ksc2 = ksc.squeeze(-1).unsqueeze(-2)
    s0, s1 = sinks
    kk = _topk_count(n - _sink_count(n, s0, s1), topk_ratio)
    if kk == 0:
        return torch.full((c8.shape[0], n), float("inf"), device=c8.device, dtype=torch.float32)
    step = max(1, int(chunk or _TOPK_CHUNK))
    parts = []
    for i in range(0, n, step):
        j = min(n, i + step)
        s = torch.bmm(c8[:, i:j], k8t)
        s.mul_(qsc[:, i:j]).mul_(ksc2)
        if s1 > s0:
            s[..., s0:s1] = float("-inf")
        parts.append(torch.kthvalue(s, n - kk + 1, dim=-1).values)
    kth = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    return (kth - kth.abs() * 1e-5).contiguous()


def _topk_threshold(q, k, topk_ratio, scale, lengths, valid, sinks):
    cen = _block_means(q, lengths, valid)
    kc = _block_means(k, lengths, valid)
    kc = kc - kc.mean(dim=1, keepdim=True)
    csc = (cen.abs().amax(-1, True) / 127.0).clamp_min(1e-8)
    c8 = torch.round(cen / csc).clamp_(-127, 127)
    return _topk_from_pooled(c8, csc.squeeze(-1), kc, topk_ratio, scale * _LOG2E, sinks)


def _topk_threshold_from_workspace(ws, p, h, topk_ratio, scale, lengths, sinks):
    ntb, d = p["NTB"], p.get("HD", _SOL_HD)
    cen8 = ws[p["cen8"]:p["cen8"] + h * ntb * d].view(torch.int8).view(h, ntb, d).float()
    cens = ws[p["cens"]:p["cens"] + h * ntb * 4].view(torch.float32).view(h, ntb)
    kc = _ws_ksums(ws, p, h) / lengths.view(1, -1, 1)
    kc = kc - kc.mean(dim=1, keepdim=True)
    return _topk_from_pooled(cen8, cens, kc, topk_ratio, scale * _LOG2E, sinks)


def load_ext():
    """Prefer a local development build, fall back to the installed HIP backend.

    A production install only needs the patched `_C.abi3.pyd` in site-packages; this
    keeps the same wrapper working in both places.
    """
    root = pathlib.Path(__file__).resolve().parent
    cands = sorted(
        (
            p for pat in ("_C*.pyd", "_C*.so")
            for p in root.rglob(pat)
            if "hip" in p.parts
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if cands:
        spec = importlib.util.spec_from_file_location("_C", cands[0])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "spark_stage1"):
            return mod, cands[0]
    from comfy_kitchen.backends import hip as _installed
    mod = _installed._C
    if not hasattr(mod, "spark_stage1"):
        raise RuntimeError(
            "the installed comfy_kitchen HIP backend has no spark_stage1/spark_stage2; "
            "install the patched _C.abi3.pyd first")
    return mod, pathlib.Path(getattr(_installed, "__file__", "comfy_kitchen.hip"))


_C, _PATH = load_ext()


_BUF_CACHE = {}   # one buffer set per (shape, dtype); see spark_attn
_BUF_CACHE_MAX = 1


def release_buffers():
    """Drop the shape-keyed workspaces. They belong to no model, so model
    unload never frees them; phase boundaries call this to hand the VRAM back
    before another workflow needs the card."""
    _BUF_CACHE.clear()


def spark_attn(q, k, v, *, topk_ratio=0.1, scale=None, video_tokens=None,
               sink_blocks=None, sink_q=None, tail="block", local_blocks=True,
               return_state=False):
    """Spark attention over (B, T, H, 128) bf16/fp16.

    ``topk_ratio`` is the fraction of key blocks routed exactly per query block
    (Spark's density). ``tail`` selects how the rest is accumulated: "query" walks
    the weighted summaries per query row inside the exact kernel, "block" runs the
    block-centroid tail kernel, False disables it. With tail=False and
    topk_ratio=1.0 this is exactly HIP's dense Sol path.
    """
    B, T, H, D = q.shape
    scale = D ** -0.5 if scale is None else float(scale)
    vt = T if video_tokens is None else int(video_tokens)
    ntb = (T + 63) // 64
    rtp = ((ntb + 63) // 64) * 64
    sb = [0, 0] if sink_blocks is None else [int(sink_blocks[0]), int(sink_blocks[1])]
    sq = [0, 0] if sink_q is None else [int(sink_q[0]), int(sink_q[1])]
    dev = q.device

    p = _C.sol_attn_plan(B, T, H, 0)
    # Reuse one buffer set per (shape, dtype). A fresh 1.6 GiB out plus the int8
    # carriers on every call keeps the allocator churning and, under pressure, lets
    # the memory-bound kernels' inputs land in GTT (system memory) instead of VRAM.
    key = (str(dev), B, T, H, D, q.dtype, int(p['total']))
    bufs = _BUF_CACHE.get(key)
    if bufs is not None:
        _BUF_CACHE[key] = _BUF_CACHE.pop(key)   # LRU：命中的挪到最后
    if bufs is None:
        bufs = {
            'ws': torch.empty(p['total'], dtype=torch.uint8, device=dev),
            'rki': torch.empty(B, H, rtp, D, dtype=torch.int8, device=dev),
            'rksb': torch.empty(B, H, rtp, 2, dtype=torch.float32, device=dev),
            'rv': torch.empty(B, H, rtp, D, dtype=torch.int8, device=dev),
            'out': torch.empty(B, T, H, D, dtype=q.dtype, device=dev),
        }
        # 只淘汰最久未用的一组，不清空：形状交替时清空会让每次调用都重新
        # 分配 GB 级工作区，释放的页滞留成驻留空段。
        while len(_BUF_CACHE) >= _BUF_CACHE_MAX:
            _BUF_CACHE.pop(next(iter(_BUF_CACHE)), None)
        _BUF_CACHE[key] = bufs
    if 'anchor' not in bufs:
        bufs['anchor'] = torch.empty(B, H, D, dtype=torch.float32, device=dev)
        bufs['ak'] = torch.empty(B, H, ntb, D, dtype=torch.bfloat16, device=dev)
        bufs['av'] = torch.empty(B, H, ntb, D, dtype=torch.bfloat16, device=dev)
        bufs['lm'] = torch.empty(B, H, ntb, dtype=torch.float32, device=dev)
    ws, anchor, ak, av, lm = bufs['ws'], bufs['anchor'], bufs['ak'], bufs['av'], bufs['lm']
    rki, rksb, rv, out = bufs['rki'], bufs['rksb'], bufs['rv'], bufs['out']
    stream = torch.cuda.current_stream(q.device).cuda_stream

    _C.spark_stage1(_dl(ws), _dl(q), _dl(k), _dl(v), _dl(anchor),
                    _dl(ak), _dl(av), _dl(lm), _dl(rki), _dl(rksb),
                    _dl(rv), vt, scale, stream)

    tail_mode = (1 if tail is True else 0 if not tail
                 else {"block": 1, "query": 2}[str(tail).lower()])
    if topk_ratio >= 1.0:
        thr = torch.full((B * H, ntb), float("-inf"), dtype=torch.float32, device=dev)
    elif topk_ratio <= 0.0:
        thr = torch.full((B * H, ntb), float("inf"), dtype=torch.float32, device=dev)
    else:
        thr = _topk_threshold(q, k, topk_ratio, scale, None, None, sb)
    thr = thr.contiguous()

    _C.spark_stage2(_dl(ws), _dl(out), _dl(rki), _dl(rksb), _dl(rv),
                    _dl(thr), B, T, H, scale, sb[0], sb[1], sq[0], sq[1], tail_mode,
                    bool(local_blocks), stream)
    if return_state:
        return out, dict(workspace=ws, plan=p, anchor=anchor, ak=ak, av=av, lm=lm,
                         rki=rki, rksb=rksb, rv=rv, thr=thr)
    return out


def has_chunked_kernels() -> bool:
    return hasattr(_C, "spark_producer_chunk") and hasattr(_C, "spark_chunked_stage2")


def spark_attn_chunked(
    qkv_chunks,
    t: int,
    h: int,
    rope_freqs: torch.Tensor,
    qk_norm_weights: tuple[torch.Tensor, torch.Tensor],
    *,
    mode: str = "int8_summary",
    kmean: torch.Tensor | None = None,
    vscale: torch.Tensor | None = None,
    anchor: torch.Tensor | None = None,
    topk_ratio: float = 0.2,
    scale: float | None = None,
    video_tokens: int | None = None,
    sink_blocks=None,
    sink_q=None,
    tail="query",
    local_blocks: bool = True,
    rope_eps: float = 1e-6,
    rope_split_half: bool = True,
):
    """Chunked-producer Spark-H3 attention (B=1); full bf16 Q/K/V are never materialised.

    ``mode`` selects how weighted block summaries (rki/rksb/rv) are built:
      - ``"prev_stats"``: reuses previous step's (kmean, vscale, anchor) inside
        ``spark_producer_chunk`` directly from staged bf16 K/V tiles (1 pass after
        step-0 bootstrap).
      - ``"int8_summary"``: runs 1-pass ``sol_producer_chunk`` with previous step's
        (kmean, vscale), computes this step's exact anchor from workspace ``qmean``,
        and builds rki/rksb/rv from workspace INT8 carriers (kiP/ksb/vTi).

    Returns ``(out[1, T, H, 128], kmean_next, vscale_next, anchor_next)``.
    """
    if mode not in ("prev_stats", "int8_summary"):
        raise ValueError(f"spark_attn_chunked: unknown mode {mode!r}")
    if not has_chunked_kernels():
        raise RuntimeError(
            "spark_attn_chunked requires the rebuilt HIP _C with spark_producer_chunk/spark_chunked_stage2"
        )
    D = 128
    rot = int(rope_freqs.shape[-3]) * 2
    if rot % 8 or not 0 < rot <= D:
        raise ValueError(f"spark_attn_chunked: rot_dim must be a multiple of 8 in (0, {D}], got {rot}")
    fab = _packed_rope_fab(rope_freqs, t, rot, bool(rope_split_half))
    dev = fab.device
    scale = D ** -0.5 if scale is None else float(scale)
    vt = t if video_tokens is None else int(video_tokens)
    ntb = (t + 63) // 64
    rtp = ((ntb + 63) // 64) * 64
    sb = [0, 0] if sink_blocks is None else [int(sink_blocks[0]), int(sink_blocks[1])]
    sq = [0, 0] if sink_q is None else [int(sink_q[0]), int(sink_q[1])]
    qw, kw = (w.to(device=dev, dtype=torch.bfloat16).contiguous() for w in qk_norm_weights)
    lengths = _block_lengths(t, ntb, dev, None)

    p = _C.sol_attn_plan(1, t, h, 0)
    key = (str(dev), 1, t, h, D, torch.bfloat16, int(p['total']))
    bufs = _BUF_CACHE.get(key)
    if bufs is not None:
        _BUF_CACHE[key] = _BUF_CACHE.pop(key)
    if bufs is None:
        bufs = {
            'ws': torch.empty(p['total'], dtype=torch.uint8, device=dev),
            'rki': torch.empty(1, h, rtp, D, dtype=torch.int8, device=dev),
            'rksb': torch.empty(1, h, rtp, 2, dtype=torch.float32, device=dev),
            'rv': torch.empty(1, h, rtp, D, dtype=torch.int8, device=dev),
            'out': torch.empty(1, t, h, D, dtype=torch.bfloat16, device=dev),
        }
        while len(_BUF_CACHE) >= _BUF_CACHE_MAX:
            _BUF_CACHE.pop(next(iter(_BUF_CACHE)), None)
        _BUF_CACHE[key] = bufs
    ws, rki, rksb, rv, out = bufs['ws'], bufs['rki'], bufs['rksb'], bufs['rv'], bufs['out']
    stream = torch.cuda.current_stream(dev).cuda_stream
    width = 3 * h * D

    factory = qkv_chunks if callable(qkv_chunks) else None
    need_boot = (kmean is None or vscale is None or (mode == "prev_stats" and anchor is None))
    if factory is None and need_boot:
        cached = list(qkv_chunks)
        factory = lambda: iter(cached)  # noqa: E731

    def vscale_of(vamax):
        return (vamax / 127.0 * _SOL_VSCALE_MARGIN).clamp_min(1e-8)

    def produce(km, vsc, anc, do_sum):
        _C.sol_producer_begin(_dl(ws), 1, t, h, stream, token_aug=0)
        t0 = 0
        out_dtype = torch.bfloat16
        it = factory() if factory is not None else qkv_chunks
        for chunk in it:
            m = int(chunk.shape[-2])
            if t0 % 64 and m:
                raise ValueError("spark_attn_chunked: chunk starts must be 64-aligned")
            if chunk.shape[-1] != width or chunk.device != dev:
                raise ValueError(
                    f"spark_attn_chunked: expected [M, {width}] on {dev}, "
                    f"got {tuple(chunk.shape)} on {chunk.device}"
                )
            out_dtype = chunk.dtype
            c_bf = (chunk if (chunk.dtype == torch.bfloat16 and chunk.is_contiguous())
                    else chunk.to(torch.bfloat16).contiguous())
            if do_sum:
                _C.spark_producer_chunk(
                    _dl(ws), _dl(c_bf), _dl(fab), _dl(qw), _dl(kw),
                    _dl(km), _dl(vsc), _dl(anc), _dl(rki), _dl(rksb),
                    _dl(rv), float(rope_eps), rot, scale, t0, m, 1, t, h, stream,
                    split_half=bool(rope_split_half),
                )
            else:
                _C.sol_producer_chunk(
                    _dl(ws), _dl(c_bf), _dl(fab), _dl(qw), _dl(kw),
                    _dl(km), _dl(vsc), float(rope_eps), rot, t0, m, 1, t, h, stream,
                    block_len=None, token_aug=0, split_half=bool(rope_split_half),
                )
            t0 += m
        if t0 != t:
            raise ValueError(f"spark_attn_chunked: chunks cover {t0} tokens, T={t}")
        return out_dtype

    if need_boot:
        produce(
            torch.zeros((h, D), dtype=torch.float32, device=dev),
            torch.ones((h, D), dtype=torch.float32, device=dev),
            None,
            False,
        )
        kmean = _ws_ksums(ws, p, h).sum(1) / float(t)
        vscale = vscale_of(ws[p["statsV"]:p["statsV"] + h * D * 4].view(torch.float32).view(h, D))
        if mode == "prev_stats":
            v_blocks = (vt + 63) // 64
            v_lens = torch.full((v_blocks,), 64.0, dtype=torch.float32, device=dev)
            if vt % 64:
                v_lens[-1] = float(vt % 64)
            qm = ws[p["qmean"]:p["qmean"] + h * p["NQ"] * D * 4].view(torch.float32).view(h, p["NQ"], D)
            anchor = (qm[:, :v_blocks] * v_lens.view(1, -1, 1)).sum(dim=1) / float(vt)

    kmean = kmean.to(device=dev, dtype=torch.float32).contiguous()
    vscale = vscale.to(device=dev, dtype=torch.float32).clamp_min(1e-8).contiguous()
    if mode == "prev_stats":
        anchor = anchor.to(device=dev, dtype=torch.float32).contiguous()

    out_dtype = produce(kmean, vscale, anchor if mode == "prev_stats" else None,
                        do_sum=(mode == "prev_stats"))

    tail_mode = (1 if tail is True else 0 if not tail
                 else {"block": 1, "query": 2}[str(tail).lower()])
    if topk_ratio >= 1.0:
        thr = torch.full((h, ntb), float("-inf"), dtype=torch.float32, device=dev)
    elif topk_ratio <= 0.0:
        thr = torch.full((h, ntb), float("inf"), dtype=torch.float32, device=dev)
    else:
        thr = _topk_threshold_from_workspace(ws, p, h, topk_ratio, scale, lengths, sb)
    thr = thr.contiguous()

    kmean_next = torch.empty((h, D), dtype=torch.float32, device=dev)
    vamax_out = torch.empty((h, D), dtype=torch.float32, device=dev)
    anchor_next = torch.empty((h, D), dtype=torch.float32, device=dev)

    _C.spark_chunked_stage2(
        _dl(ws), _dl(out), _dl(vscale), _dl(kmean_next),
        _dl(vamax_out), _dl(anchor_next), _dl(rki), _dl(rksb),
        _dl(rv), _dl(thr), 1, t, h, vt, scale,
        sb[0], sb[1], sq[0], sq[1], tail_mode, bool(local_blocks),
        bool(mode == "int8_summary"), stream,
    )
    out_ret = out if out.dtype == out_dtype else out.to(out_dtype)
    return out_ret, kmean_next, vscale_of(vamax_out), anchor_next


# ---- reblock (Spark-Reblock) ------------------------------------------------
_SPARK_PY = pathlib.Path(__file__).resolve().parent / "spark_py"


def _landmark_module():
    import sys
    p = str(_SPARK_PY)
    if p not in sys.path:
        sys.path.insert(0, p)
    from h3_sparse_attention.landmark_tree_v2 import PreparedLandmarkTreeV2Permutation
    return PreparedLandmarkTreeV2Permutation


def build_permutation(k, video_tokens, grid_shape=None, video_start=0):
    """Per-head reblock permutation over the video span (Spark's landmark tree v2).

    Returns (perm, inv) as (B, H, video_tokens) int64: perm[t] is the source token
    placed at position t. Tokens past video_tokens keep their order.
    """
    Tree = _landmark_module()
    B, T, H, D = k.shape
    sl = k[:, video_start:video_start + video_tokens]
    kv = sl.permute(0, 2, 1, 3).reshape(B * H, video_tokens, D).contiguous()
    plan = Tree(batch=B * H, tokens=video_tokens, dim=D,
                grid_shape=grid_shape or (1, 1, video_tokens),
                initial_order="flat", device=k.device)
    perm, inv = plan.run(kv)
    return perm.view(B, H, video_tokens) + video_start, inv.view(B, H, video_tokens) + video_start


def _full_index(perm, total_tokens, video_start=0):
    """Absolute position -> source token: identity outside the video span."""
    B, H, vt = perm.shape
    kept, tail_n = video_start, total_tokens - video_start - vt
    parts = []
    if kept > 0:
        parts.append(torch.arange(0, kept, device=perm.device).expand(B, H, kept))
    parts.append(perm.long())
    if tail_n > 0:
        parts.append(torch.arange(video_start + vt, total_tokens,
                                  device=perm.device).expand(B, H, tail_n))
    return torch.cat(parts, dim=2)


def apply_permutation(x, full, total_tokens, D):
    B, T, H, _ = x.shape
    idx = full.permute(0, 2, 1).unsqueeze(-1).expand(B, T, H, D)
    return x.gather(1, idx).contiguous()


def invert_permutation(x_perm, perm, total_tokens, D, video_start=0):
    """Scatter a permuted-layout result back to source token order.

    ``perm[t]`` is the source token sitting at position t, so out[perm[t]] = x[t].
    """
    B, T, H, _ = x_perm.shape
    full = _full_index(perm, total_tokens, video_start).permute(0, 2, 1).unsqueeze(-1).expand(B, T, H, D)
    out = torch.empty_like(x_perm)
    out.scatter_(1, full, x_perm)
    return out


# ---- faithful paired reblock (Spark's metric pipeline) ----------------------
_REBLOCK_DEFAULTS = dict(
    ridge=0.001, moment="raw", m2_estimator="hilbert_midpoint", m2_side="both",
    distance="cosine", max_children=16, fanout_mode="power_of_two_fanout",
    landmark_mode="midpoint", landmark_count=32, midpoint_direction_mode="legacy",
    aggregation="linear", order_mode="parent_order", group_size=1,
    proxy_iterations=2, seed_rule="farthest_pair", update_rule="mean",
)


def build_paired_permutations(q, k, video_tokens, grid_shape=None, video_start=0):
    """Spark's independent Q/K reblock: Mahalanobis-transformed, one tree over [K; Q].

    Mirrors `_landmark_tree_v2_combined_permutations` with
    H3SparseAttentionConfig() defaults: the metric comes from
    `landmark_direction_factors(..., m2_side="both")` estimated on Hilbert-midpoint
    samples, and the two sides are batched into a single 2*BH plan.
    """
    PreparedLandmarkTreeV2Permutation = _landmark_module()
    from h3_sparse_attention.landmark_direction import landmark_direction_factors
    from h3_sparse_attention.mahalanobis_kmeans import hilbert_midpoint_sample_indices

    B, T, H, D = q.shape
    flat = B * H
    grid = grid_shape or (1, 1, video_tokens)
    dev = q.device
    sl = slice(video_start, video_start + video_tokens)
    qs = q[:, sl].permute(0, 2, 1, 3).reshape(flat, video_tokens, D)
    ks = k[:, sl].permute(0, 2, 1, 3).reshape(flat, video_tokens, D)
    metric_indices = hilbert_midpoint_sample_indices(grid, video_tokens // 64, device=dev)
    d = _REBLOCK_DEFAULTS
    query_metric, key_metric = landmark_direction_factors(
        qs, ks, metric_indices, ridge=d["ridge"], moment=d["moment"],
        m2_estimator=d["m2_estimator"], m2_side=d["m2_side"])
    batch = 2 * flat
    samples = torch.empty((batch, video_tokens, D), dtype=torch.bfloat16, device=dev)
    torch.bmm(ks.to(torch.bfloat16), query_metric.to(torch.bfloat16), out=samples[:flat])
    torch.bmm(qs.to(torch.bfloat16), key_metric.to(torch.bfloat16), out=samples[flat:])
    plan = PreparedLandmarkTreeV2Permutation(
        batch=batch, tokens=video_tokens, dim=D, grid_shape=grid,
        initial_order="flat", device=dev, distance=d["distance"],
        max_children=d["max_children"], fanout_mode=d["fanout_mode"],
        landmark_mode=d["landmark_mode"], landmark_count=d["landmark_count"],
        midpoint_direction_mode=d["midpoint_direction_mode"],
        aggregation=d["aggregation"], order_mode=d["order_mode"],
        group_size=d["group_size"], proxy_iterations=d["proxy_iterations"],
        seed_rule=d["seed_rule"], update_rule=d["update_rule"])
    perm, _inv = plan.run(samples)
    perm_k = perm[:flat].view(B, H, video_tokens) + video_start
    perm_q = perm[flat:].view(B, H, video_tokens) + video_start
    return perm_q, perm_k
