"""Spark-H3 (Spark-Attn) block-sparse attention for RDNA (gfx1200/gfx1201).

Applies the ported Spark path through ComfyUI's attention override:

  * weighted K/V block summaries around the per-head mean query,
  * the block log-mass injected as the exact branch's score bias,
  * a per-query-block tail over the un-routed blocks,
  * optional landmark-v2 reblocking of the video span.

Requires the patched comfy_kitchen HIP backend that exports
``spark_stage1`` / ``spark_stage2`` (see spark_rocm/ in the agent workspace).
Everything runs on the same int8 carriers the stock Sol path uses, so a model
patched here behaves like the CUDA Spark release up to bf16 rounding.
"""
from __future__ import annotations

import logging
import os
import sys

import torch

import comfy.patcher_extension
from comfy_api.latest import ComfyExtension, io

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import spark_hip  # noqa: E402

HEAD_DIM = 128
LOGGER = logging.getLogger(__name__)


def _parse_blocks(text: str) -> set[int]:
    import re
    out: set[int] = set()
    for part in re.findall(r"\d+\s*-\s*\d+|\d+", text or ""):
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.update(range(min(a, b), max(a, b) + 1))
        else:
            out.add(int(part))
    return out


class SparkPatch:
    def __init__(self, density, tail, reblock, min_tokens, dense_blocks,
                 sigma_start, sigma_end, verbose, chunked_producer="int8_summary"):
        self.density = float(density)
        self.tail = tail
        self.reblock = bool(reblock)
        self.min_tokens = int(min_tokens)
        self.dense_blocks = dense_blocks
        self.sigma_start = float(sigma_start)
        self.sigma_end = float(sigma_end)
        self.verbose = bool(verbose)
        self.chunked_producer = str(chunked_producer or "off").strip().lower()
        self.installed: set = set()
        self._logged = 0
        self._shape_log = 0
        self._stats_cache: dict = {}
        self._stats_shape = None
        self._step_sigma = None
        self._step_calls: dict = {}
        self._last_sigma = None

    def clear_stats(self) -> None:
        self._stats_cache.clear()
        self._stats_shape = None
        self._step_sigma = None
        self._step_calls.clear()
        self._last_sigma = None

    def effective_chunked_mode(self) -> str:
        env_m = os.environ.get("SPARK_H3_CHUNKED_MODE", "").strip().lower()
        mode = env_m if env_m in ("off", "prev_stats", "int8_summary") else self.chunked_producer
        if mode not in ("prev_stats", "int8_summary"):
            return "off"
        if self.reblock:
            if not getattr(self, "_reblock_warned", False):
                self._reblock_warned = True
                LOGGER.warning(
                    "[spark-h3] reblock=True is incompatible with chunked_producer=%s; "
                    "falling back to full bf16 Q/K/V (set reblock=False to enable fused chunked producer)",
                    mode,
                )
            return "off"
        if not spark_hip.has_chunked_kernels():
            return "off"
        return mode

    def run_chunked(self, qkv_chunks, t: int, h: int, rope_freqs: torch.Tensor,
                    qk_norm_weights, rope_eps: float, scale, transformer_options):
        mode = self.effective_chunked_mode()
        if mode == "off":
            return None
        to = transformer_options or {}
        blk = int(to.get("block_index", -1) if to.get("block_index") is not None else -1)
        sigmas = to.get("sigmas")
        sigma = None
        if sigmas is not None:
            if self._sigma_cache["ref"] is sigmas:
                sigma = self._sigma_cache["v"]
            else:
                sigma = float(sigmas[0])
                self._sigma_cache["ref"] = sigmas
                self._sigma_cache["v"] = sigma
        if self._stats_shape != (t, h):
            self.clear_stats()
            self._stats_shape = (t, h)
        if sigma is not None:
            if self._last_sigma is not None and sigma > self._last_sigma + 1e-5:
                self.clear_stats()
                self._stats_shape = (t, h)
            if self._step_sigma is None or abs(sigma - self._step_sigma) > 1e-7:
                self._step_sigma = sigma
                self._step_calls.clear()
            self._last_sigma = sigma
        slot = self._step_calls.get(blk, 0)
        self._step_calls[blk] = slot + 1
        key = (blk, slot)
        prev = self._stats_cache.get(key)
        kmean, vscale, anchor = prev if prev is not None else (None, None, None)

        sink_blocks, sink_q = _sinks(to, t)
        out, km_next, vsc_next, anc_next = spark_hip.spark_attn_chunked(
            qkv_chunks, t, h, rope_freqs, qk_norm_weights,
            mode=mode, kmean=kmean, vscale=vscale, anchor=anchor,
            topk_ratio=self.density, scale=scale, video_tokens=t,
            sink_blocks=sink_blocks, sink_q=sink_q,
            tail=self.tail, local_blocks=True, rope_eps=rope_eps,
        )
        self._stats_cache[key] = (km_next, vsc_next, anc_next)
        if blk == 0 and slot == 0:
            self.log(f"chunked({mode}) {t} tokens, density {self.density}, "
                     f"boot={prev is None}, tail={self.tail}")
        return out

    def log(self, message: str) -> None:
        if self.verbose and self._logged < 2000:
            self._logged += 1
            LOGGER.info("[spark-h3] %s", message)

    _sigma_cache = {"ref": None, "v": float("nan")}

    def dense_reason(self, transformer_options, tokens, block_index):
        sigmas = transformer_options.get("sigmas")
        if sigmas is not None:
            # The per-step sigma is a GPU scalar; float() on it is a D2H sync.
            # This runs on every attention call, so cache by tensor identity:
            # samplers.py hands out a fresh tensor each step => one D2H per step.
            if self._sigma_cache["ref"] is sigmas:
                sigma = self._sigma_cache["v"]
            else:
                sigma = float(sigmas[0])
                self._sigma_cache["ref"] = sigmas
                self._sigma_cache["v"] = sigma
            if sigma > self.sigma_start + 1e-6 or sigma < self.sigma_end - 1e-6:
                return f"sigma {sigma:.6g} outside [{self.sigma_end:.6g}, {self.sigma_start:.6g}]"
        if tokens < self.min_tokens:
            return f"{tokens} tokens < min_tokens {self.min_tokens}"
        if self.dense_blocks and block_index is not None and block_index in self.dense_blocks:
            return f"block {block_index} always dense"
        return None


def _video_span(transformer_options, tokens):
    """(start, length) of the video segment in the packed H3 sequence."""
    layout = transformer_options.get("minimax_h3_layout")
    if layout is not None and getattr(layout, "seq_len", None) == tokens:
        seg = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
        if seg is not None and seg[1] > seg[0]:
            return seg[0], seg[1] - seg[0]
    return 0, tokens


def _video_grid(transformer_options, tokens, video_tokens):
    """(latent_t, lat_h // 2, lat_w // 2): the packed video tokens' 3-D grid.

    The landmark tree needs the spatial layout to seed its root order; a flat
    (1, 1, N) grid throws that away and measured 3-4 dB worse on the real model.
    """
    layout = transformer_options.get("minimax_h3_layout")
    sig = getattr(layout, "signature", None)
    if sig is not None and len(sig) == 5 and getattr(layout, "seq_len", None) == tokens:
        _text, lt, lh, lw, _audio = sig
        for h_div, w_div in ((2, 2), (1, 1), (2, 1), (1, 2)):
            grid = (int(lt), int(lh) // h_div, int(lw) // w_div)
            if grid[0] * grid[1] * grid[2] == video_tokens:
                return grid
    return (1, 1, video_tokens)


def _sinks(transformer_options, tokens):
    """Sink blocks/rows exactly like the stock node: the packed prefix keeps exact KV
    for every query, and the target-audio query rows run dense."""
    layout = transformer_options.get("minimax_h3_layout")
    if layout is None or getattr(layout, "seq_len", None) != tokens:
        return [0, 0], [0, 0]
    video = next(((a, b) for a, b, kind in layout.segments if kind == "video"), None)
    if video is None or video[0] <= 0:
        return [0, 0], [0, 0]
    n_prefix = (video[0] + 63) // 64
    audio = next(((a, b) for a, b, kind in layout.segments if kind == "audio"), None)
    if audio is None:
        return [0, n_prefix], [0, n_prefix]
    return [0, n_prefix], [audio[0] // 64, n_prefix]


def _spark_attention(patch: SparkPatch, q, k, v, heads, scale, transformer_options):
    """q/k/v are BTHD on this model; the (B, N, heads*D) form is handled by the caller."""
    b, tokens, hh, dim_head = q.shape
    assert hh == heads
    sink_blocks, sink_q = _sinks(transformer_options, tokens)
    qs, ks, vs = (t.contiguous() for t in (q, k, v))
    start, vt = _video_span(transformer_options, tokens)
    if patch.reblock and vt >= 128:
        # Spark pairs two independent trees: queries group by their own preference,
        # keys/values by theirs. One shared permutation groups queries by key
        # similarity instead and costs ~2.5 dB of PSNR on the real model.
        grid = _video_grid(transformer_options, tokens, vt)
        perm_q, perm_k = spark_hip.build_paired_permutations(
            qs, ks, vt, grid_shape=grid, video_start=start)
        full_q = spark_hip._full_index(perm_q, tokens, video_start=start)
        full_k = spark_hip._full_index(perm_k, tokens, video_start=start)
        qs = spark_hip.apply_permutation(qs, full_q, tokens, dim_head)
        ks = spark_hip.apply_permutation(ks, full_k, tokens, dim_head)
        vs = spark_hip.apply_permutation(vs, full_k, tokens, dim_head)
        perm = perm_q
    else:
        perm = None
    out = spark_hip.spark_attn(qs, ks, vs, topk_ratio=patch.density, scale=scale,
                               tail=patch.tail, sink_blocks=sink_blocks, sink_q=sink_q,
                               local_blocks=True)  # measured: keeping the two neighbours
                                                   # beats Spark's reblock default by ~0.9 dB here
    if perm is not None:
        out = spark_hip.invert_permutation(out, perm, tokens, dim_head, video_start=start)
    patch.log(f"sparse {tokens} tokens, video [{start}, {start + vt}), density {patch.density}, "
              f"reblock {perm is not None}")
    return out.reshape(b, tokens, heads * dim_head)


def make_override(patch: SparkPatch, previous):
    def override(func, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        transformer_options = kwargs.get("transformer_options") or {}

        def dense():
            args = (q, k, v, heads)
            kw = dict(mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                      skip_output_reshape=skip_output_reshape, **kwargs)
            return func(*args, **kw) if previous is None else previous(func, *args, **kw)

        if mask is not None:
            return dense()
        # Two call sites hand this model's attention over: the packed BTHD layout and
        # a BHND one. Decide per call from where the head axis sits and hand back the
        # same layout, or the caller reads a transposed tensor.
        layout = "bthd"
        if q.dim() == 4:
            if q.shape[2] == heads and q.shape[1] != heads:
                b, tokens, _, dim_head = q.shape
            elif q.shape[1] == heads:
                layout = "bhnd"
                b, _, tokens, dim_head = q.shape
            else:
                b, tokens, _, dim_head = q.shape
        else:
            layout = "flat"
            dim_head = q.shape[2] // heads
            b, tokens = q.shape[0], q.shape[1]
        if patch.verbose and patch._shape_log < 12:
            patch._shape_log += 1
            LOGGER.info("[spark-h3] call dims=%d shape=%s layout=%s tokens=%d",
                        q.dim(), tuple(q.shape), layout, tokens)
        reason = patch.dense_reason(transformer_options, tokens, transformer_options.get("block_index"))
        if reason is not None:
            patch.log("dense: " + reason)
            return dense()
        if dim_head != HEAD_DIM or q.shape != k.shape or q.shape != v.shape:
            patch.log(f"dense: head_dim {dim_head} / cross-attention")
            return dense()
        if layout == "bhnd":
            q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        elif layout == "flat":
            q, k, v = (t.view(b, tokens, heads, dim_head).contiguous() for t in (q, k, v))
        if q.dtype == torch.float32:
            q, k, v = (t.to(torch.bfloat16) for t in (q, k, v))
        out = _spark_attention(patch, q, k, v, heads, kwargs.get("scale"), transformer_options)
        out = out.to(q.dtype)
        # The caller is always BTHD-shaped on return: the model does
        # out_proj(out.squeeze(0)) on a (1, s, heads, dim) tensor, even though it
        # hands q/k/v in as BHND.
        if layout == "flat":
            return out.reshape(b, tokens, heads * dim_head)
        return out

    return override


def install_override(patch: SparkPatch, transformer_options):
    current = transformer_options.get("optimized_attention_override")
    if current in patch.installed:
        return
    override = make_override(patch, current)
    patch.installed.add(override)
    transformer_options["optimized_attention_override"] = override


class SparkH3Attention(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SparkH3Attention",
            display_name="Model Spark-H3 Attention (ROCm)",
            category="model/patch",
            is_experimental=True,
            description="Spark-Attn block-sparse attention (weighted block summaries + "
                        "log-mass tail + landmark reblock) on the RDNA int8 Sol carriers.",
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("density", default=0.2, min=0.01, max=1.0, step=0.01,
                               tooltip="Fraction of key blocks each query block attends exactly. "
                                       "0.2 measured best on 1MP/10s (119.3s, 38.12 dB vs dense); "
                                       "0.1 is the speed-first point (109.0s, 36.70 dB)."),
                io.Combo.Input("tail_granularity", options=["query", "block", "none"],
                               default="query",
                               tooltip="How un-routed blocks are accumulated: per query row "
                                       "(Spark's default), per query-block centroid, or not at all."),
                io.Boolean.Input("reblock", default=False,
                                 tooltip="Landmark-v2 reblocking of the video span (needs Triton). "
                                         "Off by default: on MiniMax-H3 at 960x544 the 1-D grid "
                                         "ordering loses 3-4 dB against no reblocking."),
                io.Float.Input("start_percent", default=0.2, min=0.0, max=1.0, step=0.01),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01),
                io.Int.Input("min_tokens", default=12288, min=0, max=1 << 20, step=512, advanced=True),
                io.String.Input("dense_blocks", default="", advanced=True,
                                tooltip="Blocks that always run dense, e.g. '0, 47-49'."),
                io.Boolean.Input("verbose", default=False, advanced=True),
                io.Combo.Input("chunked_producer", options=["int8_summary", "prev_stats", "off"],
                               default="int8_summary",
                               tooltip="Fused chunked QKV producer (avoids full bf16 Q/K/V): "
                                       "int8_summary = 1-pass QKV + exact current-step anchor + INT8 K/V summary; "
                                       "prev_stats = 1-pass QKV + previous-step (kmean/vscale/anchor) bf16 summary; "
                                       "off = legacy full bf16 Q/K/V."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, density, tail_granularity, reblock, start_percent, end_percent,
                min_tokens=12288, dense_blocks="", verbose=False,
                chunked_producer="int8_summary") -> io.NodeOutput:
        sampling = model.get_model_object("model_sampling")
        tail = False if tail_granularity == "none" else tail_granularity
        patch = SparkPatch(density, tail, reblock, min_tokens, _parse_blocks(dense_blocks),
                           float(sampling.percent_to_sigma(start_percent)),
                           float(sampling.percent_to_sigma(end_percent)),
                           verbose, chunked_producer=chunked_producer)
        m = model.clone()
        install_override(patch, m.model_options["transformer_options"])
        m.add_callback_with_key(
            comfy.patcher_extension.CallbacksMP.ON_PREPARE_STATE, "spark_h3_attention",
            lambda model_patcher, timestep, model_options, patch=patch: install_override(
                patch, model_options["transformer_options"]))
        def _cleanup(model_patcher, patch=patch):
            patch.installed.clear()
            patch.clear_stats()
            spark_hip.release_buffers()
        m.add_callback_with_key(
            comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "spark_h3_attention", _cleanup)
        return io.NodeOutput(m)


class SparkH3Extension(ComfyExtension):
    async def get_node_list(self):
        return [SparkH3Attention]


async def comfy_entrypoint() -> SparkH3Extension:
    return SparkH3Extension()
