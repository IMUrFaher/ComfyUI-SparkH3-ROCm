# ComfyUI-SparkH3-ROCm

[English](README.md) | [简体中文](README_CN.md)

**AMD ROCm / HIP port of [Spark-H3](https://github.com/zechengtang/Spark-H3) ([paper](https://arxiv.org/abs/2611.24256) · [blog](https://zechengtang.github.io/Spark-H3/)) with fused chunked-producer HIP kernels for MiniMax-H3 on Windows + AMD ROCm (`gfx1201` / Radeon AI PRO R9700) — zero ComfyUI core edits, zero `comfy-kitchen` site-packages edits.**

> **Upstream**: Original Spark-H3 ([zechengtang/Spark-H3](https://github.com/zechengtang/Spark-H3), Apache-2.0) targets NVIDIA CUDA (SM80–SM120). This repository ports Spark-H3 to AMD ROCm / HIP on top of [ComfyKitchen](https://github.com/Comfy-Org/comfy-kitchen)'s Sol-Attn HIP backend and adds fused chunked-producer kernels (`spark_producer_chunk` / `spark_chunked_stage2`) for RDNA4 (`gfx1201`).

Bundles a prebuilt Windows `abi3` HIP extension (`hip/_C.abi3.pyd`) for `gfx1201` plus the full modified HIP C++ sources (`hip_src/`) for rebuilding on Linux or other RDNA3/4 GPUs. Fully decoupled from `comfy_kitchen.backends.hip` private internals (verified on `comfy-kitchen 0.2.42` and `0.2.43` + `ComfyUI v0.48.2`).

> Pairs natively with **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** to stream 64-aligned QKV chunks directly into the fused HIP chunked producer without ever materializing full bf16 `Q / K / V`.

---

## Motivation & Design Philosophy

This repository and **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** were built together to solve one concrete goal: **running 2MP / 15s MiniMax-H3 video directly on a single 32 GB AMD Radeon AI PRO R9700 (`gfx1201`, Windows + ROCm).**

- **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** tackles the **weight + activation memory walls**: it streams DiT weights inside a 1.5–2.0 GB ring and provides tiered activation reduction (lossless `mlp` → slightly lossy INT8 `attn` / `max`), bringing 2MP / 15s total VRAM down to **~20 GB**.
- **`ComfyUI-SparkH3-ROCm` (this repo)** tackles the **quadratic attention compute & QKV memory wall** at 220k+ tokens:
  - By trading a tiny, nearly imperceptible precision loss (block-sparse routing at `density=0.2` with weighted tail compensation, plus INT8/cached-stats fused chunked producer at **~70.5 dB PSNR** vs unfused Spark), it **cuts peak attention VRAM by 8.84 GiB** (`22.36 → 13.52 GiB`) and **accelerates attention compute by 1.6–1.9×**.
  - Users can choose across accuracy/VRAM/speed tiers:
    - `off`: Unfused baseline (full bf16 `Q/K/V`, highest VRAM, slowest; still uses Spark sparse routing).
    - `int8_summary` (default): Exact current-step Producer + INT8 workspace summary in Stage 2 (**−8.84 GiB VRAM + 1.6–1.9× faster**, `70.35–70.53 dB` PSNR vs `off`).
    - `prev_stats`: Reuses previous step's `anchor` inside Producer for fused summary (**−8.84 GiB VRAM + 1.6–1.9× faster**, `70.38–70.55 dB` PSNR vs `off`).
    - Warmup steps (`0 → start_percent`) and `dense_blocks` automatically stay dense (handled by SlotRing's `stream_sage`).

---

## Measured R9700 (`gfx1201`) Benchmarks

2MP / 15s synthetic benchmark (`T = 219,544` tokens, `routed = 0.201`, AMD Radeon AI PRO R9700 32 GB, Windows + ROCm):

| `chunked_producer` Mode | Peak Alloc / Reserved VRAM | Steady Block Time | PSNR vs `off` | How It Works |
|---|---|---|---|---|
| `off` | `22.36 / 23.80 GiB` | `9.78–11.79 s/block` | Baseline | Materializes full bf16 Q/K/V, unfused |
| `prev_stats` | **`13.52 / 14.41 GiB`** | **`6.15–6.21 s/block`** | `70.38–70.55 dB` | Computes summaries inside Producer using cached previous-step `anchor` |
| **`int8_summary` (default)** | **`13.52 / 14.41 GiB`** | **`6.15–6.25 s/block`** | `70.35–70.53 dB` | Exact Producer, builds summaries in Stage 2 from INT8 workspace + current-step `anchor` |

- **Peak VRAM reduction**: `−8.84 GiB` (`22.36 → 13.52 GiB`)
- **Per-block speedup**: **`1.6–1.9×` faster** than unfused Spark (`off`)
- Combined with **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** on 2MP / 15s 25fps (`s = 227,704`), total active VRAM stays around **`~13.23 GB`** (`ws 6.36 GB + out 3.04 GB + x 2.28 GB + ring 1.39 GB + fab 0.16 GB`).

---

## Verified Compatibility

| Component | Tested Version | Notes |
|---|---|---|
| **GPU / Arch** | AMD Radeon AI PRO R9700 (`gfx1201`) | Prebuilt `hip/_C.abi3.pyd` included; see [`hip_src/BUILD.md`](hip_src/BUILD.md) for Linux / other RDNA3/4 targets |
| **ComfyUI** | `v0.48.2` | Zero core edits |
| **PyTorch (ROCm)** | `2.15.0a0+rocm10.2` | Windows ROCm |
| **comfy-kitchen** | `0.2.42` & `0.2.43` | Decoupled from `comfy_kitchen.backends.hip` private helpers |
| **ComfyUI-SlotRing** | `v1.0.0` | Required to unlock fused chunked producer (`int8_summary` / `prev_stats`) |

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm.git
```

For Windows `gfx1201` (R9700 / RX 9070 series), no compilation is needed—`hip/_C.abi3.pyd` is ready out of the box. Restart ComfyUI to load the **`SparkH3Attention`** node.

---

## Node & Parameters

Insert **`SparkH3Attention`** after **`SlotRingEnable`** (and `ModelAttentionBackend` if used):

| Parameter | Default | Description |
|---|---|---|
| `density` | `0.2` | Top-k fraction of non-sink video key blocks routed exactly per query block |
| `tail_granularity` | `query` | Summary tail mode for skipped blocks: `query` (per-query-row weighted, default) / `block` / `off` |
| `reblock` | `False` | Landmark Tree v2 permutation; **forces fallback to unfused `off` path** (requires full Q/K/V). Keep `False` for 2MP |
| `start_percent` / `end_percent` | `0.2` / `1.0` | Sampling sigma step range; warmup steps automatically run dense (`stream_sage` under SlotRing) |
| `min_tokens` | `12288` | Sequences shorter than this fall back to dense attention |
| `dense_blocks` | `""` | Comma-separated DiT block indices forced dense (e.g. `"0,1"`) |
| `verbose` | `False` | Enable diagnostic logging |
| `chunked_producer` | `int8_summary` | `int8_summary` (default) / `prev_stats` / `off`; can also be overridden via `SPARK_H3_CHUNKED_MODE` |

> **First sparse step note (`need_boot=True`)**: On the very first sparse step (no cached `kmean / vscale` yet), `spark_attn_chunked` runs a quick 2-pass producer bootstrap, so the first sparse step is slightly slower than steady-state sparse steps.

---

## Architecture: Fused Chunked Producer

- `__init__.py`: `SparkH3Attention` node, `SparkPatch`, `_sinks()`, and per-`(block_index, cfg_slot)` stats cache (auto-cleared per run / `ON_CLEANUP`).
- `spark_hip.py`:
  - `load_ext()` loads the bundled `hip/_C.abi3.pyd` (or `.so`) without modifying site-packages `comfy_kitchen`.
  - Self-contained Sol/Spark helpers (`_dl`, `_ws_ksums`, `_packed_rope_fab`, `_topk_threshold`, `_topk_threshold_from_workspace`) — immune to `comfy-kitchen` private API changes.
  - `spark_attn_chunked(..., mode="int8_summary" | "prev_stats")`: consumes 64-aligned QKV chunks directly into the HIP workspace without allocating full `Q / K / V` or legacy `ak / av / lm`.
- `hip/_C.abi3.pyd` (sources in [`hip_src/`](hip_src/)):
  - `spark_producer_chunk` (`sol_attn_producer.hip`): fuses `RMSNorm + RoPE + INT8 quant + V^T + weighted summaries` inside shared-memory tiles.
  - `spark_chunked_stage2` (`sol_attn.hip` + `spark_reweight.hip`): builds summaries from INT8 workspace + exact current-step `anchor` and completes Stage 2 sparse attention.

---

## Performance Boundary: Prefix Ratio & Breakeven

`_sinks()` marks all prefix tokens before the `video` span (`text / Qwen3-VL visual tokens + ref_img + audio`) as mandatory dense `sink_blocks = [0, n_prefix]`. `density` applies only to the remaining video blocks:

$$\text{Effective Compute Ratio} \approx \frac{n_{\text{prefix}} + \text{density} \cdot (N_{\text{total}} - n_{\text{prefix}})}{N_{\text{total}}}$$

- **High-res / long video (e.g. 2MP / 15s, video tokens = 80–95% of sequence)**: Effective density is ~25–35%, delivering **`1.6–1.9×`** speedup over dense attention.
- **Short low-res clip + many unpruned high-res reference images** (e.g. prefix > 70% of sequence): Effective density stays >80%, so routing/summary overhead outweighs the skipped blocks. Reduce reference resolution/count or raise `min_tokens` to keep short-clip steps on dense attention.

---

## Building from Source

See [`hip_src/BUILD.md`](hip_src/BUILD.md) for full CMake + ROCm instructions to rebuild `_C.abi3.pyd` / `_C.abi3.so` for Linux or other RDNA3/4 architectures.

---

## License & Credits

Licensed under **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

Built on top of **[Spark-H3](https://github.com/zechengtang/Spark-H3)** ([arXiv:2611.24256](https://arxiv.org/abs/2611.24256) · [blog](https://zechengtang.github.io/Spark-H3/)), **[ComfyKitchen](https://github.com/Comfy-Org/comfy-kitchen)**, and **[SageAttention](https://github.com/thu-ml/SageAttention)**.
