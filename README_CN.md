# ComfyUI-SparkH3-ROCm

[English](README.md) | [简体中文](README_CN.md)

**[Spark-H3](https://github.com/zechengtang/Spark-H3)**（[论文 arXiv:2611.24256](https://arxiv.org/abs/2611.24256) · [技术博客](https://zechengtang.github.io/Spark-H3/)）的 **AMD ROCm / HIP 移植与融合分块产流优化版**，面向 MiniMax-H3（Windows + AMD ROCm `gfx1201` / Radeon AI PRO R9700），内置自编译的融合分块 HIP 核（`hip/_C.abi3.pyd`）与完整改动的 HIP 源码（[`hip_src/`](hip_src/)），**零 ComfyUI 核心源码修改、零 venv `comfy_kitchen` 覆写**，且已与 `comfy_kitchen.backends.hip` 内部私有符号解耦（实测兼容 `comfy-kitchen 0.2.42 / 0.2.43` 与 `ComfyUI v0.48.2`）。

> **上游说明**：原版 Spark-H3（[zechengtang/Spark-H3](https://github.com/zechengtang/Spark-H3)，Apache-2.0）面向 NVIDIA CUDA（SM80–SM120）。本仓库基于 [ComfyKitchen](https://github.com/Comfy-Org/comfy-kitchen) 的 Sol-Attn HIP 后端将其移植到 AMD ROCm / HIP，并新增面向 RDNA4（`gfx1201`）的融合分块 Producer 内核（`spark_producer_chunk` / `spark_chunked_stage2`）。

> 配合 **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** 使用时自动激活融合分块 Producer，全程不分配整张 `Q / K / V`。

---

## 设计思路与理念

本仓库与 **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** 是一套协同方案，最初最迫切的目标就是：**在单张 32 GB 的 AMD Radeon AI PRO R9700（`gfx1201`，Windows + ROCm）上直接跑通 2MP / 15s 的 MiniMax-H3 视频。**

- **[ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)** 负责解决 **权重驻留与全局激活峰值墙**：将 DiT 权重收进 1.5–2.0 GB 槽环并按档削减激活（无损 `mlp` / 轻微有损 INT8 `attn` & `max`），最终把 2MP / 15s 的整机显存占用压到最低 **~20 GB 左右**。
- **`ComfyUI-SparkH3-ROCm`（本仓库）** 负责解决 22 万+ tokens 下的 **注意力平方计算墙与 QKV 显存峰值**：
  - 以极小且几乎无感的精度损耗为代价（视频块 `density=0.2` 稀疏路由 + 加权尾部补偿，叠加融合分块产流相对非融合基线 **PSNR ~70.5 dB**），**同时实现降低激活峰值（−8.84 GiB）与计算提速（1.6–1.9×）**。
  - 提供清晰的分档选择：
    - `off`：非融合基线（分配整张 bf16 `Q/K/V`，显存最高、速度最慢；仍走 Spark 稀疏路由）。
    - `int8_summary`（默认）：Producer 零近似，Stage 2 用当步精确 `anchor` 从 INT8 workspace 建摘要（**显存 −8.84 GiB + 提速 1.6–1.9×**，相对 `off` PSNR `70.35–70.53 dB`）。
    - `prev_stats`：复用上一步 `anchor` 在 Producer 阶段同步算摘要（**显存 −8.84 GiB + 提速 1.6–1.9×**，相对 `off` PSNR `70.38–70.55 dB`）。
    - 前段热身步（`0 → start_percent`）与 `dense_blocks` 自动走稠密注意力（配合 SlotRing 走 `stream_sage`），兼顾画面结构稳定性。

---

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IMUrFaher/ComfyUI-SparkH3-ROCm.git
```

Windows `gfx1201`（Radeon AI PRO R9700 / RX 9070 系列）开箱即用，无需编译；Linux 或其他 RDNA3/4 架构（`gfx1100` / `gfx1200` 等）可参考 [`hip_src/BUILD.md`](hip_src/BUILD.md) 从源码编译。

---

## 1. 节点与参数

节点名：**`SparkH3Attention`**（串联在 `SlotRingEnable` → `ModelAttentionBackend` 之后）。

| 参数 | 默认 | 说明 |
|---|---|---|
| `density` | `0.2` | 视频非 sink 块的 top-k 保留比例 |
| `tail_granularity` | `query` | 被跳过块的尾部摘要粒度：`query`（按 query 行加权，默认）/ `block` / `off`（已修复旧版 `bool("query")` 误变 `block` 的 bug） |
| `reblock` | `False` | Landmark Tree v2 重排；**开启时会因需整张 Q/K/V 排布而强制回退到非融合 `off` 路径**（日志会打印 warning），2MP 下应保持 `False` |
| `start_percent` / `end_percent` | `0.2` / `1.0` | 生效的采样步区间；前段热身步自动交给稠密注意力（配合 SlotRing 走 `stream_sage`） |
| `min_tokens` | `12288` | 低于此总 token 数走稠密 |
| `dense_blocks` | `""` | 逗号分隔的强制稠密块号（如 `"0,1"`） |
| `verbose` | `False` | 诊断日志开关 |
| `chunked_producer` | `int8_summary` | **追加在输入列表最末尾**（兼容既有工作流位置索引），可选 `int8_summary` / `prev_stats` / `off`；可用环境变量 `SPARK_H3_CHUNKED_MODE` 覆盖 |

---

## 2. 融合分块 Producer 架构

### 目录结构
- `__init__.py`：`SparkH3Attention` 节点、`SparkPatch`、`_sinks()`、每 `(block_index, cfg_slot)` 统计缓存（新轮/`ON_CLEANUP` 自动清空）。
- `spark_hip.py`：
  - `load_ext()` 优先加载本目录 `hip/_C.abi3.pyd`（或 Linux 下的 `.so`），不覆盖 `.venv/Lib/site-packages/comfy_kitchen`。
  - 内联 Sol/Spark 辅助函数（`_dl` / `_ws_ksums` / `_packed_rope_fab` / `_topk_threshold` / `_topk_threshold_from_workspace`），不再依赖 `comfy_kitchen.backends.hip` 私有符号。
  - `spark_attn_chunked(..., mode="int8_summary" | "prev_stats")`：分块接收 64-对齐的 QKV 切片，直接写入 workspace，**不分配整张 `Q / K / V` 与旧版 `ak / av / lm`**。
  - `spark_attn(...)`：旧版 `off` / `reblock=True` 回退路径（懒分配 `ak / av / lm`）。
- `hip/_C.abi3.pyd`（完整 HIP 改动源码位于 [`hip_src/`](hip_src/)）：为 `gfx1201` 编译，新增：
  - `spark_producer_chunk`（`sol_attn_producer.hip`）：共享内存 tile 内融合 `RMSNorm + RoPE + INT8 量化 + V^T + bf16 加权摘要 rki/rksb/rv`；
  - `spark_chunked_stage2`（`sol_attn.hip` + `spark_reweight.hip`）：从 INT8 workspace 与当步精确 `anchor` 构建摘要并完成 Stage 2 稀疏注意力。

### 三种 `chunked_producer` 模式对比（2MP/15s 合成基准，`T=219,544`，`routed=0.201`）

| 模式 | 峰值 alloc / reserved | 稳态块时 | 相对 `off` PSNR | 机制说明 |
|---|---|---|---|---|
| `off` | `22.36 / 23.80 GiB` | `9.78–11.79 s/块` | 基线 | 整张 Q/K/V，非融合 |
| `prev_stats` | **`13.52 / 14.41 GiB`** | **`6.15–6.21 s/块`** | `70.38–70.55 dB` | 用上一步缓存的 `anchor` 在 Producer 阶段同步算摘要 |
| `int8_summary`（默认） | **`13.52 / 14.41 GiB`** | **`6.15–6.25 s/块`** | `70.35–70.53 dB` | Producer 零近似，Stage 2 用当步精确 `anchor` 从 INT8 workspace 建摘要 |

- **首个稀疏步预热（`need_boot=True`）**：进入第一个稀疏步时因尚无上一步 `kmean / vscale`，`spark_attn_chunked` 会跑两趟 Producer 计算统计量，因此首个稀疏步略慢于后续稳态稀疏步。

---

## 3. 与其他节点的协作协议

- **与 [ComfyUI-SlotRing](https://github.com/IMUrFaher/ComfyUI-SlotRing)**：
  - `SlotRing` 的 `overlay/comfy/slotring_h3.py:_override_attention_bthd` 检测到 `spark_patch.run_chunked` 且 `chunk_mode != "off"` 时，以 64-对齐分块流式调用 `spark_patch.run_chunked`，并用 `_prepared` 将 `qkv_proj / out_proj` 权重提升到块外，输出分块原地加回 `x`。
  - 热身稠密步 / `dense_blocks` 由 `_stream_attention_plan` 路由到 `stream_sage`。
  - 实测 2MP/15s 25fps（`s=227,704`）总活跃显存 `≈ 13.23 GB`（`ws 6.36GB + out 3.04GB + x 2.28GB + ring 1.39GB + fab 0.16GB`）。

---

## 4. 已知性能边界（前缀占比与盈亏平衡点）

`_sinks()` 会把 `video` 段之前的所有前缀（`text / Qwen3-VL 视觉 token + ref_img + audio`）全部划入 `sink_blocks = [0, n_prefix]` 强制全稠密计算，`density` 仅作用于剩余的视频块：

$$\text{有效计算占比} \approx \frac{n_{\text{prefix}} + \text{density} \cdot (N_{\text{total}} - n_{\text{prefix}})}{N_{\text{total}}}$$

- **二采（如 2MP/15s，视频本体 >20 万 tokens 占 80–95%）**：有效密度约 `25–35%`，显著快于稠密步（`1.6–1.9×`）。
- **一采多大图（如 0.54 MP 短视频 2.1 万 + 大量高分辨率参考图前缀 6.6 万）**：前缀占 `75.7%`，`density=0.2` 时实际仍算 `80.8%`，跳过不足 20% 抵消不了摘要/路由/首步双趟开销，会出现**稀疏步慢于稠密步**。降低参考图尺寸/数量或提高 `min_tokens` 让短片段走稠密注意力即可避免。

---

## 5. 开源许可与上游致谢

本项目采用 **Apache License 2.0**（见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)）。

致谢以下上游项目：
- **[Spark-H3](https://github.com/zechengtang/Spark-H3)**（[arXiv:2611.24256](https://arxiv.org/abs/2611.24256) · [技术博客](https://zechengtang.github.io/Spark-H3/)，Apache-2.0）：MiniMax-H3 自适应块稀疏注意力算法与参考实现
- **[ComfyKitchen](https://github.com/Comfy-Org/comfy-kitchen)**（Apache-2.0）：AMD ROCm / HIP Sol-Attn 内核基座
- **[SageAttention](https://github.com/thu-ml/SageAttention)**（Apache-2.0）
