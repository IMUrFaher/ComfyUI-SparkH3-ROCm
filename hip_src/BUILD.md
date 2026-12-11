# Building `hip/_C.abi3.pyd` (or `.so`) from Source

A prebuilt Windows Python 3.12+ `abi3` binary targeting AMD RDNA4 **`gfx1201`** (Radeon AI PRO R9700 / RX 9070 series) is already bundled at `hip/_C.abi3.pyd`, so R9700 Windows users do **not** need to compile anything.

If you are building for **Linux**, **another RDNA3/4 target** (`gfx1100`, `gfx1200`, etc.), or a newer ROCm SDK, follow these steps using the modified HIP sources in this directory (`hip_src/`).

## What Is Modified vs Upstream `comfy-kitchen`

The 8 files in `hip_src/` are overlays on top of `comfy-kitchen`'s `src/comfy_kitchen/backends/hip/` directory (base: `comfy-kitchen 0.2.42`):

| File | Purpose |
|---|---|
| `CMakeLists.txt` | Adds `spark_block_tail.hip`, `spark_reblock.hip`, `spark_reweight.hip` to the HIP target |
| `dlpack_bindings.cpp` | Exposes `spark_stage1`, `spark_stage2`, `spark_producer_chunk`, `spark_chunked_stage2` |
| `sage_attention/sol_attn_producer.hip` | Adds fused `spark_producer_chunk` (RMSNorm + RoPE + INT8 quant + V^T + weighted summaries) |
| `sage_attention/sol_attn.hip` | Adds `spark_stage1`, `spark_stage2`, and `spark_chunked_stage2` host launchers |
| `sage_attention/sol_attn_exact.hip` | Adds query-row weighted tail accumulation mode for Spark |
| `sage_attention/spark_block_tail.hip` | Block-centroid tail accumulation kernel |
| `sage_attention/spark_reweight.hip` | Weighted block summary (`rki` / `rksb` / `rv`) kernels (both bf16 and INT8-workspace paths) |
| `sage_attention/spark_reblock.hip` | Landmark reblock helper kernel |

## Build Steps

1. Clone upstream `comfy-kitchen` at `v0.2.42`:
   ```bash
   git clone https://github.com/Comfy-Org/comfy-kitchen.git
   cd comfy-kitchen
   git checkout v0.2.42
   ```
2. Copy the files from `hip_src/` into `src/comfy_kitchen/backends/hip/` (preserving `sage_attention/`):
   ```bash
   cp -r /path/to/ComfyUI-SparkH3-ROCm/hip_src/* src/comfy_kitchen/backends/hip/
   ```
3. Configure and build the HIP extension with CMake + Ninja targeting your GPU architecture (example for `gfx1201` on Windows with ROCm SDK):
   ```bash
   cmake -S src/comfy_kitchen/backends/hip -B build_hip -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DCOMFY_HIP_ARCHS=gfx1201 \
     -DCMAKE_HIP_COMPILER_ROCM_ROOT="/path/to/rocm" \
     -DPython_EXECUTABLE="$(which python)"
   cmake --build build_hip --parallel
   ```
4. Copy the resulting `_C.abi3.pyd` (Windows) or `_C.abi3.so` (Linux) into `ComfyUI-SparkH3-ROCm/hip/`.
   - Note: `spark_hip.py` prefers `hip/_C*.pyd` (and `.so` on Linux) inside the plugin directory without touching `.venv/Lib/site-packages/comfy_kitchen`.
