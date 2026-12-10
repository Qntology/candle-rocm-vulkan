# candle-rocm-vulkan

AMD ROCm/HIP and Vulkan GPU backends for the [candle](https://github.com/huggingface/candle) ML
framework, built on **candle 0.11.0**, with accelerated CUDA, Metal and CPU paths.

The patched `candle-core` and `candle-nn` crates are drop-in replacements for the crates.io 0.11.0
releases and keep the same version number. Through `[patch.crates-io]`, `candle-transformers` and
the rest of the candle ecosystem work unchanged, and one patch serves the CPU, CUDA, ROCm, Vulkan, Metal and
OpenCL backends.

| backend | feature | GPUs | notes |
| --- | --- | --- | --- |
| ROCm / HIP | `rocm` | AMD (RDNA2/3, CDNA, ...) | HIP kernels plus rocBLAS; needs the ROCm or HIP SDK |
| Vulkan | `vulkan` | Any Vulkan 1.1+ GPU: AMD, NVIDIA, Intel, integrated | No SDK needed; loads the system Vulkan loader at run time |
| OpenCL | `opencl` | Intel Arc / iGPU through the OpenCL ICD | Experimental |
| CUDA | `cuda` (`cudnn`, `nccl`) | NVIDIA | The candle CUDA backend (crates.io `candle-kernels` 0.11, `cudarc` 0.19) plus the fork's NVRTC-compiled fused kernels: attention, TurboQuant, Gated DeltaNet, decoder ops, `lm_head` argmax, W8A16 / NVFP / Bonsai quantized matmuls, vision and NMS ops (see [CUDA backend notes](#cuda-backend-notes)). CI only type-checks it (no GPU runner) |
| Metal | `metal` | Apple GPUs | The candle Metal backend (`candle-metal-kernels`) plus FlashAttention through the fused `scaled_dot_product_attention` kernels, a native Gated DeltaNet scan and exact Q8_0 forward. MoltenVK also works through the `vulkan` feature. Run on the virtual GPU of the GitHub `macos-15` runner (see [Metal and macOS](#metal-and-macos)) |
| CPU | default features | any | candle's SIMD kernels, plus multi-threaded CPU implementations of the fused attention and TurboQuant and the CPU oracles that the tests compare every fused kernel with |

On CUDA, ROCm and Vulkan the fork also provides fused attention with FlashAttention v1 / v2 / v3
tiers and TurboQuant / NVFP4 / MXFP4 / MXFP8 / FP8 KV-cache compression, selected per GPU and
switchable feature by feature (see [Fused attention and TurboQuant](#fused-attention-and-turboquant-flash-attn--turbo-quant-features)).
FlashAttention also runs on Metal; TurboQuant has no Metal kernels.

Beyond attention the fork adds fused kernels for linear attention (Gated DeltaNet), decoder blocks, a
lossless `lm_head` argmax, vision-encoder ops, NVFP / Ternary Bonsai / W8A16 quantized weights and the
Stanza static NMS ops; they are described in the sections below. The commits that downstream projects
pin are listed under [Consumers and pins](#consumers-and-pins).

## Usage

```toml
[dependencies]
candle-core = "0.11.0"
candle-nn = "0.11.0"
candle-transformers = "0.11.0"
candle-rocm = { git = "https://github.com/Qntology/candle-rocm-vulkan.git", optional = true }

[features]
rocm = ["dep:candle-rocm", "candle-core/rocm", "candle-nn/rocm"]
vulkan = ["candle-core/vulkan", "candle-nn/vulkan"]
cuda = ["candle-core/cuda", "candle-nn/cuda"]
metal = ["candle-core/metal", "candle-nn/metal"]

[patch.crates-io]
candle-core = { git = "https://github.com/Qntology/candle-rocm-vulkan.git" }
candle-nn = { git = "https://github.com/Qntology/candle-rocm-vulkan.git" }
```

```rust
use candle_core::{Device, Tensor};

let dev = Device::new_rocm(0)?;      // or Device::new_vulkan(0)?, new_cuda(0)?, new_metal(0)?
let a = Tensor::randn(0f32, 1., (128, 64), &dev)?;
let b = Tensor::randn(0f32, 1., (64, 256), &dev)?;
let c = a.matmul(&b)?;
```

Cargo features of `candle-core` (`candle-nn` forwards `flash-attn`, `turbo-quant`, `cuda`, `cudnn`, `metal`, `rocm`,
`vulkan`, `mkl` and `accelerate`; `candle-flash-attn` forwards `flash-attn`, `cuda`, `cudnn`, `rocm` and `vulkan`):

| feature | default | meaning |
| --- | --- | --- |
| `flash-attn`, `turbo-quant` | on | fused attention and TurboQuant kernels (see [Switches](#switches)) |
| `rocm` | off | ROCm / HIP backend (`hip-runtime`, `hip-sys`) |
| `vulkan` | off | Vulkan backend (`ash`, `naga`) |
| `opencl` | off | OpenCL backend (experimental) |
| `cuda`, `cudnn`, `nccl` | off | CUDA backend, cuDNN, NCCL |
| `metal`, `metal-debug-labels` | off | Metal backend |
| `mkl`, `accelerate`, `ug` | off | as in candle |

## ROCm / HIP backend (`rocm` feature)

### Requirements

- An AMD GPU supported by ROCm or the HIP SDK, such as RDNA2 `gfx1030`, RDNA3 `gfx1100`-`gfx1103`, RDNA3.5
  `gfx1150`-`gfx1153`, RDNA4 `gfx1200`/`gfx1201`, or CDNA.
- A ROCm installation from either release stream ("track", see below):
  - `legacy`: ROCm 6.x - 7.2 on Linux (`/opt/rocm`), the AMD HIP SDK 6.x / 7.x on Windows (`HIP_PATH`).
  - `core`: the ROCm Core SDK 7.14 / 10.x built by TheRock (ROCm 10.1 ships HIP 7.16): native packages
    (`/opt/rocm/core-10.x`), tarballs, or the `rocm-sdk` Python wheels. On Windows it is currently distributed as
    tarballs and wheels: extract the tarball to `C:\Program Files\AMD\ROCm\10.1` (or anywhere and set
    `ROCM_PATH`).
- `hipcc` (or the SDK `clang++`) to compile the kernels at build time, plus `amdhip64` and `rocblas` to link.
- At run time, `rocblas` and its `rocblas/library` Tensile files must be next to the executable or on `PATH`.

### Two ROCm tracks

Both tracks ship HIP 7.x with the same `amdhip64_7` / `rocblas` ABI, so the FFI and the backend are shared and
one source tree builds against either. What differs is handled per track:

| | `legacy` (ROCm / HIP SDK 6.x - 7.2) | `core` (ROCm Core SDK 10.x) |
| --- | --- | --- |
| install layout | `bin/clang++`, `llvm/bin` | `lib/llvm/bin`, `core-10.x` folders, `rocm-sdk path --root` |
| compiler | classic offload driver | LLVM 24, new offload driver by default (output still a HIP fat binary, checked at build time) |
| default targets (no GPU detected) | `gfx1030,gfx1100,gfx1101,gfx1102` | every Radeon / Ryzen target of ROCm 10.1 |
| GPUs | everything the installed release supports | `gfx908`, `gfx90a`, `gfx942`, `gfx950`, `gfx1030`, `gfx110[0-3]`, `gfx115[0-3]`, `gfx120[01]` |

`hip-sys` picks the installation once and `candle-core` compiles its kernels with the same one: `ROCM_PATH` /
`HIP_PATH` win, otherwise `CANDLE_ROCM_TRACK=auto` (default) takes the newest `core` installation when every
detected GPU is supported by it and the newest `legacy` one otherwise; `CANDLE_ROCM_TRACK=legacy|core` forces a
track.

At run time the device reads its `gfx` target. When the rocBLAS of the loaded ROCm has no kernels for it (rocBLAS
would abort the process on the first GEMM), matmuls switch to the HIP GEMM kernel of `kernels/gemm.hip`; so do
F32/F64 GEMMs for which rocBLAS returns `not implemented` / `arch mismatch`. A GPU that the embedded kernels were
not compiled for is reported with the `HIP_ARCH` to rebuild with.

### Build configuration

| variable | meaning |
| --- | --- |
| `ROCM_PATH` / `HIP_PATH` | ROCm or HIP SDK root (auto-detected otherwise) |
| `CANDLE_ROCM_TRACK` | `auto` (default), `legacy` or `core`: which installation to use when `ROCM_PATH` is not set |
| `HIP_ARCH` or `CANDLE_ROCM_ARCHS` | GPU targets, e.g. `gfx1100` or `gfx1030,gfx1100`, or `all` (every ROCm 10.1 target, for redistributable builds). Auto-detected with `amdgpu-arch`/`hipInfo`; the defaults depend on the track (see above). Targets of the built-in lists that the compiler does not know are skipped |
| `HIPCC` | explicit compiler path |
| `CANDLE_ROCM_HIPCC_FLAGS` | extra compiler flags |
| `CANDLE_ROCM_LIB_DIR` | extra library search path for `amdhip64` / `rocblas` |
| `CANDLE_ROCM_SKIP_KERNEL_BUILD=1` | type-check only; no kernels are embedded |

### Run-time configuration

| variable | default | meaning |
| --- | --- | --- |
| `CANDLE_ROCM_ASYNC_ALLOC` | `1` | use the stream-ordered allocator (`hipMallocAsync`) |
| `CANDLE_ROCM_POOL_KEEP_MB` (or the shared `CANDLE_GPU_POOL_KEEP_MB`) | `256` | release threshold of the stream-ordered pool: the memory it keeps at synchronization points; `max` never releases |
| `CANDLE_ROCM_POOL_RELEASE_ZERO` | `0` | `1` sets the pool release threshold to 0 so freed memory goes back to the driver at sync points (the earlier policy) |
| `CANDLE_ROCM_TRIM_ON_SYNC` | `0` | `1` trims the memory pool on `Device::synchronize` (the earlier policy; by default the pool is kept so that VRAM is not re-mapped on every sync) |
| `CANDLE_ROCM_ALLOC_CACHE_MB` | VRAM / 16, clamped to 64-512 MiB | most bytes of freed buffers that the buffer cache of the stream-ordered allocator keeps for reuse (`0` turns the cache off) |
| `CANDLE_ROCM_RESOURCE_CACHE_MB` | `0` | value for the HIP runtime's `GPU_RESOURCE_CACHE_SIZE`, unless that variable is already set. The runtime default caches freed buffers as dedicated VRAM |
| `CANDLE_ROCM_GEMM` | `auto` | `rocblas`, `hip` (the tiled HIP kernel), or `auto`: rocBLAS unless it has no kernels for this GPU |
| `CANDLE_ROCM_QMM_CROSSOVER` | `192` | quantized matmuls with up to this many rows use the fused on-chip tile GEMM; more rows dequantize in tiles and use a GEMM (values `<= 8` are ignored) |
| `CANDLE_ROCM_DEQUANT_TILE_MB` (or `CANDLE_W8A16_DEQUANT_TILE_MB`) | 52,500,000 bytes | size in MiB of the transient dequantization tile of that path (it fits an `8960 x 1536` F16 projection in one pass) |

### Device utilities

```rust
candle_core::rocm::device_count()        // number of GPUs (0 when no driver)
candle_core::rocm::device_name(0)?       // e.g. "AMD Radeon RX 7900 XTX"
candle_core::rocm::mem_info(0)?          // (free, total) VRAM in bytes
candle_core::rocm::device_arch(0)?       // e.g. "gfx1100"
candle_core::rocm::hip_version()?        // e.g. 7.2.x (ROCm 7.2) or 7.16.0 (ROCm 10.1)
candle_core::rocm::runtime_info(0)?      // HIP version and track, GPU target, kernel targets, GEMM backend
let r = dev.as_rocm_device()?;
r.trim_memory_pool()?;                   // return the allocator pool to the driver
r.release_cached_resources()?;           // sync, trim, recreate the rocBLAS handle (its workspace)
r.gemm_backend() / r.set_gemm_backend(candle_core::rocm::GemmBackend::Hip)
r.alloc_pinned(bytes)? / r.copy_stream()?  // pinned host buffer, async copy stream (see below)
candle_core::rocm::cpu_fallback_count()  // ops that ran on the CPU and were copied back
candle_rocm::is_available() / device_count() / mem_info(0) / total_vram(0) / device_arch(0) / runtime_info(0)
```

### What runs on the GPU

- Unary, binary, comparison, affine, powf, elu, where, and casts, for all dtypes including `F8E4M3`.
- Reductions (sum, min, max, argmin, argmax), copies, cat, index_select, gather, scatter, and index_add.
- Matmul through rocBLAS, or the HIP GEMM kernel when rocBLAS cannot run on the GPU: f32, f64, and f16/bf16 with
  f32 accumulation.
- Quantized GGUF tensors (Q4_0 to Q8K): dequantize, matmul (`QMatMul`), and embedding.
- Convolutions and pooling: `conv1d`, `conv_transpose1d`, `conv2d` (im2col + GEMM, and a fused depthwise
  kernel), `conv_transpose2d`, `avg_pool2d`, and `max_pool2d`; upsampling: `upsample_nearest1d`,
  `upsample_nearest2d`, and `upsample_bilinear2d`; and arg-sort.
- In candle-nn: `softmax_last_dim`, `rms_norm`, `layer_norm` (two-pass centered variance, so rows with a
  large mean do not lose precision), `sigmoid`, `rope`, `rope_i`, and `rope_thd`.
- The fork's fused kernels: FlashAttention and TurboQuant, Gated DeltaNet, decoder ops, the `lm_head`
  argmax, vision ops, W8A16 / NVFP / Ternary Bonsai quantized matmuls, and the Stanza NMS ops (see the
  sections below).

Custom ops without a `rocm_fwd`, and the few dtype / layout combinations that the kernels do not cover, run
on the CPU and the result is copied back to the GPU; `candle_core::rocm::cpu_fallback_count()` counts
these round trips.

### Buffer cache, pinned host buffers and the copy stream

A `hipMallocAsync` / `hipFreeAsync` pair costs about 45 µs of host time on Windows HIP, so freed
stream-ordered buffers go to a per-device cache (`CANDLE_ROCM_ALLOC_CACHE_MB`) and are handed out again;
`trim_memory_pool` releases the cache first, and an allocation that runs out of memory releases it and
retries. The ROCm backend also reuses persistent named scratch buffers (split-KV, `lm_head`, dequantization
tiles) between calls.

RAM- or SSD-offloaded data (KV-cache blocks, layer weights) can be uploaded while the GPU computes.
`candle_core::rocm::offload` has the same API as `cuda_backend::offload`:

- `RocmDevice::alloc_pinned(bytes)` returns a `PinnedHostBuffer` (`hipHostMalloc`); it waits for its pending
  copies before the host reads it or it is freed.
- `RocmDevice::copy_stream()` returns the `CopyStream` of the device (one non-blocking HIP stream, created on
  first use) with `upload`, `download` and `synchronize`. Each copy returns a `CopyEvent`
  (`wait_on_compute`, `synchronize`, `is_complete`).
- `AsyncPrefetchSlot` is a staging slot for prefetching into a device buffer. Transfers below 4 MiB
  (`ASYNC_DMA_MIN_BYTES`) bypass the pinned staging and copy directly.

Every kernel, rocBLAS call, allocation and free runs on the legacy NULL stream of the device (the compute
stream). A copy first waits for the work queued there, and the returned event orders later compute after the
copy. `candle_nn::kv_offload` (`OffloadedTurboKvEngine`, `PinnedKvSlab`) uses this on ROCm and CUDA to
transfer compressed KV-cache slabs of layer `L + 1` while layer `L` runs.

## Vulkan backend (`vulkan` feature)

```rust
let dev = Device::new_vulkan(0)?;                      // ordinal 0 always returns the same logical device
candle_core::vulkan_backend::device_count()?;          // usable Vulkan devices, best first
let v = dev.as_vulkan_device()?;
v.name(); v.device_type(); v.mem_info()?;              // (free, total) bytes
v.allocated_bytes(); v.pooled_bytes();
v.trim_memory_pool()?;                                 // release the buffer reuse pool
```

- **No SDK is needed to build.** The loader (`vulkan-1.dll` / `libvulkan.so.1`) is opened at run time
  through `ash`. Kernels are GLSL compiled with `naga` the first time they are used; the SPIR-V and a
  `VkPipelineCache` are cached on disk (`CANDLE_CACHE_DIR/vulkan`, else `%LOCALAPPDATA%\candle\vulkan` /
  `$XDG_CACHE_HOME/candle/vulkan` / `~/.cache/candle/vulkan`; `CANDLE_VULKAN_SHADER_CACHE=0` turns it off).
- **macOS.** MoltenVK is found through the portability enumeration (`VK_KHR_portability_enumeration`, on by
  default on Apple platforms, `CANDLE_VULKAN_PORTABILITY=1` opts in elsewhere) with `portability_subset`
  enabled, and `libvulkan.dylib` is searched in `$VULKAN_SDK/lib`, `/opt/homebrew/lib` and `/usr/local/lib`.
- **Device selection.** Discrete GPUs come first, ordered by VRAM, then integrated GPUs, then the rest.
  CPU implementations such as lavapipe are skipped unless `CANDLE_VULKAN_ALLOW_CPU=1` is set.
- **Queue.** A compute-only (async compute) queue is used when the device has one, because it was
  measured to be faster. Otherwise, or with `CANDLE_VULKAN_QUEUE=graphics`, the graphics (3D) queue is used.
- **Quantized weights on the GPU.** Q8_0, Q4_0, Q4_K, Q5_K and Q6_K GGUF weights are uploaded once to
  device-local memory (VRAM). `QMatMul` runs GEMV (decode) and GEMM (prefill) compute kernels on them
  (also for MoE experts), so the weights are not read from system memory on every token. A
  VRAM-resident quantized weight is an exact weight-only matmul (`QTensor::forward_exact` does not
  quantize the activations). Other quantization types use the CPU k-quant kernels on the mapped blocks.
  Planar NVFP4 / NVFP8 and Ternary Bonsai weights have their own shaders (see
  [Quantized weights](#quantized-weights-nvfp-ternary-bonsai-w8a16-gptq-encoders)).
- **Dense matmul.** Dense f32/f16 weights that are reused get a device-local mirror. Large
  activation-by-activation matmuls also run on the GPU.
- **Everything else** lives in host-visible memory: cached system memory, or unified memory on APUs.
  f32 unary/affine/binary ops, reductions, and the candle-nn softmax / rms-norm / layer-norm / sigmoid / rope
  run as GPU kernels where it pays off. Other ops and dtypes run the CPU implementation directly on
  the mapped memory.
- **Memory budget.** Each upload is checked against the heap budget minus a reserve (at most 1/4 of
  the heap). Weights that do not fit stay in host memory and use the CPU path, so nothing spills into
  shared memory.
- **Batched submission.** Work is recorded into batched command buffers and submitted lazily, for example
  on a host read or when a FLOP budget is reached (`CANDLE_VULKAN_BATCH_FLOPS`, `2^35` on discrete GPUs
  and `2^34` on integrated ones, to stay below the driver watchdog limits). An error of a batch is
  surfaced on the next host read.
- **Fused kernels.** Besides the matmuls: FlashAttention and TurboQuant (GLSL ports of the HIP / CUDA
  kernels), the Gated DeltaNet scan, the fused decoder ops, the `lm_head` argmax, and the NMS ops. The
  quantized-weight and GDN shaders are not used on CPU-type devices such as lavapipe unless
  `CANDLE_VULKAN_TEST_FORCE_FUSED=1` is set (the tests do).

### Fixed (batch-invariant) execution mode

In the default mode the backend picks GPU kernels or the CPU path per op from the device type, the size of
the op and how often a weight was used, so the same row can come out with different bits depending on how
many rows its call has and on earlier calls. `shaders::scoped_exec_mode` sets a thread-local mode until the
guard is dropped:

```rust
use candle_core::vulkan_backend::shaders::{scoped_exec_mode, ExecMode};
let _guard = scoped_exec_mode(ExecMode::Gpu);   // Auto (default) | Host | Gpu
```

- `ExecMode::Host`: every op runs on the CPU path; results equal the CPU backend bit for bit.
- `ExecMode::Gpu`: dense (weight) matmuls always run the GPU GEMM kernel (the weight is mirrored to VRAM on
  first use, no GEMV, no size thresholds) and a GPU failure is returned as an error instead of falling back;
  everything else runs on the CPU path. On devices with host-shared memory (integrated / unified GPUs such
  as Apple Silicon under MoltenVK, lavapipe), weight matmuls with at most `CANDLE_VULKAN_HOST_SMALL_M`
  rows (default 32) run on the host for the weight shapes where the host result is bit-identical to the GPU
  kernel, which avoids one GPU round trip per call.
- `ExecMode::Auto`: the default, unchanged.

The test `fixed_exec_modes_are_batch_invariant` checks that rows of calls with 1..299 rows equal the same
rows of a 300-row call bit for bit in both fixed modes.

| variable | default | meaning |
| --- | --- | --- |
| `CANDLE_VULKAN_DEVICE` | – | pick the device whose name contains this substring (case-insensitive) |
| `CANDLE_VULKAN_ALLOW_CPU` | `0` | allow CPU Vulkan implementations (lavapipe, SwiftShader) |
| `CANDLE_VULKAN_QUEUE` | compute | `graphics` / `3d` / `universal` forces the graphics queue |
| `CANDLE_VULKAN_GPU_WEIGHTS` | `1` | keep quantized weights (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K) in VRAM and run their GEMV/GEMM kernels |
| `CANDLE_VULKAN_DENSE_MIRROR` | `1` | mirror reused dense weights into VRAM |
| `CANDLE_VULKAN_MIRROR_AFTER` | `2` | number of uses before a dense weight is mirrored |
| `CANDLE_VULKAN_ACT_MATMUL` | `1` | run large activation-by-activation matmuls on the GPU |
| `CANDLE_VULKAN_ACT_MIN_MFLOP` | `256` | minimum size (MFLOP) for the above |
| `CANDLE_VULKAN_SCRATCH_MB` | `128` | cap of the device-local activation scratch buffer on discrete GPUs (large inputs are processed in bands) |
| `CANDLE_VULKAN_VRAM_RESERVE_MB` | `512` | VRAM kept free for the driver, display, and other apps (capped at 1/4 of the heap) |
| `CANDLE_VULKAN_PRETEND_INTEGRATED` | `0` | treat a discrete GPU like an integrated one (for testing) |
| `CANDLE_VULKAN_SPIN_US` | `1000` | microseconds to poll a fence before blocking on it |
| `CANDLE_VULKAN_NATIVE` | auto | force the element-wise GPU kernels on or off |
| `CANDLE_VULKAN_NATIVE_MIN_ELEMS` / `_MIN_FLOPS` | `32768` / 4 MFLOP | size below which element-wise ops and dense matmuls stay on the CPU path |
| `CANDLE_VULKAN_MEMORY=device` | – | prefer device-local host-visible memory (resizable BAR) for tensors |
| `CANDLE_VULKAN_POOL_MB` | 1/8 of heap, max 1 GiB | size of the buffer reuse pool (`0` disables it) |
| `CANDLE_VULKAN_SLAB` | auto | `1`/`0` always or never sub-allocate buffers up to 16 MiB from shared 64 MiB slabs |
| `CANDLE_VULKAN_DEBUG` | `0` | print why a kernel fell back to the CPU path |
| `CANDLE_VULKAN_HOST_SMALL_M` | `32` | in `ExecMode::Gpu` on host-shared-memory devices: weight matmuls with at most this many rows run on the host when bit-identical to the GPU kernel (`0` = off) |
| `CANDLE_VULKAN_BATCH_FLOPS` | `2^35` discrete, `2^34` otherwise | FLOPs recorded into one submission before it is flushed |
| `CANDLE_VULKAN_SYNC_SUBMIT` | `0` | submit and wait after every op instead of batching |
| `CANDLE_VULKAN_SHADER_CACHE` | `1` | on-disk cache of compiled SPIR-V and the pipeline cache (`0` turns it off) |
| `CANDLE_CACHE_DIR` | – | cache root of the Vulkan shader cache (`vulkan/`) and the CUDA NVRTC cache (`nvrtc/`) |
| `CANDLE_VULKAN_PORTABILITY` | `1` on macOS / iOS, else `0` | enumerate portability drivers (MoltenVK) |
| `CANDLE_VULKAN_ALLOW_DZN` | `0` | Windows: keep the Mesa Dozen driver (Vulkan on top of D3D12); it is hidden from the loader unless `VK_LOADER_DRIVERS_DISABLE` is already set or `CANDLE_VULKAN_ALLOW_CPU` / this variable is truthy |
| `CANDLE_VULKAN_TEST_FORCE_FUSED` | `0` | run the fused shaders (GpuQuant, GDN, ...) on CPU-type devices such as lavapipe (CI) |

## Fused attention and TurboQuant (`flash-attn` / `turbo-quant` features)

Two accelerator paths shared by the CUDA, ROCm and Vulkan backends (and the CPU; FlashAttention also runs
on Metal):

- **FlashAttention**: fused `softmax(Q Kᵀ · scale + bias) V` with the FlashAttention v1 / v2 / v3
  algorithm tiers, selected per GPU architecture. GQA / MQA, causal and sliding-window masks
  (bottom-right aligned like Dao-AILab FlashAttention), ALiBi, soft-capping, varlen and paged KV,
  split-KV (flash-decoding) for decoding, FP8 (e4m3) K/V with descale factors.
- **TurboQuant**: vector quantization of KV caches (or any rows) after a random rotation, with
  TurboQuant codebooks ([Zandieh et al. 2025](https://github.com/abdelstark/turboquant)) or the
  NVFP4 / MXFP4 / MXFP8 / FP8 formats, selected per GPU architecture, and attention computed
  directly on the compressed cache.

```rust
use candle_nn::flash_attn::{flash_attn, flash_attn_bhsd, FlashAttnConfig};
use candle_nn::turbo_quant::TurboKvCache;

// (batch, seq, heads, head_dim), as with candle-flash-attn
let out = flash_attn(&q, &k, &v, 1.0 / (head_dim as f32).sqrt(), /* causal */ true)?;
// (batch, heads, seq, head_dim), the layout of most candle models, without copies
let out = flash_attn_bhsd(&q, &k, &v, &FlashAttnConfig::new(scale).causal())?;

// compressed KV cache: formats, bits and rotation from the switches below / the GPU
let mut cache = TurboKvCache::new(head_dim, 1024, &device)?;
cache.append(&k, &v)?;                        // (batch, kv_heads, seq, head_dim)
let out = cache.attention(&q, &FlashAttnConfig::new(scale).causal())?;

println!("{}", candle_core::accel::describe(&device)); // what runs on this GPU
```

Paged KV caches are supported without concatenating the blocks: `flash_attn_blocks` takes `KvBlockRef`
blocks and `turbo_quant::attention_packed_blocks` takes packed blocks (one launch through a block table on
CUDA / ROCm, otherwise the valid rows are concatenated). `FlashAttnConfig::strict(true)` turns a fallback into
an error, and `candle_nn::flash_attn::last_fallback_reason()` tells why the last call fell back.
`TurboKvCache::with_capacity` reserves the cache up front.

`candle-flash-attn/` is a drop-in replacement of the crates.io `candle-flash-attn` 0.11 (same
functions and `FlashAttn` op) built on these kernels, for applications that already call it.

### Switches

Everything can be turned on and off at three levels: Cargo features (what is compiled), environment
variables (read on first use), and `candle_core::accel::update_config` / per call options (which win).

| Cargo feature (candle-core, candle-nn, candle-flash-attn) | default | effect when disabled |
| --- | --- | --- |
| `flash-attn` | on | the fused kernels are not built (`flash_attn.hip`, NVRTC sources, shaders); the attention APIs run the unfused `matmul` + `softmax` path |
| `turbo-quant` | on | the quantization kernels are not built (`turbo_quant.hip`, ...); the TurboQuant APIs run the CPU codec |

On ROCm `flash_attn.hip` adds about 10 s of hipcc time per GPU target to the build (set `HIP_ARCH`
to your GPU, or turn the feature off with `default-features = false` on `candle-core` /
`candle-nn`). On CUDA each attention kernel is compiled by NVRTC the first time it is used (the PTX is cached on disk,
see [CUDA backend notes](#cuda-backend-notes)).

| variable | default | meaning |
| --- | --- | --- |
| `CANDLE_FLASH_ATTN` | `on` | master switch of the fused attention; `off` runs the unfused path everywhere |
| `CANDLE_FLASH_ATTN_VERSION` | `auto` | `1`, `2`, `3` (also `fa2`, `v3`, ...): force a tier instead of the per-GPU choice |
| `CANDLE_FLASH_ATTN_SPLIT_KV` | `auto` | split-KV / flash-decoding: `auto`, `off`, or a fixed number of splits (max 64) |
| `CANDLE_FLASH_ATTN_FP8_KV` | `on` | kernels read F8E4M3 K/V directly; `off` casts them to the query dtype first |
| `CANDLE_FLASH_ATTN_HADAMARD` | `on` | Hadamard incoherent processing (rotate Q and K) in `flash_attn_fp8` |
| `CANDLE_FLASH_ATTN_GQA` | `on` | GQA-packed decode kernels: K/V are read once per KV head instead of once per query head (same results bit for bit) |
| `CANDLE_FLASH_ATTN_BACKENDS` | `all` | backends that may run fused kernels: `all`, `none`, or a list of `cuda`, `rocm`, `vulkan`, `cpu`, `metal`, e.g. `rocm,vulkan` |
| `CANDLE_FLASH_ATTN_DEBUG` | `0` | log the chosen path and fallbacks |
| `CANDLE_TURBO_QUANT` | `on` | master switch; `off` makes `TurboKvCache` a plain (uncompressed) cache |
| `CANDLE_TURBO_QUANT_FORMAT` / `_K_FORMAT` / `_V_FORMAT` | `auto` | `turbo[1-4]`, `prod[2-5]`, `nvfp4`, `mxfp4`, `mxfp8`, `fp8` (`nvfp8`); `auto` picks per GPU |
| `CANDLE_TURBO_QUANT_BITS` / `_K_BITS` / `_V_BITS` | `4` | width used by `auto` and by `turbo` / `prod` without a number |
| `CANDLE_TURBO_QUANT_ROTATION` | `auto` | `hadamard` (power-of-two dims), `dense` (Haar random, as the reference), `none`; `auto` = Hadamard when possible |
| `CANDLE_TURBO_QUANT_QJL` | `off` | 1-bit QJL residual sketch on TurboQuant keys (the `prod` variant, see below) |
| `CANDLE_TURBO_QUANT_FUSED` | `on` | attention directly on the compressed cache; `off` dequantizes and runs flash attention |
| `CANDLE_TURBO_QUANT_FP8_FAST` | `on` | specialised FP8 attention kernel (`tq_attn_fp8`), bit-identical to the generic kernel; `off` uses the generic one |
| `CANDLE_TURBO_QUANT_SEED` | `42` | seed of the rotation and QJL matrices |
| `CANDLE_TURBO_QUANT_BACKENDS` | `all` | backends that may run the quantization kernels |
| `CANDLE_TURBO_QUANT_DEBUG` | `0` | log the chosen formats and fallbacks |

```rust
use candle_core::accel::{self, FlashAttnVersion, QuantFormat, SplitKv};

accel::update_config(|c| {
    c.flash_attn.version = Some(FlashAttnVersion::V2);
    c.flash_attn.split_kv = SplitKv::Off;
    c.turbo_quant.key_format = Some(QuantFormat::Nvfp4);
    c.turbo_quant.value_format = Some(QuantFormat::TurboMse { bits: 3 });
});
// per call: FlashAttnConfig::new(scale).version(FlashAttnVersion::V1).split_kv(SplitKv::Fixed(4)).fused(false)
```

A fused call that cannot run (kernels not built for the GPU, an unsupported shape, an OpenCL device)
logs the reason once and falls back to the unfused path, so enabling the features never breaks a
model. On Metal, FlashAttention runs through the fused `scaled_dot_product_attention` kernels of
`candle-metal-kernels` (switch `metal` of `CANDLE_FLASH_ATTN_BACKENDS`); there are no TurboQuant kernels
on Metal.

### FlashAttention tiers

| tier | algorithm | picked for |
| --- | --- | --- |
| V1 | FlashAttention-1 class: one workgroup per query row, keys streamed through a small shared memory window with an online softmax | NVIDIA sm < 8.0, AMD gfx908 / RDNA1 / older, Vulkan devices with < 32 KiB shared memory |
| V2 | FlashAttention-2 class: Q tiles per workgroup, K/V tiles in shared memory, delayed rescaling, causal / window tile skipping | NVIDIA sm 8.x and 12.x, AMD gfx90a and RDNA2 / 3 / 3.5, Vulkan |
| V3 | FlashAttention-3 class: V2 with 64 KiB tiles, FP8 K/V with descale factors, Hadamard incoherent processing | NVIDIA sm 9.x - 11.x (Hopper, Blackwell DC), AMD gfx940-942 / gfx950 / RDNA4 |

Short queries (decoding, up to 4 tokens) use the row kernel of every tier with split-KV. The tier
choice follows Dao-AILab: FA2 needs Ampere+ (on ROCm, the CDNA2+ / RDNA3+ targets of its
composable-kernel backend), FA3 is the Hopper generation. The kernels are portable
reimplementations of these algorithms (shared memory tiles, no wgmma / TMA / MFMA / WMMA
intrinsics), one source for HIP and CUDA and a GLSL port for Vulkan; they compute in f32 with
f32, f16, bf16 queries and K/V in the query dtype or FP8.

### TurboQuant and microscaling formats

| format | per vector of 128 | element | scales |
| --- | --- | --- | --- |
| `turbo{b}` (MSE) | `b + 0.5` bits / value | Lloyd-Max codebook of the rotated coordinates, `b` = 1-4 | f32 norm |
| `prod{b}` | `b + 0.5` bits | codebook of `b - 1` bits + 1-bit QJL sketch of the residual (unbiased inner products) | norm, residual norm |
| `nvfp4` | 5 bits | E2M1 | E4M3 per 16 values + f32 per vector |
| `mxfp4` | 4.75 bits | E2M1 | E8M0 per 32 values (OCP MX) |
| `mxfp8` | 8.75 bits | E4M3 | E8M0 per 32 values (OCP MX) |
| `fp8` (`nvfp8`) | 8.5 bits | E4M3 | f32 per vector |

`auto` picks, for the 4-bit class, the GPU's native FP4 format (NVFP4 on NVIDIA Blackwell, MXFP4
on AMD MI350 / gfx950) and TurboQuant codebooks elsewhere; for the 8-bit class FP8 (Ada, Hopper,
MI300, RDNA4), MXFP8 (Blackwell, MI350) and FP8 elsewhere. All formats are decoded by the same
kernels on every GPU; the native choice keeps the data in the layout of the vendor block-scaled
GEMM libraries.

Attention error over a compressed cache (random Gaussian Q/K/V, 256 keys, head dim 128, relative
RMS error of the output, mean of 6 seeds; `cargo test -p candle-nn --lib turbo_quant::accuracy -- --ignored --nocapture`):

| keys / values | bits per value | error |
| --- | --- | --- |
| `fp8` / `fp8` | 8.5 | 0.036 |
| `nvfp4` / `nvfp4` (Hadamard) | 5 | 0.133 |
| `turbo4` / `turbo4` | 4.5 | 0.137 |
| `mxfp4` / `mxfp4` (Hadamard) | 4.75 | 0.162 |
| `prod4` / `turbo4` | 4.5 | 0.247 |
| `turbo3` / `turbo3` | 3.5 | 0.253 |

The QJL stage makes key inner products unbiased but adds variance, which the softmax amplifies:
at the same width the MSE codebook gives the lower attention error, so QJL is off by default
(`CANDLE_TURBO_QUANT_QJL=on` enables the reference's `prod` keys).

### Using it from an application (e.g. logis-center)

```toml
[dependencies]
candle-core = "0.11.0"
candle-nn = "0.11.0"
candle-flash-attn = { version = "0.11.0", optional = true }

[features]
cuda = ["candle-core/cuda", "candle-nn/cuda"]
rocm = ["candle-core/rocm", "candle-nn/rocm"]
vulkan = ["candle-core/vulkan", "candle-nn/vulkan"]
flash-attn = ["dep:candle-flash-attn"]   # works with cuda, rocm and vulkan

[patch.crates-io]
candle-core = { git = "https://github.com/Qntology/candle-rocm-vulkan.git" }
candle-nn = { git = "https://github.com/Qntology/candle-rocm-vulkan.git" }
candle-flash-attn = { git = "https://github.com/Qntology/candle-rocm-vulkan.git" }
```

Existing `candle_flash_attn::flash_attn(&q, &k, &v, scale, causal)` calls then run on CUDA, ROCm and
Vulkan. Pass `causal = true` only for causal masks; arbitrary additive masks are not a FlashAttention
input (use `flash_attn_windowed` / ALiBi, or keep the unfused path for them). KV caches already
stored as `F8E4M3` can be passed as `k` / `v` directly (FP8 K/V), and `TurboKvCache` replaces a
`Tensor::cat` cache with a compressed one.

### Verification

`cargo test -p candle-core --test accel_kernels_host` compiles the HIP / CUDA kernel sources as
C++ (every GPU lane a host thread, `__syncthreads` a barrier) and checks them against the Rust
reference; `--features vulkan --test vulkan_accel_tests` and `candle-nn --features vulkan --test
accel_vulkan` run the shaders (lavapipe works). The HIP and NVRTC sources are also compiled for
gfx90a / gfx942 / gfx1030 / gfx1100 / gfx1201 and sm_75 / sm_80 / sm_90 without spills. The other fused
kernels have the same host-emulation tests (`delta_rule_tests`, `decoder_ops_tests`, and the C++ drivers
in `candle-core/kernels/tests/`); see [Tests](#tests).

## Quantized weights: NVFP, Ternary Bonsai, W8A16, GPTQ encoders

`candle_core::quantized` has these weight-only formats next to the GGUF block formats. NVFP and Bonsai have
decode (`<= 8` rows) and prefill kernels for the CPU, CUDA (NVRTC), ROCm (hipcc) and Vulkan (GLSL); the HIP and
NVRTC kernels share one source (`kernels/w8a16_impl.h`, `kernels/bonsai_impl.h`).

| format | type | layout |
| --- | --- | --- |
| NVFP4 | `NvfpWeight` (`NvfpFormat::Nvfp4`) | planar `[qdata \| bscale \| rscale]` buffer: E2M1 codes, an OCP E4M3 scale per 16 values, an f32 scale per row |
| NVFP8 | `NvfpWeight` (`NvfpFormat::Nvfp8`) | OCP E4M3FN codes and an f32 scale per row |
| Ternary Bonsai | `BonsaiQ2Weight` | `Q2_0_G128`: 128 weights in {-1, 0, +1} as 2-bit codes (32 bytes) plus an f16 scale, 34 bytes per block (`BONSAI_BLOCK_BYTES`), with a signed block-128 Fast Walsh-Hadamard transform of the activations |

- **Loading and encoding.** `NvfpWeight::from_safetensors_parts` / `from_safetensors_tensors` read HuggingFace
  modelopt / compressed-tensors checkpoints. `encode_nvfp4_rows` and `encode_nvfp8_rows` quantize f32 rows;
  `encode_nvfp4_rows_gptq` and `encode_nvfp8_rows_gptq` are Hessian-aware (column-sequential GPTQ error
  compensation with a Cholesky factor of the damped block Hessian). `quantized::importance` is an
  importance-weighted GGML block encoder (Q8_0, Q6K, Q5K, Q4K, F32, F16, BF16, optionally with an imatrix).
- **W8A16: exact weight-only matmul.** `QTensor::forward_exact` (and `QTensor::dequantize_to`) multiply f32 /
  f16 / bf16 activations with Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K weights without quantizing the activations,
  and round the result once. On CUDA, up to 8 rows (`MV_MAX_ROWS`) run a mat-vec kernel that dequantizes in
  f32 (bit exact with the CPU `to_float`), up to 16 rows (`TILE16_MAX_ROWS`) a `tile16` kernel, and more
  rows dequantize in 32 MiB tiles and use cuBLAS with f32 accumulation and f32 split-k reductions. On ROCm
  the exact path is `qmv` for up to 8 rows, the on-chip tile GEMM up to `CANDLE_ROCM_QMM_CROSSOVER` rows, and
  dequantization tiles plus a GEMM above. The CPU, Metal and Vulkan devices dequantize and use a dense
  matmul (f32 for up to 8 rows); VRAM-resident Vulkan weights and F32 activations on Metal Q8_0 use their
  native quantized kernels.
- **Fused gate / up SwiGLU.** `QTensor::fused_gate_up_silu` (CUDA and ROCm, `rows <= 8`, one rounding on
  store) and its NVFP / Bonsai counterparts `NvfpWeight::fused_gate_up_silu` and
  `BonsaiQ2Weight::forward_pair_silu` compute `silu(x @ gate^T) * (x @ up^T)` in one kernel, without the
  intermediate buffers; other devices fall back to the two exact matmuls.
- **MoE and concatenation.** `QTensor::indexed_moe_forward` runs the experts selected by `ids`, and
  `QTensor::cat_rows` concatenates quantized weights along the rows.

| variable | default | meaning |
| --- | --- | --- |
| `CANDLE_W8A16_PREFILL_GEMM` | `exact` | CUDA f16 / bf16 prefill GEMM: `exact` (f32 compute and reductions, one rounding), `staged` (f32 tile buffer rounded by a kernel), `matmul` (the exact cuBLAS call of `Tensor::matmul`, for weights that fit one tile) |
| `CANDLE_W8A16_DEQUANT_TILE_MB` | `32` | size of the transient dequantization tile of the CUDA GEMM path (ROCm: see `CANDLE_ROCM_DEQUANT_TILE_MB`) |
| `CANDLE_W8A16_MV` | – | `<warps_per_row>x<rows_per_block>[x<unroll>]`: overrides the launch shape of the mat-vec kernel (benchmarking aid; invalid values are ignored) |
| `CANDLE_DEQUANTIZE_ALL` / `CANDLE_DEQUANTIZE_ALL_F16` | `0` | `QMatMul` dequantizes every quantized weight when it is built |

## Gated DeltaNet (fused linear attention)

`candle_core::delta_rule::fused_gated_delta_rule` runs one Gated DeltaNet mixer step (Qwen3.5 / Qwen3-Next /
Qwen4-Exp) after the input projections: the causal depthwise conv1d over the previous conv state and the new
tokens, SiLU, the q / k L2 normalization, the gates `beta = sigmoid(b)` and `g = neg_a * softplus(a +
dt_bias)`, and the sequential gated delta-rule scan with the recurrent state kept on chip.
`fused_gdn_supported(&device)` says whether a device has a fused path; callers keep their tensor-op path
otherwise.

| device | fused path |
| --- | --- |
| CUDA, ROCm | one kernel launch (`kernels/delta_rule_impl.h`: NVRTC / hipcc); the scan tile is chosen from `dk` / `dv`, `CANDLE_GDN_TILE` selects one of the instantiated tiles |
| Vulkan, host-shared memory (integrated / unified GPUs, Apple Silicon under MoltenVK, lavapipe) | the CPU kernel runs on the device tensors, since the tensor path costs a GPU round trip per op there |
| Vulkan, discrete | two GLSL stages (conv + SiLU, scan), enabled per device after a one-time self-check against the CPU kernel |
| Metal | `gdn_conv_f32` (conv, SiLU, new conv state) and `gdn_scan_f32` (scan), precise math (no fast math), two dispatches per step; enabled per device after a self-check against the CPU kernel |
| CPU | rayon over (batch, value head); follows the transformers reference and is the test oracle |

`GdnSpeculativeRing` is also in `candle_core::delta_rule`. Tests: `cargo test -p candle-core --test
delta_rule_tests` (the GPU cases also run on Metal and Vulkan devices that report support).

## Fused decoder ops, lossless `lm_head` and vision ops

- **Decoder ops** (`candle_core::decoder_ops`): `residual_rmsnorm`, `residual_rmsnorm_inplace`,
  `rmsnorm_fused`, `silu_mul` and `rope_kv_write` for f32 / f16 / bf16: fused kernels on CUDA (NVRTC) and
  ROCm (HIP), GLSL shaders on Vulkan (`vulkan_backend/decoder_ops.rs`), and exact f32 reference
  implementations elsewhere.
- **Lossless `lm_head` argmax** (`candle_core::lm_head`, `candle_nn::trimmed_head`): `fused_linear_argmax_cs`
  (Mode A: tile matmul with an in-register argmax, no `[M, V]` logits buffer), `fused_quant_argmax_cs`,
  `logits_argmax_cs` (Mode B: argmax over `[M, V_core]` sub-logits remapped to full-vocabulary ids), and the
  top-2 variants `fused_bank_top2_cs` / `logits_bank_top2_cs`. A Mean-Centered Cauchy-Schwarz guard
  (`CsGuardParams`) bounds the pruned part of the vocabulary, so the result equals the argmax of the full
  logits. `GuardedLmHead`, `GuardedQuantLmHead` and `GuardedSamplerHead` wrap this for greedy decoding and
  sampling. Kernels: `lm_head_argmax_impl.h`; CUDA, ROCm and Vulkan, with a CPU oracle.
- **Vision ops** (`candle_core::vis_ops`, CUDA / ROCm / CPU): `vis_u8_resize_norm_patchify`,
  `fused_res_layernorm_ls`, `fused_bias_gelu`, `fused_vis_qkv_2d_rope`, `fused_spatial_merge_norm`,
  `scatter_vision_into_embeds`, `patch_add_interp_pos2d_inplace`. `candle_nn::vision_decode` has
  `VisMicroPageIndex`, `HeteroMultimodalKvCache`, `WindowedZeroRetention`, `DeltaRope` and `VisOcrNgramDraft`.
- **LayerNorm precision.** The CPU, ROCm and Vulkan layer norms and the fused layer-norm kernels of
  `decoder_ops_impl.h` use a two-pass centered variance, which removes the cancellation error of rows with a
  large mean (`BUG(LN-1)`).

Tests: `decoder_ops_tests` (candle-core), `lm_head_argmax_tests` (candle-nn).

## Stanza static NMS kernels (`nlp_nms`)

`candle_core::nlp_nms` dispatches the kernels of the Stanza synthetic-distillation NMS head:
`bidir_dwconv1d_norm` (bidirectional multi-scale depthwise conv1d with `k = 3`, dilations 1 / 2 / 4, gate,
SiLU, residual and an f32 RMSNorm, `D <= 1024`), `q8_sif_segpool` (CSR pooling straight from `Q8_0` blocks
with the SIF weighting, stem gate and OOV hash residual) and `hidden_segpool_gate` (CSR pooling of frozen
backbone states). Standalone batches smaller than `CANDLE_NLP_NMS_MIN_GPU_BATCH` (default `4`) skip the
GPU launch on discrete GPUs and run on the host.
`candle_nn::nlp_nms` builds on them: `PackedSyntaxHead` (one packed 832-channel Q8_0 / bf16 projection and the
arc / `deprel` scoring) and `StaticNmsEncoder`. Kernels: `nlp_nms_ops_impl.h` for CUDA and ROCm,
GLSL for Vulkan, CPU oracles. Tests: `cargo test -p candle-nn --test nlp_nms_tests`.

## ROCm kernels for FlashMask-3 and Wan2.1

These are `RocmStorage` methods (HIP kernels in `flash_attn_impl.h` and `decoder_ops_impl.h`) with CPU f32
references in `candle_core::accel`:

- `flash_attn_flashmask_fwd` / `flash_attn_flashmask_bwd`: FlashMask-3 attention with the four start / end
  mask vectors (`lts`, `lte`, `uts`, `ute`) and tile bounds for tile skipping, an optional `kv_log_mass`
  prior, and the log-sum-exp exported by the forward pass and reused by the backward pass. Contiguous
  `[B, L, H, D]` layout, `D <= 128`, f32 / f16 / bf16. References: `reference_flashmask_attention` and
  `reference_flashmask_attention_bwd`.
- `wan_rmsnorm_rope3d_fwd` / `wan_rmsnorm_rope3d_bwd`: Wan2.1 whole-dimension `WanRMSNorm(D)` fused with the
  interleaved 3D RoPE. The norm covers the full hidden dimension, not each head. References:
  `cpu_wan_rmsnorm_rope3d_fwd_f32` / `cpu_wan_rmsnorm_rope3d_bwd_f32`.
- The `52.5 MB / 192 rows` quantized matmul tiling is described in the ROCm run-time table
  (`CANDLE_ROCM_QMM_CROSSOVER`, `CANDLE_ROCM_DEQUANT_TILE_MB`).

## CUDA backend notes

The CUDA backend is candle's (`cudarc`, `candle-kernels` from crates.io); the fork adds:

- **NVRTC kernels.** Fused attention, TurboQuant, Gated DeltaNet, decoder ops, `lm_head`, vision, NMS and
  W8A16 / NVFP / Bonsai kernels are compiled by NVRTC at first use for the GPU's compute capability.
  The PTX is cached on disk, keyed by the architecture, the NVRTC version and a hash of the source; a
  stale or corrupt entry is replaced. Function handles of the internal NVRTC kernels are cached per device,
  so launches do not allocate.
- **FP8 on every GPU.** `cuda_backend/fp8_cast.rs` is a bit-exact software OCP E4M3FN cast for GPUs below
  `sm_89`, so FP8 K/V and `flash_attn_fp8` work without CPU round trips on Ampere / Turing.
- **API.** `CudaDevice::compute_capability()` (cached at device creation) and
  `Device::cuda_compute_capability()` return `(major, minor)`; `CudaPoolStats` reports the memory pool (`idle()`);
  `cuda_backend::offload` has the pinned host buffers and the copy stream that
  [the ROCm backend mirrors](#buffer-cache-pinned-host-buffers-and-the-copy-stream).

| variable | default | meaning |
| --- | --- | --- |
| `CANDLE_NVRTC_CACHE` | on | `0` / `false` / `off` disables the on-disk PTX cache |
| `CANDLE_NVRTC_CACHE_DIR` | – | cache directory; otherwise `CANDLE_CACHE_DIR/nvrtc`, `%LOCALAPPDATA%\candle\nvrtc`, `$XDG_CACHE_HOME/candle/nvrtc` or `~/.cache/candle/nvrtc` |
| `CANDLE_CUDA_POOL_KEEP_MB` (or the shared `CANDLE_GPU_POOL_KEEP_MB`) | `256` | release threshold of the memory pool; `max` never releases on synchronization |
| `CANDLE_CUDA_CHECK_LAUNCH` | `0` | check the launches of the statically compiled (cudart) kernels |
| `CANDLE_CUDA_EVENT_TRACKING` | `0` | `1` keeps cudarc's event tracking on (it is switched off for the devices of the single-stream mode) |

## Metal and macOS

- **Metal** (`metal` feature): candle's Metal backend with these additions: FlashAttention through the fused
  `scaled_dot_product_attention` kernels (GQA, bottom-right aligned causal mask; switch `metal` of
  `CANDLE_FLASH_ATTN_BACKENDS`), the native Gated DeltaNet kernels, F32 activations of `QTensor::forward_exact`
  on Q8_0 weights through the native quantized kernels, `Device::mem_info` from the recommended working set,
  and empty tensors created from host data. TurboQuant has no Metal kernels.
- **MoltenVK** (`vulkan` feature): see the macOS notes of the [Vulkan backend](#vulkan-backend-vulkan-feature).
- Precision: candle's Metal kernels are built with fast math, so custom kernels that need exact `exp` / `log`
  (the Gated DeltaNet scan) are built without it.
- Verification: only the virtual GPU of the GitHub `macos-15` runner (an "Apple M1 (Virtual)" with a Metal
  "Apple Paravirtual device" and MoltenVK) was used, so timings there are not representative of real Apple
  GPUs. The environment, pitfalls, per-run results and the numerical findings are recorded in
  [docs/mac-verify.md](docs/mac-verify.md) (in Korean). The `cross-verify` workflow runs the `mac-cpu`,
  `mac-metal` and `mac-vulkan` jobs (see [Tests](#tests)).

## Layout

```
candle-rocm-vulkan/
├── candle-core/      # candle-core 0.11.0
│   ├── src/accel/            # switches, per-GPU dispatch, formats, TurboQuant math, CPU reference,
│   │                         # launch planning and NVRTC source synthesis of the fused kernels
│   ├── kernels/flash_attn_impl.h, turbo_quant_impl.h  # fused kernels (HIP + NVRTC CUDA source)
│   ├── kernels/delta_rule_impl.h, decoder_ops_impl.h, lm_head_argmax_impl.h, vis_ops_impl.h,
│   │   nlp_nms_ops_impl.h, w8a16_impl.h, bonsai_impl.h  # the other shared HIP + NVRTC kernel sources
│   ├── kernels/*.hip         # HIP entry points and the basic kernels (built by build.rs)
│   ├── kernels/tests/        # C++ drivers that run the kernel sources on the host
│   ├── src/rocm_backend/     # ROCm/HIP backend (kernels in kernels/*.hip, built by build.rs; offload.rs)
│   ├── src/cuda_backend/     # CUDA backend (NVRTC fused kernels, fp8_cast.rs, offload.rs)
│   ├── src/metal_backend/    # Metal backend (+ src/delta_rule/metal_gdn.rs)
│   ├── src/vulkan_backend/   # Vulkan backend (mod.rs, shaders.rs, qgpu.rs = quantized / VRAM weights,
│   │                         #   accel, delta_rule, decoder_ops, lm_head, nlp_nms, nvfp, bonsai)
│   ├── src/opencl_backend/   # OpenCL backend
│   ├── src/quantized/        # GGUF formats + nvfp.rs, bonsai.rs, w8a16.rs, importance.rs, per-backend storage
│   ├── src/delta_rule.rs, decoder_ops.rs, lm_head.rs, vis_ops.rs, nlp_nms.rs  # fused-op dispatch
│   └── tests/  benches/  examples/                    # see Tests
├── candle-nn/        # candle-nn 0.11.0 + rocm_fwd / vulkan_fwd for the fused ops,
│                     # flash_attn.rs (fused attention), turbo_quant.rs (quantizer, KV cache),
│                     # kv_offload.rs, trimmed_head.rs (lm_head guard), nlp_nms.rs, vision_decode.rs,
│                     # attention/ (CPU flash attention, varlen)
├── candle-flash-attn/ # drop-in replacement of the crates.io candle-flash-attn 0.11
├── candle-backend/   # convenience crate `candle-rocm` (device helpers)
├── hip-runtime/      # safe wrappers for the HIP runtime, rocBLAS, hipRAND
├── hip-sys/          # raw FFI bindings
├── kernels/          # runtime-compiled kernels used by hip-runtime's RNG and tests
├── poc/              # original HIP / rocBLAS proof-of-concept sources
├── docs/             # mac-verify.md (Metal / MoltenVK verification record)
├── .github/          # workflows/cross-verify.yml and scripts/ (CI)
├── licenses/         # third-party license texts
├── LICENSE           # Apache License 2.0
└── NOTICE            # attributions
```

## Tests

```
cargo test -p candle-core --features rocm   --test rocm_tests
cargo test -p candle-nn   --features rocm   --test rocm_ops
cargo test -p candle-core --features vulkan --test vulkan_tests
cargo test -p candle-nn   --features vulkan --test vulkan_ops
cargo test -p candle-core --test accel_kernels_host            # fused kernels, host emulation
cargo test -p candle-core --features vulkan --test vulkan_accel_tests
cargo test -p candle-nn   --features vulkan --test accel_vulkan
cargo test -p candle-nn   --test accel_config                  # the on/off switches
cargo test -p candle-flash-attn
cargo test -p candle-core --test delta_rule_tests               # Gated DeltaNet (GPU cases on every device that supports it)
cargo test -p candle-core --test decoder_ops_tests              # fused decoder ops
cargo test -p candle-core --test matmul_m_invariance_tests      # a row's result does not depend on M or the thread count
cargo test -p candle-nn   --test lm_head_argmax_tests --test nlp_nms_tests
cargo test -p candle-core --features rocm   --test rocm_memory_tests --test rocm_conv_tests
cargo test -p candle-nn   --features rocm   --test accel_rocm
cargo test -p candle-core --features cuda   --test cuda_memory_tests
cargo test -p candle-nn   --features cuda   --test accel_cuda
cargo run --release -p candle-core --features vulkan --example device_probe   # runs a small matmul on the device
```

Every op is compared with the CPU backend. Mesa lavapipe works for the Vulkan tests when it is
enabled with `CANDLE_VULKAN_ALLOW_CPU=1`. The CUDA and ROCm tests need the GPU; the host-emulation tests
(`accel_kernels_host` and the host-emulated kernel tests of `delta_rule_tests` and `decoder_ops_tests`)
compile the kernel sources as C++ and need only a C++ compiler (`CXX`: GCC / Clang, or MSVC `cl`).

Test files (`autotests = false`: each one has a `[[test]]` entry in its `Cargo.toml`):

| crate | files in `tests/` |
| --- | --- |
| candle-core | `accel_kernels_host`, `bilinear_tests`, `conv_tests`, `custom_op_tests`, `decoder_ops_tests`, `delta_rule_tests`, `display_tests`, `gguf_tests`, `grad_tests`, `indexing_tests`, `layout_tests`, `matmul_m_invariance_tests`, `matmul_tests`, `metal_concurrent_tests`, `pool_tests`, `pth_tests`, `quantized_tests`, `serialization_tests`, `tensor_tests`, `rocm_tests`, `vulkan_tests`; needing a feature: `cuda_memory_tests` (`cuda`), `rocm_memory_tests`, `rocm_conv_tests` (`rocm`), `vulkan_accel_tests` (`vulkan`) |
| candle-nn | `accel_config`, `batch_norm`, `cpu_flash_attn`, `group_norm`, `kv_cache`, `layer_norm`, `lm_head_argmax_tests`, `loss`, `nlp_nms_tests`, `one_hot`, `ops`, `optim`, `rnn`, `sdpa`, `varlen_flash_attention`; needing a feature: `rocm_ops`, `accel_rocm` (`rocm`), `vulkan_ops`, `accel_vulkan` (`vulkan`), `accel_cuda` (`cuda`) |
| candle-flash-attn | `api` |
| hip-runtime | `blas_test`, `device_test`, `kernel_test`, `memory_test`, `module_test`, `rng_test` |
| hip-sys | `hip_runtime_test`, `hiprand_test`, `rocblas_test` |

`benches/bench_main.rs` in candle-core and candle-nn (criterion; `cargo bench -p candle-core`) has the
op benchmarks, including the device variants of the fork.

### CI: `cross-verify`

`.github/workflows/cross-verify.yml` runs on every push (except changes to `*.md` and `docs/` only) and on
`workflow_dispatch`. A line `[targets: linux-cpu,mac-metal]` alone in the head commit message (or the
`targets` input) runs only those jobs, and `[skip ci]` skips the run. The toolchain is pinned in one place
(`RUST_VERSION` of the workflow, currently 1.99.0). GitHub-hosted runners have no GPU, so each job states
what it did not cover and a skipped test is reported as NOT RUN, not as a pass:

| jobs | what runs |
| --- | --- |
| `linux-cpu`, `windows-cpu`, `mac-cpu` | build and every non-ignored test of `candle-core`, `candle-nn` and `candle-flash-attn`, the thread-count invariance digest of the matmul, and the HIP / CUDA kernel sources on the host emulator (`accel_kernels_host`, `delta_rule_tests`; `accel_kernels_host` is left out on the Mac runner as too slow); `linux-cpu` also type-checks the feature sets no job builds, and the benches |
| `mac-metal`, `mac-vulkan` | the same tests on the virtual GPU of `macos-15` (Metal; Vulkan through MoltenVK), plus row-invariance reports on the device |
| `linux-vulkan` | the same tests on lavapipe (software Vulkan) |
| `windows-vulkan` | build and device probe only (no software Vulkan driver) |
| `linux-rocm` (ROCm 7.2.4, legacy track), `linux-rocm-core`, `windows-rocm` (ROCm Core SDK 10.1.0) | a real `hipcc` build of every kernel and test binaries linked against `amdhip64` and rocBLAS; nothing is executed |
| `linux-cuda`, `windows-cuda` (CUDA 13.2.0), `windows-cuda12` (12.6.2) | type check with the real `nvcc` kernel build plus one kernel compile per GPU-architecture branch (`.github/scripts/cuda-arch-sweep.py`); nothing is executed |

Running CUDA, ROCm or Windows-GPU tests needs a self-hosted runner with that GPU.

## Docs

| file | contents |
| --- | --- |
| [docs/mac-verify.md](docs/mac-verify.md) | record of the Mac verification: development environment, CI context, build pitfalls, numerical and timing findings, fork changes, and results of the GitHub macOS runs for CPU, Metal and MoltenVK (in Korean) |
| [candle-flash-attn/README.md](candle-flash-attn/README.md) | the drop-in `candle-flash-attn` crate |
| [candle-core/README.md](candle-core/README.md), [candle-nn/README.md](candle-nn/README.md) | crate readmes |
| [.github/workflows/cross-verify.yml](.github/workflows/cross-verify.yml), [.github/scripts/](.github/scripts/) | the CI workflow and its scripts |

## Consumers and pins

The fork is used through `[patch.crates-io]` (git `rev` pins) by logis-center, premium-discount,
louis-vision and raon-zena. At the time of this README (HEAD `b1aca5d13a68698f9861d80acae38c16b140eefd`):

| project | pinned rev |
| --- | --- |
| louis-vision, logis-center | `b1aca5d13a68698f9861d80acae38c16b140eefd` (HEAD) |
| premium-discount, raon-zena | `15275278fb45b73f38e32f9ea6c300cc45d64295` (2026-12-02), which predates the Stanza `nlp_nms` kernels, the bank top-2 `lm_head` ops and the Wan2.1 / FlashMask-3 / `52.5 MB / 192 rows` quantized kernels |

Pins change with each downstream update; check the `Cargo.toml` of the project for the current rev.

## License

Copyright 2026 Qntology

Licensed under the [Apache License, Version 2.0](LICENSE).

This project combines and modifies the following:

- [huggingface/candle](https://github.com/huggingface/candle), licensed MIT OR Apache-2.0 and used here under Apache-2.0
- the Vulkan/OpenCL backends of [rexlunae/candle-core](https://github.com/rexlunae/candle-core) and
  [rexlunae/candle-nn](https://github.com/rexlunae/candle-nn), licensed Apache-2.0
- [Nu11ified/candle-rocm](https://github.com/Nu11ified/candle-rocm), MIT, Copyright (c) 2026 Manas

Their notices are kept in [NOTICE](NOTICE) and [licenses/](licenses/).
