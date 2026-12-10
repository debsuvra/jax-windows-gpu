<div align="center">
  <img src="docs/assets/banner.jpg" alt="jax-windows-gpu — Native Windows CUDA Builds for JAX 0.12.1" width="100%">
</div>

<h1 align="center">jax-windows-gpu</h1>

> **Unofficial native Windows GPU builds of JAX (CUDA 13.x + cuDNN 9.x) — drop-in PJRT & plugin wheels for unmodified stock PyPI `jax` + `jaxlib`, with no WSL2 required.**

[![OS](https://img.shields.io/badge/OS-Windows%2010%2F11%20x64-0078D6?logo=windows&logoColor=white)](#compatibility-matrix)
[![JAX](https://img.shields.io/badge/JAX-0.12.1-5E97F6)](#compatibility-matrix)
[![Wheels](https://img.shields.io/badge/Prebuilt%20Wheels-Python%203.12%20%7C%203.13%20%7C%203.14-2EA44F?logo=python&logoColor=white)](#quick-install-prebuilt-wheels)
[![CUDA](https://img.shields.io/badge/CUDA-13.x%20%2B%20cuDNN%209.12%2B-76B900?logo=nvidia&logoColor=white)](#compatibility-matrix)
[![Toolchain](https://img.shields.io/badge/Toolchain-LLVM%2022%20clang--cl%20%2B%20nvcc-262D3A)](#architecture-hybrid-clang-cl--nvcc--drop-in-pypi-bridge)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

## Why This Repo Exists

Upstream JAX ships NVIDIA CUDA wheels only for Linux (`x86_64` and `aarch64`), leaving Windows GPU users directed to **WSL2** — along with its filesystem overhead, memory limits, and friction with native Windows workflows, GUI apps, and IDEs.

This fork brings **full native Windows x86_64 CUDA 13 GPU execution** to **JAX `v0.12.1`** — using a clean **drop-in plugin architecture** that pairs directly with **unmodified stock PyPI `jax==0.12.1` + `jaxlib==0.12.1`** (no forked `jax` or `jaxlib` wheels required!). Everything runs natively via Win32 DLLs: `jax.jit`, `jax.grad`, `jax.vmap`, `lax.scan`, **cuBLAS / cuBLASLt (`FP32` / `TF32` / `FP16` / `BF16`)**, **cuDNN 9** convolutions, **XLA GPU JIT (`ptxas.exe` + `libdevice.10.bc`)**, **cuSOLVER / cuFFT / cuSPARSE**, **RAPIDS RAFT/RMM GPU Top-K**, and **CUPTI profiling**.

---

## Quick Install (Prebuilt Wheels)

Portable multi-GPU wheels (`jax-cuda13-pjrt` shared across Python versions + `jax-cuda13-plugin` for `cp312`, `cp313`, `cp314`) are published on **[GitHub Releases (`v0.12.1-win-cuda13`)](https://github.com/debsuvra/jax-windows-gpu/releases/tag/v0.12.1-win-cuda13)**. Each binary targets **`x86-64-v3`** (AVX2 + FMA) and embeds native SASS cubins for **Turing (`sm_75`), Ampere (`sm_80`, `sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`)** plus forward-compatible **`compute_120` PTX**.

### Requirements
- **OS:** Windows 10 / 11 x64
- **CPU:** Any x86-64-v3 CPU with AVX2 + FMA (Intel 4th Gen Haswell 2013+ / AMD Zen 1 Ryzen 2017+)
- **GPU & Driver:** NVIDIA GTX 16 / RTX 20 / 30 / 40 / 50 / A100 / H100 (`sm_75`+) with NVIDIA Driver **R580+** (CUDA 13 capable)
- **Runtime:** [Microsoft Visual C++ Redistributable 2015–2022 (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe)

### Option 1: One-Command Zero-Setup Install with `[with-cuda]` (Recommended)

No manual CUDA Toolkit or cuDNN download required — `[with-cuda]` pulls NVIDIA's official Windows CUDA 13 & cuDNN 9 PyPI packages into your virtual environment alongside stock PyPI `jax` and `jaxlib`, and our plugin automatically discovers all DLLs, `ptxas.exe`, and `libdevice.10.bc`:

```powershell
# Create & activate a fresh virtual environment (outside any cloned jax repo)
python -m venv jax_gpu_env
.\jax_gpu_env\Scripts\Activate.ps1

# Python 3.13 (recommended):
pip install "jax==0.12.1" "jaxlib==0.12.1" `
  "jax-cuda13-pjrt @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl" `
  "jax-cuda13-plugin[with-cuda] @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_plugin-0.12.1-cp313-cp313-win_amd64.whl"

# Python 3.12:
pip install "jax==0.12.1" "jaxlib==0.12.1" `
  "jax-cuda13-pjrt @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl" `
  "jax-cuda13-plugin[with-cuda] @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_plugin-0.12.1-cp312-cp312-win_amd64.whl"

# Python 3.14:
pip install "jax==0.12.1" "jaxlib==0.12.1" `
  "jax-cuda13-pjrt @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl" `
  "jax-cuda13-plugin[with-cuda] @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_plugin-0.12.1-cp314-cp314-win_amd64.whl"
```

*(Works identically with `uv pip install`.)*

### Option 2: Use an Existing Local CUDA 13.x + cuDNN 9.12+ Toolkit

Already have CUDA `13.0`–`13.5+` and cuDNN `9.12`+ installed on your machine? Drop `[with-cuda]` from the `jax-cuda13-plugin` specifier to skip downloading NVIDIA PyPI packages (~1.5 GB), and ensure `CUDA_PATH` and `CUDNN_PATH` (or `JAX_CUDA_DLL_DIRECTORIES`) point to your toolkit directories:

```powershell
pip install "jax==0.12.1" "jaxlib==0.12.1" `
  "jax-cuda13-pjrt @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl" `
  "jax-cuda13-plugin @ https://github.com/debsuvra/jax-windows-gpu/releases/download/v0.12.1-win-cuda13/jax_cuda13_plugin-0.12.1-cp313-cp313-win_amd64.whl"
```

> [!CAUTION]
> If you also cloned this repository, always launch Python **outside** the repo directory (e.g. from `C:\tf\tmp`). Running Python with `cwd` inside the repo imports the local `jax/` source tree rather than the installed site-packages.

### Verify GPU Execution

```python
import jax
import jax.numpy as jnp

print("JAX:", jax.__version__, "| Backend:", jax.default_backend())
devices = jax.devices()
print("Devices:", devices, "| Kind:", devices[0].device_kind)
assert jax.default_backend() == "gpu"

# 1. JIT MatMul (FP32 / BF16)
a = jax.random.normal(jax.random.PRNGKey(0), (2048, 2048), dtype=jnp.bfloat16)
c = jax.jit(lambda x: x @ x)(a).block_until_ready()
print("BF16 MatMul:", c.shape, c.dtype, c.devices())

# 2. cuDNN Conv2D + Autodiff (jax.jit + value_and_grad)
img = jax.random.normal(jax.random.PRNGKey(1), (8, 32, 32, 16))
flt = jax.random.normal(jax.random.PRNGKey(2), (3, 3, 16, 32)) * 0.1

def conv_loss(k, x):
    y = jax.lax.conv_general_dilated(
        x, k, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    return jnp.mean(jax.nn.gelu(y) ** 2)

loss, grad = jax.jit(jax.value_and_grad(conv_loss))(flt, img)
print(f"Conv2D grad: loss={float(loss):.4f}, grad_norm={float(jnp.linalg.norm(grad)):.4f}")

# 3. GPU Top-K (RAFT / RMM select_k)
vals, idxs = jax.jit(lambda x: jax.lax.top_k(x, 8))(
    jax.random.normal(jax.random.PRNGKey(3), (16, 4096), dtype=jnp.bfloat16)
)
print("GPU Top-K:", vals.shape, idxs.dtype)
```

---

## Verified Native Windows GPU Execution

Running directly on **Windows 11 x64 (no WSL2)** in an interactive Python 3.13 session on **unmodified stock PyPI `jax==0.12.1` + `jaxlib==0.12.1`** with `[with-cuda]`, alongside live `nvidia-smi` telemetry:

<div align="center">
  <img src="docs/assets/gpu-benchmark.png" alt="Native Windows 11 Python 3.13 session on an RTX 5090 running JAX 0.12.1 with stock PyPI jax and jaxlib: 114.8 TFLOPS FP32 (TF32), 232.1 TFLOPS FP16, and 232.4 TFLOPS BF16, with live nvidia-smi power, SM clock and VRAM readings" width="640">
</div>

**8192 × 8192 MatMul throughput (RTX 5090, native Windows 11):**

| Precision | Portable Wheel (`x86-64-v3`, 6 GPU arches, `[with-cuda]`) | Workstation Build (`znver5`, `compute_120`, CUDA 13.5) |
| :--- | ---: | ---: |
| `float32` (TF32) | **114.8 TFLOPS** | `9.38 ms` — **117.2 TFLOPS** |
| `float16` | **232.1 TFLOPS** | `4.81 ms` — **228.6 TFLOPS** |
| `bfloat16` | **232.4 TFLOPS** | `4.68 ms` — **234.9 TFLOPS** |

---

## Compatibility Matrix

| Component | Prebuilt Release Wheels (`win_cuda_clang_release`) | Building from Source (`win_cuda_clang`) |
| :--- | :--- | :--- |
| **OS** | Windows 10 / 11 x86_64 | Windows 10 / 11 x86_64 (Developer Mode + Long Paths ON) |
| **JAX / jaxlib** | Unmodified stock PyPI `jax==0.12.1` + `jaxlib==0.12.1` | Stock PyPI `jax==0.12.1` + `jaxlib==0.12.1` (or source build on `v0.12.1-win-cuda`) |
| **CUDA Runtime** | Built on CUDA `13.0.0` (PTX 9.0); verified with `[with-cuda]` PyPI (`13.5.76`) and local `13.0`–`13.5+` | CUDA `13.0`–`13.5` |
| **cuDNN Runtime** | Built on cuDNN `9.12.0`; verified with `nvidia-cudnn-cu13` (`9.29.0.40`) and local `9.12`–`9.28+` | cuDNN `9.12+` (CUDA 13 archives & standard NVIDIA installers) |
| **GPU** | Native SASS for `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120` + `compute_120` PTX (GTX 16 / RTX 20–50 / A100 / H100) | Any CUDA 13-supported NVIDIA GPU (`HERMETIC_CUDA_COMPUTE_CAPABILITIES`) |
| **CPU** | `x86-64-v3` (AVX2 + FMA; Intel 4th Gen+ / AMD Zen 1+) | Any x86_64 CPU (pass `/clang:-march=...` or omit for generic x86_64) |
| **Python** | CPython `3.12`, `3.13`, `3.14` (`win_amd64`) | CPython `3.12`–`3.14` (`HERMETIC_PYTHON_VERSION`) |
| **Build Toolchain** | LLVM `22.1.4` + VS 2022 `17.14` (`MSVC 14.44`) + Bazel `9.3.1` | LLVM `22.x` + VS 2022 Build Tools (MSVC v143 + Win10/11 SDK) |

### Feature Parity (Single-GPU Focus)

| Capability | Status | Notes |
| :--- | :---: | :--- |
| Stock PyPI `jax` + `jaxlib` drop-in | Supported | Zero modified `jax` / `jaxlib` binaries required (`PyCapsule` PJRT bridge) |
| JIT MatMul (`FP32` / `TF32` / `FP16` / `BF16`) | Supported | cuBLAS / cuBLASLt (`cublas64_13.dll`, `cublasLt64_13.dll`) |
| Autodiff (`jit`, `grad`, `vmap`, `lax.scan`) & PRNG | Supported | ThreeFry (`_prng.pyd`), custom XLA fusion |
| cuDNN 9 Conv2D forward/backprop & fused attention | Supported | Dynamically loaded `cudnn64_9.dll` + cuDNN 9 engines |
| XLA GPU JIT (`ptxas.exe` + `libdevice.10.bc`) | Supported | Auto-discovers `ptxas.exe` & `libdevice.10.bc` from `[with-cuda]` or `CUDA_PATH` |
| cuSOLVER / cuFFT / cuSPARSE / RAFT Top-K | Supported | `cusolver64_12.dll`, `cufft64_12.dll`, `cusparse64_12.dll`, CCCL `3.4.0` + RAFT `26.02` |
| CUPTI Profiling (`jax.profiler`) | Supported | Delay-loaded with version-agnostic hook (`cupti64_13.dll` & `cupti64_202*.dll`) |
| NCCL / NVSHMEM multi-GPU collectives | Not available | Linux-only NVIDIA libraries (`--config=nonccl`, `sys_platform == "linux"` markers) |
| CUDA POSIX FD VMM handles | Not available | Linux kernel FD API disabled cleanly on `_WIN32` (`FABRIC` fallback kept) |

---

## Architecture: Hybrid `clang-cl` + `nvcc` & Drop-In PyPI Bridge

```mermaid
flowchart LR
    HostCC["Host C/C++ (.cc, .cpp)"] --> ClangCL["LLVM 22 clang-cl"]
    CudaCU["CUDA Kernels (.cu.cc)"] --> NVCC["CUDA 13.x nvcc + MSVC cl.exe"]
    ClangCL --> Link["lld-link + .def exports + /DELAYLOAD:cupti"]
    NVCC --> Link
    Link --> PJRT["jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl"]
    Link --> Plugin["jax_cuda13_plugin-0.12.1-cp3XX-cp3XX-win_amd64.whl"]
    Stock["Stock PyPI jax==0.12.1 + jaxlib==0.12.1"] --> Runtime["Native Windows CUDA 13 Execution"]
    PJRT --> Runtime
    Plugin --> Runtime
```

Key architectural highlights:

- **Drop-in compatibility with stock PyPI `jax` + `jaxlib`:** On `win32`, `jax_plugins/cuda/__init__.py` loads `xla_cuda_plugin.dll` via `ctypes.CDLL`, wraps `GetPjrtApi()` in a `"pjrt_c_api"` `PyCapsule` (bypassing `jaxlib`'s missing Windows `dlopen` loader), registers the profiler, and bridges `has_visible_nvidia_gpu()` via `cuda_versions` / `nvcuda.dll`.
- **Hybrid `clang-cl` + `nvcc` toolchain:** Compiling XLA/JAX/LLVM/Triton host C++ with LLVM 22 `clang-cl` + `lld-link` eliminates dozens of MSVC C++17/20 workarounds while pairing `nvcc.exe` (`-ccbin cl.exe /Zc:preprocessor`) cleanly with pinned CCCL `3.4.0` and RAPIDS `26.02`.
- **Windows `ptxas.exe` stdout/stderr & version-agnostic CUPTI:** Captures both `CHAN_STDOUT` and `CHAN_STDERR` from `ptxas.exe` / `fatbinary.exe` / `nvlink.exe` so XLA detects exact PTX ISA versions on CUDA `13.0`–`13.5`, and `/DELAYLOAD`s CUPTI with a `cupti64_*.dll` hook bridging CUDA `13.0`–`13.4` (`cupti64_202*.dll`) and `13.5+` (`cupti64_13.dll`).
- **Unified Windows DLL discovery:** Both `jax_plugins.xla_cuda13` and `jax_cuda13_plugin` register `JAX_CUDA_DLL_DIRECTORIES`, sibling `site-packages/nvidia/` dirs, `CUDA_PATH`/`LOCAL_CUDA_PATH`, and `CUDNN_PATH`/`LOCAL_CUDNN_PATH` via `os.add_dll_directory()` and `PATH`, while `cuda_root_path.cc` resolves module-relative `nvidia/cu13` for `ptxas.exe` and `libdevice.10.bc`.

---

## Building from Source

Want a CPU-specialized (`-march=native`) or single-GPU wheel? You can build directly from source using either `--config=win_cuda_clang` (customizable via `.bazelrc.user`) or `--config=win_cuda_clang_release` (the exact portable `x86-64-v3` + 6-arch release profile).

### 1. Prerequisites

1. **Windows 10/11 x64** with **Developer Mode ON** (*Settings → System → For developers*, required for Bazel symlinks) and **Win32 Long Paths enabled**:
   ```powershell
   # Run once in an elevated PowerShell
   Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
   git config --global core.longpaths true
   ```
2. **Visual Studio 2022 Build Tools** (*Desktop development with C++*, MSVC v143 + Windows 10/11 SDK).
3. **Git for Windows** (provides `bash.exe` for Bazel genrules) and **Bazelisk** (`bazel.exe`).
4. **CUDA 13.x**, **cuDNN 9.12+ (CUDA 13)**, **LLVM 22 (`clang-cl`, `lld-link`)**, and **Python 3.12–3.14** (an automated portable setup script is provided in [WINDOWS_CUDA_BUILD.md](WINDOWS_CUDA_BUILD.md#step-2-set-up-the-portable-toolchain-ctf)).
5. **Disk & RAM:** ~100 GB free SSD space; 64 GB+ RAM recommended (32 GB works with `--jobs=4`).

### 2. Clone & Build the Wheels

```powershell
git clone --branch v0.12.1-win-cuda --depth 1 https://github.com/debsuvra/jax-windows-gpu.git C:\repos\jax
cd C:\repos\jax
```

Run Bazel with `--config=win_cuda_clang_release` (or `--config=win_cuda_clang` with your own flags / `.bazelrc.user`):

```powershell
$env:BAZEL_SH = "C:\Program Files\Git\usr\bin\bash.exe"

bazel --output_user_root=C:/tf/bazel_jax build --config=win_cuda_clang_release `
  --repo_env=LOCAL_CUDA_PATH="C:/tf/cuda_13.0.0" `
  --repo_env=HERMETIC_CUDA_VERSION="13.0.0" `
  --repo_env=LOCAL_CUDNN_PATH="C:/tf/cudnn_9.12.0" `
  --repo_env=HERMETIC_CUDNN_VERSION="9.12.0" `
  --repo_env=LLVM_PATH="C:/tf/llvm" `
  --repo_env=HERMETIC_PYTHON_VERSION="3.13" `
  --jobs=12 `
  //jaxlib/tools:jax_cuda13_pjrt_wheel //jaxlib/tools:jax_cuda13_plugin_wheel
```

*(Use a short `--output_user_root` such as `C:/tf/bazel_jax` to avoid Windows path limits. Because `jax_cuda13_pjrt` is `py3-none-win_amd64`, you only need to build it once; re-run `//jaxlib/tools:jax_cuda13_plugin_wheel` with `HERMETIC_PYTHON_VERSION` set to `3.12` or `3.14` for additional Python versions.)*

Built wheels are written to:
```text
bazel-bin\jaxlib\tools\dist\jax_cuda13_pjrt-*.whl
bazel-bin\jaxlib\tools\dist\jax_cuda13_plugin-*.whl
```

For the full end-to-end walkthrough — including the automated portable toolchain downloader (`setup_jax_toolchain.ps1`), `.bazelrc.user` workstation profile, all build/test tables, and a technical breakdown of every patch — see **[WINDOWS_CUDA_BUILD.md](WINDOWS_CUDA_BUILD.md)**.

---

## Known Limitations

- **CUDA 13.x required:** Targets CUDA `13.0`–`13.5+` (CCCL 3.4+); not configured for CUDA 12.x.
- **LLVM 22 recommended:** Host C++ compilation and Triton patches are verified with LLVM `22.1.4` `clang-cl` + `lld-link`.
- **No NCCL / NVSHMEM collectives:** Built with `--config=nonccl` (NVIDIA does not ship native Windows NCCL/NVSHMEM); single-GPU execution and host-coordinated workflows work normally.
- **No POSIX FD VMM handles:** Linux kernel FD VMM APIs are cleanly disabled on `_WIN32` (`FABRIC` fallback retained).
- **Mosaic GPU:** Extension symbols (`mosaic_gpu_runtime.def`) and NVSHMEM header stubs are compiled into `jax_cuda13_plugin`, while multi-GPU NVSHMEM collectives remain Linux-only.
- **Always import outside the repo:** Running Python from inside the cloned `jax` directory shadows the installed site-packages `jax` with the local source tree.

---

## Reporting Issues

When opening an issue on [GitHub Issues](https://github.com/debsuvra/jax-windows-gpu/issues), please include:

1. **Hardware & OS:** Windows version (`winver`), CPU model, GPU model, and `nvidia-smi` output.
2. **Environment & versions:** Python version, `jax` / `jaxlib` versions, whether you installed with `[with-cuda]` or local `CUDA_PATH` / `CUDNN_PATH` (plus toolchain versions if building from source).
3. **Exact command & log:** Full command invocation and complete traceback/output.

---

## Upstream Attribution & License

This repository is an unofficial fork of [jax-ml/jax](https://github.com/jax-ml/jax) based on tag `v0.12.1` (`f89b64d6`) and is distributed under the same **[Apache License 2.0](LICENSE)**. All JAX trademarks and upstream code belong to their respective authors.
