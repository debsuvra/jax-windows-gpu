# Building JAX `v0.12.1` CUDA 13 Plugins Natively on Windows 11 with Hybrid `clang-cl` + `nvcc`

Official JAX releases support Linux x86_64/aarch64 for CUDA GPUs and direct Windows users to WSL2. However, native Windows CUDA 13 execution is completely achievable — directly as **drop-in GPU wheels for unmodified stock PyPI `jax==0.12.1` + `jaxlib==0.12.1`** — supporting **CUDA 13.0–13.5**, **cuDNN 9.12–9.29**, **XLA GPU JIT** (`ptxas.exe` + `libdevice.10.bc`), **RAPIDS RAFT/RMM GPU Top-K**, **Blackwell (`sm_120` / PTX `compute_120`)**, **Python 3.12–3.14**, and **LLVM 22 `clang-cl`** host optimization.

This guide documents:
1. Setting up the Windows 11 + Visual Studio + `C:\tf` portable toolchain.
2. Building either **workstation-tuned** wheels (via gitignored `.bazelrc.user`) or **portable multi-GPU release** wheels (via `--config=win_cuda_clang_release`).
3. Installing the built `jax-cuda13-pjrt` and `jax-cuda13-plugin` wheels onto **unmodified stock PyPI `jax` + `jaxlib`** in both **zero-setup `[with-cuda]` PyPI mode** and **local CUDA/cuDNN toolkit mode**.
4. Every Windows, CUDA 13.x / CCCL 3.4, RAPIDS RAFT/RMM, `ptxas`, CUPTI delay-load, and stock-PyPI runtime bridge issue resolved on branch `v0.12.1-win-cuda`.

---

## Tested Reference Configuration

| Component | Verified Version / Hardware |
| :--- | :--- |
| **OS** | Windows 11 x86_64 (`10.0.26300`, Developer Mode ON, Long Paths enabled) |
| **CPU / RAM** | AMD Ryzen 9 9950X (Zen 5, 16C/32T, AVX-512), 125.5 GiB RAM |
| **GPU / Driver** | NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, Blackwell `sm_120`), Driver `621.47` |
| **JAX** | `v0.12.1` (base commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb` on branch `v0.12.1-win-cuda`) |
| **CUDA Toolkits Tested** | Baseline `13.0.0` (`nvcc V13.0.48`, PTX `9.0`) & Workstation `13.5.0` (`nvcc V13.5.37`, PTX `9.5`) |
| **cuDNN Versions Tested** | Baseline `9.12.0` (`cuda13`), Workstation `9.28.1` (`cuda13`), & PyPI `9.29.0.40` |
| **Host Compiler / Linker** | LLVM `22.1.4` (`clang-cl`, `lld-link`, `llvm-lib`) |
| **CUDA Host Compiler (`-ccbin`)** | Visual Studio 2022 Build Tools `17.14.45` (`MSVC 14.44.35207`, Windows SDK `10.0.26100.0`) |
| **Build System / Python** | Bazel `9.3.1` (per `.bazelversion`), CPython `3.12.13` / `3.13.15` / `3.14.7` (`cp312` / `cp313` / `cp314-win_amd64`) |

### Windows vs. Linux Feature Parity (Single-GPU Focus)

| Capability | Native Windows Build | Notes |
| :--- | :---: | :--- |
| Stock PyPI `jax` + `jaxlib` compatibility | Full parity | Drop-in `jax-cuda13-pjrt` + `jax-cuda13-plugin` wheels |
| JIT MatMul (`FP32` / `TF32` / `FP16` / `BF16`) | Full parity | Native cuBLAS / cuBLASLt (`cublas64_13.dll`, `cublasLt64_13.dll`) |
| Autodiff (`jit`, `grad`, `vmap`, `lax.scan`) & PRNG | Full parity | ThreeFry (`_prng.pyd`), custom XLA fusion |
| cuDNN 9 Conv2D forward/backprop & fused attention | Full parity | Dynamically loaded `cudnn64_9.dll` + cuDNN 9 engines |
| XLA GPU JIT (`ptxas.exe` + `libdevice.10.bc`) | Full parity | Works with both local CUDA and PyPI `nvidia-cuda-nvcc`/`nvidia-nvvm` |
| cuSOLVER / cuFFT / cuSPARSE / RAFT Top-K | Full parity | `cusolver64_12.dll`, `cufft64_12.dll`, `cusparse64_12.dll`, CCCL `3.4.0` + RAFT `26.02` |
| Zero-setup `jax_cuda13_plugin[with-cuda]` install | Full parity | Uses PyPI `nvidia-*` Windows wheels with no local CUDA install required |
| NCCL / NVSHMEM multi-GPU collectives | Not available | Linux-only (`--config=nonccl`, `sys_platform == "linux"` markers) |
| CUDA POSIX FD VMM handles | Not available | Linux kernel FD API disabled on `_WIN32`; `FABRIC` fallback kept |

---

## Hybrid Compiler & Drop-In Plugin Architecture

JAX separates GPU support from CPU `jax` / `jaxlib` into two extension wheels, allowing native Windows CUDA support without rebuilding or redistributing forked `jax` / `jaxlib` wheels:

```mermaid
flowchart LR
    HostCC["Host C/C++ (.cc, .cpp)"] --> ClangCL["LLVM 22 clang-cl (-march=...)"]
    CudaCU["CUDA Kernels (.cu.cc)"] --> NVCC["CUDA 13.x nvcc + MSVC cl.exe (/Zc:preprocessor)"]
    ClangCL --> Link["lld-link + .def exports + /DELAYLOAD:cupti64_*.dll"]
    NVCC --> Link
    Link --> PJRT["jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl<br/>(xla_cuda_plugin.dll + PyCapsule loader)"]
    Link --> Plugin["jax_cuda13_plugin-0.12.1-cp313-cp313-win_amd64.whl<br/>(.pyd kernels + [with-cuda] markers)"]
    Stock["PyPI jax==0.12.1 + jaxlib==0.12.1"] --> Runtime["Native Windows CUDA 13 GPU Execution"]
    PJRT --> Runtime
    Plugin --> Runtime
```

On Windows, `nvcc` requires MSVC `cl.exe` as its host compiler (`-ccbin`), while LLVM 22 `clang-cl` + `lld-link` compiles XLA/JAX/LLVM/Triton host C++ with modern vectorization (`-march=x86-64-v3` or `-march=znver5`) and fast linking (`--linkopt=/DEBUG:NONE` for compact release wheels).

---

## Step 1: System Prerequisites

1. **Windows 10/11 x64 with Developer Mode & Long Paths enabled:**
   - Enable **Settings -> System -> For developers -> Developer Mode** (required for Bazel symlinks without Administrator elevation).
   - Enable Win32 long paths (run in an elevated PowerShell, reboot if newly changed):
     ```powershell
     Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
     git config --global core.longpaths true
     ```
2. **Visual Studio 2022 Build Tools (`17.14.x`):**
   - Install **Desktop development with C++** including **MSVC v143 - VS 2022 C++ x64/x86 build tools** (`14.44.x`) and **Windows 10/11 SDK** (`10.0.26100.0`).
   - Provides MSVC STL/CRT headers, Windows SDK libraries, `delayimp.lib`, and `cl.exe` for `nvcc -ccbin`.
3. **Git for Windows:**
   - Standard install providing `C:\Program Files\Git\usr\bin\bash.exe` and GNU tools for Bazel genrules and patching.
4. **NVIDIA GPU Driver:**
   - Must support the target CUDA runtime (`nvidia-smi` reporting CUDA `13.0`+; RTX 5090 tested on driver `621.47`).
5. **CPython `3.12`–`3.14` & `uv` (recommended):**
   - Avoid the Windows Store `WindowsApps\python.exe` stub when building or running Bazel genrules (always prepend your venv `Scripts` dir and provide a `python3.exe` copy if needed).
6. **Hardware headroom:**
   - **Disk:** ~100 GB free on an NVMe SSD (`--output_user_root="C:/tf/bazel_jax"`, downloads, and repo).
   - **RAM:** 64–128 GB recommended; 32 GB works if you lower `--jobs` and `--local_resources=memory=...`.

---

## Step 2: Set Up the Portable Toolchain (`C:\tf`)

You can build against either **baseline CUDA `13.0.0` + cuDNN `9.12.0`** (recommended for **portable release wheels** compatible with PyPI `nvidia-*` `>=13.0.48` and local toolkits `13.0`–`13.5+`) or **CUDA `13.5.0` + cuDNN `9.28.1`** (for **workstation-tuned builds**). Both share LLVM `22.1.4`, Bazelisk, and the Python `3.13` build driver venv (while Bazel's hermetic `HERMETIC_PYTHON_VERSION` flag selects `3.12`, `3.13`, or `3.14` for the output wheel).

> [!IMPORTANT]
> Always use a short, space-free `--output_user_root` such as `C:/tf/bazel_jax` so Bazel external repository paths and response files stay well within Windows limits.

Save and adapt the following setup script (set `$CudaVer` / `$CudnnVer` to `"13.0.0"` / `"9.12.0"` for portable release builds into `C:\tf\cuda_13.0.0` + `C:\tf\cudnn_9.12.0`, or `"13.5.0"` / `"9.28.1"` for `C:\tf\cuda` + `C:\tf\cudnn`):

```powershell
# setup_jax_toolchain.ps1
$ErrorActionPreference = "Stop"

$Root      = "C:\tf"
$Downloads = "$Root\downloads"
$BinDir    = "$Root\bin"
$CudaDir   = "$Root\cuda_13.0.0"   # Use "C:\tf\cuda" for 13.5.0 workstation builds
$CudnnDir  = "$Root\cudnn_9.12.0"  # Use "C:\tf\cudnn" for 9.28.1 workstation builds
$CudaVer   = "13.0.0"              # Or "13.5.0"
$CudnnVer  = "9.12.0"              # Or "9.28.1"
$LlvmDir   = "$Root\llvm"
$TmpDir    = "$Root\tmp"
$BazelRoot = "$Root\bazel_jax"

foreach ($d in @($Root, $Downloads, $BinDir, $CudaDir, $CudnnDir, $LlvmDir, $TmpDir, $BazelRoot)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

function Download-File {
    param([string]$Url, [string]$OutFile, [string]$ExpectedSha256 = "")
    if (Test-Path $OutFile) {
        if ($ExpectedSha256 -ne "") {
            $h = (Get-FileHash -Path $OutFile -Algorithm SHA256).Hash.ToLower()
            if ($h -eq $ExpectedSha256.ToLower()) { return }
        } else {
            return
        }
    }
    Write-Host "[DL] $Url"
    & curl.exe -fL --retry 3 --retry-delay 2 -sS -o $OutFile $Url
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $Url" }
    if ($ExpectedSha256 -ne "") {
        $h = (Get-FileHash -Path $OutFile -Algorithm SHA256).Hash.ToLower()
        if ($h -ne $ExpectedSha256.ToLower()) {
            Remove-Item -Force $OutFile
            throw "SHA256 mismatch for $OutFile"
        }
    }
}

function Extract-ZipStripTop {
    param([string]$ZipPath, [string]$DestDir)
    $stage = Join-Path $TmpDir ("extract_" + [System.IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    try {
        & tar.exe -xf $ZipPath -C $stage
        if ($LASTEXITCODE -ne 0) { throw "tar failed on $ZipPath" }
        $items = Get-ChildItem -Path $stage
        $src = if ($items.Count -eq 1 -and $items[0].PSIsContainer) { $items[0].FullName } else { $stage }
        & robocopy $src $DestDir /E /NFL /NDL /NJH /NJS /NC /NS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
    } finally {
        Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
    }
}

# 1. Bazelisk (fetches Bazel 9.3.1 per JAX's .bazelversion)
Download-File "https://github.com/bazelbuild/bazelisk/releases/download/v1.30.0/bazelisk-windows-amd64.exe" "$BinDir\bazel.exe"

# 2. CUDA redist archives (note: cuda_tileiras is present on 13.5+ and skipped cleanly on 13.0)
$cudaBase = "https://developer.download.nvidia.com/compute/cuda/redist/"
$cudaManifest = Invoke-RestMethod "${cudaBase}redistrib_${CudaVer}.json"
$cudaComponents = @(
    "cccl", "cuda_crt", "cuda_cudart", "cuda_cuobjdump", "cuda_cupti",
    "cuda_cuxxfilt", "cuda_nvcc", "cuda_nvdisasm", "cuda_nvml_dev",
    "cuda_nvprune", "cuda_nvrtc", "cuda_nvtx", "cuda_profiler_api",
    "cuda_tileiras", "libcublas", "libcufft", "libcurand",
    "libcusolver", "libcusparse", "libnvfatbin", "libnvjitlink",
    "libnvptxcompiler", "libnvvm"
)
foreach ($comp in $cudaComponents) {
    $entry = $cudaManifest.$comp.'windows-x86_64'
    if (-not $entry) { continue }
    $file = Join-Path $Downloads (Split-Path -Leaf $entry.relative_path)
    Download-File ($cudaBase + $entry.relative_path) $file $entry.sha256
    Extract-ZipStripTop $file $CudaDir
}

# 3. cuDNN (CUDA 13 archive)
$cudnnBase = "https://developer.download.nvidia.com/compute/cudnn/redist/"
$cudnnManifest = Invoke-RestMethod "${cudnnBase}redistrib_${CudnnVer}.json"
$entry = $cudnnManifest.cudnn.'windows-x86_64'.cuda13
$file = Join-Path $Downloads (Split-Path -Leaf $entry.relative_path)
Download-File ($cudnnBase + $entry.relative_path) $file $entry.sha256
Extract-ZipStripTop $file $CudnnDir

# 4. LLVM 22.1.4
if (-not (Test-Path "$LlvmDir\bin\clang-cl.exe")) {
    $llvmFile = Join-Path $Downloads "clang+llvm-22.1.4-x86_64-pc-windows-msvc.tar.xz"
    Download-File "https://github.com/llvm/llvm-project/releases/download/llvmorg-22.1.4/clang+llvm-22.1.4-x86_64-pc-windows-msvc.tar.xz" $llvmFile
    & tar.exe -xf $llvmFile -C $LlvmDir --strip-components=1
    if ($LASTEXITCODE -ne 0) { throw "Failed to extract LLVM 22.1.4" }
}

# 5. Python 3.13 build venv (+ python3.exe copy for Git Bash genrules)
$VenvDir = "$Root\venv313"
if (-not (Test-Path "$VenvDir\Scripts\python.exe")) {
    & uv venv --python 3.13.15 $VenvDir --seed
}
& uv pip install --python "$VenvDir\Scripts\python.exe" `
    numpy packaging wheel setuptools requests opt_einsum ml_dtypes
Copy-Item -Force "$VenvDir\Scripts\python.exe" "$VenvDir\Scripts\python3.exe"
```

---

## Step 3: Clone & Checkout Branch

```powershell
git clone --branch v0.12.1-win-cuda https://github.com/debsuvra/jax-windows-gpu.git C:\repos\jax
cd C:\repos\jax
```

(Built on top of JAX `v0.12.1`, base commit `f89b64d60e936e8612f15d8d5dd0c0003d5007fb`.)

---

## Step 4: Choose Build Profile (Portable Release vs. Workstation)

Tracked [.bazelrc](.bazelrc) defines two Windows CUDA profiles:

### Option A: Portable Multi-GPU Release Wheels (`--config=win_cuda_clang_release`)

Designed for redistribution alongside unmodified PyPI `jax==0.12.1` + `jaxlib==0.12.1`:
- `--repo_env=ML_WHEEL_TYPE="release"` (emits clean `0.12.1` wheel filenames via `@jax_wheel_version_suffix` / `jax/version.py`)
- `--repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES="sm_75,sm_80,sm_86,sm_89,sm_90,compute_120"` (native SASS for Turing through Blackwell + PTX for `12.0`+)
- `--copt=/clang:-march=x86-64-v3 --copt=/clang:-mtune=generic` (and `--host_copt` equivalents; AVX2 + FMA portable x64 host binaries)
- `--linkopt=/DEBUG:NONE --host_linkopt=/DEBUG:NONE` (strips PDB/debug bloat)
- `--copt=-nvcc_options=compress-mode=size` (compresses multi-arch fatbins)

Pair this with the minimum baseline CUDA `13.0.0` + cuDNN `9.12.0` toolkits so built DLLs import only `13.0` / `9.12` ABI symbols and run seamlessly on any CUDA `13.0`–`13.5+` local toolkit or PyPI `nvidia-*` runtime wheels.

### Option B: Workstation-Tuned Local Profile (`.bazelrc.user`)

Create a gitignored `.bazelrc.user` in the repo root (`.bazelrc` automatically `try-import`s it) for faster compiles tuned specifically to your CPU and single GPU architecture:

```bazelrc
# Local workstation profile (gitignored via .bazelrc.user, imported by .bazelrc)
# Native Windows CUDA 13.5 + cuDNN 9.28.1 + Hybrid clang-cl (Zen 5) + nvcc (Blackwell sm_120)
common:win_cuda_5090_9950x --config=win_cuda_clang
common:win_cuda_5090_9950x --repo_env=HERMETIC_CUDA_VERSION="13.5.0"
common:win_cuda_5090_9950x --repo_env=HERMETIC_CUDNN_VERSION="9.28.1"
common:win_cuda_5090_9950x --repo_env=HERMETIC_CUDA_COMPUTE_CAPABILITIES="compute_120"
common:win_cuda_5090_9950x --repo_env=LOCAL_CUDA_PATH="C:/tf/cuda"
common:win_cuda_5090_9950x --repo_env=LOCAL_CUDNN_PATH="C:/tf/cudnn"
common:win_cuda_5090_9950x --repo_env=LLVM_PATH="C:/tf/llvm"
common:win_cuda_5090_9950x --repo_env=HERMETIC_PYTHON_VERSION="3.13"
common:win_cuda_5090_9950x --copt=/clang:-march=znver5
common:win_cuda_5090_9950x --host_copt=/clang:-march=znver5
common:win_cuda_5090_9950x --jobs=12
common:win_cuda_5090_9950x --local_resources=memory=HOST_RAM*.6
```

Adjust `--jobs` and `--local_resources=memory=...` for your system RAM (`--jobs=12` for 128 GB, `--jobs=8` for 64 GB, `--jobs=4` for 32 GB) and `-march=` for your CPU (`znver5`, `znver4`, `znver3`, `alderlake`, `x86-64-v3`, or `native`).

> [!WARNING]
> **Do not remove** `--define=xnn_enable_avx512vnnigfni=false`, `--define=xnn_enable_avx512vnni=false`, and `--define=xnn_enable_avx512skx=false` from `--config=win_cuda_clang` when building on AVX-512 hosts with LLVM 22 `clang-cl` — those three XNNPACK quantized microkernels trigger extreme register-allocation memory blowups under the Win64 ABI.

---

## Step 5: Build the Wheels (`jax_cuda13_pjrt` + `jax_cuda13_plugin`)

Every Bazel call must use identical environment variables so Bazel caches remain warm across incremental runs (Windows PowerShell 5.1):

### Portable Release Build Command (`0.12.1`)

```powershell
$env:BAZEL_SH        = "C:\Program Files\Git\usr\bin\bash.exe"
$env:PYTHON_BIN_PATH = "C:\tf\venv313\Scripts\python.exe"
$env:TEMP            = "C:\tf\tmp"
$env:TMP             = "C:\tf\tmp"
$env:TMPDIR          = "C:\tf\tmp"
$env:PATH            = "C:\tf\bin;C:\tf\venv313\Scripts;C:\Program Files\Git\usr\bin;$env:PATH"

& "C:\tf\bin\bazel.exe" --output_user_root="C:/tf/bazel_jax" build `
    --config=win_cuda_clang_release `
    --repo_env=LOCAL_CUDA_PATH="C:/tf/cuda_13.0.0" `
    --repo_env=HERMETIC_CUDA_VERSION="13.0.0" `
    --repo_env=LOCAL_CUDNN_PATH="C:/tf/cudnn_9.12.0" `
    --repo_env=HERMETIC_CUDNN_VERSION="9.12.0" `
    --repo_env=LLVM_PATH="C:/tf/llvm" `
    --repo_env=HERMETIC_PYTHON_VERSION="3.13" `
    --jobs=12 `
    --local_resources=memory="HOST_RAM*.6" `
    //jaxlib/tools:jax_cuda13_pjrt_wheel //jaxlib/tools:jax_cuda13_plugin_wheel
```

*(Because `jax_cuda13_pjrt` is `py3-none-win_amd64` and Python-version-independent, you only need to build `//jaxlib/tools:jax_cuda13_pjrt_wheel` once. For Python `3.12` or `3.14` plugin wheels, re-run with `--repo_env=HERMETIC_PYTHON_VERSION="3.12"` or `"3.14"` targeting `//jaxlib/tools:jax_cuda13_plugin_wheel` — Bazel reuses the cached XLA/LLVM build.)*

### Workstation Build Command (using `.bazelrc.user`)

With the same environment variables set above:

```powershell
& "C:\tf\bin\bazel.exe" --output_user_root="C:/tf/bazel_jax" build `
    --config=win_cuda_5090_9950x `
    //jaxlib/tools:jax_cuda13_pjrt_wheel //jaxlib/tools:jax_cuda13_plugin_wheel
```

### Build Outputs & Archiving

Bazel emits the wheels into `bazel-bin\jaxlib\tools\dist\`:

| Wheel | Portable `0.12.1` Size | SHA256 |
| :--- | :---: | :--- |
| `jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl` | `106,673,633` bytes (~101.7 MiB) | `115ba56ad15b48ee5da6e857af1adf2cdb19a9fe5ed67d8f62af3b1313374a54` |
| `jax_cuda13_plugin-0.12.1-cp312-cp312-win_amd64.whl` | `7,207,433` bytes (~6.87 MiB) | `1363b2f3237694fa3cfb7bb3eb88fc50cc53eee8f24e469bba1f5792612d3948` |
| `jax_cuda13_plugin-0.12.1-cp313-cp313-win_amd64.whl` | `7,207,457` bytes (~6.87 MiB) | `939f78fa3f877e60c30e3c902e91b3ce6aeba201dab188eeefb4409b87185f43` |
| `jax_cuda13_plugin-0.12.1-cp314-cp314-win_amd64.whl` | `7,408,505` bytes (~7.07 MiB) | `fbddda8a9f86366ee8f4bbc6dc2e4ca0da23fb276c3c36f8d0a152cb815a0e98` |

*(For comparison, the single-arch `compute_120` + `znver5` workstation wheels were `89,266,024` bytes for `jax_cuda13_pjrt-0.12.1.dev0+selfbuilt` and `6,905,855` bytes for `jax_cuda13_plugin-0.12.1.dev0+selfbuilt`.)*

Copy the built release wheels to a permanent folder so subsequent `bazel` invocations do not overwrite them:

```powershell
New-Item -ItemType Directory -Force -Path "C:\tf\dist\jax-0.12.1-win-cuda13" | Out-Null
Copy-Item -Force `
    "bazel-bin\jaxlib\tools\dist\jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl", `
    "bazel-bin\jaxlib\tools\dist\jax_cuda13_plugin-0.12.1-cp31*-cp31*-win_amd64.whl" `
    "C:\tf\dist\jax-0.12.1-win-cuda13\"
```

---

## Step 6: Install onto Stock PyPI `jax` / `jaxlib` & Verify

> [!CAUTION]
> Always run Python **outside** your cloned `jax` repository directory (for example from `C:\tf\tmp`). Running inside the repository root imports the local source tree's `jax/` instead of the installed package.

Both modes below use **unmodified stock PyPI `jax==0.12.1` + `jaxlib==0.12.1`**.

### Mode A: Zero-Setup `[with-cuda]` PyPI Mode (No Local CUDA Required)

The `[with-cuda]` extra on `jax_cuda13_plugin` pulls NVIDIA's official Windows wheels (`nvidia-cublas`, `nvidia-cudnn-cu13`, `nvidia-cufft`, `nvidia-cusolver`, `nvidia-cusparse`, `nvidia-cuda-runtime`, `nvidia-cuda-cupti`, `nvidia-cuda-nvrtc`, `nvidia-nvjitlink`, `nvidia-cuda-nvcc`, `nvidia-cuda-crt`, `nvidia-nvvm`) directly from PyPI while skipping Linux-only `nvidia-nccl-cu13` and `nvidia-nvshmem-cu13`:

```powershell
& "C:\tf\venv313\Scripts\python.exe" -m venv C:\tf\jax_pipcuda
$pip = "C:\tf\jax_pipcuda\Scripts\pip.exe"
$py  = "C:\tf\jax_pipcuda\Scripts\python.exe"

& $pip install "jax==0.12.1" "jaxlib==0.12.1"
& $pip install `
    "C:\tf\dist\jax-0.12.1-win-cuda13\jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl" `
    "C:\tf\dist\jax-0.12.1-win-cuda13\jax_cuda13_plugin-0.12.1-cp313-cp313-win_amd64.whl[with-cuda]"
```

Run from outside the repo with no `CUDA_PATH` or `CUDNN_PATH` set:

```powershell
cd C:\tf\tmp
& $py -c "import jax, jax.numpy as jnp; print(jax.default_backend(), jax.devices()); print((jnp.ones((4, 4)) @ jnp.ones((4, 4))).block_until_ready().sum())"
```

### Mode B: Local CUDA & cuDNN Toolkit Mode

Install with `--no-deps` for the two GPU wheels (avoiding downloading ~1.5 GB of `nvidia-*` PyPI wheels) and point `CUDA_PATH` / `CUDNN_PATH` (or `LOCAL_CUDA_PATH` / `LOCAL_CUDNN_PATH`, or `JAX_CUDA_DLL_DIRECTORIES`) at any CUDA `13.0`–`13.5+` and cuDNN `9.12`+ installation:

```powershell
& "C:\tf\venv313\Scripts\python.exe" -m venv C:\tf\jax_local
$pip = "C:\tf\jax_local\Scripts\pip.exe"
$py  = "C:\tf\jax_local\Scripts\python.exe"

& $pip install "jax==0.12.1" "jaxlib==0.12.1"
& $pip install --no-deps `
    "C:\tf\dist\jax-0.12.1-win-cuda13\jax_cuda13_pjrt-0.12.1-py3-none-win_amd64.whl" `
    "C:\tf\dist\jax-0.12.1-win-cuda13\jax_cuda13_plugin-0.12.1-cp313-cp313-win_amd64.whl"

$env:CUDA_PATH  = "C:\tf\cuda_13.0.0"   # Or C:\tf\cuda (13.5.0)
$env:CUDNN_PATH = "C:\tf\cudnn_9.12.0"  # Or C:\tf\cudnn (9.28.1)
cd C:\tf\tmp
& $py -c "import jax; print(jax.default_backend(), jax.devices())"
```

---

## Verified RTX 5090 Test & GEMM Benchmark Results

Every build configuration passed all 10 functional checks + 8192 x 8192 GEMM benchmark (`verify_jax_gpu.py`) running on **unmodified stock PyPI `jax==0.12.1` + `jaxlib==0.12.1`** (portable release wheels additionally verified across **Python 3.12.13, 3.13.15, and 3.14.7** in zero-setup `[with-cuda]` mode with `CUDA_PATH`/`CUDNN_PATH` unset):
1. JIT MatMul accuracy (`FP32` IEEE `HIGHEST`, `TF32` default, `FP16`, `BF16`)
2. Autodiff (`jax.jit` + `jax.value_and_grad` + `jax.lax.scan`)
3. PRNG (`threefry2x32` via `_prng.pyd`)
4. cuDNN Conv2D forward + backward (`jax.lax.conv_general_dilated`)
5. cuSOLVER linear algebra (`cholesky`, `qr`, `eigh`, `svd`)
6. GPU Top-K (`jax.lax.top_k` for `float32` & `bfloat16`, exercising RAFT/RMM `select_k` — `max_err=0.00e+00`)
7. cuFFT (`fft2` / `ifft2` round-trip)
8. cuSPARSE (`BCOO` sparse matmul)
9. Transformer BF16 scaled dot-product attention + GELU MLP fusion (`(4, 8, 256, 64)`)
10. 8192 x 8192 MatMul throughput benchmark (20 timed iterations after warmup):

| Build Profile | Runtime Mode | CUDA / cuDNN Used | FP32 | BF16 | FP16 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Portable Release (`0.12.1`)** | Mode A: `[with-cuda]` PyPI | `13.5.76` / `9.29.0.40` | `9.38 ms` (**117.3 TFLOPS**) | `4.74 ms` (**232.2 TFLOPS**) | `4.74 ms` (**232.0 TFLOPS**) |
| **Portable Release (`0.12.1`)** | Mode B1: Local Baseline | `13.0.0` / `9.12.0` | `9.60 ms` (**114.5 TFLOPS**) | `4.69 ms` (**234.3 TFLOPS**) | `4.85 ms` (**226.6 TFLOPS**) |
| **Portable Release (`0.12.1`)** | Mode B2: Local Forward-Compat | `13.5.0` / `9.28.1` | `9.34 ms` (**117.7 TFLOPS**) | `4.62 ms` (**238.0 TFLOPS**) | `4.76 ms` (**231.0 TFLOPS**) |
| **Workstation (`win_cuda_5090_9950x`)** | `[with-cuda]` PyPI | `13.5.76` / `9.29.0.40` | `9.52 ms` (**115.6 TFLOPS**) | `4.70 ms` (**234.1 TFLOPS**) | `4.78 ms` (**230.2 TFLOPS**) |
| **Workstation (`win_cuda_5090_9950x`)** | Local Toolkit | `13.5.0` / `9.28.1` | `9.38 ms` (**117.2 TFLOPS**) | `4.68 ms` (**234.9 TFLOPS**) | `4.81 ms` (**228.6 TFLOPS**) |

*(DLL loading verified via Win32 `CreateToolhelp32Snapshot`: Mode A loaded CUDA/cuDNN/CUPTI exclusively from `site-packages\nvidia\cu13\bin\x86_64` and `site-packages\nvidia\cudnn\bin`; Mode B1 loaded `cublas64_13.dll`, `cufft64_12.dll`, `cusolver64_12.dll`, `cusparse64_12.dll`, `nvrtc64_130_0.dll`, `nvJitLink_130_0.dll` from `C:\tf\cuda_13.0.0\bin\x64`, `cupti64_2025.3.0.dll` from `C:\tf\cuda_13.0.0\lib`, and `cudnn64_9.dll` from `C:\tf\cudnn_9.12.0\bin`; Mode B2 loaded `cupti64_13.dll` from `C:\tf\cuda\lib\x64` and `cudnn64_9.dll` from `C:\tf\cudnn\bin\x64`.)*

---

## Technical Deep-Dive: Issues Solved in This Port

### 1. Stock PyPI `jax` + `jaxlib` Drop-In Bridge (`jax_plugins/cuda/`, `jax/`, `jaxlib/tools/`)
- **Windows PJRT Loading without Modified `jaxlib` (`jax_plugins/cuda/__init__.py`):** Stock PyPI `jaxlib==0.12.1` on Windows does not implement `pjrt::LoadPjrtPlugin` (`dlopen`). On `sys.platform == 'win32'`, `initialize()` loads `xla_cuda_plugin.dll` via `ctypes.CDLL`, calls `GetPjrtApi()`, wraps the `PJRT_Api*` pointer in a `"pjrt_c_api"` `PyCapsule` via `ctypes.pythonapi.PyCapsule_New`, registers it via `xb.register_plugin('cuda', priority=500, c_api=c_api, options=options)`, and registers the CUDA plugin profiler via `_profiler.register_plugin_profiler(c_api)`.
- **GPU Discovery (`jax_plugins/cuda/__init__.py` & `jax/_src/hardware_utils.py`):** Stock `has_visible_nvidia_gpu()` checks Linux `/dev/nvidia*` paths. `initialize()` dynamically overrides `jax._src.hardware_utils.has_visible_nvidia_gpu` using `cuda_versions.cuda_device_count()` / `nvcuda.dll` so unmodified PyPI `jax` discovers NVIDIA GPUs on Windows; `jax/_src/hardware_utils.py` also directly queries `nvcuda.dll` (`cuInit(0)` / `cuDeviceGetCount`) for source builds.
- **Unified Windows DLL Directory Registration (`jax_plugins/cuda/__init__.py` & `jaxlib/tools/build_gpu_kernels_wheel.py`):** Both `jax_plugins.xla_cuda13` and `jax_cuda13_plugin` register candidate DLL paths via `os.add_dll_directory()` and deduplicated `PATH` prepend in order:
  1. `JAX_CUDA_DLL_DIRECTORIES` (explicit `;`-separated override)
  2. Sibling `site-packages/nvidia/` (`cu13/bin/x86_64`, `cu13/bin`, `cudnn/bin/x64`, `cudnn/bin`, plus per-component `bin/` dirs)
  3. `LOCAL_CUDA_PATH` / `CUDA_PATH` / `CUDA_TOOLKIT_PATH` (`bin/x64`, `bin`, `lib/x64`, `lib`, `extras/CUPTI/lib64` — where `"lib"` catches CUDA `13.0.0`'s `lib\cupti64_2025.3.0.dll`)
  4. `LOCAL_CUDNN_PATH` / `CUDNN_PATH` (`bin/x64`, `bin/*/x64`, `bin`, `lib/x64`)
- **Wheel Packaging & `[with-cuda]` Markers (`jax_plugins/cuda/BUILD.bazel`, `setup.py`, `plugin_setup.py`, `jaxlib/tools/build_gpu_plugin_wheel.py`, `jaxlib/jax.bzl`):** Added `("Windows", "AMD64", "cuda"): ("win", "amd64")` to `PLATFORM_TAGS_DICT`, exported `GetPjrtApi`, `MosaicGpuCompile`, `MosaicGpuUnload` via `gpu_plugin.def`, packaged `xla_cuda_plugin.dll` on Windows, enabled `nvidia-*` `[with-cuda]` dependencies on `win32`, and gated Linux-only `nvidia-nccl-cu13` and `nvidia-nvshmem-cu13` with `sys_platform == "linux"`.

### 2. Hybrid `clang-cl` + `nvcc` Toolchain (`third_party/rules_ml_toolchain/windows_cuda.patch`, `.bazelrc`)
- **Windows CUDA/cuDNN/LLVM Discovery (`gpu/cuda/cuda_configure.bzl`, `gpu/nvidia_common_rules.bzl`):** Discovers `LOCAL_CUDA_PATH` / `CUDA_PATH` / `CUDA_TOOLKIT_PATH`, `LOCAL_CUDNN_PATH` / `CUDNN_PATH`, and `TF_LLVM_PATH` / `LLVM_PATH` / `BAZEL_LLVM`, adds CUDA `13.5` -> PTX `9.5` version mappings in `cuda_redist_versions.bzl`, supports `bin/x64` & `lib` redist layouts, stubs Linux-only `nvidia_nvshmem` / `nccl` on Windows, and routes `.cu.cc` compilation through `msvc_wrapper_for_nvcc.py.tpl` + `nvcc.exe` (`-ccbin cl.exe /Zc:preprocessor`) while host C++ compiles with `clang-cl`.
- **CCCL `3.4.0` vs. CUDA `13.0.0` Bundled CCCL:** Removed the `LOCAL_CCCL_PATH -> LOCAL_CUDA_PATH` fallback in `gpu/nvidia_common_rules.bzl`'s `_get_local_redist_path` so `@cuda_cccl` always uses XLA's pinned upstream `CCCL 3.4.0` headers (required by RMM `26.02` >= 3.1 check even when building against CUDA `13.0.0`'s toolkit).
- **XNNPACK AVX-512 Win64 ABI Memory Spike:** `.bazelrc` keeps `--define=xnn_enable_avx512vnnigfni=false --define=xnn_enable_avx512vnni=false --define=xnn_enable_avx512skx=false` under `win_cuda_clang` to avoid LLVM 22 register-allocation OOMs on Win64 ABI vector-heavy quantized microkernels.

### 3. Windows `ptxas` STDOUT Diagnostics & Cross-Version CUDA 13 Runtime (`third_party/xla/windows_cuda.patch`)
- **`ptxas.exe` STDOUT vs. STDERR on Windows (`subprocess_compilation_provider.cc`, `subprocess_compilation.cc`):** On Windows, `ptxas.exe --input-as-string ".version 99.99"` prints `Unsupported .version 99.99; current version is '9.0'` (and compilation errors/logs) to **`STDOUT`**, leaving **`STDERR` empty**. XLA previously piped only `CHAN_STDERR`, causing `GetLatestPtxIsaVersionImpl` to fail parsing `ptxas` version on Windows and fall back to PTX `9.5.0` — which broke CUDA `13.0.0`'s `ptxas` (max PTX `9.0`). Piping both `CHAN_STDOUT` and `CHAN_STDERR` in `GetLatestPtxIsaVersionImpl` and via `CommunicateCombinedOutput` across `CompileGpuAsmUsingPtxAs`, `BundleGpuAsmUsingFatbin`, and `LinkUsingNvlink` restores exact PTX version detection across CUDA `13.0`–`13.5`.
- **Version-Agnostic CUPTI Delay-Load (`nvidia_common_rules.bzl`, `dso_loader.cc`):** CUDA `13.0`–`13.4` ship date-versioned `cupti64_YYYY.M.P.dll` (e.g. `cupti64_2025.3.0.dll`) while `13.5+` and PyPI `nvidia-cuda-cupti` ship `cupti64_13.dll`. Attaching `/DELAYLOAD:<cupti_dll>` + `/DEFAULTLIB:delayimp.lib` in `cuda_cupti` and registering `__pfnDliNotifyHook2 = WinCuptiDelayLoadHook` in `dso_loader.cc` (paired with `FindAnyWinCuptiDsoHandle()` `PATH` wildcard scanning for `cupti64_*.dll`) makes CUPTI loading seamless across all CUDA 13.x layouts.
- **Mixed-Major Windows `64_` DSO Names & `cuda_root_path` Discovery (`dso_loader.cc`, `load_library.cc`, `cuda_root_path.cc`, `cudnn_api_wrappers.cc`):** Added `GetWinCudaDsoHandle()` mapping `cudart64_13`, `cublas64_13`, `cublasLt64_13`, `cufft64_12`, `cusolver64_12`, `cusparse64_12`, `nvrtc64_130_0`, `nvJitLink_130_0`, `cupti64_*`, and `cudnn64_9`, `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` in `load_library.cc`, `GetModuleHandleExW` module-relative `nvidia/cu13` root resolution in `cuda_root_path.cc`, and `GetProcAddress`-cached `cudnnGetProperty` resolution on Windows.
- **Win32 PJRT Loader & VMM/ELFs (`pjrt_api.cc`, `cuda_device_allocator.cc`, `cuda_elf_utils.h`, `cudart_kernel_registry.cc`, `cuda_diagnostics.cc`):** Implemented `pjrt::LoadPjrtPlugin` with UTF-16 `LoadLibraryExW`, disabled Linux `POSIX_FD` VMM handle queries on `_WIN32` (`FABRIC` kept), and added minimal ELF header struct/constants on `_WIN32`.

### 4. JAX C++ Extensions, RAPIDS (`raft`/`rmm`/`rapids_logger`), Triton, & Abseil (`third_party/absl/nvcc_msvc.patch`, `third_party/xla/windows_cuda.patch`)
- **JAX C++ & Mosaic GPU Windows Port (`jaxlib/cuda/BUILD`, `jaxlib/gpu/hybrid_kernels.cc`, `jaxlib/mosaic/gpu/*`):** Ported `MagmaLookup` in `hybrid_kernels.cc` from `dlopen`/`dlsym`/`dlclose` to Win32 `LoadLibraryA`/`GetModuleHandleA`/`GetProcAddress`/`FreeLibrary`, exported Mosaic symbols via `mosaic_gpu_runtime.def`, stubbed NVSHMEM pointers in `nvshmem.h`, guarded POSIX headers in `custom_call.cc`, and linked `dso_loader` in `jaxlib/cuda/BUILD`.
- **RAPIDS `26.02` & `<version>` Case-Sensitivity (`raft`, `rmm`, `rapids_logger` patches inside `xla/windows_cuda.patch`):** Removed root `VERSION` files (which shadow C++20 `<version>` on NTFS), guarded Linux-only `<execinfo.h>` / `<dlfcn.h>` and `long int` LLP64 specializations, ported ELF visibility macros on `_WIN32`, and added `->template load<ResourceT>()` in `raft/core/resource/custom_resource.hpp` for `nvcc 13.0` dependent template lookup.
- **Triton Clang 22, XLA CUDA/Literal/ProtoDataCompiler, & Abseil `20260526.0`:** Fixed namespace lookup and unsigned partition index in Triton `win_clang22.patch`; replaced `_Alignof`/`absl::bit_cast`/`__device__ constexpr` and designated-initializer `cudaLaunchConfig_t` narrowing in XLA device kernels; used `ctx.configuration.host_path_separator` + shell quoting in `ProtoDataCompiler` (`xla/util/build_defs.bzl`); fixed `HloCustomCallInstruction` hashing and `LiteralBase` `if constexpr` in XLA; and exposed `protected` `Hash`/`Eq`/`Alloc` aliases + qualified `HashStateBase` friends in `third_party/absl/nvcc_msvc.patch` for `nvcc` + MSVC.

---

## Troubleshooting Quick Reference

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| `Python was not found` during Bazel genrule | Git Bash invokes `python3` -> Windows Store alias | Copy `venv313\Scripts\python.exe` to `python3.exe` and prepend `venv313\Scripts` to `PATH` |
| `import jax` fails or misses CUDA plugin inside repo | Running Python with `cwd` inside `repos\jax` | `cd` to `C:\tf\tmp` or any folder outside the repo |
| `backend: cpu` after installing local wheels | `CUDA_PATH` / `CUDNN_PATH` unset (without `[with-cuda]`) or missing `cuda-runtime`/`cudnn` | Either install `jax_cuda13_plugin-...[with-cuda]` or set `CUDA_PATH` & `CUDNN_PATH` |
| `ptxas exited with non-zero error code -1` on CUDA 13.0 | Pre-fix build missed `ptxas.exe` stdout version string | Ensure `third_party/xla/windows_cuda.patch` includes the `subprocess_compilation*.cc` stdout capture fix |
