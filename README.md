# RustingStrata CUDA Backend & Tuned Launcher for Qwen4-35B-A3B

Custom Windows CUDA (`sm_89`) inference setup, source patches, and hardware-aware PowerShell/Batch launchers for running **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`** (`~15.5 GB` MoE + `~21.7 GB` PLE n-gram table) smoothly inside an **8 GB VRAM** GPU with zero Windows WDDM Shared-GPU spillover.

---

## Folder Contents

- **`rustingstrata-prime.exe`** *(default)* — Custom build from `src-repo/` branch `prime-opt` (`13fdfe8`, based on upstream `v1.8.5+` `16f5446`) compiled with `AVX2 + FMA + F16C + AVX-VNNI` and `sm_89` CUDA.
  - Key engine additions in `prime-opt` (`13fdfe8`):
    - Dense-LoRA dynamic chunking & CUDA graphs (`has_routed_expert_lora`, `STRATA_ARENA_MB`) in [`src/gpu_model.rs`](src-repo/src/gpu_model.rs).
    - AVX2 + AVX-VNNI `dpbusd256`, `rows_x8`, `dot8_*` (`IQ2XXS`/`IQ2XS`/`IQ2S`/`IQ3XXS`/`IQ3S`), `dot2_rows_iq3s`, and `iq3s_iq3s` kernels in [`src/cpu_moe.rs`](src-repo/src/cpu_moe.rs).
    - `STRATA_LORA_BAKE_Q8=1` Q8_0 LoRA baking (~582 MiB VRAM saved vs F32) in [`src/weights.rs`](src-repo/src/weights.rs).
    - Windows P-core-first `--pin` ordering (`cpu_worker.rs`), `QR<18>`/`QR<21>` + opt-in `STRATA_CUDA_SPLIT_MOE` (`cuda/`), and `FILE_FLAG_RANDOM_ACCESS` PLE file hints (`gguf.rs`).
- **`rustingstrata-opt.exe`** — Preserved `v1.8.2` optimized build (`src-repo/` branch `backup-v1.8.2-opt`, `075b721`).
- **`rustingstrata-native.exe`** / **`rustingstrata.exe`** — Preserved native & portable stock binaries (`-Binary native` / `-Binary stock`).
- **[`start-qwen4.ps1`](start-qwen4.ps1)** & **[`start-qwen4-help.ps1`](start-qwen4-help.ps1)** — Hardware-aware Windows PowerShell launcher and full CLI reference.
- **[`setup-linux.sh`](setup-linux.sh)** & **[`start-qwen4.sh`](start-qwen4.sh)** — Portable Linux installer (prebuilt release or native `--build-source`, hardware/CUDA diagnostics, model downloader, calibration) and Linux launcher (including CUDA UVA `--kv-host`).
- **`run-qwen4-*.bat`** — One-click Windows shortcuts (personal laptop profiles, legacy presets, `pc-16gb-128k`, and `auto-any-pc`).

---

## Models, LoRA & Optional Downloads

Place all model files inside `..\qwen4\` (or pass `-ModelDir <path>`). Exact Hugging Face sources used by this setup:

| Component | Expected Filename / Path | Size | Hugging Face Source / Direct Download |
| --- | --- | ---: | --- |
| **Main Model Weights** *(required)* | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | ~14.5 GiB | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) ([Direct GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) · base: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) · ref: [`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)) |
| **PLE N-Gram Table** *(required)* | `Qwen4-35B-A3B-ngram-Q8_0.gguf` | ~20.3 GiB | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) ([Direct PLE GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) · also in [`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)) |
| **Uncensored LoRA** *(optional, `-Uncensored`)* | `Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf` | ~200 MB | [`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF`](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF) ([Direct GGUF LoRA](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/resolve/main/lora/Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf)) |
| **Vision Projector** *(optional, `-Vision` / `-VisionGpu`)* | `mmproj-Qwen4-35B-A3B-BF16.gguf` | ~903 MB | [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) ([Direct mmproj](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf)) |
| **DFlash2 Drafter** *(optional, `-DFlash`)* | `dflash2\config.json` + `dflash2\model.safetensors` | ~790 MB | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) ([`config.json`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json), [`model.safetensors`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors)) |

---

## Measured Benchmarks (RTX 4060 Laptop 8 GB + i7-13650HX + 32 GB DDR5-4800)

### 1. Real Multi-Turn Coding Workload (~15K Cold Prompt -> ~18.7K Cached 1,024-Tok Refactor -> ~19K 600-Tok Unit Tests)

All runs below kept Windows PerfMon `total_ded_mib <= 7,373 MiB` (below the RTX 4060 8 GB WDDM spillover cliff at **`~7,570 MiB`**):

| Configuration (`128K`, `turbo3` KV) | GPU Experts | 15K Prefill (T1) | 18.7K Cached pp (T2) | 1K-Tok Decode (T2) | 600-Tok Decode (T3) | 3-Turn Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1.8.2` baseline (`opt`, `chunk 512`, `mtp 3`, `t=10`) | 3,167 | `428.7 tok/s` | `414.9 tok/s` | `53.0 tok/s` | `53.2 tok/s` | `137.5 s` |
| **`prime` default (`c512`, `--prefill-cpu`, `mtp 3`, `t=10`, no `--pin`)** | **3,208** | **`476.9 tok/s`** | **`452.4 tok/s`** | **`55.0 tok/s`** | **`56.4 tok/s`** | **`128.9 s`** |
| **`prime -Chunk dynamic` (`CHUNK_MAX=2048`, `mtp 3`, `t=10`, no `--pin`)** | 3,079 | **`671.4 tok/s`** | **`622.6 tok/s`** | **`53.4 tok/s`** | `50.0 tok/s` (`915.1 pp`) | **`105.3 s`** |
| `prime` + `deep-256k -Uncensored` (`Heretic-v3` Q8_0, `c512`, `mtp 3`, `t=10`) | 2,519 | `441.6 tok/s` | `403.5 tok/s` | `40.2 tok/s` | `38.8 tok/s` (`517.4 pp`) | `149.8 s` |

> **Why `--pin` is off by default:** On Intel hybrid P+E CPUs, `--pin` reserves P-core #0 for CUDA and schedules higher worker thread counts onto slow E-cores, adding synchronous barrier stalls every MoE layer. Leaving `--pin` off lets Windows Thread Director keep active work on fast cores and lifted decode from `47.7 -> 55.0 tok/s` (`T3: 50.2 -> 56.4 tok/s`). Passing `--pin` remains opt-in via `-Pin`.

### 2. Long-Context Scaling (256K – 1M Context on 8 GB VRAM)

| Profile | Context & KV | Resident Experts | WDDM Ded (MiB) | Short Warmed Test (4.7K prompt) |
| --- | --- | ---: | ---: | --- |
| `deep-256k` (`--chunk 1024`) | `262,144` `turbo3` | 2,667 | 7,373.7 | `619.5 tok/s` pp / `27.5 tok/s` tg |
| `max-512k` (`--chunk 1024`) | `524,288` `turbo3` | 1,440 | 7,407.5 | `631.8 tok/s` pp / `24.9 tok/s` tg |
| `extreme-768k` (`-KvGrow`) | `786,432` `turbo3` | 2,642 | 6,915.4 | `604.4 tok/s` pp / `29.3 tok/s` tg |
| `extreme-1m` (`-KvGrow`) | `1,048,576` `turbo2` | 2,478 | 6,915.5 | `503.4 tok/s` pp / `26.1 tok/s` tg |

> Note: `STRATA_KV_HOST=all` is **not** available on Windows WDDM because Windows drivers lack CUDA UVA pointer parity (`no UVA` in `src/cuda/mod.rs`). Ultra-long `768K` / `1M` profiles instead use **`STRATA_KV_GROW_MOE=1`** (`-KvGrow`), which starts KV at `2–3 MiB` with `~2,500–2,640` GPU experts and expands KV on demand.

---

## Quick Start & Shortcuts

Double-click or run from PowerShell (`http://127.0.0.1:8080/v1` — serves OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and built-in Web UI):

| Shortcut | Target Profile | Best For |
| --- | --- | --- |
| [`run-qwen4-prime-128k.bat`](run-qwen4-prime-128k.bat) | `agent-128k` | Daily 128K coding (`3,208` experts, fastest sustained decode) |
| [`run-qwen4-prime-256k.bat`](run-qwen4-prime-256k.bat) | `deep-256k` | Long 256K agent sessions |
| [`run-qwen4-prime-256k-uncensored.bat`](run-qwen4-prime-256k-uncensored.bat) | `deep-256k -Uncensored` | 256K + Heretic-v3 Q8_0 LoRA |
| [`run-qwen4-prime-512k.bat`](run-qwen4-prime-512k.bat) | `max-512k` | 512K single-pass codebase context |
| [`run-qwen4-prime-1m.bat`](run-qwen4-prime-1m.bat) | `extreme-1m` | Up to 1M tokens via dynamic KV growth |
| [`run-qwen4-16gb-pc.bat`](run-qwen4-16gb-pc.bat) | `pc-16gb-128k` | **Desktop RTX 4060 8 GB + i5 13th Gen 10c + 16 GB RAM** |
| [`run-qwen4-any-pc.bat`](run-qwen4-any-pc.bat) | `auto-any-pc` | **General portable launcher for any Windows NVIDIA PC** |
| [`run-qwen4-help.bat`](run-qwen4-help.bat) | `-Help` | Print full CLI options & flags |

For maximum prefill throughput on large codebases (`671–915 tok/s` pp, `53.4 tok/s` tg):

```powershell
.\start-qwen4.ps1 -Profile agent-128k -Chunk dynamic
```

---

## Using on a Desktop RTX 4060 (8 GB) + Intel i5 13th Gen (10 Cores) + 16 GB RAM

### Does `rustingstrata-prime.exe` work on that PC?

**Yes — `rustingstrata-prime.exe` is the best backend for this PC, and works natively without recompiling:**

- **GPU (`RTX 4060 Desktop 8 GB`):** Uses the exact same **Ada Lovelace `sm_89`** architecture and 8 GB GDDR6 capacity as the RTX 4060 Laptop (`8,188 MiB`). The same WDDM spillover guard (`targetDedMB <= 7,350 MiB` based on live `nvidia-smi` free/used VRAM) applies automatically, leaving ~2,800–3,200 hot experts in VRAM at `128K turbo3`.
- **CPU (`Intel i5 13th Gen, 10 physical cores = 6P + 4E`):** Shares the exact same Raptor Lake x86-64 ISA (`AVX2 + FMA + F16C + AVX-VNNI`, no AVX-512), so the compiled `dot8` and AVX-VNNI kernels run natively at full speed.
- **Why RustingStrata beats `llama.cpp` on 16 GB RAM:** Standard `llama.cpp` workflows struggle when combined MoE weights (`15.5 GB`) + Qwen4 PLE n-gram table (`21.7 GB`) exceed physical RAM. RustingStrata maps both read-only via Windows OS page cache (`FILE_FLAG_RANDOM_ACCESS` for unpreloaded PLE, `FILE_FLAG_SEQUENTIAL_SCAN` otherwise) and caches hot experts inside 8 GB VRAM.

> **Important 16 GB RAM Requirements & Trade-Offs:**
> 1. **Fast NVMe SSD required:** Because `15.5 GB` (model) + `21.7 GB` (n-gram table) exceed 16 GB RAM, cold turns and rare n-gram misses demand-page from your SSD. Avoid HDDs or SATA SSDs for the `qwen4/` folder.
> 2. **Use [`run-qwen4-16gb-pc.bat`](run-qwen4-16gb-pc.bat) (`-Profile pc-16gb-128k`), NOT `agent-128k`:** It enforces `--cache-ram 0` (stops prompt cache RAM from evicting mmap'd model pages), `--ram-margin 2560`, and `--threads 8` (2 cores left free for Windows + NVMe I/O + CUDA).
> 3. **Do not pass `-Arena`** (`16 GB` RAM cannot pin `14.8 GB` weights) and **avoid `-Vision`** when other apps are open (`start-qwen4.ps1` prints a warning if RAM <= 18 GB).

### Running on Older CPUs or Any Other Windows NVIDIA PC

- **Portable GPU/CPU/RAM Auto-Detection (`auto-any-pc`):** [`run-qwen4-any-pc.bat`](run-qwen4-any-pc.bat) inspects physical CPU cores, system RAM (`<=18 GB`, `18–36 GB`, `>36 GB`), and GPU VRAM tier (`<=6 GB`, `8 GB`, `12 GB`, `16 GB`, `24 GB+`) at launch.
- **Pre-AVX-VNNI CPUs (Intel <= 11th Gen, AMD Ryzen <= 5000 / Zen 3):** `rustingstrata-prime.exe` requires `AVX-VNNI`. On older CPUs, run the universal portable binary instead:
  ```powershell
  .\start-qwen4.ps1 -Profile auto-any-pc -Binary stock
  ```

### Installing on Another Windows PC (Prerequisites)

Clone this repository and download the compiled Windows CUDA binaries from the [v1.8.5-prime GitHub Release](https://github.com/birdbox219/PAWNUP/releases/tag/v1.8.5-prime) (verify via `SHA256SUMS.txt` or `gh release download v1.8.5-prime`), then place the files from [Models, LoRA & Optional Downloads](#models-lora--optional-downloads) into `..\qwen4\` (or pass `-ModelDir <path>`):

1. **NVIDIA GPU Driver** (`nvcuda.dll`).
2. **NVIDIA CUDA Toolkit 12.x or 13.x** (`nvrtc64_120_0.dll` or `nvrtc64_130_0.dll` — `start-qwen4.ps1` auto-discovers installed `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin*`).
3. **Microsoft Visual C++ 2015–2022 Redistributable (x64)** (`VCRUNTIME140.dll`).
4. **Calibrate once on the target machine** (so routing/short thresholds match its exact hardware):
   ```powershell
   .\rustingstrata-prime.exe calibrate --model "..\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" --ple "..\qwen4\Qwen4-35B-A3B-ngram-Q8_0.gguf" --gpu --backend cuda --ctx 131072 --kv turbo3 --prefill-cpu --threads 8 --minutes 4 --samples 10 --pretty
   ```

---

## Linux Quick Start (`setup-linux.sh` & `start-qwen4.sh`)

```bash
git clone https://github.com/birdbox219/PAWNUP.git
cd PAWNUP
chmod +x setup-linux.sh start-qwen4.sh

# 1. Inspect CPU SIMD, RAM, GPU VRAM, CUDA libnvrtc.so, and hugepages
./setup-linux.sh --check-only

# 2. Install prebuilt Linux x86_64 release + download Qwen4 GGUF + PLE weights (~35 GiB)
./setup-linux.sh --prebuilt --download-models

# Or compile natively with RUSTFLAGS="-C target-cpu=native" (needs rustc >= 1.95) + calibrate:
./setup-linux.sh --build-source --download-models --uncensored --calibrate
```

Launch with automatic hardware detection (`--profile auto-any-pc`, default) or the dedicated 16 GB desktop profile (`--profile pc-16gb-128k`):

```bash
./start-qwen4.sh --profile auto-any-pc
./start-qwen4.sh --profile pc-16gb-128k
```

- **Linux-only `--kv-host` (CUDA UVA):** Unlike Windows WDDM, Linux NVIDIA drivers expose Unified Virtual Addressing (`host == dev` pointers), so `--kv-host` (`STRATA_KV_HOST=all`) works natively on Linux to offload KV cache to host RAM (with 2 MB Transparent Huge Pages) and pack extra experts into VRAM:
  ```bash
  ./start-qwen4.sh --profile deep-256k --kv-host
  ```

---

## Launcher Parameters

| Flag | Default | Description |
| --- | --- | --- |
| `-Profile` | `fast-64k` | `fast-64k`, `agent-128k`, `agent-128k-q8`, `deep-256k`, `ultra-384k`, `max-512k`, `extreme-768k`, `extreme-1m`, `pc-16gb-128k`, `auto-any-pc` |
| `-Binary` | `prime` | `prime`, `opt`, `native`, `stock` (legacy flags guarded automatically when not `prime`) |
| `-ModelDir` | `..\qwen4` | Custom folder containing model GGUFs, PLE n-gram table, optional LoRA / `mmproj` / `dflash2` |
| `-Chunk` | `512` | `512` (max GPU experts & decode), `1024`, `2048`, `4096`, or `dynamic` (`STRATA_CHUNK_MAX=2048`) |
| `-Mtp` / `-NoMtp` | `3` | MTP draft depth (`3` default; `-NoMtp` omits `--spec-type ngram-mod` to prevent +860 MB scratch bloat) |
| `-NoPrefillCpu` | off | Opt out of `--prefill-cpu` |
| `-Pin` | off | Opt into `--pin` (disabled by default on hybrid CPUs) |
| `-KvGrow` / `-NoKvGrow` | auto on `768k`/`1m` | Dynamic VRAM KV growth (`STRATA_KV_GROW_MOE=1`) |
| `-Uncensored` | off | Load `Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf` baked `Q8_0` |
| `-Vision` / `-VisionGpu` | off | Load `mmproj-Qwen4-35B-A3B-BF16.gguf` on CPU/RAM (`0` VRAM) or GPU on-demand |
| `-DFlash` | off | Enable `qwen4\dflash2` FlashCascade drafter |
| `-Turbo` | off | Opt into `--tail-skip 6` |
| `-DryRun` | off | Print resolved environment variables and exact command line without launching |
