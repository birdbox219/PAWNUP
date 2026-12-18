#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="auto-any-pc"
PORT=8080
LISTEN_HOST="127.0.0.1"
BINARY=""
BACKEND="cuda"
MODEL_DIR=""

CHUNK=""
MTP=-1
NO_MTP=0
NO_PREFILL_CPU=0
PIN=0
KV_GROW=""
KV_HOST=0
DFLASH=0
TURBO=0
ARENA=0
NO_FULL_VRAM=0
FULL_VRAM=0

UNCENSORED=0
LORA=""
LORA_SCALE="1.0"
LORA_BAKE_F32=0

VISION=0
VISION_GPU=0
MMPROJ=""
VISION_MAX_TOKENS=0

THREADS=0
CTX_SIZE=0
KV_TYPE=""
VRAM_HEADROOM_MB=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./start-qwen4.sh [options] [-- extra-backend-args...]

Linux hardware-aware launcher for Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS on RustingStrata.

Profiles (--profile):
  auto-any-pc     Hardware auto-detect (CPU cores, RAM, VRAM tier) [default]
  pc-16gb-128k    Desktop RTX 4060 8GB + i5 13th Gen 10c + 16GB RAM (cache-ram=0, ram-margin=2560)
  fast-64k        64K  q8      chunk 512, mtp 3
  agent-128k     128K  turbo3  chunk 512, mtp 3 (opt-in --chunk dynamic sets CHUNK_MAX=2048)
  agent-128k-q8  128K  q8      high-precision KV, chunk 512, mtp 3
  deep-256k      256K  turbo3  chunk 512, mtp 3
  ultra-384k     384K  turbo3  chunk 512, mtp 3
  max-512k       512K  turbo3  chunk 512, mtp 3
  extreme-768k   768K  turbo3  KvGrow auto-enabled
  extreme-1m       1M  turbo2  KvGrow auto-enabled

Options:
  --profile <name>          Profile name above (default: auto-any-pc)
  --port <int>              HTTP port (default: 8080)
  --host <addr>             Listen host (default: 127.0.0.1)
  --model-dir <path>        Directory holding Qwen4 GGUF + ngram + LoRA/mmproj (default: ../qwen4)
  --binary <path|name>      Path or binary name (auto-detects rustingstrata-prime / rustingstrata-linux / rustingstrata)
  --backend <cuda|vulkan|hip>  Compute backend (default: cuda)
  --chunk <N|dynamic>       Prefill chunk size (dynamic sets STRATA_CHUNK_MAX=2048)
  --mtp <int> / --no-mtp    MTP draft depth (default: 3) or disable
  --threads <int>           CPU worker threads
  --ctx <int>               Override context length
  --kv <type>               Override KV cache type (turbo3, q8, q4, turbo2, ...)
  --kv-grow / --no-kv-grow  Enable/disable STRATA_KV_GROW_MOE=1
  --kv-host                 Linux CUDA UVA: set STRATA_KV_HOST=all (defaults --kv q4 if unset)
  --no-prefill-cpu          Disable --prefill-cpu
  --pin                     Enable --pin (off by default on hybrid P+E CPUs)
  --uncensored              Load Heretic-v3 uncensored LoRA (baked Q8_0)
  --lora <path[:scale]>     Custom LoRA path or spec
  --lora-scale <float>      LoRA scale (default: 1.0)
  --lora-bake-f32           Bake LoRA in F32 instead of Q8_0
  --vision                  Enable CPU/RAM vision offload (0 VRAM)
  --vision-gpu              Enable GPU vision on-demand
  --mmproj <path>           Custom mmproj file
  --vision-max-tokens <int> Set STRATA_IMAGE_MAX_TOKENS
  --dflash                  Enable Qwen4-35B-A3B DFlash2 drafter
  --turbo                   Enable --tail-skip 6
  --arena                   Enable --arena RAM pinning (needs >16.5 GiB free RAM)
  --full-vram / --no-full-vram  Force / disable dynamic nvidia-smi STRATA_EXPERT_MB budget
  --vram-headroom-mb <int>  Extra VRAM safety margin in MiB
  --dry-run                 Print resolved env + command without starting server
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)            PROFILE="${2:?}"; shift 2 ;;
        --port)               PORT="${2:?}"; shift 2 ;;
        --host)               LISTEN_HOST="${2:?}"; shift 2 ;;
        --model-dir)          MODEL_DIR="${2:?}"; shift 2 ;;
        --binary)             BINARY="${2:?}"; shift 2 ;;
        --backend)            BACKEND="${2:?}"; shift 2 ;;
        --chunk)              CHUNK="${2:?}"; shift 2 ;;
        --mtp)                MTP="${2:?}"; shift 2 ;;
        --no-mtp)             NO_MTP=1; shift ;;
        --threads)            THREADS="${2:?}"; shift 2 ;;
        --ctx)                CTX_SIZE="${2:?}"; shift 2 ;;
        --kv)                 KV_TYPE="${2:?}"; shift 2 ;;
        --kv-grow)            KV_GROW=1; shift ;;
        --no-kv-grow)         KV_GROW=0; shift ;;
        --kv-host)            KV_HOST=1; shift ;;
        --no-prefill-cpu)     NO_PREFILL_CPU=1; shift ;;
        --pin)                PIN=1; shift ;;
        --uncensored)         UNCENSORED=1; shift ;;
        --lora)               LORA="${2:?}"; shift 2 ;;
        --lora-scale)         LORA_SCALE="${2:?}"; shift 2 ;;
        --lora-bake-f32)      LORA_BAKE_F32=1; shift ;;
        --vision)             VISION=1; shift ;;
        --vision-gpu)         VISION_GPU=1; shift ;;
        --mmproj)             MMPROJ="${2:?}"; shift 2 ;;
        --vision-max-tokens)  VISION_MAX_TOKENS="${2:?}"; shift 2 ;;
        --dflash)             DFLASH=1; shift ;;
        --turbo)              TURBO=1; shift ;;
        --arena)              ARENA=1; shift ;;
        --full-vram)          FULL_VRAM=1; shift ;;
        --no-full-vram)       NO_FULL_VRAM=1; shift ;;
        --vram-headroom-mb)   VRAM_HEADROOM_MB="${2:?}"; shift 2 ;;
        --dry-run)            DRY_RUN=1; shift ;;
        -h|--help)            usage; exit 0 ;;
        --)                   shift; EXTRA_ARGS+=("$@"); break ;;
        *)                    echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

# Auto-discover NVRTC shared library on Linux when using CUDA backend.
find_nvrtc_dir() {
    local found=""
    if command -v ldconfig >/dev/null 2>&1; then
        found="$(ldconfig -p 2>/dev/null | awk '/libnvrtc\.so/{print $NF; exit}' || true)"
        if [[ -n "${found}" && -e "${found}" ]]; then
            dirname "${found}"
            return 0
        fi
    fi
    local dir
    for dir in /usr/local/cuda/lib64 /usr/local/cuda-*/lib64 /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib /opt/cuda/lib64; do
        if compgen -G "${dir}/libnvrtc.so*" >/dev/null 2>&1; then
            echo "${dir}"
            return 0
        fi
    done
    return 1
}

if [[ "${BACKEND}" == "cuda" ]]; then
    NVRTC_DIR="$(find_nvrtc_dir || true)"
    if [[ -n "${NVRTC_DIR}" && ":${LD_LIBRARY_PATH:-}:" != *":${NVRTC_DIR}:"* ]]; then
        export LD_LIBRARY_PATH="${NVRTC_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
fi

# Locate executable.
EXE_PATH=""
if [[ -n "${BINARY}" ]]; then
    if [[ -x "${BINARY}" || -f "${BINARY}" ]]; then
        EXE_PATH="${BINARY}"
    elif [[ -x "${SCRIPT_DIR}/${BINARY}" ]]; then
        EXE_PATH="${SCRIPT_DIR}/${BINARY}"
    elif command -v "${BINARY}" >/dev/null 2>&1; then
        EXE_PATH="$(command -v "${BINARY}")"
    else
        echo "Backend executable not found: ${BINARY}" >&2
        exit 1
    fi
else
    for cand in \
        "${SCRIPT_DIR}/rustingstrata-prime" \
        "${SCRIPT_DIR}/rustingstrata-linux" \
        "${SCRIPT_DIR}/rustingstrata" \
        "$(command -v rustingstrata 2>/dev/null || true)"; do
        if [[ -n "${cand}" && -x "${cand}" ]]; then
            EXE_PATH="${cand}"
            break
        fi
    done
    if [[ -z "${EXE_PATH}" ]]; then
        echo "No RustingStrata binary found in ${SCRIPT_DIR} or PATH. Run ./setup-linux.sh first." >&2
        exit 1
    fi
fi

RESOLVED_MODEL_DIR="${MODEL_DIR:-${ROOT_DIR}/qwen4}"
MODEL_PATH="${RESOLVED_MODEL_DIR}/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE_PATH="${RESOLVED_MODEL_DIR}/Qwen4-35B-A3B-ngram-Q8_0.gguf"
DEFAULT_LORA_PATH="${RESOLVED_MODEL_DIR}/Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf"
DEFAULT_MMPROJ_PATH="${RESOLVED_MODEL_DIR}/mmproj-Qwen4-35B-A3B-BF16.gguf"
DEFAULT_DFLASH_PATH="${RESOLVED_MODEL_DIR}/dflash2"

if [[ "${DRY_RUN}" -eq 0 ]]; then
    [[ -f "${MODEL_PATH}" ]] || { echo "Model file not found: ${MODEL_PATH}" >&2; exit 1; }
    [[ -f "${PLE_PATH}" ]]   || { echo "PLE n-gram file not found: ${PLE_PATH}" >&2; exit 1; }
fi

# Query physical cores, RAM, and GPU VRAM.
PHYS_CORES=6
if command -v lscpu >/dev/null 2>&1; then
    c_per_s="$(lscpu | awk -F: '/Core\(s\) per socket/{gsub(/[^0-9]/,"",$2); print $2; exit}' || true)"
    sockets="$(lscpu | awk -F: '/Socket\(s\)/{gsub(/[^0-9]/,"",$2); print $2; exit}' || true)"
    if [[ -n "${c_per_s}" && -n "${sockets}" && "${c_per_s}" -gt 0 && "${sockets}" -gt 0 ]]; then
        PHYS_CORES=$((c_per_s * sockets))
    elif command -v nproc >/dev/null 2>&1; then
        PHYS_CORES="$(nproc)"
    fi
elif command -v nproc >/dev/null 2>&1; then
    PHYS_CORES="$(nproc)"
fi

RAM_TOTAL_MIB=16384
RAM_FREE_MIB=12288
if [[ -r /proc/meminfo ]]; then
    t_kb="$(awk '/MemTotal:/{print $2; exit}' /proc/meminfo || echo 16777216)"
    a_kb="$(awk '/MemAvailable:/{print $2; exit}' /proc/meminfo || true)"
    if [[ -z "${a_kb}" || "${a_kb}" == "0" ]]; then
        a_kb="$(awk '/MemFree:/{print $2; exit}' /proc/meminfo || echo 12582912)"
    fi
    RAM_TOTAL_MIB=$((t_kb / 1024))
    RAM_FREE_MIB=$((a_kb / 1024))
fi
RAM_TOTAL_GIB="$(awk -v m="${RAM_TOTAL_MIB}" 'BEGIN{printf "%.2f", m/1024}')"
RAM_FREE_GIB="$(awk -v m="${RAM_FREE_MIB}" 'BEGIN{printf "%.2f", m/1024}')"

VRAM_TOTAL_MIB=0
VRAM_USED_MIB=0
VRAM_FREE_MIB=0
if command -v nvidia-smi >/dev/null 2>&1; then
    nv_line="$(nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
    if [[ -n "${nv_line}" ]]; then
        VRAM_TOTAL_MIB="$(echo "${nv_line}" | awk -F',' '{gsub(/[^0-9]/,"",$1); print $1+0}')"
        VRAM_USED_MIB="$(echo "${nv_line}" | awk -F',' '{gsub(/[^0-9]/,"",$2); print $2+0}')"
        VRAM_FREE_MIB="$(echo "${nv_line}" | awk -F',' '{gsub(/[^0-9]/,"",$3); print $3+0}')"
    fi
fi

# Thread & RAM defaults.
AUTO_THREADS=$(( PHYS_CORES <= 6 ? (PHYS_CORES > 4 ? PHYS_CORES - 1 : 4) : (PHYS_CORES <= 10 ? PHYS_CORES - 2 : (PHYS_CORES - 4 < 12 ? PHYS_CORES - 4 : 12)) ))
PC16_THREADS=$(( PHYS_CORES - 2 ))
[[ "${PC16_THREADS}" -lt 4 ]] && PC16_THREADS=4
[[ "${PC16_THREADS}" -gt 8 ]] && PC16_THREADS=8

EFF_VRAM="${VRAM_TOTAL_MIB}"
[[ "${EFF_VRAM}" -le 0 ]] && EFF_VRAM=8188

case "${PROFILE}" in
    fast-64k)       P_CTX=65536;   P_KV="q8";     P_CHUNK="512"; P_MTP=3; P_GROW=0; MODE_THREADS=10 ;;
    agent-128k)     P_CTX=131072;  P_KV="turbo3"; P_CHUNK="512"; P_MTP=3; P_GROW=0; MODE_THREADS=10 ;;
    agent-128k-q8)  P_CTX=131072;  P_KV="q8";     P_CHUNK="512"; P_MTP=3; P_GROW=0; MODE_THREADS=10 ;;
    deep-256k)      P_CTX=262144;  P_KV="turbo3"; P_CHUNK="512"; P_MTP=3; P_GROW=0; MODE_THREADS=10 ;;
    ultra-384k)     P_CTX=393216;  P_KV="turbo3"; P_CHUNK="512"; P_MTP=3; P_GROW=0; MODE_THREADS=10 ;;
    max-512k)       P_CTX=524288;  P_KV="turbo3"; P_CHUNK="512"; P_MTP=3; P_GROW=0; MODE_THREADS=10 ;;
    extreme-768k)   P_CTX=786432;  P_KV="turbo3"; P_CHUNK="512"; P_MTP=3; P_GROW=1; MODE_THREADS=10 ;;
    extreme-1m)     P_CTX=1048576; P_KV="turbo2"; P_CHUNK="512"; P_MTP=3; P_GROW=1; MODE_THREADS=10 ;;
    pc-16gb-128k)   P_CTX=131072;  P_KV="turbo3"; P_CHUNK="512"; P_MTP=3; P_GROW=0; MODE_THREADS="${PC16_THREADS}" ;;
    auto-any-pc)
        MODE_THREADS="${AUTO_THREADS}"
        if [[ "${EFF_VRAM}" -ge 22000 ]]; then
            P_CTX=262144; P_KV="q8";     P_CHUNK="2048"; P_MTP=3; P_GROW=0
        elif [[ "${EFF_VRAM}" -ge 14000 ]]; then
            P_CTX=262144; P_KV="turbo3"; P_CHUNK="1024"; P_MTP=3; P_GROW=0
        elif [[ "${EFF_VRAM}" -ge 10000 ]]; then
            P_CTX=131072; P_KV="turbo3"; P_CHUNK="1024"; P_MTP=3; P_GROW=0
        elif [[ "${EFF_VRAM}" -ge 7500 ]]; then
            P_CTX=131072; P_KV="turbo3"; P_CHUNK="512";  P_MTP=3; P_GROW=0
        else
            P_CTX=65536;  P_KV="turbo3"; P_CHUNK="512";  P_MTP=1; P_GROW=1
        fi
        ;;
    *) echo "Unknown profile: ${PROFILE}" >&2; usage; exit 1 ;;
esac

if [[ "${PROFILE}" == "pc-16gb-128k" || "${RAM_TOTAL_MIB}" -le 18432 ]]; then
    RAM_MARGIN=2560
    CACHE_RAM=0
elif [[ "${RAM_TOTAL_MIB}" -le 36864 ]]; then
    if [[ "${RAM_FREE_MIB}" -ge 22528 ]]; then
        RAM_MARGIN=1024; CACHE_RAM=1536
    elif [[ "${RAM_FREE_MIB}" -ge 14336 ]]; then
        RAM_MARGIN=2048; CACHE_RAM=512
    else
        RAM_MARGIN=2048; CACHE_RAM=0
    fi
else
    RAM_MARGIN=1024; CACHE_RAM=2048
fi

FINAL_CTX=$(( CTX_SIZE > 0 ? CTX_SIZE : P_CTX ))
FINAL_CHUNK="${CHUNK:-${P_CHUNK}}"
FINAL_THREADS=$(( THREADS > 0 ? THREADS : MODE_THREADS ))
if [[ "${NO_MTP}" -eq 1 ]]; then
    FINAL_MTP=0
elif [[ "${MTP}" -ge 0 ]]; then
    FINAL_MTP="${MTP}"
else
    FINAL_MTP="${P_MTP}"
fi

if [[ "${KV_HOST}" -eq 1 ]]; then
    FINAL_KV="${KV_TYPE:-q4}"
else
    FINAL_KV="${KV_TYPE:-${P_KV}}"
fi

if [[ -n "${KV_GROW}" ]]; then
    USE_KV_GROW="${KV_GROW}"
elif [[ "${KV_HOST}" -eq 1 ]]; then
    USE_KV_GROW=0
else
    USE_KV_GROW="${P_GROW}"
fi

ENV_LINES=()
if [[ "${KV_HOST}" -eq 1 ]]; then
    export STRATA_KV_HOST="all"
    ENV_LINES+=("STRATA_KV_HOST=all")
else
    unset STRATA_KV_HOST || true
fi

if [[ "${USE_KV_GROW}" -eq 1 ]]; then
    export STRATA_KV_GROW_MOE="1"
    ENV_LINES+=("STRATA_KV_GROW_MOE=1")
else
    unset STRATA_KV_GROW_MOE || true
fi

if [[ "${FINAL_CHUNK}" == "dynamic" ]]; then
    export STRATA_CHUNK_MAX="2048"
    ENV_LINES+=("STRATA_CHUNK_MAX=2048")
else
    unset STRATA_CHUNK_MAX || true
fi

LORA_SPEC=""
if [[ -n "${LORA}" ]]; then
    if [[ "${LORA}" =~ :[0-9.]+$ ]]; then
        LORA_SPEC="${LORA}"
    else
        [[ "${DRY_RUN}" -eq 1 || -f "${LORA}" ]] || { echo "LoRA file not found: ${LORA}" >&2; exit 1; }
        LORA_SPEC="${LORA}:${LORA_SCALE}"
    fi
elif [[ "${UNCENSORED}" -eq 1 ]]; then
    [[ "${DRY_RUN}" -eq 1 || -f "${DEFAULT_LORA_PATH}" ]] || { echo "Uncensored LoRA not found: ${DEFAULT_LORA_PATH}" >&2; exit 1; }
    LORA_SPEC="${DEFAULT_LORA_PATH}:${LORA_SCALE}"
fi

if [[ -n "${LORA_SPEC}" ]]; then
    if [[ "${LORA_BAKE_F32}" -eq 1 ]]; then
        export STRATA_LORA_BAKE_Q8="0"
        ENV_LINES+=("STRATA_LORA_BAKE_Q8=0")
    else
        export STRATA_LORA_BAKE_Q8="1"
        ENV_LINES+=("STRATA_LORA_BAKE_Q8=1")
    fi
fi

MMPROJ_ARG="none"
if [[ "${VISION}" -eq 1 || "${VISION_GPU}" -eq 1 || -n "${MMPROJ}" ]]; then
    MM_PATH="${MMPROJ:-${DEFAULT_MMPROJ_PATH}}"
    [[ "${DRY_RUN}" -eq 1 || -f "${MM_PATH}" ]] || { echo "mmproj file not found: ${MM_PATH}" >&2; exit 1; }
    MMPROJ_ARG="${MM_PATH}"
    if [[ "${VISION_GPU}" -eq 1 ]]; then
        unset STRATA_VISION_CPU || true
    else
        export STRATA_VISION_CPU="1"
        ENV_LINES+=("STRATA_VISION_CPU=1")
    fi
    if [[ "${VISION_MAX_TOKENS}" -gt 0 ]]; then
        export STRATA_IMAGE_MAX_TOKENS="${VISION_MAX_TOKENS}"
        ENV_LINES+=("STRATA_IMAGE_MAX_TOKENS=${VISION_MAX_TOKENS}")
    fi
fi

ARGS=(
    serve
    --model "${MODEL_PATH}"
    --ple "${PLE_PATH}"
    --mmproj "${MMPROJ_ARG}"
    --addr "${LISTEN_HOST}:${PORT}"
    --gpu
    --backend "${BACKEND}"
    --ctx "${FINAL_CTX}"
    --kv "${FINAL_KV}"
    --chunk "${FINAL_CHUNK}"
    --threads "${FINAL_THREADS}"
    --ram-margin "${RAM_MARGIN}"
    --cache-ram "${CACHE_RAM}"
    --preserve-thinking true
)

[[ "${NO_PREFILL_CPU}" -eq 0 ]] && ARGS+=(--prefill-cpu)
[[ "${PIN}" -eq 1 ]]            && ARGS+=(--pin)
[[ "${TURBO}" -eq 1 ]]          && ARGS+=(--tail-skip 6)
[[ -n "${LORA_SPEC}" ]]         && ARGS+=(--lora "${LORA_SPEC}")

if [[ "${DFLASH}" -eq 1 ]]; then
    [[ "${DRY_RUN}" -eq 1 || -d "${DEFAULT_DFLASH_PATH}" ]] || { echo "DFlash2 directory not found: ${DEFAULT_DFLASH_PATH}" >&2; exit 1; }
    ARGS+=(--draft-model "${DEFAULT_DFLASH_PATH}" --spec-type ngram-mod)
    if [[ "${NO_MTP}" -eq 1 ]]; then
        ARGS+=(--mtp 0)
    elif [[ "${MTP}" -ge 0 ]]; then
        ARGS+=(--mtp "${MTP}")
    fi
else
    if [[ "${FINAL_MTP}" -gt 0 ]]; then
        ARGS+=(--spec-type ngram-mod --mtp "${FINAL_MTP}")
    else
        ARGS+=(--mtp 0)
    fi
fi

if [[ "${ARENA}" -eq 1 ]]; then
    if [[ "${RAM_FREE_MIB}" -lt 16896 ]]; then
        echo "[warn] Free RAM (${RAM_FREE_GIB} GiB) is below 16.5 GiB; --arena pins ~14.8 GiB and may swap heavily." >&2
    fi
    ARGS+=(--arena)
fi

# Dynamic Linux CUDA VRAM budgeting (lower overhead than Windows WDDM).
unset STRATA_EXPERT_MB || true
unset STRATA_ARENA_MB || true
VRAM_MODE_LABEL="Standard Margin (default 512 MiB)"

if [[ "${BACKEND}" == "cuda" && "${NO_FULL_VRAM}" -eq 0 && "${VRAM_TOTAL_MIB}" -gt 0 && ( "${USE_KV_GROW}" -eq 0 || "${FULL_VRAM}" -eq 1 ) ]]; then
    case "${FINAL_KV,,}" in
        turbo3)   KV_PER_128K=500 ;;
        turbo3-2) KV_PER_128K=610 ;;
        turbo2)   KV_PER_128K=720 ;;
        turbo4)   KV_PER_128K=680 ;;
        turbo4-3) KV_PER_128K=620 ;;
        turbo4-2) KV_PER_128K=590 ;;
        q8)       KV_PER_128K=1350 ;;
        q4)       KV_PER_128K=700 ;;
        q2)       KV_PER_128K=450 ;;
        f16)      KV_PER_128K=2600 ;;
        *)        KV_PER_128K=720 ;;
    esac

    if [[ "${KV_HOST}" -eq 1 ]]; then
        KV_MB=0
    elif [[ "${USE_KV_GROW}" -eq 1 ]]; then
        KV_MB=4
    else
        KV_MB=$(( KV_PER_128K * FINAL_CTX / 131072 ))
    fi

    case "${FINAL_CHUNK}" in
        512)     PF_MB=214 ;;
        1024)    PF_MB=346 ;;
        2048)    PF_MB=611 ;;
        4096)    PF_MB=1142 ;;
        dynamic) PF_MB=147 ;;
        *)       PF_MB=214 ;;
    esac

    MTP_EXTRA=$(( FINAL_MTP > 1 ? 63 * (FINAL_MTP - 1) : 0 ))
    LORA_EXTRA=0
    if [[ -n "${LORA_SPEC}" ]]; then
        LORA_EXTRA=$(( LORA_BAKE_F32 == 1 ? 652 : 70 ))
    fi
    VISION_EXTRA=$(( VISION_GPU == 1 ? 950 : 0 ))
    DFLASH_EXTRA=$(( DFLASH == 1 ? 460 : 0 ))

    EST_WEIGHTS=$(( 2060 + (220 * FINAL_CTX / 131072) + MTP_EXTRA + PF_MB + KV_MB + LORA_EXTRA + VISION_EXTRA + DFLASH_EXTRA ))
    RESERVE_MIB=$(( VRAM_TOTAL_MIB <= 9000 ? 500 : 650 ))
    TARGET_DED=$(( VRAM_TOTAL_MIB - RESERVE_MIB - VRAM_HEADROOM_MB ))
    EXPERT_BUDGET=$(( TARGET_DED - VRAM_USED_MIB - 250 - EST_WEIGHTS ))
    [[ "${EXPERT_BUDGET}" -lt 256 ]] && EXPERT_BUDGET=256

    if [[ "${FINAL_CHUNK}" == "dynamic" ]]; then
        ARENA_BUDGET=$(( EXPERT_BUDGET > 406 ? EXPERT_BUDGET - 150 : 256 ))
        export STRATA_ARENA_MB="${ARENA_BUDGET}"
        ENV_LINES+=("STRATA_ARENA_MB=${ARENA_BUDGET}")
        VRAM_MODE_LABEL="Linux Dynamic VRAM Cap <= ${TARGET_DED} MiB (STRATA_ARENA_MB=${ARENA_BUDGET}MB, --vram-margin 0)"
    else
        export STRATA_EXPERT_MB="${EXPERT_BUDGET}"
        ENV_LINES+=("STRATA_EXPERT_MB=${EXPERT_BUDGET}")
        VRAM_MODE_LABEL="Linux Dynamic VRAM Cap <= ${TARGET_DED} MiB (STRATA_EXPERT_MB=${EXPERT_BUDGET}MB, --vram-margin 0)"
    fi
    ARGS+=(--vram-margin 0)
elif [[ "${USE_KV_GROW}" -eq 1 ]]; then
    VRAM_MODE_LABEL="Dynamic KV-Grow Safe (STRATA_KV_GROW_MOE=1, default 512 MiB margin)"
fi

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "=================================================================="
echo " Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) - RustingStrata Linux Launcher"
echo "=================================================================="
echo " Binary   : ${EXE_PATH}"
echo " Profile  : ${PROFILE} (ctx=${FINAL_CTX}, kv=${FINAL_KV}, chunk=${FINAL_CHUNK}, mtp=${FINAL_MTP})"
echo " Models   : ${RESOLVED_MODEL_DIR}"
echo " Endpoint : http://${LISTEN_HOST}:${PORT}/v1"
echo " Host     : ${PHYS_CORES} cores (threads=${FINAL_THREADS}), RAM ${RAM_FREE_GIB}/${RAM_TOTAL_GIB} GiB (cache-ram=${CACHE_RAM}MB, ram-margin=${RAM_MARGIN}MB)"
echo " VRAM Mode: ${VRAM_MODE_LABEL}"
echo " Live GPU : ${VRAM_FREE_MIB} MiB free / ${VRAM_TOTAL_MIB} MiB total (${VRAM_USED_MIB} MiB used)"
echo "=================================================================="

if [[ "${DRY_RUN}" -eq 1 ]]; then
    if [[ ${#ENV_LINES[@]} -gt 0 ]]; then
        echo "[DryRun] Env: ${ENV_LINES[*]}"
    fi
    echo "[DryRun] Command:"
    printf '%q ' "${EXE_PATH}" "${ARGS[@]}"
    printf '\n'
    exit 0
fi

exec "${EXE_PATH}" "${ARGS[@]}"
