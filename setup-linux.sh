#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_MODEL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/qwen4"

MODE="prebuilt"
MODEL_DIR="${DEFAULT_MODEL_DIR}"
DOWNLOAD_MODELS=0
DOWNLOAD_UNCENSORED=0
DOWNLOAD_VISION=0
DOWNLOAD_DFLASH=0
DO_CALIBRATE=0
CHECK_ONLY=0
SKIP_PROMPT=0

HF_MAIN_BASE="https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main"
HF_LORA_URL="https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF/resolve/main/lora/Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf"
HF_DFLASH_BASE="https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main"

MODEL_FILE="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE_FILE="Qwen4-35B-A3B-ngram-Q8_0.gguf"
LORA_FILE="Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf"
MMPROJ_FILE="mmproj-Qwen4-35B-A3B-BF16.gguf"

usage() {
    cat <<'EOF'
Usage: ./setup-linux.sh [options]

Linux setup script for RustingStrata CUDA + Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.

Options:
  --prebuilt              Download latest Linux x86_64 release binary from
                          RustingStudio/RustingStrata -> ./rustingstrata-linux (default)
  --build-source          Clone & compile RustingStudio/RustingStrata from source with
                          RUSTFLAGS="-C target-cpu=native" -> ./rustingstrata-prime
                          (requires rustc >= 1.95)
  --download-models       Download required Qwen4 IQ3_XXS weights (~14.5 GiB) and
                          PLE n-gram table (~20.3 GiB) into --model-dir
  --uncensored            Also download Heretic-v3 uncensored LoRA (~190 MiB)
  --vision                Also download BF16 vision mmproj (~0.84 GiB)
  --dflash                Also download Qwen4-35B-A3B-Dflash2 (~790 MB) into dflash2/
  --model-dir <path>      Target directory for model files (default: ../qwen4)
  --calibrate             Run `calibrate` once after installing binary + models
  --check-only            Run hardware, CUDA/NVRTC, and hugepage diagnostics only
  -y, --yes               Non-interactive (skip confirmation prompts)
  -h, --help              Show this help

Examples:
  ./setup-linux.sh --check-only
  ./setup-linux.sh --prebuilt --download-models
  ./setup-linux.sh --build-source --download-models --uncensored --calibrate
  ./setup-linux.sh --prebuilt --model-dir /data/models/qwen4 --download-models
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prebuilt)         MODE="prebuilt"; shift ;;
        --build-source)     MODE="source"; shift ;;
        --download-models)  DOWNLOAD_MODELS=1; shift ;;
        --uncensored)       DOWNLOAD_UNCENSORED=1; shift ;;
        --vision)           DOWNLOAD_VISION=1; shift ;;
        --dflash)           DOWNLOAD_DFLASH=1; shift ;;
        --model-dir)        MODEL_DIR="${2:?--model-dir requires a path}"; shift 2 ;;
        --calibrate)        DO_CALIBRATE=1; shift ;;
        --check-only)       CHECK_ONLY=1; shift ;;
        -y|--yes)           SKIP_PROMPT=1; shift ;;
        -h|--help)          usage; exit 0 ;;
        *)                  echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

log()  { printf '\033[1;36m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[warn]\033[0m  %s\n' "$*" >&2; }
err()  { printf '\033[1;31m[err]\033[0m   %s\n' "$*" >&2; exit 1; }

detect_cpu() {
    CPU_MODEL="Unknown CPU"
    PHYS_CORES=6
    HAS_AVX2=0
    HAS_AVXVNNI=0
    HAS_AVX512=0

    if [[ -r /proc/cpuinfo ]]; then
        CPU_MODEL="$(awk -F: '/model name/{gsub(/^[ \t]+/, "", $2); print $2; exit}' /proc/cpuinfo || echo "Unknown CPU")"
        if grep -qiE '\bavx2\b' /proc/cpuinfo; then HAS_AVX2=1; fi
        if grep -qiE '\bavx_vnni\b' /proc/cpuinfo; then HAS_AVXVNNI=1; fi
        if grep -qiE '\bavx512f\b' /proc/cpuinfo; then HAS_AVX512=1; fi
    fi

    if command -v lscpu >/dev/null 2>&1; then
        local c_per_s sockets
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
}

detect_ram() {
    RAM_TOTAL_GIB="0.0"
    RAM_AVAIL_GIB="0.0"
    if [[ -r /proc/meminfo ]]; then
        local total_kb avail_kb
        total_kb="$(awk '/MemTotal:/{print $2; exit}' /proc/meminfo || echo 0)"
        avail_kb="$(awk '/MemAvailable:/{print $2; exit}' /proc/meminfo || true)"
        if [[ -z "${avail_kb}" || "${avail_kb}" == "0" ]]; then
            avail_kb="$(awk '/MemFree:/{print $2; exit}' /proc/meminfo || echo 0)"
        fi
        RAM_TOTAL_GIB="$(awk -v k="${total_kb}" 'BEGIN{printf "%.2f", k/1048576}')"
        RAM_AVAIL_GIB="$(awk -v k="${avail_kb}" 'BEGIN{printf "%.2f", k/1048576}')"
    fi
}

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

detect_gpu() {
    GPU_NAME="none"
    VRAM_TOTAL_MIB=0
    VRAM_FREE_MIB=0
    if command -v nvidia-smi >/dev/null 2>&1; then
        local line
        line="$(nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
        if [[ -n "${line}" ]]; then
            GPU_NAME="$(echo "${line}" | awk -F',' '{gsub(/^[ \t]+|[ \t]+$/, "", $1); print $1}')"
            VRAM_TOTAL_MIB="$(echo "${line}" | awk -F',' '{gsub(/[^0-9]/, "", $2); print $2+0}')"
            VRAM_FREE_MIB="$(echo "${line}" | awk -F',' '{gsub(/[^0-9]/, "", $3); print $3+0}')"
        fi
    fi
}

print_diagnostics() {
    detect_cpu
    detect_ram
    detect_gpu
    NVRTC_DIR="$(find_nvrtc_dir || true)"

    echo "=================================================================="
    echo " RustingStrata + Qwen4 Linux Environment Check"
    echo "=================================================================="
    echo " CPU      : ${CPU_MODEL} (${PHYS_CORES} physical cores)"
    echo " SIMD     : AVX2=${HAS_AVX2}  AVX-VNNI=${HAS_AVXVNNI}  AVX-512=${HAS_AVX512}"
    echo " RAM      : ${RAM_AVAIL_GIB} GiB available / ${RAM_TOTAL_GIB} GiB total"
    echo " GPU      : ${GPU_NAME} (${VRAM_FREE_MIB} MiB free / ${VRAM_TOTAL_MIB} MiB total)"
    if [[ -n "${NVRTC_DIR}" ]]; then
        echo " CUDA     : libnvrtc found in ${NVRTC_DIR}"
    else
        echo " CUDA     : libnvrtc.so NOT found (will fall back to Vulkan unless CUDA Toolkit NVRTC is installed)"
    fi
    if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
        echo " THP      : $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
    fi
    echo " ModelDir : ${MODEL_DIR}"
    echo "=================================================================="

    if [[ -z "${NVRTC_DIR}" && "${VRAM_TOTAL_MIB}" -gt 0 ]]; then
        warn "Install CUDA NVRTC for full CUDA backend speed (optional Vulkan fallback works without it):"
        echo "  Ubuntu/Debian : sudo apt install cuda-nvrtc-12-6   (or nvidia-cuda-toolkit)"
        echo "  Arch Linux    : sudo pacman -S cuda"
        echo "  Fedora        : sudo dnf install cuda-nvrtc"
    fi

    local ram_int="${RAM_TOTAL_GIB%.*}"
    if [[ "${ram_int:-0}" -le 18 ]]; then
        log "Detected <=18 GiB RAM: use './start-qwen4.sh --profile pc-16gb-128k' (--cache-ram 0, --ram-margin 2560, NVMe SSD recommended)."
    fi
}

fetch_file() {
    local url="$1"
    local dest="$2"
    mkdir -p "$(dirname "${dest}")"
    if command -v aria2c >/dev/null 2>&1; then
        log "Downloading (aria2c resumable): $(basename "${dest}")"
        aria2c -x 8 -s 8 -k 4M -c --file-allocation=none -d "$(dirname "${dest}")" -o "$(basename "${dest}")" "${url}"
    elif command -v curl >/dev/null 2>&1; then
        log "Downloading (curl resumable): $(basename "${dest}")"
        curl -fL -C - --retry 5 --retry-delay 3 --progress-bar -o "${dest}" "${url}"
    elif command -v wget >/dev/null 2>&1; then
        log "Downloading (wget resumable): $(basename "${dest}")"
        wget -c -O "${dest}" "${url}"
    else
        err "Need curl, wget, or aria2c installed to download files."
    fi
}

install_prebuilt() {
    command -v curl >/dev/null 2>&1 || err "curl is required for --prebuilt release lookup."
    log "Querying latest Linux x86_64 release from RustingStudio/RustingStrata..."
    local api_json asset_url tmp_dir
    api_json="$(curl -fsSL https://api.github.com/repos/RustingStudio/RustingStrata/releases/latest)"

    asset_url="$(printf '%s\n' "${api_json}" | grep -Eo '"browser_download_url":[[:space:]]*"[^"]+"' | cut -d'"' -f4 | grep -iE 'linux.*(x86_64|amd64)|x86_64.*linux' | grep -ivE '\.sha256|\.sig|\.asc' | head -n 1 || true)"
    if [[ -z "${asset_url}" ]]; then
        warn "Could not find a prebuilt Linux x86_64 asset automatically; falling back to Arch/cargo instructions or --build-source."
        err "No Linux x86_64 binary found in latest release JSON. Re-run with '--build-source'."
    fi

    tmp_dir="$(mktemp -d)"
    trap 'rm -rf "${tmp_dir}"' RETURN
    local fname="${asset_url##*/}"
    local dl="${tmp_dir}/${fname}"
    fetch_file "${asset_url}" "${dl}"

    local out_bin="${SCRIPT_DIR}/rustingstrata-linux"
    case "${fname}" in
        *.tar.gz|*.tgz)
            tar -xzf "${dl}" -C "${tmp_dir}"
            local found_bin
            found_bin="$(find "${tmp_dir}" -type f -name 'rustingstrata*' ! -name '*.tar.gz' ! -name '*.tgz' | head -n 1 || true)"
            [[ -n "${found_bin}" ]] || err "Archive ${fname} did not contain a rustingstrata binary."
            install -m 0755 "${found_bin}" "${out_bin}"
            ;;
        *.zip)
            command -v unzip >/dev/null 2>&1 || err "unzip is required to extract ${fname}."
            unzip -q "${dl}" -d "${tmp_dir}/unpacked"
            local found_bin
            found_bin="$(find "${tmp_dir}/unpacked" -type f -name 'rustingstrata*' | head -n 1 || true)"
            [[ -n "${found_bin}" ]] || err "Zip ${fname} did not contain a rustingstrata binary."
            install -m 0755 "${found_bin}" "${out_bin}"
            ;;
        *)
            install -m 0755 "${dl}" "${out_bin}"
            ;;
    esac
    log "Installed prebuilt binary: ${out_bin}"
}

build_from_source() {
    command -v git >/dev/null 2>&1 || err "git is required for --build-source."
    command -v cargo >/dev/null 2>&1 || err "Rust/cargo >= 1.95 is required for --build-source (install via https://rustup.rs)."

    local rustc_ver
    rustc_ver="$(rustc --version | awk '{print $2}')"
    log "Detected rustc ${rustc_ver}"
    if ! printf '1.95.0\n%s\n' "${rustc_ver}" | sort -V -C 2>/dev/null; then
        warn "Cargo.toml specifies rust-version = 1.95; detected rustc ${rustc_ver}. Run 'rustup update stable' if compilation fails."
    fi

    local src_dir="${SCRIPT_DIR}/src-repo-linux"
    if [[ -d "${src_dir}/.git" ]]; then
        log "Updating existing clone in ${src_dir}..."
        git -C "${src_dir}" pull --ff-only
    else
        log "Cloning RustingStudio/RustingStrata into ${src_dir}..."
        git clone --depth 1 https://github.com/RustingStudio/RustingStrata.git "${src_dir}"
    fi

    log "Compiling rustingstrata with RUSTFLAGS='-C target-cpu=native' (this takes a few minutes)..."
    (
        cd "${src_dir}"
        RUSTFLAGS="-C target-cpu=native" cargo build --release --locked || RUSTFLAGS="-C target-cpu=native" cargo build --release
    )
    local built="${src_dir}/target/release/rustingstrata"
    [[ -x "${built}" ]] || err "Expected binary missing: ${built}"
    install -m 0755 "${built}" "${SCRIPT_DIR}/rustingstrata-prime"
    log "Compiled native binary: ${SCRIPT_DIR}/rustingstrata-prime"
}

check_disk_space() {
    local target_dir="$1"
    local need_gb="$2"
    mkdir -p "${target_dir}"
    local avail_gb
    avail_gb="$(df -BG "${target_dir}" | awk 'NR==2{gsub(/G/,"",$4); print $4+0}')"
    if [[ "${avail_gb:-0}" -lt "${need_gb}" ]]; then
        warn "Only ${avail_gb} GiB free in ${target_dir}; downloading selected model files requires ~${need_gb} GiB."
        if [[ "${SKIP_PROMPT}" -eq 0 ]]; then
            read -r -p "Continue anyway? [y/N] " ans
            [[ "${ans}" =~ ^[Yy]$ ]] || exit 1
        fi
    fi
}

download_models() {
    local need_gb=36
    [[ "${DOWNLOAD_UNCENSORED}" -eq 1 ]] && need_gb=$((need_gb + 1))
    [[ "${DOWNLOAD_VISION}" -eq 1 ]] && need_gb=$((need_gb + 1))
    [[ "${DOWNLOAD_DFLASH}" -eq 1 ]] && need_gb=$((need_gb + 1))

    if [[ "${DOWNLOAD_MODELS}" -eq 1 ]]; then
        check_disk_space "${MODEL_DIR}" "${need_gb}"
        fetch_file "${HF_MAIN_BASE}/${MODEL_FILE}" "${MODEL_DIR}/${MODEL_FILE}"
        fetch_file "${HF_MAIN_BASE}/ngram/${PLE_FILE}" "${MODEL_DIR}/${PLE_FILE}"
    fi
    if [[ "${DOWNLOAD_UNCENSORED}" -eq 1 ]]; then
        fetch_file "${HF_LORA_URL}" "${MODEL_DIR}/${LORA_FILE}"
    fi
    if [[ "${DOWNLOAD_VISION}" -eq 1 ]]; then
        fetch_file "${HF_MAIN_BASE}/${MMPROJ_FILE}" "${MODEL_DIR}/${MMPROJ_FILE}"
    fi
    if [[ "${DOWNLOAD_DFLASH}" -eq 1 ]]; then
        fetch_file "${HF_DFLASH_BASE}/config.json" "${MODEL_DIR}/dflash2/config.json"
        fetch_file "${HF_DFLASH_BASE}/model.safetensors" "${MODEL_DIR}/dflash2/model.safetensors"
    fi
}

run_calibration() {
    local bin=""
    for cand in "${SCRIPT_DIR}/rustingstrata-prime" "${SCRIPT_DIR}/rustingstrata-linux" "${SCRIPT_DIR}/rustingstrata"; do
        if [[ -x "${cand}" ]]; then bin="${cand}"; break; fi
    done
    [[ -n "${bin}" ]] || err "No Linux binary found to calibrate."
    [[ -f "${MODEL_DIR}/${MODEL_FILE}" ]] || err "Missing model file for calibration: ${MODEL_DIR}/${MODEL_FILE}"
    [[ -f "${MODEL_DIR}/${PLE_FILE}" ]] || err "Missing PLE file for calibration: ${MODEL_DIR}/${PLE_FILE}"

    local threads="${PHYS_CORES}"
    if [[ "${PHYS_CORES}" -gt 10 ]]; then threads=10; elif [[ "${PHYS_CORES}" -gt 2 ]]; then threads=$((PHYS_CORES - 2)); fi
    log "Running calibration (${threads} threads, 128K turbo3)..."
    if [[ -n "${NVRTC_DIR:-}" ]]; then
        export LD_LIBRARY_PATH="${NVRTC_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
    "${bin}" calibrate \
        --model "${MODEL_DIR}/${MODEL_FILE}" \
        --ple "${MODEL_DIR}/${PLE_FILE}" \
        --gpu --ctx 131072 --kv turbo3 --prefill-cpu --threads "${threads}" --minutes 4 --samples 10 --pretty
}

print_diagnostics

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    exit 0
fi

if [[ "${MODE}" == "source" ]]; then
    build_from_source
else
    install_prebuilt
fi

if [[ "${DOWNLOAD_MODELS}" -eq 1 || "${DOWNLOAD_UNCENSORED}" -eq 1 || "${DOWNLOAD_VISION}" -eq 1 || "${DOWNLOAD_DFLASH}" -eq 1 ]]; then
    download_models
fi

if [[ "${DO_CALIBRATE}" -eq 1 ]]; then
    run_calibration
fi

echo ""
log "Setup complete! Next steps:"
if [[ "${DOWNLOAD_MODELS}" -eq 0 && ! -f "${MODEL_DIR}/${MODEL_FILE}" ]]; then
    echo "  1. Download models (~35 GiB total) into ${MODEL_DIR}:"
    echo "     ./setup-linux.sh --download-models --model-dir \"${MODEL_DIR}\""
fi
echo "  Launch auto-detected profile:  ./start-qwen4.sh --profile auto-any-pc --model-dir \"${MODEL_DIR}\""
echo "  Launch 16GB RAM desktop mode:  ./start-qwen4.sh --profile pc-16gb-128k --model-dir \"${MODEL_DIR}\""
