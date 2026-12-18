<#
.SYNOPSIS
    Prime-tuned launcher + help wrapper for ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS on RustingStrata CUDA.
.DESCRIPTION
    Use `-Help` to print the full profile/parameter/mode reference without launching anything.
    All runtime launches forward directly to start-qwen4.ps1.
.EXAMPLE
    .\start-qwen4-help.ps1 -Help
    Shows this launcher's full help (profiles, parameters, modes, examples).
.EXAMPLE
    .\start-qwen4-help.ps1 -Profile agent-128k -DryRun
    Prints the exact backend command for the agent-128k profile without running it.
.EXAMPLE
    .\start-qwen4-help.ps1 -Profile pc-16gb-128k -DryRun
    Prints the command for a Desktop RTX 4060 8GB + i5 13th Gen + 16GB RAM PC.
.EXAMPLE
    .\run-qwen4-help.bat
    Convenience wrapper that shows this help.
#>
[CmdletBinding()]
param(
    [ValidateSet("fast-64k", "agent-128k", "agent-128k-q8", "deep-256k", "ultra-384k", "max-512k", "extreme-768k", "extreme-1m", "pc-16gb-128k", "auto-any-pc")]
    [string]$Profile = "fast-64k",

    [int]$Port = 8080,
    [string]$ListenHost = "127.0.0.1",

    [ValidateSet("prime", "opt", "native", "stock")]
    [string]$Binary = "prime",

    [string]$ModelDir = "",

    [switch]$CleanDesktop,
    [switch]$FullVram,
    [switch]$NoFullVram,
    [switch]$Arena,
    [switch]$NoMtp,
    [int]$Mtp = -1,
    [string]$Chunk = "",
    [switch]$NoPrefillCpu,
    [switch]$Pin,
    [switch]$KvGrow,
    [switch]$NoKvGrow,
    [switch]$DFlash,
    [switch]$Turbo,

    [switch]$Uncensored,
    [string]$Lora = "",
    [double]$LoraScale = 1.0,
    [switch]$LoraBakeF32,

    [switch]$Vision,
    [switch]$VisionGpu,
    [string]$Mmproj = "",
    [int]$VisionMaxTokens = 0,

    [int]$Threads = 0,
    [int]$CtxSize = 0,
    [string]$Kv = "",
    [int]$VramHeadroomMB = 0,
    [string[]]$ExtraArgs = @(),
    [switch]$DryRun,
    [switch]$Help
)

function Write-Qwen4Help {
    $bar = "=" * 78
    Write-Host $bar -ForegroundColor Cyan
    Write-Host " Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) - RustingStrata Prime CUDA Launcher" -ForegroundColor Cyan
    Write-Host $bar -ForegroundColor Cyan
    Write-Host ""
    Write-Host "USAGE" -ForegroundColor Yellow
    Write-Host "  .\run-qwen4-help.bat                            Show this help"
    Write-Host "  .\start-qwen4-help.ps1 -Profile <name> [opts]   Launch a profile"
    Write-Host "  .\start-qwen4-help.ps1 -Profile <name> -DryRun  Preview the backend command"
    Write-Host ""
    Write-Host "PERSONAL PROFILES (-Profile, measured on 15K-19K coding, RTX 4060 8GB + 32GB)" -ForegroundColor Yellow
    Write-Host "  fast-64k        64K  q8      chunk 512, mtp 3, threads 10, prefill-cpu"
    Write-Host "  agent-128k     128K  turbo3  452-549 pp / 55.0-56.4 tg (1K tok), 3,208 exp"
    Write-Host "                               (-Chunk dynamic: 671-915 pp / 53.4 tg, 3,079 exp)"
    Write-Host "  agent-128k-q8  128K  q8      high-precision KV, chunk 512, mtp 3, threads 10"
    Write-Host "  deep-256k      256K  turbo3  404-517 pp / 40.2 tg (-Uncensored), 2,519 exp"
    Write-Host "  ultra-384k     384K  turbo3  chunk 512, mtp 3, threads 10"
    Write-Host "  max-512k       512K  turbo3  ~632 pp (c1024) / 24.9 tg cold-warmed, 1,440 exp"
    Write-Host "  extreme-768k   768K  turbo3  KvGrow auto: ~604 pp / 29.3 tg cold-warmed, 2,642 exp"
    Write-Host "  extreme-1m       1M  turbo2  KvGrow auto: ~503 pp / 26.1 tg cold-warmed, 2,478 exp"
    Write-Host ""
    Write-Host "PORTABLE / SEPARATED PROFILES (-Profile)" -ForegroundColor Yellow
    Write-Host "  pc-16gb-128k   128K  turbo3  Desktop RTX 4060 8GB + i5 13th Gen 10c + 16GB RAM"
    Write-Host "                               (threads<=8, cache-ram=0, ram-margin=2560, no --arena)"
    Write-Host "  auto-any-pc    auto  auto    Universal hardware auto-detect (CPU cores, RAM, VRAM tier)"
    Write-Host ""
    Write-Host "PARAMETERS" -ForegroundColor Yellow
    Write-Host "  -Profile <name>                One of the profiles above (default: fast-64k)"
    Write-Host "  -Port <int>                    Listen port (default: 8080)"
    Write-Host "  -ListenHost <string>           Bind address (default: 127.0.0.1)"
    Write-Host "  -Binary <prime|opt|native|stock>  Backend exe (default: prime; use stock for pre-AVX-VNNI CPUs)"
    Write-Host "  -ModelDir <path>               Custom directory holding Qwen4 GGUF + ngram + optional LoRA/mmproj"
    Write-Host "  -CleanDesktop                  Force Clean-Desktop RAM mode"
    Write-Host "  -FullVram / -NoFullVram        Force / disable dynamic spillover-safe VRAM cap"
    Write-Host "  -Arena                         Pin model weights in RAM (--arena, requires >16.5 GiB free RAM)"
    Write-Host "  -Chunk <512|1024|2048|4096|dynamic>  Override prefill chunk (default: 512; dynamic sets CHUNK_MAX=2048)"
    Write-Host "  -Mtp <int> / -NoMtp            Override MTP draft count (default: 3 on prime) or disable"
    Write-Host "  -NoPrefillCpu                  Opt out of --prefill-cpu on prime"
    Write-Host "  -Pin                           Opt into --pin (off by default on hybrid CPUs)"
    Write-Host "  -KvGrow / -NoKvGrow            Enable/disable dynamic GPU KV growth (STRATA_KV_GROW_MOE=1)"
    Write-Host "  -DFlash                        Opt-in Qwen4-35B-A3B DFlash2 drafter + ngram-mod"
    Write-Host "  -Turbo                         Opt-in --tail-skip 6 (faster decode; drops low-weight tail experts)"
    Write-Host "  -Uncensored                    Load the Heretic-v3 uncensored LoRA (baked Q8_0)"
    Write-Host "  -Lora <path|path:scale>        Custom LoRA file or spec"
    Write-Host "  -LoraScale <double>            LoRA scale (default: 1.0)"
    Write-Host "  -LoraBakeF32                   Bake LoRA in F32 instead of Q8_0"
    Write-Host "  -Vision                        Vision via CPU/RAM offload (0 MiB VRAM)"
    Write-Host "  -VisionGpu                     Vision on GPU (on-demand)"
    Write-Host "  -Mmproj <path>                 Custom mmproj file"
    Write-Host "  -VisionMaxTokens <int>         Max image tokens"
    Write-Host "  -Threads <int>                 Override CPU threads"
    Write-Host "  -CtxSize <int>                 Override context size"
    Write-Host "  -Kv <type>                     Override KV cache type (turbo3, turbo3-2, turbo2, q8, q4...)"
    Write-Host "  -VramHeadroomMB <int>          Extra VRAM safety headroom to subtract"
    Write-Host "  -ExtraArgs <string[]>          Extra args forwarded to the backend"
    Write-Host "  -DryRun                        Print the command without running it"
    Write-Host "  -Help                          Show this help"
    Write-Host ""
    Write-Host "PORTABLE HARDWARE NOTES" -ForegroundColor Yellow
    Write-Host "  Dual-Monitor Safe VRAM:   Queries live nvidia-smi used VRAM at launch. Caps 8GB cards"
    Write-Host "                            <= 7,350 MiB (below the ~7,570 MiB WDDM cliff) and scales"
    Write-Host "                            automatically on 12GB/16GB/24GB+ GPUs."
    Write-Host "  CUDA Auto-Discovery:      Auto-detects installed CUDA v13.x / v12.x nvrtc64_*.dll."
    Write-Host "  CPU Requirement:          rustingstrata-prime.exe targets Intel 12th/13th+ Gen or AMD Zen 4+"
    Write-Host "                            (AVX2+FMA+F16C+AVX-VNNI). Older CPUs: pass -Binary stock."
    Write-Host ""
    Write-Host "EXAMPLES" -ForegroundColor Yellow
    Write-Host "  .\run-qwen4-prime-128k.bat"
    Write-Host "  .\run-qwen4-16gb-pc.bat"
    Write-Host "  .\run-qwen4-any-pc.bat"
    Write-Host "  .\start-qwen4.ps1 -Profile pc-16gb-128k -ModelDir D:\Models\Qwen4"
    Write-Host ""
    Write-Host "Endpoint: http://127.0.0.1:8080/v1  (OpenAI & Anthropic APIs + Web UI)" -ForegroundColor Cyan
    Write-Host $bar -ForegroundColor Cyan
}

if ($Help) {
    Write-Qwen4Help
    exit 0
}

$forward = @{}
foreach ($kvp in $PSBoundParameters.GetEnumerator()) {
    if ($kvp.Key -ne "Help") {
        $forward[$kvp.Key] = $kvp.Value
    }
}
$target = Join-Path $PSScriptRoot "start-qwen4.ps1"
& $target @forward
exit $LASTEXITCODE
