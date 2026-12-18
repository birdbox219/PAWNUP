<#
.SYNOPSIS
    Prime-tuned launcher for ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS on RustingStrata CUDA.
.DESCRIPTION
    Defaults to rustingstrata-prime.exe (AVX2 + AVX-VNNI + FMA + F16C + sm_89 CUDA) tuned
    from real multi-turn 15K-19K OpenCode coding benchmarks:
      - --threads 10 (no --pin by default so Windows schedules without E-core barrier stalls)
      - --chunk 512 --prefill-cpu --mtp 3 --spec-type ngram-mod (3,208 GPU experts, 55-56.4 tok/s
        sustained 1K-token warm coding decode, 452-549 tok/s prefill; bursts higher on >91% spec hits)
      - Opt-in -Chunk dynamic (sets STRATA_CHUNK_MAX=2048 -> 671-915 tok/s prefill, 53.4 tok/s decode)
      - Live dual-monitor-safe nvidia-smi VRAM budgeting capping WDDM Dedicated GPU <= 7,350 MiB on 8 GB GPUs.

    Also includes separated portable profiles:
      - pc-16gb-128k : Desktop RTX 4060 8 GB + i5 13th Gen (10 cores) + 16 GB RAM (--threads 8 --cache-ram 0 --ram-margin 2560)
      - auto-any-pc  : Hardware auto-detection (CPU cores, system RAM, GPU VRAM tier) for any Windows CUDA PC.

    Legacy binaries (-Binary opt|native|stock) remain 100% compatible without prime-only flags.
    Supports Uncensored Heretic-v3 LoRA (-Uncensored), CPU Vision (-Vision),
    dynamic KV growth (-KvGrow, auto on extreme-768k/extreme-1m), -DFlash, -Turbo (--tail-skip 6), and -ModelDir.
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
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

# Auto-discover NVIDIA CUDA Toolkit NVRTC runtime DLLs (newest installed CUDA 13.x / 12.x first).
$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $cudaRoot) {
    $cudaCandidates = Get-ChildItem -Path $cudaRoot -Directory -Filter "v*" -ErrorAction SilentlyContinue |
        Sort-Object {
            $verStr = $_.Name.TrimStart('v')
            $v = $null
            if ([version]::TryParse($verStr, [ref]$v)) { $v } else { [version]"0.0" }
        } -Descending
    $selectedCudaBin = $null
    foreach ($dir in $cudaCandidates) {
        foreach ($sub in @((Join-Path $dir.FullName "bin\x64"), (Join-Path $dir.FullName "bin"))) {
            if (Test-Path $sub) {
                $hasNvrtc = Get-ChildItem -Path $sub -Filter "nvrtc64_*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($hasNvrtc) {
                    $selectedCudaBin = $sub
                    break
                } elseif (-not $selectedCudaBin) {
                    $selectedCudaBin = $sub
                }
            }
        }
        if ($selectedCudaBin -and (Get-ChildItem -Path $selectedCudaBin -Filter "nvrtc64_*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1)) {
            break
        }
    }
    if ($selectedCudaBin -and ($env:PATH -notlike "*$selectedCudaBin*")) {
        $env:PATH = "$selectedCudaBin;$env:PATH"
    }
}

$exeName = switch ($Binary) {
    "prime"  { "rustingstrata-prime.exe" }
    "opt"    { "rustingstrata-opt.exe" }
    "native" { "rustingstrata-native.exe" }
    "stock"  { "rustingstrata.exe" }
}
$exePath = Join-Path $PSScriptRoot $exeName
if (-not (Test-Path $exePath)) {
    throw "Backend executable not found: $exePath"
}
$isPrime = ($Binary -eq "prime")

$rootDir = Split-Path -Parent $PSScriptRoot
$resolvedModelDir  = if ($ModelDir -ne "") { $ModelDir } else { Join-Path $rootDir "qwen4" }
$modelPath         = Join-Path $resolvedModelDir "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
$plePath           = Join-Path $resolvedModelDir "Qwen4-35B-A3B-ngram-Q8_0.gguf"
$defaultLoraPath   = Join-Path $resolvedModelDir "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf"
$defaultMmPath     = Join-Path $resolvedModelDir "mmproj-Qwen4-35B-A3B-BF16.gguf"
$defaultDflashPath = Join-Path $resolvedModelDir "dflash2"

if (-not (Test-Path $modelPath)) { throw "Model file not found: $modelPath" }
if (-not (Test-Path $plePath))   { throw "PLE n-gram file not found: $plePath" }

# Query live VRAM, host RAM, and physical CPU cores.
$vramTotalMiB = 0; $vramUsedMiB = 0; $vramFreeMiB = 0
try {
    $nv = & nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($nv -match '(\d+)\s*,\s*(\d+)\s*,\s*(\d+)') {
        $vramTotalMiB = [int]$matches[1]
        $vramUsedMiB  = [int]$matches[2]
        $vramFreeMiB  = [int]$matches[3]
    }
} catch {}

$osMem = Get-CimInstance Win32_OperatingSystem
$ramTotalGiB = [math]::Round($osMem.TotalVisibleMemorySize / 1MB, 2)
$ramFreeGiB  = [math]::Round($osMem.FreePhysicalMemory / 1MB, 2)

$physCores = 6
try {
    $c = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
    if ($c -gt 0) { $physCores = [int]$c }
} catch {}

# Baseline desktop mode detection (preserved for existing personal profiles).
$autoClean = ($ramFreeGiB -ge 22.0) -and ($vramFreeMiB -ge 7050)
$useCleanDesktop = $CleanDesktop.IsPresent -or $autoClean

if ($useCleanDesktop) {
    $modeLabel   = if ($CleanDesktop.IsPresent) { "Clean-Desktop Max-Resource (forced)" } else { "Clean-Desktop Max-Resource (auto-detected)" }
    $modeThreads = if ($isPrime) { 10 } else { 12 }
    $ramMargin   = 1024
    $cacheRam    = if ($isPrime) { 1536 } else { 1024 }
} else {
    $modeLabel   = "Apps-Open Safe Mode"
    $modeThreads = 10
    $ramMargin   = 2048
    $cacheRam    = if ($ramFreeGiB -lt 14.0 -and $isPrime) { 0 } else { 512 }
}

if ($isPrime -and ($ramFreeGiB -ge 22.0)) {
    $cacheRam = 1536
} elseif ($isPrime -and ($ramFreeGiB -lt 14.0)) {
    $cacheRam = 0
}

# Separated portable profile configurations: pc-16gb-128k and auto-any-pc.
$pc16Threads = [Math]::Max(4, [Math]::Min(8, $physCores - 2))

$autoThreads = if ($physCores -le 6) {
    [Math]::Max(4, $physCores - 1)
} elseif ($physCores -le 10) {
    $physCores - 2
} else {
    [Math]::Min(12, $physCores - 4)
}

$effVramTierMiB = if ($vramTotalMiB -gt 0) { $vramTotalMiB } else { 8188 }
if ($effVramTierMiB -ge 22000) {
    $autoTier = @{ Ctx = 262144; Kv = "q8";     Chunk = 2048; Mtp = 3; KvGrow = $false; Label = "24GB+ tier" }
} elseif ($effVramTierMiB -ge 14000) {
    $autoTier = @{ Ctx = 262144; Kv = "turbo3"; Chunk = 1024; Mtp = 3; KvGrow = $false; Label = "16GB tier" }
} elseif ($effVramTierMiB -ge 10000) {
    $autoTier = @{ Ctx = 131072; Kv = "turbo3"; Chunk = 1024; Mtp = 3; KvGrow = $false; Label = "12GB tier" }
} elseif ($effVramTierMiB -ge 7500) {
    $autoTier = @{ Ctx = 131072; Kv = "turbo3"; Chunk = 512;  Mtp = 3; KvGrow = $false; Label = "8GB tier" }
} else {
    $autoTier = @{ Ctx = 65536;  Kv = "turbo3"; Chunk = 512;  Mtp = 1; KvGrow = $true;  Label = "<=6GB tier" }
}

$profiles = @{
    "fast-64k"      = @{ Ctx = 65536;   Kv = "q8";     Chunk = 512; Mtp = 3; KvGrow = $false; Desc = "64K q8 KV (prime: chunk 512, mtp 3, threads 10, prefill-cpu)" }
    "agent-128k"    = @{ Ctx = 131072;  Kv = "turbo3"; Chunk = 512; Mtp = 3; KvGrow = $false; Desc = "128K turbo3 KV (prime 15K-19K: 452-549 pp, 55-56.4 tg, 3,208 exp; -Chunk dynamic: 671-915 pp, 53.4 tg)" }
    "agent-128k-q8" = @{ Ctx = 131072;  Kv = "q8";     Chunk = 512; Mtp = 3; KvGrow = $false; Desc = "128K q8 KV (prime: high-precision KV, chunk 512, mtp 3, threads 10)" }
    "deep-256k"     = @{ Ctx = 262144;  Kv = "turbo3"; Chunk = 512; Mtp = 3; KvGrow = $false; Desc = "256K turbo3 KV (prime 15K-19K -Uncensored: 404-517 pp, 40.2 tg, 2,519 experts)" }
    "ultra-384k"    = @{ Ctx = 393216;  Kv = "turbo3"; Chunk = 512; Mtp = 3; KvGrow = $false; Desc = "384K turbo3 KV (prime: chunk 512, mtp 3, threads 10)" }
    "max-512k"      = @{ Ctx = 524288;  Kv = "turbo3"; Chunk = 512; Mtp = 3; KvGrow = $false; Desc = "512K turbo3 KV (prime: ~632 pp on c1024/mtp1, mtp 3 default for warm bursts)" }
    "extreme-768k"  = @{ Ctx = 786432;  Kv = "turbo3"; Chunk = 512; Mtp = 3; KvGrow = $true;  Desc = "768K turbo3 KV + KvGrow (prime: 604 pp / 29.3 tg cold-warmed, 2,642 experts)" }
    "extreme-1m"    = @{ Ctx = 1048576; Kv = "turbo2"; Chunk = 512; Mtp = 3; KvGrow = $true;  Desc = "1M turbo2 KV + KvGrow (prime: 503 pp / 26.1 tg cold-warmed, 2,478 experts)" }
    "pc-16gb-128k"  = @{ Ctx = 131072;  Kv = "turbo3"; Chunk = 512; Mtp = 3; KvGrow = $false; Desc = "128K turbo3 KV for RTX 4060 8GB + i5 13th Gen 10c + 16GB RAM (threads=$pc16Threads, cache-ram=0, ram-margin=2560)" }
    "auto-any-pc"   = @{ Ctx = $autoTier.Ctx; Kv = $autoTier.Kv; Chunk = $autoTier.Chunk; Mtp = $autoTier.Mtp; KvGrow = $autoTier.KvGrow; Desc = "Auto-detected hardware profile ($($autoTier.Label), ${physCores}c, ${ramTotalGiB}GB RAM, $($autoTier.Ctx) ctx $($autoTier.Kv))" }
}
$pCfg = $profiles[$Profile]

if ($Profile -eq "pc-16gb-128k") {
    $modeLabel   = "16GB PC Safety Mode (${physCores}c detected)"
    $modeThreads = $pc16Threads
    $ramMargin   = 2560
    $cacheRam    = 0
} elseif ($Profile -eq "auto-any-pc") {
    $modeLabel   = "Universal Auto-Detect (${physCores}c, ${ramTotalGiB}GB RAM, ${effVramTierMiB}MiB VRAM)"
    $modeThreads = $autoThreads
    if ($ramTotalGiB -le 18.0) {
        $ramMargin = 2560
        $cacheRam  = 0
    } elseif ($ramTotalGiB -le 36.0) {
        $ramMargin = if ($ramFreeGiB -ge 22.0) { 1024 } else { 2048 }
        $cacheRam  = if ($ramFreeGiB -ge 22.0) { 1536 } elseif ($ramFreeGiB -ge 14.0) { 512 } else { 0 }
    } else {
        $ramMargin = 1024
        $cacheRam  = 2048
    }
}

$finalCtx     = if ($CtxSize -gt 0) { $CtxSize } else { $pCfg.Ctx }
$finalKv      = if ($Kv -ne "") { $Kv } else { $pCfg.Kv }
$finalThreads = if ($Threads -gt 0) { $Threads } else { $modeThreads }

if ($isPrime) {
    $finalChunk = if ($Chunk -ne "") { $Chunk } else { "$($pCfg.Chunk)" }
    $finalMtp   = if ($NoMtp.IsPresent) { 0 } elseif ($Mtp -ge 0) { $Mtp } else { $pCfg.Mtp }
} else {
    $finalChunk = if ($Chunk -ne "" -and $Chunk -ne "dynamic") { $Chunk } elseif ($pCfg.Chunk -le 512) { "$($pCfg.Chunk)" } else { "512" }
    $finalMtp   = if ($NoMtp.IsPresent) { 0 } elseif ($Mtp -ge 0) { $Mtp } else { $pCfg.Mtp }
}

$useKvGrow = $false
if ($isPrime) {
    $useKvGrow = (-not $NoKvGrow.IsPresent) -and ($KvGrow.IsPresent -or $pCfg.KvGrow)
}

$usePrefillCpu = $isPrime -and (-not $NoPrefillCpu.IsPresent)
$usePin        = $isPrime -and $Pin.IsPresent
$useDFlash     = $isPrime -and $DFlash.IsPresent
$useTurbo      = $isPrime -and $Turbo.IsPresent

if ($DFlash.IsPresent -and -not $isPrime) {
    throw "-DFlash requires -Binary prime."
}
if ($KvGrow.IsPresent -and -not $isPrime) {
    Write-Warning "-KvGrow is only supported on -Binary prime; ignoring."
}
if ($Turbo.IsPresent -and -not $isPrime) {
    Write-Warning "-Turbo (--tail-skip 6) is only supported on -Binary prime; ignoring."
}
if ($Pin.IsPresent -and -not $isPrime) {
    Write-Warning "-Pin is only supported on -Binary prime; ignoring."
}
if ($useDFlash -and -not (Test-Path $defaultDflashPath)) {
    throw "DFlash2 model directory not found: $defaultDflashPath"
}

# Resolve LoRA & bake precision.
$loraSpec = ""
$loraDisplay = "OFF"
$bakeMode = "Q8_0"
if ($Lora -ne "") {
    if ($Lora -match ':[\d\.]+$') {
        $loraSpec = $Lora
    } else {
        if (-not (Test-Path $Lora)) { throw "LoRA file not found: $Lora" }
        $loraSpec = "${Lora}:$LoraScale"
    }
} elseif ($Uncensored.IsPresent) {
    if (-not (Test-Path $defaultLoraPath)) { throw "Uncensored LoRA file not found: $defaultLoraPath" }
    $loraSpec = "${defaultLoraPath}:$LoraScale"
}

$envChanges = @{
    "STRATA_EXPERT_MB"   = $null
    "STRATA_ARENA_MB"    = $null
    "STRATA_KV_GROW_MOE" = $null
    "STRATA_CHUNK_MAX"   = $null
}

if ($useKvGrow) {
    $envChanges["STRATA_KV_GROW_MOE"] = "1"
}

if ($isPrime -and ($finalChunk -eq "dynamic")) {
    $envChanges["STRATA_CHUNK_MAX"] = "2048"
}

if ($loraSpec -ne "") {
    if ($LoraBakeF32.IsPresent) {
        $bakeMode = "F32"
        $envChanges["STRATA_LORA_BAKE_Q8"] = "0"
    } else {
        $bakeMode = "Q8_0"
        $envChanges["STRATA_LORA_BAKE_Q8"] = "1"
    }
    $loraDisplay = "$(Split-Path -Leaf ($loraSpec -replace ':[\d\.]+$','')) (scale=$LoraScale, bake=$bakeMode)"
}

# Resolve Vision mmproj & CPU/RAM vs GPU offload.
$visionOn = $Vision.IsPresent -or $VisionGpu.IsPresent -or ($Mmproj -ne "")
$mmprojArg = "none"
$visionDisplay = "OFF (--mmproj none)"
if ($visionOn) {
    if (($Profile -eq "pc-16gb-128k") -or ($ramTotalGiB -lt 18.0)) {
        Write-Warning "-Vision on a <=16 GB RAM PC may trigger heavy paging alongside the 15.5 GB GGUF + 21.7 GB PLE mmap."
    }
    $mmPath = if ($Mmproj -ne "") { $Mmproj } else { $defaultMmPath }
    if (-not (Test-Path $mmPath)) { throw "mmproj file not found: $mmPath" }
    $mmprojArg = $mmPath
    $mmLeaf = Split-Path -Leaf $mmPath
    if ($VisionGpu.IsPresent) {
        $envChanges["STRATA_VISION_CPU"] = $null
        $visionDisplay = "GPU on-demand ($mmLeaf)"
    } else {
        $envChanges["STRATA_VISION_CPU"] = "1"
        $visionDisplay = "CPU+RAM (0 MiB VRAM, $mmLeaf)"
    }
    if ($VisionMaxTokens -gt 0) {
        $envChanges["STRATA_IMAGE_MAX_TOKENS"] = "$VisionMaxTokens"
        $visionDisplay += " [max_tokens=$VisionMaxTokens]"
    }
}

$argList = [System.Collections.Generic.List[string]]@(
    "serve",
    "--model", $modelPath,
    "--ple", $plePath,
    "--mmproj", $mmprojArg,
    "--addr", "$($ListenHost):$Port",
    "--gpu",
    "--backend", "cuda",
    "--ctx", "$finalCtx",
    "--kv", $finalKv,
    "--chunk", "$finalChunk",
    "--threads", "$finalThreads",
    "--ram-margin", "$ramMargin",
    "--cache-ram", "$cacheRam",
    "--preserve-thinking", "true"
)

if ($usePrefillCpu) { $argList.Add("--prefill-cpu") }
if ($usePin)        { $argList.Add("--pin") }
if ($useTurbo)      { $argList.Add("--tail-skip"); $argList.Add("6") }

if ($loraSpec -ne "") {
    $argList.Add("--lora"); $argList.Add($loraSpec)
}

if ($useDFlash) {
    $argList.Add("--draft-model"); $argList.Add($defaultDflashPath)
    $argList.Add("--spec-type");   $argList.Add("ngram-mod")
    if ($NoMtp.IsPresent) {
        $argList.Add("--mtp"); $argList.Add("0")
    } elseif ($Mtp -ge 0) {
        $argList.Add("--mtp"); $argList.Add("$Mtp")
    }
} else {
    if ($finalMtp -gt 0) {
        $argList.Add("--spec-type"); $argList.Add("ngram-mod")
        $argList.Add("--mtp");       $argList.Add("$finalMtp")
    } else {
        # With --mtp 0 on prime, omit --spec-type ngram-mod to avoid +860 MB ngram verify scratch bloat.
        $argList.Add("--mtp"); $argList.Add("0")
    }
}

if ($Arena.IsPresent) {
    if ($Profile -eq "pc-16gb-128k") {
        Write-Warning "16 GB RAM cannot pin ~14.8 GB model weights without heavy paging; omit -Arena on pc-16gb-128k."
    } elseif ($ramFreeGiB -lt 16.5) {
        Write-Warning "Free RAM ($ramFreeGiB GiB) is below 16.5 GiB; --arena pins ~14.8 GiB model weights and may swap heavily."
    }
    $argList.Add("--arena")
}

# Dynamic Dual-Monitor-Safe VRAM Budgeting (RTX 4060 WDDM spillover cliff at ~7,570 MiB total_ded_mib).
# When -KvGrow is active without explicit -FullVram, keep default margin so dynamic KV expansion can evict experts cleanly.
$canBudgetVram = ($vramTotalMiB -gt 0)
$wantDynamicBudget = (-not $NoFullVram.IsPresent) -and (
    ($isPrime -and ((-not $useKvGrow) -or $FullVram.IsPresent)) -or
    ((-not $isPrime) -and ($FullVram.IsPresent -or ($vramFreeMiB -ge 7700)))
)

if ($wantDynamicBudget -and $canBudgetVram) {
    $kvPer128kMap = @{
        "turbo3"   = 500.0
        "turbo3-2" = 610.0
        "turbo2"   = 720.0
        "turbo4"   = 680.0
        "turbo4-3" = 620.0
        "turbo4-2" = 590.0
        "q8"       = 1350.0
        "q4"       = 700.0
        "q2"       = 450.0
        "f16"      = 2600.0
    }
    $kvKey = $finalKv.ToLowerInvariant()
    $kvPer128k = if ($kvPer128kMap.ContainsKey($kvKey)) { $kvPer128kMap[$kvKey] } else { 720.0 }
    $kvMB = if ($useKvGrow) { 4.0 } else { $kvPer128k * ($finalCtx / 131072.0) }

    $prefillSlabMap = @{
        "512"     = 214.0
        "1024"    = 346.0
        "2048"    = 611.0
        "4096"    = 1142.0
        "dynamic" = 147.0
    }
    $prefillMB = if ($prefillSlabMap.ContainsKey($finalChunk)) { $prefillSlabMap[$finalChunk] } else { 214.0 }

    $mtpExtraMB       = if ($finalMtp -gt 1) { 63.0 * ($finalMtp - 1) } else { 0.0 }
    $loraExtraMB      = if ($loraSpec -ne "") { if ($LoraBakeF32.IsPresent) { 652.0 } else { 70.0 } } else { 0.0 }
    $visionGpuExtraMB = if ($VisionGpu.IsPresent) { 950.0 } else { 0.0 }
    $dflashExtraMB    = if ($useDFlash) { 460.0 } else { 0.0 }

    $estWeightsAndStateMB = 2060.0 + (220.0 * ($finalCtx / 131072.0)) + $mtpExtraMB + $prefillMB + $kvMB + $loraExtraMB + $visionGpuExtraMB + $dflashExtraMB
    if ($vramTotalMiB -le 9000) {
        $targetDedMB = [Math]::Min(7350, $vramTotalMiB - 838) - $VramHeadroomMB
    } else {
        $targetDedMB = ($vramTotalMiB - 900) - $VramHeadroomMB
    }
    $expertBudgetMB = [Math]::Max(256, [int][Math]::Floor($targetDedMB - $vramUsedMiB - 330.0 - $estWeightsAndStateMB))

    if ($isPrime -and ($finalChunk -eq "dynamic")) {
        $arenaBudgetMB = [Math]::Max(256, $expertBudgetMB - 150)
        $envChanges["STRATA_ARENA_MB"] = "$arenaBudgetMB"
        $budgetVar = "STRATA_ARENA_MB=${arenaBudgetMB}MB"
    } else {
        $envChanges["STRATA_EXPERT_MB"] = "$expertBudgetMB"
        $budgetVar = "STRATA_EXPERT_MB=${expertBudgetMB}MB"
    }
    $argList.Add("--vram-margin"); $argList.Add("0")
    $budgetReason = if ($FullVram.IsPresent) { "forced" } else { "dynamic WDDM-safe cap <= ${targetDedMB} MiB" }
    $vramModeLabel = "Dynamic Spillover-Safe ($budgetReason, $budgetVar, --vram-margin 0)"
} else {
    if ($useKvGrow) {
        $vramModeLabel = "Dynamic KV-Grow Safe (STRATA_KV_GROW_MOE=1, default 512MB margin)"
    } else {
        $vramModeLabel = "Standard WDDM-Safe (default 512MB margin)"
    }
    if (($Profile -eq "extreme-768k") -and (-not $useKvGrow)) {
        Write-Warning "extreme-768k without -KvGrow may OOM with $vramFreeMiB MiB free."
    }
}

foreach ($ea in $ExtraArgs) {
    if (-not [string]::IsNullOrWhiteSpace($ea)) {
        $argList.Add($ea)
    }
}

$primeFlagsDisplay = if ($isPrime) {
    $specDesc = if ($useDFlash) { "DFlash2+ngram-mod" } elseif ($finalMtp -gt 0) { "mtp=$finalMtp+ngram-mod" } else { "mtp=0" }
    "chunk=$finalChunk, prefill-cpu=$usePrefillCpu, pin=$usePin, $specDesc, kv-grow=$useKvGrow, tail-skip=$(if ($useTurbo) { 6 } else { 0 })"
} else {
    "legacy ($Binary), chunk=$finalChunk, mtp=$finalMtp"
}

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) - RustingStrata CUDA Launcher" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Binary   : $exeName ($Binary)"
Write-Host " Profile  : $Profile -> $($pCfg.Desc)"
Write-Host " Models   : $resolvedModelDir"
Write-Host " Endpoint : http://$($ListenHost):$Port/v1  (OpenAI & Anthropic APIs + Web UI)"
Write-Host " Mode     : $modeLabel (threads=$finalThreads, ram-margin=${ramMargin}MB, cache-ram=${cacheRam}MB, arena=$($Arena.IsPresent))"
Write-Host " Tuning   : $primeFlagsDisplay"
Write-Host " VRAM Mode: $vramModeLabel"
Write-Host " LoRA     : $loraDisplay"
Write-Host " Vision   : $visionDisplay"
Write-Host " Live GPU : $vramFreeMiB MiB free / $vramTotalMiB MiB total ($vramUsedMiB MiB used)"
Write-Host " Live RAM : $ramFreeGiB GiB free / $ramTotalGiB GiB total ($physCores physical CPU cores)"
Write-Host "==================================================================" -ForegroundColor Cyan

if ($DryRun.IsPresent) {
    $envSummary = ($envChanges.GetEnumerator() | Sort-Object Name | ForEach-Object {
        if ($null -eq $_.Value) { "$($_.Name)=<unset>" } else { "$($_.Name)=$($_.Value)" }
    }) -join "; "
    if ($envSummary -ne "") { Write-Host "[DryRun] Env: $envSummary" -ForegroundColor Yellow }
    Write-Host "[DryRun] Command:" -ForegroundColor Yellow
    Write-Host ("`"$exePath`" " + ($argList -join " "))
    exit 0
}

foreach ($k in $envChanges.Keys) {
    if ($null -eq $envChanges[$k]) {
        Remove-Item "Env:$k" -ErrorAction SilentlyContinue
    } else {
        Set-Item "Env:$k" $envChanges[$k]
    }
}

& $exePath @argList
exit $LASTEXITCODE
