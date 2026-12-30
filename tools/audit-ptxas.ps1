param(
    [string]$DllPath = "C:\LLM\ampere-turbo\llama.cpp\build-z7\bin\ggml-cuda.dll",
    [switch]$Strict,
    [string]$Pattern = "iq3u4|ampere_sparse|[0-9]+t2_"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $DllPath)) {
    Write-Error "DLL not found: $DllPath"
    exit 2
}

$cuobj = (Get-Command cuobjdump -ErrorAction SilentlyContinue).Source
if (-not $cuobj -and $env:CUDA_PATH) {
    $cand = Join-Path $env:CUDA_PATH "bin\cuobjdump.exe"
    if (Test-Path $cand) { $cuobj = $cand }
}
if (-not $cuobj) {
    Write-Error "cuobjdump.exe not found in PATH or CUDA_PATH"
    exit 2
}

$lines = & $cuobj --dump-resource-usage $DllPath
if ($LASTEXITCODE -ne 0) {
    Write-Error "cuobjdump failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

$kernels = @()
for ($i = 0; $i -lt $lines.Count; $i++) {
    $line = $lines[$i]
    if ($line -match '^\s*Function\s+(\S+):') {
        $fn = $Matches[1]
        if ($fn -cmatch $Pattern -and ($i + 1) -lt $lines.Count) {
            $res = $lines[$i + 1]
            $reg = 0; $stack = 0; $shared = 0; $local = 0
            if ($res -match 'REG:(\d+)')    { $reg    = [int]$Matches[1] }
            if ($res -match 'STACK:(\d+)')  { $stack  = [int]$Matches[1] }
            if ($res -match 'SHARED:(\d+)') { $shared = [int]$Matches[1] }
            if ($res -match 'LOCAL:(\d+)')  { $local  = [int]$Matches[1] }
            $kernels += [PSCustomObject]@{
                Name   = $fn
                Reg    = $reg
                Stack  = $stack
                Shared = $shared
                Local  = $local
            }
        }
    }
}

$maxReg = if ($kernels.Count -gt 0) { ($kernels | Measure-Object -Property Reg -Maximum).Maximum } else { 0 }
$maxShared = if ($kernels.Count -gt 0) { ($kernels | Measure-Object -Property Shared -Maximum).Maximum } else { 0 }
$spills = $kernels | Where-Object { $_.Stack -gt 0 -or $_.Local -gt 0 }

Write-Host ("=== Ampere sm_86 Kernel Resource Audit ({0}) ===" -f (Split-Path $DllPath -Leaf))
Write-Host ("Pattern      : {0}" -f $Pattern)
Write-Host ("Kernel count : {0}" -f $kernels.Count)
Write-Host ("Max REG      : {0}" -f $maxReg)
Write-Host ("Max SHARED   : {0} B" -f $maxShared)
Write-Host ("Spill count  : {0}" -f $spills.Count)

if ($spills.Count -gt 0) {
    Write-Host "`nKernels with non-zero STACK or LOCAL spill:"
    $spills | Sort-Object -Property Stack, Local -Descending | ForEach-Object {
        Write-Host ("  REG:{0,3} STACK:{1,3} LOCAL:{2,3} SHARED:{3,5}  {4}" -f $_.Reg, $_.Stack, $_.Local, $_.Shared, $_.Name)
    }
    if ($Strict) {
        Write-Error "Strict spill audit failed: $($spills.Count) kernel(s) spill to STACK/LOCAL."
        exit 1
    }
} else {
    Write-Host "PASS: 0 B STACK/LOCAL spill across all audited kernels."
}

exit 0
