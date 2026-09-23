# Push the AVO notebook as nancyadhiambo -- only after every attached source is proven readable.
#
#   powershell -ExecutionPolicy Bypass -File kaggle_submission_avo\push_as_nancy.ps1
#
# Why the probes: `kaggle kernels push` writes to whoever is authenticated and silently DROPS any
# source that account cannot read, then starts the run anyway. Losing `corvid-source` means no
# serving_wheels, so Qwen3.8 never loads and the GPU quota burns for nothing. A 403 is a blocker.
# The token is read from outside the repo and never printed.

$ErrorActionPreference = "Continue"
$tokenFile = "D:\kaggle_creds_nancy\token.txt"
$expected = "nancyadhiambo"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Test-Path $tokenFile)) { Write-Host "ABORT: no token at $tokenFile"; exit 1 }
$env:KAGGLE_API_TOKEN = (Get-Content $tokenFile -Raw).Trim()

$config = (kaggle config view | Out-String)
if ($config -notmatch "username:\s*$expected") {
    Write-Host "ABORT: authenticated account is not $expected"
    Write-Host ($config -split "`n" | Where-Object { $_ -match "username" })
    exit 1
}
Write-Host "account: $expected"

$meta = Get-Content (Join-Path $here "kernel-metadata.json") -Raw | ConvertFrom-Json
$probes = @()
foreach ($d in $meta.dataset_sources) { $probes += ,@("dataset $d", { param($s) kaggle datasets files $s }, $d) }
foreach ($m in $meta.model_sources)   { $probes += ,@("model $m",   { param($s) kaggle models instances versions files $s }, $m) }
foreach ($c in $meta.competition_sources) { $probes += ,@("competition $c", { param($s) kaggle competitions files $s }, $c) }

$failed = $false
foreach ($p in $probes) {
    $out = (& $p[1] $p[2] 2>&1 | Out-String)
    $bad = ($LASTEXITCODE -ne 0) -or ($out -match "403|404|Forbidden|Not Found|not found|Permission")
    if ($bad) {
        $failed = $true
        Write-Host ("  FAIL  {0}: {1}" -f $p[0], ($out.Trim() -split "`n" | Select-Object -First 1))
    } else {
        Write-Host ("  ok    {0}" -f $p[0])
    }
}
if ($failed) {
    Write-Host "ABORT: a source is unreadable as $expected. Share it with $expected (Can view) and re-run. Nothing was pushed."
    exit 1
}

Write-Host "all sources readable -- pushing"
$push = (kaggle kernels push -p $here 2>&1 | Out-String)
Write-Host $push.Trim()
if ($push -match "not valid") {
    Write-Host "WARNING: a source was dropped despite the probes. Stop it: kaggle kernels delete -y $($meta.id)"
    exit 1
}
kaggle kernels status $meta.id
