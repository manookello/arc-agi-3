# Push a notebook as nancyadhiambo -- only after every attached source is proven readable.
#
#   powershell -ExecutionPolicy Bypass -File tools\push_as_nancy.ps1 -Dir kaggle_submission_avo
#   powershell -ExecutionPolicy Bypass -File tools\push_as_nancy.ps1 -Dir kaggle_sft_eval\v3
#
# Why the probes: `kaggle kernels push` writes to whoever is authenticated and silently DROPS any
# source that account cannot read, then starts the run anyway. Losing `corvid-source` means no
# serving_wheels, so Qwen3.8 never loads; losing a kernel source (the 09-21 failure) means no
# adapter or no data. Either way the GPU quota burns for nothing. A 403 is a blocker.
# The token is read from outside the repo and never printed.

#   -DryRun   run every check, then stop before pushing. Use it for ANY test of this script: on
#             2026-09-23 a "test" run against kaggle_submission_corvid passed every check and
#             launched an unplanned GPU run, because that notebook's metadata already named
#             nancyadhiambo.

#   -Account / -TokenFile   push as another account. The kernel-metadata.json id must name that account.
#             -TokenFile none drops KAGGLE_API_TOKEN for this process and uses the CLI's own login
#             (~\.kaggle\credentials.json, OAuth). On 2026-10-12 that was the user's amosokello451, while the
#             user-level KAGGLE_API_TOKEN and even ~\.kaggle\access_token.amosokello451.bak authenticated as
#             nancyadhiambo. The username check below catches any such mix-up before a push.

param([Parameter(Mandatory = $true)][string]$Dir, [switch]$DryRun,
      [string]$Account = "nancyadhiambo", [string]$TokenFile = "D:\kaggle_creds_nancy\token.txt")

$ErrorActionPreference = "Continue"
$tokenFile = $TokenFile
$expected = $Account
$here = (Resolve-Path (Join-Path (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)) $Dir) -ErrorAction SilentlyContinue)
if (-not $here -or -not (Test-Path (Join-Path $here "kernel-metadata.json"))) {
    Write-Host "ABORT: no kernel-metadata.json under $Dir"; exit 1
}
$here = $here.Path
if ((Get-Content (Join-Path $here "kernel-metadata.json") -Raw | ConvertFrom-Json).id -notlike "$expected/*") {
    Write-Host "ABORT: kernel-metadata.json id is not under $expected"; exit 1
}

if (-not $tokenFile -or $tokenFile -eq "none") {
    # `powershell -File` drops an empty-string argument, so "none" is the spelling that survives the command line
    Remove-Item Env:KAGGLE_API_TOKEN -ErrorAction SilentlyContinue
} else {
    if (-not (Test-Path $tokenFile)) { Write-Host "ABORT: no token at $tokenFile"; exit 1 }
    # The file may hold more than one token, one per line (2026-09-28 it held two, both valid for
    # nancyadhiambo). Reading it as one string sent both in a single header and the CLI died -- use the first.
    $env:KAGGLE_API_TOKEN = ((Get-Content $tokenFile) | Where-Object { $_.Trim() } | Select-Object -First 1).Trim()
}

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
foreach ($k in $meta.kernel_sources)  { $probes += ,@("kernel $k",  { param($s) kaggle kernels files $s }, $k) }

$failed = $false
foreach ($p in $probes) {
    $out = (& $p[1] $p[2] 2>&1 | Out-String)
    # a paginated listing starts with a random page token, which can contain "403" (2026-10-11: "...U4403aJT...")
    $out = (($out -split "`n") | Where-Object { $_ -notmatch "^Next Page Token = " }) -join "`n"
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

if ($DryRun) {
    Write-Host "DRY RUN: all sources readable; $($meta.id) would be pushed. Nothing was pushed."
    exit 0
}
Write-Host "all sources readable -- pushing"
$push = (kaggle kernels push -p $here 2>&1 | Out-String)
Write-Host $push.Trim()
if ($push -match "not valid") {
    Write-Host "WARNING: a source was dropped despite the probes. Stop it: kaggle kernels delete -y $($meta.id)"
    exit 1
}
kaggle kernels status $meta.id
