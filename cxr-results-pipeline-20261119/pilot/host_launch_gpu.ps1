<#
.SYNOPSIS
  Pilot 01: wait, run the GPU isolation check, and start the five-fold GPU chain only if the host is isolated.
.DESCRIPTION
  Gives the PI time to minimise windows, then runs scripts\host\gpu_isolation_check.ps1 (rule R1) and saves its
  output to pilot\results\pilot01\isolation_check.txt (copied into every fold directory by run_gpu_all.sh).
  Starts `docker compose run -d --name cxr-pilot-gpu cxr bash pilot/run_gpu_all.sh` only when the check exits 0.
      powershell -NoProfile -ExecutionPolicy Bypass -File pilot\host_launch_gpu.ps1 -DelaySeconds 60
#>
param([int]$DelaySeconds = 60)
$ErrorActionPreference = 'Continue'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PATH = "$env:ProgramFiles\Docker\Docker\resources\bin;" + $env:PATH
$out = Join-Path $repo 'pilot\results\pilot01\isolation_check.txt'
New-Item -ItemType Directory -Force (Split-Path $out) | Out-Null
Start-Sleep -Seconds $DelaySeconds
$text = & powershell -NoProfile -ExecutionPolicy Bypass -File scripts\host\gpu_isolation_check.ps1 2>&1 | Out-String
$code = $LASTEXITCODE
("checked_utc: " + (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') + "`r`nexit_code: $code`r`n" + $text) |
    Out-File -Encoding utf8 $out
if ($code -ne 0) { Write-Output "NOT LAUNCHED (isolation check exit $code)"; Write-Output $text; exit 1 }
docker compose run -d --name cxr-pilot-gpu cxr bash pilot/run_gpu_all.sh
Write-Output "LAUNCHED cxr-pilot-gpu"
Write-Output $text
