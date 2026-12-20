param([ValidateSet('P2','P7')][string]$Step)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$req='__R1_COORDINATION_ROOT__/requests'
$private='__R1_R1_PRIVATE_WORK__'
$map=@{
 P2=@{Previous='P1'; Launcher="$req/20261211-181456Z_R1_P2_precheck/launch.ps1"; LauncherSha='7fee69e045a11799a515a039718f627be2f1af8aa609d130f70aaa1dec898497'; Go="$req/20261211-182603Z_Claude_main_to_integrator_R1_P2_SPAN_PRECHECK_PASS_ON_ONE_LINE_FIX.md"; GoSha='3de99d2b1c81d83b091dfa124786b03bce33926ff2040a2d0130a2e504df346f'; Out="$private/cxr_p2_span_20261211t181456z"}
 P7=@{Previous='P2'; Launcher="$req/20261211-181810Z_R1_P7_precheck/launch.ps1"; LauncherSha='ea7faf267d830ae46fa9cca594105d30b6dfc14fd17c23c8af5f3ef6a0a84f3f'; Go="$req/20261211-183116Z_Claude_main_to_integrator_R1_P7_INTERVALS_PRECHECK_PASS_ON_ASSET_NAME_FIX.md"; GoSha='65c6e12705aa9787871ebe0e1d5474fc3d1982da90e665d0999c43351cf9bbc5'; Out="$private/cxr_p7_intervals_20261211t181810z"}
}
$plan=$map[$Step]
$end=[DateTimeOffset]::Parse('2026-12-20T22:00:00Z').UtcDateTime
$previous=Join-Path $root ($plan.Previous+'_RESULT.json')
$halt=Join-Path $root 'PAUSE'
$receipt=Join-Path $root ($Step+'_RESULT.json')
function Record([string]$state,[int]$code) {
 $body=[ordered]@{state=$state;exit_code=$code;utc=[DateTime]::UtcNow.ToString('o');output=$plan.Out}
 $tmp=$receipt+'.tmp'
 [IO.File]::WriteAllText($tmp,($body | ConvertTo-Json -Compress)+"`n",[Text.Encoding]::ASCII)
 [IO.File]::Move($tmp,$receipt)
}
function Guard {
 if ((Test-Path -LiteralPath $halt) -or [DateTime]::UtcNow -ge $end) {
  throw 'PAUSE or cut-off'
 }
}
try {
 Guard
 if ((Get-FileHash -LiteralPath $plan.Launcher).Hash -ne $plan.LauncherSha -or (Get-FileHash -LiteralPath $plan.Go).Hash -ne $plan.GoSha) {throw 'Waiter pin mismatch'}
 if(Test-Path -LiteralPath $plan.Out){throw 'Destination already exists'}
 $ready=Join-Path $root ($Step+'_ARMED.txt')
 [IO.File]::WriteAllText($ready,([string]$PID)+"`n",[Text.Encoding]::ASCII)
 Write-Output "$Step armed behind $($plan.Previous)"
 $fsw=New-Object IO.FileSystemWatcher $root,([IO.Path]::GetFileName($previous))
 $fsw.EnableRaisingEvents=$true
 try {
  while (-not (Test-Path -LiteralPath $previous)) {
   Guard
   $null=$fsw.WaitForChanged([IO.WatcherChangeTypes]::Renamed,5000)
  }
 } finally {$fsw.Dispose()}
 Guard
 $prior=Get-Content -LiteralPath $previous -Raw | ConvertFrom-Json
 if($prior.state -cne 'PASS' -or $prior.exit_code -ne 0 -or -not (Test-Path -LiteralPath ($prior.output+'/COMPLETE.json'))) {
  Record 'BLOCKED' 1
  Write-Output "$Step blocked by predecessor"
  exit 1
 }
 & powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File $plan.Launcher -GoNote $plan.Go -GoSha256 $plan.GoSha
 $rc=$LASTEXITCODE
 $state=if($rc -eq 0 -and (Test-Path -LiteralPath ($plan.Out+'/COMPLETE.json'))){'PASS'}else{'STOP'}
 if($state -eq 'STOP' -and $rc -eq 0){$rc=1}
 Record $state $rc
 Write-Output "$Step $state"
 exit $rc
} catch {
 if(-not (Test-Path -LiteralPath $receipt)){Record 'BLOCKED' 1}
 Write-Output "$Step BLOCKED"
 exit 1
}
