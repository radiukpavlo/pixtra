param(
  [Parameter(Mandatory=$true)][string]$GoNote,
  [Parameter(Mandatory=$true)][string]$GoSha256
)
$ErrorActionPreference='Stop'
function Pin([string]$Path, [string]$Digest) {
  if ($Digest -cnotmatch '^[a-f0-9]{64}$' -or (Get-FileHash -LiteralPath $Path).Hash.ToLowerInvariant() -cne $Digest) {
    throw 'Named P7 retry pin differs'
  }
}
$root='__R1_COORDINATION_ROOT__/requests/20261212T213100Z_R1_P7_LOOKUP_FIX_PRECHECK'
$control='__R1_R1_PRIVATE_WORK__/p7_retry_control_20261212T213100Z'
$out='__R1_R1_PRIVATE_WORK__/cxr_p7_intervals_retry_20261212t213100z'
$launcher="$root/launch.ps1"
Pin $GoNote $GoSha256
Pin $launcher 'e4a3cd09fe1bf3dbfd68eece9262fde31359fec25ff41366178306e78e73013f'
Pin '__R1_COORDINATION_ROOT__/requests/20261212-2329_PI_R1_P7_KEYERROR_FIND_FIX_RUN_ONCE_ASK_AGAIN_IF_SECOND_STOP_FINAL.md' '7b358eb019e7f0eab69802bf30f9c0df472d91874b0d6bdece7fcbd5a148d358'
if (Test-Path -LiteralPath $control) { throw 'P7 retry control exists; STOP and ask PI' }
if (Test-Path -LiteralPath $out) { throw 'P7 retry output exists; STOP and ask PI' }
$powerShell=(Get-Process -Id $PID).Path
New-Item -ItemType Directory -Path $control -ErrorAction Stop | Out-Null
$stdout="$control/launch.stdout.log"
$stderr="$control/launch.stderr.log"
$temp="$control/P7_RESULT.json.tmp"
$result="$control/P7_RESULT.json"
$exitCode=1
$state='STOP'
try {
  $command='$ErrorActionPreference=''Stop''; try { & '''+$launcher.Replace("'","''")+''' -GoNote '''+$GoNote.Replace("'","''")+''' -GoSha256 '''+$GoSha256.Replace("'","''")+'''; exit $LASTEXITCODE } catch { [Console]::Error.WriteLine(''P7 launcher STOP''); exit 1 }'
  $encoded=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($command))
  $process=Start-Process -FilePath $powerShell -ArgumentList @('-NoLogo','-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-EncodedCommand',$encoded) -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
  $exitCode=$process.ExitCode
  if ($exitCode -eq 0) { $state='PASS' }
} catch {
  $exitCode=1
}
$record=[ordered]@{state=$state;exit_code=$exitCode;utc=[DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ssZ');output=$out}
$bytes=[Text.Encoding]::ASCII.GetBytes(($record | ConvertTo-Json -Compress) + [char]10)
$stream=[IO.File]::Open($temp,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write,[IO.FileShare]::None)
try {
  $stream.Write($bytes,0,$bytes.Length)
  $stream.Flush($true)
} finally {
  $stream.Dispose()
}
[IO.File]::Move($temp,$result)
Write-Output ('P7 RESULT state={0} exit_code={1}' -f $state,$exitCode)
exit $exitCode
