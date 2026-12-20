<# Synthetic native-process/entry-point regressions. No Docker/AWS/credential/data operation. #>
$ErrorActionPreference = 'Stop'
$wrapper = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\scripts\host\mimic_aws.ps1'))
$tokens = $null
$parseErrors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($wrapper, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw 'Wrapper parse failed.' }
$functions = $ast.FindAll({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst]}, $false)
foreach ($function in $functions) { Invoke-Expression $function.Extent.Text }
$native = (Microsoft.PowerShell.Core\Get-Command powershell.exe -CommandType Application).Source
$script:lookups = 0
$script:checks = 0
function Get-Command {
    param($Name, $CommandType, $ErrorAction)
    if ($Name -ne 'docker.exe') { throw 'Unexpected executable lookup.' }
    $script:lookups++
    # Multiple PATH matches must still resolve to one native Windows executable.
    return @([pscustomobject]@{Source=$native}, [pscustomobject]@{Source='synthetic-invalid-second-executable'})
}
function Assert-True($Condition) {
    if (-not $Condition) { throw 'Synthetic host regression failed; private diagnostics withheld.' }
    $script:checks++
}
function Native-Arguments([string]$Code) {
    return @('-NoProfile','-NonInteractive','-EncodedCommand',[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($Code)))
}
function Assert-NativeRefusal([string]$Code, [string]$Expected) {
    $message = ''
    try { Invoke-PrivateDocker (Native-Arguments $Code) | Out-Null }
    catch { $message = $_.Exception.Message }
    Assert-True ($message -ceq $Expected)
    Assert-True (-not $message.Contains('DO-NOT-ECHO'))
}
$generic = 'REFUSED: Docker operation failed; raw diagnostics withheld.'
Assert-NativeRefusal "[Console]::Error.WriteLine('synthetic-private-DO-NOT-ECHO'); exit 4" $generic
foreach ($category in @('committed_freeze_required','writer_lock_busy_recover_only_after_stopped')) {
    $safe = "MIMIC AWS refused: $category"
    Assert-NativeRefusal "[Console]::WriteLine('$safe'); [Console]::Error.WriteLine('synthetic-private-DO-NOT-ECHO'); exit 4" $safe
    Assert-NativeRefusal "[Console]::Error.WriteLine('$safe'); [Console]::WriteLine('synthetic-private-DO-NOT-ECHO'); exit 4" $safe
}
foreach ($category in @('source_access_or_requester_pays_refused','selected_objects_exceed_60gb','copy_or_integrity_failed')) {
    $safe = "MIMIC_AWS copied=0 skipped=0 bytes=0 exit=4 category=$category"
    Assert-NativeRefusal "[Console]::WriteLine('$safe'); [Console]::Error.WriteLine('synthetic-private-DO-NOT-ECHO'); exit 4" $safe
}
Assert-NativeRefusal "[Console]::WriteLine('MIMIC AWS refused: first'); [Console]::Error.WriteLine('MIMIC AWS refused: second'); exit 4" $generic
Assert-NativeRefusal "[Console]::WriteLine('MIMIC AWS refused: bad/private-DO-NOT-ECHO'); exit 4" $generic
$normal = @(Invoke-PrivateDocker (Native-Arguments "[Console]::WriteLine('synthetic-safe-success'); [Console]::Error.WriteLine('synthetic-private-DO-NOT-ECHO'); exit 0"))
Assert-True ($normal.Count -eq 1 -and $normal[0] -ceq 'synthetic-safe-success')
# Exercise Win32 quoting with an actual native child; no shell or Docker is involved.
$temporary = Join-Path ([IO.Path]::GetTempPath()) ('cxr-aws-native-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($temporary) | Out-Null
try {
    $roundTrip = Join-Path $temporary 'native argument probe.ps1'
    [IO.File]::WriteAllText($roundTrip, '@($args) | ConvertTo-Json -Compress', [Text.UTF8Encoding]::new($false))
    $values = @('space path','literal&value','embedded"quote','__PIXTRA_DRIVE_ROOT_82179DA17054__\trailing space\')
    $got = ((Invoke-PrivateDocker (@('-NoProfile','-NonInteractive','-File',$roundTrip) + $values)) -join "`n") | ConvertFrom-Json
    Assert-True (@($got).Count -eq $values.Count)
    for ($i=0; $i -lt $values.Count; $i++) { Assert-True ($got[$i] -ceq $values[$i]) }
} finally {
    # Remove only this known synthetic file/directory, never a recursive or computed workspace deletion.
    if (Test-Path -LiteralPath $roundTrip) { Remove-Item -LiteralPath $roundTrip }
    [IO.Directory]::Delete($temporary)
}
$before = $script:lookups
$refusal = ''
try { & $wrapper -Action Stage | Out-Null } catch { $refusal = $_.Exception.Message }
Assert-True ($refusal -like 'REFUSED: a separate PI transfer go is required*')
Assert-True ($script:lookups -eq $before)
# Stage must handle a single native line as an array and preserve its safe failure category.
$phaseName = 'index'
$repo = 'synthetic-unused-repository'
$awsImage = 'synthetic-unused-image'
$plan = [pscustomobject]@{pending=1;binding='synthetic';jobs_sha256='synthetic';checks_sha256='synthetic';gate_sha256='synthetic'}
function Invoke-PrivateDocker { param([string[]]$Arguments) return 'MIMIC_AWS copied=0 skipped=0 bytes=0 exit=4 category=copy_or_integrity_failed' }
$refusal = ''
try { Invoke-Stage 'payload' $plan } catch { $refusal = $_.Exception.Message }
Assert-True ($refusal -ceq 'MIMIC_AWS copied=0 skipped=0 bytes=0 exit=4 category=copy_or_integrity_failed')
function Invoke-PrivateDocker { param([string[]]$Arguments) return 'synthetic-private-DO-NOT-ECHO' }
$refusal = ''
try { Invoke-Stage 'payload' $plan } catch { $refusal = $_.Exception.Message }
Assert-True ($refusal -ceq 'REFUSED: unexpected private worker output withheld.')
function Invoke-PrivateDocker { param([string[]]$Arguments) return 'MIMIC_AWS copied=1 skipped=0 bytes=9 exit=0 category=complete' }
$output = (Invoke-Stage 'payload' $plan 6>&1 | Out-String).Trim()
Assert-True ($output -ceq 'MIMIC_AWS copied=1 skipped=0 bytes=9 exit=0 category=complete')
Write-Output "MIMIC_AWS_HOST_TESTS checks=$script:checks powershell=$($PSVersionTable.PSVersion.Major).$($PSVersionTable.PSVersion.Minor) no_docker_or_aws=true"
