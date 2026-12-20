param(
  [Parameter(Mandatory=$true)][string]$GoNote,
  [Parameter(Mandatory=$true)][string]$GoSha256
)
$ErrorActionPreference='Stop'
function Pin([string]$Path, [string]$Digest) {
  if ($Digest -cnotmatch '^[a-f0-9]{64}$' -or (Get-FileHash -LiteralPath $Path).Hash.ToLowerInvariant() -cne $Digest) {
    throw 'Named preflight pin differs'
  }
}
$battery=Get-CimInstance Win32_Battery
if ($battery | Where-Object { $_.BatteryStatus -in 4,5 }) {throw 'BATTERY LOW'}
if ((Get-PSDrive -Name F).Free -lt 107374182400) {throw 'F free-space floor failed'}
$docker='__R1_DOCKER_INSTALL_ROOT__/resources/bin/docker.exe'
$running=& $docker ps -q
if ($LASTEXITCODE -or $running) {throw 'Docker check failed or container already running'}
$root='__R1_R1_PRIVATE_WORK__/host_source/cxr_ph2_cpu_20261211T141201Z'
$out='__R1_R1_PRIVATE_WORK__/cxr_pointing_values_20261211T141201Z'
$image='sha256:5734d71c34450556292213df1394977cf13bdefa31c8bc89afec5557c2455062'
Pin $GoNote $GoSha256
Pin '__R1_COORDINATION_ROOT__/requests/20261211-1605_PI_R1_PH2_CHEST_LOCAL_CPU_RECOVERY_NAMED_READ_GO_FINAL.md' '9a053e1ea541ff084fa0b4f174ab83e8d34e66dc9435612e80bb6696a4a36a1f'
Pin '__R1_R1_INTEGRATOR_ROOT__/protocol/amendments_round1_ph2_chest_cpu_20261211T141201Z.md' 'b33ca747504c09a4e6f72cbab9947c115d94773e7f214db6f50031da2b8f53e0'
Pin "$root/r1_cxr_ph2_cpu.py" '9c0764110803240b6197f6edf761655f4520ad4bf25d005f07be44d24b2607b5'
Pin "$root/evaluate.py" '60fe072bc6053a8a83f6e07d4ade8e8bbd063262ce40ac39e7537a281fce8654'
if ((& $docker image inspect --format '{{.Id}}' $image) -cne $image -or $LASTEXITCODE) {
  throw 'Pinned image is unavailable'
}
$volume='cxr-audit_cxr_artifacts'
if ((& $docker volume inspect --format '{{.Name}}' $volume) -cne $volume -or $LASTEXITCODE) {
  throw 'Named artifacts volume is unavailable'
}
if (Test-Path -LiteralPath $out) {throw 'Output folder already exists'}
New-Item -ItemType Directory -Path $out | Out-Null
$running=& $docker ps -q
if ($LASTEXITCODE -or $running) {throw 'Docker check failed or container already running'}
if ((Get-PSDrive -Name F).Free -lt 107374182400) {throw 'F free-space floor failed'}
$battery=Get-CimInstance Win32_Battery
if ($battery | Where-Object { $_.BatteryStatus -in 4,5 }) {throw 'BATTERY LOW'}
$argsList=@('run','--rm','--pull=never','--name','pixtra-r1-ph2-cxr-20261211t141201z',
            '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
            '--cpus','4','--memory','12g','--env','CUDA_VISIBLE_DEVICES=',
            '--tmpfs','/tmp:rw,noexec,nosuid,size=512m',
            '--mount',"type=volume,src=$volume,dst=/artifacts,volume-subpath=prelim01,readonly",
            '--mount',"type=bind,src=$root,dst=/runner,readonly",
            '--mount',"type=bind,src=$out,dst=/out",
            '--entrypoint','/opt/venv/bin/python',$image,'-B','-E','-s','/runner/r1_cxr_ph2_cpu.py',
            '--amendment-sha256','b33ca747504c09a4e6f72cbab9947c115d94773e7f214db6f50031da2b8f53e0')
& $docker @argsList
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$names=Get-ChildItem -LiteralPath $out -File | ForEach-Object {$_.Name}
$expected=@('r1_cxr_pointing_recovery_values.tex','number_provenance.csv','SLOT_NAMES.txt','COMPLETE.json')
if (@(Compare-Object $names $expected).Count) {throw 'Output set differs'}
$receipt=Get-Content -LiteralPath "$out/COMPLETE.json" -Raw | ConvertFrom-Json
if ($receipt.slots -ne 34 -or $receipt.amendment_sha256 -cne 'b33ca747504c09a4e6f72cbab9947c115d94773e7f214db6f50031da2b8f53e0') {throw 'Output receipt differs'}
foreach ($record in $receipt.files.PSObject.Properties) {Pin "$out/$($record.Name)" $record.Value}
