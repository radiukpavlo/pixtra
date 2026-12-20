param(
  [Parameter(Mandatory=$true)][string]$GoNote,
  [Parameter(Mandatory=$true)][string]$GoSha256
)
$ErrorActionPreference='Stop'
function Pin([string]$Path, [string]$Digest) {
  if ($Digest -cnotmatch '^[a-f0-9]{64}$' -or (Get-FileHash -LiteralPath $Path).Hash.ToLowerInvariant() -cne $Digest) {
    throw 'Named P7 pin differs'
  }
}
function CheckHost {
  $battery=Get-CimInstance Win32_Battery
  if ($battery | Where-Object { $_.BatteryStatus -in 4,5 }) { throw 'BATTERY LOW' }
  if ((Get-PSDrive -Name F).Free -lt 107374182400) { throw 'F free-space floor failed' }
  $running=& $docker ps -q
  if ($LASTEXITCODE -or $running) { throw 'Container check failed' }
}
$root='__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261211-181810Z_R1_P7_precheck'
$out='__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/__PIXTRA_PRIVATE_WORK_NAME_68D59D47E317__/pixtra_r1_20261211/cxr_p7_intervals_20261211t181810z'
$code='__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-integrator-run-g3-b66615f8'
$common='__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/__PIXTRA_PRIVATE_WORK_NAME_68D59D47E317__/pixtra_r1_20261211/host_source/cxr_ph2_cpu_20261211T141201Z'
$ckpt='__PIXTRA_DRIVE_ROOT_82179DA17054__/cxr-work/ckpt/prelim01'
$volume='cxr-audit_cxr_artifacts'
$image='sha256:5734d71c34450556292213df1394977cf13bdefa31c8bc89afec5557c2455062'
$docker='__PIXTRA_DRIVE_ROOT_82179DA17054__/Program Files/Docker/Docker/resources/bin/docker.exe'
CheckHost
Pin $GoNote $GoSha256
Pin '__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261211-1955_PI_R1_PLANNED_RUNS_CONDITIONAL_GO_AFTER_PRECHECK_P1_POOLED_EXACT_CAM_FINAL.md' '38ac04b3997aa09d6ae1ebdda9de703052d5850c178e00570cac4331fea2b512'
Pin "$root/c5_command_primary.json" '7f20f65599375f3154932d0defb457f9c222604c01684d956b2ee90103df6526'
Pin "$root/p7_intervals.py" '0837961f27931abe74a24b8bde864a23fb1ec0ae8d49ea6b82481b3ea6317fe2'
Pin "$root/p7_amendment.md" 'd31ad4f4ca4c39a324dfd5254d87baeff9322c2d07f3344601cb47608cff42f5'
Pin "$common/r1_cxr_ph2_cpu.py" '9c0764110803240b6197f6edf761655f4520ad4bf25d005f07be44d24b2607b5'
Pin "$common/evaluate.py" '60fe072bc6053a8a83f6e07d4ade8e8bbd063262ce40ac39e7537a281fce8654'
$env:GIT_OPTIONAL_LOCKS='0'
$head=& rtk proxy git -C $code rev-parse HEAD
if ($LASTEXITCODE -or $head -cne 'b66615f806a92befda7aeda12d77c60c60b261dd') { throw 'Attribution code commit differs' }
$dirty=& rtk proxy git -C $code status --porcelain --untracked-files=all
if ($LASTEXITCODE -or $dirty) { throw 'Attribution source tree differs' }
if ((& $docker image inspect --format '{{.Id}}' $image) -cne $image -or $LASTEXITCODE) { throw 'Image pin differs' }
if ((& $docker volume inspect --format '{{.Name}}' $volume) -cne $volume -or $LASTEXITCODE) { throw 'Volume unavailable' }
if (-not (Test-Path -LiteralPath $ckpt -PathType Container)) { throw 'Checkpoint root unavailable' }
if (Test-Path -LiteralPath $out) { throw 'Output path exists' }
New-Item -ItemType Directory -Path $out | Out-Null
CheckHost
$argsList=@('run','--rm','--pull=never','--name','pixtra-r1-p7-intervals-20261211t181810z',
            '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
            '--cpus','4','--env','CUDA_VISIBLE_DEVICES=','--env','CXR_TORCH_THREADS=4','--env','OMP_NUM_THREADS=4','--env','MKL_NUM_THREADS=4','--env',"CXR_IMAGE_ID=$image",
            '--tmpfs','/tmp:rw,noexec,nosuid,size=1g',
            '--mount',"type=volume,src=$volume,dst=/artifacts/prelim01,volume-subpath=prelim01,readonly",
            '--mount',"type=bind,src=$code,dst=/workspace,readonly",
            '--mount',"type=bind,src=__PIXTRA_DRIVE_ROOT_82179DA17054__/cxr-archive/pretraining/v4-S05-20261017-f08bd92d/convnext_tiny_seed17,dst=/archive/pretraining/v4-S05-20261017-f08bd92d/convnext_tiny_seed17,readonly",
            '--mount',"type=bind,src=__PIXTRA_DRIVE_ROOT_82179DA17054__/cxr-archive/pretraining/v4-S05-20261017-f08bd92d/resnet50_seed17,dst=/archive/pretraining/v4-S05-20261017-f08bd92d/resnet50_seed17,readonly",
            '--mount',"type=bind,src=$ckpt,dst=/ckpt/prelim01,readonly",
            '--mount',"type=bind,src=$root,dst=/task,readonly",
            '--mount',"type=bind,src=$common,dst=/runner,readonly",
            '--mount',"type=bind,src=$out,dst=/out",
            '--entrypoint','/opt/venv/bin/python',$image,'-B','-E','-s','/task/p7_intervals.py','d31ad4f4ca4c39a324dfd5254d87baeff9322c2d07f3344601cb47608cff42f5')
& $docker @argsList
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$members=(Get-ChildItem -LiteralPath $out -File).Name
if (@(Compare-Object $members @('r1_cxr_p7_fidelity_intervals.tex','number_provenance.csv','SLOT_NAMES.txt','COMPLETE.json')).Count) {
  throw 'Aggregate output membership differs'
}
$r=[IO.File]::ReadAllText("$out/COMPLETE.json") | ConvertFrom-Json
if ($r.slots -ne 8 -or $r.amendment_sha256 -cne 'd31ad4f4ca4c39a324dfd5254d87baeff9322c2d07f3344601cb47608cff42f5') { throw 'Aggregate receipt differs' }
