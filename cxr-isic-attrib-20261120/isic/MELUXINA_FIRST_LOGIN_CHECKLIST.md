# MeluXina first-login checklist (ISIC lane)

Prepared by the ISIC code lane (claude-opus-5-5) under the integrator's 20261119-083740Z item 3 and PI FINAL
20261119-1000 decision 2. NOT RUN. Nothing here runs before the integrator names the agent key path. This file
approves nothing; it implements MeluXina plan 4.1-4.2 (reviewed at 2ed2d89) and changes no plan value.
Revision 2 (clock 2026-11-19T12:11:09Z) adds the VPN condition of PI FINAL 20261119-1340 (plan 4.0) and the status
after the first login; the read-only script and the access-test job file are unchanged.

## VPN condition (PI FINAL 20261119-1340; MeluXina plan 4.0) - applies to EVERY MeluXina session

- MeluXina is reachable from the PC only through the PI's VPN; agents use it only while the PI's VPN is on.
- Only the PI touches the VPN: agents never install, configure, start, stop or toggle it.
- [ ] ONE connection test before each session, and only one:
  `__PIXTRA_DRIVE_ROOT_82179DA17054__\Windows\System32\OpenSSH\ssh.exe -F __PIXTRA_USER_PROFILE_CA8E13924EE1__\.cxr-meluxina-agent\config -o ConnectTimeout=20 meluxina-agent hostname`
  (or the reviewed read-only first-login script as the session's first call).
- [ ] On failure: report exactly "VPN off or MeluXina unreachable" to the integrator with the exact error text and exit
  code. No retry loop, no second probe, no other port, host or tool.
- [ ] Long work runs only as Slurm batch jobs (they run without the VPN); no interactive session is left open.

Status 2026-11-19: the agent key works; the connection test passed (login02) and the read-only checks of section 1
ran once (report 20261119-115705Z: INCOMPLETE only because `/project/scratch/__PIXTRA_HPC_ACCOUNT_965B93152EC6__` does not exist and
download.pytorch.org timed out on DNS). The integrator decided the run root `__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__/isic2017` and the
PyPI torch route (20261119-115830Z items 1-2) and gave the GO for the section 2 job as committed at c287ecf. The SSH
details of section 0 below are now carried by the agent config `__PIXTRA_USER_PROFILE_CA8E13924EE1__\.cxr-meluxina-agent\config`.

## 0. Before the login (on the PC)

- [ ] The integrator has named the agent key path (after the PI reports "agent key added").
- [ ] The key is used by PATH only. It is never printed, copied, moved, sent, attached, hashed into a message or
  added to an ssh-agent. `~/.ssh` (keys, config, known_hosts) is never read or written.
- [ ] Lane folder for SSH files, outside `~/.ssh` and outside every repository: `__PIXTRA_USER_PROFILE_177695B48836__/isic-lane-ssh/`
  holding `ssh_config` (empty or `Host *` / `ForwardAgent no` / `ControlMaster no`) and `known_hosts`.
- [ ] Host key: `ssh-keyscan -p <port> <host> > <lane>/known_hosts.candidate`, then
  `ssh-keygen -lf <lane>/known_hosts.candidate`. The fingerprint must equal the one the PI confirms from the PI's own
  login. Only then is the line moved to `<lane>/known_hosts`. A mismatch or no PI confirmation is a STOP.
- [ ] The login values [VERIFY]: host `login.lxp.lu`, port 8822, user `u104986`, project `__PIXTRA_HPC_ACCOUNT_965B93152EC6__` (plan section 1).
  A refusal or timeout is reported as UNREACHABLE, never worked around.

Command template (one call, no forwarding, no persistent session):

    ssh -F <lane>/ssh_config -i <key path> -o IdentitiesOnly=yes -o UserKnownHostsFile=<lane>/known_hosts \
        -o StrictHostKeyChecking=yes -o ForwardAgent=no -o ForwardX11=no -o ClearAllForwardings=yes \
        -p <port> <user>@<host> 'bash -s' < isic/scripts/first_login_readonly.sh > <lane>/first_login_<UTC>.log

## 1. Read-only checks (one SSH call: `isic/scripts/first_login_readonly.sh`)

Each [VERIFY] item of the MeluXina plan, and the command that settles it:

- [ ] **Login host, port, user:** a successful connection with the pinned host key; `hostname`, `id -un`.
- [ ] **Slurm version and scheduler settings:** `sinfo --version`; `scontrol show config` lines for PreemptMode,
  PreemptType, JobRequeue, **DependencyParameters** (for example `kill_invalid_depend`, which decides what happens
  to an `afterok` dependant when a dependency fails; MeluXina plan 5.1 fallback), MaxArraySize, KillWait.
- [ ] **Partitions and QoS names, limits:** `sinfo -s`, `sinfo -o '%P %a %l %D %G %c %m'`, `scontrol show partition`
  (MaxTime, DefaultTime, DefMemPerCPU, QoS); `sacctmgr show assoc` for the user (account, partition, QoS, limits);
  `sacctmgr show qos` (max wall, max TRES and jobs per user, preemption).
- [ ] **Billing rule for a 1-GPU job:** `TRESBillingWeights` of the GPU partition and `AccountingStorageTRES`; the
  accounting record of the access-test job (section 2) confirms it.
- [ ] **Storage paths and quotas:** `ls -ld` and `df -h` of `__PIXTRA_HPC_HOME_FF3048533811__/__PIXTRA_HPC_ACCOUNT_965B93152EC6__` and `/project/scratch/__PIXTRA_HPC_ACCOUNT_965B93152EC6__`;
  the site quota command (`myquota`, `quota` or `lfs quota`, whichever exists); the scratch purge policy from the
  login message.
- [ ] **Software:** `module`, `git`, `python3`, `curl`, `uv`, `apptainer`; `module avail env/release`,
  `Apptainer`, `Python`.
- [ ] **Outbound HTTPS from the login node** (HEAD requests, status line only, nothing downloaded): PyPI simple and
  files hosts, the PyTorch wheel index, the ISIC S3 file host, the ISIC Archive API. A missing route is the input
  for open questions M2 (wheelhouse) and M5 (copying the local archives).
- [ ] **Accounting command:** `sacct` for the user today (should be empty before the access test).

The log stays in the lane folder. The access receipt sent to the integrator carries VALUES ONLY (names, limits,
paths, quotas, versions, HTTP status lines), no key material, no environment dump.

## 2. One bounded test job (only after the integrator's SEPARATE go)

- [ ] `isic/slurm/access_test.sbatch` with the verified partition, QoS and GPU flag names (the file is updated by a
  reviewed commit if any name differs): 1 GPU, at most 5 minutes; `nvidia-smi` (name, memory, driver), `lscpu`,
  `free -g`, `CUDA_VISIBLE_DEVICES`.
- [ ] Afterwards `sacct -j <id> -o JobID,Partition,AllocTRES%60,Elapsed,State` and the site usage command show how
  the job was billed.
- [ ] Driver check for the CUDA runtime of the PyPI torch 2.14.0 wheel (plan section 2, route D). Settled since: the
  wheel is a CUDA 13.0 build (requirement file, GO 20261119-144710Z); the access-test driver 610.57.04 is CUDA 13.3.
- [ ] The job's AllocTRES and billing (`scontrol show job <id>` while it runs or right after): does a 1-GPU job bill a
  whole node? (Plan 6.1 budget rule.) GPU name, memory, driver and billing stay [VERIFY] until this job reports.

## 3. Return

- An access receipt request file to the integrator: every [VERIFY] value now verified, the ones still open, and any
  difference from the plan's assumed names (each such difference needs a reviewed change of the Slurm files before
  any study job).
- No environment build, download, cache or smoke job follows without the integrator's go for that stage.
