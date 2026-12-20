# MeluXina first-login checklist (ISIC lane)

Prepared by the ISIC code lane (claude-opus-5-5) under the integrator's 20261119-083740Z item 3 and PI FINAL
20261119-1000 decision 2. NOT RUN. Nothing here runs before the integrator names the agent key path. This file
approves nothing; it implements MeluXina plan 4.1-4.2 (reviewed at 2ed2d89) and changes no plan value.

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
- [ ] Driver check for CUDA 12.6 wheels (MeluXina plan section 2).

## 3. Return

- An access receipt request file to the integrator: every [VERIFY] value now verified, the ones still open, and any
  difference from the plan's assumed names (each such difference needs a reviewed change of the Slurm files before
  any study job).
- No environment build, download, cache or smoke job follows without the integrator's go for that stage.
