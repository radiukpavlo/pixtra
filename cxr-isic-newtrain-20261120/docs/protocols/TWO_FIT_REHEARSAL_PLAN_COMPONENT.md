# Two-fit rehearsal increment 2a: App specification, generated L1 anchor and plan (generated only)

Authority: the integrator's 25 October 01:19 ruling in coordination request
`20261025-0119_Codex_integrator_to_Stream2_0109_Q1_Q2_AND_INCREMENT2a_RULINGS.md`
(SHA-256 `df2838013f97749c56d83a56b0a445a0a76b7127c99143e2176d430f2deda318`), on the plan
`20261025-0109_stream2_to_Codex_integrator_NEXT_PREREQUISITE_PLAN.md`
(SHA-256 `6363620df796970dda78e8760dfed533af0b1201b6c0f5b6af786b9301a74190`), corrected under
R-1 to R-3 and D-9 of the integrator's 25 October 02:11 ruling
`20261025-0211_Codex_integrator_to_Stream2_bfe0600_SOURCE_AND_r21_PRELAUNCH_RULING.md`
(SHA-256 `6a73b80403096ebc85b35a9a8499722a68e1b2872106ac83e67d6c96cad559b4`), and under S-1 of the
25 October 05:35 ruling
`20261025-0535_Codex_integrator_to_Stream2_c8bcf23_SOURCE_r22_PRELAUNCH_REQUEST_CHANGES.md`
(SHA-256 `49ce7a78f28f7cbc36f309030db2c543cdac73ddb16a393ace3bd617a188dce7`), and under D-F (with
F-1 to F-6) and D-O of the 25 October 09:18 ruling
`20261025-0918_Codex_integrator_to_Stream2_0900_FENCE_DESIGN_FIVE_PATH_CHILD_AND_L2T_RULING.md`
(SHA-256 `cd1f73d9458927fbec4ec8d4d3c5378f5c473bcfb8cab0c86b51336c263346db`).
The design is REV3 as amended by REV4 and the REV3/REV4 dispositions with B1 to B4,
the 1653 D1 to D9 rulings and the 1729 E1 to E5 rulings. This document adds no protocol
value. Every number below is either an accepted constant of
`cxr_audit.cloud.rehearsal_terms` or an engineering guard labelled as one.

The rehearsal stays `NOT_LAUNCHED`. Under REV5 as accepted AS MODIFIED (the 1928 R-a and R-b
rulings, after PI1857 M-4 and M-6), a written-provider terms record stays `BLOCKED_PROVIDER_TERMS`,
and a `cxr_audit.modal_provider_terms/2` record on the `pi_m4_residual_risk_synthetic` basis is
reported `ASSUMED_UNDER_M4`: planned bounds under assumptions for the synthetic rehearsal only,
never verified provider terms or a provider-enforced ceiling. The run ceiling is US$5.00; each fit
keeps its 300 billable seconds and its exact admitted envelope, with an additional US$2.50 cap.
Nothing in this increment makes a cloud or provider call, imports the Modal SDK, creates an App, reads an account,
credit, bill or provider record, or writes the project's ledger.

## Invocation and status

```text
python -m cxr_audit.cli rehearsal --mode plan --terms <terms record> --terms-sha256 <sha256> [--trace-report <new file>]
python -m cxr_audit.cli rehearsal --mode plan --fit resnet50 ...          # refused: fit_not_applicable
python -m cxr_audit.cli rehearsal --mode rehearse --fit convnext_tiny     # refused: cloud_route_disabled
python -m cxr_audit.cli rehearsal --mode reconcile --fit resnet50         # refused: cloud_route_disabled
```

- **`rehearse` and `reconcile`** print `rehearsal refused: cloud_route_disabled` and exit 4.
  This happens before any import beyond the CLI module itself, before any read, write,
  subprocess, lock, journal or ledger allocation, and whatever other options are given.
- **`plan` with `--fit`** prints `rehearsal plan refused: fit_not_applicable` and exits 4,
  with the same ordering: the plan always covers both fits, so a fit is never accepted and
  never ignored.
- **`plan` refusal order.** It refuses `terms_missing` without both options. It then reads the
  terms record with the strict record reader (no link is followed; at most `RECORD_MAX` bytes)
  and refuses `trace_exists` if a named trace path already exists. It refuses
  `terms_unpinned` or `cloud_config_unbound` before any weight length is computed: the generated
  weight length is the first point at which torch is imported. Then, whether or not a trace is
  requested, it refuses a held process or an open attempt in the trace fence (`trace_held`), an
  invalid fence (`trace_fence_invalid`) and, for a trace, a full fence (`trace_fence_full`), all
  read-only and before the weight length; an absent fence is empty and is not created.
- **Trace refusal facts.** A trace refusal prints, after the unchanged first line
  `rehearsal plan refused: <reason>`, one line `rehearsal trace facts: <JSON>` of at most
  2 KiB: only the allowlisted scalars (stage, attempt, held attempt, pid, termination, return
  code, overrun, child and end record outcomes), whether it holds and the first eight cleanup
  faults with their count. It never prints output, stderr, paths, argv, held records or
  exception text.
- **`plan` output.** It prints the report and nothing else. The printed report always has
  `launch_authorized=false` and `state=NOT_LAUNCHED`. `provider_terms` is `BLOCKED_PROVIDER_TERMS`
  for a written-provider record: a parsed record, including a generated test record, never clears
  the block. It is `ASSUMED_UNDER_M4` for an M-4 record, with that record's authority and
  limitations, and the provider-terms item then leaves the unavailable list.
- **`--trace-report`** names a new file. The candidate import trace is written to it once
  through the exclusive writer and is never overwritten.

## App specification (`cxr_audit.cloud.rehearsal_app`)

`FUNCTION_SPEC` holds the REV3 section 3.1 settings as an immutable mapping of plain values:

- `name=rehearse_fit` and GPU `L40S`;
- CPU `(4.0, 4.0)` and memory `(16384, 16384)` MiB, each given as (requested, limit);
- `retries=0`, `max_containers=1`, `min_containers=0`, `buffer_containers=0` and `scaledown_window=2`;
- `single_use_containers=True`;
- `startup_timeout` and `timeout`, which are the accepted `S_STARTUP` (30) and `T_EXECUTION` (60).

`CLIENT_DEADLINE_S` is the accepted `D_CLIENT` (105).

`check_function_spec` is a pure comparator. It refuses `app_spec_invalid` for a non-mapping and
`app_spec_mismatch` for any of these:

- a missing or extra key, including `max_inputs`, volumes, secrets, a schedule and an exit handler;
- a value of another type: `True` is not `1`, `4` is not `4.0`, and a list is not a tuple;
- any other value.

It checks a proposed mapping only. It says nothing about provider semantics, which need the
written provider terms (Q-M1 to Q-M14, unsent). `SOURCE_ALLOWLIST` is empty: no production
allowlist exists.

## Generated L1 anchor (`cxr_audit.cloud.rehearsal_anchor.append_l1`)

The anchor works on generated ledgers only. It is not wired to the CLI or the plan, and it
takes no project ledger path.

**The capability check (R-1).** The platform must provide `O_NOFOLLOW` and `O_NONBLOCK` as
positive ints and a callable `os.pread` (as bound when the module is imported). A missing,
zero, boolean or negative flag, as a shim might set, is not a capability. Without them the anchor refuses `ledger_unreadable` before it
reads the fit's lock, takes the ledger lock or opens anything.

**The held descriptor (R-1, R-3).** Under the fit's own `rehearse` lock (`require_lock`) and
the existing ledger lock (`budget.ledger_lock`):

1. The ledger's name is observed without following a link and must denote a regular file. A
   link, FIFO, directory or other non-regular name is never opened.
2. The name is opened once with `O_RDWR | O_APPEND | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`:
   never `O_CREAT` or `O_TRUNC`, so a missing ledger is never created and nothing is truncated.
   A FIFO or link swapped in after the observation cannot block or redirect the open, and the
   descriptor must denote the regular file observed (`ledger_unreadable` otherwise). Every
   later step uses this descriptor; nothing reopens the name.

The steps, in order, through that descriptor:

1. One bounded read: the held file is a regular file of at most `LEDGER_READ_MAX` bytes, no
   read asks for more than the size observed before the read, and the same identity and size
   hold after it.
2. Admission (`admit_rehearse`): the go-ahead for the run and fit, no row for the wave ID or
   the fit, no fit history, and no unreleased or after-L1 earlier lock.
3. The wave's binding: the go-ahead's wave ID, `n_fits=1` as an int, a one-line stage, and the
   App's GPU, CPU and memory.
4. The existing project guard and writer checks on the rows of that read:
   `budget.approve_rows` (the genuine `Rates`, `BudgetPolicy` and `check_wave` computation of
   `approve_wave`, with the credits the caller states, so a wave's `fixed_usd` still counts
   once), `budget.submission_row` (the approval and one-`wave_submitted`-row-per-wave checks of
   `record_submission`) and `budget.format_ledger_rows` (the CSV text of `append_ledger`).
   Any refusal there is `project_guard`.
5. The reservation check: the `projected_usd` string of the row about to be written must
   cover the exact Decimal envelope (`ledger_reservation_short` otherwise).
6. The check that nothing changed: the name still denotes the held file, which still holds
   exactly the bytes of step 1, with no read beyond their size. A replaced, linked, grown,
   missing or rewritten ledger refuses `ledger_changed`, and nothing is written.
7. The append through the held append-only descriptor, then its fsync.
8. One read-back through the same descriptor.

Notes on the steps:

- **The minimal `budget.py` support (R-3).** `approve_rows`, `submission_row` and
  `format_ledger_rows` are the bodies that `approve_wave`, `record_submission` and
  `append_ledger` already ran, separated from their reads and writes; those three functions
  now call them and behave as before. The anchor never calls a function that reads, opens or
  appends to the ledger by name. A rounded float is never taken as the exact amount. Ledger
  reservations are rounded up with `ROUND_CEILING` (`ledger_reservation`); the caller's wave
  may set `fixed_usd` to it, and any row whose stored string covers the exact amount is
  accepted.
- **What the read-back requires.** At most the earlier bytes plus the row are read. The held
  file must be exactly its earlier bytes followed by exactly the written row, and the name
  must still denote the held file. The row must be one complete line that parses to the bound
  row: action, wave ID, stage, run ID, `n_fits`, GPU, hours, the `projected_usd` written, empty
  result columns and the client. It also needs a valid UTC time, a stored amount that covers
  the exact one, exactly one `wave_submitted` row for the wave, and the fit's rows equal to
  this row.
- **The App name.** The ledger has no App-name column. The App name is bound through the
  go-ahead's (wave ID, App name) pair for the fit, which admission checks. It is written
  neither to the row nor to the note, which is free text and binds nothing. The App ID does not
  exist before J2 and is never invented.
- **What the anchor returns.** An `Anchor`: the bound values and the ledger's device, inode,
  sizes, the prefix SHA-256 and the row bytes. `ledger_row()` gives the
  `rehearsal_authority.LedgerRow` that a generated checked-input boundary may return.
  `fit_context` still checks that row independently against the go-ahead, t0 and the exact
  envelope.
- **Refusals.** A refusal before the append leaves the ledger unchanged, so the lock may be
  released `refused_before_L1`. Any failure from the append on is `l1_uncertain`: the
  submission may have been consumed. A failure of the ledger lock's own file operations, or of
  closing the held descriptor, is `ledger_unreadable` before the append may have started and
  `l1_uncertain` from then on. Nothing is retried, restored, deleted or back-filled. An
  unexpected name is never removed, and missing bytes are never read as "no submission".
- **One attempt per lock handle.** In this process a lock handle attempts its L1 write at most
  once (`l1_spent`), even when the first attempt left no bytes. Another process needs its own
  lock, which admission refuses while an earlier lock is unreleased or was released
  `at_or_after_L1`.
- **Crash between L1 and J0.** It leaves a row that admission refuses (`ledger_row_exists`) and
  that `orphan_status` classifies as `orphan_reservation`.
- **Durability.** A successful file fsync is the stated A-D1 engineering assumption only. No
  power-cut, directory-durability or operational-storage claim is made.
- **The USD5 rehearsal ceiling and the US$2.50 cap per fit** (`ceiling_check`) are not part of the anchor. The increment 2b
  orchestration must run it before the anchor.

## Plan and candidate import trace (`cxr_audit.cloud.rehearsal_plan`)

`plan_report` reads the terms record against its pinned SHA-256 and computes, for each fit:

- the accepted lifecycle and envelope;
- and, from both envelopes, the USD5 total under `ceiling_check` (each envelope within US$2.50).

The rate is the configured snapshot rate of the pinned `configs/v4/cloud.yaml`. The fresh
launch-day rate is unavailable, and r = max(fresh, configured), so every money figure is the
lower end of what a launch would reserve. The report lists every unavailable prerequisite.

`candidate_import_trace` starts one fixed child on Linux only (`trace_unsupported` elsewhere,
before any child):

- **Invocation.** The current interpreter with `-B`, run in the source root, with standard
  input from the null device and its other descriptors closed.
- **Environment.** Exactly `PYTHONPATH=<source root>`, `PYTHONDONTWRITEBYTECODE=1`,
  `PYTHONHASHSEED=0` and `PYTHONNOUSERSITE=1`.
- **What it imports.** The fixed entries `cxr_audit.cloud.rehearsal_app` and
  `cxr_audit.cloud.rehearsal_frame`, and nothing else; any other entry refuses
  `trace_entry_invalid`.
- **What it records.** The project files loaded under `cxr_audit/` (relative path and
  SHA-256), the runtime implementation and version, and the excluded top-level module names.
- **Exclusions.** Standard-library, dependency and file-less modules are excluded and only
  named.

**The child is bounded while it runs (R-2).**

- Its stdout and stderr are collected together under one combined `TRACE_OUTPUT_MAX` budget.
  No read asks for more than the remaining budget plus one byte, and the chunk that crosses the
  budget is never kept, so no more than the budget is ever held. There is no unbounded
  `communicate` or drain.

**One supervision boundary and one absolute deadline (S-1, F-5).**

- **The deadline.** It is `TRACE_TIMEOUT_S` after one monotonic reading taken before any fence
  work and before the child exists, and it is passed to every later step.
  - If, once the claim is written, less than `TRACE_KILL_OBSERVE_S` is left, no child is
    started: the attempt ends `not_started` at stage `pre_start_deadline`, and its end record
    says so.
  - Collection and the child's own exit end `TRACE_KILL_OBSERVE_S` before it.
  - A stop waits only the time left before the deadline, and never more than
    `TRACE_KILL_OBSERVE_S`.
  - A stop begun at or after the deadline polls once and records `deadline_overrun`; an overrun
    found after the finalization is recorded too.
  - **An overrun refuses (D-O).** An attempt whose final reading is at or after the deadline is
    refused `trace_failed` at stage `overrun` even when everything else succeeded. Its observed
    exit, pid and cleanup faults are kept; nothing is stopped or retried, and no report is
    published.
  - The deadline is observed once more after the end record's publication and checks. A
    crossing seen only then refuses at stage `overrun` too; an earlier primary or fence
    failure is kept. The end record keeps its own pre-publication observation and is never
    rewritten; the later observation is carried only in the refusal facts, the CLI facts line
    and the runner output, so a known reader end can stay known while this trace is refused.
    No hard interruption of a synchronous system call is claimed.
- **One boundary.** From the claim on, these steps run inside one supervision boundary: the
  claim record, `Popen`, the child record, selector construction, registration, collection,
  the exit observation, the stop, the finalization (closing the selector and both pipes) and
  the end record.
  - Any fault there, an interruption included, still stops the owned child once and closes
    what it owns.
  - Each cleanup step is guarded on its own. Each cleanup fault is recorded, and the remaining
    cleanup still runs. Only an interruption arriving between the guarded steps themselves can
    skip one, and the end then stays held.
  - An exit already observed is never erased, and no cleanup fault turns an unknown end into an
    observed one.
  - The pipes are joined only after the stop, and the join is bounded by the output budget.
- **Held by default.** Before the claim record is written, the attempt claims a hold in its
  process. Only an established known end releases it: an observed end, or a start that never
  happened (`Popen`'s own `OSError`, or `pre_start_deadline`), recorded in an end record that is
  visible, exact and consistent in the fence. So an end left unknown or unrecorded by anything
  that escapes stays held.
- **The fence before the child.** Right after the claim is published, the fence path must
  still name the held directory. Otherwise no child is started and the attempt ends
  `not_started` at stage `pre_start_fence`; its end record can reach only the held directory,
  so the end is not established and the attempt stays held.
- **What a failure keeps.** A child that cannot start, overflows the budget, overruns the
  deadline, cannot be set up, read or finalized, or exits nonzero is refused as a
  `TraceFailure`: `trace_held` when its end is unknown or not established in the fence,
  `trace_fence_invalid` or `trace_fence_full` when the fence refuses, and `trace_failed`
  otherwise. Its diagnostics are bounded, read-only facts:
  - the stage (`claim_record`, `pre_start_deadline`, `pre_start_fence`, `start`, `child_record`, `setup`,
    `collect`, `output_limit`, `deadline`, `exit`, `finalize`, `overrun`, `fence_end` or
    `held`) and the primary fault's type, with the fault chained as the cause;
  - the attempt number, the claim outcome (`fence_claim`: `published`, `failed_unpublished`,
    `failed_published` or `failed_unknown`) and the child and end record outcomes;
  - the pid (kept for a nonzero exit too), the exit status (none when unknown), and whether
    the end was observed;
  - the cleanup faults, the observation timeout used and the overrun;
  - the bytes collected and at most `TRACE_DIAGNOSTIC_MAX` bytes of stderr.

  An interruption is re-raised as itself, carrying the same facts as `trace_supervision`, with
  a different primary fault kept as its context (not its cause).
- **The hold.** An end that could not be observed or established is never a trace. It sets
  `TRACE_HOLD`, which holds the source read and any advancement, and every later trace in that
  process refuses `trace_held` at stage `held` before any child, naming the held attempt. The
  fence (below) holds the same across processes in the container. Nothing clears, repairs or
  retries the hold, and no other process is adopted. Only the owned trace child is ever stopped
  or waited for.
- **What is assumed.** Process creation (the synchronous `Popen` call), scheduling and each
  bounded wait are assumed to return promptly, and nothing here can interrupt them. So
  `TRACE_TIMEOUT_S` is an engineering bound whose overrun is recorded, not a proven wall-clock
  limit.
  - An `OSError` raised by `Popen` is taken as its own report that no child remains (CPython
    reaps a child whose exec failed before raising it). It is refused `trace_failed` at stage
    `start`, with no hold.
  - Any other fault from `Popen`, an interruption included, and an interruption arriving after
    `Popen` returns but before its child is bound, leave the creation unknown. The attempt then
    holds with no pid, and nothing is stopped.

**The trace fence (D-F, F-1 to F-6).**

- **Where.** The fixed directory `TRACE_FENCE` = `/tmp/cxr_audit_trace_fence`. No argument,
  option or environment variable selects another; generated tests replace the module constant
  for their own state only. In the validation container `/tmp` is a tmpfs that lives as long as
  the container and is shared by pytest, its real-child tests and the runner's later trace
  interpreter, so the fence outlives any one of those processes.
- **The directory.** A real directory, not a link, owned by the effective user, closed to group
  and others (mode `0o700`, created so when absent by a trace; never created by the plan's
  read-only check). It is held open by one descriptor whose identity must equal the path's
  before use, after the history check and after the end record. Every record operation goes
  through that descriptor; a missing capability (the no-follow, nonblocking, directory and
  close-on-exec flags as positive ints, and descriptor-relative open, stat, link, unlink and
  listing in the platform's own capability sets) refuses before any child.
- **Records.** `attempt-<n>.claim.json` before `Popen`, `attempt-<n>.child.json` right after
  it, and `attempt-<n>.end.json` in the finalization, each exact canonical JSON with fixed keys
  and types (no float; a timeout is an int's digits or a float's shortest round-trip decimal
  text, which parses back to the identical double; the fixed entries as a list):
  - the claim (`cxr_audit.rehearsal_trace_claim/1`): attempt, 128-bit nonce, the binding (the
    fixed entries, the argv SHA-256, the source root and the SHA-256 of `rehearsal_plan.py`,
    `rehearsal_app.py` and `rehearsal_frame.py`, only that disclosed subset, and the
    engineering constants), this process's observation domain (pid, process start, boot ID
    and scope, pid namespace, each null where unreadable) and the UTC start;
  - the child record (`/1`): attempt, nonce and the child's pid;
  - the end record (`/1`): attempt, nonce, stage, termination, pid, return code, primary
    fault type, up to 16 cleanup faults and their count, observation timeout, overrun, stdout
    and stderr byte counts, the stderr SHA-256 (never its text) and the child record outcome.
    It holds the facts as observed before its own publication.
- **Publication.** An exclusive staging file (no link followed) is written, synced and
  checked, linked to the final name (never replacing one), verified there, the directory
  synced, and only then is its own staging name unlinked. A failure keeps its staging file
  and names the step and whether the final name was already published. A publication fault
  is never taken as proof that a record is absent. The directory sync is required: unlike the
  store's `sync_directory`, which tolerates `EINVAL` and `ENOTSUP`, a failed directory sync
  stops the publication. Publication requires an actual successful directory fsync in the
  chosen container; a successful call there is still to be observed, and even a success
  establishes no durability across a reboot or a new container, nor origin, authority or
  physical persistence (D-FSYNC, 1022).
- **Bounds.** At most 24 entries, listed incrementally and refused at the 25th; every name
  must be an expected record name and every entry a regular file of at most 4 KiB, with all
  records together at most 64 KiB, checked on metadata before any body is read and again on
  the actual reads; records are opened without following a link or blocking and must be the
  file first observed.
- **Validity.** Attempts run 1 to n; child and end records need their claim and its nonce, and
  a present record must be exactly its object schema (a present `null`, scalar, list or
  boolean is invalid, never an absent record); the binding must equal this invocation's; child and end pids agree; an observed end needs an
  int return code and a pid, and either a child record or exactly a child record failure at
  stage `child_record` with the owned pid and exit; a start that never happened has no child
  record, no pid, no return code, no output, no cleanup fault and no observation timeout. A
  primary fault is named exactly at the stages `start`, `child_record`, `setup`, `collect`
  and `exit`; a success (no stage) needs an observed exit, a written child record, no cleanup
  fault and no overrun; `overrun` needs the overrun flag and no cleanup fault, and `finalize`
  a cleanup fault; an unknown end without a child record is an unknown start or a child
  record failure. Anything else, a partial or unexpected entry, or a
  replaced directory refuses `trace_fence_invalid` before any child. Nothing is created,
  removed or repaired to make a fence valid.
- **Release.** Only an exact, self-consistent end record of an observed exit or of a start
  that never happened releases an attempt. The writer checks its own end record by these same
  rules, for every child record state the fence can hold, before publishing it; a record that
  fails them is not published (`EndInconsistent`) and the attempt stays held. On every
  publication outcome, a publisher that returned normally included, the end is established
  only when a rescan finds the fence valid as a whole and exactly this end record in it; a
  partial left by an earlier record (for example a failed child record publication) keeps
  the attempt held (`FenceInvalid`) even after a clean end publication. A claim without an end, or an unknown end, refuses
  every later trace and plan `trace_held` before any child or heavy import, naming the held
  attempt. After an end record was published but its publication then failed (for example at
  the close), the fully checked visible record still releases the reader's end; the trace
  itself is refused at stage `fence_end` with the fault kept, and nothing advances. If a
  staging file or any invalid entry remains, nothing is released.
- **Attempts.** `TRACE_FENCE_MAX_ATTEMPTS` = 8; a ninth refuses `trace_fence_full`. A focused
  validation run uses three (two real-child tests and the runner's trace step), a full run
  two.
- **Limits.** The fence lasts as long as its container. It is not durable across a reboot or a
  new container, not A-D1 crash durability, not a proof of origin or authority, and gives no
  tamper resistance against another actor of the same user, which could rename it. An empty
  fence in a new container resolves nothing: across containers the hold is kept by the runner
  (which holds a failed container for the preservation flow), the wrapper's refusal of every
  prior artifact of a tag and the integrator's allocation of each attempt. No record is ever
  deleted, renamed or rewritten by this code, and no resolution route exists in it: an open
  attempt is resolved only by a separately allocated review.

The report's status is `CANDIDATE_IMPORT_TRACE_ONLY`. Its scope is the execution of the fixed
import entries only: the import machinery and the imported modules' initialization run, but no
rehearsal, plan or GPU function body and no unexecuted branch is exercised. So it is not the
production allowlist, a signer approval or proof of completeness, and its build is not observed
by the trace. Output that is not the fixed report refuses `trace_failed`. The trace child runs
only in the approved isolated Linux CPU test container; project code is never executed on
Windows.

## Release tuple and M-5 input consistency (`cxr_audit.cloud.rehearsal_release`, increment I-a)

Authority: I-a of `20261026-0521_Codex_integrator_to_Stream2_I_A_GO_RT_CR_LG_REVIEWED_DESIGN_RULINGS.md`
(SHA-256 `4988df323eae9e76b9cb8c520b0686fe569a30efc1dda6b61450c89e518c995b`), with D6-R4 and D6-R5 of
`20261026-0427_Codex_integrator_to_Stream2_D6_R1_R6_DESIGN_RULINGS_AND_NEXT_PREREQUISITES.md`
(SHA-256 `a5cd197e15de2c2a7dcb0f44ecc0c778aeac47433e131786faa3a3603375fdef`).

**Purity.** `check_release` compares supplied raw records with each other and with expected pins. It reads no
file, environment variable or clock, and it imports no cloud client.

**A pass is consistency, never authority.** The result's `status` is always `CONSISTENT_NONOPERATIONAL`. A pass
does not authenticate who wrote a file, it is not an operational acceptance, and it grants no launch. No field,
flag or argument turns it into approval.

**Expected pins come from a later controlled boundary.** `ExpectedPins` holds the whole expected release tuple and
the expected operational-manifest SHA-256.
- Without expected pins nothing is checked (`expected_authority_unavailable`).
- `OperationalAdapters` is that boundary. Nothing supplies it, so `resolve_expected` refuses
  `authority_unavailable`.

The records are strict canonical JSON with one trailing LF. Duplicate keys, floats and NaN refuse, `true` is never
the integer 1, and money travels as decimal strings.

- **`cxr_audit.rehearsal_release_tuple/1`** holds:
  - the run, and the fits `convnext_tiny` then `resnet50` exactly;
  - the 40-hex commit and tree;
  - the source-manifest SHA-256;
  - the literal image ID `im-c6kqIE0ok3hq8vPhGdnC4B`, checked as a string only, never looked up;
  - the terms SHA-256 and its `/2` schema;
  - the client runtime: a local image ID `sha256:…`, plus the SHA-256 of the lock and of the recipe;
  - the collector and storage identity digests;
  - the scope: the rehearsal purpose, US$5.00 and US$2.50;
  - the author's vendor.
- **`cxr_audit.rehearsal_source_manifest/1`** is a list of sorted, unique `{path, sha256, bytes}` entries. Each path
  is checked as text only:
  - a relative POSIX path under `src/cxr_audit/` ending in `.py`;
  - no absolute path, drive, backslash, traversal, empty, hidden or `__pycache__` component;
  - no directory and no secret-like name.

  No path is read or resolved.
- **`cxr_audit.rehearsal_operational_review/1`** has the scope `two_fit_synthetic_rehearsal_operation` and one of
  two roles:
  - the integrator's `integrator_operational_acceptance`, with verdict `ACCEPT`;
  - `other_vendor_operational_approval`, with verdict `APPROVE`, from a vendor other than the author's.

  Each review names the tuple's SHA-256, run and fits, and is not dated after the fit's L1. A component review
  refuses `review_not_operational`, and swapped roles refuse.
- **`cxr_audit.rehearsal_operational_manifest/1`** names the tuple and collects exactly both reviews' SHA-256 values.
  Its own SHA-256 must be the expected one.
- **`cxr_audit.rehearsal_pi_credit_entry/1`** names:
  - the run and the fit;
  - the operational manifest;
  - the PI1857 authority SHA-256;
  - `observed_utc`, `credits_usd` and `rate_usd_per_s`.

  Its `observed_utc` must be strictly after both reviews, not after the supplied L1 time, and at most 2 hours
  before it, inclusive. Each fit needs its own entry.

## Output containment (`cxr_audit.cloud.rehearsal_containment`, CR-R1 generated controls)

Authority:
- CR-R1 of `20261026-0614_Codex_integrator_to_Stream2_IA0709143_APPROVE_RT_CR_LG_V2_DISPOSITION.md`
  (SHA-256 `72d8eed53d9461da034080ffb2d6732133c62e95bf5886d0626bb3df98e443f6`);
- corrected under F-A to F-D and G-1 to G-5 of the source review
  `reviews/20261026_f08297b_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md`
  (SHA-256 `3674e5834635d2e079e4f406c91ba6855f60c95d92390d830766794c57b80e68`) and of
  `20261026-0717_Codex_integrator_to_Stream2_F08297B_CHANGES_RT_CR_LG_V3_DISPOSITION.md`
  (SHA-256 `76e30a01cce9c615942f3809f486cae08e174d3eb778a882487b0eb473a5b42a`).

It is a pure component, wired to no process, pipe, SDK or journal. It reads no file, environment variable or clock.

- **Default deny.**
  - `Containment` takes raw byte chunks tagged `stdout`, `stderr`, `child_stdout`, `child_stderr` or `native`.
  - It never returns raw bytes for a public sink.
  - The only kept lines are those the genuine `parse_marker_line` accepts for this run and fit, kept byte for byte.
    The predicate is bound at import, and no constructor argument replaces it. A generated fault hook runs only
    after the predicate accepts, and can only raise.
  - Everything else is dropped and counted.
- **The first incident holds and stops retention (F-A).** These are the incidents:
  - a tripwire hit;
  - an unknown source;
  - a rejected input type;
  - reaching `MARKER_RETENTION_MAX`.

  Each sets `HELD` at once; a filter fault sets `FAILED`. Either way the rest of the chunk and every later chunk are
  only counted as discarded, and no line is parsed or kept any more. Both states are sticky through `close` and later
  calls. Lines kept before a hold are diagnostic only: the record says `complete: false` and
  `evidence: diagnostic_only`.
- **Finite work per step (F-B).**
  - A chunk is processed through a memoryview in windows of at most `WINDOW_BYTES`.
  - The tripwire scans each window with at most `CARRY_BYTES` of the previous one.
  - A line buffer is checked for room before anything is appended, so it never exceeds `MARKER_LINE_MAX`.
  - After a hold, a failure or `close`, nothing is scanned or decoded.
- **The tripwire is secondary and not exhaustive.** Known shapes are Modal token prefixes, Modal headers, OAuth fields
  and presigned-URL signatures. Each carry-plus-window span is checked raw and in three one-level views:
  - percent-decoding;
  - JSON `\u00XX` unescaping;
  - base64, with the standard alphabet, runs of at least 16 characters, each decoded at its four 4-character
    alignments.

  A shape longer than the carry plus one window, another encoding, or a nested encoding is not recognized. Default
  deny is the protection. A hit records only `{family, source, window}`: never the bytes, never a digest.
- **One owner (G-1).** The constructing thread is the only one that may call `feed` and `close`. Another thread is
  refused with `containment_owner`, and the state is untouched. Pipe readers must hand chunks to the owner through
  bounded queues; that is the later process increment.
- **Exact input types first (G-2).** `type(source) is str` and `type(chunk) in (bytes, bytearray)` are checked before
  any method of either is used. A subclass or other type holds as `rejected_input` under the fixed source name
  `unknown`.
- **Limits of the claims (G-3, G-4).**
  - `MARKER_RETENTION_MAX` bounds kept marker bytes. It is not the per-attempt `G_cap` (`OUTPUT_CAP`) or `F_cap`.
  - Counted `local_raw_bytes` are local-source bytes, not provider output, and are no proof of completeness under
    `G_cap`.
  - The component does no blocking I/O and finite work per call under this contract. It does not drain a pipe,
    prove a watchdog or guarantee a writer never blocks.
  - Its regular-exception boundary is `Exception`.
- **Kept markers are observations, not public output (G-5).** A kept marker is not an authenticated provider ID, and
  it is not automatically safe to show.
- **The public channel.** `public_line` renders one registered event, with exactly its fields:
  - provider IDs in the observed S04 shapes: `ap-`/`im-` with 22 base62 characters, and `ta-`/`fc-` with 26
    Crockford characters. These are engineering syntax checks, not authentication of origin;
  - a reason from the closed, reviewed `REASONS` set (F-C), so a shape-valid unlisted code refuses;
  - bounded integers.
- **No existing record changes.** The contained-stream record (`cxr_audit.rehearsal_contained_stream/1`) is new and
  separate, and it is not journal STREAM evidence. Existing STREAM, J9, frame and envelope semantics, including
  `stream_too_large`, are unchanged.

## Limited synthetic closure (`cxr_audit.cloud.rehearsal_limited`, REV6 as modified by R6-1 to R6-6, C-1 to C-5, N-1 to N-5, R6-S1 to R6-S7, R62-1 to R62-2 and G-1)

Authority:
- PI FINAL D6-Q-OBS B `requests/20261026-0803_PI_D6_Q_OBS_limited_synthetic_closure_B_FINAL.md`
  (SHA-256 `cc568538dd6b224e5258b672467b7dfc86330dba82c795240225c14533523cda`);
- its follow-ups `requests/20261026-0810_PI_D6_B_followups_cost_read_and_launch_window_FINAL.md`
  (SHA-256 `475117cb2efaf058114d711010672a99ab6de9a2dd072ccfdaa13de4cb5f4951`), read as the recorder clarification
  `requests/20261026-0850_PI_D6_B_followups_RECORDER_CLARIFICATION.md`
  (SHA-256 `cc6343a984f43035117ebac925907c72d814bb2113d741e853be28fbd7cb2749`) states;
- PI FINAL operator A `requests/20261026-0850_PI_D6_rehearsal_operator_A_FINAL.md`
  (SHA-256 `3ad4cc060f21ee75b980fce2f8501de4f95150174a1b5122ebb5ce740aa04c2b`);
- the binding rulings `reviews/20261026_REV6_limited_closure_Codex_integrator_CONTRACT_RULINGS.md`
  (SHA-256 `6ff5efde24353516e7661bbb79a02cf34c2cdbdcc01450fcdafaf254fb3f4a73`);
- their addendum `reviews/20261026_REV6_1_and_peer_C1_C5_Codex_integrator_ADDENDUM.md`
  (SHA-256 `6a3915b090a35f4fe5e47eb62a2768a71019da2dd9aedd454c6ca2d8a997d12f`), C-1 to C-5 and N-1 to N-5;
- the source review of 78ca1f3 `reviews/20261026_78ca1f3_REV6_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md`
  (SHA-256 `1614b73a6ba6dfe424e4e3c81efbcf20a2be95dcc3da557e9d1af17ccdeed0d1`) and its controlling peer disposition
  `reviews/20261026_78ca1f3_REV6_Codex_integrator_PEER_DISPOSITION_ADDENDUM.md`
  (SHA-256 `e113070f294a48ca8d6831ab1e0289b73929fb403ec12ca7be030a6f846851e0`), R6-S1 to R6-S7, N-1 to N-3, N-a and
  T-1;
- the source review of f2939684 `reviews/20261026_f2939684_REV62_Codex_integrator_OTHER_VENDOR_SOURCE_AUTHOR_review.md`
  (SHA-256 `15ee56b353e01c2ef0fcd7e4703331e1c392a504b2d4ed12fbabdf19c6520108`), R62-1, R62-2 and its factual N-1
  correction;
- the consolidated ruling `requests/20261026-1451_Codex_integrator_to_Stream2_F2939684_CONSOLIDATED_R62_1_R62_2_G1_RULING.md`
  (SHA-256 `46ceef4031317e33e4ca6020aba7e6a146a6d9b71591f003d3fe361116d47e71`), G-1 and N-2, from the peer review
  `reviews/20261026_REV62_f2939684_claude_main_COMPLEMENTARY_SOURCE_AUTHOR_review.md`
  (SHA-256 `fd98ac68be20d1f5370e1cecfff61631bd6a0d11b045e6f48cb7b5de6e6a240c`).

These permit generated implementation and normal review only. No window, client operation, spend, ledger action,
reserve release or study-wave approval exists, and the rehearsal stays NOT_LAUNCHED.

- **What B claims and what it does not.**
  - Claimed, each with its label: the stop proof (OBSERVED), the deduplicated attempt markers (OBSERVED) and their
    count as a lower bound (DERIVED_FROM_BOUND_INPUTS), the PI's App-level read with its displayed amount, displayed
    unit and currency (PI_SUPPLIED), the envelope, R_f and L_f (DERIVED_FROM_BOUND_INPUTS), the assumed N and X_f
    (ASSUMED_UNDER_M4) and the charge quotient interval (DERIVED_FROM_CHARGE).
  - NOT_OBSERVABLE, value `null`: the attempt census, per-attempt billed seconds and times, the aggregate billed
    seconds, whether the 300-second scope held, the billing end, the stop-to-billing-end lag, the completeness of the
    charges, all eight retention items and, unconditionally, the charges outside the App's scope
    (`charges_outside_app_scope`, C-2: workspace storage, images, volumes and builds are neither observed nor assumed
    absent, and a matching J12L and RUNL residual says so). Without an itemized read, the items and their conformance
    are NOT_OBSERVABLE too.
  - Not implied: stopped is not deleted, an absent or zero charge is not zero future charges, a quotient is not billed
    seconds, and R_f does not cover an unobserved outside-App charge beyond itself.
- **Two separate paths (R6-4).**
  - J0 `/2` stays the strict path, unchanged: `accounted`, `retention`, `cost` and `closed` keep their code and
    refuse without real inventory, retention and billing evidence.
  - J0 `/3` (`cxr_audit.rehearsal_submit_intent/3`) is `limited_b` only. It adds one `limited` block: the pinned
    acceptance and operator authority, the window, the allocation, the credit entry, the cash-limit attestation, the
    first fit's state the second fit is admitted on (`prior`: its App, J0, admission record, J12L, exact reads and
    liability; `null` for the first fit) and the preflight time. Its evidence also binds the window's SHA-256 and the
    durable pre-L1 admission record's SHA-256.
  - The checked context keeps that admission record as its exact bytes (R6-S2), and every derivation (J0 `/3`, the
    `limited` block, the use checks) parses it afresh. An authority keeps its limited state as canonical bytes too. A
    caller receives detached copies only: changing a nested allocation, M-5 pin, cash attestation, window, credit
    entry, acceptance or operator reference, or a summary read's credit entry, changes neither the checked context,
    the J0 it accepts, nor the authority.
  - A `/3` fit never reaches a strict grant (`strict_not_for_limited`), a `/2` fit never reaches `closed_limited` or
    `post_closure` (`limited_not_accepted`), and the scan makes either path's records survivors in the other's
    journal.
- **Order (R6-4).** `limited_preflight` runs before L1 with the trusted clock as the L1 time. It checks:
  - the M-4 synthetic terms, the go-ahead, the accepted source, the fresh rate and the envelope;
  - the window (`confirmed <= L1`, `start <= L1`, `L1 + H <= end`, with H derived from the checked terms: 585 s for
    the R1 profile) and its stated reachability (`M30_WITHIN_1H_FROM_L1_THROUGH_STOP_AND_FIRST_COST_READ`);
  - a fresh PI_SUPPLIED attestation in the accounting input (C-3) that the account's cash-spend limit is exactly US$0
    and the rehearsal is credits-only, attested no later than the check and no more than `FRESHNESS_S` before it;
    missing, stale, nonzero or malformed is `cash_limit_unattested`. J0 `/3` records
    `software_account_setting_verification: UNAVAILABLE`: software validates the PI input, never the account setting,
    and no agent reads an account, billing or credential to verify it;
  - the allocation and the guard on the complete effective accounting view. That view must not yet represent this
    fit (`reservation_exists`): it is the pre-reservation basis, and the admission record keeps it exactly
    (`guard.basis`);
  - for the second fit, the first fit's checked authority, and only while it is current (R6-S3, R6-S4): its state
    names this run, the allocation and the M-5 pin the allocation boundary returns now (`allocation_unbound`), and the
    first fit's complete accepted read set, re-read now through `pi_reads` and `read_pins`, is exactly the reads it was
    derived from (`prior_fit_stale`; a checked authority proves how it was built, not that it is current). The first
    fit's state is then derived now through the trusted `prior_state` boundary (R62-1; unavailable by default, so the
    second fit holds without it). That boundary returns the first fit's authority computed now by `authorize` from its
    current journal, capture log and reads. It must be the checked limited authority of this run's first fit with the
    saved state's fit, run, allocation, M-5 pin, J0, admission record and App (`prior_state_unbound`), must not hold,
    and must equal the saved state, closure, post-closure records and capture fault included (`prior_fit_stale`). A
    capture tail damaged, or a J12L or post-closure record changed, after the authority was saved therefore holds the
    second fit (`capture_tail_held`, `prior_fit_held`) even when the cost reads are unchanged. Then: no
    damaged capture tail, closed limited, every read recorded, every check PASS (no contradiction and nothing
    INDETERMINATE), a bounded liability, and exactly one `pre_fit2_credit` read naming the consumed credit entry, taken
    after the first fit's closure and before now. That read's own age is bounded only by this order; the freshness of
    the money available comes from the credit entry's cash-limit attestation, never from the read (N-a).

  It returns a `LimitedAdmission` holding the exact bytes of a bounded pre-L1 admission record
  (`cxr_audit.rehearsal_limited_admission/1`, at most `ADMISSION_MAX`) and its SHA-256 (C-4). No J0 digest is needed
  before L1, so no future-J0 cycle exists. After a durable L1, `fit_context(admission=..., admission_raw=...,
  window_raw=...)`:
  - requires `admission_raw` to equal the checked record byte for byte in process, and on every path (in process as
    in a recovery between L1 and J0) the record whose SHA-256 the reservation pins (the `admission_pin` boundary,
    R6-S7). Without the pin the fit is held (`authority_unavailable`, `admission_unbound`), never presumed limited_b;
  - re-hashes the evidence fixed at L1 and refuses any difference from the record (`admission_unbound`): the same
    terms, configuration, go-ahead, accepted source, rate entry and window, the same envelope total, acceptance and
    operator, a preflight no later than L1, and the attestation still fresh at L1;
  - checks the window at the L1 row's time and at the planned t0 (C-5), and that the allocation boundary still
    returns the admitted allocation ID, M-5 pin, run and ordered fits (`allocation_unbound`);
  - and binds J0 `/3` to exactly that record.

  The reservation pin and the allocation are live reads, not values fixed at L1: when either is missing, wrong,
  reissued or failing, this full context is not rebuilt (G-1). The stop then rests on the stop-only recovery context
  below, never on a weakened full context. The values that may change after L1 are checked at use by
  `limited_use_check(context, inputs, ledger_row_raw)` (R6-S7), before J0 is placed and again at submission:
  - the L1 row is the one J0 `/3` binds, and the reservation still pins exactly this admission record;
  - the allocation boundary still returns the admitted allocation, M-5 pin, run and ordered fits;
  - the accounting view still names the admitted credit entry (`credit_entry_unbound`), with its US$0 cash-limit
    attestation fresh at the check;
  - the view is the admitted pre-reservation basis plus exactly this fit's acknowledged reservation P: committed and
    in-flight each grown by P, this fit represented at P, and the balance, credit entry and attestation unchanged
    (`guard_basis_changed`). The guard was decided on the basis with this envelope, so the reservation is never counted
    a second time; another reservation, a reset, a changed balance, this fit missing or reserved twice refuses;
  - for the second fit, the first fit's complete current accepted reads are exactly those it was admitted on
    (`prior_fit_stale`), and its state derived now through `prior_state` has the admitting identity
    (`prior_state_unbound`), does not hold (`capture_tail_held`, `prior_fit_contradicted`, `cost_indeterminate`,
    `prior_fit_held`) and binds exactly the admitted J12L, reads and liability (`prior_fit_stale`, R62-1).

  Any refusal leaves the reservation as it is. This is a generated model of the boundary only: the physical
  reservation writer must decide the guard and admission atomically with the durable L1 acknowledgement and pin the
  admitting record, and that writer, the storage and its atomicity are unavailable and not claimed here.

  Immediately before submission, `limited_submission_check(context, inputs, window_raw, ledger_row_raw)` checks the
  window J0 `/3` binds at a first trusted time, runs `limited_use_check` and refuses a capture log with a damaged or
  incomplete tail (`capture_tail_held`). Those reads may take time, so it then reads one final trusted time t (R62-2),
  never earlier than the times already checked (`boundary_invalid`), and checks at that same t: `start <= t`,
  `t + H <= end` and the cash-limit attestation the use check accepted still fresh. It returns that t. A t past
  `end - H` refuses (`window_too_short`), an attestation that ages past `FRESHNESS_S` refuses (`cash_limit_unattested`),
  and the reservation stays held. It is a generated predicate only; no submission route exists. The future
  operational client must still bind its actual immediate submission to this t; that binding is unavailable here and
  not claimed.

  Writer obligation (N-2): no source caller places J0 `/3` or submits; apart from the submission check's own call of
  the use check, nothing in the source calls these predicates. A future exact placement or submission writer must call
  `limited_use_check` at its actual J0 placement and `limited_submission_check` at its actual submission, with a full
  `fit_context`, and can never use the stop-only recovery context for either. No production wiring is claimed.
- **Money (R6-1, C-1).** Planned envelopes, reservations and guard limits are exact. A displayed amount v in its
  displayed unit u (PI_SUPPLIED, exact finite decimals, never more places than u) means only that the charge lies in
  `[max(0, v - u), v + u]`; no hidden decimal or provider rounding mode is inferred. Against an exact bound:
  - PASS only if `v + u <= bound`;
  - BREACH (`envelope_breach`, `fit_usd_cap`) only if `max(0, v - u) > bound`;
  - otherwise INDETERMINATE (`cost_indeterminate`), held until a genuine adequate observation. A read without a
    supported unit (`display_unit_usd: null`) is INDETERMINATE throughout. US$0.20 with u = 0.01 against
    E_f = 0.198934 is INDETERMINATE, and E_f itself with any positive unit is INDETERMINATE.

  A stated display unit is a strictly positive power of ten written exactly (`"0.000001"`, `"0.01"`, `"1"`, `"10"`;
  R6-S6). Zero, a negative, another step such as `"0.05"` or another spelling such as `"0.010"` is no displayed
  precision and refuses (`display_unit_invalid`), so a generated exact-arithmetic assumption never qualifies a
  PI_SUPPLIED closure. Exact zero-uncertainty arithmetic appears only in pure generated controls that build a read
  directly, outside the accepted read pipeline. The one unit applies to the total and every item (N-1); a future desk
  adapter must state that common unit for all of them or bring a reviewed per-item schema, and no hidden precision is
  inferred from a finer total. No real dashboard precision or rounding mode is known here.

  The bounds are the read's total against E_f and US$2.50, and each itemized `compute`, `egress`, `retention` and
  `other_fees` against its envelope component, `compute` with the terms' `cost_rounding_usd`. An item without a bound
  is `cost_item_unmapped`, and items that do not sum to the total are `cost_read_invalid`. US$5 applies exactly to the
  allocation's liabilities plus the new envelope. Coarse display evidence never enlarges E_f; fit 2 stays held.

  The charge quotient names its numerator (`compute_item`, `total_unitemized` or `total_itemized_without_compute`), the
  admitted rate and the displayed unit, gives a seconds interval (lower end floored, upper end ceilinged, 6 places;
  no interval without a unit), and says `proves_billed_seconds: false`. Nothing compares it with 300 or X_f.
- **Liability (R6-2, C-1).**
  - `R_f` is E_f rounded up to 4 places, and `L_f = max(R_f, v + u of every accepted read)`. A zero read contributes
    its u, and a zero or lower read never lowers L_f. A read without a unit leaves L_f unbounded (`null`), which holds
    every advancement.
  - Limited closure writes no ledger row and imports no ledger or budget code, so no `wave_reconciled` can release
    the projection.
  - The effective view is the committed total plus `sum(max(0, L_f - represented_f))`, with the same excess added to
    the in-flight total. Any missing, damaged or incomplete accounting holds (`accounting_incomplete`). The pinned
    cap, the 1.5 factor and the US$10 reserve apply exactly.
  - This does not claim that the unchanged CSV `check_wave` sees the overlay, and the production accounting view is
    unavailable.
  - The guard keeps the existing conservative fresh-credit and committed-projection check (N-3). A fresh balance may
    already reflect charges that a retained liability also counts; that possible overlap never discounts a recorded
    liability.
  - No real fit 1 or fit 2 can advance while the canonical-ledger and global-liability boundary is unavailable (N-2).
    Fit 2 needs its complete, independently bound global view even when the modeled excess is zero. The generated
    tests exercise assumed boundary positives only; they are not operational readiness or the missing ledger
    integration.
- **Allocation (R6-2).** `Allocation` binds an allocation ID, exactly one run ID, the ordered fits and the M-5 pin. Any
  other run ID is `allocation_unbound`, and a fit out of order is `allocation_order`.
- **Reads (R6-3, N-5).**
  - The `pi_reads` boundary returns the complete accepted read set as exact bytes: indices 1..n in order, at most
    `READS_MAX`. Each is accepted only when it equals, byte for byte, the record its integrator-supplied expected pin
    names (the `read_pins` boundary); a self-consistent file, or one that merely sits in `requests/`, is
    `cost_read_unpinned` or `authority_unavailable`.
  - Each read states its purpose. Read 1 is `closing` and closes the fit. At most one later first-fit read is
    `pre_fit2_credit`, and it alone names the credit entry the second fit's guard consumes; the second fit's reads
    never do. Every other later read is `supplemental`, kept and never discarded.
  - The PI's read time precedes the desk's record time, and neither ever goes back.
- **Times (R6-4, N-1).** The PI's read time, the desk's record time, the trusted capture time and the record's own
  publication time stay distinct:
  - the closing read is taken after J8's capture; it has no deadline, so a read after the window's end still closes,
    and a late desk record alone is not late;
  - J12L is dated by the trusted clock, after t0 + H and after the read was recorded, and captured no earlier than
    that date.
- **Records.**
  - J12L (`cxr_audit.rehearsal_limited_closure/1`, `12l_limited_closure.json`) must equal byte for byte the record
    its validated inputs derive.
  - PCC (`cxr_audit.rehearsal_post_closure_read/1`, `13l_post_closure_<n>.json`) is appended for read n + 1 and
    chained to J12L or the previous PCC. It records the read's check (PASS, BREACH or INDETERMINATE), any
    contradiction and the liability after it; a contradiction is recorded, never hidden, and J12L is never rewritten.
  - RUNL (`cxr_audit.rehearsal_limited_completion/1`) is a pure record, and `check_completion` re-checks a historical
    RUNL as a prefix of the fits' current state: a later contradiction or pending read holds advancement, and the
    RUNL stays as it was. It satisfies only `M25_M26_REHEARSAL_PREREQUISITE_ONLY`, with `study_wave_go_ahead: false`.
  - One run, one allocation (R6-S4). Each fit's limited state names its run, allocation, M-5 pin, admitting J0 and
    admission record; RUNL carries the M-5 pin and each fit's J0 and admission digests. `completion_record` and
    `check_completion` take the run, allocation and M-5 pin and hold (`completion_unbound`) unless both fits match
    them, are in order, and the second fit's admitted `prior` is the first fit's identity, J0, admission record and
    J12L with its admitted reads a prefix of the first fit's current reads. A relabelled run or allocation, a changed
    M-5 pin or a second fit admitted on another first fit creates nothing. Both functions check the summaries they are
    given; a future RUNL writer or advancement consumer must derive them freshly from the fits' current authorities.
- **Receipts (R6-5).**
  - A `/3` fit's captures come only from its chained log (`cxr_audit.rehearsal_capture_receipt/1`), read through the
    `capture_log` boundary. The log is rooted in run, fit and J0, and receipt 0 is J0's own.
  - Each receipt binds the name, SHA-256, size and capture time in sequence, and each `prev` is the SHA-256 of the
    line before.
  - The log is streamed under `CAPTURE_LINE_MAX`, `CAPTURE_COUNT_MAX` and `CAPTURE_TOTAL_MAX`, as canonical JSON with
    no duplicate key, no decreasing time and no entry captured twice.
  - Reading stops at the first fault (R6-S5): a line that is not the next valid link (`capture_unbound`), a line,
    count or byte bound (`capture_log_too_large`), a chunk that is not bytes (`boundary_invalid`), a failed read
    (`boundary_failed`) or a partial last line (`capture_partial`). The longest validated prefix is kept with that
    fault, which is sticky (`Authority.capture_fault`, and `capture_fault` in the limited state). Nothing after the
    fault is accepted, skipped over, repaired, deleted or resynchronized, even a line that would link to the last
    valid one, and no retry obtains a good chain.
  - An entry whose receipt lies in the validated prefix is captured as before. An entry whose receipt is not in it is
    unproved (`capture_tail_held` after a fault): a fault before J0 establishes no J0 and no identity, and a fault
    before the stop receipts proves no stop.
  - A fault holds closure (`closed_limited`, the J12L writer), the post-closure records, the second fit's admission,
    the submission check and completion (`capture_tail_held`).
  - The byte bound is checked before a chunk joins the pending bytes, so retention stays within `CAPTURE_TOTAL_MAX`,
    but one in-limit chunk is held transiently up to that size before its lines are split: `CAPTURE_LINE_MAX` bounds
    a kept line, not that transient (N-2).
  - A valid chain proves consistency only, so a self-consistent caller chain or an echo receipt without the trusted
    boundary is `authority_unavailable`.
- **Snapshots (R6-S1).** A journal that changes between the two scans of an authorization withholds every grant
  (`snapshot_changed`) in the returned authority and in the computation every writer uses, so the J12L writer refuses
  before building or writing anything; the old records, the reservation and the changed journal stay as they are.
- **Attempts (R6-5).**
  - Observations are deduplicated by the marker's task ID.
  - Different observations of one task ID, or one nonce under two task IDs, hold (`attempt_conflict`), and so does a
    malformed marker line (`attempts_unresolved`, diagnostic, never a provider gap).
  - A lower bound above the assumed N is `provider_terms_contradicted`.
- **Holds and new decisions (N-4).** A confirmed financial or operational breach, or a proposed replay or new
  allocation, needs a new PI decision before any advancement, and W1 stays held. An ordinary missing-input, precision
  or preparation hold (`cost_indeterminate`, a pending read, a stale attestation) can be resolved by a genuine adequate
  observation or a corrected reviewed input under existing authority. No such resolution creates another fit
  attempt, allowance, window or spending authority.
- **Unavailable by default.** `CheckedInputs` gains `window`, `allocation`, `accounting`, `pi_reads`, `read_pins`,
  `capture_log`, `admission_pin` and `prior_state`. None is supplied for production, and `rehearse` and `reconcile`
  still refuse with `cloud_route_disabled`. No journal or L1 storage writer for the admission record is allocated here.
- **The safety stop never waits.** The stop and the bounded safety stop need no window, read, accounting view,
  closure or current first-fit state. They need the captures their existing derivations actually use, each a receipt
  in the capture log's validated prefix (R6-S5):
  - J0's receipt, on both identity paths;
  - the identity: on the J2 path, J2's content is validated against J0 and the App name, and J2 itself needs no
    receipt (none is required or tested); on the App lookup path, each App-list read it validates is captured, in
    order after J0 and the listing settle time apart;
  - each stop intent, stop raw and J8.

  A damaged tail after those receipts leaves them granted; a fault before them proves no stop, and an earlier
  validated identity may still support the bounded safety action. This describes the existing strict `/2` identity
  and schema semantics unchanged (N-1 correction).
- **Stop-only recovery (G-1).** A limited_b fit's full context reads the live reservation pin and allocation, which
  may be missing, reissued or failing after L1, for example after a power cut. `stop_context(...)` then rebuilds a
  stop-only context from the bytes fixed at L1 alone: the durable admission record, the L1 row and the other evidence
  J0 `/3` binds. It checks them exactly as `fit_context` does, but reads no `admission_pin`, `allocation`,
  `accounting`, `pi_reads`, `read_pins` or `prior_state` boundary. The window bytes are interpreted again, which is not
  a fresh confirmation.
  - **It proves only an already placed and captured J0 `/3`.** Its J0 bytes are the original ones. With it,
    `authorize` grants `j0` only if the placed J0 equals them and its receipt is in the trusted capture log's
    validated prefix (the `capture_log` boundary stays necessary and unavailable by default). A missing, tampered or
    misbound J0, admission record or L1 row, or a missing or faulted capture, proves no recovery identity. Before a
    genuine J0 is placed and captured there is no stop-only fallback, and no App can be admitted through it.
  - **It exports only `j0`, the identity and `stopped` (`STOP_GRANTS`).** Every other grant is withheld
    (`stop_scope_only`). The authority carries no limited state, outcome, validation or assumption report. Both stop
    branches stay valid: a recorded after_outcome stop validates its outcome internally as a proof dependency, without
    granting a new outcome or publication. The bounded safety stop keeps its own binding and actual stop evidence.
  - **The scope is enforced where it acts.** Every writer refuses the stop-only context before the lock or any work
    (`stop_scope_only`), including the J12L path that keeps an internal worker. That worker also refuses the limited
    reads, closure and post-closure records itself. The use and submission checks refuse it (`context_unchecked`). Its
    authority is never a first fit's prior (`prior_fit_unbound`, `prior_state_unbound`) and gives no completion summary.
    The fresh R62-1 prior proof is not a precondition of the stop.
  - **No upgrade.** Its builder marker is its own, so a copy is unchecked. Returning to the full path needs
    `fit_context` with every live check: the initial admission and every use, submission and advancement still need
    the correct reservation pin and allocation and M-5 pin.

## Generated orchestration (`cxr_audit.cloud.rehearsal_orchestration`, increment 2b)

Authority: the integrator's 27 October scope ruling
`requests/20261027-0937_Codex_integrator_to_Stream2_INC2B_GENERATED_ORCHESTRATION_SCOPE_GO_v2.md`
(SHA-256 `2836023019110c4f66bd6d3930e29447a794d34f3fe592c948499c0212e35955`). It is a generated state machine over the
accepted limited_b core. No CLI route reaches it, and `rehearse` and `reconcile` still refuse `cloud_route_disabled`.
Every step and report is `GENERATED_ONLY` and `NOT_OPERATIONAL`: none is an actual rehearsal pass or an M-25/M-26
acceptance.

- **The order of one fit.**
  - `begin` runs `limited_preflight`, then `ceiling_check` on the envelope re-derived from the same evidence, which
    must equal the admitted E_f.
  - `persist` needs the durability adapter's proof for the exact admission bytes, of the generated kind only.
  - `reserve` runs the same preflight (the second fit's prior derived again) and ceiling immediately before the one L1
    attempt, so a changed guard, attestation, window, allocation or first fit refuses without consuming it. The fresh
    record must equal the durable admission except for the preflight's own time (`checked_utc`, `preflight_utc`);
    otherwise `admission_basis_changed` clears the admission and the fit begins and persists again. The intent names
    the admission before the append.
  - `bind` pins the observed row to that admission through `fit_context`, then runs `limited_use_check`.
  - `place_j0` runs `limited_use_check` again, immediately before J0.
  - `submit` needs J0 placed and captured, then `limited_submission_check`, and its anchored time must lie between t0
    and J0's `not_after_utc`.
  - `stop`, then `close` and `post_closure` through the accepted writers.
  - The second fit begins only after the first is closed, on the first fit's authority derived at that moment; no
    caller supplies a prior. For the second fit's ceiling the first fit counts at its carried liability L_1 and at the
    per-fit byte bound: upper bounds, not observed values.
- **Effects.** `Effects` holds five injected adapters (`persist_admission`, `append_l1`, `place_j0`, `submit` and
  `stop`), all `None` by default (`effect_unavailable`). No production adapter exists, and no field marks an adapter
  operational. The only durability kind accepted is `GENERATED_SYNTHETIC_NOT_OPERATIONAL_STORAGE`, which is not
  storage qualification; any other or missing proof refuses (`admission_durability_unproved`).
- **What consumes.**
  - From the start of the append, any failure is `l1_uncertain`: held and never retried, with the reservation kept.
  - A J0 or submission that may have happened is `j0_uncertain` or `submission_uncertain`: held and never repeated.
  - Before L1 a refusal consumes nothing, and `begin` may run again on resolved input. After L1 every refusal is
    HELD, and `bind` may run again without another attempt.
  - A restarted orchestration's preflight refuses a fit the accounting view already represents
    (`reservation_exists`). One L1 attempt is counted per orchestration only; one L1 across processes needs the lock
    admission and the ledger integration (A.4), which are unavailable.
- **The stop.**
  - At most `STOP_ROUNDS_MAX` intents. Each carries the authority's App identity and its `StopDisposition`: the
    identity digest, the branch and the outcome digest.
  - When the full context cannot be rebuilt, `stop_context` (G-1) is used. Within this process, a window, read,
    accounting, prior-fit, live pin, allocation or ordinary action-budget failure does not withhold a stop whose
    identity is proved and that the journal can place.
  - **The branch (R2B-3).** `Authority.stop_disposition` is computed by the authority under its own snapshot, from the
    same validated outcome grant its stop proof uses: `after_outcome` with J6's digest when the outcome is granted,
    otherwise `safety`. It is `None` without a proved identity or when the journal changed while it was authorized. A
    stop-only authority derives it without exporting the outcome grant, so `STOP_GRANTS`, the grants and the record
    and journal schemas are unchanged, and it authorizes nothing. A placed J6 alone never selects a branch: a J6 the
    authority does not bind (for example a wrong `follows_sha256`) gives the safety stop. Without a disposition the
    step refuses `stop_branch_unresolved` and issues no round.
  - **The ordinals (R2B-4).** Each round takes the next number of the fit's own count, fixed and recorded before its
    effect. An effect that raised, wrote nothing or wrote part of a round never frees its number; a missing J7I is
    uncertainty, and a later round never repairs or reuses it. Before another round is issued, a placed journal round
    the fit did not issue refuses (`stop_rounds_unbound`). That guard concerns issuing an effect only: a stop the
    authority already proves is recognized first (E-2).
  - **A lost ordinal (R1, integrator ruling 1049).** If an issued ordinal's J7I never becomes a placed record, the
    remaining rounds, within the same three, are still issued against the proved identity with the authority's
    disposition. The journal keeps a numbered family only when its numbers are contiguous, so their J7I are
    survivors, not placed proof.
    - That is a journal gap. It withholds the publication, the outcome, the stop proof and the closure, and the fit
      ends `stop_unknown`, held, with no fourth effect and no completion; the history, liability and reservation stay.
    - Nothing reuses, backfills or repairs the missing ordinal. A J8 alone proves nothing, and no adapter return,
      count or file stands for a stopped App.
    - The ruling qualifies the 1017 rule "never manufacture a journal gap" for this case only: survivors caused by
      genuine later rounds after an uncertain earlier J7I. No gap marker is ever written, and no placement rule is
      bypassed or changed.
    - These are generated modeled stop effects. No provider stop is implemented or qualified.
  - **Later proof.** A stop not proved after the last round is `stop_unknown`, held: no fourth effect. A later call
    recognizes only a stop the unchanged authority proves, for example a late J8 over contiguous rounds.
    - No proof is promised after a missing ordinal (above) or after later damage, and none is sought: there is no
      polling, observer or recovery action.
    - The authority validates every placed round against the outcome grant of the moment it is read. A gap that
      appears later can therefore invalidate an earlier `after_outcome` round. This is an inherited core residual,
      carried for any future operational safety qualification.
  - The accepted journal places a stop only after an outcome or under a gap; otherwise the step refuses
    (`stop_not_placeable`) and spends no round.
- **Limits.**
  - The state lives in one process. A new process cannot rebuild a crashed process's post-J0 fit, so its recovery stop
    needs the durable admission storage, the ledger integration and the recovery proof (A.3, A.4, A-D1), which are
    unavailable.
  - A boundary failure is a `RehearsalRefusal` under the accepted core. Any other exception escapes the action
    unrecorded; it is never turned into a grant, an identity or a stop.
- **Completion.** `completion` and `completion_check` call `completion_record` and `check_completion` on both fits'
  summaries derived now. Nothing is written: no RUNL file, ledger row, `wave_reconciled` row or liability overlay.
- **Bounds.**
  - Each fit keeps at most `ACTIONS_MAX` ordinary actions; past it every action but the stop refuses `action_bound`
    (REFUSED before L1, HELD after it).
  - The stop is outside that budget (R2B-2). A stop call that issues a round or changes the phase is kept, at most
    `STOP_ROUNDS_MAX` + 2 entries; one that changes nothing is counted under its fixed reason. `STOP_ROUNDS_MAX`
    alone bounds the stop effects.
  - A fit's `reason` is the reason of the most recent recorded action, the stop's included. The ordinary
    `action_bound` early return does not update it (E-1). It is not a sticky hold cause: the phase holds the state, and
    the causes stay in the bounded records.
  - Refusals are fixed codes, and no adapter or exception text is kept. The module has no clock, sleep, polling loop,
    thread, subprocess, network call, SDK or provider command.

## Generated desk interpreters (`cxr_audit.cloud.rehearsal_desk`, increment A.2a)

Authority: the integrator's 27 October scope ruling
`requests/20261027-1117_Codex_integrator_to_Stream2_A2A_GENERATED_DESK_SCOPE_Q1_Q4_FINAL_v2.md`
(SHA-256 `19a5b29c2eea89de25bd8fb5ec1268a0ab91d45ea9f6a767d319eb11ecc6a767`). No CLI route reaches the module, and
`rehearse` and `reconcile` still refuse `cloud_route_disabled`. Every status it reports is `GENERATED_ONLY` and
`NOT_OPERATIONAL`; `desk_status` says which roles are configured, not whether they are valid.

- **What it supplies.** `desk_inputs` composes pure interpreters of exact generated desk-record bytes into exactly the
  `CheckedInputs` fields `window`, `allocation`, `accounting`, `pi_reads`, `read_pins` and `prior_state`. Every other
  field (`clock`, `capture`, `capture_log`, `admission_pin`, `go_ahead`, `ledger_row`, `accepted_source`, `rate` and
  the rest) stays `None`. With no configured source every field is `None`, and nothing is read, parsed or called.
  - Each value returned is the accepted core type (`PiWindow`, `Allocation`, `AccountingTail`, the read tuples, an
    `Authority` from `authorize` itself), unchanged in shape: no mode field is added and no checked marker is forged.
  - The core's predicates still decide: `window_check`, `allocation_check`, `cash_attestation`, `tail_record`,
    `read_pi_reads`, the guard and the prior checks.
- **What it does not do.** It opens, lists or follows no path, directory, link, glob or environment root, and reads
  no real PI, account, billing, ledger or credit file. The desk storage and its root (A.3), the operational
  expected-pin and allowlist boundary (A.5), the capture collector and the clock (A.2b) remain unavailable.
- **Carrier schemas (engineering names, not amendments).**
  - `cxr_audit.rehearsal_generated_desk_window/1`, purpose `GENERATED_DESK_WINDOW_NOT_A_PI_CONFIRMATION`: run and fit
    bound.
  - `cxr_audit.rehearsal_generated_desk_allocation/1`, purpose `GENERATED_DESK_ALLOCATION_NOT_AN_M5_APPROVAL`:
    run-wide, with the ordered fit names and the M-5 digest.
  - `cxr_audit.rehearsal_generated_desk_accounting/1`, purpose
    `GENERATED_DESK_ACCOUNTING_NOT_A_LEDGER_OR_BILLING_READ`: run-wide, its represented liabilities limited to the
    protocol's FITS (which the core requires the allocation to equal), naming exactly one PI credit entry by path and
    SHA-256.
  - PI reads keep the existing `cxr_audit.rehearsal_pi_cost_read/1` schema and its parser, unchanged.
  - Each record is strict canonical JSON with exactly its fields; unknown, extra, missing or duplicate keys,
    another schema, purpose, run or fit, bool or number for text, malformed decimals, times or digests refuse with
    fixed codes (`desk_record_invalid`, `desk_record_unbound`).
- **Expected pins are consistency inputs.** Each record arrives from a generated supplier with the SHA-256 the owned
  fixture expects, and must equal it before it is interpreted (`desk_record_unpinned`). A pin, a matching schema or a
  supplier is not provenance, a signature, a complete inventory or an operational grant; A.5 remains unavailable.
- **Current values, isolated roles.**
  - Every lookup calls its role's supplier afresh; nothing is cached, so a later read, contradiction or change is
    seen at the next lookup. `pi_reads` and `read_pins` each make their own call, so a source that changes between
    them yields a pair the core refuses: nothing is retried, dropped or renumbered.
  - Roles are lazy and independent. A missing or failing financial or read role withholds no other role. The
    accepted stop-only route reads none of the allocation, accounting and read roles (`stop_context`'s contract), but
    it does read the window (below).
  - Returned mappings are read-only copies, so a caller cannot alter an earlier lookup.
- **The window dependency of the stop (R-2, accepted by integrator ruling 1145 as a disclosed generated
  limitation).**
  - `stop_context` reads the `window` boundary like the full context does, so the stop-only route still needs the
    window role and its current pin supplier. Isolating the financial and read roles does not remove this.
  - Every L1-bound window pin must stay in the supplier's current set for the fit's whole life, held and recovery
    stops included: append-only retention within `WINDOW_PINS_MAX` = 8, never rotating an older live fit's pin out to
    admit a newer one.
  - That is the supplier's obligation. The stateless parser has no pin history or store and proves no retention or
    durability.
  - A raising, malformed or over-cap supplier, or one that no longer lists the bound pin, withholds the safety stop:
    HELD `boundary_failed`, with no intent, effect or round.
  - The operational expected-pin boundary (A.5) inherits this retention and fault obligation and must be qualified
    before any launch. A.3 persistence and recovery and the real operator and client remain unqualified. This
    acceptance qualifies none of them.
- **Completeness is asserted generated input.** `complete` and `credits_only` are copied as typed booleans, never
  computed or promoted; no total, credit or attestation is filled in. A parsed record says nothing about real ledger
  completeness or about who made a PI statement.
- **The prior (`prior_state`).** For this run's first fit only (`prior_request_invalid` otherwise), each lookup
  rebuilds the full context with `fit_context` from the first fit's bytes fixed at L1 (the durable admission record
  among them) and the current inputs, then calls `authorize`. No authority is built by hand, cached, restored or
  deserialized, and a nested lookup refuses (`prior_recursive`).
- **Bounds.**
  - One desk record is at most `RECORD_MAX` bytes and one PI read at most `READ_RECORD_MAX`, each checked before it is
    decoded or parsed.
  - One fit's read set holds at most `READS_MAX` reads, and a window pin set at most `WINDOW_PINS_MAX` pins. Both are
    checked on the tuple before any element is examined.
  - An accounting view's represented fits, at most the protocol's FITS, are checked on the decoded, already
    byte-bounded record before they are copied.

## Generated collector and clock model (`cxr_audit.cloud.rehearsal_collector`, increment A.2b-1)

Authority: the integrator's 27 October rulings
`requests/20261027-1206_Codex_integrator_A2B_O1_O2_F1_CLOCK_RULINGS_AND_GENERATED_MODEL_SCOPE.md`
(SHA-256 `b1e488d9dfbb7678316a375ed053112972d89ad86686c9557809079a22538a5e`) and
`requests/20261027-1221_Codex_integrator_A2B_C1_C5_CONSOLIDATED_SCOPE_TRANSIENT_RULING_AND_C4_CORRECTION.md`
(`cadfb52b9d344bdc6ed47fa568e8c6b14057b8b6a12ea1c956ab2f241280a107`), with the source review
`reviews/20261027-1232_Codex_integrator_A2B1_783A0CE_EXACT_SOURCE_REQUEST_CHANGES.md`
(`4256a17bc27299a783dc32765ec705857114a4320c3ad3d73fa044c963bf5643`), the C-2 addition
`requests/20261027-1248_Codex_integrator_to_Stream2_A2B_C4_CONFIRMED_C2_INVENTORY_DISCLOSURE_ADDITION.md`
(`81fa7934ebe3519bfc0c5f852c19eb372e8953bb8b9ebb542d2c67e7730617f0`) and the consolidated rulings
`requests/20261027-1257_Codex_integrator_to_Stream2_A2B1_783_S1_S7_R8_R9_CONSOLIDATED_RULINGS_AND_READER_RELEASE.md`
(`92ea939a577248c024012ea4464786f44b90be9fa9c5d64690875ca87355b26d`), and the exact review of 679057e
`reviews/20261027-1320_Codex_integrator_A2B1_679057E_EXACT_SOURCE_REQUEST_CHANGES.md`
(`1737166a4c2333619687861477618b75a420ae9abbc35d53bc7010721013fbd0`), the complementary review
`reviews/20261027_A2B1_679057E_claude_main_EXACT_SOURCE_review.md`
(`930f3393ace702be18575530ded474cd102aeeee803914b88451ab517c24428c`) with its addendum
(`bc7a12ac362714400b5cd5acdb05757ffb1c0f56bfb60863189f244faabcaa26`), and the consolidated scope
`requests/20261027-1329_Codex_integrator_to_Stream2_A2B1_679_CONSOLIDATED_CORRECTIVE_SCOPE.md`
(`adb44eb3ee7e9b63a9dd42ce5a19ff149898a04d6b2199ccb835e18c7d1b49df`), with its release
`requests/20261027-1337_Codex_integrator_to_Stream2_A2B1_679_ADDENDUM_R1B_CONSOLIDATED_READER_RELEASE_GO.md`
(`b6908e31c34215a68c8fc14572bff4095433d8460deb81ccf1d52f2e00303186`; R-1, R-1b, R-2, T-1 and CN-2). It rests on
the design note
`requests/20261027-1200_stream2_to_Codex_integrator_A2B_CAPTURE_COLLECTOR_CLOCK_DESIGN_NOTE.md`
(`1d7dd1d5bea9f56d056f3c9660113e5d7318039f9a1caecaf4af79fe8b831305`), whose section 5 (orphan receipt) and section 6
(late capture, blanket halt) are corrected below.

No CLI route reaches the module, and `rehearse` and `reconcile` still refuse `cloud_route_disabled`. Its status is
`GENERATED_ONLY`. It lists as UNAVAILABLE the collector process, process independence, the append transaction, the
clock origin and its synchronization, A.3 durability and the A.5 trust allowlist.

- **What it supplies.**
  - `collector_inputs` gives exactly the `capture_log` and `clock` fields of `CheckedInputs` from one configured
    `Collector`. Every other field stays `None`, and with no collector every field is `None`.
  - The core reads the log with the unchanged `read_capture_chain`. Every line is made by the unchanged
    `receipt_line` under `domain_root`.
  - No consumer, core, schema, grant, money or timing predicate changes.
- **What it is.** A pure in-memory model. It has no filesystem, OS clock, socket, pipe, process, thread, SDK or
  provider code. Every witness, state, clock reading, observation and append outcome is an explicit generated input,
  so it qualifies nothing.
- **Interface.**
  - `Domain(run_id, fit, j0_sha256, frame_cap)` and its `root`. The frame bound is a supplied parameter, not an
    authenticated checked context.
  - `ModelClock(identity, supplier)`, with a stateless `read()`.
  - `Witness(root, state, committed, committed_bytes, head, j0_present)`, a generated consistency input with state
    `FRESH`, `STARTED` or `UNKNOWN`.
  - `ModelLog(domain, outcomes=)`, which has no witness and holds; `ModelLog.provision(domain, j0_present=,
    outcomes=)`; and `ModelLog.persisted(domain, raw, witness=, state=)`. Each has `append(line, owner=)`, `chunks()`,
    `fail_next_read()`, `prefix()` and `evidence()`.
  - `Collector(domain, clock=, observe=, log=, inventory=)`, with `notify(name)`, `retry()`, `release()`, `status()`
    and `capture_log()`.
  - `Notice(status, name, ack, rejected)` and `Ack(root, name, seq)`. `rejected` lists the earlier queued names a
    call terminally rejected, each with its code.
- **O-1 and C-5: one provisioned, witnessed log per fit domain.**
  - `ModelLog.provision` makes the domain's empty log before J0 is placed. Its generated `FRESH` witness is bound to
    the domain root, the empty prefix and whether J0 was present. The first receipt, J0 with the domain's J0 SHA-256,
    is appended to that log.
  - Once an append begins, the witness becomes `STARTED`. It then vouches for the committed prefix: the receipt count,
    the byte length and the last line's SHA-256.
  - A J0 of other bytes holds the domain (`j0_unbound`).
  - Until J0 is actually captured, every other name is refused unadmitted (`j0_not_captured`), even while J0 is
    pending (R-2). A J0 that is then terminally rejected therefore never lets another name take sequence 0; the other
    name is never read, and it needs a new notification after J0 is captured.
  - `ModelLog.persisted` seeds exact generated bytes, bounded before they are sliced. They are never sanitized,
    deduplicated or reserialized; without a witness none of them is justified, and every read raises at once.
  - A log takes one live collector, its only appender and sequence owner, and one domain. A second live owner or
    another domain is refused (`collector_owner_conflict`, `collector_domain_conflict`).
  - `release()` is idempotent and clears the owner only while it is that collector, so a stale release never frees a
    newer appender. Every `append` checks the current owner.
  - Default deny holds the domain in each of these cases:
    - a missing log (`capture_log_missing`);
    - a log with no witness or an `UNKNOWN` one (`log_witness_unproved`). A newly constructed object is never `FRESH`
      by itself.
    - a witness that the domain or the prefix contradicts, including `STARTED` with no committed receipt
      (`log_witness_unbound`). The root, count, bytes, head and J0-presence checks run before a damaged state is
      returned (R-1b), so a contradicted witness over a damaged tail is not reported as ordinary tail damage. A
      genuine first append that tore or became uncertain is different: its STARTED witness vouches for the known
      empty prefix (count 0, bytes 0, head = the domain root, the right domain, J0 absent). It is justified, proves
      no J0, keeps its suffix and reports its real fault. Only a HEALTHY STARTED witness with no receipt is refused.
    - a witness recording that J0 was present when the log was provisioned, in any witness state, so changing the
      state cannot launder the fact (`log_provisioned_after_j0`). Provisioning again cannot bypass a started domain.
  - Nothing is recreated, substituted or restarted at sequence 0.
  - Under these bootstrap holds no prefix is justified (R-1, `status()["justified"]` false):
    - the core's `capture_log` role is refused before its first byte, with the hold's reason. The core sees
      `boundary_failed` and no receipt, so no J0, identity or stop is proved, even from a copy of a valid full chain.
    - an append by that collector is refused with the same reason, so a witness that is merely present is no append
      authority.
  - A hold after a justified prefix (a log fault, or a damaged or uncertain append) is different. That prefix stays
    readable, and the accepted prefix-stop semantics are unchanged.
  - The witness is a consistency input only. That it is true, and that no second log exists, are supplier obligations
    the model cannot see and A.3 must qualify.
- **O-2: name-only notification.**
  - `notify` takes one name and nothing else. The name must be a native `str` in the consumer's receipt-name grammar,
    either flat or in the journal's `received`, `refused` or `outputs` folder, and it is checked before any read
    (`notification_invalid`).
  - The collector reads the bytes itself, through its own `observe`. The type and length are checked before hashing:
    `RECORD_MAX` for a record, and the domain's frame bound for a frame. The clock is read after the observation.
  - Names admitted to the queue are attempted oldest first. A known transient failure stays pending: a raising
    observation (`observation_failed`), an unavailable, invalid or backward clock reading, or a known `no_append`.
    Later admitted names queue behind it, at most `PENDING_MAX` = 8. No admitted name is reordered, backdated or
    captured twice.
  - A known wrong-type or over-bound observation is a visible terminal rejection (R-8, `observation_invalid`). The name
    leaves the queue with no receipt, sequence or time; nothing of the observation is hashed or kept, and the domain is
    not held. It is the notice's status when it is the notified name, and it is listed in the notice's `rejected`
    tuple when it was dequeued while a later name was processed. A `rejections` metric saturates at `NOTIFY_MAX`.
  - Head-of-line blocking by a transient head is a disclosed residual LIMITATION (R-8). While that head does not
    recover, every admitted name behind it, the stop entries included, stays uncaptured and no stop is proved. The
    model promises no liveness and detects no permanent failure.
  - A refused notification (`pending_full`, `j0_not_captured`, `notification_invalid`) is unadmitted: no read, no
    receipt and no hidden queue entry. It needs a new notification after capacity is available, so a later name can
    then be captured first. Terminally rejected and unadmitted names are not captured; a later re-notification
    observes them later, and no global notification order or inventory completeness is promised.
  - The notification count is a metric saturating at `NOTIFY_MAX` = 1,024, never an admission gate, so a history of
    duplicate or invalid notifications cannot starve a later stop capture.
  - An `Ack` is bound to the domain root, name and sequence. It is a hint to re-derive through the accepted log and
    grants nothing; a lost acknowledgement (`ack_lost`) never makes a second receipt.
- **C-3: three different events.** These correct the orphan-receipt claim in note section 5.
  - The same name with the same observed bytes appends nothing and re-reports the existing `Ack` (`duplicate`).
  - The same name with other bytes is refused for that entry only (`entry_conflict`): no second line, the old receipt
    unchanged, other names unaffected. The consumer then refuses the changed entry on its digest and size.
  - A second line for one name, already persisted in a log, is the consumer's log-level `capture_unbound`. It is
    preserved, and the collector over that log is held; nothing deduplicates it away.
  - Recreated identical bytes can bind an old receipt. Content equality therefore proves neither the object's lifetime
    nor its durability (A.3).
- **C-2: observation order is not creation order.** This corrects the late-capture claim in note section 6.
  - A receipt bounds when the collector saw the bytes. It timestamps no creation, publication, acquisition or
    durability.
  - `follows` compares capture sequence and non-decreasing capture time only. A late notification can make an
    ordering check refuse, and it can also make it pass although the bytes existed earlier; both are shown, the second
    as a LIMITATION.
  - The after-direction checks affected are `j0_time_unproved`, `lookup_timing`, `stop_timing` and, on the strict path
    only, `_accounted`'s money-relevant `inventory_timing`. An inventory read captured after J8 + Z and t0 + H need not
    have been acquired then. `limited_b` refuses that strict path (`strict_not_for_limited`), so the current limited
    closure does not run it.
  - Comparisons backed by an upper bound on observation time, or by record content, are not swept into this claim, and
    none is qualified by it.
  - The causal gap is carried to A.3, A.5 and the provider/client seam before any operational qualification.
- **F-1 and C-1: damage holds.**
  - The justified prefix ends at the collector's own last known committed append (`committed`, `ack_lost`).
  - `no_append` is known to have written nothing, and the name stays pending.
  - `partial` persists the first half of the true line (a generated torn append, made of the line's own bytes), which
    the consumer reads as `capture_partial`.
  - `unknown_persistence`, `sync_failed` and `dir_sync_unknown` (the first append only) leave a complete-looking line
    of unknown persistence. Every `capture_log` read yields the justified prefix and then raises (`boundary_failed`),
    and the suffix is kept only in `evidence()`.
  - Each of these holds the domain for good. There is no truncation, repair, resynchronization, new log, new sequence
    or promotion of a line that now parses, and a restart clears nothing.
  - A known-invalid generated append script, `dir_sync_unknown` after a `committed` or `ack_lost` slot, is refused
    when its `ModelLog` is constructed (`collector_script_invalid`, CN-2). So it never reaches an owner, a claim, an
    inventory or a notification, and a released log keeps no orphaned owner. `no_append` before the first real
    append leaves that slot valid, and a `partial` or uncertain outcome stops every later slot.
  - The same check stays at the append boundary as defence. It is raised before its script slot, the log and its
    count and bytes, the owner or the committed clock floor change. Should it ever fire, the outer admission
    bookkeeping (the notification metric, the pending name) is not rolled back. A supplier call already made is not
    undone or represented as never having happened; it is simply not a committed capture.
- **Transient is not permanent.** This replaces the blanket halt in note section 6.
  - A raising entry read, or an unavailable, invalid or backward clock reading, refuses that attempt only, and the
    name stays pending. A wrong-type or over-bound observation is the terminal rejection above, never damage.
  - `retry()` is an explicit generated attempt that reads the bytes and then the clock afresh. It is no background loop
    and no live retry authority.
  - A scripted one-shot failure of a `capture_log` read (`fail_next_read`) gives that read its prefix and
    `boundary_failed`. The next read of the same justified log is whole. Neither erases or imitates persisted damage.
- **C-4: stop readiness, under the current consumer semantics.**
  - A fault before the J0 receipt leaves J0 unproved, so the identity is withheld (`j0_withheld`) and no stop effect
    is issued.
  - The direct-J2 identity parses the placed J2 without capturing it, so identity holds with no J2 receipt. A writer
    rule could be stricter, but it is not a consumer check; the App-lookup branch captures its reads.
  - After a frozen tail, stop rounds are still issued where the coordinator's two distinct prerequisites hold:
    `journal.outcome is not None or journal.gap`, and a `StopDisposition` the authority resolves from its validated
    outcome grant. Each round consumes its ordinal, but no new stop observation becomes a receipt, and the stop ends
    `stop_unknown` at the unchanged three-round limit. A stop proof already captured in the prefix is a different
    case.
  - An issued round proves no provider call. The A.2a window dependency and the trusted clock still gate the stop.
- **Restart (S-2, CN-1).**
  - A new collector re-validates the log through the accepted reader first, keeps its domain and sequence, and
    re-derives from the log its captured index, its committed clock floor (the last committed receipt's time) and its
    real receipt and byte capacity, which a restart never resets.
  - It holds on the persisted faults it knows: a log fault, a damaged or uncertain append, and a missing, unknown or
    contradicted witness.
  - Instance state is not durable. An entry conflict is no tombstone: the original receipt still stands, the changed
    entry is a mismatch again when it is re-read, and no unrelated name is blocked before or after the restart. A
    memory hold such as `j0_unbound` or `capture_log_too_large` is re-detected only when the name is attempted again.
    The earlier global conflict hold of 783a0ce was never durable.
  - It observes only an explicit, bounded `inventory`, in the order given and at the new time, and infers nothing from
    names, listing order, file times or the writer.
  - `status()["restart"]` reports clock history before the restart as `UNPROVED_BEFORE_RESTART` and pending names as
    `NOT_RECOVERED_BY_MODEL`. The real directory walk is A.3's.
- **The clock.**
  - One explicitly bound, code-owned `ModelClock` with a named identity is read alike by the collector for receipts and
    by the core (`collector_inputs` gives the core `clock.read` itself). A reading is a native `int` of at least 0
    (otherwise `clock_invalid` or `clock_unavailable`).
  - One floor applies (R-9): the committed floor, the last committed receipt's time. A receipt attempt below it is
    `clock_backward`. No consumed-core high-water mark is kept.
  - Each refusal is for that attempt only, with no coercion, rounding up, clamping, cached fallback, writer time or
    sticky fault. A reading that commits nothing sets no floor.
  - Two regressions are undetected and disclosed:
    - a forward step (`FORWARD_STEP_UNDETECTED`);
    - a later reading below a reading the core was earlier returned, but still at or above the committed floor
      (`CORE_READING_REGRESSION_UNDETECTED`). It passes the model and the core's per-reading type check.
  - A returned reading is no proof that the core committed a decision. The model therefore does not guarantee
    nondecreasing UTC across separate core decisions and later captures; the core's own checks that compare readings
    within one operation are unchanged.
  - A committed forward jump raises the floor and can stall later captures after a correction. A committed receipt
    dated after the core's `now` is unbound by the consumer.
  - No reading is a synchronization attestation. A qualified named origin, with synchronization, health and failure
    evidence, is a prerequisite before any live use. It is UNAVAILABLE here, and no clock is chosen.
- **Bounds.** Retained per domain:
  - the log's bytes: at most 512 KiB of committed prefix plus at most one 1,024-byte suffix. A persisted seed is at
    most 512 KiB + 1,024 bytes in all, checked before it is sliced. `append` checks the line, the count and the total
    at the mutation boundary, before anything changes; with 1,024-byte lines the count bound is reached first.
  - the witness;
  - the captured index (at most 512 names) and the entry conflicts among them;
  - at most 8 pending names;
  - two counters (notifications, rejections), each saturating at 1,024.
  For two fits that is about 1 MiB of log bytes plus this bookkeeping. The transient copies are:
  - one observation while its receipt line is made, at most its bound; a rejected one is dropped before hashing;
  - one notice's `rejected` tuple, at most 8 pairs;
  - the joined prefix once while a restart validates it;
  - one `evidence()` copy of the prefix and the suffix.
- **Obligations and controls** (`tests/test_stream2_rehearsal_collector.py`, 40 functions and 109 items; generated
  fixtures only, and every case NOT_RUN under the 0156 hold):

  | Obligation | Control |
  | --- | --- |
  | positive chain into the core (T-1) | the exact FRESH `Witness` before J0; the stop and J12L captured; closed |
  | only two roles; none by default | `collector_inputs` field set; `collector_invalid`; absent clock |
  | unjustified log (C-5, R-1) | 16 cases over a copy of the full valid stop chain: missing, constructed, ... |
  | (C-5, R-1, continued) | unknown, unwitnessed seed, started-empty, count, root and head mismatch, ... |
  | (C-5, R-1, continued) | STARTED and FRESH provisioned after J0; R-1b: count, head, root over a partial ... |
  | (C-5, R-1, continued) | tail, count, head, J0 present over an uncertain tail: role and append refused ... |
  | (C-5, R-1, continued) | evidence kept; the core sees `boundary_failed` and proves no J0 or stop |
  | justified damaged tail (R-1b) | 4-receipt prefix: identity and stop granted with the fault; empty first ... |
  | (R-1b, continued) | append prefix: justified, J0 withheld; no append past the damage |
  | domain binding | malformed `Domain`; another J0 (`j0_unbound`) |
  | name checked before a read | 12 invalid names with no read; `j0_not_captured` |
  | J0 first (R-2) | J2 refused while J0 pending; J0 rejected; J0 seq 0, re-notified J2 seq 1; identity |
  | no notification starvation (S-7) | 1,024 duplicates and invalids spend no admission; the stop captured |
  | bounded observation (R-8) | over-bound and wrong-type: terminal, dequeued; raising: pending; frame at bound |
  | independent observation | other observed bytes bind the receipt; the writer's J7R is `capture_unbound` |
  | R-8 terminal rejection | over-bound frame dequeued; J7I, J7R, J8 captured; `stopped` granted |
  | R-8 visible rejection | a frame dequeued behind a later name is listed in that notice's `rejected` |
  | R-8 residual head-blocking | raising head blocks J7R and later; `stopped` unproved until retry succeeds |
  | R-8 unadmitted `pending_full` | refused, never read, not queued |
  | lost acks | `ack_lost`, repeated reads, `duplicate` with no second receipt |
  | entry conflict (C-3) | `entry_conflict` only; others captured; the consumer refuses the changed entry |
  | restart truth (S-2) | conflict not durable; re-detected after restart; old receipt stands; J8 captured |
  | persisted duplicate line (C-3) | `capture_unbound` preserved; the collector held |
  | late capture refuses | J8 notified before J7R: `stop_timing` |
  | LIMITATION (C-2) | J7R created before J7I, notified in order: `stopped` granted |
  | clock refusals not sticky | raising, bool, float, string, negative; then a fresh valid reading captures |
  | committed floor | `clock_backward` below it; an uncommitted reading sets none; future receipt unbound |
  | LIMITATION core regression (R-9) | core read t0 + 250; J7I captured at t0 + 200 above the floor; disclosed |
  | forward step | undetected, disclosed |
  | append damage, prefix limits | partial, unknown, sync-failed, folder-unknown at J0, J7I, J7R, J12L |
  | damage persists | a restart stays held; evidence and fault unchanged |
  | transient log read | one `boundary_failed`, then whole; no damage |
  | known no append | pending, observed later at 190 rather than 180 |
  | restart | domain and sequence kept; explicit inventory; clock behind the floor |
  | C-4 direct J2 | identity granted with no J2 receipt |
  | C-4 no J0 receipt | `j0_withheld`; no stop effect |
  | C-4 frozen tail | three rounds issued, then `stop_unknown`; no fourth effect |
  | ownership (S-5) | stale release keeps the newer owner; `collector_owner_conflict`; domain conflict |
  | scripts, seeds, witnesses (S-6) | 16 invalid log, seed and witness scripts, two folder-entry scripts (CN-2) |
  | direct appends (S-6) | malformed and oversize lines; a valid 512-receipt chain refuses one more valid ... |
  | (S-6, continued) | receipt (`capture_log_too_large`); evidence, owner, slot and floor unchanged |
  | constructor path (CN-2) | refused at construction; no owner or claim; restart with inventory owns it |
  | parts | missing parts |
  | purity and no route | the import set, no I/O builtins, grammar equal to the consumer's, no CLI reference |

- **Not in this increment.** The actual collector process, its identity and access controls, the notification
  transport and its timeout, the append and directory sync, the A.3 durability and restart witness, the causal binding
  of acquisition and publication order, the directory walk, any clock source and its qualification, the A.5 trust
  allowlist, and any operational use.

## Engineering guards (not protocol values)

- `WINDOW_BYTES` = 4096, `CARRY_BYTES` = 512: one containment scan window, and the bytes of the previous window
  re-scanned with it.
- `MARKER_RETENTION_MAX` = 64 KiB: kept marker bytes per attempt stream. It is not `G_cap`.
- `CAPTURE_LINE_MAX` = 1024 bytes, `CAPTURE_COUNT_MAX` = 512 and `CAPTURE_TOTAL_MAX` = 512 KiB: one fit's capture
  receipt log, checked while it is streamed. The total bounds retention and the transient of one chunk; the line
  bound limits a kept line only.
- `READ_RECORD_MAX` = 4096 bytes and `READS_MAX` = 64: one PI read record, and the reads of one fit.
- `ADMISSION_MAX` = 16 KiB: one durable pre-L1 admission record.
- `WINDOW_PINS_MAX` = 8: the expected pins one generated window pin set may hold.
- `ACTIONS_MAX` = 64: the ordinary actions one orchestrated fit keeps; past it every action but the stop refuses.
  `STOP_ROUNDS_MAX` = 3 is the three stop rounds of `C_CLIENT`, not a new value; `STOP_RECORDS_MAX` = 5 bounds the
  kept stop calls.

- `FRESHNESS_S` = 7200 s: the PI credit entry's largest age at the fit's L1 (0427 D6-R4).
- `MANIFEST_MAX_ENTRIES` = 512 and `MANIFEST_FILE_MAX` = 16 MiB: one reviewed source manifest.

- `LEDGER_READ_MAX` = 16 MiB: one held read of a generated ledger.
- `TRACE_TIMEOUT_S` = 120 s: the trace attempt's one absolute deadline, from before any fence
  work to the observation of its end; its overrun is recorded and refuses, not prevented.
- `TRACE_KILL_OBSERVE_S` = 5 s: reserved inside `TRACE_TIMEOUT_S`, and the most a stop ever
  waits.
- `TRACE_OUTPUT_MAX` = 1 MiB: stdout and stderr combined, enforced while collecting.
- `TRACE_DIAGNOSTIC_MAX` = 4096 bytes: the stderr kept in a refusal's diagnostics.
- `TRACE_FENCE_MAX_ATTEMPTS` = 8 (24 entries): the attempts one fence records.
- `TRACE_FENCE_RECORD_MAX` = 4096 bytes and `TRACE_FENCE_TOTAL_MAX` = 64 KiB: one fence record,
  and all of them together.

## Evidence (generated tests)

- `tests/test_stream2_rehearsal_limited.py` (REV6 as modified) uses generated terms, reads, windows,
  attestations, allocations, accounting views, reservations, receipts and clocks only. Its controls map to R6-1 to
  R6-6, C-1 to C-5, N-1 to N-5, R6-S1 to R6-S7 and R62-1 to R62-2 as listed in the return packets: H = 585 and the
  counterexample envelope; lawful unitemized and rounded charges that close on u = 0.000001 with a quotient reaching over 300;
  display-unit and unitless money checks (US$0.20 with u = 0.01 INDETERMINATE, a clear PASS, a confirmed BREACH,
  US$0.00 contributing u); the positive-unit boundaries of totals, components and liability; zero, negative, other
  steps and spellings of the unit refused, with exact zero-uncertainty arithmetic only on directly built reads;
  zero, decreasing, later larger and later indeterminate reads; the effective view and a missing tail; the
  allocation and run identity; the US$0 cash attestation (nonzero, credits off, stale, future, stale at L1); the
  read purposes, pins, the credit entry and fit 2's single read; a contradiction after RUNL; a cached first-fit
  authority after a later unrecorded, breaching, indeterminate or passing read; the transition and RUNL under a
  changed run, allocation or M-5 pin, relabelled and mixed fits; detached copies of the admission and the summary;
  the window at L1, at t0 and at the actual submission; the preflight before L1, a record mutated between check
  and J0, the reservation's pin in process and in a recovery, and the at-use checks (allocation, M-5, credit entry,
  stale attestation, changed or missing basis, a double reservation, a missing or wrong pin, another row, a later
  first-fit read); a first-fit authority saved before a later damaged capture tail, broken link, changed J12L or
  changed post-closure record, at preflight and at use and submission, with the intact positive after each; a
  missing, failing, mistyped, unchecked, other-J0 or second-fit current-prior boundary; the final submission anchor
  under an advancing clock, a clock that goes back and slow capture-log and current-prior reads crossing `end - H` and
  the attestation's freshness, with the on-boundary positives; the stop-only recovery under a missing, wrong or
  failing reservation pin, a wrong allocation or M-5 binding, with traps proving no live boundary is read, both stop
  branches, every withheld grant, writer, use, submission, prior and completion refused, and the intact full-path
  positive; its missing, tampered and misbound J0, admission and L1 row, missing capture and pre-J0 fault, a copied
  context and the window, record and late-check refusals; a read after the window's end; a journal change inside
  the J12L writer; the strict path
  unchanged; the safety stop without closure; duplicate and conflicting markers; provenance, null encoding and the
  outside-App gap; bounded, broken and caller-made receipt chains, their validated prefixes and sticky faults, no
  resumption after a fault, and a damaged tail before J0, before the stop, after the stop and after closure; the
  unavailable boundaries; and the disabled cloud routes.
- `tests/test_stream2_rehearsal_containment.py` (CR-R1, corrected) exercises synthetic chunks only. It checks:
  - **default deny:** exact markers kept byte for byte; startup, subprocess, native, unknown and foreign output
    dropped;
  - **F-A:** a hold stops retention in the same chunk, a later chunk and across sources, after an unknown source and
    after a rejected input, and stays sticky after `close`; a prefix kept before a hold is diagnostic only; nothing
    is scanned after a hold;
  - **the tripwire:** cross-chunk, cross-window, percent, JSON and (misaligned) base64 secrets hold with fixed
    metadata; false positives do not hold;
  - **F-B:** additional traced memory for 1 MiB and 8 MiB single chunks stays under 256 KiB; long lines, floods and
    the retention limit stay bounded;
  - **F-D:** there is no predicate parameter; a permissive hook cannot admit a non-marker; a fault fails closed while
    still draining;
  - **G-1:** another thread is refused without changing state, and the owner's feed order is kept;
  - **G-2:** raising `str`, `bytes` and `bytearray` subclasses and other types hold without their methods being
    called;
  - **F-C:** every registered reason renders; unregistered shape-valid reasons refuse;
  - **purity:** importing the module touches nothing.
- `tests/test_stream2_rehearsal_release.py` (I-a) exercises generated records only. A consistent bundle passes for
  each fit, and the result is always `CONSISTENT_NONOPERATIONAL`. The refusal controls cover:
  - **the boundary:** missing expected pins, hand-built bad pins, and the unavailable operational adapters;
  - **strict records:** duplicate keys, floats, NaN, non-canonical bytes, and missing or extra fields;
  - **substitutions:** every substituted tuple pin, reordered, extra or missing fits, bool-for-int, and money that
    is not a decimal string;
  - **the source manifest:** unsafe paths, duplicates, unsorted entries, and a manifest the tuple does not name;
  - **reviews:** component reviews, swapped or doubled roles, a wrong verdict, run, fits or tuple, a same-vendor
    "other-vendor" review, and a review after L1;
  - **the operational manifest:** one with swapped or extra reviews, or not the expected one;
  - **the PI entry:** a foreign run, fit or manifest, a wrong authority, a stale, future or before-review entry, and
    the inclusive 2-hour boundary;
  - **purity:** imports load nothing else and write nothing.
- `tests/test_stream2_rehearsal_app.py`:
  - the constants, and their identity with the accepted timing;
  - immutability and the strict comparator: bool aliases, int and float, list and tuple, extra
    and missing keys, non-mappings;
  - an in-process import check that loads no torch, torchvision, Modal, NumPy or YAML module
    and writes nothing.
- `tests/test_stream2_rehearsal_anchor.py` (Linux only):
  - the bound row through one held descriptor, its open flags (read-write, append, no link,
    no blocking, never create or truncate), the ledger lock held from the first read to the
    read-back, and no legacy by-name ledger function called;
  - the row text of `submission_row` and `format_ledger_rows` against a literal of the
    `bfe0600` writer's row, the legacy writer appending exactly that text, `approve_wave`
    equal to `approve_rows` on the same rows, and the legacy approval-before-read order;
  - a fit context built from the anchor, and its refusal of an under-reserving anchor;
  - a missing, zero, boolean or negative `O_NOFOLLOW` or `O_NONBLOCK`, and a missing `pread`,
    refusing before anything is opened, and a ledger lock failing before the append
    (`ledger_unreadable`) or after it (`l1_uncertain`);
  - FIFO, link and directory names never opened, and a FIFO, link or file swapped in after the
    observation refused without blocking;
  - the five faults (replacement, link, growth over the cap, missing name, changed prefix)
    injected at the entry of each of `approve_rows`, `submission_row` and
    `format_ledger_rows`, so before the guard, before the writer's duplicate check and before
    the row text (and so before the reservation check, the unchanged check and the append):
    each refuses `ledger_changed`, no read goes beyond the earlier size, no file is modified or
    created and the handle is not spent;
  - every other refusal before the append leaving the ledger unchanged: an existing row, the
    go-ahead, the wave, the project guard, the reservation (including `:.4f` rounding below the
    exact amount), money, the client, forged and reconcile locks, an earlier lock of unknown
    liveness, a lock released after L1, fit history, a held ledger lock, and a missing,
    empty, oversized or malformed ledger;
  - injected faults from the append on: partial and short writes, failed and unsupported
    fsync, file replacement, duplicate, lower-amount, other-wave, bad-time and other-client
    rows, and a writer failing before any byte. Each is `l1_uncertain`, nothing is undone, the
    handle is spent, and a fresh lock is refused;
  - the crash between L1 and J0.
- `tests/test_stream2_rehearsal_plan.py`:
  - the conditional arithmetic, and its refusals;
  - the CLI cloud routes, and `plan` with `--fit`, refusing before any import, read or write;
  - the plan's refusal order, and that it writes nothing;
  - an existing report path left unchanged;
  - the trace entry guard and the report's handling of a generated listing;
  - the bounded, supervised child with generated stand-ins (real pipes, no process):
    - stdout overflow, stderr-only overflow and simultaneous output over the combined budget;
    - the deadline with open pipes and with closed pipes;
    - an end that cannot be observed, with the hold refusing the next trace `trace_held` before
      any child;
    - a nonzero exit, keeping the pid;
    - a selector that fails at construction or registration, and one that fails at close after
      an observed exit;
    - a pipe that fails at close (stdout or stderr, and an interruption there), with the other
      close still run;
    - a collection error with an unobserved stop;
    - a fault or an interruption while waiting for the exit, with an observed and an unobserved
      stop;
    - a kill error and a wait error;
    - an interruption during cleanup, one from the stop's wait (unknown, held and re-raised with
      the facts) and one while collecting;
    - a stop with two seconds left and one after the deadline was exhausted, using a generated
      clock;
    - a child that cannot start (`OSError`, no hold), a start fault `Popen` does not report and
      an interruption from `Popen` (both held, with no pid, also in a fresh process), and a
      platform other than Linux;
  - the trace fence, each with a generated fence under the test's own `tmp_path`, a fresh
    in-process hold list and a real `Popen` forbidden by default:
    - the fixture replacing only its own state, and a generated unknown end leaving the real
      hold list and fence untouched;
    - a successful trace's claim, child and end records (exact schema, binding, modes, sizes)
      and a second attempt keeping every earlier record;
    - an unknown end refusing a fresh process, and the CLI with and without a trace, before
      any child or weight length, with the bounded facts line;
    - an end record never published holding even an observed exit, and a claim alone holding
      with no pid;
    - an end published and then failing at the close or by an interruption (the reader
      released, the trace refused), and one leaving a partial (not established, then
      `trace_fence_invalid`);
    - a start `Popen` reports failed releasing the fence, and a child record failing before or
      after publication stopping the owned child;
    - a claim race (`trace_held`) and a claim write fault (`trace_fence_invalid`), before any
      child, and exclusive publication that never replaces a record;
    - a linked, regular-file or group-open fence, an unexpected name, a staging partial, a
      FIFO, an oversized record, records over the total, an end without a claim, an attempt
      beyond the maximum and too many entries, each refused by the trace and by the plan's
      read-only check with nothing changed;
    - a history that is not canonical, holds a float, misses a key, mismatches the nonce or
      pid, observes without an exit, has a boolean attempt, a padded timeout, an unknown stage,
      a success with a primary fault, an overrun without its flag, an exit observed at the start
      stage or a gap, or was written under another binding or source root, each refused;
    - a full fence (`trace_fence_full`) and a deadline spent by the fence work (no child, a
      truthful `pre_start_deadline` end, then a next attempt allowed);
    - the 0918 static review cases: a fence path replaced after the claim (no child,
      `pre_start_fence`, held) or after the end (held); missing held-directory capabilities
      (refused, nothing created); a record replaced by a FIFO or another file between its
      observation and its open (refused without blocking); real publisher faults at the file
      sync, the link, the directory sync and the cleanup (step named, staging file kept); a
      claim published before its publication failed (`failed_published`, held, then
      `trace_fence_invalid`); an exit wait without an exit status (never observed, stopped);
      an end record its reader would refuse (never published, held); and a no-start end that
      reports output (refused);
    - the 1022 cases: a child record partial, before or after its final name, followed by a
      clean end publication (the child stopped and its pipes closed, the partial kept,
      `not_established`, held, then refused before another child); a present `null` child
      record beside a no-start end, and a present `null` end (each `trace_fence_invalid` for
      the next trace and for the plan, before any child or heavy arithmetic); and a deadline
      crossed during the end record's publication (refused at `overrun` with the end record's
      own earlier reading kept) and the case just within it;
  - an overrun observed only at the end (refused at stage `overrun`, no report, exit kept) and
    the positive case just within the deadline, using a generated clock.
- `tests/test_stream2_rehearsal_orchestration.py` (increment 2b) builds on the limited fixtures (`LimitedFit`, `Run`)
  with generated adapters only. Its controls:
  - the ordered two-fit flow, ending in a generated completion record equal to `completion_record` of the fits'
    current summaries;
  - nothing before the preflight and a durable admission, and the ceiling on the admitted envelope, at `begin` and
    again immediately before the append;
  - the second fit's ceiling at the carried L_1 and the per-fit byte bound;
  - five changes between the durable admission and the append (budget, attestation, window, M-5 and balance), and a
    later first-fit read, breach or damage, each refused before L1 without consuming it;
  - six durability proofs refused;
  - an uncertain append (raising, not bytes, empty), consumed and held;
  - a crash between L1 and J0 as an orphan reservation;
  - six post-L1 changes rechecked at bind and immediately before J0;
  - five submission-barrier refusals (deadline, window, J0 not yet captured, pin and damaged tail), one submission,
    and an uncertain submission without a proved identity;
  - bounded unproved stop rounds and a late J8 over contiguous rounds recognized without a fourth effect; the stop
    after a spent action budget and repeated unplaceable polls (one variant stop-only); the safety stop under five
    outages (three of them stop-only), a damaged tail after J0's receipt, a malformed J1 under both scopes and an
    uncertain J0;
  - the branch from the authority's disposition under both scopes, for a valid and a misbound J6, and no round without
    a disposition;
  - a stop effect that raised, wrote nothing or wrote part of a round, with the R1 consequences shown (the branches,
    the survivors and gap, the withheld publication, outcome and proof, a late J8 that stays a survivor); a journal
    round the fit did not issue;
  - the second fit admitted on the first fit's current state, a later first-fit read or damage, a later breach, and
    mixed-run refusals;
  - an indeterminate closing read and a zero read;
  - the ordinary action bound with the stop outside it, the default-unavailable effects and boundaries, wrong paths,
    and the import, call and route checks.
- `tests/test_stream2_rehearsal_desk.py` (increment A.2a) builds on the limited fixtures and the increment 2b
  helpers with generated records only. Its controls:
  - no configured source: every field `None`, nothing called, and the status report;
  - each role's typed positive path through the core predicate, with the window, allocation, accounting and read
    refusals (malformed, foreign, unpinned, out of bounds, of another type, failing supplier);
  - false completeness and false credits-only kept false and refused by the core; a read-only, current accounting view;
  - the complete read set with a supplemental read, in index order, and a set that changes between the raw and pin
    lookups;
  - the prior: a fresh `fit_context` and `authorize` on every lookup, current reads, wrong run or fit, and a nested
    lookup;
  - the held prior (R-1). After a later read, breach or capture damage, the desk boundary itself derives the first
    fit's state: one observed `fit_context` and `authorize` on the current ingredients, showing pending, contradiction
    or capture fault. That desk-derived authority is the prior the second fit's preflight then refuses
    (`prior_fit_held`, `prior_fit_contradicted`, `capture_tail_held`, all from `_prior_holds`), with no further lookup.
    The healthy case is admitted after one more desk lookup.
  - the ordered two-fit flow on the desk fields, and failing allocation, accounting and read roles that withhold no
    proved stop and no other role;
  - a window-pin supplier fault after J0 (raising, wrong type, over the cap, the bound pin removed), refused HELD
    `boundary_failed` with no stop intent, effect or round, and then the stop once the supplier is healthy (R-2);
  - the import, call and route checks.
- `tests/test_stream2_rehearsal_trace_child.py`: one collected test that starts the real trace
  child twice in order (T-1), with the real in-process hold list and the real fixed fence and
  nothing that resets either, so an unknown end left by the first operation refuses the second
  and the runner's later trace interpreter. Both operations and all their assertions run in one
  sequential unit, so two test workers never claim the one real fence at once; nothing is
  skipped or retried.

  Like every test above, it belongs only in the isolated Linux CPU test container.

## Not in this increment

- the actual GPU function, the SDK decorator and any cloud route;
- for increment 2b, everything operational around the generated orchestration: the actual durable admission
  storage, L1 infrastructure and recovery proof (A.3, A-D1); the submission route, RUNL writer and ledger integration
  (A.4), including one L1 across processes; the production collector, read desk, accounting, window and allocation
  seams (A.2); the operational environment, allowlist, manifest and expected-pin boundary (A.5); and the SDK, GPU
  function and cloud route (A.6);
- for increment A.2a, everything beyond the generated byte interpreters: a desk storage root, its listing, links and
  durability (A.3); the operational expected-pin and allowlist boundary and any real PI, account, billing, ledger or
  credit record (A.5); the trusted capture collector and clock (A.2b, design note first); and genuine M-5, window and
  PI credit facts;
- a production collector, provider reader, signer or caller, and a genuine go-ahead verifier;
- the production allowlist, and any reading or hashing of real files for a source manifest;
- an operational expected-pin boundary, a real review, operational manifest or PI credit entry, and any
  operational grant: I-a checks consistency only;
- the operational client environment, durable anchor and recovery proof (A-D1);
- any accepted provider terms.
- for REV6: the production capture collector, PI read desk adapter, read pins, accounting view (with the
  PI cash-limit attestation), allocation and window boundaries, the durable journal and L1 storage of the
  pre-L1 admission record and its reservation pin, a submission route, a RUNL writer, ledger integration
  of the liability overlay, and any operational M-5 acceptance.
