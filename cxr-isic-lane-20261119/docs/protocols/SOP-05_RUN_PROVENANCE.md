# SOP-05: Run provenance

**Scope.** How runs are named and recorded, what every stage and every fit must write, the ledgers and freeze markers, the blocked-artifact protocol and the replay boundary. **Authority:** the SPEC 4.0.0 sections "Reproducibility and provenance" and "Blocked-artifact protocol (never fabricate)", carried over from v3, and [ADR-0004](../adr/0004-v4-semantic-ready-network-and-cloud-compute.md) decisions 11, 12, 14, 35 and 36 and the Annex.

## 1. Run ids and run roots

**Format:** `v4-<stage>-<cell>-<seed>-<fold>-YYYYMMDDTHHMMZ`

| Token | Values |
|---|---|
| `<stage>` | the stage id `S00`–`S20`, or `F1`, `F2`, `F3` for a freeze |
| `<cell>` | `cnxt_grid`, `cnxt_gap`, `rn50_grid`, `rn50_gap`, the reference cell `rn50_gap_v3ref`, or `all` when the run spans cells |
| `<seed>` | `17`, `23`, `42`, `101`, `202`, `all`, or `na` when no seed applies |
| `<fold>` | `full` (full train split), `0`–`4` (cross-fit outer fold), `all`, or `na` |
| timestamp | the run's start time in UTC, to the minute |

Examples: `v4-S08-cnxt_grid-17-all-YYYYMMDDTHHMMZ` (one cell-seed's five cross-fit encoders); `v4-S12-all-all-all-YYYYMMDDTHHMMZ`; `v4-F1-all-na-na-YYYYMMDDTHHMMZ`. Cell ids contain underscores, never hyphens, so the id splits unambiguously on `-`.

**Run root:** `artifacts/<run_id>/` in the `cxr_artifacts` volume. A run writes into `artifacts/<run_id>.partial/` and is promoted by an atomic rename after a clean exit; an interrupted run never leaves a completed record. A run resumed after a power cut or a safe stop keeps its run id and its `.partial` root, and units already complete inside it are skipped (SOP-01 §5.6; decision 36). Fits inside a run live under `artifacts/<run_id>/fits/<fit_id>/`, where `fit_id = <cell>-<seed>-<fold>[-lr<value>]`.

**S05 incremental fit units (decision 36).** Because S05a is consumed before S05b finishes, S05 uses `artifacts/<run_id>/pretrain/<backbone>_seed<seed>/` with an atomically written `fit_record.json` status (`running`, `paused`, `failed_sanity_floor`, or `completed`). Directory existence never signifies completion. The `completed` record is written only after the final monitoring check, atomic trunk write with its SHA-256 sidecar, and verified host archive copy. The other part's unfinished fits cannot make a completed fit appear incomplete, or an unfinished fit appear completed. Full recovery state remains separately under `/ckpt/<run_id>/pretrain/<fit_id>/`; no run-level completion is claimed before all four fit records complete. Unknown work lost after an abrupt cut is recorded as unknown with a durable-progress lower bound, never as an invented exact duration.

## 2. Stage record (`stage_record.json`, one per run)

| Field | Content |
|---|---|
| `stage`, `stage_name`, `run_id`, `status` | for example `S11`, `extract-latents`; status `completed`, `failed`, `refused` or `blocked` |
| `command`, `started_utc`, `ended_utc` | exact command line |
| `inputs` | path, role and SHA-256 of every input artifact, including the freeze markers consumed and, for S05, the recipe lock `protocol/S05_RECIPE_LOCK.json` (§6) |
| `outputs` | path and SHA-256 of every output |
| `code_commit`, `dirty` | `dirty` must be `false`: **every stage refuses to start on a dirty tree** |
| `config_sections` | each `configs/` section consumed, with the SHA-256 of its canonical serialization |
| `protocol_tag` | `protocol-v4.0.x` in force, or `pre-freeze` (an S05 run that starts before Freeze 1 records `pre-freeze` and its recipe lock) |
| `sealing` | which partitions the stage opened, and the gate that allowed it |
| `environment` | image id, base-image digests, `uv.lock` SHA-256, Python, torch, CUDA and cuDNN versions, thread counts, host facts reference |
| `device` | backend (`local` or `modal`; historical Colab records do not authorize study execution), GPU model, UUID and driver, TF32 state, deterministic flags, execution forms |
| `gpu_isolation` | the full output of `scripts/host/gpu_isolation_check.ps1` (workstation GPU stages only) |
| `seeds` | every seed used |
| `ledger_rows` | the ledger rows this run appended (for cloud stages) |

## 3. Fit record (`fit_record.json`, one per trained network)

Written by every fine-tune, pretraining run and detector fit, on any backend, and imported unchanged by S10 (or by the pretraining import).

| Field | Content |
|---|---|
| `fit_id`, `run_id`, `purpose` | purpose: `pretrain`, `lr-select`, `full`, `crossfit`, `detector`, `qualify` |
| `cell`, `seed`, `fold`, `learning_rate` | as in the wave spec |
| `input_hashes` | SHA-256 of the canvas manifest, shards, labels, fold assignment, pretrained weights and the wave spec; for S05, of the recipe lock marker |
| `config_section_hashes` | the `configs/v4/` sections used |
| `image` | Modal image id or local image id, base digests, `uv pip freeze` SHA-256 |
| `uv_lock_sha256` | the committed lock |
| `gpu` | model, UUID, driver, CUDA and cuDNN versions |
| `numerics` | precision (`fp32`; no bf16 anywhere, ADR-0004 decision 31), the read-back TF32 state, deterministic flags, `cudnn.benchmark` |
| `retries`, `resumes` | count of Modal retries, and of resumes from a checkpoint (including S05 runs resumed after a power cut or a safe stop and Modal fits resumed after preemption or retry); Colab runs no study fits |
| `resume_log` | S05 (decision 36): per resume, its time (UTC), the cause if known (safe stop or sudden cut), the checkpoint loaded, whether its SHA-256 verified or the one before was used (fallback), and the training time lost since that checkpoint; plus the total training time lost |
| `epochs`, `best_epoch`, `selection_trace` | the early-stopping metric per epoch (`validation_select` core-head AP for fine-tunes) |
| `cross_hardware` | cloud-side (Modal) `validation_select` AP and the hash of its logits, for the check of SOP-01 §6 |
| `wall_seconds`, `gpu_seconds`, `cost_usd` | measured; cost from the rates snapshot |
| `checkpoint_sha256` | selected epoch (and last epoch while resume state is kept) |
| `code_commit`, `started_utc`, `ended_utc` | |

Fit records hold no row keys and no per-row values except the logits hash.

## 4. Rulebook provenance [ADR decisions 18–21]

Every production rulebook (one per in-scope head, plus the companions and the stability rebuilds) is written by S14 and completed with tiers by S16. `rulebook.json` is canonical; `rulebook.md`, the LaTeX table and the one-page rulebook card are generated from it and never edited by hand.

| Field in `rulebook.json` | Content |
|---|---|
| `head`, `cell`, `seed`, `role` | role: `primary`, `auxiliary`, `companion_label`, `companion_oracle` or `stability` |
| `substrate` | SHA-256 of the out-of-fold B̂ table, the out-of-fold decisions and the fold manifest; the S13 gate outcomes used |
| `predicates` | each predicate's registry feature, `display_name`, `display_unit`, level or comparison, the raw WEDD cut-point and the snapped value |
| `candidate_pool` | SHA-256 of the candidate list, its count per ladder level and consequent class, and β |
| `rules` (ordered) | per rule: position, English sentence, formal Boolean form, consequent, ladder level, support, confidence and Wilson CI on the discovery, cross-validated and validation rows, coverage, fidelity, tier, and one example case trace without identifiers |
| `default_rule` | consequent and how it was chosen (majority of uncovered rows, ties to negative), its tier |
| `learner_trace` | per step: the chosen candidate, the tie-break that decided, rows covered; whether the class-coverage guarantee replaced a rule |
| `caps` | rules used out of 12; maximum conditions out of 3 |
| `cross_validation` | per fold: fidelity and coverage per tier; rule-set Jaccard across folds and seeds |
| `baselines` | CART (≤ 12 leaves), 1R and majority class on the same predicates |
| `criteria_sha256` | hash of the ladder, learner, tier and legibility sections of `configs/v4/rules.yaml` |
| `registry_sha256` | hash of the registry, including the display fields |
| `marker` | the `FROZEN_RULES.json` or `FROZEN.json` that contains this rulebook |
| `outputs` | SHA-256 of `rulebook.md`, the LaTeX table and the card |

**Determinism.** The same inputs give byte-identical rulebook files. JSON is written with sorted keys, fixed float formatting and LF line endings; the learner breaks ties only by the prespecified order (ladder level; Wilson lower bound on the uncovered rows; support; fewer conditions; lexical order of predicate names), never by dictionary or hash order. S14 and S16 each rerun their rulebook build once and compare bytes; a mismatch fails the stage.

**Privacy.** Example case traces carry no row keys, identifiers or pixels (SOP-02 §8).

## 5. Ledgers

| Ledger | Holds | Defined in |
|---|---|---|
| `cloud/modal_ledger.csv` | every Modal upload, deletion, wave, fit, download, guard refusal, reconciliation and incident, with costs | SOP-01 §3.9 |
| `cloud/colab_ledger.csv` | Historical records retained; no new Colab or Drive study run or transfer | SOP-01 §4 |
| `protocol/amendments.md` | every change to a frozen value | SOP-04 §5 |
| acquisition ledgers in `cxr_data` | downloads, with timestamps (MIMIC label-blind evidence) | `docs/DATA_ACQUISITION_AGENTS_PROMPT.md` |

The two cloud ledgers are committed to the repository. They are append-only; corrections are new rows. Modal dashboard logs are never evidence.

## 6. Freeze markers

| Marker | Written by | Read by | Defined in |
|---|---|---|---|
| `PROTOCOL_TAG.json` | the Freeze 1 run (`v4-F1-…`) | every stage from S06 on (S05 needs only the recipe lock); the `validation_select` label gate | SOP-04 §1.7 |
| `FROZEN_ENCODERS.json` | S10, on acceptance | S11 onward; the latent-extraction gate for sealed rows | SOP-04 §2 |
| `FROZEN_RULES.json` | S14, on acceptance | S16; the `validation_gate` opening gate | SOP-04 §3 |
| `FROZEN.json` | after S16, on acceptance | S17, S18 | SOP-04 §4 |

A stage consuming a marker records the marker's SHA-256 in `inputs` and refuses if any hash inside the marker no longer matches the artifact on disk.

**The S05 recipe lock [ADR decision 36; SOP-04 §1.0].** `protocol/S05_RECIPE_LOCK.json` is not a freeze marker and sits outside the hash-linked chain `PROTOCOL_TAG.json` → `FROZEN_ENCODERS.json` → `FROZEN_RULES.json` → `FROZEN.json`. It is committed in `protocol/` (not written to `artifacts/`), made before Freeze 1, read only by S05 at every start (a resume included), and cited by SHA-256 in every S05 stage and fit record. Its own provenance is the lock commit, the dated amendment row and, if the PI signs it, the tag `s05-recipe-lock-v4`; the OSF registration at Freeze 1 discloses it. The trunk weights trained under it enter the chain as hashed inputs of `FROZEN_ENCODERS.json` (SOP-04 §2).

## 7. Blocked-artifact protocol (never fabricate)

If a required resource or compute is unavailable:

- `python -m cxr_audit.cli status --blocked <reason>` writes `artifacts/<run_id>/artifact_status.json` with `status` `BLOCKED_DATA_ACCESS` or `BLOCKED_COMPUTE`, the blocked resources, what was produced (schemas, registry, tests, pipeline code) and what was not.
- Every data-bearing artifact that cannot be produced gets a zero-byte `*.BLOCKED` marker and a header-only preview instead. No file named like a real A, B, T or rulebook is written.
- Every dependent estimand is reported as `NE` with the reason.
- Synthetic fixtures may exercise the code path, but they are never presented as cohort results.

An `NE` metric or a `BLOCKED_DATA_ACCESS` marker is an acceptable result when the inputs do not exist. An empty rulebook is **not** an acceptable final deliverable for an in-scope head: an ordered production rulebook with its default rule is always produced, and its weakness shows in the tiers and the adequacy criteria [ADR decision 18]. An invented value is never acceptable.

## 8. Replay boundary

- **Claimed:** deterministic replay **from the frozen matrices A onward**, given the fixed inputs, configurations, seeds, the pinned environment and numerical-thread controls.
- **Single device for A [ADR decision 12]:** every A, train rows included, is extracted on the workstation GPU from the downloaded, hashed checkpoints, so fit rows and evaluation rows share one device.
- **Not claimed:** bitwise replay of neural training across hardware. Modal fits including S08 are deterministic on the L40S with the same image, and the CheXpert pretraining runs on the workstation GTX 1080 in FP32 (decision 31), seeded but not bitwise reproducible, with resumes after power cuts (decision 36). Checkpoint hashes make the trained networks exact inputs instead; the seed analysis quantifies the sensitivity to retraining; the cross-hardware check (SOP-01 §6) bounds the difference between the L40S and the GTX 1080; the hardware bridge is struck.
- **Workstation GPU jobs** rerun bitwise only under GPU isolation (`scripts/host/gpu_isolation_check.ps1` exits 0); S05 is the exception above. Isolation is an operating rule; it does not widen the claim.

## 9. Local S03 copy inspection is not shared acceptance

The local `S03 --inspect-training-copy` route inspects supplied training-only files through the versioned `cxr_audit.training_copy_capture/2` descriptor and `cxr_audit.transport_table/2` table. It captures/rechecks the S01/Y/allocation and S02/fold/numeric component bindings, recomputes private HMAC packing and compares every supplied retained canvas, label, mask, typed core geometry and fold against actual distinct copied files. Its result is `CONTENT_COPY_VERIFIED_NOT_ACCEPTED`, not a shared acceptance receipt, a final frozen-head artifact or a Modal launch descriptor. A numeric receipt is bound, not authenticated or rerun by this inspection.

For the current synthetic inspection-only component, the explicitly supplied local key belongs under the private synthetic fixture root as `synthetic-key.bin`, outside immutable input roots and the copied payload directory. The environment/credential/`secrets` route guard remains active and intentionally refuses the production default `/cache/secrets`. This component does not select, move, regenerate or adopt a production key. An accepted real producer still requires an explicit local-only key location/mount policy. Key bytes, key hashes/fingerprints, raw ID maps, per-image tables and local input paths must not enter aggregate reports or LLM output.

The checks are bounded local observations: pinned hashes/sizes before and after comparison, values read through readonly maps, exact directory membership and source/copy inode disjointness at publication. They are not an atomic filesystem snapshot, a host-quiescence proof or protection against a concurrent in-place writer that changes and restores bytes between checks. A final shared producer requires a stronger captured/immutable-input contract before real admission. Lasting source/copy changes are refused; evidence must be preserved.

Typed geometry retains the agreed four-state core-finding inventory and null/empty distinctions, int8 labels/masks, ordered float64 canvas coordinates and strict positive extents without clipping or rounding. The complete candidate head order is bound; complete final frozen heads are still not verified by this component. The exhaustive 65-case mapping-regression increment is merged as 96d6a1f3 (N3 satisfied); an accepted versioned descriptor, complete final heads and shared acceptance receipt remain required before any S06/S09 v2 reader. The private NumPy memory-map close operation must be rechecked on success and error after any authorized NumPy/image change.

Original-source/taxonomy interpretation and overlap resolution, manual QC, complete final frozen heads, authenticated full stage/shared acceptance and HG-7/HG-8/HG-9 remain separate requirements. Neither a content-equal report nor a data-only billing reconciliation grants real-input admission, an upload, a new paid attempt or a cloud transfer. S04 qualification remains `measured_pending_review` until its actual review and PI-bound prerequisites are satisfied.

The next synthetic descriptor increment embeds `canvas_descriptor` in that same immutable inspection report after the actual copy comparison. Its `content` is `cxr_audit.padchest_canvases/2`: exactly the /1 reader fields plus `train_rows_table_schema = cxr_audit.transport_table/2`. The descriptor SHA-256 and byte count bind UTF-8 JSON with sorted keys, two-space indentation and final LF; the enclosing report binds the actual typed table SHA-256. Every shard's row count comes from its compared memory map, and its size/hash from the captured actual file. Head order and fold digest come from the checked S01 component; the fold status stays provisional. The relative paths are deterministic content-addressed destination plans, not transferred files or local source paths. The descriptor is embedded rather than separately published, so there is no second partially published artifact to mistake for a receipt. It explicitly carries `accepted: false`; its schema version and matching content do not establish final heads, original-source interpretation, shared acceptance, reader admission or HG-9 authority. The existing /1 dry-run producer is unchanged.

**21 October standalone publication follow-up (synthetic component only).** The optional `S03 --inspect-training-copy ... --canvas-descriptor-out <new canvas_descriptor.json>` publishes the exact embedded canonical content bytes through the existing exclusive, fsynced no-overwrite publisher. Actual inputs and code are rechecked before each output, and the standalone hash/size are captured before the inspection report is published. The output must be outside immutable candidate/cache/reference and copied payload directories. The default embedded-only route is unchanged. The two outputs are not a transaction: if report publication fails after standalone publication, the standalone file remains as incomplete component evidence and retries refuse to overwrite it. Preserve it for investigation. A standalone descriptor without the required accepted original-source/QC/whole-head/shared chain grants no reader admission, acceptance, transfer or human approval. This train-only publication does not implement the complete S06 delta described in the separately reviewed P3 contract.
