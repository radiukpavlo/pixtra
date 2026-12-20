"""Stage I/O of the §9.4 nonlinear comparator for one cell and seed (SPECIFICATION.md §9.4 (d) and the frozen
linearity criterion; RQ2; H4; §13.3 F2; PI decisions Q17 and Q18 of coordination record 20261023-1343): reads the
inputs of S12 ``transition-fit`` and writes ``crossfit/<cell>/seed<s>/nonlinear_comparator.json`` together with the
unit's frozen full-train mapper (``nonlinear_mapper_full.json``) and its receipt
(``nonlinear_mapper_full.receipt.json``); :func:`f2_test_stage` evaluates F2 on the internal test set from that
frozen mapper. The maths is :mod:`cxr_audit.transition.nonlinear`.

Implementation readings (to confirm; listed in the coordination request):

* The comparator reads exactly what :func:`cxr_audit.stageio.fitting.transition_stage` reads -- the six train latent
  tables of the cell and seed, their common sample ids, the allocations of those rows (train only) and train B of the
  registry transition targets -- plus the S12 receipt ``transition_fit.json``, the five S12 cross-fitted transitions
  ``T_k`` and the S12 full-train transition ``T``, which it refuses unless a refit with S12's call reproduces them
  (identical rows, coordinates, scaling, masks and lambdas). The receipt records the SHA-256 of every file the stage
  reads (``transition_fit.json``, every ``T_k`` and ``T``, the six train latent tables with the logits companion and
  JSON sidecar that :func:`~cxr_audit.extract.latents.read_latent_table` opens beside each, train B and its manifest,
  the allocations and their manifest), and :func:`check_report` refuses it once any of them changes. It never reads
  validation, test or external rows, and never any Y label.
* The recorded hashes are those of the bytes computed on: ``transition_fit.json`` is parsed from the very bytes it
  hashes; every other input is hashed after the real-input hold (``read_manifest``) and before any reader opens it,
  and the run refuses with :class:`InputsChanged`, writing nothing, unless every input still has that hash once all
  are loaded and again immediately before the first file is published. The shared readers take paths, not bytes, so a
  change that is undone between those two hashes is not detected.
* Scope (PI decision Q18): only the units of the overlay's ``scope`` block run, the four factorial cells at
  fine-tuning seed 17. :func:`require_unit` refuses any other cell or seed (seeds 23, 42, 101 and 202, the v3
  reference cell) with :class:`OutOfScope` before any setting or input is read, in both modes; :func:`f2_test_stage`
  and the freeze closure (:func:`closure_items`) use the same units.
* Settings: the PI-decided training settings live in ``configs/v4/nonlinear_comparator.yaml`` ``comparators.nonlinear``
  (:data:`CONFIG_SOURCE`; the 3.0.0 base ``configs/transition.yaml`` keeps the frozen architecture and is not edited).
  A synthetic run uses them unless it passes ``nonlinear_settings`` (a mapping, or the path of a JSON file; an
  unreadable or invalid file is refused as a contract error); the receipt's ``settings_source`` names the overlay
  exactly when the recorded settings equal its settings. A real run validates the overlay (a missing key holds at
  ``PENDING_NONLINEAR_SETTINGS`` naming it, an unknown key or a malformed value is a contract error) and then still
  holds at ``PENDING_NONLINEAR_SETTINGS`` (:class:`AmendmentPending`) until the dated K43 amendment row exists and
  reviewed code lifts the hold, before any data is read; :func:`check_report` and :func:`check_mapper` refuse every
  real receipt for the same reason (and name any difference from the overlay). A ``ridge_comparator`` other than
  ``crossfit_t_k`` holds at ``PENDING_RIDGE_COMPARATOR_DECISION``. The receipt records the overlay's path, section and
  section SHA-256 (``settings_overlay``) and every configuration section's SHA-256, the overlay's ``scope`` and
  ``full_train`` blocks included (``config_sha256``).
* The receipt also reports the cap hits (inner fits whose best epoch equals ``max_epochs``, per fold and counted), the
  descriptive 5-network ensemble (``ensemble``: no family, no p-value, never part of the verdict) and the disclosure
  flag ``verdict_rests_on_single_target_guard`` with ``single_guard_target`` (record 2.2, 2.3, 2.7).
* Full-train mapper (PI decision Q17): the same run fits the unit's frozen full-train mapper
  (:func:`~cxr_audit.transition.nonlinear.fit_full_train_mapper`, five extra network fits) and publishes, before the
  comparator receipt, the mapper artifact (each seed network's weights and biases as base64 little-endian Float64
  bytes with their SHA-256, ``T``'s coordinates and target scaling, the grid point, the refit epochs and the observed
  training means of the mean baseline) and its receipt (the settings, settings source, overlay and configuration
  hashes, the full-train rule, the same bound input hashes as the comparator receipt, the code identity -- the
  SHA-256 of this module and of the maths module as run --, the numerical environment (:func:`environment_identity`)
  and the selection evidence). Neither holds a wall-clock
  value and both are written in :func:`receipt_bytes`'s canonical encoding, so a rerun reproduces them byte for
  byte. The comparator receipt names both by SHA-256 (``full_train_mapper``, with the fits' wall-clock seconds as
  :data:`DIAGNOSTIC`, repeated as ``runtime_seconds`` only for a ``MEASURED`` unit).
* The outputs live beside the S13 receipt in :meth:`Layout.crossfit`; the layout has no helper for them, so
  :func:`comparator_path`, :func:`mapper_path` and :func:`mapper_receipt_path` compute them here. They hold
  aggregates and fitted parameters only (no per-row values).
* Power-cut resume: the comparator receipt is published last and marks the unit final: a run whose comparator receipt
  already exists refuses at once with :class:`ReceiptExists`, after the holds and before any input is read, so a
  resume loop never recomputes a finished unit. Publication is exclusive and never overwrites: a byte-identical
  existing file is kept and a different one refused with :class:`ReceiptDiffers`.
* Durable per-fit resume (integrator review of 3213f74, K43 reading 6; initial K49 source findings, last routine
  disposition): implemented for review; every real hold stays, and a real multi-hour unit stays held until the
  integrator accepts this lifecycle. Every network fit of the unit -- each inner selection fit (outer fold, inner fold,
  grid point, seed), each outer-fold refit (outer fold, seed) and each full-train refit (seed) -- goes through
  :class:`FitStore`, the ``fit`` hook of the maths, which records the completed fit once in
  ``crossfit/<cell>/seed<s>/nonlinear_fits/<fit>.json`` (:func:`fit_name`, :func:`fit_document`, :data:`FIT_SCHEMA`):
  its outputs -- the kept weights and biases (encoded as the mapper's, each with its SHA-256, and the parameters'
  ``state_sha256``), the epochs run, the best epoch, the best monitored value and the monitored history (the
  selection values), with their SHA-256 -- and its identity: the fit key (role, outer and inner fold, grid point with
  its learning rate and weight decay, seed, epochs, early stopping), the NumPy generator it starts from (its name, seed
  and initial-state SHA-256, :func:`rng_identity`; a fresh fit is checked against the generator ``train_network``
  actually used), the SHA-256 of every array it trains on and its early stopping reads (:func:`array_sha256`), the
  settings and their hash, every configuration section's hash, the configuration values the fit uses
  (:func:`fit_config`), the overlay record, the code identity of the mapper receipt (:func:`code_identity`), the
  SHA-256 of every cxr_audit source file of the fit's import closure (:func:`code_closure`: each ``.py`` file of
  ``transition/`` and the listed modules, read from the running package; a test keeps it at or above what a fresh
  process loads), the NumPy and SciPy distribution versions (:func:`library_versions`, ``importlib.metadata``), the
  SHA-256 of every NumPy and SciPy module file in ``sys.modules`` (Python source and compiled extension modules) and
  of every file in ``numpy.libs`` and ``scipy.libs`` when present, keyed by its path below the directory holding the
  package (:func:`library_files`; computed once per process, at the first identity, which a test shows already holds
  every NumPy and SciPy module the fit path loads; an attempt whose process had loaded another set of them is refused,
  fail closed), the SHA-256 of the checkout's ``uv.lock`` (the file at the
  repository root, read only; :func:`lock_sha256`: the locked dependency set, not the installed environment), the
  bound input files' SHA-256, the ordered targets, kinds and transforms, the run mode and the numerical environment
  (:func:`environment_identity`) (:func:`fit_unit_identity`). The record is created exclusively (a synced private
  partial linked into place; never overwritten), read back byte for byte and decoded from those bytes, so a fitted and
  a reused fit feed identical values downstream. A rerun verifies every record already in the folder before any fit
  (:meth:`FitStore.verify_existing`: a regular file in the canonical encoding with exactly its fields, bound to its
  name, one of the unit's fits, well-formed outputs, every hash, and the unit identity), and reuses a record at its
  fit only when its whole identity equals the current one exactly (each field's canonical JSON, byte for byte).
  Anything else -- a changed setting, configuration value, cxr_audit source file of the closure, library version or
  hashed library file, lock, input, seed, array or environment value, another unit's or fold's record, a stray entry,
  tampered or torn bytes -- is refused with :class:`FitRecordRefused`, which names what differs; the record is
  preserved untouched, never refitted over and never silently reused, and retiring it is a deliberate operator
  decision outside this stage, admissible only while the unit is unpublished (after publication the folder must stay
  intact: below). No record holds a wall-clock value, so an interrupted and resumed unit reproduces every
  fit record, the mapper and its receipt byte for byte, and the comparator receipt too except its wall-clock
  seconds and its runtime accounting (below). An interrupted fit leaves no record and restarts from scratch with its
  seed; an exception inside a fit or its write (``KeyboardInterrupt`` included) is kept as a failure record
  (``nonlinear_fits/failures/<fit>.failure-<n>.json``: the identity, the error's type and message (truncated to
  :data:`MAX_FAILURE_MESSAGE_CHARS` characters, its length named), the time; created
  exclusively, never overwritten) before it propagates. A record that another writer creates at the path while the
  fit runs is refused unless byte for byte this one, and the computed fit is then discarded without a failure record.
  The stage never deletes, moves or rewrites a fit record, a failure record, a started marker, a timing sidecar, an
  attempt receipt or a private partial (``.<name>.<pid>.<hex>.tmp``) left by an earlier attempt; its own temporary
  file is removed once linked, and on a failed link its bytes are lost, while the failure record keeps the identity
  and the error. A monitored value of +-inf in ``history`` is stored as null and read back as NaN (``history`` is not
  read downstream).
  Runtime evidence, kept outside the records (their bytes and identity do not depend on it): every attempt (one
  :class:`FitStore`) has a random identifier (:func:`new_attempt_id`). Before each fit it trains, the store creates
  the started marker ``nonlinear_fits/started/<fit>.<attempt>.json`` (:data:`FIT_STARTED_SCHEMA`: the attempt, the
  SHA-256 of the unit's and of the fit's identity, the UTC time); once the fit's record reads back, the timing sidecar
  ``nonlinear_fits/timing/<fit>.json`` (:data:`FIT_TIMING_SCHEMA`: the attempt, the record's SHA-256 and the
  ``time.perf_counter`` seconds of the fit and its record's write). Both are created exclusively and never
  overwritten, moved or deleted. Before any fit every marker and sidecar is verified (a regular file in the canonical
  encoding with exactly its fields, bound to its name, one of the unit's fits, the unit identity; a sidecar also the
  bytes of its fit's record and a started marker of the attempt it names); a malformed, foreign or duplicate one is
  refused with :class:`FitEvidenceRefused` and preserved, and so is a marker whose fit identity differs from the
  fit's, and a marker or sidecar that another writer creates at the store's path during the run. They never enter a
  fit's identity, its reuse decision or any output. Each fit of an attempt is ``fitted`` (trained in this attempt,
  never started before), ``restarted`` (trained in this attempt after an earlier attempt's started marker without a
  record: that partial time is lost, recorded as ``UNMEASURED`` and never estimated) or ``reused`` (its record
  existed: the seconds of its sidecar, attributed to the attempt that measured them, or ``UNMEASURED`` without a
  sidecar -- a power cut between the record and its sidecar -- never zero).
  RQ2 runtime (integrator ruling of 24 October 2026, option c): a resumed unit's final-call timer is not its total
  runtime -- a reused fit adds almost nothing to it and an earlier attempt's lost partial work nothing -- so the RQ2
  runtime of a unit with any reused or restarted fit, or whose evidence cannot establish that it is unresumed, is
  ``NE``, never a final-call time, a zero lost time, an outage time or a reconstructed subtotal. Attempt start
  (integrator review of 2873a1a, R9): after :meth:`FitStore.verify_existing` and before
  :func:`~cxr_audit.transition.nonlinear.compare_nonlinear` is entered -- so before the first timed ridge fit, the
  timed coordinate and scaling set-up and the first started marker -- :meth:`FitStore.begin` creates the attempt-start
  witness ``nonlinear_fits/attempt_starts/<attempt>.json`` exclusively; an attempt cut during its first ridge fit or
  set-up therefore leaves a witness, and every later attempt of the unit is ``NE`` (``EARLIER_ATTEMPT_STARTED``, its
  seconds ``UNMEASURED``), even when it reuses no network. Once every fit has completed and before any output is
  published, :meth:`FitStore.rq2_accounting` derives the accounting (:func:`_derive_rq2`) from every file already in
  the fit-record folder, read through the bounded evidence ingress (below), and the comparator receipt (``/7``)
  carries it as :data:`RQ2_KEY`: an immutable reference inventory -- per fit its record's SHA-256, its started
  markers by attempt with their SHA-256, its timing sidecar's SHA-256 or null, and its class; every attempt-start
  witness by attempt with its SHA-256 (``attempt_starts``); every other file of the folder (failure records,
  partials, earlier attempt receipts, other fits' evidence) by SHA-256 -- with the attempt, the unit identity's
  SHA-256, the coverage (below), the status (``MEASURED`` or ``NE``), every :data:`RQ2_REASONS` code that applies
  (``reason``: the first), the exact scope of a measured value (:data:`RQ2_SCOPE`) and diagnostic components
  (counts, cumulative lost starts and earlier attempt starts with ``UNMEASURED`` seconds, sidecar seconds per
  measuring attempt). The inventory names only files that exist before the receipt (no output hash, no cycle).
  Coverage (R8): the fits that must be bound are derived from the receipt's own values, never from the accounting's
  keys (:func:`_performed_fits`): every inner fit of an inner fold with a finite score or best epoch, one outer refit
  per seed whose refit epochs recompute from its best inner epochs at the recomputed selected point, and one
  full-train fit per seed of an ``OK`` mapper under the recomputed full-train selection; each bound record must carry
  that fit's key, an inner record the receipt's best epoch, a refit record the receipt's ``refit_sha256``. An inner
  fold whose every score and best epoch is NE cannot be told apart from a skipped one (no validation row, no
  observed usable cell) or one whose every fit failed, and the receipt's ``inner_fold_rows`` is never consulted (no
  check binds it to the inputs): such a fold is required once any of its fits is bound, and otherwise the coverage
  is ``unestablished`` (``FIT_COVERAGE_UNESTABLISHED``, ``NE``). A required fit not bound, or
  a bound fit not required, refuses the accounting at every consumer and makes the producing attempt withhold its
  runtime (no subset of a unit's fits yields a number); this is a checkable completeness obligation, not an
  authentication of a consistently forged run. ``MEASURED`` needs one attempt with
  its own start witness and no earlier one that trained every fit it passed through (each ``fitted``, with its own
  marker and sidecar), complete coverage and no other file in the folder; a cut after the comparator receipt and
  before the attempt receipt therefore loses nothing RQ2 needs. Bounded evidence ingress (R10;
  :func:`_evidence_files`): the run root is opened as given, every component of the folder's path below it and the
  folder's five evidence folders are opened without following a link and held by descriptor (``O_NOFOLLOW``,
  ``O_NONBLOCK``, ``O_DIRECTORY``, ``dir_fd``; a link in any of them is refused); a first pass lists them by metadata
  only and refuses (:class:`EvidenceIngressRefused`) any inadmissible name, folder or file type (a link, FIFO, socket
  or device is never opened), any file beyond its kind's byte limit and more entries or bytes in all than the
  folder's limits (:data:`MAX_EVIDENCE_ENTRIES`, :data:`MAX_EVIDENCE_BYTES`, :data:`MAX_RECORD_BYTES`,
  :data:`MAX_FAILURE_BYTES`, :data:`MAX_SMALL_BYTES`; engineering limits, derived beside them, never a scientific
  limit), before any body is read; a second pass reads only the admitted files, in sorted order, each from a held
  descriptor checked against its listing (device, inode, size) and refused if it changed, and refuses a JSON document
  nested deeper than :data:`MAX_EVIDENCE_DEPTH` (review round 2, MAJOR-1: a property of the bytes, so the recursive
  encoders of the derivation never meet one). The first refusal follows sorted name order, never the listing order.
  A refused entry is preserved; nothing is cleaned up. The identity checks assume a file's device and inode numbers
  are stable while it is held; that holds on the container's own file systems, and is an unqualified real-use
  prerequisite on a Docker Desktop host bind mount (an unstable number fails closed). The checks narrow but do not
  remove every race with a concurrent writer; no general race-free claim is made. Withholding (integrator review
  round 1, MINOR-1 and MINOR-2): before publication, a folder the ingress refuses or cannot read (an inadmissible
  entry such as a host-written ``desktop.ini``, a link, an oversized or too deeply nested file, a ``MemoryError``) or
  whose evidence, once this attempt's ledger, unit identity and start witness are established, does not cover every
  performed fit withholds only the runtime: the receipt carries the exact withheld accounting
  (:func:`_withheld_accounting`: ``NE``, ``RUNTIME_EVIDENCE_WITHHELD``, nothing bound, the reason kept in its
  diagnostic) and every non-runtime value publishes; the refused entry is kept. Off Linux (no held, no-follow
  descriptor reads: Windows) the ingress reads nothing, so every unit the stage publishes there carries that withheld
  accounting, which :func:`check_report`, the freeze closure and :func:`rq2_runtime` (``NE``) accept in its exact form
  on any host. Fail closed (review round 2, MAJOR-1 and MINOR-2): any other accounting must be re-read and re-derived,
  and a consumer that cannot do so (off Linux, an unreadable folder or run root, a ``MemoryError``, a
  ``RecursionError``) refuses it: :func:`check_report` and the freeze closure refuse the receipt and
  :func:`rq2_runtime` raises :class:`RuntimeAdmissionRefused`. The withheld form proves nothing about why the runtime
  was withheld: a receipt-only rewrite of any accounting into it is admitted as ``NE`` (a downgrade, never a number),
  and no change to the folder is detected for such a receipt, before or after the freeze (review round 2, MINOR-1;
  put to the integrator). Per fold and in the
  full-train block, :data:`DIAGNOSTIC` keeps the final call's seconds (the ridge fit and fit loop, the full-train
  fits) and ``runtime_seconds`` repeats them only when ``MEASURED``, else it is null. A recorded status, class or
  reason is never authority: for every accounting but the withheld form, :func:`check_report` (and through it the
  freeze closure, :func:`closure_items`) re-reads every bound file, refuses a removed or changed one, a file of the
  folder the inventory does not bind (only this
  attempt's own attempt receipt, naming this receipt's SHA-256, and at most one partial of it may follow it: a
  complete partial must name it too, a torn one must agree with its canonical opening -- the attempt number of its
  name and this attempt's identifier -- as far as its bytes go; the rest of a torn partial cannot be verified), and an
  accounting or runtime value that does not re-derive exactly. Operating rule: once the comparator receipt is
  published, ``nonlinear_fits/`` must stay intact until the freeze -- retiring a failure record or partial, moving
  the folder or adding any file to it (a host-written ``desktop.ini`` included) makes :func:`check_report` and the
  freeze refuse the unit, unless its receipt carries the withheld form, which binds and checks nothing in the folder;
  before publication such a file withholds the unit's runtime (above), and a published unit
  is final, so its runtime stays ``NE``. Any start witness, also one left by an attempt refused before its first
  timer (an invalid setting, a reuse or identity refusal), makes every later attempt of the unit ``NE``
  (``EARLIER_ATTEMPT_STARTED``; earlier witnesses' unit identities are not compared). Recovery, qualified: restoring
  the verified original bytes may repair a missing-evidence
  refusal; deliberately retiring the comparator receipt (an operator decision recorded outside this stage) and
  rerunning the stage reuses every fit only if every required completed record, its identity and its runtime evidence
  remain valid -- a missing record is refitted only when no timing sidecar of it remains (an orphan sidecar is
  refused, :class:`FitEvidenceRefused`), a corrupt or foreign one is refused (:class:`FitRecordRefused`), and the
  rerun's receipt is ``NE`` either way. No general retire, rerun or refit operation is provided by this stage, and no
  timing replay may replace an ``NE`` value. Retiring failure records or partials is admissible only before
  publication. :func:`rq2_runtime` is the one boundary through which RQ2 reads a runtime: it
  returns the status, the value (null when ``NE``) and the reason, and refuses with :class:`RuntimeAdmissionRefused`
  (:class:`LegacyRuntimeRefused` for a ``/5`` or ``/6`` receipt, whose bytes are kept, never migrated) whenever the
  receipt cannot be read or the accounting is missing, malformed, changed, incomplete or unbound, or cannot be
  checked in this process (off Linux, a ``MemoryError`` or ``RecursionError``, an unreadable folder). A ``/5`` or ``/6``
  receipt still passes :func:`check_report` and the closure for its other values. A report built without a store
  (``build_report`` without ``runtime``; no stage path, since the
  stage always runs one) is ``NE`` (``FIT_EVIDENCE_UNAVAILABLE``) and records no wall-clock value: nothing in it can
  show that an earlier process did not lose fit-loop work. Even a ``MEASURED`` value includes the store's identity
  hashing, record encoding, fsyncs and read-back; that overhead relative to a run without the store has not been
  measured. Error, parameter-count and H4 values are unaffected by an ``NE`` runtime.
  Only after the three outputs are published (:func:`publish`: created, or byte-identical ones already there) does the
  attempt write its receipt ``nonlinear_fits/attempts/attempt-<n>.json`` (:data:`FIT_ATTEMPT_SCHEMA`, the first free
  ``n``, created exclusively): the attempt identifier; every fit this attempt passed through the store (its ledger)
  with its record's SHA-256, class, seconds, measuring attempt and the earlier attempts that started it; the
  ``runtime`` block (the seconds of the fits fitted and restarted in this attempt, the reused fits' sidecar seconds per
  measuring attempt and their unmeasured count, the restarted count with cumulative lost starts (including those
  of later-reused fits), this attempt's own wall
  clock from the store's creation, and ``rq2_runtime``); the partials and failure records found; and the SHA-256 of
  the three outputs with whether this attempt created each. An attempt that ends in a refusal (:class:`ReceiptDiffers`
  included), an exception or a power cut writes no attempt receipt; its records, markers, sidecars and failure records
  are its evidence. The attempt receipt is extra evidence, never the carrier: its schema stays ``/1``, so its
  ``rq2_runtime`` keeps the labels :data:`RESUMED_RUNTIME_PENDING_RULING` (any reused or restarted fit) and
  :data:`UNRESUMED_RUNTIME` written before the ruling, which no reader consults; the comparator receipt's
  accounting decides.
  Not covered: the generator is NumPy's (no torch RNG is involved); its state at the end of a fit is not recorded. A
  reused fit's values cannot be re-verified without refitting, and an edit that also recomputes every enclosing hash
  is not detected (no external anchor exists before the attempt receipt). The runtime BLAS CPU kernel and the image
  digest are not recorded. Not identified: a shared library outside the NumPy and SciPy package directories and their
  ``.libs`` folders (the Python interpreter's, the operating system's and its C runtime's); a NumPy or SciPy module
  first loaded after the identity is computed, or a library file changed in the running process after that; the
  bytecode cache Python may run instead of a source file (checked by Python's own timestamp rule, not hashed); a
  library other than NumPy and SciPy (only through the checkout's ``uv.lock``, which does not identify what is
  installed); a change made in the running process (a patched function). The freeze closure binds the fit-record
  folder only through the comparator receipt's accounting (by SHA-256, checked by :func:`check_report`), not as items
  of its own. Runtime accounting limits: an attempt cut before its start witness is linked did no timed work (a cut
  during the witness's own write leaves its partial, which makes a later attempt ``NE``); the witness covers a
  process interruption logically, and that its bytes survive a power cut is not established beyond the syncs
  ``create_exclusive`` issues (no physical or Windows directory-flush durability is claimed); an edit that rewrites
  the evidence and the receipt consistently (markers, sidecars, witnesses, the receipt's values and inventory
  together) is not detected, as above; the comparator receipt itself is read whole, outside the evidence ingress
  bounds. The environment identity keeps its limits
  (below). Storage, an estimate from the real configuration (rank at its cap of 128, which bounds it; the registry's
  72 transition targets; hidden 128 and 64): a record holds ``128 x 128 + 128 + 128 x 64 + 64 + 64 x 72 + 72 = 29,448``
  Float64 values, about 0.31 MB in base64, plus at most about 0.03 MB of identity and history (``max_epochs`` 1,000)
  and about 0.03 MB of library file hashes (257 files in the review environment); a real unit has 430 fits (400
  inner, 25 refits, 5 full-train refits), about 0.16 GB with its markers and sidecars (under 1 kB each), and the four
  units about 0.65 GB.
* Recovery when the bytes change between an interrupted run and its rerun (the code, the settings, an input or the
  numerical environment changed, so a fit record's identity, or the mapper receipt's ``code_sha256``, settings, input
  hashes or ``environment``, differ): the rerun refuses with :class:`FitRecordRefused` or :class:`ReceiptDiffers` and
  the unit stays unfinished. The files already written are preserved and the refusal names them; the stage never
  deletes, moves or rewrites them. Whether to retire them and run a new attempt is a deliberate operator decision,
  recorded outside this stage, and never automatic; it applies to an unpublished unit only (a published unit's
  fit-record folder must stay intact: durable per-fit resume, above).
* The per-feature train out-of-fold entries (``per_feature_train_oof``) follow the estimate shape of
  :mod:`cxr_audit.eval.results_record` but are descriptive only: ``.train`` ids, partition ``train``, exposure
  ``descriptive``, ``family`` null, no candidate family and never a p-value (PI decision Q17: F2 is tested on the
  internal test set; integrator review of a332837). :func:`check_report` enforces it.
* F2 on test (:func:`f2_test_stage`): after the scope it refuses with :class:`SealedPartition` unless the test gate is
  open (``provenance.gating.require_partition_access``: ``FROZEN.json`` and its predecessors), and a real run then
  holds at ``PENDING_F2_DEFINITION`` and ``PENDING_D_F12`` (:class:`F2DefinitionPending`), all before any test row
  is read. Both holds are technical: the statistic is the reviewed §13.1 patient-cluster percentile bootstrap and
  §13.3 two-sided p-value of the paired difference, as the integrator's handoff of row A7-SCI-20261023-F2SEEDS assigns
  them (the direction nonlinear minus ridge is a Stream 3 reading), and the holds stay until this implementation is
  reviewed and F1's eligibility source (decision D-F12) exists. F2 uses exactly F1's test rows and
  eligibility: the rows are those of the ``FROZEN_RULES``-bound full-train reconstruction of the internal test set
  (``Layout.reconstructed(cell, 17, "test")``, the frame S17 reads for F1); the full-train encoder's test latent table
  must hold exactly those sample ids (a re-extracted table with other ids is refused), its rows are aligned to the
  frame's order, and the ridge scores recomputed from ``T`` must equal the frozen B-hat exactly; the selected targets
  are the cell's eligible targets from the ``FROZEN_RULES``-bound S13 gate reports read by
  :func:`cxr_audit.eval.expected_scope._eligibility`, the function the expected scope uses for F1 and F2, under the
  D-F12 source (a synthetic run passes it as ``eligibility_source``). Every selected target gets one estimate, a typed
  ``NE`` when it cannot be estimated. A synthetic run verifies the comparator receipt and the mapper against
  ``FROZEN.json`` and ``T``, the frame and the gate reports against ``FROZEN_RULES.json``, checks the mapper
  (:func:`check_mapper`), refuses with :class:`EnvironmentDrift` unless its numerical environment equals the one the
  mapper receipt records (below), hashes every other file it reads (the test latent table with its companions, test B
  and its manifest, the allocations and their manifest) before reading and again before writing, rechecks every
  frozen file before writing, and writes
  ``metrics/test/nonlinear_f2.<cell>.s<seed>.json``: one ``results_record`` estimate per selected target (id
  ``per_feature.ridge_vs_nonlinear.<cell>.s<seed>.all.test.<target>``, family F2, partition test, exposure secondary,
  p-value status PROPOSED, the two holds named) with the patient-weighted mean errors of the mean baseline, ridge and
  the mapper beside it. :func:`f2_test_stage` is not wired into the CLI or the stage graph yet: the record's stage
  ``S17`` names its planned place, and its ``wiring`` field says it is unwired; wiring is a later reviewed change.
* Freeze closure (:func:`closure_items`, bound by ``FROZEN.json`` before test opens; ``stageio.freeze``): per planned
  unit the comparator receipt (:func:`check_report`), the mapper artifact (its SHA-256 equal to its receipt's) and the
  mapper receipt (:func:`check_mapper`); a comparator file of any unit outside the plan is refused. A /7 comparator
  receipt binds only with an admissible runtime accounting (durable per-fit resume, above). A real run plans
  the four PI units; a synthetic run plans the PI units its ``SYNTHETIC_RUN.json`` lists under
  :data:`SYNTHETIC_UNITS_KEY` (none when absent; ``build_synthetic_run`` lists none, so the synthetic end-to-end
  freeze binds no comparator file).
* Scientific binding (integrator finding R5, review of 3213f74): :func:`check_report` and :func:`check_mapper` verify
  the recorded ordered targets and kinds against the authority they were fitted on -- the registry's transition
  targets (:func:`target_authority`), the targets of the bound S12 receipt and the kinds of the bound full-train
  ``T`` -- and :func:`check_mapper` also the artifact's target transforms against the registry, its complete target
  scaling (kinds, transforms, ``mu``, ``s`` and constant flags;
  :func:`~cxr_audit.transition.nonlinear.scaling_differences`, exact) and coordinates against ``T``, and every
  duplicated tag against the validated receipt (``bool_error``, ``seed_combination``, ``architecture`` and
  ``n_train_rows`` of the artifact; the comparator receipt's settings and its ``full_train_mapper`` status, reason,
  selection, refit epochs and fit count). A chain whose enclosing hashes were recomputed after such an edit is
  therefore refused; the recorded values are compared, never normalised or repaired.
* Environment (integrator review of 3213f74, K43 reading 2): the mapper receipt records
  :func:`environment_identity` (Python, NumPy, the BLAS and LAPACK builds, the machine and the BLAS/OpenMP thread
  settings ``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS``, which ``configs/runtime.env`` pins
  for real runs). F2 refuses a drift with :class:`EnvironmentDrift`, which names each differing key with its recorded
  and current value, before any test row is parsed; only a successful F2 records the identity, in its record. No
  tolerance is added to any exact equality. Open: the runtime BLAS CPU kernel and the image digest are not recorded,
  S12's own receipt records no environment, and no reviewed environment identity is defined to require.
* ``runtime_seconds`` and :data:`DIAGNOSTIC` (RQ2 co-outcome) are wall-clock time and not reproducible byte for byte.
  ``runtime_seconds`` is null unless the unit's accounting is ``MEASURED``; RQ2 reads runtime only through
  :func:`rq2_runtime` (durable per-fit resume, above).
"""

from __future__ import annotations

import base64
import functools
import itertools
import json
import math
import os
import platform
import re
import secrets
import stat
import sys
import time
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from cxr_audit.eval.bootstrap import CONFIDENCE, REPLICATES, SEED
from cxr_audit.eval.expected_scope import ELIGIBILITY_SOURCES, PENDING_D_F12
from cxr_audit.extract.latents import logits_path
from cxr_audit.provenance.hashing import (
    canonical_json,
    hash_ids,
    is_sha256,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
)
from cxr_audit.stageio.common import (
    DATASET,
    context,
    load_transition,
    read_frame,
    require,
    transition_targets,
)
from cxr_audit.stageio.contract import (
    ContractError,
    load_registry,
    read_allocations,
    read_b_table,
    read_manifest,
)
from cxr_audit.stageio.layout import FOLDS, Layout, jsonable, read_json
from cxr_audit.transition.nonlinear import (
    F2_ESTIMAND,
    FULL_TRAIN_BLOCK,
    FULL_TRAIN_RULE,
    HOLD,
    PER_TARGET_KEYS,
    RIDGE_HOLD,
    SETTINGS_KEYS,
    SETTINGS_OVERLAY,
    SETTINGS_SECTION,
    Comparison,
    F2Test,
    FullTrainMapper,
    NonlinearConfig,
    NonlinearSettings,
    OutOfComparatorScope,
    RidgeComparatorPending,
    SettingsPending,
    TrainedNet,
    _refit_epochs,
    cap_hits,
    compare_nonlinear,
    coordinates_sha256,
    ensemble_summary,
    evaluate_criterion,
    evaluate_f2_test,
    fit_full_train_mapper,
    fit_key,
    full_train_selection,
    load_config,
    params_sha256,
    scaling_differences,
    select_grid_point,
    settings_from_mapping,
)
from cxr_audit.transition.nonlinear import require_unit as require_scope_unit
from cxr_audit.transition.preprocess import Coordinates
from cxr_audit.transition.ridge import TargetScaling

NAME = "nonlinear_comparator.json"
SCHEMA = "cxr_audit.nonlinear_comparator/7"     # /7: rq2_runtime with performed-fit coverage and attempt-start witness
LEGACY_RUNTIME_SCHEMA = "cxr_audit.nonlinear_comparator/6"    # still checked; its accounting is never admitted
LEGACY_SCHEMA = "cxr_audit.nonlinear_comparator/5"            # still checked; its runtime is never admitted
COMPONENT = "nonlinear_comparator"
MAPPER_NAME = "nonlinear_mapper_full.json"
MAPPER_RECEIPT_NAME = "nonlinear_mapper_full.receipt.json"
MAPPER_SCHEMA = "cxr_audit.nonlinear_full_train_mapper/1"
MAPPER_RECEIPT_SCHEMA = "cxr_audit.nonlinear_full_train_mapper_receipt/2"     # /2: the recorded environment
MAPPER_COMPONENT = "nonlinear_full_train_mapper"
COMPARATOR_FILES = (NAME, MAPPER_NAME, MAPPER_RECEIPT_NAME)
F2_SCHEMA = "cxr_audit.nonlinear_f2_test/2"                                   # /2: the recorded environment
F2_COMPONENT = "nonlinear_f2_test"
TRAIN_OOF = "per_feature_train_oof"
DECISION = "PI decisions Q17 and Q18, coordination record 20261023-1343"
CODE_FILES = ("src/cxr_audit/transition/nonlinear.py", "src/cxr_audit/stageio/nonlinear.py")
SYNTHETIC_UNITS_KEY = "nonlinear_comparator_units"
CONFIG_SOURCE = f"{SETTINGS_OVERLAY} {SETTINGS_SECTION}"
SYNTHETIC_SOURCE = "synthetic nonlinear_settings"
AMENDMENT = "K43"
AMENDMENT_WAIT = (f"a real run waits for the dated {AMENDMENT} row in protocol/amendments.md (PI decision record "
                  "20261023-1243, section 2) and the reviewed code that lifts this hold")
RECEIPT = "transition_fit.json"
LATENT_FITS = ("full", *(f"fold{k}" for k in FOLDS))     # as stageio.fitting.FITS
F2_HOLD = "PENDING_F2_DEFINITION"
F2_HOLDS = (F2_HOLD, PENDING_D_F12)
F2_OPEN = (("statistic (technical hold): the reviewed §13.1 patient-cluster percentile bootstrap and §13.3 two-sided "
            "bootstrap p-value of the paired difference, as the integrator's A7-SCI-20261023-F2SEEDS handoff assigns "
            "them (the direction nonlinear minus ridge is a Stream 3 reading); PENDING_F2_DEFINITION stays until this "
            "implementation is reviewed"),
           "membership: F1's eligible targets on F1's test rows; F1's eligibility source awaits decision D-F12")
F2_WIRING = ("not wired: f2_test_stage is not yet in the CLI or the stage graph; S17 is its planned place and wiring "
             "is a later reviewed change")
UNITS = {"absolute": "original_units_absolute_error",
         "brier": "original_units_absolute_error_continuous_brier_bool"}
MAPPER_KEYS = ("schema", "stage", "component", "cell", "seed", "status", "reason", "decision", "rule", "targets",
               "kinds", "fitted", "architecture", "settings_sha256", "seed_combination", "bool_error", "selected",
               "seeds", "refit_epochs", "networks", "coordinates", "scaling", "train_mean", "n_train_rows")
MAPPER_RECEIPT_KEYS = ("schema", "stage", "component", "cell", "seed", "synthetic", "decision", "spec", "fitted_on",
                       "selected_on", "evaluated_on", "status", "reason", "artifact", "settings", "settings_sha256",
                       "settings_source", "settings_overlay", "config_sha256", "rule", "unit", "inputs",
                       "code_sha256", "n_train_rows", "train_rows_sha256", "selection", "networks_sha256",
                       "n_extra_fits", "environment")
ARRAY_KEYS = ("base64", "dtype", "sha256", "shape")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")     # pinned by configs/runtime.env
ENVIRONMENT_KEYS = ("python", "numpy", "blas", "lapack", "machine", *THREAD_VARIABLES)
TRANSITION_ERRORS = (ContractError, EOFError, KeyError, OSError, ValueError, zipfile.BadZipFile)   # a malformed .npz
# durable per-fit resume (integrator review of 3213f74, K43 reading 6; module docstring)
FITS_DIR = "nonlinear_fits"
FAILURES_DIR = "failures"
ATTEMPTS_DIR = "attempts"
STARTED_DIR = "started"                                     # started markers: <fit>.<attempt>.json
TIMING_DIR = "timing"                                       # timing sidecars: <fit>.json
ATTEMPT_STARTS_DIR = "attempt_starts"                       # attempt-start witnesses: <attempt>.json
EVIDENCE_DIRS = (FAILURES_DIR, ATTEMPTS_DIR, STARTED_DIR, TIMING_DIR, ATTEMPT_STARTS_DIR)
FIT_SCHEMA = "cxr_audit.nonlinear_fit_record/1"
FIT_COMPONENT = "nonlinear_fit"
FIT_FAILURE_SCHEMA = "cxr_audit.nonlinear_fit_failure/1"
FIT_FAILURE_COMPONENT = "nonlinear_fit_failure"
FIT_ATTEMPT_SCHEMA = "cxr_audit.nonlinear_fit_attempt/1"
FIT_ATTEMPT_COMPONENT = "nonlinear_fit_attempt"
FIT_STARTED_SCHEMA = "cxr_audit.nonlinear_fit_started/1"
FIT_STARTED_COMPONENT = "nonlinear_fit_started"
FIT_TIMING_SCHEMA = "cxr_audit.nonlinear_fit_timing/1"
FIT_TIMING_COMPONENT = "nonlinear_fit_timing"
FIT_ATTEMPT_START_SCHEMA = "cxr_audit.nonlinear_attempt_start/1"
FIT_ATTEMPT_START_COMPONENT = "nonlinear_attempt_start"
FIT_ATTEMPT_START_KEYS = ("schema", "stage", "component", "attempt", "unit_identity_sha256", "started_utc")
FIT_RECORD_KEYS = ("schema", "stage", "component", "fit_id", "identity", "outputs", "outputs_sha256")
UNIT_IDENTITY_KEYS = ("unit", "synthetic", "settings", "settings_sha256", "config_sha256", "fit_config",
                      "settings_overlay", "code_sha256", "code_closure", "libraries", "library_files", "lock_sha256",
                      "inputs", "targets", "kinds", "transforms", "environment")
FIT_IDENTITY_KEYS = ("fit", "rng", "arrays", *UNIT_IDENTITY_KEYS)
FIT_OUTPUT_KEYS = ("epochs_run", "best_epoch", "best_value", "history", "failed", "params", "state_sha256")
FIT_STARTED_KEYS = ("schema", "stage", "component", "fit_id", "attempt", "unit_identity_sha256", "fit_identity_sha256",
                    "started_utc")
FIT_TIMING_KEYS = ("schema", "stage", "component", "fit_id", "attempt", "unit_identity_sha256", "record_sha256",
                   "seconds", "clock")
FIT_CLASSES = ("fitted", "restarted", "reused")             # a fit's class in one attempt (module docstring)
FIT_CLOCK = "time.perf_counter seconds of the fit and its record's write, in the attempt that ran it"
UNMEASURED = "UNMEASURED"                                   # lost or unrecorded time: never estimated, never zero
# the attempt receipt's (/1, unchanged) rq2_runtime labels: extra evidence only, never read for RQ2 (module docstring)
RESUMED_RUNTIME_PENDING_RULING = "RESUMED_RUNTIME_PENDING_RULING"
UNRESUMED_RUNTIME = "COMPARATOR_RECEIPT_RUNTIME_SECONDS"    # fit-loop wall clock includes the store's overhead
RUNTIME_NOTE = ("the comparator receipt's diagnostic_final_call_seconds (per fold and of the full-train mapper) times "
                "only the final attempt's fit loops, store writes included: a reused fit adds almost nothing there and "
                "an earlier attempt's lost partial nothing, so for a resumed unit (any reused or restarted fit) it is "
                "not the unit's RQ2 runtime, which is NE (integrator ruling of 24 October 2026, option c): the "
                "comparator receipt's rq2_runtime accounting carries that status, read only through rq2_runtime(); "
                "this receipt's rq2_runtime label keeps its /1 vocabulary and is never read for RQ2; "
                "fitted and restarted seconds are measured in this attempt, a reused fit's seconds come from its "
                "timing sidecar and stay attributed to the attempt that measured them, a reused fit without a sidecar "
                "is UNMEASURED (never zero); cumulative lost starts include earlier failed attempts of "
                "later-reused fits, "
                "and their lost partial time is UNMEASURED, never estimated")
# the RQ2 runtime accounting of a /7 comparator receipt (module docstring; integrator ruling of 24 October 2026)
RQ2_KEY = "rq2_runtime"
RQ2_MEASURED, RQ2_NE = "MEASURED", "NE"
RQ2_REASONS = {     # every NE reason, in the order recorded; the first one present is the receipt's ``reason``
    "FIT_EVIDENCE_UNAVAILABLE": "no fit-store evidence binds this receipt (no attempt, no fit)",
    "RESUMED_FIT_RESTARTED": "a fit was trained again after an earlier attempt started it (lost partial time)",
    "RESUMED_FIT_REUSED": "a fit was reused from an earlier attempt's record",
    "TIMING_SIDECAR_ABSENT": "a reused fit has no timing sidecar (its seconds are UNMEASURED)",
    "EARLIER_ATTEMPT_EVIDENCE": "the fit-record folder holds evidence of an earlier attempt beyond the fits bound "
                                "(a failure record, a partial, an attempt receipt or another fit's marker or record)",
    "EARLIER_ATTEMPT_STARTED": "an earlier attempt's start witness exists: that attempt began timed ridge or network "
                               "work this attempt's value does not include (its seconds are UNMEASURED)",
    "ATTEMPT_START_UNWITNESSED": "no start witness of this attempt binds the accounting, so a lost earlier start "
                                 "before its first timed work cannot be excluded",
    "FIT_COVERAGE_UNESTABLISHED": "the receipt cannot establish whether an inner fold's fits were performed (every "
                                  "score and best epoch of it is NE and no record of it is bound), so complete fit "
                                  "coverage cannot be shown",
    "RUNTIME_EVIDENCE_WITHHELD": "the producing attempt could not read its fit-record evidence within the bounded "
                                 "ingress, or could not establish complete coverage from it: the runtime is withheld "
                                 "and nothing in the folder is bound (the non-runtime results still publish)"}
RQ2_WITHHELD = "RUNTIME_EVIDENCE_WITHHELD"
RQ2_KEYS = ("status", "reason", "reasons", "scope", "attempt", "fits_dir", "unit_identity_sha256", "fits", "other",
            "attempt_starts", "coverage", "diagnostic")
RQ2_FIT_KEYS = ("class", "record_sha256", "started", "timing_sha256")
RQ2_COVERAGE_KEYS = ("expected", "bound", "unestablished")
RQ2_SCOPE = ("a MEASURED value is the time.perf_counter wall clock of this one uninterrupted attempt: per outer fold "
             "the ridge fit and the network fit loop, and the full-train mapper's fits, the fit store's identity "
             "hashing, record encoding, fsyncs and read-back included; every fit the receipt establishes as performed "
             "is bound and this attempt's start witness precedes its first timed work; not overhead-free and not "
             "hardware-universal; an NE unit has no RQ2 runtime value")
# the bounded evidence ingress of the runtime accounting (module docstring; integrator review of 2873a1a, R10):
# engineering limits on what is read from nonlinear_fits/, never a scientific sample or fit limit; exceeding one
# refuses the runtime (typed), it never changes a fit. Derivation from the real configuration's storage estimate
# (module docstring: rank cap 128, 72 targets, hidden 128 and 64, max_epochs 1,000, 430 fits per unit):
# * a fit record holds 29,448 Float64 values (235,584 bytes, 314,112 in base64) plus at most about 0.06 MB of history
#   and identity (257 library file hashes in the review environment): about 0.37 MB; 4 MiB is about 11 times that, and
#   an attempt receipt (430 ledger entries of about 0.35 kB plus the identity, about 0.2 MB) about 19 times;
# * a started marker, timing sidecar or attempt-start witness is under 1 kB: 64 KiB is 64 times that;
# * a failure record holds the identity (about 0.06 MB) and the error's message, stored truncated to
#   MAX_FAILURE_MESSAGE_CHARS characters (at most 12 bytes each once JSON-escaped: about 0.2 MB): 1 MiB, so the stage
#   never writes a failure record its own ingress refuses (integrator review round 1, LOW-3);
# * an uninterrupted unit has 3 x 430 = 1,290 entries (record, marker, sidecar per fit) plus its witness; each
#   interrupted attempt adds one witness and at most one marker, failure record and partial per restarted fit:
#   16,384 entries is about 12 times the uninterrupted count;
# * the retained bodies of an uninterrupted unit are about 0.16 GB: 1 GiB is about 6 times that and stays below the
#   reviewed runner's 4 GiB container memory limit.
MAX_EVIDENCE_ENTRIES = 16_384                               # entries below nonlinear_fits/, folders included
MAX_EVIDENCE_BYTES = 1 << 30                                # all admitted bodies together
MAX_RECORD_BYTES = 4 << 20                                  # a fit record or attempt receipt (or its partial)
MAX_FAILURE_BYTES = 1 << 20                                 # a failure record (or its partial)
MAX_SMALL_BYTES = 64 << 10                                  # a started marker, timing sidecar or witness (or partial)
MAX_FAILURE_MESSAGE_CHARS = 16_384                          # a failure record's stored error message, truncated
# every evidence document the stage writes nests at most about 8 containers deep (a record's identity, settings and
# generator state; an attempt receipt's ledger), and the recursive encoders the derivation applies (canonical JSON,
# receipt bytes) stop near 1,000 Python frames: 64 levels is 8 times the deepest real document and far below that
# (review round 2, MAJOR-1: a deeper document is inadmissible evidence, never an environmental fault)
MAX_EVIDENCE_DEPTH = 64
_FIT_ID = r"(?:inner-k[0-9]+-q[0-9]+-g[0-9]+|refit-k[0-9]+|full)-s-?[0-9]+"
_EVIDENCE_NAMES = {     # each admissible folder ("": nonlinear_fits/ itself) and the final names it may hold
    "": re.compile(rf"{_FIT_ID}\.json"),
    STARTED_DIR: re.compile(rf"{_FIT_ID}\.[0-9a-f]{{16}}\.json"),
    TIMING_DIR: re.compile(rf"{_FIT_ID}\.json"),
    ATTEMPT_STARTS_DIR: re.compile(r"[0-9a-f]{16}\.json"),
    FAILURES_DIR: re.compile(rf"{_FIT_ID}\.failure-[1-9][0-9]*\.json"),
    ATTEMPTS_DIR: re.compile(r"attempt-[1-9][0-9]*\.json")}
_PARTIAL = re.compile(r"\.(.+)\.[0-9]+\.[0-9a-f]+\.tmp")    # create_exclusive's private partial of a final name
DIAGNOSTIC = "diagnostic_final_call_seconds"                # this call's timer: never the ordinary RQ2 runtime
_EVIDENCE_PATH = re.compile(r"[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*")
_ATTEMPT_RECEIPT = re.compile(rf"{ATTEMPTS_DIR}/attempt-[1-9][0-9]*\.json")
# a partial create_exclusive leaves behind (.<name>.<pid>.<hex>.tmp) of an attempt receipt
_ATTEMPT_PARTIAL = re.compile(rf"{ATTEMPTS_DIR}/\.attempt-[1-9][0-9]*\.json\.[0-9]+\.[0-9a-f]+\.tmp")
_ATTEMPT_ID = re.compile(r"[0-9a-f]{16}")
FIT_LIFECYCLE = ("a fit interrupted before its record exists leaves no record and restarts from scratch with the same "
                 "seed; a completed record is reused only when its whole identity equals the run's exactly and its "
                 "bytes verify, and is otherwise refused and preserved; this stage never deletes, moves or rewrites a "
                 "fit record, a failure record, a started marker, a timing sidecar, an attempt receipt or a partial "
                 "left by an earlier attempt; its own temporary file is removed once linked, and on a failed link its "
                 "bytes are lost, while the failure record keeps the identity and the error")
# the cxr_audit source files of the fit's import closure (the stage, the store and the maths; package-relative): every
# module of FIT_CODE_PACKAGES and FIT_CODE_FILES, which a test keeps equal to or above what a fresh process loads;
# NumPy and SciPy are hashed by library_files
FIT_CODE_PACKAGES = ("transition",)
FIT_CODE_FILES = ("__init__.py", "_stub.py", "config.py", "cloud/__init__.py", "cloud/budget.py",
                  "cloud/wave_journal.py", "eval/__init__.py", "eval/bootstrap.py", "eval/expected_scope.py",
                  "eval/results_record.py", "extract/__init__.py", "extract/latents.py", "provenance/__init__.py",
                  "provenance/alignment.py", "provenance/gating.py", "provenance/hashing.py",
                  "provenance/sealing.py", "provenance/status.py", "semantics/__init__.py", "semantics/geometry.py",
                  "stageio/__init__.py", "stageio/common.py", "stageio/contract.py", "stageio/layout.py",
                  "stageio/nonlinear.py")
FIT_LIBRARIES = ("numpy", "scipy")                          # the libraries whose code runs inside a fit
FIT_CONFIG_FIELDS = ("hidden", "activation", "dropout", "loss", "learning_rates", "weight_decays",
                     "seeds_per_outer_fold", "early_stopping", "n_outer", "n_inner", "selection_metric")


class PendingNonlinearSettings(ContractError):
    """``PENDING_NONLINEAR_SETTINGS``: the run cannot start until every training setting is fixed."""

    def __init__(self, missing, message: str):
        self.missing = tuple(missing)
        super().__init__(message)


class AmendmentPending(PendingNonlinearSettings):
    """``PENDING_NONLINEAR_SETTINGS`` of a real run whose overlay settings are complete: they are the PI's decision,
    but they bind a real run only after the dated K43 amendment row and the reviewed code that lifts this hold."""

    def __init__(self):
        super().__init__((), f"{HOLD} (amendment {AMENDMENT} pending): the settings of {CONFIG_SOURCE} are the PI's "
                             f"decision of 23 October 2026, but {AMENDMENT_WAIT}")


class PendingRidgeComparator(ContractError):
    """``PENDING_RIDGE_COMPARATOR_DECISION``: only the cross-fitted ``T_k`` comparator is implemented."""


class OutOfScope(ContractError):
    """PI decision Q18: this cell and seed have no comparator, full-train mapper or F2; refused before any input is
    read."""


class SealedPartition(ContractError):
    """The internal test set is sealed: ``FROZEN.json`` and its predecessors are not all in place and valid."""


class F2DefinitionPending(ContractError):
    """``PENDING_F2_DEFINITION`` and ``PENDING_D_F12``: a real F2 evaluation waits until the integrator lifts both."""

    def __init__(self):
        self.holds = F2_HOLDS
        super().__init__(f"{F2_HOLD} and {PENDING_D_F12}: a real F2 test evaluation is held ({'; '.join(F2_OPEN)}) "
                         "until the integrator lifts both holds; no test row was read")


class InputsChanged(ContractError):
    """An input file changed while the stage read it or before its receipt was written; nothing is written."""

    def __init__(self, keys, message: str):
        self.keys = tuple(keys)
        super().__init__(message)


class EnvironmentDrift(ContractError):
    """F2 runs in another numerical environment than the one the frozen mapper receipt records; refused before any
    test row is parsed (exact equality, no tolerance; integrator review of 3213f74, K43 reading 2)."""

    def __init__(self, keys, message: str):
        self.keys = tuple(keys)
        super().__init__(message)


class ReceiptDiffers(ContractError):
    """A different receipt already exists at the comparator path; it is preserved, never replaced."""


class ReceiptExists(ContractError):
    """The unit is already published: its receipt exists, so nothing is read or recomputed (a published unit is
    final)."""


class FitRecordRefused(ContractError):
    """An entry of the unit's fit-record folder that may not be reused: its bytes do not verify, it is not one of this
    unit's fits, or its identity differs from the current run's (integrator review of 3213f74, K43 reading 6). It is
    preserved untouched, never refitted over and never silently reused; ``reasons`` names what differs."""

    def __init__(self, name: str, reasons: Sequence[str]):
        self.name, self.reasons = name, tuple(reasons)
        super().__init__(f"{FITS_DIR}/{name} is refused ({'; '.join(self.reasons)}): it is preserved untouched, never "
                         "refitted over or silently reused (retiring it for a new attempt is a deliberate operator "
                         "decision, never automatic)")


class FitEvidenceRefused(FitRecordRefused):
    """A started marker or timing sidecar of the unit's fit-record folder that is malformed, foreign (another unit,
    fit identity, record or attempt) or a duplicate (module docstring, runtime evidence). It is preserved untouched and
    never overwritten; runtime evidence never enters a fit's identity, its reuse or any output. ``reasons`` names what
    is wrong."""

    def __init__(self, name: str, reasons: Sequence[str]):
        self.name, self.reasons = name, tuple(reasons)
        ContractError.__init__(self, f"{FITS_DIR}/{name} is refused ({'; '.join(self.reasons)}): runtime evidence is "
                                     "preserved untouched and never overwritten (retiring it is a deliberate operator "
                                     "decision, never automatic)")


class RuntimeAdmissionRefused(ContractError):
    """:func:`rq2_runtime` admits no RQ2 runtime from this comparator receipt: its accounting (:data:`RQ2_KEY`) is
    missing, malformed, changed or unbound -- a bound evidence file removed or changed, an unbound file in the
    fit-record folder, or a recorded status, reason, class or diagnostic that does not re-derive from the bound
    evidence. Neither a number nor ``NE`` is returned; ``reasons`` names what is wrong."""

    def __init__(self, name: str, reasons: Sequence[str]):
        self.name, self.reasons = name, tuple(reasons)
        super().__init__(f"{name}: no RQ2 runtime is admitted ({'; '.join(self.reasons)}); no numeric runtime is read "
                         "from this receipt")


class LegacyRuntimeRefused(RuntimeAdmissionRefused):
    """A :data:`LEGACY_SCHEMA` (/5) comparator receipt carries no runtime accounting, so whether its unit was resumed
    cannot be established: its runtime is never admitted. Its bytes are kept, never rewritten or migrated, and its other
    values still pass :func:`check_report` and the freeze closure. A :data:`LEGACY_RUNTIME_SCHEMA` (/6) receipt is
    refused the same way: its accounting predates the performed-fit coverage and the attempt-start witness."""


class EvidenceIngressRefused(ContractError):
    """An entry below the unit's fit-record folder that the bounded evidence ingress (:func:`_evidence_files`) does not
    read: an inadmissible name, folder or file type (a link, FIFO, socket or device is never opened or followed), a
    size beyond its kind's limit, more entries or bytes than the folder's limits, an entry that changed between its
    listing and its read, a JSON document nested deeper than :data:`MAX_EVIDENCE_DEPTH`, a platform without held,
    no-follow, non-blocking descriptor reads, or a ``MemoryError``. Nothing of a refused entry beyond its metadata (and,
    for a too deeply nested one, its bytes) is read or retained; it is preserved untouched. ``name`` is its
    folder-relative path (empty: the folder; with ``parent``, a run-root-relative path above the folder), ``reasons``
    why. The producer withholds its runtime for any of them; a consumer refuses the accounting (module docstring)."""

    def __init__(self, name: str, reasons: Sequence[str], *, parent: bool = False):
        self.name, self.reasons = name, tuple(reasons)
        what = f"the run-root path {name} above {FITS_DIR}/" if parent else f"{FITS_DIR}/{name}"
        super().__init__(f"{what} is refused at the bounded evidence ingress ({'; '.join(self.reasons)}); it is "
                         "preserved untouched and no runtime is admitted from the folder")


def comparator_path(layout: Layout, cell: str, seed: int) -> Path:
    return layout.crossfit(cell, seed) / NAME


def mapper_path(layout: Layout, cell: str, seed: int) -> Path:
    return layout.crossfit(cell, seed) / MAPPER_NAME


def mapper_receipt_path(layout: Layout, cell: str, seed: int) -> Path:
    return layout.crossfit(cell, seed) / MAPPER_RECEIPT_NAME


def f2_path(layout: Layout, cell: str, seed: int) -> Path:
    return layout.metrics("test") / f"nonlinear_f2.{cell}.s{seed}.json"


def receipt_path(layout: Layout, cell: str, seed: int) -> Path:
    return layout.transition(cell, seed, "full").parent.parent / RECEIPT


def config_source(cfg: NonlinearConfig) -> str:
    """The recorded name of the settings section: :data:`CONFIG_SOURCE` for the repository's overlay."""

    return f"{cfg.overlay['path']} {cfg.overlay['section']}"


def require_unit(cfg: NonlinearConfig, cell: Any, seed: Any) -> None:
    """:class:`OutOfScope` unless ``(cell, seed)`` is a unit of the overlay's ``scope`` block (PI decision Q18)."""

    try:
        require_scope_unit(cell, seed, cfg)
    except OutOfComparatorScope as exc:
        raise OutOfScope(str(exc)) from None


def _require_full_train_rule(cfg: NonlinearConfig) -> None:
    if cfg.full_train != FULL_TRAIN_RULE:
        raise ContractError(f"{cfg.overlay['path']} records no {FULL_TRAIN_BLOCK} rule {FULL_TRAIN_RULE} (PI decision "
                            "Q17), so the unit's full-train mapper cannot be fitted")


def overlay_settings(cfg: NonlinearConfig) -> NonlinearSettings:
    """The validated settings of :data:`CONFIG_SOURCE`: a missing key raises :class:`PendingNonlinearSettings` naming
    every one, an unknown key or a malformed value a contract error."""

    extra = sorted(set(cfg.raw_settings) - set(SETTINGS_KEYS))
    if extra:
        raise ContractError(f"{config_source(cfg)} holds unknown key(s) {extra}")
    return _validated(cfg.raw_settings, cfg, config_source(cfg))


def _validated(raw: Mapping[str, Any], cfg: NonlinearConfig, source: str) -> NonlinearSettings:
    try:
        return settings_from_mapping({k: raw.get(k) for k in SETTINGS_KEYS}, cfg, source=source)
    except SettingsPending as exc:
        raise PendingNonlinearSettings(exc.missing, str(exc)) from None
    except RidgeComparatorPending as exc:
        raise PendingRidgeComparator(str(exc)) from None
    except (TypeError, ValueError) as exc:
        raise ContractError(f"nonlinear-comparator settings: {exc}") from None


def settings_source(settings: Any, cfg: NonlinearConfig) -> str:
    """:data:`CONFIG_SOURCE` when ``settings`` (as a receipt records them) equal the overlay's validated settings,
    else :data:`SYNTHETIC_SOURCE`."""

    try:
        want = json.loads(json.dumps(overlay_settings(cfg).to_dict()))
    except ContractError:
        return SYNTHETIC_SOURCE
    return config_source(cfg) if settings == want else SYNTHETIC_SOURCE


def _settings_file(path: str | Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"the nonlinear-comparator settings file cannot be read as JSON "
                            f"({type(exc).__name__})") from None


def resolve_settings(options: Mapping[str, Any], synthetic: bool, cfg: NonlinearConfig) -> NonlinearSettings:
    """The settings of this run, or the ``PENDING_NONLINEAR_SETTINGS`` hold (raised before any data is read): a real
    run validates :data:`CONFIG_SOURCE` and then holds at :class:`AmendmentPending`; a synthetic run takes its own
    ``nonlinear_settings`` or, without them, the overlay's."""

    given = options.get("nonlinear_settings")
    if not synthetic:
        if given is not None:
            raise ContractError(f"a real run reads the nonlinear-comparator settings only from {config_source(cfg)}")
        overlay_settings(cfg)                               # a missing or malformed setting is refused first
        raise AmendmentPending()
    if given is None:
        return overlay_settings(cfg)
    if isinstance(given, (str, Path)):
        given = _settings_file(given)
    if not isinstance(given, Mapping):
        raise ContractError("the synthetic run's nonlinear_settings must be a JSON object")
    return _validated(given, cfg, "the synthetic run's nonlinear_settings")


def nonlinear_comparator_stage(**options: Any) -> dict[str, Any]:
    """The §9.4 comparator of one cell and seed on the train rows of S12, with the frozen criterion, the descriptive
    per-feature train out-of-fold entries and the unit's frozen full-train mapper (PI decision Q17); every network fit
    durably recorded and, on a rerun, reused only when verified (:class:`FitStore`)."""

    from cxr_audit.stageio.fitting import _aligned, _common_ids, _latents

    require(options, "cell", "seed")
    ctx = context(options)
    cfg = load_config()
    cell, seed = options["cell"], int(options["seed"])
    require_unit(cfg, cell, seed)                           # PI decision Q18: before any setting or input is read
    settings = resolve_settings(options, ctx.synthetic, cfg)
    _require_full_train_rule(cfg)
    targets = transition_targets(ctx.registry)
    names = [f.name for f in targets]
    read_manifest(ctx.layout, DATASET, allow_synthetic=ctx.synthetic, registry=ctx.registry)   # real-input hold first
    out = comparator_path(ctx.layout, cell, seed)
    if out.exists() or out.is_symlink():                    # a published unit is final: refuse before any work
        raise ReceiptExists(f"{out.name} already exists for {cell} seed {seed}: the unit is published and final; "
                            "nothing recomputed")
    paths = input_paths(ctx.layout, cell, seed)
    data, bound = _bind_inputs(paths)                       # every file read, hashed before any reader opens it
    tables = _latents(ctx, cell, seed, "train")
    ids = _common_ids(tables)
    alloc = read_allocations(ctx.layout, allow_synthetic=ctx.synthetic).rows(ids)
    if (alloc.split != "train").any():
        raise ContractError("the nonlinear comparator fits and evaluates on train rows only")
    B = read_b_table(ctx.layout, DATASET, ["train"], allow_synthetic=ctx.synthetic,
                     registry=ctx.registry).select(names).rows(ids)
    try:
        receipt = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ContractError(f"{RECEIPT} is not valid JSON") from None
    if not isinstance(receipt, Mapping) or receipt.get("n_train_rows") != len(ids) or receipt.get("targets") != names:
        raise ContractError("the S12 receipt was written for other train rows or targets")
    crossfit = {k: load_transition(ctx.layout.transition(cell, seed, f"fold{k}")) for k in FOLDS}
    ridge_full = load_transition(ctx.layout.transition(cell, seed, "full"))
    _recheck_inputs(paths, bound, "while the comparator read them")
    inputs = {key: _input(ctx.layout, path, bound[key]) for key, path in paths.items()}
    A_cf = {k: _aligned(tables[f"fold{k}"], ids) for k in FOLDS}
    transforms = [f.target_transform for f in targets]
    store = FitStore(ctx.layout, cell, seed, fit_unit_identity(
        cfg, settings, cell=cell, seed=seed, synthetic=ctx.synthetic, inputs=inputs, targets=names, kinds=B.kinds,
        transforms=transforms), unit_fit_names(cfg, settings))
    store.verify_existing()                                 # every completed-fit record verified before any fit
    store.begin()                                           # the attempt-start witness, before the first timed work
    try:
        comp = compare_nonlinear(A_cf, B.values, B.M, alloc.patient_ids, alloc.outer_fold, B.kinds,
                                 settings=settings, cfg=cfg, transforms=transforms, names=names,
                                 ridge_crossfit=crossfit, fit=store)
        mapper = fit_full_train_mapper(comp, _aligned(tables["full"], ids), B.values, B.M, alloc.patient_ids, B.kinds,
                                       cfg=cfg, transforms=transforms, ridge_full=ridge_full, fit=store)
    except FitRecordRefused:
        raise                                               # typed, never folded into a generic contract error
    except (TypeError, ValueError) as exc:
        raise ContractError(f"nonlinear comparator: {exc}") from None
    artifact, mreceipt, block = mapper_documents(mapper, cfg, ctx.layout, cell=cell, seed=seed,
                                                 synthetic=ctx.synthetic, inputs=inputs, sample_ids=ids)
    # every fit done: the performed fits the receipt's own values establish (no accounting value enters them), then the
    # accounting the final receipt carries, refused unless it binds every one of them
    plan = _performed_fits(_plain(build_report(comp, cfg, cell=cell, seed=seed, synthetic=ctx.synthetic,
                                               sample_ids=ids, inputs=inputs, full_train=block)), cfg)
    runtime = store.rq2_accounting(plan)
    report = build_report(comp, cfg, cell=cell, seed=seed, synthetic=ctx.synthetic, sample_ids=ids, inputs=inputs,
                          full_train=block, runtime=runtime)
    _recheck_inputs(paths, bound, "before the receipt was written",
                    "no mapper, receipt or attempt receipt was written; the completed fit records, their started "
                    "markers and timing sidecars stay, bound to the input hashes their fits were computed from")
    published = {}
    for path, doc in ((mapper_path(ctx.layout, cell, seed), artifact),
                      (mapper_receipt_path(ctx.layout, cell, seed), mreceipt),
                      (out, report)):                       # last: the comparator receipt marks the unit final
        published[path.name] = publish(path, doc)
    store.write_attempt({MAPPER_NAME: receipt_bytes(artifact), MAPPER_RECEIPT_NAME: receipt_bytes(mreceipt),
                         NAME: receipt_bytes(report)}, published)      # only once every output is published
    return report


def receipt_bytes(doc: Mapping[str, Any]) -> bytes:
    """The bytes :func:`publish` writes for ``doc``: ``create_exclusive``'s encoding of :func:`jsonable` ``doc``
    (sorted keys, two-space indent, no NaN, one final LF)."""

    return (json.dumps(jsonable(doc), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def publish(path: Path, report: Mapping[str, Any]) -> bool:
    """Create the receipt exclusively (:func:`cxr_audit.cloud.wave_journal.create_exclusive`: synced bytes linked into
    place, never overwriting): ``True`` when created, ``False`` when a byte-identical receipt is already there (one
    another writer created during the run, or an interrupted run of the same unit; nothing is rewritten). A different
    existing receipt is preserved and refused (:class:`ReceiptDiffers`)."""

    from cxr_audit.cloud.wave_journal import create_exclusive

    doc = jsonable(report)
    data = receipt_bytes(doc)
    try:
        create_exclusive(path, doc)
    except FileExistsError:
        try:
            same = path.read_bytes() == data
        except OSError:
            same = False
        if not same:
            raise ReceiptDiffers(f"{path.name} already holds a different comparator receipt; it is preserved, "
                                 f"never replaced (retiring it for a new attempt is a deliberate operator decision, "
                                 f"never automatic)") from None
        return False
    return True


def _bind_inputs(paths: Mapping[str, Path]) -> tuple[bytes, dict[str, str]]:
    """The S12 receipt's bytes, read once, and the SHA-256 of every input before any reader opens it: the receipt's
    taken from exactly those bytes, every other file's from disk (the shared readers take paths, not bytes)."""

    data, bound = b"", {}
    for key, path in paths.items():
        if not path.is_file():
            raise ContractError(f"{RECEIPT} is missing: run S12 first" if key == "transition_fit"
                                else f"the input {key} ({path.name}) is missing")
        if key == "transition_fit":
            data = path.read_bytes()
            bound[key] = sha256_bytes(data)
        else:
            bound[key] = sha256_file(path)
    return data, bound


def _recheck_inputs(paths: Mapping[str, Path], bound: Mapping[str, str], when: str,
                    written: str = "nothing was written") -> None:
    """Fail closed (:class:`InputsChanged`) unless every input file still has the SHA-256 bound before it was read."""

    changed = [key for key, path in paths.items() if _sha256_now(path) != bound[key]]
    if changed:
        raise InputsChanged(changed, f"the input(s) {changed} changed {when}; {written}")


def _sha256_now(path: Path) -> str | None:
    try:
        return sha256_file(path)
    except OSError:                                         # removed or unreadable: no longer the bound file
        return None


def _input(layout: Layout, path: Path, sha256: str) -> dict[str, str]:
    return {"path": path.relative_to(layout.root).as_posix(), "sha256": sha256}


def input_paths(layout: Layout, cell: str, seed: int) -> dict[str, Path]:
    """Every file the stage reads: the S12 receipt, ``T_k`` and ``T``, the six train latent tables with the logits
    companion and JSON sidecar :func:`~cxr_audit.extract.latents.read_latent_table` opens beside each, train B with
    its manifest, and the allocations with their manifest."""

    latents = {fit: layout.latent(cell, seed, fit, "train") for fit in LATENT_FITS}
    return {"transition_fit": receipt_path(layout, cell, seed),
            **{f"transition_fold{k}": layout.transition(cell, seed, f"fold{k}") for k in FOLDS},
            "transition_full": layout.transition(cell, seed, "full"),
            **{f"latent_{fit}": p for fit, p in latents.items()},
            **{f"latent_{fit}_logits": logits_path(p) for fit, p in latents.items()},
            **{f"latent_{fit}_sidecar": p.with_suffix(".json") for fit, p in latents.items()},
            "b_train": layout.outcome(DATASET, "B", "train"), "b_manifest": layout.contract(DATASET, "manifest"),
            "allocations": layout.contract(DATASET, "allocations"),
            "allocations_manifest": layout.contract(DATASET, "allocations_manifest")}


def expected_inputs(layout: Layout, cell: str, seed: int) -> dict[str, str]:
    """The run-root-relative path of every input file the receipt binds by hash."""

    return {key: p.relative_to(layout.root).as_posix() for key, p in input_paths(layout, cell, seed).items()}


def build_report(comp: Comparison, cfg: NonlinearConfig, *, cell: str, seed: int, synthetic: bool,
                 inputs: Mapping[str, Mapping[str, str]], sample_ids: list[str] | None = None,
                 full_train: Mapping[str, Any] | None = None, runtime: Mapping[str, Any] | None = None
                 ) -> dict[str, Any]:
    """The JSON receipt: input hashes, per-fold paired pooled errors, selection, cap hits, criterion with its
    disclosure flag, the descriptive ensemble, the descriptive per-feature train out-of-fold entries and the unit's
    full-train mapper block (``full_train``, from :func:`mapper_documents`). ``settings_source`` names the overlay
    exactly when the settings equal its settings (:func:`settings_source`).

    ``runtime`` is the attempt's RQ2 runtime accounting (:meth:`FitStore.rq2_accounting`), recorded as
    :data:`RQ2_KEY`. Per fold and in the full-train block, :data:`DIAGNOSTIC` keeps this call's timer and
    ``runtime_seconds`` repeats it only when the accounting is ``MEASURED`` (else null: RQ2 runtime ``NE``). Without
    a store (``runtime`` None; no stage path) nothing establishes an unresumed unit: the status is ``NE``
    (``FIT_EVIDENCE_UNAVAILABLE``) and no wall-clock value is recorded at all."""

    ids = sample_ids if sample_ids is not None else [str(i) for i in range(comp.err_ridge.shape[0])]
    crit = comp.criterion
    accounting = dict(runtime) if runtime is not None else _no_evidence_accounting()
    measured, timed = accounting["status"] == RQ2_MEASURED, accounting["attempt"] is not None
    folds = []
    for k, fr in sorted(comp.folds.items()):
        c = crit["folds"][k]
        sel = fr.selected
        folds.append({
            "fold": k, "n_fit_rows": int(fr.fit_rows.size), "n_heldout_rows": int(fr.heldout_rows.size),
            "fit_rows_sha256": hash_ids([ids[i] for i in fr.fit_rows]),
            "heldout_rows_sha256": hash_ids([ids[i] for i in fr.heldout_rows]),
            "inner_salt": fr.inner_salt, "inner_fold_rows": np.bincount(fr.inner_labels, minlength=cfg.n_inner),
            "coordinates": {**fr.coordinates, "sha256": fr.coordinates_sha256},
            "fitted_targets": [n for n, f in zip(comp.names, fr.fitted, strict=True) if f],
            "inner_scores": fr.inner_scores, "mean_inner_scores": _row_means(fr.inner_scores),
            "best_epochs": fr.best_epochs,
            "selected": None if sel < 0 else {"index": sel, "learning_rate": comp.grid[sel][0],
                                              "weight_decay": comp.grid[sel][1]},
            "refit_epochs": fr.refit_epochs, "refit_sha256": fr.refit_sha256, "pooled_ridge": fr.pooled_ridge,
            "pooled_nonlinear": fr.pooled_nonlinear, "relative_reduction": c["relative_reduction"],
            "meets": c["meets"], "per_target": fr.per_target, "parameters": fr.parameters,
            "runtime_seconds": fr.runtime_seconds if measured else None,
            DIAGNOSTIC: fr.runtime_seconds if timed else None, "pooled_ensemble": fr.pooled_ensemble,
            "cap_hits": fr.cap_hits})
    if full_train is not None:
        final = full_train["runtime_seconds"]
        full_train = {**full_train, "runtime_seconds": final if measured else None,
                      DIAGNOSTIC: final if timed else None}
    settings = comp.settings.to_dict()
    n_fits = sum(f["cap_hits"]["n_fits"] for f in folds)
    n_hits = sum(f["cap_hits"]["n_hits"] for f in folds)
    return {"schema": SCHEMA, "stage": "S12", "component": COMPONENT, "cell": cell, "seed": seed,
            "synthetic": bool(synthetic), "spec": "SPECIFICATION.md §9.4 (d) and frozen linearity criterion",
            "partition": "train", "evaluated_on": "train outer held-out folds (cross-fitted T_k pairs)",
            "inputs": {k: dict(v) for k, v in inputs.items()},
            "targets": list(comp.names), "kinds": list(comp.kinds),
            "config": dict(cfg.sections), "config_sha256": {k: sha256_json(v) for k, v in cfg.sections.items()},
            "settings": settings, "settings_sha256": sha256_json(settings),
            "settings_source": settings_source(json.loads(json.dumps(settings)), cfg),
            "settings_overlay": dict(cfg.overlay),
            "bootstrap": {"replicates": REPLICATES, "seed": SEED, "confidence": CONFIDENCE},
            "grid": [{"learning_rate": lr, "weight_decay": wd} for lr, wd in comp.grid], "folds": folds,
            "cap_hits": {"max_epochs": comp.settings.max_epochs, "n_fits": n_fits, "n_hits": n_hits,
                         "rate": n_hits / n_fits if n_fits else None},
            "failed_folds": comp.failed_folds, "criterion": crit, "better": crit["better"],
            "h4_decision": crit["h4_decision"],
            "verdict_rests_on_single_target_guard": crit["verdict_rests_on_single_target_guard"],
            "single_guard_target": crit["single_guard_target"], "ensemble": comp.ensemble,
            "executed_pipeline_stays_affine": cfg.executed_pipeline_stays_affine,
            TRAIN_OOF: train_oof_entries(comp, cell=cell, seed=seed),
            "full_train_mapper": None if full_train is None else dict(full_train), RQ2_KEY: accounting}


def _row_means(scores: np.ndarray) -> list[float | None]:
    """Each grid point's mean inner score, ``None`` unless every inner fold is finite (as the selection)."""

    out = []
    for row in np.asarray(scores, dtype=np.float64):
        out.append(float(row.mean()) if row.size and np.isfinite(row).all() else None)
    return out


def train_oof_entries(comp: Comparison, *, cell: str, seed: int) -> dict[str, dict[str, Any]]:
    """One descriptive per-feature train out-of-fold estimate per transition target in the
    :mod:`cxr_audit.eval.results_record` estimate shape: a ``.train`` id, ``family`` null, no candidate family, an
    interval and never a p-value (PI decision Q17: F2 is tested on the internal test set)."""

    out = {}
    for name in comp.names:
        pf = comp.per_feature[name]
        eid = f"{F2_ESTIMAND}.{cell}.s{seed}.{name}.train"
        iv = pf.get("interval")
        ci = None if pf["status"] != "OK" else {"lower": iv["lower"], "upper": iv["upper"], "level": CONFIDENCE,
                                                "method": "patient_cluster_percentile", "n_valid": iv["n_valid"],
                                                "replicates": iv["replicates"]}
        out[eid] = {"estimand": F2_ESTIMAND, "value": pf["value"], "ci": ci, "units": UNITS[pf["error"]],
                    "n": {"patients": pf["patients"], "rows": pf["rows"]}, "status": pf["status"],
                    "reason": pf["reason"], "exposure": "descriptive", "family": None, "p_value": None,
                    "p_value_status": None,
                    "source": {"stage": "S12", "artifact": COMPONENT, "pointer": f"/{TRAIN_OOF}/{eid}"},
                    "cell": cell, "seed": seed, "head": None, "partition": "train", "feature": name, "tier": None,
                    "statistic": pf["statistic"], "ridge": pf["ridge"], "nonlinear": pf["nonlinear"]}
    return out


def _descriptive_train_entry(eid: str, est: Any) -> bool:
    """A train out-of-fold entry that stays descriptive: ``.train`` id, partition ``train``, exposure ``descriptive``,
    no family or candidate family, no p-value, outside F2's scope (``results_record.in_family_scope``)."""

    from cxr_audit.eval.results_record import in_family_scope

    return (isinstance(est, Mapping) and eid.endswith(".train") and est.get("partition") == "train"
            and est.get("exposure") == "descriptive" and est.get("family") is None and "candidate_family" not in est
            and est.get("p_value") is None and est.get("p_value_status") is None
            and not in_family_scope({}, "F2", est))


# --- the frozen full-train mapper (PI decision Q17) -----------------------------------------------------------------

def encode_array(a: Any) -> dict[str, Any]:
    """A Float64 array as lossless JSON: its little-endian bytes in base64, its shape and the bytes' SHA-256."""

    arr = np.ascontiguousarray(np.asarray(a, dtype="<f8"))
    raw = arr.tobytes()
    return {"dtype": "float64_le", "shape": list(arr.shape), "base64": base64.b64encode(raw).decode("ascii"),
            "sha256": sha256_bytes(raw)}


def decode_array(doc: Any, what: str) -> np.ndarray:
    """The array :func:`encode_array` wrote; refused unless its bytes match the recorded SHA-256 and shape."""

    if not isinstance(doc, Mapping) or sorted(doc) != list(ARRAY_KEYS) or doc["dtype"] != "float64_le" \
            or not isinstance(doc["shape"], list) or not all(type(d) is int and d >= 0 for d in doc["shape"]):
        raise ContractError(f"{what} is not an encoded Float64 array ({list(ARRAY_KEYS)})")
    try:
        raw = base64.b64decode(doc["base64"], validate=True)
    except (TypeError, ValueError):
        raise ContractError(f"{what}: its base64 does not decode") from None
    if sha256_bytes(raw) != doc["sha256"] or len(raw) != 8 * int(np.prod(doc["shape"], dtype=np.int64)):
        raise ContractError(f"{what}: its bytes do not match the recorded SHA-256 and shape")
    return np.frombuffer(raw, dtype="<f8").reshape(doc["shape"]).astype(np.float64)


def _nan_array(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)          # a recorded null (an NE score or epoch) becomes NaN again


def code_identity() -> dict[str, str]:
    """The SHA-256 of the maths module and of this module as run: the code that fitted the mapper."""

    from cxr_audit.transition import nonlinear as maths

    return {CODE_FILES[0]: sha256_bytes(Path(maths.__file__).read_bytes()),
            CODE_FILES[1]: sha256_bytes(Path(__file__).read_bytes())}


def _library(deps: Any, name: str) -> str | None:
    lib = deps.get(name) if isinstance(deps, Mapping) else None
    if not isinstance(lib, Mapping) or not lib.get("name"):
        return None                                         # NumPy does not report it: recorded as unavailable
    return f"{lib['name']} {lib.get('version') or ''}".strip()


def environment_identity() -> dict[str, str | None]:
    """The numerical environment of this process (:data:`ENVIRONMENT_KEYS`): the Python implementation and version,
    the NumPy version, the BLAS and LAPACK NumPy was built with (``None`` when NumPy does not report them), the machine
    architecture and the values of :data:`THREAD_VARIABLES` in the process environment (``None`` when unset). A record
    of library versions and thread settings, not a reviewed environment identity: the runtime BLAS CPU kernel and the
    image digest are not recorded (module docstring)."""

    try:
        deps = np.show_config(mode="dicts").get("Build Dependencies")
    except (AttributeError, TypeError, ValueError):
        deps = None
    return {"python": f"{platform.python_implementation()} {platform.python_version()}", "numpy": np.__version__,
            "blas": _library(deps, "blas"), "lapack": _library(deps, "lapack"), "machine": platform.machine() or None,
            **{name: os.environ.get(name) for name in THREAD_VARIABLES}}


def target_authority(registry: Any = None) -> tuple[list[str], list[str], list[str]]:
    """The ordered names, kinds and target transforms of the transition targets S12 and the comparator fit on
    (:func:`~cxr_audit.stageio.common.transition_targets` of ``registry``; by default the repository registry that
    every stage context loads, :func:`~cxr_audit.stageio.contract.load_registry`)."""

    targets = transition_targets(load_registry() if registry is None else registry)
    return [f.name for f in targets], [f.kind for f in targets], [f.target_transform for f in targets]


def mapper_documents(mapper: FullTrainMapper, cfg: NonlinearConfig, layout: Layout, *, cell: str, seed: int,
                     synthetic: bool, inputs: Mapping[str, Mapping[str, str]], sample_ids: Sequence[str] | None = None
                     ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The mapper artifact, its receipt and the comparator receipt's ``full_train_mapper`` block (module docstring).
    The artifact and the receipt hold no wall-clock value, so equal inputs give equal bytes (:func:`receipt_bytes`)."""

    settings = mapper.settings.to_dict()
    sel = mapper.selected
    selected = None if sel < 0 else {"index": sel, "learning_rate": mapper.grid[sel][0],
                                     "weight_decay": mapper.grid[sel][1]}
    c, s = mapper.coords, mapper.scaling
    networks = [{"seed": sd, "refit_epochs": e, "sha256": params_sha256(p),
                 "layers": [{"W": encode_array(W), "b": encode_array(b)} for W, b in p]}
                for sd, e, p in zip(mapper.settings.seeds, mapper.refit_epochs, mapper.params, strict=True)] \
        if mapper.params else []
    artifact = {
        "schema": MAPPER_SCHEMA, "stage": "S12", "component": MAPPER_COMPONENT, "cell": cell, "seed": seed,
        "status": mapper.status, "reason": mapper.reason, "decision": DECISION, "rule": dict(FULL_TRAIN_RULE),
        "targets": list(mapper.names), "kinds": list(mapper.kinds), "fitted": [bool(f) for f in mapper.fitted],
        "architecture": {"hidden": list(mapper.hidden), "activation": "gelu", "gelu": mapper.settings.gelu},
        "settings_sha256": sha256_json(settings), "seed_combination": mapper.settings.seed_combination,
        "bool_error": mapper.settings.bool_error, "selected": selected, "seeds": list(mapper.settings.seeds),
        "refit_epochs": list(mapper.refit_epochs), "networks": networks,
        "coordinates": {"k_raw": int(c.k_raw), "keep": [int(k) for k in c.keep], "mu": encode_array(c.mu),
                        "sd": encode_array(c.sd), "V": encode_array(c.V), "explained": float(c.explained),
                        "cap_binds": bool(c.cap_binds), "sha256": coordinates_sha256(c)},
        "scaling": {"kinds": list(s.kinds), "transforms": list(s.transforms), "mu": encode_array(s.mu),
                    "s": encode_array(s.s), "constant": [bool(x) for x in s.constant]},
        "train_mean": encode_array(mapper.train_mean), "n_train_rows": mapper.n_train_rows}
    ids = sample_ids if sample_ids is not None else [str(i) for i in range(mapper.n_train_rows)]
    rel = {key: p.relative_to(layout.root).as_posix() for key, p in (
        ("artifact", mapper_path(layout, cell, seed)), ("receipt", mapper_receipt_path(layout, cell, seed)))}
    receipt = {
        "schema": MAPPER_RECEIPT_SCHEMA, "stage": "S12", "component": MAPPER_COMPONENT, "cell": cell, "seed": seed,
        "synthetic": bool(synthetic), "decision": DECISION, "spec": "SPECIFICATION.md §9.4 (d); §13.3 F2",
        "fitted_on": "train: every row of S12's full-train transition T, with its coordinates, scaling and targets",
        "selected_on": "train inner folds of the five outer folds (no new inner cross-validation; no test loss read)",
        "evaluated_on": "test (F2), only once FROZEN.json binds this mapper",
        "status": mapper.status, "reason": mapper.reason,
        "artifact": {"path": rel["artifact"], "sha256": sha256_bytes(receipt_bytes(artifact))},
        "settings": settings, "settings_sha256": sha256_json(settings),
        "settings_source": settings_source(json.loads(json.dumps(settings)), cfg),
        "settings_overlay": dict(cfg.overlay), "config_sha256": {k: sha256_json(v) for k, v in cfg.sections.items()},
        "rule": dict(FULL_TRAIN_RULE), "unit": {"cell": cell, "seed": seed},
        "inputs": {k: dict(v) for k, v in inputs.items()}, "code_sha256": code_identity(),
        "n_train_rows": mapper.n_train_rows, "train_rows_sha256": hash_ids(ids),
        "selection": {"grid": [{"learning_rate": lr, "weight_decay": wd} for lr, wd in mapper.grid],
                      "fold_scores": mapper.fold_scores, "outer_scores": mapper.outer_scores, "selected": selected,
                      "best_epochs": mapper.best_epochs, "refit_epochs": list(mapper.refit_epochs)},
        "networks_sha256": mapper.network_sha256, "n_extra_fits": len(mapper.params),
        "environment": environment_identity()}
    block = {"artifact": dict(receipt["artifact"]),
             "receipt": {"path": rel["receipt"], "sha256": sha256_bytes(receipt_bytes(receipt))},
             "status": mapper.status, "reason": mapper.reason, "selected": selected,
             "refit_epochs": list(mapper.refit_epochs), "n_extra_fits": len(mapper.params),
             "runtime_seconds": mapper.runtime_seconds}
    return artifact, receipt, block


def load_mapper(artifact: Mapping[str, Any], receipt: Mapping[str, Any], cfg: NonlinearConfig) -> FullTrainMapper:
    """The :class:`~cxr_audit.transition.nonlinear.FullTrainMapper` an artifact and its receipt record; every array is
    checked against its SHA-256, the coordinates against theirs and each network against its recorded hash."""

    try:
        settings = settings_from_mapping(receipt["settings"], cfg)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"the mapper receipt's settings are invalid ({exc})") from None
    c, s = artifact["coordinates"], artifact["scaling"]
    coords = Coordinates(k_raw=int(c["k_raw"]), keep=np.asarray(c["keep"], dtype=np.int64),
                         mu=decode_array(c["mu"], "coordinates.mu"), sd=decode_array(c["sd"], "coordinates.sd"),
                         V=decode_array(c["V"], "coordinates.V"), explained=float(c["explained"]),
                         cap_binds=bool(c["cap_binds"]))
    if coordinates_sha256(coords) != c["sha256"]:
        raise ContractError("the mapper's coordinates do not match their recorded SHA-256")
    scaling = TargetScaling(kinds=tuple(s["kinds"]), transforms=tuple(s["transforms"]),
                            mu=decode_array(s["mu"], "scaling.mu"), s=decode_array(s["s"], "scaling.s"),
                            constant=np.asarray(s["constant"], dtype=bool))
    params = []
    for k, net in enumerate(artifact["networks"]):
        p = [(decode_array(layer["W"], f"networks[{k}].W"), decode_array(layer["b"], f"networks[{k}].b"))
             for layer in net["layers"]]
        if params_sha256(p) != net["sha256"]:
            raise ContractError(f"networks[{k}] does not match its recorded SHA-256")
        params.append(p)
    sel = receipt["selection"]
    return FullTrainMapper(
        status=artifact["status"], reason=artifact["reason"], names=tuple(artifact["targets"]),
        kinds=tuple(artifact["kinds"]), grid=[(g["learning_rate"], g["weight_decay"]) for g in sel["grid"]],
        fold_scores=_nan_array(sel["fold_scores"]), outer_scores=_nan_array(sel["outer_scores"]),
        selected=-1 if sel["selected"] is None else int(sel["selected"]["index"]),
        best_epochs=_nan_array(sel["best_epochs"]), refit_epochs=list(sel["refit_epochs"]), params=params,
        coords=coords, scaling=scaling, fitted=np.asarray(artifact["fitted"], dtype=bool),
        train_mean=decode_array(artifact["train_mean"], "train_mean"), n_train_rows=int(artifact["n_train_rows"]),
        settings=settings, hidden=tuple(artifact["architecture"]["hidden"]))


# --- durable per-fit resume (integrator review of 3213f74, K43 reading 6) -------------------------------------------

def fits_dir(layout: Layout, cell: str, seed: int) -> Path:
    return layout.crossfit(cell, seed) / FITS_DIR


def fit_name(key: Mapping[str, Any]) -> str:
    """The record name of one fit (:func:`~cxr_audit.transition.nonlinear.fit_key`):
    ``inner-k<fold>-q<inner fold>-g<grid point>-s<seed>``, ``refit-k<fold>-s<seed>`` or ``full-s<seed>``."""

    role, seed = key["role"], key["seed"]
    if role == "inner":
        return f"inner-k{key['fold']}-q{key['inner_fold']}-g{key['grid_index']}-s{seed}"
    if role == "refit":
        return f"refit-k{key['fold']}-s{seed}"
    if role == "full":
        return f"full-s{seed}"
    raise ValueError(f"unknown fit role {role!r}")


def unit_fit_names(cfg: NonlinearConfig, settings: NonlinearSettings) -> frozenset[str]:
    """The name of every fit one unit can run under ``cfg`` and ``settings``."""

    seeds, cap = settings.seeds, settings.max_epochs
    keys = [*(fit_key("inner", k, q, g, *cfg.grid[g], s, cap, True) for k in range(cfg.n_outer)
              for q in range(cfg.n_inner) for g in range(len(cfg.grid)) for s in seeds),
            *(fit_key("refit", k, None, 0, *cfg.grid[0], s, cap, False) for k in range(cfg.n_outer) for s in seeds),
            *(fit_key("full", None, None, 0, *cfg.grid[0], s, cap, False) for s in seeds)]
    return frozenset(fit_name(key) for key in keys)


def array_sha256(a: Any) -> str:
    """The SHA-256 of one array a fit reads: its dtype, shape and C-order bytes; an array of identifiers (patient ids)
    by its shape and newline-joined values."""

    arr = np.asarray(a)
    if arr.dtype.kind in "OUS":
        return sha256_text(f"ids|{arr.shape}|" + "\n".join(str(v) for v in arr.ravel().tolist()))
    arr = np.ascontiguousarray(arr)
    return sha256_bytes(f"{arr.dtype.str}|{arr.shape}|".encode() + arr.tobytes())


def rng_identity(seed: int) -> dict[str, Any]:
    """The generator a fit with ``seed`` starts from, derived from the seed (``train_network``:
    ``numpy.random.default_rng(seed)``): the bit generator's name, the seed and the SHA-256 of its initial state. Every
    fresh fit is checked against the state of the generator ``train_network`` actually used (``TrainedNet.rng_state``)
    before its record is written."""

    gen = np.random.default_rng(seed).bit_generator
    return {"bit_generator": type(gen).__name__, "seed": seed, "initial_state_sha256": sha256_json(gen.state)}


def code_closure() -> dict[str, str | None]:
    """The SHA-256 of every cxr_audit source file of the fit's import closure -- each ``.py`` file of
    :data:`FIT_CODE_PACKAGES` and each of :data:`FIT_CODE_FILES` -- read from the running package and keyed by its
    repository path; ``None`` for a missing file. NumPy and SciPy are :func:`library_files`."""

    import cxr_audit

    pkg = Path(cxr_audit.__file__).parent
    rels = set(FIT_CODE_FILES) | {p.relative_to(pkg).as_posix() for d in FIT_CODE_PACKAGES
                                  for p in (pkg / d).glob("*.py")}
    out: dict[str, str | None] = {}
    for rel in sorted(rels):
        try:
            out[f"src/cxr_audit/{rel}"] = sha256_bytes((pkg / rel).read_bytes())
        except OSError:
            out[f"src/cxr_audit/{rel}"] = None
    return out


def _distribution_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def library_versions() -> dict[str, str | None]:
    """The installed distribution version of every library whose code runs inside a fit (:data:`FIT_LIBRARIES`, from
    ``importlib.metadata``; ``None`` when not installed as a distribution)."""

    return {name: _distribution_version(name) for name in FIT_LIBRARIES}


def library_files() -> dict[str, str | None]:
    """The SHA-256 of every NumPy and SciPy module file this process has loaded -- each ``sys.modules`` entry of
    :data:`FIT_LIBRARIES` with a file: Python source and compiled extension modules -- and of every file in
    ``numpy.libs`` and ``scipy.libs`` when present, keyed by its path below the directory holding the library's
    package (so a byte copy installed elsewhere keys alike); ``None`` for a file that cannot be read. Computed once per
    process, at the first call (the first identity): a module first loaded later, or a file or function changed in the
    running process after that, is not covered (module docstring)."""

    return dict(_library_files())


@functools.cache
def _library_files() -> dict[str, str | None]:
    found: dict[str, Path] = {}
    for name, module in list(sys.modules.items()):
        top = name.partition(".")[0]
        file, root = getattr(module, "__file__", None), sys.modules.get(top)
        if top in FIT_LIBRARIES and file and getattr(root, "__file__", None):
            base, path = Path(root.__file__).resolve().parent.parent, Path(file).resolve()
            found[path.relative_to(base).as_posix() if path.is_relative_to(base) else path.as_posix()] = path
    for top in FIT_LIBRARIES:
        root = sys.modules.get(top)
        libs = Path(root.__file__).resolve().parent.parent / f"{top}.libs" if getattr(root, "__file__", None) else None
        if libs is not None and libs.is_dir():
            found.update({f"{top}.libs/{p.name}": p for p in libs.iterdir() if p.is_file()})
    out: dict[str, str | None] = {}
    for key in sorted(found):
        try:
            out[key] = sha256_file(found[key])
        except OSError:
            out[key] = None
    return out


def _lock_path() -> Path:
    from cxr_audit.config import repo_root

    return repo_root() / "uv.lock"


def lock_sha256() -> str | None:
    """The SHA-256 of the checkout's ``uv.lock``, the file at the repository root the stage uses (read only; ``None``
    when it cannot be read): the checkout's locked dependency set, not the installed environment, which only
    :func:`library_versions` and :func:`library_files` identify, for NumPy and SciPy."""

    try:
        return sha256_bytes(_lock_path().read_bytes())
    except OSError:
        return None


def fit_config(cfg: NonlinearConfig) -> dict[str, Any]:
    """The configuration values a fit actually uses (:data:`FIT_CONFIG_FIELDS`), as the run holds them: unlike
    ``config_sha256`` (the configuration sections), this also covers a configuration built in code."""

    return {name: getattr(cfg, name) for name in FIT_CONFIG_FIELDS}


def fit_unit_identity(cfg: NonlinearConfig, settings: NonlinearSettings, *, cell: str, seed: int, synthetic: bool,
                      inputs: Mapping[str, Mapping[str, str]], targets: Sequence[str], kinds: Sequence[str],
                      transforms: Sequence[str]) -> dict[str, Any]:
    """The part of every fit record's identity the whole unit shares (:data:`UNIT_IDENTITY_KEYS`). ``fit_config``,
    ``code_closure``, ``libraries``, ``library_files`` and ``lock_sha256`` are fit-record fields only (the mapper
    receipt keeps its schema)."""

    s = settings.to_dict()
    return {"unit": {"cell": cell, "seed": seed}, "synthetic": bool(synthetic), "settings": s,
            "settings_sha256": sha256_json(s), "config_sha256": {k: sha256_json(v) for k, v in cfg.sections.items()},
            "fit_config": fit_config(cfg), "settings_overlay": dict(cfg.overlay), "code_sha256": code_identity(),
            "code_closure": code_closure(), "libraries": library_versions(), "library_files": library_files(),
            "lock_sha256": lock_sha256(), "inputs": {k: dict(v) for k, v in inputs.items()}, "targets": list(targets),
            "kinds": list(kinds), "transforms": list(transforms), "environment": environment_identity()}


def _plain(doc: Any) -> Any:
    return json.loads(receipt_bytes(doc))                   # as a record reads back


def fit_document(fid: str, identity: Mapping[str, Any], net: TrainedNet) -> dict[str, Any]:
    """The record of one completed fit (:data:`FIT_RECORD_KEYS`): its identity and its outputs with their SHA-256 (no
    wall-clock value; a non-finite monitored value is null)."""

    outputs = jsonable({"epochs_run": int(net.epochs_run), "best_epoch": int(net.best_epoch),
                        "best_value": float(net.best_value), "history": [float(v) for v in net.history],
                        "failed": bool(net.failed), "state_sha256": params_sha256(net.params),
                        "params": [{"W": encode_array(W), "b": encode_array(b)} for W, b in net.params]})
    return {"schema": FIT_SCHEMA, "stage": "S12", "component": FIT_COMPONENT, "fit_id": fid,
            "identity": _plain(identity), "outputs": outputs, "outputs_sha256": sha256_json(outputs)}


def _name_of(fit: Any) -> str | None:
    try:
        return fit_name(fit)
    except (KeyError, TypeError, ValueError):
        return None


def _well_formed(out: Any) -> bool:
    return (isinstance(out, dict) and sorted(out) == sorted(FIT_OUTPUT_KEYS)
            and all(type(out[k]) is int and out[k] >= 0 for k in ("epochs_run", "best_epoch"))
            and type(out["failed"]) is bool and (out["best_value"] is None or type(out["best_value"]) is float)
            and isinstance(out["history"], list) and all(v is None or type(v) is float for v in out["history"])
            and isinstance(out["params"], list) and is_sha256(out["state_sha256"])
            and all(isinstance(layer, dict) and sorted(layer) == ["W", "b"] for layer in out["params"]))


def _read_fit(path: Path, fid: str) -> tuple[dict[str, Any], TrainedNet, str]:
    """A fit record read from its bytes and verified: a regular file in :func:`receipt_bytes`'s canonical encoding
    holding exactly :data:`FIT_RECORD_KEYS` and :data:`FIT_IDENTITY_KEYS`, bound to its name (``fit_id`` and the fit
    key), with well-formed outputs matching ``outputs_sha256``, every array its SHA-256 and the parameters their
    ``state_sha256``; else :class:`FitRecordRefused`. Returns the record, the fit it holds and its bytes' SHA-256."""

    name = path.name
    if path.is_symlink() or not path.is_file():
        raise FitRecordRefused(name, ["not a regular file"])
    data = path.read_bytes()
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise FitRecordRefused(name, ["not valid JSON"]) from None
    if not isinstance(doc, dict) or sorted(doc) != sorted(FIT_RECORD_KEYS) \
            or (doc["schema"], doc["stage"], doc["component"]) != (FIT_SCHEMA, "S12", FIT_COMPONENT) \
            or not isinstance(doc["identity"], dict) or sorted(doc["identity"]) != sorted(FIT_IDENTITY_KEYS):
        raise FitRecordRefused(name, [(f"not a {FIT_SCHEMA} record with exactly the fields {sorted(FIT_RECORD_KEYS)} "
                                       f"and the identity {sorted(FIT_IDENTITY_KEYS)}")])
    if data != receipt_bytes(doc):
        raise FitRecordRefused(name, ["its bytes are not the canonical encoding"])
    if doc["fit_id"] != fid or _name_of(doc["identity"]["fit"]) != fid:
        raise FitRecordRefused(name, [f"it records the fit {doc['fit_id']!r} with key {doc['identity']['fit']!r}"])
    out = doc["outputs"]
    if not _well_formed(out):
        raise FitRecordRefused(name, [f"its outputs are not exactly {sorted(FIT_OUTPUT_KEYS)} of the recorded types"])
    if sha256_json(out) != doc["outputs_sha256"]:
        raise FitRecordRefused(name, ["its outputs do not match their recorded SHA-256"])
    try:
        params = [(decode_array(layer["W"], f"{fid} W"), decode_array(layer["b"], f"{fid} b"))
                  for layer in out["params"]]
    except ContractError as exc:
        raise FitRecordRefused(name, [str(exc)]) from None
    if params_sha256(params) != out["state_sha256"]:
        raise FitRecordRefused(name, ["its parameters do not match their state_sha256"])
    net = TrainedNet(params, out["epochs_run"], out["best_epoch"], _float(out["best_value"]),
                     [_float(v) for v in out["history"]], failed=out["failed"])
    return doc, net, sha256_bytes(data)


def _float(v: float | None) -> float:
    return float("nan") if v is None else float(v)


def _differences(stored: Mapping[str, Any], current: Mapping[str, Any], keys: Sequence[str]) -> list[str]:
    """The identity fields (``key`` or ``key.sub``) in which a stored record differs from the current run: their
    canonical JSON compared byte for byte (so ``3.0`` differs from ``3`` and ``true`` from ``1``), never a
    tolerance. A sub-field present on one side only differs even when its value is null; if no sub-field can be
    named, the field itself is reported."""

    out = []
    for key in keys:
        a, b = stored.get(key), current.get(key)
        if canonical_json(a) == canonical_json(b):
            continue
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            out += [f"{key}.{sub}" for sub in sorted(set(a) | set(b))
                    if (sub in a) != (sub in b) or canonical_json(a.get(sub)) != canonical_json(b.get(sub))] or [key]
        else:
            out.append(key)
    return out


def _read_evidence(path: Path, name: str, schema: str, component: str, keys: Sequence[str]) -> dict[str, Any]:
    """A started marker or timing sidecar read from its bytes: a regular file in :func:`receipt_bytes`'s canonical
    encoding holding exactly ``keys``, this ``schema`` and component and a string ``fit_id``, ``attempt`` and
    ``unit_identity_sha256``; else :class:`FitEvidenceRefused` (``name``: its path in the fit-record folder)."""

    if path.is_symlink() or not path.is_file():
        raise FitEvidenceRefused(name, ["not a regular file"])
    data = path.read_bytes()
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise FitEvidenceRefused(name, ["not valid JSON"]) from None
    if not isinstance(doc, dict) or sorted(doc) != sorted(keys) \
            or (doc["schema"], doc["stage"], doc["component"]) != (schema, "S12", component) \
            or not all(isinstance(doc[k], str) for k in ("fit_id", "attempt", "unit_identity_sha256")):
        raise FitEvidenceRefused(name, [f"not a {schema} document with exactly the fields {sorted(keys)}"])
    if data != receipt_bytes(doc):
        raise FitEvidenceRefused(name, ["its bytes are not the canonical encoding"])
    return doc


def _ledger_entry(rel: str, sha: str, cls: str, starts: Sequence[str], timing: Mapping[str, Any] | None
                  ) -> dict[str, Any]:
    """One fit of the attempt receipt: its record, its class (:data:`FIT_CLASSES`), the earlier attempts that started
    it, and its seconds with the attempt that measured them (both ``None``: unmeasured)."""

    return {"path": rel, "sha256": sha, "class": cls, "earlier_starts": list(starts),
            "seconds": None if timing is None else timing["seconds"],
            "measured_by": None if timing is None else timing["attempt"]}


def new_attempt_id() -> str:
    """A fresh attempt identifier (16 random hexadecimal digits): it names the attempt's started markers and is
    recorded in its timing sidecars and attempt receipt."""

    return secrets.token_hex(8)


# --- the RQ2 runtime accounting (integrator ruling of 24 October 2026, option c; module docstring) -----------------

def _held_reads_supported() -> bool:
    """Whether this platform offers what the bounded evidence ingress needs: ``O_NOFOLLOW``, ``O_NONBLOCK`` and
    ``O_DIRECTORY``, ``open`` and ``stat`` relative to a held directory descriptor, ``stat`` without following a link
    and ``scandir`` of a descriptor (Linux, the container the stage runs in). Without them (Windows) the ingress
    reads nothing and refuses, fail closed: the stage withholds the runtime and publishes every other value, and a
    consumer refuses any accounting that is not in the exact withheld form (module docstring)."""

    return (all(hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_NONBLOCK", "O_DIRECTORY"))
            and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
            and os.stat in os.supports_follow_symlinks and os.scandir in os.supports_fd)


def _evidence_limit(sub: str, name: str) -> int | None:
    """The byte limit of the entry ``name`` in the admissible folder ``sub`` (``""``: the fit-record folder itself), a
    final name of :data:`_EVIDENCE_NAMES` or its private partial; ``None`` when the name is inadmissible there."""

    partial = _PARTIAL.fullmatch(name)
    if not _EVIDENCE_NAMES[sub].fullmatch(partial.group(1) if partial else name):
        return None
    return {"": MAX_RECORD_BYTES, ATTEMPTS_DIR: MAX_RECORD_BYTES, FAILURES_DIR: MAX_FAILURE_BYTES}.get(sub,
                                                                                                    MAX_SMALL_BYTES)


def _open_dir(name: str, dir_fd: int | None, rel: str, seen: os.stat_result) -> int:
    """A held descriptor of the directory ``name`` (relative to ``dir_fd`` when given), opened without following a
    link and checked to be the directory ``seen`` described (device and inode)."""

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise EvidenceIngressRefused(rel, [(f"it cannot be opened as a directory without following a link "
                                            f"({type(exc).__name__})")]) from None
    try:
        held = os.fstat(fd)
        if not stat.S_ISDIR(held.st_mode) or (held.st_dev, held.st_ino) != (seen.st_dev, seen.st_ino):
            raise EvidenceIngressRefused(rel, ["it changed between its listing and its opening"])
    except BaseException:                                   # never leak the descriptor (review round 2, LOW-2)
        os.close(fd)
        raise
    return fd


def _scan(fd: int, sub: str, budget: dict[str, int], listed: list[tuple[int, str, str, os.stat_result]],
          folders: list[tuple[str, os.stat_result]]) -> None:
    """List the held directory ``fd`` (the admissible folder ``sub``) by metadata only -- no body is opened here --
    appending each admissible regular file to ``listed`` and each evidence folder of the fit-record folder to
    ``folders``; every entry is counted against :data:`MAX_EVIDENCE_ENTRIES` as it is met (the retained listing holds at
    most that many names) and, in sorted name order (so the first refusal, and a withheld reason, never depends on the
    listing order: review round 2, LOW-3), every admitted size against its kind's limit and
    :data:`MAX_EVIDENCE_BYTES`; anything else is an :class:`EvidenceIngressRefused`."""

    names: list[str] = []
    with os.scandir(fd) as entries:
        for entry in entries:
            budget["entries"] += 1
            if budget["entries"] > MAX_EVIDENCE_ENTRIES:
                raise EvidenceIngressRefused(sub, [(f"the folder holds more than {MAX_EVIDENCE_ENTRIES} entries "
                                                    "(MAX_EVIDENCE_ENTRIES)")])
            names.append(entry.name)
    for name in sorted(names):
        rel = f"{sub}/{name}" if sub else name
        try:
            seen = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except OSError as exc:
            raise EvidenceIngressRefused(rel, [f"its metadata cannot be read ({type(exc).__name__})"]) from None
        if stat.S_ISDIR(seen.st_mode) and not sub and name in EVIDENCE_DIRS:
            folders.append((name, seen))
            continue
        if not stat.S_ISREG(seen.st_mode):
            raise EvidenceIngressRefused(rel, [("it is neither a regular evidence file nor an evidence folder of "
                                                "the fit-record folder (a link, FIFO, socket, device or other "
                                                "folder is never opened or followed)")])
        limit = _evidence_limit(sub, name)
        if limit is None:
            raise EvidenceIngressRefused(rel, [("its name is none of the evidence shapes of its folder; its bytes "
                                                "are not read")])
        if seen.st_size > limit:
            raise EvidenceIngressRefused(rel, [(f"its {seen.st_size} bytes exceed the {limit}-byte limit of its "
                                                "kind; its bytes are not read")])
        budget["bytes"] += seen.st_size
        if budget["bytes"] > MAX_EVIDENCE_BYTES:
            raise EvidenceIngressRefused(rel, [(f"the folder's evidence exceeds {MAX_EVIDENCE_BYTES} bytes in all "
                                                "(MAX_EVIDENCE_BYTES); no body is read")])
        listed.append((fd, name, rel, seen))


def _json_depth(raw: bytes) -> int | None:
    """The container nesting depth of ``raw`` as a JSON document (0: a scalar), counted without recursion and with an
    early stop once beyond :data:`MAX_EVIDENCE_DEPTH`; ``None`` when ``raw`` is not a UTF-8 JSON document (a torn
    partial, for example: nothing downstream parses it into values either); one too deep for the parser itself counts
    as beyond the limit (review round 2, MAJOR-1). Any other ``ValueError`` of the parser (an integer beyond Python's
    int-string digit limit) propagates: the ingress refuses that file (review round 3, MINOR-1)."""

    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):      # not a document; any other ValueError propagates
        return None
    except RecursionError:                                  # deeper than the C parser's own limit
        return MAX_EVIDENCE_DEPTH + 1
    deepest, stack = 0, [(doc, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, (dict, list)):
            deepest = max(deepest, depth)
            if deepest > MAX_EVIDENCE_DEPTH:
                break
            stack.extend((v, depth + 1) for v in (node.values() if isinstance(node, dict) else node))
    return deepest


def _read_held(dir_fd: int, name: str, rel: str, seen: os.stat_result) -> bytes:
    """The bytes of the admitted regular file ``name`` in the held directory ``dir_fd``: opened without following a
    link and without blocking, its held descriptor checked to be the regular file ``seen`` described (device, inode
    and size, all within its limit), read to at most one byte beyond that size and refused unless exactly that size."""

    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_NOCTTY", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        raise EvidenceIngressRefused(rel, [(f"it cannot be opened as a regular file without following a link "
                                            f"({type(exc).__name__})")]) from None
    try:
        held = os.fstat(fd)
        if not stat.S_ISREG(held.st_mode) or (held.st_dev, held.st_ino, held.st_size) != (
                seen.st_dev, seen.st_ino, seen.st_size):
            raise EvidenceIngressRefused(rel, [("it changed between its listing and its read (another file, type or "
                                                "size)")])
        chunks, left = [], held.st_size + 1
        while left > 0:
            chunk = os.read(fd, min(left, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            left -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(fd)
    if len(data) != seen.st_size:
        raise EvidenceIngressRefused(rel, ["it changed while it was read (another size)"])
    return data


def _hold_folder(folder: Path, root: Path) -> int | None:
    """A held descriptor of the fit-record folder, reached from the run root without following a link below it
    (integrator review round 1, MINOR-4): the run root is opened as given, then every component of the folder's
    run-root-relative path is opened relative to the held descriptor of its parent with ``O_DIRECTORY | O_NOFOLLOW``,
    so a link swapped into any ancestor below the run root (``crossfit/<cell>/seed<s>``) or at the folder itself is
    refused, never followed. ``None`` when the run root or a component does not exist (no evidence)."""

    try:
        parts = folder.relative_to(root).parts
    except ValueError:
        raise EvidenceIngressRefused("", [f"the fit-record folder is not below the run root {root}"]) from None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(root, flags)
    except FileNotFoundError:
        return None
    for i, part in enumerate(parts):
        rel = "/".join(parts[:i + 1])
        try:
            nxt = os.open(part, flags | os.O_NOFOLLOW, dir_fd=fd)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise EvidenceIngressRefused(rel if i < len(parts) - 1 else "", [
                f"it cannot be opened as a directory without following a link ({type(exc).__name__})"],
                parent=i < len(parts) - 1) from None
        finally:
            os.close(fd)
        fd = nxt
    return fd


def _evidence_files(folder: Path, root: Path) -> dict[str, bytes]:
    """Every file below the fit-record folder, keyed by its folder-relative POSIX path, through the bounded evidence
    ingress (module docstring; integrator review of 2873a1a, R10): on a platform with held reads
    (:func:`_held_reads_supported`; else ``{}`` when the folder does not exist and a refusal when it does), the folder
    is reached from the run root ``root`` component by component without following a link (:func:`_hold_folder`;
    ``{}`` when it does not exist) and each evidence folder (:data:`EVIDENCE_DIRS`, the only folders admitted) is
    opened relative to it the same way; a first pass lists them by metadata only (:func:`_scan`: names, types, sizes,
    the entry, per-kind and aggregate limits) and a second reads only the admitted files (:func:`_read_held`), in
    sorted path order, each refused when it is a JSON document nested deeper than :data:`MAX_EVIDENCE_DEPTH`
    (:func:`_json_depth`; review round 2, MAJOR-1), so no recursive encoder downstream ever meets an over-deep value.
    Any other entry refuses the whole folder (:class:`EvidenceIngressRefused`) before any body is read; nothing is
    cleaned up. A ``MemoryError`` while listing or reading is refused the same way."""

    if not _held_reads_supported():
        if not os.path.lexists(folder):
            return {}
        raise EvidenceIngressRefused("", [("this platform offers no held, no-follow, non-blocking descriptor reads "
                                           "(O_NOFOLLOW, O_NONBLOCK, O_DIRECTORY, dir_fd and scandir of a "
                                           "descriptor), so no evidence is read: fail closed")])
    fds: list[int] = []
    try:
        held = _hold_folder(Path(folder), Path(root))
        if held is None:
            return {}
        fds.append(held)
        budget, listed, folders = {"entries": 0, "bytes": 0}, [], []
        _scan(fds[0], "", budget, listed, folders)
        for sub, seen in sorted(folders):
            fds.append(_open_dir(sub, fds[0], sub, seen))
            _scan(fds[-1], sub, budget, listed, [])
        files: dict[str, bytes] = {}
        for fd, name, rel, seen in sorted(listed, key=lambda e: e[2]):
            raw = _read_held(fd, name, rel, seen)
            try:
                depth = _json_depth(raw)
            except ValueError as exc:                       # an integer beyond the int-string digit limit, say
                raise EvidenceIngressRefused(rel, [(f"it is not a JSON document within the ingress limits "
                                                    f"({type(exc).__name__}); its values are not used")]) from None
            if depth is not None and depth > MAX_EVIDENCE_DEPTH:
                raise EvidenceIngressRefused(rel, [(f"its JSON nests deeper than the {MAX_EVIDENCE_DEPTH}-level limit "
                                                    "(MAX_EVIDENCE_DEPTH); its values are not used")])
            files[rel] = raw
        return files
    except MemoryError:
        raise EvidenceIngressRefused("", ["the admitted evidence could not be held in memory (MemoryError)"]) \
            from None
    finally:
        for fd in fds:
            os.close(fd)


def _json_or_none(raw: bytes | None) -> Any:
    try:
        return None if raw is None else json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):                    # not UTF-8 JSON, an over-long integer, too deep
        return None


def _started_attempt(rel: str, fid: str) -> str | None:
    """The attempt of ``rel`` when it is a started marker's path of fit ``fid`` (``started/<fid>.<attempt>.json``)."""

    head, tail = f"{STARTED_DIR}/{fid}.", ".json"
    attempt = rel[len(head):-len(tail)] if rel.startswith(head) and rel.endswith(tail) else ""
    return attempt if _ATTEMPT_ID.fullmatch(attempt) else None


def _attempt_start(rel: str) -> str | None:
    """The attempt of ``rel`` when it is an attempt-start witness's path (``attempt_starts/<attempt>.json``)."""

    head, tail = f"{ATTEMPT_STARTS_DIR}/", ".json"
    attempt = rel[len(head):-len(tail)] if rel.startswith(head) and rel.endswith(tail) else ""
    return attempt if _ATTEMPT_ID.fullmatch(attempt) else None


Plan = tuple[dict[str, dict[str, Any]], list[tuple[str, dict[str, dict[str, Any]]]], list[str]]


def _performed_fits(r: Mapping[str, Any], cfg: NonlinearConfig) -> Plan:
    """The network fits a comparator receipt's own values establish as performed (integrator review of 2873a1a, R8),
    independently of any accounting key: ``(expected, undetermined, problems)``. ``expected`` maps each fit name to
    what its record must hold -- its fit key (:func:`~cxr_audit.transition.nonlinear.fit_key`) and, for an inner fit,
    the best epoch the receipt's ``best_epochs`` records (null for a failed fit), for an outer refit the parameters'
    SHA-256 its ``refit_sha256`` records. Per outer fold: an inner fold with a finite score or best epoch was performed
    (every grid point and seed: the maths never stops inside one); one whose every score and best epoch is NE is
    ``undetermined`` (skipped -- no validation row or no observed usable cell -- or every fit failed: the receipt
    cannot tell), with its fits. ``inner_fold_rows`` is never consulted: no check binds it to the inputs (integrator
    review round 1, MAJOR-1), so it cannot exempt a fold. The selected grid point must recompute from the inner scores
    (:func:`~cxr_audit.transition.nonlinear.select_grid_point`) and each seed's refit epochs from its best inner
    epochs; a seed with refit epochs had one outer refit, the others none. The full-train selection recomputes from
    every fold (:func:`~cxr_audit.transition.nonlinear.full_train_selection`): an ``OK`` mapper had one full-train fit
    per seed, an ``NE`` mapper none, and the receipt's ``full_train_mapper`` block must agree. Any contradiction or
    malformed value is a problem: then coverage cannot be established."""

    problems: list[str] = []
    expected: dict[str, dict[str, Any]] = {}
    undetermined: list[tuple[str, dict[str, dict[str, Any]]]] = []
    try:
        settings = settings_from_mapping(r["settings"], cfg)
        seeds, grid, n_q = list(settings.seeds), cfg.grid, cfg.n_inner
        folds = r["folds"]
        if not isinstance(folds, list) or len(folds) != cfg.n_outer:
            return expected, undetermined, [f"the receipt does not hold {cfg.n_outer} outer folds"]
        scores_all, best_all = [], []
        for k, f in enumerate(folds):
            scores, best = _nan_array(f["inner_scores"]), _nan_array(f["best_epochs"])
            if scores.shape != (len(grid), n_q) or best.shape != (len(grid), n_q, len(seeds)):
                problems.append(f"folds[{k}] does not record its inner scores and best epochs in the configured shape")
                continue
            scores_all.append(scores)
            best_all.append(best)
            for q in range(n_q):
                group = {}
                for g, (lr, wd) in enumerate(grid):
                    for si, sd in enumerate(seeds):
                        key = fit_key("inner", k, q, g, lr, wd, sd, settings.max_epochs, True)
                        b = best[g, q, si]
                        group[fit_name(key)] = {"key": key, "best_epoch": float(b) if np.isfinite(b) else None}
                if np.isfinite(scores[:, q]).any() or np.isfinite(best[:, q]).any():
                    expected.update(group)                  # performed: every grid point and seed
                else:                                       # skipped or all failed: the receipt cannot tell
                    undetermined.append((f"inner-k{k}-q{q}", group))
            sel = select_grid_point(scores)[0]
            got = f["selected"]
            if (-1 if got is None else got.get("index") if isinstance(got, Mapping) else None) != sel:
                problems.append(f"folds[{k}].selected does not recompute from its inner scores")
            refit, shas = f["refit_epochs"], f["refit_sha256"]
            if not isinstance(refit, list) or not isinstance(shas, list) or len(refit) != len(seeds) \
                    or len(shas) != len(seeds):
                problems.append(f"folds[{k}] does not record one refit epoch count and refit SHA-256 per seed")
                continue
            for si, sd in enumerate(seeds):
                e = _refit_epochs(best[sel, :, si], settings.refit_epochs) if sel >= 0 else None
                if refit[si] != e or (e is None) != (shas[si] is None):
                    problems.append(f"folds[{k}] seed {sd}: its refit epochs or refit SHA-256 do not recompute from "
                                    "its best inner epochs")
                elif e is not None:
                    key = fit_key("refit", k, None, sel, *grid[sel], sd, e, False)
                    expected[fit_name(key)] = {"key": key, "state_sha256": shas[si]}
        if len(scores_all) == cfg.n_outer:
            sel, _, _, _, refit = full_train_selection(scores_all, best_all, settings.refit_epochs)
            ok = sel >= 0 and all(e is not None for e in refit)
            block = r["full_train_mapper"]
            if not isinstance(block, Mapping) or block.get("status") != ("OK" if ok else "NE") \
                    or block.get("n_extra_fits") != (len(seeds) if ok else 0) \
                    or block.get("refit_epochs") != list(refit):
                problems.append("full_train_mapper does not agree with the full-train selection recomputed from the "
                                "folds")
            elif ok:
                for sd, e in zip(seeds, refit, strict=True):
                    key = fit_key("full", None, None, sel, *grid[sel], sd, e, False)
                    expected[fit_name(key)] = {"key": key}
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"the receipt's folds and selection cannot be read ({type(exc).__name__}: {exc})")
    return expected, undetermined, problems


def _derive_rq2(files: Mapping[str, bytes | None], attempt: str | None, fids: Iterable[str], names: frozenset[str],
                expect: Mapping[str, Any], plan: Plan | None = None) -> tuple[dict[str, Any], list[str]]:
    """The RQ2 runtime accounting (every :data:`RQ2_KEYS` field except ``scope`` and ``fits_dir``) that the
    fit-record evidence ``files`` (folder-relative path: bytes) establishes for ``attempt`` and the fits it passed
    through (``fids``), and every inconsistency found (then the accounting is not admissible). The one derivation the
    stage records before publishing and :func:`check_report` repeats on the bound bytes: a self-asserted class or
    status is never read.

    Coverage (integrator review of 2873a1a, R8): with an attempt, ``plan`` (:func:`_performed_fits` of the receipt's
    values, never of the accounting) gives the fits that must be bound; an undetermined inner fold becomes required
    once any of its fits is bound, and stays ``unestablished`` (``FIT_COVERAGE_UNESTABLISHED``, ``NE``) otherwise. A
    required fit that is not bound, a bound fit that is not required, a record whose fit key, best epoch or refit
    parameters differ from the receipt's, or a plan problem is an inconsistency: the accounting is never admitted, so
    no subset of a unit's fits yields a number.

    Per fit: its record (bound to the fit and to ``expect``'s unit, mode, settings and inputs), its started markers by
    attempt and its timing sidecar (bound to the record's bytes and a marker's attempt), each by SHA-256; its class
    ``fitted`` (started only by ``attempt``), ``restarted`` (by ``attempt`` and an earlier one) or ``reused`` (not by
    ``attempt``), a trained fit needing ``attempt``'s sidecar. Attempt-start witnesses (R9) are bound by SHA-256 in
    ``attempt_starts``: this attempt's must exist (else ``ATTEMPT_START_UNWITNESSED``) and any earlier one makes the
    unit ``NE`` (``EARLIER_ATTEMPT_STARTED``: that attempt's timed ridge or setup work is lost, ``UNMEASURED``); a
    file of an earlier attempt's witness name that does not verify as one stays ``other`` (``NE``), while this
    attempt's own one is an inconsistency (integrator review round 1, MINOR-1). Every other file is ``other``.
    ``MEASURED`` needs an attempt, at least one fit, every fit ``fitted``, complete coverage, this attempt's witness
    only and no other file; else ``NE`` with every :data:`RQ2_REASONS` code that applies.
    ``diagnostic`` keeps the counts, the cumulative lost starts (``UNMEASURED`` seconds), the earlier attempt starts
    (``UNMEASURED`` seconds) and the sidecar seconds per measuring attempt -- components, never a total."""

    errors: list[str] = []
    fits: dict[str, dict[str, Any]] = {}
    claimed: set[str] = set()
    unit_sha: set[Any] = set()
    by_attempt: dict[str, list[float]] = {}
    lost = absent = 0
    bound = set(fids)
    required: dict[str, dict[str, Any]] = {}
    unestablished: list[str] = []
    if attempt is not None and plan is None:
        errors.append("no performed-fit plan establishes the unit's runtime coverage")
    elif attempt is not None:
        expected, undetermined, problems = plan
        errors += [f"runtime coverage cannot be established: {p}" for p in problems]
        required = dict(expected)
        for label, group in undetermined:
            if bound & set(group):
                required.update(group)
            else:
                unestablished.append(label)
        missing = sorted(set(required) - bound)
        if missing:
            errors.append(f"runtime coverage is incomplete: the receipt's folds, selection and full-train block "
                          f"establish {len(missing)} performed fit(s) the accounting does not bind "
                          f"({', '.join(missing[:3])}{', ...' if len(missing) > 3 else ''})")
        errors += [f"runtime coverage does not match the receipt: {fid} is bound, but the receipt establishes no such "
                   "performed fit" for fid in sorted(bound - set(required))]
    for fid in sorted(bound):
        rec_rel, tim_rel = f"{fid}.json", f"{TIMING_DIR}/{fid}.json"
        raw, rec = files.get(rec_rel), _json_or_none(files.get(rec_rel))
        if fid not in names or raw is None or not isinstance(rec, dict) or rec.get("fit_id") != fid \
                or not isinstance(rec.get("identity"), dict):
            errors.append(f"{rec_rel} is not a fit record of one of this unit's fits")
            continue
        ident, rec_sha = rec["identity"], sha256_bytes(raw)
        unit_sha.add(sha256_json({k: ident.get(k) for k in UNIT_IDENTITY_KEYS}))
        differ = [k for k in ("unit", "synthetic", "settings", "inputs")
                  if canonical_json(ident.get(k)) != canonical_json(expect.get(k))]
        if differ:
            errors.append(f"{rec_rel} records another {', '.join(differ)} than this receipt")
        spec = required.get(fid)
        if spec is not None:                                # bound to the performed fit the receipt establishes
            out = rec.get("outputs") if isinstance(rec.get("outputs"), dict) else {}
            if canonical_json(ident.get("fit")) != canonical_json(spec["key"]):
                errors.append(f"{rec_rel} records another fit key than the performed fit the receipt establishes")
            if "best_epoch" in spec and spec["best_epoch"] != (
                    None if out.get("failed") is True else float(out["best_epoch"])
                    if type(out.get("best_epoch")) is int else math.nan):
                errors.append(f"{rec_rel} records another best epoch than the receipt's best_epochs")
            if "state_sha256" in spec and out.get("state_sha256") != spec["state_sha256"]:
                errors.append(f"{rec_rel} holds other parameters than the receipt's refit_sha256")
        started: dict[str, str] = {}
        for rel in files:
            a = _started_attempt(rel, fid)
            if a is None:
                continue
            doc = _json_or_none(files[rel])
            if files[rel] is None or not isinstance(doc, dict) or (doc.get("fit_id"), doc.get("attempt")) != (fid, a):
                errors.append(f"{rel} is not the started marker its name says")
                continue
            started[a] = sha256_bytes(files[rel])
            unit_sha.add(doc.get("unit_identity_sha256"))
            claimed.add(rel)
        timing = _json_or_none(files.get(tim_rel)) if tim_rel in files else None
        seconds = timing.get("seconds") if isinstance(timing, dict) else None
        if tim_rel in files:
            claimed.add(tim_rel)
            if files[tim_rel] is None or not isinstance(timing, dict) or timing.get("fit_id") != fid \
                    or timing.get("record_sha256") != rec_sha or timing.get("attempt") not in started \
                    or type(seconds) is not float or not math.isfinite(seconds) or seconds < 0:
                errors.append(f"{tim_rel} does not time this record in an attempt that started it")
                timing = None
            else:
                unit_sha.add(timing.get("unit_identity_sha256"))
        cls = ("restarted" if len(started) > 1 else "fitted") if attempt in started else "reused"
        measured_by = timing["attempt"] if timing is not None else None
        if cls != "reused" and measured_by != attempt:
            errors.append(f"{fid} was trained in attempt {attempt} without that attempt's timing sidecar")
        earlier = [a for a in started if a != attempt]
        lost += (len(earlier) if cls == "restarted" else 0 if cls == "fitted" else
                 max(0, len(earlier) - 1) if measured_by is None else sum(a != measured_by for a in earlier))
        if timing is None:
            absent += 1
        else:
            by_attempt.setdefault(measured_by, []).append(seconds)
        claimed.add(rec_rel)
        fits[fid] = {"class": cls, "record_sha256": rec_sha, "started": dict(sorted(started.items())),
                     "timing_sha256": sha256_bytes(files[tim_rel]) if timing is not None else None}
    starts: dict[str, str] = {}
    for rel in files:
        a = _attempt_start(rel)
        if a is None:
            continue
        doc = _json_or_none(files[rel])
        if not isinstance(doc, dict) or sorted(doc) != sorted(FIT_ATTEMPT_START_KEYS) \
                or (doc["schema"], doc["stage"], doc["component"], doc["attempt"]) != (
                    FIT_ATTEMPT_START_SCHEMA, "S12", FIT_ATTEMPT_START_COMPONENT, a) \
                or not isinstance(doc["unit_identity_sha256"], str) or not is_sha256(doc["unit_identity_sha256"]) \
                or files[rel] != receipt_bytes(doc):
            if a == attempt:                                # this attempt's own witness must verify
                errors.append(f"{rel} is not the attempt-start witness its name says")
            continue                                        # an earlier one stays ``other``: NE, never an error
        starts[a] = sha256_bytes(files[rel])
        claimed.add(rel)
        if a == attempt:                                    # an earlier attempt's identity may differ: still NE
            unit_sha.add(doc["unit_identity_sha256"])
    earlier = [a for a in starts if a != attempt]
    if len(unit_sha) > 1:
        errors.append("the bound evidence belongs to more than one unit identity")
    other = {rel: None if raw is None else sha256_bytes(raw) for rel, raw in files.items() if rel not in claimed}
    n = {c: sum(v["class"] == c for v in fits.values()) for c in FIT_CLASSES}
    present = {"FIT_EVIDENCE_UNAVAILABLE": attempt is None or not fits, "RESUMED_FIT_RESTARTED": n["restarted"] > 0,
               "RESUMED_FIT_REUSED": n["reused"] > 0, "TIMING_SIDECAR_ABSENT": absent > 0,
               "EARLIER_ATTEMPT_EVIDENCE": bool(other), "EARLIER_ATTEMPT_STARTED": bool(earlier),
               "ATTEMPT_START_UNWITNESSED": attempt is not None and attempt not in starts,
               "FIT_COVERAGE_UNESTABLISHED": bool(unestablished),
               RQ2_WITHHELD: False}                     # only the producer's withheld accounting carries it
    reasons = [code for code in RQ2_REASONS if present[code]]
    return {"status": RQ2_NE if reasons else RQ2_MEASURED, "reason": reasons[0] if reasons else None,
            "reasons": reasons, "attempt": attempt, "unit_identity_sha256": next(iter(unit_sha), None)
            if len(unit_sha) == 1 else None, "fits": fits, "other": dict(sorted(other.items())),
            "attempt_starts": dict(sorted(starts.items())),
            "coverage": None if attempt is None else {"expected": len(required), "bound": len(bound & set(required)),
                                                      "unestablished": unestablished},
            "diagnostic": {"clock": FIT_CLOCK, "n_fits": len(fits), "n_fitted": n["fitted"],
                           "n_restarted": n["restarted"], "n_reused": n["reused"], "n_timing_absent": absent,
                           "unmeasured_seconds": UNMEASURED if absent else None, "lost_starts": lost,
                           "lost_seconds": UNMEASURED if lost else None, "earlier_attempt_starts": len(earlier),
                           "earlier_attempt_seconds": UNMEASURED if earlier else None,
                           "sidecar_seconds_by_attempt": {a: math.fsum(s) for a, s in sorted(by_attempt.items())}}
            }, errors


def _no_evidence_accounting() -> dict[str, Any]:
    """The accounting of a report built without a fit store: ``NE``, ``FIT_EVIDENCE_UNAVAILABLE``, nothing bound."""

    block, _ = _derive_rq2({}, None, (), frozenset(), {})
    return {**block, "scope": RQ2_SCOPE, "fits_dir": None}


def _withheld_accounting(attempt: str, fits_dir: str, why: str) -> dict[str, Any]:
    """The accounting of an attempt whose runtime evidence could not be read within the bounded ingress or did not
    establish complete coverage (integrator review round 1, MINOR-1 and MINOR-2): ``NE``
    (:data:`RQ2_WITHHELD`), nothing bound, ``why`` kept in the diagnostic. The receipt still publishes its non-runtime
    results; :func:`check_report` verifies this exact form without reading the folder, and no number comes from it."""

    block, _ = _derive_rq2({}, None, (), frozenset(), {})
    return {**block, "status": RQ2_NE, "reason": RQ2_WITHHELD, "reasons": [RQ2_WITHHELD], "attempt": attempt,
            "diagnostic": {**block["diagnostic"], "withheld": why}, "scope": RQ2_SCOPE, "fits_dir": fits_dir}


class FitStore:
    """The durable per-fit records of one unit (module docstring, durable per-fit resume): the ``fit`` hook of
    :func:`~cxr_audit.transition.nonlinear.compare_nonlinear` and
    :func:`~cxr_audit.transition.nonlinear.fit_full_train_mapper`. ``identity`` is the unit's
    (:func:`fit_unit_identity`) and ``names`` every fit name of the unit (:func:`unit_fit_names`). One store is one
    attempt (:func:`new_attempt_id`); its started markers and timing sidecars are runtime evidence only."""

    def __init__(self, layout: Layout, cell: str, seed: int, identity: Mapping[str, Any], names: Iterable[str]):
        self.root, self.folder = layout.root, fits_dir(layout, cell, seed)
        self.identity, self.names = _plain(identity), frozenset(names)
        self.identity_sha256 = sha256_json(self.identity)
        self.attempt_id, self.t0 = new_attempt_id(), time.perf_counter()
        self.ledger: dict[str, dict[str, Any]] = {}
        self._starts: dict[str, list[tuple[str, str]]] = {}     # fit: (earlier attempt, its fit identity SHA-256)
        self._timing: dict[str, dict[str, Any]] = {}           # fit: its verified timing sidecar
        self._created: set[str] = set()                        # the markers and sidecars this attempt created
        self._begun = False                                    # whether this attempt wrote its start witness

    def begin(self) -> None:
        """The attempt-start witness ``attempt_starts/<attempt>.json`` (:data:`FIT_ATTEMPT_START_SCHEMA`: the attempt,
        the unit identity's SHA-256, the UTC time), created exclusively (synced bytes linked into place) after
        :meth:`verify_existing` and before :func:`~cxr_audit.transition.nonlinear.compare_nonlinear` is entered, so
        before the first timed ridge fit, set-up or network fit of this attempt (integrator review of 2873a1a, R9).
        A later attempt that finds it derives ``EARLIER_ATTEMPT_STARTED`` (``NE``): this attempt's timed work is lost
        unless this attempt itself publishes. It is never overwritten, moved or deleted, never enters a fit's
        identity, reuse or any output, and covers a process interruption logically; that its bytes survive a power cut
        is not established beyond the file and directory syncs :func:`~cxr_audit.cloud.wave_journal.create_exclusive`
        issues."""

        from cxr_audit.provenance.status import utc_now

        self._create(ATTEMPT_STARTS_DIR, f"{self.attempt_id}.json", {
            "schema": FIT_ATTEMPT_START_SCHEMA, "stage": "S12", "component": FIT_ATTEMPT_START_COMPONENT,
            "attempt": self.attempt_id, "unit_identity_sha256": self.identity_sha256, "started_utc": utc_now()})
        self._begun = True

    def verify_existing(self) -> None:
        """Before any fit, every entry of the folder: a private partial (a dot name) and the failure, attempt and
        attempt-start folders are kept and not read here; every other entry must be a verified record
        (:func:`_read_fit`) of one of the unit's fits whose unit identity equals the run's, else
        :class:`FitRecordRefused`; then every started marker
        and timing sidecar (:meth:`_verify_evidence`), else :class:`FitEvidenceRefused`."""

        if self.folder.is_symlink() or (self.folder.exists() and not self.folder.is_dir()):
            raise FitRecordRefused("", ["the fit-record folder is not a directory"])
        if not self.folder.is_dir():
            return
        records: dict[str, str] = {}
        for entry in sorted(self.folder.iterdir()):
            if entry.name.startswith(".") or (entry.name in EVIDENCE_DIRS and entry.is_dir()
                                              and not entry.is_symlink()):
                continue
            fid = entry.name.removesuffix(".json")
            if not entry.name.endswith(".json") or fid not in self.names:
                raise FitRecordRefused(entry.name, ["not a fit record of this unit's folds, grid and seeds"])
            doc, _, records[fid] = _read_fit(entry, fid)
            differ = _differences(doc["identity"], self.identity, UNIT_IDENTITY_KEYS)
            if differ:
                raise FitRecordRefused(entry.name, [f"its identity differs from this run's in {', '.join(differ)}"])
        self._verify_evidence(records)

    def _evidence(self, sub: str, schema: str, component: str, keys: Sequence[str]
                  ) -> Iterable[tuple[Path, dict[str, Any]]]:
        folder = self.folder / sub
        if not folder.is_dir():                             # any non-folder at this name is refused as a record
            return
        for entry in sorted(folder.iterdir()):
            if not entry.name.startswith(".") and f"{sub}/{entry.name}" not in self._created:   # partials are kept
                yield entry, _read_evidence(entry, f"{sub}/{entry.name}", schema, component, keys)

    def _bound(self, entry: Path, doc: Mapping[str, Any], want: str) -> list[str]:
        """What binds a marker or sidecar to this unit: its name (``want``), one of the unit's fits, an attempt
        identifier and this run's unit identity."""

        problems = []
        if entry.name != want:
            problems.append(f"it is not bound to its name (it records {doc['fit_id']!r} of attempt {doc['attempt']!r})")
        if doc["fit_id"] not in self.names:
            problems.append("it names no fit of this unit's folds, grid and seeds")
        if not _ATTEMPT_ID.fullmatch(doc["attempt"]):
            problems.append("its attempt is not an attempt identifier")
        if doc["unit_identity_sha256"] != self.identity_sha256:
            problems.append("it belongs to another unit identity than this run's")
        return problems

    def _verify_evidence(self, records: Mapping[str, str]) -> None:
        """Every started marker (bound to its name, unit and attempt, with a fit identity SHA-256, and not claiming this
        attempt unless this attempt created it), then every timing sidecar (bound likewise, finite non-negative
        seconds of :data:`FIT_CLOCK`, the SHA-256 of its fit's record in ``records``, and a started marker of the
        attempt it names), kept for the fits of this attempt; else :class:`FitEvidenceRefused`."""

        starts: dict[str, list[tuple[str, str]]] = {}
        for entry, doc in self._evidence(STARTED_DIR, FIT_STARTED_SCHEMA, FIT_STARTED_COMPONENT, FIT_STARTED_KEYS):
            problems = self._bound(entry, doc, f"{doc['fit_id']}.{doc['attempt']}.json")
            if not is_sha256(doc["fit_identity_sha256"]) or not isinstance(doc["started_utc"], str):
                problems.append("its fit identity SHA-256 or start time is malformed")
            if doc["attempt"] == self.attempt_id:
                problems.append("it claims this attempt, which did not create it")
            if problems:
                raise FitEvidenceRefused(f"{STARTED_DIR}/{entry.name}", problems)
            starts.setdefault(doc["fit_id"], []).append((doc["attempt"], doc["fit_identity_sha256"]))
        timing: dict[str, dict[str, Any]] = {}
        for entry, doc in self._evidence(TIMING_DIR, FIT_TIMING_SCHEMA, FIT_TIMING_COMPONENT, FIT_TIMING_KEYS):
            fid, seconds = doc["fit_id"], doc["seconds"]
            problems = self._bound(entry, doc, f"{fid}.json")
            if type(seconds) is not float or not math.isfinite(seconds) or seconds < 0 or doc["clock"] != FIT_CLOCK:
                problems.append(f"its seconds are not a finite non-negative float of the clock {FIT_CLOCK!r}")
            if fid not in records:
                problems.append("no fit record of its fit exists")
            elif records[fid] != doc["record_sha256"]:
                problems.append("it times other bytes than its fit's record")
            if doc["attempt"] not in [a for a, _ in starts.get(fid, ())]:
                problems.append("no started marker of the attempt it names exists for its fit")
            if problems:
                raise FitEvidenceRefused(f"{TIMING_DIR}/{entry.name}", problems)
            timing[fid] = {"attempt": doc["attempt"], "seconds": seconds, "record_sha256": doc["record_sha256"]}
        self._starts, self._timing = starts, timing

    def _create(self, sub: str, name: str, doc: Mapping[str, Any]) -> None:
        """One started marker or timing sidecar, created exclusively; one that another writer created at its path is
        refused and preserved."""

        from cxr_audit.cloud.wave_journal import create_exclusive

        try:
            create_exclusive(self.folder / sub / name, jsonable(doc))
        except FileExistsError:
            raise FitEvidenceRefused(f"{sub}/{name}", ["another writer created it at the path this attempt writes"]) \
                from None
        self._created.add(f"{sub}/{name}")

    def __call__(self, key: Mapping[str, Any], arrays: Mapping[str, Any],
                 train: Callable[[], TrainedNet]) -> TrainedNet:
        """The fit ``key``: its verified record when one exists and its whole identity equals this run's (``reused``),
        else ``train()`` after its started marker (``fitted``, or ``restarted`` when an earlier attempt started it),
        recorded once (created exclusively, read back byte for byte), timed in its sidecar and returned as its record
        holds it; an exception inside the fit or its write leaves a failure record and propagates."""

        from cxr_audit.cloud.wave_journal import create_exclusive
        from cxr_audit.provenance.status import utc_now

        fid = fit_name(key)
        path = self.folder / f"{fid}.json"
        rel = path.relative_to(self.root).as_posix()
        identity = {**self.identity, **_plain({"fit": dict(key), "rng": rng_identity(key["seed"]),
                                               "arrays": {n: array_sha256(a) for n, a in sorted(arrays.items())}})}
        fit_sha = sha256_json(identity)
        found = path.exists() or path.is_symlink()
        if found:
            doc, net, sha = _read_fit(path, fid)
            differ = _differences(doc["identity"], identity, FIT_IDENTITY_KEYS)
            if differ:
                raise FitRecordRefused(path.name, [f"its identity differs from this run's in {', '.join(differ)}"])
        earlier = sorted(self._starts.get(fid, ()))
        foreign = [a for a, s in earlier if s != fit_sha]
        if foreign:
            raise FitEvidenceRefused(f"{STARTED_DIR}/{fid}.{foreign[0]}.json",
                                     [f"its fit identity differs from this run's (started by attempt(s) {foreign})"])
        starts = [a for a, _ in earlier]
        if found:
            timing = self._timing.get(fid)
            if timing is not None and timing["record_sha256"] != sha:
                raise FitEvidenceRefused(f"{TIMING_DIR}/{fid}.json", ["it times other bytes than the record reused"])
            self.ledger[fid] = _ledger_entry(rel, sha, "reused", starts, timing)
            return net
        self._create(STARTED_DIR, f"{fid}.{self.attempt_id}.json", {
            "schema": FIT_STARTED_SCHEMA, "stage": "S12", "component": FIT_STARTED_COMPONENT, "fit_id": fid,
            "attempt": self.attempt_id, "unit_identity_sha256": self.identity_sha256, "fit_identity_sha256": fit_sha,
            "started_utc": utc_now()})
        t0 = time.perf_counter()
        try:
            net = train()
            if net.rng_state is None or sha256_json(net.rng_state) != identity["rng"]["initial_state_sha256"]:
                raise ContractError(f"{fid}: the fit did not start from the generator its identity records "
                                    f"({identity['rng']}); nothing was recorded")
            doc = fit_document(fid, identity, net)
            try:
                create_exclusive(path, doc)
            except FileExistsError:
                pass                                        # kept only when byte for byte this record (below)
        except BaseException as exc:                        # an interrupted or failed fit: evidence, then re-raised
            self._record_failure(fid, identity, exc)
            raise
        seconds = time.perf_counter() - t0
        try:
            same = path.read_bytes() == receipt_bytes(doc)
        except OSError:
            same = False
        if not same:
            raise FitRecordRefused(path.name, ["another record exists at this path or it did not read back as written"])
        _, net, sha = _read_fit(path, fid)                  # the fit as its record holds it, as a reuse reads it
        timing = {"attempt": self.attempt_id, "seconds": seconds, "record_sha256": sha}
        self._create(TIMING_DIR, f"{fid}.json", {"schema": FIT_TIMING_SCHEMA, "stage": "S12",
                                                 "component": FIT_TIMING_COMPONENT, "fit_id": fid,
                                                 "unit_identity_sha256": self.identity_sha256, "clock": FIT_CLOCK,
                                                 **timing})
        self.ledger[fid] = _ledger_entry(rel, sha, "restarted" if starts else "fitted", starts, timing)
        return net

    def _record_failure(self, fid: str, identity: Mapping[str, Any], exc: BaseException) -> None:
        """The failure record of ``fid``: its error's message is stored truncated to
        :data:`MAX_FAILURE_MESSAGE_CHARS` characters (its full length named), so the record stays within
        :data:`MAX_FAILURE_BYTES` and the evidence ingress never refuses it; the exception itself propagates whole."""

        from cxr_audit.cloud.wave_journal import create_exclusive
        from cxr_audit.provenance.status import utc_now

        message = str(exc)
        if len(message) > MAX_FAILURE_MESSAGE_CHARS:
            message = f"{message[:MAX_FAILURE_MESSAGE_CHARS]} [truncated from {len(message)} characters]"
        doc = jsonable({"schema": FIT_FAILURE_SCHEMA, "stage": "S12", "component": FIT_FAILURE_COMPONENT,
                        "fit_id": fid, "identity": identity, "error": {"type": type(exc).__name__,
                                                                       "message": message},
                        "recorded_utc": utc_now(), "lifecycle": FIT_LIFECYCLE})
        for n in itertools.count(1):
            try:
                create_exclusive(self.folder / FAILURES_DIR / f"{fid}.failure-{n}.json", doc)
                return
            except FileExistsError:
                continue                                    # an earlier failure record stays
            except OSError as err:                          # the failure itself still propagates, saying so
                exc.add_note(f"the failure record of {fid} could not be written ({type(err).__name__}: {err})")
                return

    def _preserved(self) -> dict[str, list[dict[str, Any]]]:
        """Every private partial (a dot name) and failure record in the unit's fit-record folders, read only."""

        out: dict[str, list[dict[str, Any]]] = {"partials": [], "failures": []}
        for folder in (self.folder, *(self.folder / d for d in EVIDENCE_DIRS)):
            if not folder.is_dir() or folder.is_symlink():
                continue
            for p in sorted(folder.iterdir()):
                kind = "partials" if p.name.startswith(".") else "failures" if folder.name == FAILURES_DIR else None
                if kind and p.is_file() and not p.is_symlink():
                    data = p.read_bytes()
                    out[kind].append({"path": p.relative_to(self.root).as_posix(), "bytes": len(data),
                                      "sha256": sha256_bytes(data)})
        return out

    def runtime(self) -> dict[str, Any]:
        """The attempt's runtime accounting (module docstring): the seconds of the fits fitted and restarted in this
        attempt; the restarted count with cumulative lost starts, including earlier attempts of later-reused fits
        (their partial time is ``UNMEASURED``); the reused
        fits' sidecar seconds per measuring attempt and the count without a sidecar (``UNMEASURED``, never zero); this
        attempt's own wall clock from the store's creation; and ``rq2_runtime``:
        :data:`RESUMED_RUNTIME_PENDING_RULING` when any fit was reused or restarted, else :data:`UNRESUMED_RUNTIME`."""

        by = {c: [v for v in self.ledger.values() if v["class"] == c] for c in FIT_CLASSES}
        measured = [v for v in by["reused"] if v["seconds"] is not None]
        per_attempt: dict[str, list[float]] = {}
        for v in measured:
            per_attempt.setdefault(v["measured_by"], []).append(v["seconds"])
        unmeasured = len(by["reused"]) - len(measured)
        resumed = bool(by["reused"] or by["restarted"])
        # A completed record accounts for one start. Without its sidecar we cannot identify the completing attempt,
        # but all except one of its earlier starts were lost. With a sidecar exclude only its measuring attempt.
        lost_starts = sum(len(v["earlier_starts"]) for v in by["restarted"]) + sum(
            max(0, len(v["earlier_starts"]) - 1) if v["measured_by"] is None else
            sum(a != v["measured_by"] for a in v["earlier_starts"]) for v in by["reused"])
        return {"clock": FIT_CLOCK, "attempt_wall_clock_seconds": time.perf_counter() - self.t0,
                "fitted": {"n": len(by["fitted"]), "seconds": math.fsum(v["seconds"] for v in by["fitted"])},
                "restarted": {"n": len(by["restarted"]), "seconds": math.fsum(v["seconds"] for v in by["restarted"]),
                              "lost_starts": lost_starts,
                              "lost_seconds": UNMEASURED if lost_starts else None},
                "reused": {"n": len(by["reused"]), "n_measured": len(measured), "n_unmeasured": unmeasured,
                           "seconds_by_attempt": {a: math.fsum(s) for a, s in sorted(per_attempt.items())},
                           "unmeasured_seconds": UNMEASURED if unmeasured else None},
                "resumed": resumed, "rq2_runtime": RESUMED_RUNTIME_PENDING_RULING if resumed else UNRESUMED_RUNTIME,
                "note": RUNTIME_NOTE}

    def rq2_accounting(self, plan: Plan) -> dict[str, Any]:
        """The RQ2 runtime accounting the comparator receipt carries (:data:`RQ2_KEY`), prepared once every fit has
        completed and before any output is published: :func:`_derive_rq2` over every file already in the fit-record
        folder, read through the bounded evidence ingress (:func:`_evidence_files`; an immutable inventory: none is
        rewritten or removed, and nothing is added before the comparator receipt), for this attempt, its ledger and
        ``plan`` (:func:`_performed_fits` of the receipt's own values), plus ``scope`` and ``fits_dir``. Runtime
        evidence that cannot be read within the bounded ingress (an inadmissible entry such as a host-written
        ``desktop.ini``, a link, an oversized or too deeply nested file, a link in the folder's path below the run root,
        no held-read capability (any platform but Linux), a ``MemoryError`` or ``RecursionError``, an unreadable
        folder) withholds only the runtime (:func:`_withheld_accounting`, ``NE``): the unit still publishes its
        non-runtime results (integrator review round 1, MINOR-1 and MINOR-2). A folder that does not establish this
        attempt's ledger (another writer during the attempt), its unit identity or its own start witness is refused with
        :class:`FitEvidenceRefused` before anything is published; only once those checks pass does evidence that
        establishes incomplete coverage, and nothing else, withhold the runtime as well (review round 2, LOW-1)."""

        fits_rel = self.folder.relative_to(self.root).as_posix()
        try:
            files = _evidence_files(self.folder, self.root)
            block, errors = _derive_rq2(files, self.attempt_id, self.ledger, self.names, self.identity, plan)
        except (EvidenceIngressRefused, OSError, MemoryError, RecursionError) as exc:
            why = str(exc) if isinstance(exc, EvidenceIngressRefused) else \
                f"{FITS_DIR} cannot be read ({type(exc).__name__})"
            return _withheld_accounting(self.attempt_id, fits_rel, why)
        coverage = [e for e in errors if e.startswith("runtime coverage")]
        errors = [e for e in errors if not e.startswith("runtime coverage")]
        if not errors and {f: (v["class"], v["record_sha256"]) for f, v in block["fits"].items()} != {
                f: (v["class"], v["sha256"]) for f, v in self.ledger.items()}:
            errors.append("the classes or record bytes it establishes differ from this attempt's ledger")
        if not errors and block["fits"] and block["unit_identity_sha256"] != self.identity_sha256:
            errors.append("its evidence belongs to another unit identity than this run's")
        if not errors and self._begun and self.attempt_id not in block["attempt_starts"]:
            errors.append("this attempt's start witness is missing from the folder")
        if errors:                                          # integrity first: never masked by a coverage finding
            raise FitEvidenceRefused("", errors + coverage)
        if coverage:
            return _withheld_accounting(self.attempt_id, fits_rel, "; ".join(coverage))
        return {**block, "scope": RQ2_SCOPE, "fits_dir": fits_rel}

    def write_attempt(self, outputs: Mapping[str, bytes], published: Mapping[str, bool] | None = None) -> Path:
        """The attempt receipt, once every fit has completed, the inputs have been rechecked and the ``outputs`` are
        published (``published``: whether this attempt created each; ``False`` when a byte-identical one was already
        there): the attempt identifier, every fit of this attempt's ledger with its record's SHA-256, class, seconds
        and measuring attempt, the runtime accounting (:meth:`runtime`), the partials and failure records preserved
        and the outputs' SHA-256; created exclusively as the first free ``attempts/attempt-<n>.json``, never
        overwriting an earlier attempt's."""

        from cxr_audit.cloud.wave_journal import create_exclusive

        fits = {fid: dict(v) for fid, v in sorted(self.ledger.items())}
        count = {c: sum(v["class"] == c for v in fits.values()) for c in FIT_CLASSES}
        doc = {"schema": FIT_ATTEMPT_SCHEMA, "stage": "S12", "component": FIT_ATTEMPT_COMPONENT,
               "attempt_id": self.attempt_id, "unit": self.identity["unit"], "synthetic": self.identity["synthetic"],
               "identity": self.identity, "identity_sha256": self.identity_sha256, "lifecycle": FIT_LIFECYCLE,
               "fits": fits, "n_fits": len(fits), "n_reused": count["reused"], "n_fitted": count["fitted"],
               "n_restarted": count["restarted"], "runtime": self.runtime(), "preserved": self._preserved(),
               "outputs": {k: sha256_bytes(v) for k, v in sorted(outputs.items())},
               "published": {k: bool(v) for k, v in sorted((published or {}).items())}}
        for n in itertools.count(1):
            path = self.folder / ATTEMPTS_DIR / f"attempt-{n}.json"
            try:
                create_exclusive(path, jsonable({**doc, "attempt": n}))
                return path
            except FileExistsError:
                continue                                    # an earlier attempt's receipt stays


def _s12_receipt(r: Mapping[str, Any], layout: Layout, cell: str, seed: int) -> tuple[Any, str]:
    """The bound S12 receipt parsed from exactly the bytes whose SHA-256 ``r`` records, or ``None`` and why not."""

    inputs = r.get("inputs")
    ref = inputs.get("transition_fit") if isinstance(inputs, Mapping) else None
    try:
        data = receipt_path(layout, cell, seed).read_bytes()
    except OSError:
        return None, "missing"
    if not isinstance(ref, Mapping) or sha256_bytes(data) != ref.get("sha256"):
        return None, "not the bytes the receipt binds"
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, "not valid JSON"
    return (doc, "") if isinstance(doc, Mapping) else (None, "not a JSON object")


def _check_targets(what: str, targets: Any, kinds: Any, transforms: Any, r: Mapping[str, Any], layout: Layout,
                   cell: str, seed: int, t: Any, registry: Any, problems: list[str]) -> Mapping[str, Any] | None:
    """``what``'s recorded ordered targets and kinds (and its target ``transforms`` unless ``None``) against the
    authority they must have been fitted on (integrator finding R5): the registry's transition targets
    (:func:`target_authority`), the targets of the bound S12 receipt (parsed from the bytes ``r`` binds; returned) and
    the kinds of the bound full-train transition ``t``. A difference is refused; the recorded values are never
    repaired."""

    import yaml

    try:
        names, want_kinds, want_transforms = target_authority(registry)
    except (ContractError, OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:   # never a raw crash
        problems.append(f"the registry's transition targets cannot be read ({type(exc).__name__}: {exc})")
    else:
        if targets != names:
            problems.append(f"{what} targets {targets!r} are not the registry's transition targets {names!r} in order")
        if kinds != want_kinds:
            problems.append(f"{what} kinds {kinds!r} are not the registry's target kinds {want_kinds!r}")
        if transforms is not None and transforms != want_transforms:
            problems.append(f"{what} target transforms {transforms!r} are not the registry's {want_transforms!r}")
    s12, why = _s12_receipt(r, layout, cell, seed)
    if s12 is None:
        problems.append(f"{what} targets cannot be verified against the bound S12 receipt {RECEIPT} ({why})")
    elif s12.get("targets") != targets:
        problems.append(f"{what} targets differ from the bound S12 receipt's {s12.get('targets')!r}")
    if t is not None and kinds != list(t.scaling.kinds):
        problems.append(f"{what} kinds differ from the bound full-train transition's {list(t.scaling.kinds)!r}")
    return s12


def _check_artifact(a: Any, r: Mapping[str, Any], layout: Layout, cell: str, seed: int, cfg: NonlinearConfig,
                    problems: list[str], registry: Any = None) -> None:
    """The mapper artifact against its receipt: exactly its fields, the same identity, status, settings hash,
    selection and seeds, every duplicated settings tag (``n_train_rows``, ``seed_combination``, ``bool_error``,
    ``architecture``) equal to the receipt's validated settings and the configured architecture, every array and
    network hash recomputed, one network per seed when ``OK`` (none when ``NE``) with the layer shapes of the
    architecture; and its science bound to its authority (integrator finding R5): the ordered targets, kinds and
    target transforms (:func:`_check_targets`), the complete target scaling (exactly, field by field), the
    coordinates and the fitted targets of the bound ``T``."""

    if not isinstance(a, Mapping) or sorted(a) != sorted(MAPPER_KEYS):
        problems.append(f"{MAPPER_NAME} must hold exactly the fields {sorted(MAPPER_KEYS)} (no missing or extra field)")
        return
    settings = r.get("settings") if isinstance(r.get("settings"), Mapping) else {}
    for key, want in (("schema", MAPPER_SCHEMA), ("stage", "S12"), ("component", MAPPER_COMPONENT),
                      ("decision", DECISION), ("rule", dict(FULL_TRAIN_RULE)), ("cell", r.get("cell")),
                      ("seed", r.get("seed")), ("status", r.get("status")), ("reason", r.get("reason")),
                      ("settings_sha256", r.get("settings_sha256")),
                      ("selected", (r.get("selection") or {}).get("selected")),
                      ("refit_epochs", (r.get("selection") or {}).get("refit_epochs")),
                      ("seeds", settings.get("seeds")), ("n_train_rows", r.get("n_train_rows")),
                      ("seed_combination", settings.get("seed_combination")),
                      ("bool_error", settings.get("bool_error")),
                      ("architecture", {"hidden": list(cfg.hidden), "activation": cfg.activation,
                                        "gelu": settings.get("gelu")})):
        if a[key] != want:
            problems.append(f"{MAPPER_NAME} {key} is {a[key]!r}, not its receipt's {want!r}")
    try:
        mapper = load_mapper(a, r, cfg)
    except (ContractError, KeyError, TypeError, ValueError, IndexError) as exc:
        problems.append(f"{MAPPER_NAME} cannot be decoded ({type(exc).__name__}: {exc})")
        return
    n = len(mapper.settings.seeds)
    sizes = (mapper.coords.rank, *mapper.hidden, len(mapper.names))
    want_shapes = [[[i, o], [o]] for i, o in itertools.pairwise(sizes)]
    if a["status"] == "OK":
        shapes_ok = all([[list(W.shape), list(b.shape)] for W, b in p] == want_shapes for p in mapper.params)
        if len(mapper.params) != n or r.get("networks_sha256") != mapper.network_sha256 \
                or r.get("n_extra_fits") != n or not shapes_ok or tuple(mapper.hidden) != tuple(cfg.hidden):
            problems.append(f"an OK mapper holds one network per seed ({n}) with the layer shapes {sizes}, each hash "
                            "recorded in its receipt, and n_extra_fits equal to the seed count")
    elif a["status"] == "NE":
        if mapper.params or r.get("networks_sha256") != [] or r.get("n_extra_fits") != 0 or not a["reason"]:
            problems.append("an NE mapper holds no network, a reason and n_extra_fits 0")
    else:
        problems.append(f"{MAPPER_NAME} status {a['status']!r} is neither OK nor NE")
    try:
        t = load_transition(layout.transition(cell, seed, "full"))
    except TRANSITION_ERRORS as exc:
        problems.append(f"the full-train transition cannot be read ({type(exc).__name__}: {exc})")
        return
    s, c = a["scaling"], a["coordinates"]
    s12 = _check_targets(MAPPER_NAME, a["targets"], a["kinds"], s["transforms"], r, layout, cell, seed, t, registry,
                         problems)
    if s12 is not None and s12.get("n_train_rows") != a["n_train_rows"]:
        problems.append(f"{MAPPER_NAME} n_train_rows {a['n_train_rows']!r} differ from the bound S12 receipt's "
                        f"{s12.get('n_train_rows')!r}")
    if s["kinds"] != a["kinds"]:
        problems.append(f"{MAPPER_NAME} scaling.kinds {s['kinds']!r} contradict its kinds {a['kinds']!r}")
    if not isinstance(s["constant"], list) or not all(type(x) is bool for x in s["constant"]) \
            or not isinstance(a["fitted"], list) or not all(type(x) is bool for x in a["fitted"]):
        problems.append(f"{MAPPER_NAME} scaling.constant and fitted must list one Boolean per target")
    differ = scaling_differences(mapper.scaling, t.scaling)
    if differ:
        problems.append(f"{MAPPER_NAME} target scaling differs from the bound full-train transition's in "
                        f"{', '.join(differ)} (compared exactly, never repaired)")
    if coordinates_sha256(t.coords) != c["sha256"] or c["explained"] != float(t.coords.explained) \
            or c["cap_binds"] is not bool(t.coords.cap_binds) or list(t.fitted) != a["fitted"]:
        problems.append(f"{MAPPER_NAME} was not fitted with the bound full-train transition's coordinates and targets")


def _check_selection(path: Path, r: Mapping[str, Any], layout: Layout, cell: str, seed: int, cfg: NonlinearConfig,
                     problems: list[str]) -> None:
    """The comparator receipt of the unit names this mapper and receipt by SHA-256, bound the same inputs, records the
    same settings and, in its ``full_train_mapper`` block, the receipt's status, reason, selected point, refit epochs
    and fit count (no contradictory duplicate), and the receipt's selection recomputes from that receipt's per-fold
    inner scores and best epochs (:func:`~cxr_audit.transition.nonlinear.full_train_selection`) on the configured
    grid."""

    cpath = comparator_path(layout, cell, seed)
    if not cpath.is_file():
        problems.append(f"{NAME} of {cell} seed {seed} is missing, so the selection cannot be verified")
        return
    comp = read_json(cpath)
    block = comp.get("full_train_mapper") if isinstance(comp, Mapping) else None
    if not isinstance(block, Mapping) or (block.get("receipt") or {}).get("sha256") != sha256_file(path) \
            or block.get("artifact") != r.get("artifact"):
        problems.append(f"{NAME} does not name this mapper artifact and receipt by their SHA-256")
    if not isinstance(comp, Mapping) or comp.get("inputs") != r.get("inputs"):
        problems.append(f"the mapper receipt binds other input bytes than {NAME}")
    for key in ("settings", "settings_sha256"):
        if not isinstance(comp, Mapping) or comp.get(key) != r.get(key):
            problems.append(f"{NAME} {key} contradict the mapper receipt's")
    rsel = r.get("selection") if isinstance(r.get("selection"), Mapping) else {}
    if isinstance(block, Mapping):
        for key, want in (("status", r.get("status")), ("reason", r.get("reason")), ("selected", rsel.get("selected")),
                          ("refit_epochs", rsel.get("refit_epochs")), ("n_extra_fits", r.get("n_extra_fits"))):
            if block.get(key) != want:
                problems.append(f"{NAME} full_train_mapper.{key} is {block.get(key)!r}, not the mapper receipt's "
                                f"{want!r}")
    sel = r.get("selection")
    try:
        folds = comp["folds"]
        selected, fold_scores, outer, best, refit = full_train_selection(
            [_nan_array(f["inner_scores"]) for f in folds], [_nan_array(f["best_epochs"]) for f in folds],
            r["settings"]["refit_epochs"])
        want_sel = None if selected < 0 else {"index": selected, "learning_rate": cfg.grid[selected][0],
                                              "weight_decay": cfg.grid[selected][1]}
        want = jsonable({"grid": [{"learning_rate": lr, "weight_decay": wd} for lr, wd in cfg.grid],
                         "fold_scores": fold_scores, "outer_scores": outer, "selected": want_sel, "best_epochs": best,
                         "refit_epochs": refit})
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"the selection cannot be recomputed ({type(exc).__name__}: {exc})")
        return
    if not isinstance(sel, Mapping) or sorted(sel) != sorted(want):
        problems.append(f"selection must hold exactly {sorted(want)}")
        return
    for key, value in want.items():
        if sel[key] != value:
            problems.append(f"selection {key} recomputes to {value!r} from {NAME}'s inner fits, not {sel[key]!r}")


def check_mapper(path: Path, cell: str, seed: int, *, synthetic: bool, run_root: str | Path,
                 cfg: NonlinearConfig | None = None, registry: Any = None) -> None:
    """Freeze check of one unit's mapper receipt (and through it its artifact): exactly its fields; identity, mode,
    decision, settings source and overlay record, the full-train rule and the Q18 scope; the configuration and
    overlay hashes against the current files (stale ones refused); the settings hash; the code identity's and the
    recorded environment's form; the bound input files' SHA-256 on disk; a real receipt's settings against the overlay
    and the pending K43 amendment; the artifact's SHA-256 against the receipt and its content, its targets, kinds and
    target scaling against ``registry`` (:func:`target_authority`), the bound S12 receipt and ``T``
    (:func:`_check_artifact`); and the selection and duplicated tags against the comparator receipt
    (:func:`_check_selection`)."""

    cfg = cfg or load_config()
    run_root = Path(run_root)
    layout = Layout(run_root)
    r = read_json(path)
    if not isinstance(r, Mapping) or sorted(r) != sorted(MAPPER_RECEIPT_KEYS):
        raise ContractError(f"{path.name}: must hold exactly the fields {sorted(MAPPER_RECEIPT_KEYS)} (no missing or "
                            "extra field)")
    problems: list[str] = []
    source = settings_source(r["settings"], cfg) if synthetic else config_source(cfg)
    for key, want in (("schema", MAPPER_RECEIPT_SCHEMA), ("stage", "S12"), ("component", MAPPER_COMPONENT),
                      ("cell", cell), ("seed", seed), ("synthetic", bool(synthetic)), ("decision", DECISION),
                      ("settings_source", source), ("settings_overlay", dict(cfg.overlay)),
                      ("rule", dict(FULL_TRAIN_RULE)), ("unit", {"cell": cell, "seed": seed})):
        if r[key] != want:
            problems.append(f"{key} is {r[key]!r}, not {want!r}")
    try:
        require_scope_unit(cell, seed, cfg)
    except OutOfComparatorScope as exc:
        problems.append(str(exc))
    if cfg.full_train != FULL_TRAIN_RULE:
        problems.append(f"the overlay records no {FULL_TRAIN_BLOCK} rule {FULL_TRAIN_RULE}")
    if r["config_sha256"] != {k: sha256_json(v) for k, v in cfg.sections.items()}:
        problems.append("config_sha256 is stale: a configuration section or the settings overlay changed since the "
                        "mapper was fitted")
    try:
        if r["settings_sha256"] != sha256_json(r["settings"]):
            problems.append("the settings hash does not match the recorded settings")
    except (TypeError, ValueError) as exc:
        problems.append(f"the recorded settings cannot be hashed ({exc})")
    code = r["code_sha256"]
    if not isinstance(code, Mapping) or sorted(code) != sorted(CODE_FILES) or not all(map(is_sha256, code.values())):
        problems.append(f"code_sha256 must bind exactly {list(CODE_FILES)} by SHA-256")
    env = r["environment"]
    if not isinstance(env, Mapping) or sorted(env) != sorted(ENVIRONMENT_KEYS) \
            or not all(v is None or isinstance(v, str) for v in env.values()):
        problems.append(f"environment must record exactly {list(ENVIRONMENT_KEYS)}, each a string or null when "
                        "unavailable")
    _check_inputs(r, run_root, cell, seed, problems)
    if not synthetic:
        _check_real_settings(r, cfg, problems)
    art_path = mapper_path(layout, cell, seed)
    rel = art_path.relative_to(run_root).as_posix()
    art = r["artifact"]
    if not isinstance(art, Mapping) or art.get("path") != rel:
        problems.append(f"artifact must name {rel}")
    elif not art_path.is_file():
        problems.append(f"the artifact {rel} is missing")
    elif sha256_file(art_path) != art.get("sha256"):
        problems.append(f"the artifact {rel} no longer matches its receipt's SHA-256")
    else:
        _check_artifact(read_json(art_path), r, layout, cell, seed, cfg, problems, registry)
    _check_selection(path, r, layout, cell, seed, cfg, problems)
    if problems:
        raise ContractError(f"{path.name}: " + "; ".join(problems))


def _check_full_train_block(r: Mapping[str, Any], run_root: Path, cell: str, seed: int, problems: list[str]) -> None:
    """The comparator receipt names the unit's mapper artifact and receipt, unchanged on disk (PI decision Q17)."""

    block = r.get("full_train_mapper")
    if not isinstance(block, Mapping) or block.get("status") not in ("OK", "NE"):
        problems.append("full_train_mapper must bind the unit's frozen full-train mapper and its receipt (PI decision "
                        "Q17)")
        return
    layout = Layout(run_root)
    for key, p in (("artifact", mapper_path(layout, cell, seed)), ("receipt", mapper_receipt_path(layout, cell, seed))):
        rel, ref = p.relative_to(run_root).as_posix(), block.get(key)
        if not isinstance(ref, Mapping) or ref.get("path") != rel:
            problems.append(f"full_train_mapper.{key} must name {rel}")
        elif not p.is_file():
            problems.append(f"full_train_mapper.{key}: {rel} is missing")
        elif sha256_file(p) != ref.get("sha256"):
            problems.append(f"full_train_mapper.{key}: {rel} no longer matches its recorded SHA-256")


# --- the freeze closure (PI decisions Q17 and Q18) ------------------------------------------------------------------

def closure_units(root: str | Path, synthetic: bool, seeds: Mapping[str, Sequence[int]],
                  cfg: NonlinearConfig | None = None) -> list[tuple[str, int]]:
    """The comparator units ``FROZEN.json`` binds: in a real run the four PI units, whatever else the planned scope
    holds (Q17 and Q18 make them mandatory); in a synthetic run the PI units its ``SYNTHETIC_RUN.json`` lists under
    :data:`SYNTHETIC_UNITS_KEY` (none when absent), each inside the synthetic scope ``seeds``."""

    from cxr_audit.stageio.synthetic import MARKER

    cfg = cfg or load_config()
    if cfg.scope is None:
        raise ContractError(f"{cfg.overlay['path']} records no comparator scope (PI decision Q18)")
    if not synthetic:
        return list(cfg.scope)
    marker = Path(root) / MARKER
    listed = read_json(marker).get(SYNTHETIC_UNITS_KEY, []) if marker.is_file() else []
    if not isinstance(listed, list) or not all(isinstance(u, list) and len(u) == 2 for u in listed):
        raise ContractError(f"{MARKER} {SYNTHETIC_UNITS_KEY} must be a list of [cell, seed] pairs")
    units = [(cell, seed) for cell, seed in listed]
    for cell, seed in units:
        if type(seed) is not int or (cell, seed) not in cfg.scope or seed not in tuple(seeds.get(cell, ())):
            raise ContractError(f"{MARKER} lists the comparator unit {cell} seed {seed}, which is not a PI unit (Q18) "
                                "inside the synthetic scope")
    if len(set(units)) != len(units):
        raise ContractError(f"{MARKER} {SYNTHETIC_UNITS_KEY} repeats a unit")
    return units


def _check_artifact_bound(path: Path, cell: str, seed: int, run_root: Path) -> None:
    rec = mapper_receipt_path(Layout(run_root), cell, seed)
    if not rec.is_file():
        raise ContractError(f"{rec.name} of {cell} seed {seed} is missing")
    art = read_json(rec).get("artifact") or {}
    if art.get("path") != path.relative_to(run_root).as_posix() or art.get("sha256") != sha256_file(path):
        raise ContractError(f"{path.name} no longer matches the artifact its receipt binds")


def _refuse_extra(path: Path) -> None:
    raise ContractError(f"{path.name} belongs to a cell and seed outside the planned comparator units (PI decision "
                        "Q18); an out-of-scope comparator output is never bound")


def extra_comparator_files(root: str | Path, units: Sequence[tuple[str, int]]) -> list[str]:
    """Every comparator receipt, mapper or mapper receipt under ``crossfit/`` of a cell and seed outside ``units``."""

    root, planned, out = Path(root), set(units), []
    for p in sorted((root / "crossfit").glob("*/seed*/*.json")):
        digits = p.parent.name[len("seed"):]
        if p.name in COMPARATOR_FILES and (p.parent.parent.name, int(digits) if digits.isdigit() else None) \
                not in planned:
            out.append(p.relative_to(root).as_posix())
    return out


def closure_items(root: str | Path, synthetic: bool, seeds: Mapping[str, Sequence[int]],
                  cfg: NonlinearConfig | None = None, registry: Any = None
                  ) -> list[tuple[str, Callable[[Path], None], str]]:
    """``(run-root-relative path, check, refusal when missing)`` of every comparator file ``FROZEN.json`` binds: per
    unit of :func:`closure_units` the comparator receipt (:func:`check_report`), the mapper artifact (its SHA-256
    against its receipt) and the mapper receipt (:func:`check_mapper`), both checks against ``registry``'s transition
    targets (by default the repository registry, :func:`target_authority`); and every out-of-scope comparator file as
    an item that is always refused. A /7 comparator receipt binds only with an admissible RQ2 runtime accounting
    (:func:`check_report`, :func:`_rq2_problems`): a changed or removed bound evidence file, an unbound file in the
    fit-record folder, an entry the bounded ingress refuses, an accounting that does not bind every performed fit or
    does not re-derive, or one this host cannot check, refuses the freeze; only a withheld accounting, which binds no
    evidence, passes in its exact form (:func:`check_report`). Binding a receipt admits no runtime: RQ2 reads it only
    through :func:`rq2_runtime`, which refuses a bound /5 or /6 receipt's runtime."""

    root, cfg = Path(root), cfg or load_config()
    layout, out = Layout(root), []
    units = closure_units(root, synthetic, seeds, cfg)
    kw = {"synthetic": synthetic, "run_root": root, "cfg": cfg, "registry": registry}
    for cell, seed in units:
        missing = (f"the §9.4(d) comparator of {cell} seed {seed} has not been run (S12 --nonlinear-comparator; PI "
                   "decisions Q17 and Q18: its receipt and frozen full-train mapper close before test opens)")
        out += [(comparator_path(layout, cell, seed).relative_to(root).as_posix(),
                 lambda p, c=cell, s=seed: check_report(p, c, s, **kw), missing),
                (mapper_path(layout, cell, seed).relative_to(root).as_posix(),
                 lambda p, c=cell, s=seed: _check_artifact_bound(p, c, s, root), missing),
                (mapper_receipt_path(layout, cell, seed).relative_to(root).as_posix(),
                 lambda p, c=cell, s=seed: check_mapper(p, c, s, **kw), missing)]
    out += [(rel, _refuse_extra, "") for rel in extra_comparator_files(root, units)]
    return out


# --- F2 on the internal test set (PI decision Q17) ------------------------------------------------------------------

def _test_gate(ctx) -> None:
    """:class:`SealedPartition` unless every marker the internal test set needs exists and validates (outcome-aware,
    O16: :func:`cxr_audit.stageio.freeze.require_outcome_partition_access`, gating's own check under outcome (i))."""

    from cxr_audit.provenance.gating import PartitionAccessError
    from cxr_audit.stageio.freeze import require_outcome_partition_access

    try:
        require_outcome_partition_access("test", ctx.root, purpose="outcomes")
    except PartitionAccessError as exc:
        raise SealedPartition(f"the internal test set is sealed ({exc}); F2 reads no test row before FROZEN.json "
                              "opens it") from None


def _frozen_sha(ctx, path: Path, marker: str) -> str:
    from cxr_audit.stageio.freeze import bound_sha

    return bound_sha(ctx, path, marker)


def f2_input_paths(layout: Layout, cell: str, seed: int) -> dict[str, Path]:
    """Every test input of F2 that no freeze marker binds: the full-train encoder's test latent table with its logits
    companion and JSON sidecar, test B with its manifest, and the allocations with their manifest."""

    latent = layout.latent(cell, seed, "full", "test")
    return {"latent_full_test": latent, "latent_full_test_logits": logits_path(latent),
            "latent_full_test_sidecar": latent.with_suffix(".json"),
            "b_test": layout.outcome(DATASET, "B", "test"), "b_manifest": layout.contract(DATASET, "manifest"),
            "allocations": layout.contract(DATASET, "allocations"),
            "allocations_manifest": layout.contract(DATASET, "allocations_manifest")}


def _eligibility_source(options: Mapping[str, Any]) -> str:
    """The D-F12 eligibility source of a synthetic F2 run (``eligibility_source``, a fixture choice); a real run never
    gets here (:class:`F2DefinitionPending`) and will take the D-F12 disposition."""

    source = options.get("eligibility_source")
    if source not in ELIGIBILITY_SOURCES:
        raise ContractError(f"a synthetic F2 run names its eligibility_source, one of {list(ELIGIBILITY_SOURCES)} (the "
                            "D-F12 candidates for F1's eligibility)")
    return source


def f2_eligible_targets(ctx, cell: str, source: str) -> tuple[list[str], dict[str, dict[str, str]]]:
    """F1's eligible targets of ``cell`` and each S13 gate report read with its SHA-256:
    :func:`cxr_audit.eval.expected_scope._eligibility`, the function the expected scope applies to F1 and F2, on the
    run's seed-17 gate reports of the four factorial cells under the D-F12 ``source``."""

    from cxr_audit.eval import expected_scope

    try:
        eligible, refs = expected_scope._eligibility(expected_scope.Capture({"run": Path(ctx.root)}), source)
    except expected_scope.RecordError as exc:
        raise ContractError(f"F1's eligibility cannot be read ({exc})") from None
    return list(eligible[cell]), refs


def _f2_outcome_ii(ctx, options: Mapping[str, Any], record_bound: Sequence[Path]) -> None:
    """O16 under outcome (ii), before any test row is read: the record admitted
    (:func:`cxr_audit.stageio.freeze.nonrule_consumer_admission`), then the full transition, the test frame and the
    four factorial S13 reports bound through the record (``full_transition``, ``full_reconstruction``, and
    ``s13_receipt`` or ``s13_data_support_report`` by the cell's S12 path); an unbound or changed file refuses. The
    comparator artifacts stay ``FROZEN.json``'s, and the outcome-(ii) ``FROZEN.json`` defers them to O19
    (``comparator_items: "DEFERRED_O19"``, ruling 20261112-010100Z reading 1), so F2 then refuses until O19 binds
    them."""

    from cxr_audit.stageio.freeze import (
        COMPARATOR_DEFERRED,
        NONRULE_PREFREEZE,
        nonrule_consumer_admission,
    )

    nonrule_consumer_admission(ctx, options)
    for path in record_bound:
        _frozen_sha(ctx, path, NONRULE_PREFREEZE)
    raise ContractError(f"{COMPARATOR_DEFERRED}: the outcome-(ii) FROZEN.json defers the F2 comparator closure (the "
                        "comparator, the frozen full-train mapper and its receipt) to O19; F2 refuses until O19 binds "
                        "them, and no test row was read")


def f2_test_stage(**options: Any) -> dict[str, Any]:
    """F2 of one unit on the internal test set from its frozen full-train mapper, on F1's rows and eligible targets
    (module docstring): refused outside the scope, refused while the test set is sealed, held in a real run, all
    before any test row is read. Not wired into the CLI or the stage graph yet (:data:`F2_WIRING`)."""

    from cxr_audit.eval.expected_scope import GATE_PATH
    from cxr_audit.eval.results_record import FACTORIAL
    from cxr_audit.provenance.gating import FROZEN, FROZEN_RULES
    from cxr_audit.stageio.fitting import _aligned, _latents
    from cxr_audit.stageio.freeze import run_outcome

    require(options, "cell", "seed")
    ctx = context(options)
    cfg = load_config()
    cell, seed = options["cell"], int(options["seed"])
    require_unit(cfg, cell, seed)
    _test_gate(ctx)
    if not ctx.synthetic:
        raise F2DefinitionPending()
    source = _eligibility_source(options)
    L = ctx.layout
    out = f2_path(L, cell, seed)
    if out.exists() or out.is_symlink():
        raise ReceiptExists(f"{out.name} already exists: the F2 evaluation of {cell} seed {seed} is published")
    rec_path, art_path, t_path = mapper_receipt_path(L, cell, seed), mapper_path(L, cell, seed), \
        L.transition(cell, seed, "full")
    frame_path = L.reconstructed(cell, seed, "test")        # F1's rows: the frame S17 reads for F1
    gates = [ctx.root / GATE_PATH.format(cell=c, seed=seed) for c in FACTORIAL]
    if run_outcome(ctx.root) == "ii":
        _f2_outcome_ii(ctx, options, (t_path, frame_path, *gates))
    marked = [(p, FROZEN) for p in (comparator_path(L, cell, seed), art_path, rec_path)] + \
        [(p, FROZEN_RULES) for p in (t_path, frame_path, *gates)]
    frozen = {p.relative_to(ctx.root).as_posix(): _frozen_sha(ctx, p, marker) for p, marker in marked}
    paths = f2_input_paths(L, cell, seed)
    _, bound = _bind_inputs(paths)                          # hashed before any reader opens them
    check_mapper(rec_path, cell, seed, synthetic=True, run_root=ctx.root, cfg=cfg, registry=ctx.registry)
    mreceipt, env = read_json(rec_path), environment_identity()
    drift = [k for k in ENVIRONMENT_KEYS if env[k] != mreceipt["environment"][k]]
    if drift:                                               # recorded, never absorbed by a tolerance
        seen = ", ".join(f"{k}: {mreceipt['environment'][k]!r} recorded, {env[k]!r} now" for k in drift)
        raise EnvironmentDrift(drift, f"F2 runs in another numerical environment than the frozen mapper was fitted in "
                                      f"({seen}); exact equality is required and no tolerance applies; no test row "
                                      "was parsed")
    mapper = load_mapper(read_json(art_path), mreceipt, cfg)
    ridge_full = load_transition(t_path)
    frame = read_frame(frame_path)
    targets, gate_refs = f2_eligible_targets(ctx, cell, source)
    if any(ref["sha256"] != frozen.get(ref["path"]) for ref in gate_refs.values()):
        raise ContractError("an S13 gate report changed after FROZEN_RULES.json bound it")
    ids = [str(s) for s in frame["sample_id"].tolist()]
    if len(set(ids)) != len(ids):
        raise ContractError(f"{frame_path.name} repeats a sample_id")
    table = _latents(ctx, cell, seed, "test", ("full",))["full"]
    got = [str(s) for s in table.sample_ids]
    if len(set(got)) != len(got) or set(got) != set(ids):
        raise ContractError(f"the full-train encoder's test latent table does not hold exactly the sample ids of F1's "
                            f"frozen reconstruction {frame_path.name} ({len(set(ids) - set(got))} missing, "
                            f"{len(set(got) - set(ids))} extra, {len(got) - len(set(got))} repeated): a re-extracted "
                            "table is refused")
    A = _aligned(table, ids)                                # explicitly in the frozen frame's row order
    alloc = read_allocations(L, allow_synthetic=True).rows(ids)
    if (alloc.split != "test").any():
        raise ContractError("the F2 evaluation reads internal test rows only")
    names = list(mapper.names)
    absent = [n for n in names if n not in frame.columns]
    if absent:
        raise ContractError(f"{frame_path.name} lacks the mapper's target(s) {absent}")
    B = read_b_table(L, DATASET, ["test"], allow_synthetic=True, registry=ctx.registry).select(names).rows(ids)
    _recheck_inputs(paths, bound, "while F2 read them")
    try:
        res = evaluate_f2_test(mapper, ridge_full, A, B.values, B.M, alloc.patient_ids,
                               frozen_bhat=frame[names].to_numpy(dtype=np.float64), targets=targets)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"F2 test evaluation: {exc}") from None
    inputs = {key: _input(L, path, bound[key]) for key, path in paths.items()}
    eligibility = {"source": source, "function": "cxr_audit.eval.expected_scope._eligibility",
                   "gate_reports": {c: dict(ref) for c, ref in sorted(gate_refs.items())}, "targets": targets}
    report = build_f2_report(res, cell=cell, seed=seed, synthetic=True, frozen=frozen, inputs=inputs,
                             eligibility=eligibility, sample_ids=ids, environment=env)
    _recheck_inputs(paths, bound, "before the F2 record was written")
    changed = [rel for rel, sha in frozen.items() if _sha256_now(ctx.root / rel) != sha]
    if changed:
        raise InputsChanged(changed, f"the frozen input(s) {changed} changed while F2 read them; nothing was written")
    publish(out, report)
    return report


def f2_test_entries(res: F2Test, *, cell: str, seed: int) -> dict[str, dict[str, Any]]:
    """One F2 estimate per target in the :mod:`cxr_audit.eval.results_record` estimate shape (family F2, partition
    test, p-value status PROPOSED, the holds named) with the three comparators' errors beside it."""

    out = {}
    for name in res.names:
        pf = res.per_feature[name]
        eid = f"{F2_ESTIMAND}.{cell}.s{seed}.all.test.{name}"
        iv = pf.get("interval")
        ci = None if pf["status"] != "OK" else {"lower": iv["lower"], "upper": iv["upper"], "level": CONFIDENCE,
                                                "method": "patient_cluster_percentile", "n_valid": iv["n_valid"],
                                                "replicates": iv["replicates"]}
        out[eid] = {"estimand": F2_ESTIMAND, "value": pf["value"], "ci": ci, "units": UNITS[pf["error"]],
                    "n": {"patients": pf["patients"], "rows": pf["rows"]}, "status": pf["status"],
                    "reason": pf["reason"], "exposure": "secondary", "family": "F2", "p_value": pf["p_value"],
                    "p_value_status": "PROPOSED" if pf["p_value"] is not None else None,
                    "source": {"stage": "S17", "artifact": F2_COMPONENT, "pointer": f"/f2/{eid}"},
                    "cell": cell, "seed": seed, "head": None, "partition": "test", "feature": name, "tier": None,
                    "statistic": pf["statistic"], "null": pf["null"], "mean": pf["mean"], "ridge": pf["ridge"],
                    "nonlinear": pf["nonlinear"], "holds": list(F2_HOLDS)}
    return out


def build_f2_report(res: F2Test, *, cell: str, seed: int, synthetic: bool, frozen: Mapping[str, str],
                    inputs: Mapping[str, Mapping[str, str]] | None = None, eligibility: Mapping[str, Any] | None = None,
                    sample_ids: Sequence[str] | None = None,
                    environment: Mapping[str, str | None] | None = None) -> dict[str, Any]:
    """The F2 test record of one unit: the frozen inputs it read (bound by the freeze markers), every other input by
    SHA-256, F1's eligibility it used, the test rows, the numerical environment it ran in (equal to the mapper
    receipt's), the holds in force, the wiring state and the F2 estimates (:func:`f2_test_entries`)."""

    ids = sample_ids if sample_ids is not None else [str(i) for i in range(res.evaluated.shape[0])]
    return {"schema": F2_SCHEMA, "stage": "S17", "wiring": F2_WIRING, "component": F2_COMPONENT, "cell": cell,
            "seed": seed, "synthetic": bool(synthetic), "decision": DECISION,
            "spec": "SPECIFICATION.md §13.3 F2: per-feature ridge versus nonlinear on the internal test set",
            "partition": "test", "holds": {"codes": list(F2_HOLDS), "open": list(F2_OPEN)},
            "environment": None if environment is None else dict(environment),
            "frozen_inputs": dict(frozen), "inputs": {k: dict(v) for k, v in (inputs or {}).items()},
            "eligibility": dict(eligibility or {}), "n_test_rows": len(ids), "test_rows_sha256": hash_ids(ids),
            "mapper_status": res.mapper_status, "seed_combination": res.seed_combination,
            "bool_error": res.bool_error, "bootstrap": {"replicates": REPLICATES, "seed": SEED,
                                                       "confidence": CONFIDENCE},
            "f2": f2_test_entries(res, cell=cell, seed=seed)}


# --- the comparator receipt check -----------------------------------------------------------------------------------

def _check_inputs(r: Mapping[str, Any], run_root: Path, cell: str, seed: int, problems: list[str]) -> None:
    want = expected_inputs(Layout(Path(run_root)), cell, seed)
    got = r.get("inputs")
    if not isinstance(got, Mapping) or sorted(got) != sorted(want):
        problems.append(f"inputs must bind exactly {sorted(want)} by SHA-256")
        return
    for key, rel in want.items():
        entry = got[key]
        if not isinstance(entry, Mapping) or entry.get("path") != rel:
            problems.append(f"inputs.{key} must name {rel}")
            continue
        path = Path(run_root).joinpath(*PurePosixPath(rel).parts)
        if not path.is_file():
            problems.append(f"inputs.{key}: {rel} is missing")
        elif sha256_file(path) != entry.get("sha256"):
            problems.append(f"inputs.{key}: {rel} no longer matches its recorded SHA-256")


def _check_real_settings(r: Mapping[str, Any], cfg: NonlinearConfig, problems: list[str]) -> None:
    """A real receipt's settings must be exactly those of :data:`CONFIG_SOURCE`, and every real receipt is refused
    while the K43 amendment is pending (:class:`AmendmentPending`)."""

    try:
        want = overlay_settings(cfg).to_dict()
    except ContractError as exc:
        problems.append(f"a real receipt needs the settings of {config_source(cfg)}: {exc}")
    else:
        if json.loads(json.dumps(want)) != r.get("settings"):
            problems.append(f"the recorded settings differ from {config_source(cfg)}")
    problems.append(str(AmendmentPending()))


def _check_ensemble_and_cap_hits(r: Mapping[str, Any], cfg: NonlinearConfig, problems: list[str]) -> None:
    """The ensemble stays descriptive, repeats each fold's stored pooled values, holds one interval per core target
    and recomputes from them; every fold's cap-hit block recomputes from its stored best and refit epochs and
    ``max_epochs``, and the top-level aggregate from those blocks."""

    ens = r.get("ensemble")
    if not isinstance(ens, Mapping) or ens.get("exposure") != "descriptive" or ens.get("decides") is not False \
            or ens.get("family") is not None or ens.get("p_value") is not None:
        problems.append("ensemble must stay descriptive (exposure descriptive, decides false, no family, no p-value)")
        return
    try:
        folds, efolds = r["folds"], ens["folds"]
        if [f["fold"] for f in efolds] != list(range(cfg.n_outer)) or len(folds) != cfg.n_outer:
            raise ValueError(f"the ensemble and the receipt need one record per outer fold 0..{cfg.n_outer - 1}")
        for k, (e, f) in enumerate(zip(efolds, folds, strict=True)):
            if (e["pooled_ridge"], e["pooled_ensemble"]) != (f["pooled_ridge"], f["pooled_ensemble"]):
                problems.append(f"ensemble.folds[{k}] pooled_ridge/pooled_ensemble differ from folds[{k}]")
        if not isinstance(ens["core"], Mapping) or sorted(ens["core"]) != sorted(cfg.core_subset):
            problems.append("ensemble.core must hold one interval per core-subset target")
        again = ensemble_summary(evaluate_criterion(
            [e["pooled_ridge"] for e in efolds], [e["pooled_ensemble"] for e in efolds],
            {n: {k: v for k, v in iv.items() if k != "degrades"} for n, iv in ens["core"].items()}, cfg))
        cap = r["settings"]["max_epochs"]
        blocks = [cap_hits(np.asarray(f["best_epochs"], dtype=np.float64), f["refit_epochs"], cap) for f in folds]
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"the ensemble or cap hits cannot be re-evaluated ({type(exc).__name__}: {exc})")
        return
    for key in ("folds_part", "core_part", "n_folds_meeting", "n_folds_ne", "verdict_if_it_decided"):
        if again[key] != ens.get(key):
            problems.append(f"ensemble {key} recomputes to {again[key]!r}, not {ens.get(key)!r}")
    for k, (want, f) in enumerate(zip(blocks, folds, strict=True)):
        if f.get("cap_hits") != want:
            problems.append(f"folds[{k}].cap_hits recompute to {want!r} from best_epochs, refit_epochs and {cap}")
    n_fits, n_hits = sum(b["n_fits"] for b in blocks), sum(b["n_hits"] for b in blocks)
    top = {"max_epochs": cap, "n_fits": n_fits, "n_hits": n_hits, "rate": n_hits / n_fits if n_fits else None}
    if r.get("cap_hits") != top:
        problems.append(f"cap_hits recomputes to {top!r}")


def _check_complete(r: Mapping[str, Any], cfg: NonlinearConfig, cell: str, seed: int, problems: list[str]) -> None:
    """One per-feature train out-of-fold entry per target, the failed-fold map over the targets, one fold record per
    outer fold with a complete ``per_target`` block, and one core interval per core-subset target."""

    targets = r.get("targets")
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets) \
            or len(set(targets)) != len(targets) or len(r.get("kinds") or ()) != len(targets):
        problems.append("targets must list the distinct transition targets, one kind each")
        return
    oof = r.get(TRAIN_OOF)
    want_ids = sorted(f"{F2_ESTIMAND}.{cell}.s{seed}.{t}.train" for t in targets)
    if not isinstance(oof, Mapping) or sorted(oof) != want_ids:
        problems.append(f"{TRAIN_OOF} must hold exactly one entry per target")
    failed = r.get("failed_folds")
    if not isinstance(failed, Mapping) or sorted(failed) != sorted(targets) or not all(
            isinstance(v, list) and all(isinstance(k, int) and 0 <= k < cfg.n_outer for k in v)
            for v in failed.values()):
        problems.append("failed_folds must map every target to its list of outer folds")
    folds = r.get("folds")
    if not isinstance(folds, list) or [f.get("fold") if isinstance(f, Mapping) else None for f in folds] \
            != list(range(cfg.n_outer)):
        problems.append(f"folds must hold one record per outer fold 0..{cfg.n_outer - 1}")
    else:
        for f in folds:
            pt = f.get("per_target")
            if not isinstance(pt, Mapping) or sorted(pt) != sorted(targets) or not all(
                    isinstance(v, Mapping) and sorted(v) == sorted(PER_TARGET_KEYS) for v in pt.values()):
                problems.append(f"folds[{f['fold']}].per_target must hold every target with keys {PER_TARGET_KEYS}")
    core = (r.get("criterion") or {}).get("core")
    if not isinstance(core, Mapping) or sorted(core) != sorted(cfg.core_subset):
        problems.append("criterion.core must hold one interval per core-subset target")


def _seconds(v: Any) -> bool:
    return type(v) is float and math.isfinite(v) and v >= 0


def _check_runtime_values(r: Mapping[str, Any], block: Mapping[str, Any], problems: list[str]) -> None:
    """Per fold and in the full-train block: :data:`DIAGNOSTIC` holds this call's seconds when an attempt is bound
    (null without one), and ``runtime_seconds`` repeats it exactly when the accounting is ``MEASURED``, else null."""

    measured, timed = block["status"] == RQ2_MEASURED, block["attempt"] is not None
    folds = r.get("folds") if isinstance(r.get("folds"), list) else []
    ftm = r.get("full_train_mapper")
    for what, holder, form in ([(f"folds[{k}]", f, "fold") for k, f in enumerate(folds)]
                               + ([("full_train_mapper", ftm, "mapper")] if isinstance(ftm, Mapping) else [])):
        diag = holder.get(DIAGNOSTIC) if isinstance(holder, Mapping) else None
        ok = diag is None if not timed else _seconds(diag) if form == "mapper" else (
            isinstance(diag, Mapping) and sorted(diag) == ["nonlinear", "ridge"] and all(map(_seconds, diag.values())))
        if not isinstance(holder, Mapping) or DIAGNOSTIC not in holder or "runtime_seconds" not in holder or not ok:
            problems.append(f"{what} must hold {DIAGNOSTIC} (this call's seconds, null without a bound attempt) and "
                            "runtime_seconds")
        elif canonical_json(holder["runtime_seconds"]) != canonical_json(diag if measured else None):
            problems.append(f"{what}.runtime_seconds must be " + (f"its {DIAGNOSTIC} (RQ2 runtime MEASURED)" if measured
                                                                  else "null (RQ2 runtime NE)"))


def _opens_attempt_receipt(rel: str, raw: bytes, attempt: str | None) -> bool:
    """Whether torn bytes agree, as far as they go, with the canonical opening of the attempt receipt their partial's
    name says (``create_exclusive``'s sorted encoding: ``attempt``, the number in the name, then ``attempt_id``,
    ``attempt``); the rest of a torn partial, its ``outputs`` included, cannot be verified."""

    number = rel.rsplit("/", 1)[-1].split(".")[1].removeprefix("attempt-")
    head = f'{{\n  "attempt": {number},\n  "attempt_id": "{attempt}",\n'.encode()
    return attempt is not None and raw[:len(head)] == head[:len(raw)]


def _withheld_problems(r: Mapping[str, Any], block: Mapping[str, Any], fits_rel: str) -> list[str]:
    """A withheld accounting (:data:`RQ2_WITHHELD`) is admissible only in exactly :func:`_withheld_accounting`'s form
    for its attempt and reason, with null ordinary runtimes; the folder is not read (nothing in it is bound). The form
    proves nothing about why the runtime was withheld: a receipt-only rewrite of any accounting into it is admitted as
    ``NE`` (downgrade only, never a number), and no later change to the folder is detected for it (review round 2,
    MINOR-1; put to the integrator)."""

    attempt, diag = block["attempt"], block["diagnostic"]
    if not (isinstance(attempt, str) and _ATTEMPT_ID.fullmatch(attempt)) or not isinstance(diag, Mapping) \
            or not isinstance(diag.get("withheld"), str):
        return [f"{RQ2_KEY} withholds the runtime without an attempt identifier and the reason it was withheld"]
    differ = _differences(block, _withheld_accounting(attempt, fits_rel, diag["withheld"]), RQ2_KEYS)
    problems = [f"{RQ2_KEY} is not a withheld accounting in {', '.join(differ)}"] if differ else []
    _check_runtime_values(r, block, problems)
    return problems


def _rq2_problems(r: Mapping[str, Any], path: Path, run_root: Path, cell: str, seed: int,
                  cfg: NonlinearConfig) -> list[str]:
    """What keeps a /7 receipt's RQ2 runtime accounting (:data:`RQ2_KEY`) from being admitted: its form; every bound
    evidence file (each fit's record, started markers and timing sidecar, every other file) present below the unit's
    fit-record folder with its recorded SHA-256; no file there it does not bind, except this attempt's own attempt
    receipt naming this comparator receipt's SHA-256 (written after it) and at most one partial of it (the same, or
    torn by a cut during its write); the folder read only through the bounded evidence ingress
    (:func:`_evidence_files`); the whole accounting re-derived from the bound bytes and the performed fits the
    receipt's own values establish (:func:`_performed_fits`, :func:`_derive_rq2`) and equal to the recorded one, field
    by field; and the runtime values (:func:`_check_runtime_values`). Empty when admissible (``MEASURED`` or ``NE``).
    Fail closed (review round 2, MAJOR-1 and MINOR-2): an entry the ingress refuses (a too deeply nested document
    included), a folder this process cannot read or check (no held-read capability off Linux, an ``OSError``, a
    ``MemoryError``) and a re-derivation that fails for any reason (``RecursionError`` and ``MemoryError`` included)
    are problems, never a pass. Only a withheld accounting needs no folder: it is checked in its exact form
    (:func:`_withheld_problems`)."""

    block = r.get(RQ2_KEY)
    if not isinstance(block, Mapping) or sorted(block) != sorted(RQ2_KEYS):
        return [f"{RQ2_KEY} must hold exactly {sorted(RQ2_KEYS)} (the runtime accounting of {SCHEMA})"]
    attempt, fits, other, starts = block["attempt"], block["fits"], block["other"], block["attempt_starts"]
    folder = fits_dir(Layout(run_root), cell, seed)
    if block["reasons"] == [RQ2_WITHHELD]:
        return _withheld_problems(r, block, folder.relative_to(run_root).as_posix())
    problems = []
    if not isinstance(starts, Mapping) or not all(
            isinstance(a, str) and _ATTEMPT_ID.fullmatch(a) and is_sha256(s) for a, s in starts.items()):
        problems.append(f"{RQ2_KEY}.attempt_starts must map attempt identifiers to SHA-256 values")
    cov = block["coverage"]
    if cov is not None and (not isinstance(cov, Mapping) or sorted(cov) != sorted(RQ2_COVERAGE_KEYS)):
        problems.append(f"{RQ2_KEY}.coverage must be null or hold exactly {sorted(RQ2_COVERAGE_KEYS)}")
    if attempt is not None and not (isinstance(attempt, str) and _ATTEMPT_ID.fullmatch(attempt)):
        problems.append(f"{RQ2_KEY}.attempt must be an attempt identifier or null")
    if not isinstance(fits, Mapping) or not all(
            isinstance(e, Mapping) and sorted(e) == sorted(RQ2_FIT_KEYS) and is_sha256(e["record_sha256"])
            and (e["timing_sha256"] is None or is_sha256(e["timing_sha256"])) and isinstance(e["started"], Mapping)
            and all(isinstance(a, str) and _ATTEMPT_ID.fullmatch(a) and is_sha256(s) for a, s in e["started"].items())
            for e in fits.values()):
        problems.append(f"{RQ2_KEY}.fits must map fits to exactly {sorted(RQ2_FIT_KEYS)} with SHA-256 values")
    if not isinstance(other, Mapping) or not all(
            isinstance(rel, str) and _EVIDENCE_PATH.fullmatch(rel) and not {".", ".."} & set(rel.split("/"))
            and (s is None or is_sha256(s)) for rel, s in other.items()):
        problems.append(f"{RQ2_KEY}.other must map folder-relative paths to SHA-256 values (null: not a file)")
    if problems:
        return problems
    inventory: dict[str, str | None] = {}
    for fid, e in fits.items():
        inventory[f"{fid}.json"] = e["record_sha256"]
        inventory.update({f"{STARTED_DIR}/{fid}.{a}.json": s for a, s in e["started"].items()})
        if e["timing_sha256"] is not None:
            inventory[f"{TIMING_DIR}/{fid}.json"] = e["timing_sha256"]
    inventory.update({f"{ATTEMPT_STARTS_DIR}/{a}.json": s for a, s in starts.items()})
    if set(inventory) & set(other):
        problems.append(f"{RQ2_KEY}.other repeats a path bound to a fit or attempt start")
    inventory.update(other)
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        return [*problems, f"{FITS_DIR} is not a directory"]
    try:
        now: dict[str, bytes] = _evidence_files(folder, run_root)
    except EvidenceIngressRefused as exc:                   # refused or uncheckable here: never a pass
        return [*problems, str(exc)]
    except OSError as exc:                                  # the folder cannot be read: refused, never a pass
        return [*problems, f"{FITS_DIR} cannot be read ({type(exc).__name__}: {exc})"]
    files = {}
    for rel, sha in inventory.items():
        if rel not in now:
            problems.append(f"the bound evidence {FITS_DIR}/{rel} is missing")
        elif sha256_bytes(now[rel]) != sha:
            problems.append(f"the bound evidence {FITS_DIR}/{rel} changed")
        else:
            files[rel] = now[rel]
    seen: list[str] = []
    for rel in (rel for rel in now if rel not in inventory):
        kind = "receipt" if _ATTEMPT_RECEIPT.fullmatch(rel) else "partial" if _ATTEMPT_PARTIAL.fullmatch(rel) else None
        doc = _json_or_none(now[rel])
        outputs = doc.get("outputs") if isinstance(doc, dict) else None
        own = isinstance(outputs, dict) and doc.get("attempt_id") == attempt and outputs.get(NAME) == sha256_file(path)
        torn = kind == "partial" and now[rel] is not None and doc is None and _opens_attempt_receipt(
            rel, now[rel], attempt)                                         # a cut while its bytes were written
        if attempt is None or kind is None or kind in seen or not (own or torn):
            problems.append(f"{FITS_DIR}/{rel} is not bound by {RQ2_KEY} (only this attempt's own attempt receipt, "
                            "naming this comparator receipt, or its partial may follow it)")
        seen.append(kind)
    if problems:
        return problems
    try:
        names = unit_fit_names(cfg, settings_from_mapping(r.get("settings"), cfg))
        expect = {"unit": {"cell": cell, "seed": seed}, "synthetic": r.get("synthetic"),
                  "settings": r.get("settings"), "inputs": r.get("inputs")}
        plan = None if attempt is None else _performed_fits(r, cfg)    # the receipt's values, never the accounting's
        derived, errors = _derive_rq2(files, attempt, fits, names, expect, plan)
        derived.update(scope=RQ2_SCOPE, fits_dir=None if attempt is None else folder.relative_to(run_root).as_posix())
        differ = _differences(block, derived, RQ2_KEYS)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        return [f"{RQ2_KEY} cannot be re-derived ({type(exc).__name__}: {exc})"]
    except (MemoryError, RecursionError) as exc:           # a property of the bytes or the host: refused, typed
        return [f"{RQ2_KEY} cannot be re-derived ({type(exc).__name__})"]
    problems += [f"{RQ2_KEY}: {e}" for e in errors]
    if differ:
        problems.append(f"{RQ2_KEY} does not re-derive from its bound evidence in {', '.join(differ)}")
    _check_runtime_values(r, block, problems)
    return problems


def _report_problems(r: Any, path: Path, cell: str, seed: int, *, synthetic: bool, run_root: str | Path,
                     cfg: NonlinearConfig | None, registry: Any) -> tuple[list[str], list[str]]:
    """:func:`check_report`'s findings on the parsed receipt ``r``: the receipt's problems and, for a /7 receipt,
    its runtime accounting's (:func:`_rq2_problems`; a /5 receipt has none to check, a /6 receipt's accounting is
    never admitted, so it is not checked either)."""

    if not isinstance(r, Mapping):
        return [f"{path.name} is not a JSON object"], []
    cfg = cfg or load_config()
    problems = []
    if r.get("schema") not in (SCHEMA, LEGACY_RUNTIME_SCHEMA, LEGACY_SCHEMA):
        problems.append(f"schema is {r.get('schema')!r}, not {SCHEMA!r}")
    source = settings_source(r.get("settings"), cfg) if synthetic else config_source(cfg)
    for key, want in (("stage", "S12"), ("component", COMPONENT), ("cell", cell),
                      ("seed", seed), ("synthetic", bool(synthetic)), ("settings_source", source),
                      ("settings_overlay", dict(cfg.overlay))):
        if r.get(key) != want:
            problems.append(f"{key} is {r.get(key)!r}, not {want!r}")
    try:
        require_scope_unit(cell, seed, cfg)
    except OutOfComparatorScope as exc:
        problems.append(str(exc))
    if r.get("config_sha256") != {k: sha256_json(v) for k, v in cfg.sections.items()}:
        problems.append(f"the configuration sections differ from configs/transition.yaml and {SETTINGS_OVERLAY}")
    if r.get("grid") != [{"learning_rate": lr, "weight_decay": wd} for lr, wd in cfg.grid]:
        problems.append("the searched grid differs from the configuration's")
    if r.get("settings_sha256") != sha256_json(r.get("settings")):
        problems.append("the settings hash does not match the recorded settings")
    _check_inputs(r, Path(run_root), cell, seed, problems)
    if not synthetic:
        _check_real_settings(r, cfg, problems)
    _check_full_train_block(r, Path(run_root), cell, seed, problems)
    _check_complete(r, cfg, cell, seed, problems)
    layout = Layout(Path(run_root))
    try:
        t = load_transition(layout.transition(cell, seed, "full"))
    except TRANSITION_ERRORS as exc:
        problems.append(f"the full-train transition cannot be read ({type(exc).__name__}: {exc})")
        t = None
    _check_targets(NAME, r.get("targets"), r.get("kinds"), None, r, layout, cell, seed, t, registry, problems)
    if "f2_per_feature" in r:
        problems.append("f2_per_feature is retired: train out-of-fold entries are never F2 entries (PI decision Q17)")
    for eid, est in (r.get(TRAIN_OOF) or {}).items():
        if not _descriptive_train_entry(eid, est):
            problems.append(f"{TRAIN_OOF}/{eid} must stay descriptive: a .train id, partition train, exposure "
                            "descriptive, no family or candidate family and never a p-value (PI decision Q17)")
    try:
        settings_from_mapping(r.get("settings"), cfg)
        folds = r["folds"]
        again = evaluate_criterion([f["pooled_ridge"] for f in folds], [f["pooled_nonlinear"] for f in folds],
                                   {n: {k: v for k, v in iv.items() if k != "degrades"}
                                    for n, iv in r["criterion"]["core"].items()}, cfg)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        problems.append(f"the receipt cannot be re-evaluated ({type(exc).__name__}: {exc})")
    else:
        for key in ("better", "h4_decision", "n_folds_meeting", "n_folds_ne", "folds_part", "core_part",
                    "verdict_rests_on_single_target_guard", "single_guard_target"):
            if again[key] != r["criterion"].get(key):
                problems.append(f"criterion {key} recomputes to {again[key]!r}, not {r['criterion'].get(key)!r}")
        for key in ("better", "h4_decision", "verdict_rests_on_single_target_guard", "single_guard_target"):
            if r.get(key) != again[key]:
                problems.append(f"the top-level {key} differs from the criterion")
    _check_ensemble_and_cap_hits(r, cfg, problems)
    return problems, _rq2_problems(r, path, Path(run_root), cell, seed, cfg) if r.get("schema") == SCHEMA else []


def check_report(path: Path, cell: str, seed: int, *, synthetic: bool, run_root: str | Path,
                 cfg: NonlinearConfig | None = None, registry: Any = None) -> None:
    """Freeze check of one receipt against the run mode (``synthetic``) and the run root: identity, schema, mode and
    settings source, the Q18 scope, configuration (with the settings overlay), grid and settings hashes, a real
    receipt's settings against the overlay and the pending-amendment hold, the input files' SHA-256 on disk, the
    unit's full-train mapper files (PI decision Q17), completeness (targets, per-feature entries, failed folds,
    per-fold per-target blocks, core intervals), the ordered targets and kinds against ``registry``'s transition
    targets, the bound S12 receipt and the bound ``T`` (:func:`_check_targets`; integrator finding R5), the
    descriptive per-feature train out-of-fold entries and ensemble (no family, no p-value), the cap hits, and the
    criterion (with its disclosure flag) and the ensemble recomputed from their stored per-fold pooled errors and core
    intervals. A /7 receipt's RQ2 runtime accounting must also be admissible (:func:`_rq2_problems`: bound evidence
    unchanged and read within the ingress bounds, nothing unbound, every performed fit bound, re-derived exactly,
    runtime values null unless ``MEASURED``), so the freeze closure (:func:`closure_items`) never binds a changed,
    forged, incomplete or unbound accounting; an accounting this process cannot check (no held-read capability off
    Linux, an unreadable folder, a ``MemoryError``, a too deeply nested evidence document) refuses the receipt too,
    fail closed (review round 2, MAJOR-1 and MINOR-2). The one exception is a withheld accounting the producer
    recorded: it binds no evidence and is checked in its exact form only, so it passes on any host, and so does a
    receipt-only rewrite of an accounting into that form (``NE``, never a number; review round 2, MINOR-1). A /5
    receipt (:data:`LEGACY_SCHEMA`) or /6 receipt (:data:`LEGACY_RUNTIME_SCHEMA`) is checked without accounting: its
    bytes stay bindable, but :func:`rq2_runtime` refuses its runtime. A receipt that is not UTF-8 JSON within the
    parser's limits is a :class:`ContractError` too (review round 3, MINOR-1)."""

    try:
        r = read_json(path)
    except ValueError as exc:                               # not UTF-8, not JSON, an over-long integer
        raise ContractError(f"{path.name} cannot be read as JSON ({type(exc).__name__})") from None
    problems, runtime = _report_problems(r, path, cell, seed, synthetic=synthetic, run_root=run_root, cfg=cfg,
                                         registry=registry)
    if problems or runtime:
        raise ContractError(f"{path.name}: " + "; ".join(problems + runtime))


def rq2_runtime(path: Path, cell: str, seed: int, *, synthetic: bool, run_root: str | Path,
                cfg: NonlinearConfig | None = None, registry: Any = None) -> dict[str, Any]:
    """The one boundary through which RQ2 reads a comparator unit's runtime (integrator ruling of 24 October 2026,
    option c); no consumer reads ``runtime_seconds`` from a receipt directly. The receipt is read once and checked
    whole (:func:`check_report`'s checks, a plain :class:`ContractError` when it fails them). Returns ``status``
    (``MEASURED`` or ``NE``), ``value`` (``MEASURED``: per fold the ridge and network fit-loop seconds and the
    full-train mapper's seconds, of the exact ``scope``; ``NE``: null), ``reason`` and ``reasons`` (null and empty
    when ``MEASURED``), ``scope`` and ``diagnostic`` (the accounting's components and this call's
    :data:`DIAGNOSTIC` seconds: observations, never a total). Refuses with :class:`LegacyRuntimeRefused` for a /5 or
    /6 receipt and :class:`RuntimeAdmissionRefused` for a missing or unreadable receipt, another schema, a missing,
    malformed, changed, incomplete or unbound accounting, or bound files that cannot be read or checked within the
    ingress bounds in this process (off Linux, an unreadable folder, a ``MemoryError``, a too deeply nested document;
    every finding named, the runtime's first): neither a number nor ``NE`` comes from those. A withheld accounting the
    producer recorded is returned as ``NE`` (:data:`RQ2_WITHHELD`)."""

    try:
        r = read_json(path)
    except (OSError, ValueError, MemoryError, RecursionError) as exc:   # missing, unreadable, not UTF-8 or JSON
        raise RuntimeAdmissionRefused(path.name, [(f"the comparator receipt cannot be read as JSON "
                                                   f"({type(exc).__name__})")]) from None
    schema = r.get("schema") if isinstance(r, Mapping) else None
    if schema == LEGACY_SCHEMA:
        raise LegacyRuntimeRefused(path.name, [(f"a {LEGACY_SCHEMA} receipt carries no runtime accounting, so "
                                                "whether its unit was resumed cannot be established (its bytes are "
                                                "kept, never migrated)")])
    if schema == LEGACY_RUNTIME_SCHEMA:
        raise LegacyRuntimeRefused(path.name, [(f"a {LEGACY_RUNTIME_SCHEMA} receipt's runtime accounting predates the "
                                                f"performed-fit coverage and the attempt-start witness of {SCHEMA}, "
                                                "so neither complete fit coverage nor an unlost unit start can be "
                                                "established (its bytes are kept, never migrated)")])
    if schema != SCHEMA:
        raise RuntimeAdmissionRefused(path.name, [f"schema {schema!r} carries no {SCHEMA} runtime accounting"])
    try:
        problems, runtime = _report_problems(r, path, cell, seed, synthetic=synthetic, run_root=run_root, cfg=cfg,
                                             registry=registry)
    except (OSError, MemoryError, RecursionError) as exc:   # a bound file cannot be read or held in this process
        raise RuntimeAdmissionRefused(path.name, [f"its bound files cannot be read ({type(exc).__name__}: {exc})"]) \
            from None
    if runtime:                                             # every finding named, the runtime's first
        raise RuntimeAdmissionRefused(path.name, runtime + problems)
    if problems:
        raise ContractError(f"{path.name}: " + "; ".join(problems))
    block, folds, ftm = r[RQ2_KEY], r["folds"], r["full_train_mapper"]
    measured = block["status"] == RQ2_MEASURED
    return {"status": block["status"], "reason": block["reason"], "reasons": list(block["reasons"]),
            "scope": block["scope"],
            "value": {"folds": [{"fold": f["fold"], **f["runtime_seconds"]} for f in folds],
                      "full_train_mapper": ftm["runtime_seconds"]} if measured else None,
            "diagnostic": {**block["diagnostic"], DIAGNOSTIC: {"folds": [f[DIAGNOSTIC] for f in folds],
                                                               "full_train_mapper": ftm[DIAGNOSTIC]}}}


__all__ = ["AMENDMENT", "ATTEMPT_STARTS_DIR", "CONFIG_SOURCE", "DIAGNOSTIC", "ENVIRONMENT_KEYS", "F2_HOLD",
           "F2_HOLDS", "FITS_DIR", "FIT_ATTEMPT_START_SCHEMA", "FIT_SCHEMA", "HOLD", "LEGACY_RUNTIME_SCHEMA",
           "LEGACY_SCHEMA", "MAPPER_NAME", "MAPPER_RECEIPT_NAME", "NAME",
           "RESUMED_RUNTIME_PENDING_RULING", "RIDGE_HOLD", "RQ2_KEY", "RQ2_MEASURED", "RQ2_NE", "RQ2_REASONS",
           "SCHEMA", "SYNTHETIC_UNITS_KEY", "TRAIN_OOF", "UNMEASURED", "AmendmentPending", "EnvironmentDrift",
           "EvidenceIngressRefused", "F2DefinitionPending", "FitEvidenceRefused", "FitRecordRefused", "FitStore",
           "InputsChanged",
           "LegacyRuntimeRefused", "OutOfScope", "PendingNonlinearSettings", "PendingRidgeComparator", "ReceiptDiffers",
           "ReceiptExists", "RuntimeAdmissionRefused", "SealedPartition", "array_sha256", "build_f2_report",
           "build_report", "check_mapper", "check_report", "closure_items", "closure_units", "comparator_path",
           "config_source", "environment_identity", "expected_inputs", "f2_eligible_targets", "f2_input_paths",
           "f2_test_entries", "f2_test_stage", "fit_document", "fit_name", "fit_unit_identity", "fits_dir",
           "library_files", "load_mapper", "mapper_documents", "mapper_path", "mapper_receipt_path", "new_attempt_id",
           "nonlinear_comparator_stage", "overlay_settings", "publish", "receipt_path", "require_unit",
           "resolve_settings", "rng_identity", "rq2_runtime", "settings_source", "target_authority",
           "train_oof_entries", "unit_fit_names"]
