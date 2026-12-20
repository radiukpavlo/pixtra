# results_pipeline

Turns verified aggregate releases of the CXR preliminary 2x2 and the ISIC 2017 study into manuscript values,
supplementary tables, draft figures and a number-provenance map. Built by the RESULTS PIPELINE lane under the
integrator's build go `requests/20261119-134220Z_standin_integrator_to_RESULTS_PIPELINE_lane_RULINGS_X1_X8_D1_D7_BUILD_GO.md`
(tier B, synthetic inputs only). A run on a real release is tier A: it needs the integrator's go per release, and
its output goes to Reviewer 2's number check.

## Rules the code enforces

- It reads **only release folders**: `RELEASE.json` plus allowlisted aggregate `.json` files at their run-root
  paths (`contracts.py`). Per-image files, `.npy`/`.npz`/`.parquet`/`.csv`, logs, data, artifacts and checkpoints
  cannot pass the allowlist.
- It imports neither `pilot/` nor `isic/`. Every number is fetched by RFC 6901 pointer; the only computations are
  the declared derivations in `ledger.DERIVATIONS` (ranges, 1 - x, counts, dates), each logged as such.
- A synthetic release is refused unless `--allow-synthetic` (tests only); synthetic and real releases never mix.
- Output is ASCII with LF line endings and deterministic (byte-identical on a rebuild). A build writes into a staging
  folder beside `--out` and renames it only when every file is written; a refused or failed build leaves nothing.
  `--out` may not be a link or junction. Copied non-ASCII text (archive attributions) prints as LaTeX accents and
  Markdown HTML entities; a character with no LaTeX form refuses the build.
- Every producer-written cross-file SHA-256 among the copied files is checked (`release.py` docstring; review
  20261119-140755Z H1/H2), within a release and again across the releases of a build or a `verify`.
- JSON with duplicate object keys is refused; `RELEASE.json` may not hold NaN or Infinity; release paths that differ
  only in letter case are refused.

## Use (from the clone root)

```
python -B -m results_pipeline verify --release <release folder>
python -B -m results_pipeline build --release <cxr c3agg> --release <cxr c5_primary> [--release <cxr c5_ensemble>] \
    --release <isic test opening (seed 1, carrying seeds 2-3)> --out <new empty folder> \
    --isic-config <isic/configs/isic2017.yaml at the study commit> \
    [--format-json fmt.json] [--isic-test-variant full] [--perm-fidelity-book primary_shared_geometry]
```

Exit 0 = done; exit 2 = refused (reason on stderr; nothing written for a refused build).

## RELEASE.json (`results_pipeline.release/1`; filled by the custodian, rulings X1/X2)

```
{"schema": "results_pipeline.release/1",
 "study": "cxr_prelim" | "isic2017",
 "point": "c3agg" | "c5_primary" | "c5_ensemble" | "test_opening",
 "seed": null (CXR) | 1 (ISIC: the one release is the seed-1 test opening; seeds 2-3 travel inside it),
 "synthetic": false,
 "created_utc": "...Z",
 "release_rule": "the rule and the file that allow the read",
 "pass_note": "Claude main's pass note: path and SHA-256",
 "files": [{"path": "results/factorial.json", "bytes": 1234, "sha256": "<64 hex>"}]}
```

Required per point: `c3agg` results/factorial.json and results/grid_vs_gradcam.json; `c5_primary`
vsel/inference/INFERENCE_RECEIPT.json and vsel/allocation_receipt.json (plus every DONE certification, and the
frozen rulebooks if copied); `c5_ensemble` vsel/inference/ENSEMBLE_RECEIPT.json (plus its DONE files);
`test_opening` the test results and the validation-pass results, both STARTED/COMPLETED pairs and the
train-analysis receipt with every output it names. Cache receipts, the cross-split audit, the figure-selection
record and OPS_SUMMARY.json are optional. Seeds 2-3 (PI FINAL 1642 B; ISIC lane d32998dd), in the same ISIC
release: `results/validation_pass/SENSITIVITY_SEEDS_RESULTS.json` and `results/test_opening/TEST_SENSITIVITY_SEEDS.json`
(required when the COMPLETED record names them, and byte-bound to it; the test file must name the release's seed-1
freeze receipt and the sensitivity freeze both COMPLETED records name), and `results/seed_sensitivity/`
(`SEED_SENSITIVITY_RECEIPT.json`, which binds every per-seed file, the seed-1 train-analysis receipt and the config).

## OPS_SUMMARY.json (`results_pipeline.ops_summary/1`; filled by the integrator, ruling X6)

```
{"schema": "results_pipeline.ops_summary/1", "study": "cxr_prelim" | "isic2017", "label": "...",
 "created_utc": "...Z", "source": "integrator run records",
 "fits": {"planned": 24, "completed": 24, "not_run": ["<fit id>", ...]},
 "gpu_hours": {"total": 61.5, "per_fit_min": 2.4, "per_fit_max": 3.9, "unit": "GPU-hours"},
 "node_hours": {"total": null | 7.5},
 "run_dates": {"first_utc": "...Z", "last_utc": "...Z"},
 "resumes": [{"fit": "cnxt_grid/fold3", "utc": "...Z", "cause": "power loss", "resumed_epoch": 5}]}
```

CXR requires `gpu_hours.total/per_fit_min/per_fit_max`; ISIC requires `node_hours.total`. The CXR summary is
released at its own point `ops` (integrator 171742Z, 172311Z), whose only file is OPS_SUMMARY.json; any other file is
refused. The slots read the ten required pointers only; extra keys are accepted.

## The CXR `prelim_inputs` point (integrator 173526Z, 173654Z)

Exactly three files: `cohort_summary.json` (the Git-tracked pilot 01 cohort summary, blob 5a3747e9 at the
integrator clone 6a0dbec), `C0_RECEIPT.json` (the G3 C0 receipt) and `prelim01.yaml` (the preliminary run's config,
blob f57cf8da, safe-loaded with PyYAML). The receipt must have `/passed` true, `/recorded/tracked_summary_sha256`
equal to the copied summary's SHA-256 and `/config_sha256` equal to the copied config's SHA-256; any other file is
refused, and the three files are refused in every other point. Slots: train-studies and train-patients
(`/n_train_studies`, `/n_train_patients`), heads-list (`/heads`, joined) and n-aux-heads (keys of `/aux_heads`) from
the summary; run-seed, lr, wd, effective-batch, max-epochs and patience from `/classifier/seed`, `/lr`,
`/weight_decay`, `/effective_batch`, `/max_epochs`, `/patience` of the config, printed as written (derivation
`config_value`). qc-exclusions is C0 `/recorded/rebuild/decode_failures` (train studies whose image failed decoding
or the pixel check; a passed C0 has none) and bootstrap-replicates is `/evaluation/n_boot` of the config, one slot
for the C3 AUROC, rho and grid-minus-GAP intervals (integrator 175743Z section 2; pipeline 180306Z checks (c)-(e)).
microbatch-by-backbone is retired (Claude main 173859Z).

Declared ISIC slots (Claude main 173131Z): isic-qc-exclusions prints `none` (D2, derivation `declared`; the ruling's
line is the logged source) and isic-fold-admission prints the first 12 hex digits of the SHA-256 of the released
`artifacts/sealing/VALIDATION_PASS_COMPLETED.json` (D3, derivation `file_sha`; nothing inside the file is read).

## Outputs

`results_values.tex`, `slot_status.tsv`, `missing.txt`, `not_run.txt`, `direction_suggestions.txt`,
`tables/*.tex|.md`, `figures/*.svg|.pdf`, `number_provenance.json|.csv`, `assets.json` (see `build.py`).

## Proposal for Manuscript_2 (decision D2, theirs)

Replace the r25 placeholder macro by a lookup, and input the values file in the preamble:

```
\input{results_values.tex}
\newcommand{\resultslot}[1]{\ifcsname rv@#1\endcsname\csname rv@#1\endcsname\else\textbf{[RESULT: \detokenize{#1}]}\fi}
```

A slot without a printable value keeps `[RESULT: key]`; the key is printed with `\detokenize` because slot names
contain underscores (Manuscript_2 fold note, relayed 142700Z). Names inside `\csname` need no escaping. No
manuscript sentence changes per number. Slot targets: `manuscript_slots.py`, generated from the r32 qc/boot commit
(cxr-manuscript ffe06e8 on 29c6019, integrator 182310Z section 3; 212 `\resultslot` and 15 `\recordslot` names,
227 in all: r31 less the reworded rb-wilson-valsel-cnxt_grid and the retired microbatch-by-backbone): `R32_SLOTS`
(200 results), `TABLE_SLOTS` (13 table-body placeholders: 4 built, 9 gated, written only with their release, and 0
waiting for a release and a layout commit; a test keeps this count equal to the registry),
`RETIRED_SLOTS` (empty) and `R32_RECORD_SLOTS` (15 records, never produced).

## Rulings applied (134220Z) and open items

- D1 format: `fmt.DEFAULT_FORMAT` (3 decimals; "est (lo to hi)"; minus `$-$`); one JSON file switches it.
- D3 `perm-geom-<cell>` = null mean with its 95 % range; D4 primary-cell centre pointing and n; `head_last_stage`.
- D5 ISIC test classifier: default `full` (plan l.507, config l.115 at 2ed2d89; integrator 140900Z).
  `--isic-config` binds the study config: its bytes must hash to the seed-1 train-analysis receipt's
  `config_sha256`, and its `primary_classifier` must equal the variant used, or the build is refused.
  It is mandatory for any build that includes an ISIC release (integrator 141520Z); a CXR-only build omits it.
- D6 ISIC rho and delta rho out of fold in the table slots, `-test-` slots separate. Slot names: r28 (ISIC
  section v4; the same names as the manuscript helper's v3:`isic-test-rb-coverage-cnxt_grid` = coverage by rules,
  `isic-test-rb-qualcov-cnxt_grid` = qualified coverage; `isic-mass-lesion-uniform-{oof,test}-cnxt_grid`;
  `isic-test-linked-val`).
- X3 AP, Brier, ECE: point values only. X4 localisation = mass share. X5 seeds: primary slots read seed 1 only. PI FINAL
  1642 B (`seeds_isic.py`): per-seed estimates of seeds 1-3 and their range, sensitivity class, for the training-side,
  validation-side and test-side endpoints, in `supp_isic_seeds` and the 16 `isic-seeds-*` range slots
  (`ADOPTED_SEED_SLOTS`, adopted unchanged by Manuscript_2 20261120-000500Z; `PIPELINE_PROPOSED_SLOTS` is empty); a seed 2-3 unit the producer reports as not_run, not_run_declared, evaluation_failed
  or partial prints that status, never a number, and a range names it, e.g. `0.800 to 0.812 (seed 3: not run)`. X7 counts without a released source print
  `[SOURCE NEEDED]`. X8/D7 overlay panels: `figures.render_isic_overlay_panels` refuses (deferred).
- Flags A-F (20261119-134340Z): A paired difference at 4 x 4; B uniform baseline from cnxt_grid; C pattern shares
  as their range; D "qualified" for the validation agreement; E criteria "criterion 1: met / not met / NE;
  criterion 2: ...; criterion 3: coverage (interval)"; F test-validation links in the proposed slot
  `isic-test-linked-val`.
- H4 (integrator 155000Z): `isic-ne-targets` counts only the 16 rho_ISIC pattern-geometry targets (4 patterns x
  area_in_lesion, centroid_x, centroid_y, peripheral_share). D11 (lane 153818Z Q3; Manuscript_2 155500Z):
  `supp_isic_targets` is a 23 x 8 matrix (a longtable): the 23 targets as rows, family-major (area / centroid /
  peripheral share; lesion and presence "separate, not in the aggregate"), and the 4 cells x 2 splits as columns
  (cnxt_grid first; OOF, then the full test split). An entry is "yes" or the codes of the producer's `ne_reasons`
  (F not fitted in every fit, G observed in fewer than 20 held-out groups, B training-mean baseline error not
  positive; analysis.py:340-344), and M when no released source holds it; a reason without a code refuses the build.
  The caption names the three estimability rules and the legend. The producer's per-target `n_groups` is not printed;
  it stays in the Markdown companion ("yes (n groups)") and in number_provenance.
- Rulebook tables (Manuscript_2 160500Z / 161800Z; lane source map 155847Z). `supp_isic_rulebooks` (quantities as
  rows, cells as columns): the fold rulebooks (rules per fold and certified rules on the gate roles as ranges, no
  means; held-out fidelity and certified coverage; CART, 1R and majority baseline fidelity on the rows where the
  baseline decides) and the full-train rulebook (its rules; "qualified non-default rules (validation)" and "default
  rule qualified: yes/no" from the validation agreement; on test fidelity, rule coverage, qualified coverage,
  criteria 1-2 met / not met and "criterion 3: reported qualified coverage (no threshold)"). `supp_cxr_rulebooks`
  (one row per cell): the frozen full-train rulebook against each fold model's decisions (fidelity range only,
  `per_fold_diagnostic`) and the E26 ensemble sensitivity (`ensemble_sensitivity`: rules, certified rules, fidelity
  and coverage of the overall and certified routes), gated by the ENSEMBLE receipt; no mean, no permutation column.
- PI FINAL 1655 additions (integrator rulings 151100Z; `additions.py`; code only, layouts PROVISIONAL):
  release points ISIC `attribution`, `ham10000`, `case_figure`, `new_fits` (seed 1, seeds 2-3 inside) and CXR
  `attribution`, `chexlocalize`, each under `results/<dir>/`. A point carries either its outputs plus the producer
  receipt (`outputs` binds every copied file both ways; `amendment_row` and `plan` name the dated row and the
  reviewed plan) or one `NOT_RUN_DECLARATION.json` alone (its `record` is a requests/ file by Claude main or the
  stand-in integrator; `decided_by` names the authority, starting with "Claude main", "stand-in integrator" or
  "PI FINAL", e.g. "Claude main 150744Z section 3 and PI FINAL 0938"; all slots of the addition then print "not
  run"; N6, Claude main 160025Z: `reason` is at most 300 printable ASCII characters; N3: `created_utc` is a real
  calendar time). EVERY results release, the four existing points included (PI FINAL 0938; Claude main 151043Z
  section 2), needs `created_utc` and the pass-note stamp (`requests/<YYYYMMDD-HHMMSSZ>_<name>.md (sha256 <hex>)`) no
  later than 2026-11-25T12:00:00Z, each a real calendar time (N1: a strptime round trip); only a NOT_RUN declaration
  (it reports a miss) is exempt.
  `new_fits` (NEW LANE 1 181831Z step C; integrator 182207Z) carries the producer's three per-seed receipts
  `seed<s>/NEWTRAIN_ANALYZE_RECEIPT.json` (seeds 1-3, schema `isic2017.newtrain_analyze/1`), each binding exactly its
  own seed's seven files (`seed<s>/<bb>_{grid2,grid8,cbm}.json` and `seed<s>/contrasts.json`); every file carries the
  required pointers of `contracts.NEW_FITS_REQUIRED` (a refusal names the pointer); `code_sha256` is never compared
  across seeds. The receipts hold no `amendment_row` or `plan`: instead `release_rule` must cite the plan's full
  sha256 and both full row commits (`additions.NEW_FITS_PLAN`, `NEW_FITS_ROWS`), checked in `load_release` beside
  the cut-off check, before any listed file is read; every other point keeps the receipt keys.
  The only non-JSON files ever accepted are `results/case_figure/fig_isic_cases.{pdf,svg}`, bound in
  CASE_FIGURE_RECORD.json and never decoded; the record binds `selection_record_sha256` (CASE_FIGURE_SELECTION.json),
  `rule_record_sha256` (the rule record CASE_FIGURE_RULE.json; integrator 161430Z) and (PI FINAL 1741
  decision 2) `fold_record_sha256` and `map_array_sha256` of every stored held-out map it read, and carries
  `"label": "Exploratory, post hoc."` (LOW-1). Its panels are ISIC 2017 training images under CC0 / CC BY only,
  never HAM10000, a test-split image or an NC licence, each with `isic_id`, `licence`, `attribution` (empty only for
  CC0) and `retrieved_utc` (Claude main 160151Z). A stratum without a panel is listed in `empty_strata` (Claude main
  155532Z option A; names adopted by the integrator) as exactly `{outcome, disposition, code, n_walked}`
  (integrator 161536Z, MEDIUM-3): code `empty` or `no_candidates` with "no eligible CC0/CC BY image", or
  `unreachable` with "no usable licence answer before an eligible image"; `n_walked` is checked only as an integer
  >= 0 and its value is never read or printed. Panels and empty strata name TP, FN, FP and TN exactly once. `supp_isic_figsources` adds one
  credit row per rendered panel (placement "case figure"; CC0 prints "none required"; no row for an empty stratum),
  and its caption then carries "Exploratory, post hoc.". Caption builder (Claude main 161504Z, MEDIUM-4): each panel
  also carries `label` (a non-empty string or an integer), `prediction` (a non-empty string or a finite number) and
  `heldout_fold` (an integer >= 0); the build writes `fig_isic_cases_caption.tex` (one line per panel in TP, FN,
  FP, TN order, "<outcome>: <isic_id>, held-out fold <k>; label <label>; prediction <prediction>.", and the ruled
  disposition for an empty stratum), which Manuscript_2 inputs after its fixed lead text. A refusal names the key,
  never its value. The provenance rows of the credit rows and caption lines (integrator 162718Z, Claude main
  162754Z) keep the source, hash, `isic_id`, `licence`, `attribution` and `retrieved_utc`, and never the outcome
  (stratum), label or prediction: a credit row logs its printed cells without the outcome cell, a caption line logs
  a placeholder. F1 (integrator 165552Z, Claude main 165707Z): their place is the neutral `case_figure/credit` or
  `case_figure/caption` and their pointer is `/panels[isic_id=<id>]`, never a panel index or the figure position, so
  number_provenance (sorted by asset, place, source, pointer) lists them by `isic_id`; the built table and the caption
  file keep the figure order. Any table flagged `post_hoc` without that label in its caption refuses the build
  (LOW-1).
- Table layout (Manuscript_2 163641Z section 2: six overfull boxes in r30 revision 4 from plain `l` columns): every
  built table uses n equal, ragged-right paragraph columns that together fill `\linewidth`
  (`>{\raggedright\arraybackslash\hspace{0pt}}p{...}`, the array package only), `\footnotesize`, or `\scriptsize`
  with a 3pt column gap from `WIDE_TABLE` = 8 columns; an escaped underscore is followed by `\hspace{0pt}` so a long
  identifier breaks and hyphenates. A synthetic build compiled with the r30 supplement preamble had 13 overfull
  boxes before and 0 after.
  The 418 proposed addition slots (`additions.SLOTS`, the grammar of plan 150434Z section 2) stay MISSING until each
  producer's layout commit adds the value pointers and tables, which carry "Exploratory, post hoc.".
  Producer layouts (integrator 213010Z; pointers read from the producer code through `git show`, never from a
  released file; `additions.value_slot`): ISIC attribution (attrib_benchmark.py at 533b653):
  `isic-attr-<metric>-<method>-<cell>` reads `ATTRIBUTION_BENCHMARK.json` `/cells/<cell>/methods/<method>/...` and
  `isic-attr-diff-...` reads `/cells/<cell>/paired_minus_exact/<method>/...`, with `mass` = `regions/lesion/mass_share`,
  `point` = `regions/lesion/pointing`, `del` = `deletion_auc`, `ins` = `insertion_auc` (group-weighted means with the
  group bootstrap interval; a producer NE prints NE). CXR attribution (s18_attrib_benchmark.py at 7aee5cb): the same
  paths with `mass` = `mass_share` (s13 box mass share), `point` = `cell_hit` (s13 4x4 cell pointing), `del` =
  `deletion_auc`, `ins` = `insertion_auc` (patient-weighted with the patient-cluster interval); a cell written as
  `{"status": "NE"}` (no eligible image) makes all its slots NE; `cxr-attr-grids-n-cnxt_grid` reads
  `AGGREGATE_GRIDS.json` `/cells/cnxt_grid/n_images`; the per-grid counts `cxr-attr-grids-n-exact-cnxt_grid` and
  `cxr-attr-grids-n-gradcam-cnxt_grid` (integrator 221451Z section 5) read `/cells/cnxt_grid/exact_grid/n` and
  `/cells/cnxt_grid/gradcam/n` (the maps with a finite normalised positive map; s18 at 7aee5cb l.338-343), which
  can be lower than `n_images`; the excluded counts are not printed.
  CheXlocalize (s18b_chexlocalize.py and chexlocalize_eval.py at 21cf0433; PI FINAL 2344, integrator 214619Z,
  rulings 214236Z; released by PI FINAL 2011 decision 3's blind route: NEW LANE 2's script b51cb146 writes
  `CHEXLOCALIZE_AGGREGATES.json`, the primary cell only, with every leaf `{mean, lower, upper}`, and the bare-name
  `CHEXLOCALIZE_RELEASE_RECEIPT.json`; the pointer paths are unchanged): the grammar carries a method token, `cxr-chexloc-<metric>-<path>-<method>-<cell>` (160 slots;
  the un-tokened main-text names are retired). View rule `all` (PIN-4 primary); `miou` = setting A `A_iou` (PIN-7
  primary), read at `/cells/<cell>/methods/<method>/A_iou/all/tasks/<Task>`; `hit` at `.../hit/all/tasks/<Task>`;
  `mass` and `point` at `.../ours_patient_bootstrap/all/<Task>/{mass_share,pointing_4x4}`. An evaluation
  `{mean, lower, upper, ...}` prints `mean` with `[lower, upper]` (ledger shape; `n_rows`, `n_nan` and
  `full_sample_mean` are never printed); an evaluation or view written `{"status": "NE"}` prints NE; a cell that
  was not requested is MISSING. `supp_cxr_chexlocalize`: the primary cell, all five methods, rows by method and
  pathology plus the producer's overall value; columns setting A (primary), hit, mass share, 4x4 pointing, then
  setting B and the frontal-only view beside it; label "Exploratory, post hoc."; the human benchmark is cited by
  the text, never computed. Gated (review 221823Z LOW-1, ruling (a), integrator 221900Z): written only with the
  CheXlocalize release (its producer receipt: values) or its NOT_RUN declaration (every value cell "not run");
  with neither, no table.
- Attribution layout (plan 150434Z sections 2.1-2.2; variant V2, Claude main 141343Z; Manuscript_2 135854Z). Tables,
  each gated on its study's attribution release (no release, no file), every value cell an existing addition slot
  (`additions.value_slot`; no new value pointer): `supp_<s>_attr_benchmark` (cell x method, 4 x 5 rows; mass share,
  pointing, deletion and insertion AUC with their intervals) and `supp_<s>_attr_paired` (cell x method minus exact,
  4 x 4 rows; caption: paired bootstrap intervals, no adjustment for multiple comparisons). Captions start with
  "Exploratory, post hoc."; the CXR ones add "Preliminary, single seed, development-stage.". No random-order row
  (V2). `supp_cxr_attr_benchmark` carries one caption sentence with the IG completeness counts per cell
  (`/cells/<cell>/ig_completeness/{n_over_tolerance,n_images}`, s18 at fca2bc5 l.345-346; NE for an NE cell).
  Figure 4 `fig_attr_benchmark` ((a) ISIC, (b) CXR; one panel per metric; per cell the five methods with their
  intervals; sized to the 510 x 170 pt placeholder box), from the same slots; a value that is not OK is its format
  word (NE, "not run"; MISSING has none and prints its status), never drawn; a study without its release is one
  labelled empty row. Figure 6a `fig_cxr_grids` (item 16;
  D47): the primary cell's mean exact-grid and Grad-CAM 4x4 maps (`/cells/cnxt_grid/{exact_grid,gradcam}/
  mean_normalised_positive_4x4`, s18 at fca2bc5 l.347-354) from AGGREGATE_GRIDS.json ONLY
  (`figures.grids_matrices`), on an empty canvas with one shared colour scale; the n per panel from the grids-n
  slots; a null map or an NE cell prints NE and draws nothing; anything but a 4x4 of finite numbers refuses the
  build. The drawn maps are in the provenance under the asset `fig_cxr_grids`.
- New fits layout (PI FINAL 2011 decision 1 and FINAL 2102: build (i); plan 182504Z with addenda 182611Z and
  182832Z; NEW LANE 1 181831Z sections 4-5; pointers read at 461e631). Seed 1 (`seed1/<file>`) fills the primary
  slots: `isic-abl-{oof-auroc-mel,rho-oof,mass-lesion,rb-fidelity,rb-qualcov}-{2x2,8x8}-<bb>` read
  `<bb>_grid{2,8}.json` `/classification/Y_melanoma/auroc`, `/rho_mae/aggregate/rho`,
  `/localisation/grid/lesion/mass_share` (the exact grid at g x g; Claude main 182143Z), `/rules/routes_heldout/
  {fidelity,qualified_coverage}`; `isic-cbm-oof-{auroc-mel,auroc-sk,concept-auroc-<p>}-<bb>` read `<bb>_cbm.json`
  `/classification/Y_<head>/auroc` and `/concepts/<p>_present/auroc`. `isic-seeds-*` is the range over seeds 1-3
  (`seeds_isic.seed_range`: min to max, no mean, no pooling, no selection). `isic-abl-del-*` and
  `isic-abl-rb-nrules-*` stay MISSING with their reason (not used in the text; Claude main 182143Z). Tables, each
  gated on the new_fits release, long form with "Seed 1 (95% CI)" and "Seeds 1-3 (range)" (Manuscript_2 182722Z):
  `supp_isic_cbm` (2 backbones x 9 quantities: both AUROCs, the four concept AUROCs, rho and delta rho against the
  main study's 4x4 grid and GAP cells from `contrasts.json` `/contrasts/<cell> - <main>/mae/delta`),
  `supp_isic_grid_ablation` (2 backbones x 2x2, 4x4, 8x8 x 6 quantities; the 4x4 rows are the main study's seed-1
  cells, with "--" in the range column and a pointer to `supp_isic_seeds`) and `supp_isic_grid_deletion` (D1: the
  record's deletion and insertion AUC per order and the paired exact-grid minus Grad-CAM difference, on all images
  and on melanoma positives). Captions start with "Exploratory, post hoc."; delta rho and the paired rows carry
  the no-adjustment sentence. `supp_isic_localization` is a longtable (R-ALL8B-1: it no longer floats past the
  attribution longtables; a synthetic compile showed the number order at 0 added pages).
- PI FINAL 0736 decision 4 (integrator 054310Z; `eligible_cxr.py`): the c3agg release must carry
  `results/<cell>/review_checks.json` for every cell; only its `/data/eligible_only_primary` block is read (s09 at
  63d22e6). The proposed slots `cxr-eligible-rho-oof-<cell>` print the eligible-only rho with its interval, or, for
  the empty form (never by cell name), "not computed: no box-geometry family was eligible in all five folds".
  `supp_cxr_eligible_only` adds the families used (producer order; "none") and the per-target counts from
  `eligible_in_all_folds` (folds of 5; not metric values). A missing or malformed block, or families that disagree
  with the counts, refuses the build.
- `perm-fidelity-cnxt_grid` reads the s12 book `primary_shared_geometry` (integrator 140900Z; s12_factorial.py
  l.62 at 6a0dbec).
- Figure 3 (Manuscript_2 155500Z; lane 155206Z section 1; integrator answer to 160555Z): two files, so a one-study
  build still writes its own panel. `fig_isic_rho`: rho_ISIC per cell, out of fold (primary) with the full test
  split as the second marker (`isic-rho-oof-<cell>`, `isic-rho-test-<cell>`). `fig_cxr_rho`: the preliminary CXR
  geometry rho per cell, out of fold (c3agg `h1_rho`, the `geom-<cell>` source), labelled "Preliminary, single
  seed, development-stage.". 95 % intervals; an NE or missing cell is a labelled gap, never drawn.
- `fig_cxr_rulebook_card` (Manuscript_2 175428Z section 3; integrator 210331Z; `rulebook_card.py`): the primary
  cell's (`cnxt_grid`) rulebook card from the one c5_primary release, written only when both its sources are in a
  release. One line per rule in first-match order, the default rule last: rank; antecedent (the frozen predicate
  names `/rulebook/rules/<i>/names`, "otherwise" for the default); consequent (`/rulebook/class_labels`, else the
  code); tier (the certification's selection-half tier; the default rule prints "default route"); route coverage
  (`valsel/share_decided`) and fidelity (`valsel/precision`; NE when nothing matched). Footer: the slots
  `rb-coverage-valsel-`, `rb-fidelity-valsel-` and `certcov-valsel-cnxt_grid`. No Wilson bound, no c5_ensemble
  line; label "Preliminary, single seed, development-stage.". The certification's rules must match the frozen
  rulebook by position, formal text and consequent, the default rule last, or the build is refused. Every printed
  cell is in the provenance under the asset `fig_cxr_rulebook_card`. A frozen rulebook or certification that is not
  a JSON object is refused by name. Length check (card review NIT-3; integrator 213545Z item 4 as amended by Claude
  main 213543Z): the build summary carries `card_length_check`, two counts only (`predicates_over_52_chars`,
  `labels_over_consequent_column`, the latter measured with the card's own font and axes); nothing is wrapped or
  refused, and a count above 0 goes to the integrator.
- Table layout (integrator 213545Z section 2): `supp_isic_seeds` is a longtable (it no longer fits one page as a
  float); `supp_isic_figsources` cells get break points (`\allowbreak{}`) after hyphens, colons, slashes, periods,
  commas and semicolons and every 8 characters inside a letter or digit run longer than 12, so a copied credit line,
  URL or timestamp wraps in its column. The printed characters do not change. Checked by compiling synthetic tables
  only; the real supplement is checked by its own build and the structure check.
- Adopted r29 names (in `manuscript_slots.R32_SLOTS`; first regenerated from r31):
  `isic-oof-auroc-mel-cnxt_grid` (the out-of-fold melanoma AUROC of the primary cell); `cxr-chexloc-status` ("not
  run" with the CheXlocalize declaration, "run" with a checked CheXlocalize results release, otherwise MISSING);
  `cxr-attr-grids-n-cnxt_grid` (the aggregate grids' `/cells/cnxt_grid/n_images` with a CXR attribution release;
  "not run" with the attribution declaration).
