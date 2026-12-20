#!/usr/bin/env bash
# One subcommand per download track of docs/DATA_ACQUISITION_AGENTS_PROMPT.md. Every track is idempotent and
# resumable: re-running it skips verified files and continues partial ones. Run inside the cxr container:
#   docker compose run -d --name cxr-dl-<track> cxr bash scripts/data/acquire.sh <track>
# Tracks:
#   open      RSNA release files and terms, NIH metadata CSV, CheXmask 1.0.0 (three CSVs), decoder code (no credentials)
#   index     PhysioNet checksum lists, licences and the identifier files the MIMIC sample needs  (PhysioNet)
#   sample    label-blind 2,000-patient MIMIC manifest; refuses to run if any label file is on disk
#   mimic     MIMIC labels, Chest ImaGenome, MS-CXR and the sample JPGs; requires the committed freeze record
#   padchest  PadChest-GR from the B2DROP share (priors excluded), then extraction                (share link)
#   padchest_meta  only the metadata table of the original PadChest share, joined to PadChest-GR    (share link)
#   kaggle    optional RSNA Kaggle cross-check CSVs                                                 (Kaggle key)
#   finalize  RSNA extraction and landmark decode, inventory, licence snapshots, status, backups
#   status    completed files and bytes per download ledger
#   adopt_chexmask  verify CheXmask copies staged from PhysioNet's AWS access point, then move them into place
#   adopt_mimic_index|adopt_mimic_labels|adopt_mimic_jpg  private SHA-verified AWS adoption, no network
# Run-time decisions (MIMIC_AGE, MIMICIV_VERSION) come from /archive/acquisition/decisions.env, written by the
# coordinator (prompt Section 6); the namespaced-identifier format (DEC-1) lives in configs/cohorts.yaml.
set -euo pipefail
# Bash reads a script as it runs, so editing this file under a running track could make that track execute
# fragments of the new text. Every run therefore re-executes from a private copy.
if [ -z "${CXR_ACQUIRE_COPY:-}" ]; then
  _copy="$(mktemp /tmp/acquire.XXXXXX)"; cp "$0" "$_copy"
  CXR_ACQUIRE_COPY="$_copy" exec bash "$_copy" "$@"
fi

S=/workspace/scripts/data
R="${CXR_DATA_ROOT:-/workspace/data/restricted}"
A="${CXR_ARCHIVE_ROOT:-/archive}"
MAN="${CXR_MANIFEST_DIR:-/workspace/data/manifests}"
LISTS="$MAN/acquisition/lists"
AC="$A/acquisition"
PHYSIONET="${PHYSIONET_BASE:-https://physionet.org/files}"
RSNA_BASE="${RSNA_BASE:-https://s3.amazonaws.com/east1.public.rsna.org/AI/2018}"
FREEZE="${CXR_FREEZE_RECORD:-/workspace/protocol/mimic_sample_freeze.json}"
SECRETS="${CXR_SECRETS_DIR:-/cache/secrets}"
MIMIC="$R/mimic"
JPG="$MIMIC/mimic-cxr-jpg/2.1.0"
export CXR_LEDGER_DIR="${CXR_LEDGER_DIR:-$MAN/acquisition}" CXR_LOG_DIR="${CXR_LOG_DIR:-$AC/logs}"
mkdir -p "$LISTS" "$AC/logs"
DEC="$AC/decisions.env"
# shellcheck disable=SC1090
[ -f "$DEC" ] && . "$DEC"
ID_FORMAT="${ID_FORMAT:-}"; MIMIC_AGE="${MIMIC_AGE:-no}"; MIMICIV_VERSION="${MIMICIV_VERSION:-}"
CHEXMASK_CODE_COMMIT="${CHEXMASK_CODE_COMMIT:-8ae0c338caced10869f8be1860e320146c40d096}"
PHYSIONET_JOBS="${PHYSIONET_JOBS:-2}"   # files x connections per file, summed over running tracks: at most 4 to physionet.org

say() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
row() { printf '%s\t%s\t%s\t%s\t%s\n' "$@"; }           # url dest sha256|- auth bytes|-
fetch() {  # fetch.sh in retry rounds: exit 1 (some files incomplete) is retried, other exit codes stop at once
  local i rc rounds="${FETCH_ROUNDS:-6}"
  for i in $(seq 1 "$rounds"); do
    rc=0; bash "$S/fetch.sh" "$@" || rc=$?
    [ "$rc" -eq 1 ] || return "$rc"
    [ "$i" -lt "$rounds" ] || break
    say "retry round $((i + 1)) of $rounds in ${FETCH_RETRY_WAIT:-120}s (a server limit, e.g. HTTP 429, or an outage left files incomplete)"
    sleep "${FETCH_RETRY_WAIT:-120}"
  done
  return 1
}
sums_list() { python "$S/sums_to_list.py" "$@"; }       # sums base dest auth selection...

total_bytes() {  # list.tsv -> summed Content-Length from HEAD requests (credentials from netrc, never printed)
  local url auth n sum=0
  while IFS=$'\t' read -r url _ _ auth _; do
    if [ "$auth" = netrc ]; then
      n="$(curl -sIL -A 'Wget/1.21.4 (cxr-audit)' --max-time 60 --netrc-file "${CXR_NETRC:-/cache/secrets/netrc}" "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')"
    else
      n="$(curl -sIL --max-time 60 "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')"
    fi
    sum=$((sum + n))
  done < "$1"
  echo "$sum"
}

pn_index() {  # project/version dest_dir -> fetch SHA256SUMS.txt of a PhysioNet project
  row "$PHYSIONET/$1/SHA256SUMS.txt" "$2/SHA256SUMS.txt" - netrc - > "$LISTS/sums_${1//\//_}.tsv"
  fetch "$LISTS/sums_${1//\//_}.tsv" --name "sums_${1//\//_}" --jobs 1
}

track_open() {
  say "RSNA release files (public S3; sizes measured 2026-09-26)"
  local L="$LISTS/rsna.tsv" f n b
  : > "$L"
  for f in ${RSNA_FILES:-pneumonia-challenge-dataset-adjudicated-kaggle_2018.zip:3978753654 \
           pneumonia-challenge-annotations-adjudicated-kaggle_2018.json:52003071 \
           pneumonia-challenge-dataset-mappings_2018.json:17587143 \
           pneumonia-challenge-annotations-original_2018.json:19556559 \
           pneumonia-challenge-dataset-original_2018.zip:3410618175}; do
    n="${f%%:*}"; b="${f##*:}"; row "$RSNA_BASE/$n" "$A/rsna/$n" - none "$b" >> "$L"
  done
  local RD="${RSNA_DOCS_BASE:-https://www.rsna.org/-/media/files/rsna/education/ai-resources-and-training/ai-image-challenge}"
  row "$RD/pneumonia-detection-challenge-terms-of-use-and-attribution.pdf" "$A/licenses_and_access/rsna/terms-of-use-and-attribution.pdf" - none - >> "$L"
  row "$RD/pneumonia-detection-challenge-acknowledgements.pdf" "$A/licenses_and_access/rsna/acknowledgements.pdf" - none - >> "$L"
  # NIH metadata (age, sex, view, patient link): public direct download from the NIH Box share (size measured 2026-09-26)
  row "${NIH_URL:-https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id=f_219760887468}" \
    "$A/rsna/Data_Entry_2017_v2020.csv" - none "${NIH_BYTES:-9003496}" >> "$L"
  fetch "$L" --name rsna --jobs 3 --split 4
  head -n 1 "$A/rsna/Data_Entry_2017_v2020.csv" | grep -q '^Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,' \
    || { echo "FAILED: Data_Entry_2017_v2020.csv does not start with the NIH header" >&2; exit 1; }

  say "CheXmask 1.0.0 (open, CC BY 4.0)"
  local CB="$PHYSIONET/chexmask-cxr-segmentation-data/1.0.0" CD="$R/chexmask/1.0.0"
  row "$CB/SHA256SUMS.txt" "$CD/SHA256SUMS.txt" - none - > "$LISTS/sums_chexmask.tsv"
  fetch "$LISTS/sums_chexmask.tsv" --name sums_chexmask --jobs 1
  sums_list --sums "$CD/SHA256SUMS.txt" --base "$CB/" --dest-root "$CD" --auth none \
    --include '^(LICENSE\.txt|README\.md|OriginalResolution/(Padchest|ChestX-Ray8|MIMIC-CXR-JPG)\.csv)$' > "$LISTS/chexmask.tsv"
  python - "$CD/SHA256SUMS.txt" "${CXR_CHEXMASK_BINDING:-/workspace/configs/source_bindings/chexmask.json}" <<'PY'
import json, sys
sums = {}
for line in open(sys.argv[1], encoding="utf-8"):
    if line.strip():
        digest, path = line.split(None, 1)
        sums[path.strip().lstrip("*")] = digest
bind = json.load(open(sys.argv[2], encoding="utf-8"))["files"]
bad = [f["file"] for f in bind.values() if sums.get(f["file"]) != f["sha256"]]
sys.exit(f"BINDING-MISMATCH: {bad}" if bad else 0)
PY
  # physionet.org served about 65 KB/s per connection on 2026-09-26, so the list runs in priority order: the files
  # the development and RSNA cohorts need first, the MIMIC file (useful only once PhysioNet access exists) last.
  awk -F'\t' '{p = ($2 ~ /Padchest\.csv$/) ? 1 : ($2 ~ /ChestX-Ray8\.csv$/) ? 2 : ($2 ~ /MIMIC-CXR-JPG\.csv$/) ? 3 : 0; print p "\t" $0}' \
    "$LISTS/chexmask.tsv" | sort -s -n -k1,1 | cut -f2- > "$LISTS/chexmask.ordered.tsv" && mv "$LISTS/chexmask.ordered.tsv" "$LISTS/chexmask.tsv"
  fetch "$LISTS/chexmask.tsv" --name chexmask --jobs "$PHYSIONET_JOBS" --split "${PHYSIONET_SPLIT:-2}"

  say "CheXmask decoder code at the pinned commit (GPL-3.0; kept outside the repository)"
  local T="${CXR_TOOLS_DIR:-/cache/tools}/CheXmask-Database"
  if [ "$(git -C "$T" rev-parse HEAD 2>/dev/null || true)" != "$CHEXMASK_CODE_COMMIT" ]; then
    rm -rf "$T"; mkdir -p "$T"
    git -C "$T" init -q
    git -C "$T" fetch -q --depth 1 "${CHEXMASK_REPO:-https://github.com/ngaggion/CheXmask-Database}" "$CHEXMASK_CODE_COMMIT"
    git -C "$T" checkout -q FETCH_HEAD
  fi
  say "chexmask_code_commit=$(git -C "$T" rev-parse HEAD)"
}

track_index() {
  say "PhysioNet checksum lists and identifier files (no labels, no report text, no derivatives)"
  pn_index mimic-cxr-jpg/2.1.0 "$JPG"
  pn_index mimic-cxr/2.1.0 "$MIMIC/mimic-cxr/2.1.0"
  sums_list --sums "$JPG/SHA256SUMS.txt" --base "$PHYSIONET/mimic-cxr-jpg/2.1.0/" --dest-root "$JPG" --auth netrc \
    --include '^(LICENSE\.txt|IMAGE_FILENAMES|mimic-cxr-2\.0\.0-(metadata|split)\.csv\.gz)$' > "$LISTS/jpg_index.tsv"
  sums_list --sums "$MIMIC/mimic-cxr/2.1.0/SHA256SUMS.txt" --base "$PHYSIONET/mimic-cxr/2.1.0/" \
    --dest-root "$MIMIC/mimic-cxr/2.1.0" --auth netrc \
    --include '^(LICENSE\.txt|cxr-(record|study)-list\.csv\.gz)$' >> "$LISTS/jpg_index.tsv"
  if [ "$MIMIC_AGE" = yes ]; then
    [ -n "$MIMICIV_VERSION" ] || { echo "BLOCKED: MIMIC_AGE=yes needs MIMICIV_VERSION in $DEC" >&2; exit 5; }
    pn_index "mimiciv/$MIMICIV_VERSION" "$MIMIC/mimiciv/$MIMICIV_VERSION"
    sums_list --sums "$MIMIC/mimiciv/$MIMICIV_VERSION/SHA256SUMS.txt" --base "$PHYSIONET/mimiciv/$MIMICIV_VERSION/" \
      --dest-root "$MIMIC/mimiciv/$MIMICIV_VERSION" --auth netrc --include '^(LICENSE\.txt|hosp/patients\.csv\.gz)$' >> "$LISTS/jpg_index.tsv"
  fi
  fetch "$LISTS/jpg_index.tsv" --name physionet_index --jobs "$PHYSIONET_JOBS"
}

sample_args() {
  local reports="$MIMIC/mimic-cxr/2.1.0/cxr-study-list.csv.gz"
  [ -f "$reports" ] && [ ! -e "$reports.aria2" ] && [ ! -e "$reports.part" ] \
    || { echo "BLOCKED: study identifier catalog missing or incomplete; run the index track" >&2; exit 5; }
  [ "$MIMIC_AGE" != yes ] || [ -n "$MIMICIV_VERSION" ] || { echo "BLOCKED: MIMIC_AGE=yes needs MIMICIV_VERSION" >&2; exit 5; }
  SAMPLE_ARGS=(--mimic-root "$MIMIC" --reports "$reports" --config "${CXR_COHORTS_CONFIG:-/workspace/configs/cohorts.yaml}")
  [ -z "$ID_FORMAT" ] || SAMPLE_ARGS+=(--id-format "$ID_FORMAT")   # normally unset: DEC-1 lives in cohorts.yaml
  [ "$MIMIC_AGE" != yes ] || SAMPLE_ARGS+=(--patients "$MIMIC/mimiciv/$MIMICIV_VERSION/hosp/patients.csv.gz")
}

track_sample() {
  sample_args
  if [ -f "$MAN/mimic_sample_manifest.csv" ]; then
    say "manifest exists: recomputing to confirm it is unchanged (a frozen sample is never replaced)"
    local tmp; tmp="$(mktemp -d)"
    python "$S/mimic_sample.py" sample "${SAMPLE_ARGS[@]}" --out-dir "$tmp" > /dev/null
    cmp -s "$tmp/mimic_sample_manifest.csv" "$MAN/mimic_sample_manifest.csv" || { echo "FAILED: recomputed sample differs from the frozen manifest" >&2; exit 7; }
    rm -rf "$tmp"; say "unchanged"
  else
    python "$S/mimic_sample.py" sample "${SAMPLE_ARGS[@]}" --out-dir "$MAN" --require-labels-absent
  fi
  mkdir -p "$(dirname "$FREEZE")" "$AC/mimic_sample"
  cp "$MAN/mimic_sample_summary.json" "$AC/mimic_sample/"; cp "$MAN/mimic_sample_manifest.csv" "$AC/mimic_sample/"
  [ -f "$FREEZE" ] || cp "$MAN/mimic_sample_summary.json" "$FREEZE"
  say "freeze record at $FREEZE (aggregate counts and hashes only); the coordinator commits it before the mimic track"
}

track_mimic() {
  local want got
  want="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest"]["sha256"])' "$FREEZE")"
  got="$(sha256sum "$MAN/mimic_sample_manifest.csv" | cut -d' ' -f1)"
  [ "$want" = "$got" ] || { echo "REFUSED: manifest hash differs from the freeze record" >&2; exit 7; }
  if [ -z "${CXR_SKIP_GIT_CHECK:-}" ]; then
    git -C /workspace ls-files --error-unmatch "${FREEZE#/workspace/}" > /dev/null 2>&1 \
      && git -C /workspace diff --quiet HEAD -- "${FREEZE#/workspace/}" \
      || { echo "REFUSED: commit $FREEZE before downloading labels (label-blind freeze evidence)" >&2; exit 7; }
  fi
  say "MIMIC labels"
  sums_list --sums "$JPG/SHA256SUMS.txt" --base "$PHYSIONET/mimic-cxr-jpg/2.1.0/" --dest-root "$JPG" --auth netrc \
    --include '^(mimic-cxr-2\.0\.0-(chexpert|negbio)\.csv\.gz|mimic-cxr-2\.1\.0-test-set-labeled\.csv)$' > "$LISTS/mimic_labels.tsv"
  # Report text is acquired only after the committed label-blind sample freeze.
  sums_list --sums "$MIMIC/mimic-cxr/2.1.0/SHA256SUMS.txt" --base "$PHYSIONET/mimic-cxr/2.1.0/" \
    --dest-root "$MIMIC/mimic-cxr/2.1.0" --auth netrc \
    --include '^mimic-cxr-reports\.(zip|tar\.gz)$' >> "$LISTS/mimic_labels.tsv"
  local p d
  for p in chest-imagenome/1.0.0 ms-cxr/1.1.0; do
    d="$MIMIC/$p"; pn_index "$p" "$d"
    sums_list --sums "$d/SHA256SUMS.txt" --base "$PHYSIONET/$p/" --dest-root "$d" --auth netrc --include '.' >> "$LISTS/mimic_labels.tsv"
  done
  local total; total="$(total_bytes "$LISTS/mimic_labels.tsv")"
  say "labels and derivatives: $(wc -l < "$LISTS/mimic_labels.tsv") files, $total bytes (measured with HEAD requests)"
  [ "$total" -le $(( ${DERIVATIVES_MAX_GB:-60} * 1000000000 )) ] || { echo "HUMAN_GATE: derivatives exceed ${DERIVATIVES_MAX_GB:-60} GB" >&2; exit 8; }
  fetch "$LISTS/mimic_labels.tsv" --name mimic_labels_and_derivatives --jobs "$PHYSIONET_JOBS"
  say "MIMIC JPGs: frozen sample plus the MS-CXR stratum"
  local ms; ms="$(ls "$MIMIC"/ms-cxr/1.1.0/MS_CXR_Local_Alignment_v*.json | head -1)"
  python "$S/mimic_sample.py" mscxr-paths --mimic-root "$MIMIC" --mscxr-json "$ms" \
    --exclude-paths "$MAN/mimic_sample_jpg_paths.txt" --out "$MAN/mimic_mscxr_jpg_paths.txt"
  cat "$MAN/mimic_sample_jpg_paths.txt" "$MAN/mimic_mscxr_jpg_paths.txt" > "$LISTS/jpg_paths.txt"
  sums_list --sums "$JPG/SHA256SUMS.txt" --base "$PHYSIONET/mimic-cxr-jpg/2.1.0/" --dest-root "$JPG" --auth netrc \
    --paths "$LISTS/jpg_paths.txt" > "$LISTS/mimic_jpg.tsv"
  fetch "$LISTS/mimic_jpg.tsv" --name mimic_jpg --jobs "${MIMIC_JPG_JOBS:-3}"
}

track_padchest() {
  [ -s "${PCGR_ENV:-$SECRETS/padchest_gr_share.env}" ] || { echo "BLOCKED: share link not stored; run set_secret.sh padchest" >&2; exit 5; }
  say "PadChest-GR share listing (prior studies excluded)"
  mkdir -p "$A/padchest_gr"
  python "$S/b2drop_list.py" --env "${PCGR_ENV:-$SECRETS/padchest_gr_share.env}" --netrc "${CXR_NETRC:-$SECRETS/netrc}" \
    --dest-root "$A/padchest_gr" --out "$LISTS/padchest_gr.tsv" --listing "$A/padchest_gr/_share_listing.json" | tee "$AC/logs/padchest_listing.txt"
  if grep -q '^EXPECTED-BUT-ABSENT' "$AC/logs/padchest_listing.txt" && [ -z "${PCGR_ACCEPT_LISTING:-}" ]; then
    echo "HUMAN_GATE: the share differs from the documented release files; review padchest_listing.txt, then set PCGR_ACCEPT_LISTING=1" >&2; exit 8
  fi
  # b2drop.bsc.es answered HTTP 429 to a fourth simultaneous download from one client (measured 2026-09-26);
  # three stay within its limit, and the retry rounds absorb a stray 429 or one of its sporadic outages.
  fetch "$LISTS/padchest_gr.tsv" --name padchest_gr --jobs "${PCGR_JOBS:-3}"
  local first out="$R/padchest_gr"
  first="$(find "$A/padchest_gr" -name 'PadChest_GR.zip.001' | head -1)"
  if [ -f "$out/images/.extraction_complete" ]; then
    say "image archive already extracted and promoted (images/.extraction_complete)"
  else
    # A failed 7z or unzip run exits non-zero but can leave full-size corrupted files (stress test L25), so
    # extraction goes to a staging folder that is promoted only after a clean exit; a rerun starts it afresh.
    say "extracting the image archive into a staging folder in the data volume (7-Zip checks every CRC)"
    rm -rf "$out/images.partial"
    mkdir -p "$out/images.partial"
    7z x -y -aoa -bso0 -bsp0 "-o$out/images.partial" "$first"
    if [ -f "$out/images.partial/PadChest_GR.zip" ]; then   # the parts were a raw split: open the joined zip too
      7z x -y -aoa -bso0 -bsp0 "-o$out/images.partial" "$out/images.partial/PadChest_GR.zip"
      rm -f "$out/images.partial/PadChest_GR.zip"
    fi
    rm -rf "$out/images"
    mv "$out/images.partial" "$out/images"
    date -u +%FT%TZ > "$out/images/.extraction_complete"
  fi
  cp --update=none "$(find "$A/padchest_gr" -name 'grounded_reports_20240819.json' | head -1)" "$out/"
  unzip -o -q "$(find "$A/padchest_gr" -name 'master_table.csv.zip' | head -1)" -d "$out/"
  say "padchest_gr_png_count=$(find "$out/images" -type f -iname '*.png' | wc -l) (4,555 current frontal studies documented; verify on mount)"
}

track_kaggle() {  # Kaggle API tokens (KGAT_...) are Bearer tokens, so this track uses curl -H @file, not fetch.sh
  local K="$A/rsna/kaggle" H="$SECRETS/kaggle/auth_header" f dl ledger="$CXR_LEDGER_DIR/kaggle.done.tsv"
  [ -s "$H" ] || { echo "BLOCKED: Kaggle token not stored; the human runs set_secret.sh kaggle" >&2; exit 5; }
  mkdir -p "$K" "$CXR_LEDGER_DIR"; touch "$ledger"
  for f in stage_2_train_labels.csv stage_2_detailed_class_info.csv; do
    dl="$K/$f.download"
    if [ -s "$K/$f" ] && grep -q "^$K/$f"$'\t' "$ledger"; then say "kaggle $f already complete"; continue; fi
    # curl sends the Authorization header only to the Kaggle host, never to the storage host it redirects to.
    curl -sfL --retry 5 --retry-delay 30 --max-time 600 -A 'cxr-audit' -H @"$H" -o "$dl.part" \
      "${KAGGLE_API_BASE:-https://www.kaggle.com/api/v1}/competitions/data/download/rsna-pneumonia-detection-challenge/$f" \
      || { echo "FAILED: Kaggle download of $f (401/403: token invalid or competition rules not accepted)" >&2; exit 1; }
    mv "$dl.part" "$dl"
    if unzip -tq "$dl" > /dev/null 2>&1; then unzip -o -q "$dl" -d "$K"; else mv "$dl" "$K/$f"; fi
    rm -f "$dl"
    [ -s "$K/$f" ] || { echo "FAILED: $f not found after download" >&2; exit 1; }
    printf '%s\t%s\t%s\t%s\n' "$K/$f" "$(stat -c %s "$K/$f")" "$(sha256sum "$K/$f" | cut -d' ' -f1)" "$(date -u +%FT%TZ)" >> "$ledger"
    say "kaggle $f rows=$(($(wc -l < "$K/$f") - 1)) header=$(head -n 1 "$K/$f" | tr -d '\r')"
  done
}

track_finalize() {
  say "RSNA: extract the adjudicated DICOMs and decode two landmark images"
  if [ ! -f "$R/rsna/adjudicated/.extraction_complete" ]; then   # staging and promotion, as for PadChest-GR
    rm -rf "$R/rsna/adjudicated.partial"
    mkdir -p "$R/rsna/adjudicated.partial"
    unzip -o -q "$A/rsna/${RSNA_ADJ_ZIP:-pneumonia-challenge-dataset-adjudicated-kaggle_2018.zip}" -d "$R/rsna/adjudicated.partial"
    rm -rf "$R/rsna/adjudicated"
    mv "$R/rsna/adjudicated.partial" "$R/rsna/adjudicated"
    date -u +%FT%TZ > "$R/rsna/adjudicated/.extraction_complete"
  fi
  cp --update=none "$A"/rsna/*.json "$R/rsna/"
  if [ -s "$A/rsna/Data_Entry_2017_v2020.csv" ]; then cp --update=none "$A/rsna/Data_Entry_2017_v2020.csv" "$R/rsna/"; else say "BLOCKED item: NIH Data_Entry_2017_v2020.csv not in $A/rsna; re-run the open track"; fi
  say "rsna_dicom_count=$(find "$R/rsna/adjudicated" -type f -name '*.dcm' | wc -l) (binding expects 30000)"
  python - "$R/rsna/adjudicated" <<'PY'
import pathlib, sys, pydicom
files = sorted(pathlib.Path(sys.argv[1]).rglob("*.dcm"))
for f in (files[0], files[-1]):
    ds = pydicom.dcmread(f)
    px = ds.pixel_array
    print(f"landmark {f.name}: TransferSyntax={ds.file_meta.TransferSyntaxUID} Rows={ds.Rows} Columns={ds.Columns} "
          f"BitsStored={ds.BitsStored} Photometric={ds.PhotometricInterpretation} decoded={px.shape}")
PY

  say "licence and access snapshots"
  local LA="$R/licenses_and_access"; mkdir -p "$LA" "$A/licenses_and_access"
  find "$R" -path "$LA" -prune -o \( -name 'LICENSE.txt' -o -name 'LICENSE.md' \) -print | while read -r f; do
    mkdir -p "$LA/$(dirname "${f#"$R"/}")"; cp --update=none "$f" "$LA/${f#"$R"/}"; done
  curl -s --max-time 60 -o "$LA/padchest_research_use_agreement_$(date -u +%F).html" \
    "${PCGR_RUA_URL:-https://bimcv.cipf.es/bimcv-projects/padchest/padchest-dataset-research-use-agreement/}" || say "RUA snapshot failed"
  [ -n "${CXR_SKIP_PROBE:-}" ] || bash "$S/probe_access.sh" > "$LA/access_matrix_$(date -u +%F).tsv" || true
  cp -r --update=none "$LA/." "$A/licenses_and_access/"
  say "inventory of every restricted file (sha256 and path; taken last so it covers the licence snapshots)"
  (cd "$R" && find . -type f ! -name '*.aria2' -print0 | sort -z | xargs -0 -n 64 -P 8 sha256sum) \
    | sort -k2 > "$MAN/acquisition_inventory.sha256"
  say "inventory_files=$(wc -l < "$MAN/acquisition_inventory.sha256")"
  say "backup of manifests and ledgers to the archive"
  mkdir -p "$AC/manifests"; cp -r "$MAN/." "$AC/manifests/"
  say "finalize done"
}

track_padchest_meta() {  # original PadChest image table, for the projection of PadChest-GR images; no images fetched
  local env="${PCFULL_ENV:-$SECRETS/padchest_share.env}" out="$R/padchest" rc=0 dest
  [ -s "$env" ] || { echo "BLOCKED: PadChest share not stored; run set_secret.sh padchest_full" >&2; exit 5; }
  say "PadChest (original release) share listing: only CSV tables and the root README and LICENSE are fetched, never images"
  mkdir -p "$A/padchest" "$out"
  python "$S/b2drop_list.py" --env "$env" --netrc "${CXR_NETRC:-$SECRETS/netrc}" --dest-root "$A/padchest" \
    --out "$LISTS/padchest_meta.tsv" --listing "$A/padchest/_share_listing.json" --expected none \
    --max-depth "${PCFULL_MAX_DEPTH:-2}" --max-bytes "${PCFULL_MAX_BYTES:-2000000000}" \
    --only '(?i)(\.csv|\.csv\.gz|\.csv\.zip|^README\.md|^LICENSE\.md)$' | tee "$AC/logs/padchest_meta_listing.txt" || rc=$?
  grep -qE '^SELECTED .*\.csv(\.gz|\.zip)? ' "$AC/logs/padchest_meta_listing.txt" \
    || { echo "HUMAN_GATE: no CSV table in the share listing (exit $rc); review padchest_meta_listing.txt and _share_listing.json" >&2; exit 8; }
  # one file at a time: b2drop.bsc.es also answered HTTP 429 to a quick burst of small-file requests (2026-09-27)
  fetch "$LISTS/padchest_meta.tsv" --name padchest_meta --jobs 1
  while IFS=$'\t' read -r _ dest _ _ _; do   # unpack into the data volume
    case "$dest" in
      *.csv.gz) gunzip -c "$dest" > "$out/$(basename "${dest%.gz}")" ;;
      *.zip) unzip -o -q "$dest" -d "$out" ;;
      *) cp --update=none "$dest" "$out/" ;;
    esac
  done < "$LISTS/padchest_meta.tsv"
  say "joining Projection, MethodProjection and ViewPosition_DICOM to the PadChest-GR images"
  python - "$out" "$A/padchest_gr/grounded_reports_20240819.json" "$MAN/padchest_gr_projection.csv" <<'PY'
import collections, csv, json, pathlib, sys
csv.field_size_limit(sys.maxsize)
out, gr_json, dest = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
table = None
for p in sorted(out.rglob("*.csv")):
    with open(p, newline="", encoding="utf-8", errors="replace") as fh:
        head = next(csv.reader(fh), [])
    if "ImageID" in head and "Projection" in head:
        table = p
        break
if table is None:
    sys.exit("FAILED: no CSV with ImageID and Projection columns in " + str(out))
cols = ["ImageID", "Projection", "MethodProjection", "ViewPosition_DICOM"]
gr = {s["ImageID"] for s in json.load(open(gr_json, encoding="utf-8"))}
rows, found = 0, {}
with open(table, newline="", encoding="utf-8", errors="replace") as fh:
    r = csv.DictReader(fh)
    absent = [c for c in cols if c not in r.fieldnames]
    for row in r:
        rows += 1
        if row["ImageID"] in gr:
            found[row["ImageID"]] = [row.get(c) or "" for c in cols]
with open(dest, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(cols)
    w.writerows(found[k] for k in sorted(found))
print(f"metadata table: {table.relative_to(out)} | rows: {rows} | columns absent: {absent}")
print(f"PadChest-GR images with a row: {len(found)} of {len(gr)}")
print(f"Projection: {dict(collections.Counter(v[1] for v in found.values()).most_common())}")
print(f"MethodProjection: {dict(collections.Counter(v[2] for v in found.values()).most_common())}")
print(f"written: {dest}")
PY
}

track_adopt_chexmask() {  # promote CheXmask files staged from PhysioNet's AWS access point (scripts/data/aws_copy.sh)
  local CD="$R/chexmask/1.0.0" st="$R/chexmask/1.0.0/_aws_staging" f rel want got n=0
  [ -s "$CD/SHA256SUMS.txt" ] || { echo "BLOCKED: $CD/SHA256SUMS.txt missing; run the open track first" >&2; exit 5; }
  [ -d "$st" ] || { echo "BLOCKED: no staging folder $st; run scripts/data/aws_copy.sh first" >&2; exit 5; }
  while IFS= read -r -d '' f; do
    rel="${f#"$st"/}"
    want="$(awk -v p="$rel" '{sub(/^\*/, "", $2)} $2 == p {print $1}' "$CD/SHA256SUMS.txt")"
    [ -n "$want" ] || { say "not adopted: $rel is not in SHA256SUMS.txt (an unfinished aws temporary file?)"; continue; }
    got="$(sha256sum "$f" | cut -d' ' -f1)"
    [ "$got" = "$want" ] || { echo "HASH-MISMATCH: staged $rel does not match the release checksum; left in staging" >&2; exit 1; }
    # the staged copy replaces any partial physionet.org download of the same file, with its aria2 control file
    rm -f "$CD/$rel.aria2"; mkdir -p "$(dirname "$CD/$rel")"; mv -f "$f" "$CD/$rel"
    n=$((n + 1)); say "adopted $rel (sha256 matches SHA256SUMS.txt)"
  done < <(find "$st" -type f -print0 | sort -z)
  find "$st" -depth -type d -empty -delete
  say "adopted $n file(s); now re-run the open track, which records them in its ledger and fetches the decoder code"
}

track_adopt_mimic_index() { python -m cxr_audit.cli mimic-cloud --action adopt --phase index; }
track_adopt_mimic_labels() { python -m cxr_audit.cli mimic-cloud --action adopt --phase labels; }
track_adopt_mimic_jpg() { python -m cxr_audit.cli mimic-cloud --action adopt --phase jpg; }

track_status() {  # one line per completed-file ledger
  local l
  for l in "$CXR_LEDGER_DIR"/*.done.tsv; do
    [ -e "$l" ] || continue
    printf '%-32s files=%-7s bytes=%s\n' "$(basename "$l" .done.tsv)" "$(wc -l < "$l")" "$(awk -F'\t' '{s+=$2} END{printf "%.0f", s}' "$l")"
  done
}

# The PI's required adult policy must never silently become age UNKNOWN on a
# fresh archive or missing decision file. Check before any index network request
# or sample input read; optional historical policies retain their existing mode.
if [[ "${1:-}" == index || "${1:-}" == sample ]]; then
  python - "${CXR_COHORTS_CONFIG:-/workspace/configs/cohorts.yaml}" "$MIMIC_AGE" "$MIMICIV_VERSION" <<'AGE_POLICY'
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as handle:
    cohort = yaml.safe_load(handle)["mimic"]
if cohort.get("age_rule") == "mimiciv_anchor_age_gt_18":
    version = cohort.get("releases", {}).get("mimiciv")
    if sys.argv[2] != "yes" or not isinstance(version, str) or not version or sys.argv[3] != version:
        sys.exit("REFUSED: configured adult MIMIC acquisition requires MIMIC_AGE=yes and the configured MIMICIV_VERSION")
AGE_POLICY
fi

# Share the cloud route's writer lock. A running pre-change index keeps its private
# script copy; the host AWS wrapper also refuses every live study-volume mount.
case "${1:-}" in index|sample|mimic)
  mkdir -p "$CXR_LEDGER_DIR"
  _mimic_lock="$CXR_LEDGER_DIR/.mimic-aws.lock"
  mkdir "$_mimic_lock" || { echo "REFUSED: another MIMIC writer holds the lock; if no MIMIC writer is running, see SOP-03A step 10 (RecoverLock)." >&2; exit 4; }
  trap 'rmdir "$_mimic_lock"' EXIT
  export CXR_MIMIC_LOCK_HELD=1
  ;;
esac

case "${1:-}" in
  open|index|sample|mimic|padchest|padchest_meta|kaggle|finalize|status|adopt_chexmask|adopt_mimic_index|adopt_mimic_labels|adopt_mimic_jpg) "track_$1" ;;
  *) awk 'NR > 1 && /^#/ {print; next} NR > 1 {exit}' "$0"; exit 2 ;;
esac
