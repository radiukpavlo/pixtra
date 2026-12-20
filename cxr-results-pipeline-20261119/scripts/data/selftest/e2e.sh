#!/usr/bin/env bash
# Offline end-to-end test of every acquire.sh track against a local file-tree mock of PhysioNet, RSNA and B2DROP.
# Synthetic data only; writes only under /tmp/e2e. Run: docker compose run --rm -T cxr bash scripts/data/selftest/e2e.sh
set -uo pipefail
S=/workspace/scripts/data; E=/tmp/e2e; rm -rf "$E"; mkdir -p "$E/secrets" "$E/archive/acquisition"
pass=0; fail=0
ok() { if eval "$2"; then echo "PASS $1"; pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
python /workspace/scripts/data/selftest/e2e_fixture.py "$E" || exit 1
python /workspace/scripts/data/selftest/tree_server.py "$E/srv" & SRV=$!; sleep 1
git init -q "$E/cmrepo" && echo code > "$E/cmrepo/decode.py" && git -C "$E/cmrepo" add . \
  && git -C "$E/cmrepo" -c user.name=t -c user.email=t@t commit -qm c && git -C "$E/cmrepo" config uploadpack.allowReachableSHA1InWant true
printf 'machine 127.0.0.1\nlogin user\npassword pa$$w0rd\n' > "$E/secrets/netrc"; chmod 600 "$E/secrets/netrc"
printf 'machine 127.0.0.1\nlogin TOKEN123\npassword none\n' > "$E/secrets/netrc.share"; chmod 600 "$E/secrets/netrc.share"
printf 'PCGR_HOST=127.0.0.1\nPCGR_PREFIX=/nextcloud\nPCGR_TOKEN=TOKEN123\nPCGR_HAS_PASSWORD=0\nPCGR_SCHEME=http\n' > "$E/secrets/share.env"
cat > "$E/archive/acquisition/decisions.env" <<'EOF'
MIMIC_AGE=yes
MIMICIV_VERSION=3.1
EOF
sed "s/^  patient_sample:/  patient_sample:\n    namespaced_id_format: \"mimic:{subject_id}\"/" /workspace/configs/cohorts.yaml > $E/cohorts.yaml
export CXR_COHORTS_CONFIG=$E/cohorts.yaml CXR_DATA_ROOT=$E/data/restricted CXR_ARCHIVE_ROOT=$E/archive CXR_MANIFEST_DIR=$E/manifests \
  CXR_FREEZE_RECORD=$E/freeze.json CXR_SKIP_GIT_CHECK=1 CXR_NETRC=$E/secrets/netrc CXR_TOOLS_DIR=$E/tools \
  PHYSIONET_BASE=http://127.0.0.1/files RSNA_BASE=http://127.0.0.1/rsna RSNA_DOCS_BASE=http://127.0.0.1/rsnadocs \
  CXR_CHEXMASK_BINDING=$E/chexmask_binding.json RSNA_FILES="$(cat $E/rsna_files.txt)" CHEXMASK_REPO=file://$E/cmrepo \
  CHEXMASK_CODE_COMMIT=$(git -C $E/cmrepo rev-parse HEAD) PCGR_RUA_URL=http://127.0.0.1/rsnadocs/none CXR_SKIP_PROBE=1 RSNA_ADJ_ZIP=adj.zip \
  NIH_URL=http://127.0.0.1/nih/Data_Entry_2017_v2020.csv NIH_BYTES="$(cat $E/nih_bytes.txt)" FETCH_RETRY_WAIT=1
R=$CXR_DATA_ROOT; M=$R/mimic; J=$M/mimic-cxr-jpg/2.1.0; L=$E/manifests/acquisition
A() { bash "${ACQ:-$S/acquire.sh}" "$@"; }   # ACQ: test a candidate driver before it replaces the file

A open > $E/open.log 2>&1; ok "open track exit 0" '[ $? -eq 0 ]'
ok "HTTP 429 on the first request recovered by a retry round" 'grep -q "retry round 2 of 6" $E/open.log'
ok "rsna 3 files + 2 terms + NIH metadata" '[ "$(wc -l < $L/rsna.done.tsv)" = 6 ] && [ -s $E/archive/rsna/Data_Entry_2017_v2020.csv ]'
CXR_ARCHIVE_ROOT=$E/neg/archive CXR_DATA_ROOT=$E/neg/restricted CXR_MANIFEST_DIR=$E/neg/manifests \
  NIH_URL=http://127.0.0.1/rsna/adj.json NIH_BYTES=2 A open > $E/open_neg.log 2>&1; rc=$?
ok "a non-CSV NIH download stops the open track" '[ $rc -eq 1 ] && grep -q "does not start with the NIH header" $E/open_neg.log'
ok "chexmask 3 csv + licence + readme, CheXpert.csv not fetched" '[ "$(wc -l < $L/chexmask.done.tsv)" = 5 ] && [ ! -e $R/chexmask/1.0.0/OriginalResolution/CheXpert.csv ]'
ok "decoder code at pinned commit" 'grep -q "chexmask_code_commit=$CHEXMASK_CODE_COMMIT" $E/open.log'
A open > $E/open2.log 2>&1; ok "open re-run fetches nothing" '! grep -q "to_fetch=[1-9]" $E/open2.log'
printf 'x' > $E/bad_binding.json; sed 's/"sha256": "[0-9a-f]*"/"sha256": "00"/' $E/chexmask_binding.json > $E/bad_binding.json
CXR_CHEXMASK_BINDING=$E/bad_binding.json A open > $E/open3.log 2>&1; rc=$?
ok "binding mismatch stops the open track" '[ $rc -ne 0 ] && grep -q BINDING-MISMATCH $E/open3.log'

# AWS route for CheXmask: a verified staged copy replaces a partial physionet.org download; a bad copy is refused
CM=$R/chexmask/1.0.0; ST=$CM/_aws_staging/OriginalResolution; mkdir -p $ST
mv $CM/OriginalResolution/Padchest.csv $ST/Padchest.csv; head -c 5 $ST/Padchest.csv > $CM/OriginalResolution/Padchest.csv; touch $CM/OriginalResolution/Padchest.csv.aria2
printf 'partial' > $ST/Padchest.csv.a1B2c3
A adopt_chexmask > $E/adopt.log 2>&1
ok "adopt_chexmask: verified copy promoted, partial and control file replaced, temp file skipped" '[ $? -eq 0 ] && cmp -s $CM/OriginalResolution/Padchest.csv $E/srv/files/chexmask-cxr-segmentation-data/1.0.0/OriginalResolution/Padchest.csv && [ ! -e $CM/OriginalResolution/Padchest.csv.aria2 ] && grep -q "not adopted: OriginalResolution/Padchest.csv.a1B2c3" $E/adopt.log'
rm -f $ST/Padchest.csv.a1B2c3; printf 'corrupt' > $ST/ChestX-Ray8.csv
A adopt_chexmask > $E/adopt2.log 2>&1; rc=$?
ok "adopt_chexmask: a copy that fails the release checksum stays in staging" '[ $rc -eq 1 ] && grep -q "HASH-MISMATCH" $E/adopt2.log && [ -e $ST/ChestX-Ray8.csv ]'
rm -rf $CM/_aws_staging
A open > $E/open4.log 2>&1; ok "open re-run after adoption fetches nothing" '! grep -q "to_fetch=[1-9]" $E/open4.log'
A index > $E/index.log 2>&1; ok "index track exit 0" '[ $? -eq 0 ]'
ok "index fetched 10 identifier/licence files" '[ "$(wc -l < $L/physionet_index.done.tsv)" = 10 ]'
ok "no label or derivative on disk after index" '[ ! -e $J/mimic-cxr-2.0.0-chexpert.csv.gz ] && [ ! -e $M/chest-imagenome ] && [ ! -e $M/ms-cxr ]'

A mimic > $E/mimic0.log 2>&1; rc=$?; ok "mimic refused before the freeze record" '[ $rc -ne 0 ]'
A sample > $E/sample.log 2>&1; ok "sample track exit 0" '[ $? -eq 0 ]'
ok "2,000 patients drawn from a 2,100-patient universe" 'grep -q "\"universe_patients\": 2100" $E/sample.log && [ "$(awk -F, "NR>1" $E/manifests/mimic_sample_manifest.csv | wc -l)" = 2000 ]'
ok "id format read from cohorts.yaml" 'grep -q "\"id_format\": \"mimic:{subject_id}\"" $E/freeze.json'
ok "summary records label-blind run" 'grep -q "\"label_files_absent_at_run\": true" $E/freeze.json'
A sample > $E/sample2.log 2>&1; ok "sample re-run confirms unchanged" 'grep -q unchanged $E/sample2.log'

A mimic > $E/mimic.log 2>&1; ok "mimic track exit 0" '[ $? -eq 0 ]'
ok "labels + derivatives fetched" '[ -s $J/mimic-cxr-2.0.0-chexpert.csv.gz ] && [ -s $M/chest-imagenome/1.0.0/silver_dataset/scene_graph.zip ] && [ -s $M/ms-cxr/1.1.0/MS_CXR_Local_Alignment_v1.1.0.json ]'
n_ms=$(wc -l < $E/manifests/mimic_mscxr_jpg_paths.txt)
ok "jpg count = 2000 sample + $n_ms MS-CXR extras, all hash-verified" '[ "$(wc -l < $L/mimic_jpg.done.tsv)" = $((2000 + n_ms)) ] && [ "$(find $J/files -name "*.jpg" | wc -l)" = $((2000 + n_ms)) ]'
ok "DICOM release images never fetched" '[ ! -e $M/mimic-cxr/2.1.0/files ]'
cp $E/manifests/mimic_sample_manifest.csv $E/m.bak; echo tamper >> $E/manifests/mimic_sample_manifest.csv
A mimic > $E/mimic2.log 2>&1; rc=$?; ok "tampered manifest refused" '[ $rc -eq 7 ]'; cp $E/m.bak $E/manifests/mimic_sample_manifest.csv

CXR_NETRC=$E/secrets/absent PCGR_ENV=$E/secrets/share.env A padchest > $E/pc1.log 2>&1; rc=$?
ok "padchest listing gate when parts differ from the documented 37" '[ $rc -eq 8 ] && grep -q "EXPECTED-BUT-ABSENT PadChest_GR.zip.037" $E/archive/acquisition/logs/padchest_listing.txt'
CXR_NETRC=$E/secrets/absent PCGR_ENV=$E/secrets/share.env PCGR_ACCEPT_LISTING=1 A padchest > $E/pc2.log 2>&1
ok "padchest fetched, priors skipped, 3 PNGs extracted" '[ $? -eq 0 ] && [ ! -e $E/archive/padchest_gr/PadChest_GR_progression_prior_studies ] && grep -q "padchest_gr_png_count=3" $E/pc2.log && [ -s $R/padchest_gr/master_table.csv ]'
ok "padchest extraction staged and promoted" '[ -s $R/padchest_gr/images/.extraction_complete ] && [ ! -e $R/padchest_gr/images.partial ]'

mkdir -p $E/secrets/kaggle && printf 'Authorization: Bearer KGAT_wrong\n' > $E/secrets/kaggle/auth_header && chmod 600 $E/secrets/kaggle/auth_header
CXR_SECRETS_DIR=$E/secrets KAGGLE_API_BASE=http://127.0.0.1/api/v1 A kaggle > $E/kg0.log 2>&1; rc=$?
ok "kaggle: a rejected token fails cleanly" '[ $rc -eq 1 ] && grep -q "FAILED: Kaggle download" $E/kg0.log'
printf 'Authorization: Bearer KGAT_test123\n' > $E/secrets/kaggle/auth_header
CXR_SECRETS_DIR=$E/secrets KAGGLE_API_BASE=http://127.0.0.1/api/v1 A kaggle > $E/kg1.log 2>&1
ok "kaggle: plain and zipped CSVs fetched with a Bearer token" '[ $? -eq 0 ] && head -1 $E/archive/rsna/kaggle/stage_2_train_labels.csv | grep -q "^patientId,x,y,width,height,Target" && head -1 $E/archive/rsna/kaggle/stage_2_detailed_class_info.csv | grep -q "^patientId,class" && [ "$(wc -l < $L/kaggle.done.tsv)" = 2 ]'
CXR_SECRETS_DIR=$E/secrets KAGGLE_API_BASE=http://127.0.0.1/api/v1 A kaggle > $E/kg2.log 2>&1
ok "kaggle: re-run skips completed files" 'grep -c "already complete" $E/kg2.log | grep -q 2'
ok "kaggle: token never in logs" '! grep -rq KGAT_test123 $E/*.log $E/archive $E/manifests'

printf 'PCGR_HOST=127.0.0.1\nPCGR_PREFIX=/nextcloud\nPCGR_TOKEN=FULL123\nPCGR_HAS_PASSWORD=0\nPCGR_SCHEME=http\n' > $E/secrets/pcfull.env
CXR_NETRC=$E/secrets/absent PCFULL_ENV=$E/secrets/pcfull.env A padchest_meta > $E/pcmeta.log 2>&1
ok "padchest_meta: only the table and README fetched, never an image archive or its listing" '[ $? -eq 0 ] && [ -s $E/archive/padchest/PADCHEST_chest_x_ray_images_labels_160K_01.02.19.csv.gz ] && [ -s $E/archive/padchest/README.md ] && [ ! -e $E/archive/padchest/0.zip ] && [ ! -e $E/archive/padchest/0.zip.unzip-l.txt ]'
ok "padchest_meta: projection joined to PadChest-GR images" '[ "$(wc -l < $E/manifests/padchest_gr_projection.csv)" = 3 ] && grep -q "images with a row: 2 of 3" $E/pcmeta.log && grep -q "Projection: {.PA.: 1, .AP_horizontal.: 1}" $E/pcmeta.log'

A finalize > $E/fin.log 2>&1; ok "finalize exit 0" '[ $? -eq 0 ]'
ok "rsna dicoms extracted and decoded" 'grep -q "rsna_dicom_count=2" $E/fin.log && grep -q "decoded=(8, 8)" $E/fin.log'
ok "rsna extraction staged and promoted" '[ -s $R/rsna/adjudicated/.extraction_complete ] && [ ! -e $R/rsna/adjudicated.partial ]'
ok "inventory lists every restricted file" '[ "$(wc -l < $E/manifests/acquisition_inventory.sha256)" = "$(find $R -type f ! -name "*.aria2" | wc -l)" ]'
ok "licences snapshotted to archive" '[ -s $E/archive/licenses_and_access/mimic/mimic-cxr-jpg/2.1.0/LICENSE.txt ]'
A status | head -20
ok "no secret in any log or manifest" '! grep -rqa "pa\$\$w0rd" $E/archive $E/manifests $E/*.log'
kill $SRV 2>/dev/null
echo "== RESULT: $pass passed, $fail failed =="
[ $fail -eq 0 ] || { for f in $E/pc1.log $E/pc2.log $E/fin.log; do echo "--- $f"; tail -n 12 "$f"; done; exit 1; }
