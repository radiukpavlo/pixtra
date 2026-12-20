#!/usr/bin/env bash
# Offline unit checks of scripts/data/* against a local mock server (no real data; writes only under /tmp/acq).
# Run: docker compose run --rm -T cxr bash scripts/data/selftest/unit.sh
set -uo pipefail
S=/workspace/scripts/data; T=/tmp/acq; rm -rf "$T"; mkdir -p "$T"
export CXR_DATA_ROOT=$T/data/restricted CXR_ARCHIVE_ROOT=$T/archive CXR_LEDGER_DIR=$T/ledger CXR_LOG_DIR=$T/logs CXR_NETRC=$T/secrets/netrc
pass=0; fail=0
ok() { if eval "$2"; then echo "PASS $1"; pass=$((pass+1)); else echo "FAIL $1"; fail=$((fail+1)); fi; }
python /workspace/scripts/data/selftest/mock_server.py & SRV=$!; sleep 1
sha() { printf '%s' "$1" | sha256sum | cut -d' ' -f1; }
A=$(printf 'A%.0s' $(seq 1000)); B=$(printf 'B%.0s' $(seq 2000))

echo "== set_secret (stdin-fed; the human types these interactively) =="
printf 'user\npa$$w0rd\n' | CXR_SECRETS_DIR=$T/secrets bash $S/set_secret.sh physionet >/dev/null
printf 'https://127.0.0.1/nextcloud/s/Pad-GR_1\nsharepw\n' | CXR_SECRETS_DIR=$T/secrets bash $S/set_secret.sh padchest >/dev/null   # protected share
printf 'user\npa$$w0rd\n' | CXR_SECRETS_DIR=$T/secrets bash $S/set_secret.sh physionet >/dev/null   # replace, not duplicate
ok "netrc mode 600" '[ "$(stat -c %a $CXR_NETRC)" = 600 ]'
ok "netrc one entry per host" '[ "$(grep -c "^machine physionet.org" $CXR_NETRC)" = 1 ] && [ "$(grep -c "^machine 127.0.0.1" $CXR_NETRC)" = 1 ]'
ok "status hides secrets" '! CXR_SECRETS_DIR=$T/secrets bash $S/set_secret.sh status | grep -q "pa\$\$w0rd"'
ok "share link: path prefix and hyphenated token parsed" 'grep -qx "PCGR_PREFIX=/nextcloud" $T/secrets/padchest_gr_share.env && grep -qx "PCGR_TOKEN=Pad-GR_1" $T/secrets/padchest_gr_share.env && grep -qx "PCGR_HAS_PASSWORD=1" $T/secrets/padchest_gr_share.env'
printf 'https://b2drop.example/nextcloud/s/Demo-Share\n\n' | CXR_SECRETS_DIR=$T/secrets2 bash $S/set_secret.sh padchest >/dev/null
ok "unprotected share: no credential stored" 'grep -qx "PCGR_HAS_PASSWORD=0" $T/secrets2/padchest_gr_share.env && grep -qx "PCGR_TOKEN=Demo-Share" $T/secrets2/padchest_gr_share.env && [ ! -e $T/secrets2/netrc ]'
printf 'https://h.example/index.php/s/Tok9\n\n' | CXR_SECRETS_DIR=$T/secrets3 bash $S/set_secret.sh padchest >/dev/null
ok "index.php share link: empty prefix" 'grep -qx "PCGR_PREFIX='"''"'" $T/secrets3/padchest_gr_share.env && grep -qx "PCGR_TOKEN=Tok9" $T/secrets3/padchest_gr_share.env'
cp $T/secrets2/padchest_gr_share.env $T/gr.before
printf 'https://b2drop.example/nextcloud/s/Full-Share\n\n' | CXR_SECRETS_DIR=$T/secrets2 bash $S/set_secret.sh padchest_full >/dev/null
ok "padchest_full: own slot, PadChest-GR share untouched" 'grep -qx "PCGR_TOKEN=Full-Share" $T/secrets2/padchest_share.env && cmp -s $T/gr.before $T/secrets2/padchest_gr_share.env'
printf 'KGAT_abc123\n' | CXR_SECRETS_DIR=$T/secrets bash $S/set_secret.sh kaggle >/dev/null
ok "kaggle token stored as a Bearer header file, mode 600" 'grep -qx "Authorization: Bearer KGAT_abc123" $T/secrets/kaggle/auth_header && [ "$(stat -c %a $T/secrets/kaggle/auth_header)" = 600 ]'
printf '\xef\xbb\xbfKGAT_bom123\r\n' | CXR_SECRETS_DIR=$T/secrets4 bash $S/set_secret.sh kaggle >/dev/null
ok "token piped from Windows PowerShell (BOM + CRLF) stored clean" 'grep -qx "Authorization: Bearer KGAT_bom123" $T/secrets4/kaggle/auth_header'
ok "malformed kaggle token rejected" '! printf "notatoken\n" | CXR_SECRETS_DIR=$T/secrets bash $S/set_secret.sh kaggle >/dev/null 2>&1'
# the mock PhysioNet host is 127.0.0.1 too: point the physionet credentials at it for the auth test
sed -i 's/^machine 127.0.0.1$/machine share-placeholder/; s/^machine physionet.org$/machine 127.0.0.1/' $CXR_NETRC
sed -i '/^machine share-placeholder$/,+2d' $CXR_NETRC

echo "== fetch.sh =="
L=$T/list.tsv
printf 'http://127.0.0.1/open/a.bin\t%s\t%s\tnone\t1000\n' "$T/archive/x/a.bin" "$(sha "$A")" > $L
printf 'http://127.0.0.1/auth/b.bin\t%s\t%s\tnetrc\t2000\n' "$T/data/restricted/y/b.bin" "$(sha "$B")" >> $L
printf 'http://127.0.0.1/open/c.bin\t%s\t-\tnone\t-\n' "$T/data/restricted/y/c.bin" >> $L
printf 'http://127.0.0.1/open/c.bin\t%s\t-\tnone\t3000\n' "$T/data/restricted/y/d.bin" >> $L   # size known, no checksum
out=$(bash $S/fetch.sh $L --name t1 --jobs 2); echo "$out" | tail -2
ok "first run fetches 4" 'echo "$out" | grep -q "fetched_ok=4 failed=0"'
ok "auth file content" '[ "$(sha256sum $T/data/restricted/y/b.bin | cut -d" " -f1)" = "$(sha "$B")" ]'
out=$(bash $S/fetch.sh $L --name t1); ok "re-run skips all" 'echo "$out" | grep -q "already_complete=4 to_fetch=0"'
mv $CXR_LEDGER_DIR/t1.done.tsv $T/t1.ledger.bak   # as if the run had been killed before aria2 exited
out=$(bash $S/fetch.sh $L --name t1)
ok "interrupted run: hash- and size-verified files accepted, the unverifiable one moved aside and fetched again" 'echo "$out" | grep -q "already_complete=3 to_fetch=1" && echo "$out" | grep -q "fetched_ok=1 failed=0" && echo "$out" | grep -q "MOVED-ASIDE .*/c.bin" && ls $T/data/restricted/y/c.bin.unverified-* >/dev/null'
printf 'http://127.0.0.1/open/a.bin\t%s\t%s\tnone\t-\n' "$T/archive/x/a2.bin" "$(sha wrong)" > $T/bad.tsv
out=$(bash $S/fetch.sh $T/bad.tsv --name t2 2>&1); rc=$?
ok "checksum mismatch fails" '[ $rc -ne 0 ] && echo "$out" | grep -Eq "HASH-MISMATCH|INCOMPLETE"'
printf 'http://127.0.0.1/open/a.bin\t/workspace/oops.bin\t-\tnone\t-\n' > $T/out.tsv
out=$(bash $S/fetch.sh $T/out.tsv --name t3 2>&1); rc=$?
ok "destination outside roots refused" '[ $rc -eq 3 ] && [ ! -e /workspace/oops.bin ]'
cp $CXR_NETRC $T/netrc.good; sed -i 's/^password .*/password WRONG/' $CXR_NETRC
printf 'http://127.0.0.1/auth/b.bin\t%s\t-\tnetrc\t-\n' "$T/data/restricted/y/b3.bin" > $T/wrong.tsv
out=$(bash $S/fetch.sh $T/wrong.tsv --name t4 2>&1); rc=$?
ok "wrong password fails cleanly" '[ $rc -eq 1 ] && echo "$out" | grep -q "INCOMPLETE"'
ok "no secret in output or logs" '! echo "$out" | grep -q WRONG && ! grep -rq "pa\$\$w0rd\|WRONG" $CXR_LOG_DIR'
cp $T/netrc.good $CXR_NETRC

echo "== sums_to_list.py =="
( cd $T && mkdir -p rel/files && printf '%s  LICENSE.txt\n%s *files/a b.jpg\n%s mimic-cxr-2.0.0-split.csv.gz\n' "$(sha 1)" "$(sha 2)" "$(sha 3)" > SUMS.txt )
python $S/sums_to_list.py --sums $T/SUMS.txt --base https://h/p/1.0/ --dest-root $T/data/restricted/p --auth netrc --include 'split|LICENSE' > $T/s.tsv 2>/dev/null
ok "regex selection" '[ "$(wc -l < $T/s.tsv)" = 2 ]'
printf 'files/a b.jpg\n' > $T/paths.txt
python $S/sums_to_list.py --sums $T/SUMS.txt --base https://h/p/1.0/ --dest-root $T/data/restricted/p --auth netrc --paths $T/paths.txt > $T/s2.tsv 2>/dev/null
ok "path selection url-quoted" 'grep -q "https://h/p/1.0/files/a%20b.jpg" $T/s2.tsv'
printf 'files/missing.jpg\n' > $T/paths2.txt
ok "missing path is an error" '! python $S/sums_to_list.py --sums $T/SUMS.txt --base https://h/p/1.0/ --dest-root $T/p --auth netrc --paths $T/paths2.txt >/dev/null 2>&1'

echo "== b2drop_list.py + fetch.sh (mock Nextcloud share) =="
printf 'PCGR_HOST=127.0.0.1\nPCGR_TOKEN=TOKEN123\nPCGR_HAS_PASSWORD=1\nPCGR_SCHEME=http\n' > $T/secrets/share.env   # legacy endpoint, token auth
printf 'machine 127.0.0.1\nlogin TOKEN123\npassword none\n' > $T/netrc.share; chmod 600 $T/netrc.share
out=$(python $S/b2drop_list.py --env $T/secrets/share.env --netrc $T/netrc.share --dest-root $T/archive/padchest_gr --out $T/pcgr.tsv --listing $T/pcgr.json); echo "$out" | head -1
ok "share listing excludes priors" '[ "$(wc -l < $T/pcgr.tsv)" = 4 ] && ! grep -q prior $T/pcgr.tsv'
ok "missing parts reported" 'echo "$out" | grep -q "expected_missing=35"'
out=$(CXR_NETRC=$T/netrc.share bash $S/fetch.sh $T/pcgr.tsv --name pcgr); ok "share download with sizes" 'echo "$out" | grep -q "fetched_ok=4 failed=0" && [ -s $T/archive/padchest_gr/Padchest_GR_files/PadChest_GR.zip.002 ]'

echo "== mimic_sample.py (synthetic identifiers) =="
M=$T/mimic; J=$M/mimic-cxr-jpg/2.1.0; mkdir -p $J
python - "$M" <<'PY'
import csv, gzip, io, sys, tarfile, pathlib
M = pathlib.Path(sys.argv[1]); J = M / "mimic-cxr-jpg/2.1.0"
imgs = [  # subject, study, dicom, view, has_report
 (10000001, 50000001, "d-a1", "PA", 1), (10000001, 50000001, "d-a2", "LATERAL", 1),
 (10000001, 50000002, "d-b2", "AP", 1), (10000001, 50000002, "d-b1", "AP", 1),
 (10000001, 50000003, "d-c1", "PA", 0),
 (10000002, 50000004, "d-d1", "LATERAL", 1),
 (10000003, 50000005, "d-e1", "PA", 1), (10000004, 50000006, "d-f1", "AP", 1),
 (10000005, 50000007, "d-g1", "PA", 1), (10000006, 50000008, "d-h1", "PA", 1), (10000007, 50000009, "d-i1", "", 1),
 (10000007, 50000010, "d-j1", "PA", 1)]
with gzip.open(J / "mimic-cxr-2.0.0-metadata.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow(["dicom_id", "PerformedProcedureStepDescription", "ViewPosition", "Rows", "Columns"])
    [w.writerow([d, "CHEST", v, 3000, 2500]) for s, st, d, v, r in imgs]
with gzip.open(J / "mimic-cxr-2.0.0-split.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow(["dicom_id", "study_id", "subject_id", "split"])
    [w.writerow([d, st, s, "train"]) for s, st, d, v, r in imgs]
(J / "IMAGE_FILENAMES").write_text("".join(f"files/p{str(s)[:2]}/p{s}/s{st}/{d}.jpg\n" for s, st, d, v, r in imgs))
with tarfile.open(M / "reports.tar.gz", "w:gz") as t:
    for s, st in sorted({(s, st) for s, st, d, v, r in imgs if r}):
        data = b"REPORT TEXT"; ti = tarfile.TarInfo(f"files/p{str(s)[:2]}/p{s}/s{st}.txt"); ti.size = len(data); t.addfile(ti, io.BytesIO(data))
with gzip.open(M / "patients.csv.gz", "wt", newline="") as f:
    w = csv.writer(f); w.writerow(["subject_id", "gender", "anchor_age", "anchor_year"])
    [w.writerow(r) for r in [(10000001, "F", 60, 2150), (10000003, "M", 17, 2150), (10000005, "M", 40, 2150),
                             (10000006, "F", 19, 2150), (10000007, "F", 88, 2150)]]
pathlib.Path(M / "cfg.yaml").write_text("mimic:\n  patient_sample:\n    n_patients: 3\n    hash_salt: 'cxr-trans-audit-mimic-v1|'\n")
PY
run() { python $S/mimic_sample.py sample --mimic-root $M --reports $M/reports.tar.gz --id-format "mimic:{subject_id}" --config $M/cfg.yaml "$@"; }
out=$(run --out-dir $T/m1 --require-labels-absent); echo "$out"
ok "universe without age = 6" 'echo "$out" | grep -q "\"universe_patients\": 6"'
exp=$(python -c "
import hashlib; ids=[10000001,10000003,10000004,10000005,10000006,10000007]
r=sorted((hashlib.sha256(('cxr-trans-audit-mimic-v1|mimic:%d'%i).encode()).hexdigest(),i) for i in ids); print(' '.join(str(i) for _,i in r[:3]))")
got=$(awk -F, 'NR>1{print $3}' $T/m1/mimic_sample_manifest.csv | uniq | tr '\n' ' ' | sed 's/ $//')
ok "hash order = independent recomputation ($exp)" '[ "$got" = "$exp" ]'
if echo " $exp " | grep -q " 10000001 "; then
  ok "subject 1: study with report only, min dicom per study" 'grep -q ",50000001,d-a1," $T/m1/mimic_sample_manifest.csv && grep -q ",50000002,d-b1," $T/m1/mimic_sample_manifest.csv && ! grep -q 50000003 $T/m1/mimic_sample_manifest.csv'
fi
out=$(run --out-dir $T/m2 --patients $M/patients.csv.gz); ok "age filter universe = 4" 'echo "$out" | grep -q "\"universe_patients\": 4"'
run --out-dir $T/m3 >/dev/null; ok "deterministic manifest" 'cmp -s $T/m1/mimic_sample_manifest.csv $T/m3/mimic_sample_manifest.csv'
sed 's/n_patients: 3/n_patients: 6/' $M/cfg.yaml > $M/cfg6.yaml
python $S/mimic_sample.py sample --mimic-root $M --reports $M/reports.tar.gz --id-format "mimic:{subject_id}" --config $M/cfg6.yaml --out-dir $T/m6 >/dev/null
ok "all-patient run: studies with report only, smallest frontal dicom per study" 'grep -q ",50000001,d-a1,PA," $T/m6/mimic_sample_manifest.csv && grep -q ",50000002,d-b1,AP," $T/m6/mimic_sample_manifest.csv && ! grep -q 50000003 $T/m6/mimic_sample_manifest.csv && ! grep -q d-a2 $T/m6/mimic_sample_manifest.csv && [ "$(grep -c ",10000001," $T/m6/mimic_sample_manifest.csv)" = 2 ] && ! grep -q ",10000002," $T/m6/mimic_sample_manifest.csv'
ok "missing DEC-1 id format is an error" '! python $S/mimic_sample.py sample --mimic-root $M --reports $M/reports.tar.gz --config $M/cfg.yaml --out-dir $T/m5 >/dev/null 2>&1'
touch $J/mimic-cxr-2.0.0-chexpert.csv.gz
ok "refuses when labels present" '! run --out-dir $T/m4 --require-labels-absent >/dev/null 2>&1'
printf '{"images":[{"file_name":"d-a1.jpg"},{"file_name":"d-e1.jpg"}]}' > $M/ms.json
out=$(python $S/mimic_sample.py mscxr-paths --mimic-root $M --mscxr-json $M/ms.json --exclude-paths $T/m1/mimic_sample_jpg_paths.txt --out $T/ms.txt)
ok "mscxr additional paths" '[ "$(echo "$out" | python -c "import json,sys;print(json.load(sys.stdin)[\"mscxr_images\"])")" = 2 ]'

kill $SRV 2>/dev/null
echo "== RESULT: $pass passed, $fail failed =="
[ $fail -eq 0 ]
