#!/usr/bin/env bash
# Copy release files from a PhysioNet AWS access point into a staging folder of the data volume
# (docs/DATA_ACQUISITION_AGENTS_PROMPT.md Section 2.3). It runs inside Amazon's aws-cli image, with the PI's AWS
# identity mounted read-only; nothing is installed on Windows or in the execution image:
#   docker run -d --name cxr-dl-chexmask-aws -v "__PIXTRA_USER_PROFILE_VARIABLE_B84F8557B887__\.aws:/root/.aws:ro" -v cxr-audit_cxr_data:/data \
#     -v "${PWD}\scripts\data:/scripts:ro" --entrypoint bash amazon/aws-cli /scripts/aws_copy.sh \
#     <s3://access-point-prefix/> /data/restricted/chexmask/1.0.0/_aws_staging OriginalResolution/Padchest.csv ...
# The copies are verified against the release SHA256SUMS.txt and promoted by `acquire.sh adopt_chexmask`.
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: aws_copy.sh <s3-prefix> <dest-dir> <release-relative path>..." >&2; exit 2; }
src="${1%/}"; dest="$2"; shift 2
case "$src:$dest" in *mimic*|*ms-cxr*|*chest-imagenome*)
  echo "REFUSED: MIMIC requires the private selected-list AWS route" >&2; exit 4 ;;
esac
case "$dest" in /data/restricted/*) ;; *) echo "REFUSED: destination must be under /data/restricted" >&2; exit 3 ;; esac
for rel in "$@"; do
  case "$rel" in /*|*..*) echo "REFUSED: unsafe path $rel" >&2; exit 3 ;; esac
  mkdir -p "$(dirname "$dest/$rel")"
  # aws s3 cp writes a temporary file and renames it when the copy is complete, so a present file is whole.
  if [ -s "$dest/$rel" ]; then echo "[$(date -u +%FT%TZ)] already staged $rel"; continue; fi
  echo "[$(date -u +%FT%TZ)] copying $rel"
  aws s3 cp --only-show-errors "$src/$rel" "$dest/$rel"
  echo "[$(date -u +%FT%TZ)] copied $rel $(stat -c %s "$dest/$rel") bytes"
done
echo "[$(date -u +%FT%TZ)] all requested files staged"
