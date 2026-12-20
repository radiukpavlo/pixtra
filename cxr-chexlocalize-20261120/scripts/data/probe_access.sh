#!/usr/bin/env bash
# Access matrix for every resource of docs/DATA_ACQUISITION_AGENTS_PROMPT.md, without downloading data.
# Each probe asks for one byte (Range 0-0) of the project's SHA256SUMS.txt, or lists a share (PROPFIND, Depth 1).
# Prints: resource <TAB> http_code <TAB> verdict   (OK | BAD_CREDENTIALS | NO_ACCESS | NOT_FOUND | NO_SECRET | UNREACHABLE)
# Usage (inside the cxr container): bash scripts/data/probe_access.sh
set -uo pipefail
NETRC="${CXR_NETRC:-/cache/secrets/netrc}"
UA="Wget/1.21.4 (cxr-audit probe)"

# 401 = credentials rejected; 403 = signed in but not authorized (data use agreement not signed or credentialing pending).
verdict() { case "$1" in 200|206|207) echo OK ;; 401) echo BAD_CREDENTIALS ;; 403) echo NO_ACCESS ;; 404) echo NOT_FOUND ;; 000) echo UNREACHABLE ;; *) echo "HTTP_$1" ;; esac; }
probe() {  # name url auth
  local code
  if [ "$3" = netrc ] && [ ! -s "$NETRC" ]; then printf '%s\t-\tNO_SECRET\n' "$1"; return; fi
  if [ "$3" = netrc ]; then
    code="$(curl -sL -o /dev/null -w '%{http_code}' -r 0-0 -A "$UA" --max-time 60 --netrc-file "$NETRC" "$2")"
  else
    code="$(curl -sL -o /dev/null -w '%{http_code}' -r 0-0 -A "$UA" --max-time 60 "$2")"
  fi
  printf '%s\t%s\t%s\n' "$1" "$code" "$(verdict "$code")"
}

printf 'resource\thttp\tverdict\n'
probe rsna_open "https://s3.amazonaws.com/east1.public.rsna.org/AI/2018/pneumonia-challenge-dataset-mappings_2018.json" none
probe chexmask_open "https://physionet.org/files/chexmask-cxr-segmentation-data/1.0.0/SHA256SUMS.txt" none
for p in mimic-cxr-jpg/2.1.0 mimic-cxr/2.1.0 chest-imagenome/1.0.0 ms-cxr/1.1.0; do
  probe "physionet:${p}" "https://physionet.org/files/${p}/SHA256SUMS.txt" netrc
done
# MIMIC-IV: resolve the current version from the landing page redirect, then probe it (Decision DEC-2).
mimiciv="$(curl -s -o /dev/null -L -w '%{url_effective}' --max-time 60 https://physionet.org/content/mimiciv/ | sed -n 's#.*/content/mimiciv/\([0-9.]*\)/*$#\1#p')"
if [ -n "$mimiciv" ]; then
  probe "physionet:mimiciv/${mimiciv}" "https://physionet.org/files/mimiciv/${mimiciv}/SHA256SUMS.txt" netrc
else
  printf 'physionet:mimiciv\t-\tVERSION_UNRESOLVED\n'
fi
# PadChest-GR B2DROP share (Nextcloud public WebDAV; see scripts/data/b2drop_list.py for the two endpoints).
SECRETS="${CXR_SECRETS_DIR:-/cache/secrets}"
share_probe() {  # name envfile; runs in a subshell so the two shares' variables never mix
  if [ ! -s "$2" ]; then printf '%s\t-\tNO_SECRET\n' "$1"; return; fi
  (
    # shellcheck disable=SC1090
    . "$2"
    if [ "${PCGR_HAS_PASSWORD:-0}" = 1 ]; then
      code="$(curl -s -o /dev/null -w '%{http_code}' -X PROPFIND -H 'Depth: 1' --max-time 60 --netrc-file "$NETRC" "https://${PCGR_HOST}${PCGR_PREFIX:-}/public.php/webdav/")"
    else
      code="$(curl -s -o /dev/null -w '%{http_code}' -X PROPFIND -H 'Depth: 1' --max-time 60 "https://${PCGR_HOST}${PCGR_PREFIX:-}/public.php/dav/files/${PCGR_TOKEN}/")"
    fi
    printf '%s\t%s\t%s\n' "$1" "$code" "$(verdict "$code")"
  )
}
share_probe padchest_gr_share "$SECRETS/padchest_gr_share.env"
share_probe padchest_share "$SECRETS/padchest_share.env"
probe nih_data_entry_v2020 "https://nihcc.app.box.com/index.php?rm=box_download_shared_file&vanity_name=ChestXray-NIHCC&file_id=f_219760887468" none
# Kaggle (optional): 200 means the token is valid and the competition rules are accepted.
if [ -s "$SECRETS/kaggle/auth_header" ]; then
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 60 -H @"$SECRETS/kaggle/auth_header" \
    "https://www.kaggle.com/api/v1/competitions/data/list/rsna-pneumonia-detection-challenge")"
  printf 'kaggle_optional\t%s\t%s\n' "$code" "$(verdict "$code")"
else
  printf 'kaggle_optional\t-\tNO_SECRET\n'
fi
