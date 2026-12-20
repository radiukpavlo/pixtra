#!/usr/bin/env bash
# Store download credentials in the cache volume for unattended fetches (docs/DATA_ACQUISITION_AGENTS_PROMPT.md).
# Run by the HUMAN only, interactively:  docker compose run --rm cxr bash scripts/data/set_secret.sh <kind>
#   physionet  PhysioNet username and password  -> /cache/secrets/netrc (machine physionet.org)
#   padchest   the PadChest-GR B2DROP share link from the BIMCV e-mail, and its password if it has one
#              -> /cache/secrets/padchest_gr_share.env, plus a netrc entry for the share host if it has a password
#   padchest_full  the same for the original PadChest share (only its metadata table is fetched)
#              -> /cache/secrets/padchest_share.env
#   Piped input works too (Windows PowerShell):  Get-Clipboard -Raw | docker compose run --rm -T cxr bash ... <kind>
#   kaggle     Kaggle API token, KGAT_... (optional RSNA cross-check) -> /cache/secrets/kaggle/{access_token,auth_header}
#   status     list which secrets exist, without showing them
#   clear      overwrite and delete every stored secret
# Nothing typed here is echoed or logged. Agents never run the store commands and never read these files.
set -euo pipefail
umask 077
DIR="${CXR_SECRETS_DIR:-/cache/secrets}"   # override for tests only
NETRC="$DIR/netrc"
mkdir -p "$DIR"; chmod 700 "$DIR"

ask() {  # ask <variable> <prompt> [-s]: read one line, typed or piped. Windows PowerShell 5.1 starts piped text with
         # a UTF-8 byte-order mark and ends it with a carriage return (measured 2026-09-26), and pasted text may carry
         # blanks, so all three are removed. A last line without a newline counts.
  local __v=""
  if [ "${3:-}" = -s ]; then read -rsp "$2" __v || true; echo; else read -rp "$2" __v || true; fi
  __v="${__v#$'\xef\xbb\xbf'}"; __v="${__v//$'\r'/}"
  __v="${__v#"${__v%%[![:space:]]*}"}"; __v="${__v%"${__v##*[![:space:]]}"}"
  printf -v "$1" '%s' "$__v"
}

put_netrc() {  # host login password; replaces any existing entry for host
  local host="$1" login="$2" pass="$3" tmp
  case "$login$pass" in *[[:space:]]*) echo "Credentials containing spaces cannot be stored in netrc; use the wget --ask-password fallback." >&2; exit 2 ;; esac
  tmp="$(mktemp "$DIR/.netrc.XXXXXX")"
  [ -f "$NETRC" ] && awk -v h="$host" '$1=="machine"{skip=($2==h)} !skip' "$NETRC" > "$tmp"
  printf 'machine %s\nlogin %s\npassword %s\n' "$host" "$login" "$pass" >> "$tmp"
  chmod 600 "$tmp"; mv "$tmp" "$NETRC"
}

case "${1:-}" in
  physionet)
    ask u "PhysioNet username: "
    ask p "PhysioNet password (not shown): " -s
    put_netrc physionet.org "$u" "$p"
    echo "Saved. Test: docker compose run --rm cxr bash scripts/data/probe_access.sh" ;;
  padchest|padchest_full)
    envfile="$DIR/padchest_gr_share.env"; [ "$1" = padchest_full ] && envfile="$DIR/padchest_share.env"
    ask link "Paste the B2DROP share link: "
    ask pw "Share password, or press Enter if none (not shown): " -s
    # e.g. https://b2drop.example.org/nextcloud/s/Share-Name : host, optional path prefix, share token
    [[ "$link" =~ ^https://([^/]+)(/[^?#]*)?/s/([A-Za-z0-9_-]+)/?$ ]] || { echo "Not a B2DROP/Nextcloud share link (expected https://<host>[/<path>]/s/<token>)." >&2; exit 2; }
    host="${BASH_REMATCH[1]}"; prefix="${BASH_REMATCH[2]%/index.php}"; token="${BASH_REMATCH[3]}"
    printf 'PCGR_HOST=%q\nPCGR_PREFIX=%q\nPCGR_TOKEN=%q\nPCGR_HAS_PASSWORD=%q\n' "$host" "$prefix" "$token" \
      "$([ -n "$pw" ] && echo 1 || echo 0)" > "$envfile"
    # An unprotected share needs no credential. netrc keeps one entry per host, so two password-protected
    # shares on the same host cannot both be stored; b2drop_list.py then stops with a clear message.
    [ -z "$pw" ] || put_netrc "$host" "$token" "$pw"
    echo "Saved the share for host $host." ;;
  kaggle)
    ask k "Kaggle API token, starting KGAT_ (not shown): " -s
    [[ "$k" =~ ^KGAT_[A-Za-z0-9_-]+$ ]] || { echo "Not a Kaggle API token (expected KGAT_ followed by letters, digits, - or _)." >&2; exit 2; }
    mkdir -p "$DIR/kaggle"; chmod 700 "$DIR/kaggle"
    printf '%s\n' "$k" > "$DIR/kaggle/access_token"                       # the Kaggle CLI's own file name
    printf 'Authorization: Bearer %s\n' "$k" > "$DIR/kaggle/auth_header"   # read by curl -H @file; never on a command line
    chmod 600 "$DIR/kaggle/access_token" "$DIR/kaggle/auth_header"
    echo "Saved. Test: docker compose run --rm -T cxr bash scripts/data/probe_access.sh" ;;
  status)
    for f in netrc padchest_gr_share.env padchest_share.env kaggle/access_token; do
      if [ -s "$DIR/$f" ]; then echo "present  $f"; else echo "absent   $f"; fi
    done
    [ -s "$NETRC" ] && awk '$1=="machine"{print "netrc host: " $2}' "$NETRC" || true ;;
  clear)
    find "$DIR" -type f -exec shred -u {} + 2>/dev/null || find "$DIR" -type f -delete
    echo "All stored secrets removed." ;;
  *) echo "usage: set_secret.sh physionet|padchest|padchest_full|kaggle|status|clear" >&2; exit 2 ;;
esac
