#!/usr/bin/env bash
# On the destination, fetch only the files for the 19 December handoff.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
manifest=models/pi05/coverage/transfer.sha256
remote_root=/home/makarov_vd/VLA_worktrees/MakVlad2003
source_host=${1:?Usage: bash models/pi05/coverage/transfer.sh user@node102-02}
[[ $# == 1 && "$source_host" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]] || exit 2
[[ ! -L storage ]] || { echo "Use a local storage directory in a fresh clone" >&2; exit 2; }

matches() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check --status
}

count=0
total=$(wc -l < "$manifest")
while read -r hash path; do
    [[ $hash =~ ^[a-f0-9]{64}$ && $path =~ ^storage/[a-zA-Z0-9_./-]+$ && $path != *..* ]] || exit 2
    [[ $(realpath -m "$path") == "$PWD/$path" && ! -L "$path.part" ]] || exit 2
    count=$((count + 1))
    printf '[%d/%d] %s\n' "$count" "$total" "$path"
    if [[ -e "$path" ]]; then
        matches "$hash" "$path" || { echo "Existing file differs, stopped at $path" >&2; exit 1; }
        continue
    fi
    mkdir -p "$(dirname "$path")"
    if [[ ! -f "$path.part" ]] || ! matches "$hash" "$path.part"; then
        action=get
        if [[ -s "$path.part" ]]; then action=reget; fi
        printf '%s %s/%s %s.part\n' "$action" "$remote_root" "$path" "$path" |
            sftp -b - -N -o BatchMode=yes -o StrictHostKeyChecking=yes "$source_host"
    fi
    matches "$hash" "$path.part" || { echo "Checksum mismatch at $path.part" >&2; exit 1; }
    mv -n "$path.part" "$path"
    [[ ! -e "$path.part" ]]
done < "$manifest"
printf 'Verified %d files. Training has not been started.\n' "$count"
