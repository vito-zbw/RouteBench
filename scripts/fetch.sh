#!/bin/sh
# Fetch the exact legacy release outside this repository; no branch tracking.
set -eu
destination="${1:?usage: scripts/fetch.sh /absolute/path/to/HippoRAG-v1}"
case "$destination" in /*) ;; *) echo 'destination must be absolute' >&2; exit 2 ;; esac
if [ -e "$destination" ]; then
    echo 'destination exists; inspect it instead of overwriting' >&2
    exit 2
fi
git clone --filter=blob:none https://github.com/OSU-NLP-Group/HippoRAG.git "$destination"
git -C "$destination" checkout --detach v1.0.0
revision="$(git -C "$destination" rev-parse HEAD)"
case "$revision" in b144c46*) ;; *) echo "unexpected v1 revision: $revision" >&2; exit 3 ;; esac
printf 'HippoRAG v1.0.0 revision: %s\n' "$revision"
