#!/usr/bin/env bash
set -euo pipefail

version=2.40.4
asset="mold-${version}-$(uname -m)-linux.tar.gz"
url="https://github.com/rui314/mold/releases/download/v${version}/${asset}"
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT

download() {
  curl --fail --silent --show-error --location --retry 2 --retry-connrefused \
    --connect-timeout 10 --max-time 120 \
    --output "$archive" --write-out '%{http_code}' "$1"
}

if ! status=$(download "$url"); then
  [[ "$status" == 618 ]] || exit 1
  echo "Expired mold download URL (HTTP 618), requesting a fresh redirect" >&2
  # The random mktemp basename gives this request its own cache key.
  download "${url}?retry=${archive##*/}" >/dev/null
fi

sudo tar -C /usr/local --strip-components=1 --no-overwrite-dir -xzf "$archive"
linker=$(realpath /usr/bin/ld)
if [[ "$linker" != /usr/local/bin/mold ]]; then
  sudo ln -sf /usr/local/bin/mold "$linker"
fi
