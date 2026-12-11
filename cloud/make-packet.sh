#!/bin/bash
# Bundle the GRAO cloud GPU run into ~/Downloads/grao-cloud.tar.gz (run on a Mac or Linux box that
# has already unpacked the official miner). Unofficial; MIT licence, see LICENSE.
# Contains: your own copy of the official miner (checked against the pinned sha256), make-fast.py,
# the CPU reference hasher, the CUDA hasher and run-grao-cloud.sh. No address or key is in it.
# The official miner is not part of this project: it is the copy you downloaded yourself.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OFF=${GRAO_OFFICIAL:-$HOME/.grao-miner/graominer.cjs}
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
[ -f "$OFF" ] && [ "$(sha "$OFF")" = 6b026a0c61a8f65283721bfd3882d9c223819a177aa6a14f4a4080f93e6d3818 ] \
  || { echo "no checked official miner at $OFF - run mac/grao-mac.sh once, or set GRAO_OFFICIAL to your graominer.cjs"; exit 1; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; D=$T/grao-cloud; mkdir "$D"
cp "$OFF" "$D/graominer.cjs"
cp "$HERE/../make-fast.py" "$HERE/../graohash.c" "$HERE/graohash-cuda.cu" "$HERE/run-grao-cloud.sh" "$D/"
chmod 755 "$D/run-grao-cloud.sh"
mkdir -p "$HOME/Downloads"
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$HOME/Downloads/grao-cloud.tar.gz" -C "$T" grao-cloud 2>/dev/null \
  || tar -czf "$HOME/Downloads/grao-cloud.tar.gz" -C "$T" grao-cloud
echo "Made ~/Downloads/grao-cloud.tar.gz ($(du -h "$HOME/Downloads/grao-cloud.tar.gz" | cut -f1))"
