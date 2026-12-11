#!/bin/bash
# Mine GRAO on this Mac's GPU. Unofficial; MIT licence, see LICENSE. Ctrl+C stops it.
#   grao-mac.sh [light|medium|max]        (default light: the GPU works about half the time)
# First run: builds the Metal hasher, unpacks the official miner from ~/Downloads/graominer.zip
# (accepted only if its sha256 is the exact version this was written for), patches it with
# make-fast.py, and asks for your PUBLIC Base address once (saved in ~/.grao-miner/address).
# Only that public address is used - never a private key or seed words. The Mac is kept awake only
# while it runs (caffeinate).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
W=$HOME/.grao-miner; mkdir -p "$W"; chmod 700 "$W"
ZIP=${GRAO_ZIP:-$HOME/Downloads/graominer.zip}
OFFICIAL_SHA=6b026a0c61a8f65283721bfd3882d9c223819a177aa6a14f4a4080f93e6d3818
case "${1:-light}" in light) DUTY=0.5 ;; medium) DUTY=0.8 ;; max) DUTY=1 ;; *) echo "use light, medium or max"; exit 1 ;; esac
command -v node >/dev/null || { echo "Node.js 18+ is needed: https://nodejs.org"; exit 1; }
command -v swiftc >/dev/null || { echo "swiftc is needed: install Apple's command line tools (xcode-select --install)"; exit 1; }

# 1. official miner, checked
if [ ! -f "$W/graominer.cjs" ] || [ "$(shasum -a 256 "$W/graominer.cjs" | cut -d' ' -f1)" != "$OFFICIAL_SHA" ]; then
  [ -f "$ZIP" ] || { echo "Put the official graominer.zip in Downloads (from the official GRAO site)"; exit 1; }
  unzip -o -q -j "$ZIP" graominer.cjs -d "$W"
  [ "$(shasum -a 256 "$W/graominer.cjs" | cut -d' ' -f1)" = "$OFFICIAL_SHA" ] || {
    echo "This graominer.zip is not the official version this tool was written for - not running it."
    echo "Check for an update of this tool that supports the new version."; exit 1; }
fi
# 2. GPU hasher, rebuilt when its source changes
if [ ! -x "$W/graohash-metal" ] || [ "$HERE/graohash-metal.swift" -nt "$W/graohash-metal" ]; then
  echo "Building the GPU hasher (once)..."
  swiftc -O -o "$W/graohash-metal" "$HERE/graohash-metal.swift"
fi
# 3. patched miner
/usr/bin/python3 -I "$HERE/../make-fast.py" "$W/graominer.cjs" "$W/graominer-fast.cjs" "$W/graohash-metal" >/dev/null
# 4. address: asked once, checked on every run
valid() { [[ "$1" =~ ^0x[0-9a-fA-F]{40}$ ]]; }
if [ ! -s "$W/address" ]; then
  read -r -p "Your Base address (starts 0x, the PUBLIC one - never a key or seed words): " A
  valid "$A" || { echo "That is not a 0x address (0x and 40 hex digits)"; exit 1; }
  ( umask 077; printf '%s\n' "$A" > "$W/address" )
fi
A=$(head -n 1 "$W/address")
valid "$A" && [ "$(wc -l < "$W/address" | tr -d ' ')" = 1 ] || {
  echo "The saved address in $W/address is not a single 0x address. Delete that file and run again."; exit 1; }
echo "GRAO on the GPU, intensity ${1:-light}. Ctrl+C to stop."
cd "$W"
GRAO_IDIOMA=en GRAO_TRABALHADORES=1 GRAO_DUTY=$DUTY GRAO_LOTE=268435456 \
  exec caffeinate -i nice -n 10 node "$W/graominer-fast.cjs" "$A" max
