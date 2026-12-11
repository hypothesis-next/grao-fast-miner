#!/bin/bash
# GRAO GPU mining on a rented NVIDIA machine (e.g. a CUDA "devel" container image). Unofficial; MIT
# licence, see LICENSE.
# Usage, on the rented machine, in the unpacked packet folder:
#   ./run-grao-cloud.sh 0xYOUR_PUBLIC_ADDRESS [hours, default 24] [cards, default 1]
# 1. checks the tools it needs (installing missing ones only as root), 2. checks graominer.cjs is
# the exact official version this was written for (sha256), 3. builds the CPU reference
# (graohash.c) and the GPU hasher (graohash-cuda.cu), 4. PROVES every card finds exactly the same
# shares as the reference and as the official JavaScript hasher, including a case with more shares
# than one GPU pass can hold - and refuses to mine if not, 5. measures the speed, 6. mines for the
# given hours, then stops.
# Only your PUBLIC address is used - never a private key or seed words.
# It may run apt-get and download Node.js: it expects to be root in a throwaway container.
# Destroy the rented instance afterwards - it bills until you do.
set -euo pipefail
case $0 in */*) cd "${0%/*}" ;; esac
A=${1:?usage: run-grao-cloud.sh 0xADDRESS [hours] [cards]}; H=${2:-24}; NG=${3:-1}
[[ "$A" =~ ^0x[0-9a-fA-F]{40}$ ]] || { echo "not a 0x address (0x and 40 hex digits)"; exit 1; }
# hours: 0.01 to 720 with at most 2 decimals, checked here in bash alone (before any other tool is
# needed): counted in hundredths, so no length of zeros can slip a zero or tiny value through
HOURS_MSG="hours must be a number from 0.01 to 720 with at most 2 decimals, like 24 or 1.5"
[[ "$H" =~ ^([0-9]{1,4})(\.([0-9]{1,2}))?$ ]] || { echo "$HOURS_MSG"; exit 1; }
HF=${BASH_REMATCH[3]}00
HC=$(( 10#${BASH_REMATCH[1]} * 100 + 10#${HF:0:2} ))
[ "$HC" -ge 1 ] && [ "$HC" -le 72000 ] || { echo "$HOURS_MSG"; exit 1; }
[[ "$NG" =~ ^[1-8]$ ]] || { echo "cards must be 1-8"; exit 1; }

# tools: everything this script uses is checked up front. Missing ones are installed with apt-get
# only as root (a throwaway container); otherwise they are named so you can install them yourself.
command -v nvcc >/dev/null || export PATH=/usr/local/cuda/bin:$PATH
pkg() { for x in "$@"; do case " $PKGS " in *" $x "*) ;; *) PKGS="$PKGS $x" ;; esac; done; }
missing() {   # MISS = the missing tools, PKGS = the Ubuntu packages that hold them
  MISS=""; PKGS=""
  for t in python3 gcc g++ sha256sum timeout od head cut tr wc; do
    command -v "$t" >/dev/null && continue
    MISS="$MISS $t"
    case $t in python3) pkg python3 ;; gcc|g++) pkg build-essential ;; *) pkg coreutils ;; esac
  done
  # Node.js 18+ is downloaded when missing or older, which needs curl, tar and xz
  if ! command -v node >/dev/null || [ "$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)" -lt 18 ]; then
    for t in curl tar xz; do
      command -v "$t" >/dev/null && continue
      MISS="$MISS $t"
      case $t in curl) pkg curl ca-certificates ;; tar) pkg tar ;; xz) pkg xz-utils ;; esac
    done
  fi
  for t in nvcc nvidia-smi; do command -v "$t" >/dev/null || MISS="$MISS $t"; done   # come with the image
}
missing
if [ -n "$PKGS" ] && [ "$EUID" = 0 ] && command -v apt-get >/dev/null; then
  echo "== installing:$PKGS"
  apt-get update -qq && apt-get install -y -qq $PKGS >/dev/null
  missing
fi
if [ -n "$MISS" ]; then
  echo "missing:$MISS"
  [ -z "$PKGS" ] || echo "  install them (Ubuntu packages:$PKGS), or run this as root in a throwaway container"
  case "$MISS" in *nvcc*|*nvidia-smi*)
    echo "  nvcc and nvidia-smi come with the machine: rent one with a CUDA 'devel' image (e.g. nvidia/cuda:12.4.1-devel-ubuntu22.04)" ;; esac
  exit 1
fi

OFFICIAL_SHA=4247af56161682836bd23cd5ab60bbb28dcb564084ce369c6b58efaf90379ea7
[ -f graominer.cjs ] && [ "$(sha256sum graominer.cjs | cut -d' ' -f1)" = "$OFFICIAL_SHA" ] || {
  echo "graominer.cjs is missing or is not the official version this was written for - not running"; exit 1; }
nvidia-smi --query-gpu=name,power.limit --format=csv,noheader

echo "== build"
gcc -O3 -march=native -o graohash graohash.c
nvcc -O3 -o graohash-cuda graohash-cuda.cu

echo "== Node.js 18+"
NODE=node
if ! command -v node >/dev/null || [ "$(node -p 'process.versions.node.split(".")[0]')" -lt 18 ]; then
  V=v22.11.0; T=node-$V-linux-x64
  # sha256 from https://nodejs.org/dist/v22.11.0/SHASUMS256.txt, pinned here so a changed download is refused
  NODE_SHA=83bf07dd343002a26211cf1fcd46a9d9534219aad42ee02847816940bf610a72
  curl -fsSLO "https://nodejs.org/dist/$V/$T.tar.xz"
  [ "$(sha256sum "$T.tar.xz" | cut -d' ' -f1)" = "$NODE_SHA" ] || {
    echo "the Node.js download does not match its pinned sha256 - not using it"; rm -f "$T.tar.xz"; exit 1; }
  tar -xJf "$T.tar.xz"
  NODE=$PWD/$T/bin/node
fi

echo "== proving the GPU matches the reference (each run takes the next card, so every card is checked)"
export GRAO_GPU_COUNT=$NG GRAO_GPU_TURN_FILE=$PWD/gpu-turn; rm -f "$GRAO_GPU_TURN_FILE"
python3 -I - <<'P' > ref.mjs
src = open("graominer.cjs").read()
a = src.index("// comum/hasher.js"); b = src.index("// comum/trabalhador.js")
print(src[a:b] + """
const [,, ch, ad, t, lo, hi, n] = process.argv;
const r = criarHasher(hexParaBytes(ch), hexParaBytes(ad)).buscar(+lo, +hi, +n, +t);
console.log([r.lo, r.hi, ...r.achados.map(String)].join(" "));""")
P
CH=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n'); AD=${A#0x}
CASES=("12 0 7 3000000" "10 4294000000 99 2000000" "14 123 4294967295 500003" "0 5 0 41"
       "16 4294967290 3 1000000" "1 4294967290 4294967295 12")
# t=0 makes every nonce a share, so each GPU pass finds more than its result buffer holds (65536)
# and must search again in smaller pieces; it also crosses the wrap from 2^64-1 to 0
OVERFLOW="0 4294900000 4294967295 200000"
RUNS=${#CASES[@]}; [ "$NG" -gt "$RUNS" ] && RUNS=$NG
ok=1
check() {
  G=$(echo "$CH $AD $1 $2 $3 $4" | ./graohash-cuda) || G=""
  C=$(./graohash selftest "$CH" "$AD" "$1" "$2" "$3" "$4") || C=""
  J=$("$NODE" ref.mjs "$CH" "$AD" "$1" "$2" "$3" "$4") || J=""
  if [ -n "$G" ] && [ "$G" = "$C" ] && [ "$G" = "$J" ]; then echo "  match: t=$1 lo=$2 hi=$3 count=$4 ($(( $(echo "$G" | wc -w) - 2 )) shares)"
  else echo "  MISMATCH t=$1 lo=$2 hi=$3 count=$4"; ok=0; fi
}
for ((i = 0; i < RUNS; i++)); do check ${CASES[i % ${#CASES[@]}]}; done
for ((i = 0; i < NG; i++)); do check $OVERFLOW; done     # the overflow case on every card
[ $ok = 1 ] || { echo "GPU results differ from the reference - not mining."; exit 1; }

echo "== speed"
R=$(./graohash-cuda bench); echo "  $R"
G=$(echo "$R" | cut -d' ' -f1)
LOTE=$(python3 -I -c 'import sys; print(max(1 << 24, min(1 << 34, int(float(sys.argv[1]) * 1e9))))' "$G")   # about 1 s of work per batch

rm -f "$GRAO_GPU_TURN_FILE"
echo "== mining for $H h on $NG card(s) (Ctrl+C stops; then destroy the instance)"
python3 -I make-fast.py graominer.cjs graominer-fast.cjs "$PWD/graohash-cuda" >/dev/null
rc=0
GRAO_IDIOMA=en GRAO_TRABALHADORES=$NG GRAO_DUTY=1 GRAO_LOTE=$LOTE \
  timeout --signal=INT "${H}h" "$NODE" graominer-fast.cjs "$A" max || rc=$?
# 124 = the hours ran out (timeout's own code); 0 = stopped with Ctrl+C
if [ "$rc" = 0 ] || [ "$rc" = 124 ]; then echo "Finished."; else echo "The miner stopped with an error (exit $rc) - see the message above."; fi
echo "Now destroy the rented instance so it stops billing."
[ "$rc" = 0 ] || [ "$rc" = 124 ]
