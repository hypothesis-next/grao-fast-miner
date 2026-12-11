#!/usr/bin/env python3
"""Tests for the fast GRAO share search in the folder above this one.

What it checks:
  - the CPU, Metal and CUDA hashers against an independent hashlib reference (boundaries, carries,
    the 2^64 wrap, more shares than one GPU pass holds) and against hostile input;
  - that each hasher, with GRAO_PARENT_WATCH=1, stops by itself when the program that started it
    is killed, and without it keeps going in the background (nohup, "&");
  - make-fast.py's own build checks (wrong bundle, a missing or doubled anchor, a request or timer
    left unpatched in the output), each refusing and removing an older output file it made, and
    never removing anything else at the output path (the bundle or hasher from arguments in the
    wrong order, a link, a file of the user's own);
  - the patched miner against a mock server on 127.0.0.1 only: a failing or
    misbehaving hasher, stopping (Ctrl+C, SIGTERM, SIGHUP, a closed terminal, a closed output
    pipe, a server that never answers), the settings, the upload limit, the "too many requests"
    pause, stale shares and server replies that are not understood, and a hostile or broken server
    (state replies of the wrong shape, bad seconds-left values, redirects, terminal escape codes in
    anything it sends, a system clock that jumps, replies of 50 MB or without end, replies that
    stall after their headers, amounts of a million digits), and honest replies it must not refuse
    (the "not started yet" state, a minute given as text, an upload reply with no miner count);
  - the cloud script's own checks of its arguments and tools.

Synthetic challenges and a placeholder address only; nothing is sent beyond 127.0.0.1.
The CUDA hasher is compiled for the CPU through tests/cuda_shim.h, which stands in for the CUDA
runtime and runs each launch's threads in a shuffled order, so its host logic (parsing, splitting,
ordering) is what is tested here, not the GPU.
The miner tests need Node.js 18+ and the official graominer.cjs with the pinned sha256 at
~/.grao-miner/graominer.cjs (GRAO_OFFICIAL=<path> to use another copy).

Run from this folder's parent:   python3 tests/test_grao_native.py
GRAO_TEST_SRC=<folder>            test another copy of the folder
GRAO_TEST_ONLY=a,b                run only these sections: hashers, orphan, build, miner-fail,
                                  miner-stop, miner-env, uploads, server, scripts
GRAO_TEST_HASHERS=a,b             build only hashers whose name contains one of these (cpu, metal, cuda)
Anything that cannot run here is reported as SKIPPED with the reason; the last line says
"ALL PASS" only when nothing was skipped.
"""
import concurrent.futures, hashlib, http.server, json, os, platform, pty, re, select, shutil, signal, socket, struct, subprocess, sys, tempfile, threading, time, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.environ.get("GRAO_TEST_SRC") or os.path.join(HERE, ".."))
TESTS = os.path.join(SRC, "tests") if os.path.isdir(os.path.join(SRC, "tests")) else HERE
BUNDLE = os.path.expanduser(os.environ.get("GRAO_OFFICIAL") or "~/.grao-miner/graominer.cjs")
OFFICIAL_SHA = "6b026a0c61a8f65283721bfd3882d9c223819a177aa6a14f4a4080f93e6d3818"
ADDR = "0x" + "00" * 20                     # placeholder, not a wallet
M32, M64 = (1 << 32) - 1, (1 << 64) - 1
SECTIONS = ("hashers", "orphan", "build", "miner-fail", "miner-stop", "miner-env", "uploads", "server", "scripts")
ONLY = [x for x in os.environ.get("GRAO_TEST_ONLY", "").split(",") if x]
HASHER_FILTER = [x.lower() for x in os.environ.get("GRAO_TEST_HASHERS", "").split(",") if x]
PY = sys.executable


class State:
    fails = 0
    checks = 0
    skips = []
    ran = set()


def check(name, ok):
    State.checks += 1
    State.fails += not ok
    print(("PASS " if ok else "FAIL ") + name, flush=True)
    return ok


def skip(name, why):
    State.skips.append(f"{name} ({why})")
    print(f"SKIP {name}: {why}", flush=True)


def want(section):
    """True when this section runs (sections left out by GRAO_TEST_ONLY are listed as SKIPPED in main)."""
    if ONLY and section not in ONLY:
        return False
    State.ran.add(section)
    return True


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def gone_within(pids, seconds):
    end = time.time() + seconds
    while time.time() < end and any(alive(x) for x in pids):
        time.sleep(0.05)
    return not any(alive(x) for x in pids)


def kill_all(pids):
    for x in pids:
        try:
            os.kill(x, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


# ---- independent reference ---------------------------------------------------------------------
def zeros(pre, n):
    h = hashlib.sha256(pre + n.to_bytes(8, "little")).digest()
    return 64 - int.from_bytes(h[:8], "big").bit_length()


_zcache = {}


def zlist(ch, ad, lo, hi, count, floor=0):
    """[(nonce, leading zero bits)] for every nonce in the range with at least `floor` zero bits."""
    key = (ch, ad, lo, hi, count, floor)
    if key not in _zcache:
        pre, start, out = ch + ad, hi << 32 | lo, []
        for i in range(count):
            n = (start + i) & M64
            z = zeros(pre, n)
            if z >= floor:
                out.append((n, z))
        _zcache[key] = out
    return _zcache[key]


def ref(ch, ad, t, lo, hi, count, floor=0):
    end = ((hi << 32 | lo) + count) & M64
    return (f"{end & M32} {end >> 32}" + "".join(f" {n}" for n, z in zlist(ch, ad, lo, hi, count, floor) if z >= t)).encode()


def req(ch, ad, t, lo, hi, count):
    return f"{ch.hex()} {ad.hex()} {t} {lo} {hi} {count}".encode()


def ask(cmd, lines, timeout=120, env=None):
    """(exit code, stdout lines, stderr); exit code None = still running after `timeout` s (killed)."""
    try:
        p = subprocess.run(cmd, input=b"".join(x + b"\n" for x in lines), capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return None, [], b"timed out"
    out = p.stdout.split(b"\n")
    if out[-1] == b"":
        out.pop()
    return p.returncode, out, p.stderr


# synthetic vectors (found once with a GPU search, re-checked here with hashlib)
CH1 = bytes.fromhex("37de996be9f67e96167de8d6dac2041f2bb804060db66c9d5f86c823be3a70e6")  # sha256 of a test phrase
AD1 = bytes(range(100, 120))
N32, N34 = 3347027546, 1217185089
BIG = (b"\x5a" * 32, b"\xa5" * 20, 0, 1234567890, 4194304)   # ch, ad, lo, hi, count
V = req(CH1, AD1, 1, 5, 9, 9)          # a valid request, and its answer
VE = ref(CH1, AD1, 1, 5, 9, 9)


def build(name, cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    check(f"build: {name}", p.returncode == 0)
    if p.returncode:
        print(p.stdout[-1500:] + p.stderr[-1500:])
    return p.returncode == 0


def probe(path, env=None):
    try:
        rc, out, err = ask([path], [req(CH1, AD1, 0, 5, 9, 2)], timeout=60, env=env)
    except Exception as e:
        return str(e)
    ok = rc == 0 and out == [ref(CH1, AD1, 0, 5, 9, 2)]
    return None if ok else f"exit {rc}, output {out[:1]}, {err[-200:].decode(errors='replace').strip()}"


def wanted_hasher(kind):
    return not HASHER_FILTER or any(f in kind for f in HASHER_FILTER)


def build_cuda_on_cpu(D, out, extra=()):
    s = open(os.path.join(SRC, "cloud", "graohash-cuda.cu")).read()
    s2, launches = re.subn(r"(\w+)<<<(.+?),\s*(\d+)>>>\(", r"SHIM_LAUNCH(\1, \2, \3, ", s)
    if launches != 1:
        check("CUDA source: exactly one kernel launch to stand in for", False)
        return False
    cpp = out + ".cpp"
    with open(cpp, "w") as f:
        f.write(s2)
    return build(f"graohash-cuda.cu on the CPU through the shim {' '.join(extra)}".strip(),
                 [CXX, "-std=c++17", "-O2", "-Wno-unknown-pragmas", "-include", os.path.join(TESTS, "cuda_shim.h"),
                  *extra, "-o", out, cpp])


CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
CXX = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")


def build_hashers(D):
    hashers = []          # (name, path)
    c_src = os.path.join(SRC, "graohash.c")
    if not wanted_hasher("cpu"):
        skip("CPU hasher", "not selected by GRAO_TEST_HASHERS")
    elif not CC:
        skip("CPU hasher", "no C compiler")
    else:
        c0, c2 = os.path.join(D, "graohash-O0"), os.path.join(D, "graohash-O2")
        if build("graohash.c at -O0", [CC, "-O0", "-o", c0, c_src]):
            hashers.append(("CPU hasher -O0", c0))
        if build("graohash.c at -O2 (this machine)", [CC, "-O2", "-o", c2, c_src]):
            hashers.append((f"CPU hasher -O2 {platform.machine()}", c2))
        cx = os.path.join(D, "graohash-avx2")
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            if subprocess.run(["/usr/bin/arch", "-x86_64", "/usr/bin/true"], capture_output=True).returncode != 0:
                skip("CPU hasher x86_64 AVX2", "Rosetta is not installed")
            elif build("graohash.c x86_64 -mavx2 (for Rosetta)", [CC, "-arch", "x86_64", "-O2", "-mavx2", "-o", cx, c_src]):
                why = probe(cx)
                if why:
                    skip("CPU hasher x86_64 AVX2", f"does not run under Rosetta here ({why})")
                else:
                    hashers.append(("CPU hasher x86_64 AVX2 (Rosetta)", cx))
        elif platform.machine() in ("x86_64", "AMD64") and os.path.exists("/proc/cpuinfo") and "avx2" in open("/proc/cpuinfo").read():
            if build("graohash.c -mavx2", [CC, "-O2", "-mavx2", "-o", cx, c_src]):
                hashers.append(("CPU hasher AVX2", cx))
        else:
            skip("CPU hasher AVX2", "not an x86_64 machine with AVX2 and not an Apple Silicon Mac with Rosetta")

    if not wanted_hasher("metal"):
        skip("Metal hasher", "not selected by GRAO_TEST_HASHERS")
    elif platform.system() != "Darwin" or not shutil.which("swiftc"):
        skip("Metal hasher", "needs macOS with swiftc")
    else:
        mp = os.path.join(D, "graohash-metal")
        if build("graohash-metal.swift", ["swiftc", "-O", "-o", mp, os.path.join(SRC, "mac", "graohash-metal.swift")]):
            why = probe(mp)
            if why and "no Metal GPU" in why:
                skip("Metal hasher", "no Metal GPU")
            else:
                hashers.append(("Metal hasher", mp))

    cuda = None
    if not wanted_hasher("cuda"):
        skip("CUDA hasher via the CPU shim", "not selected by GRAO_TEST_HASHERS")
    elif not CXX:
        skip("CUDA hasher via the CPU shim", "no C++ compiler")
    else:
        cuda = os.path.join(D, "graohash-cuda-on-cpu")
        if build_cuda_on_cpu(D, cuda):
            hashers.append(("CUDA source on the CPU (shim)", cuda))
        else:
            cuda = None
    return hashers, cuda


# ---- the hashers against the reference ---------------------------------------------------------
def test_hashers(D, hashers, cuda):
    check("vector: hashlib gives the first test nonce exactly 32 leading zero bits", zeros(CH1 + AD1, N32) == 32)
    check("vector: hashlib gives the second test nonce exactly 34 leading zero bits", zeros(CH1 + AD1, N34) == 34)
    print("computing the hashlib reference for 4,194,304 nonces ...", flush=True)
    big_ref = {t: ref(*BIG[:2], t, *BIG[2:], floor=4) for t in (4, 8)}
    check("reference: t=4 over 4,194,304 nonces finds more shares than one GPU pass holds (65,536)",
          len(big_ref[4].split()) - 2 > 65536)

    batch, expect, labels = [], [], []

    def case(label, ch, ad, t, lo, hi, count, line=None):
        batch.append(line if line is not None else req(ch, ad, t, lo, hi, count))
        expect.append(ref(ch, ad, t, lo, hi, count))
        labels.append(label)

    for t in (0, 1, 8, 31, 32, 33, 34, 35, 63, 64):
        case(f"t={t} around the 32-bit test nonce", CH1, AD1, t, N32 - 300, 0, 600)
        case(f"t={t} around the 34-bit test nonce", CH1, AD1, t, N34 - 300, 0, 600)
    for lo in (0xFFFFFFF0, 0xFFFFFFF7, 0xFFFFFFF8):
        for t in (0, 1):
            case(f"2^32 carry from lo={lo:#x}, t={t}", CH1, AD1, t, lo, 7, 40)
    case("wrap at 2^64-1, t=0", CH1, AD1, 0, 0xFFFFFFF0, 0xFFFFFFFF, 40)
    case("wrap at 2^64-1, t=1", CH1, AD1, 1, 0xFFFFFFFA, 0xFFFFFFFF, 23)
    for c in (1, 7, 8, 9, 15, 16, 17):
        case(f"count {c}", CH1, AD1, 0, 5, 9, c)
        case(f"count {c} across a 2^32 carry", CH1, AD1, 1, 0xFFFFFFFC, 9, c)
    case("count 0 = empty answer", CH1, AD1, 0, 5, 9, 0)
    case("more shares than one GPU result buffer (t=0, 140,000 nonces, across the 2^64 wrap)",
         CH1, AD1, 0, 4294900000, 4294967295, 140000)
    up = ("0X" + CH1.hex().upper() + " 0x" + AD1.hex().upper() + " 1 5 9 9").encode()
    case("upper-case hex with 0X/0x is accepted", CH1, AD1, 1, 5, 9, 9, line=up)
    case("tabs between fields are accepted", CH1, AD1, 1, 5, 9, 9, line=V.replace(b" ", b"\t"))
    case("a CRLF line end is accepted", CH1, AD1, 1, 5, 9, 9, line=V + b"\r")
    case("a request padded with spaces to 399 bytes (the longest line) is accepted", CH1, AD1, 1, 5, 9, 9, line=V.ljust(399))
    case("a request padded to 398 bytes plus CR (399 bytes) is accepted", CH1, AD1, 1, 5, 9, 9, line=V.ljust(398) + b"\r")

    ch, ad = CH1.hex(), AD1.hex()
    hostile = [
        ("challenge with a non-hex digit", f"{ch[:-1]}g {ad} 1 5 9 9"),
        ("challenge of 63 digits", f"{ch[:-1]} {ad} 1 5 9 9"),
        ("challenge of 65 digits", f"{ch}0 {ad} 1 5 9 9"),
        ("challenge with a sign", f"+{ch[1:]} {ad} 1 5 9 9"),
        ("address of 39 digits", f"{ch} {ad[:-1]} 1 5 9 9"),
        ("address of 41 digits", f"{ch} {ad}0 1 5 9 9"),
        ("address with a non-hex digit", f"{ch} {ad[:-1]}z 1 5 9 9"),
        ("address 0x only", f"{ch} 0x 1 5 9 9"),
        ("t = 65", f"{ch} {ad} 65 5 9 9"),
        ("t = -1", f"{ch} {ad} -1 5 9 9"),
        ("t = 8.5", f"{ch} {ad} 8.5 5 9 9"),
        ("lo = 2^32", f"{ch} {ad} 1 4294967296 9 9"),
        ("lo = -1", f"{ch} {ad} 1 -1 9 9"),
        ("lo = +5", f"{ch} {ad} 1 +5 9 9"),
        ("lo = 1e3", f"{ch} {ad} 1 1e3 9 9"),
        ("lo = 0x10", f"{ch} {ad} 1 0x10 9 9"),
        ("hi = 2^32", f"{ch} {ad} 1 5 4294967296 9"),
        ("hi = 2^64", f"{ch} {ad} 1 5 18446744073709551616 9"),
        ("count = 2^36 + 1", f"{ch} {ad} 1 5 9 68719476737"),
        ("count = -1", f"{ch} {ad} 1 5 9 -1"),
        ("count of 23 digits", f"{ch} {ad} 1 5 9 99999999999999999999999"),
        ("count with letters after it", f"{ch} {ad} 1 5 9 100abc"),
        ("5 fields", f"{ch} {ad} 1 5 9"),
        ("7 fields", f"{ch} {ad} 1 5 9 9 9"),
        ("empty line", ""),
        ("spaces only", "     "),
    ]
    hostile = [(k, v.encode()) for k, v in hostile] + [
        ("a 5,000-byte line", b"a" * 5000),
        ("a line longer than the buffer that starts like a valid request", V + b" " + b"0" * 5000),
        ("a NUL byte inside a valid request", V[:70] + b"\x00" + V[70:]),
        # valid in every way except the one property under test, so no other check can refuse it first
        ("a NUL byte right after an otherwise valid request", V + b"\x00"),
        ("an otherwise valid request padded with spaces to 400 bytes (one too many)", V.ljust(400)),
        ("an otherwise valid request padded to 399 bytes plus CR (400 bytes)", V.ljust(399) + b"\r"),
        ("an otherwise valid request padded with spaces to 5,000 bytes", V.ljust(5000)),
        ("bytes that are not text", b"\xff\xfe\x00\x01 garbage"),
    ]

    for name, path in hashers:
        print(f"-- {name}", flush=True)
        # three requests to one process: no answer repeats an earlier one
        stale = [(b"\x11" * 32, b"\x22" * 20, 0, 0, 0, 3), (b"\x33" * 32, b"\x22" * 20, 64, 1000, 5, 3),
                 (b"\x33" * 32, b"\x22" * 20, 64, 2000, 5, 3)]
        rc, out, err = ask([path], [req(*x) for x in stale])
        check(f"{name}: three requests in a row, no nonce repeated from an earlier answer",
              rc == 0 and out == [ref(*x) for x in stale])
        for t in (8, 4):
            rc, out, err = ask([path], [req(*BIG[:2], t, *BIG[2:])])
            got = out[0] if out else b""
            check(f"{name}: t={t} over 4,194,304 nonces (hi>0) gives every share the reference finds "
                  f"({len(big_ref[t].split()) - 2}), in order", rc == 0 and len(out) == 1 and got == big_ref[t])
        rc, out, err = ask([path], batch)
        check(f"{name}: one answer per request ({len(batch)})", rc == 0 and len(out) == len(batch))
        for i, label in enumerate(labels):
            check(f"{name}: {label}", i < len(out) and out[i] == expect[i])
        # hostile input: exactly one ERR line, and the same process still answers the next request
        for label, h in hostile:
            rc, out, err = ask([path], [h, V], timeout=15)
            ok = rc == 0 and len(out) == 2 and out[0].startswith(b"ERR ") and out[1] == VE
            check(f"{name}: hostile {label}: one ERR line, then the next request is answered", ok)

    c2p = dict(hashers).get(f"CPU hasher -O2 {platform.machine()}")
    if c2p:
        p = subprocess.run([c2p, "selftest", "a", "b"], capture_output=True, timeout=30)
        check("selftest with the wrong number of arguments: usage on stderr, nothing on stdout, non-zero exit",
              p.returncode != 0 and p.stdout == b"" and b"usage" in p.stderr)
        p = subprocess.run([c2p, "selftest", ch, ad, "1", str(0xFFFFFFFA), str(0xFFFFFFFF), "23"], capture_output=True, timeout=30)
        check("selftest (scalar path) matches the reference across the 2^64 wrap",
              p.returncode == 0 and p.stdout == ref(CH1, AD1, 1, 0xFFFFFFFA, 0xFFFFFFFF, 23) + b"\n")
        p = subprocess.run([c2p, "selftest", ch, ad, "1", "-1", "0", "5"], capture_output=True, timeout=30)
        check("selftest with a bad value: ERR and non-zero exit", p.returncode != 0 and p.stdout.startswith(b"ERR "))

    # CUDA card-turn file (through the shim): taken from GRAO_GPU_TURN_FILE, never through a symlink
    if cuda:
        turn, target, link = os.path.join(D, "turn"), os.path.join(D, "precious"), os.path.join(D, "turn-link")
        with open(target, "w") as f:
            f.write("keep me")
        os.symlink(target, link)
        env = dict(os.environ, GRAO_GPU_COUNT="2", GRAO_GPU_TURN_FILE=link)
        rc, out, err = ask([cuda], [V], env=env)
        check("CUDA: a card-turn file that is a symlink is refused (exit 1, the target untouched)",
              rc == 1 and out == [] and open(target).read() == "keep me")
        env["GRAO_GPU_TURN_FILE"] = turn
        r1 = ask([cuda], [V], env=env)
        r2 = ask([cuda], [V], env=env)
        check("CUDA: two hashers take card 0 then card 1 from the turn file",
              b"card 0" in r1[2] and b"card 1" in r2[2] and r1[1] == [VE] and open(turn).read() == "2")


# ---- with GRAO_PARENT_WATCH=1 each hasher stops by itself when the program that started it is
# killed; without it, it keeps going when handed to another parent (background and nohup use) -----
MIDDLE = r'''
import subprocess, sys, time
p = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
p.stdin.write(sys.stdin.buffer.read())
p.stdin.flush()
print(p.pid, flush=True)
time.sleep(600)
'''


def test_orphans(D, hashers, cuda):
    todo = [(n, p) for n, p in hashers if p != cuda]
    if cuda:
        small = os.path.join(D, "graohash-cuda-on-cpu-small")
        # the stand-in runs a launch on one CPU core, far slower than a card: smaller launches here
        if build_cuda_on_cpu(D, small, ["-DMAXLAUNCH_BITS=20"]):
            todo.append(("CUDA source on the CPU (shim, 2^20-nonce launches)", small))
    if not todo:
        skip("orphan checks", "no hasher was built")
        return
    big = req(CH1, AD1, 64, 0, 0, 1 << 36)    # hours of work for any of them
    watch = dict(os.environ, GRAO_PARENT_WATCH="1")
    for name, path in todo:
        mid = subprocess.Popen([PY, "-I", "-c", MIDDLE, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               start_new_session=True, env=watch)
        mid.stdin.write(big + b"\n")
        mid.stdin.close()
        hp = int(mid.stdout.readline() or 0)
        time.sleep(0.7)
        busy = hp > 0 and alive(hp)
        mid.kill()
        mid.wait()
        ok = gone_within([hp], 3.0) if busy else False
        check(f"{name}, GRAO_PARENT_WATCH=1: in the middle of a long batch, it stops within 3 s of the "
              f"program that started it being killed (was busy: {busy})", busy and ok)
        if hp:
            kill_all([hp])
    standalone(D, todo)


def nonces_for(path, seconds):
    """About how many nonces this hasher searches in `seconds` (start-up time left out)."""
    p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p.stdin.write(req(CH1, AD1, 64, 0, 0, 1 << 20) + b"\n" + req(CH1, AD1, 64, 0, 0, 1 << 22) + b"\n")
    p.stdin.close()
    p.stdout.readline()
    t = time.time()
    p.stdout.readline()
    dt = max(time.time() - t, 1e-3)
    p.wait(60)
    return min(1 << 36, max(1 << 20, int((1 << 22) * seconds / dt)))


def standalone(D, todo):
    # one hasher per source file, each started in the background by a shell that exits after 0.5 s,
    # while the hasher is still busy (about 2 s of work): it must finish and answer correctly
    picked = [(n, p) for n, p in todo if (n.startswith("CPU hasher -O2") or n.startswith("Metal")
                                          or (n.startswith("CUDA") and p.endswith("-small")))]
    env = {k: v for k, v in os.environ.items() if k != "GRAO_PARENT_WATCH"}
    with concurrent.futures.ThreadPoolExecutor(len(picked) or 1) as ex:
        counts = list(ex.map(lambda x: nonces_for(x[1], 2.0), picked))
    jobs = []
    for (name, path), count in zip(picked, counts):
        end = count & M64
        want_out = [f"{end & M32} {end >> 32}".encode(), VE]
        for how, line in (("in the background (&)", '"$H" < "$Q" > "$O" & echo $!; sleep 0.5'),
                          ("under nohup in the background", 'nohup "$H" < "$Q" > "$O" & echo $!; sleep 0.5')):
            k = len(jobs)
            q, o = os.path.join(D, f"standalone-{k}.req"), os.path.join(D, f"standalone-{k}.out")
            with open(q, "wb") as f:
                f.write(req(CH1, AD1, 64, 0, 0, count) + b"\n" + V + b"\n")
            jobs.append((name, path, how, line, q, o, want_out))

    def one(job):
        name, path, how, line, q, o, want_out = job
        # stderr not captured: the hasher keeps it, and waiting for it to close would wait for the hasher
        p = subprocess.run(["/bin/bash", "-c", line], env=dict(env, H=path, Q=q, O=o), stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL, text=True, timeout=30)
        hp = int(p.stdout.strip() or 0)
        orphaned = hp > 0 and alive(hp)        # its shell has gone and it is still at work
        end = time.time() + 120
        while hp and alive(hp) and time.time() < end:
            time.sleep(0.05)
        if hp:
            kill_all([hp])
        got = open(o, "rb").read().split(b"\n")[:-1] if os.path.exists(o) else []
        return name, how, orphaned, got == want_out, len(got)

    with concurrent.futures.ThreadPoolExecutor(len(jobs) or 1) as ex:
        for name, how, orphaned, right, n in ex.map(one, jobs):
            check(f"{name}, no GRAO_PARENT_WATCH, run {how} by a shell that exits while it works: it finishes "
                  f"with the right answers (still at work after the shell exited: {orphaned}; {n} answers)",
                  orphaned and right)


# ---- the patched miner -----------------------------------------------------------------------
STALL = object()      # as a reply body: the headers and the first byte of a body, then nothing more
STALL0 = object()     # as a reply body: the headers, then nothing at all
NOHEAD = object()     # as a reply body: nothing at all, not even the headers
ENDLESS = object()    # as a reply body: a chunked body that never ends (the mock stops at ENDLESS_CAP)
ENDLESS_CAP = 256 << 20
BIG_BYTES = 50 << 20
BIG_REPLY = b'{"erro":"' + b"9" * BIG_BYTES + b'"}'   # a 50 MB reply that is valid JSON


class Mock:
    """A stand-in GRAO server on 127.0.0.1. estado(k) and shares(k, body) give (status, json[, headers]),
    where json may be bytes to send as they are, STALL or ENDLESS; shares may return "hang" to never answer. post_delay(k) = seconds before the k-th upload is
    received (logged); conta_delay = seconds before the balance request is answered; conta() gives the
    balance reply (default: nothing mined yet)."""

    def __init__(self, estado, shares, post_delay=None, conta_delay=0, conta=None):
        self.log, self.lock, self.n_estado, self.n_shares = [], threading.Lock(), 0, 0
        self.release = threading.Event()
        mock = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def stream(self, status, obj):
                # chunked, so the miner cannot know the size in advance
                self.protocol_version, self.close_connection = "HTTP/1.1", True
                try:
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("transfer-encoding", "chunked")
                    self.end_headers()
                    if obj is STALL:
                        self.wfile.write(b"1\r\n{\r\n")
                    elif obj is STALL0:
                        self.wfile.flush()
                    else:
                        piece = b"%x\r\n" % 65536 + b"9" * 65536 + b"\r\n"
                        sent = 0
                        while sent < ENDLESS_CAP and not mock.release.is_set():
                            self.wfile.write(piece)
                            sent += 65536
                    mock.release.wait(60)
                except OSError:
                    pass   # the miner hung up

            def send(self, status, obj, headers=()):
                if obj is NOHEAD:
                    mock.release.wait(60)
                    return
                if obj is STALL or obj is STALL0 or obj is ENDLESS:
                    return self.stream(status, obj)
                b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()   # bytes = the body as is
                try:
                    self.send_response(status)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(b)))
                    for k, v in headers:
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(b)
                except (BrokenPipeError, ConnectionResetError):
                    pass   # the miner gave up on this request

            def do_GET(self):
                with mock.lock:
                    mock.log.append((time.time(), "GET", self.path, None))
                    k = mock.n_estado = mock.n_estado + self.path.startswith("/api/estado")
                if self.path.startswith("/api/estado"):
                    self.send(*estado(k))
                elif self.path.startswith("/api/conta/"):
                    time.sleep(conta_delay)
                    self.send(*(conta() if conta else (200, {"minerado": "0", "ultimos": []})))
                else:
                    self.send(404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                with mock.lock:
                    mock.n_shares += 1
                    k = mock.n_shares
                if post_delay:
                    time.sleep(post_delay(k))
                with mock.lock:
                    mock.log.append((time.time(), "POST", self.path, body))
                r = shares(k, body)
                if isinstance(r, tuple) and r and r[0] == "reset":
                    time.sleep(r[1])   # then the connection is reset (RST), with no reply
                    self.close_connection = True
                    try:
                        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                        self.connection.close()
                    except OSError:
                        pass
                    return
                if r == "hang":
                    mock.release.wait(60)
                    r = (503, {"erro": "down"})
                self.send(*r)

        # a listen queue like a real server's (Node.js: 511), not Python's 5, which resets connections
        # when the miner sends its last uploads together at a stop
        self.srv = type("S", (http.server.ThreadingHTTPServer,), {"request_queue_size": 511})(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def posts(self):
        with self.lock:
            return [x for x in self.log if x[1] == "POST"]

    def estado_times(self):
        with self.lock:
            return [x[0] for x in self.log if x[2].startswith("/api/estado")]

    def times(self, prefix):
        with self.lock:
            return [x[0] for x in self.log if x[2].startswith(prefix)]

    def close(self):
        self.release.set()
        self.srv.shutdown()
        self.srv.server_close()


CHX = "0x" + hashlib.sha256(b"grao mock challenge").hexdigest()


def estado_ok(t=8, secs=6000, minuto=100, dificMin=8):
    # t 8 and dificMin 8: the easiest a GRAO server gives (its own test servers run DIFIC_MIN=8)
    return lambda k: (200, {"minuto": minuto, "desafio": CHX, "t": t, "dificMin": dificMin, "segundosRestantes": secs,
                            "blocos": 0, "proximaRecompensa": "0", "mineradoresAgora": 1})


def shares_ok(k, body):
    return 200, {"aceitos": len(body.get("nonces", [])), "recusados": 0, "mineradores": 1}


def stopped_lines(out):
    return [l for l in out.splitlines() if l.startswith("graominer stopped: ")]


def found_log(path):
    got = {}
    if os.path.exists(path):
        for l in open(path):
            w = l.split()
            if w and w[0] == "found":
                for n in w[2:]:
                    got[n] = float(w[1])
    return got


def asked(path):
    """(t, count) of each request the fake hasher got, from its FAKE_LOG."""
    return [tuple(map(int, l.split()[1:3])) for l in open(path) if l.startswith("ask ")] if os.path.exists(path) else []


def log_pids(path):
    return [int(l.split()[1]) for l in open(path) if l.startswith("pid ")] if os.path.exists(path) else []


def strict_windows(times, per, span):
    """True when no window of `span` seconds holds more than `per` of these times."""
    times = sorted(times)
    return all(times[i + per] - times[i] > span for i in range(len(times) - per))


class Miner:
    def __init__(self, D):
        self.D = D
        self.started = set()
        self.all_fake_logs = []
        fake = open(os.path.join(TESTS, "fake_hasher.py")).read()
        self.FAKE = os.path.join(D, "fake-hasher")
        with open(self.FAKE, "w") as f:
            f.write(f"#!{PY} -I\n" + fake)
        os.chmod(self.FAKE, 0o755)
        self.CLOCK = os.path.join(TESTS, "fast_clock.js")
        self.NODE = shutil.which("node")

    def patch(self, hasher, out):
        p = subprocess.run([PY, "-I", os.path.join(SRC, "make-fast.py"), BUNDLE, out, hasher], capture_output=True, text=True)
        check(f"make-fast.py patches the pinned bundle for {os.path.basename(hasher)}", p.returncode == 0)
        if p.returncode:
            print(p.stdout + p.stderr)
        return out

    def log(self, name):
        path = os.path.join(self.D, f"fake-{name}.log")
        self.all_fake_logs.append(path)
        return path

    def env(self, mock, env_extra=None, clock=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GRAO_", "NODE_", "SERVIDOR", "FAKE_"))}
        env.update(HOME=self.D, GRAO_IDIOMA="en", SERVIDOR=mock.url, GRAO_TRABALHADORES="1", GRAO_DUTY="1", GRAO_LOTE="2048",
                   NODE_OPTIONS=f"--require {self.CLOCK}")
        if clock:
            env.update(GRAO_TEST_CLOCK_X=str(clock))
        for k, v in (env_extra or {}).items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
        return env

    def run(self, fast, mock, env_extra=None, signal_after=None, wait=8.0, clock=None, mode="max",
            sig=signal.SIGINT, to_group=True, watch=None):
        """Starts the patched miner in its own process group. signal_after: send `sig` (to the whole
        group, as Ctrl+C does, or to the miner alone) after that many seconds. watch: a dict that
        gets "lines" [(time, line)] and "rss" [resident memory samples in KiB, every 0.1 s].
        Returns (exit code or None if it had to be killed, output, start time, end time)."""
        env = self.env(mock, env_extra, clock)
        t0 = time.time()
        p = subprocess.Popen([self.NODE, fast, ADDR, mode], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             start_new_session=True)
        self.started.add(p.pid)
        lines = []

        def read():
            for raw in iter(p.stdout.readline, b""):
                lines.append((time.time(), raw))
        th = threading.Thread(target=read, daemon=True)
        th.start()
        rss = []
        if watch is not None:
            def sample():
                while p.poll() is None:
                    r = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout.strip()
                    if r.isdigit():
                        rss.append(int(r))
                    time.sleep(0.1)
            threading.Thread(target=sample, daemon=True).start()
        if signal_after is not None:
            try:
                p.wait(signal_after)
            except subprocess.TimeoutExpired:
                if to_group:
                    os.killpg(p.pid, sig)
                else:
                    os.kill(p.pid, sig)
        try:
            rc = p.wait(wait)
        except subprocess.TimeoutExpired:
            rc = None
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
        t1 = time.time()
        th.join(5)
        out = b"".join(x for _, x in lines).decode(errors="replace")
        if watch is not None:
            watch["lines"] = [(t, x.decode(errors="replace").rstrip("\n")) for t, x in lines]
            watch["rss"] = rss
        return rc, out, t0, t1

    def run_pty(self, fast, mock, env_extra, close_after, wait=40.0):
        """Runs the miner on a terminal of its own (a pty) and closes that terminal after `close_after`
        seconds, as closing the window does. Returns (exit code, or None if it had to be killed;
        output before the close; close time; end time)."""
        env = self.env(mock, env_extra)
        pid, fd = pty.fork()
        if pid == 0:
            try:
                os.execve(self.NODE, [self.NODE, fast, ADDR, "max"], env)
            finally:
                os._exit(127)
        self.started.add(pid)
        out, end = b"", time.time() + close_after
        while time.time() < end:
            if select.select([fd], [], [], max(0.0, end - time.time()))[0]:
                try:
                    d = os.read(fd, 65536)
                except OSError:
                    break
                if not d:
                    break
                out += d
        t_close = time.time()
        os.close(fd)
        rc, end = None, time.time() + wait
        while time.time() < end:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                rc = os.waitstatus_to_exitcode(status)
                break
            time.sleep(0.05)
        if rc is None:
            os.killpg(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        return rc, out.decode(errors="replace"), t_close, time.time()

    def cleanup(self):
        for pid in self.started:
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for path in self.all_fake_logs:
            kill_all(log_pids(path))


def test_miner(D):
    m = Miner(D)
    FAST = m.patch(m.FAKE, os.path.join(D, "fast-fake.cjs"))
    gone = os.path.join(D, "hasher-that-goes-away")
    shutil.copy(m.FAKE, gone)
    FAST_GONE = m.patch(gone, os.path.join(D, "fast-gone.cjs"))
    os.unlink(gone)
    p = subprocess.run([PY, "-I", os.path.join(SRC, "make-fast.py"), BUNDLE, os.path.join(D, "x.cjs"), os.path.join(D, "no-such")],
                       capture_output=True, text=True)
    check("make-fast.py refuses a hasher path that is not an executable file", p.returncode != 0)
    p = subprocess.run([PY, "-I", os.path.join(SRC, "make-fast.py"), m.FAKE, os.path.join(D, "y.cjs"), m.FAKE], capture_output=True, text=True)
    check("make-fast.py refuses a bundle that is not the pinned one", p.returncode != 0 and not os.path.exists(os.path.join(D, "y.cjs")))
    if want("build"):
        build_guards(m, D, FAST)
        cleanup_guards(m, D, FAST)
    m.REAL = None
    if CC and (not ONLY or "miner-stop" in ONLY):
        real = os.path.join(D, "graohash-for-miner")
        if build("graohash.c for the miner checks", [CC, "-O2", "-o", real, os.path.join(SRC, "graohash.c")]):
            m.REAL = m.patch(real, os.path.join(D, "fast-real.cjs"))
    try:
        if want("miner-fail"):
            miner_fail(m, FAST, FAST_GONE)
        if want("miner-stop"):
            miner_stop(m, FAST)
        if want("miner-env"):
            miner_env(m, FAST)
        if want("uploads"):
            uploads(m, FAST)
        if want("server"):
            hostile_server(m, FAST)
    finally:
        m.cleanup()


def build_guards(m, D, FAST):
    # make-fast.py refuses to write a miner when the bundle, an anchor or the result is not what it
    # expects, and then removes an older output file it made, so a stale miner cannot be run by
    # mistake. The anchor and result checks are reached through a copy of make-fast.py in the
    # temporary folder whose pinned sha256 is that of the changed bundle; the real file is never changed.
    official = open(BUNDLE, "rb").read()
    stale = open(FAST, "rb").read()   # a miner make-fast.py wrote, standing for an older one
    real = open(os.path.join(SRC, "make-fast.py"), encoding="utf-8").read()
    out = os.path.join(D, "guard-out.cjs")

    def attempt(label, bundle, why, repin=True):
        bpath, spath = os.path.join(D, "guard-bundle.cjs"), os.path.join(D, "guard-make-fast.py")
        with open(bpath, "wb") as f:
            f.write(bundle)
        script = real.replace(OFFICIAL_SHA, hashlib.sha256(bundle).hexdigest()) if repin else real
        with open(spath, "w", encoding="utf-8") as f:
            f.write(script)
        with open(out, "wb") as f:
            f.write(stale)
        p = subprocess.run([PY, "-I", spath, bpath, out, m.FAKE], capture_output=True, text=True)
        check(f"make-fast.py, {label}: exit non-zero with the reason, and no output file (the older one removed)",
              p.returncode != 0 and why in p.stderr and "removed the older" in p.stderr and not os.path.lexists(out))

    attempt("a bundle with the wrong sha256", official + b"\n// changed\n", "is not the official miner version", repin=False)
    attempt("an edit's anchor missing", official.replace(b'w.on("message", aoMensagem);', b'w.on("message", aoMensagem );'),
            "expected exactly one match, found 0")
    attempt("an edit's anchor there twice", official + b'\n// w.on("message", aoMensagem);\n', "expected exactly one match, found 2")
    attempt("the upload function's anchor missing", official.replace(b"  async function enviarPendentes(minuto) {\n", b"  async function enviar(minuto) {\n"),
            "the official upload function was not found exactly once")
    attempt("an extra fetch( in the output", official + b"\n// fetch(\n", "expected exactly one fetch")
    attempt("another way of making requests in the output", official + b'\n// require("node:https")\n', "another way of making requests")
    attempt("an extra state-request timer in the output", official + b"\n// setTimeout(novoMinuto, 1);\n", "expected 4 state-request timers")
    # a name the native code declares at the top level, declared again by the bundle, would silently
    # replace (or be replaced by) the official one: the 2026-12-11 bundle added its own dificuldadeValida
    for name in (b"dificuldadeNativaValida", b"textoSeguro", b"buscarRede"):
        attempt(f"the bundle declaring {name.decode()}, a top-level name of the native code",
                official + b"\nvar " + name + b" = (x) => true;\n", "already uses the name " + name.decode())
    attempt("the bundle declaring a top-level function named like the native code",
            official + b"\nfunction lerEstado(e) {\n  return e;\n}\n", "already uses the name lerEstado")
    attempt("the official thousands-separator regex left in the output", official + b"\n// (?=(\\d{3})+(?!\\d))\n",
            "thousands-separator regex is still there")
    # the output path is the bundle itself: the build fails, and the bundle is never removed
    own = os.path.join(D, "guard-own.cjs")
    with open(own, "wb") as f:
        f.write(official + b"\n// changed\n")
    p = subprocess.run([PY, "-I", os.path.join(SRC, "make-fast.py"), own, own, m.FAKE], capture_output=True, text=True)
    check("make-fast.py with the output path set to the (wrong) bundle itself: refused, and the bundle is left alone",
          p.returncode != 0 and os.path.exists(own) and open(own, "rb").read() == official + b"\n// changed\n")


# The first line of every miner make-fast.py writes (written out here, not read from make-fast.py,
# so a change on either side is caught).
FAST_MARKER = b"// graominer-fast: patched by make-fast.py from the official graominer.cjs; rebuild, do not edit"


def cleanup_guards(m, D, FAST):
    # A failed build removes the file at the output path only when make-fast.py made it (a regular
    # file starting with its marker line, not the official bundle). Arguments in the wrong order, an
    # output path that leads to the bundle or the hasher, a link, or a file of the user's own are
    # never removed. Each case runs in a folder of its own with copies; the real files are never used.
    official = open(BUNDLE, "rb").read()
    fake = open(m.FAKE, "rb").read()
    stale = open(FAST, "rb").read()
    tool = os.path.join(SRC, "make-fast.py")
    n = [0]

    def folder():
        n[0] += 1
        d = os.path.join(D, f"cleanup-{n[0]}")
        os.mkdir(d)
        for name, data, mode in (("graominer.cjs", official, 0o644), ("graohash", fake, 0o755),
                                 ("old-fast.cjs", stale, 0o644), ("wrong.cjs", b"// not the official miner\n", 0o644)):
            with open(os.path.join(d, name), "wb") as f:
                f.write(data)
            os.chmod(os.path.join(d, name), mode)
        return d

    def make_fast(d, *args, script=tool):
        return subprocess.run([PY, "-I", script, *args], capture_output=True, text=True, cwd=d)

    def same(d, name, data):
        path = os.path.join(d, name)
        return os.path.isfile(path) and not os.path.islink(path) and open(path, "rb").read() == data

    check("make-fast.py: a built miner starts with the marker line",
          stale.split(b"\n", 1)[0] == FAST_MARKER and stale.count(FAST_MARKER) == 1)

    d = folder()
    p = make_fast(d, "old-fast.cjs", "graominer.cjs", "graohash")
    check("make-fast.py with the bundle and output swapped (output = the bundle): fails, the bundle is kept byte for byte, "
          "with a left-in-place line", p.returncode != 0 and same(d, "graominer.cjs", official)
          and same(d, "old-fast.cjs", stale) and "was left in place" in p.stderr and "removed the older" not in p.stderr)

    d = folder()
    p = make_fast(d, "graominer.cjs", "graohash", "graominer-fast.cjs")
    check("make-fast.py with the output and hasher swapped (output = the hasher): fails, the hasher is kept byte for byte "
          "and executable", p.returncode != 0 and same(d, "graohash", fake) and os.access(os.path.join(d, "graohash"), os.X_OK)
          and "was left in place" in p.stderr)

    d = folder()
    os.mkdir(os.path.join(d, "d"))
    p = make_fast(d, "wrong.cjs", "d/../graominer.cjs", "graohash")
    check("make-fast.py with a wrong source and the output d/../graominer.cjs: fails, the bundle is kept byte for byte",
          p.returncode != 0 and same(d, "graominer.cjs", official) and "is not the official miner version" in p.stderr)

    d = folder()
    p = make_fast(d, "graominer.cj", "graominer.cjs", "graohash")
    check("make-fast.py with a mistyped source name and the output = the bundle: fails, the bundle is kept byte for byte",
          p.returncode != 0 and same(d, "graominer.cjs", official) and "cannot read" in p.stderr)

    d = folder()
    os.mkdir(os.path.join(d, "d"))
    p = make_fast(d, "graominer.cjs", "d/../graominer.cjs", "graohash")
    check("make-fast.py with the right source and the output d/../graominer.cjs (the bundle): refused before any work, "
          "the bundle is kept byte for byte", p.returncode != 0 and same(d, "graominer.cjs", official) and "is the official bundle" in p.stderr)

    d = folder()
    p = make_fast(d, "graominer.cjs", "graohash", "graohash")
    check("make-fast.py with the right source and the output = the hasher: refused before any work, the hasher kept",
          p.returncode != 0 and same(d, "graohash", fake) and "is the hasher" in p.stderr)

    d = folder()
    os.symlink("graominer.cjs", os.path.join(d, "link.cjs"))
    p = make_fast(d, "graominer.cjs", "link.cjs", "graohash")
    check("make-fast.py with the output a link to the bundle: refused, the link and the bundle both kept",
          p.returncode != 0 and os.readlink(os.path.join(d, "link.cjs")) == "graominer.cjs" and same(d, "graominer.cjs", official))

    d = folder()
    os.symlink("graominer.cjs", os.path.join(d, "link.cjs"))
    p = make_fast(d, "wrong.cjs", "link.cjs", "graohash")
    check("make-fast.py with a wrong source and the output a link to the bundle: fails, the link and the bundle both kept",
          p.returncode != 0 and os.path.islink(os.path.join(d, "link.cjs")) and same(d, "graominer.cjs", official)
          and "was left in place" in p.stderr)

    d = folder()
    os.mkdir(os.path.join(d, "copy"))
    with open(os.path.join(d, "copy", "graominer.cjs"), "wb") as f:
        f.write(official)
    os.symlink("copy/graominer.cjs", os.path.join(d, "link.cjs"))
    p = make_fast(d, "graominer.cjs", "link.cjs", "graohash")
    check("make-fast.py with the output a link to another copy of the bundle: refused, nothing written through the link",
          p.returncode != 0 and os.path.islink(os.path.join(d, "link.cjs")) and same(os.path.join(d, "copy"), "graominer.cjs", official)
          and same(d, "graominer.cjs", official))

    d = folder()
    os.symlink("old-fast.cjs", os.path.join(d, "link.cjs"))
    p = make_fast(d, "wrong.cjs", "link.cjs", "graohash")
    check("make-fast.py with a wrong source and the output a link to an older miner: fails, the link and its target kept",
          p.returncode != 0 and os.path.islink(os.path.join(d, "link.cjs")) and same(d, "old-fast.cjs", stale))

    d = folder()
    os.link(os.path.join(d, "graominer.cjs"), os.path.join(d, "hard.cjs"))
    p = make_fast(d, "graominer.cjs", "hard.cjs", "graohash")
    check("make-fast.py with the output a hard link to the bundle: refused, the bundle is kept byte for byte",
          p.returncode != 0 and same(d, "graominer.cjs", official) and same(d, "hard.cjs", official))

    d = folder()
    with open(os.path.join(d, "second.cjs"), "wb") as f:
        f.write(official)
    p = make_fast(d, "graominer.cjs", "second.cjs", "graohash")
    check("make-fast.py with the output an existing copy of the official bundle: refused, the copy is kept byte for byte",
          p.returncode != 0 and same(d, "second.cjs", official) and "holds a copy of the official bundle" in p.stderr)

    d = folder()
    p = make_fast(d, "wrong.cjs", "old-fast.cjs", "graohash")
    check("make-fast.py, a failed build with an older miner it made at the output path: that file is removed",
          p.returncode != 0 and not os.path.lexists(os.path.join(d, "old-fast.cjs")) and "removed the older" in p.stderr)

    d = folder()
    with open(os.path.join(d, "notes.txt"), "wb") as f:
        f.write(b"my own notes\n")
    p = make_fast(d, "wrong.cjs", "notes.txt", "graohash")
    check("make-fast.py, a failed build with an unmarked file of the user's at the output path: kept, with one "
          "left-in-place line", p.returncode != 0 and same(d, "notes.txt", b"my own notes\n")
          and p.stderr.count("was left in place") == 1 and "removed the older" not in p.stderr)

    d = folder()
    with open(os.path.join(d, "late.cjs"), "wb") as f:
        f.write(b"x" + stale)   # the marker, but not on the first line
    p = make_fast(d, "wrong.cjs", "late.cjs", "graohash")
    check("make-fast.py, a failed build with a file whose marker is not on its first line: kept",
          p.returncode != 0 and same(d, "late.cjs", b"x" + stale) and "was left in place" in p.stderr)

    # a bundle that starts with "#!": the "#!" line stays first, the marker goes on line 2, node still
    # parses the result, and a later failed build still recognises and removes it
    d = folder()
    bang = b"#!/usr/bin/env node\n" + official
    with open(os.path.join(d, "bang.cjs"), "wb") as f:
        f.write(bang)
    script = os.path.join(d, "bang-make-fast.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(open(tool, encoding="utf-8").read().replace(OFFICIAL_SHA, hashlib.sha256(bang).hexdigest()))
    p = make_fast(d, "bang.cjs", "bang-fast.cjs", "graohash", script=script)
    lines = open(os.path.join(d, "bang-fast.cjs"), "rb").read().split(b"\n", 2) if p.returncode == 0 else [b"", b""]
    parsed = subprocess.run([m.NODE, "--check", os.path.join(d, "bang-fast.cjs")], capture_output=True) if p.returncode == 0 else None
    check("make-fast.py with a bundle starting with #!: the #! line first, the marker on line 2, and node parses it",
          p.returncode == 0 and lines[0] == b"#!/usr/bin/env node" and lines[1] == FAST_MARKER
          and parsed is not None and parsed.returncode == 0)
    p = make_fast(d, "wrong.cjs", "bang-fast.cjs", "graohash", script=script)
    check("make-fast.py, a failed build with that #! miner at the output path: it is removed",
          p.returncode != 0 and not os.path.lexists(os.path.join(d, "bang-fast.cjs")) and "removed the older" in p.stderr)


def miner_fail(m, FAST, FAST_GONE):
    # a failing or misbehaving hasher stops the WHOLE miner, after sending what it already found
    cases = [
        ("exits with code 3 after one answer", "exit", FAST, "the hasher exited with code 3"),
        ("is killed by a signal", "kill", FAST, "the hasher was killed by signal SIGKILL"),
        ("answers ERR", "err", FAST, "the hasher refused the request"),
        ("answers nonsense", "garbage", FAST, "not understood"),
        ("reports the wrong end of the range", "wrongend", FAST, "wrong end of the range"),
        ("reports nonces out of order", "unordered", FAST, "nonces out of order"),
        ("reports the same nonce twice", "dup", FAST, "the same nonce twice"),
        ("reports a nonce just past the end of its range", "outside", FAST, "a nonce outside the range"),
        ("cannot be started (deleted after patching)", "honest", FAST_GONE, "could not run the hasher"),
    ]
    for label, mode, fast, reason in cases:
        mock = Mock(estado_ok(), shares_ok)
        log = m.log(mode)
        rc, out, t0, t1 = m.run(fast, mock, {"FAKE_MODE": mode, "FAKE_LOG": log})
        s = stopped_lines(out)
        check(f"miner, hasher {label}: whole miner exits non-zero within 8 s with one clear message",
              rc is not None and rc != 0 and len(s) == 1 and reason in s[0])
        if mode == "exit":
            posted = [n for x in mock.posts() for n in x[3]["nonces"]]
            check("miner, hasher exits: the shares it found before failing are uploaded before the miner exits",
                  sorted(posted) == sorted(found_log(log)) and len(posted) >= 1)
        mock.close()

    mock = Mock(estado_ok(t=40), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "badshare"})
    s = stopped_lines(out)
    check("miner, hasher reports a share that misses the difficulty: stopped, nothing uploaded",
          rc is not None and rc != 0 and len(s) == 1 and "does not meet the difficulty" in s[0] and mock.posts() == [])
    mock.close()

    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "hang"}, wait=10, clock=300)
    s = stopped_lines(out)
    check("miner, hasher stops answering: the stall watchdog stops the miner with one message",
          rc is not None and rc != 0 and len(s) == 1 and "gave no answer" in s[0])
    mock.close()

    # GRAO_LOTE=2^30: the watchdog allows 10 min + 2 s per million nonces (about 46 min); a batch
    # taking 12 miner-minutes is slow, not stuck
    mock = Mock(estado_ok(t=20), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "slow", "FAKE_DELAY": "2.4", "GRAO_LOTE": str(1 << 30)},
                            signal_after=4.0, wait=8, clock=300)
    check("miner, GRAO_LOTE=2^30 and a batch that takes 12 minutes: not taken for a stall (the watchdog grows with the batch)",
          rc == 0 and stopped_lines(out) == [] and "gave no answer" not in out)
    mock.close()

    # Once a hasher has answered, its deadline follows its own speed: 60 s plus 10 times its slowest
    # batch so far (scaled to the batch's size), never more than the fixed one. At clock 60 one real
    # second is one miner-minute, so the fixed deadline (10 min) is 10 s here and the floor 1 s.
    mock = Mock(estado_ok(), shares_ok)
    log, w = m.log("fasthang"), {}
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "slow", "FAKE_DELAYS": "0.05,0.05,0.05,3600", "FAKE_LOG": log},
                            wait=8, clock=60, watch=w)
    s = stopped_lines(out)
    when = [(t - t0) * 60 for t, l in w["lines"] if l.startswith("graominer stopped:")]
    check(f"miner, a fast hasher that answers 3 batches and then hangs: stopped with one message well inside "
          f"the fixed 10 min ({when[0] if when else -1:.0f} miner-s after start, 4 batches asked)",
          rc is not None and rc != 0 and len(s) == 1 and "gave no answer" in s[0] and len(asked(log)) == 4
          and len(when) == 1 and when[0] < 300)
    mock.close()

    # a hasher that slows down 6-fold (batches of 18 s, then of 2 min) is slow, not stuck
    mock = Mock(estado_ok(), shares_ok)
    log = m.log("slowdown")
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "slow", "FAKE_DELAYS": "0.3,0.3,0.3,2.0", "FAKE_LOG": log},
                            signal_after=8.0, wait=8, clock=60)
    check(f"miner, a hasher whose batches go from 18 s to 2 min each: not taken for a stall "
          f"({len(asked(log))} batches asked)",
          rc == 0 and stopped_lines(out) == [] and "gave no answer" not in out and len(asked(log)) >= 6)
    mock.close()

    # the first batch (speed unknown, start-up included) keeps the fixed deadline: 5 min is not a stall
    mock = Mock(estado_ok(), shares_ok)
    log = m.log("slowfirst")
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "slow", "FAKE_DELAYS": "5", "FAKE_LOG": log},
                            signal_after=7.0, wait=8, clock=60)
    check(f"miner, a hasher whose first batch takes 5 min: not taken for a stall ({len(asked(log))} batches asked)",
          rc == 0 and stopped_lines(out) == [] and "gave no answer" not in out and len(asked(log)) >= 2)
    mock.close()
    adaptive_deadline(m, FAST)

    mock = Mock(estado_ok(t=20), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "slow", "FAKE_DELAY": "0.05", "GRAO_LOTE": str(1 << 36)},
                            signal_after=1.5, wait=8)
    check("miner, GRAO_LOTE=2^36: the start-up note says the long wait is for the first batch only",
          "a hasher that hangs on its first batch is noticed only after 38.3 hours" in out
          and "later batches" in out)
    mock.close()

    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "GRAO_TEST_WORKER_THROW_MS": "1500"})
    s = stopped_lines(out)
    check("miner, an uncaught error in a worker thread: the whole miner exits non-zero with one message",
          rc is not None and rc != 0 and len(s) == 1 and "a worker thread failed" in s[0])
    mock.close()

    log = m.log("forkexit")
    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "forkexit", "FAKE_LOG": log})
    pids = log_pids(log)
    check("miner, a hasher that started another process and then exits: the miner stops, and that "
          f"other process (same process group) is gone within 1 s ({len(pids)} processes)",
          rc is not None and rc != 0 and len(pids) == 2 and gone_within(pids, 1.0))
    mock.close()

    # the failure stop waits for the server at most 5 s
    mock = Mock(estado_ok(), lambda k, b: "hang")
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "exit"}, wait=12)
    check(f"miner, hasher fails while the server never answers an upload: exits non-zero within 8 s "
          f"({t1 - t0:.1f} s)", rc is not None and rc != 0 and t1 - t0 < 8 and len(mock.posts()) >= 1)
    mock.close()


def adaptive_deadline(m, FAST):
    # The parts of the deadline after the first batch, each one shown to matter: the 1 min floor, the
    # SLOWEST speed seen (not the fastest), and the batch's own size (not GRAO_LOTE) both in the
    # deadline and in the speed. Python's start-up lands in the first batch's time (up to ~0.1 real s),
    # so where it could blur the result the clock runs slower than 60.
    def go(label, env, clock, **kw):
        mock = Mock(kw.pop("estado", estado_ok()), shares_ok)
        log = m.log(label)
        rc, out, t0, t1 = m.run(FAST, mock, dict(env, FAKE_MODE="slow", FAKE_LOG=log), clock=clock, **kw)
        mock.close()
        return rc, out, asked(log)

    # floor: at clock 20 (floor 3 real s) 3 quick batches, then 2 real s ones (40 miner-s, 25 times
    # slower): 10 times the slowest seen alone (at most ~1.2 real s) is too short; with the floor it is not
    rc, out, a = go("floor", {"FAKE_DELAYS": "0,0,0,2"}, 20, signal_after=5.0, wait=8)
    check(f"miner, 3 quick batches then 25 times slower ones (40 s each): not taken for a stall, the 1 min "
          f"floor covers it ({len(a)} batches asked)",
          rc == 0 and stopped_lines(out) == [] and "gave no answer" not in out and len(a) >= 5)

    # slowest, not fastest: at clock 30 one 2 min batch, 3 quick ones, then 2 min again
    rc, out, a = go("slowest", {"FAKE_DELAYS": "4,0,0,0,4"}, 30, signal_after=9.5, wait=8)
    check(f"miner, a 2 min batch, 3 quick ones, then 2 min again: not taken for a stall (the slowest speed "
          f"seen counts, {len(a)} batches asked)",
          rc == 0 and stopped_lines(out) == [] and "gave no answer" not in out and len(a) >= 6)

    # batch size, not GRAO_LOTE: GRAO_LOTE=2^30 at difficulty 8 asks for 2^24 at a time (64 times less)
    big = {"GRAO_LOTE": str(1 << 30)}
    w = {}
    mock = Mock(estado_ok(), shares_ok)
    log = m.log("smallhang")
    rc, out, t0, t1 = m.run(FAST, mock, dict(big, FAKE_MODE="slow", FAKE_DELAYS="0.05,0.05,0.05,3600", FAKE_LOG=log),
                            wait=8, clock=60, watch=w)
    mock.close()
    s = stopped_lines(out)
    when = [(t - t0) * 60 for t, l in w["lines"] if l.startswith("graominer stopped:")]
    check(f"miner, GRAO_LOTE=2^30 at difficulty 8 (batches of 2^24), 3 quick batches then a hang: stopped at the "
          f"deadline for a 2^24 batch ({when[0] if when else -1:.0f} miner-s after start; sizes {sorted({c for _, c in asked(log)})})",
          rc is not None and rc != 0 and len(s) == 1 and "gave no answer" in s[0] and len(when) == 1 and when[0] < 300
          and {c for _, c in asked(log)} == {1 << 24})
    rc, out, a = go("smallslow", dict(big, FAKE_DELAYS="2"), 60, signal_after=5.0, wait=8)
    check(f"miner, GRAO_LOTE=2^30 at difficulty 8, every 2^24 batch taking 2 min: not taken for a stall "
          f"({len(a)} batches asked)",
          rc == 0 and stopped_lines(out) == [] and "gave no answer" not in out and len(a) >= 3)

    # the batch grows: 2^24 at difficulty 8, then the next minute at difficulty 14 asks for 2^30, at the
    # same speed (2 real s, 2 miner-min, for 2^30): its deadline grows with it
    def estado(k):
        if k == 1:
            return estado_ok(t=8, secs=20, minuto=100)(k)
        return estado_ok(t=14, minuto=101)(k)
    rc, out, a = go("grows", dict(big, FAKE_DELAYS="0", FAKE_NS=str(2 / (1 << 30))), 60, signal_after=6.0, wait=8,
                    estado=estado)
    sizes = [c for _, c in a]
    check(f"miner, batches growing 64-fold at a steady speed (2^24, then 2^30 taking 2 min): not taken for a stall "
          f"({sizes.count(1 << 24)} small, {sizes.count(1 << 30)} big asked)",
          rc == 0 and stopped_lines(out) == [] and "gave no answer" not in out
          and sizes.count(1 << 24) >= 2 and sizes.count(1 << 30) >= 2)


def miner_stop(m, FAST):
    # Ctrl+C (SIGINT to the whole process group) is a normal stop, and no hasher outlives the miner
    log = m.log("stubborn")
    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "stubborn", "FAKE_LOG": log, "FAKE_DELAY": "0.05"}, signal_after=2.5)
    pids = log_pids(log)
    check("miner, Ctrl+C: a normal stop (exit 0, no failure message)", rc == 0 and stopped_lines(out) == [])
    check("miner, Ctrl+C with a hasher that ignores SIGTERM and has started a second process: both are gone "
          f"within 1 s of the miner exiting ({len(pids)} processes)", len(pids) == 2 and gone_within(pids, 1.0))
    mock.close()

    log = m.log("forkterm")
    # the balance reply at stop is slow, so the miner learns its hasher has gone before it exits
    mock = Mock(estado_ok(), shares_ok, conta_delay=1.5)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "forkterm", "FAKE_LOG": log, "FAKE_DELAY": "0.05"}, signal_after=2.5)
    pids = log_pids(log)
    check("miner, Ctrl+C with a hasher that dies on SIGTERM but leaves behind a process that ignores it: "
          f"that process is gone within 1 s of the miner exiting ({len(pids)} processes)",
          rc == 0 and len(pids) == 2 and gone_within(pids, 1.0))
    mock.close()

    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05"}, signal_after=2.5)
    check("miner, Ctrl+C with a well-behaved hasher: a normal stop, the last shares sent",
          rc == 0 and stopped_lines(out) == [] and mock.posts() != [])
    mock.close()

    for sig, label in ((signal.SIGHUP, "SIGHUP (terminal closed)"), (signal.SIGTERM, "SIGTERM")):
        log = m.log(f"sig{int(sig)}")
        mock = Mock(estado_ok(), shares_ok)
        rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_LOG": log, "FAKE_DELAY": "0.05"},
                                signal_after=2.5, sig=sig, to_group=False)
        pids = log_pids(log)
        check(f"miner, {label} to the miner: a normal stop (exit 0, last shares sent, hasher gone)",
              rc == 0 and stopped_lines(out) == [] and "stopping and sending the last shares" in out
              and mock.posts() != [] and len(pids) == 1 and gone_within(pids, 1.0))
        mock.close()

    # a hasher that ignores SIGTERM is killed by its worker 2 s after it was asked to stop, while the
    # miner is still busy (here: a balance reply that takes 4 s), not only when the miner exits
    log = m.log("grace")
    mock = Mock(estado_ok(), shares_ok, conta_delay=4.0)
    gone_at = []

    def watch():
        end, pids = time.time() + 25, []
        while time.time() < end and len(pids) < 2:
            pids = log_pids(log)
            time.sleep(0.05)
        while time.time() < end and any(alive(x) for x in pids):
            time.sleep(0.02)
        gone_at.append(time.time() if len(pids) == 2 and not any(alive(x) for x in pids) else None)
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "stubborn", "FAKE_LOG": log, "FAKE_DELAY": "0.05"}, signal_after=2.5, wait=12)
    th.join(30)
    g = gone_at[0] if gone_at else None
    check("miner, stopping with a hasher that ignores SIGTERM: its worker kills it about 2 s after asking, "
          f"while the miner is still running ({(g - t0 - 2.5) if g else -1:.1f} s after Ctrl+C, "
          f"{(t1 - g) if g else -1:.1f} s before the miner exited)",
          rc == 0 and g is not None and 1.5 <= g - t0 - 2.5 <= 3.5 and t1 - g >= 1.0)
    mock.close()

    # the terminal window is closed: on a real terminal the next write fails (EIO); the stop must
    # still send the last shares, exit 0 and leave no hasher behind
    log = m.log("pty")
    mock = Mock(estado_ok(), shares_ok)
    rc, out, tc, te = m.run_pty(FAST, mock, {"FAKE_MODE": "honest", "FAKE_LOG": log, "FAKE_DELAY": "0.05"}, close_after=2.5)
    pids = log_pids(log)
    after = [x for x in mock.posts() if x[0] >= tc]
    check(f"miner on a terminal that is then closed: a normal stop - exit 0 ({rc}), the last shares uploaded after "
          f"the close ({sum(len(x[3]['nonces']) for x in after)} shares), hasher gone",
          "mining for" in out and rc == 0 and after != [] and len(pids) == 1 and gone_within(pids, 1.0))
    mock.close()

    # output piped to a reader that exits (EPIPE): mining goes on, and Ctrl+C still stops normally
    log = m.log("epipe")
    mock = Mock(estado_ok(), shares_ok)
    head = subprocess.Popen(["head", "-n", "1"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    p = subprocess.Popen([m.NODE, FAST, ADDR, "max"], env=m.env(mock, {"FAKE_MODE": "honest", "FAKE_LOG": log, "FAKE_DELAY": "0.05"}),
                         stdout=head.stdin, stderr=subprocess.STDOUT, start_new_session=True)
    m.started.add(p.pid)
    head.stdin.close()
    head.wait(10)
    time.sleep(2.0)
    running = p.poll() is None
    t_sig = time.time()
    os.kill(p.pid, signal.SIGINT)
    try:
        rc = p.wait(15)
    except subprocess.TimeoutExpired:
        rc = None
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    pids = log_pids(log)
    after = [x for x in mock.posts() if x[0] >= t_sig]
    check(f"miner with its output piped to a reader that has exited: still mining, then Ctrl+C is a normal stop - "
          f"exit 0 ({rc}), the last shares uploaded, hasher gone",
          running and rc == 0 and after != [] and len(pids) == 1 and gone_within(pids, 1.0))
    mock.close()

    # the miner killed outright (SIGKILL, no clean-up possible): make-fast starts the hasher with
    # GRAO_PARENT_WATCH=1, so the real hasher stops by itself in the middle of its batch
    if not m.REAL:
        skip("miner killed outright with the real CPU hasher", "no C compiler")
    else:
        mock = Mock(estado_ok(t=40), shares_ok)
        p = subprocess.Popen([m.NODE, m.REAL, ADDR, "max"], env=m.env(mock, {"GRAO_LOTE": str(1 << 34)}),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        m.started.add(p.pid)
        hp, end = 0, time.time() + 10
        while not hp and time.time() < end:
            ps = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout.split("\n")
            kids = [int(w[0]) for w in (l.split() for l in ps) if len(w) == 2 and w[1] == str(p.pid)]
            hp = kids[0] if kids else 0
            time.sleep(0.1)
        time.sleep(0.5)
        busy = hp > 0 and alive(hp)
        p.kill()
        p.wait()
        ok = busy and gone_within([hp], 3.0)
        if hp:
            kill_all([hp])
        check(f"miner killed outright (SIGKILL) in the middle of a long batch: the real hasher stops by itself "
              f"within 3 s (was busy: {busy})", ok)
        mock.close()

    # the worker stops its hasher (SIGTERM) as soon as the miner starts stopping, not only at exit
    log = m.log("termlog")
    mock = Mock(estado_ok(), shares_ok, conta_delay=2.0)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "termlog", "FAKE_LOG": log, "FAKE_DELAY": "0.05"}, signal_after=2.0)
    term = [float(l.split()[1]) for l in open(log) if l.startswith("sigterm ")] if os.path.exists(log) else []
    check("miner, stopping: the hasher gets SIGTERM when its worker stops, well before the miner exits "
          f"({(t1 - term[0]) if term else -1:.1f} s before)", rc == 0 and len(term) == 1 and t1 - term[0] >= 1.5)
    mock.close()

    # a normal stop waits for the server at most 30 s (here 1.5 s, the clock running 20 times faster):
    # uploads never answered, and the balance request at the end never answered either
    mock = Mock(estado_ok(), lambda k, b: "hang", conta=lambda: (200, NOHEAD))
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.02", "GRAO_LOTE": "8192"},
                            signal_after=2.0, wait=8, clock=20)
    unconf = re.findall(r"^\d+ share\(s\) in \d+ upload\(s\) sent but not confirmed", out, re.M)
    check(f"miner, Ctrl+C while the server never answers: exits within the 30 s limit "
          f"({(t1 - t0 - 2.0) * 20:.0f} miner-seconds after Ctrl+C), says why, and says once what was sent "
          f"but not confirmed ({len(unconf)})",
          rc == 0 and (t1 - t0 - 2.0) * 20 < 45 and "the server did not answer in time" in out and len(unconf) == 1)
    mock.close()

    # Ctrl+C when the upload limit is used up: the stop does not wait for a free place
    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.02", "GRAO_LOTE": "8192",
                                         "GRAO_UPLOADS_PER_MIN": "1"}, signal_after=2.0, wait=8, clock=20)
    after = [x for x in mock.posts() if x[0] > t0 + 2.0]
    check(f"miner, Ctrl+C with the upload limit used up: no upload waits for a free place ({len(after)} did), "
          "the unsent shares are reported, normal exit",
          rc == 0 and len(mock.posts()) == 1 and after == [] and re.search(r"^\d+ share\(s\) not sent at stop", out, re.M)
          and "did not answer in time" not in out)
    mock.close()


def miner_env(m, FAST):
    # GRAO_* settings are validated before anything starts
    bad_env = [("GRAO_LOTE", "abc"), ("GRAO_LOTE", "0"), ("GRAO_LOTE", "-5"), ("GRAO_LOTE", "1e3"),
               ("GRAO_LOTE", "68719476737"), ("GRAO_LOTE", " 5"), ("GRAO_UPLOADS_PER_MIN", "0"),
               ("GRAO_UPLOADS_PER_MIN", "101"), ("GRAO_UPLOADS_PER_MIN", "ten"), ("GRAO_TRABALHADORES", "abc"),
               ("GRAO_TRABALHADORES", "257"), ("GRAO_DUTY", "2"), ("GRAO_DUTY", "0.01"),
               # numbers JavaScript reads but the setting does not allow
               ("GRAO_DUTY", "1e-1"), ("GRAO_DUTY", " 0.5"), ("GRAO_DUTY", "0x1")]
    def refused(var_val):
        var, val = var_val
        mock = Mock(estado_ok(), shares_ok)
        rc, out, t0, t1 = m.run(FAST, mock, {var: val}, wait=4)
        lines = [l for l in out.splitlines() if l.startswith("graominer: ")]
        mock.close()
        return (f"miner, {var}={val!r}: refused with one message and exit 2, before any request",
                rc == 2 and len(lines) == 1 and var in lines[0] and mock.log == [])
    with concurrent.futures.ThreadPoolExecutor(6) as ex:   # independent runs, side by side
        for name, ok in ex.map(refused, bad_env):
            check(name, ok)
    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"GRAO_UPLOADS_PER_MIN": "100", "FAKE_DELAY": "0.05"}, signal_after=1.5)
    check("miner, GRAO_UPLOADS_PER_MIN=100 (the highest allowed): accepted", rc == 0 and "graominer: " not in out)
    mock.close()
    # GRAO_DUTY alone takes effect, with the official worker count for the mode
    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"GRAO_TRABALHADORES": None, "GRAO_DUTY": "0.3", "FAKE_DELAY": "0.05"},
                            signal_after=1.5, mode="light")
    check("miner, GRAO_DUTY=0.3 without GRAO_TRABALHADORES: used (light mode, 1 worker at 30%)",
          rc == 0 and "light mode: 1 core(s) at 30%" in out)
    mock.close()


def uploads(m, FAST):
    X = 20   # the miner's clock runs 20 times faster: one miner minute = 3 s here
    fake_env = {"FAKE_MODE": "honest", "FAKE_DELAY": "0.02", "GRAO_LOTE": "8192"}

    # strict limit: the first upload reaches the server late (10 miner-seconds of network delay);
    # still no 60 s window at the server holds more than the limit
    mock = Mock(estado_ok(), shares_ok, post_delay=lambda k: 0.5 if k == 1 else 0)
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, GRAO_UPLOADS_PER_MIN="3"), signal_after=10, clock=X)
    ts = [x[0] for x in mock.posts()]
    check(f"uploads: GRAO_UPLOADS_PER_MIN=3 with a slow first upload - no 60 s window at the server holds more "
          f"than 3 uploads ({len(ts)} uploads)", len(ts) >= 6 and strict_windows(ts, 3, 60 / X))
    check("uploads: each upload carries at most 64 shares", all(len(x[3]["nonces"]) <= 64 for x in mock.posts()))
    mock.close()

    mock = Mock(estado_ok(), lambda k, b: (429, {"erro": "too many requests, wait a minute"}) if k == 1 else shares_ok(k, b))
    rc, out, t0, t1 = m.run(FAST, mock, fake_env, signal_after=6, clock=X)
    ts = sorted(x[0] for x in mock.posts())
    check(f"uploads: after a 429 the next upload waits at least a miner minute ({len(ts)} uploads)",
          len(ts) >= 2 and ts[1] - ts[0] >= 60 / X * 0.98)
    check("uploads: the pause after a 429 is reported on one line",
          any(l.startswith("the server asked to slow down") for l in out.splitlines()))
    mock.close()

    X40 = 40
    mock = Mock(estado_ok(), lambda k, b: (429, {"erro": "slow down"}, [("Retry-After", "150")]) if k == 1 else shares_ok(k, b))
    rc, out, t0, t1 = m.run(FAST, mock, fake_env, signal_after=6, clock=X40)
    ts = sorted(x[0] for x in mock.posts())
    check(f"uploads: a 429 with Retry-After: 150 - no upload for 150 miner-seconds "
          f"({(ts[1] - ts[0]) * X40 if len(ts) > 1 else -1:.0f})", len(ts) >= 2 and ts[1] - ts[0] >= 150 / X40 * 0.98)
    mock.close()

    # a place taken for shares that turn out stale is given back: limit 1 a minute, and each 15 s
    # batch of shares queues behind the one before it, so later ones go stale while they wait
    mock = Mock(estado_ok(t=8), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, GRAO_UPLOADS_PER_MIN="1"), signal_after=12, clock=X40)
    n = len([x for x in mock.posts() if x[0] <= t0 + 12])
    check(f"uploads: GRAO_UPLOADS_PER_MIN=1 with uploads waiting so long their shares go stale - uploads keep "
          f"coming about once a minute ({n} in 8 miner-minutes)", n >= 6 and any(l.startswith("dropped ") for l in out.splitlines()))
    mock.close()

    log = m.log("outage")
    T_UP = [None]
    mock = Mock(lambda k: estado_ok(secs=30)(k) if k == 1 else (503, {"erro": "down"}),
                lambda k, b: shares_ok(k, b) if time.time() >= T_UP[0] else (503, {"erro": "down"}))
    T_UP[0] = time.time() + 5
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, FAKE_LOG=log), signal_after=12, clock=X)
    found = found_log(log)
    posts = mock.posts()
    et = mock.estado_times()
    minute_dead = et[0] + (30 + 120) / X if et else 0
    late = [x for x in posts if x[0] > minute_dead + 0.5]
    old = [n for x in posts for n in x[3]["nonces"] if n in found and x[0] - found[n] > 120 / X + 0.5]
    dropped = sum(int(g.group(1)) for g in re.finditer(r"^dropped (\d+) stale share", out, re.M))
    check(f"uploads, server outage: no share more than 2 miner-minutes old is uploaded ({len(old)} were)", posts != [] and old == [])
    check(f"uploads, server outage: nothing is uploaded for a minute that ended more than 2 miner-minutes ago ({len(late)} were)",
          late == [])
    check(f"uploads, server outage: the dropped stale shares are counted on screen ({dropped})", dropped > 0)
    mock.close()

    # the age rule on its own: the minute stays open, uploads fail for 3 miner-minutes, then work
    log = m.log("age")
    T_UP2 = [None]
    mock = Mock(estado_ok(), lambda k, b: shares_ok(k, b) if time.time() >= T_UP2[0] else (503, {"erro": "down"}))
    T_UP2[0] = time.time() + 180 / X
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, FAKE_LOG=log), signal_after=12, clock=X)
    found = found_log(log)
    posts = mock.posts()
    after = [x for x in posts if x[0] >= T_UP2[0]]
    old = [n for x in posts for n in x[3]["nonces"] if n in found and x[0] - found[n] > 120 / X + 0.5]
    check(f"uploads, 3-minute upload outage: uploads resume afterwards ({len(after)}) but no share more than "
          f"2 miner-minutes old is sent ({len(old)} were)", after != [] and old == [])
    mock.close()

    mock = Mock(estado_ok(), lambda k, b: (400, {"erro": "minuto encerrado"}))
    rc, out, t0, t1 = m.run(FAST, mock, fake_env, signal_after=5, clock=X)
    check(f"uploads: once the server calls a minute closed, the rest of it is dropped, not uploaded ({len(mock.posts())} uploads)",
          len(mock.posts()) == 1 and "shares for minute 100 arrived late" in out.splitlines()
          and any(l.startswith("dropped ") for l in out.splitlines()))
    mock.close()

    # these runs do not depend on each other: run them side by side to save time
    jobs = [lambda: upload_timeout(m, FAST, fake_env), lambda: slow_replies(m, FAST, fake_env)]   # the long ones first
    jobs += [lambda: reset_after(m, FAST, fake_env, 40, True), lambda: reset_after(m, FAST, fake_env, 5, False),
             lambda: stop_counts(m, FAST, fake_env), lambda: always_misunderstood(m, FAST, fake_env, X)]
    jobs += [lambda s=s: reply_shape(m, FAST, fake_env, X, *s) for s in REPLY_SHAPES]
    jobs += [lambda: slot_from_end(m, FAST, fake_env), lambda: share_cap(m, FAST), lambda: t_travado_adopted(m, FAST, fake_env, X)]
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
        results = list(ex.map(lambda f: f(), jobs))
    for name, ok in results:
        check(name, ok)


# a reply of HTTP 200 whose body is not a usable answer: a failed upload, retried, never a crash and
# never NaN or undefined in the counts
REPLY_SHAPES = [
    ("null", b"null"), ("a number", b"5"), ("a string", b'"ok"'), ("a list", b"[]"), ("an empty object", b"{}"),
    ("text that is not JSON", b"<html>busy</html>"),
    ("counts written as text", {"aceitos": "3", "recusados": "0", "mineradores": 1}),
    ("no recusados", {"aceitos": 3, "mineradores": 1}),
    ("a fractional count", {"aceitos": 1.5, "recusados": 0, "mineradores": 1}),
    ("a negative count", {"aceitos": -1, "recusados": 0, "mineradores": 1}),
    ("mineradores written as text", {"aceitos": 1, "recusados": 0, "mineradores": "many"}),
    ("more accepted than were sent", {"aceitos": 100000, "recusados": 0, "mineradores": 1}),
    ("more rejected than were sent", {"aceitos": 0, "recusados": 100000, "mineradores": 1}),
    ("accepted and rejected adding up to more than were sent", lambda b: {"aceitos": len(b["nonces"]), "recusados": 1, "mineradores": 1}),
    # tTravado, the difficulty the server holds this address to: only a value a server can give is
    # understood (a whole number from the minimum the state reply gave, here 8, to 48)
    ("tTravado 0", lambda b: dict(shares_ok(0, b)[1], tTravado=0)),
    ("tTravado -1", lambda b: dict(shares_ok(0, b)[1], tTravado=-1)),
    ("tTravado 7, below the minimum of 8", lambda b: dict(shares_ok(0, b)[1], tTravado=7)),
    ("tTravado 10, below the minimum of 12", lambda b: dict(shares_ok(0, b)[1], tTravado=10), dict(t=12, dificMin=12)),
    ("tTravado 49, above 48", lambda b: dict(shares_ok(0, b)[1], tTravado=49)),
    ("a fractional tTravado", lambda b: dict(shares_ok(0, b)[1], tTravado=8.5)),
    ("tTravado written as text", lambda b: dict(shares_ok(0, b)[1], tTravado="12")),
]


def reply_shape(m, FAST, fake_env, X, label, body, state=None):
    # body: the first upload's reply, or a function of the upload that gives it; state: the state
    # reply's t and dificMin (default 8 and 8). The hasher must only ever be asked at the state's t.
    first, answered, lock = [], {}, threading.Lock()
    st = state or {}

    def shares(k, b):
        with lock:
            if k == 1:
                first.extend(b["nonces"])
                return 200, body(b) if callable(body) else body
            answered[k] = len(b["nonces"])
        return shares_ok(k, b)
    log = m.log("shape-" + re.sub(r"\W+", "-", label))
    mock = Mock(estado_ok(**st), shares)
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, FAKE_LOG=log), signal_after=3, clock=X)
    retried = first != [] and len(mock.posts()) >= 2 and set(first) <= {n for x in mock.posts()[1:] for n in x[3]["nonces"]}
    shown = re.findall(r"shares accepted (\S+)", out)
    warned = [l for l in out.splitlines() if l.startswith("warning: share upload failed, will retry: the server's reply was not understood")]
    ts = sorted({t for t, _ in asked(log)})
    mock.close()
    ok = (rc == 0 and retried and len(warned) == 1 and shown != [] and shown[-1] == str(sum(answered.values()))
          and not re.search(r"NaN|undefined|TypeError", out) and ts == [st.get("t", 8)])
    return (f"uploads: a 200 reply with {label}: one warning for the one failed upload, the shares retried, counts stay right, "
            f"the hasher asked only at the state's difficulty (exit {rc}, {len(warned)} warning(s), accepted shown "
            f"{shown[-1] if shown else None} of {sum(answered.values())}, asked at t={ts})", ok)


def slot_from_end(m, FAST, fake_env):
    # limit 1 a minute and a first upload that takes 10 s: the next may start only 61 s after the
    # first ENDED (61 s, not 60, and from its end, not its start)
    X10 = 10
    mock = Mock(estado_ok(), shares_ok, post_delay=lambda k: 10 / X10 if k == 1 else 0)
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, GRAO_UPLOADS_PER_MIN="1"), signal_after=10, clock=X10)
    ts = sorted(x[0] for x in mock.posts())   # each logged when it is answered
    gaps = [round((b - a) * X10, 1) for a, b in zip(ts, ts[1:])]
    mock.close()
    return (f"uploads: GRAO_UPLOADS_PER_MIN=1 and a first upload that takes 10 s - each upload starts at least 61 s "
            f"after the one before it ended (miner-seconds between answers: {gaps})",
            rc == 0 and len(ts) >= 2 and all(g >= 60.5 for g in gaps))


def upload_timeout(m, FAST, fake_env):
    # an upload that never gets an answer: after 30 s the miner goes on without it, and as the server
    # may have its shares they are never sent again; it is dropped at 120 s, and its place in the limit
    # is held 61 s from then, so with a limit of 1 a minute the next upload starts 181 s after it
    X = 40
    mock = Mock(estado_ok(), lambda k, b: "hang" if k == 1 else shares_ok(k, b))
    w = {}
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, GRAO_UPLOADS_PER_MIN="1"), signal_after=6, clock=X, watch=w)
    posts = sorted(mock.posts(), key=lambda x: x[0])   # each logged when it arrives
    gap = (posts[1][0] - posts[0][0]) * X if len(posts) > 1 else -1
    first = set(posts[0][3]["nonces"]) if posts else set()
    again = [n for x in posts[1:] for n in x[3]["nonces"] if n in first]
    soft = [t for t, l in w["lines"] if l.startswith("warning: share upload: no answer in 30 s; its ")]
    hard = [t for t, l in w["lines"] if l.startswith("warning: share upload: no answer in 120 s; its ")]
    at = lambda ts: round((ts[0] - posts[0][0]) * X) if ts and posts else None
    mock.close()
    return (f"uploads: an upload with no answer - the miner goes on without it at 30 s ({at(soft)}), drops it at "
            f"120 s ({at(hard)}), never sends its shares again ({len(again)} were), and holds its place 61 s more "
            f"({gap:.1f} miner-seconds to the next upload)",
            rc == 0 and 180.5 <= gap <= 200 and again == [] and len(soft) == 1 and len(hard) == 1
            and 28 <= at(soft) <= 34 and 118 <= at(hard) <= 124)


def slow_replies(m, FAST, fake_env):
    # uploads the server takes in at once but answers only 22, 35 and 45 s later (the rest at once):
    # no share is ever sent twice, and each late answer is still counted, so the accepted count shown
    # at the stop is the server's own. (Before, an answer after 30 s was given up on and its shares
    # sent again: the server refused them all as duplicates, and they were counted as neither.)
    X = 10
    delays, seen, lock, tally = {1: 22, 2: 35, 3: 45}, set(), threading.Lock(), {"acc": 0, "dup": 0}

    def shares(k, b):
        with lock:
            a = sum(1 for n in b["nonces"] if n not in seen)
            seen.update(b["nonces"])
            tally["acc"] += a
            tally["dup"] += len(b["nonces"]) - a
        time.sleep(delays.get(k, 0) / X)
        return 200, {"aceitos": a, "recusados": len(b["nonces"]) - a, "mineradores": 1, "tTravado": 8}
    mock = Mock(estado_ok(), shares)
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, GRAO_LOTE="2048"), signal_after=10, clock=X)
    shown = re.findall(r"shares accepted (\d+)( \(rejected \d+\))?", out)
    mock.close()
    ok = (rc == 0 and len(mock.posts()) >= 5 and tally["dup"] == 0 and shown != [] and shown[-1][0] == str(tally["acc"])
          and not shown[-1][1])
    return (f"uploads: answers that come 22, 35 and 45 s late - no share sent twice ({tally['dup']} duplicates in "
            f"{len(mock.posts())} uploads), the late answers counted (shown {shown[-1] if shown else None}, the server "
            f"accepted {tally['acc']}), exit {rc}", ok)


def reset_after(m, FAST, fake_env, secs, taken):
    # the first upload: the connection is reset `secs` miner-seconds after it was sent, with no reply.
    # taken: the server had taken its shares first. After the 30 s point its shares are never sent
    # again (the server may have them: a second copy is refused as a duplicate), and that is said;
    # before it, a reset is retried as in the official miner, and the shares then get through.
    X = 10
    first, lock = [], threading.Lock()

    def shares(k, b):
        if k == 1:
            with lock:
                first.extend(b["nonces"])
            return ("reset", secs / X)
        return shares_ok(k, b)
    mock = Mock(estado_ok(), shares)
    rc, out, t0, t1 = m.run(FAST, mock, fake_env, signal_after=max(3, secs / X + 2), clock=X)
    again = [n for x in mock.posts()[1:] for n in x[3]["nonces"] if n in set(first)]
    said = [l for l in out.splitlines() if l.startswith("warning: share upload: failed after 30 s")]
    mock.close()
    if secs > 30:
        ok = first != [] and again == [] and len(said) == 1
        what = f"never sent again ({len(again)} of {len(first)} were), said once ({len(said)})"
    else:
        ok = first != [] and set(first) <= set(again) and said == []
        what = f"sent again ({len(set(again))} of {len(first)})"
    return (f"uploads: a connection reset {secs} s after an upload{' the server had taken' if taken else ''}: its shares {what}, exit {rc}",
            rc == 0 and ok)


def stop_counts(m, FAST, fake_env):
    # every upload answered 35 s after it is sent, and Ctrl+C: the stop waits (within its limit) for the
    # answers still to come and counts them, and what is still unanswered is said on its own line, so
    # the accepted count shown plus the unconfirmed count is what the server accepted. No line says
    # shares were "not sent" when the limit and the server allowed every upload.
    X = 10
    total, lock = [0], threading.Lock()

    def shares(k, b):
        with lock:
            total[0] += len(b["nonces"])
        time.sleep(35 / X)
        return shares_ok(k, b)
    mock = Mock(estado_ok(), shares)
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, GRAO_LOTE="2048"), signal_after=8, wait=10, clock=X)
    shown = re.findall(r"shares accepted (\d+)", out)
    unconf = re.findall(r"^(\d+) share\(s\) in (\d+) upload\(s\) sent but not confirmed", out, re.M)
    notsent = [l for l in out.splitlines() if "not sent at stop" in l]
    mock.close()
    s_ = int(shown[-1]) if shown else -1
    u_ = sum(int(a) for a, _ in unconf)
    return (f"uploads: Ctrl+C while answers take 35 s - accepted shown {s_} plus {u_} said to be unconfirmed, the server "
            f"accepted {total[0]}; 'not sent at stop' lines: {len(notsent)}; exit {rc}",
            rc == 0 and s_ > 0 and s_ + u_ == total[0] and len(unconf) <= 1 and notsent == [])


def always_misunderstood(m, FAST, fake_env, X):
    # a server whose every reply carries an impossible tTravado (it may well take the shares): each
    # share is sent at most twice (once more after the first reply that was not understood), then
    # dropped with a warning that says so, and never counted as accepted
    counts, lock = {}, threading.Lock()

    def shares(k, b):
        with lock:
            for n in b["nonces"]:
                counts[n] = counts.get(n, 0) + 1
        return 200, dict(shares_ok(k, b)[1], tTravado=0)
    mock = Mock(estado_ok(), shares)
    rc, out, t0, t1 = m.run(FAST, mock, fake_env, signal_after=3, clock=X)
    said = [l for l in out.splitlines() if "the server's reply was not understood again" in l]
    shown = re.findall(r"shares accepted (\d+)", out)
    mock.close()
    most = max(counts.values()) if counts else 0
    return (f"uploads: every reply not understood - each share sent at most {most} time(s) (limit 2; {len(counts)} shares, "
            f"{sum(counts.values())} sent), {len(said)} 'not understood again' warning(s), accepted shown {shown[-1] if shown else None}, exit {rc}",
            rc == 0 and counts != {} and most <= 2 and said != [] and shown != [] and shown[-1] == "0")


def share_cap(m, FAST):
    # far more shares than the server takes from one address in a minute (5000): at most 5000 are kept
    # and sent for that minute, and that is said once
    X = 20
    mock = Mock(estado_ok(), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "GRAO_LOTE": "65536", "GRAO_UPLOADS_PER_MIN": "100"},
                            signal_after=8, clock=X)
    sent = [n for x in mock.posts() for n in x[3]["nonces"] if x[3]["minuto"] == 100]
    said = [l for l in out.splitlines() if l.startswith("minute 100: 5000 shares found, the most the server takes")]
    mock.close()
    return (f"uploads: more than 5000 shares in one minute - {len(sent)} sent for it ({len(set(sent))} different), "
            f"at most 5000, said once ({len(said)}), exit {rc}",
            rc == 0 and 4000 <= len(set(sent)) == len(sent) <= 5000 and len(said) == 1)


def t_travado_adopted(m, FAST, fake_env, X):
    # an honest tTravado (the server holds this address to t=12, the state said 8): taken up at once,
    # the hasher asked at 12 from then on, no warning
    log = m.log("ttravado")
    mock = Mock(estado_ok(), lambda k, b: (200, dict(shares_ok(k, b)[1], tTravado=12)))
    rc, out, t0, t1 = m.run(FAST, mock, dict(fake_env, FAKE_LOG=log), signal_after=3, clock=X)
    ts = [t for t, _ in asked(log)]
    mock.close()
    return (f"uploads: an honest tTravado of 12 after a state difficulty of 8: the hasher asked at 8, then at 12 "
            f"({sorted(set(ts))}), no warning, exit {rc}",
            rc == 0 and ts and ts[0] == 8 and ts[-1] == 12 and "warning" not in out and mock.posts() != [])


# ---- a hostile or broken server --------------------------------------------------------------------
# escape codes, a C1 control, bidi overrides and isolates, invisible marks and a line separator
ESC_TEXT = ("bad \x1b]0;TITLE\x07 \x1b[2J\x1b[31mRED\x1b[0m \r\n \u009b31m ‮evil‬ ⁦iso⁩ "
            "‎‏؜​﻿  end x" + "\u0301" * 12)   # and a run of 12 combining marks
# what must never reach the terminal from the server: C0 controls (a newline is the miner's own),
# DEL, C1, bidi and other invisible format characters, line and paragraph separators
UNSAFE = re.compile("[\x00-\x09\x0b-\x1f\x7f-\x9f­؜​-‏ -‮⁠-⁩﻿]")


_GONE = object()   # estado_body(field=_GONE): the reply leaves that field out


def estado_body(**kw):
    b = {"minuto": 100, "desafio": CHX, "t": 8, "dificMin": 8, "segundosRestantes": 6000, "blocos": 0,
         "proximaRecompensa": "0", "mineradoresAgora": 1}
    for k, v in kw.items():
        if v is _GONE:
            b.pop(k, None)
        else:
            b[k] = v
    return b


def most_in_a_second(times):
    """The largest number of these times inside any 1 s window."""
    times, best, j = sorted(times), 0, 0
    for i in range(len(times)):
        while times[i] - times[j] > 1.0:
            j += 1
        best = max(best, i - j + 1)
    return best


def bad_state(m, FAST, label, body):
    # the first three state replies are of the wrong shape, then the server recovers: no crash, a
    # warning, the state asked for again 5 s later (never in a burst), nothing searched for
    # with what the bad replies said, then mining as normal (the hasher asked only at the good t, 8)
    X = 10
    log = m.log("state-" + re.sub(r"\W+", "-", label))
    mock = Mock(lambda k: (200, body) if k <= 3 else (200, estado_body(segundosRestantes=30)), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "FAKE_LOG": log}, signal_after=4, clock=X)
    et = sorted(mock.estado_times())
    # one warning for each bad reply, not one on every status update while it waits
    gaps = [round((b - a) * X, 1) for a, b in zip(et[:4], et[1:4])]
    warned = [l for l in out.splitlines() if l.startswith("warning: the server's state reply was not understood")]
    ts = sorted({t for t, _ in asked(log)})
    mock.close()
    ok = (rc == 0 and len(warned) == 3 and len(gaps) == 3 and all(g >= 4.5 for g in gaps) and mock.posts() != []
          and not re.search(r"TypeError|undefined|NaN", out) and ts == [8])
    return (f"server, a state reply that is {label}: no crash (exit {rc}), {len(warned)} warning(s), asked again "
            f"5 s later each time (miner-seconds between: {gaps}), mining once it recovers ({len(mock.posts())} uploads, "
            f"hasher asked at t={ts})", ok)


BAD_STATES = [
    ("null", b"null"), ("a string", b'"busy"'), ("a list", b"[]"),
    ("missing its minute", {"desafio": CHX, "t": 8, "dificMin": 8, "segundosRestantes": 30}),
    ("a minute written as text that is not digits", estado_body(minuto="1e2")),
    ("a fractional minute", estado_body(minuto=100.5)),
    ("a challenge that is not 64 hex digits", estado_body(desafio="0x" + ESC_TEXT)),
    ("a challenge that is a number", estado_body(desafio=5)),
    # difficulty values no GRAO server gives (t: 8 to 48 and never below the reply's dificMin;
    # dificMin: 8 to 48, and always there)
    ("a difficulty t of 0 (every hash a share)", estado_body(t=0)),
    ("a negative difficulty t", estado_body(t=-1)),
    ("a difficulty t of 4 with a minimum of 4 (below 8)", estado_body(t=4, dificMin=4)),
    ("a difficulty t of 12 below its own minimum of 16", estado_body(t=12, dificMin=16)),
    ("a difficulty t of 49 (above 48)", estado_body(t=49)),
    ("a difficulty t of 64", estado_body(t=64)),
    ("a fractional difficulty t", estado_body(t=16.5)),
    ("a difficulty t written as text", estado_body(t="16")),
    ("a minimum difficulty of null", estado_body(dificMin=None)),
    ("a minimum difficulty of 0", estado_body(dificMin=0)),
    ("a minimum difficulty of 1000", estado_body(dificMin=1000)),
    ("no minimum difficulty", estado_body(dificMin=_GONE)),
]


def good_difficulty(m, FAST, label, body, want):
    # every difficulty a GRAO server can give is used as it is: no warning, and the hasher is asked at
    # that t (want: the set of t it may be asked at)
    X = 10
    log = m.log("good-" + re.sub(r"\W+", "-", label))
    mock = Mock(lambda k: (200, body), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "FAKE_LOG": log}, signal_after=2.5, clock=X)
    ts = sorted({t for t, _ in asked(log)})
    mock.close()
    return (f"server, {label}: used - no warning, the hasher asked at t={ts}, exit {rc}",
            rc == 0 and "warning" not in out and ts != [] and set(ts) <= want)


GOOD_DIFFICULTIES = [
    ("a server run with DIFIC_MIN=8 (as the project's test servers): minimum 8, t 8", estado_body(t=8, dificMin=8), {8}),
    ("the real server's default for a new address: minimum 16, t 16", estado_body(t=16, dificMin=16), {16}),
    ("the highest t a server gives: 48", estado_body(t=48, dificMin=16), {48}),
    ("a server run with DIFIC_MIN=48: minimum 48, t 48", estado_body(t=48, dificMin=48), {48}),
    ("no t (an older server): the miner picks it as the official one does, from the minimum 16 up",
     estado_body(t=_GONE, dificMin=16), set(range(16, 41))),
    ("t null: as with no t", estado_body(t=None, dificMin=16), set(range(16, 41))),
]


def batch_size(m, FAST, t, want):
    # GRAO_LOTE=2^30: the hasher is never asked for a batch expected to hold more than 65536 shares
    # (2^(t+16) nonces), so at t=8 it is asked for 2^24 at a time; at t=20 the whole 2^30
    X = 10
    log = m.log(f"batch-{t}")
    mock = Mock(estado_ok(t=t), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "slow", "FAKE_DELAY": "0.05", "FAKE_LOG": log, "GRAO_LOTE": str(1 << 30)},
                            signal_after=2, clock=X)
    sizes = sorted({c for _, c in asked(log)})
    mock.close()
    return (f"server, GRAO_LOTE=2^30 at difficulty {t}: the hasher asked for batches of {sizes} (expected [{want}]), exit {rc}",
            rc == 0 and sizes == [want] and stopped_lines(out) == [])


def bad_seconds(m, FAST, label, value):
    # a seconds-left that is negative, huge, text or missing: the official miner sets its next state
    # request from it with no check, and Node.js fires such a timer at once, again and again
    # (with a published grace of 10 s: a negative value taken as it is would make the open minute look
    # ended long ago, and its shares be dropped as stale)
    log = m.log(f"secs-{label}")
    body = estado_body(segundosRestantes=value, regras={"toleranciaS": 10})
    mock = Mock(lambda k: (200, body), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "FAKE_LOG": log}, signal_after=10)
    before = lambda ts: [x for x in ts if x < t0 + 10]
    worst = {p: most_in_a_second(before(mock.times(p))) for p in ("/api/estado", "/api/conta", "/api/shares")}
    n_estado = len(before(mock.times("/api/estado")))
    late = [n for n, t in found_log(log).items() if t > t0 + 8]
    mock.close()
    dropped = re.findall(r"^dropped \d+ stale share", out, re.M)
    ok = rc == 0 and max(worst.values()) <= 2 and late != [] and mock.posts() != [] and dropped == []
    return (f"server, seconds-left {label}: at most 2 requests a second to any endpoint over 10 s (most in a second: "
            f"{worst}, {n_estado} state requests), still mining at the end ({len(late)} shares in the last 2 s), "
            f"no share of the open minute dropped as stale ({len(dropped)} drops), exit {rc}", ok)


BAD_SECONDS = [("-30", -30), ("1e308", 1e308), ('"x"', "x"), ("null", None), ("missing", _GONE)]


def redirected(m, FAST, what, code):
    # a 307 or 308 to another server: nothing at all may reach that server (it would get the address
    # and the shares); the miner says so once and goes on
    X = 20
    other = Mock(lambda k: (200, estado_body()), shares_ok)
    to = lambda path: (code, b"", [("Location", other.url + path)])
    if what == "shares":
        mock = Mock(lambda k: (200, estado_body()), lambda k, b: to("/api/shares"))
    else:
        mock = Mock(lambda k: to("/api/estado?conta=" + ADDR), shares_ok, conta=lambda: to("/api/conta/" + ADDR))
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "GRAO_TEST_GC_MS": "200"},
                            signal_after=3, clock=X)
    said = [l for l in out.splitlines() if l.startswith("graominer: the server answered") and "redirect" in l]
    asked = len(mock.posts()) if what == "shares" else len(mock.times("/api/estado")) + len(mock.times("/api/conta"))
    got = len(other.log)
    mock.close()
    other.close()
    want_said = 1 if what == "shares" else 2
    ok = rc == 0 and got == 0 and asked >= 2 and len(said) == want_said
    return (f"server, HTTP {code} on {'the share upload' if what == 'shares' else 'the state and balance requests'}: "
            f"the second server gets nothing ({got} requests), {asked} redirected requests refused, "
            f"{len(said)} message line(s), exit {rc}", ok)


def escapes(m, FAST):
    # terminal escape codes and invisible characters in every field the server sends: none reach the
    # output, while the lines that carry those fields are still printed
    X = 20
    est = estado_body(blocos=ESC_TEXT, proximaRecompensa=ESC_TEXT, mineradoresAgora=ESC_TEXT)

    def shares(k, b):
        if k == 1:
            return 500, {"erro": ESC_TEXT}
        if k == 2:
            return 200, {"aceitos": len(b["nonces"]), "recusados": 0, "mineradores": ESC_TEXT, "erro": ESC_TEXT}
        return shares_ok(k, b)
    conta = lambda: (200, {"minerado": "0", "ultimos": [{"bloco": ESC_TEXT, "ganho": "0", "mineradores": ESC_TEXT}]})
    mock = Mock(lambda k: (200, est), shares, conta=conta)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05"}, signal_after=3, clock=X)
    mock.close()
    bad = sorted({f"U+{ord(c):04X}" for c in UNSAFE.findall(out)})
    shown = "share upload failed, will retry: bad ?]0;TITLE?" in out and re.search(r"last block \?: \+.* \(\? mining\)", out)   # the official prints these only as whole numbers
    marks = longest_mark_run(out)
    return (f"server, escape codes and invisible characters in the state, upload and balance replies: none reach the "
            f"output ({', '.join(bad) or 'none'}), at most 2 combining marks in a row ({marks}), the error and balance "
            f"lines still shown, exit {rc}",
            rc == 0 and not bad and marks <= 2 and bool(shown))


def longest_mark_run(s):
    run = best = 0
    for c in s:
        run = run + 1 if unicodedata.category(c).startswith("M") else 0
        best = max(best, run)
    return best


def clock_jump(m, FAST):
    # the system clock jumps an hour ahead while mining: the share-age rule and the upload limit use a
    # clock that does not jump, so shares found before the jump are still uploaded, not dropped. The
    # balance line still shows the server's numbers as numbers.
    log = m.log("clockjump")
    conta = lambda: (200, {"minerado": "0", "ultimos": [{"bloco": 12345, "ganho": "0", "mineradores": 7}]})
    mock = Mock(lambda k: (200, estado_body()), shares_ok, conta=conta)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "FAKE_LOG": log,
                                         "GRAO_TEST_DATE_JUMP": "2500:3600000"}, signal_after=4)
    early = {n for n, t in found_log(log).items() if t < t0 + 2.5}
    posted = {n for x in mock.posts() for n in x[3]["nonces"]}
    mock.close()
    return (f"server, the system clock jumps an hour ahead: the {len(early)} shares found before the jump are uploaded "
            f"({len(early & posted)}), none dropped, numbers in the balance line shown as numbers, exit {rc}",
            rc == 0 and early != set() and early <= posted and not re.search(r"^dropped ", out, re.M)
            and "last block 12345: +0 (7 mining)" in out)


# ---- replies too big or too slow, and honest replies the miner must not refuse ---------------------
def minute_change_then(conta_reply):
    """A state reply that changes the minute once (so the miner asks for the balance 15 s later, while
    mining), and a balance reply from conta_reply(k) for the k-th balance request."""
    n, lock = [0], threading.Lock()

    def conta():
        with lock:
            n[0] += 1
            k = n[0]
        return conta_reply(k)
    estado = lambda k: (200, estado_body(segundosRestantes=2)) if k == 1 else (200, estado_body(minuto=101, segundosRestantes=5))
    return estado, conta


def long_amounts(m, FAST, label, minerado, ganho, refused):
    # amounts of many digits in the balance reply: the official formatter's time grows with the square
    # of the length, so a 1,000,000-digit amount froze the whole miner, Ctrl+C included
    X = 20
    log = m.log(f"amounts-{len(minerado)}")
    estado, conta = minute_change_then(lambda k: (200, {"minerado": minerado, "ultimos": [{"bloco": 7, "ganho": ganho, "mineradores": 3}]}))
    mock = Mock(estado, shares_ok, conta=conta)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "FAKE_LOG": log}, signal_after=4, wait=5, clock=X)
    tc = [t for t in mock.times("/api/conta") if t < t0 + 4]
    after = [x for x in mock.posts() if tc and tc[0] + 0.3 < x[0] < t0 + 4]
    pids = log_pids(log)
    gone = len(pids) == 1 and gone_within(pids, 1.0)
    mock.close()
    if refused:
        said = ("graominer: the server's reply to /api/conta was larger than 64 KiB" in out
                and "warning: could not check the balance right now" in out)
    else:
        said = "| mined ? GRAO | last block 7: +0.1 (3 mining)" in out
    return (f"server, {label}: mining goes on after the balance request ({len(after)} uploads), Ctrl+C exits 0 within 5 s "
            f"({rc}, {t1 - t0 - 4:.1f} s), no hasher left, {'refused' if refused else 'shown as ?'}",
            rc == 0 and bool(tc) and after != [] and t1 - t0 - 4 < 5 and gone and bool(said))


RSS_LIMIT_MB = 160   # the miner alone stays far below this; reading a 50 MB reply whole goes far above


def oversized(m, FAST, where, kind):
    # a 50 MB reply (Content-Length given) or an endless chunked one, on each endpoint: refused unread,
    # memory stays bounded, mining goes on
    X = 10
    body = ENDLESS if kind == "endless" else BIG_REPLY
    if where == "estado":
        mock = Mock(lambda k: (200, body) if k <= 2 else (200, estado_body()), shares_ok)
    elif where == "conta":
        estado, conta = minute_change_then(lambda k: (200, body))
        mock = Mock(estado, shares_ok, conta=conta)
    else:
        mock = Mock(lambda k: (200, estado_body()), lambda k, b: (200, body) if k <= 2 else shares_ok(k, b))
    w = {}
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05"}, signal_after=5, clock=X, watch=w)
    peak = max(w["rss"] or [0]) / 1024
    posts = mock.posts()
    limit = 256 if where == "shares" else 64
    said = f"graominer: the server's reply to /api/{where} was larger than {limit} KiB" in out
    if where == "estado":
        going = len(mock.times("/api/estado")) >= 3 and posts != []
    elif where == "conta":
        tc = mock.times("/api/conta")
        going = tc != [] and any(tc[0] + 0.3 < x[0] < t0 + 5 for x in posts)
    else:
        first = set(posts[0][3]["nonces"]) if posts else set()
        going = len(posts) >= 3 and first <= {n for x in posts[2:] for n in x[3]["nonces"]}
    mock.close()
    what = "a 50 MB reply" if kind == "big" else "an endless chunked reply"
    return (f"server, {what} to /api/{where}: refused with one message ({said}), mining goes on ({going}, "
            f"{len(posts)} uploads), peak memory {peak:.0f} MB (limit {RSS_LIMIT_MB}), exit {rc}",
            rc == 0 and said and going and 0 < peak < RSS_LIMIT_MB)


def stalled(m, FAST, where, body):
    # a reply that stalls before its headers (NOHEAD), after them (STALL0), or after one byte (STALL),
    # while garbage collections run every 200 ms (once one has run, Node's fetch can ignore its abort
    # signal, so the deadline must not rest on it): the state and balance requests give up at their
    # 20 s deadline with a warning and the state is asked for again, instead of a silent wait of up to
    # 300 s; a share upload is no longer waited for after 30 s, later uploads still go out, and it is
    # dropped at its 120 s deadline
    X = 10 if where != "shares" else 20
    if where == "estado":
        mock = Mock(lambda k: (200, body) if k == 2 else (200, estado_body(segundosRestantes=5)), shares_ok)
        warning, due = "warning: no connection to the server", (18, 25)
    elif where == "conta":
        estado, conta = minute_change_then(lambda k: (200, body) if k == 1 else (200, {"minerado": "0", "ultimos": []}))
        mock = Mock(estado, shares_ok, conta=conta)
        warning, due = "warning: could not check the balance right now", (18, 25)
    else:
        mock = Mock(lambda k: (200, estado_body()), lambda k, b: (200, body) if k == 1 else shares_ok(k, b))
        warning, due = "warning: share upload: no answer in 30 s", (28, 45)
    w = {}
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "GRAO_TEST_GC_MS": "200"},
                            signal_after=6 if where != "shares" else 8, clock=X, watch=w)
    ts = sorted(mock.times({"estado": "/api/estado", "conta": "/api/conta", "shares": "/api/shares"}[where]))
    t_stall = ts[1] if where == "estado" else (ts[0] if ts else None)
    warned = [t for t, l in w["lines"] if t_stall and t > t_stall and l.startswith(warning)]
    secs = (warned[0] - t_stall) * X if warned else -1
    later = mock.times("/api/shares") if where == "shares" else mock.estado_times()
    resumed = [t for t in later if t_stall and t > t_stall + 0.1 and (not warned or t > warned[0])]
    hard = [(t - t_stall) * X for t, l in w["lines"] if t_stall and t > t_stall and l.startswith("warning: share upload: no answer in 120 s")]
    mock.close()
    what = {"estado": "state reply", "conta": "balance reply", "shares": "share upload reply"}[where]
    how = {id(STALL): "after its headers and one byte", id(STALL0): "after its headers", id(NOHEAD): "before its headers"}[id(body)]
    extra = f", dropped {hard[0]:.0f} miner-seconds after it was sent (expected about 120)" if hard else ""
    return (f"server, a {what} that stalls {how}, with garbage collections running: a warning {secs:.0f} "
            f"miner-seconds later (expected {due[0]} to {due[1]}), then {len(resumed)} more "
            f"{'uploads' if where == 'shares' else 'state requests'}{extra}, exit {rc}",
            rc == 0 and due[0] <= secs <= due[1] and len(resumed) >= (1 if where == "shares" else 2)
            and (where != "shares" or (len(hard) == 1 and 118 <= hard[0] <= 145)))


def stop_stalled(m, FAST, body):
    # Ctrl+C while every upload made from then on stalls, with garbage collections running: the miner
    # still exits within its 30 s limit and says which shares were sent but never confirmed
    X = 10
    t_sig = [None]
    mock = Mock(lambda k: (200, estado_body()), lambda k, b: (200, body) if t_sig[0] and time.time() >= t_sig[0] else shares_ok(k, b))
    t_sig[0] = time.time() + 2.0
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05", "GRAO_TEST_GC_MS": "200"},
                            signal_after=2.0, wait=8, clock=X)
    after = [x for x in mock.posts() if x[0] >= t_sig[0]]
    mock.close()
    secs = (t1 - t0 - 2.0) * X
    how = {id(STALL): "after its headers and one byte", id(STALL0): "after its headers", id(NOHEAD): "before its headers"}[id(body)]
    return (f"miner, Ctrl+C while every upload stalls {how}, "
            f"with garbage collections running: exits {secs:.0f} miner-seconds later (limit 30) and says what was not "
            f"confirmed, exit {rc}",
            rc == 0 and after != [] and secs < 40 and re.search(r"^\d+ share\(s\) in \d+ upload\(s\) sent but not confirmed", out, re.M) is not None)


def minute_rule(m, FAST, label, regras, grace, out, want_late_upload, start=30, run_s=8, X=10, env=None, stop_after_end=None):
    # A server that keeps the real rule for late shares (servidor/src/minerio.js): shares for minute m
    # are taken while m is open and for `grace` seconds after it ends, and refused as "minuto
    # encerrado" after that. The miner starts `start` server-seconds into minute 100, which ends E =
    # 60 - start miner-seconds later. Uploads fail (503) from E - 5 s until E + `out` s (none when
    # out is 0). regras: what the state reply publishes (None: nothing; or a function of the minute).
    # want_late_upload: whether minute 100's shares should still be sent once the uploads work again
    # (after its end), and be taken; else they must be dropped, not sent late. stop_after_end: Ctrl+C
    # that many miner-seconds after E (the stop sends what is left) instead of after run_s.
    r0, lock, seen = [time.time()], threading.Lock(), []
    srv = lambda: start + (time.time() - r0[0]) * X        # server seconds since minute 100 began

    def estado(k):
        x = srv()
        mi = 100 + int(x // 60)
        b = estado_body(minuto=mi, segundosRestantes=int(-(-(60 - x % 60) // 1)))
        rg = regras(mi) if callable(regras) else regras
        if rg is not None:
            b["regras"] = rg
        return 200, b

    def shares(k, b):
        x = srv()
        if out and 55 <= x < 60 + out:
            return 503, {"erro": "down"}
        cur = 100 + int(x // 60)
        ok = b["minuto"] == cur or (b["minuto"] == cur - 1 and x % 60 < grace)
        with lock:
            seen.append((b["minuto"], x - 60, ok))
        return shares_ok(k, b) if ok else (400, {"erro": "minuto encerrado", "minutoAtual": cur})
    mock = Mock(estado, shares)
    sig = run_s if stop_after_end is None else (60 - start + stop_after_end) / X
    r0[0] = time.time()
    rc, txt, t0, t1 = m.run(FAST, mock, dict({"FAKE_MODE": "honest", "FAKE_DELAY": "0.05"}, **(env or {})), signal_after=sig, clock=X)
    mock.close()
    late = [x for x in seen if not x[2] and x[0] == 100]
    after = [x for x in seen if x[0] == 100 and x[1] >= max(0, out)]
    dropped = re.search(r"^dropped \d+ stale share\(s\) for minute 100", txt, re.M) is not None
    if want_late_upload:
        ok = after != [] and all(x[2] for x in after) and not dropped
    else:
        ok = after == [] and dropped
    return (f"server, the published late-share rule - {label}: minute 100's shares "
            f"{'sent and taken after its end' if want_late_upload else 'dropped, not sent late'} "
            f"({len(after)} uploads for it {max(0, out)} s or more after its end, {sum(1 for x in after if x[2])} taken; "
            f"{len(late)} refused as late; dropped line {dropped}), exit {rc}",
            rc == 0 and ok and late == [])


MINUTE_RULES = [
    # the server publishes a 10 s grace, and uploads fail until 20 s after the minute ended: the
    # minute's shares are dropped, not sent to be refused
    ("grace 10 s published, uploads down until 20 s after the minute", {"toleranciaS": 10}, 10, 20, False),
    # no outage, a minute ending between two of the miner's 15 s upload rounds, and 4 workers whose
    # batches take 1.5 s: the shares found just after the minute changed are sent within the grace by
    # the second send 3 s after the change, not left for the next round, when they would be too late
    ("grace 10 s published, no outage, shares found just after the change", {"toleranciaS": 10}, 10, 0, True,
     dict(start=44, env={"FAKE_DELAY": "0.15", "GRAO_TRABALHADORES": "4"})),
    # a server with a 40 s grace that says so: shares sent 15 s after the minute ended are taken
    ("grace 40 s published, uploads down until 15 s after the minute", {"toleranciaS": 40}, 40, 15, True),
    # a server that publishes no grace, or one that is not a number from 0 up: the 2-minute backstop,
    # so shares the server may still take are never dropped on a guess
    ("no grace published (40 s at the server)", None, 40, 15, True),
    ("a grace of -1 published (40 s at the server)", {"toleranciaS": -1}, 40, 15, True),
    ("a grace written as text (40 s at the server)", {"toleranciaS": "10"}, 40, 15, True),
    # the latest reply counts: 10 s published during minute 100, nothing from minute 101 on (40 s at
    # the server): the 2-minute backstop from then, not the 10 s seen before
    ("10 s published, then nothing (40 s at the server)", lambda mi: {"toleranciaS": 10} if mi == 100 else None, 40, 15, True),
    # a published grace above 60 s acts as 60 at the server (a minute's shares are taken only in the
    # first 60 s of the next): with uploads down until 68 s after the minute, they are dropped
    ("a grace of 1e9 published (10 s at the server), uploads down until 68 s after the minute",
     {"toleranciaS": 1e9}, 10, 68, False, dict(start=50, run_s=9.5)),
    # 2 s of margin over the published grace: a server whose clock runs slow, so its 10 s last until
    # 12.9 s of the miner's, still gets shares the miner sends 11.5 s after the minute (here at Ctrl+C,
    # after uploads were down until 11 s)
    ("10 s published, 12.9 s at the server (a slow clock), Ctrl+C 11.5 s after the minute",
     {"toleranciaS": 10}, 12.9, 11, True,
     dict(start=50, X=2.5, stop_after_end=11.5, env={"GRAO_LOTE": "1024", "FAKE_DELAY": "0.4"})),
]



def miners_null(m, FAST):
    # an upload reply whose miner count is null: the shares are accepted, counted once, never re-sent
    X = 20
    mock = Mock(lambda k: (200, estado_body()), lambda k, b: (200, {"aceitos": len(b["nonces"]), "recusados": 0, "mineradores": None}))
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05"}, signal_after=3, clock=X)
    sent = [n for x in mock.posts() for n in x[3]["nonces"]]
    shown = re.findall(r"shares accepted (\S+)", out)
    mock.close()
    return (f"server, upload replies with mineradores null: {len(sent)} shares sent once each ({len(set(sent))} different), "
            f"accepted shown {shown[-1] if shown else None}, no warning, exit {rc}",
            rc == 0 and sent != [] and len(sent) == len(set(sent)) and shown != [] and shown[-1] == str(len(sent))
            and "warning" not in out)


def not_started(m, FAST, label, body, gap):
    # the official "mining has not started yet" reply: the official wait (asked again after the
    # clamped seconds-left), no "not understood" warning; then mining once the server starts
    X = 10
    mock = Mock(lambda k: (200, body) if k <= 3 else (200, estado_body()), shares_ok)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05"}, signal_after=4, clock=X)
    et = sorted(mock.estado_times())
    gaps = [round((b - a) * X, 1) for a, b in zip(et[:4], et[1:4])]
    mock.close()
    return (f"server, the not-started reply ({label}): no 'not understood' warning, asked again every {gap} s "
            f"(miner-seconds between: {gaps}), then mining ({len(mock.posts())} uploads), exit {rc}",
            rc == 0 and "not understood" not in out and "warning: mining has not started yet" in out and len(gaps) == 3
            and all(gap - 0.6 <= g <= gap + 1.5 for g in gaps) and mock.posts() != [])


def minute_as_text(m, FAST):
    # a minute given as digits in text: used as that number. (The balance shown at stop also checks
    # that an honest amount is still formatted as the official miner does.)
    X = 20
    conta = lambda: (200, {"minerado": "1234567123400000000000000", "ultimos": []})
    mock = Mock(lambda k: (200, estado_body(minuto="100")), shares_ok, conta=conta)
    rc, out, t0, t1 = m.run(FAST, mock, {"FAKE_MODE": "honest", "FAKE_DELAY": "0.05"}, signal_after=3, clock=X)
    posts = mock.posts()
    mock.close()
    return (f"server, a minute given as the text \"100\": mining ({len(posts)} uploads, all for minute 100), no warning, "
            f"the balance shown as 1,234,567.1234, exit {rc}",
            rc == 0 and posts != [] and all(x[3]["minuto"] == 100 for x in posts) and "warning" not in out
            and "| mined 1,234,567.1234 GRAO" in out)


def hostile_server(m, FAST):
    # independent runs, side by side to save time
    jobs = [lambda s=s: bad_seconds(m, FAST, *s) for s in BAD_SECONDS]      # the long ones first
    jobs += [lambda s=s: minute_rule(m, FAST, *s[:5], **(s[5] if len(s) > 5 else {})) for s in MINUTE_RULES]
    jobs += [lambda w=w, b=b: stalled(m, FAST, w, b) for w in ("estado", "conta", "shares") for b in (STALL, STALL0, NOHEAD)]
    jobs += [lambda b=b: stop_stalled(m, FAST, b) for b in (STALL, STALL0, NOHEAD)]
    jobs += [lambda w=w, k=k: oversized(m, FAST, w, k) for w in ("estado", "conta", "shares") for k in ("big", "endless")]
    jobs += [lambda: long_amounts(m, FAST, "1,000,000-digit amounts in the balance reply", "9" * 1000000, "9" * 1000000, True),
             lambda: long_amounts(m, FAST, "a 65,000-digit amount in the balance reply (under the size limit)",
                                  "9" * 65000, "100000000000000000", False),
             lambda: miners_null(m, FAST), lambda: minute_as_text(m, FAST),
             lambda: not_started(m, FAST, "minuto and desafio null, seconds-left 3", estado_body(minuto=None, desafio=None, segundosRestantes=3), 3.3),
             lambda: not_started(m, FAST, "an empty object", b"{}", 5)]
    jobs += [lambda s=s: bad_state(m, FAST, *s) for s in BAD_STATES]
    jobs += [lambda s=s: good_difficulty(m, FAST, *s) for s in GOOD_DIFFICULTIES]
    jobs += [lambda: batch_size(m, FAST, 8, 1 << 24), lambda: batch_size(m, FAST, 20, 1 << 30)]
    jobs += [lambda w=w, c=c: redirected(m, FAST, w, c) for w in ("shares", "estado") for c in (307, 308)]
    jobs += [lambda: escapes(m, FAST), lambda: clock_jump(m, FAST)]
    with concurrent.futures.ThreadPoolExecutor(10) as ex:
        results = list(ex.map(lambda f: f(), jobs))
    for name, ok in results:
        check(name, ok)


# ---- the cloud script's own checks (run with no tools on PATH, so it stops before doing anything) --
def test_scripts(D):
    if os.geteuid() == 0:
        skip("cloud script checks", "running as root, where the script would install packages")
        return
    script = os.path.join(SRC, "cloud", "run-grao-cloud.sh")
    empty = os.path.join(D, "empty-bin")
    os.makedirs(empty, exist_ok=True)

    def run(hours):
        p = subprocess.run(["/bin/bash", script, ADDR, hours, "1"], capture_output=True, text=True, timeout=30,
                           env={"PATH": empty, "HOME": D})
        return p.returncode, p.stdout + p.stderr

    tiny = "0." + "0" * 300 + "1"
    for h in ("0", "0.0", "0.00", "0.001", tiny, "720.01", "720.5", "721", "99999999999999999999", "1.", ".5",
              "1e3", " 24", "-1", "0x10", "1.5.0"):
        rc, out = run(h)
        check(f"cloud script, hours {h if len(h) < 20 else h[:8] + '...' + h[-4:]}: refused with a clear message",
              rc == 1 and "hours must be a number from 0.01 to 720" in out)
    for h in ("0.01", "720", "720.00", "0720", "24", "1.5"):
        rc, out = run(h)
        check(f"cloud script, hours {h}: accepted (it goes on to the tool check)", rc == 1 and out.startswith("missing:"))
    rc, out = run("24")
    first = out.splitlines()[0] if out else ""
    check("cloud script with no tools at all: one line names every missing tool (python3, gcc, g++, curl, xz, nvcc...)",
          rc == 1 and all(f" {t}" in first for t in ("python3", "gcc", "g++", "curl", "tar", "xz", "nvcc", "nvidia-smi"))
          and "install them" in out and "hours must" not in out)


def main():
    if ONLY and any(x not in SECTIONS for x in ONLY):
        print(f"GRAO_TEST_ONLY: unknown section; use some of {', '.join(SECTIONS)}")
        return 2
    for s in SECTIONS:
        if ONLY and s not in ONLY:
            skip(s, "not selected by GRAO_TEST_ONLY")
    D = tempfile.mkdtemp(prefix="grao-native-")
    try:
        hashers, cuda = [], None
        if (not ONLY) or "hashers" in ONLY or "orphan" in ONLY:
            hashers, cuda = build_hashers(D)
        if want("hashers"):
            test_hashers(D, hashers, cuda)
        if want("orphan"):
            test_orphans(D, hashers, cuda)
        miner_sections = [s for s in SECTIONS if s.startswith("miner") or s in ("build", "uploads", "server")]
        if any(not ONLY or s in ONLY for s in miner_sections):
            ok_bundle = os.path.isfile(BUNDLE) and hashlib.sha256(open(BUNDLE, "rb").read()).hexdigest() == OFFICIAL_SHA
            node = shutil.which("node")
            ver = subprocess.run([node, "-p", "process.versions.node.split('.')[0]"], capture_output=True, text=True).stdout.strip() if node else ""
            if not node or not ver.isdigit() or int(ver) < 18:
                skip("patched miner", "Node.js 18 or newer is not installed")
            elif not ok_bundle:
                skip("patched miner", f"the official graominer.cjs with sha256 {OFFICIAL_SHA[:8]}... is not at {BUNDLE}")
            else:
                test_miner(D)
        if want("scripts"):
            test_scripts(D)
    finally:
        shutil.rmtree(D, ignore_errors=True)
    n, k = State.checks, len(State.skips)
    if State.fails:
        print(f"{State.fails} FAILED ({n} checks" + (f", {k} SKIPPED: " + "; ".join(State.skips) if k else "") + ")")
        return 1
    if not n:
        print("NOTHING TESTED")
        return 1
    if k:
        print(f"PASS ({n} checks, {k} SKIPPED: " + "; ".join(State.skips) + ")")
    else:
        print(f"ALL PASS ({n} checks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
