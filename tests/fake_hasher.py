"""A stand-in hasher for testing the patched miner (test only).

It speaks the hasher protocol (one request line in, one answer line out) and computes the answer
with hashlib, then misbehaves in the way FAKE_MODE asks:
  honest     answers correctly
  exit       exits with code 3 at the second request
  kill       kills itself with SIGKILL at the second request
  err        answers ERR
  garbage    answers something that is not a reply
  wrongend   reports the wrong end of the range
  badshare   reports a nonce that is not a share
  unordered  reports the shares in reverse order
  dup        reports the first share twice
  outside    also reports the nonce just past the end of the range
  hang       never answers
  slow       answers after FAKE_DELAY seconds, with the right end and no shares
  stubborn   ignores SIGTERM, SIGINT and SIGHUP, starts a second process that does the same, and
             both keep running after the input ends
  forkexit   starts a process that ignores SIGTERM, then exits with code 3 at the second request
  forkterm   answers correctly and dies on SIGTERM, but first starts a process that ignores SIGTERM
  termlog    answers correctly; on SIGTERM writes "sigterm <time>" to the log and exits
FAKE_LOG (optional): a file that gets "pid <pid>" for each process, "ask <t> <count>" for each
request and "found <time> <nonces>" for each answer. FAKE_DELAY: seconds to wait before each answer.
FAKE_DELAYS (optional, overrides FAKE_DELAY): seconds to wait before each answer in turn, comma
separated; the last value goes on for every later request (a large one is a hasher that hangs).
FAKE_NS (optional): seconds per nonce asked for, added to that wait (a hasher of steady speed).
"""
import hashlib, os, signal, sys, time

M32, M64 = (1 << 32) - 1, (1 << 64) - 1
mode = os.environ.get("FAKE_MODE", "honest")
log = os.environ.get("FAKE_LOG")
delays = [float(x) for x in (os.environ.get("FAKE_DELAYS") or os.environ.get("FAKE_DELAY") or "0").split(",")]
per_nonce = float(os.environ.get("FAKE_NS", "0"))


def note(s):
    if log:
        with open(log, "a") as f:
            f.write(s + "\n")


def deaf():
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)


def quiet_stdio(keep_pipes):
    # never hold the test's own output pipe open (inherited as stderr)
    nul = os.open(os.devnull, os.O_RDWR)
    for fd in ((2,) if keep_pipes else (0, 1, 2)):
        os.dup2(nul, fd)


def second_process(seconds):
    """Starts a process in the same group that ignores the polite signals; it ends by itself later."""
    if os.fork() == 0:
        deaf()
        quiet_stdio(False)
        note(f"pid {os.getpid()}")
        end = time.time() + seconds
        while time.time() < end:
            time.sleep(0.2)
        os._exit(0)


note(f"pid {os.getpid()}")
if mode == "stubborn":
    deaf()
    quiet_stdio(True)
    second_process(60)
if mode in ("forkexit", "forkterm"):
    second_process(60)
if mode == "termlog":
    def on_term(*_):
        note(f"sigterm {time.time()}")
        os._exit(0)
    signal.signal(signal.SIGTERM, on_term)

k = 0
for line in sys.stdin:
    k += 1
    delay = delays[min(k, len(delays)) - 1]
    chx, adx, t, lo, hi, cnt = line.split()
    t, lo, hi, cnt = int(t), int(lo), int(hi), int(cnt)
    delay += cnt * per_nonce
    note(f"ask {t} {cnt}")
    start = hi << 32 | lo
    end = (start + cnt) & M64
    head = f"{end & M32} {end >> 32}"
    if mode in ("exit", "forkexit") and k == 2:
        sys.exit(3)
    if mode == "kill" and k == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "err":
        print("ERR boom", flush=True)
        continue
    if mode == "garbage":
        print("1 2 x", flush=True)
        continue
    if mode == "wrongend":
        print("0 0", flush=True)
        continue
    if mode == "badshare":
        print(f"{head} {start}", flush=True)
        continue
    if mode == "hang":
        time.sleep(3600)
    if mode == "slow":
        time.sleep(delay)
        print(head, flush=True)
        continue
    pre = bytes.fromhex(chx) + bytes.fromhex(adx)
    found = []
    for i in range(cnt):
        n = (start + i) & M64
        h = hashlib.sha256(pre + n.to_bytes(8, "little")).digest()
        if 64 - int.from_bytes(h[:8], "big").bit_length() >= t:
            found.append(n)
    if mode == "unordered":
        found.reverse()
    if mode == "dup" and found:
        found.insert(1, found[0])
    if mode == "outside":
        found.append(end)
    if delay:
        time.sleep(delay)
    note(f"found {time.time()} " + " ".join(map(str, found)))
    print(head + "".join(f" {n}" for n in found), flush=True)
if mode == "stubborn":
    time.sleep(60)    # outlives its input: only SIGKILL ends it soon
