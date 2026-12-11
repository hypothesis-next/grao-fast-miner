# Fast share search for the GRAO miner (unofficial)

> **Warning: written with AI, use at your own risk.** This code was written largely by an AI
> coding assistant (Anthropic's Claude), then tested and reviewed, also with AI help. It has not
> been audited by an independent human expert. It runs native code on your machine, uses your
> CPU or GPU hard, and talks to the GRAO server for you. It comes with no warranty of any kind
> (see `LICENSE`): you may lose mining time, shares or rewards, and you are responsible for any
> cost, power use, hardware wear or rented-GPU bill. Read the code before you run it, and never
> give it, or anything else, your private key or seed words.

This folder makes the official GRAO miner find shares much faster. It does not replace the miner:
it patches your own copy of the official `graominer.cjs` so each of its worker threads hands the
search to a small native program instead of JavaScript. The share format and the way the miner
picks its difficulty stay the official ones; what it accepts from the server is checked more
strictly (below).

**Unofficial.** Not made, checked or supported by the GRAO project. Use at your own risk; see
`LICENSE` (MIT).

The GRAO project itself: https://graocripto.com.br, source at https://github.com/GraoCripto/grao.

**The official miner is not included.** Download `graominer.zip` yourself from the official GRAO
site (https://graocripto.com.br). These tools fit exactly one version of its `graominer.cjs`, with
sha256

    4247af56161682836bd23cd5ab60bbb28dcb564084ce369c6b58efaf90379ea7

and refuse any other version, so a changed official miner is never patched blindly.

**Only your public address is used.** The miner needs the `0x...` address your GRAO is paid to.
Nothing here ever asks for, reads or stores a private key or seed words. Never type those into
anything to do with mining. Examples below use the placeholder
`0x0000000000000000000000000000000000000000`; put your own address there.

## What is here

| File | What it is |
|---|---|
| `graohash.c` | CPU hasher (any 64-bit CPU; AVX2 when built with `-mavx2`) |
| `mac/graohash-metal.swift` | Mac GPU hasher (Metal) |
| `cloud/graohash-cuda.cu` | NVIDIA GPU hasher (CUDA) |
| `make-fast.py` | patches the official `graominer.cjs` into `graominer-fast.cjs` |
| `mac/grao-mac.sh`, `mac/install-app.sh` | run on a Mac's GPU; optional clickable app |
| `cloud/make-packet.sh`, `cloud/run-grao-cloud.sh` | run on a rented Linux NVIDIA machine |

All three hashers speak the same one-line protocol on stdin/stdout and return every qualifying
nonce in the requested range, in the same order as the official JavaScript search, or one
`ERR <reason>` line for a bad request.

## What the patched miner adds

- Every reply from the hasher is checked before a share is queued: the right range, the right
  order, no nonce twice, and each share hashed again with the official JavaScript code.
- If the hasher exits, is killed, cannot start, stops answering, or answers `ERR` or nonsense, or a
  worker thread fails, the whole miner prints one message, sends the shares it already found, and
  exits with an error (within 5 seconds even if the server does not answer).
- Hasher processes stop with the miner: each runs in its own process group, which gets SIGTERM
  and then SIGKILL after a short wait, so a hasher that ignores SIGTERM or starts other processes
  cannot outlive it. The miner starts each hasher with `GRAO_PARENT_WATCH=1`, so if the miner itself
  is killed outright, each hasher notices within about a second and stops, even in the middle of a
  batch. A hasher you run yourself, without that setting, never stops on its own, so running it in
  the background or under `nohup` works.
- Ctrl+C, SIGTERM and SIGHUP (the terminal window closed) are a normal stop. The miner sends the
  shares it still holds (oldest minute first, without waiting for each answer before the next),
  then waits up to 22 seconds in all for the answers still to come, counts them in the last
  "shares accepted" line, and says on a line of its own how many shares were sent but never
  answered. Shares it had no time or place in the limit to send, and shares found after Ctrl+C,
  are each counted on their own line too. If the server does not answer at all, a 30-second timer
  ends the miner (a few hundredths of a second later), and it says so. Output that can
  no longer be shown (a closed terminal window, or a pipe whose reader has gone, as in
  `... | head -1`) is dropped; it never stops the miner or the last upload.
- Share uploads are limited to `GRAO_UPLOADS_PER_MIN` a minute (default 60, at most 100). The
  limit is strict: an upload's place is free again only 61 seconds after that upload ended, so the
  server never sees more than that many in any 60 seconds, whatever the network delays. The
  server's own limit, in its public source code, is 120 requests a minute per internet address by
  default (`LIMITE_POR_MINUTO`), counted together over every request to its `/api` (uploads, state
  and balance), and the server publishes the value it runs with in its state reply
  (`regras.pedidosPorMinutoPorIp`). The default of 60 leaves room for the miner's other requests.
  If several miners share your home connection, give each a share of it, for example
  `GRAO_UPLOADS_PER_MIN=30` for two.
  The limit counts within one running miner only: a stop and an immediate restart starts a fresh
  count, so if you were near the server's limit, wait a minute before starting again.
  The cost of the strict rule: the server counts a request when it arrives, and the miner cannot
  tell a request that arrived late from one that arrived at once and was answered late, so a slow
  answer holds its place too. With a limit of N and answers that take A seconds (at most 120),
  at most N uploads go out every A + 61 seconds. At the default of 60 that is rarely a limit; with a
  low limit and a slow server, shares can wait for a place until they are too late and are dropped
  (said on screen). Raise the limit in that case, within the server's.
- An upload with no answer after 30 seconds is no longer waited for: a warning is shown and the
  miner goes on with new uploads. From that point its shares are never queued again, whatever
  happens next, because the server may already have them (it takes an upload in before it answers,
  and a share sent twice is refused as a duplicate). An answer that still comes, up to 120 seconds
  after the upload, is counted. If instead the connection fails after the 30 seconds, or no answer
  comes by 120, a warning says how many shares were not confirmed and are not sent again, with a
  running count of such shares.
- An upload that fails within the 30 seconds (no connection, a reset, an error from the server) is
  sent again, as in the official miner. If the server had already taken it before the connection
  was reset, the second copy is refused as a duplicate; the official miner does the same, and the
  miner cannot tell the two cases apart.
- A reply the miner does not understand is never counted as accepted. That is a reply that is not
  an object with whole-number counts, whose accepted and rejected counts add up to more shares
  than were sent, or whose `tTravado` (the difficulty the server now holds your address to) is not
  a whole number from the state reply's minimum difficulty to 48. As the server may have taken the
  shares anyway, each share is sent once more at most after such a reply: a one-off bad reply is
  recovered from, and after a second one those shares are counted as not confirmed and not sent
  again, so a server that always answers so gets each share at most twice.
- The trade-off: the official miner waits for an answer as long as the connection stays open, so on
  a slow server it does not send a share twice but can hang. The build before this one gave up at
  30 seconds and sent the shares again; on a test server answering in 35 or 45 seconds every resent
  share was refused as a duplicate. This build does not resend after 30 seconds and does not hang.
  What is lost: if an upload never reached the server and the connection then hung or failed after
  30 seconds, its shares are not sent again (the warning gives the count).
- After a "too many requests" reply it pauses uploads for a minute, doubling up to 5 minutes if
  it repeats, or longer if the server asks for longer (a `Retry-After` in seconds, up to 10
  minutes).
- Shares the server will no longer accept are dropped and counted on screen
  (`dropped N stale share(s) ...`) instead of being uploaded late. The server takes shares for the
  current minute, and for the minute before during the first few seconds of a new one; it says how
  many seconds in its state reply (`regras.toleranciaS`, 10 on the public server). The miner drops a
  minute's shares once that many seconds, plus 2, have passed since the minute ended, or once the
  server has said that minute is closed. The end of the minute is taken from the server's own
  "seconds left" counted from when its reply arrived, which can only be later than the true end,
  so no share the server would still take is dropped; the 2 extra seconds cover a server whose clock
  runs a little slow. A value above 60 counts as 60, as it does at the server. The value used is the
  one in the latest state reply: if that reply has none, or one that is not a number from 0 up, the
  miner uses the older rule until a reply has one again: a minute's shares are dropped 2 minutes
  after it ended. Right after a minute ends, the shares the miner holds for it are sent at once, and
  3 seconds later it sends any found since then (by the batches still running when the minute
  changed), so those still arrive within the server's 10 seconds; nothing is sent twice.
  An upload can still be rejected as late (a slow connection); the first "minute closed" reply marks
  that minute closed and the rest of its shares are dropped.
- At most 5000 shares are kept for any one minute, the most the server takes from one address in a
  minute; past that, one line says so and the rest of that minute's shares are not kept.

## What the fast build hardens beyond the official miner

The official miner of 2026-12-11 already refuses redirects, checks the shape of the state reply,
keeps the server's "seconds left" within 1 to 60, gives up on a state or balance request after 20
seconds, keeps at most 5,000 shares a minute and prints only whole numbers from the balance reply.
The patched miner keeps all of that and goes further, treating the server as untrusted for every
request it makes:

- Difficulty: the minimum difficulty (`dificMin`) must be a whole number from 8 to 48, and the
  difficulty `t`, when given, a whole number from that minimum to 48 (the public server's limits).
  The official miner takes anything from 8 to 64, including a `t` below the server's own minimum.
  A state reply that fails this, or is of the wrong shape, is a failed request with one warning,
  asked again 5 seconds later. A `t` that is missing or null means an older server, and the miner
  picks it as the official one does. The official "mining has not started yet" reply (no
  challenge, or a negative minute) is handled as the official miner does, and a minute sent as
  digits in text is accepted.
- Batch size: the hasher is never asked for a batch expected to hold more than 65,536 shares (2 to
  the power of `t` + 16 nonces), whatever `GRAO_LOTE` says, so a low difficulty cannot make one
  reply tens of megabytes long.
- Size cap: a reply larger than 64 KiB (state, balance) or 256 KiB (share upload) is refused
  unread, whether the server says its size up front or not, so no reply can fill the miner's
  memory. The official miner reads any size.
- Request deadlines: each request must be answered in full, headers and body, within 20 seconds
  (state, balance) or 120 seconds (share upload, which is no longer waited for after 30; see
  above); a reply that starts and then stalls is a failed request, shown as a warning. The official
  miner has no deadline on uploads, and its 20-second one rests on Node.js's abort signal alone,
  which on some versions (seen on Node.js 22.23.1) stops working on a request once a garbage
  collection has run: at the deadline the patched miner also closes the reply itself. The tests
  check this with a collection every 200 ms.
- Amounts: a balance or reward is shown only when it is 1 to 40 digits, otherwise as `?`.
- Request pacing: each endpoint is asked at most once a second after a failure (a GET at most once
  a second at all), and "seconds left" sent as digits in text is read as a number.
- Redirects are refused (as the official miner now does), so your address and shares go only to
  the server you set; the first one is reported once on its own line, then as a warning while it
  lasts.
- Sanitised output: text from the server (an upload's error message) is printed only with control
  characters, escape codes, invisible bidi and formatting characters, and runs of more than two
  combining marks removed.

Other settings (all optional; bad values are refused at start with a message):

- `GRAO_LOTE` nonces per batch, 1 to 68719476736 (default 4194304). About one second of work is
  right. A hasher is reported as stuck when a batch has no answer in time. For its first batch
  (speed not yet known) that is 10 minutes plus 2 seconds per million nonces in the batch, which
  allows for a hasher as slow as 500,000 nonces a second: about 10 minutes at the default, about
  19 minutes at 268435456 (the Mac script's value), and about 38 hours at the largest value (the
  miner prints a note at start when it is more than an hour). After that it is 1 minute plus 10
  times as long as the batch would take at the slowest speed that hasher has shown (its first
  batch included), and never more than the first-batch limit. So a GPU hasher doing 1 second
  batches that hangs is noticed after about 70 seconds; a slow start, say 30 seconds of GPU
  start-up before that first 1 second batch, makes it several minutes (about 6).
- `GRAO_TRABALHADORES` the number of worker threads, 1 to 256 (one per GPU for a GPU hasher).
- `GRAO_DUTY` how hard each worker works, 0.05 to 1. Either one may be set alone: the other comes
  from the `light`/`medium`/`max` table, except that `GRAO_TRABALHADORES` alone runs at duty 1.

## CPU (Linux or Mac, Node.js 18 or newer)

    unzip -j graominer.zip graominer.cjs
    cc -O3 -march=native -o graohash graohash.c        # -march=native uses AVX2 where the CPU has it
    python3 -I make-fast.py graominer.cjs graominer-fast.cjs ./graohash
    node graominer-fast.cjs 0x0000000000000000000000000000000000000000 max

`light`, `medium` or `max` sets how many CPU cores it uses, as in the official miner. Ctrl+C stops
it and sends the last shares.

Every miner `make-fast.py` writes starts with a fixed marker line (the second line if the official
file starts with `#!`). If `make-fast.py` stops with an error (a different official version, or a
check on the result fails), it writes nothing, and removes the file at the output path only when
that is a regular file starting with the marker, so an out-of-date patched miner is not run by
mistake. Anything else there is left in place with a one-line note: the official file, the
hasher, a symbolic link (and what it points to), a file without the marker. It refuses before
doing anything when the output path is, or leads to, the official file or the hasher, and it
never writes through a symbolic link or over a copy of the official file.

## Mac GPU (Apple Silicon or a Mac with a Metal GPU)

Needs Node.js 18+ and Apple's command line tools (`xcode-select --install`). Put the official
`graominer.zip` in your Downloads folder, then:

    mac/grao-mac.sh light          # or medium, or max

The first run builds the GPU hasher, checks and unpacks the official miner into `~/.grao-miner`,
and asks for your public address once (saved in `~/.grao-miner/address`, checked on every run).

Optional clickable app: `mac/install-app.sh` puts `GRAO Miner.app` in `~/Applications`. It prints
what it will change and asks first. Add `--desktop` for a Desktop alias and `--dock` to add it to
the Dock (this restarts the Dock); neither happens unless you ask.

## Rented Linux NVIDIA GPU

1. On your own machine, after running the Mac or CPU steps once (so a checked copy of the official
   miner exists in `~/.grao-miner`, or point `GRAO_OFFICIAL` at your `graominer.cjs`):

        cloud/make-packet.sh       # makes ~/Downloads/grao-cloud.tar.gz

2. Rent a machine with a CUDA "devel" image (for example `nvidia/cuda:12.4.1-devel-ubuntu22.04`),
   copy the packet over, then on it:

        tar -xzf grao-cloud.tar.gz && cd grao-cloud
        ./run-grao-cloud.sh 0x0000000000000000000000000000000000000000 24 1    # address, hours, cards

   Hours are 0.01 to 720, with at most 2 decimals.

It first checks every tool it needs (Python 3, a C and C++ compiler, CUDA's `nvcc`, and `curl`,
`tar` and `xz` if Node.js 18+ has to be downloaded). As root it installs missing ones with
`apt-get`; otherwise it names them and stops. Then it checks the official miner, builds both
hashers, proves every card finds exactly the same shares as the CPU reference and the official
JavaScript hasher, including a case with more shares than one GPU pass can hold (it refuses to
mine if anything differs), measures the speed, and mines for the given hours. It may download
Node.js (checked against a pinned sha256): it expects to run as root in a throwaway container, not
on a machine you care about. Destroy the rented instance afterwards; it bills until you do.

## Known limits

- No Windows support.
- What has been run against the real GRAO server, by the owner of this folder: the fast build
  mined for an hour on a CPU with every share accepted and a clean stop; and on one rented RTX
  3060 all seven of the cloud script's proof cases matched and it mined for an hour at about 1.73
  GH/s, with roughly 2 to 4 percent of shares refused as late. That connection kept dropping, and
  the build before it, on the same machine, was refused at a similar or higher rate, so the late
  shares came from the connection, not the build.
- Everything else, including the changes to difficulty checks, slow uploads and the late-share
  rule described above, was tested against a mock server on the same computer only. The CUDA
  hasher is otherwise tested on a CPU through a stand-in for the CUDA runtime;
  `run-grao-cloud.sh` compares it with the reference on every card before it mines.
- The late-share rule assumes the computer's clock runs at the same rate as the server's over a
  minute (not that they show the same time); the 2 seconds of margin covers the difference.
- Only uploads of shares are limited per minute; the miner's two or three other requests a minute
  (challenge and balance) are limited only to at most one a second each.
- While the server answers normally, uploads can go out in short bursts, several in the same
  second; the per-minute limit still bounds how many there are in any minute. The one-a-second
  spacing applies only after a failed upload or a reply that was not understood.

## Tests

`tests/test_grao_native.py` builds the hashers in a temporary folder and compares them with an
independent Python `hashlib` reference (boundaries, carries, the 2^64 wrap, a large share count,
hostile input), checks that each hasher stops by itself when the program that started it is
killed (with `GRAO_PARENT_WATCH=1`) and keeps going in the background without it, checks
`make-fast.py`'s own refusals, then runs the
patched miner against a mock server on 127.0.0.1 only: a failing or misbehaving hasher, stopping
(including a closed terminal and a closed output pipe), the settings, the upload limit, the "too
many requests" pause, stale shares against the server's published late-share rule, uploads
answered 22 to 45 seconds late or never, connections reset before and after 30 seconds, what a stop
reports, the 5000-a-minute cap, replies that are not understood once or every time,
and a hostile or broken server (state replies of the wrong shape or with impossible difficulties,
bad seconds-left values, redirects to another server, escape codes in anything it sends, a system
clock that jumps, replies of 50 MB or without end, replies that stall with garbage collections
running, amounts of a million digits), and honest replies it must not refuse, at the difficulties
a server can give at the edges of its range (minimum 8, 16 and 48; t 8, 16 and 48; t missing or
null; an honest `tTravado` of 12). It also
checks the cloud script's argument and tool checks. It takes about four minutes. Run
it from this folder:

    python3 tests/test_grao_native.py

It needs Python 3 and a C compiler; the Metal part needs macOS with `swiftc`, the CUDA part a C++
compiler (no GPU: CUDA's runtime is stood in for), and the miner part Node.js 18+ and the official
`graominer.cjs` at `~/.grao-miner/graominer.cjs` (or set `GRAO_OFFICIAL` to its path). Parts that
cannot run print `SKIP` with the reason, and the last line then says `PASS (n checks, k SKIPPED:
...)` instead of `ALL PASS`.
