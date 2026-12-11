#!/usr/bin/env python3
"""make-fast.py - build a faster GRAO miner from the official one. Unofficial; MIT licence, see LICENSE.

Reads the official graominer.cjs (inside the official graominer.zip; only the exact version whose
sha256 is pinned below is accepted) and writes graominer-fast.cjs: the same share format and way
of picking the difficulty, with stricter checks on what the server sends, and each worker thread hands its search to a native hasher process
(graohash.c, mac/graohash-metal.swift or cloud/graohash-cuda.cu) instead of the JavaScript hasher.

What else the patched miner does:
  - every reply from the hasher is checked (right range, order, no nonce twice, and each share
    re-hashed with the official JavaScript hasher) before a share is queued;
  - if the hasher exits, is killed, cannot start, stalls or answers ERR or nonsense, or a worker
    thread fails, the whole miner prints one message, sends the shares it already has, and exits
    non-zero (after at most 5 s even if the server does not answer);
  - each hasher runs in its own process group; the group gets SIGTERM, then SIGKILL after a short
    grace, when its worker stops, when it exits on its own and when the miner exits. Each hasher is
    started with GRAO_PARENT_WATCH=1, so it also stops by itself within about a second if the
    miner is killed outright;
  - Ctrl+C, SIGTERM and SIGHUP (terminal closed) are a normal stop: the last shares are sent (oldest
    minute first, without waiting for each answer), the answers still to come are waited for up to
    22 s in all and counted, and what was sent but never answered, not sent, or found after the
    stop began is each said on its own line; a 30 s timer ends the miner if the server never
    answers. Output that can no longer be written (a closed terminal, a reader that went away) is
    dropped, never fatal;
  - share uploads are limited (GRAO_UPLOADS_PER_MIN) and back off when the server says "too many
    requests". An upload with no answer after 30 s is no longer waited for, and from then on its
    shares are never queued again, whatever comes later (the server may have them; a resent share
    is refused as a duplicate); a later answer, up to 120 s, still counts, and a later failure or
    no answer leaves them counted as not confirmed. An upload that fails within 30 s is retried. A
    reply that is not understood (counts not whole numbers, accepted plus rejected more than were
    sent, a tTravado outside the state's minimum..48) is never counted as accepted, and its shares
    are sent once more at most. Shares the server would no longer accept are dropped and counted,
    not sent late: after the grace the server publishes (regras.toleranciaS in the latest state
    reply, at most 60, plus 2 s) from the end of their minute, or 2 minutes when that reply has
    none; the end of a minute is the arrival of the state reply plus its seconds-left, never
    earlier than the server's own. At most 5000 shares are kept per minute (the server's limit per
    address). An upload's place in the limit is held until it ends plus 61 s, as the server counts
    a request when it arrives, which the miner cannot see;
  - the server is not trusted, for every request the miner makes: redirects are refused; a reply
    larger than 64 KiB (state, balance) or 256 KiB (share upload) is refused unread, by its
    Content-Length or by counting while it arrives; every request has a deadline covering the
    headers and the whole body (20 s for state and balance, 120 s for an upload), raced against
    each wait and enforced by cancelling the body, not by the abort signal alone (Node's fetch can
    ignore that after a garbage collection), so a reply that starts and then stalls is a failed
    request; a state reply of the wrong shape, or with a difficulty no server gives (dificMin a
    whole number 8..48 and always present; t, when present, a whole number dificMin..48), is a
    failed request (a warning, asked again in 5 s) instead of a crash or a flood of shares; the
    hasher is never asked for a batch expected to hold more than 65536 shares; while the official "not started
    yet" reply (no challenge, or a negative minute) is a quiet wait; the server's seconds-left is
    kept within 1..65 s before it sets a timer; each endpoint is asked at most once a second after
    a failure (and a GET at most once a second at all); amounts are shown only when they are 1 to
    40 digits (else "?"); and anything
    from the server that is printed is a checked number or text with control and invisible
    formatting characters, and runs of more than 2 combining marks, removed.

Every miner this tool writes starts with a fixed marker line (MARKER below; after the first line
when the bundle starts with "#!"). If the build fails for any reason, the file at the output path is
removed only when it is a regular file (not a symbolic link) that starts with that marker and is not
the official bundle, so a stale patched miner cannot be run by mistake; anything else there is left
in place, with one line saying so. The output path may not be the bundle or the hasher, or a
symbolic link, and an existing copy of the official bundle there is never overwritten.

Environment at run time (all optional):
  GRAO_LOTE             nonces per batch, 1..68719476736 (default 4194304; about 1 s of work is
                        right). A hasher is reported stalled when its first batch has no answer
                        after 10 minutes plus 2 s per million nonces in the batch (this assumes
                        the hasher does at least 500,000 nonces a second): about 19 min at
                        268435456, and about 38 hours at the largest value (a note is printed
                        above 1 hour). Later batches: 1 minute plus 10 times as long as the batch
                        would take at that hasher's slowest speed so far, never more.
  GRAO_UPLOADS_PER_MIN  share uploads a minute, 1..100 (default 60). The public server's source
                        sets 120 requests a minute per internet address by default, over all of
                        /api (LIMITE_POR_MINUTO); lower this when several miners share one address.
  GRAO_TRABALHADORES    worker threads 1..256 (default: the official light/medium/max table)
  GRAO_DUTY             how hard each worker works, 0.05..1 (default: 1 with GRAO_TRABALHADORES,
                        else the official table's value for the mode)

Usage: make-fast.py <official graominer.cjs> <out graominer-fast.cjs> <path of the hasher program>
"""
import hashlib, json, os, re, stat, sys

OFFICIAL_SHA = "6b026a0c61a8f65283721bfd3882d9c223819a177aa6a14f4a4080f93e6d3818"
# The first line of every miner this tool writes (the second when the bundle starts with "#!"). A
# failed build removes a file at the output path only when it carries this line: a file it made.
MARKER = "// graominer-fast: patched by make-fast.py from the official graominer.cjs; rebuild, do not edit"
HEAD_BYTES = 4096

if len(sys.argv) != 4:
    sys.exit("usage: make-fast.py <official graominer.cjs> <out graominer-fast.cjs> <path of the hasher program>")
src_path, out_path, hasher = sys.argv[1:4]
hasher = os.path.abspath(hasher)


def same_file(a, b):
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


# Refused before anything else (and nothing is removed): an output path that is, or leads to, the
# bundle or the hasher - the arguments in the wrong order, a path like d/../graominer.cjs, a link.
for what, other in (("official bundle", src_path), ("hasher", hasher)):
    if os.path.realpath(out_path) == os.path.realpath(other) or same_file(out_path, other):
        sys.exit(f"the output path {out_path} is the {what}; refusing to build (usage: make-fast.py "
                 "<official graominer.cjs> <out graominer-fast.cjs> <path of the hasher program>)")


def made_here(path):
    """The lstat result when path is a regular file (symbolic links are never followed) that starts
    with MARKER and is not the official bundle; else None. Raises OSError when it cannot be read."""
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        return None
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (st.st_dev, st.st_ino):
            return None
        head = os.read(fd, HEAD_BYTES)
        lines = head.split(b"\n", 2)
        marker = MARKER.encode()
        if not (lines[0] == marker or (lines[0].startswith(b"#!") and len(lines) > 1 and lines[1] == marker)):
            return None
        h = hashlib.sha256(head)
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            h.update(chunk)
        return None if h.hexdigest() == OFFICIAL_SHA else st
    finally:
        os.close(fd)


def fail(why):
    """Stops the build: the reason first, then the file at the output path is removed only when this
    tool made it (made_here), so an older patched miner cannot be run by mistake. Anything else
    there - the bundle, the hasher, a link, a file without the marker - is left in place."""
    sys.stderr.write(why + "\n")
    if not os.path.lexists(out_path):
        sys.exit(1)
    try:
        st = made_here(out_path)
        now = os.lstat(out_path) if st else None
        if st and (now.st_dev, now.st_ino) == (st.st_dev, st.st_ino) and stat.S_ISREG(now.st_mode):
            os.unlink(out_path)
            sys.stderr.write(f"removed the older {out_path}, so it cannot be run by mistake\n")
        else:
            sys.stderr.write(f"an older file at {out_path} was left in place (this tool did not make it); "
                             "do not run it as the fast miner\n")
    except OSError as e:
        sys.stderr.write(f"could not check or remove the older {out_path} ({e}); do not run it\n")
    sys.exit(1)


if not (os.path.isfile(hasher) and os.access(hasher, os.X_OK)):
    fail(f"the hasher {hasher} is not an executable file - build it first")
try:
    with open(src_path, "rb") as f:
        raw = f.read()
except OSError as e:
    fail(f"cannot read {src_path}: {e}")
got = hashlib.sha256(raw).hexdigest()
if got != OFFICIAL_SHA:
    fail(f"{src_path} is not the official miner version this tool fits (sha256 {got}, expected "
         f"{OFFICIAL_SHA}); refusing to patch it")
src = raw.decode("utf-8")

# Shared by the main thread and the worker threads (the bundle runs as both).
NATIVE = r'''
// native search: each worker thread hands its search to a native hasher process (one request line
// per batch); the main thread limits share uploads and drops shares the server no longer accepts.
var import_child_nativo = require("node:child_process");
var HASHER_NATIVO = __HASHER__;
var LOTE_MAX_NATIVO = 2 ** 36;
var VALIDADE_SHARE_MS = 120e3;    // see enviarPendentes
var JANELA_ENVIO_MS = 61e3;       // an upload's place is free again 60 s + 1 s after it ENDED
var PRAZO_ENVIO_MS = 30e3;        // an upload with no answer after this long is no longer waited for
var PRAZO_ENVIO_MAX_MS = 120e3;   // ... but its answer is still taken until this long, then dropped
var MARGEM_TOLERANCIA_MS = 2e3;   // see enviarPendentes
var PARADA_ENVIO_MS = 22e3;       // a normal stop: uploads and their answers wait at most this long
var PARADA_FALHA_MS = 3.5e3;      // ... and after a failure (whose backstop is 5 s)
// MAX_SHARES_MINUTO (5000) is the official bundle's own: the most shares the public server keeps per
// address per minute (servidor/src/minerio.js, published as regras.sharesPorMinutoPorEndereco).
var GRACA_NATIVO_MS = 2e3;        // SIGTERM, then SIGKILL this long after
// the upload limit and share ages use this clock, which never jumps when the system clock is set
var agoraMono = () => performance.now();
// Difficulty (leading zero bits of a share) from the server. In the public server source each
// address's t for a minute comes from its own history: never below DIFIC_MIN (16 on the real server,
// 8 on the project's own test servers) and never above T_MAXIMO = 48 (comum/trabalho.js). Below 8
// nearly every hash is a share (at 0, every one), so a value outside 8..48, or below the minimum
// the same server gives, is refused, never used.
var DIFIC_PISO = 8, DIFIC_TETO = 48;
function dificMinValida(v) {
  return Number.isInteger(v) && v >= DIFIC_PISO && v <= DIFIC_TETO;
}
// (not dificuldadeValida: the official bundle now has its own, 8..64 and one argument, which as a
// later top-level var would silently replace a function of that name)
function dificuldadeNativaValida(v, dificMin) {
  return Number.isInteger(v) && v >= Math.max(DIFIC_PISO, dificMin) && v <= DIFIC_TETO;
}
// The grace the server gives the minute that just ended, in seconds (regras.toleranciaS: GRACA_S,
// 10 by default): a number from 0 up (more than 60 acts as 60 at the server); anything else is null.
function toleranciaDoServidor(regras) {
  const v = regras !== null && typeof regras === "object" ? regras.toleranciaS : undefined;
  return typeof v === "number" && Number.isFinite(v) && v >= 0 ? Math.min(60, v) : null;
}
// A reply to a share upload is used only when it is an object whose counts are whole numbers from 0
// to the number of shares sent; anything else (null, a number, a list, missing, non-numeric or
// too-large counts) is a failed upload. The miner count is optional: missing or null is no count.
// So is tTravado (the difficulty the server holds this address to), but when it is there it must
// be one the server can give (dificuldadeNativaValida), or the reply is not understood.
function contagemValida(v) {
  return Number.isSafeInteger(v) && v >= 0;
}
function respostaEnvioValida(r, enviadas, dificMin) {
  return r !== null && typeof r === "object" && !Array.isArray(r) && contagemValida(r.aceitos) &&
    contagemValida(r.recusados) && r.aceitos + r.recusados <= enviadas &&
    (r.mineradores === undefined || r.mineradores === null || contagemValida(r.mineradores)) &&
    (r.tTravado === undefined || r.tTravado === null || dificuldadeNativaValida(r.tTravado, dificMin));
}
// text from the server, made safe to print: no control characters (C0, DEL, C1), no invisible
// format characters (bidi overrides and isolates, zero-width marks), no line or paragraph
// separators, no lone surrogates, no more than 2 combining marks in a row; at most 200 characters
var INSEGURO = /[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}]/gu, MARCAS_DEMAIS = /(\p{M}{2})\p{M}+/gu;
function textoSeguro(s) {
  return Array.from(String(s).slice(0, 400).replace(INSEGURO, "?").replace(MARCAS_DEMAIS, "$1")).slice(0, 200).join("");
}
// An amount from the server (in wei) is formatted only when it is text of 1 to 40 decimal digits or
// a whole number from 0 to 2^53 - 1; anything else is shown as "?", so one odd amount does not lose
// the whole balance line. (The 2026-12-07 official formatter froze the miner on a long amount; the
// 2026-12-11 one is linear.)
function quantiaValida(v) {
  return typeof v === "string" ? /^[0-9]{1,40}$/.test(v) : Number.isSafeInteger(v) && v >= 0;
}
// A minute number from the server: a whole number, or text of digits that is one.
function minutoDoServidor(v) {
  if (Number.isSafeInteger(v)) return v;
  if (typeof v === "string" && /^[0-9]{1,16}$/.test(v) && Number.isSafeInteger(Number(v))) return Number(v);
  return null;
}
// Reads a reply to /api/estado. The official "mining has not started yet" reply (an object with no
// challenge - null, missing or empty - or a negative minute, the official miner's own test) gives
// { naoComecou: true }: the official wait, no "not understood" warning. Otherwise it is used only
// when it is an object with a whole-number minute (or digits as text), a challenge of 64 hex digits
// and a minimum difficulty (dificMin, which the public server sends in every reply) from 8 to 48,
// and a difficulty t that, when given, is a whole number from that minimum to 48 (missing or null:
// an older server, and the miner picks t as the official one does). Anything else (null, text, a
// list, a missing minute, a bad challenge, a bad difficulty) gives a string saying what is wrong: a
// failed request, one warning, asked again 5 s later. A dificMin, when given, is checked in the
// not-started reply too.
function lerEstado(e) {
  if (e === null || typeof e !== "object" || Array.isArray(e)) return "it is not an object";
  const minuto = minutoDoServidor(e.minuto);
  const temDificMin = e.dificMin !== undefined;
  if (temDificMin && !dificMinValida(e.dificMin)) return `its minimum difficulty is not a whole number from ${DIFIC_PISO} to ${DIFIC_TETO}`;
  const tolerancia = toleranciaDoServidor(e.regras);
  if (!e.desafio || minuto !== null && minuto < 0) return { naoComecou: true, minuto, dificMin: temDificMin ? e.dificMin : null, t: null, tolerancia };
  if (minuto === null) return "its minute is not a whole number";
  if (typeof e.desafio !== "string" || !/^(0x)?[0-9a-fA-F]{64}$/.test(e.desafio)) return "its challenge is not 64 hex digits";
  if (!temDificMin) return "it has no minimum difficulty";
  const t = e.t === undefined || e.t === null ? null : e.t;
  if (t !== null && !dificuldadeNativaValida(t, e.dificMin)) return `its difficulty is not a whole number from its minimum (${e.dificMin}) to ${DIFIC_TETO}`;
  return { naoComecou: false, minuto, dificMin: e.dificMin, t, tolerancia };
}
// The wait before the next state request, from the server's "seconds left in this minute": kept
// within 1 s .. 65 s, and 5 s when it is not a number, so no value can make the miner ask many
// times a second (a negative, NaN or huge delay fires at once in Node.js) or stop asking.
function atrasoDoServidor(s) {
  const n = typeof s === "number" ? s : typeof s === "string" && s.trim() !== "" ? Number(s) : NaN;
  if (!Number.isFinite(n)) return 5e3;
  return Math.min(65e3, Math.max(1e3, n * 1e3 + 300));
}
// The seconds left in a minute, used to time when its shares go stale. The public server sends a
// whole number from 1 to 60; anything that is not a number from 0 up counts as 60, so a bad value can
// only make the miner keep a minute's shares longer, never drop them sooner.
function segundosAteOFim(s) {
  const n = typeof s === "number" ? s : typeof s === "string" && s.trim() !== "" ? Number(s) : NaN;
  return Number.isFinite(n) && n >= 0 ? n : 60;
}

// ---- main thread: every request to the server goes through buscarRede ----
// Redirects are never followed (the address and the shares go only to the server that was set), and
// each endpoint is asked at most once a second: always for a GET, and for a POST after a failed
// request or a reply that was not understood, whatever the server says.
// Each reply is read whole here, before anything else sees it: at most limiteBytes (a larger one is
// refused unread, by its Content-Length or by counting while it arrives), and within prazoMs of the
// start of the request, the headers and the whole body together (a reply that starts and then
// stalls is a failed request, so the miner asks again instead of waiting minutes).
var INTERVALO_REDE_MS = 1e3;
var LIMITE_ESTADO_BYTES = 64 * 1024, LIMITE_ENVIO_BYTES = 256 * 1024, PRAZO_ESTADO_MS = 20e3;
var pontosRede = /* @__PURE__ */ new Map(), redirecionamentoAvisado = /* @__PURE__ */ new Set();
var grandeAvisado = /* @__PURE__ */ new Set();
function estadoPonto(ponto) {
  let s = pontosRede.get(ponto);
  if (!s) pontosRede.set(ponto, s = { proximo: 0, falhando: false });
  return s;
}
// the last request to this endpoint failed, or its reply was not understood
function falhaRede(ponto) {
  const s = estadoPonto(ponto);
  s.falhando = true;
  s.proximo = Math.max(s.proximo, agoraMono() + INTERVALO_REDE_MS);
}
function corpoGrande(ponto, limiteBytes) {
  const kib = Math.round(limiteBytes / 1024);
  if (!grandeAvisado.has(ponto)) {
    grandeAvisado.add(ponto);
    console.error(`graominer: the server's reply to ${ponto} was larger than ${kib} KiB; refused unread (this miner reads at most ${kib} KiB there)`);
  }
  const e = new Error(`the server's reply was larger than ${kib} KiB; refused`);
  e.grande = true;
  return e;
}
// Returns { ok, status, headers, json() } with the body already read; throws on a failed request.
async function buscarRede(ponto, url, opcoes, limiteBytes = LIMITE_ESTADO_BYTES, prazoMs = PRAZO_ESTADO_MS) {
  const s = estadoPonto(ponto), agora = agoraMono(), inicio = Math.max(agora, s.proximo);
  // the next start is reserved now, so requests that wait together still go one a second
  if (s.falhando || !opcoes || (opcoes.method || "GET") === "GET") s.proximo = inicio + INTERVALO_REDE_MS;
  if (inicio > agora) await dormir(inicio - agora);
  // The deadline does not rest on the abort signal alone: once a garbage collection has run, Node's
  // fetch can ignore it, and a stalled reply then waits minutes. Each wait races the deadline, and at
  // the deadline the body is also cancelled (which closes the connection).
  const ctl = new AbortController();
  let leitor = null, vencido = false, falhar = null;
  const prazo = new Promise((_, rej) => { falhar = rej; });
  prazo.catch(() => {});
  const largar = () => {
    try { ctl.abort(); } catch {}
    if (leitor) leitor.cancel().catch(() => {});
  };
  const relogio = setTimeout(() => {
    vencido = true;
    falhar(new Error("deadline"));
    largar();
  }, prazoMs);
  let r = null;
  try {
    const pedido = fetch(url, { ...opcoes, redirect: "error", signal: ctl.signal });
    // a reply that comes after the deadline is dropped unread
    pedido.then((x) => { if (vencido && x.body && !x.body.locked) x.body.cancel().catch(() => {}); }, () => {});
    try {
      r = await Promise.race([pedido, prazo]);
    } catch (e) {
      if (!vencido && /redirect/i.test(String(e && e.cause && e.cause.message))) {
        if (!redirecionamentoAvisado.has(ponto)) {
          redirecionamentoAvisado.add(ponto);
          console.error(`graominer: the server answered ${ponto} with a redirect; refused (this miner never follows redirects)`);
        }
        const x = new Error("the server answered with a redirect, which this miner refuses");
        x.redirecionamento = "3xx";   // the official semConexao names it
        throw x;
      }
      throw e;
    }
    if (Number(r.headers.get("content-length")) > limiteBytes) throw corpoGrande(ponto, limiteBytes);
    const partes = [];
    if (r.body) {
      leitor = r.body.getReader();
      let total = 0;
      for (;;) {
        const { done, value } = await Promise.race([leitor.read(), prazo]);
        if (vencido) throw new Error("deadline");   // a cancelled body ends as if complete: not a reply
        if (done) break;
        total += value.byteLength;
        if (total > limiteBytes) throw corpoGrande(ponto, limiteBytes);
        partes.push(value);
      }
    }
    const dec = new TextDecoder();
    const texto = partes.map((p) => dec.decode(p, { stream: true })).join("") + dec.decode();
    if (r.ok) s.falhando = false;
    else falhaRede(ponto);
    return { ok: r.ok, status: r.status, headers: r.headers, json: async () => JSON.parse(texto) };
  } catch (e) {
    falhaRede(ponto);
    if (vencido) {
      const x = new Error(`no answer in ${Math.round(prazoMs / 1e3)} s`);
      x.semResposta = true;   // the server may or may not have acted on the request
      throw x;
    }
    // a reply refused or failed part-way: drop the connection, read nothing more
    largar();
    if (!leitor && r && r.body && !r.body.locked) r.body.cancel().catch(() => {});
    throw e;
  } finally {
    clearTimeout(relogio);
  }
}
// A closed terminal (EIO) or a reader that went away (EPIPE) must never stop the miner: output is
// best effort, and a stop still sends the last shares. (console.log already swallows an error
// thrown while writing; these catch the ones reported later as an 'error' event.)
if (import_node_worker_threads.isMainThread) for (const s of [process.stdout, process.stderr]) s.on("error", () => {});
function inteiroDoAmbiente(nome, padrao, min, max) {
  const v = process.env[nome];
  if (v === undefined || v === "") return padrao;
  if (!/^[0-9]{1,15}$/.test(v)) return null;
  const n = Number(v);
  return n >= min && n <= max ? n : null;
}
var LOTE_NATIVO = inteiroDoAmbiente("GRAO_LOTE", 4194304, 1, LOTE_MAX_NATIVO);
// A batch with no answer after its deadline = a stuck hasher. Until a hasher has answered once, its
// speed is unknown (and its first batch includes its start-up), so the deadline is fixed: 10 min,
// plus 2 s per million nonces so a big batch on a slow CPU (down to 500,000 nonces a second) is
// never taken for a stall. After that it follows the hasher's own speed: PISO_NATIVO_MS (1 min)
// plus FOLGA_NATIVO (10) times what the batch would take at the slowest speed that hasher has shown
// over its answered batches (each timed from its request to its answer), never more than the fixed
// one. So a hung GPU hasher doing ~1 s batches is noticed after about 70 s, not after an hour or
// more; its first batch counts too, so a slow start-up (say 30 s on a 1 s batch) makes that minutes.
var PRAZO_NATIVO_MS = 600e3 + (LOTE_NATIVO || 0) * 2e-3;
var PISO_NATIVO_MS = 60e3, FOLGA_NATIVO = 10;
function prazoNativo(n, quantos) {
  if (!(n.msPorNonce >= 0 && Number.isFinite(n.msPorNonce))) return PRAZO_NATIVO_MS;
  return Math.min(PRAZO_NATIVO_MS, PISO_NATIVO_MS + FOLGA_NATIVO * quantos * n.msPorNonce);
}
// a batch of quantos nonces was answered gasto ms after it was asked for: keep the slowest speed
function notarVelocidade(n, quantos, gasto) {
  const v = gasto / quantos;
  if (!Number.isFinite(v) || v < 0) return;   // a clock that cannot be trusted teaches nothing
  n.msPorNonce = n.msPorNonce === null ? v : Math.max(n.msPorNonce, v);
}
function verificarAmbienteNativo() {
  const erros = [];
  if (LOTE_NATIVO === null) erros.push(`GRAO_LOTE must be a whole number from 1 to ${LOTE_MAX_NATIVO} (nonces per batch)`);
  if (inteiroDoAmbiente("GRAO_UPLOADS_PER_MIN", 60, 1, 100) === null) erros.push("GRAO_UPLOADS_PER_MIN must be a whole number from 1 to 100 (share uploads a minute)");
  if (inteiroDoAmbiente("GRAO_TRABALHADORES", 1, 1, 256) === null) erros.push("GRAO_TRABALHADORES must be a whole number from 1 to 256 (worker threads)");
  const d = process.env.GRAO_DUTY;
  if (d !== undefined && d !== "" && !(/^[0-9]{0,3}(\.[0-9]{1,6})?$/.test(d) && Number(d) >= 0.05 && Number(d) <= 1)) erros.push("GRAO_DUTY must be a number from 0.05 to 1");
  if (erros.length) {
    for (const e of erros) console.error("graominer: " + e);
    process.exit(2);
  }
  if (PRAZO_NATIVO_MS > 3600e3) console.error(`graominer: note: with GRAO_LOTE=${LOTE_NATIVO}, a hasher that hangs on its first batch is noticed only after ${(PRAZO_NATIVO_MS / 3600e3).toFixed(1)} hours (later batches: after 1 min plus 10 times this batch's time at the slowest speed seen so far)`);
}

// ---- main thread: one failure stops the whole miner ----
var codigoSaidaNativo = 0, paradaGraciosa = null, filhosNativos = /* @__PURE__ */ new Set();
var relatorParada = null;   // set by the client: says what was left unconfirmed or unsent at a stop
function pararPorFalha(motivo) {
  if (codigoSaidaNativo) return;
  codigoSaidaNativo = 1;
  process.exitCode = 1;
  console.error(`graominer stopped: ${motivo}. Sending the shares already found, then exiting.`);
  setTimeout(() => {   // backstop: the server may never answer
    if (relatorParada) relatorParada();
    process.exit(1);
  }, 5e3);
  if (paradaGraciosa) paradaGraciosa();
  else process.exit(1);
}
// The hashers' process groups, signalled whatever way the miner exits: SIGTERM, a short grace, then
// SIGKILL for any group still there (a hasher that ignores SIGTERM, or one that started others).
function grupoVivo(pid) {
  try {
    process.kill(-pid, 0);
    return true;
  } catch (e) {
    return e.code === "EPERM";
  }
}
if (import_node_worker_threads.isMainThread) process.on("exit", () => {
  const grupos = [...filhosNativos];
  for (const pid of grupos) {
    try { process.kill(-pid, "SIGTERM"); } catch {}
  }
  const espera = new Int32Array(new SharedArrayBuffer(4)), ate = agoraMono() + 300;
  while (grupos.some(grupoVivo) && agoraMono() < ate) Atomics.wait(espera, 0, 0, 10);
  for (const pid of grupos) {
    try { process.kill(-pid, "SIGKILL"); } catch {}
  }
});

// ---- main thread: share-upload limit ----
// Strict: the server sees an upload at some moment between its start and its end, so a place is
// free again only JANELA_ENVIO_MS after the END of the upload that used it. Then no 60 s window at
// the server can ever hold more than porMinuto uploads, whatever the network delays.
function criarLimiteEnvio(porMinuto) {
  const usadas = [];   // { fim: when that upload ended, or null while it runs }
  let fila = Promise.resolve(), pausaAte = 0, recuo = 60e3, parando = false;
  async function esperarVez() {
    for (;;) {
      const agora = agoraMono();
      for (let i = usadas.length - 1; i >= 0; i--) {
        if (usadas[i].fim !== null && agora - usadas[i].fim >= JANELA_ENVIO_MS) usadas.splice(i, 1);
      }
      let espera = pausaAte - agora;
      if (usadas.length >= porMinuto) {
        const livres = usadas.filter((x) => x.fim !== null).map((x) => x.fim + JANELA_ENVIO_MS - agora);
        espera = Math.max(espera, livres.length ? Math.min(...livres) : 1e3);
      }
      if (espera <= 0) {
        const vaga = { fim: null };
        usadas.push(vaga);
        return vaga;
      }
      if (parando) return null;
      await dormir(Math.min(espera, 1e3));
    }
  }
  return {
    // a place for one upload now; null when stopping and it would have to wait
    vez() {
      const p = fila.then(esperarVez);
      fila = p.catch(() => {});
      return p;
    },
    // the upload was not made after all: give its place back
    devolver(vaga) {
      const i = usadas.indexOf(vaga);
      if (i >= 0) usadas.splice(i, 1);
    },
    // the upload has ended (answered or failed)
    feito(vaga) { vaga.fim = agoraMono(); },
    // "too many requests": wait Retry-After if given, else 1 min, doubling up to 5 min
    excesso(esperarS) {
      const ms = Math.min(600e3, Math.max(recuo, (Number(esperarS) || 0) * 1e3));
      pausaAte = Math.max(pausaAte, agoraMono() + ms);
      recuo = Math.min(recuo * 2, 300e3);
      return ms;
    },
    ok() { recuo = 60e3; },
    parar() { parando = true; }
  };
}

// ---- worker thread: the native hasher process ----
var nativo = null, nativoFalhou = false;
function sinalizarGrupo(n, sinal) {
  if (!n.p || !n.p.pid) return;
  try { process.kill(-n.p.pid, sinal); } catch {}
}
function falhaNativa(motivo) {
  if (nativoFalhou) return;
  nativoFalhou = true;
  const n = nativo;
  if (n) {
    n.parando = true;
    for (const x of n.espera) clearTimeout(x.relogio);
    sinalizarGrupo(n, "SIGKILL");
  }
  import_node_worker_threads.parentPort.postMessage({ tipo: "nativo-falhou", motivo });
}
function pararNativo() {
  const n = nativo;
  nativo = null;
  if (!n) return;
  n.parando = true;
  for (const x of n.espera) clearTimeout(x.relogio);
  n.espera.length = 0;
  sinalizarGrupo(n, "SIGTERM");
  n.matar = setTimeout(() => sinalizarGrupo(n, "SIGKILL"), GRACA_NATIVO_MS);
}
function iniciarNativo() {
  const n = { p: null, espera: [], buf: "", parando: false, matar: null, msPorNonce: null };
  let p;
  try {
    // detached: its own process group, so Ctrl+C reaches only the miner, which stops it in order;
    // GRAO_PARENT_WATCH=1: it stops by itself if the miner is killed outright
    p = import_child_nativo.spawn(HASHER_NATIVO, [], { stdio: ["pipe", "pipe", "inherit"], detached: true,
      env: { ...process.env, GRAO_PARENT_WATCH: "1" } });
  } catch (e) {
    falhaNativa(`could not start the hasher ${HASHER_NATIVO}: ${e.message}`);
    return null;
  }
  n.p = p;
  p.on("error", (e) => { if (!n.parando) falhaNativa(`could not run the hasher ${HASHER_NATIVO}: ${e.message}`); });
  p.on("exit", (c, sig) => {
    clearTimeout(n.matar);
    sinalizarGrupo(n, "SIGKILL");   // anything the hasher started goes with it
    if (p.pid) import_node_worker_threads.parentPort.postMessage({ tipo: "nativo-fim", pid: p.pid });
    if (!n.parando) falhaNativa(sig ? `the hasher was killed by signal ${sig}` : `the hasher exited with code ${c}`);
  });
  p.stdin.on("error", () => {});   // a broken pipe is reported by "exit"
  p.stdout.setEncoding("utf8");
  p.stdout.on("data", (d) => {
    let k;
    while ((k = d.indexOf("\n")) >= 0) {
      const l = n.buf + d.slice(0, k);
      n.buf = "";
      d = d.slice(k + 1);
      const x = n.espera.shift();
      if (!x) {
        if (!n.parando) falhaNativa("the hasher sent a reply nobody asked for");
        return;
      }
      clearTimeout(x.relogio);
      x.responder(l);
    }
    n.buf += d;
  });
  if (p.pid) import_node_worker_threads.parentPort.postMessage({ tipo: "nativo-pid", pid: p.pid });
  return n;
}
// Checks one reply: the right end of the range, every nonce inside it, in search order and only
// once, and every share re-hashed here with the official hasher. A string = what is wrong.
function lerRespostaNativa(l, hasher, t, lo0, hi0, quantos) {
  if (l.startsWith("ERR")) return "the hasher refused the request: " + l.slice(0, 200);
  const w = l.split(" ");
  if (w.length < 2 || w.some((x) => !/^[0-9]{1,20}$/.test(x))) return "the hasher sent a reply that is not understood: " + JSON.stringify(l.slice(0, 80));
  const M = 1n << 64n, inicio = BigInt(hi0) << 32n | BigInt(lo0), lote = BigInt(quantos);
  const lo = Number(w[0]), hi = Number(w[1]);
  if (lo > 4294967295 || hi > 4294967295 || (BigInt(hi) << 32n | BigInt(lo)) !== (inicio + lote) % M) return "the hasher reported the wrong end of the range";
  const achados = [];
  let antes = -1n;
  for (let i = 2; i < w.length; i++) {
    const n = BigInt(w[i]);
    const pos = (n - inicio + M) % M;
    if (n >= M || pos >= lote) return `the hasher reported a nonce outside the range (nonce ${n})`;
    if (pos === antes) return `the hasher reported the same nonce twice (nonce ${n})`;
    if (pos < antes) return `the hasher reported nonces out of order (nonce ${n})`;
    antes = pos;
    const [h0, h1] = hasher.hash(Number(n & 0xffffffffn) | 0, Number(n >> 32n) | 0);
    if (zerosIniciais(h0, h1) < t) return `the hasher reported a share that does not meet the difficulty (nonce ${n})`;
    achados.push(n);
  }
  return { lo, hi, achados, feitos: quantos };
}
// A batch is at most GRAO_LOTE nonces, and at most 2^(t+16), so the hasher is never asked for a
// batch expected to hold more than 65536 shares (about 1.4 MB of reply), whatever GRAO_LOTE is.
function tamanhoLote(t) {
  return Math.min(LOTE_NATIVO, 2 ** Math.min(36, t + 16));
}
function buscarNativo(tarefa) {
  return new Promise((res) => {
    if (nativoFalhou) return;   // the miner is stopping: never answers
    const t = tarefa.t, lo0 = tarefa.lo >>> 0, hi0 = tarefa.hi >>> 0;
    if (!/^[0-9a-fA-F]{64}$/.test(tarefa.desafioHex)) return falhaNativa("the server sent a challenge that is not 64 hex digits");
    if (!/^[0-9a-fA-F]{40}$/.test(tarefa.contaHex)) return falhaNativa("the address is not 40 hex digits");
    // the main thread passes on only a difficulty the server can give; anything else is a bug
    if (!Number.isInteger(t) || t < DIFIC_PISO || t > DIFIC_TETO) return falhaNativa(`asked to search at difficulty ${t}, outside ${DIFIC_PISO}..${DIFIC_TETO}`);
    const quantos = tamanhoLote(t);
    if (!nativo) nativo = iniciarNativo();
    const n = nativo;
    if (!n) return;
    const x = { relogio: null, responder: null }, prazo = prazoNativo(n, quantos), pedido = agoraMono();
    x.relogio = setTimeout(() => { if (!n.parando) falhaNativa(`the hasher gave no answer in ${Math.round(prazo / 1e3)} s`); }, prazo);
    x.responder = (l) => {
      notarVelocidade(n, quantos, agoraMono() - pedido);
      const r = lerRespostaNativa(l, tarefa.hasher, t, lo0, hi0, quantos);
      if (typeof r === "string") falhaNativa(r);
      else res(r);
    };
    n.espera.push(x);
    n.p.stdin.write(`${tarefa.desafioHex} ${tarefa.contaHex} ${t} ${lo0} ${hi0} ${quantos}\n`);
  });
}
'''.replace("__HASHER__", json.dumps(hasher))

# The official upload function, replaced whole (the bundle is pinned, so this text is fixed).
SEND_START = "  async function enviarPendentes(minuto) {\n"
SEND_END = "  async function novoMinuto() {\n"
SEND = r'''  // native search: uploads go through limiteEnvio (GRAO_UPLOADS_PER_MIN, default 60 a minute,
  // and a pause after "too many requests"). A share is dropped (and counted) instead of being uploaded
  // late: once the server has called its minute closed ("minuto encerrado"); once the next minute has
  // been open longer than the grace the server publishes (regras.toleranciaS) plus MARGEM_TOLERANCIA_MS,
  // timed from the minute's end as this miner saw it (its state reply's seconds-left counted from when
  // the reply ARRIVED, so never earlier than the server's own end, and the server takes a share only
  // when it arrives in that minute or within the grace after it); and, as a backstop that also covers a
  // server that publishes no grace, once it is more than VALIDADE_SHARE_MS (2 min) old or its minute
  // ended more than 2 min ago.
  // An upload with no whole answer in PRAZO_ENVIO_MS (30 s) is no longer waited for: the rest of the
  // shares go on. From that point its shares are never queued again, whatever comes later: the server
  // may already have them (it takes an upload in before it answers, and a second copy would only be
  // refused as a duplicate). A later answer, within PRAZO_ENVIO_MAX_MS (120 s), is counted as usual;
  // a later failure, or no answer by then, leaves them of unknown fate, counted and said. Before the
  // 30 s point a failure (no connection, a reset, an error status) is retried, as in the official
  // miner. A reply that is not understood may follow an upload the server did take, so its shares
  // are sent once more at most, then dropped and counted. An upload's place in the limit is held
  // until it ends, then for the full window, like any other upload.
  async function enviarComPrazo(corpo) {
    const r = await buscarRede("/api/shares", api + "/api/shares", { method: "POST",
      headers: { "content-type": "application/json" }, body: JSON.stringify(corpo) }, LIMITE_ENVIO_BYTES, PRAZO_ENVIO_MAX_MS);
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      // the server's error text is only matched and printed (made safe), so 1000 characters are plenty
      const e = new Error(j && typeof j.erro === "string" ? j.erro.slice(0, 1000) : `HTTP ${r.status}`);
      e.status = r.status;
      e.esperarS = Number(r.headers.get("retry-after")) || 0;
      throw e;
    }
    return j;
  }
  // What the outcome of one upload ({ r } or { erro }) means, whenever it comes; tarde: it came after
  // the 30 s point. Gives the shares to queue again (none when it worked, the minute is closed, or
  // their fate is unknown).
  function incerto(lote, motivo) {
    semResposta += lote.length;
    est.erro = `share upload: ${motivo}; its ${lote.length} share(s) were not confirmed and are not sent again, as the server may have them (${semResposta} of unknown fate since start)`;
    return [];
  }
  function resultadoEnvio(minuto, lote, x, tarde) {
    let erro = x.erro || null;
    const r = x.r;
    let naoEntendida = false;
    if (!erro && !respostaEnvioValida(r, lote.length, est.dificMin)) {
      erro = new Error("the server's reply was not understood");
      naoEntendida = true;
      falhaRede("/api/shares");
    }
    if (!erro) {
      limiteEnvio.ok();
      est.aceitos += r.aceitos;
      est.recusados += r.recusados;
      if (r.tTravado !== undefined && r.tTravado !== null && r.tTravado !== tDoMinuto.get(minuto)) {
        tDoMinuto.set(minuto, r.tTravado);
        tCombinado = r.tTravado;
        tCombinadoAte = Date.now() + 10 * 6e4;
        if (minuto === est.minuto && desafioAtual) {
          est.t = r.tTravado;
          desafioAtual = { ...desafioAtual, t: r.tTravado };
          for (const w of ws) w.enviar(desafioAtual);
        }
      }
      if (minuto === est.minuto) {
        est.sharesMinuto += r.aceitos;
        if (contagemValida(r.mineradores)) est.mineradoresAgora = r.mineradores;
      }
      est.erro = null;
      return [];
    }
    if (/minuto encerrado/.test(erro.message)) {
      aoLog(`shares do minuto ${minuto} chegaram tarde`);
      est.recusados += lote.length;
      encerrados.add(minuto);
      return [];
    }
    if (erro.status === 429 || /too many|muitas|demais|aguarde|wait a minute/i.test(erro.message)) {
      const ms = limiteEnvio.excesso(erro.esperarS);
      aoLog(`the server asked to slow down: share uploads paused for ${Math.round(ms / 1e3)} s`);
    }
    if (erro.semResposta) return incerto(lote, `no answer in ${Math.round(PRAZO_ENVIO_MAX_MS / 1e3)} s`);
    const motivo = textoSeguro(erro.message + (erro.cause ? " / " + (erro.cause.code || erro.cause.message) : ""));
    if (tarde) return incerto(lote, `failed after ${Math.round(PRAZO_ENVIO_MS / 1e3)} s (${motivo})`);
    if (naoEntendida) {
      const outra = lote.filter((y) => !y.naoEntendida);
      const fora = lote.length - outra.length;
      for (const y of outra) y.naoEntendida = true;
      if (fora) {
        incerto(lote.filter((y) => y.naoEntendida && !outra.includes(y)), "the server's reply was not understood again");
        if (outra.length) est.erro += `; ${outra.length} other share(s) will be sent once more`;
        return outra;
      }
    }
    est.erro = "share upload failed, will retry: " + motivo;
    return lote;
  }
  // a problem with an upload is shown once, not again on every status update until the next one works
  function mostrarEnvio() {
    avisar();
    if (typeof est.erro === "string" && est.erro.startsWith("share upload")) est.erro = null;
  }
  // the uploads not yet answered or failed: { n: shares, feito: settles once its outcome is counted }
  const emVoo = /* @__PURE__ */ new Set();
  let paradaAte = null, achadasParando = 0, relatado = false;
  function voltar(minuto, lista) {
    if (lista.length) pendentes.set(minuto, (pendentes.get(minuto) || []).concat(lista));
  }
  async function enviarPendentes(minuto) {
    const l = pendentes.get(minuto);
    if (!l || !l.length) return;
    pendentes.delete(minuto);
    let velhas = 0, i = 0;
    const vencido = (agora) => encerrados.has(minuto) || agora - (fimDoMinuto.get(minuto) ?? Infinity) >
      (toleranciaS === null ? VALIDADE_SHARE_MS : toleranciaS * 1e3 + MARGEM_TOLERANCIA_MS);
    while (i < l.length) {
      if (vencido(agoraMono())) break;
      // stopping and out of time: keep the shares (reported at stop)
      const vaga = paradaAte !== null && agoraMono() >= paradaAte ? null : await limiteEnvio.vez();
      const agora = agoraMono();
      if (vencido(agora)) {
        if (vaga) limiteEnvio.devolver(vaga);
        break;
      }
      if (!vaga) {
        // stopping, and the limit or the time left does not allow this upload: keep the shares
        voltar(minuto, l.slice(i));
        i = l.length;
        break;
      }
      const lote = [];
      while (i < l.length && lote.length < 64) {
        const x = l[i++];
        if (agora - x.em > VALIDADE_SHARE_MS) velhas++;
        else lote.push(x);
      }
      if (!lote.length) {
        limiteEnvio.devolver(vaga);
        continue;
      }
      const inicio = agoraMono();
      const fim = enviarComPrazo({ conta, minuto, t: tDoMinuto.get(minuto), nonces: lote.map((x) => x.n) })
        .then((r) => ({ r }), (e) => ({ erro: e instanceof Error ? e : new Error(String(e)) }))
        .then((x) => {
          limiteEnvio.feito(vaga);
          return x;
        });
      let pronto = null;
      const voo = { n: lote.length, feito: new Promise((ok) => { pronto = ok; }) };
      emVoo.add(voo);
      let relogio = null;
      // when stopping, the next upload is not held back for this one's answer: the answers are all
      // waited for together at the end (esperarRespostas), and nothing is retried after a stop
      const x = paradaAte !== null ? null
        : await Promise.race([fim, new Promise((ok) => { relogio = setTimeout(ok, PRAZO_ENVIO_MS, null); })]);
      clearTimeout(relogio);
      if (x === null) {
        // no answer yet: not waited for here any more; its outcome is handled when it comes
        if (agoraMono() - inicio >= PRAZO_ENVIO_MS) {
          est.erro = `share upload: no answer in ${Math.round(PRAZO_ENVIO_MS / 1e3)} s; its ${lote.length} share(s) will not be sent again, as the server may have them (an answer within ${Math.round(PRAZO_ENVIO_MAX_MS / 1e3)} s still counts)`;
          mostrarEnvio();
        }
        fim.then((y) => {
          emVoo.delete(voo);
          voltar(minuto, resultadoEnvio(minuto, lote, y, agoraMono() - inicio >= PRAZO_ENVIO_MS));
          mostrarEnvio();
          pronto();
        });
        continue;
      }
      emVoo.delete(voo);
      pronto();
      const de_novo = resultadoEnvio(minuto, lote, x, false);
      if (de_novo.length) {
        voltar(minuto, de_novo.concat(l.slice(i)));
        i = l.length;
      }
    }
    if (i < l.length) velhas += l.length - i;
    if (velhas) {
      descartadas += velhas;
      aoLog(`dropped ${velhas} stale share(s) for minute ${minuto}: the server no longer accepts them (${descartadas} dropped since start)`);
    }
    mostrarEnvio();
  }
  // at a stop: wait for the answers still to come, until paradaAte at most
  async function esperarRespostas() {
    const resta = paradaAte - agoraMono();
    const feitos = [...emVoo].map((v) => v.feito);
    if (feitos.length && resta > 0) await Promise.race([Promise.allSettled(feitos), dormir(resta)]);
  }
  // at a stop, once: what was sent but never answered, and what was never sent
  function relatarParada() {
    if (relatado) return;
    relatado = true;
    const voos = [...emVoo], n = voos.reduce((s, v) => s + v.n, 0);
    if (n) aoLog(`${n} share(s) in ${voos.length} upload(s) sent but not confirmed: the server had not answered when the miner stopped`);
    const resto = [...pendentes.values()].reduce((s, l) => s + l.length, 0);
    if (resto) aoLog(`${resto} share(s) not sent at stop: the upload limit, the server or the time left did not allow it`);
    if (achadasParando) aoLog(`${achadasParando} share(s) found after the stop began were not sent`);
  }
  relatorParada = relatarParada;
'''

EDITS = [
    # worker side: the native hasher instead of the JavaScript one
    ("// comum/trabalhador.js\n", "// comum/trabalhador.js\n" + NATIVE),
    ("const r = tarefa.hasher.buscar(tarefa.lo, tarefa.hi, LOTE, tarefa.t);",
     "const r = await buscarNativo(tarefa);"),
    ('enviar({ tipo: "lote", minuto: tarefa.minuto, achados: r.achados.map(String), feitos: LOTE, ms: gasto });',
     'enviar({ tipo: "lote", minuto: tarefa.minuto, achados: r.achados.map(String), feitos: r.feitos, ms: gasto });'),
    # keep the JavaScript hasher too: it re-checks every share the native one reports
    ("hasher: criarHasher(hexParaBytes(msg.desafio), hexParaBytes(msg.conta)),",
     "hasher: criarHasher(hexParaBytes(msg.desafio), hexParaBytes(msg.conta)),\n"
     "        desafioHex: String(msg.desafio).replace(/^0x/, \"\"), contaHex: String(msg.conta).replace(/^0x/, \"\"),"),
    ('    } else if (msg.tipo === "parar") {\n      ativo = false;\n',
     '    } else if (msg.tipo === "parar") {\n      ativo = false;\n      pararNativo();\n'),
    # main side: worker messages about the hasher; any worker failure stops the miner
    ('w.on("message", aoMensagem);',
     'w.on("message", (m) => {\n'
     '        if (m && m.tipo === "nativo-falhou") return pararPorFalha(m.motivo);\n'
     '        if (m && m.tipo === "nativo-pid") return void filhosNativos.add(m.pid);\n'
     '        if (m && m.tipo === "nativo-fim") return void filhosNativos.delete(m.pid);\n'
     '        aoMensagem(m);\n'
     '      });'),
    ('w.on("error", (e) => console.error(t("trabalhador falhou:", "worker failed:"), e.message));',
     'w.on("error", (e) => pararPorFalha("a worker thread failed: " + e.message));'),
    ("async function principal() {\n", "async function principal() {\n  verificarAmbienteNativo();\n"),
    # a normal stop (Ctrl+C, SIGTERM, or SIGHUP when the terminal closes) waits at most 30 s for the
    # server; the exit code is 1 when a failure started the stop
    ('    saindo = true;\n',
     '    saindo = true;\n'
     '    setTimeout(() => {\n'
     '      if (relatorParada) relatorParada();\n'
     '      console.error("graominer: the server did not answer in time; exiting without waiting any longer");\n'
     '      process.exit(codigoSaidaNativo);\n'
     '    }, 30e3);\n'),
    ('    process.exit(0);\n  };\n  process.on("SIGINT", sair);',
     '    process.exit(codigoSaidaNativo);\n  };\n  paradaGraciosa = sair;\n  process.on("SIGHUP", sair);\n  process.on("SIGINT", sair);'),
    ("console.log(t(`Gr\\xE3o | minerando para ${conta}`, `GRAO | mining for ${conta}`));",
     "console.log(t(`Gr\\xE3o | minerando para ${conta} (busca nativa)`, `GRAO | mining for ${conta} (native search)`));"),
    # GRAO_TRABALHADORES / GRAO_DUTY: a fixed worker count (one worker per GPU) and duty. Each one
    # unset keeps the official light/medium/max value (duty 1 when only the worker count is set).
    ("function modoParaConfig(modo) {\n",
     "function modoParaConfig(modo) {\n"
     "  const oficial = modoParaConfigOficial(modo), tr = process.env.GRAO_TRABALHADORES, du = process.env.GRAO_DUTY;\n"
     "  return { trabalhadores: tr ? Number(tr) : oficial.trabalhadores, duty: du ? Number(du) : tr ? 1 : oficial.duty };\n"
     "}\n"
     "function modoParaConfigOficial(modo) {\n"),
    # uploads: limit, back-off, stale shares dropped
    ("const tDoMinuto = /* @__PURE__ */ new Map();\n",
     "const tDoMinuto = /* @__PURE__ */ new Map();\n"
     "  const fimDoMinuto = /* @__PURE__ */ new Map(), encerrados = /* @__PURE__ */ new Set();\n"
     "  const limiteEnvio = criarLimiteEnvio(inteiroDoAmbiente(\"GRAO_UPLOADS_PER_MIN\", 60, 1, 100) || 60);\n"
     "  let descartadas = 0, semResposta = 0, toleranciaS = null;\n"
     "  const cheios = /* @__PURE__ */ new Set();\n"),
    # the server is not trusted: every request goes through buscarRede (no redirects, at most one a
    # second per endpoint after a failure, one a second for a GET), a state reply of the wrong shape
    # is a failed request instead of a crash, and its seconds-left is clamped before it sets a timer
    # (pedir is used only for the state request once enviarPendentes is replaced)
    ("    const r = await fetch(api + caminho, { redirect: \"manual\", ...corpo ? { method: \"POST\", headers: { \"content-type\": \"application/json\" }, body: JSON.stringify(corpo) } : { signal: AbortSignal.timeout?.(2e4) } });\n"
     "    if (r.type === \"opaqueredirect\" || r.status >= 300 && r.status < 400) {\n"
     "      const e = new Error(\"redirecionamento\");\n"
     "      e.redirecionamento = r.status || \"3xx\";\n"
     "      throw e;\n"
     "    }\n",
     "    const r = await buscarRede(caminho.replace(/\\?.*$/, \"\"), api + caminho, corpo ? { method: \"POST\", headers: { \"content-type\": \"application/json\" }, body: JSON.stringify(corpo) } : {}, LIMITE_ESTADO_BYTES, PRAZO_ESTADO_MS);\n"),
    ("      const r = await fetch(`${api}/api/conta/${conta.toLowerCase()}`, { redirect: \"manual\", signal: AbortSignal.timeout(2e4) });\n",
     "      const r = await buscarRede(\"/api/conta\", `${api}/api/conta/${conta.toLowerCase()}`, {}, LIMITE_ESTADO_BYTES, PRAZO_ESTADO_MS);\n"),
    # amounts: only 1 to 40 digits are formatted (else "?")
    ("var fmtGrao = (wei, casas) => {\n  const s = formatarGrao(wei, casas);\n",
     "var fmtGrao = (wei, casas) => {\n  if (!quantiaValida(wei)) return \"?\";\n  const s = formatarGrao(wei, casas);\n"),
    ("      e = await pedir(`/api/estado?conta=${conta}`);\n"
     "      if (!estadoValido(e)) throw new Error(\"resposta inv\\xE1lida\");\n"
     "      est.erro = null;\n"
     "    } catch (x) {\n"
     "      est.erro = semConexao(x);\n"
     "      avisar();\n"
     "      timerMinuto = setTimeout(novoMinuto, 5e3);\n"
     "      return;\n"
     "    }\n"
     "    est.dificMin = e.dificMin;\n",
     "      e = await pedir(`/api/estado?conta=${conta}`);\n"
     "    } catch (x) {\n"
     "      est.erro = semConexao(x);\n"
     "      avisar();\n"
     "      timerMinuto = setTimeout(novoMinuto, 5e3);\n"
     "      return;\n"
     "    }\n"
     "    const lido = lerEstado(e);\n"
     "    if (typeof lido === \"string\") {\n"
     "      falhaRede(\"/api/estado\");\n"
     "      est.erro = `the server's state reply was not understood (${lido}); asking again in 5 s`;\n"
     "      avisar();\n"
     "      est.erro = null;\n"
     "      timerMinuto = setTimeout(novoMinuto, 5e3);\n"
     "      return;\n"
     "    }\n"
     "    if (lido.minuto !== null) e.minuto = lido.minuto;\n"
     "    if (lido.naoComecou) e.desafio = null;   // the official not-started branch below\n"
     "    est.erro = null;\n"
     "    if (lido.dificMin !== null) est.dificMin = lido.dificMin;\n"
     "    toleranciaS = lido.tolerancia;\n"),
    # (the official esperaMs is close, but reads text as 5 s; atrasoDoServidor is kept)
    ("      timerMinuto = setTimeout(novoMinuto, esperaMs(e.segundosRestantes));\n      return;\n",
     "      timerMinuto = setTimeout(novoMinuto, atrasoDoServidor(e.segundosRestantes));\n      return;\n"),
    ("    avisar();\n    timerMinuto = setTimeout(novoMinuto, esperaMs(e.segundosRestantes));\n",
     "    avisar();\n    timerMinuto = setTimeout(novoMinuto, atrasoDoServidor(e.segundosRestantes));\n"),
    ("      est.t = Number.isInteger(e.t) ? e.t : escolherT();\n",
     "      est.t = lido.t !== null ? lido.t : escolherT();\n"),
    # the official now keeps at most MAX_SHARES_MINUTO shares a minute (the server takes no more
    # from one address); that is said once for the minute. Shares found after a stop began are counted
    # and not kept; each kept share carries when it was found (for the stale check)
    ("    const achados = msg.achados.slice(0, MAX_SHARES_MINUTO - n);\n",
     "    const achados = msg.achados.slice(0, MAX_SHARES_MINUTO - n);\n"
     "    if (est.rodando && achados.length < msg.achados.length && tDoMinuto.has(msg.minuto) && !cheios.has(msg.minuto)) {\n"
     "      cheios.add(msg.minuto);\n"
     "      aoLog(`minute ${msg.minuto}: ${MAX_SHARES_MINUTO} shares found, the most the server takes from one address in a minute; more found in this minute are not kept`);\n"
     "    }\n"),
    ("      l.push(...achados);",
     "      if (!est.rodando) {\n"
     "        achadasParando += achados.length;\n"
     "        return;\n"
     "      }\n"
     "      const em = agoraMono();\n"
     "      for (const x of achados) l.push({ n: x, em });"),
    ("      tDoMinuto.set(e.minuto, est.t);\n",
     "      tDoMinuto.set(e.minuto, est.t);\n"
     "      fimDoMinuto.set(e.minuto, agoraMono() + segundosAteOFim(e.segundosRestantes) * 1e3);\n"),
    ("      for (const m of tDoMinuto.keys()) if (m < e.minuto - 2) {\n        tDoMinuto.delete(m);\n        guardadas.delete(m);\n      }\n",
     "      for (const m of tDoMinuto.keys()) if (m < e.minuto - 2) {\n        tDoMinuto.delete(m);\n        guardadas.delete(m);\n      }\n"
     "      for (const m of fimDoMinuto.keys()) if (m < e.minuto - 10) {\n"
     "        fimDoMinuto.delete(m);\n        encerrados.delete(m);\n        cheios.delete(m);\n      }\n"),
    ("        if (est.minuto !== null) enviarPendentes(est.minuto);",
     "        for (const m of [...pendentes.keys()]) enviarPendentes(m);"),
    # the minute that just ended: its shares are sent at once, as in the official miner, and once more
    # 3 s later, for those its last batch found after the change - inside the server's grace (10 s on
    # the public server) rather than at the next 15 s round, when they would be too late
    ("      if (anterior !== null) enviarPendentes(anterior);\n",
     "      if (anterior !== null) {\n"
     "        enviarPendentes(anterior);\n"
     "        setTimeout(() => enviarPendentes(anterior), 3e3);\n"
     "      }\n"),
    ("      if (est.minuto !== null) await enviarPendentes(est.minuto);",
     "      limiteEnvio.parar();\n"
     "      paradaAte = agoraMono() + (codigoSaidaNativo ? PARADA_FALHA_MS : PARADA_ENVIO_MS);\n"
     "      for (const m of [...pendentes.keys()].sort((a, b) => a - b)) await enviarPendentes(m);   // oldest first\n"
     "      await esperarRespostas();\n"
     "      relatarParada();"),
]

# Every name the patch declares (at the top level of the bundle, and in the client where the upload
# function goes) must not appear anywhere in the official bundle: a second declaration of a name, in
# the same scope, replaces the first without a word (the 2026-12-11 bundle added a top-level
# dificuldadeValida that would have replaced ours with one that accepts other difficulties).
def declared_names(code, indent):
    names = set()
    for line in code.split("\n"):
        if not line.startswith(indent) or line[len(indent):len(indent) + 1] in (" ", "}"):
            continue
        body = re.sub(r"\s+//.*$", "", line[len(indent):])   # a comment after the code
        m = re.match(r"(?:async\s+)?function\s+([A-Za-z_$][\w$]*)", body)
        if m:
            names.add(m.group(1))
            continue
        m = re.match(r"(?:var|let|const)\s+(.*)$", body)
        if m:
            depth, cur = 0, ""
            for ch in m.group(1):   # split at the commas outside brackets: a, b = f(x, y), c
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                if ch == "," and depth == 0:
                    names.update(re.findall(r"^\s*([A-Za-z_$][\w$]*)", cur))
                    cur = ""
                else:
                    cur += ch
            names.update(re.findall(r"^\s*([A-Za-z_$][\w$]*)", cur))
    return names
mine = (declared_names(NATIVE, "") | declared_names(SEND, "  ")) - {"enviarPendentes"}
taken = sorted(x for x in mine if re.search(r"(?<![\w$])" + re.escape(x) + r"(?![\w$])", src))
if taken:
    fail("the official bundle already uses the name " + ", ".join(taken) + ", which the patch declares; "
         "refusing to patch it")

a, b = src.count(SEND_START), src.count(SEND_END)
if a != 1 or b != 1 or src.index(SEND_START) > src.index(SEND_END):
    fail("the official upload function was not found exactly once")
i, j = src.index(SEND_START), src.index(SEND_END)
src = src[:i] + SEND + src[j:]
for old, new in EDITS:
    n = src.count(old)
    if n != 1:
        fail(f"expected exactly one match, found {n}: {old[:60]!r}")
    src = src.replace(old, new)
# Checks on the result, so a request or a server-set timer the edits above missed stops the build:
# exactly one fetch (inside buscarRede, with its deadline), no other way of making a request, every
# timer that re-asks for the state uses a fixed 5 s or the clamped delay, and the official
# thousands-separator regex is gone.
problemas = []
if src.count("fetch(") != 1 or 'const pedido = fetch(url, { ...opcoes, redirect: "error", signal: ctl.signal });' not in src:
    problemas.append(f"expected exactly one fetch, inside buscarRede; found {src.count('fetch(')}")
if "(?=(\\d{3})+(?!\\d))" in src:
    problemas.append("the official thousands-separator regex is still there")
for x in ("node:http", "node:https", "node:net", 'require("http', 'require("https', "XMLHttpRequest", "WebSocket", "EventSource"):
    if x in src:
        problemas.append(f"the bundle has another way of making requests: {x}")
rearmes = src.count("setTimeout(novoMinuto,")
seguros = src.count("setTimeout(novoMinuto, 5e3)") + src.count("setTimeout(novoMinuto, atrasoDoServidor(e.segundosRestantes))")
if rearmes != 4 or seguros != rearmes:
    problemas.append(f"expected 4 state-request timers, all fixed or clamped; found {rearmes}, {seguros} safe")
if problemas:
    fail("refusing to write the patched miner: " + "; ".join(problemas))
# the marker line first (after a "#!" line, which must stay first)
if src.startswith("#!"):
    k = src.find("\n") + 1 or len(src)
    src = src[:k] + ("" if src[:k].endswith("\n") else "\n") + MARKER + "\n" + src[k:]
else:
    src = MARKER + "\n" + src
# never written through a symbolic link, and never over a copy of the official bundle
try:
    st = os.lstat(out_path)
except FileNotFoundError:
    st = None
except OSError as e:
    fail(f"could not check {out_path}: {e}")
if st is not None and stat.S_ISLNK(st.st_mode):
    fail(f"the output path {out_path} is a symbolic link; refusing to write through it")
if st is not None and stat.S_ISREG(st.st_mode) and st.st_size == len(raw):
    try:
        with open(out_path, "rb") as f:
            same_as_bundle = hashlib.sha256(f.read()).hexdigest() == OFFICIAL_SHA
    except OSError as e:
        fail(f"could not check {out_path}: {e}")
    if same_as_bundle:
        fail(f"the output path {out_path} holds a copy of the official bundle; refusing to overwrite it")
try:
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o666)
    with open(fd, "w", encoding="utf-8") as f:
        f.write(src)
except OSError as e:
    fail(f"could not write {out_path}: {e}")
print("wrote", out_path)
