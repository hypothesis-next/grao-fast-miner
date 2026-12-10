// graohash-metal - GRAO share search on a Mac's GPU (Metal). Unofficial; MIT licence, see LICENSE.
// Same stdin/stdout protocol as graohash.c:
//   in : <challenge hex 64> <address hex 40> <t 0..64> <lo 0..2^32-1> <hi 0..2^32-1> <count 0..2^36>
//   out: <next lo> <next hi> [every qualifying nonce, decimal u64, in search order ...]
//        or exactly one line "ERR <reason>" for a bad request (the process keeps answering).
// Same maths as the official miner: ONE sha256 over challenge(32) || address(20) || nonce(8, LE u64),
// share = at least t leading zero bits in the first 64 bits. One GPU thread per nonce; a dispatch
// never crosses a 2^32 carry, and its results are sorted, so nonces come out in the same order as
// the official JavaScript search (including the wrap from 2^64-1 to 0). If a dispatch finds more
// shares than the result buffer holds, that range is searched again in smaller pieces, so the
// reply always holds every share. A request line is at most 399 bytes before its newline; a longer
// line, or one holding a NUL byte, gets one ERR line. With GRAO_PARENT_WATCH=1 in its environment
// (the patched miner sets it), it stops within about a second, even in the middle of a batch, if
// the program that started it goes away (for example the miner is killed). Without it, it never
// stops by itself, so background and nohup use work.
// The shader is compiled at start from the source below (no Xcode project or metal tool needed).
// Build: swiftc -O -o graohash-metal graohash-metal.swift
import Foundation
import Metal

let K: [UInt32] = [
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2]
let IV: [UInt32] = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]

let shader = """
#include <metal_stdlib>
using namespace metal;
constant uint K[64] = {\(K.map { String($0) + "u" }.joined(separator: ","))};
constant uint IV[8] = {\(IV.map { String($0) + "u" }.joined(separator: ","))};
#define ROTR(x,n) rotate((x), (uint)(32 - (n)))
#define S0(a) (ROTR(a,2) ^ ROTR(a,13) ^ ROTR(a,22))
#define S1(e) (ROTR(e,6) ^ ROTR(e,11) ^ ROTR(e,25))
#define s0(x) (ROTR(x,7) ^ ROTR(x,18) ^ ((x) >> 3))
#define s1(x) (ROTR(x,17) ^ ROTR(x,19) ^ ((x) >> 10))
#define CH(e,f,g) (((e) & (f)) ^ (~(e) & (g)))
#define MAJ(a,b,c) (((a) & (b)) ^ ((a) & (c)) ^ ((b) & (c)))
struct P { uint base[16]; uint mid[8]; uint kw2[64]; uint lo; uint hi; uint t; uint cap; };
kernel void search(constant P &p [[buffer(0)]], device atomic_uint *count [[buffer(1)]],
                   device uint *found [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  uint lo = p.lo + gid;
  uint W[64];
  for (int i = 0; i < 16; i++) W[i] = p.base[i];
  W[13] = ((lo & 0xffu) << 24) | ((lo & 0xff00u) << 8) | ((lo >> 8) & 0xff00u) | (lo >> 24);
  uint hi = p.hi;
  W[14] = ((hi & 0xffu) << 24) | ((hi & 0xff00u) << 8) | ((hi >> 8) & 0xff00u) | (hi >> 24);
  for (int i = 16; i < 64; i++) W[i] = W[i-16] + s0(W[i-15]) + W[i-7] + s1(W[i-2]);
  uint a=p.mid[0],b=p.mid[1],c=p.mid[2],d=p.mid[3],e=p.mid[4],f=p.mid[5],g=p.mid[6],h=p.mid[7];
  for (int i = 13; i < 64; i++) {
    uint t1 = h + S1(e) + CH(e,f,g) + K[i] + W[i], t2 = S0(a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  uint st0=IV[0]+a,st1=IV[1]+b,st2=IV[2]+c,st3=IV[3]+d,st4=IV[4]+e,st5=IV[5]+f,st6=IV[6]+g,st7=IV[7]+h;
  a=st0;b=st1;c=st2;d=st3;e=st4;f=st5;g=st6;h=st7;
  for (int i = 0; i < 64; i++) {
    uint t1 = h + S1(e) + CH(e,f,g) + p.kw2[i], t2 = S0(a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  uint h0 = st0 + a, h1 = st1 + b;
  uint z = h0 ? clz(h0) : 32u + (h1 ? clz(h1) : 32u);
  if (z >= p.t) {
    // the counter keeps counting past cap, so the host sees an overflow and searches again
    uint i = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    if (i < p.cap) found[i] = lo;
  }
}
"""

func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 { (x >> n) | (x << (32 - n)) }

struct Params {
  var base = [UInt32](repeating: 0, count: 16), mid = [UInt32](repeating: 0, count: 8)
  var kw2 = [UInt32](repeating: 0, count: 64)
  func bytes(lo: UInt32, hi: UInt32, t: UInt32, cap: UInt32) -> [UInt32] { base + mid + kw2 + [lo, hi, t, cap] }
}

func setup(_ chal: [UInt8], _ addr: [UInt8]) -> Params {
  var p = Params(); let m = chal + addr
  for i in 0..<13 { p.base[i] = UInt32(m[4*i]) << 24 | UInt32(m[4*i+1]) << 16 | UInt32(m[4*i+2]) << 8 | UInt32(m[4*i+3]) }
  p.base[15] = 0x80000000
  var a = IV[0], b = IV[1], c = IV[2], d = IV[3], e = IV[4], f = IV[5], g = IV[6], h = IV[7]
  for i in 0..<13 {
    let S1 = rotr(e,6) ^ rotr(e,11) ^ rotr(e,25), ch = (e & f) ^ (~e & g)
    let t1 = h &+ S1 &+ ch &+ K[i] &+ p.base[i]
    let S0 = rotr(a,2) ^ rotr(a,13) ^ rotr(a,22), maj = (a & b) ^ (a & c) ^ (b & c)
    let t2 = S0 &+ maj
    h = g; g = f; f = e; e = d &+ t1; d = c; c = b; b = a; a = t1 &+ t2
  }
  p.mid = [a, b, c, d, e, f, g, h]
  var W2 = [UInt32](repeating: 0, count: 64); W2[15] = 480
  for i in 16..<64 {
    let s0 = rotr(W2[i-15],7) ^ rotr(W2[i-15],18) ^ (W2[i-15] >> 3)
    let s1 = rotr(W2[i-2],17) ^ rotr(W2[i-2],19) ^ (W2[i-2] >> 10)
    W2[i] = W2[i-16] &+ s0 &+ W2[i-7] &+ s1
  }
  for i in 0..<64 { p.kw2[i] = K[i] &+ W2[i] }
  return p
}

// ---- strict request parsing (bytes, not Swift strings, so nothing is normalised) -------------

func hexval(_ c: UInt8) -> UInt8? {
  switch c {
  case 48...57: return c - 48
  case 97...102: return c - 87
  case 65...70: return c - 55
  default: return nil
  }
}

func unhex(_ tok: ArraySlice<UInt8>, _ n: Int) -> [UInt8]? {
  var s = Array(tok)
  if s.count >= 2 && s[0] == 48 && (s[1] == 120 || s[1] == 88) { s.removeFirst(2) }   // 0x / 0X
  guard s.count == 2 * n else { return nil }
  var out = [UInt8](); out.reserveCapacity(n)
  for i in 0..<n {
    guard let h = hexval(s[2*i]), let l = hexval(s[2*i+1]) else { return nil }
    out.append(h << 4 | l)
  }
  return out
}

func undec(_ tok: ArraySlice<UInt8>, _ max: UInt64) -> UInt64? {
  guard !tok.isEmpty, tok.count <= 20 else { return nil }
  var v: UInt64 = 0
  for c in tok {
    guard c >= 48 && c <= 57 else { return nil }
    let d = UInt64(c - 48)
    guard v <= (max - d) / 10 else { return nil }
    v = v * 10 + d
  }
  return v
}

struct Req { var c: [UInt8]; var a: [UInt8]; var t: UInt32; var lo: UInt32; var hi: UInt32; var count: UInt64 }
let MAXCOUNT: UInt64 = 1 << 36
let LINEMAX = 399                                   // bytes in a line, not counting the newline

enum Parsed { case ok(Req), err(String) }

func parse(_ line: [UInt8]) -> Parsed {
  var l = line[...]
  if l.last == 13 { l = l.dropLast() }                                                   // CR
  let tok = l.split(whereSeparator: { $0 == 32 || $0 == 9 })
  guard tok.count == 6 else { return .err("expected 6 fields: challenge address t lo hi count") }
  guard let c = unhex(tok[0], 32) else { return .err("challenge must be 64 hex digits") }
  guard let a = unhex(tok[1], 20) else { return .err("address must be 40 hex digits") }
  guard let t = undec(tok[2], 64) else { return .err("t must be a whole number 0..64") }
  guard let lo = undec(tok[3], 0xFFFF_FFFF) else { return .err("lo must be a whole number 0..4294967295") }
  guard let hi = undec(tok[4], 0xFFFF_FFFF) else { return .err("hi must be a whole number 0..4294967295") }
  guard let n = undec(tok[5], MAXCOUNT) else { return .err("count must be a whole number 0..68719476736") }
  return .ok(Req(c: c, a: a, t: UInt32(t), lo: UInt32(lo), hi: UInt32(hi), count: n))
}

// one line, at most LINEMAX bytes kept; the rest of a long line is read and thrown away.
// nil at end of input; bad = too long or held a NUL byte.
func readBoundedLine() -> (line: [UInt8], bad: Bool)? {
  var bytes = [UInt8](); var any = false, bad = false
  while true {
    let c = getchar()
    if c == EOF { break }
    any = true
    if c == 10 { break }
    if c == 0 { bad = true }
    if bytes.count < LINEMAX { bytes.append(UInt8(c)) } else { bad = true }
  }
  return any ? (bytes, bad) : nil
}

func fail(_ msg: String) -> Never {
  FileHandle.standardError.write("graohash-metal: \(msg)\n".data(using: .utf8)!); exit(1)
}

// GRAO_PARENT_WATCH=1 only: the program that started us has gone (we were handed to another
// parent), so stop at once
let parent0: pid_t = ProcessInfo.processInfo.environment["GRAO_PARENT_WATCH"] == "1" ? getppid() : 0
func checkParent() {
  if parent0 > 1 && getppid() != parent0 { fail("the program that started it has gone; stopping") }
}

guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fail("no Metal GPU") }
let lib: MTLLibrary, pipe: MTLComputePipelineState
do {
  lib = try dev.makeLibrary(source: shader, options: nil)
  guard let fn = lib.makeFunction(name: "search") else { fail("shader has no search function") }
  pipe = try dev.makeComputePipelineState(function: fn)
} catch { fail("could not build the GPU shader: \(error)") }
let CAP: UInt32 = 1 << 16
guard let countBuf = dev.makeBuffer(length: 4, options: .storageModeShared),
      let foundBuf = dev.makeBuffer(length: Int(CAP) * 4, options: .storageModeShared) else { fail("could not allocate GPU buffers") }
let MAXDISPATCH: UInt64 = 1 << 26
setvbuf(stdout, nil, _IOFBF, 1 << 16)

// One GPU pass over lo ..< lo+n (n <= MAXDISPATCH, no 2^32 carry inside). Returns how many shares
// the GPU counted and the low words it stored (all of them when count <= CAP).
func dispatch(_ p: Params, lo: UInt32, hi: UInt32, n: UInt64, t: UInt32) -> (UInt32, [UInt32]) {
  checkParent()
  countBuf.contents().storeBytes(of: UInt32(0), as: UInt32.self)
  var pb = p.bytes(lo: lo, hi: hi, t: t, cap: CAP)
  guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { fail("could not start GPU work") }
  enc.setComputePipelineState(pipe)
  enc.setBytes(&pb, length: pb.count * 4, index: 0)
  enc.setBuffer(countBuf, offset: 0, index: 1); enc.setBuffer(foundBuf, offset: 0, index: 2)
  enc.dispatchThreads(MTLSize(width: Int(n), height: 1, depth: 1),
                      threadsPerThreadgroup: MTLSize(width: pipe.maxTotalThreadsPerThreadgroup, height: 1, depth: 1))
  enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if cb.status != .completed { fail("GPU work failed: \(cb.error.map { "\($0)" } ?? "unknown error")") }
  let total = countBuf.contents().load(as: UInt32.self)
  let got = Int(min(total, CAP))
  let fp = foundBuf.contents().bindMemory(to: UInt32.self, capacity: Int(CAP))
  return (total, Array(UnsafeBufferPointer(start: fp, count: got)))
}

// Every share in lo ..< lo+n, ascending (= search order, as the range has no carry).
func searchRange(_ p: Params, lo: UInt32, hi: UInt32, n: UInt64, t: UInt32) -> [UInt32] {
  let (total, found) = dispatch(p, lo: lo, hi: hi, n: n, t: t)
  if total <= CAP { return found.sorted() }
  // Overflow: split so each piece should hold about half a buffer; a piece of <= CAP nonces can
  // never overflow, so this always ends.
  let pieces = min(n, max(2, (UInt64(total) * 2 + UInt64(CAP) - 1) / UInt64(CAP)))
  let size = (n + pieces - 1) / pieces
  var out: [UInt32] = []; var off: UInt64 = 0
  while off < n {
    let m = min(size, n - off)
    out += searchRange(p, lo: lo + UInt32(off), hi: hi, n: m, t: t)
    off += m
  }
  return out
}

while let (line, bad) = readBoundedLine() {
  if bad { print("ERR line too long or not text"); fflush(stdout); continue }
  let r: Req
  switch parse(line) {
  case .ok(let x): r = x
  case .err(let why): print("ERR \(why)"); fflush(stdout); continue
  }
  let p = setup(r.c, r.a)
  let end = (UInt64(r.hi) << 32 | UInt64(r.lo)) &+ r.count                  // wraps mod 2^64
  fputs("\(UInt32(truncatingIfNeeded: end)) \(UInt32(truncatingIfNeeded: end >> 32))", stdout)
  var lo = r.lo, hi = r.hi, left = r.count
  while left > 0 {
    let toCarry = UInt64(UInt32.max - lo) + 1                                 // nonces before lo wraps
    let n = min(left, MAXDISPATCH, toCarry)
    let found = searchRange(p, lo: lo, hi: hi, n: n, t: r.t)
    if !found.isEmpty {
      let h = UInt64(hi) << 32
      fputs(found.map { " \(h | UInt64($0))" }.joined(), stdout)
    }
    left -= n
    let next = UInt64(lo) + n
    if next > UInt64(UInt32.max) { lo = 0; hi = hi &+ 1 } else { lo = UInt32(next) }
  }
  fputs("\n", stdout); fflush(stdout)
}
