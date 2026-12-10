// graohash-cuda - GRAO share search on an NVIDIA GPU (CUDA). Unofficial; MIT licence, see LICENSE.
// Same stdin/stdout protocol as graohash.c and graohash-metal.swift:
//   in : <challenge hex 64> <address hex 40> <t 0..64> <lo 0..2^32-1> <hi 0..2^32-1> <count 0..2^36>
//   out: <next lo> <next hi> [every qualifying nonce, decimal u64, in search order ...]
//        or exactly one line "ERR <reason>" for a bad request (the process keeps answering).
// ONE sha256 over challenge(32) || address(20) || nonce(8, LE u64); share = >= t leading zero bits
// in the first 64 bits. Rounds 0-12 precomputed on the host, block 2 schedule constant.
// One thread per nonce; a launch never crosses a 2^32 carry and its results are sorted, so nonces
// come out in the official JavaScript order (including the wrap from 2^64-1 to 0). If a launch
// finds more shares than the result buffer holds, that range is searched again in smaller pieces,
// so the reply always holds every share. A request line is at most 399 bytes before its newline;
// a longer line, or one holding a NUL byte, gets one ERR line. With GRAO_PARENT_WATCH=1 in its
// environment (the patched miner sets it), it stops before its next GPU launch (well under a
// second) if the program that started it goes away (for example the miner is killed). Without it,
// it never stops by itself, so background and nohup use work.
// Build: nvcc -O3 -o graohash-cuda graohash-cuda.cu      Speed test: ./graohash-cuda bench
// Several cards: GRAO_GPU_COUNT=N and GRAO_GPU_TURN_FILE=<file in a folder you own>; each hasher
// process takes the next card in turn.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

static const uint32_t hK[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static const uint32_t hIV[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};

__constant__ uint32_t K[64];
__constant__ uint32_t IV[8];
struct P { uint32_t base[16]; uint32_t mid[8]; uint32_t kw2[64]; };
__constant__ P cp;

#define HROTR(x,n) (((x) >> (n)) | ((x) << (32 - (n))))
#define DROTR(x,n) __funnelshift_r((x), (x), (n))
#define S0(R,a) (R(a,2) ^ R(a,13) ^ R(a,22))
#define S1(R,e) (R(e,6) ^ R(e,11) ^ R(e,25))
#define s0(R,x) (R(x,7) ^ R(x,18) ^ ((x) >> 3))
#define s1(R,x) (R(x,17) ^ R(x,19) ^ ((x) >> 10))
#define CH(e,f,g) (((e) & (f)) ^ (~(e) & (g)))
#define MAJ(a,b,c) (((a) & (b)) ^ ((a) & (c)) ^ ((b) & (c)))

__global__ void search(uint32_t lo0, uint32_t hi, uint32_t n, uint32_t t, uint32_t cap,
                       uint32_t *count, uint32_t *found) {
  uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= n) return;
  uint32_t lo = lo0 + gid;
  uint32_t W[64];
#pragma unroll
  for (int i = 0; i < 16; i++) W[i] = cp.base[i];
  W[13] = __byte_perm(lo, 0, 0x0123);
  W[14] = __byte_perm(hi, 0, 0x0123);
#pragma unroll
  for (int i = 16; i < 64; i++) W[i] = W[i-16] + s0(DROTR,W[i-15]) + W[i-7] + s1(DROTR,W[i-2]);
  uint32_t a=cp.mid[0],b=cp.mid[1],c=cp.mid[2],d=cp.mid[3],e=cp.mid[4],f=cp.mid[5],g=cp.mid[6],h=cp.mid[7];
#pragma unroll
  for (int i = 13; i < 64; i++) {
    uint32_t t1 = h + S1(DROTR,e) + CH(e,f,g) + K[i] + W[i], t2 = S0(DROTR,a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  uint32_t st0=IV[0]+a,st1=IV[1]+b,st2=IV[2]+c,st3=IV[3]+d,st4=IV[4]+e,st5=IV[5]+f,st6=IV[6]+g,st7=IV[7]+h;
  a=st0;b=st1;c=st2;d=st3;e=st4;f=st5;g=st6;h=st7;
#pragma unroll
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = h + S1(DROTR,e) + CH(e,f,g) + cp.kw2[i], t2 = S0(DROTR,a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  uint32_t h0 = st0 + a, h1 = st1 + b;
  uint32_t z = h0 ? __clz(h0) : 32u + (h1 ? __clz(h1) : 32u);
  // the counter keeps counting past cap, so the host sees an overflow and searches again
  if (z >= t) { uint32_t i = atomicAdd(count, 1u); if (i < cap) found[i] = lo; }
}

static P setup(const uint8_t chal[32], const uint8_t addr[20]) {
  P p; memset(&p, 0, sizeof p); uint8_t m[52]; memcpy(m, chal, 32); memcpy(m + 32, addr, 20);
  for (int i = 0; i < 13; i++) p.base[i] = (uint32_t)m[4*i] << 24 | m[4*i+1] << 16 | m[4*i+2] << 8 | m[4*i+3];
  p.base[15] = 0x80000000u;
  uint32_t a=hIV[0],b=hIV[1],c=hIV[2],d=hIV[3],e=hIV[4],f=hIV[5],g=hIV[6],h=hIV[7];
  for (int i = 0; i < 13; i++) {
    uint32_t t1 = h + S1(HROTR,e) + CH(e,f,g) + hK[i] + p.base[i], t2 = S0(HROTR,a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  uint32_t mid[8] = {a,b,c,d,e,f,g,h}; memcpy(p.mid, mid, sizeof mid);
  uint32_t W2[64] = {0}; W2[15] = 480;
  for (int i = 16; i < 64; i++) W2[i] = W2[i-16] + s0(HROTR,W2[i-15]) + W2[i-7] + s1(HROTR,W2[i-2]);
  for (int i = 0; i < 64; i++) p.kw2[i] = hK[i] + W2[i];
  return p;
}

// ---- strict request parsing (same rules as graohash.c) ----------------------------------------

#define MAX_COUNT (1ull << 36)
#define REQ_LINE_MAX 399        // bytes in a request line, not counting the newline

static int hexval(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static int unhex(const char *s, uint8_t *o, int n) {
  if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
  if (strlen(s) != (size_t)(2 * n)) return -1;
  for (int i = 0; i < n; i++) {
    int h = hexval(s[2*i]), l = hexval(s[2*i+1]);
    if (h < 0 || l < 0) return -1;
    o[i] = (uint8_t)(h << 4 | l);
  }
  return 0;
}

static int undec(const char *s, uint64_t max, uint64_t *out) {
  if (!*s || strlen(s) > 20) return -1;
  uint64_t v = 0;
  for (; *s; s++) {
    if (*s < '0' || *s > '9') return -1;
    uint64_t d = (uint64_t)(*s - '0');
    if (v > (max - d) / 10) return -1;
    v = v * 10 + d;
  }
  *out = v;
  return 0;
}

struct Req { uint8_t c[32], a[20]; uint32_t t, lo, hi; uint64_t count; };

static const char *parse(char *line, Req *r) {
  size_t L = strlen(line);
  if (L && line[L-1] == '\r') line[--L] = 0;
  char *tok[7]; int n = 0;
  for (char *p = line; *p && n < 7; ) {
    while (*p == ' ' || *p == '\t') p++;
    if (!*p) break;
    tok[n++] = p;
    while (*p && *p != ' ' && *p != '\t') p++;
    if (*p) *p++ = 0;
  }
  if (n != 6) return "expected 6 fields: challenge address t lo hi count";
  uint64_t v;
  if (unhex(tok[0], r->c, 32)) return "challenge must be 64 hex digits";
  if (unhex(tok[1], r->a, 20)) return "address must be 40 hex digits";
  if (undec(tok[2], 64, &v)) return "t must be a whole number 0..64"; r->t = (uint32_t)v;
  if (undec(tok[3], 0xFFFFFFFFull, &v)) return "lo must be a whole number 0..4294967295"; r->lo = (uint32_t)v;
  if (undec(tok[4], 0xFFFFFFFFull, &v)) return "hi must be a whole number 0..4294967295"; r->hi = (uint32_t)v;
  if (undec(tok[5], MAX_COUNT, &v)) return "count must be a whole number 0..68719476736"; r->count = v;
  return NULL;
}

// one line into buf (room for REQ_LINE_MAX bytes + NUL; the rest of a long line is consumed);
// 0 at end of input, 1 for a line, 2 for a line that was too long or held a NUL byte
static int read_line(char buf[REQ_LINE_MAX + 1]) {
  size_t n = 0; int c, any = 0, bad = 0;
  while ((c = getchar()) != EOF) {
    any = 1;
    if (c == '\n') break;
    if (c == 0) bad = 1;
    if (n < REQ_LINE_MAX) buf[n++] = (char)c; else bad = 1;
  }
  buf[n] = 0;
  if (!any) return 0;
  return bad ? 2 : 1;
}

// ---- the search ----------------------------------------------------------------------------

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "graohash-cuda: CUDA error: %s\n", cudaGetErrorString(e_)); exit(1); } } while (0)
static const uint32_t CAP = 1u << 16;
#ifndef MAXLAUNCH_BITS
#define MAXLAUNCH_BITS 28     // 2^28 nonces a launch: a fraction of a second on any CUDA card
#endif
static const uint64_t MAXLAUNCH = 1ull << MAXLAUNCH_BITS;
static pid_t parent0;

// GRAO_PARENT_WATCH=1 only: the program that started us has gone (we were handed to another
// parent), so stop at once
static void checkParent() {
  if (parent0 > 1 && getppid() != parent0) { fputs("graohash-cuda: the program that started it has gone; stopping\n", stderr); _exit(1); }
}
static uint32_t *dCount, *dFound;
static std::vector<uint32_t> hostBuf(CAP);

// one launch over lo .. lo+n-1 (n <= MAXLAUNCH, no 2^32 carry inside); returns the GPU's share
// count and copies min(count, CAP) low words into out
static uint32_t launch(uint32_t lo, uint32_t hi, uint64_t n, uint32_t t, std::vector<uint32_t> &out) {
  checkParent();
  CK(cudaMemset(dCount, 0, 4));
  search<<<(unsigned)((n + 255) / 256), 256>>>(lo, hi, (uint32_t)n, t, CAP, dCount, dFound);
  CK(cudaGetLastError());
  uint32_t total; CK(cudaMemcpy(&total, dCount, 4, cudaMemcpyDeviceToHost));   // waits for the kernel
  uint32_t got = std::min(total, CAP);
  out.clear();
  if (got) { CK(cudaMemcpy(hostBuf.data(), dFound, (size_t)got * 4, cudaMemcpyDeviceToHost)); out.assign(hostBuf.begin(), hostBuf.begin() + got); }
  return total;
}

// every share in lo .. lo+n-1, ascending (= search order, as the range has no carry), appended
static void searchRange(uint32_t lo, uint32_t hi, uint64_t n, uint32_t t, std::vector<uint32_t> &res) {
  std::vector<uint32_t> f;
  uint32_t total = launch(lo, hi, n, t, f);
  if (total <= CAP) { std::sort(f.begin(), f.end()); res.insert(res.end(), f.begin(), f.end()); return; }
  // overflow: split so each piece should hold about half a buffer; a piece of <= CAP nonces can
  // never overflow, so this always ends
  uint64_t pieces = std::min<uint64_t>(n, std::max<uint64_t>(2, ((uint64_t)total * 2 + CAP - 1) / CAP));
  uint64_t size = (n + pieces - 1) / pieces;
  for (uint64_t off = 0; off < n; off += size)
    searchRange(lo + (uint32_t)off, hi, std::min(size, n - off), t, res);
}

// searches count nonces from hi:lo; prints them (when print) and advances lo/hi; returns the share count
static uint64_t run(const Req &r, bool print) {
  P p = setup(r.c, r.a); CK(cudaMemcpyToSymbol(cp, &p, sizeof p));
  uint32_t lo = r.lo, hi = r.hi; uint64_t left = r.count, shares = 0;
  uint64_t end = ((uint64_t)hi << 32 | lo) + r.count;                    // wraps mod 2^64
  if (print) printf("%u %u", (uint32_t)end, (uint32_t)(end >> 32));
  std::vector<uint32_t> f;
  while (left > 0) {
    uint64_t toCarry = (uint64_t)UINT32_MAX - lo + 1, n = std::min(std::min(left, MAXLAUNCH), toCarry);
    f.clear(); searchRange(lo, hi, n, r.t, f);
    shares += f.size();
    if (print) for (uint32_t x : f) printf(" %llu", (unsigned long long)((uint64_t)hi << 32 | x));
    left -= n; uint64_t next = (uint64_t)lo + n;
    if (next > UINT32_MAX) { lo = 0; hi++; } else lo = (uint32_t)next;   // hi wraps 2^32-1 -> 0
  }
  if (print) { putchar('\n'); fflush(stdout); }
  return shares;
}

// GRAO_GPU_COUNT=N (N>1): each hasher process takes the next card in turn (a locked counter file),
// so N miner workers - each with its own long-lived hasher - land on N different cards. The counter
// file is GRAO_GPU_TURN_FILE (default: graohash-gpu-turn in the current folder); it is never
// followed through a symbolic link and must be a regular file.
static void pickDevice() {
  const char *e = getenv("GRAO_GPU_COUNT"); int n = e ? atoi(e) : 1; if (n <= 1) return;
  const char *path = getenv("GRAO_GPU_TURN_FILE"); if (!path || !*path) path = "graohash-gpu-turn";
  int fd = open(path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) { fprintf(stderr, "graohash-cuda: cannot open the card-turn file %s\n", path); exit(1); }
  struct stat st;
  if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { fprintf(stderr, "graohash-cuda: %s is not a regular file\n", path); exit(1); }
  if (flock(fd, LOCK_EX)) { fprintf(stderr, "graohash-cuda: cannot lock %s\n", path); exit(1); }
  char b[16] = {0}; int k = 0;
  if (read(fd, b, sizeof b - 1) > 0) k = atoi(b);
  if (k < 0) k = 0;
  int m = snprintf(b, sizeof b, "%d", k + 1);
  if (lseek(fd, 0, SEEK_SET) < 0 || ftruncate(fd, 0) || write(fd, b, m) != m) {
    fprintf(stderr, "graohash-cuda: cannot update %s\n", path); exit(1);
  }
  flock(fd, LOCK_UN); close(fd);
  CK(cudaSetDevice(k % n)); fprintf(stderr, "graohash-cuda: card %d\n", k % n);
}

int main(int argc, char **argv) {
  const char *watch = getenv("GRAO_PARENT_WATCH");
  parent0 = watch && !strcmp(watch, "1") ? getppid() : 0;   // 0 = no watch
  bool bench = argc == 2 && !strcmp(argv[1], "bench");
  if (argc > 1 && !bench) { fputs("usage: graohash-cuda          (requests on stdin)\n       graohash-cuda bench\n", stderr); return 2; }
  pickDevice();
  CK(cudaMemcpyToSymbol(K, hK, sizeof hK)); CK(cudaMemcpyToSymbol(IV, hIV, sizeof hIV));
  CK(cudaMalloc(&dCount, 4)); CK(cudaMalloc(&dFound, CAP * 4));
  static char obuf[1 << 16];
  setvbuf(stdout, obuf, _IOFBF, sizeof obuf);
  if (bench) {
    Req r; memset(&r, 0, sizeof r); r.c[0] = 1; r.a[0] = 2; r.t = 64; r.count = 1ull << 33;
    auto s = std::chrono::steady_clock::now(); run(r, false);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
    printf("%.2f GH/s\n", r.count / sec / 1e9); fflush(stdout); return 0;
  }
  static char line[REQ_LINE_MAX + 1];
  for (;;) {
    int k = read_line(line);
    if (k == 0) break;
    Req r;
    const char *why = k == 2 ? "line too long or not text" : parse(line, &r);
    if (why) { printf("ERR %s\n", why); fflush(stdout); continue; }
    run(r, true);
  }
  return 0;
}
