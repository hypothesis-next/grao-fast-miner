/* graohash - native GRAO share search on the CPU (AVX2 when built with -mavx2; any 64-bit CPU
 * otherwise). Unofficial; MIT licence, see LICENSE.
 *
 * Same maths as the official miner's comum/hasher.js:
 *   message = challenge (32 B) || address (20 B) || nonce (8 B, little-endian u64) = 60 B
 *   hash    = ONE sha256(message); a share needs >= t leading zero bits in its first 64 bits.
 * Rounds 0-12 of block 1 are fixed per challenge (midstate); block 2 is pure padding, so its
 * message schedule is a constant. 8 nonces at a time with GCC/Clang vector types, scalar for the
 * last few before a 2^32 carry.
 *
 * Protocol (one request per line on stdin, one answer per line on stdout):
 *   in : <challenge hex 64> <address hex 40> <t 0..64> <lo 0..2^32-1> <hi 0..2^32-1> <count 0..2^36>
 *        (hex may start with 0x and be upper or lower case; fields separated by spaces or tabs)
 *   out: <next lo> <next hi> [every qualifying nonce in the range, as decimal u64 ...]
 *        or exactly one line "ERR <reason>" for a bad request (the process keeps answering).
 * The range is nonce = hi*2^32+lo, then +1 each step, wrapping from 2^64-1 to 0; nonces are
 * printed in that order (the official JavaScript order). The reply is streamed, so there is no
 * size limit: it always holds every qualifying nonce.
 * A request line is at most 399 bytes before its newline (a valid one is about 190); a longer
 * line, or one holding a NUL byte, gets one ERR line. With GRAO_PARENT_WATCH=1 in its environment
 * (the patched miner sets it), it stops within about a second, even in the middle of a batch, if
 * the program that started it goes away (for example the miner is killed). Without it, it never
 * stops by itself, so background and nohup use work.
 *
 *   graohash                                       serve requests on stdin
 *   graohash selftest <ch> <ad> <t> <lo> <hi> <n>  one request, scalar code only (a reference)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef uint32_t v8 __attribute__((vector_size(32)));

#define MAX_COUNT (1ull << 36)
#define REQ_LINE_MAX 399        /* bytes in a request line, not counting the newline */
#define CHECK_EVERY 65536       /* nonces between checks that the parent is still there */

static const uint32_t K[64] = {
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
static const uint32_t IV[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};

#define ROTR(x,n) (((x) >> (n)) | ((x) << (32 - (n))))
#define S0(a) (ROTR(a,2) ^ ROTR(a,13) ^ ROTR(a,22))
#define S1(e) (ROTR(e,6) ^ ROTR(e,11) ^ ROTR(e,25))
#define s0(x) (ROTR(x,7) ^ ROTR(x,18) ^ ((x) >> 3))
#define s1(x) (ROTR(x,17) ^ ROTR(x,19) ^ ((x) >> 10))
#define CH(e,f,g) (((e) & (f)) ^ (~(e) & (g)))
#define MAJ(a,b,c) (((a) & (b)) ^ ((a) & (c)) ^ ((b) & (c)))

static uint32_t base[16], mid[8], KW2[64];

static uint32_t bswap(uint32_t x) { return __builtin_bswap32(x); }

static void setup(const uint8_t chal[32], const uint8_t addr[20]) {
  uint8_t m[52]; memcpy(m, chal, 32); memcpy(m + 32, addr, 20);
  memset(base, 0, sizeof base);
  for (int i = 0; i < 13; i++) base[i] = (uint32_t)m[4*i] << 24 | m[4*i+1] << 16 | m[4*i+2] << 8 | m[4*i+3];
  base[15] = 0x80000000u;
  uint32_t a=IV[0],b=IV[1],c=IV[2],d=IV[3],e=IV[4],f=IV[5],g=IV[6],h=IV[7];
  for (int i = 0; i < 13; i++) {
    uint32_t t1 = h + S1(e) + CH(e,f,g) + K[i] + base[i], t2 = S0(a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  mid[0]=a; mid[1]=b; mid[2]=c; mid[3]=d; mid[4]=e; mid[5]=f; mid[6]=g; mid[7]=h;
  uint32_t W2[64] = {0}; W2[15] = 480;          /* block 2: 0x80 already in block 1, length 60*8 */
  for (int i = 16; i < 64; i++) W2[i] = W2[i-16] + s0(W2[i-15]) + W2[i-7] + s1(W2[i-2]);
  for (int i = 0; i < 64; i++) KW2[i] = K[i] + W2[i];
}

/* scalar: returns the first 64 bits of the hash */
static uint64_t hash1(uint32_t lo, uint32_t hi) {
  uint32_t W[64]; memcpy(W, base, sizeof base); W[13] = bswap(lo); W[14] = bswap(hi);
  for (int i = 16; i < 64; i++) W[i] = W[i-16] + s0(W[i-15]) + W[i-7] + s1(W[i-2]);
  uint32_t a=mid[0],b=mid[1],c=mid[2],d=mid[3],e=mid[4],f=mid[5],g=mid[6],h=mid[7];
  for (int i = 13; i < 64; i++) {
    uint32_t t1 = h + S1(e) + CH(e,f,g) + K[i] + W[i], t2 = S0(a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  uint32_t st[8] = {IV[0]+a,IV[1]+b,IV[2]+c,IV[3]+d,IV[4]+e,IV[5]+f,IV[6]+g,IV[7]+h};
  a=st[0];b=st[1];c=st[2];d=st[3];e=st[4];f=st[5];g=st[6];h=st[7];
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = h + S1(e) + CH(e,f,g) + KW2[i], t2 = S0(a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  return (uint64_t)(st[0]+a) << 32 | (uint32_t)(st[1]+b);
}

static int zeros64(uint64_t x) { return x ? __builtin_clzll(x) : 64; }

/* 8 nonces lo..lo+7 (no carry inside); sets out0/out1 = first two words per lane */
static void hash8(uint32_t lo, uint32_t hi, v8 *out0, v8 *out1) {
  v8 W[64];
  for (int i = 0; i < 16; i++) W[i] = (v8){0} + base[i];
  v8 n = (v8){0,1,2,3,4,5,6,7} + lo;
  for (int k = 0; k < 8; k++) n[k] = bswap(n[k]);
  W[13] = n; W[14] = (v8){0} + bswap(hi);
  for (int i = 16; i < 64; i++) W[i] = W[i-16] + s0(W[i-15]) + W[i-7] + s1(W[i-2]);
  v8 a=(v8){0}+mid[0],b=(v8){0}+mid[1],c=(v8){0}+mid[2],d=(v8){0}+mid[3];
  v8 e=(v8){0}+mid[4],f=(v8){0}+mid[5],g=(v8){0}+mid[6],h=(v8){0}+mid[7];
  for (int i = 13; i < 64; i++) {
    v8 t1 = h + S1(e) + CH(e,f,g) + K[i] + W[i], t2 = S0(a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  v8 st0=a+IV[0],st1=b+IV[1],st2=c+IV[2],st3=d+IV[3],st4=e+IV[4],st5=f+IV[5],st6=g+IV[6],st7=h+IV[7];
  a=st0;b=st1;c=st2;d=st3;e=st4;f=st5;g=st6;h=st7;
  for (int i = 0; i < 64; i++) {
    v8 t1 = h + S1(e) + CH(e,f,g) + KW2[i], t2 = S0(a) + MAJ(a,b,c);
    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
  }
  *out0 = st0 + a; *out1 = st1 + b;
}

/* ---- strict request parsing -------------------------------------------------------------- */

static int hexval(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

/* exactly 2n hex digits, optional 0x/0X in front; 0 on success */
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

/* plain decimal digits only (no sign, no space, no exponent), value <= max; 0 on success */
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

struct req { uint8_t c[32], a[20]; unsigned t; uint32_t lo, hi; uint64_t count; };

/* parses one request line (already NUL-terminated, no newline); NULL on success, else the reason */
static const char *parse(char *line, struct req *r) {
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
  if (undec(tok[2], 64, &v)) return "t must be a whole number 0..64"; r->t = (unsigned)v;
  if (undec(tok[3], 0xFFFFFFFFull, &v)) return "lo must be a whole number 0..4294967295"; r->lo = (uint32_t)v;
  if (undec(tok[4], 0xFFFFFFFFull, &v)) return "hi must be a whole number 0..4294967295"; r->hi = (uint32_t)v;
  if (undec(tok[5], MAX_COUNT, &v)) return "count must be a whole number 0..68719476736"; r->count = v;
  return NULL;
}

/* reads one line into buf (room for REQ_LINE_MAX bytes + NUL; the rest of a long line is consumed);
 * returns 0 at end of input, 1 for a line, 2 for a line that was too long or held a NUL byte */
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

/* ---- the search ------------------------------------------------------------------------- */

static pid_t parent0;

/* GRAO_PARENT_WATCH=1 only: the program that started us has gone (we were handed to another
 * parent), so stop at once */
static void check_parent(void) {
  if (parent0 > 1 && getppid() != parent0) {
    static const char m[] = "graohash: the program that started it has gone; stopping\n";
    if (write(2, m, sizeof m - 1) < 0) {}
    _exit(1);
  }
}

static void search(const struct req *r, int scalar_only) {
  setup(r->c, r->a);
  uint32_t lo = r->lo, hi = r->hi;
  uint64_t end = ((uint64_t)hi << 32 | lo) + r->count;          /* wraps mod 2^64 like the JS */
  printf("%u %u", (uint32_t)end, (uint32_t)(end >> 32));
  int t = (int)r->t;
  uint64_t next_check = CHECK_EVERY;
  for (uint64_t done = 0; done < r->count; ) {
    if (done >= next_check) { check_parent(); next_check = done + CHECK_EVERY; }
    if (!scalar_only && r->count - done >= 8 && lo <= 0xFFFFFFF7u) {
      v8 o0, o1; hash8(lo, hi, &o0, &o1);
      for (int k = 0; k < 8; k++) {                               /* lanes in nonce order */
        uint64_t hv = (uint64_t)o0[k] << 32 | o1[k];
        if (zeros64(hv) >= t) printf(" %llu", (unsigned long long)((uint64_t)hi << 32 | (lo + k)));
      }
      lo += 8; done += 8;
    } else {
      if (zeros64(hash1(lo, hi)) >= t) printf(" %llu", (unsigned long long)((uint64_t)hi << 32 | lo));
      done++; lo++; if (lo == 0) hi++;                            /* hi wraps 2^32-1 -> 0 too */
    }
  }
  putchar('\n');
  fflush(stdout);
}

static int usage(void) {
  fputs("usage: graohash                     (requests on stdin, one per line)\n"
        "       graohash selftest <challenge hex> <address hex> <t> <lo> <hi> <count>\n", stderr);
  return 2;
}

int main(int argc, char **argv) {
  static char line[REQ_LINE_MAX + 1];
  const char *watch = getenv("GRAO_PARENT_WATCH");
  parent0 = watch && !strcmp(watch, "1") ? getppid() : 0;   /* 0 = no watch */
  static char obuf[1 << 16];
  setvbuf(stdout, obuf, _IOFBF, sizeof obuf);
  struct req r;
  if (argc > 1) {
    if (strcmp(argv[1], "selftest") || argc != 8) return usage();
    int n = snprintf(line, sizeof line, "%s %s %s %s %s %s", argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
    const char *why = (n < 0 || (size_t)n >= sizeof line) ? "request too long" : parse(line, &r);
    if (why) { printf("ERR %s\n", why); fflush(stdout); return 1; }
    search(&r, 1);
    return 0;
  }
  for (;;) {
    int k = read_line(line);
    if (k == 0) break;
    const char *why = k == 2 ? "line too long or not text" : parse(line, &r);
    if (why) { printf("ERR %s\n", why); fflush(stdout); continue; }
    search(&r, 0);
  }
  return 0;
}
