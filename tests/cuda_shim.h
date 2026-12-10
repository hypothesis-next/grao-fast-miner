// CPU stand-in for the CUDA runtime calls and intrinsics graohash-cuda.cu uses (test only).
// A kernel launch runs every "GPU thread" one after another, in a shuffled order, so the host code
// cannot rely on the order a real GPU happens to finish its threads in.
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <utility>
#include <vector>
#define __global__
#define __constant__
struct ShimDim { unsigned x; };
static ShimDim blockIdx, threadIdx, blockDim;
typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyDeviceToHost = 2 };
static inline const char *cudaGetErrorString(cudaError_t) { return "shim error"; }
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
template <class T> static inline cudaError_t cudaMemcpyToSymbol(T &sym, const void *src, size_t n) { memcpy((void *)&sym, src, n); return cudaSuccess; }
template <class T> static inline cudaError_t cudaMalloc(T **p, size_t n) { *p = (T *)malloc(n); return *p ? cudaSuccess : 1; }
static inline cudaError_t cudaMemset(void *p, int v, size_t n) { memset(p, v, n); return cudaSuccess; }
static inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind) { memcpy(d, s, n); return cudaSuccess; }
static inline uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, uint32_t s) { s &= 31; return s ? (lo >> s) | (hi << (32 - s)) : lo; }
static inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
  uint64_t v = (uint64_t)y << 32 | x; uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (uint32_t)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
  return r;
}
static inline uint32_t __clz(uint32_t x) { return x ? __builtin_clz(x) : 32; }
static inline uint32_t atomicAdd(uint32_t *p, uint32_t v) { uint32_t o = *p; *p += v; return o; }
static uint64_t shim_rng = 0x9E3779B97F4A7C15ull;
static inline uint64_t shim_next() { shim_rng ^= shim_rng << 13; shim_rng ^= shim_rng >> 7; shim_rng ^= shim_rng << 17; return shim_rng; }
template <class K, class... A> static void shim_launch(K k, unsigned g, unsigned b, A... a) {
  std::vector<uint32_t> order((size_t)g * b);
  for (size_t i = 0; i < order.size(); i++) order[i] = (uint32_t)i;
  for (size_t i = order.size(); i > 1; i--) std::swap(order[i - 1], order[shim_next() % i]);
  blockDim.x = b;
  for (uint32_t id : order) { blockIdx.x = id / b; threadIdx.x = id % b; k(a...); }
}
#define SHIM_LAUNCH(k, g, b, ...) shim_launch(k, (unsigned)(g), (unsigned)(b), __VA_ARGS__)
