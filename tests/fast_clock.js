// Test only, loaded with node --require (it runs in the main thread and in every worker thread).
// GRAO_TEST_CLOCK_X=N: the miner's clocks (Date.now, performance.now) and timers run N times faster.
// GRAO_TEST_WORKER_THROW_MS=N: each worker thread throws an uncaught error after N real ms.
// GRAO_TEST_GC_MS=N: a garbage collection every N real ms (see below).
const st = globalThis.setTimeout, si = globalThis.setInterval;
const F = Number(process.env.GRAO_TEST_CLOCK_X) || 1;
if (F !== 1) {
  const now0 = Date.now.bind(Date), r0 = now0();
  Date.now = () => r0 + (now0() - r0) * F;
  const perf0 = performance.now.bind(performance), p0 = perf0();
  performance.now = () => p0 + (perf0() - p0) * F;
  globalThis.setTimeout = (fn, ms, ...a) => st(fn, (Number(ms) || 0) / F, ...a);
  globalThis.setInterval = (fn, ms, ...a) => si(fn, (Number(ms) || 0) / F, ...a);
}
// GRAO_TEST_DATE_JUMP=A:B: after A real ms, Date.now jumps forward by B ms, as when the system
// clock is set; performance.now does not move.
const J = (process.env.GRAO_TEST_DATE_JUMP || "").split(":").map(Number);
if (J.length === 2 && J.every(Number.isFinite)) {
  const dn = Date.now.bind(Date), at = dn() + J[0];
  Date.now = () => {
    const v = dn();
    return v >= at ? v + J[1] : v;
  };
}
// GRAO_TEST_GC_MS=N: a full garbage collection every N real ms, as a long-running miner gets anyway
// (an abort signal alone stops working on a fetch once a collection has run).
const G = Number(process.env.GRAO_TEST_GC_MS);
if (G) {
  require("node:v8").setFlagsFromString("--expose-gc");
  const gc = require("node:vm").runInNewContext("gc");
  si(() => gc(), G).unref();
}
const T = Number(process.env.GRAO_TEST_WORKER_THROW_MS);
if (T && !require("node:worker_threads").isMainThread) st(() => { throw new Error("test error in a worker thread"); }, T);
