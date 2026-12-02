// Native Neon pure-network bots (Neon 1, Neon 1.5, Neon 2, Neon 3, Neon 3激进版).
// Reads live authoritative state directly from kf_engine.wasm's render buffer
// and schema-24 observation on every frame — ZERO shadow simulator, ZERO desync.
import createV4Module from "./v4bot_core.js";

// Smallest module using a v128 op: (func (result v128) i32.const 0 i8x16.splat)
const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0,
  10, 8, 1, 6, 0, 65, 0, 253, 15, 11]);

let modulePromise = null;
let renderBufPtr = 0;
let renderBufCap = 0;
let obsBufPtr = 0;

function loadModule() {
  modulePromise ??= createV4Module({
    locateFile(path) {
      return new URL("./" + path, import.meta.url).href;
    },
  }).then((m) => {
    if (!m._v4_init()) throw new Error("v4 weights failed to load");
    obsBufPtr = m._malloc(1038 * 4);
    return m;
  });
  return modulePromise;
}

function ensureRenderBuf(m, floats) {
  if (floats > renderBufCap) {
    if (renderBufPtr) m._free(renderBufPtr);
    renderBufCap = Math.max(floats, 1024);
    renderBufPtr = m._malloc(renderBufCap * 4);
  }
  return renderBufPtr;
}

/** kind: 0=Neon1, 1=Neon1.5, 2=Neon2, 3=Neon3, 4=Neon3激进版. */
export async function loadV4(kind, getRenderBuffer, { maxFrames = 750 } = {}) {
  if (!WebAssembly.validate(SIMD_PROBE)) throw new Error("WebAssembly SIMD is not supported");
  const m = await loadModule();
  return () => {
    const id = m._v4_new(kind, maxFrames);
    let totalMs = 0, calls = 0, maxMs = 0;
    return {
      act(observation, _mask, _dodge, seat = 0) {
        const buf = getRenderBuffer();
        const rPtr = ensureRenderBuf(m, buf.length);
        new Float32Array(m.HEAPF32.buffer, rPtr, buf.length).set(buf);
        new Float32Array(m.HEAPF32.buffer, obsBufPtr, 1038).set(observation);
        const action = m._v4_act_live(id, seat, rPtr, obsBufPtr);
        const ms = m._v4_last_ms(id);
        totalMs += ms; calls += 1; if (ms > maxMs) maxMs = ms;
        return action;
      },
      stats() { return { meanMs: calls ? totalMs / calls : 0, maxMs, calls }; },
      capture() { return m._v4_snapshot(id); },
      restore(snap) {
        if (snap && m._v4_restore(id, snap) !== 1) throw new Error("Neon snapshot restore failed");
      },
      release(snap) { if (snap) m._v4_snapshot_free(snap); },
      close() { m._v4_free(id); },
    };
  };
}
