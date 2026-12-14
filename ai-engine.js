// Skin Studio AI engine
// Runs the pretrained ModelScope "cv_unet_skin_retouching_torch" networks (ABPN, Apache-2.0)
// exported to ONNX, with ONNX Runtime Web (WebGPU when available, otherwise WASM).
//   local_detection.onnx   : blemish probability map (768x768)
//   local_inpainting.onnx  : fills only the detected blemish pixels (512 patches + 32 overlap)
//   retouch_generator.onnx : predicts a blend layer for skin retouching (512x512)
// No classical blur/threshold "retouching" is done here: every pixel change comes from a model output.
// Post-processing only limits WHERE model changes apply (skin mask, detected blemishes) and removes
// the generator's overall brightness/colour shift so Lightroom colour is kept.

export const ORT_VERSION = '1.31.1';
// self-hosted copy (patched to release pooled GPU memory between models, see ort/NOTICE.txt)
const ORT_DIST = globalThis.SKIN_ORT_DIST || new URL('./ort/', import.meta.url).href;
const MODEL_CACHE = 'skin-ai-models-v1';
const BASE = new URL('./models/', import.meta.url);

export const log = [];
function note(msg) { const line = `[${new Date().toLocaleTimeString()}] ${msg}`; log.push(line); state.onLog && state.onLog(line); }

const state = { ort: null, ep: null, f16: false, manifest: null, sessions: {}, lowMemory: false, onLog: null, onProgress: null, info: {} };
export function setHandlers({ onLog, onProgress }) { state.onLog = onLog; state.onProgress = onProgress; }
export function downloadSize() { if (!state.manifest) return 0; return ['detection', 'inpainting', 'generator'].reduce((a, k) => a + state.manifest.models[fileKey(k)].bytes, 0); }
export function info() { return { ...state.info, ep: state.ep, fp16: state.f16, lowMemory: state.lowMemory, loaded: Object.keys(state.sessions) }; }

let adapterF16 = false;
async function pickEP(force) {
  try { if (navigator.gpu) { const a = await navigator.gpu.requestAdapter(); if (a) { adapterF16 = a.features.has('shader-f16'); if (!force) return 'webgpu'; } } } catch (e) { note('WebGPU adapter error: ' + e.message); }
  return force || 'wasm';
}
export const isIOS = /iPhone|iPad|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

export async function init({ forceEP, lowMemory } = {}) {
  if (!state.ort) {
    const t = performance.now();
    state.ort = await import(ORT_DIST + 'ort.all.min.mjs');
    state.ort.env.wasm.wasmPaths = ORT_DIST;
    state.ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
    note(`ONNX Runtime Web ${ORT_VERSION} loaded (${Math.round(performance.now() - t)} ms), wasm threads ${state.ort.env.wasm.numThreads}`);
  }
  if (!state.manifest) {
    state.manifest = await (await fetch(new URL('manifest.json', BASE), { cache: 'no-cache' })).json();
    note('model manifest: ' + Object.keys(state.manifest.models).join(', '));
  }
  const ep = await pickEP(forceEP);
  if (ep !== state.ep) { await releaseAll(); state.ep = ep; }
  state.lowMemory = lowMemory ?? (isIOS || /Android/i.test(navigator.userAgent));
  // half-size models when the GPU can run float16 (half the download and memory)
  const f16 = state.ep === 'webgpu' && adapterF16;
  if (f16 !== state.f16) { await releaseAll(); state.f16 = f16; }
  cleanupCache();
  note(`execution provider: ${state.ep}${state.f16 ? ' · float16 models' : ' · float32 models'}${state.lowMemory ? ' · low-memory mode (one model in memory at a time)' : ''}`);
  return info();
}

// remove cached model parts this device does not use (e.g. float32 parts left from an earlier attempt)
async function cleanupCache() {
  try {
    const keep = new Set(['detection', 'inpainting', 'generator'].flatMap(k => state.manifest.models[fileKey(k)].parts.map(p => new URL(p, BASE).href)));
    const cache = await caches.open(MODEL_CACHE); let freed = 0;
    for (const req of await cache.keys()) if (!keep.has(req.url)) { await cache.delete(req); freed++; }
    if (freed) note(`removed ${freed} unused cached model file(s)`);
  } catch (e) {}
}
const fileKey = key => (state.f16 && state.manifest.models[key + '_fp16']) ? key + '_fp16' : key;
async function fetchModel(key) {
  const m = state.manifest.models[fileKey(key)];
  note(`${fileKey(key)}: loading ${(m.bytes / 1048576).toFixed(1)} MB…`);
  const cache = await caches.open(MODEL_CACHE);
  const out = new Uint8Array(m.bytes);
  let off = 0, fromCache = 0;
  for (let i = 0; i < m.parts.length; i++) {
    const url = new URL(m.parts[i], BASE).href;
    let buf;
    const hit = await cache.match(url);
    if (hit) { fromCache++; buf = await hit.arrayBuffer(); }
    else {
      const res = await fetch(url, { cache: 'no-cache' });
      if (!res.ok) throw new Error(`${m.parts[i]} HTTP ${res.status}`);
      buf = await res.arrayBuffer();
      await cache.put(url, new Response(buf)); // same buffer, no second copy in memory
    }
    out.set(new Uint8Array(buf), off); off += buf.byteLength; buf = null;
    state.onProgress && state.onProgress(key, off / m.bytes);
  }
  if (off !== m.bytes) { await cache.delete(new URL(m.parts[0], BASE).href); throw new Error(`${key}: size ${off} ≠ ${m.bytes}`); }
  note(`${fileKey(key)}: ${(m.bytes / 1048576).toFixed(1)} MB (${fromCache}/${m.parts.length} parts from cache)`);
  return out;
}

async function releaseAll(except) {
  for (const k of Object.keys(state.sessions)) if (k !== except) { try { await state.sessions[k].release(); } catch (e) {} delete state.sessions[k]; }
}

async function session(key) {
  if (state.sessions[key]) return state.sessions[key];
  if (state.lowMemory) await releaseAll(key);
  let bytes = await fetchModel(key);
  note(`${key}: creating session…`);
  const t = performance.now();
  const opts = { executionProviders: [state.ep], graphOptimizationLevel: 'all' };
  if (state.lowMemory) { opts.enableCpuMemArena = false; opts.enableMemPattern = false; }
  let s;
  try { s = await state.ort.InferenceSession.create(bytes, opts); }
  catch (e) {
    if (state.ep === 'webgpu') {
      note(`${key}: WebGPU session failed (${e.message}) → WASM float32`);
      await releaseAll(); state.ep = 'wasm';
      if (state.f16) { state.f16 = false; bytes = await fetchModel(key); }
      s = await state.ort.InferenceSession.create(bytes, { ...opts, executionProviders: ['wasm'] });
    }
    else throw e;
  }
  bytes = null;
  note(`${key}: session ready on ${state.ep} in ${Math.round(performance.now() - t)} ms · inputs ${s.inputNames.join(',')} → outputs ${s.outputNames.join(',')}`);
  state.sessions[key] = s;
  return s;
}

async function run(key, feeds) {
  const s = await session(key);
  note(`${key}: inference start [${Object.values(feeds).map(f => f[1].join('×')).join(', ')}]`);
  const t = performance.now();
  const tensors = {};
  for (const [name, [data, dims]] of Object.entries(feeds)) tensors[name] = new state.ort.Tensor('float32', data, dims);
  const out = await s.run(tensors);
  const first = out[s.outputNames[0]];
  const data = first.data instanceof Float32Array ? first.data : Float32Array.from(first.data);
  note(`${key}: inference ${Math.round(performance.now() - t)} ms, output [${first.dims.join('×')}]`);
  for (const t2 of Object.values(out)) t2.dispose && t2.dispose();
  return { data, dims: first.dims };
}

/* ---------- image helpers (float planar RGB) ---------- */
function cnv(w, h) { const c = document.createElement('canvas'); c.width = w; c.height = h; return c; }
// canvas region → planar float [-1,1]
function toPlanar(ctx, w, h) {
  const d = ctx.getImageData(0, 0, w, h).data, n = w * h, o = new Float32Array(3 * n);
  for (let i = 0, p = 0; p < n; p++, i += 4) { o[p] = d[i] / 127.5 - 1; o[n + p] = d[i + 1] / 127.5 - 1; o[2 * n + p] = d[i + 2] / 127.5 - 1; }
  return o;
}
// bilinear resize of planar float, align_corners=false (same as cv2.INTER_LINEAR)
function resize(src, c, sw, sh, dw, dh) {
  const o = new Float32Array(c * dw * dh), sx = sw / dw, sy = sh / dh;
  const x0 = new Int32Array(dw), x1 = new Int32Array(dw), fx = new Float32Array(dw);
  for (let x = 0; x < dw; x++) { let s = (x + .5) * sx - .5; if (s < 0) s = 0; const i = Math.min(sw - 1, Math.floor(s)); x0[x] = i; x1[x] = Math.min(sw - 1, i + 1); fx[x] = s - i; }
  for (let ch = 0; ch < c; ch++) {
    const S = ch * sw * sh, D = ch * dw * dh;
    for (let y = 0; y < dh; y++) {
      let s = (y + .5) * sy - .5; if (s < 0) s = 0; const j = Math.min(sh - 1, Math.floor(s)), j1 = Math.min(sh - 1, j + 1), fy = s - j;
      const r0 = S + j * sw, r1 = S + j1 * sw, od = D + y * dw;
      for (let x = 0; x < dw; x++) { const a = src[r0 + x0[x]] + (src[r0 + x1[x]] - src[r0 + x0[x]]) * fx[x], b = src[r1 + x0[x]] + (src[r1 + x1[x]] - src[r1 + x0[x]]) * fx[x]; o[od + x] = a + (b - a) * fy; }
    }
  }
  return o;
}
function nearest(src, sw, sh, dw, dh) {
  const o = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) { const j = Math.min(sh - 1, Math.floor(y * sh / dh)); for (let x = 0; x < dw; x++) o[y * dw + x] = src[j * sw + Math.min(sw - 1, Math.floor(x * sw / dw))]; }
  return o;
}
function gauss1(src, c, w, h, sigma) {
  const r = Math.max(1, Math.ceil(sigma * 3)), k = new Float32Array(2 * r + 1); let s = 0;
  for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-i * i / (2 * sigma * sigma)); s += k[i + r]; } for (let i = 0; i < k.length; i++) k[i] /= s;
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  for (let ch = 0; ch < c; ch++) { const B = ch * w * h;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let a = 0; for (let i = -r; i <= r; i++) { const xx = Math.min(w - 1, Math.max(0, x + i)); a += src[B + y * w + xx] * k[i + r]; } tmp[B + y * w + x] = a; }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { let a = 0; for (let i = -r; i <= r; i++) { const yy = Math.min(h - 1, Math.max(0, y + i)); a += tmp[B + yy * w + x] * k[i + r]; } out[B + y * w + x] = a; }
  }
  return out;
}

const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
const HOLES = [[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],[362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382],[70,63,105,66,107,55,65,52,53,46],[336,296,334,293,300,276,283,282,295,285],[61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146],[98,97,2,326,327,294,278,4,48,64]];
export const FACE_OUTLINE = OVAL, FACE_HOLES = HOLES;

// skin protection mask (1 = skin that may change) in ROI pixel grid
function protectMask(face, natW, natH, roi, w, h) {
  if (!face.landmarks) { const o = new Float32Array(w * h); o.fill(1); return o; }
  const c = cnv(w, h), g = c.getContext('2d'), sx = w / roi.w, sy = h / roi.h;
  const P = id => [(face.landmarks[id].x * natW - roi.x) * sx, (face.landmarks[id].y * natH - roi.y) * sy];
  const path = ids => { g.beginPath(); ids.forEach((id, i) => { const [x, y] = P(id); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath(); };
  g.fillStyle = '#fff'; path(OVAL); g.fill();
  g.globalCompositeOperation = 'destination-out'; g.strokeStyle = '#000'; g.fillStyle = '#000';
  const fw = Math.hypot(...[0, 1].map(k => P(454)[k] - P(234)[k]));
  g.lineWidth = Math.max(2, fw * 0.025); g.lineJoin = 'round';
  for (const hole of HOLES) { path(hole); g.fill(); g.stroke(); }
  const b = cnv(w, h), bg = b.getContext('2d'); bg.filter = `blur(${Math.max(1, fw * 0.012)}px)`; bg.drawImage(c, 0, 0);
  const d = bg.getImageData(0, 0, w, h).data, o = new Float32Array(w * h);
  for (let i = 0; i < o.length; i++) o[i] = d[i * 4 + 3] / 255;
  return o;
}

// square crop around the face, like upstream get_crop_bbox (side = 1.5 × max(w,h))
export function faceBox(face, natW, natH) {
  let x1, y1, x2, y2;
  if (face.landmarks) { const xs = OVAL.map(i => face.landmarks[i].x * natW), ys = OVAL.map(i => face.landmarks[i].y * natH); x1 = Math.min(...xs); x2 = Math.max(...xs); y1 = Math.min(...ys); y2 = Math.max(...ys); }
  else [x1, y1, x2, y2] = face.bbox;
  const side = Math.max(x2 - x1, y2 - y1) * 1.5, cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
  const L = Math.round(cx - side / 2), T = Math.round(cy - side / 2), R = Math.round(L + side), B = Math.round(T + side);
  const x = Math.max(0, L), y = Math.max(0, T), xe = Math.min(natW, R), ye = Math.min(natH, B);
  return { x, y, w: xe - x, h: ye - y, faceW: x2 - x1 };
}

/**
 * Run the AI models on one face. Heavy; call once per face, then composite() as sliders move.
 * img: HTMLImageElement/canvas at natural resolution. opts.localMax: long side used for blemish inpainting.
 */
export async function analyzeFace(img, face, opts = {}) {
  const natW = img.naturalWidth || img.width, natH = img.naturalHeight || img.height;
  const roi = faceBox(face, natW, natH);
  if (roi.w < 16 || roi.h < 16) throw new Error('face too small');
  const sL = Math.min(1, (opts.localMax || 1024) / Math.max(roi.w, roi.h));
  const wL = Math.max(1, Math.round(roi.w * sL)), hL = Math.max(1, Math.round(roi.h * sL));
  const c = cnv(wL, hL), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high'; g.drawImage(img, roi.x, roi.y, roi.w, roi.h, 0, 0, wL, hL);
  const base = toPlanar(g, wL, hL);
  const protect = opts.protect === false ? null : protectMask(face, natW, natH, roi, wL, hL);
  // 1. blemish detection
  const det768 = resize(base, 3, wL, hL, 768, 768);
  const det = await run('detection', { image: [det768, [1, 3, 768, 768]] });
  const prob768 = new Float32Array(det.data.length);
  for (let i = 0; i < prob768.length; i++) prob768[i] = 1 / (1 + Math.exp(-det.data[i]));
  const prob = nearest(prob768, 768, 768, wL, hL);
  // second look at ~2× zoom (four overlapping tiles): small spots, freckles and dots become visible to the detector
  if (opts.zoomDetect !== false) {
    const tw = Math.round(wL * 0.6), th = Math.round(hL * 0.6), n = wL * hL;
    for (const [ty, tx] of [[0, 0], [0, wL - tw], [hL - th, 0], [hL - th, wL - tw]]) {
      const tile = new Float32Array(3 * tw * th);
      for (let ch = 0; ch < 3; ch++) for (let y = 0; y < th; y++) tile.set(base.subarray(ch * n + (ty + y) * wL + tx, ch * n + (ty + y) * wL + tx + tw), ch * tw * th + y * tw);
      const o = await run('detection', { image: [resize(tile, 3, tw, th, 768, 768), [1, 3, 768, 768]] });
      const p = new Float32Array(o.data.length); for (let i = 0; i < p.length; i++) p[i] = 1 / (1 + Math.exp(-o.data[i]));
      const pt = nearest(p, 768, 768, tw, th);
      for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) { const q = (ty + y) * wL + tx + x; if (pt[y * tw + x] > prob[q]) prob[q] = pt[y * tw + x]; }
    }
  }
  return { roi, wL, hL, base, protect, prob, faceW: roi.faceW, natW, natH, local: null, mg: null };
}

/** blemish mask (1 = blemish to replace) for a strength 0..1. Upstream default (0.35/0.5 thresholds) at 0.6 */
export function blemishMask(r, strength, pigment = 0) {
  const lo = 0.6 - 0.42 * strength, hi = Math.min(0.9, lo + 0.15), n = r.wL * r.hL, m = new Float32Array(n);
  // pigment: where the retouch generator itself wants to lighten the skin by more than t (0–255 levels)
  const t = 4.5 - 3.5 * pigment, pig = pigment > 0 && r.intent ? r.intent : null;
  let count = 0, pigCount = 0;
  for (let i = 0; i < n; i++) {
    const p = r.prob[i]; let v = strength > 0 ? (p >= hi ? 1 : p) : 0; v = p >= lo ? v : 0;
    if (pig && pig[i] > t) { v = 1; pigCount++; }
    if (r.protect) v *= r.protect[i] > .5 ? 1 : 0;
    m[i] = v; if (v > 0) count++;
  }
  if (pig) { // grow the pigment area a little so its soft edge is covered too
    const w = r.wL, h = r.hL, src = m.slice(), R = Math.max(1, Math.round(w / 300));
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; if (src[i] >= 1 || (r.protect && r.protect[i] <= .5)) continue;
      let best = src[i]; for (let dy = -R; dy <= R && best < 1; dy++) for (let dx = -R; dx <= R; dx++) { const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < h && xx >= 0 && xx < w && src[yy * w + xx] >= 1 && pig[yy * w + xx] > t) { best = 1; break; } }
      if (best !== src[i]) { if (!(m[i] > 0)) count++; m[i] = best; } }
  }
  return { mask: m, count, frac: count / n, lo, hi, pigCount };
}
// how much the retouch generator wants to lighten each pixel (luminance, 0–255 levels), at the ROI grid
async function intentMap(r) {
  if (r.intent) return r.intent;
  const g512 = resize(r.base, 3, r.wL, r.hL, 512, 512), N = 512 * 512;
  const mg = (await run('generator', { image: [g512, [1, 3, 512, 512]] })).data, dl = new Float32Array(N);
  for (let p = 0; p < N; p++) { let s = 0; for (let ch = 0; ch < 3; ch++) { const J = (g512[ch * N + p] + 1) / 2; s += LW[ch] * 2 * (mg[ch * N + p] - .5) * (J - J * J); } dl[p] = s * 255; }
  r.intent = resize(dl, 1, 512, 512, r.wL, r.hL);
  return r.intent;
}

/** inpaint detected blemishes (model), then predict the retouch blend layer (model) */
export async function inpaintAndRetouch(r, strength, pigment = 0) {
  if (pigment > 0) await intentMap(r);
  const { mask, count, frac, lo, pigCount } = blemishMask(r, strength, pigment);
  const n = r.wL * r.hL, P = 512, PAD = 32, Q = P + 2 * PAD;
  let local = r.base;
  if (count > 0 && (strength > 0 || pigment > 0)) {
    local = new Float32Array(r.base);
    const H = Math.ceil(r.hL / P) * P, W = Math.ceil(r.wL / P) * P;
    let patches = 0;
    for (let ty = 0; ty < H; ty += P) for (let tx = 0; tx < W; tx += P) {
      // skip patches whose tile has no blemish
      let any = false;
      for (let y = ty; y < Math.min(r.hL, ty + P) && !any; y++) for (let x = tx; x < Math.min(r.wL, tx + P); x++) if (mask[y * r.wL + x] > 0) { any = true; break; }
      if (!any) continue;
      const img = new Float32Array(3 * Q * Q), keep = new Float32Array(Q * Q);
      for (let y = 0; y < Q; y++) for (let x = 0; x < Q; x++) {
        const sy = ty - PAD + y, sx = tx - PAD + x, q = y * Q + x;
        if (sy < 0 || sx < 0 || sy >= r.hL || sx >= r.wL) { keep[q] = 0; continue; } // zero padding, same as upstream
        const p = sy * r.wL + sx, k = 1 - mask[p]; keep[q] = k;
        img[q] = r.base[p] * k; img[Q * Q + q] = r.base[n + p] * k; img[2 * Q * Q + q] = r.base[2 * n + p] * k;
      }
      const out = await run('inpainting', { image: [img, [1, 3, Q, Q]], mask: [keep, [1, 1, Q, Q]] });
      patches++;
      for (let y = 0; y < P; y++) for (let x = 0; x < P; x++) {
        const sy = ty + y, sx = tx + x; if (sy >= r.hL || sx >= r.wL) continue;
        const p = sy * r.wL + sx, m = mask[p]; if (!m) continue;
        const q = (y + PAD) * Q + x + PAD;
        for (let ch = 0; ch < 3; ch++) local[ch * n + p] = r.base[ch * n + p] * (1 - m) + out.data[ch * Q * Q + q] * m;
      }
    }
    note(`blemish mask: ${count} px (${(frac * 100).toFixed(2)}%), threshold ${lo.toFixed(2)}, pigment ${pigCount || 0} px, ${patches} inpainting patch(es)`);
  } else note('blemish mask: nothing above threshold — inpainting skipped');
  r.local = local; r.mask = mask; r.maskCount = count;
  // generator on the blemish-cleaned face
  const g512 = resize(local, 3, r.wL, r.hL, 512, 512);
  const gen = await run('generator', { image: [g512, [1, 3, 512, 512]] });
  r.mg = gen.data; r.base512 = g512;
  r.protect512 = r.protect ? resize(r.protect, 1, r.wL, r.hL, 512, 512) : null;
  r.dlow = null;
  return r;
}

const diffuse = u => Math.min(1, u * 25, (1 - u) * 25); // upstream gen_diffuse_mask: 20px ramp on 500px
const LW = [0.299, 0.587, 0.114];

// generator change at 512, with its broad (overall brightness / colour) part extracted
function lowPart(r, degree) {
  const key = degree.toFixed(3);
  if (r.dlow && r.dlowKey === key) return r.dlow;
  const N = 512 * 512, D = new Float32Array(3 * N);
  for (let y = 0; y < 512; y++) for (let x = 0; x < 512; x++) {
    const p = y * 512 + x, wgt = diffuse((x + .5) / 512) * diffuse((y + .5) / 512) * (r.protect512 ? r.protect512[p] : 1);
    for (let ch = 0; ch < 3; ch++) { const J = (r.base512[ch * N + p] + 1) / 2, mg = (r.mg[ch * N + p] - .5) * degree * wgt; D[ch * N + p] = 2 * mg * (J - J * J); }
  }
  const sigma = Math.max(2, r.faceW * 512 / Math.max(r.roi.w, r.roi.h) * 0.06);
  r.dlow = gauss1(D, 3, 512, 512, sigma); r.dlowKey = key;
  return r.dlow;
}

/**
 * Paint the AI result of one face onto ctx (which already holds the original image at `scale`).
 * opts: { blemish: bool, degree: 0..1, keepColour: bool (default true), raw: bool (upstream formula, for comparison) }
 */
export function composite(ctx, r, scale, opts) {
  // opts.ox/oy: canvas origin in scaled photo pixels (to paint a crop of the photo)
  const tx = Math.round(r.roi.x * scale - (opts.ox || 0)), ty = Math.round(r.roi.y * scale - (opts.oy || 0));
  const tw = Math.max(1, Math.round(r.roi.w * scale)), th = Math.max(1, Math.round(r.roi.h * scale));
  const xs = Math.max(0, -tx), ys = Math.max(0, -ty), xe = Math.min(tw, ctx.canvas.width - tx), ye = Math.min(th, ctx.canvas.height - ty);
  const W = xe - xs, H = ye - ys;
  if (W < 1 || H < 1 || !r.mg) return;
  const im = ctx.getImageData(tx + xs, ty + ys, W, H), d = im.data, n = r.wL * r.hL, N = 512 * 512;
  const degree = opts.degree ?? 0.7, keepColour = opts.keepColour !== false && !opts.raw;
  const dlow = keepColour ? lowPart(r, degree) : null;
  const sxL = r.wL / tw, syL = r.hL / th, sx5 = 512 / tw, sy5 = 512 / th;
  const samp = (arr, off, sw, sh, fx, fy) => { const x0 = Math.min(sw - 1, Math.max(0, Math.floor(fx))), y0 = Math.min(sh - 1, Math.max(0, Math.floor(fy))), x1 = Math.min(sw - 1, x0 + 1), y1 = Math.min(sh - 1, y0 + 1), ax = Math.min(1, Math.max(0, fx - x0)), ay = Math.min(1, Math.max(0, fy - y0)); const a = arr[off + y0 * sw + x0] + (arr[off + y0 * sw + x1] - arr[off + y0 * sw + x0]) * ax, b = arr[off + y1 * sw + x0] + (arr[off + y1 * sw + x1] - arr[off + y1 * sw + x0]) * ax; return a + (b - a) * ay; };
  for (let y = ys; y < ye; y++) {
    const fyL = (y + .5) * syL - .5, fy5 = (y + .5) * sy5 - .5, v = (y + .5) / th;
    for (let x = xs; x < xe; x++) {
      const i = ((y - ys) * W + (x - xs)) * 4, fxL = (x + .5) * sxL - .5, fx5 = (x + .5) * sx5 - .5, u = (x + .5) / tw;
      let R = d[i], G = d[i + 1], B = d[i + 2];
      // 1. inpainted blemish pixels only
      if (opts.blemish && r.maskCount) {
        const m = samp(r.mask, 0, r.wL, r.hL, fxL, fyL);
        if (m > 0.001) {
          R = R * (1 - m) + (samp(r.local, 0, r.wL, r.hL, fxL, fyL) + 1) * 127.5 * m;
          G = G * (1 - m) + (samp(r.local, n, r.wL, r.hL, fxL, fyL) + 1) * 127.5 * m;
          B = B * (1 - m) + (samp(r.local, 2 * n, r.wL, r.hL, fxL, fyL) + 1) * 127.5 * m;
        }
      }
      // 2. generator blend layer: pred = (1-2mg)·I² + 2mg·I  ⇔  I + 2(mg-½)(I-I²)
      if (degree > 0) {
        const wgt = diffuse(u) * diffuse(v) * (opts.raw || !r.protect ? 1 : samp(r.protect, 0, r.wL, r.hL, fxL, fyL));
        if (wgt > 0.001) {
          const J = [R / 255, G / 255, B / 255], dd = [0, 0, 0];
          for (let ch = 0; ch < 3; ch++) { const mg = (samp(r.mg, ch * N, 512, 512, fx5, fy5) - .5) * degree * wgt; dd[ch] = 2 * mg * (J[ch] - J[ch] * J[ch]); }
          if (keepColour) {
            for (let ch = 0; ch < 3; ch++) dd[ch] -= samp(dlow, ch * N, 512, 512, fx5, fy5);
            const dl = dd[0] * LW[0] + dd[1] * LW[1] + dd[2] * LW[2];
            for (let ch = 0; ch < 3; ch++) dd[ch] = dl + (dd[ch] - dl) * 0.5;
          }
          R += dd[0] * 255; G += dd[1] * 255; B += dd[2] * 255;
        }
      }
      d[i] = R; d[i + 1] = G; d[i + 2] = B;
    }
  }
  ctx.putImageData(im, tx + xs, ty + ys);
}

/** red overlay of the detected blemish mask */
export function drawMask(ctx, r, scale) {
  if (!r.mask) return;
  const c = cnv(r.wL, r.hL), g = c.getContext('2d'), id = g.createImageData(r.wL, r.hL);
  for (let i = 0; i < r.mask.length; i++) { const a = r.mask[i]; if (a > 0) { id.data[i * 4] = 255; id.data[i * 4 + 1] = 40; id.data[i * 4 + 2] = 90; id.data[i * 4 + 3] = 90 + a * 165; } }
  g.putImageData(id, 0, 0);
  ctx.drawImage(c, r.roi.x * scale, r.roi.y * scale, r.roi.w * scale, r.roi.h * scale);
}

export async function selfTest() {
  // tiny end-to-end check that each model loads and returns finite numbers of the right shape
  const res = {};
  for (const [key, feeds, dims] of [
    ['detection', { image: [new Float32Array(3 * 768 * 768), [1, 3, 768, 768]] }, '1×1×768×768'],
    ['inpainting', { image: [new Float32Array(3 * 576 * 576), [1, 3, 576, 576]], mask: [new Float32Array(576 * 576).fill(1), [1, 1, 576, 576]] }, '1×3×576×576'],
    ['generator', { image: [new Float32Array(3 * 512 * 512), [1, 3, 512, 512]] }, '1×3×512×512'],
  ]) {
    const t = performance.now();
    try { const o = await run(key, feeds); const ok = o.dims.join('×') === dims && o.data.every(Number.isFinite); res[key] = { ok, ms: Math.round(performance.now() - t), dims: o.dims.join('×') }; }
    catch (e) { res[key] = { ok: false, error: e.message }; }
  }
  return res;
}

/**
 * AI inpainting of an arbitrary brushed region (manual brush).
 * img: planar float [-1,1] 3×576×576, keep: 576×576 (1 = keep pixel, 0 = fill with model).
 * Returns planar float 3×576×576: kept pixels unchanged, holes filled by the inpainting model.
 */
export async function inpaintRegion(img, keep) {
  const Q = 576, n = Q * Q, masked = new Float32Array(3 * n);
  for (let ch = 0; ch < 3; ch++) for (let p = 0; p < n; p++) masked[ch * n + p] = img[ch * n + p] * keep[p];
  const out = await run('inpainting', { image: [masked, [1, 3, Q, Q]], mask: [keep, [1, 1, Q, Q]] });
  const res = new Float32Array(3 * n);
  for (let ch = 0; ch < 3; ch++) for (let p = 0; p < n; p++) res[ch * n + p] = masked[ch * n + p] + (1 - keep[p]) * out.data[ch * n + p];
  return res;
}

/** Run the retouch generator on a 512×512 planar [-1,1] image; returns its blend layer (3×512×512, ~0.5 = no change). */
export async function generatorLayer(img512) {
  const out = await run('generator', { image: [img512, [1, 3, 512, 512]] });
  return out.data;
}
export function blur512(D, sigma) { return gauss1(D, 3, 512, 512, sigma); }
