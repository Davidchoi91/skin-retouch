// Face finding with MediaPipe Face Landmarker.
// The detector shrinks the whole picture to a small square, so faces in tall/wide or large photos
// can become too small to find. We therefore also search overlapping square tiles and merge results.
const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];

function box(lm) {
  let x1 = 1, y1 = 1, x2 = 0, y2 = 0;
  for (const i of OVAL) { const p = lm[i]; if (p.x < x1) x1 = p.x; if (p.x > x2) x2 = p.x; if (p.y < y1) y1 = p.y; if (p.y > y2) y2 = p.y; }
  return { x1, y1, x2, y2, cx: (x1 + x2) / 2, cy: (y1 + y2) / 2, w: x2 - x1, h: y2 - y1 };
}

function run(landmarker, src, sx, sy, sw, sh, W, H, max) {
  const s = Math.min(1, max / Math.max(sw, sh));
  const c = document.createElement('canvas'); c.width = Math.max(1, Math.round(sw * s)); c.height = Math.max(1, Math.round(sh * s));
  c.getContext('2d').drawImage(src, sx, sy, sw, sh, 0, 0, c.width, c.height);
  return landmarker.detect(c).faceLandmarks.map(lm => lm.map(p => ({ x: (sx + p.x * sw) / W, y: (sy + p.y * sh) / H, z: p.z })));
}

// faces touching a tile border are likely cut off; keep the one with the most room
function margin(b, t, W, H) {
  const L = t.sx / W, T = t.sy / H, R = (t.sx + t.sw) / W, B = (t.sy + t.sh) / H;
  return Math.min(b.x1 - L, b.y1 - T, R - b.x2, B - b.y2) / Math.max(b.w, b.h);
}

export function findFaces(landmarker, img, log = () => {}) {
  const W = img.naturalWidth || img.width, H = img.naturalHeight || img.height;
  const found = []; // {lm, b, score}
  const add = (list, tile) => {
    for (const lm of list) {
      const b = box(lm); if (b.w <= 0 || b.h <= 0) continue;
      const score = tile ? margin(b, tile, W, H) : 1;
      const dup = found.find(f => Math.hypot(f.b.cx - b.cx, (f.b.cy - b.cy) * H / W) < Math.max(f.b.w, b.w) * 0.5);
      if (dup) { if (score > dup.score) { dup.lm = lm; dup.b = b; dup.score = score; } }
      else found.push({ lm, b, score });
    }
  };
  add(run(landmarker, img, 0, 0, W, H, W, H, 1600), null);
  const passes = [];
  const short = Math.min(W, H);
  // level 1: squares of the short side along the long side (half overlap)
  passes.push(short);
  // level 2: smaller squares for small / distant faces (group photos)
  passes.push(Math.round(short / 2));
  for (const side of passes) {
    if (side < 160) continue;
    if (side === passes[1] && found.length) break; // only go finer when nothing was found
    const step = Math.round(side / 2), tiles = [];
    for (let y = 0; y + side <= H + step - 1; y += step) for (let x = 0; x + side <= W + step - 1; x += step) {
      const sx = Math.min(x, W - side), sy = Math.min(y, H - side);
      if (!tiles.some(t => t.sx === sx && t.sy === sy)) tiles.push({ sx, sy, sw: side, sh: side });
    }
    for (const t of tiles) add(run(landmarker, img, t.sx, t.sy, t.sw, t.sh, W, H, 1024), t);
    log(`face search: ${tiles.length} tile(s) of ${side}px → ${found.length} face(s)`);
  }
  return found.map(f => f.lm);
}
