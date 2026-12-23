// src/img_lite.py と同じ手順:64x64 に面積平均で縮め、輝度・彩度・64 色の最多の割合・輪郭の強さを出す
export async function photoFeatures(file) {
  const bmp = await createImageBitmap(file);
  const W = bmp.width, H = bmp.height;
  const cv = new OffscreenCanvas(W, H), ctx = cv.getContext('2d');
  ctx.drawImage(bmp, 0, 0);
  const src = ctx.getImageData(0, 0, W, H).data;
  const S = 64, out = new Float32Array(S * S * 3);
  const sx = W / S, sy = H / S;
  for (let oy = 0; oy < S; oy++) {
    const y0 = oy * sy, y1 = y0 + sy;
    for (let ox = 0; ox < S; ox++) {
      const x0 = ox * sx, x1 = x0 + sx;
      let r = 0, g = 0, b = 0, wsum = 0;
      for (let y = Math.floor(y0); y < Math.ceil(y1); y++) {
        const wy = Math.min(y + 1, y1) - Math.max(y, y0);
        for (let x = Math.floor(x0); x < Math.ceil(x1); x++) {
          const w = wy * (Math.min(x + 1, x1) - Math.max(x, x0)), i = (y * W + x) * 4;
          r += src[i] * w; g += src[i + 1] * w; b += src[i + 2] * w; wsum += w;
        }
      }
      const o = (oy * S + ox) * 3;
      out[o] = r / wsum / 255; out[o + 1] = g / wsum / 255; out[o + 2] = b / wsum / 255;
    }
  }
  const lum = new Float32Array(S * S), hist = new Uint32Array(64);
  let lsum = 0, ssum = 0;
  for (let k = 0; k < S * S; k++) {
    const r = out[k * 3], g = out[k * 3 + 1], b = out[k * 3 + 2];
    const l = 0.299 * r + 0.587 * g + 0.114 * b; lum[k] = l; lsum += l;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b); ssum += mx > 0 ? (mx - mn) / mx : 0;
    const q = c => Math.min(Math.floor(c * 4), 3);
    hist[q(r) * 16 + q(g) * 4 + q(b)]++;
  }
  const lm = lsum / (S * S);
  let v = 0; for (const l of lum) v += (l - lm) ** 2;
  let ex = 0, ey = 0;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    if (y < S - 1) ey += Math.abs(lum[(y + 1) * S + x] - lum[y * S + x]);
    if (x < S - 1) ex += Math.abs(lum[y * S + x + 1] - lum[y * S + x]);
  }
  const n1 = (S - 1) * S;
  return { w: W, h: H, aspect: W / H, lum: lm, lumsd: Math.sqrt(v / (S * S)), sat: ssum / (S * S), dom: Math.max(...hist) / (S * S), edge: (ey / n1 + ex / n1) / 2 };
}
