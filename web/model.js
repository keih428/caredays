// LightGBM の多クラスの木をそのまま辿る。木 i はクラス i % 5。最後に softmax
export function predictProba(model, x) {
  const v = model.features.map(f => (x[f] === null || x[f] === undefined ? NaN : x[f]));
  const raw = new Array(model.num_class).fill(0);
  model.trees.forEach((t, i) => {
    let n = t;
    while (Array.isArray(n)) {
      const [f, thr, defLeft, l, r] = n;
      const val = v[f];
      n = Number.isNaN(val) ? (defLeft ? l : r) : (val <= thr ? l : r);
    }
    raw[i % model.num_class] += n;
  });
  const m = Math.max(...raw);
  const e = raw.map(r => Math.exp(r - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(z => z / s);
}

// 区間:0 日 / 1-7 / 8-30 / 31-90 / 91 日以上(31-90 日の平均ハザードで延ばす)
const BINS = [[0, 0], [1, 7], [8, 30], [31, 90]];

function sampleDay(p, rnd) {
  let u = rnd(), k = 0;
  while (k < 4 && u > p[k]) { u -= p[k]; k++; }
  if (k < 4) { const [lo, hi] = BINS[k]; return lo + Math.floor(rnd() * (hi - lo + 1)); }
  const s30 = 1 - p[0] - p[1] - p[2];
  const h = Math.max(1e-3, -Math.log(Math.min(1, Math.max(1e-6, p[4] / Math.max(1e-6, s30)))) / 60);
  return 91 - Math.log(1 - rnd()) / h;
}

// 掲載から listed 日たった子の「これから H 日の世話の日数」を n 回引く(まだ引き取られていない条件つき)
export function sampleCare(p, listed, H, n, rnd) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let t, guard = 0;
    do { t = sampleDay(p, rnd); guard++; } while (t <= listed && guard < 200);
    if (t <= listed) t = listed + 1 - Math.log(1 - rnd()) * 30;
    out[i] = Math.min(t - listed, H);
  }
  return out;
}

export function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gauss(rnd) {
  const u = 1 - rnd(), v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
