/** Small numerical toolkit used by the interactive statistics widgets. */

export type Rng = () => number;

/** Fast deterministic PRNG (mulberry32). */
export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const randomSeed = () => (Math.random() * 2 ** 32) >>> 0;

export function normal(rng: Rng, mu = 0, sigma = 1): number {
  let u = 0;
  while (u === 0) u = rng();
  const v = rng();
  return mu + sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function exponential(rng: Rng, rate = 1) {
  return -Math.log(1 - rng()) / rate;
}

export function chiSquare(rng: Rng, df: number) {
  let s = 0;
  for (let i = 0; i < df; i++) {
    const z = normal(rng);
    s += z * z;
  }
  return s;
}

export function studentT(rng: Rng, df: number) {
  return normal(rng) / Math.sqrt(chiSquare(rng, df) / df);
}

export const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
export const mean = (xs: number[]) => (xs.length ? sum(xs) / xs.length : NaN);

export function variance(xs: number[], ddof = 1) {
  const m = mean(xs);
  let s = 0;
  for (const x of xs) s += (x - m) ** 2;
  return s / (xs.length - ddof);
}
export const std = (xs: number[], ddof = 1) => Math.sqrt(variance(xs, ddof));

export function quantile(xs: number[], q: number) {
  const s = [...xs].sort((a, b) => a - b);
  const pos = (s.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - lo);
}
export const median = (xs: number[]) => quantile(xs, 0.5);

export function skewness(xs: number[]) {
  const m = mean(xs);
  const s = std(xs, 0);
  return mean(xs.map((x) => ((x - m) / s) ** 3));
}
/** Excess kurtosis (normal = 0). */
export function kurtosis(xs: number[]) {
  const m = mean(xs);
  const s = std(xs, 0);
  return mean(xs.map((x) => ((x - m) / s) ** 4)) - 3;
}

export function correlation(xs: number[], ys: number[]) {
  const mx = mean(xs);
  const my = mean(ys);
  let sxy = 0,
    sxx = 0,
    syy = 0;
  for (let i = 0; i < xs.length; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) ** 2;
    syy += (ys[i] - my) ** 2;
  }
  return sxy / Math.sqrt(sxx * syy);
}

export function ols(xs: number[], ys: number[]) {
  const mx = mean(xs);
  const my = mean(ys);
  let sxy = 0,
    sxx = 0;
  for (let i = 0; i < xs.length; i++) {
    sxy += (xs[i] - mx) * (ys[i] - my);
    sxx += (xs[i] - mx) ** 2;
  }
  const slope = sxy / sxx;
  const intercept = my - slope * mx;
  let ssr = 0,
    sst = 0;
  for (let i = 0; i < xs.length; i++) {
    ssr += (ys[i] - (intercept + slope * xs[i])) ** 2;
    sst += (ys[i] - my) ** 2;
  }
  const n = xs.length;
  const sigma2 = ssr / Math.max(1, n - 2);
  return { slope, intercept, r2: 1 - ssr / sst, seSlope: Math.sqrt(sigma2 / sxx), residualSd: Math.sqrt(sigma2) };
}

export function histogram(xs: number[], lo: number, hi: number, bins: number) {
  const counts = new Array(bins).fill(0);
  const w = (hi - lo) / bins;
  for (const x of xs) {
    const i = Math.floor((x - lo) / w);
    if (i >= 0 && i < bins) counts[i]++;
    else if (x === hi) counts[bins - 1]++;
  }
  return { counts, width: w, edges: counts.map((_, i) => lo + i * w) };
}

export function acf(xs: number[], maxLag: number) {
  const m = mean(xs);
  const d = xs.map((x) => x - m);
  const denom = d.reduce((a, b) => a + b * b, 0);
  const out: number[] = [];
  for (let k = 0; k <= maxLag; k++) {
    let s = 0;
    for (let t = k; t < d.length; t++) s += d[t] * d[t - k];
    out.push(s / denom);
  }
  return out;
}

// ---------- special functions & densities ----------

export function erf(x: number) {
  // Abramowitz–Stegun 7.1.26 (max error ~1.5e-7)
  const sign = Math.sign(x);
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return sign * y;
}

export const normalPdf = (x: number, mu = 0, s = 1) => Math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
export const normalCdf = (x: number, mu = 0, s = 1) => 0.5 * (1 + erf((x - mu) / (s * Math.SQRT2)));

/** Inverse standard normal CDF (Acklam's algorithm). */
export function normalInv(p: number): number {
  const a = [-39.69683028665376, 220.9460984245205, -275.928510446969, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > 1 - pl) return -normalInv(1 - p);
  const q = p - 0.5;
  const r = q * q;
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

export function lgamma(x: number): number {
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + g + 0.5;
  for (let i = 1; i < g + 2; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

export function studentTPdf(x: number, df: number) {
  return Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI) - ((df + 1) / 2) * Math.log(1 + (x * x) / df));
}

/** Two-sided tail probability P(|T| > |t|) via numerical integration (fine for widgets). */
export function studentTTail2(t: number, df: number) {
  const a = Math.abs(t);
  const steps = 2000;
  const hi = a + 60;
  const h = (hi - a) / steps;
  let s = 0;
  for (let i = 0; i <= steps; i++) {
    const w = i === 0 || i === steps ? 1 : i % 2 ? 4 : 2;
    s += w * studentTPdf(a + i * h, df);
  }
  return Math.min(1, 2 * (s * h) / 3);
}

export function lognormalPdf(x: number, mu = 0, s = 1) {
  if (x <= 0) return 0;
  return Math.exp(-((Math.log(x) - mu) ** 2) / (2 * s * s)) / (x * s * Math.sqrt(2 * Math.PI));
}

export function lchoose(n: number, k: number) {
  return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1);
}
export const binomPmf = (k: number, n: number, p: number) =>
  p === 0 ? (k === 0 ? 1 : 0) : p === 1 ? (k === n ? 1 : 0) : Math.exp(lchoose(n, k) + k * Math.log(p) + (n - k) * Math.log(1 - p));
export const poissonPmf = (k: number, lambda: number) => Math.exp(k * Math.log(lambda) - lambda - lgamma(k + 1));

/** "Nice" tick values for an axis. */
export function ticks(lo: number, hi: number, count = 5): number[] {
  if (!(hi > lo)) return [lo];
  const span = hi - lo;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const norm = step0 / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const start = Math.ceil(lo / step) * step;
  const out: number[] = [];
  for (let v = start; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

export function fmt(x: number, digits = 2) {
  if (!Number.isFinite(x)) return '—';
  if (Math.abs(x) >= 1e4) return x.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return x.toFixed(digits);
}

export const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);
