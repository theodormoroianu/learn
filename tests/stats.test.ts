import { describe, expect, it } from 'vitest';
import {
  acf,
  binomPmf,
  correlation,
  histogram,
  kurtosis,
  mean,
  median,
  mulberry32,
  normal,
  normalCdf,
  normalInv,
  ols,
  poissonPmf,
  quantile,
  range,
  skewness,
  std,
  studentTPdf,
  studentTTail2,
  ticks,
} from '../src/lib/stats';

describe('numerical helpers used by the widgets', () => {
  it('normal CDF and its inverse agree with known values', () => {
    expect(normalCdf(0)).toBeCloseTo(0.5, 7);
    expect(normalCdf(1.96)).toBeCloseTo(0.975, 3);
    expect(normalInv(0.975)).toBeCloseTo(1.959964, 4);
    expect(normalInv(0.01)).toBeCloseTo(-2.326348, 4);
    for (const p of [0.001, 0.2, 0.5, 0.8, 0.999]) expect(normalCdf(normalInv(p))).toBeCloseTo(p, 5);
  });

  it('pmfs sum to one', () => {
    const b = range(41).reduce((s, k) => s + binomPmf(k, 40, 0.3), 0);
    expect(b).toBeCloseTo(1, 10);
    const p = range(80).reduce((s, k) => s + poissonPmf(k, 7.5), 0);
    expect(p).toBeCloseTo(1, 8);
  });

  it('Student-t density integrates to one and tails match tables', () => {
    let area = 0;
    for (let x = -200; x < 200; x += 0.01) area += studentTPdf(x, 5) * 0.01;
    expect(area).toBeCloseTo(1, 2);
    // two-sided 5% critical value of t(10) is 2.228
    expect(studentTTail2(2.228, 10)).toBeCloseTo(0.05, 3);
  });

  it('moments of a large normal sample', () => {
    const r = mulberry32(42);
    const xs = range(100_000).map(() => normal(r, 3, 2));
    expect(mean(xs)).toBeCloseTo(3, 1);
    expect(std(xs)).toBeCloseTo(2, 1);
    expect(Math.abs(skewness(xs))).toBeLessThan(0.05);
    expect(Math.abs(kurtosis(xs))).toBeLessThan(0.1);
    expect(median(xs)).toBeCloseTo(3, 1);
  });

  it('quantile interpolates linearly like NumPy', () => {
    expect(quantile([1, 2, 3, 4], 0.5)).toBe(2.5);
    expect(quantile([10, 20, 30], 0.25)).toBe(15);
  });

  it('OLS recovers a known line', () => {
    const r = mulberry32(1);
    const xs = range(5000).map(() => normal(r));
    const ys = xs.map((x) => 1 + 2 * x + normal(r, 0, 0.5));
    const fit = ols(xs, ys);
    expect(fit.slope).toBeCloseTo(2, 1);
    expect(fit.intercept).toBeCloseTo(1, 1);
    expect(correlation(xs, ys)).toBeGreaterThan(0.95);
  });

  it('acf of an AR(1) decays like phi^k', () => {
    const r = mulberry32(3);
    const xs = [0];
    for (let t = 1; t < 50_000; t++) xs.push(0.7 * xs[t - 1] + normal(r));
    const a = acf(xs, 3);
    expect(a[0]).toBeCloseTo(1, 10);
    expect(a[1]).toBeCloseTo(0.7, 1);
    expect(a[2]).toBeCloseTo(0.49, 1);
  });

  it('histogram counts every in-range point and ticks are nice', () => {
    const h = histogram([0, 0.5, 1, 1.5, 2], 0, 2, 4);
    expect(h.counts.reduce((a, b) => a + b, 0)).toBe(5);
    expect(ticks(0, 10, 5)).toEqual([0, 2, 4, 6, 8, 10]);
  });
});
