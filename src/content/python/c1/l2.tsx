import type { Question } from '../../types';
import { Help } from '../../../components/ui/Help';
import { Callout } from '../../../components/lesson/Callout';
import { PyRunner } from '../../../components/lesson/PyRunner';
import { BroadcastWidget } from '../../../widgets/python/BroadcastWidget';

export default function Lesson() {
  return (
    <>
      <p>
        NumPy is the foundation of numerical Python. Even if you’ll mostly use Polars, its core idea —{' '}
        <strong>one typed, contiguous buffer, operated on as a whole</strong> — is exactly the mental model that makes
        Polars fast. (Polars columns are Apache Arrow arrays: the same idea, plus null handling.)
      </p>

      <h2>The ndarray: a typed block of memory</h2>
      <p>
        A Python list is an array of pointers to individually boxed objects. A NumPy array is a single buffer of raw
        machine values plus metadata: <code>dtype</code>, <code>shape</code> and <code>strides</code>.
        <Help title="Shape, strides and views">
          <p>
            For a 2-D array of <code>float64</code> with shape <code>(3, 4)</code> stored row-major (C order), the
            strides are <code>(32, 8)</code>: move 32 bytes to go down a row, 8 bytes to go right a column.
          </p>
          <p>
            Many operations only change the metadata and return a <strong>view</strong> on the same buffer — no copy:
            slicing <code>a[::2]</code> (doubles the stride), transposing <code>a.T</code> (swaps the strides),
            reshaping a contiguous array. Writing through a view modifies the original!
          </p>
          <p>
            Fancy indexing (with an integer array or boolean mask) always returns a <strong>copy</strong>, because the
            selected elements are not evenly spaced in memory.
          </p>
          <p>
            Use <code>np.shares_memory(a, b)</code> to check, and <code>.copy()</code> when you need independence.
          </p>
        </Help>
      </p>
      <PyRunner
        code={`
          import numpy as np

          a = np.arange(12, dtype=np.float64).reshape(3, 4)
          print(a)
          print("dtype:", a.dtype, "shape:", a.shape, "strides:", a.strides, "bytes:", a.nbytes)

          v = a[:, 1]           # a view: column 1
          v[:] = -1             # writes through to a!
          print(a)
          print("view shares memory:", np.shares_memory(a, v))
        `}
      />

      <h2>Vectorisation</h2>
      <p>
        Arithmetic on arrays applies element-wise in compiled loops (“ufuncs”), often using SIMD instructions. Compare
        with the pure-Python loop from the previous lesson:
      </p>
      <PyRunner
        code={`
          import numpy as np, time

          x = np.arange(2_000_000, dtype=np.int64)
          t = time.perf_counter()
          total = int((x * x).sum())
          print(f"numpy: {time.perf_counter() - t:.4f}s  ->", total)

          # Typical finance one-liners
          rng = np.random.default_rng(42)
          prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 250)))   # a random price path
          rets = np.diff(np.log(prices))                                # log returns
          print(f"annualised vol: {rets.std(ddof=1) * np.sqrt(252):.2%}")
          print(f"max drawdown:   {(prices / np.maximum.accumulate(prices) - 1).min():.2%}")
        `}
      />

      <h2>Boolean masks and np.where</h2>
      <p>
        Comparisons produce boolean arrays, which you can use to filter, count, or select element-wise — no{' '}
        <code>if</code> statements needed.
      </p>
      <PyRunner
        code={`
          import numpy as np

          rets = np.array([0.012, -0.004, 0.021, -0.017, 0.003, -0.009])
          up = rets > 0
          print(up, "up days:", up.sum(), "hit rate:", up.mean())
          print("losses only:", rets[~up])

          # vectorised if/else
          signal = np.where(rets > 0.01, 1, np.where(rets < -0.01, -1, 0))
          print("signal:", signal)

          # combine conditions with & | ~ (and parentheses!)
          print(rets[(rets > -0.01) & (rets < 0.01)])
        `}
      />
      <Callout kind="warn" title="and / or don't work on arrays">
        Use <code>&amp;</code>, <code>|</code>, <code>~</code> and parenthesise each comparison:{' '}
        <code>(a &gt; 0) &amp; (a &lt; 1)</code>. Python’s <code>and</code> would try to convert a whole array to one
        bool and raise “truth value of an array is ambiguous”. Polars uses the same operators.
      </Callout>

      <h2>Broadcasting</h2>
      <p>
        Operations between arrays of different shapes follow the <strong>broadcasting</strong> rules: shapes are
        compared from the right, and dimensions of size 1 stretch to fit.
      </p>
      <BroadcastWidget />
      <PyRunner
        code={`
          import numpy as np

          # 4 days x 3 assets of returns
          R = np.array([[ 0.01, 0.02, -0.01],
                        [ 0.00, -0.01, 0.02],
                        [ 0.02, 0.01,  0.00],
                        [-0.01, 0.00,  0.01]])

          weights = np.array([0.5, 0.3, 0.2])          # shape (3,) broadcasts over rows
          print("portfolio returns:", R @ weights)      # matrix product
          print("weighted:", (R * weights).sum(axis=1))  # same thing via broadcasting

          demeaned = R - R.mean(axis=0)                 # (4,3) - (3,): subtract column means
          zscores = demeaned / R.std(axis=0, ddof=1)
          print(zscores.round(2))

          cov = demeaned.T @ demeaned / (len(R) - 1)    # (3,4) @ (4,3) -> (3,3)
          print(np.allclose(cov, np.cov(R, rowvar=False)))
        `}
      />

      <h2>dtypes matter</h2>
      <p>
        The dtype decides memory use and semantics. Integers overflow silently, <code>float32</code> has only ~7
        significant digits, and <code>NaN</code> only exists for floats.
      </p>
      <PyRunner
        code={`
          import numpy as np

          a = np.array([2_000_000_000, 2_000_000_000], dtype=np.int32)
          print(a.sum(dtype=np.int32), "← overflowed!", a.sum(dtype=np.int64))

          x = np.float32(16_777_216.0)
          print(x + np.float32(1.0) == x)        # float32 can't represent 2**24 + 1

          y = np.array([1.0, np.nan, 3.0])
          print(y.mean(), np.nanmean(y))         # NaN propagates; nan-aware variants skip it
          print(np.array([1, 2, 3]) / 2)         # true division -> float64
        `}
      />
      <Callout kind="info" title="From NumPy to Polars">
        Polars columns are typed buffers like NumPy arrays, but every column also carries a <strong>validity
        bitmap</strong>, so missing values (<code>null</code>) work for every dtype — integers, strings, dates — not just
        floats. You can convert with <code>pl.Series(np_array)</code> and <code>series.to_numpy()</code>, often without
        copying.
      </Callout>
    </>
  );
}

export const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What shape results from adding arrays of shape `(5, 1)` and `(3,)`?',
    options: ['`(5, 3)`', '`(5, 1)`', '`(3, 5)`', 'Error: shapes don’t match'],
    answer: 0,
    explain: 'Align right: (5,1) vs (1,3) after padding. Each 1 stretches: result (5,3).',
  },
  {
    type: 'mcq',
    prompt: 'Which operation returns a **view** (no copy) of `a = np.arange(10)`?',
    options: ['`a[::2]`', '`a[[0, 2, 4]]`', '`a[a > 3]`', '`a.copy()`'],
    answer: 0,
    explain: 'Basic slicing only changes offset/strides. Fancy and boolean indexing gather scattered elements into a new array.',
  },
  {
    type: 'mcq',
    prompt: 'How do you select elements of `x` strictly between 0 and 1?',
    options: ['`x[x > 0 and x < 1]`', '`x[(x > 0) & (x < 1)]`', '`x[x > 0 & x < 1]`', '`x[0 < x < 1]`'],
    answer: 1,
    explain: '`&` is element-wise and binds tighter than comparisons, so the parentheses are required. `and` and chained comparisons try to convert the array to a single bool.',
  },
  {
    type: 'mcq',
    prompt: 'Why is `(x * x).sum()` on a NumPy array of 2M ints so much faster than a Python loop?',
    options: [
      'NumPy uses multiple processes',
      'The loop runs in compiled C over a contiguous typed buffer — no per-element bytecode, boxing or type checks',
      'NumPy caches results',
      'Python loops are interpreted twice',
    ],
    answer: 1,
    explain: 'Vectorised ufuncs avoid interpreter overhead and can use SIMD.',
  },
  {
    type: 'code',
    prompt: 'Write `zscore_rows(M)` that standardises each **row** of a 2-D array (subtract the row mean, divide by the row std with ddof=1) using broadcasting.',
    lang: 'python',
    lines: [
      'import numpy as np',
      '',
      'def zscore_rows(M):',
      {
        options: ['    mu = M.mean(axis=1, keepdims=True)', '    mu = M.mean(axis=0)', '    mu = M.mean(axis=1)'],
        answer: 0,
        explain: 'Row means have shape (n,); `keepdims=True` gives (n, 1), which broadcasts across columns. Shape (n,) would broadcast against the columns instead (wrong or an error).',
      },
      {
        options: ['    sd = M.std(axis=1, ddof=1, keepdims=True)', '    sd = M.std(ddof=1)', '    sd = M.std(axis=0, ddof=1, keepdims=True)'],
        answer: 0,
        explain: 'Same axis and keepdims as the mean.',
      },
      {
        options: ['    return (M - mu) / sd', '    return M - mu / sd', '    return [(row - mu) / sd for row in M]'],
        answer: 0,
        explain: 'Operator precedence: parenthesise the subtraction. No Python loop needed.',
      },
    ],
    harness: `M = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 60.0]])
Z = zscore_rows(M)
print(Z.round(3))
assert Z.shape == M.shape
assert np.allclose(Z.mean(axis=1), 0) and np.allclose(Z.std(axis=1, ddof=1), 1)
print("✓ all tests passed")`,
    explain: '`keepdims=True` is the standard trick for reductions you want to broadcast back against the original array.',
  },
];
