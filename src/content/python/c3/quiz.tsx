import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'You need one row per symbol with the total volume. Which do you use?',
    options: ['`df.with_columns(pl.col("vol").sum().over("sym"))`', '`df.group_by("sym").agg(pl.col("vol").sum())`', '`df.select(pl.col("vol").sum())`', '`df.filter(pl.col("vol").sum())`'],
    answer: 1,
    explain: 'group_by.agg collapses to one row per group; over keeps all rows.',
  },
  {
    type: 'mcq',
    prompt: 'What does `pl.col("pnl").cum_sum().over("strategy")` compute?',
    options: ['Total pnl per strategy on every row', 'A running pnl that restarts for each strategy, in row order', 'A rolling window sum', 'The global running pnl'],
    answer: 1,
    explain: 'cum_sum is evaluated within each group and mapped back to rows.',
  },
  {
    type: 'mcq',
    prompt: 'What does `pl.col("ret").rank(descending=True).over("date") <= 3` select in a filter?',
    options: ['The 3 dates with the highest returns', 'The top-3 returns on each date', 'Returns above 3%', 'The first 3 rows'],
    answer: 1,
    explain: 'Ranks are computed within each date, so this keeps three rows per date (more if tied).',
  },
  {
    type: 'mcq',
    prompt: 'Inside `agg`, how do you get the mean `px` of only the buy fills (`qty > 0`)?',
    options: ['`pl.col("px").mean().filter(pl.col("qty") > 0)`', '`pl.col("px").filter(pl.col("qty") > 0).mean()`', '`pl.col("px").mean(pl.col("qty") > 0)`', '`pl.when(qty>0).mean()`'],
    answer: 1,
    explain: 'Filter the values first, then aggregate.',
  },
  {
    type: 'mcq',
    prompt: 'What type is the `px` column after `df.group_by("sym").agg(pl.col("px"))` if px was Float64?',
    options: ['Float64', 'List(Float64)', 'Struct', 'Object'],
    answer: 1,
    explain: 'Unaggregated values are collected per group into lists.',
  },
  {
    type: 'mcq',
    prompt: 'Which expressions compute a VWAP (volume-weighted average price) per symbol inside `group_by("sym").agg(...)`?',
    options: [
      '`(pl.col("px") * pl.col("vol")).sum() / pl.col("vol").sum()`',
      '`pl.col("px").mean() * pl.col("vol").mean()`',
      '`pl.col("px").dot(pl.col("vol")) / pl.col("vol").sum()`',
      '`(pl.col("px") * pl.col("vol")).mean()`',
    ],
    answer: [0, 2],
    explain: 'VWAP = Σ px·vol / Σ vol; `dot` computes the same numerator.',
  },
  {
    type: 'code',
    prompt: 'Compute each fill’s share of its strategy’s gross notional (|qty|·px divided by the strategy total), and its running notional within the strategy in `seq` order.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def notional_shares(f: pl.DataFrame) -> pl.DataFrame:',
      '    notional = pl.col("qty").abs() * pl.col("px")',
      '    return f.with_columns(',
      {
        options: [
          '        share=notional / notional.sum().over("strategy"),',
          '        share=(notional / notional.sum()).over("seq"),',
          '        share=notional / notional.sum(),',
        ],
        answer: 0,
        explain: 'Divide each row by its group’s total. Without over, you divide by the grand total across strategies.',
      },
      {
        options: [
          '        running=notional.cum_sum().over("strategy", order_by="seq"),',
          '        running=notional.cum_sum().over("seq"),',
          '        running=notional.sum().over("strategy"),',
        ],
        answer: 0,
        explain: 'Cumulative sum per strategy, ordered by seq — correct even if the input is shuffled.',
      },
      '    )',
    ],
    harness: `f = pl.DataFrame({"strategy": ["a", "b", "a", "a"], "seq": [2, 1, 1, 3], "qty": [-10, 5, 10, 20], "px": [2.0, 4.0, 1.0, 1.0]})
out = notional_shares(f)
print(out)
a = out.filter(pl.col("strategy") == "a").sort("seq")
assert a["share"].to_list() == [10/50, 20/50, 20/50]
assert a["running"].to_list() == [10.0, 30.0, 50.0]
print("✓ all tests passed")`,
  },
  {
    type: 'code',
    prompt: 'Build a cross-sectional momentum signal: for each date, z-score the 3-day return across symbols, and keep the top 2 symbols per date.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def top_momentum(px: pl.DataFrame) -> pl.DataFrame:',
      '    ret3 = pl.col("close").pct_change(3).over("sym", order_by="date")',
      '    return (',
      '        px.with_columns(ret3=ret3)',
      '        .drop_nulls("ret3")',
      {
        options: [
          '        .with_columns(z=((pl.col("ret3") - pl.col("ret3").mean()) / pl.col("ret3").std()).over("date"))',
          '        .with_columns(z=((pl.col("ret3") - pl.col("ret3").mean()) / pl.col("ret3").std()).over("sym"))',
          '        .with_columns(z=(pl.col("ret3") - pl.col("ret3").mean()) / pl.col("ret3").std())',
        ],
        answer: 0,
        explain: 'Cross-sectional = across symbols on the same date, so the window key is the date.',
      },
      {
        options: [
          '        .filter(pl.col("z").rank(descending=True).over("date") <= 2)',
          '        .filter(pl.col("z").rank(descending=True) <= 2)',
          '        .group_by("date").head(2)',
        ],
        answer: 0,
        explain: 'Rank within each date. A global rank would keep only 2 rows overall; head(2) takes the first two rows, not the best two.',
      },
      '        .sort("date", "z", descending=[False, True])',
      '    )',
    ],
    harness: `import numpy as np
rng = np.random.default_rng(0)
dates = list(range(10)); syms = ["A", "B", "C", "D", "E"]
px = pl.DataFrame({"date": [d for d in dates for _ in syms], "sym": syms * len(dates),
                   "close": (100 * np.exp(np.cumsum(rng.normal(0, 0.02, (10, 5)), axis=0))).ravel()})
out = top_momentum(px)
print(out.head(6))
assert out.group_by("date").len()["len"].max() == 2
assert out["date"].min() == 3
print("✓ all tests passed")`,
  },
];

export default quiz;
