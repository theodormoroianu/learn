import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'After `trades.join(ref, on="sym", how="left")`, the total traded quantity doubled. Most likely cause?',
    options: ['A Polars bug', '`ref` has duplicate `sym` keys', 'Null keys in trades', 'Left joins always duplicate'],
    answer: 1,
    explain: 'Each duplicate key on the right duplicates matching left rows. `validate="m:1"` catches it.',
  },
  {
    type: 'mcq',
    prompt: 'Which joins return only columns from the left frame?',
    options: ['inner', 'semi', 'anti', 'left'],
    answer: [1, 2],
    explain: 'semi/anti are filtering joins.',
  },
  {
    type: 'mcq',
    prompt: 'What must hold before calling `join_asof(on="ts")`?',
    options: ['Both frames sorted by ts', 'ts must be unique', 'Both frames have the same height', 'ts must be an integer'],
    answer: 0,
    explain: 'The as-of algorithm walks both sorted keys like a merge.',
  },
  {
    type: 'mcq',
    prompt: 'You have one Parquet file per trading day for 5 years. What is the idiomatic way to analyse them together?',
    options: [
      'Read each with read_parquet in a loop and concat',
      '`pl.scan_parquet("dir/*.parquet")` and build a lazy query',
      'Convert them to CSV first',
      'Use pandas',
    ],
    answer: 1,
    explain: 'A glob scan treats all files as one lazy table, reading only needed columns/rows, in parallel.',
  },
  {
    type: 'mcq',
    prompt: '`df.pivot(on="venue", index="strategy", values="qty")` raises because a (strategy, venue) pair occurs twice. Fix?',
    options: ['Use `unpivot` instead', 'Pass `aggregate_function="sum"` (or another aggregation)', 'Sort first', 'Drop duplicates of venue'],
    answer: 1,
    explain: 'Pivot needs to know how to combine multiple values per cell.',
  },
  {
    type: 'mcq',
    prompt: 'What is the result type of `pl.col("order").struct.field("qty")` on a Struct column with a qty field of type Int64?',
    options: ['Struct', 'Int64', 'List(Int64)', 'String'],
    answer: 1,
    explain: 'Extracting a field returns that field as a normal column.',
  },
  {
    type: 'code',
    prompt: 'Find symbols that traded on a day but have no closing price that day (data-quality check). Return distinct `(date, sym)` pairs.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def missing_closes(trades: pl.DataFrame, closes: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: ['        trades.select("date", "sym").unique()', '        trades.unique()', '        trades.select("date", "sym")'],
        answer: 0,
        explain: 'Reduce to distinct keys first; we only care about which (date, sym) pairs traded.',
      },
      {
        options: ['        .join(closes, on=["date", "sym"], how="anti")', '        .join(closes, on=["date", "sym"], how="semi")', '        .join(closes, on="sym", how="anti")'],
        answer: 0,
        explain: 'Anti-join on both keys: keep pairs with no matching close. Joining on sym alone would ignore the date.',
      },
      '        .sort("date", "sym")',
      '    )',
    ],
    harness: `trades = pl.DataFrame({"date": [1, 1, 1, 2, 2], "sym": ["A", "A", "B", "A", "C"]})
closes = pl.DataFrame({"date": [1, 2, 2], "sym": ["A", "A", "B"], "close": [10.0, 11.0, 5.0]})
out = missing_closes(trades, closes)
print(out)
assert out.rows() == [(1, "B"), (2, "C")]
print("✓ all tests passed")`,
  },
  {
    type: 'code',
    prompt: 'Compute each symbol’s weight in a daily equal-notional portfolio: given positions `(date, sym, qty)` and prices `(date, sym, close)`, weight = notional / total notional of that date.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def weights(pos: pl.DataFrame, px: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: [
          '        pos.join(px, on=["date", "sym"], how="left", validate="1:1")',
          '        pos.join(px, on="date", how="left")',
          '        pl.concat([pos, px], how="horizontal")',
        ],
        answer: 0,
        explain: 'Match each position with its price on the same date for the same symbol; validate that keys are unique on both sides.',
      },
      '        .with_columns(notional=pl.col("qty") * pl.col("close"))',
      {
        options: [
          '        .with_columns(weight=pl.col("notional") / pl.col("notional").sum().over("date"))',
          '        .with_columns(weight=pl.col("notional") / pl.col("notional").sum())',
          '        .group_by("date").agg(weight=pl.col("notional") / pl.col("notional").sum())',
        ],
        answer: 0,
        explain: 'Normalise within each date while keeping rows. A global sum mixes dates; the group_by version yields lists.',
      },
      '    )',
    ],
    harness: `pos = pl.DataFrame({"date": [1, 1, 2], "sym": ["A", "B", "A"], "qty": [10, 20, 5]})
px = pl.DataFrame({"date": [1, 1, 2], "sym": ["A", "B", "A"], "close": [3.0, 1.0, 4.0]})
out = weights(pos, px)
print(out)
assert out.filter(pl.col("date") == 1)["weight"].to_list() == [0.6, 0.4]
assert out.filter(pl.col("date") == 2)["weight"].to_list() == [1.0]
print("✓ all tests passed")`,
  },
];

export default quiz;
