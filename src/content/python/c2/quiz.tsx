import type { Question } from '../../types';

const quiz: Question[] = [
  {
    type: 'mcq',
    prompt: 'What is the result shape of `df.select(pl.col("px").mean(), pl.col("qty").sum())` on a 1000-row frame?',
    options: ['(1000, 2)', '(1, 2)', '(2, 1)', '(1000, 1)'],
    answer: 1,
    explain: 'Both expressions aggregate to a single value, so the result is one row.',
  },
  {
    type: 'mcq',
    prompt: 'Which call parses the string column `px` into floats, producing null where parsing fails?',
    options: ['`pl.col("px").cast(pl.Float64)`', '`pl.col("px").cast(pl.Float64, strict=False)`', '`pl.col("px").str.to_float()`', '`pl.col("px").astype(float)`'],
    answer: 1,
    explain: 'Casts are strict by default and raise on failure.',
  },
  {
    type: 'mcq',
    prompt: 'How do you add a constant string column `venue = "XNAS"`?',
    options: ['`df.with_columns(venue="XNAS")`', '`df.with_columns(venue=pl.lit("XNAS"))`', '`df["venue"] = "XNAS"`', '`df.with_columns(pl.col("XNAS").alias("venue"))`'],
    answer: 1,
    explain: 'A bare string is interpreted as a column name. (Polars frames don’t support item assignment.)',
  },
  {
    type: 'mcq',
    prompt: 'Why is `map_elements` discouraged?',
    options: [
      'It is deprecated',
      'It calls back into Python per element: slow, single-threaded and opaque to the optimiser',
      'It only works on strings',
      'It mutates the frame in place',
    ],
    answer: 1,
    explain: 'Prefer native expressions; use `map_batches` with NumPy if you really need custom vectorised code.',
  },
  {
    type: 'mcq',
    prompt: '`pl.col("^px_.*$") * 100` on a frame with columns px_bid, px_ask, qty produces:',
    options: ['One column named `^px_.*$`', 'Two columns `px_bid`, `px_ask`, each multiplied by 100', 'Three columns', 'An error — regexes are not supported'],
    answer: 1,
    explain: 'Regex column selection expands into one expression per matching column, keeping names.',
  },
  {
    type: 'mcq',
    prompt: 'Which of these are true about Polars DataFrames?',
    options: [
      'They are immutable: methods return new frames',
      'Unchanged columns are shared between the old and new frame (no copy)',
      'Row labels are kept in an index',
      'Each column has exactly one dtype',
    ],
    answer: [0, 1, 3],
    explain: 'Columns are reference-counted Arrow buffers; there is no index.',
  },
  {
    type: 'code',
    prompt: 'Clean a quotes frame: drop rows where bid or ask is null, compute `mid` and `spread_bp` (spread / mid × 10 000), and keep only rows with a positive spread.',
    lang: 'python',
    lines: [
      'import polars as pl',
      '',
      'def clean_quotes(q: pl.DataFrame) -> pl.DataFrame:',
      '    return (',
      {
        options: ['        q.drop_nulls(["bid", "ask"])', '        q.fill_null(0)', '        q.filter(pl.col("bid") != None)'],
        answer: 0,
        explain: '`drop_nulls(subset)` removes rows with nulls in those columns. Comparing with None doesn’t test for null — use `is_not_null()`.',
      },
      {
        options: ['        .with_columns(mid=(pl.col("bid") + pl.col("ask")) / 2)', '        .with_columns(mid=pl.col("bid") + pl.col("ask") / 2)', '        .select(mid=(pl.col("bid") + pl.col("ask")) / 2)'],
        answer: 0,
        explain: 'Parenthesise the sum; and `select` would discard bid/ask, which the next step needs.',
      },
      {
        options: [
          '        .with_columns(spread_bp=(pl.col("ask") - pl.col("bid")) / pl.col("mid") * 10_000)',
          '        .with_columns(spread_bp=(pl.col("ask") - pl.col("bid")) / pl.col("mid").mean() * 10_000)',
          '        .with_columns(spread_bp=pl.col("ask") - pl.col("bid") * 10_000)',
        ],
        answer: 0,
        explain: '`mid` exists now because it was created in the previous `with_columns`. Each row uses its own mid.',
      },
      '        .filter(pl.col("spread_bp") > 0)',
      '    )',
    ],
    harness: `q = pl.DataFrame({"bid": [99.0, None, 100.0, 50.0], "ask": [101.0, 10.0, 100.0, 50.5]})
out = clean_quotes(q)
print(out)
assert out.height == 2
assert abs(out["spread_bp"][0] - 200.0) < 1e-9
print("✓ all tests passed")`,
  },
  {
    type: 'code',
    prompt: 'For every numeric column except `id`, add a min-max scaled copy with suffix `_scaled` ((x − min) / (max − min)).',
    lang: 'python',
    lines: [
      'import polars as pl',
      'import polars.selectors as cs',
      '',
      'def scale(df: pl.DataFrame) -> pl.DataFrame:',
      {
        options: ['    cols = cs.numeric() - cs.by_name("id")', '    cols = pl.col("numeric") - "id"', '    cols = [c for c in df.columns if c != "id"]'],
        answer: 0,
        explain: 'Selector set difference. Option 3 would also include non-numeric columns.',
      },
      '    return df.with_columns(',
      {
        options: [
          '        ((cols - cols.min()) / (cols.max() - cols.min())).name.suffix("_scaled")',
          '        ((cols - cols.min()) / (cols.max() - cols.min())).alias("_scaled")',
          '        (cols / cols.max()).name.suffix("_scaled")',
        ],
        answer: 0,
        explain: 'The expression expands per column; `.name.suffix` gives each result a distinct name. `.alias` would give every expansion the same name (a duplicate-column error).',
      },
      '    )',
    ],
    harness: `df = pl.DataFrame({"id": [1, 2, 3], "a": [0.0, 5.0, 10.0], "b": [2, 4, 6], "s": ["x", "y", "z"]})
out = scale(df)
print(out)
assert out.columns == ["id", "a", "b", "s", "a_scaled", "b_scaled"]
assert out["a_scaled"].to_list() == [0.0, 0.5, 1.0]
print("✓ all tests passed")`,
  },
];

export default quiz;
