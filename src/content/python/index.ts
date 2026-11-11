import type { TrackMeta } from '../types';

export const pythonTrack: TrackMeta = {
  id: 'python',
  title: 'Python · NumPy · Polars',
  tagline: 'Become genuinely proficient with Polars — running live in your browser.',
  description:
    'A quick tour of the Python and NumPy foundations every data person needs, then a deep, hands-on path to Polars proficiency: expressions, aggregations, window functions, joins, reshaping, the lazy engine and time-series work for quantitative finance. Every code cell runs real CPython via WebAssembly.',
  chapters: [
    {
      id: 'foundations',
      title: 'Python & NumPy Foundations',
      summary: 'The Python idioms and NumPy array model that Polars builds upon.',
      lessons: [
        { id: 'python', title: 'Python for data work', summary: 'Comprehensions, generators, dicts, unpacking and functions as values.', minutes: 13, load: () => import('./c1/l1') },
        { id: 'numpy', title: 'NumPy: arrays, dtypes & broadcasting', summary: 'Vectorisation, memory layout, broadcasting rules and boolean masks.', minutes: 17, requires: ['foundations/python'], load: () => import('./c1/l2') },
      ],
      loadQuiz: () => import('./c1/quiz'),
    },
    {
      id: 'basics',
      title: 'Polars Fundamentals',
      summary: 'DataFrames, Series, dtypes and the expression system.',
      lessons: [
        { id: 'dataframes', title: 'DataFrames, Series & dtypes', summary: 'Creating frames, the Arrow memory model, schemas, nulls and inspection.', minutes: 14, requires: ['foundations/numpy'], load: () => import('./c2/l1') },
        { id: 'expressions', title: 'Expressions & contexts', summary: 'select, with_columns, filter, pl.col, when/then/otherwise.', minutes: 18, requires: ['basics/dataframes'], load: () => import('./c2/l2') },
      ],
      loadQuiz: () => import('./c2/quiz'),
    },
    {
      id: 'aggregation',
      title: 'Aggregation & Window Functions',
      summary: 'group_by, list columns, and per-group computations with over().',
      lessons: [
        { id: 'group-by', title: 'group_by & aggregations', summary: 'agg contexts, multiple aggregations, conditional aggregates and lists.', minutes: 15, requires: ['basics/expressions'], load: () => import('./c3/l1') },
        { id: 'windows', title: 'Window functions with over()', summary: 'Per-group ranks, cumulative sums, shifts and returns — without collapsing rows.', minutes: 16, requires: ['aggregation/group-by'], load: () => import('./c3/l2') },
      ],
      loadQuiz: () => import('./c3/quiz'),
    },
    {
      id: 'combining',
      title: 'Joins & Reshaping',
      summary: 'Combine and reshape frames: joins, asof joins, pivots, unpivots and nested data.',
      lessons: [
        { id: 'joins', title: 'Joins & as-of joins', summary: 'inner/left/full/semi/anti, many-to-one validation and join_asof for market data.', minutes: 16, requires: ['basics/expressions'], load: () => import('./c4/l1') },
        { id: 'reshaping', title: 'Reshaping & nested data', summary: 'concat, pivot, unpivot, explode, structs and list operations.', minutes: 14, requires: ['aggregation/group-by', 'combining/joins'], load: () => import('./c4/l2') },
      ],
      loadQuiz: () => import('./c4/quiz'),
    },
    {
      id: 'lazy',
      title: 'Lazy Engine, Time Series & Quant Recipes',
      summary: 'Query optimisation, temporal data and production-grade Polars for trading research.',
      lessons: [
        { id: 'lazy', title: 'The lazy API & query optimisation', summary: 'LazyFrame, predicate/projection pushdown, explain() and streaming.', minutes: 15, requires: ['basics/expressions'], load: () => import('./c5/l1') },
        { id: 'time-series', title: 'Time series in Polars', summary: 'Datetimes, group_by_dynamic, rolling windows and resampling bars.', minutes: 17, requires: ['aggregation/windows', 'combining/joins'], load: () => import('./c5/l2') },
        { id: 'quant', title: 'Quant recipes & performance pitfalls', summary: 'Returns, volatility, z-scores, cross-sectional ranks — and what not to do.', minutes: 16, requires: ['lazy/time-series', 'stats/trading/returns'], load: () => import('./c5/l3') },
      ],
      loadQuiz: () => import('./c5/quiz'),
    },
  ],
};
