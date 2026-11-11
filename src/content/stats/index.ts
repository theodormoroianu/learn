import type { TrackMeta } from '../types';

export const statsTrack: TrackMeta = {
  id: 'stats',
  title: 'Statistics',
  tagline: 'From the mean to Kelly sizing — with your hands on every concept.',
  description:
    'Start from scratch with descriptive statistics and probability, build up through distributions, sampling and inference, regression, and finish with the time-series and risk statistics that matter in trading: volatility, autocorrelation, mean reversion, Sharpe ratios, drawdowns and the Kelly criterion.',
  chapters: [
    {
      id: 'describing',
      title: 'Describing Data',
      summary: 'Centre, spread and shape: summarising a dataset honestly.',
      lessons: [
        { id: 'center-spread', title: 'Centre & spread', summary: 'Mean, median, variance, standard deviation and quantiles.', minutes: 13, load: () => import('./c1/l1') },
        { id: 'shape', title: 'Distributions & their shape', summary: 'Histograms, skewness, kurtosis and fat tails.', minutes: 12, requires: ['describing/center-spread'], load: () => import('./c1/l2') },
      ],
      loadQuiz: () => import('./c1/quiz'),
    },
    {
      id: 'probability',
      title: 'Probability',
      summary: 'The language of uncertainty: rules, conditioning, Bayes, random variables.',
      lessons: [
        { id: 'rules-bayes', title: 'Probability rules & Bayes’ theorem', summary: 'Conditional probability, independence and base rates.', minutes: 15, load: () => import('./c2/l1') },
        { id: 'random-variables', title: 'Random variables & expectation', summary: 'Expected value, variance, covariance and linearity.', minutes: 15, requires: ['probability/rules-bayes', 'describing/center-spread'], load: () => import('./c2/l2') },
      ],
      loadQuiz: () => import('./c2/quiz'),
    },
    {
      id: 'distributions',
      title: 'Distributions',
      summary: 'The families that model counts, measurements and returns.',
      lessons: [
        { id: 'discrete', title: 'Discrete distributions', summary: 'Bernoulli, binomial, geometric and Poisson.', minutes: 13, requires: ['probability/random-variables'], load: () => import('./c3/l1') },
        { id: 'continuous', title: 'Normal, lognormal & fat tails', summary: 'The normal distribution, Student-t and why returns are not normal.', minutes: 16, requires: ['distributions/discrete', 'describing/shape'], load: () => import('./c3/l2') },
      ],
      loadQuiz: () => import('./c3/quiz'),
    },
    {
      id: 'inference',
      title: 'Sampling & Inference',
      summary: 'From samples to conclusions: CLT, confidence intervals and hypothesis tests.',
      lessons: [
        { id: 'clt', title: 'The law of large numbers & the CLT', summary: 'Why averages behave, and how fast.', minutes: 14, requires: ['distributions/continuous'], load: () => import('./c4/l1') },
        { id: 'estimation', title: 'Standard errors, confidence intervals & the bootstrap', summary: 'Quantifying uncertainty in an estimate.', minutes: 15, requires: ['inference/clt'], load: () => import('./c4/l2') },
        { id: 'testing', title: 'Hypothesis testing, power & multiple testing', summary: 'p-values, errors, power and the data-snooping trap.', minutes: 18, requires: ['inference/estimation'], load: () => import('./c4/l3') },
      ],
      loadQuiz: () => import('./c4/quiz'),
    },
    {
      id: 'regression',
      title: 'Correlation & Regression',
      summary: 'Measuring and modelling relationships between variables.',
      lessons: [
        { id: 'correlation', title: 'Covariance & correlation', summary: 'What correlation measures — and the many ways it misleads.', minutes: 13, requires: ['probability/random-variables'], load: () => import('./c5/l1') },
        { id: 'ols', title: 'Linear regression', summary: 'Least squares, beta, R², residuals and overfitting.', minutes: 17, requires: ['regression/correlation', 'inference/estimation'], load: () => import('./c5/l2') },
      ],
      loadQuiz: () => import('./c5/quiz'),
    },
    {
      id: 'trading',
      title: 'Statistics for Trading',
      summary: 'Returns, volatility, time-series dependence, and the statistics of performance and risk.',
      lessons: [
        { id: 'returns', title: 'Returns, compounding & volatility', summary: 'Log vs simple returns, √t scaling and volatility drag.', minutes: 16, requires: ['distributions/continuous'], load: () => import('./c6/l1') },
        { id: 'time-series', title: 'Time series: random walks & mean reversion', summary: 'Autocorrelation, stationarity, AR(1), half-life and cointegration.', minutes: 18, requires: ['trading/returns', 'regression/ols'], load: () => import('./c6/l2') },
        { id: 'performance', title: 'Sharpe, drawdowns, VaR & Kelly', summary: 'Measuring edge, risk and optimal bet sizing — and backtest overfitting.', minutes: 20, requires: ['trading/returns', 'inference/testing'], load: () => import('./c6/l3') },
      ],
      loadQuiz: () => import('./c6/quiz'),
    },
  ],
};
