"""Compare signed refinement with two controls near the archived solution."""

import statistics

import numpy as np

from maths.local_bounds import signed
from maths.third_autocorrelation_inequality import initial_program as original


def _released(start, steps):
  x = start
  best = original.sequence_score(x)
  for _ in range(steps):
    x = original.lp_based_improvement(x)
    if x is None:
      raise RuntimeError('Released LP failed')
    best = max(best, original.sequence_score(x))
  return float(-best)


def _trial(start, steps):
  # Convert the exact same binary64 inputs to integers with a common scale.
  ratios = [v.as_integer_ratio() for v in start]
  scale = max(den for _, den in ratios)
  z = [num * (scale // den) for num, den in ratios]
  row = [_released(start, steps)]
  for two_sided in (False, True):
    witness = signed.refine(z, steps, two_sided=two_sided)
    h = witness['heights']
    value = float(signed.objective(h))
    score = original.sequence_score(np.array(h, dtype=float) / max(map(abs, h)))
    if not np.isfinite(score) or abs(value + score) > 1e-12:
      raise ValueError('Witness and original scorer disagree')
    row.append(value)
  return row


def main():
  x = np.array(signed.published(), dtype=float) / 1e10
  print('Order: released, one-sided, two-sided. Smaller is better.')
  print('Archive after 60 updates', _trial(x, 60))
  rows = []
  for seed in range(10):
    noise = np.random.default_rng(seed).normal(0, 0.01, len(x))
    row = _trial(np.clip(x + noise, -1, 1), 10)
    rows.append(row)
    print(f'Seed {seed}', row)
  print('Medians after 10 updates', list(map(statistics.median, zip(*rows))))
  print('Wins over both controls', sum(c < min(a, b) for a, b, c in rows))


if __name__ == '__main__':
  main()
