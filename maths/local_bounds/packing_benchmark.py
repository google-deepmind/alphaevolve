"""Short-budget paired comparison with the original random mutation loop.

Run from the repository root with python -m maths.local_bounds.packing_benchmark.
The original evaluator scores every arm. All comparisons use independently
verified feasible witnesses after any required numerical repairs.
"""

import argparse
import statistics
import types
from unittest import mock

import numpy as np

from maths.circle_packing import initial_program as original
from maths.local_bounds import packing
from src.data.initial_programs import circle_packing as demo


def _baseline(start, seed, steps):
  """Limit the original loop to a fixed number of mutations."""
  rng = np.random.default_rng(seed)
  # The loop reads its start time, then checks a 100-1000 s limit once per
  # iteration. Retain all random draws, including the stopping-time samples.
  clock = iter([0.0] * (steps + 1) + [2000.0])
  with mock.patch.object(original, 'time', types.SimpleNamespace(
      time=lambda: next(clock))), mock.patch.object(
          original.np.random, 'default_rng', return_value=rng):
    centers = original.search_for_best_circle_packing(start)
  if next(clock, None) is not None:
    raise RuntimeError('The original search stopped before its budget')
  return centers


def _score(centers, square):
  radii, dims = original.maximize_radii_sum(centers, len(centers))
  if radii is None:
    raise RuntimeError('Upstream radius LP failed')
  # The upstream square LP pins width and permits unused vertical space.
  # Check against the intended unit square even if it returns a shorter box.
  if square:
    dims = (1, 1)
  try:
    score = packing.check_packing(centers, radii, dims, square=square)
    return score, False, radii
  except ValueError:
    witness = packing.repair(centers, radii, dims, square=square)
    score = packing.check_packing(*witness, square=square)
    return score, True, np.array(witness[1])


def run_trial(n, seed):
  """Return three exact scores and their repair flags on one common start."""
  start = np.random.default_rng(seed).random((n, 2))
  square = n != 21
  shape = original.ContainerShape.SQUARE if square else original.ContainerShape.RECTANGLE
  with mock.patch.object(original, 'CONTAINER_SHAPE', shape):
    candidates = [
        _baseline(start, 1000 + seed, 12),
        _baseline(start, 1000 + seed, 48),
        np.array(packing.refine(start, square=square)),
    ]
    return [_score(points, square)[:2] for points in candidates]


def run_demo():
  """Score the starter and the refined geometry with the demo's evaluator."""
  start, _, _ = demo.construct_packing(28)
  before = demo.evaluate()['scores_to_maximize']['sum_of_radii']
  centers = np.array(packing.refine(start, square=True))
  with mock.patch.object(original, 'CONTAINER_SHAPE', original.ContainerShape.SQUARE):
    exact, _, radii = _score(centers, True)
  with mock.patch.object(demo, 'construct_packing', return_value=(
      centers, radii, float(exact))):
    after = demo.evaluate()['scores_to_maximize']['sum_of_radii']
  if abs(after - float(exact)) > 1e-12:
    raise ValueError('Demo evaluator disagrees with the certified score')
  return before, after


def _report(name, trials):
  scores = [[value for value, _ in row] for row in trials]
  medians = [round(float(statistics.median(col)), 7) for col in zip(*scores)]
  repairs = [sum(flag for _, flag in col) for col in zip(*trials)]
  print(f'{name}  median scores {medians}  repaired witnesses {repairs}')
  for k, steps in enumerate((12, 48)):
    gains = [row[2] / row[k] - 1 for row in scores]
    wins = sum(g > 0 for g in gains)
    print(f'  vs {steps} mutations  {wins}/{len(gains)} wins  '
          f'median gain {float(statistics.median(gains)):.2%}  '
          f'minimum {float(min(gains)):.2%}')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--seeds', type=int, default=20)
  args = parser.parse_args()
  if args.seeds < 1:
    parser.error('--seeds must be positive')
  before, after = run_demo()
  print(f'Demo  {before:.10f} -> {after:.10f}')
  print('Order: 12 mutations, 48 mutations, 12 directional LP steps')
  trials = []
  for n in (21, 26, 28, 32):
    rows = [run_trial(n, seed) for seed in range(args.seeds)]
    _report(f'n={n}', rows)
    trials.extend(rows)
  _report('All', trials)


if __name__ == '__main__':
  main()
