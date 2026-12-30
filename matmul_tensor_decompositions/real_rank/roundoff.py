"""One level of 4x4 binary32 multiplication against exact integer products."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import compare
import verify


def _combine(inputs, weights):
  """Accumulate in index order with separate multiply and add operations."""
  out = np.zeros((len(inputs), weights.shape[1]), np.float32)
  for col, row in zip(inputs.T, weights, strict=True):
    out += col[:, None] * row
  return out


def _evaluate(a, b, factors, order=None):
  if factors is None:
    result = np.zeros_like(a)
    for j in range(4):
      result += a[:, :, j, None] * b[:, None, j, :]
    return result
  u, v, w = factors
  left = _combine(a.reshape(-1, 16), u.reshape(16, 48))
  right = _combine(b.reshape(-1, 16), v.reshape(16, 48))
  products = left * right
  output = w.transpose(2, 1, 0).reshape(48, 16)
  if order is not None:
    products, output = products[:, order], output[order]
  return _combine(products, output).reshape(-1, 4, 4)


def _decode(scheme):
  factors = []
  for part in scheme:
    values = np.array(part['numerators'], np.float32)
    values /= np.float32(part['denominator'])
    if (not np.isfinite(values).all() or
        not np.array_equal(values.astype(float) * float(part['denominator']),
                           np.array(part['numerators'], dtype=object))):
      raise ValueError('Coefficients must be exactly representable in binary32')
    factors.append(values)
  return factors


def _inputs(count):
  rng = np.random.default_rng(420169)
  for case in ('uniform', 'near_cancellation', 'mixed_scale'):
    a, b = rng.integers(-2**20, 2**20, (2, count, 4, 4), dtype=np.int64)
    if case == 'near_cancellation':
      a[:, :, 1::2] = a[:, :, ::2]
      noise = rng.integers(-8, 9, size=(count, 2, 4))
      b[:, 1::2, :] = -b[:, ::2, :] + noise
    if case == 'mixed_scale':
      a >>= rng.integers(0, 17, size=a.shape)
      b >>= rng.integers(0, 17, size=b.shape)
    yield case, a, b


def errors(a, b, factors, order=None):
  """Return the per-pair max entrywise error in units of u ||A||F ||B||F."""
  # The inputs fit exactly in binary32. Four products sum to under 2**44,
  # so the int64 reference and its conversion to binary64 are both exact.
  for x in (a, b):
    if (x.dtype != np.int64 or x.ndim != 3 or x.shape[1:] != (4, 4)
        or x.shape != a.shape or np.any(x <= -2**21) or np.any(x >= 2**21)):
      raise ValueError('Expected matching batches of small 4x4 integers')
  scale = np.linalg.norm(a, axis=(1, 2)) * np.linalg.norm(b, axis=(1, 2))
  if np.any(scale == 0):
    raise ValueError('Normalized error is undefined for a zero input')
  result = _evaluate(a.astype(np.float32), b.astype(np.float32), factors, order)
  if result.dtype != np.float32 or not np.isfinite(result).all():
    raise ArithmeticError('Invalid binary32 result')
  return np.max(abs(result.astype(float) - a @ b), axis=(1, 2)) / (2**-24 * scale)


def benchmark(schemes, baselines=None):
  """Verify all formulas before computing median and tail errors."""
  verify.verify_all(schemes)
  formulas = {k: _decode(v) for k, v in schemes.items() if k.startswith('444')}
  formulas['classical'] = None
  if baselines is not None:
    formulas.update({k: _decode(v) for k, v in compare.read_baselines(baselines).items()})
  report = {}
  for case, a, b in _inputs(10000):
    stats = {}
    for name, factors in formulas.items():
      e = errors(a, b, factors)
      stats[name] = dict(median=float(np.median(e)), q95=float(np.quantile(e, .95)))
    if baselines is not None:
      # Apply each permutation to both formulas, holding the inputs fixed.
      for name, ref in [('444_sparse', 'published_sparse'),
                        ('444_two', 'published_accurate')]:
        rng = np.random.default_rng(2003)
        ratios = []
        for _ in range(20):
          order = rng.permutation(48)
          left, right = [
              np.median(errors(a[:1000], b[:1000], formulas[key], order))
              for key in (name, ref)
          ]
          ratios.append(float(left / right))
        stats[name]['shuffled_ratios'] = ratios
        # Pairing of canceling inner dimensions can favor individual formulas.
        # Permute A's columns and B's rows together so the product is fixed.
        if case == 'near_cancellation':
          ratios = []
          for perm in itertools.permutations(range(4)):
            x, y = a[:1000, :, perm], b[:1000, perm, :]
            left, right = [
                np.median(errors(x, y, formulas[key])) for key in (name, ref)
            ]
            ratios.append(float(left / right))
          stats[name]['inner_permutation_ratios'] = ratios
    report[case] = stats
  return report


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('factors', type=Path)
  parser.add_argument('--baselines', type=Path, help='PLinOpt data directory')
  args = parser.parse_args()
  data = json.loads(args.factors.read_text(encoding='utf-8'))
  if not isinstance(data, dict) or 'schemes' not in data:
    parser.error('Expected a JSON object containing schemes')
  print(json.dumps(benchmark(data['schemes'], args.baselines), indent=2))
