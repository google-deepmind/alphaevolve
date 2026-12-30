"""Refine signed step functions and certify a local lower bound on max |f*f|.

All heights in the certificate are integers. A common scale cancels from the
objective. Distances are measured after rescaling both sequences to mean one.
"""

from fractions import Fraction
import json
from pathlib import Path


def published():
  """Read the decimal heights as exact multiples of 1e-10, without execution."""
  folder = Path(__file__).parents[1] / 'third_autocorrelation_inequality'
  notebook = json.loads((folder / 'verification.ipynb').read_text(encoding='utf-8'))
  prefix = 'height_sequence_4 = np.array(['
  source, = (s for cell in notebook['cells']
             if prefix in (s := ''.join(cell['source'])))
  literals = source.split(prefix, 1)[1].split(']', 1)[0]
  values = [Fraction(v.strip()) * 10**10 for v in literals.split(',') if v.strip()]
  if len(values) != 150 or any(v.denominator != 1 for v in values):
    raise ValueError('Unexpected archived construction')
  return list(map(int, values))


def _convolve(z):
  if (not isinstance(z, (list, tuple)) or not z
      or any(type(v) is not int for v in z) or sum(z) == 0):
    raise ValueError('Expected integer heights with nonzero sum')
  result = [0] * (2 * len(z) - 1)
  for i, a in enumerate(z):
    for j, b in enumerate(z):
      result[i + j] += a * b
  return result


def objective(heights):
  """Exact value at this witness, hence an upper bound on the infimum."""
  peak = max(map(abs, _convolve(heights)))
  return Fraction(2 * len(heights) * peak, sum(heights)**2)


def lower_bound(heights, delta, dual):
  """Lower-bound the objective on a box around the mean-one witness.

  A signed weighted average of the convolution is at most its infinity
  norm when the weights have unit 1-norm. Any nonzero integer dual works.
  """
  rho = Fraction(str(delta))
  c = _convolve(heights)
  if (rho < 0 or not isinstance(dual, (list, tuple))
      or len(dual) != len(c) or not any(dual)
      or any(type(v) is not int for v in dual)):
    raise ValueError('Expected a nonnegative radius and nonzero integer dual')
  n = len(heights)
  s = sum(heights)
  m = sum(map(abs, dual))
  # For x = n*heights/s and sum(d) = 0, expand (x+d)*(x+d).
  base = Fraction(n*n * sum(a*b for a, b in zip(dual, c)), s*s*m)
  gradient = [
      2 * sum(dual[i+j]*h for j, h in enumerate(heights)) for i in range(n)
  ]
  # Subtracting a constant from the gradient preserves its product with d.
  median = sorted(gradient)[n // 2]
  linear = Fraction(n * sum(abs(g - median) for g in gradient), abs(s)*m)
  # The kth component of d*d contains at most min(k+1, 2n-1-k) products.
  quadratic = Fraction(sum(
      abs(p) * min(k+1, len(c)-k) for k, p in enumerate(dual)
  ), m)
  return Fraction(2, n) * (base - rho*linear - rho**2*quadratic)


def _direction(x, radius, two_sided):
  """Minimize the linearized peak with zero-sum, box-constrained changes."""
  import numpy as np
  from scipy.linalg import convolution_matrix
  from scipy.optimize import linprog

  n = len(x)
  c = np.convolve(x, x)
  a = 2 * convolution_matrix(x, n)
  if two_sided:
    a = np.vstack([a, -a])
    c = np.r_[c, -c]
  result = linprog(
      np.r_[np.zeros(n), 1],
      A_ub=np.column_stack([a, -np.ones(len(c))]), b_ub=-c,
      A_eq=np.r_[np.ones(n), 0][None, :], b_eq=[0],
      bounds=[(-radius, radius)] * n + [(0, None)],
  )
  if not result.success:
    raise RuntimeError(result.message)
  y = -result.ineqlin.marginals
  return result.x[:-1], y[:2*n-1] - y[2*n-1:] if two_sided else y


def refine(heights, steps=60, *, two_sided=True):
  """Return a rounded construction and a dual for independent verification.

  two_sided=False is a control for the effect of negative peak constraints.
  A zero step is always available. Retain the input if rounding worsens it.
  """
  import numpy as np

  if type(steps) is not int or steps < 0:
    raise ValueError('Expected a nonnegative step count')
  before = objective(heights)
  x = np.asarray(heights, dtype=np.float64)
  if not np.isfinite(x).all() or not np.isfinite(x.mean()) or x.mean() == 0:
    raise ValueError('Cannot normalize these heights in double precision')
  x = x / x.mean()
  radius = 0.25
  t = np.r_[0, 2.**(-np.arange(0, 15, 0.25))][:, None]
  for _ in range(steps):
    d, _ = _direction(x, radius, two_sided)
    # Evaluate the full quadratic along the proposed line, including d*d.
    c = np.convolve(x, x)
    v = 2 * np.convolve(d, x)
    q = np.convolve(d, d)
    costs = np.abs(c + t*(v + t*q)).max(axis=1) / (x.sum() + t[:, 0]*d.sum())**2
    step = t[np.argmin(costs), 0]
    x += step*d
    if step == 1:
      radius = min(2, radius * 1.6)
    elif step < 0.25:
      radius = max(1e-7, radius * 0.5)
  rounded = np.rint((x / np.max(abs(x))) * 10**12).astype(np.int64).tolist()
  if not sum(rounded) or objective(rounded) > before:
    rounded = list(heights)
  # Obtain a fresh dual at the actual rounded construction.
  y = np.asarray(rounded, dtype=np.float64)
  _, dual = _direction(y / y.mean(), 0.001, True)
  weights = np.rint(dual * 10**14).astype(np.int64).tolist()
  if not any(weights):
    raise RuntimeError('No nonzero dual returned')
  return {'heights': rounded, 'dual': weights}
