"""Verify matrix multiplication formulas and bound their growth factors."""

import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path

# The final dimension of each factor is the number of bilinear products.
SHAPES = {'347': (3, 4, 7, 63), '444': (4, 4, 4, 48)}


def _check_factor(matrix, rows, cols, rank):
  if not isinstance(matrix, list) or len(matrix) != rows or any(
      not isinstance(row, list) or len(row) != cols for row in matrix
  ):
    raise ValueError(f'Expected a {rows} by {cols} factor')
  for row in matrix:
    for cell in row:
      if not isinstance(cell, list) or len(cell) != rank or any(
          type(x) is not int for x in cell
      ):
        raise ValueError(f'Expected {rank} integer numerators per entry')
  for r in range(rank):
    if not any(cell[r] for row in matrix for cell in row):
      raise ValueError(f'Zero factor in term {r}')


def _growth(u, v, w, denominator):
  """Evaluate equation 4 of arXiv:2603.18699 with output max-norm."""
  def max_sum(weights):
    return max(sum(abs(x) * t for x, t in zip(row, weights)) for row in w)

  def one_norm(column):
    return sum(map(abs, column))

  def squared_norm(column):
    return sum(x * x for x in column)

  columns = list(zip(zip(*u), zip(*v)))
  weights = [one_norm(a) * one_norm(b) for a, b in columns]
  max_growth = Fraction(max_sum(weights), denominator)

  # The error in each integer square root is less than one. Since all
  # weights are nonnegative we can round every root down or up together.
  scale = 10**16
  roots = [
      math.isqrt(squared_norm(a) * squared_norm(b) * scale**2)
      for a, b in columns
  ]
  lower = Fraction(max_sum(roots), denominator * scale)
  upper = Fraction(max_sum([x + 1 for x in roots]), denominator * scale)
  digits = 10**10

  def decimal(value):
    return f'{value // digits}.{value % digits:010d}'

  interval = [decimal(math.floor(lower * digits)),
              decimal(math.ceil(upper * digits))]
  return str(max_growth), interval


def verify(label, data):
  """Check all coefficients with Python integers and return a metrics dict.

  Each of U, V, W stores a three-dimensional integer array and a shared
  power-of-two denominator. W uses transposed output order, as in the notebook.
  """
  if not isinstance(label, str) or label[:3] not in SHAPES:
    raise ValueError('Unknown formula dimensions')
  n, m, p, rank = SHAPES[label[:3]]
  if not isinstance(data, list) or len(data) != 3 or any(
      not isinstance(f, dict) or not {'numerators', 'denominator'} <= f.keys()
      for f in data
  ):
    raise ValueError('Expected three factors with numerators and denominators')
  scales = [factor['denominator'] for factor in data]
  if any(type(x) is not int or x <= 0 or x & (x - 1) for x in scales):
    raise ValueError('Expected three power-of-two denominators')
  u, v, w = [factor['numerators'] for factor in data]
  _check_factor(u, n, m, rank)
  _check_factor(v, m, p, rank)
  _check_factor(w, p, n, rank)

  denominator = math.prod(scales)
  # Compare the coefficient of A[i,j] B[s,k] in each output C[a,b].
  for i, j, s, k in itertools.product(range(n), range(m), range(m), range(p)):
    xy = [x * y for x, y in zip(u[i][j], v[s][k])]
    for a, b in itertools.product(range(n), range(p)):
      actual = sum(t * z for t, z in zip(xy, w[b][a]))
      expected = denominator if i == a and j == s and k == b else 0
      if actual != expected:
        raise ValueError(
            f'A[{i},{j}] B[{s},{k}] in C[{a},{b}] has numerator '
            f'{actual}, expected {expected}'
        )

  flat = [[cell for row in matrix for cell in row] for matrix in (u, v, w)]
  nonzeros = sum(bool(x) for matrix in flat for cell in matrix for x in cell)
  nonunits = sum(
      x != 0 and abs(x) != scale
      for matrix, scale in zip(flat, scales) for cell in matrix for x in cell
  )
  growth, interval = _growth(*flat, denominator)
  return {
      'rank': rank,
      'coefficients': (n * m * p)**2,
      'nonzeros': nonzeros,
      'nonunits': nonunits,
      'direct_additions': nonzeros - 2 * rank - n * p,
      'gamma_inf_inf': growth,
      'gamma_inf_2_interval': interval,
  }


def verify_all(schemes):
  """Require the complete set produced by derive.py."""
  expected = {'347_real', '444_real', '444_sparse', '444_growth', '444_two'}
  if not isinstance(schemes, dict) or set(schemes) != expected:
    raise ValueError('Missing or unexpected formula')
  return {name: verify(name, factors) for name, factors in schemes.items()}


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('path', type=Path)
  data = json.loads(parser.parse_args().path.read_text(encoding='utf-8'))
  if not isinstance(data, dict) or 'schemes' not in data:
    parser.error('Expected a JSON object containing schemes')
  print(json.dumps(verify_all(data['schemes']), indent=2))
