"""Compare with the published PLinOpt sparse and accurate 4 by 4 formulas."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import search
import verify


def _parse(source, output):
  """Convert sparse matrix coordinates to notebook order."""
  lines = [line.split() for line in source.splitlines() if line.strip()]
  rows, cols = (16, 48) if output else (48, 16)
  if (not lines or lines[0] != [str(rows), str(cols), 'R']
      or lines[-1] != ['0', '0', '0']):
    raise ValueError('Unexpected SMS dimensions, ring or terminator')
  matrix = [[[0] * 48 for _ in range(4)] for _ in range(4)]
  denominator = 1
  for row, col, value in lines[1:-1]:
    i, j = int(row) - 1, int(col) - 1
    if not (0 <= i < rows and 0 <= j < cols):
      raise ValueError('SMS index out of range')
    # L and R have one row per product. P uses row-major outputs, whereas
    # the notebook stores the transposed output matrix in W.
    x, y, t = (i % 4, i // 4, j) if output else (j // 4, j % 4, i)
    try:
      matrix[x][y][t] += Fraction(value)
    except ZeroDivisionError as error:
      raise ValueError('Zero denominator in SMS file') from error
    denominator = math.lcm(denominator, matrix[x][y][t].denominator)
  numerators = [
      [[int(z * denominator) for z in cell] for cell in row] for row in matrix
  ]
  return {'denominator': denominator, 'numerators': numerators}


def read_baselines(data_dir):
  """Load and independently verify the six local SMS files."""
  result = {}
  for mode in ('sparse', 'accurate'):
    factors = []
    for name in 'LRP':
      path = data_dir / f'4x4x4_48_{mode}_{name}.sms'
      factors.append(_parse(path.read_text(encoding='utf-8'), name == 'P'))
    verify.verify('444', factors)
    result['published_' + mode] = factors
  return result


def metrics(factors):
  """Include a digest independent of SMS entry order and line endings."""
  result = verify.verify('444', factors)
  payload = json.dumps(factors, sort_keys=True).encode()
  result['normalized_sha256'] = hashlib.sha256(payload).hexdigest()
  matrices = [np.array(f['numerators']) / f['denominator'] for f in factors]
  result['nonunits_after_rebalancing'] = sum(
      int(np.count_nonzero((x != 0) & (abs(x) != 1)))
      for x in search.rebalance(matrices)
  )
  return result


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('data', type=Path, help='PLinOpt data directory')
  formulas = read_baselines(parser.parse_args().data)
  print(json.dumps({k: metrics(v) for k, v in formulas.items()}, indent=2))
