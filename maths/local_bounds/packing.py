"""Local bounds for the sum of radii in a square or perimeter-four rectangle.

Only generation and search need NumPy and SciPy. Verification uses rational
arithmetic on the supplied coordinates and recomputes both endpoints.
"""

import ast
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path


def published():
  """Yield (n, centers, radii, dimensions) from the verification notebook."""
  path = Path(__file__).parents[1] / 'circle_packing' / 'verification.ipynb'
  values = {}
  for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
    source = ''.join(cell['source'])
    if not source.startswith('#@title Construction') or ': Data' not in source.splitlines()[0]:
      continue
    # Read literal arrays without executing any notebook code.
    for node in ast.parse(source).body:
      if isinstance(node, ast.Assign):
        target = node.targets[0]
        if isinstance(target, ast.Name):
          values[target.id] = ast.literal_eval(node.value.args[0])
        elif isinstance(target, ast.Tuple):
          values['dims'] = ast.literal_eval(node.value)
  for n in (26, 32, 21):
    dims = values['dims'] if n == 21 else (1, 1)
    yield n, values[f'centers_{n}'], values[f'radii_{n}'], dims


def _radius(delta):
  # The neighborhood radius is a decimal parameter, unlike binary coordinates.
  radius = Fraction(str(delta))
  if radius < 0:
    raise ValueError('Negative displacement bound')
  return radius


def _fraction(value):
  # Fraction(np.int64(...)) can retain fixed-width numerators. Convert both
  # components before arithmetic, including for pre-existing Fraction inputs.
  if hasattr(value, 'as_integer_ratio'):
    numerator, denominator = value.as_integer_ratio()
  else:
    ratio = Fraction(value)
    numerator, denominator = ratio.numerator, ratio.denominator
  return Fraction(int(numerator), int(denominator))


def _points(centers):
  points = [(_fraction(x), _fraction(y)) for x, y in centers]
  if not points:
    raise ValueError('Empty packing')
  return points


def check_packing(centers, radii, dims, *, square: bool) -> Fraction:
  """Check all geometric constraints exactly and return the sum of radii."""
  width, height = map(_fraction, dims)
  if min(width, height) <= 0 or width + height > 2:
    raise ValueError('Invalid rectangle dimensions')
  if square and not width == height == 1:
    raise ValueError('Expected the unit square')
  points = _points(centers)
  radii = list(map(_fraction, radii))
  if len(points) != len(radii):
    raise ValueError('Expected one radius per center')
  for i, (x, y) in enumerate(points):
    r = radii[i]
    if not 0 <= r <= min(x, y, width - x, height - y):
      raise ValueError(f'Invalid radius or boundary violation at circle {i}')
    for j in range(i):
      u, v = points[j]
      if (x - u)**2 + (y - v)**2 < (r + radii[j])**2:
        raise ValueError(f'Overlap between circles {i} and {j}')
  return sum(radii)


def _sqrt_up(value):
  """Round a nonnegative square root upward with error at most 2**-96."""
  scale = 2**96
  root = math.isqrt(value.numerator * scale**2 // value.denominator)
  return Fraction(root + 1, scale)


def upper_bound(centers, delta, certificate, *, square: bool) -> Fraction:
  """Bound all packings within delta per coordinate, without using the witness.

  For any nonnegative row weights t and valid inequalities A z <= b,
  c.z <= t.b + max_box (c - A.T t).z. Recompute the residual exactly, so
  neither the directions nor the weights need be numerically optimal.
  """
  points = _points(centers)
  n = len(points)
  d = _radius(delta)
  # Variable order: radii, x coordinates, y coordinates, width. The height
  # can be expanded to 2 - width without changing the score or positions.
  residual = [Fraction(1)] * n + [Fraction(0)] * (2*n + 1)
  total = Fraction(0)
  for kind, i, weight, *args in certificate['dual']:
    weight = _fraction(weight)
    if type(i) is not int or not 0 <= i < n or weight < 0:
      raise ValueError('Invalid circle index or negative dual weight')
    residual[i] -= weight
    if kind == 'pair':
      j, a, b = args
      if type(j) is not int or not i < j < n:
        raise ValueError('Invalid pair')
      a, b = _fraction(a), _fraction(b)
      # ||v|| - (a,b).v is convex, so a maximum on the difference box
      # occurs at a corner, even when (a,b) is not exactly a unit vector.
      dx, dy = (points[i][k] - points[j][k] for k in range(2))
      corners = itertools.product((dx - 2*d, dx + 2*d), (dy - 2*d, dy + 2*d))
      total += weight * max(
          _sqrt_up(x*x + y*y) - a*x - b*y for x, y in corners
      )
      residual[j] -= weight
      for offset, slope in ((n, a), (2*n, b)):
        residual[offset + i] += weight * slope
        residual[offset + j] -= weight * slope
    elif args:
      raise ValueError('Unexpected boundary parameters')
    elif kind == 'left':  # r - x <= 0
      residual[n + i] += weight
    elif kind == 'bottom':  # r - y <= 0
      residual[2*n + i] += weight
    elif kind == 'right':  # r + x - width <= 0
      residual[n + i] -= weight
      residual[-1] += weight
    elif kind == 'top':  # r + y + width <= 2
      residual[2*n + i] -= weight
      residual[-1] -= weight
      total += 2 * weight
    else:
      raise ValueError(f'Unknown inequality {kind}')
  bounds = [(0, Fraction(1, 2))] * n
  for k in range(2):
    bounds.extend((point[k] - d, point[k] + d) for point in points)
  bounds.append((1, 1) if square else (0, 2))
  return total + sum(max(c*lo, c*hi) for c, (lo, hi) in zip(residual, bounds))


def verify(centers, delta, certificate, *, square: bool):
  """Return exact lower and upper bounds after checking the local witness."""
  trial, radii, dims = certificate['witness']
  lower = check_packing(trial, radii, dims, square=square)
  d = _radius(delta)
  origin = _points(centers)
  if len(trial) != len(origin) or any(
      abs(a - b) > d
      for p, q in zip(origin, _points(trial)) for a, b in zip(p, q)
  ):
    raise ValueError('Witness outside the specified neighborhood')
  upper = upper_bound(origin, d, certificate, square=square)
  if lower > upper:
    raise ValueError('Inconsistent bounds')
  return lower, upper


def _solve(points, square, delta, *, outer=False, interval=False, slack=0.0):
  """Use projected distances for search, or add corner errors for a dual."""
  import numpy as np
  from scipy.optimize import linprog

  n = len(points)
  i, j = np.triu_indices(n, k=1)
  v = points[i] - points[j]
  lengths = np.linalg.norm(v, axis=1)
  normals = v / np.where(lengths == 0, 1, lengths)[:, None]
  normals[lengths == 0] = (1, 0)
  if interval:
    normals[:] = 0

  # Radius sum <= projected center distance, plus a correction for the
  # outer relaxation. The checker recomputes every correction independently.
  m = len(i)
  matrix = np.zeros((m + 4*n, 3*n + 1))
  rhs = np.zeros(len(matrix))
  rows = np.arange(m)
  matrix[rows, i] = matrix[rows, j] = 1
  for k, offset in enumerate((n, 2*n)):
    matrix[rows, offset + i] = -normals[:, k]
    matrix[rows, offset + j] = normals[:, k]
  if outer:
    corners = v[:, None, :] + np.array(list(itertools.product(
        (-2*delta, 2*delta), repeat=2)))
    error = np.linalg.norm(corners, axis=2) - (corners * normals[:, None]).sum(axis=2)
    rhs[:m] = error.max(axis=1)
  edges = ('left', 'bottom', 'right', 'top')
  for k, offset in enumerate((n, 2*n, n, 2*n)):
    idx = np.arange(n)
    rows = m + k*n + idx
    matrix[rows, idx] = 1
    matrix[rows, idx + offset] = -1 if k < 2 else 1
    if k >= 2:
      matrix[rows, -1] = -1 if k == 2 else 1
    if k == 3:
      rhs[rows] = 2
  bounds = [(0, 0.5)] * n
  bounds.extend((x - delta, x + delta) for x in points.T.flatten())
  bounds.append((1, 1) if square else (0, 2))
  objective = np.zeros(3*n + 1)
  objective[:n] = -1
  result = linprog(
      objective, A_ub=matrix, b_ub=rhs - slack, bounds=bounds,
      method='highs-ds', options={'primal_feasibility_tolerance': 1e-10,
                                  'dual_feasibility_tolerance': 1e-10},
  )
  if not result.success:
    raise RuntimeError(result.message)
  if not outer:
    width = float(result.x[-1])
    return (result.x[n:3*n].reshape(2, n).T.copy(), result.x[:n],
            (width, 2 - width))
  dual = []
  for k, weight in enumerate(-result.ineqlin.marginals):
    if weight <= 0:
      continue
    if k < m:
      dual.append(['pair', int(i[k]), float(weight), int(j[k]),
                   *map(float, normals[k])])
    else:
      edge, index = divmod(k - m, n)
      dual.append([edges[edge], index, float(weight)])
  return dual


def repair(centers, radii, dims, *, square: bool):
  """Repair solver roundoff, returning an exactly checked witness or raising."""
  width, height = map(float, dims)
  if Fraction(width) + Fraction(height) > 2:
    height = math.nextafter(height, 0)
  points = [[float(x), float(y)] for x, y in centers]
  for margin in (0, 1e-12, 1e-10, 1e-8, 1e-7):
    values = [max(float(r) - margin, 0.0) for r in radii]
    trial = [points, values, [width, height]]
    try:
      check_packing(*trial, square=square)
      return trial
    except ValueError:
      continue
  raise ValueError('Could not repair solver roundoff')


def generate(centers, radii, dims, delta, *, square: bool, interval=False):
  """Construct a JSON certificate. Set interval=True for the box baseline."""
  import numpy as np

  old = check_packing(centers, radii, dims, square=square)
  points = np.array(centers, dtype=float)
  d = float(_radius(delta))
  dual = _solve(points, square, d, outer=True, interval=interval)
  certificate = {'dual': dual, 'witness': [
      points.tolist(), list(map(float, radii)), list(map(float, dims))]}
  # Try one joint LP step with a small guard for coordinate rounding.
  candidate = _solve(points, square, max(0.0, d - 1e-12))
  try:
    trial = repair(*candidate, square=square)
    lower, _ = verify(centers, delta, {'dual': dual, 'witness': trial}, square=square)
  except ValueError:
    # A numerical search failure does not invalidate the original witness.
    lower = old
  if lower > old:
    certificate['witness'] = trial
  verify(centers, delta, certificate, square=square)
  return certificate


def refine(centers, *, square: bool, steps=12):
  """Run repeated joint LP steps. This search is independent of local bounds."""
  import numpy as np

  points = np.array(centers, dtype=float)
  if (type(steps) is not int or steps < 0 or points.ndim != 2
      or not len(points) or points.shape[1] != 2 or not np.isfinite(points).all()):
    raise ValueError('Expected nonnegative steps and an (n, 2) array')
  for _ in range(steps):
    points, _, _ = _solve(points, square, 0.1, slack=2e-7)
  return points.tolist()
