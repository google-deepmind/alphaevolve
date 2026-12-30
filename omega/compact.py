# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Optional compact inputs for the rational omega verifier.

The primary distributions stay exact. Instead of storing an auxiliary y and
Lagrange multipliers for every maximum entropy problem, reconstruct a product
distribution on its support. See COMPACT.md for the proof and file format.
"""

from collections.abc import Sequence
import functools
import io
import lzma
import math

import gmpy2
import numpy as np


_GRID = 10**20
_VERSION = 1
_REGIONS = 6


def _polish(features, target, probs, factors):
  """Refine poorly conditioned fits by damped Newton steps in log weights."""
  for _ in range(50):
    if not np.all(np.isfinite(probs) & (probs > 0)):
      return
    # The support has redundant marginal indicators. Solve the Newton
    # system as weighted least squares without inverting a singular matrix.
    root = np.sqrt(probs)
    try:
      step = np.linalg.lstsq(
          features * root[:, None], (target - probs) / root, rcond=1e-14
      )[0]
    except np.linalg.LinAlgError:
      return
    change = features @ step
    radius = np.max(np.abs(change))
    if not np.isfinite(radius) or radius < 1e-11:
      return
    scale = max(1., radius)
    probs *= np.exp(change / scale)
    start = 0
    for axis in factors:
      end = start + len(axis)
      axis *= np.exp(step[start:end] / scale)
      start = end


def fit(shapes, distributions):
  """Guess positive factors with alternating marginal scaling.

  Returns three arrays indexed by distribution and marginal value, offset
  by the minimum value of the shape along that axis. These guesses affect
  tightness only. No floating-point quantity enters the proof directly.
  """
  shapes = np.asarray(shapes)
  shapes = shapes - shapes.min(axis=0)
  selectors = [np.eye(col.max() + 1)[col] for col in shapes.T]
  target = np.asarray(distributions, dtype=np.float64)
  margins = [target @ matrix for matrix in selectors]
  weights = [np.ones_like(m) for m in margins]
  probs = np.full_like(target, 1 / len(shapes))
  with np.errstate(all="ignore"):
    for _ in range(120):
      for axis, matrix in enumerate(selectors):
        ratio = margins[axis] / (probs @ matrix)
        weights[axis] *= ratio
        probs *= ratio[:, shapes[:, axis]]
    errors = np.maximum.reduce([
        np.max(np.abs(probs @ matrix - margin) / margin, axis=1)
        for matrix, margin in zip(selectors, margins, strict=True)
    ])
    for i in np.flatnonzero(errors > 1e-12):
      _polish(np.hstack(selectors), target[i], probs[i], [w[i] for w in weights])
  return weights


def _integers(row):
  """Exact common scaling. Invalid guesses fall back to uniform weights."""
  if not np.all(np.isfinite(row) & (row > 0)):
    return [1] * len(row)
  ratios = [float(x).as_integer_ratio() for x in row]
  # Every denominator is a power of two.
  scale = max(d for _, d in ratios)
  weights = [n * (scale // d) for n, d in ratios]
  divisor = math.gcd(*weights)
  return [w // divisor for w in weights]


def products(shapes, factors):
  """Positive integer products on the allowed support, before normalization."""
  a, b, c = map(_integers, factors)
  shapes = np.asarray(shapes)
  return [a[i] * b[j] * c[k] for i, j, k in shapes - shapes.min(axis=0)]


def _cross_entropy(alpha, masses):
  """Upper-bound negative E_alpha[ln Q] with Q proportional to masses."""
  z = sum(masses)
  # All integers fit exactly. Round ln(z) up and ln(w) down in MPFR.
  # Convert the endpoints to exact rationals before subtracting.
  bits = max(128, z.bit_length())
  with gmpy2.context(precision=bits, round=gmpy2.RoundUp):
    log_z = gmpy2.mpq(gmpy2.log(gmpy2.mpfr(z)))
  total = gmpy2.mpq(0)
  with gmpy2.context(precision=bits, round=gmpy2.RoundDown):
    for p, mass in zip(alpha, masses, strict=True):
      log_w = gmpy2.mpq(gmpy2.log(gmpy2.mpfr(mass)))
      delta = log_z - log_w
      total += p * gmpy2.c_div(delta.numerator * _GRID, delta.denominator)
  return gmpy2.mpq(gmpy2.c_div(total.numerator, total.denominator), _GRID)


def upper_bounds(shapes, distributions):
  """Bound Hmax for each validated rational distribution on the support.

  For every feasible p, E_p[ln Q] equals E_alpha[ln Q] since ln Q is
  additive in the three coordinates and p and alpha share their marginals.
  Thus H(p) <= H(p) + KL(p||Q) = -E_alpha[ln Q]. Convergence is unnecessary.
  """
  factors = fit(shapes, distributions)
  return [
      _cross_entropy(alpha, products(shapes, rows))
      for alpha, rows in zip(distributions, zip(*factors, strict=True), strict=True)
  ]


@functools.cache
def _shapes(total):
  return tuple(
      (i, j, total - i - j)
      for i in range(total + 1)
      for j in range(total - i + 1)
  )


@functools.cache
def _splits(shape):
  """Left halves in the order used by the notebook's prepare_splits."""
  return tuple(
      row for row in _shapes(sum(shape) // 2)
      if all(a <= b for a, b in zip(row, shape, strict=True))
  )


@functools.cache
def _csd_count(power, target):
  if power == 0:
    return int(target == 0)
  return sum(_csd_count(power - 1, target - digit) for digit in range(3))


def _layout(max_level):
  """Walk the original input order. Yield (length, keep) for each block."""
  if type(max_level) is not int or max_level not in (2, 3, 4):
    raise ValueError("expected a maximum level of 2, 3 or 4")

  def parameters(support, root):
    if root:
      yield _REGIONS, True
    for _ in range(_REGIONS):
      yield len(support), True  # alpha
      yield len(support), False  # y
    if not root:
      yield _REGIONS, True
    # Three lambda vectors plus the intercept in each region.
    size = 1 + sum(max(col) - min(col) + 1 for col in zip(*support))
    yield size * _REGIONS, False

  def visit(level, shape):
    if level == 2:
      if max(shape) == 2:
        yield 1, True
    elif min(shape) == 0:
      first = next(k for k in shape if k)
      yield _csd_count(2**(level - 1), first), True
    else:
      splits = _splits(shape)
      yield from parameters(splits, False)
      # The same child can be reached as either a left or a right half.
      # Consume it once per region, in first-encounter order.
      children = {}
      for i, j, k in splits:
        children[i, j, k] = None
        children[shape[0]-i, shape[1]-j, shape[2]-k] = None
      for _ in range(_REGIONS):
        for child in children:
          yield from visit(level - 1, child)

  root = _shapes(2**max_level)
  yield from parameters(root, True)
  for _ in range(_REGIONS):
    for shape in root:
      yield from visit(max_level, shape)


def _mask(max_level, length):
  keep = np.empty(length, dtype=bool)
  pos = 0
  for size, primary in _layout(max_level):
    keep[pos:pos+size] = primary
    pos += size
  if pos != length:
    raise ValueError(f"expected {pos} legacy parameters, got {length}")
  return keep


def _integer(row):
  return int.from_bytes(row.tobytes(), "big", signed=True)


class _Vector(Sequence):
  """Read rational entries on demand to avoid expanding the whole archive."""

  def __init__(self, nums, dens, indices):
    for a in (nums, dens):
      if a.dtype != np.uint8 or a.ndim != 2 or a.shape[1] == 0:
        raise ValueError("expected a matrix of bytes")
    if (indices.ndim != 1 or indices.dtype.kind not in "iu"
        or len(indices) != len(nums) or not len(nums)
        or indices.min() < 0 or indices.max() >= len(dens)):
      raise ValueError("invalid denominator indices")
    self._nums = nums
    self._dens = [_integer(row) for row in dens]
    if min(self._dens) <= 0:
      raise ValueError("expected positive denominators")
    self._indices = indices

  def __len__(self):
    return len(self._nums)

  def __getitem__(self, key):
    if isinstance(key, slice):
      return [self[i] for i in range(*key.indices(len(self)))]
    return gmpy2.mpq(_integer(self._nums[key]), self._dens[self._indices[key]])


def _write(path, max_level, nums, dens, indices):
  buf = io.BytesIO()
  np.savez(buf, compact_version=_VERSION, max_level=max_level,
           nums=nums, dens=dens, indices=indices)
  with lzma.open(path, "xb", preset=1) as output:
    output.write(buf.getbuffer())


def convert(source, dest, max_level=4):
  """Convert a legacy binary .npz.xz without constructing millions of mpq's."""
  with lzma.open(source, "rb") as f:
    with np.load(io.BytesIO(f.read()), allow_pickle=False) as data:
      nums = data["numerators_binary"]
      dens = data["denominators_dict_binary"]
      indices = data["denominators_indices"]
  values = _Vector(nums, dens, indices)
  keep = _mask(max_level, len(values))
  _write(dest, max_level, nums[keep], dens, indices[keep])


def _pack(integers):
  width = max(int(n).bit_length() // 8 + 1 for n in integers)
  raw = b"".join(int(n).to_bytes(width, "big", signed=True) for n in integers)
  return np.frombuffer(raw, np.uint8).reshape(-1, width)


def save(path, max_level, x_vector):
  """Strip certificates from an exact legacy vector, saving a new archive."""
  keep = _mask(max_level, len(x_vector))
  nums = []
  dens = {}
  indices = []
  for i in np.flatnonzero(keep):
    x = x_vector[i]
    if not isinstance(x, (int, gmpy2.mpq, gmpy2.mpz)) or isinstance(x, bool):
      raise ValueError("expected rational entries from the legacy verifier")
    nums.append(x.numerator)
    indices.append(dens.setdefault(x.denominator, len(dens)))
  _write(path, max_level, _pack(nums), _pack(dens), np.asarray(indices))


def load(path, max_level):
  """Load a compact vector and check its version, level and length."""
  with lzma.open(path, "rb") as f:
    with np.load(io.BytesIO(f.read()), allow_pickle=False) as data:
      fields = {"compact_version", "max_level", "nums", "dens", "indices"}
      if set(data.files) != fields or len(data.files) != len(fields):
        raise ValueError("missing, duplicate or unexpected compact archive field")
      version = data["compact_version"]
      level = data["max_level"]
      if version.ndim or version.dtype.kind not in "iu" or version.item() != _VERSION:
        raise ValueError("missing or unsupported compact version")
      if level.ndim or level.dtype.kind not in "iu" or level.item() != max_level:
        raise ValueError("compact maximum level mismatch")
      values = _Vector(data["nums"], data["dens"], data["indices"])
  expected = sum(n for n, keep in _layout(max_level) if keep)
  if len(values) != expected:
    raise ValueError(f"expected {expected} compact parameters, got {len(values)}")
  return values
