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
"""Checks for both input formats in the rational verification notebook."""

from collections import defaultdict
import decimal
import functools
import io
import json
import lzma
import os
import pathlib
import sys
import tempfile
import types
import unittest

import compact
import gmpy2
import numpy as np


_HERE = pathlib.Path(__file__).resolve().parent
_GRID = 10**20
_Q = gmpy2.mpq


def _notebook():
  """Run only the local definition cells. No installs or Colab imports."""
  path = _HERE / 'verification.ipynb'
  cells = json.loads(path.read_text(encoding='utf-8'))['cells']
  module = types.ModuleType('omega_notebook')
  sys.modules[module.__name__] = module
  for cell in cells:
    if cell['id'] in ('k00N998YeK-i', 'd6aXOCG4d0cl') or (
        cell['cell_type'] == 'code' and 'LEVEL_DATA = {\n' in cell['source']
    ):
      source = ''.join(
          line for line in cell['source']
          if not line.startswith(('!pip ', 'from google.colab '))
      )
      exec(compile(source, str(path), 'exec'), module.__dict__)
  return module


def _vector(nb, level):
  data = nb.LEVEL_DATA[level]
  return [
      _Q(int(n), int(d))
      for n, d in zip(data['nums'], data['dens'], strict=True)
  ]


def _level4_blocks(nb, legacy, reduced):
  """Index the original entropy blocks using the notebook's support order.

  Check every retained value exactly without building the level 4 tree.
  """
  old = nb.InputReader(legacy)
  new = nb.InputReader(reduced)
  blocks = defaultdict(list)

  def primary(n):
    if old.read(n) != new.read(n):
      raise AssertionError(f'compact input mismatch at {new.position - n}')

  def distributions(rows, root=False):
    key = tuple(map(tuple, (rows - rows.min(axis=0)).tolist()))
    if root:
      primary(nb.NUM_REGIONS)
    for _ in range(nb.NUM_REGIONS):
      blocks[key].append(old.position)
      primary(len(rows))
      old.read(len(rows))
    if not root:
      primary(nb.NUM_REGIONS)
    old.read(nb.NUM_REGIONS * int(1 + (np.ptp(rows, axis=0) + 1).sum()))

  @functools.cache
  def children(shape):
    parts = nb.prepare_splits(shape)
    order = dict.fromkeys(map(tuple, parts.reshape(-1, 3).tolist()))
    return parts[:, :3], list(order)

  @functools.cache
  def zero_size(level, shape):
    power = 2**(level - 1)
    first = next(x for x in shape if x)
    return sum(int(nb.decode_csd(i, power).sum()) == first for i in range(3**power))

  def visit(level, shape):
    if level == 2:
      if max(shape) == 2:
        primary(1)
    elif min(shape) == 0:
      primary(zero_size(level, shape))
    else:
      rows, order = children(shape)
      distributions(rows)
      for _ in range(nb.NUM_REGIONS):
        for child in order:
          visit(level - 1, child)

  root = nb.prepare_shapes(4)
  distributions(root, root=True)
  for _ in range(nb.NUM_REGIONS):
    for shape in root.tolist():
      visit(4, tuple(shape))
  old.require_exhausted()
  new.require_exhausted()
  return blocks


class EntropyTest(unittest.TestCase):

  def test_rounds_up_without_converting_rationals_to_floats(self):
    # The grid needs more than 53 bits. A floating-point ceil can round
    # down by many units in the last place before the integer conversion.
    for precision in (24, 53, 256):
      with gmpy2.context(precision=precision):
        value = compact._cross_entropy([_Q(1, 2)] * 2, [1, 1])
        self.assertEqual(value * _GRID, 69314718055994530942)

  def test_large_integer_products_and_nonuniform_distribution(self):
    masses = [1, 2**600 + 1, 3**501]
    alpha = [_Q(i, 7) for i in (1, 2, 4)]
    with decimal.localcontext() as ctx:
      ctx.prec = 100
      d = decimal.Decimal
      expected = sum(
          n * (d(sum(masses)) / w).ln() / 7
          for n, w in zip((1, 2, 4), masses, strict=True)
      )
      result = compact._cross_entropy(alpha, masses)
      actual = d(int(result.numerator)) / d(int(result.denominator))
      self.assertGreaterEqual(actual, expected)
      self.assertLess(actual - expected, d(2) / _GRID)

  def test_invalid_guesses_fall_back_to_positive_factors(self):
    shapes = np.array([[2, 1, 1], [3, 0, 1]])
    for bad in (np.nan, 0., -1., np.inf):
      rows = [np.array([bad, 2.]), np.ones(2), np.ones(1)]
      self.assertEqual(compact.products(shapes, rows), [1, 1])

  def test_smallest_subnormal_weight(self):
    weights = compact._integers(np.array([np.nextafter(0., 1.), 1.]))
    self.assertEqual(weights, [1, 2**1074])


class NotebookTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.nb = _notebook()

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.path = pathlib.Path(tmp.name) / 'compact.npz.xz'

  def check_level(self, level, length, expected, compact_expected):
    x = _vector(self.nb, level)
    legacy = self.nb.verify_omega(5, level, x)
    self.assertEqual(legacy * _GRID, expected)
    compact.save(self.path, level, x)
    reduced = compact.load(self.path, level)
    self.assertEqual(len(reduced), length)
    value = self.nb.verify_omega(5, level, reduced, compact=True)
    self.assertLessEqual(value, legacy)
    # Different BLAS implementations can yield slightly different guesses.
    self.assertLessEqual(abs(value * _GRID - compact_expected), 10)

  def test_level_2(self):
    self.check_level(2, 132, 237432606465422105891, 237432606465420906903)

  def test_level_3(self):
    self.check_level(3, 10680, 237127654418485657903, 237127654418410569867)

  @unittest.skipUnless(os.environ.get('OMEGA_LEVEL4') == '1', 'large archive')
  def test_level_4_roundtrip_and_entropy_gaps(self):
    source = _HERE / 'clean_level4.npz.xz'
    compact.convert(source, self.path)
    reduced = compact.load(self.path, 4)
    self.assertEqual(len(reduced), 2917500)
    with lzma.open(source, 'rb') as stream:
      with np.load(io.BytesIO(stream.read()), allow_pickle=False) as data:
        legacy = compact._Vector(
            data['numerators_binary'], data['denominators_dict_binary'],
            data['denominators_indices'],
        )
    blocks = _level4_blocks(self.nb, legacy, reduced)
    self.assertEqual(sum(map(len, blocks.values())), 207906)
    for support, offsets in blocks.items():
      n = len(support)
      rows = np.asarray(support)
      for start in range(0, len(offsets), 512):
        positions = offsets[start:start+512]
        targets = [legacy[pos:pos+n] for pos in positions]
        factors = compact.fit(rows, targets)
        for i, pos in enumerate(positions):
          y = legacy[pos+n:pos+2*n]
          self.nb.require_distribution(y)
          self.nb.require_distribution(targets[i])
          self.nb.require_same_marginals(targets[i], y, rows, int(rows.max()))
          weights = compact.products(rows, [axis[i] for axis in factors])
          z = sum(weights)
          # The ideal cross-entropy gap is at most KL(y||Q), bounded by
          # chi-squared divergence. Check it before log/grid rounding.
          q = [_Q(w, z) for w in weights]
          gap = sum((v-p)**2/p for v, p in zip(y, q, strict=True))
          self.assertLessEqual(gap, _Q(1, _GRID))

  def test_original_checks_are_still_enforced(self):
    x = _vector(self.nb, 2)
    # Move probability between two y entries without changing their total.
    x[21], x[22] = x[22], x[21]
    with self.assertRaisesRegex(ValueError, 'marginal'):
      self.nb.verify_omega(5, 2, x)

  def test_malformed_primary_inputs(self):
    compact.save(self.path, 2, _vector(self.nb, 2))
    x = list(compact.load(self.path, 2))
    for bad in (
        x[:-1], x + [_Q(0)], [_Q(0)] + x[1:],
        x[:6] + [_Q(0), x[6]+x[7]] + x[8:],
    ):
      with self.subTest(length=len(bad)):
        with self.assertRaises(ValueError):
          self.nb.verify_omega(5, 2, bad, compact=True)

  def test_level_mismatch_and_existing_path(self):
    x = _vector(self.nb, 2)
    with self.assertRaises(ValueError):
      compact.save(self.path, 2, x[:-1])
    compact.save(self.path, 2, x)
    with self.assertRaisesRegex(ValueError, 'level'):
      compact.load(self.path, 3)
    with self.assertRaises(FileExistsError):
      compact.save(self.path, 2, x)

  def test_rejects_inexact_inputs(self):
    x = _vector(self.nb, 2)
    with self.assertRaises(ValueError):
      compact.save(self.path, 2, [float(x[0])] + x[1:])
    self.assertFalse(self.path.exists())
    with self.assertRaises(ValueError):
      compact.save(self.path, 2.0, x)

  def test_malformed_archive(self):
    for options in (
        dict(compact_version=True), dict(max_level=[2]), dict(extra=0),
        dict(max_level=2.0), dict(nums=np.zeros((132, 0), np.uint8)),
        dict(compact_version=2), dict(indices=np.zeros(132, int) - 1),
        dict(dens=np.zeros((1, 1), np.uint8)),
        dict(indices=np.ones(132, int)), dict(indices=np.zeros(132, float)),
        dict(nums=np.ones((131, 1), np.uint8), indices=np.zeros(131, int)),
    ):
      data = dict(
          compact_version=1, max_level=2, nums=np.ones((132, 1), np.uint8),
          dens=np.ones((1, 1), np.uint8), indices=np.zeros(132, int),
      )
      buf = io.BytesIO()
      np.savez(buf, **(data | options))
      self.path.write_bytes(lzma.compress(buf.getvalue()))
      with self.assertRaises(ValueError):
        compact.load(self.path, 2)


if __name__ == '__main__':
  unittest.main()
