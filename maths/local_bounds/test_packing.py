"""Exact replay tests, plus optional search tests when SciPy is installed."""

from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import unittest

from maths.local_bounds import packing


class PackingTest(unittest.TestCase):

  def test_published_certificates(self):
    path = Path(packing.__file__).with_name('packing.json')
    proofs = json.loads(path.read_text(encoding='utf-8'))
    self.assertEqual(set(proofs), {'21', '26', '32'})
    for n, centers, radii, dims in packing.published():
      with self.subTest(n=n):
        proof = proofs[str(n)]
        old = packing.check_packing(centers, radii, dims, square=n != 21)
        lo, hi = packing.verify(centers, '0.001', proof, square=n != 21)
        self.assertLessEqual(old, lo)
        self.assertLessEqual(lo, hi)
        self.assertLess(hi - lo, Fraction(1, 5000))
        if n == 32:
          self.assertLess(hi, Fraction('2.94'))

  def test_one_circle(self):
    # Adding the four boundary inequalities cancels the center and width.
    proof = {
        'dual': [[name, 0, 0.25] for name in ('top', 'bottom', 'left', 'right')],
        'witness': [[[0.5, 0.5]], [0.5], [1, 1]],
    }
    for square in (False, True):
      self.assertEqual(
          packing.verify([[0.375, 0.5]], 0.125, proof, square=square),
          (Fraction(1, 2), Fraction(1, 2)))
      with self.assertRaises(ValueError):
        packing.verify([[0.375, 0.5]], 0.124, proof, square=square)

  def test_corner_correction_allows_transverse_motion(self):
    # Without the corner term the three weighted inequalities give 1/2.
    # A transverse displacement yields a feasible score strictly above 1/2.
    centers = [[0.25, 0.5], [0.75, 0.5]]
    proof = {
        'dual': [['pair', 0, 0.5, 1, -1, 0],
                 ['left', 0, 0.5], ['right', 1, 0.5]],
        'witness': [[[0.26, 0.375], [0.74, 0.625]], [0.26, 0.26], [1, 1]],
    }
    lo, hi = packing.verify(centers, '0.125', proof, square=True)
    self.assertGreater(lo, Fraction(1, 2))
    self.assertLessEqual(lo, hi)
    # Reuse only the dual at another displacement.
    fixed = packing.upper_bound(centers, 0, proof, square=True)
    self.assertLessEqual(fixed - Fraction(1, 2), Fraction(1, 2**96))
    proof['dual'][0] = ['pair', 0, 0.49, 1, -1.01, 0.02]
    self.assertGreaterEqual(packing.upper_bound(centers, 0.125, proof, square=True), lo)

  def test_invalid_inputs(self):
    for row in (['left', 0, -1], ['pair', 0, 1, 0, 0, 1],
                ['top', -1, 1], ['bottom', 0, 1, 20], ['fake', 0, 1]):
      with self.subTest(row=row), self.assertRaises(ValueError):
        packing.upper_bound([[0.5, 0.5]], 0, {'dual': [row]}, square=True)
    for trial in (
        [[[0.5, 0.5]], [-0.01], [1, 1]],
        [[[0.5, 0.5]], [0], [1.25, 0.75]],
        [[[0, 0]], [0], [1, 1.0000000000000002]],
        [[[0.5, 0.5]], [], [1, 1]],
        [[[0.5, 0.5], [0.5, 0.5]], [0.1, 0.1], [1, 1]],
    ):
      with self.subTest(trial=trial), self.assertRaises(ValueError):
        packing.check_packing(*trial, square=True)
    with self.assertRaises(ValueError):
      packing.upper_bound([[0, 0]], -0.1, {'dual': []}, square=False)

  def test_repair_tiny_overlap(self):
    trial = [[[0.375, 0.5], [0.625, 0.5]], [0.12500000000000003, 0.125], [1, 1]]
    with self.assertRaises(ValueError):
      packing.check_packing(*trial, square=True)
    witness = packing.repair(*trial, square=True)
    score = packing.check_packing(*witness, square=True)
    self.assertTrue(0.24999999999 < score <= 0.25)

  @unittest.skipUnless(importlib.util.find_spec('numpy'), 'requires NumPy')
  def test_fixed_width_inputs(self):
    import numpy as np
    proof = {'dual': [['left', 0, np.int64(65537)]]}
    bound = packing.upper_bound([[.49, .49]], 0, proof, square=True)
    # With this deliberately loose weight the residual on r is negative.
    # The box maximization uses r=0 and contributes 65537*x exactly.
    self.assertEqual(bound, 65537 * Fraction(.49))
    self.assertIs(type(bound.numerator), int)
    self.assertEqual(packing.check_packing(
        np.array([[.5, .5]], np.float32), [.5], np.array([1, 1]), square=True
    ), Fraction(1, 2))


@unittest.skipUnless(importlib.util.find_spec('scipy'), 'requires SciPy')
class SearchTest(unittest.TestCase):

  def test_generated_bounds(self):
    for n, centers, radii, dims in packing.published():
      with self.subTest(n=n):
        def bounds(delta, interval=False):
          proof = packing.generate(centers, radii, dims, delta, square=n != 21,
                                   interval=interval)
          proof = json.loads(json.dumps(proof))
          return packing.verify(centers, delta, proof, square=n != 21)
        lo, hi = bounds(0)
        self.assertLess(hi - lo, Fraction('0.00000001'))
        lo, hi = bounds(0.001)
        _, interval_hi = bounds(0.001, interval=True)
        self.assertLess(100 * (hi - lo), interval_hi - lo)

  def test_short_benchmark(self):
    from maths.local_bounds import packing_benchmark

    before, after = packing_benchmark.run_demo()
    self.assertGreater(after, before)
    for n in (21, 26):
      early, late, joint = packing_benchmark.run_trial(n, 0)
      self.assertGreater(joint[0], max(early[0], late[0]))


if __name__ == '__main__':
  unittest.main()
