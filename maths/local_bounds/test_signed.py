"""Independent small examples and exact replay of the signed bound."""

from fractions import Fraction
import importlib.util
import itertools
import json
from pathlib import Path
import unittest

from maths.local_bounds import demo
from maths.local_bounds import signed


class SignedTest(unittest.TestCase):

  def test_published_and_refined(self):
    cert = json.loads(Path(signed.__file__).with_name('signed.json').read_text())
    z, dual = cert['heights'], cert['dual']
    self.assertEqual(len(z), 150)
    self.assertLessEqual(max(map(abs, z)), 10**12)
    self.assertGreaterEqual(abs(sum(z)), 10**11)
    self.assertLess(signed.objective(z), Fraction('1.462188'))
    self.assertGreater(signed.objective(signed.published()), Fraction('1.46876'))
    bound = lambda d: -signed.lower_bound(z, d, dual)
    self.assertIsNone(demo.exclude(bound, -signed.objective(z)))
    radius, ceiling = demo.exclude(bound, '-1.46')
    self.assertGreaterEqual(radius, Fraction('0.037806'))
    self.assertLess(ceiling, Fraction('-1.46'))

  def test_negative_peak_and_scaling(self):
    # [9, -12, 4] has a strictly larger negative peak.
    for scale in (1, -1, 10**80):
      z = [3 * scale, -2 * scale]
      self.assertEqual(signed.objective(z), 48)
      self.assertEqual(signed.lower_bound(z, 0, [0, -7, 0]), 48)

  def test_all_small_perturbations(self):
    for z in ([3, -2, 2], [-3, 2, -2], [1, 1, 1]):
      for dual in ([0, 1, 0, 0, 0], [1, -1, 3, -4, 2], [-7]*5):
        for d in itertools.product(range(-2, 3), repeat=3):
          if sum(d):
            continue
          radius = Fraction(max(map(abs, d)), 10)
          changed = [10*a + b for a, b in zip(z, d)]
          self.assertLessEqual(signed.lower_bound(z, radius, dual),
                               signed.objective(changed))

  def test_invalid_proofs(self):
    for z in ([], [0], [1, -1], [0.5], [True], {1: 1}):
      with self.assertRaises(ValueError):
        signed.objective(z)
    for dual in ([], [1], [0, 0, 0], [1, 0.1, 1], [0, True, 0],
                 {0: 0, 1: 0, 2: 0}):
      with self.assertRaises(ValueError):
        signed.lower_bound([1, 2], 0, dual)
    with self.assertRaises(ValueError):
      signed.lower_bound([1], '-0.001', [1])

  def test_no_exclusion_at_equality(self):
    self.assertIsNone(demo.exclude(lambda r: r, 0))
    self.assertEqual(demo.exclude(lambda r: r, '0.5', resolution=10),
                     (Fraction(2, 5), Fraction(2, 5)))
    self.assertEqual(demo.exclude(lambda r: r, 2)[0], 1)
    with self.assertRaises(ValueError):
      demo.exclude(lambda r: r, 1, resolution=0)
    with self.assertRaises(TypeError):
      demo.exclude(lambda r: float(r), 1)

  @unittest.skipUnless(importlib.util.find_spec('scipy'), 'needs SciPy')
  def test_refinement(self):
    z = signed.published()
    result = signed.refine(z, 1)
    self.assertLess(signed.objective(result['heights']), signed.objective(z))
    self.assertLessEqual(signed.lower_bound(result['heights'], 0, result['dual']),
                         signed.objective(result['heights']))
    with self.assertRaises(ValueError):
      signed.refine(z, -1)


if __name__ == '__main__':
  unittest.main()
