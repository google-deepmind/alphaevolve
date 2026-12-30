"""Regression and negative tests for the real rank decompositions."""

import copy
import json
import unittest
from unittest import mock

import numpy as np

import compare
import derive
import roundoff
import search
import verify


class RealRankTest(unittest.TestCase):

  @classmethod
  def setUpClass(cls):
    cls.schemes = derive.build_schemes()

  def test_notebook_formulas(self):
    metrics = verify.verify_all(self.schemes)
    self.assertEqual(sum(x['coefficients'] for x in metrics.values()), 23440)
    self.assertEqual(metrics['347_real']['nonzeros'], 735)
    self.assertEqual(metrics['444_real']['nonzeros'], 1232)
    self.assertEqual(metrics['444_sparse']['nonzeros'], 616)
    self.assertEqual(metrics['444_sparse']['nonunits'], 72)
    self.assertEqual(metrics['444_growth']['gamma_inf_inf'], '146')
    self.assertEqual(
        metrics['444_two']['gamma_inf_2_interval'],
        ['23.3137084989', '23.3137084990'],
    )

  def test_rejects_corrupted_coefficients(self):
    for name, scheme in self.schemes.items():
      for mode in range(3):
        with self.subTest(formula=name, factor=mode):
          broken = copy.deepcopy(scheme)
          broken[mode]['numerators'][0][0][0] += 1
          with self.assertRaises(ValueError):
            verify.verify(name, broken)

  def test_roundoff_on_exact_products(self):
    # Every pair of input basis matrices. Products are zero or one.
    units = np.eye(16, dtype=np.int64).reshape(16, 4, 4)
    a, b = np.repeat(units, 16, axis=0), np.tile(units, (16, 1, 1))
    for name, scheme in self.schemes.items():
      if name.startswith('444'):
        factors = roundoff._decode(scheme)
        for order in (None, np.arange(47, -1, -1)):
          e = roundoff.errors(a, b, factors, order)
          self.assertEqual(e.max(), 0)

  def test_roundoff_invalid_inputs(self):
    a = np.ones((2, 4, 4), dtype=np.int64)
    for bad in (0*a, a.astype(float), a[:1], a[:, :, :2], a * 2**21,
                a * np.iinfo(np.int64).min):
      with self.assertRaises(ValueError):
        roundoff.errors(a, bad, None)
    with self.assertRaises(ValueError):
      roundoff._decode([{'numerators': [2**24 + 1], 'denominator': 1}])

  def test_rejects_invalid_shapes_and_denominators(self):
    for denominator in [0, -2, 3, 1.0, True]:
      broken = copy.deepcopy(self.schemes['347_real'])
      broken[0]['denominator'] = denominator
      with self.assertRaisesRegex(ValueError, 'denominators'):
        verify.verify('347', broken)
    broken[0]['denominator'] = 1
    broken[1]['numerators'][0][0].pop()
    with self.assertRaisesRegex(ValueError, 'numerators'):
      verify.verify('347', broken)

  def test_rejects_malformed_or_incomplete_formulas(self):
    for formulas in (None, [], {'347_real': self.schemes['347_real']}):
      with self.assertRaises(ValueError):
        verify.verify_all(formulas)
    for data in (None, [None] * 3, [{}] * 3):
      with self.assertRaises(ValueError):
        verify.verify('444', data)
    for value in (True, 1.0, None):
      broken = copy.deepcopy(self.schemes['444_sparse'])
      broken[0]['numerators'][0][0][0] = value
      with self.assertRaisesRegex(ValueError, 'integer numerators'):
        verify.verify('444', broken)

  def test_rejects_nonliteral_data(self):
    source = 'decomposition_444 = (np.array(make_data()), None, None)'
    notebook = {'cells': [{'cell_type': 'code', 'source': [source]}]}
    with self.assertRaises(ValueError):
      derive.build_schemes(json.dumps(notebook))
    altered = derive.NOTEBOOK.read_bytes().replace(
        b'dtype=np.complex64', b'dtype=np.int64')
    with self.assertRaisesRegex(ValueError, 'literal'):
      derive.build_schemes(altered)

  def test_growth_scores_against_direct_changes(self):
    # Check every mode, including both cases where the output basis changes.
    factors = [
        np.array(x['numerators']) / x['denominator']
        for x in self.schemes['444_growth']
    ]
    rows, left, right, inverse, scales = search._bases()
    self.assertEqual(len(left), 11408)
    sample = np.arange(0, len(left), 401)
    bases = (rows, left[sample], right[sample], inverse[sample], scales[sample])
    with mock.patch.object(search, '_bases', return_value=bases):
      for k in range(3):
        a = abs(np.einsum('ij,jkr->ikr', rows, factors[k]))
        b = abs(np.einsum('ijr,jk->kir', factors[k-1], rows.T))
        for norm in (1, 2):
          expected = []
          for j in sample:
            changed = [np.moveaxis(x, 2, 0) for x in factors]
            changed[k] = rows[left[j]] @ changed[k]
            changed[k-1] = changed[k-1] @ inverse[j]
            u, v, w = [abs(x).reshape(48, 16) for x in changed]
            weights = (np.linalg.norm(u, ord=norm, axis=1)
                       * np.linalg.norm(v, ord=norm, axis=1))
            expected.append((weights @ w).max())
          actual = search._growth_costs(factors, k, a, b, norm)
          np.testing.assert_allclose(actual, expected, rtol=1e-13)

  def test_sms_convention(self):
    left = compare._parse('48 16 R\n3 7 1/2\n0 0 0', output=False)
    out = compare._parse('16 48 R\n7 3 1/2\n0 0 0', output=True)
    self.assertEqual(left['denominator'], 2)
    self.assertEqual(left['numerators'][1][2][2], 1)
    self.assertEqual(out['numerators'][2][1][2], 1)
    with self.assertRaisesRegex(ValueError, 'index'):
      compare._parse('48 16 R\n0 7 1/2\n0 0 0', output=False)
    with self.assertRaisesRegex(ValueError, 'denominator'):
      compare._parse('48 16 R\n1 7 1/0\n0 0 0', output=False)


if __name__ == '__main__':
  unittest.main()
