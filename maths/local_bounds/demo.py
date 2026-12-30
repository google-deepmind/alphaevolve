"""Certify a minimum change required to hit a given target."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from maths.local_bounds import packing
from maths.local_bounds import signed


def exclude(upper_score, target, resolution=10**6):
  """Return a certified (radius, ceiling) or None if inconclusive.

  upper_score(r) must bound the maximization score on the entire box of
  radius r. Search on [0, 1]. Monotonicity helps find a larger box, but
  soundness needs only the final strict inequality. Equality never excludes.
  """
  if type(resolution) is not int or resolution <= 0:
    raise ValueError('Expected a positive integer resolution')
  target = Fraction(str(target))
  lo, hi = 0, resolution + 1
  while hi - lo > 1:
    mid = (lo + hi) // 2
    if upper_score(Fraction(mid, resolution)) < target:
      lo = mid
    else:
      hi = mid
  radius = Fraction(lo, resolution)
  ceiling = upper_score(radius)
  if not isinstance(ceiling, Fraction):
    raise TypeError('Expected an exact Fraction bound')
  return (radius, ceiling) if ceiling < target else None


def _report(name, bound, target):
  result = exclude(bound, target)
  if result is None:
    print(f'{name}  inconclusive')
  else:
    radius, _ = result
    print(f'{name}  movement > {float(radius):.6f}')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--generate', type=Path, help='Create a new output directory')
  args = parser.parse_args()
  folder = args.generate or Path(__file__).parent
  if args.generate:
    folder.mkdir()
    proofs = {
        str(n): packing.generate(p, r, dims, '0.001', square=n != 21)
        for n, p, r, dims in packing.published()
    }
    witness = signed.refine(signed.published())
    for name, data in [('packing', proofs), ('signed', witness)]:
      (folder / f'{name}.json').write_text(json.dumps(data) + '\n', encoding='utf-8')
  else:
    proofs = json.loads((folder / 'packing.json').read_text(encoding='utf-8'))
    witness = json.loads((folder / 'signed.json').read_text(encoding='utf-8'))

  for n, p, r, dims in packing.published():
    cert = proofs[str(n)]
    packing.check_packing(p, r, dims, square=n != 21)
    packing.verify(p, '0.001', cert, square=n != 21)
    target = {21: '2.366', 26: '2.637', 32: '2.94'}[n]
    _report(f'{n} circles, target {target}',
            lambda d: packing.upper_bound(p, d, cert, square=n != 21), target)

  z, weights = witness['heights'], witness['dual']
  if len(z) != len(signed.published()):
    raise ValueError('Expected the archived resolution')
  print(f'Signed objective at witness = {signed.objective(z)}')
  # The original evaluator maximizes the negative of this objective.
  _report('Signed, target <= 1.46',
          lambda d: -signed.lower_bound(z, d, weights), '-1.46')


if __name__ == '__main__':
  main()
