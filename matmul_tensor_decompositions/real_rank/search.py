"""Local changes of basis for the real 4 by 4, 48-product formula."""

import functools
import itertools

import numpy as np


@functools.cache
def _bases():
  """Enumerate ternary bases with dyadic, scaled-ternary dual columns.

  Rows are unique up to sign, ordered by positive balanced ternary code.
  This lets us transform 40 directions once and reuse them in 11,408 bases.
  """
  rows = np.array(list(itertools.product((-1, 0, 1), repeat=4)))
  code = np.array([27, 9, 3, 1])
  rows = rows[rows @ code > 0]
  indices = np.array(list(itertools.combinations(range(len(rows)), 4)))
  # The maximum determinant magnitude is 16 by Hadamard's inequality.
  det = abs(np.rint(np.linalg.det(rows[indices])))
  indices = indices[np.isin(det, [1, 2, 4, 8, 16])]

  # Floating point proposes inverses. Check every one as an integer identity.
  scaled = np.rint(16 * np.linalg.inv(rows[indices])).astype(np.int64)
  if not np.all(rows[indices] @ scaled == 16 * np.eye(4, dtype=np.int64)):
    raise ValueError('Inexact basis inverse')
  cols = scaled.transpose(0, 2, 1)
  size = abs(cols).max(axis=2)
  keep = ((cols == 0) | (abs(cols) == size[:, :, None])).all(axis=(1, 2))
  directions = cols[keep] // size[keep, :, None]
  dual = abs(directions @ code) - 1
  return rows, indices[keep], dual, scaled[keep] / 16, size[keep] / 16


def _growth_costs(factors, k, a, b, norm):
  """Score all basis changes at index k for the selected input dual norm."""
  _, left, right, _, scales = _bases()
  # The basis multiplies factor k on the left, and its inverse multiplies
  # factor k-1 on the right. Sum the powers over both matrix dimensions.
  x = (a**norm).sum(axis=1)[left].sum(axis=1)**(1 / norm)
  y = ((b**norm).sum(axis=1)[right] * scales[:, :, None]**norm)
  y = y.sum(axis=1)**(1 / norm)
  u, v, w = factors
  if k == 1:
    # U and V change, W is fixed.
    return ((x * y) @ abs(w).reshape(16, -1).T).max(axis=1)

  # W changes. Compute the weighted output sums for every direction, then
  # select just the four directions used by each candidate basis.
  batch = np.arange(len(left))[:, None]
  if k == 0:
    weights = x * (abs(v)**norm).sum(axis=(0, 1))**(1 / norm)
    sums = np.einsum('tr,ijr->tij', weights, b)
    output = sums[batch, right] * scales[:, :, None]
  else:
    weights = y * (abs(u)**norm).sum(axis=(0, 1))**(1 / norm)
    sums = np.einsum('tr,ijr->tij', weights, a)
    output = sums[batch, left]
  return output.max(axis=(1, 2))


def _best_changes(factors, k, objective):
  """Yield all tied minimizers for a single change of basis."""
  rows, left, right, inverse, _ = _bases()
  a = abs(np.einsum('ij,jkr->ikr', rows, factors[k]))
  b = abs(np.einsum('ijr,jk->kir', factors[k-1], rows.T))
  if objective == 'sparse':
    cost = (np.count_nonzero(a, axis=(1, 2))[left].sum(axis=1)
            + np.count_nonzero(b, axis=(1, 2))[right].sum(axis=1))
  else:
    norm = {'growth': 1, 'two': 2}[objective]
    cost = _growth_costs(factors, k, a, b, norm)

  # Near ties in the Euclidean norms can differ slightly across platforms.
  for j in np.flatnonzero(cost <= cost.min() + 1e-9):
    out = list(factors)
    out[k] = np.einsum('ij,jkr->ikr', rows[left[j]], factors[k])
    out[k-1] = np.einsum('ijr,jk->ikr', factors[k-1], inverse[j])
    yield out


def rebalance(factors):
  """Shift powers of two between factors so more entries have magnitude one."""
  out = [x.copy() for x in factors]
  shifts = np.array([
      (i, j, -i-j) for i, j in itertools.product(range(-6, 7), repeat=2)
  ])
  scales = 2.**shifts
  for r in range(out[0].shape[2]):
    values = np.stack([abs(x[:, :, r]) for x in out])
    trial = values[None] * scales[:, :, None, None]
    cost = np.count_nonzero((trial != 0) & (trial != 1), axis=(1, 2, 3))
    # Break ties by coefficient size and then by total shift.
    maximum = trial.max(axis=(1, 2, 3))
    order = np.lexsort((abs(shifts).sum(axis=1), maximum, cost))
    for matrix, scale in zip(out, scales[order[0]]):
      matrix[:, :, r] *= scale
  return out


def _sparsity_score(factors):
  u, v, w = [abs(x).reshape(16, -1) for x in factors]
  nonzeros = sum(np.count_nonzero(x) for x in factors)
  growth = (w @ (u.sum(axis=0) * v.sum(axis=0))).max()
  return nonzeros, growth


def optimize(factors, objective, *, seed=21):
  """Reproduce one of three search trajectories for the notebook formula."""
  if len(factors) != 3 or any(x.shape != (4, 4, 48) for x in factors):
    raise ValueError('Search expects three 4 by 4 by 48 factors')
  if objective == 'sparse':
    while True:
      changes = (_best_changes(factors, k, objective) for k in range(3))
      best = min(itertools.chain.from_iterable(changes), key=_sparsity_score)
      if _sparsity_score(best) >= _sparsity_score(factors):
        return rebalance(factors)
      factors = best
  if objective == 'growth':
    for k in (0, 1, 2) * 2:
      factors = next(_best_changes(factors, k, objective))
    return factors
  if objective == 'two':
    # Draw the sweep order before tie breaking so ties cannot change it.
    rng = np.random.Generator(np.random.PCG64(seed))
    steps = [int(k) for _ in range(4) for k in rng.permutation(3)]
    for k in steps:
      options = list(_best_changes(factors, k, objective))
      factors = options[rng.integers(len(options))]
    return factors
  raise ValueError(f'Unknown search objective {objective!r}')
