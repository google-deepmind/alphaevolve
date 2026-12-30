"""Recover real multiplication formulas from the two complex examples."""

import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import search
import verify


NOTEBOOK = Path(__file__).resolve().parents[1] / 'verification_rank.ipynb'


def _read_notebook(notebook):
  """Read only array literals from the two complex data cells. Run no cells."""
  found = {}
  for cell in json.loads(notebook)['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] != 'code' or not any(
        'decomposition_' + label in source for label in verify.SHAPES
    ):
      continue
    for node in ast.parse(source).body:
      if not isinstance(node, ast.Assign):
        continue
      if not isinstance(node.targets[0], ast.Name):
        continue
      name = node.targets[0].id
      if name not in ('decomposition_347', 'decomposition_444'):
        continue
      label = name[-3:]
      n, m, p, rank = verify.SHAPES[label]
      if (label in found or not isinstance(node.value, ast.Tuple)
          or len(node.value.elts) != 3):
        raise ValueError(f'Expected one triple of factors for {name}')
      factors = []
      for call, (rows, cols) in zip(node.value.elts, [(n, m), (m, p), (p, n)]):
        if (not isinstance(call, ast.Call) or len(call.args) != 1
            or ast.unparse(call.func) != 'np.array'
            or [ast.unparse(k) for k in call.keywords] not in (
                [], ['dtype=np.complex64'], ['dtype=np.complex128'])):
          raise ValueError(f'Expected np.array with a literal in {name}')
        x = np.array(ast.literal_eval(call.args[0]), dtype=np.complex128)
        if x.shape != (rows * cols, rank):
          raise ValueError(f'Unexpected shape in {name}')
        if not np.all(abs(x) <= 2) or not np.all(2 * x == (2 * x).round()):
          raise ValueError(f'Expected small half-integral entries in {name}')
        factors.append(x.reshape(rows, cols, rank))
      found[label] = factors
  if set(found) != set(verify.SHAPES):
    raise ValueError('Expected both complex decompositions')
  return found


def _phases(cycles, perm):
  """Solve X C = conjugate(C) X with X e_i = phase[i] e_perm[i]."""
  target = cycles.conj()[list(perm)][:, list(perm)]
  phase = np.zeros(len(perm), complex)
  phase[0] = 1
  # The graph of nonzero entries is connected for the two notebook inputs.
  pending = [0]
  while pending:
    i = pending.pop()
    for j in np.flatnonzero(phase == 0):
      nz = np.flatnonzero(cycles[i, j])
      if len(nz):
        a = cycles[i, j, nz[0]]
        b = target[i, j, nz[0]]
        for unit in (1, -1, 1j, -1j):
          if phase[i] * a == unit * b:
            phase[j] = unit
            pending.append(j)
            break
  if not np.all(phase) or not np.array_equal(phase[list(perm)], phase):
    return None
  if not np.array_equal(cycles * phase[:, None, None],
                        target * phase[None, :, None]):
    return None
  return phase


def _real_basis(u, v, w):
  """Find a common real basis for the cyclic products U_r V_r W_r."""
  cycles = np.einsum('ijr,jkr,klr->ilr', u, v, w)
  diag = np.einsum('iir->ir', cycles)
  # A candidate permutation must match all diagonal entries simultaneously.
  choices = [np.flatnonzero(np.all(row == diag.conj(), axis=1)) for row in diag]
  n = len(u)
  for perm in itertools.product(*choices):
    if any(perm[perm[i]] != i for i in range(n)):
      continue
    phase = _phases(cycles, perm)
    if phase is None:
      continue
    # Build S = conjugate(S) X by treating fixed points and swaps separately.
    s = np.zeros((n, n), complex)
    for i, j in enumerate(perm):
      d = phase[i]
      if i == j:
        s[i, i] = {1: 1, -1: 1j, 1j: 1+1j, -1j: 1-1j}[d]
      elif i < j:
        s[i, i], s[i, j], s[j, i], s[j, j] = 1, d, 1j, -1j * d
    inverse = s.conj().T / (s * s.conj()).real.sum(axis=1)
    if not np.array_equal(s @ inverse, np.eye(n)):
      raise ValueError('Singular change of basis')
    return s, inverse
  raise ValueError('No supported phase and permutation found')


def to_real(factors):
  """Change the three bases cyclically, then remove each term's phase."""
  bases = [_real_basis(*(factors[i:] + factors[:i])) for i in range(3)]
  out = []
  weights = np.ones(factors[0].shape[-1], complex)
  for i, factor in enumerate(factors):
    # Four clears the input halves and possible halves in the inverse.
    inverse = bases[(i + 1) % 3][1]
    z = 4 * np.einsum('ij,jkr,kl->ilr', bases[i][0], factor, inverse)
    flat = z.reshape(-1, z.shape[-1])
    pivot = flat[np.argmax(flat != 0, axis=0), np.arange(flat.shape[1])]
    b = z * pivot.conj()
    if not np.all(pivot) or not np.array_equal(b, b.real.round()):
      raise ValueError('Expected a nonzero term with a common phase')
    gcd = np.gcd.reduce(b.real.astype(np.int64), axis=(0, 1))
    out.append(b.real / gcd)
    weights *= gcd / (4 * pivot.conj())
  if weights.imag.any():
    raise ValueError('Nonreal term weight')
  out[2] *= weights.real
  return out


def _encode(matrix):
  for exponent in range(17):
    scale = 2**exponent
    values = scale * matrix
    if np.all(abs(values) < 2**30) and np.array_equal(values, values.round()):
      return {'denominator': scale, 'numerators': values.astype(int).tolist()}
  raise ValueError('Expected small dyadic coefficients')


def build_schemes(notebook=None):
  """Return integer numerators and denominators for five real formulas."""
  if notebook is None:
    notebook = NOTEBOOK.read_bytes()
  schemes = {}
  for label, factors in _read_notebook(notebook).items():
    real = to_real(factors)
    schemes[label + '_real'] = [_encode(x) for x in real]
    if label == '444':
      for objective in ('sparse', 'growth', 'two'):
        result = search.optimize(real, objective)
        schemes['444_' + objective] = [_encode(x) for x in result]
  return schemes


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--out', type=Path, help='Optional output JSON file')
  args = parser.parse_args()
  source = NOTEBOOK.read_bytes()
  schemes = build_schemes(source)
  print(json.dumps(verify.verify_all(schemes), indent=2))
  if args.out:
    result = {
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'schemes': schemes,
    }
    contents = json.dumps(result, separators=(',', ':')) + '\n'
    with args.out.open('x', encoding='utf-8') as stream:
      stream.write(contents)
