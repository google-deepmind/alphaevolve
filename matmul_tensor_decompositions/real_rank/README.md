# Real matrix multiplication formulas from the complex examples

[The rank notebook](../verification_rank.ipynb) gives formulas with complex
coefficients for multiplying two 4×4 matrices in 48 products and a 3×4 matrix
by a 4×7 matrix in 63. [Dumas, Pernet and Sedoglavic](https://arxiv.org/abs/2506.13242)
showed that both product counts can be attained with rational coefficients.

This example derives real formulas directly from the notebook and searches
for changes of basis that improve sparsity or numerical growth at 48 products.
All resulting coefficients are integers divided by powers of two.

## Run and verify

Use Python 3.10+ with NumPy (tested with 1.24.4 and 2.3.5).
Open [the worked example](real_rank.ipynb) to try both matrix shapes,
or run the following commands from this directory.

```sh
python derive.py --out factors.json
python verify.py factors.json
python -m unittest discover
```

The first command reads array literals without executing notebook cells. It
verifies the formulas before writing a new file. Choose a fresh output path
for each run. The second command independently checks the saved coefficients
using only the Python standard library. Each factor stores an integer
numerator array and a single denominator. The three arrays have indices
`(i,j,r)`, `(j,k,r)` and `(k,i,r)`
respectively, where `r` indexes the products.

For every input monomial and output entry, the verifier clears denominators
and compares its coefficient with the multiplication rule using Python
integers. That checks 4,096 identities per 4×4 formula and 7,056 for the
rectangular formula. These checks establish an upper bound on rank.

## Choosing a 4×4 formula

The growth factors below enter forward error bounds. For each output entry,
sum the absolute output coefficients weighted by the product of the two input
linear forms' norms, then take the maximum over outputs. The input forms use
the 1-norm for γ∞,∞ and the 2-norm for γ∞,2. See
[equation 4 and Table 2](https://arxiv.org/pdf/2603.18699#page=4).
The verifier brackets square roots with integer arithmetic. See
[the rounding experiment](NUMERICS.md) for measured errors.

| Formula | Nonzero coefficients | Direct additions | γ∞,∞ | γ∞,2 |
|---|---:|---:|---:|---:|
| Initial conversion (`444_real`) | 1,232 | 1,120 | 384 | 38.1621 |
| PLinOpt sparse | 624 | 512 | 402 | 97.5829 |
| `444_sparse` | 616 | 504 | 219 | 51.3096 |
| PLinOpt accurate | 872 | 760 | 148 | 25.4558 |
| `444_growth` | 816 | 704 | 146 | 28.1421 |
| `444_two` | 1,064 | 952 | 168 | 23.3137 |

The sparse search gives 72 coefficients outside {0, ±1}, compared with 104
for the [published sparse formula](https://arxiv.org/pdf/2609.12027#page=4)
even after applying the same rescaling search to it. Direct additions count
each linear form separately and exclude constant scalings. Sharing partial
sums can change the cost substantially. For example, the published sparse
program uses 225 additions and five scalings. No runtime comparison follows
from the coefficient counts.

The two growth searches make different tradeoffs. Relative to PLinOpt
accurate, `444_two` reduces γ∞,2 by 8.42% but raises γ∞,∞ and uses more
coefficients. The `444_growth` formula reduces γ∞,∞ by 1.35% but raises γ∞,2.
The rectangular result (`347_real`) retains 735 nonzero coefficients.

To reproduce the comparison, supply a local copy of the six SMS data files
`4x4x4_48_{sparse,accurate}_{L,R,P}.sms` from
[PLinOpt](https://github.com/jgdumas/plinopt/tree/main/data). This optional
command verifies both triples and prints hashes of the normalized matrices.

```sh
python compare.py /path/to/plinopt/data
```

## How the search works

1. Form the three cyclic products of the factor matrices for each term. For
   each family of products C, look for a permutation with phases X satisfying
   X C = conjugate(C) X. Matching diagonals restricts the permutation.
   Nonzero entries determine relative phases.
2. Build a basis S with S = conjugate(S) X. Apply the resulting bases cyclically
   to the three factors as S₁ U S₂⁻¹, S₂ V S₃⁻¹ and S₃ W S₁⁻¹. The inverse pairs
   cancel on contracted indices of the matrix multiplication tensor. Remove
   each factor's phase using a nonzero pivot and check that the combined
   weight is real. This restricted method can fail on other inputs.
3. For 4×4, change one basis at a time. Each step scores 11,408 invertible
   matrices with entries in {0, ±1} whose inverse columns are scaled ternary
   vectors. Reusing the 40 possible unsigned directions avoids materializing
   all transformed factors. The sparse search breaks ties by γ∞,∞ and
   redistributes powers of two within each product. The growth searches use
   two fixed-order sweeps or four shuffled sweeps. The γ∞,2 search uses
   PCG64 seed 21 for order and tie breaking, chosen during exploration.
   These are reproducible search trajectories without an optimality guarantee.
