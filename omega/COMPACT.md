# Compact inputs for the rational ω verifier

The compact format stores the primary distributions and split parameters.
It omits each auxiliary maximum entropy distribution and its Lagrange
multipliers. The verifier reconstructs a product model and certifies a bound
using cross entropy. Existing vectors and the original notebook commands
continue to use the original proof.

## Try level 3

Run the imports, verification definitions and data cells in
[verification.ipynb](./verification.ipynb). In Colab, first upload
[compact.py](./compact.py) from the same revision using the Files pane.
The module needs NumPy and gmpy2, both used by the notebook.

```python
import compact

data = LEVEL_DATA[3]
x = [
    gmpy2.mpq(int(n), int(d))
    for n, d in zip(data['nums'], data['dens'], strict=True)
]
compact.save('compact3.npz.xz', max_level=3, x_vector=x)
reduced = compact.load('compact3.npz.xz', max_level=3)
print(verify_omega(q=5, max_level=3, x_vector=x))
print(verify_omega(q=5, max_level=3, x_vector=reduced, compact=True))
```

To convert the published level 4 input, run this from the `omega` directory
and upload the resulting archive together with `compact.py` to Colab.
The last markdown cell in the notebook shows how to verify it.

```sh
python -c "import compact; compact.convert('clean_level4.npz.xz', 'compact4.npz.xz')"
```

Both writers require a new destination. Conversion strips auxiliary values
without validating the original proof. Verification still checks the
primary parameters and computes the bound. The compact file cannot recreate
the original auxiliary values. Keep the published file for the original proof.

## Why cross entropy gives an upper bound

Let $D$ be the allowed triples. For a primary distribution $\alpha$ on $D$,
$H_{\max}(\alpha)$ is the greatest entropy of any distribution $p$ on $D$
with the same three coordinate marginals as $\alpha$. This is the quantity
bounded in [Section 2.5 of the paper](https://arxiv.org/pdf/2608.16884).
The notebook uses natural logs.

Choose any strictly positive integer weights $a,b,c$ and define

$$
w(i,j,k) = a_i b_j c_k, \qquad Z = \sum_{s\in D}w(s),
\qquad Q(s) = w(s)/Z.
$$

Since $\log Q$ is a sum of three functions of individual coordinates and
a constant, its expectation is the same under $p$ and $\alpha$.
Nonnegativity of KL divergence gives

$$
H(p) \le H(p) + D_{\rm KL}(p\Vert Q)
       = -\sum_{s\in D}\alpha(s)\log Q(s).
$$

This holds for every feasible $p$, so the right side bounds $H_{\max}$.
The product model itself need not match the marginals. An inaccurate fit
can make the result looser.

The implementation uses 120 sweeps of iterative proportional fitting and
damped Newton steps when relative marginal errors exceed $10^{-12}$.
It converts the resulting binary floats to integers by a common scaling
on each axis. The scales cancel in $Q$. An axis with a nonpositive or
nonfinite guess uses unit weights.

To upper-bound $-\log Q(s)$, MPFR rounds $\log Z$ upward and $\log w(s)$
downward. The precision represents each integer exactly. The verifier
converts the two endpoints to rationals before subtraction. It rounds the
difference up to the $10^{-20}$ grid by integer division and takes the
weighted sum with exact primary probabilities, rounding upward once more.

## Format and checks

Version 1 is an xz-compressed NumPy archive. It stores scalar
`compact_version` and `max_level`, signed big-endian integers in the rows of
the byte matrices `nums` and `dens`, and zero-based denominator `indices`.
Primary entries follow their original order. The reader checks the level
and length, validates the dictionary indices and denominators, and builds
exact ratios on access. The full notebook still constructs the verification
tree and can require substantial memory for level 4.

| Maximum level | Original entries | Compact entries |
| --- | ---: | ---: |
| 2 | 318 | 132 |
| 3 | 24,834 | 10,680 |
| 4 | 6,749,814 | 2,917,500 |

From `omega`, run the tests with Python 3.11 or newer, NumPy, gmpy2 and
mpmath. The default suite includes both complete verification paths for
levels 2 and 3. Floating-point fits can vary slightly across platforms.

```sh
python -m unittest -v test_compact
OMEGA_LEVEL4=1 python -m unittest -v test_compact
```

The optional test converts the actual level 4 archive, compares every
retained ratio and audits all 207,906 changed entropy blocks. For each old
feasible auxiliary distribution $y$, it checks the marginals and uses

$$
0 \le -\sum_s\alpha(s)\log Q(s) - H_{\max}(\alpha)
\le D_{\rm KL}(y\Vert Q) \le \sum_s \frac{(y(s)-Q(s))^2}{Q(s)}.
$$

The last inequality uses $\log t\le t-1$. The test requires the final
rational expression to be at most $10^{-20}$ nats per block before
logarithm and grid rounding. To compute the final level 4 bound,
run the complete notebook verifier.
