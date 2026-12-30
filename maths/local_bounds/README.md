# How far must a construction move to reach a target?

These examples give a search a reason to try a larger change. For a given
coordinate box, a certificate bounds the best possible score throughout the
box. If even the bound misses the target, the search can skip that box.
Otherwise the result is inconclusive. This test never discards a box on
equality. It does not establish that a better solution exists outside it.

## Replay the bounds

From the repository root with Python 3.11 or later, run

```sh
python -m maths.local_bounds.demo
```

This uses only the standard library. The targets are illustrative. The
reported radii are sufficient for exclusion, rounded down to millionths.

| Starting point | Target | At least one coordinate must move by more than |
|---|---:|---:|
| Published 21-circle rectangle | ≥ 2.366 | 0.001220 |
| Published 26-circle square | ≥ 2.637 | 0.002497 |
| Published 32-circle square | ≥ 2.94 | 0.001463 |
| Refined 150-bin signed step function | ≤ 1.46 | 0.037806 |

The coordinates for packing are those of labeled centers. Radii can change
freely and the rectangle can change aspect ratio at perimeter four. For the
step function, divide both height sequences by their own means and keep bin
order and resolution fixed. These two distances use different units.

The demo reuses one set of weights per construction and bisects on the
radius. Only the final strict inequality matters for correctness. The
checks treat stored packing floats as their exact binary values, displacement
parameters as decimal numbers or fractions, and signed witnesses as integers.

## Circle packing

Start at the [published layouts](../circle_packing/verification.ipynb).
For a pair, let $v$ be the difference between candidate centers. Feasibility
requires $r_i+r_j \leq \lVert v\rVert_2$. Search projects the separation
onto the current unit direction $q$, then solves a linear program for all
centers and radii together. The search checks feasibility separately.

To **upper-bound** the score, relax the pair constraint to

$$r_i+r_j \leq q^T v + \max_{u\text{ a corner}}(\lVert u\rVert_2-q^T u).$$

Each coordinate of the difference can vary by twice the box radius.
Convexity guarantees a maximum at a corner of this difference box, even for
an approximate direction. The checker rounds the four square roots upward
using integer square roots with error at most $2^{-96}$.

For any nonnegative weights $w$ on the resulting rows $Az\le b$, the score
$c^Tz$ is at most $w^Tb+\max_{\rm box}(c-A^Tw)^Tz$. Maximizing each
residual separately makes the bound valid even for an imperfect LP solution.
The box uses $0\le r_i\le 1/2$ and $0\le w_{\rm rect}\le 2$. Increasing
the height to $2-w_{\rm rect}$ preserves feasibility. A separate witness
is checked using squared distances, boundaries and displacement limits.

At a displacement of 0.001 each certified gap is below 0.0002. Setting
all directions to zero bounds each pair distance independently. Tests
compare against that looser relaxation using the same feasible score.

## Signed autocorrelation

The [original example](../third_autocorrelation_inequality/initial_program.py)
maximizes the negative of $2n\max|z*z|/(\sum z)^2$, with $*$ denoting
discrete convolution. This is the absolute peak, including negative knots.
The continuous convolution is linear between knots. A common scale cancels.
The signed example's prompt now uses the same factor of two as its evaluator.
The saved sequence gives an upper bound below **1.462188** at 150 bins,
compared with **1.46876207** for the [archived heights](../third_autocorrelation_inequality/verification.ipynb).

For the local lower bound, write $x=nz/\sum z$ and consider a perturbation
$d$ with zero sum and $|d_i|\le\rho$. Normalize any nonzero signed weights
$p$ to unit 1-norm. The absolute peak at $x+d$ is at least

$$p^T(x*x)+g^Td+p^T(d*d),\qquad g_i=2\sum_j p_{i+j}x_j.$$

Subtracting the median of $g$ from every entry leaves the linear term
unchanged. This bounds it below by $-\rho\sum_i|g_i-\mathrm{median}(g)|$.
Counting products at each zero-based index bounds the last term below
by $-\rho^2\sum_k|p_k|\min(k+1,2n-1-k)$. Multiply the result by $2/n$.
The checker evaluates these expressions with fractions.

Refinement minimizes the largest absolute linearized peak in a box and
then evaluates the full quadratic on a grid of step sizes including zero.
It keeps the input if rounding raises the objective. A final LP supplies
the weights. Only the exact check is needed to trust a saved result.

## Reproduce the search experiments

Use the NumPy and SciPy versions from [the requirements](../../src/requirements.txt).
The generator writes to a new directory. Solver versions may produce
different valid witnesses.

```sh
python -m unittest discover -s maths/local_bounds -v
python -m maths.local_bounds.demo --generate new_bounds
python -m maths.local_bounds.packing_benchmark --seeds 20
python -m maths.local_bounds.signed_benchmark
```

* Packing uses 20 shared starts for each of the four sizes 21, 26, 28 and
  32. The original mutation loop runs under a controlled clock with seeded
  random draws. After 12 joint steps, all 80 scores beat 48 mutations.
  The median paired gain was 51.77%. All arms use the same final radius LP.
  HiGHS rejected the old tolerance of 1e-12 and fell back to 1e-7. Using
  1e-10 preserves the comparison and reduces the number of final witnesses
  requiring repair from 41 to 4 out of 240. Repair rounds the rectangle
  height inward or trims radii, then rechecks all constraints exactly.
* For signed autocorrelation, ten updates from ten seeded perturbations
  of the archive gave median values of 1.524047 for the original update,
  1.518940 for the one-sided control and 1.462326 for the two-sided update.
  The latter won all ten comparisons. The perturbed starts add Gaussian
  noise of standard deviation 0.01 and clip to [−1, 1]. Both new methods use
  one additional LP for certificate generation after the updates.

These short experiments compare search operators, with different costs per
update. They measure neither performance over a full run nor savings in
model calls. The certificates concern only the stated neighborhoods.
