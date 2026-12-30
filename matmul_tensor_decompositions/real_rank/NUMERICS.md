# Rounding errors for one level of 4×4 multiplication

Run [derive.py](derive.py) as described in the [example](README.md).
The benchmark verifies the factors first. Omit the second option to run
only the derived formulas and conventional multiplication.

```sh
python roundoff.py factors.json --baselines /path/to/plinopt/data
```

The comparison uses the six original L, R and P tables from
[PLinOpt](https://github.com/jgdumas/plinopt/tree/main/data), in their
published orientation. To identify the exact inputs across changes to that
directory, compare the normalized SHA-256 values printed by compare.py.

| Formula | Digest |
|---|---|
| sparse | `a32917b4ff25295f9d880d70ce31ed4ba7989aec00671af7d6fb18790bf5a58e` |
| accurate | `b32a2ddc190c12cb46a92b5402e15b2316e1c67e498884b13a48cbd06b9607bc` |

## Results

Median of the maximum absolute entrywise error divided by
$2^{-24} \lVert A\rVert_F \lVert B\rVert_F$ over 10,000 input pairs per column.
Lower is better. These are direct binary32 evaluations with separate
multiplications and additions in index order. The script also reports
the 95th percentile. The table used NumPy 2.3.5.

| Formula | Uniform | Near cancellation | Mixed scale |
|---|---:|---:|---:|
| PLinOpt sparse | 1.7273 | 1.8987 | 1.6693 |
| 444_sparse | 1.1832 | 1.1332 | 1.1870 |
| PLinOpt accurate | 0.7619 | 0.5707 | 0.7509 |
| 444_two | 0.7203 | 0.6582 | 0.7101 |
| 444_growth | 0.8018 | 0.6574 | 0.7687 |
| 444_real | 0.9784 | 0.7004 | 1.0165 |
| Conventional, 64 products | 0.2212 | 0.1287 | 0.1761 |

The sparse formula reduced the median by 31.5%, 40.3% and 28.9% against
PLinOpt sparse. The smaller growth factor of 444_two did not always translate
into smaller errors. It lost to PLinOpt accurate by 15.3% on near cancellation.
Conventional multiplication had the lowest medians. The experiment measures
neither a tuned implementation nor recursive multiplication.

## Controls

* NumPy seed 420169 generates integers in [−2²⁰, 2²⁰). For cancellation,
  columns of A are duplicated in adjacent pairs and the corresponding
  rows of B are negated with integer noise in [−8, 8). For mixed scales each
  entry is right-shifted by a uniform integer from 0 to 16. Every input is
  exactly representable in binary32. Each reference product is exact in
  int64 and representable in binary64.
* On the first 1,000 input pairs per family, 20 permutations of the summation
  order (seed 2003) gave smaller medians for 444_sparse in all 60 comparisons
  against PLinOpt sparse. These controls reuse the original data.
* The cancellation case depends on which inner indices are paired. Permuting
  A's columns and B's rows together preserves the true product. Across all
  24 permutations of the first 1,000 cancellation cases the ratio of medians
  ranged from 0.562 to 1.022 for the two sparse formulas, and from 0.719 to
  1.216 for 444_two versus PLinOpt accurate. Both comparisons can reverse.
