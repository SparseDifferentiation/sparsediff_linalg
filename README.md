# sparsediff_linalg

Sparse linear algebra for [SparseDiffEngine](https://github.com/SparseDifferentiation/SparseDiffEngine),
the differentiation engine behind CVXPY's nonlinear (DNLP) extension.

## Build and test

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build            # or ./build/sparsediff_linalg_tests
```

Add `-DSP_TRACK_MEMORY=ON` to configure with the peak-memory counters compiled in.

## Two-matrix sums

`sum_matrices_alloc(A, B)` now returns an owned `matrix *` instead of filling
a caller-preallocated sparse matrix. Release it with `free_matrix`.
A nonempty structural union that completely fills its active rows and columns
returns `MATRIX_PERMUTED_DENSE`; empty and incomplete unions return `MATRIX_SPARSE`.
The global shape and exact structural nonzero count are preserved, including
numerically zero entries.

Use the returned matrix with `sum_matrices_fill_values(A, B, C)` or
`sum_scaled_matrices_fill_values(A, B, C, d1, d2)`, keeping operand structures
and order unchanged. Row scales are indexed by global row. This is a
source-breaking allocator change; update callers together with the library.
Four-way and n-way sums still return sparse results.
