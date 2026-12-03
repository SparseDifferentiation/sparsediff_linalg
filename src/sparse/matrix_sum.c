/*
 * Copyright 2026 Daniel Cederberg and William Zhang
 *
 * This file is part of the SparseDiffEngine project.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "sparsediff_linalg/matrix_sum.h"
#include "internal/csr_kernels.h"
#include "internal/permuted_dense.h"
#include "internal/sparse_matrix.h"
#include "internal/stacked_pd.h"
#include "internal/utils.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include <assert.h>
#include <string.h>

/* out += diag(d) * A for one dense block; map gives the position in out of each
   value of A->X. */
static void sum_add_scaled_pd_block(const permuted_dense *A, const double *d,
                                    const int *map, double *out)
{
    for (int i = 0; i < A->m0; i++)
    {
        double scale = d[A->row_perm[i]];
        for (int j = 0; j < A->n0; j++)
        {
            int pos = i * A->n0 + j;
            out[map[pos]] += scale * A->X[pos];
        }
    }
}

/* out += diag(d) * A for a CSR operand; map gives the position in out of each
   value of A->x. */
static void sum_add_scaled_csr(const CSR_matrix *A, const double *d, const int *map,
                               double *out)
{
    for (int i = 0; i < A->m; i++)
    {
        for (int jj = A->p[i]; jj < A->p[i + 1]; jj++)
        {
            out[map[jj]] += d[i] * A->x[jj];
        }
    }
}

/* out += diag(d) * A (d == NULL: out += A), reading A->x in its own order; map
   gives the position in out of each value. */
static void sum_add_operand(const matrix *A, const double *d, const int *map,
                            double *out)
{
    if (d == NULL)
    {
        accumulator(A->x, A->nnz, map, out);
        return;
    }

    if (A->kind == MATRIX_SPARSE)
    {
        sum_add_scaled_csr(((const sparse_matrix *) A)->csr, d, map, out);
    }
    else if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        sum_add_scaled_pd_block((const permuted_dense *) A, d, map, out);
    }
    else
    {
        assert(A->kind == MATRIX_STACKED_PD);
        const stacked_pd *spd = (const stacked_pd *) A;
        for (int k = 0; k < spd->n_blocks; k++)
        {
            sum_add_scaled_pd_block(spd->blocks[k], d, map, out);
            map += spd->blocks[k]->base.nnz;
        }
    }
}

/* The binary sum binds one map to its output, whatever its kind: [map_A | map_B],
   where map_A[j] is the position in C->x of A's j-th value (A->x order). */
static const int *sum_map(const matrix *C)
{
    const int *map = C->kind == MATRIX_PERMUTED_DENSE
                         ? ((const permuted_dense *) C)->bound_iwork
                         : ((const sparse_matrix *) C)->bound_iwork;
    assert(map != NULL);
    return map;
}

matrix *sum_matrices_alloc(matrix *A, matrix *B)
{
    const CSR_matrix *csrs[2] = {A->to_csr(A), B->to_csr(B)};
    long long total = (long long) A->nnz + B->nnz;
    int capacity = (int) MIN(total, (long long) sat_mul_int(A->m, A->n));
    int *map = (int *) sp_malloc((size_t) (total > 0 ? total : 1) * sizeof(int));
    CSR_matrix *csr = new_CSR_matrix(A->m, A->n, capacity);
    sum_csr_alloc(csrs[0], csrs[1], csr, map);
    CSR_trim(csr);

    /* a stacked_pd's values are block-major: re-index its map from CSR order */
    if (A->kind == MATRIX_STACKED_PD)
    {
        compose_csr_idx_map_for_spd(A, csrs[0], map);
    }
    if (B->kind == MATRIX_STACKED_PD)
    {
        compose_csr_idx_map_for_spd(B, csrs[1], map + A->nnz);
    }

    /* A full rectangle becomes a permuted_dense. Its X is row-major over sorted
       rows and columns, so positions in csr->x are positions in X. */
    matrix *C = permuted_dense_from_csr_alloc(csr);
    if (C != NULL)
    {
        free_CSR_matrix(csr);
        ((permuted_dense *) C)->bound_iwork = map;
    }
    else
    {
        C = new_sparse_matrix(csr);
        ((sparse_matrix *) C)->bound_iwork = map;
    }
    return C;
}

/* C = diag(d1) A + diag(d2) B, or C = A + B if d1 and d2 are NULL */
static void sum_fill(const matrix *A, const matrix *B, matrix *C, const double *d1,
                     const double *d2)
{
    const int *map = sum_map(C);
    memset(C->x, 0, (size_t) C->nnz * sizeof(double));
    sum_add_operand(A, d1, map, C->x);
    sum_add_operand(B, d2, map + A->nnz, C->x);
    matrix_values_changed(C);
}

void sum_matrices_fill_values(matrix *A, matrix *B, matrix *C)
{
    sum_fill(A, B, C, NULL, NULL);
}

void sum_scaled_matrices_fill_values(matrix *A, matrix *B, matrix *C,
                                     const double *d1, const double *d2)
{
    sum_fill(A, B, C, d1, d2);
}

/* Layout of the buffer sum_n_matrices_alloc binds to its output:
     [n | off_0 = 0, off_1, ..., off_n | map_0 | map_1 | ... | map_{n-1}]
   where map_k (length off_{k+1} - off_k = ops[k]->nnz) gives the position in
   C->x of operand k's j-th value. */
static const int *sum_n_bound(const matrix *C)
{
    assert(C->kind == MATRIX_SPARSE);
    const int *b = ((const sparse_matrix *) C)->bound_iwork;
    assert(b != NULL);
    return b;
}

matrix *sum_n_matrices_alloc(matrix *const *ops, int n)
{
    assert(n >= 1);
    const CSR_matrix **csrs =
        (const CSR_matrix **) sp_malloc((size_t) n * sizeof(CSR_matrix *));
    size_t total = 0;
    for (int k = 0; k < n; k++)
    {
        csrs[k] = ops[k]->to_csr(ops[k]);
        total += (size_t) ops[k]->nnz;
    }

    /* header, then one map segment per operand back to back */
    int *bound = (int *) sp_malloc(((size_t) n + 2 + total) * sizeof(int));
    int *off = bound + 1;
    int *map = bound + n + 2;
    bound[0] = n;
    CSR_matrix *csr = sum_n_csr_alloc(csrs, n, map);

    /* The segments index the operands in CSR order. A stacked_pd's own value
       buffer is block-major, so re-index its segment to read op->x directly. */
    off[0] = 0;
    for (int k = 0; k < n; k++)
    {
        if (ops[k]->kind == MATRIX_STACKED_PD)
        {
            compose_csr_idx_map_for_spd(ops[k], csrs[k], map + off[k]);
        }
        off[k + 1] = off[k] + ops[k]->nnz;
    }
    sp_free(csrs);

    sparse_matrix *out = (sparse_matrix *) new_sparse_matrix(csr);
    out->bound_iwork = bound;
    return &out->base;
}

void sum_n_matrices_fill_values(matrix *const *ops, int n, matrix *C)
{
    const int *b = sum_n_bound(C);
    assert(n == b[0]);
    const int *map = b + n + 2;

    memset(C->x, 0, C->nnz * sizeof(double));
    for (int k = 0; k < n; k++)
    {
        accumulator(ops[k]->x, ops[k]->nnz, map, C->x);
        map += ops[k]->nnz;
    }
    matrix_values_changed(C);
}

void sum_n_matrices_fill_zero(matrix *C)
{
    (void) sum_n_bound(C);
    memset(C->x, 0, C->nnz * sizeof(double));
    matrix_values_changed(C);
}

void sum_n_matrices_fill_add(const matrix *op, int k, matrix *C)
{
    const int *b = sum_n_bound(C);
    const int *off = b + 1;
    assert(k >= 0 && k < b[0]);
    assert(op->nnz == off[k + 1] - off[k]);

    accumulator(op->x, op->nnz, b + b[0] + 2 + off[k], C->x);
    matrix_values_changed(C);
}
