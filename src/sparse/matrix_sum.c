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
#include "internal/sparse_matrix.h"
#include "internal/stacked_pd.h"
#include "internal/utils.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include <assert.h>
#include <string.h>

static void sum_pd_bind_map(matrix *A, const CSR_matrix *csr,
                            const permuted_dense *C, int *map);
static void sum_pd_fill_values(const matrix *A, const matrix *B, matrix *C,
                               const double *d1, const double *d2);

matrix *sum_matrices_alloc(matrix *A, matrix *B)
{
    assert(A->m == B->m && A->n == B->n);
    long long total = (long long) A->nnz + B->nnz;
    int capacity = (int) MIN(total, (long long) sat_mul_int(A->m, A->n));
    CSR_matrix *csr = new_CSR_matrix(A->m, A->n, capacity);
    const CSR_matrix *A_csr = A->to_csr(A);
    const CSR_matrix *B_csr = B->to_csr(B);
    sum_csr_alloc(A_csr, B_csr, csr);
    CSR_trim(csr);
    if (csr->nnz == 0) return new_sparse_matrix(csr);

    /* A sorted union is a full rectangle iff every nonempty row has the same
       columns. This avoids another global-column workspace or a density test. */
    int m0 = 0, n0 = 0;
    for (int i = 0; i < csr->m; i++)
    {
        int width = csr->p[i + 1] - csr->p[i];
        if (width == 0) continue;
        if (m0 == 0) n0 = width;
        if (width != n0 ||
            memcmp(csr->i, csr->i + csr->p[i], (size_t) n0 * sizeof(int)) != 0)
        {
            return new_sparse_matrix(csr);
        }
        m0++;
    }

    int *rows = (int *) sp_malloc((size_t) m0 * sizeof(int));
    int r = 0;
    for (int i = 0; i < csr->m; i++)
    {
        if (csr->p[i + 1] != csr->p[i]) rows[r++] = i;
    }
    matrix *out = new_permuted_dense(A->m, A->n, m0, n0, rows, csr->i, NULL);
    sp_free(rows);
    permuted_dense *pd = (permuted_dense *) out;
    pd->bound_iwork = (int *) sp_calloc((size_t) total, sizeof(int));
    sum_pd_bind_map(A, A_csr, pd, pd->bound_iwork);
    sum_pd_bind_map(B, B_csr, pd, pd->bound_iwork + A->nnz);
    free_CSR_matrix(csr);
    return out;
}

void sum_matrices_fill_values(matrix *A, matrix *B, matrix *C)
{
    if (C->kind == MATRIX_PERMUTED_DENSE)
    {
        sum_pd_fill_values(A, B, C, NULL, NULL);
    }
    else
    {
        assert(C->kind == MATRIX_SPARSE);
        sum_csr_fill_values(A->to_csr(A), B->to_csr(B), C->to_csr(C));
    }
    matrix_values_changed(C);
}

void sum_scaled_matrices_fill_values(matrix *A, matrix *B, matrix *C,
                                     const double *d1, const double *d2)
{
    if (C->kind == MATRIX_PERMUTED_DENSE)
    {
        sum_pd_fill_values(A, B, C, d1, d2);
    }
    else
    {
        assert(C->kind == MATRIX_SPARSE);
        sum_scaled_csr_matrices_fill_values(A->to_csr(A), B->to_csr(B), C->to_csr(C),
                                            d1, d2);
    }
    matrix_values_changed(C);
}

matrix *sum_4_matrices_alloc(matrix *A, matrix *B, matrix *D, matrix *E)
{
    matrix *ops[4] = {A, B, D, E};
    int *maps[4];
    CSR_matrix *csr = sum_4_csr_alloc(A->to_csr(A), B->to_csr(B), D->to_csr(D),
                                      E->to_csr(E), maps);

    /* The maps index the operands in CSR order. A stacked_pd's own value buffer
       is block-major, so re-index its map to read op->x directly at fill time. */
    size_t total = 0;
    for (int k = 0; k < 4; k++)
    {
        if (ops[k]->kind == MATRIX_STACKED_PD)
        {
            compose_csr_idx_map_for_spd(ops[k], ops[k]->to_csr(ops[k]), maps[k]);
        }
        total += (size_t) ops[k]->nnz;
    }

    /* bind the four maps back to back inside the output; the fill splits them
       by operand nnz */
    int *all = (int *) sp_malloc((total > 0 ? total : 1) * sizeof(int));
    size_t off = 0;
    for (int k = 0; k < 4; k++)
    {
        memcpy(all + off, maps[k], (size_t) ops[k]->nnz * sizeof(int));
        off += (size_t) ops[k]->nnz;
        sp_free(maps[k]);
    }

    sparse_matrix *out = (sparse_matrix *) new_sparse_matrix(csr);
    out->bound_iwork = all;
    return &out->base;
}

void sum_4_matrices_fill_values(const matrix *A, const matrix *B, const matrix *D,
                                const matrix *E, matrix *C)
{
    assert(C->kind == MATRIX_SPARSE);
    const int *map = ((sparse_matrix *) C)->bound_iwork;
    assert(map != NULL);

    memset(C->x, 0, C->nnz * sizeof(double));
    accumulator(A->x, A->nnz, map, C->x);
    map += A->nnz;
    accumulator(B->x, B->nnz, map, C->x);
    map += B->nnz;
    accumulator(D->x, D->nnz, map, C->x);
    map += D->nnz;
    accumulator(E->x, E->nnz, map, C->x);
    matrix_values_changed(C);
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

static void sum_pd_bind_map(matrix *A, const CSR_matrix *csr,
                            const permuted_dense *C, int *map)
{
    for (int i = 0; i < csr->m; i++)
    {
        for (int j = csr->p[i]; j < csr->p[i + 1]; j++)
        {
            map[j] = C->row_inv[i] * C->n0 + C->col_inv[csr->i[j]];
        }
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        compose_csr_idx_map_for_spd(A, csr, map);
    }
}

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
        const CSR_matrix *csr = ((const sparse_matrix *) A)->csr;
        for (int i = 0; i < A->m; i++)
        {
            for (int j = csr->p[i]; j < csr->p[i + 1]; j++)
            {
                out[map[j]] += d[i] * A->x[j];
            }
        }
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

static void sum_pd_fill_values(const matrix *A, const matrix *B, matrix *C,
                               const double *d1, const double *d2)
{
    const int *map = ((const permuted_dense *) C)->bound_iwork;
    assert(map != NULL);
    memset(C->x, 0, (size_t) C->nnz * sizeof(double));
    sum_add_operand(A, d1, map, C->x);
    sum_add_operand(B, d2, map + A->nnz, C->x);
}
