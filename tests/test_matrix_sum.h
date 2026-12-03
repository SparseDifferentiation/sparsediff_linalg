#ifndef TEST_MATRIX_SUM_H
#define TEST_MATRIX_SUM_H

#include "internal/csr_kernels.h"
#include "legacy/old_CSR_sum.h"
#include "minunit.h"
#include "sparsediff_linalg/matrix_sum.h"
#include "test_helpers.h"
#include <stdint.h>
#include <string.h>

/* Binary sums of 4 x 5 operands. The dense results fill the rectangle
   rows {1, 3} x cols {0, 2, 4}. */

/* Sparse matrix with the given entries (sorted row-major) and values 1, 2, ... */
static matrix *ms_sparse(int nnz, const int *rows, const int *cols)
{
    CSR_matrix *csr = new_CSR_matrix(4, 5, nnz);
    memset(csr->p, 0, 5 * sizeof(int));
    for (int j = 0; j < nnz; j++)
    {
        csr->p[rows[j] + 1]++;
        csr->i[j] = cols[j];
        csr->x[j] = j + 1.0;
    }
    for (int i = 0; i < 4; i++)
    {
        csr->p[i + 1] += csr->p[i];
    }
    csr->nnz = nnz;
    return new_sparse_matrix(csr);
}

/* Dense block on rows x cols with values 10, 11, ... */
static matrix *ms_pd(int m0, int n0, const int *rows, const int *cols)
{
    matrix *out = new_permuted_dense(4, 5, m0, n0, rows, cols, NULL);
    for (int j = 0; j < out->nnz; j++)
    {
        out->x[j] = 10.0 + j;
    }
    return out;
}

/* Row 3 on cols {0, 2}, then row 1 on cols {0, 2, 4}: the blocks are not in row
   order, so the values are not in CSR order. */
static matrix *ms_stacked(void)
{
    const int r3[1] = {3}, r1[1] = {1}, c02[2] = {0, 2}, c024[3] = {0, 2, 4};
    permuted_dense *blocks[2] = {(permuted_dense *) ms_pd(1, 2, r3, c02),
                                 (permuted_dense *) ms_pd(1, 3, r1, c024)};
    matrix *out = new_stacked_pd(4, 5, 2, blocks, NULL, NULL);
    for (int j = 0; j < out->nnz; j++)
    {
        out->x[j] = 20.0 + j;
    }
    matrix_values_changed(out);
    return out;
}

/* Check C = A + B against CSR merge kernels (the pattern from the legacy
   sum_csr_matrices): result kind, exact pattern, values, and a row-scaled refill
   after A's values change. */
static const char *ms_check(matrix *A, matrix *B, matrix_kind kind)
{
    const double d1[4] = {2.0, -1.0, 0.5, 3.0}, d2[4] = {-3.0, 4.0, 1.0, 0.25};

    matrix *C = sum_matrices_alloc(A, B);
    CSR_matrix *R = new_CSR_matrix(4, 5, A->nnz + B->nnz);
    sum_csr_matrices(A->to_csr(A), B->to_csr(B), R);
    mu_assert("sum kind", C->kind == kind);
    mu_assert("sum shape", C->m == 4 && C->n == 5);
    mu_assert("sum pattern and nnz", cmp_sparsity(C, R->p, R->i, 4, R->nnz));

    uint64_t version = C->values_version;
    sum_matrices_fill_values(A, B, C);
    sum_csr_fill_values(A->to_csr(A), B->to_csr(B), R);
    mu_assert("sum bumps version", C->values_version == version + 1);
    mu_assert("sum values", cmp_double_array(C->to_csr(C)->x, R->x, R->nnz));

    for (int j = 0; j < A->nnz; j++)
    {
        A->x[j] *= -2.0;
    }
    matrix_values_changed(A);
    sum_scaled_matrices_fill_values(A, B, C, d1, d2);
    sum_scaled_csr_matrices_fill_values(A->to_csr(A), B->to_csr(B), R, d1, d2);
    mu_assert("scaled sum bumps version", C->values_version == version + 2);
    mu_assert("scaled sum values", cmp_double_array(C->to_csr(C)->x, R->x, R->nnz));

    free_CSR_matrix(R);
    free_matrix(C);
    return NULL;
}

static const char *ms_check_and_free(matrix *A, matrix *B, matrix_kind kind)
{
    const char *error = ms_check(A, B, kind);
    if (B != A)
    {
        free_matrix(B);
    }
    free_matrix(A);
    return error;
}

/* Unions that fill the whole rectangle come back as one permuted_dense. */
const char *test_sum_matrices_dense_result(void)
{
    const int rect_rows[2] = {1, 3}, rect_cols[3] = {0, 2, 4};
    const char *error;

    /* a dense block plus sparse entries inside it */
    const int in_r[2] = {1, 3}, in_c[2] = {2, 0};
    error = ms_check_and_free(ms_pd(2, 3, rect_rows, rect_cols),
                              ms_sparse(2, in_r, in_c), MATRIX_PERMUTED_DENSE);
    if (error)
    {
        return error;
    }

    /* a stacked_pd plus the one entry it is missing */
    const int miss_r[1] = {3}, miss_c[1] = {4};
    error = ms_check_and_free(ms_stacked(), ms_sparse(1, miss_r, miss_c),
                              MATRIX_PERMUTED_DENSE);
    if (error)
    {
        return error;
    }

    /* two sparse matrices that only cover the rectangle together */
    const int a_r[3] = {1, 1, 3}, a_c[3] = {0, 4, 2};
    const int b_r[3] = {1, 3, 3}, b_c[3] = {2, 0, 4};
    error = ms_check_and_free(ms_sparse(3, a_r, a_c), ms_sparse(3, b_r, b_c),
                              MATRIX_PERMUTED_DENSE);
    if (error)
    {
        return error;
    }

    /* an operand summed with itself */
    matrix *A = ms_pd(2, 3, rect_rows, rect_cols);
    return ms_check_and_free(A, A, MATRIX_PERMUTED_DENSE);
}

/* Every other union stays sparse, with no entry added to complete a block. */
const char *test_sum_matrices_sparse_result(void)
{
    const char *error;

    /* one entry of the rectangle is missing */
    const int a_r[3] = {1, 1, 3}, a_c[3] = {0, 4, 2};
    const int b_r[2] = {1, 3}, b_c[2] = {2, 0};
    error = ms_check_and_free(ms_sparse(3, a_r, a_c), ms_sparse(2, b_r, b_c),
                              MATRIX_SPARSE);
    if (error)
    {
        return error;
    }

    /* a stacked_pd plus a dense block outside its rows and columns */
    const int out_r[1] = {0}, out_c[1] = {1};
    error =
        ms_check_and_free(ms_stacked(), ms_pd(1, 1, out_r, out_c), MATRIX_SPARSE);
    if (error)
    {
        return error;
    }

    /* two dense blocks on different rows and columns */
    const int r1[1] = {1}, r3[1] = {3}, c02[2] = {0, 2}, c24[2] = {2, 4};
    error =
        ms_check_and_free(ms_pd(1, 2, r1, c02), ms_pd(1, 2, r3, c24), MATRIX_SPARSE);
    if (error)
    {
        return error;
    }

    /* an empty sum is not a block */
    return ms_check_and_free(ms_sparse(0, NULL, NULL), ms_sparse(0, NULL, NULL),
                             MATRIX_SPARSE);
}

#endif /* TEST_MATRIX_SUM_H */
