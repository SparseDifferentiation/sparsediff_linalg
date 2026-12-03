#ifndef TEST_MATRIX_SUM_H
#define TEST_MATRIX_SUM_H

#include "internal/stacked_pd.h"
#include "minunit.h"
#include "sparsediff_linalg/matmul.h"
#include "sparsediff_linalg/matrix_sum.h"
#include "test_helpers.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

/* One mask per active row; bits 1, 2, 4 select global columns 0, 2, 6. */
#define SUM_PATTERN(row1, row3, row5) ((row1) | ((row3) << 3) | ((row5) << 6))

/* A 3x3 pattern embedded in noncontiguous global rows/columns. SPD blocks are
   deliberately not in global row order. */
static matrix *binary_sum_fixture(matrix_kind kind, unsigned pattern)
{
    const int rows[3] = {1, 3, 5}, cols[3] = {0, 2, 6};
    matrix *out;
    if (kind == MATRIX_SPARSE)
    {
        CSR_matrix *csr = new_CSR_matrix(6, 7, 9);
        int nnz = 0;
        for (int i = 0; i < 6; i++)
        {
            csr->p[i] = nnz;
            if (i % 2 == 0) continue;
            for (int j = 0; j < 3; j++)
                if (pattern & (1u << (3 * (i / 2) + j))) csr->i[nnz++] = cols[j];
        }
        csr->p[6] = csr->nnz = nnz;
        out = new_sparse_matrix(csr);
    }
    else if (kind == MATRIX_PERMUTED_DENSE)
    {
        int row_perm[3], col_perm[3], nrows = 0, ncols = 0;
        for (int i = 0; i < 3; i++)
            if (pattern & (7u << (3 * i))) row_perm[nrows++] = rows[i];
        for (int j = 0; j < 3; j++)
        {
            for (int i = 0; i < 3; i++)
                if (pattern & (1u << (3 * i + j)))
                {
                    col_perm[ncols++] = cols[j];
                    break;
                }
        }
        out = new_permuted_dense(6, 7, nrows, ncols, row_perm, col_perm, NULL);
    }
    else
    {
        permuted_dense *blocks[3];
        int count = 0;
        for (int k = 0; k < 3; k++)
        {
            int i = (k + 1) % 3, col_perm[3], ncols = 0;
            for (int j = 0; j < 3; j++)
                if (pattern & (1u << (3 * i + j))) col_perm[ncols++] = cols[j];
            if (ncols)
                blocks[count++] = (permuted_dense *) new_permuted_dense(
                    6, 7, 1, ncols, rows + i, col_perm, NULL);
        }
        out = new_stacked_pd(6, 7, count, blocks, NULL, NULL);
    }
    for (int j = 0; j < out->nnz; j++) out->x[j] = j - 2.5;
    matrix_values_changed(out);
    return out;
}

static void binary_sum_dense(matrix *A, double *out)
{
    memset(out, 0, 42 * sizeof(double));
    CSR_matrix *csr = A->to_csr(A);
    for (int i = 0; i < 6; i++)
        for (int j = csr->p[i]; j < csr->p[i + 1]; j++)
            out[7 * i + csr->i[j]] = csr->x[j];
}

static const char *multi_sum_check(matrix *const *ops, int n, int four_way,
                                   unsigned pattern, matrix_kind kind)
{
    double values[5][42], ref[42], got[42];
    for (int k = 0; k < n; k++) binary_sum_dense(ops[k], values[k]);
#ifdef SP_TRACK_MEMORY
    size_t before_alloc, after_free;
    sp_memory_stats(&before_alloc, NULL);
#endif
    matrix *C = four_way ? sum_4_matrices_alloc(ops[0], ops[1], ops[2], ops[3])
                         : sum_n_matrices_alloc(ops, n);
    mu_assert("multi sum kind and shape", C->kind == kind && C->m == 6 && C->n == 7);
    CSR_matrix *csr = C->to_csr(C);
    const int cols[3] = {0, 2, 6};
    int nnz = 0;
    for (int i = 0; i < 6; i++)
    {
        mu_assert("multi sum row pattern", csr->p[i] == nnz);
        if (i % 2 == 0) continue;
        for (int j = 0; j < 3; j++)
            if (pattern & (1u << (3 * (i / 2) + j)))
            {
                mu_assert("multi sum column pattern",
                          nnz < C->nnz && csr->i[nnz] == cols[j]);
                nnz++;
            }
    }
    mu_assert("multi sum exact nnz", C->nnz == nnz && csr->p[6] == nnz);
    uint64_t seen =
        ops[0]->kind == MATRIX_STACKED_PD ? ((stacked_pd *) ops[0])->csr_seen : 0;
    for (int round = 0; round < 2; round++)
    {
        if (round)
        {
            for (int k = 0; k < n; k++)
            {
                int duplicate = 0;
                for (int j = 0; j < k; j++) duplicate |= ops[j] == ops[k];
                if (!duplicate)
                {
                    for (int j = 0; j < ops[k]->nnz; j++) ops[k]->x[j] *= -2;
                    matrix_values_changed(ops[k]);
                }
                for (int j = 0; j < 42; j++) values[k][j] *= -2;
            }
        }
        uint64_t version = C->values_version;
#ifdef SP_TRACK_MEMORY
        size_t live, peak, after;
        sp_memory_stats(&live, NULL);
        sp_memory_reset_peak();
#endif
        if (four_way)
            sum_4_matrices_fill_values(ops[0], ops[1], ops[2], ops[3], C);
        else
            sum_n_matrices_fill_values(ops, n, C);
#ifdef SP_TRACK_MEMORY
        sp_memory_stats(&after, &peak);
        mu_assert("multi fill allocates", after == live && peak == live);
#endif
        mu_assert("multi fill bumps once", C->values_version == version + 1);
        if (ops[0]->kind == MATRIX_STACKED_PD)
            mu_assert("multi fill must not refresh stacked CSR",
                      ((stacked_pd *) ops[0])->csr_seen == seen);
        memset(ref, 0, sizeof(ref));
        for (int k = 0; k < n; k++)
            for (int j = 0; j < 42; j++) ref[j] += values[k][j];
        binary_sum_dense(C, got);
        mu_assert("multi sum native refill", cmp_double_array(got, ref, 42));
    }
    if (!four_way)
    {
        uint64_t version = C->values_version;
#ifdef SP_TRACK_MEMORY
        size_t live, peak, after;
        sp_memory_stats(&live, NULL);
        sp_memory_reset_peak();
#endif
        sum_n_matrices_fill_zero(C);
        memset(ref, 0, sizeof(ref));
        for (int k = 0; k < n; k++)
        {
            sum_n_matrices_fill_add(ops[k], k, C);
            for (int j = 0; j < 42; j++)
                ref[j] += values[k][j] * (k > 0 && ops[k] == ops[0] ? 3 : 1);
            /* A later evaluation overwrites an already-consumed operand. */
            if (k == 0)
            {
                for (int j = 0; j < ops[0]->nnz; j++) ops[0]->x[j] *= 3;
                matrix_values_changed(ops[0]);
            }
        }
#ifdef SP_TRACK_MEMORY
        sp_memory_stats(&after, &peak);
        mu_assert("incremental multi fill allocates", after == live && peak == live);
#endif
        mu_assert("incremental multi fill versions",
                  C->values_version == version + (uint64_t) n + 1);
        binary_sum_dense(C, got);
        mu_assert("incremental multi fill consumes immediately",
                  cmp_double_array(got, ref, 42));
    }
    for (int k = 0; k < n; k++)
    {
        memset(ops[k]->x, 0, (size_t) ops[k]->nnz * sizeof(double));
        matrix_values_changed(ops[k]);
    }
    if (four_way)
        sum_4_matrices_fill_values(ops[0], ops[1], ops[2], ops[3], C);
    else
        sum_n_matrices_fill_values(ops, n, C);
    for (int j = 0; j < C->nnz; j++)
        mu_assert("multi sum numerical zeros", C->x[j] == 0.0);
    mu_assert("multi zeros keep structure", C->nnz == nnz && C->kind == kind);
    free_matrix(C);
#ifdef SP_TRACK_MEMORY
    sp_memory_stats(&after_free, NULL);
    mu_assert("multi sum workspace leak", after_free == before_alloc);
#endif
    return NULL;
}

const char *test_multi_sum_patterns_and_refills(void)
{
    const unsigned patterns[4][4] = {
        {171, 292, 16, 64}, {171, 292, 16, 0}, {257, 16, 0, 0}, {0, 0, 0, 0}};
    const matrix_kind kinds[4] = {MATRIX_STACKED_PD, MATRIX_PERMUTED_DENSE,
                                  MATRIX_SPARSE, MATRIX_SPARSE};
    for (int mode = 0; mode < 3; mode++)
        for (int p = 0; p < 4; p++)
        {
            matrix *ops[5];
            unsigned pattern = 0;
            for (int k = 0; k < 4; k++)
            {
                ops[k] = binary_sum_fixture(p == 3 ? MATRIX_SPARSE : kinds[k],
                                            patterns[p][k]);
                pattern |= patterns[p][k];
            }
            ops[4] = ops[0];
            const char *error =
                multi_sum_check(ops, mode == 2 ? 5 : 4, mode == 0, pattern,
                                p == 0 ? MATRIX_PERMUTED_DENSE : MATRIX_SPARSE);
            for (int k = 0; k < 4; k++) free_matrix(ops[k]);
            if (error) return error;
        }
    matrix *A = binary_sum_fixture(MATRIX_SPARSE, 511);
    const char *error = multi_sum_check(&A, 1, 0, 511, MATRIX_PERMUTED_DENSE);
    free_matrix(A);
    return error;
}

static const char *binary_sum_check_pattern(matrix *C, unsigned pattern,
                                            matrix_kind kind)
{
    mu_assert("binary sum kind", C->kind == kind);
    mu_assert("binary sum global shape", C->m == 6 && C->n == 7);
    CSR_matrix *csr = C->to_csr(C);
    int nnz = 0;
    const int cols[3] = {0, 2, 6};
    for (int i = 0; i < 6; i++)
    {
        mu_assert("binary sum row pattern", csr->p[i] == nnz);
        if (i % 2 == 0) continue;
        for (int j = 0; j < 3; j++)
            if (pattern & (1u << (3 * (i / 2) + j)))
            {
                mu_assert("binary sum column pattern",
                          nnz < C->nnz && csr->i[nnz] == cols[j]);
                nnz++;
            }
    }
    mu_assert("binary sum exact nnz", C->nnz == nnz && csr->p[6] == nnz);
    return NULL;
}

static const char *binary_sum_check_fill(matrix *A, matrix *B, matrix *C, matrix *T,
                                         const double *d1, const double *d2)
{
    double a[42], b[42], got[42], ref[42];
    binary_sum_dense(A, a);
    binary_sum_dense(B, b);
    uint64_t version = C->values_version;
#ifdef SP_TRACK_MEMORY
    size_t live, peak, after;
    sp_memory_stats(&live, NULL);
    sp_memory_reset_peak();
#endif
    if (d1 != NULL)
        sum_scaled_matrices_fill_values(A, B, C, d1, d2);
    else
        sum_matrices_fill_values(A, B, C);
#ifdef SP_TRACK_MEMORY
    sp_memory_stats(&after, &peak);
    mu_assert("binary fill allocates", after == live && peak == live);
#endif
    mu_assert("binary fill bumps once", C->values_version == version + 1);
    binary_sum_dense(C, got);
    for (int j = 0; j < 42; j++)
        ref[j] = d1 != NULL ? d1[j / 7] * a[j] + d2[j / 7] * b[j] : a[j] + b[j];
    mu_assert("binary sum values", cmp_double_array(got, ref, 42));
    transpose_matrices_fill_values(C, T);
    CSR_matrix *tc = T->to_csr(T);
    for (int i = 0; i < 7; i++)
        for (int j = tc->p[i]; j < tc->p[i + 1]; j++)
            mu_assert("binary transpose refill",
                      fabs(tc->x[j] - ref[7 * tc->i[j] + i]) < 1e-12);
    return NULL;
}

static const char *binary_sum_check(matrix *A, matrix *B, unsigned pattern,
                                    matrix_kind kind)
{
    double d1[6] = {7, -2, 9, 0, 3, 0.5};
    double d2[6] = {-5, 0.25, 4, 3, 8, -1};
    /* Warm operand views before checking ownership of the sum and transpose. */
    A->to_csr(A);
    B->to_csr(B);
#ifdef SP_TRACK_MEMORY
    size_t before_alloc, after_free;
    sp_memory_stats(&before_alloc, NULL);
#endif
    matrix *C = sum_matrices_alloc(A, B);
    const char *error = binary_sum_check_pattern(C, pattern, kind);
    if (error) return error;
    matrix *T = transpose_matrices_alloc(C);
    for (int refill = 0; refill < 2; refill++)
    {
        if (refill)
        {
            for (int j = 0; j < B->nnz; j++) B->x[j] = 2.0 - B->x[j];
            matrix_values_changed(B);
        }
        error = binary_sum_check_fill(A, B, C, T, NULL, NULL);
        if (error) return error;
        error = binary_sum_check_fill(A, B, C, T, d1, d2);
        if (error) return error;
    }
    if (A == B)
    {
        for (int i = 0; i < 6; i++) d2[i] = -d1[i];
        sum_scaled_matrices_fill_values(A, B, C, d1, d2);
        for (int j = 0; j < C->nnz; j++) mu_assert("cancellation", C->x[j] == 0.0);
    }
    /* Row weights must not shrink a structurally dense result. */
    memset(d1, 0, sizeof(d1));
    memset(d2, 0, sizeof(d2));
    sum_scaled_matrices_fill_values(A, B, C, d1, d2);
    for (int j = 0; j < C->nnz; j++) mu_assert("zero scaled sum", C->x[j] == 0.0);
    error = binary_sum_check_pattern(C, pattern, kind);
    if (error) return error;
    free_matrix(T);
    free_matrix(C);
#ifdef SP_TRACK_MEMORY
    sp_memory_stats(&after_free, NULL);
    mu_assert("binary sum workspace leak", after_free == before_alloc);
#endif
    return NULL;
}

const char *test_binary_sum_patterns(void)
{
    const struct
    {
        const char *name;
        matrix_kind kind_a, kind_b;
        unsigned pattern_a, pattern_b;
        matrix_kind result;
    } cases[] = {
        {"dense plus empty", MATRIX_PERMUTED_DENSE, MATRIX_SPARSE,
         SUM_PATTERN(7, 7, 7), 0, MATRIX_PERMUTED_DENSE},
        {"contained sparse", MATRIX_SPARSE, MATRIX_PERMUTED_DENSE,
         SUM_PATTERN(1, 2, 4), SUM_PATTERN(7, 7, 7), MATRIX_PERMUTED_DENSE},
        {"adjacent columns", MATRIX_PERMUTED_DENSE, MATRIX_PERMUTED_DENSE,
         SUM_PATTERN(3, 3, 3), SUM_PATTERN(4, 4, 4), MATRIX_PERMUTED_DENSE},
        {"complementary sparse", MATRIX_SPARSE, MATRIX_SPARSE, SUM_PATTERN(1, 2, 4),
         SUM_PATTERN(6, 5, 3), MATRIX_PERMUTED_DENSE},
        {"complementary stacked", MATRIX_STACKED_PD, MATRIX_STACKED_PD,
         SUM_PATTERN(3, 5, 2), SUM_PATTERN(4, 2, 5), MATRIX_PERMUTED_DENSE},
        {"contained stacked", MATRIX_STACKED_PD, MATRIX_PERMUTED_DENSE,
         SUM_PATTERN(3, 5, 2), SUM_PATTERN(7, 7, 7), MATRIX_PERMUTED_DENSE},
        {"stacked plus sparse", MATRIX_STACKED_PD, MATRIX_SPARSE,
         SUM_PATTERN(3, 5, 2), SUM_PATTERN(4, 2, 5), MATRIX_PERMUTED_DENSE},
        {"missing one entry", MATRIX_SPARSE, MATRIX_SPARSE, SUM_PATTERN(1, 2, 4),
         SUM_PATTERN(4, 5, 3), MATRIX_SPARSE},
        {"disjoint blocks", MATRIX_PERMUTED_DENSE, MATRIX_PERMUTED_DENSE,
         SUM_PATTERN(3, 0, 0), SUM_PATTERN(0, 0, 6), MATRIX_SPARSE},
        {"both empty", MATRIX_SPARSE, MATRIX_SPARSE, 0, 0, MATRIX_SPARSE},
        {"single active row", MATRIX_PERMUTED_DENSE, MATRIX_SPARSE,
         SUM_PATTERN(7, 0, 0), 0, MATRIX_PERMUTED_DENSE},
        {"single active column", MATRIX_PERMUTED_DENSE, MATRIX_SPARSE,
         SUM_PATTERN(1, 1, 1), 0, MATRIX_PERMUTED_DENSE},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        matrix *A = binary_sum_fixture(cases[i].kind_a, cases[i].pattern_a);
        matrix *B = binary_sum_fixture(cases[i].kind_b, cases[i].pattern_b);
        const char *error = binary_sum_check(
            A, B, cases[i].pattern_a | cases[i].pattern_b, cases[i].result);
        free_matrix(B);
        free_matrix(A);
        if (error)
        {
            fprintf(stderr, "%s: %s\n", cases[i].name, error);
            return error;
        }
    }
    unsigned full = SUM_PATTERN(7, 7, 7);
    matrix *A = binary_sum_fixture(MATRIX_PERMUTED_DENSE, full);
    const char *error = binary_sum_check(A, A, full, MATRIX_PERMUTED_DENSE);
    free_matrix(A);
    return error;
}

const char *test_binary_sum_native_refill_and_product(void)
{
    matrix *A = binary_sum_fixture(MATRIX_STACKED_PD, SUM_PATTERN(3, 5, 2));
    matrix *B = binary_sum_fixture(MATRIX_SPARSE, SUM_PATTERN(4, 2, 5));
    matrix *C = sum_matrices_alloc(A, B);
    matrix *H = ATA_matrices_alloc(C);
    mu_assert("sum product remains dense", H->kind == MATRIX_PERMUTED_DENSE);
    double a[42], b[42], c[42], d[6] = {1, -2, 3, 0.5, 0, 4};
    binary_sum_dense(A, a);
    binary_sum_dense(B, b);
    uint64_t seen = ((stacked_pd *) A)->csr_seen;
    for (int round = 0; round < 2; round++)
    {
        for (int j = 0; j < A->nnz; j++) A->x[j] *= -2;
        matrix_values_changed(A);
        for (int j = 0; j < 42; j++) a[j] *= -2;
        sum_scaled_matrices_fill_values(A, B, C, d, d);
        mu_assert("dense fill must not refresh stacked CSR",
                  ((stacked_pd *) A)->csr_seen == seen);
        binary_sum_dense(C, c);
        for (int j = 0; j < 42; j++)
            mu_assert("native stacked refill",
                      fabs(c[j] - d[j / 7] * (a[j] + b[j])) < 1e-12);
        ATDA_matrices_fill_values(C, d, H);
        CSR_matrix *hc = H->to_csr(H);
        for (int i = 0; i < 7; i++)
            for (int j = hc->p[i]; j < hc->p[i + 1]; j++)
            {
                double ref = 0;
                for (int row = 0; row < 6; row++)
                    ref += c[7 * row + i] * d[row] * c[7 * row + hc->i[j]];
                mu_assert("dense sum product refill", fabs(hc->x[j] - ref) < 1e-9);
            }
    }
    free_matrix(H);
    free_matrix(C);
    free_matrix(B);
    free_matrix(A);
    return NULL;
}

const char *test_binary_sum_empty_and_large_shapes(void)
{
    const struct
    {
        int m, n, nnz;
    } shapes[] = {{0, 7, 0}, {6, 0, 0}, {50000, 50000, 2}};
    for (int k = 0; k < 3; k++)
    {
        int m = shapes[k].m, n = shapes[k].n, nnz = shapes[k].nnz;
        CSR_matrix *csr = new_CSR_matrix(m, n, nnz);
        memset(csr->p, 0, ((size_t) m + 1) * sizeof(int));
        if (nnz)
        {
            for (int i = 1; i < m; i++) csr->p[i] = 1;
            csr->p[m] = 2;
            csr->i[0] = 0;
            csr->i[1] = n - 1;
            csr->x[0] = 2;
            csr->x[1] = -3;
        }
        matrix *A = new_sparse_matrix(csr);
        matrix *C = sum_matrices_alloc(A, A);
        sum_matrices_fill_values(A, A, C);
        mu_assert("empty/large sparse shape", C->m == m && C->n == n &&
                                                  C->nnz == nnz &&
                                                  C->kind == MATRIX_SPARSE);
        for (int j = 0; j < nnz; j++)
            mu_assert("large sum values", C->x[j] == 2 * A->x[j]);
        free_matrix(C);
        free_matrix(A);
    }
    return NULL;
}

#undef SUM_PATTERN

#endif
