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
 */
#include "sparsediff_linalg/matmul.h"

#include "internal/CSC_matrix.h"
#include "internal/CSR_matrix.h"
#include "internal/csr_kernels.h"
#include "internal/gustavson.h"
#include "internal/permuted_dense.h"
#include "internal/permuted_dense_linalg.h"
#include "internal/sparse_matrix.h"
#include "internal/sparse_matrix_cache.h"
#include "internal/stacked_pd.h"
#include "internal/stacked_pd_linalg.h"
#include "sparsediff_linalg/CSC_matrix.h"
#include "sparsediff_linalg/CSR_matrix.h"
#include "sparsediff_linalg/matrix.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include <assert.h>

/* Forward declarations of the fixed-B dispatchers used internally by
   BTA_matrices_alloc / BTA_matrices_fill_values / BTDA_matrices_fill_values. */
static matrix *BTA_pd_matrices_alloc(const permuted_dense *B, matrix *A);
static void BTA_pd_matrices_fill_values(const permuted_dense *B, const matrix *A,
                                        permuted_dense *C);
static void BTDA_pd_matrices_fill_values(const permuted_dense *B, const double *d,
                                         const matrix *A, permuted_dense *C);
static matrix *BTA_spd_matrices_alloc(const stacked_pd *B, matrix *A);
static void BTA_spd_matrices_fill_values(const stacked_pd *B, const matrix *A,
                                         stacked_pd *C);
static void BTDA_spd_matrices_fill_values(const stacked_pd *B, const double *d,
                                          const matrix *A, stacked_pd *C);
static matrix *BTA_sparse_matrices_alloc(const sparse_matrix *B, matrix *A);
static void BTA_sparse_matrices_fill_values(const sparse_matrix *B, const matrix *A,
                                            matrix *C);
static void BTDA_sparse_matrices_fill_values(const sparse_matrix *B, const double *d,
                                             const matrix *A, matrix *C);

matrix *BTA_matrices_alloc(matrix *A, matrix *B)
{
    if (B->kind == MATRIX_PERMUTED_DENSE)
    {
        return BTA_pd_matrices_alloc((const permuted_dense *) B, A);
    }
    if (B->kind == MATRIX_STACKED_PD)
    {
        return BTA_spd_matrices_alloc((const stacked_pd *) B, A);
    }
    /* B is sparse_matrix */
    return BTA_sparse_matrices_alloc((const sparse_matrix *) B, A);
}

/* The output kind the BTA and BA allocs produce for (B, A): B PD -> PD,
   B spd -> spd, B sparse -> A's kind. Used by the fills' kind asserts. */
#ifndef NDEBUG
static matrix_kind BTA_output_kind(const matrix *A, const matrix *B)
{
    if (B->kind == MATRIX_PERMUTED_DENSE) return MATRIX_PERMUTED_DENSE;
    if (B->kind == MATRIX_STACKED_PD) return MATRIX_STACKED_PD;
    return A->kind;
}
#endif

void BTDA_matrices_fill_values(matrix *A, const double *d, matrix *B, matrix *C)
{
    assert(C->kind == BTA_output_kind(A, B));
    if (B->kind == MATRIX_PERMUTED_DENSE)
    {
        BTDA_pd_matrices_fill_values((const permuted_dense *) B, d, A,
                                     (permuted_dense *) C);
    }
    else if (B->kind == MATRIX_STACKED_PD)
    {
        BTDA_spd_matrices_fill_values((const stacked_pd *) B, d, A,
                                      (stacked_pd *) C);
    }
    else
    {
        /* B is sparse_matrix */
        BTDA_sparse_matrices_fill_values((const sparse_matrix *) B, d, A, C);
    }
    matrix_values_changed(C);
}

void BTA_matrices_fill_values(matrix *A, matrix *B, matrix *C)
{
    assert(C->kind == BTA_output_kind(A, B));
    if (B->kind == MATRIX_PERMUTED_DENSE)
    {
        BTA_pd_matrices_fill_values((const permuted_dense *) B, A,
                                    (permuted_dense *) C);
    }
    else if (B->kind == MATRIX_STACKED_PD)
    {
        BTA_spd_matrices_fill_values((const stacked_pd *) B, A, (stacked_pd *) C);
    }
    else
    {
        /* B is sparse_matrix */
        BTA_sparse_matrices_fill_values((const sparse_matrix *) B, A, C);
    }
    matrix_values_changed(C);
}

static matrix *BA_pd_matrices_alloc(const permuted_dense *B, matrix *A)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return BA_pd_pd_alloc(B, (const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return BA_pd_spd_alloc(B, (const stacked_pd *) A);
    }

    /* A is sparse */
    return BA_pd_csr_alloc(B, ((const sparse_matrix *) A)->csr);
}

static void BA_pd_matrices_fill_values(const permuted_dense *B, const matrix *A,
                                       permuted_dense *C)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BA_pd_pd_fill_values(B, (const permuted_dense *) A, C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BA_pd_spd_fill_values(B, (const stacked_pd *) A, C);
        return;
    }

    /* A is sparse */
    BA_pd_csr_fill_values(B->X, B->n0, ((const sparse_matrix *) A)->csr, C);
}

/* CSR_matrix and CSC_matrix are the same struct, so the CSC reading of a CSR's
   arrays is its transpose: column j of A^T is row j of A, the stored indices
   are A^T's row indices, and x aliases A's live values. A sparse B feeds the
   CSC-left kernels (C = B_csc^T A) as this view of B^T with no transpose
   formed and nothing to refresh. */
static CSC_matrix csc_transpose_view(const CSR_matrix *A)
{
    CSC_matrix AT = {A->p, A->i, A->x, A->n, A->m, A->nnz};
    return AT;
}

static matrix *BA_sparse_matrices_alloc(const sparse_matrix *B, matrix *A)
{
    CSC_matrix BT = csc_transpose_view(B->csr);
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return BTA_csc_pd_alloc(&BT, (const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return BTA_csc_spd_alloc(&BT, (const stacked_pd *) A);
    }

    /* A is sparse */
    sparse_rows L = {B->csr->p, B->csr->i, B->csr->x, B->csr->m};
    return sparse_product_alloc(&L, 1, ((const sparse_matrix *) A)->csr);
}

static void BA_sparse_matrices_fill_values(const sparse_matrix *B, const matrix *A,
                                           matrix *C)
{
    CSC_matrix BT = csc_transpose_view(B->csr);
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BTA_csc_pd_fill_values(&BT, (const permuted_dense *) A,
                               (permuted_dense *) C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BTA_csc_spd_fill_values(&BT, (const stacked_pd *) A, (stacked_pd *) C);
        return;
    }

    /* A is sparse */
    sparse_rows L = {B->csr->p, B->csr->i, B->csr->x, B->csr->m};
    sparse_product_fill_values(&L, 1, NULL, ((const sparse_matrix *) A)->csr, C);
}

/* C = B A for a permuted_dense or sparse B; a stacked_pd B asserts. */
matrix *BA_matrices_alloc(const matrix *B_m, matrix *A)
{
    assert(B_m->kind != MATRIX_STACKED_PD);
    if (B_m->kind == MATRIX_PERMUTED_DENSE)
    {
        return BA_pd_matrices_alloc((const permuted_dense *) B_m, A);
    }
    /* B is sparse_matrix */
    return BA_sparse_matrices_alloc((const sparse_matrix *) B_m, A);
}

void BA_matrices_fill_values(const matrix *B_m, const matrix *A, matrix *C_m)
{
    assert(B_m->kind != MATRIX_STACKED_PD);
    assert(C_m->kind == BTA_output_kind(A, B_m));
    if (B_m->kind == MATRIX_PERMUTED_DENSE)
    {
        BA_pd_matrices_fill_values((const permuted_dense *) B_m, A,
                                   (permuted_dense *) C_m);
    }
    else
    {
        /* B is sparse_matrix */
        BA_sparse_matrices_fill_values((const sparse_matrix *) B_m, A, C_m);
    }
    matrix_values_changed(C_m);
}

static matrix *BTA_pd_matrices_alloc(const permuted_dense *B, matrix *A)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return BTA_pd_pd_alloc(B, (const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return BTA_pd_spd_alloc(B, (const stacked_pd *) A);
    }

    /* A is sparse. The fill reads B^T from B's transpose cache; build it here
       so the fill never allocates. */
    sparse_matrix *sm_A = (sparse_matrix *) A;
    sparse_matrix_ensure_csc_cache(sm_A);
    permuted_dense_ensure_transpose_cache(B);
    return BTA_pd_csc_alloc(B, sm_A->csc_cache);
}

static void BTDA_pd_matrices_fill_values(const permuted_dense *B, const double *d,
                                         const matrix *A, permuted_dense *C)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BTDA_pd_pd_fill_values(B, d, (const permuted_dense *) A, C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BTDA_pd_spd_fill_values(B, d, (const stacked_pd *) A, C);
        return;
    }

    /* A is sparse */
    BTDA_pd_csc_fill_values(B, d, sparse_csc_fresh(A), C);
}

static void BTA_pd_matrices_fill_values(const permuted_dense *B, const matrix *A,
                                        permuted_dense *C)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BTA_pd_pd_fill_values(B, (const permuted_dense *) A, C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BTA_pd_spd_fill_values(B, (const stacked_pd *) A, C);
        return;
    }

    /* A is sparse: read B^T from B's transpose cache, refreshed only when B's
       values moved, instead of re-transposing B's block on every fill. */
    const permuted_dense *BT = permuted_dense_transpose_fresh(B);
    BTA_denseT_csc_fill_values(BT->X, B->m0, B->row_inv, sparse_csc_fresh(A), C);
}

static matrix *BTA_spd_matrices_alloc(const stacked_pd *B, matrix *A)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return BTA_spd_pd_alloc(B, (const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return BTA_spd_spd_alloc(B, (const stacked_pd *) A);
    }

    /* A is sparse */
    sparse_matrix *sm_A = (sparse_matrix *) A;
    sparse_matrix_ensure_csc_cache(sm_A);
    return BTA_spd_csc_alloc(B, sm_A->csc_cache);
}

static void BTDA_spd_matrices_fill_values(const stacked_pd *B, const double *d,
                                          const matrix *A, stacked_pd *C)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BTDA_spd_pd_fill_values(B, d, (const permuted_dense *) A, C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BTDA_spd_spd_fill_values(B, d, (const stacked_pd *) A, C);
        return;
    }

    /* A is sparse */
    BTDA_spd_csc_fill_values(B, d, sparse_csc_fresh(A), C);
}

static void BTA_spd_matrices_fill_values(const stacked_pd *B, const matrix *A,
                                         stacked_pd *C)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BTA_spd_pd_fill_values(B, (const permuted_dense *) A, C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BTA_spd_spd_fill_values(B, (const stacked_pd *) A, C);
        return;
    }

    /* A is sparse */
    BTA_spd_csc_fill_values(B, sparse_csc_fresh(A), C);
}

static matrix *BTA_sparse_matrices_alloc(const sparse_matrix *B, matrix *A)
{
    /* Ensure B's csc_cache structure exists. */
    sparse_matrix_ensure_csc_cache((sparse_matrix *) B);

    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return BTA_csc_pd_alloc(B->csc_cache, (const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return BTA_csc_spd_alloc(B->csc_cache, (const stacked_pd *) A);
    }

    /* A is sparse */
    const CSC_matrix *B_csc = B->csc_cache;
    assert(A->m == B_csc->m);
    sparse_rows L = {B_csc->p, B_csc->i, B_csc->x, B_csc->n};
    return sparse_product_alloc(&L, 1, ((const sparse_matrix *) A)->csr);
}

static void BTDA_sparse_matrices_fill_values(const sparse_matrix *B, const double *d,
                                             const matrix *A, matrix *C)
{
    const CSC_matrix *B_csc = sparse_csc_fresh(&B->base);
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BTDA_csc_pd_fill_values(B_csc, d, (const permuted_dense *) A,
                                (permuted_dense *) C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BTDA_csc_spd_fill_values(B_csc, d, (const stacked_pd *) A, (stacked_pd *) C);
        return;
    }

    /* A is sparse */
    sparse_rows L = {B_csc->p, B_csc->i, B_csc->x, B_csc->n};
    sparse_product_fill_values(&L, 1, d, ((const sparse_matrix *) A)->csr, C);
}

static void BTA_sparse_matrices_fill_values(const sparse_matrix *B, const matrix *A,
                                            matrix *C)
{
    const CSC_matrix *B_csc = sparse_csc_fresh(&B->base);
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        BTA_csc_pd_fill_values(B_csc, (const permuted_dense *) A,
                               (permuted_dense *) C);
        return;
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        BTA_csc_spd_fill_values(B_csc, (const stacked_pd *) A, (stacked_pd *) C);
        return;
    }

    /* A is sparse */
    sparse_rows L = {B_csc->p, B_csc->i, B_csc->x, B_csc->n};
    sparse_product_fill_values(&L, 1, NULL, ((const sparse_matrix *) A)->csr, C);
}

void free_matrix(matrix *m)
{
    if (m == NULL) return;
    if (m->kind == MATRIX_PERMUTED_DENSE)
    {
        permuted_dense_free(m);
    }
    else if (m->kind == MATRIX_STACKED_PD)
    {
        stacked_pd_free(m);
    }
    else
    {
        /* m is sparse_matrix */
        sparse_matrix_free(m);
    }
}

matrix *copy_sparsity_matrices_alloc(const matrix *A)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return copy_sparsity_pd_alloc((const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return copy_sparsity_spd_alloc((const stacked_pd *) A);
    }
    /* A is sparse_matrix */
    return new_sparse_matrix(
        new_csr_copy_sparsity(((const sparse_matrix *) A)->csr));
}

void DA_matrices_fill_values(const double *d, const matrix *A, matrix *C)
{
    assert(C->kind == A->kind);
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        DA_pd_fill_values(d, (const permuted_dense *) A, (permuted_dense *) C);
    }
    else if (A->kind == MATRIX_STACKED_PD)
    {
        DA_spd_fill_values(d, (const stacked_pd *) A, (stacked_pd *) C);
    }
    else
    {
        /* A is sparse_matrix */
        DA_csr_fill_values(d, ((const sparse_matrix *) A)->csr,
                           ((sparse_matrix *) C)->csr);
    }
    matrix_values_changed(C);
}

matrix *transpose_matrices_alloc(const matrix *A)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return transpose_pd_alloc((const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return transpose_spd_alloc((const stacked_pd *) A);
    }
    /* A is sparse_matrix; the position in AT of each of A's values is bound to
       AT, so the fill is one pass over the values */
    const CSR_matrix *csr = ((const sparse_matrix *) A)->csr;
    int *count = (int *) sp_malloc((csr->n > 0 ? csr->n : 1) * sizeof(int));
    sparse_matrix *AT = (sparse_matrix *) new_sparse_matrix(AT_alloc(csr, count));
    AT->bound_iwork = (int *) sp_malloc((csr->nnz > 0 ? csr->nnz : 1) * sizeof(int));
    csr_transpose_perm(csr, AT->csr->p, count, AT->bound_iwork);
    sp_free(count);
    return &AT->base;
}

void transpose_matrices_fill_values(const matrix *A, matrix *AT)
{
    assert(AT->kind == A->kind);
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        transpose_pd_fill_values((const permuted_dense *) A, (permuted_dense *) AT);
    }
    else if (A->kind == MATRIX_STACKED_PD)
    {
        transpose_spd_fill_values((const stacked_pd *) A, (stacked_pd *) AT);
    }
    else
    {
        /* A is sparse_matrix */
        const CSR_matrix *csr = ((const sparse_matrix *) A)->csr;
        const int *perm = ((const sparse_matrix *) AT)->bound_iwork;
        int nnz = csr->p[csr->m];
        for (int jj = 0; jj < nnz; jj++)
        {
            AT->x[perm[jj]] = csr->x[jj];
        }
    }
    matrix_values_changed(AT);
}

matrix *ATA_matrices_alloc(matrix *A)
{
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        return ATA_pd_alloc((const permuted_dense *) A);
    }
    if (A->kind == MATRIX_STACKED_PD)
    {
        return ATA_spd_alloc((const stacked_pd *) A);
    }
    /* A is sparse_matrix; the alloc only needs the CSC mirror's structure */
    sparse_matrix *sm = (sparse_matrix *) A;
    sparse_matrix_ensure_csc_cache(sm);
    const CSC_matrix *A_csc = sm->csc_cache;
    sparse_rows L = {A_csc->p, A_csc->i, A_csc->x, A_csc->n};
    return sparse_product_alloc(&L, 1, sm->csr);
}

void ATDA_matrices_fill_values(const matrix *A, const double *d, matrix *C)
{
    assert(C->kind == A->kind);
    if (A->kind == MATRIX_PERMUTED_DENSE)
    {
        ATDA_pd_fill_values((const permuted_dense *) A, d, (permuted_dense *) C);
    }
    else if (A->kind == MATRIX_STACKED_PD)
    {
        ATDA_spd_fill_values((const stacked_pd *) A, d, (stacked_pd *) C);
    }
    else
    {
        /* A is sparse_matrix */
        const CSC_matrix *A_csc = sparse_csc_fresh(A);
        sparse_rows L = {A_csc->p, A_csc->i, A_csc->x, A_csc->n};
        sparse_product_fill_values(&L, 1, d, ((const sparse_matrix *) A)->csr, C);
    }
    matrix_values_changed(C);
}
