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
#ifndef INTERNAL_SPARSE_MATRIX_H
#define INTERNAL_SPARSE_MATRIX_H

/* Private: the sparse kind's layout. Consumers see only matrix.h and the
   constructors, both in matrix.h. */

#include "internal/gustavson.h"
#include "sparsediff_linalg/matrix.h"

/* Sparse matrix wrapping CSR_matrix. csc_cache is a lazily-built CSC_matrix mirror
   used by the kernels that read a sparse operand by column (the left operand of
   B^T A, A in A^T A, a sparse operand under a dense-block kernel); it's allocated
   on first need and refilled by the fills that read it, guarded by csc_seen
   against base.values_version. csc_iwork (length csr->nnz) is the position in
   the mirror of each CSR value, so a refill is one pass over the values. */
typedef struct sparse_matrix
{
    matrix base;
    CSR_matrix *csr;
    CSC_matrix *csc_cache;
    uint64_t csc_seen; /* base.values_version the csc_cache values reflect */
    int *csc_iwork;
    /* Int state bound by the alloc that produced this matrix and read by the
       matching fill: transpose_matrices_alloc stores the position in the
       transpose of each source value for transpose_matrices_fill_values;
       row_gather_alloc stores the base.m-long row map for row_gather_fill_values;
       row_reduce_alloc stores the source-nnz-long position map for
       row_reduce_fill_values; sparse_product_alloc stores the plan for
       sparse_product_fill_values (or NULL, see below); sum_matrices_alloc stores
       its operand maps (see matrix_sum.c). NULL otherwise; never touched by any
       other kernel. */
    int *bound_iwork;
    /* Version state bound by vstack_matrices_alloc and read and updated by
       vstack_matrices_fill_values; NULL otherwise. Layout, see
       matrix_vstack.c: [n | C_seen | seen_0 ... seen_{n-1}]. */
    uint64_t *bound_vwork;
    /* Accumulator of length base.n bound by sparse_product_alloc for a product
       without a plan; NULL otherwise. */
    double *bound_dwork;
    /* Nonempty rows of L bound by sparse_product_alloc, as [n_rows | rows], so
       the fill skips the empty ones; NULL if L has no empty row. */
    int *bound_rows;
} sparse_matrix;

/* Sparse x sparse product C = kron(I_blocks, L) D A (see gustavson.h) as a
   sparse_matrix. The alloc binds to C what the fill needs: a plan in
   bound_iwork if the product is within GUSTAVSON_PLAN_MAX_RATIO, otherwise the
   accumulator in bound_dwork. The fill must get the same L, blocks and A
   structure as the alloc; d is the diagonal (NULL: identity). */
matrix *sparse_product_alloc(const sparse_rows *L, int blocks, const CSR_matrix *A);
void sparse_product_fill_values(const sparse_rows *L, int blocks, const double *d,
                                const CSR_matrix *A, matrix *C);

/* Trim a wrapped capacity-built CSR to its true size (CSR_trim) and re-sync
   the base's cached x pointer and nnz, since realloc may move the buffer. */
void sparse_matrix_trim(matrix *M);

/* Destructor of the sparse kind; free_matrix dispatches to it. */
void sparse_matrix_free(matrix *self);

#endif /* INTERNAL_SPARSE_MATRIX_H */
