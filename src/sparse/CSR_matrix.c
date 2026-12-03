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
#include "sparsediff_linalg/CSR_matrix.h"
#include "internal/CSR_matrix.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include <assert.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

CSR_matrix *new_CSR_matrix(int m, int n, int nnz)
{
    CSR_matrix *matrix = (CSR_matrix *) sp_malloc(sizeof(CSR_matrix));
    matrix->p = (int *) sp_calloc(m + 1, sizeof(int));
    matrix->i = (int *) sp_calloc(nnz, sizeof(int));
    matrix->x = (double *) sp_malloc(nnz * sizeof(double));
    matrix->m = m;
    matrix->n = n;
    matrix->nnz = nnz;
    return matrix;
}

CSR_matrix *new_csr(const CSR_matrix *A)
{
    CSR_matrix *copy = new_CSR_matrix(A->m, A->n, A->nnz);
    memcpy(copy->p, A->p, (A->m + 1) * sizeof(int));
    memcpy(copy->i, A->i, A->nnz * sizeof(int));
    memcpy(copy->x, A->x, A->nnz * sizeof(double));
    return copy;
}

CSR_matrix *new_csr_copy_sparsity(const CSR_matrix *A)
{
    CSR_matrix *copy = new_CSR_matrix(A->m, A->n, A->nnz);
    memcpy(copy->p, A->p, (A->m + 1) * sizeof(int));
    memcpy(copy->i, A->i, A->nnz * sizeof(int));
    return copy;
}

void CSR_trim(CSR_matrix *A)
{
    int nnz = A->p[A->m];
    A->nnz = nnz;
    if (nnz == 0) return; /* realloc(ptr, 0) frees and returns NULL on MSVC */
    A->i = (int *) sp_realloc(A->i, nnz * sizeof(int));
    A->x = (double *) sp_realloc(A->x, nnz * sizeof(double));
}

void free_CSR_matrix(CSR_matrix *matrix)
{
    if (matrix)
    {
        sp_free(matrix->p);
        sp_free(matrix->i);
        sp_free(matrix->x);
        sp_free(matrix);
    }
}

void copy_CSR_matrix(const CSR_matrix *A, CSR_matrix *C)
{
    C->m = A->m;
    C->n = A->n;
    C->nnz = A->nnz;
    memcpy(C->p, A->p, (A->m + 1) * sizeof(int));
    memcpy(C->i, A->i, A->nnz * sizeof(int));
    memcpy(C->x, A->x, A->nnz * sizeof(double));
}

void DA_csr_fill_values(const double *d, const CSR_matrix *A, CSR_matrix *C)
{
    memcpy(C->x, A->x, A->nnz * sizeof(double));

    for (int row = 0; row < C->m; row++)
    {
        for (int j = C->p[row]; j < C->p[row + 1]; j++)
        {
            C->x[j] *= d[row];
        }
    }
}

CSR_matrix *transpose(const CSR_matrix *A, int *iwork)
{
    CSR_matrix *AT = new_CSR_matrix(A->n, A->m, A->nnz);

    int i, j;
    int *count = iwork;
    memset(count, 0, A->n * sizeof(int));

    // -------------------------------------------------------------------
    //              compute nnz in each column of A
    // -------------------------------------------------------------------
    for (i = 0; i < A->m; ++i)
    {
        for (j = A->p[i]; j < A->p[i + 1]; ++j)
        {
            count[A->i[j]]++;
        }
    }

    // ------------------------------------------------------------------
    //                      compute row pointers
    // ------------------------------------------------------------------
    AT->p[0] = 0;
    for (i = 0; i < A->n; i++)
    {
        AT->p[i + 1] = AT->p[i] + count[i];
        iwork[i] = AT->p[i];
    }

    // ------------------------------------------------------------------
    //  fill transposed matrix
    // ------------------------------------------------------------------
    for (i = 0; i < A->m; ++i)
    {
        for (j = A->p[i]; j < A->p[i + 1]; j++)
        {
            AT->x[count[A->i[j]]] = A->x[j];
            AT->i[count[A->i[j]]] = i;
            count[A->i[j]]++;
        }
    }

    return AT;
}

CSR_matrix *AT_alloc(const CSR_matrix *A, int *iwork)
{
    /* Allocate A^T and compute sparsity pattern without filling values */
    CSR_matrix *AT = new_CSR_matrix(A->n, A->m, A->nnz);

    int i, j;
    int *count = iwork;
    memset(count, 0, A->n * sizeof(int));

    // -------------------------------------------------------------------
    //              compute nnz in each column of A
    // -------------------------------------------------------------------
    for (i = 0; i < A->m; ++i)
    {
        for (j = A->p[i]; j < A->p[i + 1]; ++j)
        {
            count[A->i[j]]++;
        }
    }

    // ------------------------------------------------------------------
    //                  compute row pointers
    // ------------------------------------------------------------------
    AT->p[0] = 0;
    for (i = 0; i < A->n; i++)
    {
        AT->p[i + 1] = AT->p[i] + count[i];
        count[i] = AT->p[i];
    }

    // ------------------------------------------------------------------
    //                fill column indices
    // ------------------------------------------------------------------
    for (i = 0; i < A->m; ++i)
    {
        for (j = A->p[i]; j < A->p[i + 1]; j++)
        {
            AT->i[count[A->i[j]]] = i;
            count[A->i[j]]++;
        }
    }

    return AT;
}

void AT_fill_values(const CSR_matrix *A, CSR_matrix *AT, int *iwork)
{
    /* Fill values of A^T given sparsity pattern is already computed */
    int i, j;
    int *count = iwork;
    memcpy(count, AT->p, A->n * sizeof(int));

    /* Fill values by placing each element of A into its transposed position */
    for (i = 0; i < A->m; ++i)
    {
        for (j = A->p[i]; j < A->p[i + 1]; j++)
        {
            AT->x[count[A->i[j]]] = A->x[j];
            count[A->i[j]]++;
        }
    }
}

void csr_transpose_perm(const CSR_matrix *A, const int *ATp, int *count, int *perm)
{
    memcpy(count, ATp, A->n * sizeof(int));
    for (int i = 0; i < A->m; i++)
    {
        for (int jj = A->p[i]; jj < A->p[i + 1]; jj++)
        {
            perm[jj] = count[A->i[jj]]++;
        }
    }
}

double csr_get_value(const CSR_matrix *A, int row, int col)
{
    for (int j = A->p[row]; j < A->p[row + 1]; j++)
    {
        if (A->i[j] == col)
        {
            return A->x[j];
        }
    }
    return 0.0;
}

void symmetrize_csr(const int *Ap, const int *Ai, int m, CSR_matrix *C)
{
    int i, j, col;

    /* Count entries per row */
    int *counts = (int *) sp_calloc(m, sizeof(int));
    for (i = 0; i < m; i++)
    {
        for (j = Ap[i]; j < Ap[i + 1]; j++)
        {
            counts[i]++;
            if (Ai[j] != i) counts[Ai[j]]++;
        }
    }

    /* Build row pointers */
    C->p[0] = 0;
    for (i = 0; i < m; i++)
    {
        C->p[i + 1] = C->p[i] + counts[i];
    }

    /* Fill column indices */
    memset(counts, 0, m * sizeof(int));
    for (i = 0; i < m; i++)
    {
        for (j = Ap[i]; j < Ap[i + 1]; j++)
        {
            col = Ai[j];

            /* Add to row i */
            C->i[C->p[i] + counts[i]] = col;
            counts[i]++;

            /* Add symmetric entry to row col */
            if (col != i)
            {
                C->i[C->p[col] + counts[col]] = i;
                counts[col]++;
            }
        }
    }

    sp_free(counts);
}

bool csr_pattern_is_rectangle(const CSR_matrix *A)
{
    /* compare every nonempty row with the first one, which starts at A->i */
    int n0 = 0;
    for (int i = 0; i < A->m; i++)
    {
        int len = A->p[i + 1] - A->p[i];
        if (len == 0)
        {
            continue;
        }
        if (n0 == 0)
        {
            n0 = len;
        }
        if (len != n0 ||
            memcmp(A->i, A->i + A->p[i], (size_t) n0 * sizeof(int)) != 0)
        {
            return false;
        }
    }
    return true;
}
