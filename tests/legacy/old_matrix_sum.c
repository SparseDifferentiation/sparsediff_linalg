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
#include "legacy/old_matrix_sum.h"
#include "internal/csr_kernels.h"
#include "internal/sparse_matrix.h"
#include "internal/stacked_pd.h"
#include "internal/utils.h"
#include "sparsediff_linalg/tracked_alloc.h"
#include <assert.h>
#include <string.h>

/* Compute sparsity pattern of out = A + B + C + D. To fill the values in a single
   pass, it also allocates (sp_malloc, caller frees) one idx_map per input:
   idx_maps[k] has size equal to the nnz of the k-th input, and idx_maps[k][j] is
   the position in out->x of that input's j-th nonzero (consumed by accumulator). */
static CSR_matrix *sum_4_csr_alloc(const CSR_matrix *A, const CSR_matrix *B,
                                   const CSR_matrix *C, const CSR_matrix *D,
                                   int *idx_maps[4])
{
    const CSR_matrix *inputs[4] = {A, B, C, D};
    int m = A->m;
    int n = A->n;
    int nnz_ub = MIN(A->nnz + B->nnz + C->nnz + D->nnz, sat_mul_int(m, n));

    /* allocate output and index maps */
    CSR_matrix *out = new_CSR_matrix(m, n, nnz_ub);
    for (int k = 0; k < 4; k++)
    {
        idx_maps[k] = (int *) sp_malloc(inputs[k]->nnz * sizeof(int));
    }

    /* 4-way sorted merge per row */
    int ptrs[4], ends[4];
    int nnz = 0;

    for (int row = 0; row < m; row++)
    {
        out->p[row] = nnz;
        for (int k = 0; k < 4; k++)
        {
            ptrs[k] = inputs[k]->p[row];
            ends[k] = inputs[k]->p[row + 1];
        }

        for (;;)
        {

            /* find minimum column in the current row among the 4 inputs */
            int min_col = -1;
            for (int k = 0; k < 4; k++)
            {
                if (ptrs[k] < ends[k])
                {
                    int col = inputs[k]->i[ptrs[k]];
                    if (min_col == -1 || col < min_col)
                    {
                        min_col = col;
                    }
                }
            }

            /* if no elements in the current row, the output row will be empty */
            if (min_col == -1)
            {
                break;
            }

            /* insert min_col into output and update idx_maps */
            out->i[nnz] = min_col;
            for (int k = 0; k < 4; k++)
            {
                if (ptrs[k] < ends[k] && inputs[k]->i[ptrs[k]] == min_col)
                {
                    idx_maps[k][ptrs[k]++] = nnz;
                }
            }
            nnz++;
        }
    }

    out->p[m] = nnz;
    out->nnz = nnz;
    CSR_trim(out);
    return out;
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
