#include <HAP_farf.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "dma-queue.h"
#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-trace.h"
#include "htp-vtcm.h"
#include "hvx-types.h"
#include "hvx-utils.h"
#include "hvx-quant.h"
#include "out-prod-ops.h"

struct htp_out_prod_context {
    struct htp_ops_context *                  octx;
    const struct htp_out_prod_kernel_params * kparams;
    struct htp_out_prod_vtcm_layout           layout;
    bool                                      src0_tiled;
    uint32_t                                  job_start;
    uint32_t                                  n_jobs;
    uint32_t                                  jobs_per_hvx;
};

#if __HVX_ARCH__ < 79
// the accumulators stay in qf32
#define OUT_PROD_MAC(acc, a, b) Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(a, b))
#define OUT_PROD_ADD(acc, d)    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(acc, d))
#else
#define OUT_PROD_MAC(acc, a, b) Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(a, b))
#define OUT_PROD_ADD(acc, d)    Q6_Vsf_vadd_VsfVsf(acc, d)
#endif

// dst[r][c] += sum_k src0[k][c] * panel[k][r] for 4 rows and 2 vectors
static inline void out_prod_kernel_4x2(
    uint8_t * restrict          dst,
    const uint8_t * restrict    src0,
    const HVX_Vector * restrict panel,
    size_t                      row_bytes,
    uint32_t                    nk
) {
    HVX_Vector acc00 = Q6_V_vzero(), acc01 = Q6_V_vzero();
    HVX_Vector acc10 = Q6_V_vzero(), acc11 = Q6_V_vzero();
    HVX_Vector acc20 = Q6_V_vzero(), acc21 = Q6_V_vzero();
    HVX_Vector acc30 = Q6_V_vzero(), acc31 = Q6_V_vzero();

    for (uint32_t k = 0; k < nk; ++k) {
        const HVX_Vector a0 = hvx_vmem(src0);
        const HVX_Vector a1 = hvx_vmem(src0 + VLEN);
        const HVX_Vector b0 = panel[0];
        const HVX_Vector b1 = panel[1];
        const HVX_Vector b2 = panel[2];
        const HVX_Vector b3 = panel[3];

        acc00 = OUT_PROD_MAC(acc00, a0, b0);
        acc01 = OUT_PROD_MAC(acc01, a1, b0);
        acc10 = OUT_PROD_MAC(acc10, a0, b1);
        acc11 = OUT_PROD_MAC(acc11, a1, b1);
        acc20 = OUT_PROD_MAC(acc20, a0, b2);
        acc21 = OUT_PROD_MAC(acc21, a1, b2);
        acc30 = OUT_PROD_MAC(acc30, a0, b3);
        acc31 = OUT_PROD_MAC(acc31, a1, b3);

        src0  += row_bytes;
        panel += HTP_OUT_PROD_MR;
    }

    HVX_Vector * d0 = (HVX_Vector *) (dst + 0 * row_bytes);
    HVX_Vector * d1 = (HVX_Vector *) (dst + 1 * row_bytes);
    HVX_Vector * d2 = (HVX_Vector *) (dst + 2 * row_bytes);
    HVX_Vector * d3 = (HVX_Vector *) (dst + 3 * row_bytes);

    d0[0] = OUT_PROD_ADD(acc00, d0[0]);
    d0[1] = OUT_PROD_ADD(acc01, d0[1]);
    d1[0] = OUT_PROD_ADD(acc10, d1[0]);
    d1[1] = OUT_PROD_ADD(acc11, d1[1]);
    d2[0] = OUT_PROD_ADD(acc20, d2[0]);
    d2[1] = OUT_PROD_ADD(acc21, d2[1]);
    d3[0] = OUT_PROD_ADD(acc30, d3[0]);
    d3[1] = OUT_PROD_ADD(acc31, d3[1]);
}

static inline void out_prod_kernel_4x1(
    uint8_t * restrict          dst,
    const uint8_t * restrict    src0,
    const HVX_Vector * restrict panel,
    size_t                      row_bytes,
    uint32_t                    nk
) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    for (uint32_t k = 0; k < nk; ++k) {
        const HVX_Vector a = hvx_vmem(src0);

        acc0 = OUT_PROD_MAC(acc0, a, panel[0]);
        acc1 = OUT_PROD_MAC(acc1, a, panel[1]);
        acc2 = OUT_PROD_MAC(acc2, a, panel[2]);
        acc3 = OUT_PROD_MAC(acc3, a, panel[3]);

        src0  += row_bytes;
        panel += HTP_OUT_PROD_MR;
    }

    hvx_vmem(dst + 0 * row_bytes) = OUT_PROD_ADD(acc0, hvx_vmem(dst + 0 * row_bytes));
    hvx_vmem(dst + 1 * row_bytes) = OUT_PROD_ADD(acc1, hvx_vmem(dst + 1 * row_bytes));
    hvx_vmem(dst + 2 * row_bytes) = OUT_PROD_ADD(acc2, hvx_vmem(dst + 2 * row_bytes));
    hvx_vmem(dst + 3 * row_bytes) = OUT_PROD_ADD(acc3, hvx_vmem(dst + 3 * row_bytes));
}

// Splat each src1 value to a full vector, in micro kernel order.
// Missing rows of the last panel are filled with row 0, their result goes to the padding rows of the dst tile.
static void __attribute__((noinline)) out_prod_pack_panel(
    HVX_Vector * restrict    panel,
    const uint8_t * restrict src1,
    size_t                   r_stride,
    size_t                   k_stride,
    uint32_t                 nr,
    uint32_t                 nk
) {
    const uint8_t * p0 = src1;
    const uint8_t * p1 = nr > 1 ? src1 + 1 * r_stride : src1;
    const uint8_t * p2 = nr > 2 ? src1 + 2 * r_stride : src1;
    const uint8_t * p3 = nr > 3 ? src1 + 3 * r_stride : src1;

    for (uint32_t k = 0; k < nk; ++k) {
        panel[0] = hvx_vec_repl_u32(hvx_vmemu(p0));
        panel[1] = hvx_vec_repl_u32(hvx_vmemu(p1));
        panel[2] = hvx_vec_repl_u32(hvx_vmemu(p2));
        panel[3] = hvx_vec_repl_u32(hvx_vmemu(p3));

        p0 += k_stride;
        p1 += k_stride;
        p2 += k_stride;
        p3 += k_stride;
        panel += HTP_OUT_PROD_MR;
    }
}

static void __attribute__((noinline)) out_prod_panel_f32(
    uint8_t * restrict          dst,
    const uint8_t * restrict    src0,
    const HVX_Vector * restrict panel,
    size_t                      row_bytes,
    uint32_t                    nvec,
    uint32_t                    nk
) {
    uint32_t c = 0;
    for (; c + 2 <= nvec; c += 2) {
        out_prod_kernel_4x2(dst + c * VLEN, src0 + c * VLEN, panel, row_bytes, nk);
    }
    if (c < nvec) {
        out_prod_kernel_4x1(dst + c * VLEN, src0 + c * VLEN, panel, row_bytes, nk);
    }
}

static void __attribute__((noinline)) out_prod_clear(uint8_t * restrict dst, size_t bytes) {
    hvx_splat_f32_a(dst, 0.0f, bytes / sizeof(float));
}

// Widen in place, from the end of the row to the start
static void __attribute__((noinline)) out_prod_widen_f16(uint8_t * restrict src0, size_t row_bytes, uint32_t nvec, uint32_t nk) {
    for (uint32_t k = 0; k < nk; ++k) {
        HVX_Vector * v = (HVX_Vector *) (src0 + k * row_bytes);
        if (nvec & 1) {
            v[nvec - 1] = Q6_V_lo_W(hvx_vec_f16_to_f32(v[nvec / 2]));
        }
        for (int32_t i = (int32_t) (nvec / 2) - 1; i >= 0; --i) {
            const HVX_VectorPair p = hvx_vec_f16_to_f32(v[i]);
            v[2 * i + 1] = Q6_V_hi_W(p);
            v[2 * i + 0] = Q6_V_lo_W(p);
        }
    }
}

static void __attribute__((noinline)) out_prod_untile_f16(
    uint8_t * restrict       src0,
    const uint8_t * restrict raw,
    size_t                   row_bytes,
    size_t                   raw_row_bytes,
    uint32_t                 nvec,
    uint32_t                 nk
) {
    for (uint32_t k = 0; k < nk; ++k) {
        hvx_dequantize_row_tiled_f16_f32(src0 + k * row_bytes, raw + (k / HTP_TENSOR_TILE_N_ROWS) * raw_row_bytes,
                                         nvec, HTP_TENSOR_TILE_SIZE_F16, k % HTP_TENSOR_TILE_N_ROWS);
    }
}

struct out_prod_job {
    dma_addr_t src0; // first column of the tile, or the first tile of the matrix when tiled
    dma_addr_t src1; // first row of the tile
    dma_addr_t dst;
    uint32_t   nrows;
    uint32_t   ncols;
};

static inline struct out_prod_job out_prod_get_job(const struct htp_out_prod_context * pctx, uint32_t ijob) {
    const struct htp_out_prod_kernel_params * kparams = pctx->kparams;

    const struct htp_tensor * src0 = pctx->octx->src[0];
    const struct htp_tensor * src1 = pctx->octx->src[1];
    const struct htp_tensor * dst  = pctx->octx->dst;

    const uint32_t irow  = fastdiv(ijob, &kparams->div_col_tiles);
    const uint32_t col0  = (ijob - irow * kparams->n_col_tiles) * kparams->tile_cols;
    const uint32_t batch = fastdiv(irow, &kparams->div_row_tiles);
    const uint32_t row0  = (irow - batch * kparams->n_row_tiles) * kparams->tile_rows;
    const uint32_t i3    = fastdiv(batch, &kparams->div_ne2);
    const uint32_t i2    = batch - i3 * dst->ne[2];
    const uint32_t i02   = fastdiv(i2, &kparams->div_r2);
    const uint32_t i03   = fastdiv(i3, &kparams->div_r3);

    const size_t src0_col = pctx->src0_tiled ? (size_t) (col0 / HTP_TENSOR_TILE_N_COLS) * HTP_TENSOR_TILE_SIZE_F16
                                             : (size_t) col0 * src0->nb[0];

    struct out_prod_job job = {
        .src0  = src0->data + (size_t) i03 * src0->nb[3] + (size_t) i02 * src0->nb[2] + src0_col,
        .src1  = src1->data + (size_t) i3 * src1->nb[3] + (size_t) i2 * src1->nb[2] + (size_t) row0 * src1->nb[0],
        .dst   = dst->data + (size_t) i3 * dst->nb[3] + (size_t) i2 * dst->nb[2] + (size_t) row0 * dst->nb[1] + (size_t) col0 * sizeof(float),
        .nrows = MIN(kparams->tile_rows, dst->ne[1] - row0),
        .ncols = MIN(kparams->tile_cols, dst->ne[0] - col0),
    };
    return job;
}

static void out_prod_push_block(
    dma_queue *                         dma_q,
    const struct htp_out_prod_context * pctx,
    const struct out_prod_job *         job,
    uint8_t *                           vtcm_src0,
    uint8_t *                           vtcm_src1,
    uint32_t                            k0,
    uint32_t                            nk
) {
    const struct htp_out_prod_vtcm_layout * L    = &pctx->layout;
    const struct htp_tensor *               src0 = pctx->octx->src[0];
    const struct htp_tensor *               src1 = pctx->octx->src[1];

    if (pctx->src0_tiled) {
        const size_t   ddr_stride = (size_t) (src0->ne[0] / HTP_TENSOR_TILE_N_COLS) * HTP_TENSOR_TILE_SIZE_F16;
        const size_t   raw_stride = (size_t) (pctx->kparams->tile_cols / HTP_TENSOR_TILE_N_COLS) * HTP_TENSOR_TILE_SIZE_F16;
        const size_t   raw_bytes  = (size_t) (job->ncols / HTP_TENSOR_TILE_N_COLS) * HTP_TENSOR_TILE_SIZE_F16;
        const uint32_t n_tiles    = (nk + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0, job->src0 + (k0 / HTP_TENSOR_TILE_N_ROWS) * ddr_stride),
                       raw_stride, ddr_stride, raw_bytes, n_tiles);
    } else {
        dma_queue_push(dma_q, dma_make_data(vtcm_src0, job->src0 + (size_t) k0 * src0->nb[1]),
                       L->row_bytes, src0->nb[1], (size_t) job->ncols * src0->nb[0], nk);
    }

    const dma_addr_t src1_data = job->src1 + (size_t) k0 * src1->nb[1];
    if (pctx->kparams->src1_trans) {
        dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1_data), L->src1_row_bytes, src1->nb[0], nk * sizeof(float), job->nrows);
    } else {
        dma_queue_push(dma_q, dma_make_data(vtcm_src1, src1_data), L->src1_row_bytes, src1->nb[1], job->nrows * sizeof(float), nk);
    }
}

static void out_prod_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_out_prod_context *       pctx    = (const struct htp_out_prod_context *) data;
    const struct htp_out_prod_kernel_params * kparams = pctx->kparams;
    const struct htp_out_prod_vtcm_layout *   L       = &pctx->layout;
    const struct htp_ops_context *            octx    = pctx->octx;
    const struct htp_tensor *                 src0    = octx->src[0];
    const struct htp_tensor *                 dst     = octx->dst;

    const uint32_t job0 = pctx->job_start + pctx->jobs_per_hvx * ith;
    const uint32_t job1 = MIN(job0 + pctx->jobs_per_hvx, pctx->job_start + pctx->n_jobs);

    uint8_t *    vtcm       = octx->ctx->vtcm_base + ith * L->bytes_per_hvx;
    uint8_t *    vtcm_dst   = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_dst);
    HVX_Vector * vtcm_panel = VTCM_LAYOUT_PTR(HVX_Vector, vtcm, L->off_panel);
    uint8_t *    vtcm_src0[2];
    uint8_t *    vtcm_raw[2];
    uint8_t *    vtcm_src1[2];
    for (uint32_t i = 0; i < 2; ++i) {
        vtcm_src0[i] = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_src0 + i * L->src0_bytes);
        vtcm_raw[i]  = pctx->src0_tiled ? VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_src0_raw + i * L->src0_raw_bytes) : vtcm_src0[i];
        vtcm_src1[i] = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_src1 + i * L->src1_bytes);
    }

    const uint32_t ne01          = src0->ne[1];
    const uint32_t k_block       = kparams->k_block;
    const size_t   raw_row_bytes = (size_t) (kparams->tile_cols / HTP_TENSOR_TILE_N_COLS) * HTP_TENSOR_TILE_SIZE_F16;
    const size_t   r_stride      = kparams->src1_trans ? L->src1_row_bytes : sizeof(float);
    const size_t   k_stride      = kparams->src1_trans ? sizeof(float) : L->src1_row_bytes;

    dma_queue *               dma_q = th->dma_q;
    struct htp_thread_trace * tr    = th->trace;

    for (uint32_t ijob = job0; ijob < job1; ++ijob) {
        const struct out_prod_job job  = out_prod_get_job(pctx, ijob);
        const uint32_t            nvec = (job.ncols + VLEN_FP32 - 1) / VLEN_FP32;

        uint32_t k_push = 0;
        for (uint32_t i = 0; i < 2 && k_push < ne01; ++i, k_push += k_block) {
            out_prod_push_block(dma_q, pctx, &job, vtcm_raw[i], vtcm_src1[i], k_push, MIN(k_block, ne01 - k_push));
        }

        out_prod_clear(vtcm_dst, L->row_bytes * hex_round_up(job.nrows, HTP_OUT_PROD_MR));

        uint32_t slot = 0;
        for (uint32_t k0 = 0; k0 < ne01; k0 += k_block, slot ^= 1) {
            const uint32_t nk = MIN(k_block, ne01 - k0);

            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ijob);

            uint8_t * a = vtcm_src0[slot];
            if (pctx->src0_tiled) {
                out_prod_untile_f16(a, vtcm_raw[slot], L->row_bytes, raw_row_bytes, nvec, nk);
            } else if (src0->type == HTP_TYPE_F16) {
                out_prod_widen_f16(a, L->row_bytes, nvec, nk);
            }

            for (uint32_t r = 0; r < job.nrows; r += HTP_OUT_PROD_MR) {
                out_prod_pack_panel(vtcm_panel, vtcm_src1[slot] + r * r_stride, r_stride, k_stride, job.nrows - r, nk);
                out_prod_panel_f32(vtcm_dst + r * L->row_bytes, a, vtcm_panel, L->row_bytes, nvec, nk);
            }

            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ijob);

            if (k_push < ne01) {
                out_prod_push_block(dma_q, pctx, &job, vtcm_raw[slot], vtcm_src1[slot], k_push, MIN(k_block, ne01 - k_push));
                k_push += k_block;
            }
        }

        dma_queue_push(dma_q, dma_make_data(job.dst, vtcm_dst), dst->nb[1], L->row_bytes, job.ncols * sizeof(float), job.nrows);
        dma_queue_pop(dma_q);
    }

    FARF(HIGH, "out-prod %d/%d: %ux%ux%ux%u jobs %u:%u\n", ith, nth, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], job0, job1);
}

int op_out_prod(struct htp_ops_context * octx) {
    const struct htp_tensor *                 src0    = octx->src[0];
    const struct htp_tensor *                 src1    = octx->src[1];
    const struct htp_tensor *                 dst     = octx->dst;
    const struct htp_out_prod_kernel_params * kparams = (const struct htp_out_prod_kernel_params *) octx->kernel_params;

    if ((src0->type != HTP_TYPE_F32 && src0->type != HTP_TYPE_F16) || src1->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_out_prod_context pctx = {
        .octx       = octx,
        .kparams    = kparams,
        .src0_tiled = htp_tensor_is_tiled(src0),
        .job_start  = 0,
        .n_jobs     = kparams->n_jobs,
    };

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(kparams->n_jobs, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        pctx.job_start = range.start;
        pctx.n_jobs    = range.count;
    }

    if (pctx.n_jobs == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN(kparams->n_hvx, pctx.n_jobs))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    htp_out_prod_vtcm_layout_build(&pctx.layout, kparams->tile_rows, kparams->tile_cols, kparams->k_block, pctx.src0_tiled, kparams->src1_trans);
    pctx.jobs_per_hvx = fastdiv(pctx.n_jobs + octx->n_hvx - 1, &octx->n_hvx_div);

    work_queue_run(octx->ctx->hvx_queue, out_prod_thread, &pctx, octx->n_hvx);

    return HTP_STATUS_OK;
}
