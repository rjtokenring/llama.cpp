#include <HAP_farf.h>
#include <math.h>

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
#include "hvx-exp.h"
#include "hvx-reduce.h"
#include "cross-entropy-ops.h"

struct cross_entropy_context {
    struct htp_ops_context *                       octx;
    const struct htp_cross_entropy_kernel_params * kparams;
    const struct htp_tensor *                      logits;
    const struct htp_tensor *                      labels;
    uint8_t *                                      vtcm_threads;
    struct htp_cross_entropy_vtcm_layout           layout;
    uint32_t                                       row_start;
    uint32_t                                       n_rows;
    uint32_t                                       rows_per_hvx;
    float                                          scale; // of the gradient
    float                                          loss[HTP_MAX_NTHREADS];
};

struct cross_entropy_sums {
    float max;
    float exp;    // sum of exp(x - max)
    float label;  // sum of the labels
    float logits; // sum of label * (x - max)
};

static inline HVX_Vector cross_entropy_madd(HVX_Vector y, HVX_Vector r, float c) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(y, r), hvx_vec_splat_f32(c)));
}

// exp(x) for x <= 0, less registers than hvx_vec_exp_f32 so that the loops can be unrolled without spills
static inline HVX_Vector cross_entropy_exp(HVX_Vector x) {
    // x = k * ln(2) + r, the conversion truncates and x is not positive, so -0.5 rounds to the nearest k
    const HVX_Vector k  = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x, Q6_V_vsplat_R(EXP_LOG2E)), hvx_vec_splat_f32(-0.5f))));
    const HVX_Vector kl = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(k), Q6_V_vsplat_R(EXP_LOGN2));
    const HVX_Vector r  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(x, Q6_V_vzero()), kl));

    HVX_Vector y = cross_entropy_madd(hvx_vec_splat_f32(1.0f / 720.0f), r, 1.0f / 120.0f);
    y = cross_entropy_madd(y, r, 1.0f / 24.0f);
    y = cross_entropy_madd(y, r, 1.0f / 6.0f);
    y = cross_entropy_madd(y, r, 0.5f);
    y = cross_entropy_madd(y, r, 1.0f);
    y = cross_entropy_madd(y, r, 1.0f);

    // below -87 the exponent is out of range
    return Q6_V_vand_QV(Q6_Q_vcmp_gt_VsfVsf(x, hvx_vec_splat_f32(-87.0f)), Q6_Vw_vaslacc_VwVwR(y, k, IEEE_VSF_MANTLEN));
}

static void __attribute__((noinline)) cross_entropy_sums_f32(struct cross_entropy_sums * sums, const HVX_Vector * restrict x, const HVX_Vector * restrict l, uint32_t n) {
    const float      max     = hvx_reduce_max_f32_a((const uint8_t *) x, n);
    const HVX_Vector vmax    = hvx_vec_splat_f32(max);
    HVX_Vector       sum_exp = Q6_V_vzero();
    HVX_Vector       sum_l   = Q6_V_vzero();
    HVX_Vector       sum_x   = Q6_V_vzero();

    uint32_t i = 0;
    #pragma unroll(2)
    for (; i < n / VLEN_FP32; ++i) {
        const HVX_Vector v = hvx_vec_sub_f32_f32(x[i], vmax);
        sum_x   = hvx_vec_add_f32_f32(sum_x, hvx_vec_mul_f32_f32(l[i], v));
        sum_l   = hvx_vec_add_f32_f32(sum_l, l[i]);
        sum_exp = hvx_vec_add_f32_f32(sum_exp, cross_entropy_exp(v));
    }
    if (n % VLEN_FP32) {
        const HVX_VectorPred q = Q6_Q_vsetq_R((n % VLEN_FP32) * sizeof(float));
        const HVX_Vector     v = Q6_V_vand_QV(q, hvx_vec_sub_f32_f32(x[i], vmax));
        const HVX_Vector     w = Q6_V_vand_QV(q, l[i]);
        sum_x   = hvx_vec_add_f32_f32(sum_x, hvx_vec_mul_f32_f32(w, v));
        sum_l   = hvx_vec_add_f32_f32(sum_l, w);
        sum_exp = hvx_vec_add_f32_f32(sum_exp, Q6_V_vand_QV(q, cross_entropy_exp(v)));
    }
    sums->max    = max;
    sums->exp    = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(sum_exp));
    sums->label  = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(sum_l));
    sums->logits = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(sum_x));
}

// x = exp(x - max)
static void __attribute__((noinline)) cross_entropy_exp_f32(HVX_Vector * restrict x, uint32_t n, float * max, float * sum_exp) {
    *max = hvx_reduce_max_f32_a((const uint8_t *) x, n);

    const HVX_Vector vmax = hvx_vec_splat_f32(*max);
    HVX_Vector       sum  = Q6_V_vzero();

    uint32_t i = 0;
    #pragma nounroll
    for (; i < n / VLEN_FP32; ++i) {
        const HVX_Vector v = cross_entropy_exp(hvx_vec_sub_f32_f32(x[i], vmax));
        sum  = hvx_vec_add_f32_f32(sum, v);
        x[i] = v;
    }
    if (n % VLEN_FP32) {
        const HVX_VectorPred q = Q6_Q_vsetq_R((n % VLEN_FP32) * sizeof(float));
        const HVX_Vector     v = Q6_V_vand_QV(q, cross_entropy_exp(Q6_V_vand_QV(q, hvx_vec_sub_f32_f32(x[i], vmax))));
        sum  = hvx_vec_add_f32_f32(sum, v);
        x[i] = v;
    }
    *sum_exp = hvx_vec_get_f32(hvx_vec_reduce_sum_f32(sum));
}

// x = (x * norm - l) * scale
static void __attribute__((noinline)) cross_entropy_grad_f32(HVX_Vector * restrict x, const HVX_Vector * restrict l, uint32_t n, float norm, float scale) {
    const HVX_Vector vnorm  = hvx_vec_splat_f32(norm);
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);
    for (uint32_t i = 0; i < (n + VLEN_FP32 - 1) / VLEN_FP32; ++i) {
        x[i] = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(x[i], vnorm), l[i]), vscale);
    }
}

static inline uint32_t cross_entropy_chunk_elems(const struct cross_entropy_context * cctx, uint32_t c) {
    const uint32_t start = c * cctx->kparams->chunk_elems;
    const uint32_t nc    = cctx->logits->ne[0];
    return start < nc ? MIN(cctx->kparams->chunk_elems, nc - start) : 0;
}

static inline dma_addr_t cross_entropy_addr(const struct cross_entropy_context * cctx, const struct htp_tensor * t, uint32_t row, uint32_t c) {
    const uint32_t i1 = row % t->ne[1];
    const uint32_t i2 = (row / t->ne[1]) % t->ne[2];
    const uint32_t i3 = row / (t->ne[1] * t->ne[2]);
    return t->data + (size_t) i3 * t->nb[3] + (size_t) i2 * t->nb[2] + (size_t) i1 * t->nb[1] + (size_t) c * cctx->layout.chunk_bytes;
}

// With 0 elements the descriptor is already done, so each step has the same number of pops
static inline void cross_entropy_push(dma_queue * q, dma_addr_t dst, dma_addr_t src, uint32_t n_elems) {
    const size_t bytes = (size_t) n_elems * sizeof(float);
    dma_queue_push(q, dma_make_data(dst, src), bytes, bytes, bytes, n_elems ? 1 : 0);
}

static void cross_entropy_loss_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct cross_entropy_context *               cctx = (struct cross_entropy_context *) data;
    const struct htp_cross_entropy_vtcm_layout * L    = &cctx->layout;
    const uint32_t                               nch  = cctx->kparams->n_chunks;

    const uint32_t r0 = cctx->row_start + cctx->rows_per_hvx * ith;
    const uint32_t r1 = MIN(r0 + cctx->rows_per_hvx, cctx->row_start + cctx->n_rows);
    uint8_t *      vtcm = cctx->vtcm_threads + ith * L->bytes_per_hvx;
    dma_queue *    q    = th->dma_q;

    float loss = 0.0f;
    float row_max = 0.0f, row_exp = 0.0f, row_label = 0.0f, row_logits = 0.0f;

    const uint32_t n_steps = r0 < r1 ? (r1 - r0) * nch : 0;
    uint32_t       pushed  = 0;
    for (uint32_t s = 0; s < n_steps; ++s) {
        for (; pushed < MIN(s + 2, n_steps); ++pushed) {
            const uint32_t row = r0 + pushed / nch;
            const uint32_t c   = pushed % nch;
            const uint32_t n   = cross_entropy_chunk_elems(cctx, c);
            cross_entropy_push(q, (dma_addr_t) (vtcm + L->off_logits + (pushed & 1) * L->chunk_bytes), cross_entropy_addr(cctx, cctx->logits, row, c), n);
            cross_entropy_push(q, (dma_addr_t) (vtcm + L->off_labels + (pushed & 1) * L->chunk_bytes), cross_entropy_addr(cctx, cctx->labels, row, c), n);
        }
        dma_queue_pop(q);
        dma_queue_pop(q);

        const uint8_t * x = vtcm + L->off_logits + (s & 1) * L->chunk_bytes;
        const uint8_t * l = vtcm + L->off_labels + (s & 1) * L->chunk_bytes;
        const uint32_t  c = s % nch;
        const uint32_t  n = cross_entropy_chunk_elems(cctx, c);

        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) s);
        struct cross_entropy_sums sums;
        cross_entropy_sums_f32(&sums, (const HVX_Vector *) x, (const HVX_Vector *) l, n);

        // change both parts to the same max
        if (c == 0) {
            row_max    = sums.max;
            row_exp    = sums.exp;
            row_label  = sums.label;
            row_logits = sums.logits;
        } else {
            const float new_max = MAX(row_max, sums.max);
            row_exp     = row_exp * expf(row_max - new_max) + sums.exp * expf(sums.max - new_max);
            row_logits += row_label * (row_max - new_max) + sums.logits + sums.label * (sums.max - new_max);
            row_label  += sums.label;
            row_max     = new_max;
        }
        if (c == nch - 1) {
            loss += row_label * logf(row_exp) - row_logits;
        }
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) s);
    }
    cctx->loss[ith] = loss;
}

// Step s handles the chunk c = s % n_chunks of two rows: the gradient of the row before, and exp of the current row
static void cross_entropy_push_step(const struct cross_entropy_context * cctx, dma_queue * q, uint8_t * vtcm, uint32_t r0, uint32_t n_rows, uint32_t s) {
    const struct htp_cross_entropy_vtcm_layout * L = &cctx->layout;
    const uint32_t r = s / cctx->kparams->n_chunks;
    const uint32_t c = s % cctx->kparams->n_chunks;
    const uint32_t n = cross_entropy_chunk_elems(cctx, c);

    cross_entropy_push(q, (dma_addr_t) (vtcm + L->off_labels + (s & 1) * L->chunk_bytes),
                       cross_entropy_addr(cctx, cctx->labels, r0 + (r > 0 ? r - 1 : 0), c), r > 0 ? n : 0);
    cross_entropy_push(q, (dma_addr_t) (vtcm + L->off_logits + (r & 1) * L->logits_bytes + c * L->chunk_bytes),
                       cross_entropy_addr(cctx, cctx->logits, r0 + MIN(r, n_rows - 1), c), r < n_rows ? n : 0);
}

static void cross_entropy_back_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct cross_entropy_context *         cctx = (const struct cross_entropy_context *) data;
    const struct htp_cross_entropy_vtcm_layout * L    = &cctx->layout;
    const struct htp_tensor *                    dst  = cctx->octx->dst;
    const uint32_t                               nch  = cctx->kparams->n_chunks;

    const uint32_t r0 = cctx->row_start + cctx->rows_per_hvx * ith;
    const uint32_t r1 = MIN(r0 + cctx->rows_per_hvx, cctx->row_start + cctx->n_rows);
    if (r0 >= r1) {
        return;
    }

    const uint32_t n_rows = r1 - r0;
    uint8_t *      vtcm   = cctx->vtcm_threads + ith * L->bytes_per_hvx;
    dma_queue *    q      = th->dma_q;

    float max[2][HTP_CROSS_ENTROPY_MAX_CHUNKS];
    float sum[2][HTP_CROSS_ENTROPY_MAX_CHUNKS];
    float norm[HTP_CROSS_ENTROPY_MAX_CHUNKS];

    // DMA order: inputs of s, output of s - 1, inputs of s + 1, ...
    // With 4 or more chunks the output of a row is popped before the push of new logits in the same place.
    const uint32_t n_steps = (n_rows + 1) * nch;
    cross_entropy_push_step(cctx, q, vtcm, r0, n_rows, 0);
    cross_entropy_push_step(cctx, q, vtcm, r0, n_rows, 1);

    for (uint32_t s = 0; s < n_steps; ++s) {
        if (s >= 2) {
            dma_queue_pop(q);
        }
        dma_queue_pop(q);
        dma_queue_pop(q);

        const uint32_t r = s / nch;
        const uint32_t c = s % nch;
        const uint32_t n = cross_entropy_chunk_elems(cctx, c);

        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) s);
        if (r > 0) {
            const uint32_t p = (r - 1) & 1;
            if (c == 0) {
                float row_max = max[p][0];
                float row_sum = 0.0f;
                for (uint32_t i = 1; i < nch; ++i) {
                    row_max = MAX(row_max, max[p][i]);
                }
                for (uint32_t i = 0; i < nch; ++i) {
                    norm[i]  = expf(max[p][i] - row_max);
                    row_sum += sum[p][i] * norm[i];
                }
                for (uint32_t i = 0; i < nch; ++i) {
                    norm[i] /= row_sum;
                }
            }
            uint8_t * x = vtcm + L->off_logits + p * L->logits_bytes + c * L->chunk_bytes;
            cross_entropy_grad_f32((HVX_Vector *) x, (const HVX_Vector *) (vtcm + L->off_labels + (s & 1) * L->chunk_bytes), n, norm[c], cctx->scale);
            cross_entropy_push(q, cross_entropy_addr(cctx, dst, r0 + r - 1, c), (dma_addr_t) x, n);
        } else {
            cross_entropy_push(q, dst->data, (dma_addr_t) vtcm, 0);
        }
        if (r < n_rows) {
            uint8_t * x = vtcm + L->off_logits + (r & 1) * L->logits_bytes + c * L->chunk_bytes;
            if (n) {
                cross_entropy_exp_f32((HVX_Vector *) x, n, &max[r & 1][c], &sum[r & 1][c]);
            } else {
                max[r & 1][c] = -INFINITY;
                sum[r & 1][c] = 0.0f;
            }
        }
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_COMP, (uint16_t) s);

        if (s + 2 < n_steps) {
            cross_entropy_push_step(cctx, q, vtcm, r0, n_rows, s + 2);
        }
    }
    dma_queue_flush(q);
}

int op_cross_entropy(struct htp_ops_context * octx) {
    const struct htp_cross_entropy_kernel_params * kparams = (const struct htp_cross_entropy_kernel_params *) octx->kernel_params;
    const bool                                     back    = octx->op == HTP_OP_CROSS_ENTROPY_LOSS_BACK;

    struct cross_entropy_context cctx = {
        .octx      = octx,
        .kparams   = kparams,
        .logits    = octx->src[back ? 1 : 0],
        .labels    = octx->src[back ? 2 : 1],
        .row_start = 0,
    };

    if (cctx.logits->type != HTP_TYPE_F32 || cctx.labels->type != HTP_TYPE_F32 || htp_tensor_is_tiled(cctx.logits) || htp_tensor_is_tiled(cctx.labels)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t nr = cctx.logits->ne[1] * cctx.logits->ne[2] * cctx.logits->ne[3];
    cctx.n_rows = nr;
    if (octx->ctx->mdev.count > 1) {
        if (back) {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(nr, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            cctx.row_start = range.start;
            cctx.n_rows    = range.count;
        } else if (octx->ctx->mdev.idx > 0) {
            return HTP_STATUS_OK;
        }
    }
    if (cctx.n_rows == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN(kparams->n_hvx, cctx.n_rows))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    htp_cross_entropy_vtcm_layout_build(&cctx.layout, kparams->n_chunks, kparams->chunk_elems, back, octx->n_hvx);
    cctx.rows_per_hvx = fastdiv(cctx.n_rows + octx->n_hvx - 1, &octx->n_hvx_div);
    cctx.vtcm_threads = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, cctx.layout.off_threads);
    float * scalar    = VTCM_LAYOUT_PTR(float, octx->ctx->vtcm_base, cctx.layout.off_scalar);

    if (back) {
        dma_sync_read(octx->ctx->dma[0], scalar, octx->src[0]->data, sizeof(float));
        cctx.scale = scalar[0] / (float) nr;
        work_queue_run(octx->ctx->hvx_queue, cross_entropy_back_thread, &cctx, octx->n_hvx);
        return HTP_STATUS_OK;
    }

    work_queue_run(octx->ctx->hvx_queue, cross_entropy_loss_thread, &cctx, octx->n_hvx);

    float loss = 0.0f;
    for (uint32_t i = 0; i < octx->n_hvx; ++i) {
        loss += cctx.loss[i];
    }
    scalar[0] = loss / (float) nr;
    dma_sync_write(octx->ctx->dma[0], octx->dst->data, scalar, sizeof(float));

    return HTP_STATUS_OK;
}
