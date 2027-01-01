#include <HAP_farf.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "dma-pipeline.h"
#include "dma-queue.h"
#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hvx-types.h"
#include "hvx-utils.h"
#include "hvx-inverse.h"
#include "hvx-reduce.h"
#include "hvx-sigmoid.h"
#include "hvx-sqrt.h"
#include "unary-back-ops.h"

typedef void (*unary_back_row_fn_t)(HVX_Vector * restrict dst, const HVX_Vector * restrict grad, const HVX_Vector * restrict x, uint32_t n, float eps);

struct unary_back_context {
    struct htp_ops_context *                    octx;
    const struct htp_unary_back_kernel_params * kparams;
    unary_back_row_fn_t                         row_fn;
    struct htp_unary_back_vtcm_layout           layout;
    uint32_t                                    row_start;
    uint32_t                                    n_rows;
    uint32_t                                    rows_per_hvx;
};

struct unary_back_pipe_state {
    const struct unary_back_context * uctx;
    uint32_t                          row;
    uint32_t                          row_end;
};

// grad * s * (1 + x * (1 - s)), s = sigmoid(x)
static void __attribute__((noinline)) silu_back_row_f32(HVX_Vector * restrict dst, const HVX_Vector * restrict grad, const HVX_Vector * restrict x, uint32_t n, float eps) {
    (void) eps;
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);
    const uint32_t   nvec    = (n + VLEN_FP32 - 1) / VLEN_FP32;

    for (uint32_t i = 0; i < nvec; i += 2) {
        const HVX_VectorPair s  = hvx_vec_fast_sigmoid_f32_guard_pair(x[i], x[i + 1], one, max_exp, min_exp);
        const HVX_Vector     s0 = Q6_V_lo_W(s);
        const HVX_Vector     s1 = Q6_V_hi_W(s);
        const HVX_Vector     d0 = hvx_vec_add_f32_f32(one, hvx_vec_mul_f32_f32(x[i + 0], hvx_vec_sub_f32_f32(one, s0)));
        const HVX_Vector     d1 = hvx_vec_add_f32_f32(one, hvx_vec_mul_f32_f32(x[i + 1], hvx_vec_sub_f32_f32(one, s1)));
        dst[i + 0] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(grad[i + 0], s0), d0);
        dst[i + 1] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(grad[i + 1], s1), d1);
    }
}

// (grad - x * sum(x * grad) / (sum(x * x) + eps * n)) / rms
static void __attribute__((noinline)) rms_norm_back_row_f32(HVX_Vector * restrict dst, const HVX_Vector * restrict grad, const HVX_Vector * restrict x, uint32_t n, float eps) {
    const uint32_t nvec = n / VLEN_FP32;
    const uint32_t nloe = n % VLEN_FP32;

    HVX_Vector sum_xx = Q6_V_vzero();
    HVX_Vector sum_xg = Q6_V_vzero();

    #pragma unroll(4)
    for (uint32_t i = 0; i < nvec; ++i) {
        sum_xx = Q6_Vqf32_vadd_Vqf32Vqf32(sum_xx, Q6_Vqf32_vmpy_VsfVsf(x[i], x[i]));
        sum_xg = Q6_Vqf32_vadd_Vqf32Vqf32(sum_xg, Q6_Vqf32_vmpy_VsfVsf(x[i], grad[i]));
    }
    if (nloe) {
        const HVX_Vector v = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * sizeof(float)), x[nvec]);
        const HVX_Vector g = Q6_V_vand_QV(Q6_Q_vsetq_R(nloe * sizeof(float)), grad[nvec]);
        sum_xx = Q6_Vqf32_vadd_Vqf32Vqf32(sum_xx, Q6_Vqf32_vmpy_VsfVsf(v, v));
        sum_xg = Q6_Vqf32_vadd_Vqf32Vqf32(sum_xg, Q6_Vqf32_vmpy_VsfVsf(v, g));
    }

    // the reduced values are in all lanes
    const HVX_Vector xx    = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_xx));
    const HVX_Vector xg    = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_xg));
    const HVX_Vector denom = hvx_vec_add_f32_f32(xx, hvx_vec_splat_f32(eps * n));
    const HVX_Vector rrms  = hvx_vec_rsqrt_f32(hvx_vec_mul_f32_f32(denom, hvx_vec_splat_f32(1.0f / n)));
    const HVX_Vector f     = hvx_vec_mul_f32_f32(xg, hvx_vec_inverse_f32(denom));

    #pragma unroll(4)
    for (uint32_t i = 0; i < nvec + (nloe ? 1 : 0); ++i) {
        dst[i] = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(grad[i], hvx_vec_mul_f32_f32(x[i], f)), rrms);
    }
}

static bool unary_back_next_task(void * ctx, struct dma_pipe_task * task) {
    struct unary_back_pipe_state * s = (struct unary_back_pipe_state *) ctx;
    if (s->row >= s->row_end) {
        return false;
    }
    task->row = s->row;
    task->len = MIN(s->uctx->kparams->block_rows, s->row_end - s->row);
    task->off = 0;
    task->aux = 0;
    s->row += task->len;
    return true;
}

static void unary_back_push_in(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * in0_spad, void * in1_spad) {
    const struct unary_back_context * uctx   = ((struct unary_back_pipe_state *) ctx)->uctx;
    const struct htp_tensor *         src0   = uctx->octx->src[0];
    const struct htp_tensor *         src1   = uctx->octx->src[1];
    const size_t                      row_sz = (size_t) src0->ne[0] * sizeof(float);
    dma_queue_push(dma_q, dma_make_data(in0_spad, src0->data + (size_t) task->row * src0->nb[1]), uctx->layout.row_bytes, src0->nb[1], row_sz, task->len);
    dma_queue_push(dma_q, dma_make_data(in1_spad, src1->data + (size_t) task->row * src1->nb[1]), uctx->layout.row_bytes, src1->nb[1], row_sz, task->len);
}

static void unary_back_compute(void * ctx, const struct dma_pipe_task * task, void * out_spad, void * in0_spad, void * in1_spad) {
    const struct unary_back_context * uctx = ((struct unary_back_pipe_state *) ctx)->uctx;
    for (uint32_t r = 0; r < task->len; ++r) {
        const size_t off = r * uctx->layout.row_bytes;
        uctx->row_fn((HVX_Vector *) ((uint8_t *) out_spad + off), (const HVX_Vector *) ((const uint8_t *) in0_spad + off), (const HVX_Vector *) ((const uint8_t *) in1_spad + off),
                     uctx->octx->dst->ne[0], uctx->kparams->eps);
    }
}

static void unary_back_push_out(dma_queue * dma_q, void * ctx, const struct dma_pipe_task * task, void * out_spad) {
    const struct unary_back_context * uctx = ((struct unary_back_pipe_state *) ctx)->uctx;
    const struct htp_tensor *         dst  = uctx->octx->dst;
    dma_queue_push(dma_q, dma_make_data(dst->data + (size_t) task->row * dst->nb[1], out_spad), dst->nb[1], uctx->layout.row_bytes, (size_t) dst->ne[0] * sizeof(float), task->len);
}

static void unary_back_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    const struct unary_back_context * uctx = (const struct unary_back_context *) data;
    const size_t                      size = uctx->layout.block_bytes;

    struct unary_back_pipe_state s = {
        .uctx = uctx,
        .row  = uctx->row_start + uctx->rows_per_hvx * ith,
    };
    s.row_end = MIN(s.row + uctx->rows_per_hvx, uctx->row_start + uctx->n_rows);

    uint8_t * vtcm       = (uint8_t *) uctx->octx->ctx->vtcm_base + ith * uctx->layout.bytes_per_hvx;
    void *    in0_buf[2] = { vtcm + 0 * size, vtcm + 1 * size };
    void *    in1_buf[2] = { vtcm + 2 * size, vtcm + 3 * size };
    void *    out_buf[2] = { vtcm + 4 * size, vtcm + 5 * size };

    dma_pipe_io2_run(th->dma_q, th->trace, &s, in0_buf, in1_buf, out_buf, unary_back_next_task, unary_back_push_in, unary_back_compute, unary_back_push_out);
}

int op_unary_back(struct htp_ops_context * octx) {
    const struct htp_unary_back_kernel_params * kparams = (const struct htp_unary_back_kernel_params *) octx->kernel_params;
    const struct htp_tensor *                   dst     = octx->dst;

    for (uint32_t i = 0; i < 2; ++i) {
        if (octx->src[i]->type != HTP_TYPE_F32 || htp_tensor_is_tiled(octx->src[i])) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    struct unary_back_context uctx = {
        .octx      = octx,
        .kparams   = kparams,
        .row_start = 0,
        .n_rows    = dst->ne[1] * dst->ne[2] * dst->ne[3],
    };

    switch (octx->op) {
        case HTP_OP_SILU_BACK:     uctx.row_fn = silu_back_row_f32;     break;
        case HTP_OP_RMS_NORM_BACK: uctx.row_fn = rms_norm_back_row_f32; break;
        default:                   return HTP_STATUS_NO_SUPPORT;
    }

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(uctx.n_rows, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        uctx.row_start = range.start;
        uctx.n_rows    = range.count;
    }
    if (uctx.n_rows == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN(kparams->n_hvx, uctx.n_rows))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    htp_unary_back_vtcm_layout_build(&uctx.layout, dst->ne[0], kparams->block_rows, octx->n_hvx);
    uctx.rows_per_hvx = fastdiv(uctx.n_rows + octx->n_hvx - 1, &octx->n_hvx_div);

    work_queue_run(octx->ctx->hvx_queue, unary_back_thread, &uctx, octx->n_hvx);

    return HTP_STATUS_OK;
}
