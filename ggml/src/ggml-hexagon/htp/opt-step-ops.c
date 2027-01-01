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
#include "hvx-inverse.h"
#include "hvx-sqrt.h"
#include "opt-step-ops.h"

enum {
    OPT_STEP_W = 0,
    OPT_STEP_G,
    OPT_STEP_M,
    OPT_STEP_V,
};

struct htp_opt_step_context {
    struct htp_ops_context *                  octx;
    const struct htp_opt_step_kernel_params * kparams;
    const float *                             params;
    uint8_t *                                 vtcm_chunks;
    struct htp_opt_step_vtcm_layout           layout;
    uint32_t                                  n_tensors;
    uint32_t                                  chunk_start;
    uint32_t                                  n_chunks;
    uint32_t                                  chunks_per_hvx;
};

static void __attribute__((noinline)) opt_step_adamw_f32(
    HVX_Vector * restrict       w,
    const HVX_Vector * restrict g,
    HVX_Vector * restrict       m,
    HVX_Vector * restrict       v,
    const float *               params,
    uint32_t                    nvec
) {
    const float alpha  = params[0];
    const float beta1  = params[1];
    const float beta2  = params[2];
    const float eps    = params[3];
    const float wd     = params[4];
    const float beta1h = params[5];
    const float beta2h = params[6];

    const HVX_Vector v_beta1  = hvx_vec_splat_f32(beta1);
    const HVX_Vector v_beta1c = hvx_vec_splat_f32(1.0f - beta1);
    const HVX_Vector v_beta2  = hvx_vec_splat_f32(beta2);
    const HVX_Vector v_beta2c = hvx_vec_splat_f32(1.0f - beta2);
    const HVX_Vector v_beta2h = hvx_vec_splat_f32(beta2h);
    const HVX_Vector v_eps    = hvx_vec_splat_f32(eps);
    const HVX_Vector v_keep   = hvx_vec_splat_f32(1.0f - alpha * wd);
    const HVX_Vector v_alpha  = hvx_vec_splat_f32(alpha * beta1h);

    for (uint32_t i = 0; i < nvec; ++i) {
        const HVX_Vector vg = g[i];
        const HVX_Vector vm = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(m[i], v_beta1), hvx_vec_mul_f32_f32(vg, v_beta1c));
        const HVX_Vector vv = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(v[i], v_beta2), hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vg, vg), v_beta2c));
        m[i] = vm;
        v[i] = vv;

        // sqrt(x) = x * rsqrt(x), also right for x = 0 since rsqrt(0) is finite
        const HVX_Vector vh    = hvx_vec_mul_f32_f32(vv, v_beta2h);
        const HVX_Vector denom = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vh, hvx_vec_rsqrt_f32(vh)), v_eps);
        const HVX_Vector step  = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(vm, v_alpha), hvx_vec_inverse_f32(denom));
        w[i] = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(w[i], v_keep), step);
    }
}

static void __attribute__((noinline)) opt_step_sgd_f32(
    HVX_Vector * restrict       w,
    const HVX_Vector * restrict g,
    const float *               params,
    uint32_t                    nvec
) {
    const float alpha = params[0];
    const float wd    = params[1];

    const HVX_Vector v_alpha = hvx_vec_splat_f32(alpha);
    const HVX_Vector v_keep  = hvx_vec_splat_f32(1.0f - alpha * wd);

    for (uint32_t i = 0; i < nvec; ++i) {
        w[i] = hvx_vec_sub_f32_f32(hvx_vec_mul_f32_f32(w[i], v_keep), hvx_vec_mul_f32_f32(g[i], v_alpha));
    }
}

static inline uint8_t * opt_step_spad(const struct htp_opt_step_context * sctx, uint32_t ith, uint32_t chunk, uint32_t tensor) {
    return sctx->vtcm_chunks + ith * sctx->layout.bytes_per_hvx + ((chunk % HTP_OPT_STEP_N_SLOTS) * sctx->n_tensors + tensor) * sctx->layout.chunk_bytes;
}

static inline uint32_t opt_step_chunk_bytes(const struct htp_opt_step_kernel_params * kparams, uint32_t chunk) {
    return MIN(kparams->chunk_elems, kparams->n_elems - chunk * kparams->chunk_elems) * sizeof(float);
}

static void opt_step_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct htp_opt_step_context *       sctx        = (const struct htp_opt_step_context *) data;
    const struct htp_opt_step_kernel_params * kparams     = sctx->kparams;
    const struct htp_ops_context *            octx        = sctx->octx;
    const size_t                              chunk_bytes = sctx->layout.chunk_bytes;
    const uint32_t                            n_tensors   = sctx->n_tensors;
    const uint32_t                            n_out       = n_tensors - 1; // all but the grad

    const uint32_t c0 = sctx->chunk_start + sctx->chunks_per_hvx * ith;
    const uint32_t c1 = MIN(c0 + sctx->chunks_per_hvx, sctx->chunk_start + sctx->n_chunks);

    dma_queue *               dma_q = th->dma_q;
    struct htp_thread_trace * tr    = th->trace;

    // DMA order: inputs of c, outputs of c - 1, inputs of c + 1, ...
    // A slot is used again two chunks later, after the pop of its outputs.
    uint32_t c_push = c0;
    for (uint32_t c = c0; c < c1; ++c) {
        for (; c_push < c1 && c_push < c + 2; ++c_push) {
            const uint32_t bytes = opt_step_chunk_bytes(kparams, c_push);
            for (uint32_t t = 0; t < n_tensors; ++t) {
                dma_queue_push(dma_q, dma_make_data(opt_step_spad(sctx, ith, c_push, t), octx->src[t]->data + (size_t) c_push * chunk_bytes), bytes, bytes, bytes, 1);
            }
        }
        for (uint32_t t = 0; t < n_tensors; ++t) {
            dma_queue_pop(dma_q);
        }

        const uint32_t bytes = opt_step_chunk_bytes(kparams, c);
        const uint32_t nvec  = (bytes + VLEN - 1) / VLEN;
        HVX_Vector *   w     = (HVX_Vector *) opt_step_spad(sctx, ith, c, OPT_STEP_W);
        HVX_Vector *   g     = (HVX_Vector *) opt_step_spad(sctx, ith, c, OPT_STEP_G);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);
        if (octx->op == HTP_OP_OPT_STEP_ADAMW) {
            opt_step_adamw_f32(w, g, (HVX_Vector *) opt_step_spad(sctx, ith, c, OPT_STEP_M), (HVX_Vector *) opt_step_spad(sctx, ith, c, OPT_STEP_V), sctx->params, nvec);
        } else {
            opt_step_sgd_f32(w, g, sctx->params, nvec);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) c);

        for (uint32_t t = 0; t < n_tensors; ++t) {
            if (t != OPT_STEP_G) {
                dma_queue_push(dma_q, dma_make_data(octx->src[t]->data + (size_t) c * chunk_bytes, opt_step_spad(sctx, ith, c, t)), bytes, bytes, bytes, 1);
            }
        }
        if (c > c0) {
            for (uint32_t t = 0; t < n_out; ++t) {
                dma_queue_pop(dma_q);
            }
        }
    }
    dma_queue_flush(dma_q);

    FARF(HIGH, "opt-step %u/%u: elems %u chunks %u:%u\n", ith, nth, kparams->n_elems, c0, c1);
}

int op_opt_step(struct htp_ops_context * octx) {
    const struct htp_opt_step_kernel_params * kparams   = (const struct htp_opt_step_kernel_params *) octx->kernel_params;
    const uint32_t                            n_tensors = octx->op == HTP_OP_OPT_STEP_ADAMW ? 4 : 2;
    const struct htp_tensor *                 params    = octx->src[n_tensors];

    for (uint32_t t = 0; t < n_tensors; ++t) {
        if (octx->src[t]->type != HTP_TYPE_F32 || htp_tensor_is_tiled(octx->src[t])) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    struct htp_opt_step_context sctx = {
        .octx        = octx,
        .kparams     = kparams,
        .n_tensors   = n_tensors,
        .chunk_start = 0,
        .n_chunks    = kparams->n_chunks,
    };

    if (octx->ctx->mdev.count > 1) {
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(kparams->n_chunks, 1, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        sctx.chunk_start = range.start;
        sctx.n_chunks    = range.count;
    }

    if (sctx.n_chunks == 0) {
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_hvx(octx, MIN(kparams->n_hvx, sctx.n_chunks))) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    htp_opt_step_vtcm_layout_build(&sctx.layout, kparams->chunk_elems, n_tensors, octx->n_hvx);
    sctx.chunks_per_hvx = fastdiv(sctx.n_chunks + octx->n_hvx - 1, &octx->n_hvx_div);
    sctx.vtcm_chunks    = VTCM_LAYOUT_PTR(uint8_t, octx->ctx->vtcm_base, sctx.layout.off_chunks);
    sctx.params         = VTCM_LAYOUT_PTR(const float, octx->ctx->vtcm_base, sctx.layout.off_params);
    dma_sync_read(octx->ctx->dma[0], (void *) sctx.params, params->data, params->ne[0] * sizeof(float));

    work_queue_run(octx->ctx->hvx_queue, opt_step_thread, &sctx, octx->n_hvx);

    return HTP_STATUS_OK;
}
