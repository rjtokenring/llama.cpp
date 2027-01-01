#include <HAP_farf.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "dma-queue.h"
#include "hex-common.h"
#include "hmx-queue.h"
#include "hmx-utils.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp-trace.h"
#include "htp-vtcm.h"
#include "hvx-reduce.h"
#include "hvx-types.h"
#include "hvx-utils.h"
#include "matmul-hmx-f16.h"
#include "out-prod-ops.h"

#define TILE_VECS (HMX_FP16_TILE_SIZE / VLEN)

// weight tiles for one call of the dequantizer
#define DEQUANT_TILES 4

struct out_prod_hmx_task {
    __fp16 *       output;
    const __fp16 * act;
    const __fp16 * wt;
    const void *   scales;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
};

struct out_prod_hmx_context {
    struct htp_ops_context *                  octx;
    const struct htp_out_prod_kernel_params * kparams;
    struct htp_out_prod_hmx_vtcm_layout       layout;
    bool                                      src0_tiled;
    bool                                      src0_quant;
    uint32_t                                  tile_k; // columns of a src0 tile
    uint32_t                                  nk;
    uint32_t                                  n_k_tiles;

    __fp16 *  vtcm_act[2];
    __fp16 *  vtcm_wt[2];
    __fp16 *  vtcm_out[2];
    uint8_t * vtcm_raw[2];
    uint8_t * vtcm_res[2];
    float *   vtcm_scale0[4]; // one value per dst column, a step prepares the next scales before the old ones are used
    float *   vtcm_scale1[4]; // one value per dst row
    uint8_t * vtcm_raw1[2];   // k blocks: src1 before the conversion
    uint8_t * vtcm_scratch;

    // current rows
    dma_addr_t src1;
    uint32_t   n_rows;

    // current step: a chunk of columns, or a block of k
    uint32_t pack_step;
    uint32_t pack_cols;
    uint32_t unpack_step;
    uint32_t unpack_cols;
    bool     unpack_add;

    // k blocks: current src0 columns, and the blocks to read at the end of the step
    dma_addr_t src0;
    uint32_t   n_cols;
    uint32_t   read_step;
    uint32_t   n_read;
    uint32_t   n_desc[HTP_MAX_NTHREADS][2];
};

// The parts must not change between steps, a thread waits for its own DMA
static inline void out_prod_part(uint32_t n, unsigned int nth, unsigned int ith, uint32_t * start, uint32_t * end) {
    const uint32_t per_hvx = (n + nth - 1) / nth;
    *start = MIN(per_hvx * ith, n);
    *end   = MIN(*start + per_hvx, n);
}

static void out_prod_hmx_worker(const htp_thread_t * th, void * data) {
    (void) th;
    const struct out_prod_hmx_task * task = (const struct out_prod_hmx_task *) data;

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) task->scales));

    const size_t dot_stride = (size_t) task->n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    __fp16 *     out        = task->output;

    for (uint32_t r = 0; r < task->n_row_tiles; ++r) {
        for (uint32_t c = 0; c < task->n_col_tiles; ++c) {
            const __fp16 * act = task->act + r * dot_stride;
            const __fp16 * wt  = task->wt + c * dot_stride;

            asm volatile(HMX_CLRACC_F16());
            for (uint32_t rem = task->n_dot_tiles; rem > 0;) {
                const uint32_t n_tiles = MIN(rem, 32);
                asm volatile(HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0") : : "r"(n_tiles * HMX_FP16_TILE_SIZE - 1), "r"(act), "r"(wt));
                act += n_tiles * HMX_FP16_TILE_N_ELMS;
                wt  += n_tiles * HMX_FP16_TILE_N_ELMS;
                rem -= n_tiles;
            }
            asm volatile(HMX_STORE_AFTER_F16("%0", "%1") : : "r"(out), "r"(0) : "memory");
            out += HMX_FP16_TILE_N_ELMS;
        }
    }
}

// Transpose a 32x32 tile, both tiles have interleaved row pairs.
// The first loop leaves in each group of 4 vectors the inputs of one step of the second loop.
static __attribute__((noinline)) void out_prod_transpose_tile(HVX_Vector * restrict dst, const HVX_Vector * restrict src) {
    for (uint32_t g = 0; g < 4; ++g) {
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(src[4 * g + 1], src[4 * g + 0], -4);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(src[4 * g + 3], src[4 * g + 2], -4);
        const HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
        const HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -8);
        dst[g + 0]  = Q6_V_lo_W(p02);
        dst[g + 8]  = Q6_V_lo_W(p13);
        dst[g + 4]  = Q6_V_hi_W(p02);
        dst[g + 12] = Q6_V_hi_W(p13);
    }
    for (uint32_t g = 0; g < 4; ++g) {
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(dst[1], dst[0], -16);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(dst[3], dst[2], -16);
        const HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -32);
        const HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -32);
        dst[0] = Q6_Vh_vshuff_Vh(Q6_V_lo_W(p02));
        dst[1] = Q6_Vh_vshuff_Vh(Q6_V_hi_W(p02));
        dst[2] = Q6_Vh_vshuff_Vh(Q6_V_lo_W(p13));
        dst[3] = Q6_Vh_vshuff_Vh(Q6_V_hi_W(p13));
        dst += 4;
    }
}

// Power of two scales: x * inv is less than 2 when x <= vmax
static inline HVX_Vector out_prod_scale(HVX_Vector vmax) {
    return Q6_V_vand_VV(vmax, Q6_V_vsplat_R(0x7f800000));
}
static inline HVX_Vector out_prod_scale_inv(HVX_Vector scale) {
    return Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7f000000), scale);
}

// Two rows of f32 to one vector with interleaved f16
static inline HVX_Vector out_prod_narrow(HVX_Vector r0, HVX_Vector r1, HVX_Vector inv0, HVX_Vector inv1) {
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(r1, inv1), Q6_Vqf32_vmpy_VsfVsf(r0, inv0)));
}

// 32 columns of f32 to a column of tiles, each column has its own scale
static __attribute__((noinline)) void out_prod_pack_cols_f32(
    HVX_Vector * restrict    tiles,
    HVX_Vector * restrict    scale,
    const uint8_t * restrict src,
    size_t                   stride,
    uint32_t                 nk,
    uint32_t                 n_k_tiles
) {
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t k = 0; k < nk; ++k) {
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, hvx_vec_abs_f32(hvx_vmem(src + k * stride)));
    }
    const HVX_Vector vscale = out_prod_scale(vmax);
    const HVX_Vector vinv   = out_prod_scale_inv(vscale);
    *scale = vscale;

    uint32_t k = 0;
    for (; k + 2 <= nk; k += 2) {
        *tiles++ = out_prod_narrow(hvx_vmem(src), hvx_vmem(src + stride), vinv, vinv);
        src += 2 * stride;
    }
    if (k < nk) {
        *tiles++ = out_prod_narrow(hvx_vmem(src), Q6_V_vzero(), vinv, vinv);
        k += 2;
    }
    for (; k < n_k_tiles * HMX_FP16_TILE_N_ROWS; k += 2) {
        *tiles++ = Q6_V_vzero();
    }
}

static __attribute__((noinline)) void out_prod_pack_cols_f16(
    HVX_Vector * restrict    tiles,
    const uint8_t * restrict src,
    size_t                   stride,
    uint32_t                 nk,
    uint32_t                 n_k_tiles
) {
    uint32_t k = 0;
    for (; k + 2 <= nk; k += 2) {
        *tiles++ = Q6_V_lo_W(Q6_W_vshuff_VVR(hvx_vmemu(src + stride), hvx_vmemu(src), -2));
        src += 2 * stride;
    }
    if (k < nk) {
        *tiles++ = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vzero(), hvx_vmemu(src), -2));
        k += 2;
    }
    for (; k < n_k_tiles * HMX_FP16_TILE_N_ROWS; k += 2) {
        *tiles++ = Q6_V_vzero();
    }
}

// Two rows of f32 to one row pair of n_k_tiles tiles, each row has its own scale
static __attribute__((noinline)) void out_prod_pack_row_pair(
    HVX_Vector * restrict    tiles,
    float * restrict         scale,
    const uint8_t * restrict src,
    size_t                   stride,
    uint32_t                 nk,
    uint32_t                 n_k_tiles
) {
    HVX_Vector * r0 = (HVX_Vector *) src;
    HVX_Vector * r1 = (HVX_Vector *) (src + stride);

    const uint32_t rem = nk % VLEN_FP32;
    if (rem) {
        const HVX_VectorPred q = Q6_Q_vsetq_R(rem * sizeof(float));
        r0[n_k_tiles - 1] = Q6_V_vand_QV(q, r0[n_k_tiles - 1]);
        r1[n_k_tiles - 1] = Q6_V_vand_QV(q, r1[n_k_tiles - 1]);
    }

    HVX_Vector max0 = Q6_V_vzero();
    HVX_Vector max1 = Q6_V_vzero();
    for (uint32_t t = 0; t < n_k_tiles; ++t) {
        max0 = Q6_Vsf_vmax_VsfVsf(max0, hvx_vec_abs_f32(r0[t]));
        max1 = Q6_Vsf_vmax_VsfVsf(max1, hvx_vec_abs_f32(r1[t]));
    }
    // the reduced value is in all lanes
    const HVX_Vector scale0 = out_prod_scale(hvx_vec_reduce_max_f32(max0));
    const HVX_Vector scale1 = out_prod_scale(hvx_vec_reduce_max_f32(max1));
    const HVX_Vector inv0   = out_prod_scale_inv(scale0);
    const HVX_Vector inv1   = out_prod_scale_inv(scale1);
    hvx_vec_store_u(scale + 0, sizeof(float), scale0);
    hvx_vec_store_u(scale + 1, sizeof(float), scale1);

    for (uint32_t t = 0; t < n_k_tiles; ++t) {
        tiles[t * TILE_VECS] = out_prod_narrow(r0[t], r1[t], inv0, inv1);
    }
}

// One row pair of tiles to two rows of f32
static __attribute__((noinline)) void out_prod_unpack_row_pair(
    uint8_t * restrict          dst,
    size_t                      stride,
    const HVX_Vector * restrict tiles,
    const HVX_Vector * restrict scale0,
    const float * restrict      scale1,
    uint32_t                    n_col_tiles,
    bool                        add
) {
    HVX_Vector * restrict d0 = (HVX_Vector *) dst;
    HVX_Vector * restrict d1 = (HVX_Vector *) (dst + stride);
    const HVX_Vector      s0 = hvx_vec_splat_f32(scale1[0]);
    const HVX_Vector      s1 = hvx_vec_splat_f32(scale1[1]);

    if (add) {
        for (uint32_t c = 0; c < n_col_tiles; ++c) {
            const HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(tiles[c * TILE_VECS]);
            const HVX_Vector     v = scale0[c];
            d0[c] = hvx_vec_add_f32_f32(d0[c], hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(p), v), s0));
            d1[c] = hvx_vec_add_f32_f32(d1[c], hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(p), v), s1));
        }
        return;
    }
    for (uint32_t c = 0; c < n_col_tiles; ++c) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32_shuff(tiles[c * TILE_VECS]);
        const HVX_Vector     v = scale0[c];
        d0[c] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_lo_W(p), v), s0);
        d1[c] = hvx_vec_mul_f32_f32(hvx_vec_mul_f32_f32(Q6_V_hi_W(p), v), s1);
    }
}

static __attribute__((noinline)) void out_prod_splat_ones(float * dst, uint32_t n) {
    hvx_splat_f32_a((uint8_t *) dst, 1.0f, n);
}

static inline void out_prod_pack_act_pair(const struct out_prod_hmx_context * hc, uint32_t step, const uint8_t * raw, size_t stride, uint32_t p) {
    const uint32_t row  = 2 * p;
    HVX_Vector *   tile = (HVX_Vector *) (hc->vtcm_act[step & 1] + (size_t) (p / TILE_VECS) * hc->n_k_tiles * HMX_FP16_TILE_N_ELMS);
    // with one row left, the second row is not written to dst
    out_prod_pack_row_pair(tile + p % TILE_VECS, hc->vtcm_scale1[step & 3] + row, raw, row + 1 < hc->n_rows ? stride : 0, hc->nk, hc->n_k_tiles);
}

static inline void out_prod_pack_act_tile(const struct out_prod_hmx_context * hc, uint32_t step, HVX_Vector * tmp, const uint8_t * raw, size_t stride, uint32_t t) {
    out_prod_pack_cols_f32(tmp, (HVX_Vector *) (hc->vtcm_scale1[step & 3] + t * HMX_FP16_TILE_N_ROWS), raw, stride, hc->nk, hc->n_k_tiles);

    HVX_Vector * tile = (HVX_Vector *) (hc->vtcm_act[step & 1] + (size_t) t * hc->n_k_tiles * HMX_FP16_TILE_N_ELMS);
    for (uint32_t kt = 0; kt < hc->n_k_tiles; ++kt) {
        out_prod_transpose_tile(tile + kt * TILE_VECS, tmp + kt * TILE_VECS);
    }
}

// src1 with rows of k values, as from a transpose: a unit is a pair of dst rows
static void out_prod_act_rows_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct out_prod_hmx_context * hc   = (const struct out_prod_hmx_context *) data;
    const struct htp_tensor *           src1 = hc->octx->src[1];

    const uint32_t n_pairs  = (hc->n_rows + 1) / 2;
    const uint32_t per_hvx  = (n_pairs + nth - 1) / nth;
    const uint32_t p0       = per_hvx * ith;
    const uint32_t p1       = MIN(p0 + per_hvx, n_pairs);
    const size_t   stride   = (size_t) hc->n_k_tiles * VLEN;
    const size_t   row_size = (size_t) hc->nk * sizeof(float);
    uint8_t *      scratch  = hc->vtcm_scratch + ith * hc->layout.scratch_bytes;

    if (p0 >= p1) {
        return;
    }

    htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) p0);
    for (uint32_t p = p0; p < MIN(p0 + 2, p1); ++p) {
        dma_queue_push(th->dma_q, dma_make_data(scratch + (p & 1) * 2 * stride, hc->src1 + (size_t) p * 2 * src1->nb[0]),
                       stride, src1->nb[0], row_size, MIN(2, hc->n_rows - 2 * p));
    }
    for (uint32_t p = p0; p < p1; ++p) {
        uint8_t * raw = scratch + (p & 1) * 2 * stride;
        dma_queue_pop(th->dma_q);

        out_prod_pack_act_pair(hc, 0, raw, stride, p);

        if (p + 2 < p1) {
            dma_queue_push(th->dma_q, dma_make_data(raw, hc->src1 + (size_t) (p + 2) * 2 * src1->nb[0]),
                           stride, src1->nb[0], row_size, MIN(2, hc->n_rows - 2 * (p + 2)));
        }
    }
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) p0);
}

static void out_prod_push_act_cols(const struct out_prod_hmx_context * hc, dma_queue * q, uint8_t * raw, uint32_t t) {
    const struct htp_tensor * src1  = hc->octx->src[1];
    const uint32_t            row   = t * HMX_FP16_TILE_N_ROWS;
    const uint32_t            nrows = MIN(hc->kparams->act_tiles * HMX_FP16_TILE_N_ROWS, hc->n_rows - row);
    dma_queue_push(q, dma_make_data(raw, hc->src1 + (size_t) row * sizeof(float)), (size_t) hc->kparams->act_tiles * VLEN, src1->nb[1],
                   nrows * sizeof(float), hc->nk);
}

// src1 with rows of dst row values: a unit is a tile of 32 dst rows, DMA reads act_tiles units
static void out_prod_act_cols_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct out_prod_hmx_context * hc = (const struct out_prod_hmx_context *) data;

    const uint32_t step    = hc->kparams->act_tiles;
    const uint32_t n_tiles = (hc->n_rows + HMX_FP16_TILE_N_ROWS - 1) / HMX_FP16_TILE_N_ROWS;
    const uint32_t per_hvx = (n_tiles + nth - 1) / nth;
    const uint32_t t0      = per_hvx * ith;
    const uint32_t t1      = MIN(t0 + per_hvx, n_tiles);

    const size_t stride   = (size_t) step * VLEN;
    const size_t raw_size = hc->nk * stride;
    uint8_t *    scratch  = hc->vtcm_scratch + ith * hc->layout.scratch_bytes;
    uint8_t *    raw[2]   = { scratch, scratch + raw_size };
    HVX_Vector * tmp      = (HVX_Vector *) (scratch + 2 * raw_size);

    for (uint32_t i = 0; i < 2 && t0 + i * step < t1; ++i) {
        out_prod_push_act_cols(hc, th->dma_q, raw[i], t0 + i * step);
    }
    for (uint32_t t = t0, slot = 0; t < t1; t += step, slot ^= 1) {
        dma_queue_pop(th->dma_q);

        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) t);
        for (uint32_t i = 0; i < MIN(step, t1 - t); ++i) {
            out_prod_pack_act_tile(hc, 0, tmp, raw[slot] + i * VLEN, stride, t + i);
        }
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) t);

        if (t + 2 * step < t1) {
            out_prod_push_act_cols(hc, th->dma_q, raw[slot], t + 2 * step);
        }
    }
}

// Each column of quantized tiles gives tile_k / 32 columns of fp16 tiles
static void out_prod_pack_quant(const struct out_prod_hmx_context * hc, unsigned int nth, unsigned int ith) {
    const uint32_t n_sub   = hc->tile_k / HMX_FP16_TILE_N_COLS;
    const int      type    = hc->octx->src[0]->type;
    const size_t   size    = htp_tensor_get_tile_padded_size(type);
    __fp16 *       tmp     = (__fp16 *) (hc->vtcm_scratch + ith * hc->layout.scratch_bytes);

    uint32_t c0, c1;
    out_prod_part(hc->pack_cols / hc->tile_k, nth, ith, &c0, &c1);

    for (uint32_t c = c0; c < c1; ++c) {
        const uint8_t * raw = hc->vtcm_raw[hc->pack_step & 1] + (size_t) c * hc->n_k_tiles * size;
        __fp16 *        wt  = hc->vtcm_wt[hc->pack_step & 1] + (size_t) c * n_sub * hc->n_k_tiles * HMX_FP16_TILE_N_ELMS;

        for (uint32_t kt = 0; kt < hc->n_k_tiles; kt += DEQUANT_TILES) {
            const uint32_t n = MIN(DEQUANT_TILES, hc->n_k_tiles - kt);
            hmx_f16_dequant_tiles(type, tmp, raw + kt * size, n);
            for (uint32_t i = 0; i < n * n_sub; ++i) {
                const uint32_t t = (i % n_sub) * hc->n_k_tiles + kt + i / n_sub;
                out_prod_transpose_tile((HVX_Vector *) (wt + (size_t) t * HMX_FP16_TILE_N_ELMS), (const HVX_Vector *) (tmp + i * HMX_FP16_TILE_N_ELMS));
            }
        }
    }
}

static void out_prod_pack_thread(const struct out_prod_hmx_context * hc, unsigned int nth, unsigned int ith) {
    if (hc->src0_quant) {
        out_prod_pack_quant(hc, nth, ith);
        return;
    }

    uint32_t t0, t1;
    out_prod_part((hc->pack_cols + HMX_FP16_TILE_N_COLS - 1) / HMX_FP16_TILE_N_COLS, nth, ith, &t0, &t1);

    const size_t    stride = hc->layout.raw_row_bytes;
    const uint8_t * raw    = hc->vtcm_raw[hc->pack_step & 1];

    for (uint32_t t = t0; t < t1; ++t) {
        HVX_Vector * tile = (HVX_Vector *) (hc->vtcm_wt[hc->pack_step & 1] + (size_t) t * hc->n_k_tiles * HMX_FP16_TILE_N_ELMS);
        if (hc->src0_tiled) {
            for (uint32_t kt = 0; kt < hc->n_k_tiles; ++kt) {
                out_prod_transpose_tile(tile + kt * TILE_VECS, (const HVX_Vector *) (raw + kt * stride + (size_t) t * HMX_FP16_TILE_SIZE));
            }
        } else if (hc->octx->src[0]->type == HTP_TYPE_F16) {
            out_prod_pack_cols_f16(tile, raw + (size_t) t * (VLEN / 2), stride, hc->nk, hc->n_k_tiles);
        } else {
            out_prod_pack_cols_f32(tile, (HVX_Vector *) hc->vtcm_scale0[hc->pack_step & 3] + t, raw + (size_t) t * VLEN, stride, hc->nk, hc->n_k_tiles);
        }
    }
}

static void out_prod_unpack_thread(const struct out_prod_hmx_context * hc, unsigned int nth, unsigned int ith) {
    const uint32_t n_tiles = (hc->unpack_cols + HMX_FP16_TILE_N_COLS - 1) / HMX_FP16_TILE_N_COLS;
    const uint32_t n_pairs = (hc->n_rows + 1) / 2;
    const uint32_t per_hvx = (n_pairs + nth - 1) / nth;
    const uint32_t p1      = MIN(per_hvx * (ith + 1), n_pairs);

    for (uint32_t p = per_hvx * ith; p < p1; ++p) {
        const HVX_Vector * tile = (const HVX_Vector *) (hc->vtcm_out[hc->unpack_step & 1] + (size_t) (p / TILE_VECS) * n_tiles * HMX_FP16_TILE_N_ELMS);
        out_prod_unpack_row_pair(hc->vtcm_res[hc->unpack_step & 1] + (size_t) 2 * p * hc->layout.res_row_bytes, hc->layout.res_row_bytes,
                                 tile + p % TILE_VECS, (const HVX_Vector *) hc->vtcm_scale0[hc->unpack_step & 3], hc->vtcm_scale1[hc->unpack_step & 3] + 2 * p,
                                 n_tiles, hc->unpack_add);
    }
}

static void out_prod_phase_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    const struct out_prod_hmx_context * hc = (const struct out_prod_hmx_context *) data;

    if (hc->pack_cols) {
        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ith);
        out_prod_pack_thread(hc, nth, ith);
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_W_PREP, (uint16_t) ith);
    }
    if (hc->unpack_cols) {
        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) ith);
        out_prod_unpack_thread(hc, nth, ith);
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) ith);
    }
}

static inline uint32_t out_prod_chunk_cols(const struct out_prod_hmx_context * hc, uint32_t c) {
    return MIN(hc->kparams->tile_cols, hc->octx->dst->ne[0] - c * hc->kparams->tile_cols);
}

static inline size_t out_prod_src0_offset(const struct out_prod_hmx_context * hc, uint32_t col) {
    const struct htp_tensor * src0 = hc->octx->src[0];
    if (hc->src0_quant) {
        return (size_t) (col / hc->tile_k) * htp_tensor_get_tile_size(src0->type);
    }
    return hc->src0_tiled ? (size_t) (col / HMX_FP16_TILE_N_COLS) * HMX_FP16_TILE_SIZE : (size_t) col * src0->nb[0];
}

// Read nk rows of the columns from col0, raw and src0 are the start of the chunk. Returns the number of descriptors.
static uint32_t out_prod_push_src0(
    const struct out_prod_hmx_context * hc,
    dma_queue *                         q,
    uint8_t *                           raw,
    dma_addr_t                          src0_data,
    uint32_t                            col0,
    uint32_t                            cols,
    uint32_t                            nk
) {
    const struct htp_tensor * src0      = hc->octx->src[0];
    const uint32_t            n_k_tiles = (nk + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS;

    src0_data += out_prod_src0_offset(hc, col0);

    if (hc->src0_quant) {
        // one descriptor for each column of tiles, the tiles are padded in VTCM
        const size_t   tile_size = htp_tensor_get_tile_size(src0->type);
        const size_t   padded    = htp_tensor_get_tile_padded_size(src0->type);
        const uint32_t n         = cols / hc->tile_k;
        for (uint32_t i = 0; i < n; ++i) {
            dma_queue_push(q, dma_make_data(raw + (size_t) (col0 / hc->tile_k + i) * n_k_tiles * padded, src0_data + (size_t) i * tile_size),
                           padded, (size_t) src0->nb[1] * HTP_TENSOR_TILE_N_ROWS, tile_size, n_k_tiles);
        }
        return n;
    }
    raw += out_prod_src0_offset(hc, col0);
    if (hc->src0_tiled) {
        dma_queue_push(q, dma_make_data(raw, src0_data), hc->layout.raw_row_bytes, (size_t) src0->nb[1] * HTP_TENSOR_TILE_N_ROWS,
                       (size_t) (cols / HMX_FP16_TILE_N_COLS) * HMX_FP16_TILE_SIZE, n_k_tiles);
    } else {
        dma_queue_push(q, dma_make_data(raw, src0_data), hc->layout.raw_row_bytes, src0->nb[1], (size_t) cols * src0->nb[0], nk);
    }
    return 1;
}

static inline void out_prod_push_chunk(const struct out_prod_hmx_context * hc, dma_addr_t src0_data, uint32_t c) {
    out_prod_push_src0(hc, hc->octx->ctx->dma[0], hc->vtcm_raw[c & 1], src0_data + out_prod_src0_offset(hc, c * hc->kparams->tile_cols),
                       0, out_prod_chunk_cols(hc, c), hc->nk);
}

static void out_prod_pop_chunk(const struct out_prod_hmx_context * hc, uint32_t c) {
    const uint32_t n_desc = hc->src0_quant ? out_prod_chunk_cols(hc, c) / hc->tile_k : 1;
    for (uint32_t i = 0; i < n_desc; ++i) {
        dma_queue_pop(hc->octx->ctx->dma[0]);
    }
}

static void out_prod_run_phase(struct out_prod_hmx_context * hc, int32_t pack, int32_t unpack) {
    hc->pack_step   = pack;
    hc->pack_cols   = pack >= 0 ? out_prod_chunk_cols(hc, pack) : 0;
    hc->unpack_step = unpack;
    hc->unpack_cols = unpack >= 0 ? out_prod_chunk_cols(hc, unpack) : 0;
    if (hc->pack_cols || hc->unpack_cols) {
        work_queue_run(hc->octx->ctx->hvx_queue, out_prod_phase_thread, hc, hc->octx->n_hvx);
    }
}

// While HMX computes the columns c, HVX prepares the columns c + 1 and writes back the columns c - 1.
// DMA order: src0 of c + 1, then dst of c - 3
static void out_prod_hmx_rows(struct out_prod_hmx_context * hc, const void * scales, dma_addr_t src0_data, dma_addr_t dst_data) {
    struct htp_context *      ctx  = hc->octx->ctx;
    const struct htp_tensor * dst  = hc->octx->dst;
    dma_queue *               q    = ctx->dma[0];
    const int32_t             n    = (int32_t) hc->kparams->n_col_tiles;
    const size_t              cols = (size_t) hc->kparams->tile_cols * sizeof(float);

    work_queue_run(ctx->hvx_queue, hc->kparams->src1_trans ? out_prod_act_rows_thread : out_prod_act_cols_thread, hc, hc->octx->n_hvx);

    for (int32_t c = 0; c < MIN(2, n); ++c) {
        out_prod_push_chunk(hc, src0_data, c);
    }
    out_prod_pop_chunk(hc, 0);
    out_prod_run_phase(hc, 0, -1);
    if (n > 2) {
        out_prod_push_chunk(hc, src0_data, 2);
    }

    struct out_prod_hmx_task task = {
        .act         = hc->vtcm_act[0],
        .scales      = scales,
        .n_row_tiles = (hc->n_rows + HMX_FP16_TILE_N_ROWS - 1) / HMX_FP16_TILE_N_ROWS,
        .n_dot_tiles = hc->n_k_tiles,
    };

    for (int32_t c = 0; c <= n; ++c) {
        if (c < n) {
            task.output      = hc->vtcm_out[c & 1];
            task.wt          = hc->vtcm_wt[c & 1];
            task.n_col_tiles = (out_prod_chunk_cols(hc, c) + HMX_FP16_TILE_N_COLS - 1) / HMX_FP16_TILE_N_COLS;
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(out_prod_hmx_worker, &task));
        }
        if (c + 1 < n) {
            out_prod_pop_chunk(hc, c + 1);
        }
        if (c >= 3) {
            dma_queue_pop(q);
        }
        out_prod_run_phase(hc, c + 1 < n ? c + 1 : -1, c - 1);
        if (c + 3 < n) {
            out_prod_push_chunk(hc, src0_data, c + 3);
        }
        if (c >= 1) {
            dma_queue_push(q, dma_make_data(dst_data + (size_t) (c - 1) * cols, hc->vtcm_res[(c - 1) & 1]), dst->nb[1],
                           hc->layout.res_row_bytes, (size_t) out_prod_chunk_cols(hc, c - 1) * sizeof(float), hc->n_rows);
        }
        if (c < n) {
            hmx_queue_pop(ctx->hmx_queue);
        }
    }
    dma_queue_flush(q);
}

static inline uint32_t out_prod_block_rows(const struct out_prod_hmx_context * hc, uint32_t b) {
    return MIN(hc->kparams->k_block, hc->octx->src[0]->ne[1] - b * hc->kparams->k_block);
}

static uint32_t out_prod_push_block(const struct out_prod_hmx_context * hc, dma_queue * q, unsigned int nth, unsigned int ith, uint32_t b) {
    const struct htp_tensor * src0   = hc->octx->src[0];
    const struct htp_tensor * src1   = hc->octx->src[1];
    const size_t              stride = hc->layout.raw1_row_bytes;
    const uint32_t            k0     = b * hc->kparams->k_block;
    const uint32_t            nk     = out_prod_block_rows(hc, b);
    uint8_t *                 raw1   = hc->vtcm_raw1[b & 1];
    uint32_t                  n_desc = 0;
    uint32_t                  i0, i1;

    out_prod_part((hc->n_cols + hc->tile_k - 1) / hc->tile_k, nth, ith, &i0, &i1);
    if (i0 < i1) {
        n_desc += out_prod_push_src0(hc, q, hc->vtcm_raw[b & 1], hc->src0 + (size_t) k0 * src0->nb[1],
                                     i0 * hc->tile_k, MIN(i1 * hc->tile_k, hc->n_cols) - i0 * hc->tile_k, nk);
    }

    const uint32_t unit = hc->kparams->src1_trans ? 2 : HMX_FP16_TILE_N_ROWS;
    out_prod_part((hc->n_rows + unit - 1) / unit, nth, ith, &i0, &i1);
    if (i0 < i1) {
        const uint32_t   row  = i0 * unit;
        const uint32_t   rows = MIN(i1 * unit, hc->n_rows) - row;
        const dma_addr_t src  = hc->src1 + (size_t) k0 * src1->nb[1] + (size_t) row * src1->nb[0];
        if (hc->kparams->src1_trans) {
            dma_queue_push(q, dma_make_data(raw1 + row * stride, src), stride, src1->nb[0], (size_t) nk * sizeof(float), rows);
        } else {
            dma_queue_push(q, dma_make_data(raw1 + row * sizeof(float), src), stride, src1->nb[1], (size_t) rows * sizeof(float), nk);
        }
        n_desc++;
    }
    return n_desc;
}

static void out_prod_block_thread(const htp_thread_t * th, unsigned int nth, unsigned int ith, void * data) {
    struct out_prod_hmx_context * hc = (struct out_prod_hmx_context *) data;

    if (hc->pack_cols) {
        const uint32_t b = hc->pack_step;
        for (uint32_t i = 0; i < hc->n_desc[ith][b & 1]; ++i) {
            dma_queue_pop(th->dma_q);
        }

        htp_trace_event_start(th->trace, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) b);
        const size_t    stride = hc->layout.raw1_row_bytes;
        const uint8_t * raw1   = hc->vtcm_raw1[b & 1];
        uint32_t        i0, i1;
        if (hc->kparams->src1_trans) {
            out_prod_part((hc->n_rows + 1) / 2, nth, ith, &i0, &i1);
            for (uint32_t p = i0; p < i1; ++p) {
                out_prod_pack_act_pair(hc, b, raw1 + 2 * p * stride, stride, p);
            }
        } else {
            HVX_Vector * tmp = (HVX_Vector *) (hc->vtcm_scratch + ith * hc->layout.scratch_bytes);
            out_prod_part((hc->n_rows + HMX_FP16_TILE_N_ROWS - 1) / HMX_FP16_TILE_N_ROWS, nth, ith, &i0, &i1);
            for (uint32_t t = i0; t < i1; ++t) {
                out_prod_pack_act_tile(hc, b, tmp, raw1 + t * VLEN, stride, t);
            }
        }
        htp_trace_event_stop(th->trace, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) b);
    }

    out_prod_phase_thread(th, nth, ith, data);

    for (uint32_t b = hc->read_step; b < hc->read_step + hc->n_read; ++b) {
        hc->n_desc[ith][b & 1] = out_prod_push_block(hc, th->dma_q, nth, ith, b);
    }
}

static void out_prod_run_block(struct out_prod_hmx_context * hc, int32_t pack, int32_t unpack, int32_t read, int32_t n_read) {
    if (pack >= 0) {
        hc->nk        = out_prod_block_rows(hc, pack);
        hc->n_k_tiles = (hc->nk + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS;
    }
    hc->pack_step   = pack;
    hc->pack_cols   = pack >= 0 ? hc->n_cols : 0;
    hc->unpack_step = unpack;
    hc->unpack_cols = unpack >= 0 ? hc->n_cols : 0;
    hc->unpack_add  = unpack > 0;
    hc->read_step   = read;
    hc->n_read      = MAX(n_read, 0);
    if (hc->pack_cols || hc->unpack_cols || hc->n_read) {
        work_queue_run(hc->octx->ctx->hvx_queue, out_prod_block_thread, hc, hc->octx->n_hvx);
    }
}

// While HMX computes the block b, HVX prepares the block b + 1, adds the block b - 1 to dst in VTCM and DMA reads the block b + 2
static void out_prod_hmx_blocks(struct out_prod_hmx_context * hc, const void * scales, dma_addr_t dst_data) {
    struct htp_context *      ctx = hc->octx->ctx;
    const struct htp_tensor * dst = hc->octx->dst;
    const int32_t             n   = (int32_t) ((hc->octx->src[0]->ne[1] + hc->kparams->k_block - 1) / hc->kparams->k_block);

    out_prod_run_block(hc, -1, -1, 0, MIN(2, n));
    out_prod_run_block(hc, 0, -1, 2, MIN(1, n - 2));

    struct out_prod_hmx_task task = {
        .scales      = scales,
        .n_row_tiles = (hc->n_rows + HMX_FP16_TILE_N_ROWS - 1) / HMX_FP16_TILE_N_ROWS,
        .n_col_tiles = (hc->n_cols + HMX_FP16_TILE_N_COLS - 1) / HMX_FP16_TILE_N_COLS,
    };

    for (int32_t b = 0; b <= n; ++b) {
        if (b < n) {
            task.output      = hc->vtcm_out[b & 1];
            task.act         = hc->vtcm_act[b & 1];
            task.wt          = hc->vtcm_wt[b & 1];
            task.n_dot_tiles = (out_prod_block_rows(hc, b) + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS;
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(out_prod_hmx_worker, &task));
        }
        out_prod_run_block(hc, b + 1 < n ? b + 1 : -1, b - 1, b + 3, MIN(1, n - b - 3));
        if (b < n) {
            hmx_queue_pop(ctx->hmx_queue);
        }
    }

    dma_queue_push(ctx->dma[0], dma_make_data(dst_data, hc->vtcm_res[0]), dst->nb[1], hc->layout.res_row_bytes, (size_t) hc->n_cols * sizeof(float), hc->n_rows);
    dma_queue_flush(ctx->dma[0]);
}

int hmx_f16_out_prod(struct htp_ops_context * octx) {
    const struct htp_tensor *                 src0    = octx->src[0];
    const struct htp_tensor *                 src1    = octx->src[1];
    const struct htp_tensor *                 dst     = octx->dst;
    const struct htp_out_prod_kernel_params * kparams = (const struct htp_out_prod_kernel_params *) octx->kernel_params;

    const bool src0_tiled = htp_tensor_is_tiled(src0);
    const bool src0_quant = src0->type != HTP_TYPE_F32 && src0->type != HTP_TYPE_F16;
    if (src0_quant && !src0_tiled) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct out_prod_hmx_context hc = {
        .octx       = octx,
        .kparams    = kparams,
        .src0_tiled = src0_tiled,
        .src0_quant = src0_quant,
        .tile_k     = htp_tensor_get_tile_k(src0->type),
        .nk         = src0->ne[1],
        .n_k_tiles  = (src0->ne[1] + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS,
    };

    struct htp_tensor_mdev_range rows = { 0, dst->ne[1] };
    if (octx->ctx->mdev.count > 1) {
        rows = htp_tensor_mdev_partition(dst->ne[1], HMX_FP16_TILE_N_ROWS, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
    }

    if (!htp_ops_context_set_n_hvx(octx, kparams->n_hvx)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    struct htp_out_prod_hmx_vtcm_layout * L = &hc.layout;
    htp_out_prod_hmx_vtcm_layout_build(L, kparams->tile_rows, kparams->tile_cols, hc.nk, kparams->k_block, src0->type, hc.src0_tiled, kparams->src1_trans, kparams->act_tiles, kparams->n_hvx);
    if (L->total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    uint8_t * vtcm = octx->ctx->vtcm_base;
    hc.vtcm_scratch = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_scratch);
    for (uint32_t i = 0; i < 2; ++i) {
        hc.vtcm_act[i]    = VTCM_LAYOUT_PTR(__fp16, vtcm, L->off_act + i * L->act_bytes);
        hc.vtcm_wt[i]     = VTCM_LAYOUT_PTR(__fp16, vtcm, L->off_wt + i * L->wt_bytes);
        hc.vtcm_out[i]    = VTCM_LAYOUT_PTR(__fp16, vtcm, L->off_out + i * L->out_bytes);
        hc.vtcm_raw[i]    = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_raw + i * L->raw_bytes);
        hc.vtcm_res[i]    = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_res + i * L->res_bytes);
        hc.vtcm_raw1[i]   = VTCM_LAYOUT_PTR(uint8_t, vtcm, L->off_raw1 + i * L->raw1_bytes);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        hc.vtcm_scale0[i] = VTCM_LAYOUT_PTR(float, vtcm, L->off_scale0 + i * L->res_row_bytes);
        hc.vtcm_scale1[i] = VTCM_LAYOUT_PTR(float, vtcm, L->off_scale1 + i * L->scale1_bytes);
        out_prod_splat_ones(hc.vtcm_scale0[i], kparams->tile_cols);
    }
    void * scales = VTCM_LAYOUT_PTR(void, vtcm, L->off_scales);
    hmx_init_column_scales(scales, Q6_V_vsplat_R(0x3c00)); // scale 1.0, bias 0.0

    for (uint32_t i3 = 0; i3 < dst->ne[3]; ++i3) {
        for (uint32_t i2 = 0; i2 < dst->ne[2]; ++i2) {
            const uint32_t   i02       = fastdiv(i2, &kparams->div_r2);
            const uint32_t   i03       = fastdiv(i3, &kparams->div_r3);
            const dma_addr_t src0_data = src0->data + (size_t) i03 * src0->nb[3] + (size_t) i02 * src0->nb[2];
            const dma_addr_t src1_data = src1->data + (size_t) i3 * src1->nb[3] + (size_t) i2 * src1->nb[2];
            const dma_addr_t dst_data  = dst->data + (size_t) i3 * dst->nb[3] + (size_t) i2 * dst->nb[2];

            for (uint32_t r = rows.start; r < rows.start + rows.count; r += kparams->tile_rows) {
                hc.src1   = src1_data + (size_t) r * src1->nb[0];
                hc.n_rows = MIN(kparams->tile_rows, rows.start + rows.count - r);
                if (kparams->k_block) {
                    for (uint32_t c = 0; c < kparams->n_col_tiles; ++c) {
                        const uint32_t col0 = c * kparams->tile_cols;
                        hc.src0   = src0_data + out_prod_src0_offset(&hc, col0);
                        hc.n_cols = out_prod_chunk_cols(&hc, c);
                        out_prod_hmx_blocks(&hc, scales, dst_data + (size_t) r * dst->nb[1] + (size_t) col0 * sizeof(float));
                    }
                    continue;
                }
                out_prod_hmx_rows(&hc, scales, src0_data, dst_data + (size_t) r * dst->nb[1]);
            }
        }
    }

    return HTP_STATUS_OK;
}
