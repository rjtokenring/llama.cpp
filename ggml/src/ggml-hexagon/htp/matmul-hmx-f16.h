#ifndef HTP_MATMUL_HMX_F16_H
#define HTP_MATMUL_HMX_F16_H

#include "matmul-internal.h"

int hmx_f16_mm_2d(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_2d_params_t * p);

int hmx_f16_mm_batched(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_batched_params_t * params);

int hmx_f16_mm_nx_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams);

int hmx_f16_mm_nx_glu_2d(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams);

int hmx_f16_mm_id_2d(
        struct htp_ops_context * octx,
        const struct htp_mm_kernel_params * kparams,
        const hmx_mm_id_2d_params_t * p);

// Dequantize weight tiles to fp16 tiles, both are in VTCM and the weight tiles are padded
void hmx_f16_dequant_tiles(int weight_type, __fp16 * dst, const uint8_t * src, uint32_t n_tiles);

#endif // HTP_MATMUL_HMX_F16_H
