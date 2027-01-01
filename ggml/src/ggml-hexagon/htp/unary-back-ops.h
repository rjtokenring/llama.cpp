#ifndef HTP_UNARY_BACK_OPS_H
#define HTP_UNARY_BACK_OPS_H

#include "hex-common.h"
#include "htp-vtcm.h"
#include <stdint.h>

// Backward ops with two inputs of the same shape as dst: the gradient and the input of the forward op
struct htp_unary_back_kernel_params {
    uint32_t n_hvx;
    uint32_t block_rows; // rows in one DMA transfer
    uint32_t vtcm_size;
    float    eps;
};

struct htp_unary_back_vtcm_layout {
    size_t row_bytes;
    size_t block_bytes;
    size_t bytes_per_hvx; // two blocks for each of the three tensors
    size_t total_bytes;
};

static inline void htp_unary_back_vtcm_layout_build(struct htp_unary_back_vtcm_layout * L, uint32_t ne0, uint32_t block_rows, uint32_t n_hvx) {
    L->row_bytes     = hex_round_up((size_t) ne0 * sizeof(float), 256); // the kernels can use pairs of vectors
    L->block_bytes   = L->row_bytes * block_rows;
    L->bytes_per_hvx = 2 * 3 * L->block_bytes;
    L->total_bytes   = L->bytes_per_hvx * n_hvx;
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_unary_back_kernel_params) <= 128, "htp_unary_back_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_unary_back_kernel_params) <= 128, "htp_unary_back_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_UNARY_BACK_OPS_H
