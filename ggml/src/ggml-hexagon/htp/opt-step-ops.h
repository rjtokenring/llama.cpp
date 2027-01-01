#ifndef HTP_OPT_STEP_OPS_H
#define HTP_OPT_STEP_OPS_H

#include "hex-common.h"
#include "htp-vtcm.h"
#include <stdint.h>

#define HTP_OPT_STEP_N_SLOTS 3

struct htp_opt_step_vtcm_layout {
    size_t off_params;
    size_t off_chunks;
    size_t chunk_bytes;
    size_t bytes_per_hvx;
    size_t total_bytes;
};

// n_tensors: weight and grad, and for adamw also the two momenta
static inline void htp_opt_step_vtcm_layout_build(struct htp_opt_step_vtcm_layout * L, uint32_t chunk_elems, uint32_t n_tensors, uint32_t n_hvx) {
    L->chunk_bytes   = hex_round_up((size_t) chunk_elems * sizeof(float), 128);
    L->bytes_per_hvx = HTP_OPT_STEP_N_SLOTS * n_tensors * L->chunk_bytes;

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_params, 128);
    VTCM_LAYOUT_ALLOC(off, off_chunks, L->bytes_per_hvx * n_hvx);

    L->total_bytes = off;
}

struct htp_opt_step_kernel_params {
    uint32_t n_hvx;
    uint32_t n_elems;
    uint32_t n_chunks;
    uint32_t chunk_elems;
    uint32_t vtcm_size;
};

#if defined(__cplusplus)
static_assert(sizeof(struct htp_opt_step_kernel_params) <= 128, "htp_opt_step_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_opt_step_kernel_params) <= 128, "htp_opt_step_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_OPT_STEP_OPS_H
