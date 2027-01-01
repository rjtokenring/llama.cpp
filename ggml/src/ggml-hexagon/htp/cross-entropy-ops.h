#ifndef HTP_CROSS_ENTROPY_OPS_H
#define HTP_CROSS_ENTROPY_OPS_H

#include "hex-common.h"
#include "htp-vtcm.h"
#include <stdint.h>

#define HTP_CROSS_ENTROPY_CHUNK_ELEMS 8192
#define HTP_CROSS_ENTROPY_MIN_CHUNKS  4
#define HTP_CROSS_ENTROPY_MAX_CHUNKS  64

// Each thread has its own rows and splits them in chunks.
// The loss needs one pass: each chunk uses its own max, the chunks of a row are merged at the end.
// The backward op keeps two rows of logits in VTCM, since softmax needs the sum of the row before the first output.
struct htp_cross_entropy_kernel_params {
    uint32_t n_hvx;
    uint32_t n_chunks; // in a row, the last ones can be empty
    uint32_t chunk_elems;
    uint32_t vtcm_size;
};

struct htp_cross_entropy_vtcm_layout {
    size_t off_scalar;
    size_t off_threads;
    size_t off_logits; // in the area of a thread
    size_t off_labels;
    size_t chunk_bytes;
    size_t logits_bytes;
    size_t bytes_per_hvx;
    size_t total_bytes;
};

static inline void htp_cross_entropy_vtcm_layout_build(struct htp_cross_entropy_vtcm_layout * L, uint32_t n_chunks, uint32_t chunk_elems, bool back, uint32_t n_hvx) {
    L->chunk_bytes  = (size_t) chunk_elems * sizeof(float);
    L->logits_bytes = L->chunk_bytes * (back ? n_chunks : 1);

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_logits, 2 * L->logits_bytes);
    VTCM_LAYOUT_ALLOC(off, off_labels, 2 * L->chunk_bytes);
    L->bytes_per_hvx = off;

    off = 0;
    VTCM_LAYOUT_ALLOC(off, off_scalar,  128);
    VTCM_LAYOUT_ALLOC(off, off_threads, L->bytes_per_hvx * n_hvx);
    L->total_bytes = off;
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_cross_entropy_kernel_params) <= 128, "htp_cross_entropy_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_cross_entropy_kernel_params) <= 128, "htp_cross_entropy_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_CROSS_ENTROPY_OPS_H
