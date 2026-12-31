#ifndef HTP_OUT_PROD_OPS_H
#define HTP_OUT_PROD_OPS_H

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include <stdint.h>

// dst rows handled by one micro kernel call
#define HTP_OUT_PROD_MR 4

// dst is split in tiles of tile_rows x tile_cols, one job = one tile.
// A job keeps its dst tile in VTCM and streams src0 and src1 in blocks of k_block rows.
// With swap the job computes the transposed tile: the vectors run over the dst rows, src0 is splatted instead of src1.
struct htp_out_prod_kernel_params {
    uint32_t n_hvx;
    uint32_t n_jobs;
    uint32_t tile_rows;
    uint32_t tile_cols;
    uint32_t k_block;
    uint32_t n_row_tiles;
    uint32_t n_col_tiles;
    uint32_t src1_trans;
    uint32_t swap;
    uint32_t vtcm_size;

    struct fastdiv_values div_col_tiles;
    struct fastdiv_values div_row_tiles;
    struct fastdiv_values div_ne2;
    struct fastdiv_values div_r2; // dst->ne[2] / src0->ne[2]
    struct fastdiv_values div_r3; // dst->ne[3] / src0->ne[3]
};

struct htp_out_prod_vtcm_layout {
    size_t off_dst;
    size_t off_dst_swap;       // transposed dst tile
    size_t off_src0;
    size_t off_src0_raw;
    size_t off_src1;
    size_t off_panel;
    size_t row_bytes;          // dst and src0 row
    size_t src0_bytes;         // one block
    size_t src0_raw_row_bytes; // one quantized row, or one row of tiles
    size_t src0_raw_bytes;     // one block before the conversion to f32
    size_t src1_row_bytes;
    size_t src1_bytes;         // one block
    size_t bytes_per_hvx;
};

static inline void htp_out_prod_vtcm_layout_build(
    struct htp_out_prod_vtcm_layout * L,
    uint32_t                          tile_rows,
    uint32_t                          tile_cols,
    uint32_t                          k_block,
    int                               src0_type,
    bool                              src0_tiled,
    bool                              src1_trans,
    bool                              swap
) {
    uint32_t raw_rows = 0;
    L->src0_raw_row_bytes = 0;
    if (src0_tiled) {
        raw_rows              = k_block / HTP_TENSOR_TILE_N_ROWS;
        L->src0_raw_row_bytes = (size_t) (tile_cols / htp_tensor_get_tile_k(src0_type)) * htp_tensor_get_tile_padded_size(src0_type);
    } else if (src0_type != HTP_TYPE_F32 && src0_type != HTP_TYPE_F16) {
        raw_rows              = k_block;
        L->src0_raw_row_bytes = hex_round_up(htp_tensor_get_row_size(src0_type, tile_cols), 128);
    }

    L->row_bytes      = (size_t) tile_cols * sizeof(float);
    L->src0_bytes     = L->row_bytes * k_block;
    L->src0_raw_bytes = L->src0_raw_row_bytes * raw_rows;
    L->src1_row_bytes = hex_round_up((size_t) (src1_trans ? k_block : tile_rows) * sizeof(float), 128);
    L->src1_bytes     = L->src1_row_bytes * (src1_trans ? tile_rows : k_block);

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_dst,      L->row_bytes * tile_rows);
    VTCM_LAYOUT_ALLOC(off, off_dst_swap, swap ? L->row_bytes * tile_rows : 0);
    VTCM_LAYOUT_ALLOC(off, off_src0,     2 * L->src0_bytes);
    VTCM_LAYOUT_ALLOC(off, off_src0_raw, 2 * L->src0_raw_bytes);
    VTCM_LAYOUT_ALLOC(off, off_src1,     2 * L->src1_bytes);
    VTCM_LAYOUT_ALLOC(off, off_panel,    (size_t) HTP_OUT_PROD_MR * k_block * 128);

    L->bytes_per_hvx = off;
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_out_prod_kernel_params) <= 128, "htp_out_prod_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_out_prod_kernel_params) <= 128, "htp_out_prod_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_OUT_PROD_OPS_H
