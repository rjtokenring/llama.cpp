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
struct htp_out_prod_kernel_params {
    uint32_t n_hvx;
    uint32_t n_jobs;
    uint32_t tile_rows;
    uint32_t tile_cols;
    uint32_t k_block;
    uint32_t n_row_tiles;
    uint32_t n_col_tiles;
    uint32_t src1_trans;
    uint32_t vtcm_size;

    struct fastdiv_values div_col_tiles;
    struct fastdiv_values div_row_tiles;
    struct fastdiv_values div_ne2;
    struct fastdiv_values div_r2; // dst->ne[2] / src0->ne[2]
    struct fastdiv_values div_r3; // dst->ne[3] / src0->ne[3]
};

struct htp_out_prod_vtcm_layout {
    size_t off_dst;
    size_t off_src0;
    size_t off_src0_raw;
    size_t off_src1;
    size_t off_panel;
    size_t row_bytes;       // dst and src0 row
    size_t src0_bytes;      // one block
    size_t src0_raw_bytes;  // one block of tiles
    size_t src1_row_bytes;
    size_t src1_bytes;      // one block
    size_t bytes_per_hvx;
};

static inline void htp_out_prod_vtcm_layout_build(
    struct htp_out_prod_vtcm_layout * L,
    uint32_t                          tile_rows,
    uint32_t                          tile_cols,
    uint32_t                          k_block,
    bool                              src0_tiled,
    bool                              src1_trans
) {
    L->row_bytes      = (size_t) tile_cols * sizeof(float);
    L->src0_bytes     = L->row_bytes * k_block;
    L->src0_raw_bytes = src0_tiled ? (size_t) (tile_cols / HTP_TENSOR_TILE_N_COLS) * (k_block / HTP_TENSOR_TILE_N_ROWS) * HTP_TENSOR_TILE_SIZE_F16 : 0;
    L->src1_row_bytes = hex_round_up((size_t) (src1_trans ? k_block : tile_rows) * sizeof(float), 128);
    L->src1_bytes     = L->src1_row_bytes * (src1_trans ? tile_rows : k_block);

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_dst,      L->row_bytes * tile_rows);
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
