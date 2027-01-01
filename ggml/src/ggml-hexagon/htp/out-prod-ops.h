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
// With hmx the tile is the size of one HMX call, and src1 (act) and src0 (weight) are converted to fp16 tiles.
// With hmx k_block is 0 when all the src0 rows are in one call, else the results of the blocks are added in f32.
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
    uint32_t hmx;
    uint32_t act_tiles; // hmx: src1 tiles in one DMA transfer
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

struct htp_out_prod_hmx_vtcm_layout {
    size_t off_act;
    size_t off_wt;
    size_t off_out;
    size_t off_scales;    // HMX output scales
    size_t off_raw;       // src0 before the conversion
    size_t off_res;       // dst in f32
    size_t off_scale0;    // f32 scales of the columns
    size_t off_scale1;    // f32 scales of the rows
    size_t off_raw1;      // k blocks: src1 before the conversion
    size_t off_scratch;   // src1 before the conversion, for each thread
    size_t act_bytes;     // 0 when there is one area
    size_t wt_bytes;
    size_t out_bytes;
    size_t raw_row_bytes; // one row, or one row of tiles
    size_t raw_bytes;
    size_t res_row_bytes;
    size_t res_bytes;     // 0 when there is one area
    size_t scale1_bytes;  // 0 when there is one area
    size_t raw1_row_bytes;
    size_t raw1_bytes;
    size_t scratch_bytes;
    size_t total_bytes;
};

// The areas used by HMX come first to keep them aligned to the tile size
static inline void htp_out_prod_hmx_vtcm_layout_build(
    struct htp_out_prod_hmx_vtcm_layout * L,
    uint32_t                              tile_rows,
    uint32_t                              tile_cols,
    uint32_t                              nk,
    uint32_t                              k_block,
    int                                   src0_type,
    bool                                  src0_tiled,
    bool                                  src1_trans,
    uint32_t                              act_tiles,
    uint32_t                              n_hvx
) {
    const bool quant = src0_type != HTP_TYPE_F32 && src0_type != HTP_TYPE_F16;
    nk = k_block ? k_block : nk;

    const uint32_t n_k_tiles  = (nk + HTP_TENSOR_TILE_N_ROWS - 1) / HTP_TENSOR_TILE_N_ROWS;
    const size_t   nk_bytes   = (size_t) n_k_tiles * HTP_TENSOR_TILE_N_ROWS * 2;
    const size_t   act_size   = nk_bytes * tile_rows;
    const size_t   res_size   = (size_t) tile_rows * tile_cols * sizeof(float);
    const size_t   scale_size = (size_t) tile_rows * sizeof(float);

    L->act_bytes      = k_block ? act_size : 0;
    L->wt_bytes       = nk_bytes * tile_cols;
    L->out_bytes      = (size_t) tile_rows * tile_cols * 2;
    L->raw_row_bytes  = src0_tiled ? (size_t) (tile_cols / htp_tensor_get_tile_k(src0_type)) * htp_tensor_get_tile_padded_size(src0_type)
                                   : hex_round_up(htp_tensor_get_row_size(src0_type, tile_cols), 128);
    L->raw_bytes      = L->raw_row_bytes * (src0_tiled ? n_k_tiles : nk);
    L->res_row_bytes  = (size_t) tile_cols * sizeof(float);
    L->res_bytes      = k_block ? 0 : res_size;
    L->scale1_bytes   = k_block ? scale_size : 0;
    L->raw1_row_bytes = src1_trans ? 2 * nk_bytes : scale_size;
    L->raw1_bytes     = k_block ? 2 * act_size : 0;
    if (k_block) {
        // one tile column in f16
        L->scratch_bytes = src1_trans ? 0 : nk_bytes * HTP_TENSOR_TILE_N_COLS;
    } else {
        // two pairs of rows, or two DMA transfers and one tile column in f16
        L->scratch_bytes = src1_trans ? 4 * 2 * nk_bytes : 2 * (size_t) nk * act_tiles * 128 + nk_bytes * HTP_TENSOR_TILE_N_COLS;
    }
    // the quantized tiles use the same area for up to 4 * 4 fp16 tiles
    L->scratch_bytes = hex_smax(L->scratch_bytes, quant ? 16 * 2048 : 0);

    size_t off = 0;
    VTCM_LAYOUT_ALLOC(off, off_act,     act_size + L->act_bytes);
    VTCM_LAYOUT_ALLOC(off, off_wt,      2 * L->wt_bytes);
    VTCM_LAYOUT_ALLOC(off, off_out,     2 * L->out_bytes);
    VTCM_LAYOUT_ALLOC(off, off_scales,  256);
    VTCM_LAYOUT_ALLOC(off, off_raw,     2 * L->raw_bytes);
    VTCM_LAYOUT_ALLOC(off, off_res,     res_size + L->res_bytes);
    VTCM_LAYOUT_ALLOC(off, off_scale0,  4 * L->res_row_bytes);
    VTCM_LAYOUT_ALLOC(off, off_scale1,  scale_size + 3 * L->scale1_bytes);
    VTCM_LAYOUT_ALLOC(off, off_raw1,    2 * L->raw1_bytes);
    VTCM_LAYOUT_ALLOC(off, off_scratch, L->scratch_bytes * n_hvx);

    L->total_bytes = off;
}

#if defined(__cplusplus)
static_assert(sizeof(struct htp_out_prod_kernel_params) <= 128, "htp_out_prod_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_out_prod_kernel_params) <= 128, "htp_out_prod_kernel_params is too large for kernel_params blob");
#endif

#endif // HTP_OUT_PROD_OPS_H
