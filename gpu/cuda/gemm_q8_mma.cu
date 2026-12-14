/* Tier 1 CUDA GEMM (sm_80+, PTX 7.0): bit-exact PK_Q8 INT8 Tensor Core MMA.
 *
 * Uses mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 directly on .pkf's
 * native PK_Q8 16-row x 4-input panels and qb=32 dynamically quantized int8
 * activations. Because k=32 == PK_QB, each m16n8k32 produces exact integer
 * block dot products, accumulated into FP32 via fma.rn.f32(s, Ad[t,b], acc)
 * for 0 bit-diffs against backend/ref while cutting VRAM in half vs FP16.
 *
 * Two tile variants:
 *   gemm_q8_mma_128x64 : 128x64 output tile, 4 warps (128 threads), large R*T
 *   gemm_q8_mma_64x32  :  64x32 output tile, 4 warps (128 threads), small/medium T
 */
#include "cu_defs.cuh"

extern "C" __global__ void gemm_q8_mma_128x64(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad, float *Out,
    u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 bias_off, u32 flags)
{
    __shared__ u32 shW[2][128][8];
    __shared__ u32 shA[2][64][8];

    u32 bx   = cta_x();
    u32 by   = cta_y();
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 wr   = (warp & 1u) * 64u;
    u32 wt   = (warp >> 1u) * 32u;

    u32 r0 = bx * 128u;
    u32 t0 = by * 64u;
    u32 K4 = K >> 2u;
    u32 nb = K >> 5u;

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    u32 max_p   = (R >> 4u) - 1u;
    u32 wl      = tid & 15u;
    u32 wg      = tid >> 4u;
    u32 w_col_s = wg ^ ((wl & 4u) ? 4u : 0u);
    u32 p_base[8];
    #pragma unroll
    for (int p = 0; p < 8; p++) {
        u32 pp = (r0 >> 4u) + (u32)p;
        if (pp > max_p) pp = max_p;
        p_base[p] = w_off + pp * K4 * 16u + wg * 16u + wl;
    }

    u32 a_row   = tid >> 1u;
    u32 a_half  = tid & 1u;
    u32 a_col_s = (a_half * 4u) ^ ((a_row & 4u) ? 4u : 0u);
    u32 a_tt    = t0 + a_row;
    if (a_tt >= T) a_tt = T - 1u;
    u32 a_base  = a_tt * K4 + a_half * 4u;

    u32 ldm_r_off = lane & 15u;
    u32 ldm_half  = (lane >> 4u) * 4u;
    u32 ldm_col   = ldm_half ^ ((ldm_r_off & 4u) ? 4u : 0u);

    u32 ldb_t_off = ((lane >> 4u) * 8u) + (lane & 7u);
    u32 ldb_half  = ((lane >> 3u) & 1u) * 4u;
    u32 ldb_col   = ldb_half ^ ((ldb_t_off & 4u) ? 4u : 0u);

    u32 gid = lane >> 2u;
    u32 tig = lane & 3u;

    u32 ad_base[4][2];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        u32 tc0 = t0 + wt + (u32)j * 8u + tig * 2u;
        u32 tc1 = tc0 + 1u;
        if (tc0 >= T) tc0 = T - 1u;
        if (tc1 >= T) tc1 = T - 1u;
        ad_base[j][0] = tc0 * nb;
        ad_base[j][1] = tc1 * nb;
    }

    u64 gW = cvta_global_u64(W);
    u64 gA = cvta_global_u64(Aq);
    u32 sw_base = cvta_shared_u32(&shW[0][wl][w_col_s]);
    u32 sa_base = cvta_shared_u32(&shA[0][a_row][a_col_s]);

    if (nb > 0u) {
        #pragma unroll
        for (int p = 0; p < 8; p++)
            cp_async4(sw_base + (u32)p * 512u, gW + ((u64)p_base[p] << 2u));
        cp_async16(sa_base, gA + ((u64)a_base << 2u));
        cp_async_commit();
    }

    for (u32 b = 0u; b < nb; b++) {
        u32 cur = b & 1u;
        cp_async_wait0();
        sync_threads();

        if (b + 1u < nb) {
            u32 nxt = cur ^ 1u;
            u32 g1 = (b + 1u) * 8u;
            u32 sw_n = sw_base + nxt * 4096u;
            #pragma unroll
            for (int p = 0; p < 8; p++)
                cp_async4(sw_n + (u32)p * 512u, gW + ((u64)(p_base[p] + g1 * 16u) << 2u));
            cp_async16(sa_base + nxt * 2048u, gA + ((u64)(a_base + g1) << 2u));
            cp_async_commit();
        }

        u32 bfrag[4][2];
        #pragma unroll
        for (int j2 = 0; j2 < 2; j2++) {
            u32 addr = cvta_shared_u32(&shA[cur][wt + (u32)j2 * 16u + ldb_t_off][ldb_col]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(bfrag[j2 * 2 + 0][0]), "=r"(bfrag[j2 * 2 + 0][1]),
                  "=r"(bfrag[j2 * 2 + 1][0]), "=r"(bfrag[j2 * 2 + 1][1])
                : "r"(addr)
            );
        }

        float d_sc[4][2];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            d_sc[j][0] = Ad[ad_base[j][0] + b];
            d_sc[j][1] = Ad[ad_base[j][1] + b];
        }

        #pragma unroll
        for (int i = 0; i < 4; i++) {
            u32 a0, a1, a2, a3;
            u32 addr = cvta_shared_u32(&shW[cur][wr + (u32)i * 16u + ldm_r_off][ldm_col]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(addr)
            );
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                i32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                    : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(bfrag[j][0]), "r"(bfrag[j][1]),
                      "r"(0), "r"(0), "r"(0), "r"(0)
                );
                acc[i][j][0] = fma_rn((float)c0, d_sc[j][0], acc[i][j][0]);
                acc[i][j][1] = fma_rn((float)c1, d_sc[j][1], acc[i][j][1]);
                acc[i][j][2] = fma_rn((float)c2, d_sc[j][0], acc[i][j][2]);
                acc[i][j][3] = fma_rn((float)c3, d_sc[j][1], acc[i][j][3]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 r_lo = r0 + wr + (u32)i * 16u + gid;
        u32 r_hi = r_lo + 8u;
        float ws_lo = r_lo < R ? F[ws_off + r_lo] : 0.0f;
        float ws_hi = r_hi < R ? F[ws_off + r_hi] : 0.0f;
        float b_lo  = ((flags & 1u) && r_lo < R) ? F[bias_off + r_lo] : 0.0f;
        float b_hi  = ((flags & 1u) && r_hi < R) ? F[bias_off + r_hi] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 tc0 = t0 + wt + (u32)j * 8u + tig * 2u;
            u32 tc1 = tc0 + 1u;
            if (r_lo < R && tc0 < T) {
                float v = mul_rn(acc[i][j][0], ws_lo);
                if (flags & 1u)  v = add_rn(v, b_lo);
                if (flags & 2u)  v = add_rn(Out[tc0 * os + r_lo], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc0 * os + r_lo] = v;
            }
            if (r_lo < R && tc1 < T) {
                float v = mul_rn(acc[i][j][1], ws_lo);
                if (flags & 1u)  v = add_rn(v, b_lo);
                if (flags & 2u)  v = add_rn(Out[tc1 * os + r_lo], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc1 * os + r_lo] = v;
            }
            if (r_hi < R && tc0 < T) {
                float v = mul_rn(acc[i][j][2], ws_hi);
                if (flags & 1u)  v = add_rn(v, b_hi);
                if (flags & 2u)  v = add_rn(Out[tc0 * os + r_hi], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc0 * os + r_hi] = v;
            }
            if (r_hi < R && tc1 < T) {
                float v = mul_rn(acc[i][j][3], ws_hi);
                if (flags & 1u)  v = add_rn(v, b_hi);
                if (flags & 2u)  v = add_rn(Out[tc1 * os + r_hi], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc1 * os + r_hi] = v;
            }
        }
    }
}

/* 64x32 tile (4 warps, 2x2 warps -> each warp owns 32x16 = 2x2 m16n8k32).
 * Saturates 170 SMs on small/medium shapes (B=1, diarizer, prefill). */
extern "C" __global__ void gemm_q8_mma_64x32(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad, float *Out,
    u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 bias_off, u32 flags)
{
    __shared__ u32 shW[2][64][8];
    __shared__ u32 shA[2][32][8];

    u32 bx   = cta_x();
    u32 by   = cta_y();
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 wr   = (warp & 1u) * 32u;
    u32 wt   = (warp >> 1u) * 16u;

    u32 r0 = bx * 64u;
    u32 t0 = by * 32u;
    u32 K4 = K >> 2u;
    u32 nb = K >> 5u;

    float acc[2][2][4];
    #pragma unroll
    for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 2; j++)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    u32 max_p   = (R >> 4u) - 1u;
    u32 wl      = tid & 15u;
    u32 wg      = tid >> 4u;
    u32 w_col_s = wg ^ ((wl & 4u) ? 4u : 0u);
    u32 p_base[4];
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        u32 pp = (r0 >> 4u) + (u32)p;
        if (pp > max_p) pp = max_p;
        p_base[p] = w_off + pp * K4 * 16u + wg * 16u + wl;
    }

    u32 a_row   = (tid >> 1u) & 31u;
    u32 a_half  = tid & 1u;
    u32 a_col_s = (a_half * 4u) ^ ((a_row & 4u) ? 4u : 0u);
    u32 a_tt    = t0 + a_row;
    if (a_tt >= T) a_tt = T - 1u;
    u32 a_base  = a_tt * K4 + a_half * 4u;

    u32 ldm_r_off = lane & 15u;
    u32 ldm_half  = (lane >> 4u) * 4u;
    u32 ldm_col   = ldm_half ^ ((ldm_r_off & 4u) ? 4u : 0u);

    u32 ldb_t_off = ((lane >> 4u) * 8u) + (lane & 7u);
    u32 ldb_half  = ((lane >> 3u) & 1u) * 4u;
    u32 ldb_col   = ldb_half ^ ((ldb_t_off & 4u) ? 4u : 0u);

    u32 gid = lane >> 2u;
    u32 tig = lane & 3u;

    u32 ad_base[2][2];
    #pragma unroll
    for (int j = 0; j < 2; j++) {
        u32 tc0 = t0 + wt + (u32)j * 8u + tig * 2u;
        u32 tc1 = tc0 + 1u;
        if (tc0 >= T) tc0 = T - 1u;
        if (tc1 >= T) tc1 = T - 1u;
        ad_base[j][0] = tc0 * nb;
        ad_base[j][1] = tc1 * nb;
    }

    u64 gW = cvta_global_u64(W);
    u64 gA = cvta_global_u64(Aq);
    u32 sw_base = cvta_shared_u32(&shW[0][wl][w_col_s]);
    u32 sa_base = cvta_shared_u32(&shA[0][a_row][a_col_s]);

    if (nb > 0u) {
        #pragma unroll
        for (int p = 0; p < 4; p++)
            cp_async4(sw_base + (u32)p * 512u, gW + ((u64)p_base[p] << 2u));
        if (tid < 64u)
            cp_async16(sa_base, gA + ((u64)a_base << 2u));
        cp_async_commit();
    }

    for (u32 b = 0u; b < nb; b++) {
        u32 cur = b & 1u;
        cp_async_wait0();
        sync_threads();

        if (b + 1u < nb) {
            u32 nxt = cur ^ 1u;
            u32 g1 = (b + 1u) * 8u;
            u32 sw_n = sw_base + nxt * 2048u;
            #pragma unroll
            for (int p = 0; p < 4; p++)
                cp_async4(sw_n + (u32)p * 512u, gW + ((u64)(p_base[p] + g1 * 16u) << 2u));
            if (tid < 64u)
                cp_async16(sa_base + nxt * 1024u, gA + ((u64)(a_base + g1) << 2u));
            cp_async_commit();
        }

        u32 b00, b01, b10, b11;
        {
            u32 addr = cvta_shared_u32(&shA[cur][wt + ldb_t_off][ldb_col]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                : "r"(addr)
            );
        }

        float d00 = Ad[ad_base[0][0] + b], d01 = Ad[ad_base[0][1] + b];
        float d10 = Ad[ad_base[1][0] + b], d11 = Ad[ad_base[1][1] + b];

        #pragma unroll
        for (int i = 0; i < 2; i++) {
            u32 a0, a1, a2, a3;
            u32 addr = cvta_shared_u32(&shW[cur][wr + (u32)i * 16u + ldm_r_off][ldm_col]);
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                : "r"(addr)
            );
            i32 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            acc[i][0][0] = fma_rn((float)c0, d00, acc[i][0][0]);
            acc[i][0][1] = fma_rn((float)c1, d01, acc[i][0][1]);
            acc[i][0][2] = fma_rn((float)c2, d00, acc[i][0][2]);
            acc[i][0][3] = fma_rn((float)c3, d01, acc[i][0][3]);

            c0 = c1 = c2 = c3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            acc[i][1][0] = fma_rn((float)c0, d10, acc[i][1][0]);
            acc[i][1][1] = fma_rn((float)c1, d11, acc[i][1][1]);
            acc[i][1][2] = fma_rn((float)c2, d10, acc[i][1][2]);
            acc[i][1][3] = fma_rn((float)c3, d11, acc[i][1][3]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; i++) {
        u32 r_lo = r0 + wr + (u32)i * 16u + gid;
        u32 r_hi = r_lo + 8u;
        float ws_lo = r_lo < R ? F[ws_off + r_lo] : 0.0f;
        float ws_hi = r_hi < R ? F[ws_off + r_hi] : 0.0f;
        float b_lo  = ((flags & 1u) && r_lo < R) ? F[bias_off + r_lo] : 0.0f;
        float b_hi  = ((flags & 1u) && r_hi < R) ? F[bias_off + r_hi] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            u32 tc0 = t0 + wt + (u32)j * 8u + tig * 2u;
            u32 tc1 = tc0 + 1u;
            if (r_lo < R && tc0 < T) {
                float v = mul_rn(acc[i][j][0], ws_lo);
                if (flags & 1u)  v = add_rn(v, b_lo);
                if (flags & 2u)  v = add_rn(Out[tc0 * os + r_lo], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc0 * os + r_lo] = v;
            }
            if (r_lo < R && tc1 < T) {
                float v = mul_rn(acc[i][j][1], ws_lo);
                if (flags & 1u)  v = add_rn(v, b_lo);
                if (flags & 2u)  v = add_rn(Out[tc1 * os + r_lo], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc1 * os + r_lo] = v;
            }
            if (r_hi < R && tc0 < T) {
                float v = mul_rn(acc[i][j][2], ws_hi);
                if (flags & 1u)  v = add_rn(v, b_hi);
                if (flags & 2u)  v = add_rn(Out[tc0 * os + r_hi], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc0 * os + r_hi] = v;
            }
            if (r_hi < R && tc1 < T) {
                float v = mul_rn(acc[i][j][3], ws_hi);
                if (flags & 1u)  v = add_rn(v, b_hi);
                if (flags & 2u)  v = add_rn(Out[tc1 * os + r_hi], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tc1 * os + r_hi] = v;
            }
        }
    }
}

/* ------------------------------------------- Single-pass decoder MMA --- */
/* Small-T (1..16) single-pass PK_Q8 Tensor Core GEMM: 16 rows x up to 16
 * tokens per CTA (grid.y = 1!), 8 warps (256 threads) splitting K.
 * Each warp double-buffers its 512-byte PK_Q8 weight blocks via 100%-coalesced
 * 16-byte cp.async.cg.shared.global (L2-only, keeping Aq/Ad hot in L1!) into a
 * bank-conflict-free XOR-swizzled union sharing the same 8704-byte smem as the
 * epilogue reduction buffer (zero extra smem, zero CTA barriers in K-loop). */
union dec_mma_smem {
    u32   w[2][128];   /* 2 double-buffered 512 B weight blocks = 1024 B */
    float red[16][17]; /* 16 rows x 17 padded cols = 1088 B (16 B aligned) */
};

static __device__ __attribute__((always_inline)) void dec_mma_panel(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad, float *Out,
    u32 panel, u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 flags,
    union dec_mma_smem smem[8])
{
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 gid  = lane >> 2u;   /* 0..7 */
    u32 tig  = lane & 3u;    /* 0..3 */

    u32 K4 = K >> 2u;
    u32 nb = K >> 5u;
    u32 b_start = (warp * nb) >> 3u;
    u32 b_end   = ((warp + 1u) * nb) >> 3u;
    u64 pbase   = (u64)w_off + (u64)panel * K4 * 16ull;

    /* 16-byte XOR-swizzled shared store/load indices: 0 bank conflicts on both
     * cp.async16 writes (32 lanes x 16 B = 512 B) and mma A-fragment reads! */
    u32 sw_chunk = (gid << 2u) | (tig ^ (gid & 2u));
    u32 dst0     = cvta_shared_u32(&smem[warp].w[0][sw_chunk * 4u]);
    u32 dst1     = cvta_shared_u32(&smem[warp].w[1][sw_chunk * 4u]);
    u32 a_r0     = gid ^ ((tig & 2u) << 2u);
    u32 a_r1     = (gid + 8u) ^ ((tig & 2u) << 2u);
    u32 a0_off   = (tig << 4u) | a_r0;
    u32 a1_off   = (tig << 4u) | a_r1;
    u32 a2_off   = ((tig + 4u) << 4u) | a_r0;
    u32 a3_off   = ((tig + 4u) << 4u) | a_r1;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    u32 tb0 = (gid < T) ? gid : (T - 1u);
    u32 ab0 = tb0 * K4 + tig;
    u32 tc00 = (tig * 2u      < T) ? (tig * 2u)      : (T - 1u);
    u32 tc01 = (tig * 2u + 1u < T) ? (tig * 2u + 1u) : (T - 1u);
    u32 ad00 = tc00 * nb;
    u32 ad01 = tc01 * nb;

    if (b_start < b_end) {
        cp_async16(dst0, cvta_global_u64(W + pbase + (u64)b_start * 128ull + lane * 4u));
        cp_async_commit();
    }

    if (T <= 8u) {
        u32 cur = 0u;
        for (u32 b = b_start; b < b_end; b++) {
            if (b + 1u < b_end) {
                cp_async16(cur ? dst0 : dst1,
                           cvta_global_u64(W + pbase + (u64)(b + 1u) * 128ull + lane * 4u));
                cp_async_commit();
                cp_async_wait1();
            } else {
                cp_async_wait0();
            }
            sync_warp();
            const u32 *sw = smem[warp].w[cur];
            u32 a0 = sw[a0_off];
            u32 a1 = sw[a1_off];
            u32 a2 = sw[a2_off];
            u32 a3 = sw[a3_off];
            cur ^= 1u;

            u32 b0 = Aq[ab0 + b * 8u];
            u32 b1 = Aq[ab0 + b * 8u + 4u];
            i32 d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            float sc0 = Ad[ad00 + b];
            float sc1 = Ad[ad01 + b];
            c00 = fma_rn((float)d0, sc0, c00);
            c01 = fma_rn((float)d1, sc1, c01);
            c02 = fma_rn((float)d2, sc0, c02);
            c03 = fma_rn((float)d3, sc1, c03);
        }
        sync_warp();
        smem[warp].red[gid     ][tig * 2u     ] = c00;
        smem[warp].red[gid     ][tig * 2u + 1u] = c01;
        smem[warp].red[gid + 8u][tig * 2u     ] = c02;
        smem[warp].red[gid + 8u][tig * 2u + 1u] = c03;
    } else {
        u32 tb1  = (8u + gid < T) ? (8u + gid) : (T - 1u);
        u32 ab1  = tb1 * K4 + tig;
        u32 tc10 = (8u + tig * 2u      < T) ? (8u + tig * 2u)      : (T - 1u);
        u32 tc11 = (8u + tig * 2u + 1u < T) ? (8u + tig * 2u + 1u) : (T - 1u);
        u32 ad10 = tc10 * nb;
        u32 ad11 = tc11 * nb;
        u32 cur = 0u;
        for (u32 b = b_start; b < b_end; b++) {
            if (b + 1u < b_end) {
                cp_async16(cur ? dst0 : dst1,
                           cvta_global_u64(W + pbase + (u64)(b + 1u) * 128ull + lane * 4u));
                cp_async_commit();
                cp_async_wait1();
            } else {
                cp_async_wait0();
            }
            sync_warp();
            const u32 *sw = smem[warp].w[cur];
            u32 a0 = sw[a0_off];
            u32 a1 = sw[a1_off];
            u32 a2 = sw[a2_off];
            u32 a3 = sw[a3_off];
            cur ^= 1u;

            u32 b00 = Aq[ab0 + b * 8u], b01 = Aq[ab0 + b * 8u + 4u];
            u32 b10 = Aq[ab1 + b * 8u], b11 = Aq[ab1 + b * 8u + 4u];

            i32 d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            float sc00 = Ad[ad00 + b], sc01 = Ad[ad01 + b];
            c00 = fma_rn((float)d0, sc00, c00);
            c01 = fma_rn((float)d1, sc01, c01);
            c02 = fma_rn((float)d2, sc00, c02);
            c03 = fma_rn((float)d3, sc01, c03);

            i32 e0 = 0, e1 = 0, e2 = 0, e3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                : "=r"(e0), "=r"(e1), "=r"(e2), "=r"(e3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11),
                  "r"(0), "r"(0), "r"(0), "r"(0)
            );
            float sc10 = Ad[ad10 + b], sc11 = Ad[ad11 + b];
            c10 = fma_rn((float)e0, sc10, c10);
            c11 = fma_rn((float)e1, sc11, c11);
            c12 = fma_rn((float)e2, sc10, c12);
            c13 = fma_rn((float)e3, sc11, c13);
        }
        sync_warp();
        smem[warp].red[gid     ][tig * 2u      ] = c00;
        smem[warp].red[gid     ][tig * 2u +  1u] = c01;
        smem[warp].red[gid + 8u][tig * 2u      ] = c02;
        smem[warp].red[gid + 8u][tig * 2u +  1u] = c03;
        smem[warp].red[gid     ][8u + tig * 2u ] = c10;
        smem[warp].red[gid     ][9u + tig * 2u ] = c11;
        smem[warp].red[gid + 8u][8u + tig * 2u ] = c12;
        smem[warp].red[gid + 8u][9u + tig * 2u ] = c13;
    }
    sync_threads();

    u32 r_loc = tid & 15u;
    u32 t     = tid >> 4u;
    u32 r     = panel * 16u + r_loc;
    if (t < T && r < R) {
        float sum = 0.0f;
        #pragma unroll
        for (u32 w = 0u; w < 8u; w++)
            sum = add_rn(sum, smem[w].red[r_loc][t]);
        float v = mul_rn(sum, F[ws_off + r]);
        u32 oi = t * os + r;
        if (flags & 2u) v = add_rn(Out[oi], v);
        Out[oi] = v;
    }
}

/* Grid: (R / 16, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_gemm_q8_mma(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad, float *Out,
    u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 flags)
{
    __shared__ union dec_mma_smem smem[8];
    dec_mma_panel(W, F, Aq, Ad, Out, cta_x(), R, K, T, os, w_off, ws_off, flags, smem);
}

/* Grid: ((Rq + Rk + Rv) / 16, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_gemm_q8_qkv_mma(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad,
    float *OutQ, float *OutK, float *OutV,
    u32 Rq, u32 Rk, u32 Rv, u32 K, u32 T,
    u32 wq, u32 wsq, u32 wk, u32 wsk, u32 wv, u32 wsv)
{
    __shared__ union dec_mma_smem smem[8];
    u32 p  = cta_x();
    u32 pq = Rq >> 4u;
    u32 pk = Rk >> 4u;
    float *Out; u32 R, w_off, ws_off;
    if (p < pq) {
        Out = OutQ; R = Rq; w_off = wq; ws_off = wsq;
    } else if (p < pq + pk) {
        p -= pq; Out = OutK; R = Rk; w_off = wk; ws_off = wsk;
    } else {
        p -= (pq + pk); Out = OutV; R = Rv; w_off = wv; ws_off = wsv;
    }
    dec_mma_panel(W, F, Aq, Ad, Out, p, R, K, T, R, w_off, ws_off, 0u, smem);
}

/* Grid: ((R0 + R1) / 16, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_gemm_q8_pair_mma(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad,
    float *Out0, float *Out1,
    u32 R0, u32 R1, u32 K, u32 T,
    u32 w0, u32 ws0, u32 w1, u32 ws1)
{
    __shared__ union dec_mma_smem smem[8];
    u32 p  = cta_x();
    u32 p0 = R0 >> 4u;
    float *Out; u32 R, w_off, ws_off;
    if (p < p0) {
        Out = Out0; R = R0; w_off = w0; ws_off = ws0;
    } else {
        p -= p0; Out = Out1; R = R1; w_off = w1; ws_off = ws1;
    }
    dec_mma_panel(W, F, Aq, Ad, Out, p, R, K, T, R, w_off, ws_off, 0u, smem);
}

/* -------------------------------- Small-T high-occupancy 16x16 split-K4 --- */
/* 16x16 output tile, 4 warps (128 threads) splitting K by 4 with ZERO shared
 * memory and ZERO barriers inside the K-loop. Saturates all SMs on small-T
 * shapes like Nemotron-3 Diarization (R=512, K=2048, T=160 -> 320 CTAs, 1280
 * warps vs only 40 CTAs on 64x32!). */
static __device__ __attribute__((always_inline)) void mma_tile_16x16_sk4(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad, float *Out,
    u32 panel, u32 t0, u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 bias_off, u32 flags,
    float s_red[4][16][17])
{
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    u32 gid  = lane >> 2u;
    u32 tig  = lane & 3u;

    u32 K4 = K >> 2u;
    u32 nb = K >> 5u;
    u32 b_start = (warp * nb) >> 2u;
    u32 b_end   = ((warp + 1u) * nb) >> 2u;
    u32 pbase   = w_off + panel * K4 * 16u;

    u32 remT = T - t0;
    u32 tb0  = t0 + ((gid      < remT) ? gid        : (remT - 1u));
    u32 tb1  = t0 + ((8u + gid < remT) ? (8u + gid) : (remT - 1u));
    u32 ab0  = tb0 * K4 + tig;
    u32 ab1  = tb1 * K4 + tig;

    u32 tc00 = t0 + ((tig * 2u      < remT) ? (tig * 2u)      : (remT - 1u));
    u32 tc01 = t0 + ((tig * 2u + 1u < remT) ? (tig * 2u + 1u) : (remT - 1u));
    u32 tc10 = t0 + ((8u + tig * 2u < remT) ? (8u + tig * 2u) : (remT - 1u));
    u32 tc11 = t0 + ((9u + tig * 2u < remT) ? (9u + tig * 2u) : (remT - 1u));
    u32 ad00 = tc00 * nb, ad01 = tc01 * nb;
    u32 ad10 = tc10 * nb, ad11 = tc11 * nb;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

    for (u32 b = b_start; b < b_end; b++) {
        u32 wb = pbase + b * 128u;
        u32 a0 = W[wb + tig * 16u + gid];
        u32 a1 = W[wb + tig * 16u + gid + 8u];
        u32 a2 = W[wb + (tig + 4u) * 16u + gid];
        u32 a3 = W[wb + (tig + 4u) * 16u + gid + 8u];

        u32 b00 = Aq[ab0 + b * 8u], b01 = Aq[ab0 + b * 8u + 4u];
        u32 b10 = Aq[ab1 + b * 8u], b11 = Aq[ab1 + b * 8u + 4u];

        i32 d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01),
              "r"(0), "r"(0), "r"(0), "r"(0)
        );
        float sc00 = Ad[ad00 + b], sc01 = Ad[ad01 + b];
        c00 = fma_rn((float)d0, sc00, c00);
        c01 = fma_rn((float)d1, sc01, c01);
        c02 = fma_rn((float)d2, sc00, c02);
        c03 = fma_rn((float)d3, sc01, c03);

        i32 e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
            : "=r"(e0), "=r"(e1), "=r"(e2), "=r"(e3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11),
              "r"(0), "r"(0), "r"(0), "r"(0)
        );
        float sc10 = Ad[ad10 + b], sc11 = Ad[ad11 + b];
        c10 = fma_rn((float)e0, sc10, c10);
        c11 = fma_rn((float)e1, sc11, c11);
        c12 = fma_rn((float)e2, sc10, c12);
        c13 = fma_rn((float)e3, sc11, c13);
    }

    s_red[warp][gid     ][tig * 2u      ] = c00;
    s_red[warp][gid     ][tig * 2u +  1u] = c01;
    s_red[warp][gid + 8u][tig * 2u      ] = c02;
    s_red[warp][gid + 8u][tig * 2u +  1u] = c03;
    s_red[warp][gid     ][8u + tig * 2u ] = c10;
    s_red[warp][gid     ][9u + tig * 2u ] = c11;
    s_red[warp][gid + 8u][8u + tig * 2u ] = c12;
    s_red[warp][gid + 8u][9u + tig * 2u ] = c13;
    sync_threads();

    u32 r_loc = tid & 15u;
    u32 t_loc = tid >> 4u; /* 0..7 */
    u32 r     = panel * 16u + r_loc;
    if (r < R) {
        float ws = F[ws_off + r];
        float bi = (flags & 1u) ? F[bias_off + r] : 0.0f;
        #pragma unroll
        for (u32 half = 0u; half < 2u; half++) {
            u32 tl = t_loc + half * 8u;
            u32 tg = t0 + tl;
            if (tg < T) {
                float sum = add_rn(add_rn(s_red[0][r_loc][tl], s_red[1][r_loc][tl]),
                                   add_rn(s_red[2][r_loc][tl], s_red[3][r_loc][tl]));
                float v = mul_rn(sum, ws);
                if (flags & 1u)  v = add_rn(v, bi);
                if (flags & 2u)  v = add_rn(Out[tg * os + r], v);
                if (flags & 28u) v = cu_act(v, flags);
                Out[tg * os + r] = v;
            }
        }
    }
}

/* Grid: (R / 16, (T + 15) / 16, 1), Block: (128, 1, 1). */
extern "C" __global__ void gemm_q8_mma_16x16_sk4(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad, float *Out,
    u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 bias_off, u32 flags)
{
    __shared__ float s_red[4][16][17];
    mma_tile_16x16_sk4(W, F, Aq, Ad, Out, cta_x(), cta_y() * 16u, R, K, T, os,
                       w_off, ws_off, bias_off, flags, s_red);
}

/* -------------------------- 1-warp TF32 Tensor Core FlashAttention (dk=64) --- */
/* Grid: (H, (T + 15) / 16, 1), Block: (32, 1, 1).
 * Keeps all of Q[16x64] (32 TF32 regs) and O[16x64] (32 FP32 regs) in registers,
 * runs both Q*K^T and P*V on sm_80+ mma.sync.m16n8k8.tf32 Tensor Cores with
 * ZERO shared memory and ZERO barriers inside the KV loop, and fuses PK_Q8
 * quantization into the epilogue. */
static __device__ inline void mma_tf32_acc(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

static __device__ inline float lane4_max(float v) {
    v = fmaxf_cu(v, shfl_bfly_f32(v, 2u));
    v = fmaxf_cu(v, shfl_bfly_f32(v, 1u));
    return v;
}

static __device__ inline float lane4_sum(float v) {
    v = add_rn(v, shfl_bfly_f32(v, 2u));
    v = add_rn(v, shfl_bfly_f32(v, 1u));
    return v;
}

extern "C" __global__ void rope_attn_tf32_dk64(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 T, u32 D, u32 S_in, u32 H, float scale)
{
    /* 16 KB total: sK[32][64] + sV[32][64] with 16-byte XOR bank swizzle.
     * cp.async.cg streams K[j0+1] while P*V runs and V[j0] while Q*K^T runs! */
    __shared__ float sK[32][64];
    __shared__ float sV[32][64];

    u32 lane = tid_x();          /* 0..31 (single warp!) */
    u32 gid  = lane >> 2u;       /* 0..7 */
    u32 tig  = lane & 3u;        /* 0..3 */
    u32 h    = cta_x();
    u32 i0   = cta_y() * 16u;
    u32 ho   = h * 64u;

    /* 128-bit cp.async coordinates: 32 threads load 2 rows x 16 floats per iter (16 iters = 32x64) */
    u32 ld_c4 = lane & 15u;      /* 0..15 f4_t along dk=64 */
    u32 ld_r0 = lane >> 4u;      /* 0 or 1 */
    u64 gK    = cvta_global_u64(K);
    u64 gV    = cvta_global_u64(V);
    u32 sk_base = cvta_shared_u32(&sK[0][0]);
    u32 sv_base = cvta_shared_u32(&sV[0][0]);

    /* Issue async load of K[0..31] right away so it overlaps Q loading! */
    #pragma unroll
    for (u32 rs = 0u; rs < 32u; rs += 2u) {
        u32 r   = rs + ld_r0;
        u32 rg  = (r < T) ? r : (T - 1u);
        u32 swc = ld_c4 ^ ((r & 3u) << 1u);
        cp_async16(sk_base + (r * 64u + swc * 4u) * 4u,
                   gK + ((u64)(rg * S_in + ho + ld_c4 * 4u) << 2u));
    }
    cp_async_commit();

    /* Load Q[16x64] scaled by (scale * log2(e)) into TF32 registers ONCE */
    float sc_log2 = mul_rn(scale, 1.4426950408889634f);
    u32 qr0 = (i0 + gid < T)      ? (i0 + gid)      : (T - 1u);
    u32 qr1 = (i0 + gid + 8u < T) ? (i0 + gid + 8u) : (T - 1u);
    u32 qb0 = qr0 * S_in + ho;
    u32 qb1 = qr1 * S_in + ho;

    u32 q[8][4];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        q[k][0] = cvt_tf32(mul_rn(Q[qb0 + (u32)k * 8u + tig],      sc_log2));
        q[k][1] = cvt_tf32(mul_rn(Q[qb1 + (u32)k * 8u + tig],      sc_log2));
        q[k][2] = cvt_tf32(mul_rn(Q[qb0 + (u32)k * 8u + tig + 4u], sc_log2));
        q[k][3] = cvt_tf32(mul_rn(Q[qb1 + (u32)k * 8u + tig + 4u], sc_log2));
    }

    float o[8][4];
    #pragma unroll
    for (int n = 0; n < 8; n++)
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    float m0 = -3.402823466e38f, m1 = -3.402823466e38f;
    float l0 = 0.0f, l1 = 0.0f;

    u32 b4   = gid * 4u;
    u32 s_lo = b4 + (tig >> 1u);
    u32 s_hi = b4 + 2u + (tig >> 1u);
    bool odd = (tig & 1u) != 0u;
    u32 ldm_row = lane & 7u;
    u32 ldm_hlf = (lane >> 3u) & 1u;

    for (u32 j0 = 0u; j0 < T; j0 += 32u) {
        /* Wait for K[j0], then immediately prefetch V[j0] into sV! */
        cp_async_wait0();
        sync_warp();

        #pragma unroll
        for (u32 rs = 0u; rs < 32u; rs += 2u) {
            u32 r   = rs + ld_r0;
            u32 rg  = (j0 + r < T) ? (j0 + r) : (T - 1u);
            u32 swc = ld_c4 ^ ((r & 3u) << 1u);
            cp_async16(sv_base + (r * 64u + swc * 4u) * 4u,
                       gV + ((u64)(rg * S_in + ho + ld_c4 * 4u) << 2u));
        }
        cp_async_commit();

        float s[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            u32 r_ld = (u32)nt * 8u + ldm_row;
            u32 swz  = (r_ld & 3u) << 1u;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                u32 c4 = ((u32)k * 2u + ldm_hlf) ^ swz;
                u32 addr = sk_base + (r_ld * 64u + c4 * 4u) * 4u;
                float f0, f1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                    : "=f"(f0), "=f"(f1) : "r"(addr)
                );
                u32 b0 = cvt_tf32(f0);
                u32 b1 = cvt_tf32(f1);
                mma_tf32_acc(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                             q[k][0], q[k][1], q[k][2], q[k][3], b0, b1);
            }
            if (j0 + (u32)nt * 8u + tig * 2u >= T)      { s[nt][0] = -3.402823466e38f; s[nt][2] = -3.402823466e38f; }
            if (j0 + (u32)nt * 8u + tig * 2u + 1u >= T) { s[nt][1] = -3.402823466e38f; s[nt][3] = -3.402823466e38f; }
        }

        float rm0 = fmaxf_cu(fmaxf_cu(fmaxf_cu(s[0][0], s[0][1]), fmaxf_cu(s[1][0], s[1][1])),
                             fmaxf_cu(fmaxf_cu(s[2][0], s[2][1]), fmaxf_cu(s[3][0], s[3][1])));
        float rm1 = fmaxf_cu(fmaxf_cu(fmaxf_cu(s[0][2], s[0][3]), fmaxf_cu(s[1][2], s[1][3])),
                             fmaxf_cu(fmaxf_cu(s[2][2], s[2][3]), fmaxf_cu(s[3][2], s[3][3])));
        rm0 = lane4_max(rm0);
        rm1 = lane4_max(rm1);

        float mn0 = fmaxf_cu(m0, rm0);
        float mn1 = fmaxf_cu(m1, rm1);
        float a0  = (j0 > 0u) ? ex2_approx(sub_rn(m0, mn0)) : 0.0f;
        float a1  = (j0 > 0u) ? ex2_approx(sub_rn(m1, mn1)) : 0.0f;

        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            bool v0 = (j0 + (u32)nt * 8u + tig * 2u) < T;
            bool v1 = (j0 + (u32)nt * 8u + tig * 2u + 1u) < T;
            s[nt][0] = v0 ? ex2_approx(sub_rn(s[nt][0], mn0)) : 0.0f;
            s[nt][1] = v1 ? ex2_approx(sub_rn(s[nt][1], mn0)) : 0.0f;
            s[nt][2] = v0 ? ex2_approx(sub_rn(s[nt][2], mn1)) : 0.0f;
            s[nt][3] = v1 ? ex2_approx(sub_rn(s[nt][3], mn1)) : 0.0f;
            rs0 = add_rn(rs0, add_rn(s[nt][0], s[nt][1]));
            rs1 = add_rn(rs1, add_rn(s[nt][2], s[nt][3]));
        }
        rs0 = lane4_sum(rs0);
        rs1 = lane4_sum(rs1);

        #pragma unroll
        for (int n = 0; n < 8; n++) {
            o[n][0] = mul_rn(o[n][0], a0);
            o[n][1] = mul_rn(o[n][1], a0);
            o[n][2] = mul_rn(o[n][2], a1);
            o[n][3] = mul_rn(o[n][3], a1);
        }

        /* Wait for V[j0], then immediately prefetch K[j0+32] into sK! */
        cp_async_wait0();
        sync_warp();

        if (j0 + 32u < T) {
            u32 jn = j0 + 32u;
            #pragma unroll
            for (u32 rs = 0u; rs < 32u; rs += 2u) {
                u32 r   = rs + ld_r0;
                u32 rg  = (jn + r < T) ? (jn + r) : (T - 1u);
                u32 swc = ld_c4 ^ ((r & 3u) << 1u);
                cp_async16(sk_base + (r * 64u + swc * 4u) * 4u,
                           gK + ((u64)(rg * S_in + ho + ld_c4 * 4u) << 2u));
            }
            cp_async_commit();
        }

        u32 vswz = tig << 3u;
        #pragma unroll
        for (int kt = 0; kt < 4; kt++) {
            float p00 = shfl_idx_f32(s[kt][0], s_lo), p01 = shfl_idx_f32(s[kt][1], s_lo);
            float p10 = shfl_idx_f32(s[kt][2], s_lo), p11 = shfl_idx_f32(s[kt][3], s_lo);
            float p20 = shfl_idx_f32(s[kt][0], s_hi), p21 = shfl_idx_f32(s[kt][1], s_hi);
            float p30 = shfl_idx_f32(s[kt][2], s_hi), p31 = shfl_idx_f32(s[kt][3], s_hi);
            u32 pa0 = cvt_tf32(odd ? p01 : p00);
            u32 pa1 = cvt_tf32(odd ? p11 : p10);
            u32 pa2 = cvt_tf32(odd ? p21 : p20);
            u32 pa3 = cvt_tf32(odd ? p31 : p30);

            u32 vr0 = (u32)kt * 8u + tig;
            u32 vr1 = vr0 + 4u;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                u32 col = (((u32)n * 8u) ^ vswz) + gid;
                u32 b0 = cvt_tf32(sV[vr0][col]);
                u32 b1 = cvt_tf32(sV[vr1][col]);
                mma_tf32_acc(o[n][0], o[n][1], o[n][2], o[n][3], pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        l0 = add_rn(mul_rn(l0, a0), rs0); m0 = mn0;
        l1 = add_rn(mul_rn(l1, a1), rs1); m1 = mn1;
    }

    /* Reuse sK[0..15][0..63] as epilogue scratch (0 extra smem!) */
    sync_warp();
    float inv0 = div_rn(1.0f, l0);
    float inv1 = div_rn(1.0f, l1);
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        u32 col = (u32)n * 8u + tig * 2u;
        sK[gid     ][col     ] = mul_rn(o[n][0], inv0);
        sK[gid     ][col + 1u] = mul_rn(o[n][1], inv0);
        sK[gid + 8u][col     ] = mul_rn(o[n][2], inv1);
        sK[gid + 8u][col + 1u] = mul_rn(o[n][3], inv1);
    }
    sync_warp();

    /* Coalesced epilogue: 4 groups of 8 lanes -> 2 rows x 2 qb=32 blocks per iter */
    u32 lane8 = lane & 7u;
    u32 grp   = lane >> 3u;
    u32 dr    = grp >> 1u;   /* 0 or 1 */
    u32 blk   = grp & 1u;    /* 0 or 1 */
    u32 nb_d  = D >> 5u;
    u32 d_off = blk * 32u + lane8 * 4u;

    for (u32 r0 = 0u; r0 < 16u; r0 += 2u) {
        u32 rl = r0 + dr;
        u32 rg = i0 + rl;
        bool valid = rg < T;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            v0 = sK[rl][d_off + 0u];
            v1 = sK[rl][d_off + 1u];
            v2 = sK[rl][d_off + 2u];
            v3 = sK[rl][d_off + 3u];
        }
        if (Au) {
            u32 g_blk = rg * nb_d + (ho >> 5u) + blk;
            cu_quant8_group(v0, v1, v2, v3, lane8,
                            valid ? &Au[g_blk * 8u + lane8] : (u32 *)0,
                            valid ? &Ad[g_blk] : (float *)0,
                            valid);
        } else if (valid) {
            u32 base = rg * D + ho + d_off;
            Out[base + 0u] = v0; Out[base + 1u] = v1;
            Out[base + 2u] = v2; Out[base + 3u] = v3;
        }
    }
}

/* ---------- 1-warp TF32 Tensor Core FlashAttention for Cohere (dk=96/128) --- */
/* Grid: (H, (T_stride + 15) / 16, B), Block: (32, 1, 1).
 * K_TILE=16, 12-16 KB smem (sK + sV double-buffered via cp.async16),
 * zero bar.sync, batched via Lens[bi], fused PK_Q8 output into (Au, Ad). */
template<u32 DK>
static __device__ __attribute__((always_inline)) void cohere_attn_tf32_core(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 T_stride, u32 D, u32 S_in, u32 H, float scale,
    const u32 *Lens)
{
    enum { NK8 = DK / 8u, NBLK32 = DK / 32u };
    __shared__ float sK[16][DK];
    __shared__ float sV[16][DK];

    u32 lane   = tid_x();        /* 0..31 (single warp!) */
    u32 gid    = lane >> 2u;     /* 0..7 */
    u32 tig    = lane & 3u;      /* 0..3 */
    u32 lane8  = lane & 7u;
    u32 grp    = lane >> 3u;     /* 0..3 */
    u32 h      = cta_x();
    u32 i0     = cta_y() * 16u;
    u32 bi     = cta_z();
    u32 T      = Lens[bi];
    u32 base_t = bi * T_stride;
    u32 ho     = h * DK;
    u32 nb_d   = D >> 5u;

    if (i0 >= T) {
        for (u32 r0 = 0u; r0 < 16u; r0 += 4u) {
            u32 rg = i0 + r0 + grp;
            if (rg < T_stride) {
                u32 row = base_t + rg;
                #pragma unroll
                for (u32 blk = 0u; blk < NBLK32; blk++) {
                    if (Au) {
                        u32 g_blk = row * nb_d + (ho >> 5u) + blk;
                        Au[g_blk * 8u + lane8] = 0u;
                        if (lane8 == 0u) Ad[g_blk] = 0.0f;
                    } else {
                        u32 b = row * D + ho + blk * 32u + lane8 * 4u;
                        Out[b] = Out[b + 1u] = Out[b + 2u] = Out[b + 3u] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    u64 gK = cvta_global_u64(K);
    u64 gV = cvta_global_u64(V);
    u32 sk_base = cvta_shared_u32(&sK[0][0]);
    u32 sv_base = cvta_shared_u32(&sV[0][0]);

    auto load_tile16 = [&](u32 dst_base, u64 gSrc, u32 j0) {
        if (DK == 128u) {
            u32 c4 = lane;
            #pragma unroll 4
            for (u32 r = 0u; r < 16u; r++) {
                u32 rg  = base_t + ((j0 + r < T) ? (j0 + r) : (T - 1u));
                u32 swc = c4 ^ ((r & 3u) << 1u);
                cp_async16(dst_base + (r * DK + swc * 4u) * 4u,
                           gSrc + ((u64)(rg * S_in + ho + c4 * 4u) << 2u));
            }
        } else {
            /* DK == 96: 24 f4_t per row -> 4 rows x 3 groups of 8 f4_t */
            u32 lc4 = lane & 7u;
            u32 lr0 = lane >> 3u;
            for (u32 rs = 0u; rs < 16u; rs += 4u) {
                u32 r  = rs + lr0;
                u32 rg = base_t + ((j0 + r < T) ? (j0 + r) : (T - 1u));
                u32 sw = (r & 3u) << 1u;
                #pragma unroll
                for (u32 g = 0u; g < 3u; g++) {
                    u32 c4  = g * 8u + lc4;
                    u32 swc = c4 ^ sw;
                    cp_async16(dst_base + (r * DK + swc * 4u) * 4u,
                               gSrc + ((u64)(rg * S_in + ho + c4 * 4u) << 2u));
                }
            }
        }
        cp_async_commit();
    };

    /* Prefetch K[0..15] while Q loads into registers! */
    load_tile16(sk_base, gK, 0u);

    float sc_log2 = mul_rn(scale, 1.4426950408889634f);
    u32 qr0 = base_t + ((i0 + gid < T)      ? (i0 + gid)      : (T - 1u));
    u32 qr1 = base_t + ((i0 + gid + 8u < T) ? (i0 + gid + 8u) : (T - 1u));
    u32 qb0 = qr0 * S_in + ho;
    u32 qb1 = qr1 * S_in + ho;

    u32 q[NK8][4];
    #pragma unroll
    for (u32 k = 0u; k < NK8; k++) {
        q[k][0] = cvt_tf32(mul_rn(Q[qb0 + k * 8u + tig],      sc_log2));
        q[k][1] = cvt_tf32(mul_rn(Q[qb1 + k * 8u + tig],      sc_log2));
        q[k][2] = cvt_tf32(mul_rn(Q[qb0 + k * 8u + tig + 4u], sc_log2));
        q[k][3] = cvt_tf32(mul_rn(Q[qb1 + k * 8u + tig + 4u], sc_log2));
    }

    float o[NK8][4];
    #pragma unroll
    for (u32 n = 0u; n < NK8; n++)
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    float m0 = -3.402823466e38f, m1 = -3.402823466e38f;
    float l0 = 0.0f, l1 = 0.0f;

    u32 b4      = gid * 4u;
    u32 s_lo    = b4 + (tig >> 1u);
    u32 s_hi    = b4 + 2u + (tig >> 1u);
    bool odd    = (tig & 1u) != 0u;
    u32 ldm_row = lane & 7u;
    u32 ldm_hlf = (lane >> 3u) & 1u;
    u32 vswz    = tig << 3u;

    for (u32 j0 = 0u; j0 < T; j0 += 16u) {
        cp_async_wait0();
        sync_warp();
        load_tile16(sv_base, gV, j0);

        float s[2][4];
        #pragma unroll
        for (u32 nt = 0u; nt < 2u; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            u32 r_ld = nt * 8u + ldm_row;
            u32 swz  = (r_ld & 3u) << 1u;
            #pragma unroll
            for (u32 k = 0u; k < NK8; k++) {
                u32 c4   = (k * 2u + ldm_hlf) ^ swz;
                u32 addr = sk_base + (r_ld * DK + c4 * 4u) * 4u;
                float f0, f1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                    : "=f"(f0), "=f"(f1) : "r"(addr)
                );
                mma_tf32_acc(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                             q[k][0], q[k][1], q[k][2], q[k][3],
                             cvt_tf32(f0), cvt_tf32(f1));
            }
            if (j0 + nt * 8u + tig * 2u >= T)      { s[nt][0] = -3.402823466e38f; s[nt][2] = -3.402823466e38f; }
            if (j0 + nt * 8u + tig * 2u + 1u >= T) { s[nt][1] = -3.402823466e38f; s[nt][3] = -3.402823466e38f; }
        }

        float rm0 = lane4_max(fmaxf_cu(fmaxf_cu(s[0][0], s[0][1]), fmaxf_cu(s[1][0], s[1][1])));
        float rm1 = lane4_max(fmaxf_cu(fmaxf_cu(s[0][2], s[0][3]), fmaxf_cu(s[1][2], s[1][3])));
        float mn0 = fmaxf_cu(m0, rm0);
        float mn1 = fmaxf_cu(m1, rm1);
        float a0  = (j0 > 0u) ? ex2_approx(sub_rn(m0, mn0)) : 0.0f;
        float a1  = (j0 > 0u) ? ex2_approx(sub_rn(m1, mn1)) : 0.0f;

        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (u32 nt = 0u; nt < 2u; nt++) {
            bool v0 = (j0 + nt * 8u + tig * 2u) < T;
            bool v1 = (j0 + nt * 8u + tig * 2u + 1u) < T;
            s[nt][0] = v0 ? ex2_approx(sub_rn(s[nt][0], mn0)) : 0.0f;
            s[nt][1] = v1 ? ex2_approx(sub_rn(s[nt][1], mn0)) : 0.0f;
            s[nt][2] = v0 ? ex2_approx(sub_rn(s[nt][2], mn1)) : 0.0f;
            s[nt][3] = v1 ? ex2_approx(sub_rn(s[nt][3], mn1)) : 0.0f;
            rs0 = add_rn(rs0, add_rn(s[nt][0], s[nt][1]));
            rs1 = add_rn(rs1, add_rn(s[nt][2], s[nt][3]));
        }
        rs0 = lane4_sum(rs0);
        rs1 = lane4_sum(rs1);

        #pragma unroll
        for (u32 n = 0u; n < NK8; n++) {
            o[n][0] = mul_rn(o[n][0], a0);
            o[n][1] = mul_rn(o[n][1], a0);
            o[n][2] = mul_rn(o[n][2], a1);
            o[n][3] = mul_rn(o[n][3], a1);
        }

        cp_async_wait0();
        sync_warp();
        if (j0 + 16u < T) load_tile16(sk_base, gK, j0 + 16u);

        #pragma unroll
        for (u32 kt = 0u; kt < 2u; kt++) {
            float p00 = shfl_idx_f32(s[kt][0], s_lo), p01 = shfl_idx_f32(s[kt][1], s_lo);
            float p10 = shfl_idx_f32(s[kt][2], s_lo), p11 = shfl_idx_f32(s[kt][3], s_lo);
            float p20 = shfl_idx_f32(s[kt][0], s_hi), p21 = shfl_idx_f32(s[kt][1], s_hi);
            float p30 = shfl_idx_f32(s[kt][2], s_hi), p31 = shfl_idx_f32(s[kt][3], s_hi);
            u32 pa0 = cvt_tf32(odd ? p01 : p00);
            u32 pa1 = cvt_tf32(odd ? p11 : p10);
            u32 pa2 = cvt_tf32(odd ? p21 : p20);
            u32 pa3 = cvt_tf32(odd ? p31 : p30);

            u32 vr0 = kt * 8u + tig;
            u32 vr1 = vr0 + 4u;
            #pragma unroll
            for (u32 n = 0u; n < NK8; n++) {
                u32 col = ((n * 8u) ^ vswz) + gid;
                mma_tf32_acc(o[n][0], o[n][1], o[n][2], o[n][3],
                             pa0, pa1, pa2, pa3,
                             cvt_tf32(sV[vr0][col]), cvt_tf32(sV[vr1][col]));
            }
        }
        l0 = add_rn(mul_rn(l0, a0), rs0); m0 = mn0;
        l1 = add_rn(mul_rn(l1, a1), rs1); m1 = mn1;
    }

    /* Reuse sK[16][DK] for epilogue transpose / Q8 quant */
    sync_warp();
    float inv0 = div_rn(1.0f, l0);
    float inv1 = div_rn(1.0f, l1);
    #pragma unroll
    for (u32 n = 0u; n < NK8; n++) {
        u32 col = n * 8u + tig * 2u;
        sK[gid     ][col     ] = mul_rn(o[n][0], inv0);
        sK[gid     ][col + 1u] = mul_rn(o[n][1], inv0);
        sK[gid + 8u][col     ] = mul_rn(o[n][2], inv1);
        sK[gid + 8u][col + 1u] = mul_rn(o[n][3], inv1);
    }
    sync_warp();

    for (u32 r0 = 0u; r0 < 16u; r0 += 4u) {
        u32 rl    = r0 + grp;
        u32 rg    = i0 + rl;
        u32 row   = base_t + rg;
        bool valid = rg < T;
        #pragma unroll
        for (u32 blk = 0u; blk < NBLK32; blk++) {
            u32 d_off = blk * 32u + lane8 * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid) {
                v0 = sK[rl][d_off + 0u];
                v1 = sK[rl][d_off + 1u];
                v2 = sK[rl][d_off + 2u];
                v3 = sK[rl][d_off + 3u];
            }
            if (Au) {
                u32 g_blk = row * nb_d + (ho >> 5u) + blk;
                cu_quant8_group(v0, v1, v2, v3, lane8,
                                valid ? &Au[g_blk * 8u + lane8] : (u32 *)0,
                                valid ? &Ad[g_blk] : (float *)0,
                                valid);
                if (!valid && rg < T_stride) {
                    Au[g_blk * 8u + lane8] = 0u;
                    if (lane8 == 0u) Ad[g_blk] = 0.0f;
                }
            } else if (rg < T_stride) {
                u32 base = row * D + ho + d_off;
                Out[base + 0u] = v0; Out[base + 1u] = v1;
                Out[base + 2u] = v2; Out[base + 3u] = v3;
            }
        }
    }
}

extern "C" __global__ void cohere_attn_tf32_dk96(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 T_stride, u32 D, u32 S_in, u32 H, float scale,
    const u32 *Lens)
{
    cohere_attn_tf32_core<96u>(Q, K, V, Out, Au, Ad, T_stride, D, S_in, H, scale, Lens);
}

extern "C" __global__ void cohere_attn_tf32_dk128(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 T_stride, u32 D, u32 S_in, u32 H, float scale,
    const u32 *Lens)
{
    cohere_attn_tf32_core<128u>(Q, K, V, Out, Au, Ad, T_stride, D, S_in, H, scale, Lens);
}
