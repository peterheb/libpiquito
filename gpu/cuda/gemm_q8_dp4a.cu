/* Tier 2 CUDA GEMM (sm_61+, PTX 7.0): bit-exact PK_Q8 dp4a 64x64 tile.
 *
 * Universal fallback for Pascal / Volta / Turing (sm_61..sm_75) and PKTITO_GPU_TIER=2.
 * 16x16 = 256 threads per block, each thread computes a 4x4 output subtile.
 * Matches backend/ref bit for bit.
 */
#include "cu_defs.cuh"

extern "C" __global__ void gemm_q8_dp4a(
    const u32 *W, const float *F,
    const u32 *Aq, const float *Ad, float *Out,
    u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 bias_off, u32 flags)
{
    __shared__ u32 shW[64][9];
    __shared__ u32 shA[64][9];

    u32 r0  = cta_x() * 64u;
    u32 t0  = cta_y() * 64u;
    u32 tid = tid_x();
    u32 lx  = tid & 15u;
    u32 ly  = tid >> 4u;

    u32 K4 = K >> 2u;
    u32 nb = K >> 5u;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    u32 wl    = tid & 15u;
    u32 wg    = (tid >> 4u) & 7u;
    u32 wp_lo = tid >> 7u;
    u32 max_p = (R >> 4u) - 1u;
    u32 p0    = (r0 >> 4u) + wp_lo;
    u32 p2    = p0 + 2u;
    if (p0 > max_p) p0 = max_p;
    if (p2 > max_p) p2 = max_p;

    u32 woff0 = w_off + p0 * K4 * 16u + wg * 16u + wl;
    u32 woff2 = w_off + p2 * K4 * 16u + wg * 16u + wl;

    u32 ag    = tid & 7u;
    u32 ac_lo = tid >> 3u;
    u32 t_lo  = t0 + ac_lo;
    u32 t_hi  = t_lo + 32u;
    if (t_lo >= T) t_lo = T - 1u;
    if (t_hi >= T) t_hi = T - 1u;
    u32 aoff0 = t_lo * K4 + ag;
    u32 aoff1 = t_hi * K4 + ag;

    u32 tc0 = t0 + ly + 0u;  if (tc0 >= T) tc0 = T - 1u;
    u32 tc1 = t0 + ly + 16u; if (tc1 >= T) tc1 = T - 1u;
    u32 tc2 = t0 + ly + 32u; if (tc2 >= T) tc2 = T - 1u;
    u32 tc3 = t0 + ly + 48u; if (tc3 >= T) tc3 = T - 1u;

    for (u32 b = 0u; b < nb; b++) {
        u32 g0 = b * 8u;
        shW[wp_lo * 16u + wl][wg]        = W[woff0 + g0 * 16u];
        shW[(wp_lo + 2u) * 16u + wl][wg] = W[woff2 + g0 * 16u];
        shA[ac_lo][ag]                   = Aq[aoff0 + g0];
        shA[ac_lo + 32u][ag]             = Aq[aoff1 + g0];
        sync_threads();

        i32 s[4][4];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            #pragma unroll
            for (int j = 0; j < 4; j++)
                s[i][j] = 0;

        #pragma unroll
        for (u32 g = 0u; g < 8u; g++) {
            u32 wv0 = shW[lx +  0u][g];
            u32 wv1 = shW[lx + 16u][g];
            u32 wv2 = shW[lx + 32u][g];
            u32 wv3 = shW[lx + 48u][g];

            u32 av0 = shA[ly +  0u][g];
            u32 av1 = shA[ly + 16u][g];
            u32 av2 = shA[ly + 32u][g];
            u32 av3 = shA[ly + 48u][g];

            s[0][0] = dp4a_s32(wv0, av0, s[0][0]); s[0][1] = dp4a_s32(wv0, av1, s[0][1]);
            s[0][2] = dp4a_s32(wv0, av2, s[0][2]); s[0][3] = dp4a_s32(wv0, av3, s[0][3]);
            s[1][0] = dp4a_s32(wv1, av0, s[1][0]); s[1][1] = dp4a_s32(wv1, av1, s[1][1]);
            s[1][2] = dp4a_s32(wv1, av2, s[1][2]); s[1][3] = dp4a_s32(wv1, av3, s[1][3]);
            s[2][0] = dp4a_s32(wv2, av0, s[2][0]); s[2][1] = dp4a_s32(wv2, av1, s[2][1]);
            s[2][2] = dp4a_s32(wv2, av2, s[2][2]); s[2][3] = dp4a_s32(wv2, av3, s[2][3]);
            s[3][0] = dp4a_s32(wv3, av0, s[3][0]); s[3][1] = dp4a_s32(wv3, av1, s[3][1]);
            s[3][2] = dp4a_s32(wv3, av2, s[3][2]); s[3][3] = dp4a_s32(wv3, av3, s[3][3]);
        }

        float d0 = Ad[tc0 * nb + b];
        float d1 = Ad[tc1 * nb + b];
        float d2 = Ad[tc2 * nb + b];
        float d3 = Ad[tc3 * nb + b];

        #pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[i][0] = fma_rn((float)s[i][0], d0, acc[i][0]);
            acc[i][1] = fma_rn((float)s[i][1], d1, acc[i][1]);
            acc[i][2] = fma_rn((float)s[i][2], d2, acc[i][2]);
            acc[i][3] = fma_rn((float)s[i][3], d3, acc[i][3]);
        }
        sync_threads();
    }

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        u32 r = r0 + lx + (u32)i * 16u;
        if (r >= R) continue;
        float sc = F[ws_off + r];
        float bs = (flags & 1u) ? F[bias_off + r] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            u32 c = t0 + ly + (u32)j * 16u;
            if (c >= T) continue;
            float v = mul_rn(acc[i][j], sc);
            if (flags & 1u)  v = add_rn(v, bs);
            if (flags & 2u)  v = add_rn(Out[c * os + r], v);
            if (flags & 28u) v = cu_act(v, flags);
            Out[c * os + r] = v;
        }
    }
}
